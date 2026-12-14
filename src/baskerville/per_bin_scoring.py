"""Offline per-bin scoring of training outputs against held-out targets (no training).

For each training output i = (window, bin, track) of a frozen model, in eval mode and
float32:

- delta_i = dL_w/dyhat_i, with L_w the window's own coverage loss (the training
  PoissonTreeLoss, mean over tracks, track loss weights as in training; one window's
  loss does not depend on the other windows of its batch). The qmap term is excluded
  (as in region steering).
- v: a trunk-parameter direction, the gradient of a held-out target (mean over a set of
  validation windows), with the coverage direction u (gradient of the unweighted
  validation PoissonTreeLoss on the same windows) projected out: v <- v - (v.u/u.u) u.
- (J v)_i by central finite difference [f(theta + eps v) - f(theta - eps v)] / (2 eps),
  trunk parameters only, eps = eps_rel |theta_trunk| / |v|.
- s_i = delta_i (J v)_i: the first-order change of the held-out target's alignment
  with the training gradient when output i is upweighted. Over a window, sum_i s_i =
  g . v with g = J^T delta the window's trunk gradient (checked on real data per part).

Directions are written once per checkpoint (``compute_directions``); scoring writes one
part folder per block of windows (``score_part``): 128 bp sums of s (4 bins) as
bfloat16 bits (uint16), and float64/float32 aggregates computed from the float32 32 bp
scores before any cast (window x track sums, class x track sums, split-half moments).
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import torch

from baskerville import metrics, region_steering as RS

BIN128 = 4  # 32 bp bins per stored 128 bp unit
# split-half moments per (window, track): sum A, sum B, sum A^2, sum B^2, sum A*B
MOMENTS = ("sa", "sb", "saa", "sbb", "sab")


# -- precision ----------------------------------------------------------------------


def up(x):
    """Half precision -> float32; float32 / float64 kept (float64 in the CPU tests)."""
    return x if x.dtype in (torch.float32, torch.float64) else x.float()


def strict_fp32() -> str:
    """No TF32: its ~1e-3 matmul rounding would swamp the finite difference. Covers
    torch matmuls / cuDNN and Triton kernels (mamba-ssm's Hydra scan): Triton's fp32
    tl.dot defaults to TF32 on NVIDIA unless TRITON_F32_DEFAULT says otherwise (an
    explicit setting is kept, e.g. for a TF32 control). Returns the Triton setting."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    os.environ.setdefault("TRITON_F32_DEFAULT", "ieee")
    try:
        import triton  # noqa: PLC0415

        knob = triton.knobs.language.fp32_default
    except (ImportError, AttributeError):
        knob = None
    if knob is not None and knob != os.environ["TRITON_F32_DEFAULT"]:
        raise RuntimeError(f"Triton fp32 default {knob!r} != TRITON_F32_DEFAULT")
    return os.environ["TRITON_F32_DEFAULT"]


# -- validation halves ----------------------------------------------------------------


def window_clusters(chrom, start, end) -> np.ndarray:
    """Cluster id per window: maximal sets of windows chained by overlap (sorted by
    chrom, start). Windows of different clusters share no base."""
    order = np.lexsort((np.asarray(start), np.asarray(chrom)))
    cid = np.empty(len(order), dtype=np.int64)
    k, pc, pe = -1, None, -1
    for i in order:
        if chrom[i] != pc or start[i] >= pe:
            k += 1
            pc, pe = chrom[i], end[i]
        else:
            pe = max(pe, end[i])
        cid[i] = k
    return cid


def split_halves(chrom, start, end):
    """Two halves of whole overlap clusters, balanced in windows (largest cluster
    first to the smaller half; ties by cluster order). Returns sorted index arrays."""
    cid = window_clusters(chrom, start, end)
    sizes = np.bincount(cid)
    halves = ([], [])
    n = [0, 0]
    for c in sorted(range(len(sizes)), key=lambda c: (-sizes[c], c)):
        h = 0 if n[0] <= n[1] else 1
        halves[h].append(c)
        n[h] += sizes[c]
    a = np.flatnonzero(np.isin(cid, halves[0]))
    b = np.flatnonzero(np.isin(cid, halves[1]))
    check_disjoint(chrom, start, end, a, b)
    return a, b


def check_disjoint(chrom, start, end, a, b) -> None:
    """Raise if any window of ``a`` shares a base with one of ``b``."""
    chrom, start, end = map(np.asarray, (chrom, start, end))
    for c in np.unique(chrom[a]):
        ia = a[chrom[a] == c]
        ib = b[chrom[b] == c]
        if len(ib) == 0:
            continue
        sa, ea = start[ia], end[ia]
        for s, e in zip(start[ib], end[ib]):
            if np.any((sa < e) & (s < ea)):
                raise ValueError(f"split_halves: windows of both halves overlap on {c}")


# -- parameters -------------------------------------------------------------------------


class FlatParams:
    """Flat float32 view helpers for a list of parameters."""

    def __init__(self, params):
        self.params = list(params)
        self.sizes = [p.numel() for p in self.params]

    def flat(self) -> torch.Tensor:
        return torch.cat([up(p.detach()).reshape(-1) for p in self.params])

    def chunks(self, vec):
        return [c.view_as(p) for c, p in zip(torch.split(vec, self.sizes), self.params)]

    @torch.no_grad()
    def set(self, vec) -> None:
        for p, c in zip(self.params, self.chunks(vec)):
            p.copy_(c.to(p.dtype))


def project_out(v, u):
    return v - (v @ u) / (u @ u).clamp_min(1e-30) * u


def fd_jvp(model_fn, fp: FlatParams, theta0, v, eps):
    """Central finite difference [f(theta0 + eps v) - f(theta0 - eps v)] / (2 eps) of
    ``model_fn()`` (no grad); parameters are restored to theta0 exactly."""
    with torch.no_grad():
        fp.set(theta0 + eps * v)
        fplus = up(model_fn())
        fp.set(theta0 - eps * v)
        fminus = up(model_fn())
        fp.set(theta0)
    return (fplus - fminus) / (2 * eps)


def fwd_jvp(model, names, fp: FlatParams, x, v):
    """Exact J v by forward-mode AD (torch.func.jvp) over the trunk parameters
    ``names`` (same order as fp.params). Needs every op to support forward AD."""
    from torch.func import functional_call, jvp  # noqa: PLC0415

    params = dict(model.named_parameters())
    primals = {n: params[n].detach() for n in names}
    tangents = {n: c.to(params[n].dtype) for n, c in zip(names, fp.chunks(v))}

    def f(trunk):
        return functional_call(model, {**params, **trunk}, (x, 0)).coverage

    with torch.no_grad():
        _, out = jvp(f, (primals,), (tangents,))
    return up(out)


def eps_for(theta0, v, eps_rel) -> float:
    return float(eps_rel * theta0.norm() / v.norm().clamp_min(1e-30))


# -- losses -------------------------------------------------------------------------


def window_losses(loss_fn, cov, y, target_w):
    """(B,) per-window coverage loss: the training loss's track mean, each window on
    its own (loss_fn has reduction 'none' and returns B x T)."""
    per = loss_fn(cov, y)
    if target_w is None:
        return per.mean(1)
    w = target_w.reshape(1, -1)
    return (per * w).sum(1) / w.sum()


def output_delta(loss_fn, cov, y, target_w):
    """delta = d(sum of per-window losses)/d(cov), float32, B x T x L."""
    cov = up(cov.detach()).clone().requires_grad_()
    with torch.enable_grad():
        loss = window_losses(loss_fn, cov, up(y), target_w).sum()
        (delta,) = torch.autograd.grad(loss, cov)
    return delta


# -- directions ---------------------------------------------------------------------


def compute_directions(model_fn, fp: FlatParams, batches, targets: dict, tree_loss,
                       log_at=(8, 16, 32, 64, 128, 256, 512, 1024)):
    """Mean over windows of each target's trunk gradient and of u (the unweighted
    validation PoissonTreeLoss gradient), on ``batches`` (iterable of (x, y,
    unit_mask)). Returns ({name: v, "u": u}, noise_log). The noise log has, at n
    windows, cos(running mean, final mean) and cos(mean of even, mean of odd batches)."""
    names = list(targets) + ["u"]
    total = {k: None for k in names}
    parity = {k: [None, None] for k in names}
    snaps = {}
    n = 0
    for bi, (x, y, um) in enumerate(batches):
        b = x.shape[0]
        with torch.enable_grad():
            cov = up(model_fn(x))
            losses = {k: fn(cov, y, um) for k, fn in targets.items()}
            losses["u"] = tree_loss(cov, y)
            for j, k in enumerate(names):
                g = RS.flat_grad(losses[k], fp.params, retain_graph=j < len(names) - 1)
                g = g * b  # losses are batch means: sum over windows
                total[k] = g.clone() if total[k] is None else total[k] + g
                p = parity[k]
                p[bi % 2] = g.clone() if p[bi % 2] is None else p[bi % 2] + g
        prev, n = n, n + b
        for m in log_at:
            if prev < m <= n:
                snaps[m] = {k: total[k].clone() for k in names}
    dirs = {k: total[k] / n for k in names}
    log = []
    for m, s in sorted(snaps.items()):
        for k in names:
            log.append({"n": m, "direction": k, "cos_running_final": RS.cosine(s[k], total[k])})
    for k in names:
        a, b = parity[k]
        log.append({"n": n, "direction": k, "cos_running_final": 1.0,
                    "cos_even_odd": float("nan") if b is None else RS.cosine(a, b)})
    return dirs, log, n


def null_direction(n: int, seed: int, norm: float, u, device=None):
    """A Gaussian trunk-parameter vector (seeded) with u projected out and scaled to
    ``norm``: the null control for the split-half read-out."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    z = torch.randn(n, generator=g, dtype=torch.float32).to(u.device if device is None else device)
    z = project_out(z, u)
    return z * (norm / z.norm().clamp_min(1e-30))


def shuffled_groups(targets_df, assay: str, groups, strand_pair, seed: int):
    """targets_df with the targets.txt ``group`` labels of ``assay`` tracks in ``groups``
    permuted across samples (a strand pair moves together; group sizes kept)."""
    df = targets_df.reset_index(drop=True).copy()
    sel = ((df["assay"] == assay) & df["group"].isin(list(groups))).to_numpy()
    sp = np.arange(len(df)) if strand_pair is None else np.asarray(strand_pair)
    rep = np.minimum(np.arange(len(df)), sp)
    samples = np.unique(rep[sel])
    labels = df["group"].to_numpy().copy()
    perm = np.random.default_rng(seed).permutation(len(samples))
    new = dict(zip(samples, labels[samples[perm]]))
    for i in np.flatnonzero(sel):
        labels[i] = new[rep[i]]
    df["group"] = labels
    df.index = targets_df.index
    return df


def project_directions(raw: dict, target_names) -> dict:
    """v_target <- v - (v.u/u.u) u for each target; u kept."""
    out = {"u": raw["u"]}
    for k in target_names:
        out[k] = project_out(raw[k], raw["u"])
    return out


# -- scoring ------------------------------------------------------------------------


def window_scores(model_fn, fp, theta0, x, y, loss_fn, target_w, dirs: dict, eps_rel,
                  jvp_fn=None):
    """({name: s (B x T x L float32)} for each direction, per-track loss B x T)."""
    with torch.no_grad():
        cov = up(model_fn(x))
        per_track = loss_fn(cov, up(y))
    delta = output_delta(loss_fn, cov, y, target_w)
    out = {}
    for k, v in dirs.items():
        if jvp_fn is not None:  # exact forward-mode J v
            jv = jvp_fn(x, v)
        else:
            eps = eps_for(theta0, v, eps_rel)
            jv = fd_jvp(lambda: model_fn(x), fp, theta0, v, eps)
        out[k] = delta * jv
    return out, per_track


def sum_bins(s, k):
    """Sum consecutive groups of k bins along the last axis."""
    *lead, L = s.shape
    if L % k:
        raise ValueError(f"sum_bins: {L} bins not divisible by {k}")
    return s.reshape(*lead, L // k, k).sum(-1)


def to_bf16_bits(a: torch.Tensor) -> np.ndarray:
    """float32 -> bfloat16 (round to nearest even) -> raw uint16 bits."""
    return a.to(torch.bfloat16).view(torch.int16).cpu().numpy().view(np.uint16)


def from_bf16_bits(bits: np.ndarray) -> np.ndarray:
    """uint16 bfloat16 bits -> float32."""
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def moments(a, b):
    """(..., T, 5) float64 split-half moments over the last axis (bins)."""
    a, b = a.double(), b.double()
    return torch.stack([a.sum(-1), b.sum(-1), (a * a).sum(-1), (b * b).sum(-1),
                        (a * b).sum(-1)], -1)


def aggregate(scores: dict, labels, num_classes, pairs):
    """Aggregates of one batch from the float32 32 bp scores.

    scores: {name: B x T x L}; labels: B x L class ids (0..num_classes-1);
    pairs: [(target, name_a, name_b)] for split-half moments.
    Returns dict of numpy arrays (window axis first)."""
    out = {}
    onehot = torch.nn.functional.one_hot(labels.long(), num_classes).to(torch.float64)  # B L C
    for k, s in scores.items():
        out[f"s128_{k}"] = to_bf16_bits(sum_bins(s, BIN128))
        out[f"wt_{k}"] = s.double().sum(-1).cpu().numpy()  # B x T
        out[f"class_{k}"] = torch.einsum("btl,blc->bct", s.double(), onehot).float().cpu().numpy()
    for t, a, b in pairs:
        sa, sb = scores[a], scores[b]
        out[f"mom32_{t}"] = moments(sa, sb).cpu().numpy()
        out[f"mom128_{t}"] = moments(sum_bins(sa, BIN128), sum_bins(sb, BIN128)).cpu().numpy()
    return out


def check_sum(fp, x, y, loss_fn, target_w, dirs, scores, model_fn):
    """Per direction, relative difference between sum_i s_i and g . v with g the
    trunk gradient of the batch's window losses (autograd)."""
    with torch.enable_grad():
        cov = up(model_fn(x))
        loss = window_losses(loss_fn, cov, up(y), target_w).sum()
        grads = torch.autograd.grad(loss, fp.params, allow_unused=True)
    g = torch.cat([(torch.zeros_like(p) if q is None else q).reshape(-1)
                   for q, p in zip(grads, fp.params)])
    out = {}
    for k, v in dirs.items():
        gv = float(g.double() @ v.double())
        ss = float(scores[k].double().sum())
        out[k] = {"g_dot_v": gv, "sum_s": ss,
                  "rel_diff": abs(ss - gv) / max(abs(gv), 1e-30)}
    return out


def write_part(part_dir, arrays: dict, meta: dict) -> None:
    """Write one part: big s128 arrays as .npy, the rest as aggregates.npz, meta.json,
    then DONE (a part without DONE is redone on resume). Files are written in place:
    gcsfuse (the job's $OUT) can't rename directories, so a stale DONE is removed first
    and DONE is written last."""
    os.makedirs(part_dir, exist_ok=True)
    done = f"{part_dir}/DONE"
    if os.path.exists(done):
        os.remove(done)
    small = {}
    for k, a in arrays.items():
        if k.startswith("s128_"):
            np.save(f"{part_dir}/{k}.npy", a)
        else:
            small[k] = a
    np.savez(f"{part_dir}/aggregates.npz", **small)
    with open(f"{part_dir}/meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    with open(done, "w") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S\n"))


def concat_batches(chunks: list) -> dict:
    keys = chunks[0].keys()
    return {k: np.concatenate([c[k] for c in chunks], 0) for k in keys}


def restricted_tree_loss(p: dict):
    """The unweighted validation PoissonTreeLoss (as RegionSteering.val_loss)."""
    return metrics.PoissonTreeLoss(
        split_exp=p.get("split_exp", 0),
        split_knee=p.get("split_knee", 1),
        weight_range=p.get("weight_range", 1),
        weight_exp=p.get("weight_exp", 1),
        split_step=p.get("split_step", 0),
    )
