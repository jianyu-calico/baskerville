"""eQTL soft-sign steering objective for online reweighting (WindowAlignmentHook part "eqtl").

Fine-mapped variant-gene pairs (e.g. GTEx SuSiE PIP >= 0.5) on the steering chromosomes are scored the way the
evaluation pipeline's eqtl_eval.py scores them, but with gradients:

- Window: per (variant, gene) row, the first window of ``data`` (sequences.bed order, as in eqtl_eval) whose central
  part holds the gene TSS and whose input holds the variant. The central part (``central_bounds``) is the part
  closer to this window's centre than to an overlapping neighbour's, and at least ``min_context_bp`` from both ends.
- Alleles: both are placed on the stored background (major-allele genome): the stored base must be REF or ALT; the
  stored sequence is that allele's input and the other allele is substituted. Rows whose stored base is neither are
  skipped and counted.
- Readout (summed and log-transformed in float64): per track, the sum over the gene's merged-exon bins inside the central part of the prediction
  untransformed like the scorer (``dataset.untransform_preds`` with unscale=False: undo soft clip, sqrt / exp75, not
  scale); the tissue's score is the mean over its tracks of log2(alt + 1) - log2(ref + 1).
- Pair (variant, gene): s = mean of the tissue scores over the pair's tissues; aFC = mean over tissues; PIP = max over
  tissues; pairs whose aFC sign differs between tissues are dropped (as eqtl_compare.pair_table).
- Loss (validated as the steering readout in eqtl-target-prep step 6): with z = s / r,
      L = sum_p w_p softplus(-k z_p sign(aFC_p)) / sum_p w_p,    w_p = |aFC_p| PIP_p,
  where r is the RMS of s ("standardized": scaled, not centred, so signs are kept), held fixed (detached) at its
  EMA over previous refreshes (initialized by a no-grad pass on the first sample), so the gradient flows through s
  only.

Forwards run with the model in eval mode (running BatchNorm statistics, no dropout: effects are ~1e-2 log2, far
below dropout noise) in float32 (no autocast), each unit's ref and alt as one batch of two; ``rc`` also averages the
reverse-complement predictions (as the scorer's default; doubles the cost). Each refresh samples
``pairs_per_refresh`` pairs (whole variant-window units, from a seeded permutation that is reshuffled per pass) and
accumulates the gradient unit by unit, so memory is one batch of two windows.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd
import torch

BASE = {"A": 0, "C": 1, "G": 2, "T": 3}


def central_bounds(chroms, starts, ends, min_context=0):
    """Per window [lo, hi) (eqtl_eval / evalpipe.central_bounds): positions closer to this window's centre than to
    an overlapping neighbour's, and at least ``min_context`` bp from both window ends."""
    df = pd.DataFrame({"chrom": chroms, "start": starts, "end": ends})
    lo, hi = df.start.to_numpy(np.int64).copy(), df.end.to_numpy(np.int64).copy()
    for _, d in df.groupby("chrom", sort=False):
        d = d.sort_values("start")
        ix = d.index.to_numpy()
        c = (d.start.to_numpy() + d.end.to_numpy()) // 2
        for a, b, ca, cb in zip(ix[:-1], ix[1:], c[:-1], c[1:]):
            if df.start[b] < df.end[a]:
                m = (ca + cb) // 2
                hi[a] = min(hi[a], m)
                lo[b] = max(lo[b], m)
    if min_context:
        lo = np.maximum(lo, df.start.to_numpy(np.int64) + min_context)
        hi = np.minimum(hi, df.end.to_numpy(np.int64) - min_context)
        hi = np.maximum(hi, lo)
    return lo, hi


def gene_info(genes_bed):
    """Merged-exon BED6 (name = versioned gene id) -> (per gene: chrom, strand, lo, hi, tss; exon rows by gene)."""
    g = pd.read_csv(genes_bed, sep="\t", header=None, usecols=range(6),
                    names=["chrom", "start", "end", "name", "score", "strand"], dtype={"chrom": str, "name": str})
    g["gid"] = g.name.str.split(".").str[0]
    agg = g.groupby("gid").agg(chrom=("chrom", "first"), strand=("strand", "first"), lo=("start", "min"),
                               hi=("end", "max"))
    agg["tss"] = np.where(agg.strand == "-", agg.hi - 1, agg.lo)
    return agg, {k: d for k, d in g.groupby("gid")}


def tissue_key(t):
    """GTEx eQTL tissue name -> data768 description key (eqtl_eval.tissue_key)."""
    k = str(t).lower().replace("-", "_")
    return {"cells_ebv_transformed_lymphocytes": "cells_lcl_ebv_transformed_lymphocytes"}.get(k, k)


def default_tissue_tracks(targets_df):
    """{description key: [track indexes]} for GTEx RNA tracks ("RNA:<tissue>", group "gtex")."""
    out = {}
    for i, desc in enumerate(targets_df.description.astype(str)):
        if desc.startswith("RNA:") and targets_df.iloc[i].get("group", "") == "gtex":
            out.setdefault(desc[4:], []).append(i)
    return out


def readout_untransform(y, clip_soft, sqrt, exp75):
    """Prediction (..., T, L) -> the scorer's untransformed values (untransform_preds, unscale=False), written so
    gradients are finite: soft-clip inverse y + e (e + 1), e = relu(y - cs) (equal to cs - 1 + (y - cs + 1)^2 above
    cs); then (y + 1)^2 - 1 on sqrt tracks and (y + 1)^(4/3) - 1 on exp75 tracks."""
    e = torch.relu(y - clip_soft[:, None])
    y = y + e * (e + 1)
    y = torch.where(sqrt[:, None], (y + 1) ** 2 - 1, y)
    y = torch.where(exp75[:, None], torch.clamp(y + 1, min=0) ** (4 / 3) - 1, y)
    return y


@dataclasses.dataclass
class Pair:
    gid: str
    bins: np.ndarray  # output bins summed (merged exons inside the central part)
    tissues: list  # per tissue: track indexes
    afc: float
    pip: float
    weight: float


@dataclasses.dataclass
class Unit:
    window: int  # dataset index in ``data``
    offset: int  # variant position in the input sequence
    stored_is_ref: bool
    other: int  # base index of the substituted allele
    pairs: list


class EqtlSoftSign:
    """Builds the steering pairs and computes the soft-sign loss and its gradient (see the module docstring)."""

    def __init__(
        self,
        data,
        variants,
        genes_bed,
        chroms=("chr10",),
        pip_min: float = 0.5,
        min_context_bp: int = 196_608,
        k: float = 1.0,
        pairs_per_refresh: int = 32,
        scale_ema: float = 0.9,
        rc: bool = False,
        tissue_tracks: dict | None = None,
        seed: int = 0,
    ):
        if k <= 0 or pairs_per_refresh < 1 or not 0 <= scale_ema < 1:
            raise ValueError("EqtlSoftSign needs k > 0, pairs_per_refresh >= 1, 0 <= scale_ema < 1")
        self.data, self.k, self.pairs_per_refresh = data, k, pairs_per_refresh
        self.scale_ema, self.rc, self.seed = scale_ema, rc, seed
        self.scale = None  # EMA of RMS(s), detached
        self.pass_index, self.position = 0, 0  # sampler state (saved)
        self.stats = {}
        targets = data.targets_df
        tracks = default_tissue_tracks(targets) if tissue_tracks is None else {
            str(t): list(map(int, v)) for t, v in tissue_tracks.items()}
        rows = targets.reset_index(drop=True)
        self.clip_soft = torch.tensor(
            rows["clip_soft"].fillna(np.inf).to_numpy(np.float64) if "clip_soft" in rows else np.full(len(rows), np.inf),
            dtype=torch.float32)
        ss = rows["sum_stat"].astype(str) if "sum_stat" in rows else pd.Series(["sum"] * len(rows))
        self.sqrt = torch.tensor(ss.str.contains("_sqrt").to_numpy())
        self.exp75 = torch.tensor(ss.str.contains("_exp75").to_numpy())
        self.strand_pair = torch.as_tensor(np.asarray(data.strand_pair), dtype=torch.long)
        self.units, self.counts = self._build(variants, genes_bed, set(chroms), pip_min, min_context_bp, tracks)
        if not self.units:
            raise ValueError(f"eQTL steering: no scorable pairs on {sorted(chroms)} ({self.counts})")
        self.n_pairs = sum(len(u.pairs) for u in self.units)

    # -- setup -------------------------------------------------------------------------------------------------

    def _build(self, variants, genes_bed, chroms, pip_min, min_context, tracks):
        v = pd.read_csv(variants, sep="\t") if not isinstance(variants, pd.DataFrame) else variants.copy()
        counts = {"rows_in": len(v)}
        if "label" in v:
            v = v[v.label == 1]
        v = v[v.afc.notna() & v.chrom.isin(chroms)]
        if "pip" in v:
            v = v[v.pip >= pip_min]
        if v.empty:
            counts.update(units=0, pairs=0)
            return [], counts
        al = v.snp.str.split("_", expand=True)
        v = v.assign(ref=al[2], alt=al[3])
        v = v[v.ref.isin(list(BASE)) & v.alt.isin(list(BASE))].copy()
        v["tkey"] = v.tissue.map(tissue_key)
        v = v[v.tkey.isin(set(tracks))]
        v["gid"] = v.gene.astype(str).str.split(".").str[0]
        ginfo, segs = gene_info(genes_bed)
        v = v.join(ginfo[["tss"]], on="gid")
        v = v[v.tss.notna()]
        counts["rows_on_chroms_with_tracks"] = len(v)

        data = self.data
        pool, L = data.pool_width, data.target_length
        bed = data.seqs_bed.iloc[data.seq_indexes].reset_index(drop=True)
        bed["out_start"] = bed.start + data.bin_offset
        bed["out_end"] = bed.out_start + L * pool
        bed["lo"], bed["hi"] = central_bounds(bed.chrom.to_numpy(), bed.out_start.to_numpy(), bed.out_end.to_numpy(),
                                              min_context=min_context)
        # input coordinates (sequences.bed is the target region; stored DNA extends crop_bp each side)
        crop = int(getattr(data, "data_crop_bp", 0)) - int(data.extra_crop_bp or 0)
        bed["in_start"] = bed.start - crop
        v["window"] = -1
        for c, d in v.groupby("chrom"):
            w = bed[bed.chrom == c]
            if w.empty:
                continue
            tss, pos0 = d.tss.to_numpy()[:, None], d.pos.to_numpy()[:, None] - 1
            ok = ((w.lo.to_numpy() <= tss) & (w.hi.to_numpy() > tss) & (w.start.to_numpy() <= pos0)
                  & (w.end.to_numpy() > pos0))
            has = ok.any(1)
            v.loc[d.index[has], "window"] = w.index.to_numpy()[ok[has].argmax(1)]
        v = v[v.window >= 0]
        counts["rows_with_window"] = len(v)

        units, seq_cache = [], {}
        mismatch = stored_alt = discordant = no_bins = 0
        for (wi, pos, refb, altb), d in v.groupby(["window", "pos", "ref", "alt"]):
            w = bed.loc[wi]
            if wi not in seq_cache:
                seq_cache = {wi: self._sequence(int(wi))}  # windows come in order; keep one
            x = seq_cache[wi]
            i0 = int(pos - 1 - w.in_start)
            if x[BASE[refb], i0] == 1:
                stored_is_ref, other = True, BASE[altb]
            elif x[BASE[altb], i0] == 1:
                stored_is_ref, other = False, BASE[refb]
                stored_alt += 1
            else:
                mismatch += 1
                continue
            half = pool // 2
            blo = max(0, -(-(w.lo - w.out_start - half) // pool))
            bhi = min(L, -(-(w.hi - w.out_start - half) // pool))
            pairs = []
            for gid, dg in d.groupby("gid"):
                if not ((dg.afc > 0).all() or (dg.afc < 0).all()):
                    discordant += 1
                    continue
                g = segs.get(gid)
                b = [] if g is None else [
                    np.arange(max(blo, (s - w.out_start) // pool), min(bhi, -(-(e - w.out_start) // pool)))
                    for s, e in zip(g.start, g.end)]
                b = np.unique(np.concatenate(b)) if b else np.zeros(0, int)
                if len(b) == 0:
                    no_bins += 1
                    continue
                tis = [tracks[t] for t in dg.tkey]
                afc = float(dg.afc.mean())
                pip = float(dg.pip.max()) if "pip" in dg else 1.0
                pairs.append(Pair(gid, b.astype(np.int64), tis, afc, pip, abs(afc) * pip))
            if pairs:
                units.append(Unit(int(wi), i0, stored_is_ref, other, pairs))
        counts.update(allele_mismatch=mismatch, stored_base_is_alt=stored_alt, discordant_pairs=discordant,
                      pairs_without_bins=no_bins, units=len(units), pairs=sum(len(u.pairs) for u in units))
        return units, counts

    def _sequence(self, wi):
        """One-hot (4, L) input of window ``wi``, without augmentation."""
        item = self.data[(wi, 0, False)] if self.data.mode == "train" else self.data[wi]
        return item.sequence

    # -- state -------------------------------------------------------------------------------------------------

    def state_dict(self):
        return {"scale": self.scale, "pass_index": self.pass_index, "position": self.position}

    def load_state_dict(self, state):
        self.scale = state["scale"]
        self.pass_index, self.position = state["pass_index"], state["position"]

    def sample(self):
        """Next units holding >= pairs_per_refresh pairs (a seeded permutation of the units per pass)."""
        out, n = [], 0
        while n < self.pairs_per_refresh:
            order = np.random.default_rng([self.seed, self.pass_index]).permutation(len(self.units))
            if self.position >= len(order):
                self.pass_index, self.position = self.pass_index + 1, 0
                continue
            u = self.units[int(order[self.position])]
            self.position += 1
            out.append(u)
            n += len(u.pairs)
            if len(out) >= len(self.units):
                break
        return out

    # -- scoring -----------------------------------------------------------------------------------------------

    def _inputs(self, unit, device):
        x = self._sequence(unit.window).float()
        xs = x.clone()
        xs[:, unit.offset] = 0
        xs[unit.other, unit.offset] = 1
        ref, alt = (x, xs) if unit.stored_is_ref else (xs, x)
        return torch.stack([ref, alt]).to(device)

    def _predict(self, trainer, x, grad):
        y = trainer.forward_eval(x, grad=grad)
        if self.rc:
            xr = x.flip(-1)[:, [3, 2, 1, 0]]
            yr = trainer.forward_eval(xr, grad=grad).flip(-1)[:, self.strand_pair.to(y.device)]
            y = (y + yr) / 2
        return y.float()

    def unit_scores(self, unit, y):
        """Pair scores s (len(unit.pairs),) from predictions y (2, T, L) of [ref, alt]."""
        cs, sq, e75 = (t.to(y.device) for t in (self.clip_soft, self.sqrt, self.exp75))
        out = []
        for p in unit.pairs:
            bins = torch.as_tensor(p.bins, device=y.device)
            tissue_scores = []
            for ti in p.tissues:
                tix = torch.as_tensor(ti, device=y.device)
                sub = y.index_select(1, tix).index_select(2, bins).double()  # (2, t, b), float64
                u = readout_untransform(sub, cs[tix].double(), sq[tix], e75[tix]).sum(-1)  # (2, t)
                tissue_scores.append((torch.log2(u[1] + 1) - torch.log2(u[0] + 1)).mean())
            out.append(torch.stack(tissue_scores).mean())
        return torch.stack(out)

    def scores(self, trainer, units):
        """No-grad pair scores and their (aFC, weight) for ``units``."""
        s, afc, w = [], [], []
        with torch.no_grad():
            for u in units:
                s.append(self.unit_scores(u, self._predict(trainer, self._inputs(u, trainer.device), False)))
                afc += [p.afc for p in u.pairs]
                w += [p.weight for p in u.pairs]
        return torch.cat(s).double().cpu(), np.array(afc), np.array(w)

    def backward(self, trainer):
        """Sample units, accumulate grad_theta L into the parameters' .grad, and return (L, stats). The caller zeroes
        .grad before and collects it after."""
        units = self.sample()
        if self.scale is None:  # initialize r with a no-grad pass on this sample
            s0, _, _ = self.scores(trainer, units)
            self.scale = float(torch.sqrt((s0 ** 2).mean()))
        r = self.scale if self.scale > 0 else 1.0
        w_total = float(sum(p.weight for u in units for p in u.pairs))
        total, s_all, afc_all, w_all = 0.0, [], [], []
        for u in units:
            # forward and backward in eval mode, so checkpointed blocks recompute in eval mode
            with trainer.eval_mode():
                y = self._predict(trainer, self._inputs(u, trainer.device), True)
                s = self.unit_scores(u, y)
                sign = torch.tensor([math.copysign(1.0, p.afc) for p in u.pairs], device=s.device, dtype=s.dtype)
                w = torch.tensor([p.weight for p in u.pairs], device=s.device, dtype=s.dtype)
                loss = (w * torch.nn.functional.softplus(-self.k * (s / r) * sign)).sum() / w_total
                loss.backward()
            total += float(loss.detach())
            s_all.append(s.detach().double().cpu())
            afc_all += [p.afc for p in u.pairs]
            w_all += [p.weight for p in u.pairs]
        s = torch.cat(s_all).numpy()
        afc, w = np.array(afc_all), np.array(w_all)
        rms = float(np.sqrt(np.mean(s ** 2)))
        self.scale = self.scale_ema * self.scale + (1 - self.scale_ema) * rms
        from scipy.stats import spearmanr  # noqa: PLC0415

        self.stats = {
            "eqtl_pairs": len(s),
            "eqtl_units": len(units),
            "eqtl_scale_used": r,
            "eqtl_rms": rms,
            "eqtl_sign_agree": float(np.mean(np.sign(s) == np.sign(afc))),
            "eqtl_sign_agree_w": float(np.sum(w * (np.sign(s) == np.sign(afc))) / np.sum(w)),
            "eqtl_spearman": float(spearmanr(s, afc).statistic) if len(s) > 2 else float("nan"),
        }
        return total, self.stats
