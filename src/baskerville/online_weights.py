"""Online class-weight updates by validation-gradient alignment (Ren et al. 2018).

First order, with a finite-difference look-ahead (see the online-reweighting-prep
method design). Every ``every`` steps, before the training step on a batch:

1. g_val = grad_theta L_val on the next meta-validation batch (``trainer.val_objective``,
   i.e. L_pmn + meta_valid.dev_lambda * L_dev), normalized to a unit direction
   (optionally preconditioned by Adam's 1 / sqrt(exp_avg_sq)).
2. Two no-grad forwards of the training batch at theta +- eps * g, same dropout masks.
3. a[c, g] = d/dW of (L_train(theta + eps g, W) - L_train(theta - eps g, W)) / (2 eps):
   how much raising each class x group weight aligns the training step with the
   validation gradient. Only the loss is differentiated (W enters after the model).
4. W <- project(W * exp(eta * a / EMA(rms(a)))): clip to [lo, hi] with mean 1 over
   training bins per group (``loss_weights.project_weights``), written in place.

Precision: the finite-difference forwards run in ``fd_dtype``; "auto" (default) is
float32 when training uses bf16/fp16 autocast, because bf16 outputs (relative ulp
~4e-3) make y(theta + eps g) - y(theta - eps g) resolution-limited at medium size.
The step is ``eps`` (absolute) or ``eps_rel * ||theta||`` (recomputed each update).
Each update also checks the finite difference against the exact gradient: the FD
derivative of L_val along the direction must match g_val . direction (``check_tol``
relative; ``check_action`` "warn" or "abort"). The check probes along g_val's own
direction on the meta batch, so it is necessary, not sufficient, for an accurate
alignment on the training batch; with a bf16 g_val the ratio can drift. Keep
``check_action="warn"`` until it is calibrated at the model size used. Non-finite
updates are skipped.
``fd_scan = {rel, ref_rel, every_updates}`` logs, on every N-th update, the alignment
at several steps in fp32 and in the training precision (fd_scan.tsv), without
affecting training.

Use: ``params["train"]["loss_weights"]["hook"] = {"class":
"baskerville.online_weights:GradientAlignmentHook", "args": {...}}`` with a class
table and ``meta_valid``. eta = 0 leaves the weights (and training) unchanged.
"""

from __future__ import annotations

import math
import time
import warnings

import numpy as np
import torch

from baskerville import loss_weights

DTYPES = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def theta_norm(trainer) -> float:
    """||theta|| over the trainable parameters."""
    with torch.no_grad():
        return float(
            torch.sqrt(sum(p.float().pow(2).sum() for p in trainer.trainable_params()))
        )


class GradientAlignmentHook:
    def __init__(
        self,
        eta: float = 0.05,
        every: int = 10,
        eps: float = 1e-3,
        eps_rel: float | None = None,
        fd_dtype: str = "auto",
        fd_scan: dict | None = None,
        check: bool = True,
        check_tol: float = 0.2,
        check_action: str = "warn",
        warmup_steps: int = 0,
        lo: float = 0.2,
        hi: float = 5.0,
        ema: float = 0.9,
        precondition: bool = False,
        adam_eps: float = 1e-8,
        seed: int = 0,
        di: int = 0,
    ):
        if fd_dtype != "auto" and fd_dtype not in DTYPES:
            raise ValueError(f"fd_dtype must be 'auto' or one of {list(DTYPES)}")
        if check_action not in ("warn", "abort"):
            raise ValueError("check_action must be 'warn' or 'abort'")
        self.eta, self.every, self.eps, self.eps_rel = eta, every, eps, eps_rel
        self.fd_dtype, self.fd_scan = fd_dtype, fd_scan or None
        self.check, self.check_tol, self.check_action = check, check_tol, check_action
        self.warmup_steps, self.lo, self.hi = warmup_steps, lo, hi
        self.ema, self.precondition, self.adam_eps = ema, precondition, adam_eps
        self.seed, self.di = seed, di
        self.scale = None  # EMA of rms(a)
        self.updates = 0
        self.skipped = 0
        self._warned_moments = False

    def state_dict(self):
        return {"scale": self.scale, "updates": self.updates, "skipped": self.skipped}

    def load_state_dict(self, state):
        self.scale, self.updates = state["scale"], state["updates"]
        self.skipped = state.get("skipped", 0)

    # seeds: the val forward and the two FD forwards each get their own fixed seed per
    # step; +eps and -eps share one (identical dropout masks)
    def val_seed(self, step):
        return self.seed * 1_000_003 + step

    def fd_seed(self, step):
        return self.seed * 1_000_003 + step + 500_009

    def resolved_fd_dtype(self, trainer):
        if self.fd_dtype != "auto":
            return DTYPES[self.fd_dtype]
        return (
            torch.float32
            if trainer.mix_dtype in (torch.bfloat16, torch.float16)
            else trainer.mix_dtype
        )

    def val_direction(self, trainer, step, meta=None):
        """Unit direction of (preconditioned) grad_theta L_val on a meta batch.

        Returns (direction, |g_val|, L_val, g_val . direction, meta batch); the
        direction is None when the gradient is zero or not finite.
        """
        meta = trainer.next_meta_batch() if meta is None else meta
        params = trainer.trainable_params()
        for p in params:
            p.grad = None
        # forward and backward inside frozen_norm_stats: checkpointed blocks recompute
        # their forward during backward. backward (not autograd.grad) for reentrant
        # gradient checkpointing.
        with trainer.frozen_norm_stats():
            yv = trainer.forward(meta, rng_seed=self.val_seed(step), grad=True)
            l_val = trainer.val_objective(yv, meta)
            l_val.backward()
        grads = [
            torch.zeros_like(p) if p.grad is None else p.grad.detach().float().clone()
            for p in params
        ]
        for p in params:
            p.grad = None
        g_norm = float(torch.sqrt(sum((g * g).sum() for g in grads)))
        direction = grads
        if self.precondition:
            moments = trainer.optimizer_second_moments()
            if any(v is None for v in moments) and not self._warned_moments:
                warnings.warn(
                    "precondition=True but some exp_avg_sq are missing; those use plain gradients"
                )
                self._warned_moments = True
            direction = [
                g if v is None else g / (v.float().sqrt() + self.adam_eps)
                for g, v in zip(grads, moments)
            ]
        d_norm = float(torch.sqrt(sum((d * d).sum() for d in direction)))
        if not (math.isfinite(d_norm) and d_norm > 0):
            return None, g_norm, float(l_val.detach()), float("nan"), meta
        direction = [d / d_norm for d in direction]
        g_dot_d = float(sum((g * d).sum() for g, d in zip(grads, direction)))
        return direction, g_norm, float(l_val.detach()), g_dot_d, meta

    def step_size(self, trainer):
        """eps: absolute, or eps_rel x ||theta|| (recomputed at every update)."""
        if self.eps_rel is None:
            return self.eps
        return self.eps_rel * theta_norm(trainer)

    def alignment(self, trainer, batch, direction, step, weights, eps=None, dtype=None):
        """a = d/dW of the central difference of L_train along ``direction``."""
        eps = self.eps if eps is None else eps
        dtype = self.resolved_fd_dtype(trainer) if dtype is None else dtype
        seed = self.fd_seed(step)
        trainer.perturb_params(direction, eps)
        y_plus = trainer.forward(batch, rng_seed=seed, dtype=dtype).detach()
        trainer.restore_params()
        trainer.perturb_params(direction, -eps)
        y_minus = trainer.forward(batch, rng_seed=seed, dtype=dtype).detach()
        trainer.restore_params()
        W = weights.detach().clone().requires_grad_(True)
        diff = trainer.loss_from_pred(
            y_plus, batch, W, self.di, dtype=dtype
        ) - trainer.loss_from_pred(y_minus, batch, W, self.di, dtype=dtype)
        (a,) = torch.autograd.grad(diff / (2 * eps), W)
        return a

    def fd_check(self, trainer, meta, direction, step, eps, g_dot_d):
        """Ratio of the FD derivative of L_val along the direction to g_val . direction
        (exact); ~1 when the finite difference is resolved. Same dropout masks as the
        gradient."""
        dtype = self.resolved_fd_dtype(trainer)
        vals = []
        for sign in (1, -1):
            trainer.perturb_params(direction, sign * eps)
            with torch.no_grad():
                y = trainer.forward(meta, rng_seed=self.val_seed(step), dtype=dtype)
                vals.append(float(trainer.val_objective(y, meta, dtype=dtype)))
            trainer.restore_params()
        fd = (vals[0] - vals[1]) / (2 * eps)
        ratio = fd / g_dot_d if g_dot_d else float("nan")
        if not (abs(ratio - 1) <= self.check_tol):
            msg = (
                f"online weights, step {step}: FD derivative of L_val {fd:.4g} vs exact "
                f"{g_dot_d:.4g} (ratio {ratio:.3g}); the finite difference isn't resolved "
                "(fd_dtype / eps / eps_rel)"
            )
            if self.check_action == "abort":
                raise RuntimeError(msg)
            warnings.warn(msg)
        return ratio

    def run_fd_scan(self, trainer, batch, direction, step, W):
        """Diagnostic: the alignment in fp32 (autocast off) at each ref_rel and in the
        training precision at each rel, on the same batch and direction; logged to
        fd_scan.tsv with correlation and sign agreement vs the first fp32 reference.
        Weights, parameters and RNG are left as they were."""
        norm = theta_norm(trainer)
        runs = []
        for rel in self.fd_scan.get("ref_rel", [1e-5, 1e-4]):
            runs.append(
                (
                    "float32",
                    rel,
                    self.alignment(
                        trainer, batch, direction, step, W, rel * norm, torch.float32
                    ),
                )
            )
        train_dtype = trainer.mix_dtype
        precision = str(train_dtype).replace("torch.", "")
        for rel in self.fd_scan.get("rel", [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]):
            runs.append(
                (
                    precision,
                    rel,
                    self.alignment(
                        trainer, batch, direction, step, W, rel * norm, train_dtype
                    ),
                )
            )
        ref = runs[0][2].flatten().double()
        for kind, rel, a in runs:
            x = a.flatten().double()
            ok = x.std() > 0 and ref.std() > 0
            corr = (
                float(torch.corrcoef(torch.stack([x, ref]))[0, 1])
                if ok
                else float("nan")
            )
            row = {
                "update": self.updates,
                "step": step,
                "precision": kind,
                "rel": rel,
                "eps": rel * norm,
                "theta_norm": norm,
                "corr_vs_ref": corr,
                "sign_agree_vs_ref": float(
                    (torch.sign(x) == torch.sign(ref)).double().mean()
                ),
            }
            row.update(
                {
                    f"a[{c},{g}]": float(a[c, g])
                    for c in range(a.shape[0])
                    for g in range(a.shape[1])
                }
            )
            trainer.log_hook_update(row, "fd_scan.tsv")

    def before_step(self, trainer, batch, di):
        step = trainer._step
        if di != self.di or step < self.warmup_steps or step % self.every:
            return
        t0 = time.time()
        W = trainer.class_weights[self.di]
        direction, g_norm, l_val, g_dot_d, meta = self.val_direction(trainer, step)
        eps = self.step_size(trainer)
        a = ratio = None
        if direction is not None:
            a = self.alignment(trainer, batch, direction, step, W, eps)
            if self.check:
                ratio = self.fd_check(trainer, meta, direction, step, eps, g_dot_d)
            if (
                self.fd_scan
                and self.updates % int(self.fd_scan.get("every_updates", 1)) == 0
            ):
                self.run_fd_scan(trainer, batch, direction, step, W)
        rms = float(a.pow(2).mean().sqrt()) if a is not None else float("nan")
        skipped = a is None or not torch.isfinite(a).all() or not math.isfinite(rms)
        if skipped:
            self.skipped += 1
            warnings.warn(
                f"online weights, step {step}: non-finite or zero gradient/alignment; update skipped"
            )
        else:
            self.scale = (
                rms
                if self.scale is None
                else self.ema * self.scale + (1 - self.ema) * rms
            )
            if self.eta != 0 and self.scale > 0:
                new = W * torch.exp(self.eta * a / self.scale)
                new = loss_weights.project_weights(
                    new, trainer.class_bin_counts[self.di], self.lo, self.hi
                )
                with torch.no_grad():
                    W.copy_(new)
        self.updates += 1
        row = {
            "step": step,
            "skipped": int(skipped),
            "L_val": l_val,
            "g_val_norm": g_norm,
            "eps": eps,
            "fd_check_ratio": float("nan") if ratio is None else ratio,
            "a_rms": rms,
            "seconds": round(time.time() - t0, 4),
        }
        row.update(
            {
                f"w[{c},{g}]": float(W[c, g])
                for c in range(W.shape[0])
                for g in range(W.shape[1])
            }
        )
        if a is not None:
            row.update(
                {
                    f"a[{c},{g}]": float(a[c, g])
                    for c in range(a.shape[0])
                    for g in range(a.shape[1])
                }
            )
        else:
            row.update(
                {
                    f"a[{c},{g}]": float("nan")
                    for c in range(W.shape[0])
                    for g in range(W.shape[1])
                }
            )
        trainer.log_hook_update(row)


class WindowAlignmentHook:
    """Online per-window (sample) weights by alignment with a cached steering direction.

    Every training step on dataset ``di`` (from ``warmup_steps``, every ``every`` steps):

    1. Direction (cached): at the first step of each epoch and then every
       ``refresh_every`` steps, for each steering part p in ``steer`` (currently
       "coverage": the trainer's ``val_objective`` on meta-validation batches, i.e.
       L_pmn + meta_valid.dev_lambda * L_dev), g_p = grad_theta of the part averaged
       over ``direction_batches`` meta batches; "eqtl": the chr10 eQTL soft-sign loss
       of eqtl_steer.EqtlSoftSign, built from ``eqtl`` = its arguments), u_p = g_p / |g_p|; the direction is
       sum_p steer[p] * u_p, normalized to unit length. Refreshing at epoch starts
       keeps a resumed run (checkpoints are written at epoch ends) identical to an
       uninterrupted one.
    2. Two no-grad forwards of the training batch at theta +- eps * direction, same
       dropout masks, in ``fd_dtype`` ("auto": float32 under bf16/fp16 autocast).
    3. a_i = d/dw_i of (L_train(theta + eps d) - L_train(theta - eps d)) / (2 eps) for
       each window i in the batch (w = the per-window weight vector, indexed by
       ``seq_index``): how much raising the window's weight aligns the training step
       with the steering direction (Ren et al. 2018, first order).
    4. w_i <- w_i * exp(eta * a_i / EMA(rms(a))) for the batch windows, then the whole
       vector is projected onto {lo <= w <= hi, mean 1 over the training windows}
       (``loss_weights.project_weights``) and written in place into
       ``trainer.sample_weights[di]`` (created as ones if the run has no sample
       weights), so it is saved and restored with the checkpoint.

    Step: ``eps_rel`` x ||theta|| (relative, recomputed each update; default 1e-4), or
    the absolute ``eps`` with ``eps_rel=None``. At each refresh step, with ``check``, the
    FD derivative of the training-batch loss along the direction (the sum the
    per-window a_i make up) is compared with the exact d . grad L_train on the same
    batch and dropout masks. The error |FD - exact| is judged relative to
    |grad L_train| (the largest directional derivative), so a direction nearly
    orthogonal to the training gradient (small exact value, ratio ill-defined) is not
    flagged; above ``check_tol`` the step is not resolved (``check_action`` "warn",
    the default for real runs, or "abort"). Both the ratio and the normalised error are
    logged.

    Logs (out_dir): ``window_weights.tsv`` one row per step (alignment and weight
    statistics; ``fd_check_ratio`` on refresh steps); ``window_steer.tsv`` one row per
    direction refresh (per part: loss, gradient norm; cosine between parts); and
    ``window_weights_e<epoch>.tsv.gz`` (chrom, start, end, weight of every training
    window) at each epoch end. eta = 0 leaves the weights and training unchanged.
    Static ``sample_weights`` are the starting point; values outside [lo, hi] are
    clipped by the first projection (with a warning).

    Cost: every step +2 no-grad forwards of the batch in ``fd_dtype`` (float32 by
    default under bf16 training, without TF32, so each costs several bf16 forwards);
    every refresh +``direction_batches`` forward+backward passes on meta batches, the
    eQTL part's passes (2 float32 forwards and a backward per sampled variant) and 1
    forward+backward for the check. Resume is exact for the hook's own state; dropout
    masks after a resume match an uninterrupted run because the trainer checkpoints the
    RNG states.

    Use: ``params["train"]["loss_weights"] = {"meta_valid": {...}, "hook": {"class":
    "baskerville.online_weights:WindowAlignmentHook", "args": {...}}}``.
    """

    PARTS = ("coverage", "eqtl")

    def __init__(
        self,
        eta: float = 0.05,
        every: int = 1,
        refresh_every: int = 100,
        direction_batches: int = 4,
        steer: dict | None = None,
        eps: float | None = None,
        eps_rel: float = 1e-4,
        fd_dtype: str = "auto",
        check: bool = True,
        check_tol: float = 0.05,
        check_action: str = "warn",
        warmup_steps: int = 0,
        lo: float = 0.2,
        hi: float = 5.0,
        ema: float = 0.9,
        seed: int = 0,
        di: int = 0,
        eqtl: dict | None = None,
    ):
        steer = {"coverage": 1.0} if steer is None else dict(steer)
        if steer.get("eqtl", 0) > 0 and not eqtl:
            raise ValueError('steer part "eqtl" needs eqtl = {variants, genes_bed, ...}')
        unknown = set(steer) - set(self.PARTS)
        if unknown:
            raise ValueError(f"steer parts {sorted(unknown)} not supported (have {self.PARTS})")
        if not steer or any(v < 0 for v in steer.values()) or sum(steer.values()) <= 0:
            raise ValueError("steer needs non-negative part weights with a positive sum")
        if fd_dtype != "auto" and fd_dtype not in DTYPES:
            raise ValueError(f"fd_dtype must be 'auto' or one of {list(DTYPES)}")
        if check_action not in ("warn", "abort"):
            raise ValueError("check_action must be 'warn' or 'abort'")
        if refresh_every < 1 or direction_batches < 1 or every < 1:
            raise ValueError("every, refresh_every and direction_batches must be >= 1")
        if not 0 < lo <= 1.0 <= hi:
            raise ValueError(
                "WindowAlignmentHook needs 0 < lo <= 1 <= hi (a weight at 0 could never recover)"
            )
        if not 0 <= ema < 1:
            raise ValueError("ema must be in [0, 1)")
        if eps_rel is not None and eps_rel <= 0:
            raise ValueError("eps_rel must be > 0 (or None with an absolute eps)")
        if eps_rel is None and (eps is None or eps <= 0):
            raise ValueError("set eps_rel > 0 (relative step) or eps_rel=None with an absolute eps > 0")
        self.eta, self.every, self.refresh_every = eta, every, refresh_every
        self.direction_batches, self.steer = direction_batches, steer
        self.eps, self.eps_rel, self.fd_dtype = eps, eps_rel, fd_dtype
        self.check, self.check_tol, self.check_action = check, check_tol, check_action
        self.warmup_steps, self.lo, self.hi, self.ema = warmup_steps, lo, hi, ema
        self.seed, self.di = seed, di
        self.eqtl_config, self.eqtl, self._eqtl_state = (eqtl or None), None, None
        self.scale = None  # EMA of rms(a)
        self.updates = self.skipped = self.refreshes = 0
        # not saved: recomputed at the first step after a (re)start (an epoch start)
        self.direction = None
        self._direction_step = None
        self._epoch_of_direction = None
        self._train_mask = None
        self._checked_static = False

    # -- state ---------------------------------------------------------------------

    def state_dict(self):
        state = {
            "scale": self.scale,
            "updates": self.updates,
            "skipped": self.skipped,
            "refreshes": self.refreshes,
        }
        if self.eqtl is not None:
            state["eqtl"] = self.eqtl.state_dict()
        elif self._eqtl_state is not None:
            state["eqtl"] = self._eqtl_state
        return state

    def load_state_dict(self, state):
        self.scale, self.updates = state["scale"], state["updates"]
        self.skipped, self.refreshes = state.get("skipped", 0), state.get("refreshes", 0)
        self._eqtl_state = state.get("eqtl")
        if self.eqtl is not None and self._eqtl_state is not None:
            self.eqtl.load_state_dict(self._eqtl_state)
        self.direction = None

    def _eqtl(self, trainer):
        """The eQTL soft-sign objective, built on first use from ``eqtl`` (eqtl_steer.EqtlSoftSign
        arguments; windows from the trainer's meta-validation dataset)."""
        if self.eqtl is None:
            from baskerville.eqtl_steer import EqtlSoftSign  # noqa: PLC0415

            if getattr(trainer, "meta_data", None) is None:
                raise ValueError("eQTL steering needs loss_weights.meta_valid (the valid-split dataset)")
            cfg = dict(self.eqtl_config)
            cfg.setdefault("seed", self.seed)
            self.eqtl = EqtlSoftSign(trainer.meta_data, **cfg)
            if self._eqtl_state is not None:
                self.eqtl.load_state_dict(self._eqtl_state)
            print(f"eQTL steering: {self.eqtl.counts}")
            trainer.log_hook_update({"step": trainer._step, **self.eqtl.counts}, "window_eqtl_pairs.tsv")
        return self.eqtl

    def on_train_start(self, trainer):
        self._weights(trainer)

    # -- helpers -------------------------------------------------------------------

    def _weights(self, trainer):
        """The per-window weight vector (created as ones over sequences.bed rows)."""
        di = self.di
        if getattr(trainer, "loss", "poisson_mn") != "poisson_mn":
            raise ValueError(f"loss weights need the poisson_mn loss, not {trainer.loss}")
        if trainer.sample_weights[di] is not None and not self._checked_static:
            w = trainer.sample_weights[di][torch.as_tensor(trainer.train_data[di].seq_indexes)]
            out = int(((w < self.lo) | (w > self.hi)).sum())
            if out:
                warnings.warn(
                    f"window weights: {out} static sample weights lie outside [{self.lo}, {self.hi}] "
                    "and will be clipped by the first projection"
                )
        self._checked_static = True
        if trainer.sample_weights[di] is None:
            ds = trainer.train_data[di]
            if ds.seq_indexes is None:
                raise ValueError("WindowAlignmentHook needs sequences.bed (seq_index)")
            trainer.sample_weights[di] = torch.ones(
                len(ds.seqs_bed), dtype=torch.float32, device=trainer.device
            )
        return trainer.sample_weights[di]

    def _mask(self, trainer):
        """1 on training windows (the projection's mean-1 rows), 0 elsewhere."""
        if self._train_mask is None:
            ds = trainer.train_data[self.di]
            m = np.zeros(len(ds.seqs_bed))
            m[ds.seq_indexes] = 1.0
            self._train_mask = m
        return self._train_mask

    def resolved_fd_dtype(self, trainer):
        if self.fd_dtype != "auto":
            return DTYPES[self.fd_dtype]
        return (
            torch.float32
            if trainer.mix_dtype in (torch.bfloat16, torch.float16)
            else trainer.mix_dtype
        )

    def val_seed(self, step, k=0):
        return self.seed * 1_000_003 + step * 64 + k

    def fd_seed(self, step):
        return self.seed * 1_000_003 + step * 64 + 63

    def step_size(self, trainer):
        """eps_rel x ||theta|| when eps_rel is set (relative wins, as in
        GradientAlignmentHook), else the absolute eps."""
        if self.eps_rel is not None:
            return self.eps_rel * theta_norm(trainer)
        return self.eps

    def part_gradient(self, trainer, part, step):
        """(unit gradient, |gradient|, mean loss, meta batches) of one steering part:
        coverage averaged over ``direction_batches`` meta batches; eqtl over the
        objective's sampled pairs (eqtl_steer.EqtlSoftSign.backward)."""
        params = trainer.trainable_params()
        if part == "eqtl":
            for p in params:
                p.grad = None
            loss, _ = self._eqtl(trainer).backward(trainer)
            grads = [
                torch.zeros_like(p, dtype=torch.float32) if p.grad is None else p.grad.detach().float().clone()
                for p in params
            ]
            for p in params:
                p.grad = None
            norm = float(torch.sqrt(sum((g * g).sum() for g in grads)))
            if not (math.isfinite(norm) and norm > 0):
                return None, norm, loss, []
            return [g / norm for g in grads], norm, loss, []
        total = [torch.zeros_like(p, dtype=torch.float32) for p in params]
        losses, metas = [], []
        for k in range(self.direction_batches):
            meta = trainer.next_meta_batch()
            for p in params:
                p.grad = None
            with trainer.frozen_norm_stats():
                y = trainer.forward(meta, rng_seed=self.val_seed(step, k), grad=True)
                loss = trainer.val_objective(y, meta) / self.direction_batches
                loss.backward()
            for t, p in zip(total, params):
                if p.grad is not None:
                    t.add_(p.grad.detach().float())
            losses.append(float(loss.detach()) * self.direction_batches)
            metas.append(meta)
        for p in params:
            p.grad = None
        norm = float(torch.sqrt(sum((g * g).sum() for g in total)))
        if not (math.isfinite(norm) and norm > 0):
            return None, norm, float(np.mean(losses)), metas
        return [g / norm for g in total], norm, float(np.mean(losses)), metas

    def refresh(self, trainer, step):
        """Recompute the cached direction; logs one window_steer.tsv row."""
        t0 = time.time()
        row = {"step": step, "epoch": trainer._epoch}
        units, metas = {}, {}
        for part in self.steer:
            u, norm, loss, m = self.part_gradient(trainer, part, step)
            row[f"L_{part}"], row[f"g_{part}_norm"] = loss, norm
            units[part], metas[part] = u, m
        parts = list(units)
        for i, a in enumerate(parts):
            for b in parts[i + 1 :]:
                if units[a] is not None and units[b] is not None:
                    row[f"cos_{a}_{b}"] = float(
                        sum((x * y).sum() for x, y in zip(units[a], units[b]))
                    )
        usable = [p for p in parts if units[p] is not None and self.steer[p] > 0]
        direction = None
        if usable:
            mix = [
                sum(self.steer[p] * units[p][j] for p in usable)
                for j in range(len(units[usable[0]]))
            ]
            norm = float(torch.sqrt(sum((d * d).sum() for d in mix)))
            if math.isfinite(norm) and norm > 0:
                direction = [d / norm for d in mix]
        self.direction = direction
        self._direction_step, self._epoch_of_direction = step, trainer._epoch
        self.refreshes += 1
        row["usable_parts"] = ",".join(usable)
        missing = [p for p in parts if self.steer[p] > 0 and p not in usable]
        row["missing_parts"] = ",".join(missing)
        if missing:
            msg = (
                f"window weights, step {step}: steering part(s) {missing} gave no usable gradient; "
                f"this refresh steers on {usable or 'nothing'} only"
            )
            print(f"WARNING: {msg}")
            warnings.warn(msg)
        if self.eqtl is not None and "eqtl" in self.steer:
            row.update(self.eqtl.stats)
        row["seconds"] = round(time.time() - t0, 4)
        trainer.log_hook_update(row, "window_steer.tsv")

    def check_ratio(self, trainer, batch, direction, step, eps, fd):
        """FD derivative of the training-batch loss along ``direction`` (``fd``, from the
        alignment forwards) / the exact d . grad L_train on the same batch, dropout masks
        and precision: the sum the per-window alignments make up, so ~1 means they are
        resolved. Warns or aborts outside 1 +- check_tol."""
        dtype = self.resolved_fd_dtype(trainer)
        params = trainer.trainable_params()
        for p in params:
            p.grad = None
        with trainer.frozen_norm_stats():
            y = trainer.forward(batch, rng_seed=self.fd_seed(step), grad=True, dtype=dtype)
            trainer.loss_from_pred(y, batch, di=self.di, dtype=dtype).backward()
        grads = [p.grad.detach().float() for p in params if p.grad is not None]
        exact = float(
            sum(
                (p.grad.detach().float() * d).sum()
                for p, d in zip(params, direction)
                if p.grad is not None
            )
        )
        g_norm = float(torch.sqrt(sum((g * g).sum() for g in grads)))
        for p in params:
            p.grad = None
        ratio = fd / exact if exact else float("nan")
        err = abs(fd - exact) / g_norm if g_norm > 0 else float("nan")
        if not (err <= self.check_tol):
            msg = (
                f"window weights, step {step}: FD derivative of the training loss {fd:.4g} vs exact "
                f"{exact:.4g} (|error| / |grad L_train| = {err:.3g}, ratio {ratio:.3g}); the finite "
                "difference isn't resolved (fd_dtype / eps_rel)"
            )
            if self.check_action == "abort":
                raise RuntimeError(msg)
            warnings.warn(msg)
        return ratio, err

    def alignment(self, trainer, batch, direction, step, eps=None, dtype=None, return_fd=False):
        """(a for the batch windows, their seq_index): d/dw_i of the central
        difference of L_train along ``direction``; with ``return_fd`` also the central
        difference of L_train itself (for the check)."""
        eps = self.step_size(trainer) if eps is None else eps
        dtype = self.resolved_fd_dtype(trainer) if dtype is None else dtype
        seed = self.fd_seed(step)
        trainer.perturb_params(direction, eps)
        y_plus = trainer.forward(batch, rng_seed=seed, dtype=dtype).detach()
        trainer.restore_params()
        trainer.perturb_params(direction, -eps)
        y_minus = trainer.forward(batch, rng_seed=seed, dtype=dtype).detach()
        trainer.restore_params()
        w = self._weights(trainer).detach().clone().requires_grad_(True)
        diff = (
            trainer.loss_from_pred(y_plus, batch, di=self.di, dtype=dtype, sample_weights=w)
            - trainer.loss_from_pred(y_minus, batch, di=self.di, dtype=dtype, sample_weights=w)
        ) / (2 * eps)
        (grad,) = torch.autograd.grad(diff, w)
        idx = trainer.to_device(batch).seq_index.long()
        # a window appearing twice in a batch gets its summed alignment once
        uniq = torch.unique(idx)
        if return_fd:
            return grad[uniq], uniq, float(diff.detach())
        return grad[uniq], uniq

    # -- hook entry points ---------------------------------------------------------

    def before_step(self, trainer, batch, di):
        step = trainer._step
        if di != self.di or step < self.warmup_steps or step % self.every:
            return
        t0 = time.time()
        W = self._weights(trainer)
        # refresh at each epoch start and every refresh_every steps (also when the last
        # refresh found no usable direction: retried on that schedule, not every step)
        stale = (
            self._direction_step is None
            or self._epoch_of_direction != trainer._epoch
            or step - self._direction_step >= self.refresh_every
        )
        if stale:
            self.refresh(trainer, step)
        a = idx = None
        ratio = check_err = float("nan")
        eps = self.step_size(trainer)
        if self.direction is not None:
            a, idx, fd = self.alignment(trainer, batch, self.direction, step, eps, return_fd=True)
            if stale and self.check:
                ratio, check_err = self.check_ratio(trainer, batch, self.direction, step, eps, fd)
        rms = float(a.pow(2).mean().sqrt()) if a is not None else float("nan")
        skipped = a is None or not torch.isfinite(a).all() or not math.isfinite(rms)
        if skipped:
            self.skipped += 1
            warnings.warn(
                f"window weights, step {step}: no direction or non-finite alignment; skipped"
            )
        else:
            self.scale = (
                rms if self.scale is None else self.ema * self.scale + (1 - self.ema) * rms
            )
            if self.eta != 0 and self.scale > 0:
                new = W.detach().clone()
                new[idx] = new[idx] * torch.exp(self.eta * a / self.scale)
                proj = loss_weights.project_weights(
                    new[:, None], self._mask(trainer), self.lo, self.hi
                )
                proj = torch.as_tensor(proj[:, 0], dtype=W.dtype, device=W.device)
                train = torch.as_tensor(self._mask(trainer), device=W.device) > 0
                with torch.no_grad():
                    W[train] = proj[train]  # windows outside training stay as they were
            self.updates += 1
        mask = torch.as_tensor(self._mask(trainer), device=W.device) > 0
        wt = W[mask].double()
        row = {
            "step": step,
            "epoch": trainer._epoch,
            "refreshed": int(stale),
            "skipped": int(skipped),
            "eps": eps,
            "fd_check_ratio": ratio,
            "fd_check_err": check_err,
            "n_windows": 0 if idx is None else len(idx),
            "a_mean": float("nan") if a is None else float(a.mean()),
            "a_rms": rms,
            "a_scale": float("nan") if self.scale is None else self.scale,
            "w_batch": "" if idx is None else ",".join(f"{float(W[i]):.4g}" for i in idx),
            "w_min": float(wt.min()),
            "w_max": float(wt.max()),
            "w_sd": float(wt.std()),
            "w_eff_frac": float(wt.mean() ** 2 / (wt * wt).mean()),
            "seconds": round(time.time() - t0, 4),
        }
        trainer.log_hook_update(row, "window_weights.tsv")

    def on_epoch_end(self, trainer, epoch):
        ds = trainer.train_data[self.di]
        W = self._weights(trainer).detach().cpu().numpy()
        rows = ds.seqs_bed.iloc[ds.seq_indexes][["chrom", "start", "end"]].copy()
        rows["weight"] = W[ds.seq_indexes]
        rows.to_csv(
            f"{trainer.out_dir}/window_weights_e{epoch}.tsv.gz", sep="\t", index=False
        )
