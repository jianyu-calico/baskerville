#!/usr/bin/env python
"""hound_score_bins: offline per-bin scores of training outputs (baskerville.per_bin_scoring).

Subcommands (run as ``python -m baskerville.scripts.hound_score_bins <cmd> ...``):

  directions  trunk gradients of the held-out targets (qmap proj on the RNA groups, RNA
              deviation loss) and of the validation tree loss u on two disjoint halves
              A / B of the validation fold; writes directions.pt (raw and projected),
              halves.tsv, noise.tsv, meta.json
  score       per-bin scores of the training windows for every projected target
              direction, one part folder per --part_size windows (resumable)
  fdcheck     finite-difference checks on a few training windows: eval-mode
              determinism, sum_i s_i vs g . v for several eps_rel, agreement of the
              128 bp scores across eps_rel

Only the training folds are scored and only the validation fold enters the directions;
the test fold is never opened (checked).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

from baskerville import dataset, loss_weights, per_bin_scoring as PB, region_steering as RS
from baskerville import seqnn
from baskerville.dataset import compute_fold_splits
from baskerville.lightning import science
from baskerville.types import BatchData

CLASSES = ["lowmap", "gene_var", "gene_const", "ccre_var", "ccre_const", "background"]
TARGETS = ("qmap", "deviation")


def common(parser):
    parser.add_argument("params_file")
    parser.add_argument("model_file")
    parser.add_argument("data_dir", help="hg38 data directory")
    parser.add_argument("-o", "--out_dir", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--cross", type=int, default=0)
    parser.add_argument("--steer_params", required=True,
                        help="a region-steering deviation params JSON (deviation calibration)")
    parser.add_argument("--bin_classes", required=True, help="bin6 class BED")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("directions")
    common(d)
    d.add_argument("--max_windows", type=int, default=0,
                   help="windows per half (0 = all), first ones in genomic order")
    s = sub.add_parser("score")
    common(s)
    s.add_argument("--directions", required=True)
    s.add_argument("--eps_rel", type=float, default=1e-3)
    s.add_argument("--jvp", choices=("fd", "fwd"), default="fd",
                   help="fd: central finite difference; fwd: forward-mode AD (exact)")
    s.add_argument("--part_size", type=int, default=256)
    s.add_argument("--parts", default="all", help="'all' or 'i:j' (part numbers)")
    s.add_argument("--windows", default=None,
                   help="optional file of training-dataset indexes to score (a subset)")
    s.add_argument("--max_seconds", type=float, default=0,
                   help="stop cleanly after the part that passes this wall time")
    n = sub.add_parser("nulls")
    common(n)
    n.add_argument("--directions", required=True, help="the main directions.pt (its u_A, v norms)")
    n.add_argument("--seeds", default="1,2", help="Gaussian null seeds")
    n.add_argument("--perm_seed", type=int, default=7,
                   help="seed of the RNA group shuffle for the permuted deviation target (-1: none)")
    f = sub.add_parser("fdcheck")
    common(f)
    f.add_argument("--directions", required=True)
    f.add_argument("--eps_rel", default="1e-4,3e-4,1e-3,3e-3,1e-2")
    f.add_argument("--n_windows", type=int, default=4)
    f.add_argument("--try_fwd", action="store_true",
                   help="also try forward-mode AD and compare it with the finite differences")
    return ap.parse_args(argv)


# -- setup ----------------------------------------------------------------------------


def load(args):
    args.triton_f32 = PB.strict_fp32()
    print(f"TRITON_F32_DEFAULT={args.triton_f32}", flush=True)
    with open(args.params_file) as fh:
        params = json.load(fh)
    p = params["train"]
    if p.get("loss_weights") or p.get("region_steering") or p.get("deviation_loss"):
        raise ValueError("hound_score_bins scores the unweighted tree loss only (uniform run)")
    if p.get("loss", "").lower() != "poisson_tree":
        raise ValueError("hound_score_bins is written for the poisson_tree loss")
    with open(args.steer_params) as fh:
        steer = json.load(fh)["train"]["region_steering"]
    nn = seqnn.SeqNN(dict(params["model"], verbose=False))
    nn.restore(args.model_file)
    model = nn.model.to(args.device).float().eval()
    for m in model.modules():
        if m.training:
            raise RuntimeError("model not fully in eval mode")
    fp = PB.FlatParams(RS.trunk_parameters(model))
    fp.names = [n for n, q in model.named_parameters()
                if n.startswith("trunk.") and q.requires_grad]
    return params, p, steer, model, fp


def jvp_for(args, model, fp):
    if getattr(args, "jvp", "fd") == "fd":
        return None
    return lambda x, v: PB.fwd_jvp(model, fp.names, fp, x, v)


def model_fn_for(model):
    return lambda x: model(x, 0).coverage


def split_check(args, ds_list) -> dict:
    n = len([f for f in os.listdir(os.path.join(args.data_dir, "examples"))
             if f.startswith("fold") and f.endswith(".zarr")])
    s = compute_fold_splits(n, args.fold, args.cross)
    test = f"fold{s['test']}.zarr"
    for ds in ds_list:
        names = [os.path.basename(z.rstrip("/")) for z in ds.zarr_files]
        if test in names:
            raise ValueError(f"the test fold {test} must not be opened ({ds.split_label})")
    return s


def train_dataset(args):
    cmap = loss_weights.RegionClassMap.unit_map(args.bin_classes, CLASSES)
    return dataset.SeqDataset(args.data_dir, split_label="train", mode="eval",
                              class_map=cmap, fold=args.fold, cross=args.cross)


def steer_config(steer, target):
    cfg = {"target": target, "rna_groups": steer.get("rna_groups", list(RS.SteeringConfig.rna_groups)),
           "deviation": steer.get("deviation", {})}
    cfg["deviation"] = {k: v for k, v in cfg["deviation"].items()
                        if k not in ("bin_classes", "unit_classes")}
    return RS.SteeringConfig.from_dict(cfg)


def window_table(ds, idx):
    rows = ds.seqs_bed.iloc[ds.seq_indexes[idx]]
    return pd.DataFrame({"index": idx, "chrom": rows.chrom.to_numpy(),
                         "start": rows.start.to_numpy(), "end": rows.end.to_numpy()})


def batches(ds, idx, bs, device, labels=False):
    for i in range(0, len(idx), bs):
        bd = BatchData.collate([ds[int(j)] for j in idx[i:i + bs]])
        x = bd.sequence.to(device).float()
        y = bd.coverage_targets.to(device).float()
        extra = None
        if labels:
            extra = bd.bin_labels.to(device)
        elif bd.unit_mask is not None:
            extra = bd.unit_mask.to(device)
        yield x, y, extra


# -- directions -------------------------------------------------------------------------


def cmd_directions(args):
    params, p, steer, model, fp = load(args)
    dev = steer.get("deviation", {})
    units = loss_weights.RegionClassMap.unit_map(
        args.bin_classes, dev.get("unit_classes", ["gene_var", "gene_const"]))
    valid = dataset.SeqDataset(args.data_dir, split_label="valid", mode="eval",
                               unit_map=units, fold=args.fold, cross=args.cross)
    RS.check_valid_fold(valid)
    train = dataset.SeqDataset(args.data_dir, split_label="train", mode="eval",
                               fold=args.fold, cross=args.cross)
    split_check(args, [valid, train])
    rows = valid.seqs_bed.iloc[valid.seq_indexes]
    a, b = PB.split_halves(rows.chrom.to_numpy(), rows.start.to_numpy(), rows.end.to_numpy())
    tree = PB.restricted_tree_loss(p).to(args.device)
    # targets built on the training dataset's targets / histograms, as region steering
    targets = {t: RS.build_target(steer_config(steer, t), train, p, args.device, tree)[0]
               for t in TARGETS}
    os.makedirs(args.out_dir, exist_ok=True)
    out = {"raw": {}, "projected": {}, "windows": {}}
    noise_rows, meta = [], {"model_file": args.model_file, "halves": {}}
    for half, idx in (("A", a), ("B", b)):
        order = idx[np.lexsort((rows.start.to_numpy()[idx], rows.chrom.to_numpy()[idx]))]
        if args.max_windows:
            order = order[: args.max_windows]
        t0 = time.time()
        raw, log, n = PB.compute_directions(
            model_fn_for(model), fp, batches(valid, order, args.batch_size, args.device),
            targets, tree)
        proj = PB.project_directions(raw, TARGETS)
        for k in raw:
            out["raw"][(k, half)] = raw[k].cpu()
        for k in TARGETS:
            out["projected"][(k, half)] = proj[k].cpu()
        out["windows"][half] = order
        for r in log:
            noise_rows.append(dict(r, half=half))
        meta["halves"][half] = {
            "windows": int(n), "seconds": time.time() - t0,
            "chroms": sorted(set(rows.chrom.to_numpy()[order])),
            "cos_raw_u": {k: RS.cosine(raw[k], raw["u"]) for k in TARGETS},
            "norm": {k: float(raw[k].norm()) for k in raw},
            "norm_projected": {k: float(proj[k].norm()) for k in TARGETS},
        }
        print(f"half {half}: {n} windows, {time.time() - t0:.0f} s", flush=True)
    meta["cos_A_B"] = {
        f"{k}_{kind}": RS.cosine(out[kind][(k, "A")], out[kind][(k, "B")])
        for kind in ("raw", "projected") for k in TARGETS
    }
    meta["cos_A_B"]["u_raw"] = RS.cosine(out["raw"][("u", "A")], out["raw"][("u", "B")])
    meta["theta_trunk_norm"] = float(fp.flat().norm())
    meta["trunk_parameters"] = int(sum(fp.sizes))
    torch.save(out, f"{args.out_dir}/directions.pt")
    pd.concat([window_table(valid, out["windows"][h]).assign(half=h) for h in ("A", "B")]).to_csv(
        f"{args.out_dir}/halves.tsv", sep="\t", index=False)
    pd.DataFrame(noise_rows).to_csv(f"{args.out_dir}/noise.tsv", sep="\t", index=False)
    with open(f"{args.out_dir}/meta.json", "w") as fh:
        json.dump(meta, fh, indent=1, default=str)
    print(json.dumps(meta["cos_A_B"], indent=1))


def cmd_nulls(args):
    """Null directions for read-out 1 (lead, 2026-12-13): Gaussian vectors with the
    norm of v_deviation_A and u_A projected out; and the deviation target with RNA
    track-to-group labels shuffled, its gradient on half A, u_A projected out.
    Written as directions.pt-style {"projected": {(name, "A"): v}}."""
    import types  # noqa: PLC0415

    params, p, steer, model, fp = load(args)
    main = torch.load(args.directions, map_location="cpu", weights_only=False)
    u = main["raw"][("u", "A")].to(args.device)
    norm = float(main["projected"][("deviation", "A")].norm())
    out = {"projected": {}, "raw": {}, "windows": {}}
    meta = {"directions": args.directions, "norm": norm}
    for sd in map(int, args.seeds.split(",")):
        v = PB.null_direction(sum(fp.sizes), sd, norm, u)
        out["projected"][(f"null{sd}", "A")] = v.cpu()
        meta[f"null{sd}_cos_u"] = RS.cosine(v, u)
    if args.perm_seed >= 0:
        dev = steer.get("deviation", {})
        units = loss_weights.RegionClassMap.unit_map(
            args.bin_classes, dev.get("unit_classes", ["gene_var", "gene_const"]))
        valid = dataset.SeqDataset(args.data_dir, split_label="valid", mode="eval",
                                   unit_map=units, fold=args.fold, cross=args.cross)
        RS.check_valid_fold(valid)
        train = dataset.SeqDataset(args.data_dir, split_label="train", mode="eval",
                                   fold=args.fold, cross=args.cross)
        split_check(args, [valid, train])
        cfg = steer_config(steer, "deviation")
        df = PB.shuffled_groups(train.targets_df, cfg.rna_assay, cfg.rna_groups,
                                train.strand_pair, args.perm_seed)
        moved = int((df["group"].to_numpy() != train.targets_df["group"].to_numpy()).sum())
        ds = types.SimpleNamespace(targets_df=df, target_hist=train.target_hist,
                                   strand_pair=train.strand_pair, target_length=train.target_length)
        tree = PB.restricted_tree_loss(p).to(args.device)
        fn = RS.build_target(cfg, ds, p, args.device, tree)[0]
        order = main["windows"]["A"]
        raw, log, nw = PB.compute_directions(
            model_fn_for(model), fp, batches(valid, order, args.batch_size, args.device),
            {"permdev": fn}, tree)
        v = PB.project_out(raw["permdev"], raw["u"])
        out["projected"][("permdev", "A")] = v.cpu()
        out["raw"][("permdev", "A")] = raw["permdev"].cpu()
        meta.update({"permdev_windows": int(nw), "permdev_tracks_moved": moved,
                     "permdev_cos_u_main": RS.cosine(raw["u"], u),
                     "permdev_cos_deviation_A": RS.cosine(v, main["projected"][("deviation", "A")].to(v.device))})
    os.makedirs(args.out_dir, exist_ok=True)
    torch.save(out, f"{args.out_dir}/nulls.pt")
    with open(f"{args.out_dir}/meta.json", "w") as fh:
        json.dump(meta, fh, indent=1, default=str)
    print(json.dumps(meta, indent=1, default=str))


def load_directions(path, device):
    d = torch.load(path, map_location="cpu", weights_only=False)
    return {f"{k}_{h}": v.to(device) for (k, h), v in d["projected"].items()}


# -- scoring ----------------------------------------------------------------------------


def cmd_score(args):
    params, p, steer, model, fp = load(args)
    ds = train_dataset(args)
    split_check(args, [ds])
    dirs = load_directions(args.directions, args.device)
    idx = np.arange(len(ds)) if args.windows is None else np.loadtxt(args.windows, dtype=np.int64)
    os.makedirs(args.out_dir, exist_ok=True)
    window_table(ds, idx).to_csv(f"{args.out_dir}/windows.tsv", sep="\t", index=False)
    nparts = (len(idx) + args.part_size - 1) // args.part_size
    lo, hi = (0, nparts) if args.parts == "all" else map(int, args.parts.split(":"))
    loss_fn = science.build_loss_fn(p)
    loss_fn.reduction = "none"
    loss_fn = loss_fn.to(args.device)
    target_w = science.target_weights([ds], p.get("loss_weight", []), args.device)[0]
    theta0 = fp.flat()
    pairs = [(t, f"{t}_A", f"{t}_B") for t in TARGETS if f"{t}_A" in dirs and f"{t}_B" in dirs]
    mf = model_fn_for(model)
    jvp_fn = jvp_for(args, model, fp)
    t_start = time.time()
    for k in range(lo, min(hi, nparts)):
        pdir = f"{args.out_dir}/part_{k:04d}"
        if os.path.exists(f"{pdir}/DONE"):
            continue
        t0 = time.time()
        pidx = idx[k * args.part_size:(k + 1) * args.part_size]
        chunks, checks = [], None
        for bi, (x, y, labels) in enumerate(batches(ds, pidx, args.batch_size, args.device, True)):
            scores, per_track = PB.window_scores(
                mf, fp, theta0, x, y, loss_fn, target_w, dirs, args.eps_rel, jvp_fn)
            if bi == 0:
                checks = PB.check_sum(fp, x, y, loss_fn, target_w, dirs, scores, mf)
            agg = PB.aggregate(scores, labels, len(CLASSES) + 1, pairs)
            agg["loss_track"] = per_track.float().cpu().numpy()  # B x T training loss
            chunks.append(agg)
        arrays = PB.concat_batches(chunks)
        if not torch.equal(fp.flat(), theta0):
            raise RuntimeError("parameters changed during scoring")
        meta = {"part": k, "windows": pidx.tolist(), "seconds": time.time() - t0,
                "eps_rel": args.eps_rel, "jvp": args.jvp, "triton_f32": args.triton_f32,
                "sum_check": checks,
                "classes": ["other", *CLASSES], "directions": list(dirs)}
        PB.write_part(pdir, arrays, meta)
        print(f"part {k}: {len(pidx)} windows, {time.time() - t0:.0f} s, "
              f"sum_check max rel {max(c['rel_diff'] for c in checks.values()):.2e}", flush=True)
        if args.max_seconds and time.time() - t_start > args.max_seconds:
            print("max_seconds reached; stopping", flush=True)
            break


# -- finite-difference checks ---------------------------------------------------------


def cmd_fdcheck(args):
    params, p, steer, model, fp = load(args)
    ds = train_dataset(args)
    split_check(args, [ds])
    dirs = load_directions(args.directions, args.device)
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(ds), args.n_windows, replace=False))
    loss_fn = science.build_loss_fn(p)
    loss_fn.reduction = "none"
    loss_fn = loss_fn.to(args.device)
    target_w = science.target_weights([ds], p.get("loss_weight", []), args.device)[0]
    theta0 = fp.flat()
    mf = model_fn_for(model)
    rows = []
    os.makedirs(args.out_dir, exist_ok=True)
    for w in idx:
        x, y, labels = next(batches(ds, np.array([w]), 1, args.device, True))
        with torch.no_grad():
            f1, f2 = mf(x).float(), mf(x).float()
        det = float((f1 - f2).abs().max())
        per_eps = {}
        for e in map(float, args.eps_rel.split(",")):
            t0 = time.time()
            scores, _ = PB.window_scores(mf, fp, theta0, x, y, loss_fn, target_w, dirs, e)
            secs = time.time() - t0
            chk = PB.check_sum(fp, x, y, loss_fn, target_w, dirs, scores, mf)
            per_eps[e] = {k: PB.sum_bins(s, PB.BIN128).flatten().double().cpu() for k, s in scores.items()}
            for k, c in chk.items():
                rows.append({"window": int(w), "eps_rel": e, "direction": k, **c,
                             "determinism_max_abs": det, "seconds_all_dirs": secs,
                             "triton_f32": args.triton_f32})
        if args.try_fwd:
            try:
                t0 = time.time()
                jf = lambda xx, v: PB.fwd_jvp(model, fp.names, fp, xx, v)  # noqa: E731
                scores, _ = PB.window_scores(mf, fp, theta0, x, y, loss_fn, target_w, dirs, 0, jf)
                secs = time.time() - t0
                chk = PB.check_sum(fp, x, y, loss_fn, target_w, dirs, scores, mf)
                per_eps["fwd"] = {k: PB.sum_bins(s, PB.BIN128).flatten().double().cpu()
                                  for k, s in scores.items()}
                for k, c in chk.items():
                    rows.append({"window": int(w), "eps_rel": "fwd", "direction": k, **c,
                                 "determinism_max_abs": det, "seconds_all_dirs": secs})
            except Exception as e:  # noqa: BLE001 - recorded: forward AD may be unsupported
                print(f"forward-mode AD failed: {type(e).__name__}: {e}", flush=True)
                rows.append({"window": int(w), "eps_rel": "fwd", "error": f"{type(e).__name__}: {e}"[:500]})
        ref = per_eps["fwd"] if "fwd" in per_eps else (
            per_eps[1e-3] if 1e-3 in per_eps else per_eps[sorted(per_eps, key=str)[len(per_eps) // 2]])
        fd_eps = sorted(e for e in per_eps if e != "fwd")
        for e, d in per_eps.items():
            nxt = None
            if e != "fwd" and fd_eps.index(e) + 1 < len(fd_eps):
                nxt = per_eps[fd_eps[fd_eps.index(e) + 1]]
            for k, s in d.items():
                row = {"window": int(w), "eps_rel": e, "direction": k,
                       "corr128_vs_ref": float(np.corrcoef(s, ref[k])[0, 1])}
                if nxt is not None:  # agreement with the next larger eps
                    row["corr128_vs_next"] = float(np.corrcoef(s, nxt[k])[0, 1])
                rows.append(row)
    pd.DataFrame(rows).to_csv(f"{args.out_dir}/fdcheck.tsv", sep="\t", index=False)
    df = pd.DataFrame(rows)
    df["eps_rel"] = df["eps_rel"].astype(str)
    print(df.groupby(["eps_rel", "direction"]).agg(
        rel_diff=("rel_diff", "max"), corr=("corr128_vs_ref", "min")).to_string())


def main(argv=None):
    args = parse_args(argv)
    {"directions": cmd_directions, "score": cmd_score, "fdcheck": cmd_fdcheck,
     "nulls": cmd_nulls}[args.cmd](args)


if __name__ == "__main__":
    main(sys.argv[1:])
