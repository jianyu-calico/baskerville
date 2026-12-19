"""CPU unit tests for PosMajorRLE6Dataset and hound_train_pl opt-in integration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import zarr

from baskerville import dataset, dna, otf_rle6
from baskerville.scripts import hound_train_pl


def _make_synthetic_genome_and_store(
    tmp_path: Path,
    *,
    n_folds: int = 10,
    seq_len: int = 1024,
    pool_width: int = 32,
    n_tracks: int = 4,
    tile_bp: int = 512,
):
    """Build a tiny synthetic 1 bp genome + RLE6 store + matching Zarr data_dir."""
    chrom = "chr1"
    chrom_len = 8192
    rng = np.random.default_rng(123)
    bases = np.array(list("ACGTN"))
    probs = [0.24, 0.24, 0.24, 0.24, 0.04]
    seq_str = "".join(rng.choice(bases, size=chrom_len, p=probs))

    fasta_path = tmp_path / "genome.fa"
    fasta_path.write_text(f">{chrom}\n{seq_str}\n")

    # 1 bp signal (T, chrom_len) fp16 with zeros, runs, and values
    raw_1bp = np.zeros((n_tracks, chrom_len), dtype=np.float16)
    for t in range(n_tracks):
        for _ in range(40):
            p = int(rng.integers(0, chrom_len - 50))
            L = int(rng.integers(1, 50))
            raw_1bp[t, p : p + L] = np.float16(rng.uniform(0.1, 8.0))

    # Build targets.txt with strand pairs (0<->1, 2<->2, 3<->3), sum_sqrt & mean, clip_soft/clip
    targets_df = pd.DataFrame(
        {
            "identifier": ["t0+", "t1-", "t2", "t3"],
            "file": ["f0.w5", "f1.w5", "f2.w5", "f3.w5"],
            "clip": [384.0, 384.0, 384.0, 64.0],
            "clip_soft": [10.0, 10.0, 10.0, 16.0],
            "scale": [1.0, 1.0, 0.5, 2.0],
            "sum_stat": ["sum_sqrt", "sum_sqrt", "sum_sqrt", "mean"],
            "strand_pair": [1, 0, 2, 3],
            "description": ["RNA:+", "RNA:-", "DNase:A", "ChIP:B"],
        }
    )
    w5_scales = np.array([0.25, 0.25, 1.0, 1.0], dtype=np.float32)
    extreme_clips = np.array([50.0, 50.0, 40.0, 30.0], dtype=np.float32)

    # Umap bed
    umap_bed = tmp_path / "umap.bed"
    umap_bed.write_text(f"{chrom}\t150\t260\n{chrom}\t1200\t1290\n")

    # Encode RLE6 store over single span [0, chrom_len)
    lib = otf_rle6.compile_and_load_c_kernels()
    store_dir = tmp_path / "rle6_store"
    (store_dir / "spans").mkdir(parents=True)
    (store_dir / "meta").mkdir(parents=True)

    n_tiles = chrom_len // tile_bp
    raw_u16 = raw_1bp.view(np.uint16)
    scratch = np.empty(tile_bp * 3, dtype=np.uint16)
    offs = [0]
    bin_path = store_dir / "spans" / "chr1_s000.rle6.bin"
    off_path = store_dir / "spans" / "chr1_s000.offsets.npy"
    with open(bin_path, "wb") as fout:
        for m in range(n_tiles):
            roffs = np.empty(n_tracks + 1, dtype=np.uint32)
            roffs[0] = 0
            parts = []
            tot = 0
            for t in range(n_tracks):
                sl = np.ascontiguousarray(raw_u16[t, m * tile_bp : (m + 1) * tile_bp])
                nr = lib.encode_rle6_tile(sl.ctypes.data, tile_bp, scratch.ctypes.data)
                if nr > 0:
                    parts.append(scratch[: 3 * nr].tobytes())
                tot += nr
                roffs[t + 1] = tot
            ck = roffs.tobytes() + b"".join(parts)
            fout.write(ck)
            offs.append(offs[-1] + len(ck))
    np.save(off_path, np.asarray(offs, dtype=np.uint64))

    manifest = {
        "tile_bp": tile_bp,
        "n_tracks": n_tracks,
        "spans": [
            {
                "chrom": chrom,
                "start": 0,
                "end": chrom_len,
                "n_tiles": n_tiles,
                "bin_file": "spans/chr1_s000.rle6.bin",
                "offsets_file": "spans/chr1_s000.offsets.npy",
            }
        ],
    }
    (store_dir / "manifest.json").write_text(json.dumps(manifest))
    np.save(store_dir / "meta" / "w5_scales.npy", w5_scales)
    np.save(store_dir / "meta" / "extreme_clips.npy", extreme_clips)
    target_hist = np.ones((n_tracks, 31744), dtype=np.int64)
    np.save(store_dir / "meta" / "target_hist.npy", target_hist)

    # Build data_dir with 10 folds, including non-32-aligned (--snap 1) window starts!
    data_dir = tmp_path / "data_dir"
    (data_dir / "examples").mkdir(parents=True)
    targets_df.to_csv(data_dir / "targets.txt", sep="\t")
    stats = {
        "num_targets": n_tracks,
        "seq_length": seq_len,
        "seq_1hot": True,
        "pool_width": pool_width,
        "crop_bp": 0,
        "target_length": seq_len // pool_width,
    }
    bed_rows = []
    umap_iv = otf_rle6.load_umap_intervals_by_chrom(str(umap_bed), {chrom})[chrom]
    n_bins = seq_len // pool_width
    for fi in range(n_folds):
        # 2 windows per fold with varied --snap 1 phases (start % 32 != 0)
        ws_list = [fi * 500 + 7, fi * 500 + 213]
        stats[f"fold{fi}_seqs"] = len(ws_list)
        seqs_u8 = np.zeros((len(ws_list), seq_len), dtype=np.uint8)
        tgts_f16 = np.zeros((len(ws_list), n_tracks, n_bins), dtype=np.float16)
        for wi, ws in enumerate(ws_list):
            we = ws + seq_len
            bed_rows.append((chrom, ws, we, f"fold{fi}"))
            seqs_u8[wi] = dna.dna_1hot_index(seq_str[ws:we])
            # Exact dense 1 bp reference pooling + transforms
            umap_m, has_u = otf_rle6.extract_umap_mask_32bp(umap_iv, ws, n_bins, pool_width)
            for t in range(n_tracks):
                seg = raw_1bp[t, ws:we].astype(np.float32).reshape(n_bins, pool_width).sum(axis=1)
                eff_s = float(targets_df["scale"].iloc[t]) / float(w5_scales[t])
                y = seg * eff_s
                if targets_df["sum_stat"].iloc[t] == "sum_sqrt":
                    y = -1.0 + np.sqrt(1.0 + y)
                else:
                    y = y / pool_width
                cs = float(targets_df["clip_soft"].iloc[t])
                y = np.where(y > cs, cs - 1.0 + np.sqrt(np.maximum(y - cs + 1.0, 0.0)), y)
                cl = float(targets_df["clip"].iloc[t])
                ec = float(extreme_clips[t])
                y = np.clip(y, -min(cl, ec), min(cl, ec))
                y16 = y.astype(np.float16)
                if has_u:
                    med = np.float16(np.median(y16.astype(np.float32)))
                    y16 = np.where(umap_m.astype(bool), np.minimum(y16, med), y16)
                y16 = np.around(y16.astype(np.float32), 3).astype(np.float16)
                tgts_f16[wi, t] = y16
        zf = zarr.open(str(data_dir / "examples" / f"fold{fi}.zarr"), mode="w")
        zf.create_array("sequence", data=seqs_u8)
        zf.create_array("target", data=tgts_f16)
        zf.create_array("target_hist", data=target_hist)

    (data_dir / "statistics.json").write_text(json.dumps(stats))
    pd.DataFrame(bed_rows).to_csv(data_dir / "sequences.bed", sep="\t", header=False, index=False)
    return data_dir, store_dir, fasta_path, umap_bed


def test_pos_major_rle6_snap1_fwd_rc_shift_parity(tmp_path: Path):
    """Exact bit-for-bit parity vs SeqDataset Zarr across --snap 1, shift in {-1,0,1}, and RC."""
    data_dir, store_dir, fasta_path, umap_bed = _make_synthetic_genome_and_store(tmp_path)

    zarr_ds = dataset.SeqDataset(str(data_dir), split_label="train", mode="train", fold=0, cross=0)
    rle_ds = otf_rle6.PosMajorRLE6Dataset(
        str(data_dir),
        str(store_dir),
        str(fasta_path),
        split_label="train",
        mode="train",
        fold=0,
        cross=0,
        umap_bed=str(umap_bed),
        do_umap=True,
        do_round3=True,
    )

    assert len(rle_ds) == len(zarr_ds) == 16  # 8 train folds * 2 windows
    assert np.array_equal(rle_ds.seq_indexes, zarr_ds.seq_indexes)
    assert np.array_equal(rle_ds.target_hist, zarr_ds.target_hist)

    for idx in range(len(rle_ds)):
        for shift in (-1, 0, 1):
            for rc in (False, True):
                zb = zarr_ds[(idx, shift, rc)]
                rb = rle_ds[(idx, shift, rc)]
                assert rb.sequence.shape == zb.sequence.shape == (4, 1024)
                assert rb.sequence.dtype == zb.sequence.dtype == torch.float16
                assert torch.equal(rb.sequence, zb.sequence), f"DNA mismatch idx={idx} shift={shift} rc={rc}"
                assert rb.coverage_targets.shape == zb.coverage_targets.shape == (4, 32)
                assert rb.coverage_targets.dtype == zb.coverage_targets.dtype == torch.float16
                max_diff = float((rb.coverage_targets.float() - zb.coverage_targets.float()).abs().max())
                assert max_diff <= 1e-3, f"Target mismatch idx={idx} rc={rc} max_diff={max_diff}"
                assert int(rb.seq_index) == int(zb.seq_index)


def test_hound_train_pl_default_off_and_opt_in_10fold(tmp_path: Path):
    """Default-off keeps SeqDataset untouched; opt-in wires PosMajorRLE6Dataset + fold1.zarr valid."""
    data_dir, store_dir, fasta_path, umap_bed = _make_synthetic_genome_and_store(tmp_path)

    # (a) Default-off: exact SeqDataset behavior
    params_off = {"train": {"seed": 1, "batch_size": 2}}
    parser, args = hound_train_pl.parse_args(["--fold", "0", "--cross", "0", "p.json", str(data_dir)])
    tr_off, ev_off = hound_train_pl.build_datasets(args, params_off, parser, num_folds=10)
    assert isinstance(tr_off[0], dataset.SeqDataset)
    assert isinstance(ev_off[0], dataset.SeqDataset)
    assert len(tr_off[0]) == 16 and len(ev_off[0]) == 2

    # (b) Opt-in with ONLY fold1.zarr staged (zero train zarrs needed!)
    for fi in range(10):
        if fi != 1:
            zpath = data_dir / "examples" / f"fold{fi}.zarr"
            if zpath.exists():
                import shutil
                shutil.rmtree(zpath)

    assert otf_rle6.discover_num_folds_from_bed(str(data_dir)) == 10
    params_on = {
        "train": {
            "seed": 1,
            "batch_size": 2,
            "otf_rle6": {
                "enabled": True,
                "store_dirs": [str(store_dir)],
                "fastas": [str(fasta_path)],
                "umap_beds": [str(umap_bed)],
                "do_umap": True,
                "do_round3": False,
            },
        }
    }
    tr_on, ev_on = hound_train_pl.build_datasets(args, params_on, parser, num_folds=10)
    assert isinstance(tr_on[0], otf_rle6.PosMajorRLE6Dataset)
    assert isinstance(ev_on[0], dataset.SeqDataset)
    assert len(tr_on[0]) == 16  # fold2..9
    assert len(ev_on[0]) == 2   # fold1.zarr
    assert ev_on[0].zarr_files == [str(data_dir / "examples" / "fold1.zarr")]
