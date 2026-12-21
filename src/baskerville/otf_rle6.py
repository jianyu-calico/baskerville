"""Position-Major 1 bp Sparse/RLE6 Tile Store Dataset (true --snap 1).

Drop-in SeqDataset replacement for hound_train_pl when ``train.otf_rle6.enabled``
is True. Reads 64 kb position-major RLE6 tiles via a single contiguous ``os.pread``
per window and pools non-zero 1 bp runs directly into arbitrary ``--snap 1``
32 bp bins in C with zero dense 1 bp allocation.
"""

from __future__ import annotations

from collections import OrderedDict
import ctypes
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd
import pysam
import torch
from torch.utils.data import Dataset

from baskerville import dna
from baskerville.dataset import compute_fold_splits, read_seqs_bed, strand_pair_indices
from baskerville.types import BatchData

TILE_BP = 65536

_ASCII_TO_DNA_IDX = np.full(256, 4, dtype=np.uint8)
_ASCII_TO_DNA_IDX[ord("A")] = _ASCII_TO_DNA_IDX[ord("a")] = 0
_ASCII_TO_DNA_IDX[ord("C")] = _ASCII_TO_DNA_IDX[ord("c")] = 1
_ASCII_TO_DNA_IDX[ord("G")] = _ASCII_TO_DNA_IDX[ord("g")] = 2
_ASCII_TO_DNA_IDX[ord("T")] = _ASCII_TO_DNA_IDX[ord("t")] = 3


def discover_num_folds_from_bed(data_dir: str) -> int | None:
    """Return number of distinct ``fold<k>`` labels in ``sequences.bed``."""
    bed_path = Path(data_dir) / "sequences.bed"
    if not bed_path.exists():
        return None
    bed = read_seqs_bed(bed_path)
    fold_labels = [
        lbl for lbl in bed["label"].unique() if lbl.startswith("fold") and lbl[4:].isdigit()
    ]
    return len(fold_labels) if fold_labels else None


def compile_and_load_c_kernels(so_path: str | None = None) -> ctypes.CDLL:
    """Compile (atomically if needed) and load ``otf_rle6_kernels.c``."""
    here = Path(__file__).resolve().parent
    c_src = here / "otf_rle6_kernels.c"
    if not c_src.is_file():
        raise FileNotFoundError(f"Missing C kernel source: {c_src}")

    if so_path is None:
        src_hash = hashlib.sha256(c_src.read_bytes()).hexdigest()[:12]
        so_path = os.path.join(
            tempfile.gettempdir(), f"libbaskerville_otf_rle6_{src_hash}.so"
        )

    if not os.path.isfile(so_path):
        tmp_so = f"{so_path}.{os.getpid()}.tmp"
        subprocess.run(
            [
                "gcc",
                "-O3",
                "-march=native",
                "-shared",
                "-fPIC",
                str(c_src),
                "-lm",
                "-o",
                tmp_so,
            ],
            check=True,
        )
        os.replace(tmp_so, so_path)

    lib = ctypes.CDLL(so_path)
    lib.init_fp16_lut.argtypes = []
    lib.init_fp16_lut.restype = None
    lib.init_fp16_lut()

    lib.encode_rle6_tile.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.encode_rle6_tile.restype = ctypes.c_int32

    lib.pool_rle6_tiles_to_32bp.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.pool_rle6_tiles_to_32bp.restype = None

    lib.transform_32bp_tn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.transform_32bp_tn.restype = None

    lib.seqi_to_1hot_fp16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.seqi_to_1hot_fp16.restype = None
    return lib


@dataclass
class TargetMeta:
    n_tracks: int
    scales: np.ndarray          # float32 (T,) effective scale = scale / w5_scale
    sum_stat_codes: np.ndarray  # int8 (T,) 0=sum_sqrt, 1=mean, 2=sum
    clip_softs: np.ndarray      # float32 (T,) -1 if None
    clips: np.ndarray           # float32 (T,) -1 if None
    extreme_clips: np.ndarray   # float32 (T,) -1 if None
    strand_pair: np.ndarray     # int32 (T,)

    @classmethod
    def from_targets_df(
        cls,
        targets_df: pd.DataFrame,
        w5_scales: np.ndarray | None = None,
        extreme_clips: np.ndarray | None = None,
    ) -> TargetMeta:
        n_tracks = len(targets_df)
        scales = targets_df["scale"].astype(np.float32).to_numpy(copy=True)
        if w5_scales is not None:
            w5s = np.asarray(w5_scales, dtype=np.float32)
            scales = scales / w5s
        codes = np.zeros(n_tracks, dtype=np.int8)
        for i, st in enumerate(targets_df["sum_stat"].tolist()):
            if st == "sum_sqrt":
                codes[i] = 0
            elif st in ("mean", "avg"):
                codes[i] = 1
            elif st == "sum":
                codes[i] = 2
            else:
                raise ValueError(f"Unsupported sum_stat: {st}")
        cs = np.full(n_tracks, -1.0, dtype=np.float32)
        if "clip_soft" in targets_df.columns:
            for i, v in enumerate(targets_df["clip_soft"].tolist()):
                if pd.notna(v):
                    cs[i] = float(v)
        cl = np.full(n_tracks, -1.0, dtype=np.float32)
        if "clip" in targets_df.columns:
            for i, v in enumerate(targets_df["clip"].tolist()):
                if pd.notna(v):
                    cl[i] = float(v)
        ec = (
            np.asarray(extreme_clips, dtype=np.float32).copy()
            if extreme_clips is not None
            else np.full(n_tracks, -1.0, dtype=np.float32)
        )
        sp = np.asarray(strand_pair_indices(targets_df), dtype=np.int32).copy()
        return cls(n_tracks, scales, codes, cs, cl, ec, sp)


def build_shared_dna_by_chrom(
    fasta_path: str, chroms: list[str]
) -> dict[str, torch.Tensor]:
    """Load each needed chromosome into a uint8 tensor (0..4), using shared memory
    when /dev/shm has >= 8 GiB free (otherwise read-only COW RAM)."""
    shm_ok = False
    try:
        shm_ok = shutil.disk_usage("/dev/shm").free >= 8 * (1024**3)
    except OSError:
        shm_ok = False
    fa = pysam.FastaFile(fasta_path)
    out: dict[str, torch.Tensor] = {}
    try:
        for chrom in sorted(set(chroms)):
            seq_bytes = fa.fetch(chrom).encode("ascii")
            arr = _ASCII_TO_DNA_IDX[np.frombuffer(seq_bytes, dtype=np.uint8)]
            t = torch.from_numpy(np.ascontiguousarray(arr))
            if shm_ok:
                t = t.share_memory_()
            out[chrom] = t
    finally:
        fa.close()
    return out


def load_umap_intervals_by_chrom(
    umap_bed: str, chroms: set[str]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load sorted (starts, ends) unmappable intervals per chromosome."""
    raw: dict[str, tuple[list[int], list[int]]] = {c: ([], []) for c in chroms}
    with open(umap_bed) as f:
        for line in f:
            a = line.split()
            if len(a) < 3 or a[0] not in raw:
                continue
            raw[a[0]][0].append(int(a[1]))
            raw[a[0]][1].append(int(a[2]))
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for c, (starts, ends) in raw.items():
        if not starts:
            out[c] = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
        else:
            s_arr = np.asarray(starts, dtype=np.int64)
            e_arr = np.asarray(ends, dtype=np.int64)
            order = np.argsort(s_arr)
            out[c] = (s_arr[order], e_arr[order])
    return out


def extract_umap_mask_32bp(
    umap_intervals: tuple[np.ndarray, np.ndarray],
    win_start: int,
    n_bins: int,
    pool_width: int,
) -> tuple[np.ndarray, int]:
    """Exact 32 bp umap mask for arbitrary --snap 1 win_start."""
    u_starts, u_ends = umap_intervals
    win_end = win_start + n_bins * pool_width
    i0 = int(np.searchsorted(u_ends, win_start, side="right"))
    i1 = int(np.searchsorted(u_starts, win_end, side="left"))
    mask = np.zeros(n_bins, dtype=np.uint8)
    if i0 >= i1:
        return mask, 0
    min_ov = 0.1 * pool_width
    for idx in range(i0, i1):
        s = int(u_starts[idx])
        e = int(u_ends[idx])
        if s < win_start:
            s = win_start
        if e > win_end:
            e = win_end
        if s >= e:
            continue
        b_s = (s - win_start) // pool_width
        b_e = (e - win_start + pool_width - 1) // pool_width
        first_end = win_start + (b_s + 1) * pool_width
        if (first_end - s) < min_ov:
            b_s += 1
        last_start = win_start + (b_e - 1) * pool_width
        if (e - last_start) < min_ov:
            b_e -= 1
        if b_s < b_e:
            mask[max(0, b_s) : min(n_bins, b_e)] = 1
    return mask, int(mask.any())


class PosMajorRLE6Dataset(Dataset):
    """True ``--snap 1`` training dataset backed by a Position-Major 1 bp RLE6 store.

    Store directory layout (``store_dir``):
      - ``manifest.json``: ``{"tile_bp": 65536, "n_tracks": T, "spans": [...]}``
        where each span entry has ``{"chrom", "start", "end", "n_tiles", "bin_file", "offsets_file"}``.
      - ``meta/w5_scales.npy`` (float32, shape ``(T,)``)
      - ``meta/extreme_clips.npy`` (float32, shape ``(T,)``)
      - ``meta/target_hist.npy`` (int64, shape ``(T, 31744)``; optional if data_dir has fold zarr)
      - ``meta/umap.bed`` (optional override; falls back to explicit ``umap_bed`` arg)
    """

    def __init__(
        self,
        data_dir: str,
        store_dir: str,
        fasta_path: str,
        split_label: str = "train",
        mode: str = "train",
        *,
        fold: int | None = None,
        cross: int = 0,
        num_folds: int | None = None,
        umap_bed: str | None = None,
        do_umap: bool = True,
        do_round3: bool = False,
        extra_crop_bp: int | None = None,
        extra_crop_bins: int | None = None,
        class_map=None,
        unit_map=None,
        max_open_fds: int = 128,
        so_path: str | None = None,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.store_dir = str(Path(store_dir))
        self.fasta_path = fasta_path
        self.split_label = split_label
        self.mode = mode
        self.fold = fold
        self.cross = cross
        self.do_umap = do_umap
        self.do_round3 = do_round3
        self.extra_crop_bp = extra_crop_bp
        self.extra_crop_bins = extra_crop_bins
        self.class_map = class_map
        self.unit_map = unit_map
        self.max_open_fds = max_open_fds
        self.so_path = so_path

        # Read data_dir statistics.json & targets.txt (exact match to SeqDataset)
        with open(f"{self.data_dir}/statistics.json") as f:
            data_stats = json.load(f)
        self.seq_length = int(data_stats["seq_length"])
        self.target_length = int(data_stats.get("target_length", 0))
        self.num_targets = int(data_stats.get("num_targets", 0))
        self.pool_width = int(data_stats.get("pool_width", 32))
        self.seq_depth = int(data_stats.get("seq_depth", 4))
        self.data_crop_bp = int(data_stats.get("crop_bp", 0))
        self.has_coverage = self.num_targets > 0
        self.has_genes = False
        self.num_gene_targets = 0

        if self.extra_crop_bp is not None and self.extra_crop_bp > 0:
            raise ValueError("PosMajorRLE6Dataset does not yet support extra_crop_bp > 0")
        if self.extra_crop_bins is not None and self.extra_crop_bins > 0:
            raise ValueError("PosMajorRLE6Dataset does not yet support extra_crop_bins > 0")
        if self.data_crop_bp != 0:
            raise ValueError(f"Expected crop_bp == 0, got {self.data_crop_bp}")

        self.targets_df = pd.read_csv(f"{self.data_dir}/targets.txt", index_col=0, sep="\t")
        self.strand_pair = strand_pair_indices(self.targets_df)

        # Load store manifest & metadata
        manifest_path = Path(self.store_dir) / "manifest.json"
        with open(manifest_path) as f:
            manifest = json.load(f)
        self.tile_bp = int(manifest.get("tile_bp", TILE_BP))
        if int(manifest["n_tracks"]) != self.num_targets:
            raise ValueError(
                f"Store n_tracks={manifest['n_tracks']} != statistics.json num_targets={self.num_targets}"
            )

        meta_dir = Path(self.store_dir) / "meta"
        w5_scales_path = meta_dir / "w5_scales.npy"
        w5_scales = np.load(w5_scales_path) if w5_scales_path.exists() else None
        ec_path = meta_dir / "extreme_clips.npy"
        extreme_clips = np.load(ec_path) if ec_path.exists() else None
        self.meta = TargetMeta.from_targets_df(
            self.targets_df, w5_scales=w5_scales, extreme_clips=extreme_clips
        )

        th_path = meta_dir / "target_hist.npy"
        self.target_hist = np.load(th_path) if th_path.exists() else None

        # Resolve sequences.bed rows for the requested split/fold
        seqs_bed_file = Path(self.data_dir) / "sequences.bed"
        self.seqs_bed = read_seqs_bed(seqs_bed_file)
        if fold is not None:
            nf = num_folds or discover_num_folds_from_bed(self.data_dir)
            if nf is None:
                raise ValueError(f"Cannot determine num_folds from {seqs_bed_file}")
            splits = compute_fold_splits(nf, fold, cross)
            if split_label == "train":
                wanted_labels = [f"fold{i}" for i in splits["train"]]
            elif split_label == "valid":
                wanted_labels = [f"fold{splits['valid']}"]
            elif split_label == "test":
                wanted_labels = [f"fold{splits['test']}"]
            else:
                wanted_labels = [split_label]
        else:
            wanted_labels = [split_label]

        labels_arr = self.seqs_bed["label"].to_numpy()
        seq_idx_parts = [np.flatnonzero(labels_arr == lbl) for lbl in wanted_labels]
        self.seq_indexes = (
            np.concatenate(seq_idx_parts) if seq_idx_parts else np.zeros(0, dtype=np.int64)
        )
        self.example_rows = None
        self.unrestricted_seq_indexes = None
        self.bin_offset = 0

        # Load span index and pre-resolve every window to (span_idx, m0, m1, byte_lo, byte_hi, tile_start_bp)
        self.span_files: list[str] = []
        self.span_offsets: list[np.ndarray] = []
        by_chrom: dict[str, list[tuple[int, int, int]]] = {}
        for si, sp in enumerate(manifest["spans"]):
            bin_f = str(Path(self.store_dir) / sp["bin_file"])
            off_f = str(Path(self.store_dir) / sp["offsets_file"])
            self.span_files.append(bin_f)
            self.span_offsets.append(np.load(off_f).astype(np.uint64))
            by_chrom.setdefault(sp["chrom"], []).append((int(sp["start"]), int(sp["end"]), si))
        for c in by_chrom:
            by_chrom[c].sort()

        # Precompute per-example lookup arrays
        rows_df = self.seqs_bed.iloc[self.seq_indexes]
        n_ex = len(rows_df)
        self._win_chrom: list[str] = rows_df["chrom"].tolist()
        self._win_start = rows_df["start"].to_numpy(dtype=np.int64)
        self._win_span_idx = np.empty(n_ex, dtype=np.int32)
        self._win_m0 = np.empty(n_ex, dtype=np.int32)
        self._win_m1 = np.empty(n_ex, dtype=np.int32)
        self._win_tile_start_bp = np.empty(n_ex, dtype=np.int64)
        self._win_byte_lo = np.empty(n_ex, dtype=np.uint64)
        self._win_byte_hi = np.empty(n_ex, dtype=np.uint64)

        for i, (chrom, ws, we) in enumerate(
            zip(self._win_chrom, self._win_start, rows_df["end"].to_numpy(dtype=np.int64))
        ):
            if int(we - ws) != self.seq_length:
                raise ValueError(f"Window {chrom}:{ws}-{we} length != {self.seq_length}")
            found = -1
            sp_start = 0
            for s0, s1, si in by_chrom.get(chrom, ()):
                if ws >= s0 and we <= s1:
                    found = si
                    sp_start = s0
                    break
            if found < 0:
                raise ValueError(
                    f"Window {chrom}:{ws}-{we} not covered by any span in {manifest_path}"
                )
            m0 = (int(ws) - sp_start) // self.tile_bp
            m1 = (int(we) - sp_start + self.tile_bp - 1) // self.tile_bp
            offs = self.span_offsets[found]
            self._win_span_idx[i] = found
            self._win_m0[i] = m0
            self._win_m1[i] = m1
            self._win_tile_start_bp[i] = sp_start + m0 * self.tile_bp
            self._win_byte_lo[i] = offs[m0]
            self._win_byte_hi[i] = offs[m1]

        # Shared-memory DNA per chromosome (zero duplication across DataLoader workers)
        needed_chroms = sorted(set(self._win_chrom))
        self.dna_u8_by_chrom = build_shared_dna_by_chrom(self.fasta_path, needed_chroms)

        # Umap intervals per chromosome (< 1 MB total)
        if umap_bed is None and (meta_dir / "umap.bed").exists():
            umap_bed = str(meta_dir / "umap.bed")
        if self.do_umap and umap_bed is not None:
            self.umap_by_chrom = load_umap_intervals_by_chrom(umap_bed, set(needed_chroms))
        else:
            self.umap_by_chrom = None

        # Pre-compile C kernel in parent process before forking workers
        compile_and_load_c_kernels(self.so_path)

        # Per-worker lazily initialized state
        self._lib = None
        self._fd_cache: OrderedDict[int, int] | None = None
        self._sums = None
        self._tmp_fp16 = None
        self._tmp_med = None

    def _ensure_worker_init(self) -> None:
        if self._lib is None:
            self._lib = compile_and_load_c_kernels(self.so_path)
            self._fd_cache = OrderedDict()
            T = self.meta.n_tracks
            N = self.target_length
            self._sums = np.empty((T, N), dtype=np.float32)
            self._tmp_fp16 = np.empty((T, N), dtype=np.uint16)
            self._tmp_med = np.empty(N, dtype=np.float32)

    def _get_fd(self, span_idx: int) -> int:
        fd = self._fd_cache.get(span_idx)
        if fd is not None:
            self._fd_cache.move_to_end(span_idx)
            return fd
        if len(self._fd_cache) >= self.max_open_fds:
            _, old_fd = self._fd_cache.popitem(last=False)
            os.close(old_fd)
        fd = os.open(self.span_files[span_idx], os.O_RDONLY)
        self._fd_cache[span_idx] = fd
        return fd

    def __len__(self) -> int:
        if self.example_rows is not None:
            return len(self.example_rows)
        return len(self.seq_indexes)

    def restrict(self, keep) -> None:
        keep = np.asarray(keep, dtype=np.int64)
        if keep.ndim != 1 or len(keep) == 0:
            raise ValueError("restrict needs a non-empty 1-D index array")
        if len(np.unique(keep)) != len(keep):
            raise ValueError("restrict indexes must be unique")
        if keep.min() < 0 or keep.max() >= len(self):
            raise ValueError("restrict indexes out of range")
        current = (
            self.example_rows
            if self.example_rows is not None
            else np.arange(len(self.seq_indexes))
        )
        self.example_rows = current[keep]
        if self.unrestricted_seq_indexes is None:
            self.unrestricted_seq_indexes = self.seq_indexes.copy()
        self.seq_indexes = self.seq_indexes[keep]

    def windows_digest(self) -> str | None:
        rows = self.seqs_bed.iloc[self.seq_indexes]
        text = "\n".join(
            f"{c}:{int(a)}-{int(b)}"
            for c, a, b in zip(rows["chrom"], rows["start"], rows["end"])
        )
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    def bin_labels(self, idx: int, class_map=None) -> np.ndarray:
        row = self.seqs_bed.iloc[self.seq_indexes[idx]]
        cm = self.class_map if class_map is None else class_map
        return cm.label_bins(
            row.chrom,
            int(row.start) + self.bin_offset,
            self.target_length,
            self.pool_width,
        )

    def __getitem__(self, idx):
        self._ensure_worker_init()

        aug = None
        if isinstance(idx, tuple):
            idx, *aug = idx

        ridx = int(self.example_rows[idx]) if self.example_rows is not None else int(idx)
        chrom = self._win_chrom[ridx]
        ws = int(self._win_start[ridx])
        span_idx = int(self._win_span_idx[ridx])
        m0 = int(self._win_m0[ridx])
        m1 = int(self._win_m1[ridx])
        tile_start_bp = int(self._win_tile_start_bp[ridx])
        byte_lo = int(self._win_byte_lo[ridx])
        byte_hi = int(self._win_byte_hi[ridx])

        # Determine augmentation (matching SeqDataset + GlobalBatchSampler exactly)
        shift = 0
        ex_rc = False
        if self.mode == "train":
            if aug is None:
                shift = int(np.random.choice(np.arange(-1, 2)))
                ex_rc = bool(np.random.choice([True, False]))
            else:
                shift, ex_rc = int(aug[0]), bool(aug[1])

        # 1. Single contiguous pread of 8-9 RLE6 tiles -> direct-to-32bp C pooling
        fd = self._get_fd(span_idx)
        raw = os.pread(fd, byte_hi - byte_lo, byte_lo)
        arr_bytes = np.frombuffer(raw, dtype=np.uint8)
        rel_offs = np.ascontiguousarray(
            self.span_offsets[span_idx][m0 : m1 + 1] - byte_lo, dtype=np.uint64
        )

        self._lib.pool_rle6_tiles_to_32bp(
            arr_bytes.ctypes.data,
            rel_offs.ctypes.data,
            m1 - m0,
            self.tile_bp,
            tile_start_bp,
            ws,
            self.seq_length,
            self.pool_width,
            self.meta.n_tracks,
            self._sums.ctypes.data,
        )

        # 2. Exact E022 transforms + per-window umap_clip + optional RC/strand_pair -> (T, N_bins) fp16
        if self.do_umap and self.umap_by_chrom is not None:
            umap_mask, has_umap = extract_umap_mask_32bp(
                self.umap_by_chrom[chrom], ws, self.target_length, self.pool_width
            )
            umap_ptr = umap_mask.ctypes.data
        else:
            umap_mask = None
            has_umap = 0
            umap_ptr = 0

        out_u16 = np.empty((self.meta.n_tracks, self.target_length), dtype=np.uint16)
        self._lib.transform_32bp_tn(
            self._sums.ctypes.data,
            self.meta.n_tracks,
            self.target_length,
            self.pool_width,
            self.meta.scales.ctypes.data,
            self.meta.sum_stat_codes.ctypes.data,
            self.meta.clip_softs.ctypes.data,
            self.meta.clips.ctypes.data,
            self.meta.extreme_clips.ctypes.data,
            umap_ptr,
            has_umap,
            int(self.do_round3),
            int(ex_rc),
            self.meta.strand_pair.ctypes.data,
            self._tmp_fp16.ctypes.data,
            self._tmp_med.ctypes.data,
            out_u16.ctypes.data,
        )
        targets = torch.from_numpy(out_u16.view(np.float16))

        # 3. DNA sequence: exact SeqDataset shift (pad N=4) + RC + (4, L) fp16 one-hot
        dna_chrom = self.dna_u8_by_chrom[chrom].numpy()
        seq_indexes = dna_chrom[ws : ws + self.seq_length]
        if shift != 0:
            seq_indexes = dna.seqi_shift(seq_indexes, shift, self.seq_depth)
        if ex_rc:
            seq_indexes = dna.seqi_rc(seq_indexes)
        seq_indexes = np.ascontiguousarray(seq_indexes, dtype=np.uint8)

        seq_1hot_u16 = np.empty((self.seq_depth, self.seq_length), dtype=np.uint16)
        self._lib.seqi_to_1hot_fp16(
            seq_indexes.ctypes.data,
            self.seq_length,
            seq_1hot_u16.ctypes.data,
        )
        seq_1hot = torch.from_numpy(seq_1hot_u16.view(np.float16))

        bin_labels = unit_mask = None
        if self.class_map is not None:
            bin_labels = torch.from_numpy(self.bin_labels(idx))
            if ex_rc:
                bin_labels = torch.flip(bin_labels, [0])
        if self.unit_map is not None:
            unit_mask = torch.from_numpy(self.bin_labels(idx, self.unit_map) > 0)
            if ex_rc:
                unit_mask = torch.flip(unit_mask, [0])

        return BatchData(
            sequence=seq_1hot,
            coverage_targets=targets,
            gene_targets=None,
            gene_presence=None,
            gene_out_mask=None,
            seq_index=torch.tensor(self.seq_indexes[idx]),
            bin_labels=bin_labels,
            unit_mask=unit_mask,
        )
