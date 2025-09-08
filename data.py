import json
import math
import os
import random
from pathlib import Path
from typing import Optional, Literal

import numpy as np
import torch
from einops import rearrange
from torch.utils.data import Dataset as TorchDataset

from genie.factorization_utils import factorize_token_ids, unfactorize_token_ids
from genie.config import GenieConfig
from genie.st_mask_git import cosine_schedule

# ====================================== < From ChatGPT BEGIN > ======================================

def save_actions_sequence_shard(
    states_sequence_shards,   # e.g., [states_sequence_0.bin, ...]
    metadata_shards,          # same order as states_sequence_shards
    states_dtype,             # e.g., np.float32
    actions_sequence_dir: Path,
    window_size: int = 17,
    feature_dim: int = 25
):
    actions_sequence_dir.mkdir(parents=True, exist_ok=True)
    actions_sequence_shards = []

    actions_meta_dir = actions_sequence_dir / "metadata"
    actions_meta_dir.mkdir(exist_ok=True)

    for shard_idx, (state_fp, meta_fp) in enumerate(zip(states_sequence_shards, metadata_shards)):
        with open(meta_fp) as f:
            meta = json.load(f)
        num_frames_meta = int(meta.get("shard_num_frames", 0))

        # Load flat -> [N, J]
        mm_flat = np.memmap(state_fp, dtype=states_dtype, mode="r")
        if mm_flat.size % feature_dim != 0:
            raise ValueError(f"{state_fp}: size {mm_flat.size} not divisible by feature_dim={feature_dim}")
        num_rows = mm_flat.size // feature_dim

        mm = mm_flat.reshape(num_rows, feature_dim)

        # Start indices: non-overlap + (if needed) one last overlapping window to include the tail
        starts = list(range(0, max(0, num_rows - window_size + 1), window_size))
        if num_rows >= window_size and (num_rows % window_size) != 0:
            last_start = num_rows - window_size
            if not starts or starts[-1] != last_start:
                starts.append(last_start)

        num_sequences = len(starts)

        # Allocate [B, window_size-1, J] for actions (diff across T)
        out_fp = actions_sequence_dir / f"actions_{shard_idx}.bin"
        out_mm = np.memmap(out_fp, dtype=states_dtype, mode="w+",
                           shape=(num_sequences, window_size - 1, feature_dim))

        # <MIN> In enumerate, when starts is 1D and there are two values in 'for', the first one increments
        for i, s in enumerate(starts):
            # Each chunk must be a full window (no padding)
            chunk = mm[s:s + window_size]     # shape [window_size, J]
            if chunk.shape[0] != window_size:
                # Shouldn't happen with the starts logic, but guard anyway
                continue
            out_mm[i] = chunk[1:] - chunk[:-1]  # [window_size-1, J]

        out_mm.flush()
        del out_mm
        actions_sequence_shards.append(out_fp)

        # Write per-shard metadata for actions
        with open(actions_meta_dir / f"actions_metadata_{shard_idx}.json", "w") as f:
            json.dump(
                {
                    "shard_idx": shard_idx,
                    "source_num_rows": num_rows,
                    "window_size": window_size,
                    "stride": window_size,  # non-overlapping base stride
                    "last_window_overlaps": (num_rows % window_size) != 0 and num_rows >= window_size,
                    "shard_num_sequences": num_sequences,
                    "per_sample_shape": [window_size - 1, feature_dim],
                    "dtype": np.dtype(states_dtype).name,
                },
                f, ensure_ascii=False, indent=2
            )

    return sorted(actions_sequence_shards)



# Since tokens are divided into 100 shards, this class implements a whole mmap object 
# to apply np.mmap to every shard in the directory

import numpy as np
import json, math
from typing import Optional, Literal

class MultiMemmap:
    def __init__(
        self,
        data_shards,
        metadata_shards,
        dtype,
        shape_per_sample,
        mode: Literal["video", "states", "segment_idx"] = "video",
        *,
        # states windowing
        window_size: Optional[int] = 17,
        window_stride: Optional[int] = 17,
        end_align: bool = True,
        # non-states grouping (legacy)
        frames_per_sample: int = 17,
        # segment ids (ignored now; shard=segment)
        segment_metadata_shards=None,
        segment_dtype=np.int32,
    ):
        self.mode = mode
        self.shape_per_sample = tuple(shape_per_sample)  # per-FRAME shape for states
        self.ndim = len(self.shape_per_sample)

        self.window_size = int(window_size) if window_size is not None else None
        self.window_stride = int(window_stride) if window_stride is not None else None
        if self.window_size is not None and self.window_stride is None:
            self.window_stride = self.window_size
        self.end_align = bool(end_align)

        self.frames_per_sample = int(frames_per_sample)

        self.maps = []
        self.lengths = []
        self.cumsum = [0]

        # frame-based tracking for states windowing
        self._frame_lengths = []
        self._frame_cumsum = [0]

        # optional segment maps (ignored in shard-based mode)
        self._seg_maps = []

        # Data fetch sanity check buffer
        self._N = None

        # ------------- load primary shards -------------
        for data_fp, meta_fp in zip(sorted(data_shards), sorted(metadata_shards)):
            meta = json.load(open(meta_fp))
            shard_num_frames = int(meta["shard_num_frames"])
            mm = np.memmap(data_fp, dtype=dtype, mode="r")

            if self.mode == "states" and self.window_size is not None:
                # If user accidentally passed (T,J), auto-detect and reduce to per-frame
                frame_shape = self.shape_per_sample
                if len(frame_shape) >= 1 and frame_shape[0] == self.window_size:
                    frame_shape = frame_shape[1:]  # e.g., (25,)
                elems_per_frame = (np.prod(frame_shape) if frame_shape else 1)

                num_frames = shard_num_frames
                expected_size = num_frames * elems_per_frame
                if mm.size != expected_size:
                    raise ValueError(
                        f"Shard {data_fp} has size {mm.size}, expected {expected_size} "
                        f"for {num_frames} frames (states window mode)"
                    )
                mm = mm.reshape((num_frames,) + tuple(frame_shape))

                self._frame_lengths.append(num_frames)
                self._frame_cumsum.append(self._frame_cumsum[-1] + num_frames)

                self.lengths.append(num_frames)
                self.cumsum.append(self.cumsum[-1] + num_frames)

                self._states_frame_shape = tuple(frame_shape)

            else:
                elems_per_sample = (np.prod(self.shape_per_sample) if self.shape_per_sample else 1)
                if self.mode == "segment_idx":
                    num_samples = shard_num_frames  # scalar per frame
                else:
                    num_samples = math.ceil(shard_num_frames / max(1, self.frames_per_sample))

                expected_size = num_samples * elems_per_sample
                if mm.size != expected_size:
                    raise ValueError(
                        f"Shard {data_fp} has size {mm.size}, expected {expected_size} "
                        f"for {num_samples} samples"
                    )
                mm = mm.reshape((num_samples,) + self.shape_per_sample)
                self.lengths.append(num_samples)
                self.cumsum.append(self.cumsum[-1] + num_samples)

            self.maps.append(mm)

        # ------------- shard-based windowing -------------
        if self.mode == "states" and self.window_size is not None:
            win, stride = self.window_size, self.window_stride
            starts = []
            start_seg_ids = []

            for shard_i, seg_len in enumerate(self._frame_lengths):
                base = self._frame_cumsum[shard_i]
                gend = base + seg_len
                last_needed = gend - win

                # stride loop
                these = list(range(base, last_needed + 1, stride))
                # force last alignment
                if self.end_align and (not these or these[-1] != last_needed):
                    these.append(last_needed)

                starts.extend(these)
                start_seg_ids.extend([shard_i] * len(these))

            self._window_starts = np.asarray(starts, dtype=np.int64)
            self.total_len = len(self._window_starts)

            self.sample_shape = (win,) + getattr(self, "_states_frame_shape", self.shape_per_sample)

        else:
            self.total_len = self.cumsum[-1]
            self.sample_shape = self.shape_per_sample

    def __len__(self):
        return self.total_len

    def _locate_frame(self, frame_idx: int):
        shard_i = np.searchsorted(self._frame_cumsum, frame_idx, side="right") - 1
        local_idx = frame_idx - self._frame_cumsum[shard_i]
        return shard_i, local_idx

    def __getitem__(self, idx):
        if isinstance(idx, (np.generic,)):  # numpy scalar
            idx = int(idx)

        if self.mode == "states" and self.window_size is not None:
            if isinstance(idx, int):
                if idx < 0:
                    idx += self.total_len
                if idx < 0 or idx >= self.total_len:
                    raise IndexError("index out of range")
                start = int(self._window_starts[idx])
                win = self.window_size
                frames = []
                for g in range(start, start + win):
                    si, li = self._locate_frame(g)
                    frames.append(self.maps[si][li])
                return np.stack(frames, axis=0)
            elif isinstance(idx, slice):
                start, stop, step = idx.indices(self.total_len)
                windows = [self[i] for i in range(start, stop, step)]
                return (
                    np.stack(windows, axis=0)
                    if len(windows)
                    else np.empty((0, self.window_size) + self.sample_shape[1:], dtype=self.maps[0].dtype)
                )
            else:
                raise TypeError("Invalid index type")

        # legacy modes
        if isinstance(idx, int):
            if idx < 0:
                idx += self.total_len
            if idx < 0 or idx >= self.total_len:
                raise IndexError("index out of range")
            shard_i = np.searchsorted(self.cumsum, idx, side="right") - 1
            local_idx = idx - self.cumsum[shard_i]
            return self.maps[shard_i][local_idx]

        elif isinstance(idx, slice):
            start, stop, step = idx.indices(self.total_len)
            chunks = []
            for shard_i, mm in enumerate(self.maps):
                shard_start, shard_end = self.cumsum[shard_i], self.cumsum[shard_i + 1]
                overlap_start = max(start, shard_start)
                overlap_end = min(stop, shard_end)
                if overlap_start < overlap_end:
                    local_start = overlap_start - shard_start
                    local_end = overlap_end - shard_start
                    chunks.append(mm[local_start:local_end:step])
            return (
                np.concatenate(chunks, axis=0)
                if chunks
                else np.empty((0,) + self.sample_shape, dtype=self.maps[0].dtype)
            )

        else:
            raise TypeError("Invalid index type")
# ======================================= < From ChatGPT END > =======================================




class RawTokenDataset(TorchDataset):
    """ Loads raw uint32 tokens as memmap-backed array """
    def __init__(
        self,
        data_dir,
        window_size,
        stride=1,
        filter_interrupts = False,
        # To ensure stability of action, set filter_interrupts = False, by default
        # For 'a_t = s_t+1 - s_t', sequence should consist of elements in one segment
        filter_overlaps=False,
        # To apply different algorithm for dataset with / without shards (val doesn't have any shard)
        split: Literal["train", "val"] = "train",
        states_tokenization_mode: Literal["sampling, compression"] = "compression",
        # ===================== <CHANGE> Shard selection =====================
        shard_limit: int = None,
        shard_offset: int = 0,
        # ====================================================================
    ):
        """
        Args:
            data_dir: directory with the same format as `data/train_v0` and `data/val_v0`.
                Notably, has `video.bin` and `metadata.json`
            window_size: number of frames per "video" sequence 
            
            <CR MIN>: A 'video squence' refers to a subset sampled from a longer video 

            stride: frame skip

            filter_interrupts: Under 3% of training frame sequences are the concatenation of two different clips.
                If filter_interrupts is True, will filter out these sequences using the segment ids.
                
                <CR MIN>
                Q. What does this mean by interrupt?
                A. Resulting a sequence to have data of 2 clips cropped 
                (one video to its end, the other one from its start)
            
            
            filter_overlaps: If False (default), one frame will appear in multiple examples;
                e.g. frame 0 might appear as the first frame in example 0 and also the second frame in example 15.
                If True, will filter out examples so that each frame appears at most once in the dataset.
        """
        # =========================== < Binary files fetching BEGIN > ===========================
        
        # < CHECK >
        # val dataset은 shard 없이 단독 binary 파일이라서 코드 수정 필요
        
        data_dir = Path(data_dir)
        with open(data_dir / "metadata.json") as f:
            self.metadata = json.load(f)


        if (split == "train"):
            metadata_dir = data_dir / "metadata"
            video_dir = data_dir / "video"
            segment_idx_dir = data_dir / "segment_idx"
            states_dir = data_dir / "states"
        
        elif (split == "val"):
            metadata_dir = data_dir / "metadata"
            video_dir = data_dir
            segment_idx_dir = data_dir
            states_dir = data_dir

        else: 
            raise ValueError(
                f"Invalid split: {split}. "
                "Please choose either 'train' or 'val'."
            )


        metadata_shards_all = sorted(metadata_dir.glob("metadata_*.json"))
        video_shards_all = sorted(video_dir.glob("video_*.bin"))
        states_shards_all = sorted(states_dir.glob("states_*.bin"))

        # ===================== <CHANGE> shard 범위 계산 =====================
        def select_shards(shards_all, name):
            if split == "val":
                # val은 shard가 없을 수 있으므로 그대로 반환
                return shards_all
            n = len(shards_all)
            if n == 0:
                print(f"[WARN] No shards found for '{name}' in split='{split}'.")
                return shards_all
            # offset 정규화
            off = max(0, min(shard_offset, n))
            if shard_limit is None:
                sel = shards_all[off:]
            else:
                sel = shards_all[off: off + max(0, shard_limit)]
            if len(sel) == 0:
                print(f"[WARN] After applying offset/limit, no shards selected for '{name}'. Using empty list.")
            print(f"[INFO] {name}: total={n}, offset={off}, limit={shard_limit}, selected={len(sel)}")
            return sel
        # ====================================================================

        metadata_shards = select_shards(metadata_shards_all, "metadata")
        video_shards    = select_shards(video_shards_all, "video")
        states_shards   = select_shards(states_shards_all, "states")



        # ================================= < Fetching video (Latent frames) > BEGIN =================================
        # <MIN> video: dtype = np.int32 (ref. cosmos_video_decoder.py)
        video_dtype = np.dtype("int32")

        # <MIN> Shape per sample
        # video [math.ceil(total_frame / 17) 3 32 32] // e.g. [6621 3 32 32]
        # Per sample, therefore, [3 32 32]
        video_token_shape = (3, self.metadata["h"], self.metadata["w"])
        self.data = MultiMemmap(video_shards, metadata_shards, video_dtype, video_token_shape)
        
        


        # DEBUGGING
        print(f"len(self.data): {len(self.data)}")
    
        # ================================== < Fetching video (Latent frames) > END ==================================
        

        '''
        # =========================== < Fetching segment_idx > BEGIN ===========================
        segment_idx_dtype = np.dtype("int32")
        segment_idx_shards = sorted(segment_idx_dir.glob("segment_idx_*.bin"))
        segment_shape = ()
        
        self.segment_ids = MultiMemmap(
            data_shards=segment_idx_shards,
            metadata_shards=metadata_shards,
            dtype=np.int32,
            shape_per_sample=(),          # scalar per frame
            mode="segment_idx",
        )
        # ============================ < Fetching segment_idx > END ============================
        '''


        # =========================== < Fetching states > BEGIN ==========================

        def dump_from_sequence(seq, out_dir, shard_size=8192, prefix="states_tok", dtype=np.float32):
            """
            seq[i] -> np.ndarray of shape (17, 25).
            Writes per-sample shards of shape [N, 17, 25].
            Metadata uses shard_num_frames = N (samples).
            Returns (data_shards, meta_shards).
            """
            out_root = Path(out_dir)
            out_root.mkdir(parents=True, exist_ok=True)

            buf, data_shards, meta_shards = [], [], []
            shard_idx = 0

            def flush():
                nonlocal buf, shard_idx
                if not buf:
                    return
                arr = np.stack(buf, axis=0).astype(dtype, copy=False)  # [N, 3, 25]
                bin_path  = out_root / f"{prefix}_{shard_idx:05d}.bin"
                meta_path = out_root / f"meta_{shard_idx:05d}.json"
                arr.tofile(bin_path)
                with open(meta_path, "w") as f:
                    json.dump({
                        "count": int(arr.shape[0]),
                        "shard_num_frames": int(arr.shape[0])  # treat as num_samples
                    }, f)
                data_shards.append(bin_path)
                meta_shards.append(meta_path)
                shard_idx += 1
                buf = []

            # robust loop (works for lists or memmaps)
            for i in range(len(seq)):
                item = np.asarray(seq[i], dtype=dtype)
                if item.shape != (17, 25):
                    raise ValueError(f"Expected (17,25), got {item.shape} at index {i}")
                buf.append(item)
                if len(buf) >= shard_size:
                    flush()
            flush()

            return sorted(map(Path, data_shards)), sorted(map(Path, meta_shards))

        
        states_dtype = np.dtype("float32")
        
        states_raw = MultiMemmap(
            data_shards=states_shards,
            metadata_shards=metadata_shards,
            dtype=np.float32,
            shape_per_sample=(25,),       # per-frame shape (중요!)
            mode="states",
            window_size=17,
            window_stride=17,
            end_align=True,       # 세그먼트 적용
            segment_metadata_shards=metadata_shards,       # (없으면 states와 동일 meta 사용)
            segment_dtype=np.int32,
        )

        # DEBUGGING 
        # print(f"len(states_raw): {len(states_raw)}")

        # < CHECK > Remove the Error after implementing action compressor
        if states_tokenization_mode == "compression":
            self.states_tokenizer = self.states_compressor
        elif states_tokenization_mode == "sampling":
            self.states_tokenizer = self.states_sampler
        else:
            raise ValueError(
                f"Invalid states_tokenization_mode: {states_tokenization_mode}. "
                "Please choose either 'sampling' or 'compression'."
            )

        print("Tokenizing states..")
        # states = [B 3 J]
        # Memmap broken, TO BE COVERED
        states_tokenized = self.states_tokenizer(states_raw, window_size = 17)
        print("States Tokenization Finished!")
        print(f"=> states_tokenized: {states_tokenized.shape}")

        # Refactoring required 
        # tok_dir = data_dir / "states_tokenized_3x25"
        tok_dir = data_dir / "states_17x25"
        tok_data_shards, tok_meta_shards = dump_from_sequence(states_tokenized, tok_dir)


        self.states = MultiMemmap(
            data_shards=tok_data_shards,
            metadata_shards=tok_meta_shards,
            dtype=np.float32,
            shape_per_sample=(17, 25),
            mode="video",            # <- generic per-sample path
            frames_per_sample=1,     # one record == one sample
            window_size=None,        # ensure windowing is OFF
            window_stride=None,
        )
        # ============================ < Fetching states > END ============================

        # ============================ < Concatenating sequences to 6 frames > BEGIN ============================
        def write_sharded_multimemmap(
            out_root: Path,
            stream,                 # yields (video6, states6)
            video6_shape: tuple,    # (6, H, W)
            states6_shape: tuple,   # (6, J)
            shard_size: int = 8192,
            prefix: str = "data6",
            dtype_video=np.int32,
            dtype_states=np.float32,
        ):
            """
            Write two synchronized memmap datasets (video6, states6) in shards.

            stream must yield tuples:
            video6  : np.ndarray with shape == video6_shape,  dtype castable to dtype_video
            states6 : np.ndarray with shape == states6_shape, dtype castable to dtype_states

            Returns:
            video6_shards  : [Path, ...]
            states6_shards : [Path, ...]
            meta_shards    : [Path, ...]   # JSON with {"shard_num_frames": n}
            """
            out_root = Path(out_root)
            out_root.mkdir(parents=True, exist_ok=True)

            video6_shards, states6_shards, meta_shards = [], [], []
            buf_v, buf_s = [], []
            shard_idx = 0

            def _flush():
                nonlocal buf_v, buf_s, shard_idx
                if not buf_v:
                    return
                n = len(buf_v)
                assert n == len(buf_s), "buffer length mismatch between video and states"

                v_arr = np.asarray(buf_v, dtype=dtype_video)   # (n, 6, H, W)
                s_arr = np.asarray(buf_s, dtype=dtype_states)  # (n, 6, J)
                # validate shapes
                if v_arr.shape[1:] != tuple(video6_shape):
                    raise ValueError(f"video shard shape {v_arr.shape} tail != {video6_shape}")
                if s_arr.shape[1:] != tuple(states6_shape):
                    raise ValueError(f"states shard shape {s_arr.shape} tail != {states6_shape}")

                v_fp = out_root / f"{prefix}.video6.{shard_idx:05d}.mmap"
                s_fp = out_root / f"{prefix}.states6.{shard_idx:05d}.mmap"
                m_fp = out_root / f"{prefix}.meta.{shard_idx:05d}.json"

                # write memmaps
                vm = np.memmap(v_fp, dtype=dtype_video, mode="w+", shape=v_arr.shape)
                vm[:] = v_arr
                del vm  # flush to disk

                sm = np.memmap(s_fp, dtype=dtype_states, mode="w+", shape=s_arr.shape)
                sm[:] = s_arr
                del sm

                with open(m_fp, "w") as f:
                    json.dump({
                        "shard_num_frames": int(n),   # treat as "num_samples" for readers
                        "video6_shape": tuple(video6_shape),
                        "states6_shape": tuple(states6_shape),
                    }, f)

                video6_shards.append(v_fp)
                states6_shards.append(s_fp)
                meta_shards.append(m_fp)

                shard_idx += 1
                buf_v, buf_s = [], []

            for v6, s6 in stream:
                # quick checks (avoid silent shape drift)
                if tuple(v6.shape) != tuple(video6_shape):
                    raise ValueError(f"video6 item has shape {v6.shape}, expected {video6_shape}")
                if tuple(s6.shape) != tuple(states6_shape):
                    raise ValueError(f"states6 item has shape {s6.shape}, expected {states6_shape}")

                buf_v.append(v6)
                buf_s.append(s6)
                if len(buf_v) >= shard_size:
                    _flush()

            _flush()
            return video6_shards, states6_shards, meta_shards


        def make_adjacent_pairs(n: int):
            """Yield (i, i+1) for i in [0, n-2]."""
            for i in range(n - 1):
                yield i, i + 1


        def concat6_stream(video_mem, states_mem, *, dtype_video=np.int32, dtype_states=np.float32):
            """
            Yields (video6, states6) per pair:
            video6  : (6, H, W) int32
            states6 : (6, J)    float32
            """
            # DEBUGGING
            print(f"len(video_mem): {len(video_mem)}")
            print(f"len(states_mem): {len(states_mem)}")

            N = len(video_mem)
            assert N == len(states_mem), "length mismatch between video and states"

            for i, j in make_adjacent_pairs(N):
                v6 = np.concatenate([video_mem[i], video_mem[j]], axis=0).astype(dtype_video, copy=False)
                s6 = np.concatenate([states_mem[i], states_mem[j]], axis=0).astype(dtype_states, copy=False)
                yield v6, s6


        video_mem = self.data                # MultiMemmap: [3,H,W] int32 per sample
        states_mem = self.states              # MultiMemmap: [17,J]   float32 per sample
        H, W = self.metadata["h"], self.metadata["w"]
        J = 25   # 예시

        stream = concat6_stream(video_mem, states_mem)

        video6_shape = (6, H, W)
        # raw / NOT COMPRESSED YET
        states6_shape = (34, J)
        
        (data_dir / "data_6").mkdir(parents=True, exist_ok=True)
        out_root = data_dir / "data_6"


        video6_shards, states6_shards, meta_shards = write_sharded_multimemmap(
            out_root, stream, video6_shape, states6_shape, shard_size=8192
        )

        # Reading shards (per-sample, no windowing)
        self.video_6  = MultiMemmap(
            video6_shards,  meta_shards, np.int32,  video6_shape,
            mode="video", frames_per_sample=1
        )

        # states_6 = [B 34 25]
        self.states_6 = MultiMemmap(
            states6_shards, meta_shards, np.float32, states6_shape,
            mode="video", frames_per_sample=1   # <-- means "just load as samples"
        )
        # ============================= < Concatenating sequences to 6 frames > END =============================




        # =========================== < Sanity Check > BEGIN ===========================

        self._N = min(len(self.video_6), len(self.states_6))
        assert self._N > 0, "Empty dataset"
        # ============================ < Sanity Check > END ============================




        # ============================ < Binary files fetching END > ============================    
        '''
        # <JUNKYARD>

        # =========================== < Boundary pre-processing configuration BEGIN > ===========================
        
        # window_size = 16
        # stride=15
        self.window_size, self.stride = window_size, stride
        

        
        # Number of frames between the first and last frames of a video sequence (excluding one endpoint frame)
        # <CR MIN>
        # The number of ABSOLUTE frames between the first and last SAMPLED frames of a video squence
        # For example, if window_size=4 and stride=2 → sampled frames = [0, 2, 4, 6] → span = 6
        self.video_len = (self.window_size - 1) * self.stride



        # <CR MIN>: starting indices of valid sequences
        self.valid_start_inds = []
        for start_ind in range(len(self.data) - self.video_len):
            # Assuming `segment_ids` is monotonically increasing, a sequence is interrupted
            # if the first and last frames have different segment ids.
            
            # <CR MIN>
            # This condition skips appending when:
            # 1. filter interrupts == True
            # 2. when the first and last frames belong to different segment
            # Therefore, when filter_interrupts is true, "The filter actually interrupts."
            if not (filter_interrupts and self.segment_ids[start_ind] != self.segment_ids[start_ind + self.video_len]):
                self.valid_start_inds.append(start_ind)

        if filter_overlaps:
            # Instead of using a sliding window, use each frame at most once
            filtered_start_inds = []
            for start_ind in self.valid_start_inds:
                overlapping_start_inds = {start_ind - i * self.stride for i in range(1, self.window_size)}
                # all sequences from `overlapping_start_inds` will also contain `start_ind`,
                # so exclude sequence starting from `start_ind` if any of `overlapping_start_inds` is already being used
                # <CR MIN>: list[-n:] -> returns most recent 'n' elements 
                for existing_start_ind in filtered_start_inds[-self.window_size * self.stride:]:
                    # Bound could be improved
                    if existing_start_ind in overlapping_start_inds:
                        break
                
                # <CR MIN>
                # for - else
                # When there is a 'break' in for loop, hitting break gets the process to skip 'else'
                else:
                    filtered_start_inds.append(start_ind)
            
            self.valid_start_inds = filtered_start_inds
        # =========================== < Boundary pre-processing configuration BEGIN > ===========================
        '''


    def states_sampler(self, states_sequence_raw, window_size):
        # DEPRECATED DEPRECATED DEPRECATED
        """
        Sample the first, middle, and last frames from each sequence.
        
        *** This is just a place-holder to check whether the whole pipeline is working ***

        Args:
            actions_sequence_raw (np.ndarray or torch.Tensor): Shape [B, T, J]
            window_size (int): Number of temporal steps in the window. Default = 16
        
        Returns:
            actions_sequence_latent (same type as input): Shape [B, 3, J]
        """
        # First, middle, and last indices
        sample_indices = np.array([0, window_size // 2, window_size - 1])

        states_sequence_latent = np.array(states_sequence_raw)[:, sample_indices, :]

        return states_sequence_latent


    def states_compressor(self, states_sequence_raw, window_size):
        """
        compression to be handled on the model
        - Just returning raw data
        """
        states_sequence_latent = np.array(states_sequence_raw)
        return states_sequence_latent


    def __len__(self):
        # <CR MIN> The number of valid sequences
        return len(self.video_6)

    def __getitem__(self, idx):
        """
        Returns a flattened sequence of tokens representing `self.window_size` frames,
        spaced `self.stride` apart.

        <CR MIN> Indexing with sequence idx
        """
        
        if not (0 <= idx < self._N):
            
            # DEBUGGING
            print(f"idx {idx} out of [0,{self._N})")
            print(f"video T: {len(self.video_6[idx])}, state T: {len(self.states_6[idx])}")
            breakpoint()
            # DEBUGGING

            # raise IndexError(f"idx {idx} out of [0,{self._N})")
        
        
        # <MIN> x = [6, 32, 32]
        x = torch.from_numpy(self.video_6[idx].astype(np.int64))
        x = x.flatten()
        
        # <CR MIN>: Initializing mask that it can be set to zero later for masking
        attention_mask = torch.ones_like(x)

        # <MIN> states = [6, 25]
        states = torch.from_numpy(self.states_6[idx].astype(np.float32))

        
        # <CR MIN> The input 'features' of collator_fn is this dict
        return {
            "input_ids": x,                    # [T*H*W], int64
            "labels": x,                       # [T*H*W], int64
            "attention_mask": attention_mask,  # [T*H*W], int64
            "states": states,                  # [T, J(=25)], float32
        }

# <CR MIN> (In train.py) collator_fn = get_maskgit_collator (without llama)
# maskgit stands for, Masked Generative Image Transformer


def get_maskgit_collator(config: GenieConfig):
    mask_token_id = config.image_vocab_size
    h = w = math.isqrt(config.S)

    def collate_fn(features) -> dict[str, torch.Tensor]:
        # during training, map (z_0, z_1', z_2') -> (null, z_1, z_2)
        # (z_0, z_1') -> (null, z_1) is the diffusion operator on z_1' -> z_1

        # <CR MIN> By default, the number of sequences this function gets is 4 (args.per_device_train_batch_size)
        # Therefore, features include the following:

        # [
        #     {   # sample 0 (sequence 1)
        #         "input_ids": tensor([...], shape=[S*H*W]),
        #         "labels": tensor([...], shape=[S*H*W]),
        #         "attention_mask": tensor([...], shape=[S*H*W]),
        #         "states": tensor([...], shape=[S, 25]),
        #         "actions": tensor([...], shape=[S, 25])
        #     },
        #     {   # sample 1 (sequence 2)
        #         "input_ids": tensor([...], shape=[S*H*W]),
        #         "labels": tensor([...], shape=[S*H*W]),
        #         "attention_mask": tensor([...], shape=[S*H*W]),
        #         "states": tensor([...], shape=[S, 25]),
        #         "actions": tensor([...], shape=[S, 25])
        #     },
        #     {   # sample 2 (sequence 3)
        #         ... same structure ...
        #     },
        #     {   # sample 3 (sequence 4)
        #         ... same structure ...
        #     }
        # ]
        # NOTE: B means the number of sequences


        # ===================================== < Processing states > BEGIN =====================================
        # states = [B T 25]
        states = torch.stack([ex["states"] for ex in features])
        # ====================================== < Processing states > END ======================================

        # ========================================= < Processing input_ids > BEGIN =========================================
        # <CR MIN> input_ids = [B T*H*W]
        input_ids = torch.stack([ex["input_ids"] for ex in features])
        device = input_ids.device
        # <CR MIN> config.T = 16 (=Temporal sequence length)
        # <CR MIN> b: the number of batch (= the number of dictionaries in 'features')
        # < CHECK > Don't know why, but config.T does not change from 16. Therefore, hard-coded to 3
        x_THW = rearrange(input_ids, "b (t h w) -> b t h w", b=len(features), t=6,
                          h=h, w=w)
        # ========================================= < Processing input_ids > END =========================================
    

        labels = x_THW.clone()
        x_THWC = factorize_token_ids(x_THW, config.num_factored_vocabs, config.factored_vocab_size)

        # ===================================== < Masking Frames > BEGIN =====================================

        # As done in Copilot-4D paper, add random noise sampled with a random rate between 0% and `config.max_corrupt_rate`
        # < CR MIN > torch.rand returns value [0, 1)
        r = torch.rand(x_THWC.size(), device=device)
        u01 = torch.rand((), device=device)
        # =================================== < CR MIN > Token ID corruption BEGIN ===================================
        random_patches_mask = r < config.max_corrupt_rate * u01

        random_values = torch.randint(low=0, high=config.factored_vocab_size, size=x_THWC.size(),
                                      dtype=torch.long, device=device)

        # < CR MIN > Adding some noises on randomly sampled latent positions with random token ids                     
        x_THWC[random_patches_mask] = random_values[random_patches_mask]
        # ==================================== < CR MIN > Token ID corruption END ====================================
        
        
        # < MIN > Masking from index 3 -> But masking on index 3 happens on train.py
        first_masked_frame = 3
        
        '''
        mask = torch.zeros(1)
        c = 0
        while mask.max() == 0:  

            mask_prob_T = 0.2       # started from 0.2 and tune it up (TO BE TUNED)

            # Applying random mask only on the first frame among the masked ones
            r = torch.rand_like(x_THW[:, first_masked_frame], dtype=torch.float)
            # <CR MIN> mask = [B T H W]
            mask = r < mask_prob_T
            c += 1

        # < CR MIN > Happens when we get extremely unlucky and get no mask applied
        if c > 1:
            print(f"Generated mask {c} > 1 times.")
        '''

        x_THW = unfactorize_token_ids(x_THWC, config.num_factored_vocabs, config.factored_vocab_size)
        # x_THW[:, first_masked_frame][mask] = mask_token_id
        x_THW[:, (first_masked_frame + 1):, :, :] = mask_token_id
        # ===================================== < Masking Frames > END =====================================
        
        return {
            # < CHECK > Mask to be applied in train.py
            "input_ids": rearrange(x_THW, "b t h w -> b (t h w)"),
            # "input_ids": rearrange(x_THW, "b t h w -> b (t h w)"),
            "labels": rearrange(labels, "b t h w -> b (t h w)"),
            "states": states,                # [B, T, 25], float32
        }

    return collate_fn
