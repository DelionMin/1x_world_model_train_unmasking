import json
import math
import os
import random
from pathlib import Path
from typing import Literal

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

class MultiMemmap:
    def __init__(self, data_shards, metadata_shards, dtype, shape_per_sample, 
    mode: Literal["video", "states", "segment_idx"] = "video"):
        """
        data_shards      : list of paths to .bin shards
        metadata_shards  : list of paths to .json metadata shards
        dtype            : np.dtype of stored data
        shape_per_sample : tuple of sample shape (can be empty tuple for scalar)
        """
        self.shape_per_sample = tuple(shape_per_sample)
        self.ndim = len(shape_per_sample)

        # Load metadata
        
        # <MIN> Cummulated sum of each shard
        # length: [100, 200, 300, 400]
        # cum_sum: [0, 100, 300, 600, 1000]
        
        self.lengths = []
        self.cumsum = [0]

        self.maps = []

        for data_fp, meta_fp in zip(sorted(data_shards), sorted(metadata_shards)):
            meta = json.load(open(meta_fp))
            
            # NOT UNDERSTOOD -> 일단 전체 프레임 개수 17 나눈 뒤 올림해서 latent frame token 만듦
            num_samples = meta["shard_num_frames"]
            num_samples = math.ceil(num_samples / 17)

            self.lengths.append(num_samples)
            self.cumsum.append(self.cumsum[-1] + num_samples)

            # Memory-map this shard
            mm = np.memmap(data_fp, dtype=dtype, mode="r")
            # <MIN> Checks the flattened length IAW shape passed as an argument
            expected_size = num_samples * (np.prod(self.shape_per_sample) if self.shape_per_sample else 1)
            if mm.size != expected_size:
                raise ValueError(f"Shard {data_fp} has size {mm.size}, "
                                 f"expected {expected_size} for {num_samples} samples")
            # <MIN> Concatenating batch size after confirming the file is valid
            new_shape = (num_samples,) + self.shape_per_sample
            mm = mm.reshape(new_shape)
            self.maps.append(mm)

        self.total_len = self.cumsum[-1]

    def __len__(self):
        return self.total_len

    def __getitem__(self, idx):

        # Handle single index
        if isinstance(idx, int):
            if idx < 0:
                idx += self.total_len
            if idx < 0 or idx >= self.total_len:
                raise IndexError("index out of range")

            # <MIN> searchsorted -> finds out which partition the idx belongs to
            # arr = np.array([0, 1000, 1800, 3000])            
            # print(np.searchsorted(arr, 1000, side="left"))   # 1
            # print(np.searchsorted(arr, 1000, side="right"))  # 2
            shard_i = np.searchsorted(self.cumsum, idx, side="right") - 1
            local_idx = idx - self.cumsum[shard_i]
            return self.maps[shard_i][local_idx]

        # Handle slice
        elif isinstance(idx, slice):
            start, stop, step = idx.indices(self.total_len)
            chunks = []
            for shard_i, mm in enumerate(self.maps):
                shard_start, shard_end = self.cumsum[shard_i], self.cumsum[shard_i+1]
                overlap_start = max(start, shard_start)
                overlap_end = min(stop, shard_end)
                if overlap_start < overlap_end:
                    local_start = overlap_start - shard_start
                    local_end = overlap_end - shard_start
                    chunks.append(mm[local_start:local_end:step])
            return np.concatenate(chunks, axis=0)

        else:
            print(f"Error! idx: {idx}")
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
        action_tokenization_mode: Literal["sampling, compression"] = "compression",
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
        # ================================== < Fetching video (Latent frames) > END ==================================
        


        # <MIN> dtypes compilation
        # segment_idx: dtype = np.int32 (ref. unpack_data_val.py)
        # states: dtype = np.float32 (ref. unpack_data_val.py)

        '''
        # <MIN> Since videos are already saved in separate shared, segment_ids can be discarded

        segment_idx_dtype = np.dtype("int32")
        segment_idx_shards = sorted(segment_idx_dir.glob("segment_idx_*.bin"))
        segment_shape = ()
        self.segment_ids = MultiMemmap(segment_idx_shards, metadata_shards, segment_idx_dtype, segment_shape)
        '''

        states_dtype = np.dtype("float32")
        # <MIN> states per sample (1 sequence)
        states_raw_shape = (17, 25)



        # < CHECK > Remove the Error after implementing action compressor
        if action_tokenization_mode == "compression":
            raise NotImplementedError("Action compression not implemented yet!")
            # self.action_tokenizer = self.action_compressor
        elif action_tokenization_mode == "sampling":
            self.action_tokenizer = self.action_sampler
        else:
            raise ValueError(
                f"Invalid action_tokenization_mode: {action_tokenization_mode}. "
                "Please choose either 'sampling' or 'compression'."
            )

        actions_sequence_dir = data_dir / "actions" / action_tokenization_mode

        print("Sharding actions..")
        actions_sequence_shards = save_actions_sequence_shard(
            states_shards, metadata_shards, states_dtype, actions_sequence_dir, window_size = 17, feature_dim = 25)
        print("Sharding actions finished!")

        # <MIN> actions_sequence_raw = [B 16 J]
        actions_dtype = np.dtype("float32")
        actions_raw_shape = (16, 25)

        print("Memmapping actions..")
        actions_sequence_raw = MultiMemmap(actions_sequence_shards, metadata_shards, actions_dtype, actions_raw_shape)
        print("Memmapping actions finished!")

        # <MIN> self.actions = [B 3 J]
        # NOTE: actions_raw_shape = [16, 25]
        print("Tokenizing actions..")
        self.actions = self.action_tokenizer(actions_sequence_raw, window_size = 16)
        print("Action Tokenization Finished!")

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


    def action_sampler(self, actions_sequence_raw, window_size):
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

        actions_sequence_latent = np.array(actions_sequence_raw)[:, sample_indices, :]

        return actions_sequence_latent


    def action_compressor(self, states_sequence_raw, window_size):
        pass
        # return actions_sequence_latent
        # TO BE DEFINED LATER ON


    def __len__(self):
        # <CR MIN> The number of valid sequences
        return len(self.data)

    def __getitem__(self, idx):
        """
        Returns a flattened sequence of tokens representing `self.window_size` frames,
        spaced `self.stride` apart.

        <CR MIN> Indexing with sequence idx
        """
        # <MIN> x = [3, 32, 32]
        x = torch.from_numpy(self.data[idx].astype(np.int64))
        x = x.flatten()
        
        # <CR MIN>: Initializing mask that it can be set to zero later for masking
        attention_mask = torch.ones_like(x)

        actions = torch.from_numpy(self.actions[idx].astype(np.float32))

        
        # <CR MIN> The input 'features' of collator_fn is this dict
        return {
            "input_ids": x,                    # [T*H*W], int64
            "labels": x,                       # [T*H*W], int64
            "attention_mask": attention_mask,  # [T*H*W], int64
            #"states": states_seq,              # [T, J(=25)], float32
            "actions": actions,                # [T, J(=25)], float32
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


        # ===================================== < Processing states / actions > BEGIN =====================================
        # action = [B T 25]
        actions = torch.stack([ex["actions"] for ex in features])
        # states = [B T 25]
        # states_seq = torch.stack([ex["states"] for ex in features])
        # ====================================== < Processing states / actions > END ======================================

        # ========================================= < Processing input_ids > BEGIN =========================================
        # <CR MIN> input_ids = [B T*H*W]
        input_ids = torch.stack([ex["input_ids"] for ex in features])
        device = input_ids.device
        # <CR MIN> config.T = 16 (=Temporal sequence length)
        # <CR MIN> b: the number of batch (= the number of dictionaries in 'features')
        # < CHECK > Don't know why, but config.T does not change from 16. Therefore, hard-coded to 3
        x_THW = rearrange(input_ids, "b (t h w) -> b t h w", b=len(features), t=3,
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

        # < MIN > Masking every frame
        first_masked_frame = 0

        mask = torch.zeros(1)
        c = 0
        while mask.max() == 0:  # We could get unlucky and mask no tokens?
            # per-minibatch, per-frame masking probability (could try variable masking rate from MUSE)
            
            # <CHECK> Hard-coded config.T to be 3, due to an issue in config.py not applying the updated value
            # mask_prob_T = cosine_schedule(torch.rand(len(features), config.T - first_masked_frame, 1, 1)) // ORIGINAL
            # <CR MIN> cosine_schedule returns cos(x) for the values in [0, 1]
            # <CR MIN> torch.rand returns values in (0, 1) in the dimension given for its argument
            
            # < CHECK > Since CA requires less mask(high Q.var) after Spatio-temporal self-attentions
            # mask_prob_T = cosine_schedule(torch.rand(len(features), 3 - first_masked_frame, 1, 1))
            # NOT AN APPROPRIATE WAY TO APPLY COSINE SCHEDULING 

            mask_prob_T = 0.2       # started from 0.2 and tune it up (TO BE TUNED)


            r = torch.rand_like(x_THW[:, first_masked_frame:], dtype=torch.float)
            # <CR MIN> mask = [B T H W]
            mask = r < mask_prob_T
            c += 1

        # < CR MIN > Happens when we get extremely unlucky and get no mask applied
        if c > 1:
            print(f"Generated mask {c} > 1 times.")

        x_THW = unfactorize_token_ids(x_THWC, config.num_factored_vocabs, config.factored_vocab_size)
        x_THW[:, first_masked_frame:][mask] = mask_token_id
        # ===================================== < Masking Frames > END =====================================
        
        return {
            # < CHECK > Mask to be applied in train.py
            "input_ids": rearrange(labels, "b t h w -> b (t h w)"),
            # "input_ids": rearrange(x_THW, "b t h w -> b (t h w)"),
            
            "labels": rearrange(labels, "b t h w -> b (t h w)"),
            #"states": states_seq,              # [B, T, 25], float32
            "actions": actions,                # [B, T, 25], float32
        }

    return collate_fn
