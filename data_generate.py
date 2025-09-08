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


class RawTokenDatasetGenerate(TorchDataset):
    """ Loads raw uint32 tokens as memmap-backed array """
    def __init__(
        self,
        data_dir, # data_test/test_v2.0
        window_size,
        stride=1,
    ):
        # =================================== < utils > BEGIN ===================================
        def load_bin(bin_path: Path, shape, dtype):
            """
            Load one .bin file containing int32 video tokens into a numpy array.

            Args:
                bin_path (Path): path to .bin file
                shape (tuple): shape of the stored array
                dtype (np.dtype): data type (default: int32)

            Returns:
                np.ndarray of given shape and dtype
            """
            arr = np.fromfile(bin_path, dtype=dtype)
            expected_size = np.prod(shape)
            if arr.size != expected_size:
                raise ValueError(
                    f"Size mismatch: file has {arr.size} elements, "
                    f"but expected {expected_size} for shape {shape}"
                )
            return arr.reshape(shape)

        def load_all_data(shard_paths, shape, dtype):
            data = []
            for p in shard_paths:
                # shape => entity-wise shape
                data.append(load_bin(p, shape=shape[1:], dtype=dtype))
            return np.stack(data, axis=0)   # shape: [num_shards, 450, 3, 32, 32]
        # ==================================== < utils > END ====================================


        data_dir = Path(data_dir)

        video_dir = data_dir / "videos"
        states_dir = data_dir / "robot_states"
    
        video_shards = sorted(video_dir.glob("video_*.bin"))
        states_shards = sorted(states_dir.glob("states_*.bin"))

        # ================================= < Fetching video (Latent frames) > BEGIN =================================
        # <MIN> video: dtype = np.int32 (ref. cosmos_video_decoder.py)
        video_dtype = np.dtype("int32")
        states_dtype = np.dtype("float32")

        # <MIN> Shape per sample
        # video [math.ceil(total_frame / 17) 3 32 32] // e.g. [6621 3 32 32]
        # Per sample, therefore, [3 32 32]
        
        # HARD CODE - batch size to be 450
        video_shape = (450, 3, 32, 32)
        states_shape = (450, 64, 25)

        # video_3 = [450 T(3) 32 32]
        video_3 = load_all_data(video_shards, shape = video_shape, dtype = video_dtype)

        mask_token_id = 64000
        mask_frames = np.full((450, 3, 32, 32), mask_token_id, dtype=np.int32)

        # video_6 = [450 T(6) 32 32] 
        # Mask frames attached
        self.video_6 = np.concatenate([video_3, mask_frames], axis=1)

        # states_raw_64 = [450 T(64) 25]
        states_raw_64 = load_all_data(states_shards, shape = states_shape, dtype = states_dtype)
        
        # states_raw_34 = [450 T(34) 25]
        self.states_6 = states_raw_64[:, :34, :]


    def __len__(self):
        # <CR MIN> The number of valid sequences
        return len(self.video_6)

    def __getitem__(self, idx):
 
        # <MIN> x = [3, 32, 32]
        x = torch.from_numpy(self.video_6[idx].astype(np.int32))

        # <MIN> states = [6, 25]
        states = torch.from_numpy(self.states_6[idx].astype(np.float32))

        # <CR MIN> The input 'features' of collator_fn is this dict
        return {
            "input_ids": x,                    # [T*H*W], int32
            "labels": x,                       # [T*H*W], int32
            "states": states,                  # [T, J(=25)], float32
        }


