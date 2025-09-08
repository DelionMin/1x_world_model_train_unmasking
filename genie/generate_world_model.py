"""
Example usage: See https://github.com/1x-technologies/1xgpt?tab=readme-ov-file#1x-genie-baseline
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]   # parent of genie/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_generate import RawTokenDatasetGenerate
from genie.st_mask_git import STMaskGIT

# STRIDE = 15


def parse_args():
    parser = argparse.ArgumentParser(description="Generates samples (as tokens) from GENIE model. "
                                                 "Optionally visualizes these tokens as GIFs or comics.")
    parser.add_argument(
        "--val_data_dir", type=str, default="../data_test/test_v2.0",
        help="A directory with video data, should have a `metadata.json` and `video.bin` We generate using the first frames of this dataset."
    )
    parser.add_argument(
        "--checkpoint_dir", type=str,
        help="Path to a HuggingFace-style checkpoint."
    )
    parser.add_argument(
        "--output_dir", type=str, default="../data_test/test_v2.0/world_model_predictions",
        help="Directory to save generated outputs."
    )
    parser.add_argument(
        "--num_prompt_frames", type=int, default=3, help="The number of context frames."
    )
    parser.add_argument(
        "--window_size", type=int, default=6,
        help="Will generate `window_size - num_prompt_frames` frames."
    )
    parser.add_argument(
        "--example_ind", type=int, default=0,
        help="The index in the dataset of the example to generate on."
    )
    '''
    parser.add_argument(
        "--teacher_force_time", action="store_true",
        help="If True, teacher-forces generation in time dimension."
    )
    '''
    parser.add_argument(
        "--maskgit_steps", type=int, default=8, help="Number of MaskGIT sampling steps."
    )
    parser.add_argument(
        "--temperature", type=float, default=0,
        help="Sampling temperature. If `temperature` <= 1e-8, will do greedy sampling."
    )

    return parser.parse_args()

@torch.no_grad()
def main():
    args = parse_args()

    # num_prompt_frames = 3 / window_size = 6
    assert args.num_prompt_frames <= args.window_size
    # <CR MIN> Specified split to be "val"
    
    # input_ids [B T(6) 32 32] - Mask frames attached
    # states [B T(34) 25] 
    val_dataset = RawTokenDatasetGenerate(args.val_data_dir, window_size=args.window_size, stride=1).to("cuda")

    # HARD CODED TO BE 32    
    latent_side_len = 32

    # Load the model checkpoint
    # in args.checkpoint_dir, you can just put checkpoint directory directly since it is already in the huggingface format 
    model = STMaskGIT.from_pretrained(args.checkpoint_dir).to("cuda")
    model.eval()

    for step in range (450):
        logits = []
        values_top500_stack = []
        indices_top500_stack = []

        # prompt_THW = [B(1) T(6) H W]
        prompt_THW = val_dataset[step]["input_ids"].unsqueeze(0)
        # < In case of torch not working - Numpy counterpart>
        # prompt_THW = val_dataset[step]["input_ids"]
        # prompt_THW = np.expand_dims(prompt_THW, axis=0)


        # prompt_states_raw_TJ = [B(1) T(34) J(25)]
        prompt_states_raw_TJ = val_dataset[step]["states"].unsqueeze(0)
        # < In case of torch not working - Numpy counterpart>
        # prompt_states_raw_TJ = val_dataset[step]["states"]
        # prompt_states_raw_TJ = np.expand_dims(prompt_states_raw_TJ, axis=0)

        # timestep: frame step
        # args.num_prompt_frames: 3
        # args.window_size: 6
        for timestep in range(args.num_prompt_frames, args.window_size):
            
            # samples_HW: [B(1) H W]
            # logits_CHW: [B(1) C H W]
            samples_HW, logits_CHW = model.maskgit_generate_world_model(
                prompt_THW, prompt_states_raw_TJ, out_t=timestep, maskgit_steps=args.maskgit_steps, temperature=args.temperature,
                unmask_mode = "greedy",
                # "greedy" or "random" // greedy tends to copy previous scene, so random can be considered
            )

            logits_HWC = logits_CHW.permute(1, 2, 0)

            # values_top500 = [B, H, W, 500]  / float32
            # indices_top500 = [B, H, W, 500] / int32
            values_top500 , indices_top500 = torch.topk(logits_HWC, k=500, dim=3, largest=True, sorted=True)

            values_top500_stack.append(values_top500)
            indices_top500_stack.append(indices_top500)

            prompt_THW[:, timestep] = samples_HW
        
        values_top500_stack = torch.stack(values_top500_stack, dim=0)
        indices_top500_stack = torch.stack(indices_top500_stack, dim=0)

        # DEBUGGING - 저장 전에 차원 확인 [3 32 32 500] 이어야 한다
        print(f"values_top500_stack.shape: {values_top500_stack.shape}")
        print(f"indices_top500_stack.shape: {indices_top500_stack.shape}")
        breakpoint()
        # DEBUGGING - 저장 전에 차원 확인 [3 32 32 500] 이어야 한다


        # write to output
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        np.savez(output_dir / "prediction_{step}", values = values_top500_stack, indices = indices_top500_stack)


    with open(output_dir / "metadata.json", "w") as f:
        json.dump(vars(args) | val_dataset.metadata | {
            "num_images": len(val_dataset),
            "h": latent_side_len,
            "w": latent_side_len,
            "t": args.window_size,
        }, f)

if __name__ == "__main__":
    main()
