# <CUSTOMIZED LEGEND>
# CODE READING (SEUNGGI MIN): Additional explanations for better understandings
# <CR MIN>: Stands for CODE READING MIN, just a simplified notation for 'CODE READING (SEUNGGI MIN) 
# NOT UNDERSTOOD: Not understood, to be researched more
# LOGICAL FLAW: Possible logical flaw
# OPTIMIZATION STEP: Step in the unit of optimization step (After gradient accumulation) // e.g. completed_step
# MINI-BATCH STEP: Step in the unit of mini-batch step summing up to 1 single optimization step // e.g. resume_step
# PROCESS LOCAL: variables that are assigned for local process in GPU
# < CHECK >: 추후 수정할 부분, 편의상 한글로 작성
# ===============================================================================================================================
import argparse
import contextlib
import logging
import math
import os
import time

import matplotlib
import mup
import numpy as np
import torch
import torchvision.transforms.functional as transforms_f
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from einops import rearrange
from lpips import lpips
from torch.utils.data import DataLoader
import torch.nn.functional as F
from tqdm.auto import tqdm
import transformers
from transformers import (
    default_data_collator,
    get_scheduler,
)
from typing import Tuple, Optional, Union


from data import RawTokenDataset, get_maskgit_collator
from eval_utils import decode_tokens, compute_lpips
from genie.st_mask_git import GenieConfig, STMaskGIT
# from llama.config import LlamaConfig1X
# from llama.modeling_llama_mup import LlamaForCausalLM
from visualize import decode_latents_wrapper
from genie.cosine_scheduler import CosineMaskScheduler

matplotlib.use("Agg")
from matplotlib import pyplot as plt

torch.set_float32_matmul_precision("medium")
logger = get_logger(__name__)


def parse_args():
    # parser = argparse.ArgumentParser(description="Train a MaskGIT or Llama-style LLM on video generation.")
    parser = argparse.ArgumentParser(description="Train a spatial-temporal MaskGIT-style model on video generation.")
    
    # =========================================================================================================================
    # CODE READING (SEUNGGI MIN)
    # 'add_argument' method defines expected command line arguments for the parser (e.g. --train_data_dir /home/minsk0725/...)
    # 'add_argument' configures the parser object adding some options for arguments 
    
    # args = parser.parse_args()
    # all the data given after each command line option are stored in attributes 
    # These attribute names are drived from the command line option names with dashes('-') converted to underscores('_')
    # (e.g --train-data-dir -> args.train_data_dir )
    # =========================================================================================================================

    # Data
    parser.add_argument(
        "--train_data_dir", type=str, default="data/train_v2.0",
        help="Directory containing tokenized data, should have a `video.bin`, `metadata.json` and `segment_ids.json`."
    )
    parser.add_argument(
        "--val_data_dir", type=str, default="data/val_v2.0",
        help="Directory containing tokenized data, should have a `video.bin`, `metadata.json` and `segment_ids.json`."
    )


    # <MIN> Setting states_tokenization_mode
    parser.add_argument(
        "--states_tokenization_mode", type=str, default="compression",
        help="States tokenization_mode, please use 'sampling' before implementing states compressor"
    )

    # Shard fetching size configuration
    parser.add_argument(
        "--shard_limit", type=int, default=10,
        help="Index of the last shard to fetch"
    )
    parser.add_argument(
        "--shard_offset", type=int, default=0,
        help="Index of the first shard to fetch"
    )

    parser.add_argument(
        "--window_size",
        type=int,
        default=17,
        help="Number of frames to in a sequence.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=15,
        help="Difference in frame count between consecutive frames in a sequence.",
    )
    parser.add_argument(
        "--filter_overlaps",
        action="store_true",
        help=(
            "Whether to filter repeated frames in the train dataset (`filter_overlaps` always true for the val set). "
            "Filtering essentially makes the training dataset less correlated but ~16x smaller, "
            "see the `filter_overlaps` argument in `RawTokenDataset` for details.")
        ,
    )

    # Model
    parser.add_argument(
        "--llama_config",
        type=str,
        default=None,
        help="`transformers.LlamaConfig` json. "
             "E.g. https://huggingface.co/1x-technologies/Llama_1B_v0/blob/main/config.json",
    )
    parser.add_argument(
        "--genie_config",
        type=str,
        default="genie/configs/magvit_n32_h8_d256.json",
        help="GenieConfig json."
    ),
    parser.add_argument(
        "--warmstart_path",
        type=str,
        default=None,
        help="A path to a checkpoint to warmstart a model from, possibly not trained on the same dataset, "
             "will resize embeddings if needed.",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="If the training should continue from a checkpoint folder.",
    )

    # Training
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=4,
        help="Batch size (per device) for the training dataloader.",
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=4,
        help="Batch size (per device) for the evaluation dataloader.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )

    # MaskGIT cosine scheduler

    parser.add_argument(
        "--maskgit_steps",
        type=int,
        default=8,
        help="Number of updates steps unmask MaskGIT in training",
    )

    parser.add_argument(
        "--mask_ratio_init",
        type=float,
        default=0.8,
        help="Number of updates steps unmask MaskGIT in training",
    )


    parser.add_argument(
        "--gradient_checkpointing",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument("--weight_decay", type=float, default=0.0, help="Weight decay to use.")
    parser.add_argument("--num_train_epochs", type=int, default=1, help="Total number of training epochs to perform.")
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform. If provided, overrides num_train_epochs.",
    )
    # For faster training, set the number of val batches to be 400 (100 steps) 
    parser.add_argument(
        "--max_eval_steps",
        type=int,
        default=int(30),
        help="Only evaluate on `max_eval_steps` batches of validation data per process, faster.",
    )
    # DEPRECATED
    parser.add_argument(
        "--eval_every_n_steps",
        type=int,
        default=1000,
        help="Eval every N training steps.",
    )
    parser.add_argument(
        "--vis_every_n_steps",
        type=int,
        default=1000,
        help="Visualize every N training steps.",
    )
    parser.add_argument(
        "--lr_scheduler_type",
        type=str,
        default="linear",
        help="The scheduler type to use.",
        choices=["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup", "custom_cosine"],
    )
    parser.add_argument(
        "--num_warmup_steps", type=int, default=0, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.0,
        help="Threshold to clip gradients.",
    )
    parser.add_argument(
        "--attention_dropout",
        type=float,
        default=0.0,
        help="Attention dropout prob.",
    )
    parser.add_argument(
        "--adam_beta_1",
        type=float,
        default=0.9,
    )
    parser.add_argument(
        "--adam_beta_2",
        type=float,
        default=0.999,
    )
    parser.add_argument(
        "--adam_eps",
        type=float,
        default=1e-8,
    )

    # Misc
    # <MIN> Default is not supposed to work here, but just as a note, I used default value
    parser.add_argument("--output_dir", type=str, default="checkpoints",
        required=True, help="Where to store the model checkpoints.")
    
    # <CR MIN> args.checkpointing_steps gets input as (1. "epoch"), 
    # (2. checkpointing_steps // int, interval of steps to save checkpoint)

    parser.add_argument(
        "--checkpointing_steps",
        type=str,
        default="10000",
        help="Whether the various states should be saved at the end of every n steps, or 'epoch' for each epoch.",
    )
    parser.add_argument("--seed", type=int, default=42, help="A seed for reproducible training.")
    parser.add_argument(
        "--overfit_first_batch",
        action="store_true",
        help=(
            "Debug option that trains and validates on only the first batch of the training dataset."
        ),
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="wandb",
        help="The integration to report the results and logs to.",
    )
    parser.add_argument(
        "--mu_transfer",
        action="store_true",
        help="If specified, will train with mu transfer reparametrizations. Only supports Llama models."
    )
    parser.add_argument(
        "--no_compile",
        action="store_true",
        help="If specified, will not compile the model."
    )

    args = parser.parse_args()

    return args


def save_checkpoint(model, accelerator, args, filename):
    """
    filename: `save_path = os.path.join(args.output_dir, filename)`
    """
    unwrapped_model = accelerator.unwrap_model(model)
    save_path = os.path.join(args.output_dir, filename)

    if accelerator.is_main_process:
        unwrapped_model.save_pretrained(
            save_path, is_main_process=accelerator.is_main_process, save_function=accelerator.save
        )
        accelerator.save_state(save_path)


@torch.no_grad()
def visualize(accelerator, model, dataloader, window_size, metrics_prefix="eval", max_steps=1):
    """
    Visualizes model's autoregressive generation outputs, logged to wandb.

    metrics_prefix: each metric is logged as f"{metrics_prefix}_{metric_key}". Also used in name of wandb figure.
    """
    accelerator.wait_for_everyone()
    unwrapped_model = accelerator.unwrap_model(model)

    
    decode_latents = decode_latents_wrapper()  # re-initializing every time to save memory
    if accelerator.is_main_process:
        lpips_alex = lpips.LPIPS(net="alex")  # Calculate LPIPS w/ AlexNet, the fastest option
        metrics = {"ar_lpips": []}


    # < MIN > Due to issues on loading dataloader.dataset, hard coded the latent_side_len to be 32
    # metadata = dataloader.dataset.metadata // original
    # latent_side_len = metadata["s"] // original
    latent_side_len = 32


    unwrapped_model.eval()
    for step, batch in enumerate(dataloader):
        # Note: hardcoding 4 image cap for faster inference on small models
        reshaped_labels = rearrange(batch["labels"][:4], "b (t s) -> b t s", t=window_size).to(accelerator.device)  # `s` is really `(h, w)`

        num_prompt_frames = window_size // 2  # hardcoding half of frames for context
        num_new_tokens = latent_side_len ** 2 * (window_size - num_prompt_frames)
        prompt_input_ids = rearrange(reshaped_labels[:, :num_prompt_frames], "b t s -> b (t s)")
        outputs = unwrapped_model.generate(input_ids=prompt_input_ids, attention_mask=torch.ones_like(prompt_input_ids),
                                           max_new_tokens=num_new_tokens, min_new_tokens=num_new_tokens)
        output_tokens = rearrange(outputs, "b (t h w) -> b t h w", t=window_size,
                                  h=latent_side_len, w=latent_side_len)
        gtruth_tokens = rearrange(reshaped_labels[:, num_prompt_frames:], "b t (h w) -> b t h w",
                                  h=latent_side_len, w=latent_side_len)

        decoded_output = decode_tokens(output_tokens.cpu(), decode_latents)
        decoded_gtruth = decode_tokens(gtruth_tokens.cpu(), decode_latents)

        decoded_output = accelerator.gather(decoded_output.to(accelerator.device)).cpu()
        decoded_gtruth = accelerator.gather(decoded_gtruth.to(accelerator.device)).cpu()

        if accelerator.is_main_process:
            exs_per_fig = 4
            for j in range(0, len(decoded_output), exs_per_fig):
                fig, axs = plt.subplots(nrows=2 * exs_per_fig, ncols=window_size, figsize=(3 * window_size, 3 * 2 * exs_per_fig))
                # If len(decoded_output) is not a multiple of 4, make sure to truncate properly
                for k in range(min(exs_per_fig, len(decoded_output) - j)):
                    for i in range(num_prompt_frames):
                        for ax in (axs[k * 2, i], axs[k * 2 + 1, i]):
                            ax.imshow(transforms_f.to_pil_image(decoded_output[j + k, i]))
                            ax.set_title("Context")
                            ax.axis("off")

                    for i in range(num_prompt_frames, window_size):
                        axs[k * 2, i].imshow(transforms_f.to_pil_image(decoded_gtruth[j + k, i - num_prompt_frames]))
                        axs[k * 2, i].set_title("Ground truth")
                        axs[k * 2 + 1, i].imshow(transforms_f.to_pil_image(decoded_output[j + k, i]))
                        axs[k * 2 + 1, i].set_title("Prediction")
                        for ax in axs[:, i]:
                            ax.axis("off")

                wandb_tracker = accelerator.get_tracker("wandb")
                wandb_tracker.log({f"vis_{metrics_prefix}_{j}": fig}, commit=False)
                plt.close(fig)

            metrics["ar_lpips"].extend(compute_lpips(decoded_gtruth,  # Note: not parallelizing right now
                                                     decoded_output[:, num_prompt_frames:], lpips_alex))

        if step + 1 >= max_steps:
            break

    unwrapped_model.train()
    if accelerator.is_main_process:
        metrics = {f"{metrics_prefix}_{key}": np.mean(val) for key, val in metrics.items() if len(val) > 0}

        print(f"{metrics=}")
        wandb_tracker = accelerator.get_tracker("wandb")
        wandb_tracker.log(metrics, commit=False)


def mask_one_frame(
    frame: torch.Tensor,      # [B, H, W], dtype long/int
    mask_id: int,             # token id for mask
    mask_ratio: float,        # scalar in [0, 1]
    *,
    generator: Optional[torch.Generator] = None,
    inplace: bool = False,
    return_mask: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Randomly masks a fraction (mask_ratio) of tokens in a single frame [B, H, W].
    Returns (masked_frame, mask_map).
    """
    assert frame.dim() == 3, f"Expected [B,H,W], got {frame.shape}"
    assert 0.0 <= mask_ratio <= 1.0, "mask_ratio must be in [0,1]"
    B, H, W = frame.shape

    # Clone if not inplace
    out = frame if inplace else frame.clone()

    # Flatten for masking
    N = H * W
    flat = out.view(B, N)

    # Random mask map
    rand = torch.rand((B, N), device=out.device, generator=generator)
    mask_flat = rand < mask_ratio  # [B, N]

    # Apply mask
    flat[mask_flat] = mask_id

    if return_mask:
        return out, mask_flat.view(B, H, W)
    return out, None


def unmask_one_frame(
    previous_mask: torch.Tensor,     # [B, H, W], dtype=bool
    mask_ratio: float,               # scalar in [0, 1], target ratio of masked tokens
    *,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    Reduce the mask according to the new mask_ratio.
    - previous_mask: True = masked, False = unmasked
    - mask_ratio: fraction of tokens that should remain masked
    Returns:
        new_mask [B, H, W] (bool)
    """
    assert previous_mask.dtype == torch.bool, "previous_mask must be boolean"
    assert 0.0 <= mask_ratio <= 1.0, "mask_ratio must be in [0,1]"
    B, H, W = previous_mask.shape
    N = H * W

    # how many tokens to remain masked
    num_to_mask = math.ceil(mask_ratio * N)

    new_mask = previous_mask.clone()

    for b in range(B):
        # indices of currently masked positions
        masked_inds = torch.nonzero(previous_mask[b].view(-1), as_tuple=False).view(-1)
        cur_masked = masked_inds.numel()

        # if too many masked, unmask some
        if cur_masked > num_to_mask:
            num_to_unmask = cur_masked - num_to_mask
            # randomly select positions to unmask
            perm = torch.randperm(cur_masked, device=previous_mask.device, generator=generator)
            to_unmask = masked_inds[perm[:num_to_unmask]]
            new_mask[b].view(-1)[to_unmask] = False

        # if already at or below target, leave as is

    return new_mask











def main():
    args = parse_args()

    # <CR MIN>
    # assert raises AssertionError when the condition given is not met
    # and the error message can be defined after a comma
    assert (args.llama_config is not None) ^ (args.genie_config is not None), \
        "Exactly one of `llama_config` and `genie_config` should be set."

    # =============================== < Accelerator configuration BEGIN > ===============================
    
    # Manual gradient accumulation
    # <CR MIN>
    # To handle big batches, accelerator accumulates gradients
    accelerator = Accelerator(gradient_accumulation_steps=1, log_with=args.report_to, project_dir=args.output_dir)

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()

    # <CR MIN>
    # Setting seed for randoms in every library (To ensure reproducibility)
    if args.seed is not None:
        set_seed(args.seed)

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)

    accelerator.wait_for_everyone()

    # =============================== < Accelerator configuration END > ===============================



    # =============================== < Dataset Fetching BEGIN > ===============================
    # < CHECK > After implementing compressor in data.py, change the states_tokenization_mode into compression
    # Set the number of shards to fetch with (shard_limit, shard_offset)
    train_dataset = RawTokenDataset(args.train_data_dir, window_size=args.window_size,
                                    stride=args.stride, filter_overlaps=args.filter_overlaps, 
                                    split = "train", states_tokenization_mode = args.states_tokenization_mode,
                                    shard_limit = args.shard_limit, shard_offset = args.shard_offset,
                                    )


    '''
    <Default>
    window_size = 16
    stride=15
    filter_overlaps = True (action="store_true")
    '''

    if not args.overfit_first_batch:
        eval_dataset = RawTokenDataset(args.val_data_dir, window_size=args.window_size,
                                       stride=args.stride, filter_overlaps=True, 
                                       split = "val", states_tokenization_mode = args.states_tokenization_mode)
    
    # ==========================================================================================
    # < CODE READING (SEUNGGI MIN) >
    # - overfitting the first batch
    # Purposes:
    # 1. Debug training; make sure model learns anything
    # 2. Test convergence
    # 3. Check if the model and loss function are wired correctly
    
    # 'The first batch' in this context means the first batch for a single optimizer step

    # [ Overfitting one optimizer step's worth of data ]
    # batch_size: the number of samples in a batch that 1 process gets at a time (in a single iteration of gradient accumulation)
    # gradient_accumulation_steps: the number of batches that 1 process get during gradient accumulation (= number of iterations)
    # num_processes: the number of processes in parallel
    # ==========================================================================================
    
    # <MIN> When overfitting the first batch
    else:
        eval_dataset = train_dataset

    # <CR MIN> Checks elements of each metadata dictionary and raises error \
    # when those elements indexed by keys do not match
    # => train/eval consistency check
    assert all(train_dataset.metadata[shared_key] == eval_dataset.metadata[shared_key]
               for shared_key in ("s", "vocab_size", "hz"))

    # <CR MIN>
    # latent_side_len: H, W of a latent frame 
    # vocab_size: the number of words in vocab(embedding table)
    # hz: fps(frame per second)
    latent_side_len, vocab_size, hz = [train_dataset.metadata[key] for key in ("s", "vocab_size", "hz")]
    
    # =============================== < Dataset Fetching END > ===============================

    # =============================== < llama or genie configuration BEGIN > ===============================

    if args.llama_config is not None:
        raise NotImplementedError("Have not factorized Llama vocabulary.")
        # # rope_theta 500_000: https://arxiv.org/abs/2309.16039
        # config = LlamaConfig1X.from_pretrained(
        #     args.llama_config,
        #     vocab_size=vocab_size,
        #     pad_token_id=None,
        #     attention_dropout=args.attention_dropout,
        #     max_position_embeddings=latent_side_len**2 * args.window_size,
        #     rope_theta=500_000,
        #     use_mup=args.mu_transfer,
        #     _attn_implementation="flash_attention_2"
        # )
        #
        # if hasattr(config, "max_sequence_length"):  # now `max_position_embeddings`
        #     del config.max_sequence_length
        #
        # logger.info("Training new model from scratch")
        # logging.info(config)
        #
        # if args.warmstart_path is not None:
        #     raise NotImplementedError
        #
        #     # model = AutoModelForCausalLM.from_pretrained(args.warmstart_path,
        #     #                                              attn_implementation="flash_attention_2")
        #     # model.model.embed_tokens = torch.nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        #     # model = model.to(dtype=torch.bfloat16)
        #
        # model = LlamaForCausalLM(config=config).to(dtype=torch.bfloat16)
        #
        # if args.mu_transfer:
        #     base_config = LlamaConfig1X(**(copy.deepcopy(vars(config)) | {
        #         "hidden_size": 512,
        #         "intermediate_size": 1024,
        #         "num_attention_heads": 8,
        #     }))
        #
        #     base_model = LlamaForCausalLM(config=base_config)
        #
        #     mup.set_base_shapes(model, base_model)
        #     model.apply(model._init_weights)  # Note: cannot simply call init_weights because `_is_hf_initialized` is already True
        # else:
        #     model = AutoModelForCausalLM.from_config(config,
        #                                              torch_dtype=torch.bfloat16,
        #                                              attn_implementation="flash_attention_2")
    
    
    # <CR MIN> Setting up configurations for genie
    else:
        config = GenieConfig.from_pretrained(args.genie_config)
        config.use_mup = args.mu_transfer  # Note: changing this may affect pre-trained model due to attn scaling
        config.image_vocab_size = vocab_size
        config.T = 3
        config.S = latent_side_len**2

        '''
        [From config.py (genie)]
        use_mup: bool = False
        image_vocab_size: int = 64000  # image_vocab_size: number of distinct image tokens
        T: int = 3  # temporal sequence length
        S: int = 1024  # spatial sequence length
        '''

        model = STMaskGIT(config)

        if args.mu_transfer:
            model.set_mup_shapes(rescale_params=True)
            model.init_weights()  # might be unnecessary if `rescale_params` is True

    # =============================== < llama or genie configuration END > ===============================





    # =============================== < optimizer configuration BEGIN > ===============================

    # Optimizer. Split weights in two groups, one with weight decay and the other not.
    # <CR MIN> 'bias', 'layer norm' do not get weight decay
    no_decay = ["bias", "layer_norm.weight"]
    optimizer_grouped_parameters = [
        {
            # <CR MIN> 
            # n: the name of the parameter (string)
            # p: the parameter tensor (e.g. a torch.nn.Parameter)
            # any(nd in n for nd in no_decay)
            # -> Checking 'substring'; checks whether the elements of no_decay are substrings of n
            # e.g. n = "encoder.layer.3.layer_norm.weight", nd = "layer_norm" => True
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]

    # <CR MIN> mup => micro-parameterization
    # mup enables stable, scalable training 
    # torch AdamW is NOT width-invariant (= training behavior is dependent on the size of model)
    # To use mup, you should follow mup conventions (e.g. MuLinear, MuReadout ..)
    opt_class = mup.MuAdamW if args.mu_transfer else torch.optim.AdamW
    
    # <CR MIN> instantiating an optimizer with configurations defined above
    
    

    
    optimizer = opt_class(optimizer_grouped_parameters, lr=args.learning_rate,
                          betas=(args.adam_beta_1, args.adam_beta_2), eps=args.adam_eps)




    # =============================== < optimizer configuration END > ===============================



    # =============================== < DataLoaders configuration BEGIN > ===============================
    # <CR MIN> collate function(=collator)
    
    # a collator tells the DataLoader how to combine multiple samples into one batch
    
    # e.g.
    # {
    #   "input_ids": tensor([101, 1045, 2293, 102]),
    #   "attention_mask": tensor([1, 1, 1, 1]),
    #   "labels": tensor([101, 1045, 2293, 102])
    # }
    
    # <CR MIN> 
    # with llama => collate_fn = default_data_collator (imported from transformer)
    # without llama => collate_fn = get_maskgit_collator(config)

    # <CR MIN> config = GenieConfig.from_pretrained(args.genie_config)
    collate_fn = default_data_collator if args.llama_config is not None else get_maskgit_collator(config)

    # DataLoaders creation:
    # <CR MIN> batch_size = 4 by default
    train_dataloader = DataLoader(
        train_dataset, shuffle=True, collate_fn=collate_fn,
        batch_size=args.per_device_train_batch_size, num_workers=4, pin_memory=True,
    )

    # Shuffle eval dataset and then set shuffle=False on the dataloader.
    # Shuffling in the dataloader results in reshuffling with each iteration.
    g = torch.Generator().manual_seed(0)                # fixed seed
    perm = torch.randperm(len(eval_dataset), generator=g)
    eval_dataset = torch.utils.data.Subset(eval_dataset, perm.tolist())


    # <CR MIN> validation set should NOT be shuffled regularly (that evaluation can be deterministic)
    eval_dataloader = DataLoader(
        eval_dataset, shuffle=False, collate_fn=collate_fn,
        batch_size=args.per_device_eval_batch_size, pin_memory=True,
    )

    # Scheduler and math around the number of training steps.
    # <CR MIN> steps in this context mean optimizer-update step
    # When the number of max_train_steps is not explicitly given as a command line argument, 
    # it is derived with num_train_epochs * num_update_steps_per_epoch
    # overrode_max_train_steps becomes true because the formula of default train steps returns
    # maximum train steps that can be derived with given argument of num_train_epochs.
    overrode_max_train_steps = False

    # HARD - CODED TO BE THE NUMBER OF OPTIMIZATIONS IN A BATCH (2: the number of 'mask-able' frames,)
    
    # < HANDLED >
    # len(train_dataloader) = num_samples / batch_size (argument of train_dataloader)
    # 3: number of masked frames
    # args.maskgit_steps: unmasking steps
    # Therefore,
    # 66210 samples
    # => ceil(66,210 / 4) * 3 * 8 => 397,272
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) * 3 * args.maskgit_steps 
                                                / args.gradient_accumulation_steps)
    

    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    # =============================== < DataLoaders configuration END > ===============================

    # =============================== < Learning Rate Scheduler BEGIN > ===============================
    
    if args.lr_scheduler_type == "custom_cosine":  # decay to `end_ratio` of the peak learning rate
        def get_lr_wrapper(warmup_steps, max_steps, end_ratio=0.1):
            def get_lr(step):
                if step < warmup_steps:
                    return (step + 1) / warmup_steps

                remaining_steps = max_steps - warmup_steps
                return ((1 + math.cos(math.pi * (step - warmup_steps) / remaining_steps)) / 2) \
                    * (1 - end_ratio) + end_ratio
            return get_lr

        # <CR MIN> lr_scheduler from torch
        # 'get_lr' is the 'Lambda' for the lr_scheduler
        # lr_scheduler schedules learning rate IAW the get_lr function but with configurations given by the wrapper. 
        # the 'step' variable in 'get_lr' gets incremented when lr_scheduler.step() is called.

        # Q. Why is it 'args.num_warmup_steps * accelerator.num_processes'?
        # NOT UNDERSTOOD

        # STILL I THINK WE DON'T HAVE TO MULTIPLY num_processes
        # LOGICAL FLAW

        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, get_lr_wrapper(args.num_warmup_steps,
                                      args.max_train_steps if overrode_max_train_steps
                                      else args.max_train_steps)
        )
    else:
        # <CR MIN> get_scheduler from transformers module
        # Q. Why is it 'args.num_warmup_steps * accelerator.num_processes'?

        # STILL I THINK WE DON'T HAVE TO MULTIPLY num_processes
        # LOGICAL FLAW
        lr_scheduler = get_scheduler(
            name=args.lr_scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=args.num_warmup_steps, # num_warmup_steps=args.num_warmup_steps * accelerator.num_processes,
            num_training_steps=args.max_train_steps
            if overrode_max_train_steps
            else args.max_train_steps, # ORIGINAL => else args.max_train_steps * accelerator.num_processes,
        )

    # =============================== < Learning Rate Scheduler END > ===============================

    # =============================== < Miscellaneous Configuration BEGIN  > ===============================

    # Enable gradient checkpointing to save memory
    if args.gradient_checkpointing:
        logger.info("Enabling gradient checkpointing")
        model.gradient_checkpointing_enable()
        model.config.use_cache = False # incompatible with grad checkpointing

    # Prepare everything with our `accelerator`.
    # <CR MIN> 'prepare' methods set up models and training components for parallelism
    # accelerator.prepare (1. loads the model to each GPU process), (2. splits dataset and load them on GPU)
    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, eval_dataloader, lr_scheduler
    )

    # <CR MIN> Compilation gets the model trained faster
    if not args.no_compile:
        torch._dynamo.config.cache_size_limit = 128
        torch._dynamo.config.optimize_ddp = False  # https://github.com/pytorch/pytorch/issues/104674
        # TODO: https://github.com/pytorch/pytorch/issues/109774#issuecomment-2046633776
        model = torch.compile(model)

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    # <CR MIN> 
    # len(train_dataloader) returns the number of mini-batches (consisting of a batch for 1 optimization step)
    # e.g. len(mini_batch) = 32, len(batch) = 128, -> gradient_accumulation_steps == 4
    
    # < HANDLED >
    # len(train_dataloader) = num_samples / batch_size (argument of train_dataloader)
    # 3: number of masked frames
    # args.maskgit_steps: unmasking steps
    # Therefore,
    # 66210 samples
    # => ceil(66,210 / 4) * 3 * 8 => 397,272
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) * 3 * args.maskgit_steps 
                                                / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        # <CR MIN> The number of optimization steps in total
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch


    # Afterwards we recalculate our number of training epochs
    # <CR MIN> To match (1. the number of epochs) with (2. the number of update steps)
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # Figure out how many steps we should save the Accelerator states
    # <CR MIN> args.checkpointing_steps gets input as (1. "epoch"), 
    # (2. checkpointing_steps // int, interval of steps to save checkpoint)
    checkpointing_steps = args.checkpointing_steps
    if checkpointing_steps is not None and checkpointing_steps.isdigit():
        checkpointing_steps = int(checkpointing_steps)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initialize automatically on the main process.
    # <CR MIN> Dictionary merge
    experiment_config = vars(args) | vars(config)

    # <CR MIN> 
    # The dataset uses 8x8x8 tokenizer
    # set T, H, W as dimensions of pixel space data
    # Then in latent space, T' = T/8, H' = H/8, W' = W'8
    # Since H = W, H' = W', latent_side_len = H' = W'
    # 'window_size' here refers to the number of 'latent' frames to make up a single sequence
    # Tokenizer: NVIDIA Cosmos Tokenizer discrete DV8×8×8 tokens at 30 Hz
    seq_len = latent_side_len**2 * args.window_size

    # <CR MIN> per_device_train_batch_size * gradient_accumulation_steps == 'The number of samples used for 1 single optimization step'
    effective_batch_size = args.per_device_train_batch_size * args.gradient_accumulation_steps \
                           * accelerator.num_processes


    # <CR MIN> Configuration update
    experiment_config.update({
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "model_parameters_M": round(sum(p.numel() for p in model.parameters()) / 1e6),
        "seq_len": seq_len,
        "hz": hz / args.stride,
        "train_data_tokens": len(train_dataset) * seq_len,
        "effective_batch_size": effective_batch_size,
        "effective_batch_size_tokens": effective_batch_size * seq_len,
        "mixed_precision": accelerator.mixed_precision,
    })


    # <CR MIN> 6 is Flops approximation scaler (Reference: 'Language Models are Few-Shot Learners')
    # 6 (Flops per param per token)
    experiment_config["FLOPs_per_update_step"] = 6 * experiment_config["model_parameters"] \
                                                 * experiment_config["effective_batch_size_tokens"]
    
    # <CR MIN> Initializing trackers. Once called, it begins logging loss, metrics, and hyperparameters
    accelerator.init_trackers(project_name="1XGPT_muP_MAGVIT2_v0", config=experiment_config)

    # Train!
    total_batch_size = args.per_device_train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.per_device_train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    # FOR 10 SHARDS, NEW METHOD HAS OPTIMIZATION STEPS OF
    # 66500 / 4 (num_process) * 2 (number of mask-able frames) * 8 (maskgit steps) = ~266,000
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    




    # Only show the progress bar once on each machine.
    progress_bar = tqdm(range(args.max_train_steps), disable=not accelerator.is_local_main_process)
    
    # <CR MIN> completed_steps in the unit of optimization step
    # OPTIMIZATION STEP
    completed_steps = 0
    starting_epoch = 0

    
    # =============================== < Retrieving Checkpoint BEGIN  > ===============================

    # Potentially load in the weights and states from a previous save
    # <CR MIN> LOGICAL FLAW -> There is no chance where this code hits 'else'
    # Technically, it is not a flaw because this part gets activated only if resume_from_checkpoint flag is True
    # Still, however, 'else' part can never be activated in this code, so it can be removed.
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint is not None or args.resume_from_checkpoint != "":
            checkpoint_path = args.resume_from_checkpoint
            path = os.path.basename(args.resume_from_checkpoint.rstrip("/"))
        else:
            # Get the most recent checkpoint
            dirs = [f.name for f in os.scandir(os.getcwd()) if f.is_dir()]
            dirs.sort(key=os.path.getctime)
            path = dirs[-1]  # Sorts folders by date modified, most recent checkpoint is the last
            checkpoint_path = path
            path = os.path.basename(checkpoint_path)

        accelerator.print(f"Resumed from checkpoint: {checkpoint_path}")

        # <CR MIN> Retrieving 'tie_word_embeddings' from config, and return False when config doesn't have one
        # tied_weights mean sharing the same parameters between the input embedding layer and output projection layer
        tied_weights = getattr(config, "tie_word_embeddings", False)

        # <CR MIN> Due to structure mismatch issue, when using tied_weights, 'strict' argument should be False and vice versa
        accelerator.load_state(checkpoint_path, strict=not tied_weights)  # tied weights not saved so can't load strict, but also no need to tie again

        # Extract `epoch_{i}` or `step_{i}`
        training_difference = os.path.splitext(path)[0]

        if "epoch" in training_difference:
            starting_epoch = int(training_difference.replace("epoch_", "")) + 1
            # <CR MIN> Setting checkpoint unit as epoch by deactivating resume_step
            resume_step = None
            # <CR MIN> 'completeted_steps' is in the unit of optimization step
            completed_steps = starting_epoch * num_update_steps_per_epoch
        else:
            # need to multiply `gradient_accumulation_steps` to reflect real steps
            # <CR MIN> In this case(step checkpoint), step refers to optimization step
            # But 'resume_step' refers to each mini-batch accumulated for one single optimization step 
            # MINI-BATCH STEP
            # GLOBAL(= A whole-training-wise variable)
            resume_step = int(training_difference.replace("step_", "")) * args.gradient_accumulation_steps

            # <CR MIN> Deriving each variables with resume_step -> Pretty good example to understand each step unit conversion
            starting_epoch = resume_step // len(train_dataloader)
            completed_steps = resume_step // args.gradient_accumulation_steps
            resume_step -= starting_epoch * len(train_dataloader)

    # =============================== < Retrieving Checkpoint END  > ===============================


    # update the progress_bar if load from checkpoint
    progress_bar.update(completed_steps)
    loss_info = torch.zeros(2, device=accelerator.device)  # sum, count

    # < CHECK > Cosine Scheduler instantiation
    # returns 'mask' ratio
    # set min_ratio to be bigger than 0.0 to avoid NaN issue // 0.1 by default
    cosine_scheduler = CosineMaskScheduler(
        total_steps = args.maskgit_steps, min_ratio = 0.1, max_ratio = args.mask_ratio_init, descending = True)

    for epoch in range(starting_epoch, args.num_train_epochs):
        
        # <CR MIN> Sets the model to training mode by activating (1. Dropout), (2. Batch Normalization)
        model.train()
        
        # <CR MIN> When the checkpoint was retrieved by step
        if args.resume_from_checkpoint and epoch == starting_epoch and resume_step is not None:
            # We skip the first `n` batches in the dataloader when resuming from a checkpoint
            # <CR MIN> Skipping 'resume_step' steps in the global steps (epoch-wise, batch-wise)
            # e.g. 100 samples in a batch, len(mini_batch) = 1, 10 epochs = 1000 mini batches in total
            # set resume_step = 796 -> the active_dataloader resumes from index 796 (797th index, beginning with 0)
            active_dataloader = accelerator.skip_first_batches(train_dataloader, resume_step)
        else:
            active_dataloader = train_dataloader


        _time = time.time()
        
        # # DEBUGGING - Overfitting the model
        # flag_overfit = True
        # batch_overfit = None
        # # DEBUGGING

        # < CHECK > Sequence dimensions
        # HARD-CODED
        T = 6
        H = 32 
        W = 32

        mask_id = 64000
        
        # eval counter per batch
        eval_mini_batch_cnt = 0

        # len(batch) = args.per_device_batch_size
        for step, batch in enumerate(active_dataloader):

            # # DEBUGGING - Overfitting the model
            # if flag_overfit:
            #     batch_overfit = batch
            #     flag_overfit = False
            # else:
            #     batch = batch_overfit
            # # DEBUGGING - Overfitting the model

            
            # <CR MIN> - NOTE: When batch is called.. 

            # batch_samples = [
            #     dataset.__getitem__(idx1),
            #     dataset.__getitem__(idx2),
            #     ...
            # ]
            # batch = collate_fn(batch_samples)

            batch_size = batch["input_ids"].size(0)

            # < TO BE CONFIRMED > raw input_ids of current batch
            input_ids_raw = batch["input_ids"].reshape(batch_size, T, H, W) 
            
            batch["labels"] = batch["labels"].reshape(batch_size, T, H, W)
            labels_raw = batch["labels"]


            # sequence-wise step -> frame index
            for step_seq in range(3, T):
                
                # < TO BE CONFIRMED > Batch dimension handled 
                # batch["labels"] = labels_raw[:, :step_seq + 2]
                
                # while calculating loss, only the frames (0 ~ step_seq) are considered for loss caculation
                # 0 ~ : mask corruption 
                batch["step_seq"] = step_seq                

                # <CR MIN> NOTE: batch_size: the number of sequences in a batch 
                
                # NOT A BUFFER, BUT FOR 정합성                
                input_ids_buffer = input_ids_raw
                input_ids_last_frame = input_ids_buffer[:, step_seq]
                
                # input_ids_masked_init = [B (step_seq + 2) H W]
                # mask_map_init = [B H W]
                # < CHECK > Mask는 한 겹씩만 다룬다 -> 어차피 MaskGIT 모듈 내에 알아서 Mask 개수 세서 loss 세도록
                # 모듈 구현되어 있음

                # in_place = True : It just revises the value right at the place
                # input_ids_last_frames gets masked right away
                input_ids_last_frame, mask_map_init = mask_one_frame(
                    input_ids_last_frame, 
                    mask_id = mask_id, 
                    mask_ratio = args.mask_ratio_init,
                    inplace = True,
                    return_mask = True
                    )

                # <CODE READING (SEUNGGI MIN)>
                
                # ----------------------------
                # with ctx_manager:
                # ----------------------------
                # is equivalent to.. 
                # ----------------------------
                # ctx.manager.__enter__()
                # try:
                #  ...
                # finally:
                #   ctx_manager.__exit__()
                # ----------------------------
                # even though 'try' raises error, 'finally' gets executed anyway
                # In this case, acclerator.no_sync context disables gradient synchronization
                
                    # <CR MIN> **batch: dictionary unpacking, elements are unpacked an passes as arguments
                    # When the model object gets input, it is 'model.__call__(input)'
                    # ----------------------------------------
                    # def __call__(self, *args, **kwargs):
                    #   self._check_input_dim(...)
                    #   return self.forward(*args, **kwargs)
                    #
                    # (defined in nn.Module)
                    # ----------------------------------------
                    # Therefore, 
                    # NOTE: Since batch is called **batch works in the same way as described above
                    # batch_size: the number of sequences in a batch
                    # batch = collate_fn(batch_samples)
                    # conducts this for each sample (sequence-wise) in a batch
                
                previous_mask = mask_map_init

                for _step in range(args.maskgit_steps):
                    
                    # Manual gradient accumulation because accelerator somehow taking a lot of memory
                    is_update_step = (_step + 1) % args.gradient_accumulation_steps == 0

                    # <CR MIN> If is_update_step is True => null context (Dummy context)
                    # If is_update_step is False => no_sync -> skip synchronizing gradients
                    ctx_manager = contextlib.nullcontext() if is_update_step else accelerator.no_sync(model)

                    with ctx_manager:
                        
                        if _step > 0:
                            mask_ratio = cosine_scheduler(_step)
                            current_mask = unmask_one_frame(previous_mask, mask_ratio)

                            # ensure non-empty mask
                            while current_mask.sum() == 0:
                                current_mask = unmask_one_frame(previous_mask, mask_ratio)

                        else:
                            current_mask = previous_mask
                            batch["input_ids"] = input_ids_buffer

                        frame = batch["input_ids"][:, step_seq]
                        gt    = labels_raw[:, step_seq]

                        became_unmasked = previous_mask & ~current_mask
                        frame[became_unmasked] = gt[became_unmasked]
                        frame[current_mask]    = mask_id

                        # =========================
                        outputs = model(**batch)
                        loss = outputs.loss
                        # <CR MIN> loss_info -> Sum, Count
                        loss_info[0] += loss.detach() * batch_size
                        loss_info[1] += batch_size

                        # <CR MIN> Computes gradients w.r.t. each parameter
                        # CAUTION -> Parameters are not updated in this part, but optimizer.step()
                        # < CHECK > Scaling 괜찮을 것 - 교수님 코멘트, backward accumulates
                        accelerator.backward(loss)

                        # <CR MIN> Skips iteration when it not update step
                        if not is_update_step:
                            continue
                    # =============================== < Update Step BEGIN  > ===============================

                    # Everything below only happens on update step
                    # <CR MIN> Procedures for optimization step

                    # <CR MIN> Clipping gradient norm to prevent exploding gradients
                    if args.max_grad_norm is not None:
                        # <CR MIN> 'clip_grad_norm_' has an underscore '_' at the end and it means that \
                        # this method changes the value in-place (directly on each parameter's grad attribute). 
                        accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)

                    # < TO BE CONFIRMED > 마스크 버퍼
                    previous_mask = current_mask


                    optimizer.step()
                    lr_scheduler.step()

                    progress_bar.update(1)
                    completed_steps += 1

                    # <CR MIN> Updating checkpoint in 'step'
                    # (1. checkpointing_steps is integer) and (2. completed_steps meets the interval)
                    if isinstance(checkpointing_steps, int) and completed_steps % checkpointing_steps == 0:
                        save_checkpoint(model, accelerator, args, f"step_{completed_steps}")


                    # ********************* < optimizer.zero_grad() > *********************

                    # <CR MIN> PyTorch accumulates gradients by default so make sure to reset gradients after each optimization step
                    optimizer.zero_grad()




                    # <CR MIN> Gathers all the data from every process and sum them up (reduce)
                    loss_info = accelerator.reduce(loss_info)
                    avg_train_loss = (loss_info[0] / loss_info[1]).item()  # sum / count
                    loss_info *= 0  # reset sum and count
            

                    # < TO BE CHECKED > top 1, top 500 accuracy calculation                
                    # logits: [B, C=120, T-1, H, W]
                    B, C, T, H, W = outputs.logits.shape
                    N = (T - 1) * H * W

                    # [B, C, T-1, H, W] -> [B, N, C]
                    logits = outputs.logits[:, :, :-1, :, :].permute(0, 2, 3, 4, 1).reshape(B, N, C)

                    # labels: [B, T, H, W] -> shift to z_{1..T-1} -> [B, N]
                    shifted_labels = batch["labels"].reshape(B, T, H, W)[:, 1:, :, :].reshape(B, N)

                    # === Factorize ===
                    num_factors = 3
                    vocab_per_factor = 40
                    assert C == num_factors * vocab_per_factor

                    # [B, N, 3, 40]
                    logits_f = logits.view(B, N, num_factors, vocab_per_factor)

                    # Factorize labels: 0..(40^3-1) -> base-40 digits (a,b,c)
                    lab = shifted_labels
                    lab_a = lab // (vocab_per_factor**2)
                    lab_b = (lab // vocab_per_factor) % vocab_per_factor
                    lab_c = lab % vocab_per_factor
                    labels_f = torch.stack([lab_a, lab_b, lab_c], dim=-1)  # [B, N, 3]

                    # -------------------------
                    # Top-1 accuracy (exact)
                    # -------------------------
                    pred_f = logits_f.argmax(dim=-1)                  # [B, N, 3]
                    correct_top1 = (pred_f == labels_f).all(dim=-1)   # [B, N]

                    num_correct_top1 = accelerator.gather_for_metrics(correct_top1.sum()).sum().item()
                    num_total = accelerator.gather_for_metrics(torch.tensor(correct_top1.numel(),
                                                                            device=accelerator.device)).sum().item()
                    top1_acc = num_correct_top1 / num_total

                    # -------------------------
                    # Top-500 joint accuracy
                    #   Beam exactness: 8^3=512 candidates per position
                    # -------------------------
                    beam_k = 8   # so 8*8*8 = 512 >= 500

                    logp_f = torch.log_softmax(logits_f, dim=-1)  # [B, N, 3, 40]
                    # topk per factor
                    topk_vals, topk_idx = torch.topk(logp_f, k=beam_k, dim=-1)   # both [B, N, 3, k]

                    # process in chunks to limit memory; each chunk builds 512 candidates per position
                    chunk = 4096  # tune if needed
                    top500_hits = 0
                    numel_total = 0

                    for start in range(0, N, chunk):
                        end = min(N, start + chunk)
                        # slice: [B, n, 3, k]
                        v = topk_vals[:, start:end, :, :]   # scores
                        i = topk_idx[:, start:end, :, :]    # indices

                        # true joint log-prob (sum over 3 factors) for these positions
                        # gather each factor’s logp at the true index and sum
                        # logp_f: [B, N, 3, 40] -> slice -> [B, n, 3, 40]
                        logp_slice = logp_f[:, start:end, :, :]  # [B, n, 3, 40]
                        # build gather indices for true labels per factor
                        # labels_f_slice: [B, n, 3]
                        labels_f_slice = labels_f[:, start:end, :]
                        gather_idx = labels_f_slice.unsqueeze(-1)  # [B, n, 3, 1]
                        true_logp = torch.gather(logp_slice, dim=-1, index=gather_idx).squeeze(-1).sum(dim=-1)  # [B, n]

                        # build 512 candidate joint scores per position by outer-summing 3 factors' topk
                        # v: [B, n, 3, k] -> split
                        v0, v1, v2 = v[..., 0, :], v[..., 1, :], v[..., 2, :]  # each [B, n, k]
                        # pairwise sum then add third; shapes -> [B, n, k, k] then [B, n, k, k, k]
                        s01 = v0.unsqueeze(-1) + v1.unsqueeze(-2)                  # [B, n, k, k]
                        joint_scores = s01.unsqueeze(-1) + v2.unsqueeze(-2).unsqueeze(-2)  # [B, n, k, k, k]
                        joint_scores = joint_scores.reshape(joint_scores.shape[0], joint_scores.shape[1], -1)  # [B, n, 512]

                        # get 500th largest score (threshold) per position
                        kth = 500
                        # topk returns sorted descending; take the last of top-500 as threshold
                        thresh = torch.topk(joint_scores, k=kth, dim=-1).values[..., -1]  # [B, n]

                        # count hits where true joint sum-logp >= threshold
                        hits = (true_logp >= thresh)  # [B, n]
                        top500_hits += accelerator.gather_for_metrics(hits.sum()).sum().item()
                        numel_total += accelerator.gather_for_metrics(torch.tensor(hits.numel(),
                                                                                device=accelerator.device)).sum().item()

                    top500_acc = top500_hits / numel_total


                    # DEBUGGING - BUG NOT SOLVED YET -> logits = [4, 2048, 120(40 + 40 + 40)] => for top 500, need more algorithm
                    # 나중에 구현
                    '''
                    print("DEBUGGING: logit_shape", logits.shape)
                    topk_logits, _ = torch.topk(logits, k=500, dim=-1)   # [B, N, 500]
                    logZ = logits.logsumexp(dim=-1, keepdim=True)        # [B, N, 1]
                    topk_mass = (topk_logits - logZ).exp().sum(dim=-1)   # [B, N]
                    topk_mass = topk_mass.mean().item()
                    '''


                    # <CODE READING (SEUNGGI MIN)>
                    
                    # ----------------------------
                    # try:
                    #  ...
                    # except (Error):
                    #  ...
                    # finally:
                    #  ...
                    # ----------------------------
                    # 1. run the code in try
                    # 2. when an error occurs, run the code in except (You can specify an error after except for that except statement)
                    # 2-1. when the error is not specified in except statement, skip to finally and raise the error afterward
                    # 3. run the code in finally
                    # 3-1. Even though an error occurs and not handled by except, the codes in finally are excuted anyway
            
                    '''
                    # <JUNKYARD> - Taking perplexity apart for training stability
                    try:
                        # <CR MIN> Perplexity is a metric that measures how well a model predicts a squence
                        perplexity = math.exp(avg_train_loss)
                    except OverflowError:
                        perplexity = float("inf")
                    '''

                    # <CR Min> Measures time took for processing an accumlated batch for one single optimization step
                    batch_time = time.time() - _time  # accumulated batch (for gradient accumulation)
                    _time = time.time()
                    accelerator.log(
                        {
                            # "train_perplexity": perplexity, // < JUNKYARD >
                            "train_loss": avg_train_loss,
                            "epoch": epoch,
                            "update_step": completed_steps,
                            "top-1 accuracy (per step)": top1_acc,
                            "top-500 accuracy (per step)": top500_acc,
                            
                            # maskgit_steps: for the updated training method that takes 8 optimization steps per example
                            "examples_processed": completed_steps // args.maskgit_steps * args.per_device_train_batch_size
                                                * args.gradient_accumulation_steps * accelerator.num_processes,
                            "learning_rate": lr_scheduler.get_last_lr()[0],
                            "flops": (completed_steps + 1) * experiment_config["FLOPs_per_update_step"],
                            
                            # what is this
                            "throughput_examples": experiment_config["effective_batch_size"] / batch_time,
                        }, step=completed_steps)
                
                # Unmasking the frame entirely
                batch["input_ids"][:, step_seq] = labels_raw[:, step_seq]
                
        
            # 4: per_device_train_batch_size (dataloader)
            eval_mini_batch_cnt += 1
            # =============================== < Update Step END  > ===============================
            
            #if completed_steps % args.eval_every_n_steps == 0:
            
            # HARD CODE TO TAKE 100 as eval batch step interval to keep the number of eval steps
            # len(eval_mini_batch_cnt) = len(dataloader)
            # => 66210 // 4 // 100 = ~ 165 
            # => 662100 // 4 // 1000 = ~165 (Original interval) 
            # per batch step = 3 * args.maskgit_steps(8)
            
            # evaluation activated in every.. 
            # eval_mini_batch_cnt: 5 => 120 steps
            # eval_mini_batch_cnt: 25 => 600 steps
            # eval_mini_batch_cnt: 50 => 1200 steps
            # eval_mini_batch_cnt: 100 => 2400 steps
            if eval_mini_batch_cnt % 100 == 0:
                
                print("evaluating..")

                eval_losses = []

                # <CR MIN> Changes the mode into evaluation mode -> disables Dropout and BatchNorm
                model.eval()

                # < CHECK > Sequence dimensions
                # HARD-CODED
                T = 6
                H = 32 
                W = 32

                mask_id = 64000
                
                # eval counter per batch
                eval_mini_batch_cnt = 0

                # Compute token-level accuracy (w/ teacher forcing)
                num_correct = 0
                num_total = 0


                for step, batch in enumerate(eval_dataloader):

                    batch_size = len(batch["input_ids"])  # Last batch might not be full
                
                    # < TO BE CONFIRMED > raw input_ids of current batch
                    input_ids_raw = batch["input_ids"].reshape(batch_size, T, H, W) 
                    batch["labels"] = batch["labels"].reshape(batch_size, T, H, W)
                    labels_raw = batch["labels"]
                       
                        
                    # sequence-wise step -> frame index
                    for step_seq in range (3, T):
                        
                        # < TO BE CONFIRMED > Batch dimension handled 
                        batch["step_seq"] = step_seq                

                        # <CR MIN> NOTE: batch_size: the number of sequences in a batch 
                        
                        # NOT A BUFFER, BUT FOR 정합성                
                        input_ids_buffer = input_ids_raw
                        input_ids_last_frame = input_ids_buffer[:, step_seq]
                        
                        # input_ids_masked_init = [B (step_seq + 2) H W]
                        # mask_map_init = [B H W]
                        # < CHECK > Mask는 한 겹씩만 다룬다 -> 어차피 MaskGIT 모듈 내에 알아서 Mask 개수 세서 loss 세도록
                        # 모듈 구현되어 있음

                        # in_place = True : It just revises the value right at the place
                        # input_ids_last_frames gets masked right away
                        input_ids_last_frame, mask_map_init = mask_one_frame(
                            input_ids_last_frame, 
                            mask_id = mask_id, 
                            mask_ratio = args.mask_ratio_init,
                            inplace = True,
                            return_mask = True
                            )

                        # <CODE READING (SEUNGGI MIN)>
                        
                        # ----------------------------
                        # with ctx_manager:
                        # ----------------------------
                        # is equivalent to.. 
                        # ----------------------------
                        # ctx.manager.__enter__()
                        # try:
                        #  ...
                        # finally:
                        #   ctx_manager.__exit__()
                        # ----------------------------
                        # even though 'try' raises error, 'finally' gets executed anyway
                        # In this case, acclerator.no_sync context disables gradient synchronization
                        
                            # <CR MIN> **batch: dictionary unpacking, elements are unpacked an passes as arguments
                            # When the model object gets input, it is 'model.__call__(input)'
                            # ----------------------------------------
                            # def __call__(self, *args, **kwargs):
                            #   self._check_input_dim(...)
                            #   return self.forward(*args, **kwargs)
                            #
                            # (defined in nn.Module)
                            # ----------------------------------------
                            # Therefore, 
                            # NOTE: Since batch is called **batch works in the same way as described above
                            # batch_size: the number of sequences in a batch
                            # batch = collate_fn(batch_samples)
                            # conducts this for each sample (sequence-wise) in a batch
                        
                        previous_mask = mask_map_init

                        for _step in range(args.maskgit_steps):

                        
                            if _step > 0:
                                mask_ratio = cosine_scheduler(_step)
                                current_mask = unmask_one_frame(previous_mask, mask_ratio)

                                # ensure non-empty mask
                                while current_mask.sum() == 0:
                                    current_mask = unmask_one_frame(previous_mask, mask_ratio)

                            else:
                                current_mask = previous_mask
                                batch["input_ids"] = input_ids_buffer

                            frame = batch["input_ids"][:, step_seq]
                            gt    = labels_raw[:, step_seq]

                            became_unmasked = previous_mask & ~current_mask
                            frame[became_unmasked] = gt[became_unmasked]
                            frame[current_mask]    = mask_id
                            # =========================


                            # <CR MIN> Gradient calculation disabled -> to reduce memory usage / speed up
                            with torch.no_grad():
                                outputs = model(**batch)

                            loss = outputs.loss
                            # <CR MIN> loss.repeat duplicates each loss into batch_size
                            # <CR MIN> gather_for_metrics has an access to every processes and concatenate them all together
                            # gather_for_metrics make a tensor with all of the loss per sample
                            eval_losses.append(accelerator.gather_for_metrics(loss.repeat(batch_size)))




                            # <CR MIN> Accuracy: how many predictions were correct
                            if "acc" in outputs:  # TODO: don't reduce here
                                # `num_correct` and `num_total` actually track mean accuracy in this case.

                                # <CR MIN> Taking the mean of accuracy in each batch(process-wise) and multiply it by the size
                                # to derive the number of correct predictions
                                num_correct += accelerator.reduce(outputs.acc, reduction="mean").item() * batch_size
                                # <CR MIN> Adds batch_size to track the number of predictions made
                                num_total += batch_size
                            else:
                                # <CR MIN> output.logits -> [Batch, Token, Vocalbulary] 
                                # The last token has nothing to predict, so we can chop it off
                                # PROCESS LOCAL: outputs
                                # logits = [C T H W]
                                
                                # logits: [B, C=120, T, H, W]
                                B, C, T, H, W = outputs.logits.shape
                                N = (T - 1) * H * W

                                # [B, C, T-1, H, W] -> [B, N, C]
                                logits = outputs.logits[:, :, :-1, :, :].permute(0, 2, 3, 4, 1).reshape(B, N, C)

                                # labels -> shift: [B, T, H, W] -> [B, N]
                                shifted_labels = batch["labels"].reshape(B, T, H, W)[:, 1:, :, :].reshape(B, N)

                                # ===== factorize =====
                                num_factors = 3
                                vocab_per_factor = 40
                                assert C == num_factors * vocab_per_factor

                                # logits per factor: [B, N, 3, 40]
                                logits_f = logits.view(B, N, num_factors, vocab_per_factor)

                                # predict each factor
                                pred_f = logits_f.argmax(dim=-1)  # [B, N, 3]

                                # split labels (0..63999) -> base-40 digits (a,b,c)
                                lab = shifted_labels
                                lab_a = lab // (vocab_per_factor**2)
                                lab_b = (lab // vocab_per_factor) % vocab_per_factor
                                lab_c = lab % vocab_per_factor
                                labels_f = torch.stack([lab_a, lab_b, lab_c], dim=-1)  # [B, N, 3]

                                # joint correctness = all three match
                                correct = (pred_f == labels_f).all(dim=-1)  # [B, N] bool

                                num_correct += accelerator.gather_for_metrics(correct.sum()).sum().item()
                                num_total   += accelerator.gather_for_metrics(
                                    torch.tensor(correct.numel(), device=accelerator.device)
                                ).sum().item()

                            # <JUNKYARD> - Taking perplexity apart for training stability
                            # logger.info(f"{completed_steps=} {perplexity=} {eval_loss=} {eval_teacher_acc=}")
                            
                            eval_teacher_acc = num_correct / num_total
                            # DEBUGGING - commented out to prevent bottleneck on training
                            # logger.info(f"{step=} {eval_teacher_acc=}")

                        # After one sequence, fully unmask the unmasked frame
                        batch["input_ids"][:, step_seq] = labels_raw[:, step_seq]

                    # val dataset has 50300 pixel frames => 2959 sequences
                    # per step, dataloader processes 4 (num_workers) batches
                    # therefore, the number of batches processed is '4 * step'
                    # For faster training, set the number of val batches to be 400 (100 steps) 
                    if step > args.max_eval_steps:
                        break
                    elif step % 10 == 0:
                        print(f"eval step: {step}")

                eval_losses = torch.stack(eval_losses)
                eval_loss = torch.mean(eval_losses).item()
                eval_teacher_acc = num_correct / num_total

                accelerator.log(
                    {
                        "eval_loss": eval_loss,
                        "eval_teacher_acc": eval_teacher_acc,
                    },
                    step=completed_steps,
                )

                # Switch back to train mode
                model.train()   

            '''
            # <JUNKYARD> - NO VISUALIZATION REQUIRED

            # <CR MIN> When completed_steps meet visualization interval
            if completed_steps % args.vis_every_n_steps == 0:
                # <CR MIN> For debugging
                if not args.overfit_first_batch:  # val is same as train otherwise
                    visualize(accelerator, model, eval_dataloader, args.window_size, "val")

                visualize(accelerator, model, train_dataloader, args.window_size, "train")
            '''

            if completed_steps >= args.max_train_steps:
                break

            # <CR MIN> Updating checkpoint in 'epoch'
            if args.checkpointing_steps == "epoch":
                save_checkpoint(model, accelerator, args, f"epoch_{epoch}")
    
    accelerator.end_training()
    save_checkpoint(model, accelerator, args, f"final_checkpt")


if __name__ == "__main__":
    main()
