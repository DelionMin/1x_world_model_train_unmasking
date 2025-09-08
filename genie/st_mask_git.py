import math

import mup
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from huggingface_hub import PyTorchModelHubMixin
from tqdm import tqdm
from transformers.utils import ModelOutput

from genie.factorization_utils import FactorizedEmbedding, factorize_labels
from genie.config import GenieConfig
from genie.st_transformer import STTransformerDecoder, STTransformerDecoderWorldModel

from genie.states_embedding import JointAngleEmbedding, GripperEmbedding, VelocityEmbedding
from genie.states_compressor import WindowMLPCompressor

def cosine_schedule(u):
    """ u in [0, 1] """
    if isinstance(u, torch.Tensor):
        cls = torch
    elif isinstance(u, float):
        cls = math
    else:
        raise NotImplementedError(f"Unexpected {type(u)=} {u=}")

    return cls.cos(u * cls.pi / 2)


class STMaskGIT(nn.Module, PyTorchModelHubMixin):
    # Next-Token prediction as done in https://arxiv.org/pdf/2402.15391.pdf
    def __init__(self, config: GenieConfig):
        
        '''
        [From config.py (genie)]
        use_mup: bool = False
        image_vocab_size: int = 262144  # image_vocab_size: number of distinct image tokens
        T: int = 16  # temporal sequence length
        S: int = 256  # spatial sequence length, e.g. 256 for 16x16
        '''
        
        super().__init__()
        self.h = self.w = math.isqrt(config.S)

        # <CR MIN> Capital S stands for 'Square', which is squared 'latent_side' from 'metadata["s"]'
        assert self.h**2 == config.S, "Expected S to be square"

        self.decoder = STTransformerDecoder(
            num_layers=config.num_layers,
            num_heads=config.num_heads,
            d_model=config.d_model,
            qkv_bias=config.qkv_bias,
            proj_bias=config.proj_bias,
            qk_norm=config.qk_norm,
            use_mup=config.use_mup,
            attn_drop=config.attn_drop,
            mlp_ratio=config.mlp_ratio,
            mlp_bias=config.mlp_bias,
            mlp_drop=config.mlp_drop,
        )

        self.decoder_world_model = STTransformerDecoderWorldModel(
            num_layers=config.num_layers,
            num_heads=config.num_heads,
            d_model=config.d_model,
            qkv_bias=config.qkv_bias,
            proj_bias=config.proj_bias,
            qk_norm=config.qk_norm,
            use_mup=config.use_mup,
            attn_drop=config.attn_drop,
            mlp_ratio=config.mlp_ratio,
            mlp_bias=config.mlp_bias,
            mlp_drop=config.mlp_drop,
        )

        # <CR MIN> Registering the tensor as a parameter that 
        # 1. It shows up in model.parameters()
        # 2. It receive gradients during backpropagation
        # 3. The optimizer update its values

        # < MIN > Hardcoded config.T to be 3
        # self.pos_embed_TSC = torch.nn.Parameter(torch.zeros(1, config.T, config.S, config.d_model))
        self.pos_embed_TSC = torch.nn.Parameter(torch.zeros(1, 6, config.S, config.d_model))

        # <CR MIN> A dummy class to implement mask
        # FYI) Token id = latent pixel
        self.mask_token_id = config.image_vocab_size

        self.token_embed = FactorizedEmbedding(  # also works for num_factored_vocabs = 1
            factored_vocab_size=config.factored_vocab_size,
            num_factored_vocabs=config.num_factored_vocabs,
            d_model=config.d_model,
            mask_token_id=self.mask_token_id,
        )

        self.states_compressor = WindowMLPCompressor(d_model=config.d_model, num_windows=6, hidden_mult=2.0,
                                 flatten_time=True, dropout=0.1)


        cls = FixedMuReadout if config.use_mup else nn.Linear  # (Fixed)MuReadout might slow dow down compiled training?
        




        # < CHECK > action embeddings

        self.action_joint_embed = JointAngleEmbedding(
            num_joints = 21, embed_dim = config.d_model, harmonics=3,
                 per_joint=False, dropout=0.0
        )
        self.action_grippers_embed = GripperEmbedding(embed_dim = config.d_model, dropout=0.0)
        
        self.action_linear_velocity_embed = VelocityEmbedding(
            num_joints = 1,
            embed_dim = config.d_model,
            angular = False,
        )

        self.action_angular_velocity_embed = VelocityEmbedding(
            num_joints = 1,
            embed_dim = config.d_model,
            angular = True,
            wrap_input = True,
        )


        self.out_x_proj = cls(config.d_model, config.factored_vocab_size * config.num_factored_vocabs)

        self.config = config

    def generate(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.LongTensor,
        max_new_tokens: int,
        min_new_tokens: int = None,
        return_logits: int = False,
        maskgit_steps: int = 1,
        temperature: float = 0.0,
    ) -> tuple[torch.LongTensor, torch.FloatTensor]:
        """
        Args designed to match the format of Llama.
        We ignore `attention_mask`, and use `max_new_tokens` to determine the number of frames to generate.

        Returns: `(sample_THW, factored_logits)` if `return_logits` else `sample_THW`
            sample_THW: size (B, num_new_frames * H * W) corresponding to autoregressively generated
                unfactorized token ids for future frames.
            Optionally, factored_logits: size (B, factored_vocab_size, num_factored_vocabs, num_new_frames, H, W).
        """
        
        # <CR MIN> Checks whether min_new_tokens have a value of None or max_new_tokens
        # min_new_tokens = None  --->  let the model decide the number of tokens to generate
        # min_new_tokens = max_new_tokens  --->  specifies the number of tokens to generate 
        assert min_new_tokens in (None, max_new_tokens), \
            "Expecting `min_new_tokens`, if specified, to match `max_new_tokens`."
        

        # <CR MIN> S is 'Squared' latent_side from the metadata 's', which indicates the length of latent side (=32)
        # Therefore, num_new_frames = max_new_tokens // self.config.S 
        # For the submission, num_new_frames should be set to 3, which means max_new_tokens should be passed with 3x32x32 (=3072).
        assert max_new_tokens % self.config.S == 0, "Expecting `max_new_tokens` to be a multiple of `self.config.S`."
        num_new_frames = max_new_tokens // self.config.S

        # <CR MIN> inputs_THW = [B T H W]
        inputs_THW = rearrange(input_ids.clone(), "b (t h w) -> b t h w", h=self.h, w=self.w)
        # <CR MIN> torch.cat is for concatenation
        # concatenates num_new_frames with mask_token_id
        inputs_masked_THW = torch.cat([
            inputs_THW,
            torch.full((input_ids.size(0), num_new_frames, self.h, self.w),
                       self.mask_token_id, dtype=torch.long, device=input_ids.device)
        ], dim=1)

        
        all_factored_logits = []
        
        # <CR MIN> out_t = timestep
        for timestep in range(inputs_THW.size(1), inputs_THW.size(1) + num_new_frames):
            # could change sampling hparams
            sample_HW, factored_logits = self.maskgit_generate(
                inputs_masked_THW,
                timestep,
                maskgit_steps=maskgit_steps,
                temperature=temperature
            )
            inputs_masked_THW[:, timestep] = sample_HW

            # <CR MIN> len(all_factored_logits) = num_new_frames
            all_factored_logits.append(factored_logits)

        predicted_tokens = rearrange(inputs_masked_THW, "B T H W -> B (T H W)")
        if return_logits:
            # <CR MIN> torch.stack literally stacks the appended data by making a new dimension on the index 3
            return predicted_tokens, torch.stack(all_factored_logits, dim=3)  # (b, factored_vocab_size, num_factored_vocabs, num_new_frames, h, w)
        else:
            return predicted_tokens

    @staticmethod
    def init_mask(self, prompt_THW):
        # since we generate 1 image at a time, the mask should be for a single frame, not across all frames.
        T, H, W = prompt_THW.size(1), prompt_THW.size(2), prompt_THW.size(3)

        # <CR MIN> unmasked = [B, S]
        unmasked = torch.zeros(prompt_THW.size(0), H * W, dtype=torch.bool, device=prompt_THW.device)
        return unmasked



    def _prepare_states_TJC(self, states_raw_TJ: torch.FloatTensor) -> torch.FloatTensor:
        # ==================================== < states embedding > BEGIN ====================================
        # < CHECK > 
        # 1) 0~20: angle data of joints (take sin, cos to prevent boundary issues around 2 * pi) 
        states_joint_TJ = states_raw_TJ[:, :, :21]
        # 2) 21, 22: grippers indicating whether grip is on/off (still in float, semantically boolean)
        states_grippers_TJ = states_raw_TJ[:, :, 21:23]
        # 3) 23, 24: linear velocity, angular velocity
        # Even though these values are scalar, to keep the dimension of [B T J], slice is used to index 1 element 
        states_linear_velocity_TJ = states_raw_TJ[:, :, 23:24]        
        states_angular_velocity_TJ = states_raw_TJ[:, :, 24:25]


        states_joint_TJC = self.action_joint_embed(states_joint_TJ)
        states_grippers_TJC = self.action_grippers_embed(states_grippers_TJ)
        states_linear_velocity_TJC = self.action_linear_velocity_embed(states_linear_velocity_TJ)
        states_angular_velocity_TJC = self.action_angular_velocity_embed(states_angular_velocity_TJ)

        # states_TJC = [B T(34) J(25) d_model]
        states_raw_TJC = torch.cat(
            [states_joint_TJC, states_grippers_TJC, states_linear_velocity_TJC, states_angular_velocity_TJC],
            dim=2
        )

        # ===================================== < states embedding > END =====================================

        # ===================================== < states compressing > BEGIN =====================================
        # states_TJC = [B T(6) J C]
        states_TJC = self.states_compressor(states_raw_TJC)
        # ====================================== < states compressing > END ======================================
        return states_TJC



    @torch.no_grad()
    def maskgit_generate(
        self,
        prompt_THW: torch.LongTensor,
        out_t: int,
        maskgit_steps: int = 1,
        temperature: float = 0.0,
        unmask_mode: str = "random",
    ) -> tuple[torch.LongTensor, torch.FloatTensor]:
        """
        Performs MaskGIT-style inference to predict frame `out_t`.

        Args:
            prompt_THW: Unfactorized token ids, size (B, T, H, W)
            <CR MIN> NOTE: Factorization happens in iterations

            out_t: Will return predicted unfactorized token ids for this frame.
                Should be >= 1 as the 0th frame is assumed to be given.
                Expects all future frames to be fully masked.
            maskgit_steps: The number of MaskGIT-style inference steps to take.
            temperature: Sampling temperature.
                In the factorized case, sampling is performed for each factorized vocabulary independently.
                If temperature is <= 1e-8, will be greedy (i.e. argmax) instead of actual sampling.
            unmask_mode: The method to determine tokens to unmask during each step of MaskGIT inference.
                Options:
                    - "greedy" for unmasking the most confident tokens, which is matches the original MaskGIT
                    - "random" for randomly choosing tokens to unmask
                "greedy" tends to copy the previous frame, so we default to "random" instead.

        Returns: (sample_HW, factored_logits)
            sample_HW: size (B, H, W) corresponding to predicted unfactorized token ids for frame `out_t`.
            factored_logits: size (B, factored_vocab_size, num_factored_vocabs, H, W).
            NOTE: Before partial sampling
        """
        
        # <CR MIN> Considering 
        # maskgit_steps = N
        # unmask_mode = "greedy"
        
        # Plus, attach residual cross-attention with actions (= s_t+1 - s_t)


        # assume we have pre-masked z{out_t}...zT with all masks
        assert out_t, "maskgit_generate requires out_t > 0"

        # <CR MIN> prompt_THW = [B, T, H, W]
        # Confirms whether token positions (=latent pixels) in every batch and all frames starting from out_t
        # are set to mask_token_id (=masked)
        assert torch.all(prompt_THW[:, out_t:] == self.mask_token_id), \
            f"when generating z{out_t}, frames {out_t} and later must be masked"

        # <CR MIN> 
        # bs: batch size / t: temporal / h: height / w: width
        bs, t, h, w = prompt_THW.size(0), prompt_THW.size(1), prompt_THW.size(2), prompt_THW.size(3)

        # this will be modified in place on each iteration of this loop
        # <CR MIN> unmasked is a boolean tensor for 1 frame marking whether each 
        # token position is still masked or got 'unmasked' (= 'colored' or not)
        # default value is false, which means masked.
        # NOTE: Unmasked is for only 1 frame because MaskGIT generates 1 frame at a time
        unmasked = self.init_mask(prompt_THW)

        # <CR MIN> C is for token embedding
        # <CR MIN> Conducts spatio-temporal self attention
        logits_CTHW = self.compute_logits(prompt_THW)

        # <CR MIN> T = out_t
        # logits_CHW = [B C H W]
        logits_CHW = logits_CTHW[:, :, out_t]
        orig_logits_CHW = logits_CHW.clone()  # Return these original logits, not logits after partially sampling.
        

        # <CR MIN> maskgit_steps: the number of MaskGIT style inference steps
        # <CR MIN> tqdm shows the progress bar during iterations
        for step in tqdm(range(maskgit_steps)):
            
            # Perform a single maskgit step (cosine schedule), updating unmasked in-place
            
            # <CR MIN> Here comes the feedback
            if step > 0:  # recompute logits with updated prompt // compute_logits returns (B)CTHW
                logits_CHW = self.compute_logits(prompt_THW)[:, :, out_t]

            # <CR MIN> Token factorization
            # <CR MIN> vocab_size = Length of a vocab(embedding table)
            # <CR MIN> num_vocabs = The number of vocab(embedding table)
            factored_logits = rearrange(logits_CHW, "b (num_vocabs vocab_size) h w -> b vocab_size num_vocabs h w",
                                        vocab_size=self.config.factored_vocab_size,
                                        num_vocabs=self.config.num_factored_vocabs)

            # <CR MIN> - factored_probs
            # e.g.
            #
            # Shape: [vocab_size, height, width] = [3, 1, 2]
            # logits = torch.tensor([
            #     [[2.0, 1.0]],   # class 0 scores at pixel 0 and 1
            #     [[1.0, 2.0]],   # class 1 scores
            #     [[0.1, 0.1]],   # class 2 scores
            # ])
            #
            # After 'softmax(logits, dim=0)', turns into
            #
            # tensor([[[0.6590, 0.2424]],   # class 0 probs
            #         [[0.2424, 0.6590]],   # class 1 probs
            #         [[0.0986, 0.0986]]])  # class 2 probs
            #
            # When fixing latent position, l_1, l_2, l_3 which are the exp(logits) for word_1, word_2, word_3 sum up to 1 
            #
            # In short, therefore, this takes '3(num_vocabs)' separate softmax summing up to 1 with 
            # '1024(vocab_size)' elements in a vocabulary on each latent position  
            # *LOGICAL FLAW: Temperature should be applied before softmax
            factored_probs = torch.nn.functional.softmax(factored_logits, dim=1)

            # <CR MIN> samples_HW, confidences_HW initialization
            samples_HW = torch.zeros((bs, h, w), dtype=torch.long, device=prompt_THW.device)
            confidences_HW = torch.ones((bs, h, w), dtype=torch.float, device=prompt_THW.device)
            
            # <CR MIN> - FYI) Factorized token
            # Semantically put, this is scaling resolution 
            # -> higher factor has scoarse meaning, while lower factor has finer meaning
            # e.g. 
            # token 1 = "object type" => car
            # token 2 = "attribute" => red
            # token 3 = "motion" => fast

            # Q. Why is factored_probs flipped on num_vocabs?

            # <CR MIN> flip literally flips the index from the last one to the first one
            # [b vocab_size num_vocabs h w] => [b vocab_size num_vocabs(f) h w]
            # after unbind(2), enumerator of [b vocab_size h w], len = num_vocabs
            # NOTE: Vocabulary-wise iteration (Resolution)
            for probs in factored_probs.flip(2).unbind(2):
                if temperature <= 1e-8:  # greedy sampling
                    # <CR MIN> - greedy
                    # Checks every words in the 'current' vocabulary (among the ones going through iterations) 
                    # of a fixed latent position and then saves the 'index' with the highest probability to each position 
                    # Therefore, sample = [B H W] 
                    sample = probs.argmax(dim=1)
                else:
                    # Categorical expects last dim to be channel dim
                    # <CR MIN> After rearrange, probs = [b, h, w, vocab_size]
                    dist = torch.distributions.categorical.Categorical(
                        # *LOGICAL FLAW: Temperature should be applied before softmax
                        probs=rearrange(probs, "b vocab_size ... -> b ... vocab_size") / temperature
                    )
                    # <CR MIN> sample() method samples index according to the probabilites (which are the values of the lowest dimension) 
                    # sample = [B H W] 
                    sample = dist.sample()


                # <CR MIN> Adapting to factorized tokens -> Element-wise multiplication to change the 'column' of factors
                # <CR MIN> [17]  ==>  [17 * (512) + 32]  ==>  [17 * (512 * 512) + 32 * (512) + 64]
                # <CR MIN> Confusing case: '0'?
                # => 17 => 17 * (512) + 0 => 17 * (512 * 512) + 0 * (512) + 32
                # Therefore, it is PERFECTLY NORMAL for this to have '0' after initiailzation
                # NOTE: Factorized tokens are like bit shifting
                # NOTE: We hereby update sample before masking
                samples_HW *= self.config.factored_vocab_size
                samples_HW += sample

                # <CR MIN> probs = [b vocab_size h w] / 1 means dim=1 , which is specifying the dimension to search when retrieving values.
                # gather() retrieves value from the index that sample.unsqueeze(1) specifies
                
                # <CR MIN> - How does gather() work?
                # 1. probs = [b vocab_size h w], sample.unsqueeze(1) = [b 1 h w] (= indicates indices for each word)
                # 2. gather() retrieves value in the dimension of 1 IAW sample.unsqueeze(1)
                # 3. .squeeze(1) removes the dimension of 1 and eventually, the whole function returns [b h w] with confidence for its elements
                # Semantically, confidences_HW conducts accumulative multiplication (joint probability)
                # on confidences of the most significant words in each vocabs for each latent position
                # NOTE: Here comes joing probability of factorized tokens
                confidences_HW *= torch.gather(probs, 1, sample.unsqueeze(1)).squeeze(1)


            # <CR MIN> A frame with boolean values indicating whether each latent position has been unmasked or not
            prev_unmasked = unmasked.clone()
            
            # <CR MIN> Rearranging the out_t-th frame of input tensor // but from the previous iteration
            # prompt_THW gets overwritted after each iteration 
            prev_img_flat = rearrange(prompt_THW[:, out_t], "B H W -> B (H W)")

            # <CR MIN> Flatten frames [B, S]
            samples_flat = samples_HW.reshape(bs, self.config.S)



            # <CR MIN> Except for the last maskgit step
            if step != maskgit_steps - 1:  # skip masking for last maskgit step
                # use cosine mask scheduling function, n is how many of frame out_t to mask

                # <CR MIN> The number of tokens to keep masked after this step
                n = math.ceil(cosine_schedule((step + 1) / maskgit_steps) * self.config.S)

                if unmask_mode == "greedy":
                    # set the n patches with the least confidence to mask_token
                    # <CR MIN> confidences_flat = [B, S]
                    confidences_flat = confidences_HW.reshape(bs, self.config.S)
                elif unmask_mode == "random":
                    # randomize confidences, so that patches are randomly masked
                    # <CR MIN> confidences are randomly set // [B, S]
                    confidences_flat = torch.rand_like(confidences_HW).reshape(bs, self.config.S)
                    # not probability distribution anymore, but only relative order matters
                else:
                    raise NotImplementedError(f"Expected `unmask_mode` to be one of ['greedy', 'random'], "
                                              f"got {unmask_mode}")

                # <CR MIN> setting confidences for already unmasked latent positions as inf
                confidences_flat[unmasked] = torch.inf
                # <CR MIN> argsort sorts elements in ascending order and returns indices(arguments)
                least_confident_tokens = torch.argsort(confidences_flat, dim=1)
                # unmask the (self.config.S - n) most confident tokens
                
                # <CR MIN> scatter_(dim, index, src)
                # note that least_confident_tokens returns indices
                # marking (self.config_S - n) tokens to 'unmasked'
                unmasked.scatter_(1, least_confident_tokens[:, n:], True)
                # <CR MIN> Masking n least confident tokens
                samples_flat.scatter_(1, least_confident_tokens[:, :n], self.mask_token_id)


            # copy previously unmasked values from prompt input into sample
            # <CR MIN> Loading the previous value of each latent space to samples_flat of this iteration
            # <CR MIN> For the already unmasked ones, just loads the token IDs from previous image
            # NOTE: Logits for each latent position can change
            samples_flat[prev_unmasked] = prev_img_flat[prev_unmasked]
            # <CR MIN> '-1' is a placeholder that leads reshape() to figure out the size of the dimension on its own
            samples_HW = samples_flat.reshape(-1, h, w)

            # feed back to iteratively decode
            prompt_THW[:, out_t] = samples_HW

        # Return the final sample and logits
        return samples_HW, rearrange(
            orig_logits_CHW, "B (num_vocabs vocab_size) H W -> B vocab_size num_vocabs H W",
            vocab_size=self.config.factored_vocab_size, num_vocabs=self.config.num_factored_vocabs, H=h, W=w
        )
    
    # ====================================== < MaskGIT for World Model > BEGIN ======================================

    def maskgit_generate_world_model(
        self,
        prompt_THW: torch.LongTensor,              # [1, 6, 32, 32]
        prompt_states_raw_TJ: torch.FloatTensor,   # [1, 34, 25]
        out_t: int,
        maskgit_steps: int = 8,
        temperature: float = 0.0,
        unmask_mode: str = "greedy",
    ) -> tuple[torch.LongTensor, torch.FloatTensor]:
        """
        Performs MaskGIT-style inference to predict frame `out_t`.

        Args:
            prompt_THW: Unfactorized token ids, size (B, T, H, W)
            NOTE: The frames for t >= out_t are masked
            
            prompt_actions_TJ: temporal actions, size (B T J) (J = 25)

            out_t: Will return predicted unfactorized token ids for this frame.
                Should be >= 1 as the 0th frame is assumed to be given.
                Expects all future frames to be fully masked.
            maskgit_steps: The number of MaskGIT-style inference steps to take.
            temperature: Sampling temperature.
                In the factorized case, sampling is performed for each factorized vocabulary independently.
                If temperature is <= 1e-8, will be greedy (i.e. argmax) instead of actual sampling.
            unmask_mode: The method to determine tokens to unmask during each step of MaskGIT inference.
                Options:
                    - "greedy" for unmasking the most confident tokens, which is matches the original MaskGIT
                    - "random" for randomly choosing tokens to unmask
                "greedy" tends to copy the previous frame, so we default to "random" instead.

        Returns: (sample_HW, factored_logits)
            sample_HW: size (B, H, W) corresponding to predicted unfactorized token ids for frame `out_t`.
            factored_logits: size (B, factored_vocab_size, num_factored_vocabs, H, W).
            NOTE: Before partial sampling
        """
        
        # <CR MIN> Considering 
        # maskgit_steps = N
        # unmask_mode = "greedy"
        
        # Plus, attach residual cross-attention with actions (= s_t+1 - s_t)

        # assume we have pre-masked z{out_t}...zT with all masks
        assert out_t, "maskgit_generate requires out_t > 0"

        # <CR MIN> prompt_THW = [B, T, H, W]
        # Confirms whether token positions (=latent pixels) in every batch and all frames starting from out_t
        # are set to mask_token_id (=masked)
        assert torch.all(prompt_THW[:, out_t:] == self.mask_token_id), \
            f"when generating z{out_t}, frames {out_t} and later must be masked"

        bs, t, h, w = prompt_THW.size(0), prompt_THW.size(1), prompt_THW.size(2), prompt_THW.size(3)

        # [B S(H*W)]
        unmasked = self.init_mask(prompt_THW)
        
        # prompt_states_TJC = [B T(6) J d_model]
        prompt_states_TJC = self._prepare_states_TJC(prompt_states_raw_TJ)

        # < CHECK > Added prompt_actions_TJ
        logits_CTHW = self.compute_logits_world_model(prompt_THW, prompt_states_TJC)

        # [B C H W] logits of the unmasked frame
        logits_CHW = logits_CTHW[:, :, out_t]
        

        for step in tqdm(range(maskgit_steps)):
            

            if step > 0:  # recompute logits with updated prompt // compute_logits returns (B)CTHW
                logits_CHW = self.compute_logits_world_model(prompt_THW, prompt_states_TJC)[:, :, out_t]

            # factored_logits = [B V N H W]
            factored_logits = rearrange(logits_CHW, "b (num_vocabs vocab_size) h w -> b vocab_size num_vocabs h w",
                                        vocab_size=self.config.factored_vocab_size,
                                        num_vocabs=self.config.num_factored_vocabs)

            # factored_probs = [B V N H W]
            factored_probs = torch.softmax(factored_logits / max(temperature, 1e-8), dim=1)

            samples_HW = torch.zeros((bs, h, w), dtype=torch.long, device=prompt_THW.device)
            confidences_HW = torch.ones((bs, h, w), dtype=torch.float, device=prompt_THW.device)
            
            # probs: [B vocab_size H W] / unbound with num_vocabs
            for probs in factored_probs.flip(2).unbind(2):
                if temperature <= 1e-8:  # greedy sampling
                    sample = probs.argmax(dim=1)
                else:
                    # Categorical expects last dim to be channel dim
                    dist = torch.distributions.categorical.Categorical(
                        probs=rearrange(probs, "b vocab_size ... -> b ... vocab_size"))
                    # dist = [B H W vocab_size]
                    # sample = [B H W]
                    sample = dist.sample()
                # samples_HW = [B H W]
                # *= : Unfactorizing
                samples_HW *= self.config.factored_vocab_size
                # Accumulating factors
                samples_HW += sample

                # confidences_HW 'multiplies up' the probabilities of sampled class
                # Again, unfactorization with joint probability
                # confidences_HW = [B H W]
                confidences_HW *= torch.gather(probs, 1, sample.unsqueeze(1)).squeeze(1)

            prev_unmasked = unmasked.clone()
            prev_img_flat = rearrange(prompt_THW[:, out_t], "B H W -> B (H W)")
            samples_flat = samples_HW.reshape(bs, self.config.S)


            if step != maskgit_steps - 1:  # skip masking for last maskgit step
                # use cosine mask scheduling function, n is how many of frame out_t to mask

                n = math.ceil(cosine_schedule((step + 1) / maskgit_steps) * self.config.S)

                if unmask_mode == "greedy":
                    confidences_flat = confidences_HW.reshape(bs, self.config.S)
                elif unmask_mode == "random":
                    confidences_flat = torch.rand_like(confidences_HW).reshape(bs, self.config.S)
                    # not probability distribution anymore, but only relative order matters
                else:
                    raise NotImplementedError(f"Expected `unmask_mode` to be one of ['greedy', 'random'], "
                                              f"got {unmask_mode}")

                confidences_flat[unmasked] = torch.inf
                least_confident_tokens = torch.argsort(confidences_flat, dim=1)
                
                unmasked.scatter_(1, least_confident_tokens[:, n:], True)
                samples_flat.scatter_(1, least_confident_tokens[:, :n], self.mask_token_id)


            samples_flat[prev_unmasked] = prev_img_flat[prev_unmasked]
            samples_HW = samples_flat.reshape(-1, h, w)

            # feed back to iteratively decode
            prompt_THW[:, out_t] = samples_HW

        # Return the final sample and logits
        return samples_HW, logits_CHW
        
    # ======================================= < MaskGIT for World Model > END =======================================



    def compute_loss_and_acc(self, logits_CTHW, targets_THW, relevant_mask_THW):
        
        # Video token prediction
        targets_THW = targets_THW.clone()
        
        # < MIN > Removed for world model
        # logits_CTHW, targets_THW = logits_CTHW[:, :, 1:], targets_THW[:, 1:]  # first frame always unmasked

        # factored_logits = [B V N_V T H W]
        factored_logits = rearrange(logits_CTHW,
                                    "b (num_vocabs vocab_size) t h w -> b vocab_size num_vocabs t h w",
                                    vocab_size=self.config.factored_vocab_size,
                                    num_vocabs=self.config.num_factored_vocabs)

        # factored_targets = [B N_V T H W]
        factored_targets = factorize_labels(targets_THW)

    
        # Since cross-entropy is in log, factors MUST be summed, not mulitplied
        # From sum to mean to sustain similar scale of loss without factorization
        # loss_THW = F.cross_entropy(factored_logits, factored_targets, reduction="none").mean(dim=1)
        loss_THW = F.cross_entropy(factored_logits, factored_targets, reduction="none").sum(dim=1)

        acc_THW = (factored_logits.argmax(dim=1) == factored_targets).all(dim=1)
        
        # Compute the mean masked error.
        # Multiply loss values by mask instead of indexing them, more computationally efficient.
        num_masked_tokens = torch.sum(relevant_mask_THW)
        relevant_loss = torch.sum(loss_THW * relevant_mask_THW) / num_masked_tokens
        relevant_acc = torch.sum(acc_THW * relevant_mask_THW).float() / num_masked_tokens
    
        # only optimize on the masked/noised logits?
        return relevant_loss, relevant_acc

    def compute_logits(self, x_THW):
        # x_THW is for z0,...,zT while x_targets is z1,...,zT
        
        # <CR MIN> S: spatial, flattened H * W
        x_TS = rearrange(x_THW, "B T H W -> B T (H W)")
        
        # <CR MIN> token_embed.forward(x_TS) -> returns a tensor but with embedding attached
        # Factorized tokens
        # C indicates embedding vector in 'd_model'
        x_TSC = self.token_embed(x_TS)

        # additive embeddings, using the same vocab space
        # <CR MIN> Positional embedding is learnable
        # self.decoder = STTransformerDecoder
        x_TSC = self.decoder(x_TSC + self.pos_embed_TSC)

        # <CR MIN> Converting embedding vectors into logits(raw class score for classification)
        x_next_TSC = self.out_x_proj(x_TSC)

        logits_CTHW = rearrange(x_next_TSC, "B T (H W) C -> B C T H W", H=self.h, W=self.w)
        return logits_CTHW

    # ======================================= < compute_logits_world_model > BEGIN =======================================

    def compute_logits_world_model(self, x_THW, states_TJC):
        # x_THW is for z0,...,zT while x_targets is z1,...,zT
        
        # < CHECK > 'out_t' indicates the last temporal index for action

        # <CR MIN> S: spatial, flattened H * W
        x_TS = rearrange(x_THW, "B T H W -> B T (H W)")
        
        # <CR MIN> token_embed.forward(x_TS) -> returns a tensor but with embedding attached
        # Factorized tokens
        # C indicates embedding vector in 'd_model'
        # x_TSC = [B T(6) S C]
        x_TSC = self.token_embed(x_TS)


        # additive embeddings, using the same vocab space
        # <CR MIN> Positional embedding is learnable
        # self.decoder = STTransformerDecoderWorldModel

        # positional embedding applied
        x_TSC = x_TSC + self.pos_embed_TSC

        T, S = x_TSC.size(1), x_TSC.size(2)
        J = states_TJC.size(2)
        N = S + J

        # States prefixing
        x_TNC = torch.cat([x_TSC, states_TJC], dim = 2)

        x_TNC = self.decoder_world_model(x_TNC)
        
        # Do not include action tokens for loss computation
        x_TSC = x_TNC[:, :, :S]

        # <CR MIN> Converting embedding vectors into logits(raw class score for classification)
        # C = 120 (40 + 40 + 40, after factorization)

        x_next_TSC = self.out_x_proj(x_TSC)

        logits_CTHW = rearrange(x_next_TSC, "B T (H W) C -> B C T H W", H=self.h, W=self.w)
        return logits_CTHW

    
    # ======================================== < compute_logits_world_model > END ========================================
    

    def forward(self, input_ids, labels, states, step_seq):
        '''
        from data.py -> collator_fn, you can define which data to get from batch dataset
        
        batch = collate_fn(batch_samples)
        
        FYI) batch_samples are dictionaries (with information for each sequence) returned by __getitem__

        And collate_fn defines how to process data from dictionaries

        actions = [B T 25]
        '''

        # < CHECK > actions 'Temporal', 'Joint'


        # states_raw_TJ = [B T(34) 25]
        states_raw_TJ = states 

        states_TJC = self._prepare_states_TJC(states_raw_TJ)

        # x_THW = [B T H W] // T = 6  
        x_THW = input_ids

        # ================================= < World Model applied > BEGIN =================================

        logits_CTHW = self.compute_logits_world_model(x_THW, states_TJC)

        # ================================= < World Model applied > END =================================

        # < TO BE CONFIRMED > labels are reshaped in train.py
        # labels = rearrange(labels, "B (T H W) -> B T H W", T=T, H=H, W=W)

        # Record the loss over masked tokens only to make it more comparable to LLM baselines
        # relevant_mask = [B T H W]
        relevant_mask = x_THW[:, :] == self.mask_token_id  # could also get mask of corrupted tokens by uncommenting line in `get_maskgit_collator`
        # Exclude the rest of masked frames from loss computation
        relevant_mask[:, (step_seq+1):, :, :] = False

        relevant_loss, relevant_acc = self.compute_loss_and_acc(logits_CTHW, labels, relevant_mask)

        return ModelOutput(loss=relevant_loss, acc=relevant_acc, logits=logits_CTHW)

    def init_weights(self):
        """ Works with and without muP. """
        std = 0.02
        for module in self.modules():
            if isinstance(module, nn.Linear):
                if hasattr(module.weight, "infshape"):  # muP
                    mup.normal_(module.weight, mean=0.0, std=std)
                else:
                    module.weight.data.normal_(mean=0.0, std=std)

                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, nn.Embedding):
                module.weight.data.normal_(mean=0.0, std=std)
                if module.padding_idx is not None:
                    module.weight.data[module.padding_idx].zero_()

    def set_mup_shapes(self, rescale_params=False):
        base_config = self.config.shallow_copy()
        base_config.num_heads = 8
        base_config.d_model = 256  # currently hardcoding to this shape
        base_model = STMaskGIT(base_config)

        mup.set_base_shapes(self, base_model, rescale_params=rescale_params)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        """ Extra logic for muP. """
        model = super().from_pretrained(*args, **kwargs)
        if model.config.use_mup:
            model.set_mup_shapes(rescale_params=False)

        return model


class FixedMuReadout(mup.MuReadout):
    def forward(self, x):
        """
        Using `return super(mup.MuReadout, self).forward(self.output_mult * x / self.width_mult())` with `torch.compile`
        results in two divisions by `self.width_mult()` for some reason
        """
        # return F.linear(self.output_mult * x / self.width_mult(), self.weight, self.bias)  # equivalent
        return nn.Linear.forward(self, self.output_mult * x / self.width_mult())
