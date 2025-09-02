import torch
from torch import nn
from xformers.ops import LowerTriangularMask, memory_efficient_attention, unbind
import os

import torch.nn.functional as F

XFORMERS_DISABLED = os.environ.get("XFORMERS_DISABLED", "false").lower() == "true"


class BasicSelfAttention(nn.Module):
    def __init__(
        self,
        num_heads: int,
        d_model: int,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        qk_norm: bool = True,
        use_mup: bool = True,
        attn_drop: float = 0.0,
    ) -> None:
        super().__init__()

        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # Scaling by 8 to be equal when head_dim=64
        # <CR MIN> if use_mup: 8 / d_k
        # else: (1 / sqrt(self.head_dim => d_k))
        self.scale = 8/self.head_dim if use_mup else self.head_dim**-0.5
        self.qkv = nn.Linear(d_model, d_model * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(d_model, d_model, bias=proj_bias)
        self.qk_norm = qk_norm
        if self.qk_norm:
            # qk normalization https://arxiv.org/pdf/2302.05442
            # Note that LN is done in fp32, so they have to be
            self.norm = nn.LayerNorm(self.head_dim, eps=1e-05)

    def forward(self, x: torch.Tensor, causal: bool = False) -> torch.Tensor:
        # <CR MIN> B: Batch N: Number of tokens(=sequence length) C: Channel (embedding dimension)
        # x = [B N C]
        B, N, C = x.shape
        
        # <CR MIN> qkv = [3(Q, K, V), B, num_heads, N, C // num_heads (=C')]
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)

        q, k, v = qkv[0], qkv[1], qkv[2]

        if self.qk_norm:
            # <CR MIN> Normalization conducted and for more information, go through the paper above
            q = self.norm(q)
            k = self.norm(k)
            # LN done in float32, cast back to bf16
            q = q.to(dtype=v.dtype)
            k = k.to(dtype=v.dtype)
        q *= self.scale
        # <CR MIN> k.transpose(-2, -1) = [B, num_heads, C', N]
        # q @ k.transpose -> N x C' @ C' x N -> N x N (Omitted batches)
        # attn = [B, num_heads, N, N]
        # In this procdure, torch.Tensor dispatches this instruction to a CUDA kenrnel and GPU handles
        # Multi-threading to compute the value more efficiently
        attn = q @ k.transpose(-2, -1)

        # <CR MIN> For temporal attention, masks upcoming token that the model can infer with previous tokens
        if causal:
            # <CR MIN> Very large negative number
            mask_value = -torch.finfo(attn.dtype).max
            i, j = attn.shape[-2:]
            # <CR MIN> torch.tril(torch.ones(i,j)).bool()
            # T F F F
            # T T F F
            # T T T F
            # T T T T 

            # '~' inverts   
            # F T T T
            # F F T T
            # F F F T
            # F F F F
            
            # to(attn.device) loads this tensor to attn.device
            mask = ~torch.tril(torch.ones(i, j)).bool().to(attn.device)
            # <CR MIN> Applies mask and set the value to mask_value that it can be zeroed-out with softmax afterward
            attn = attn.masked_fill(mask, mask_value)

        # <CR MIN> dim designates the dimension to conduct softmax on (In this case, the last dimension )
        attn = attn.softmax(dim=-1)

        # <CR MIN> 
        # attn = [B, num_heads, N, N], v = [B, num_heads, N, C'] => attn @ v = [B, num_heads, N, C']
        # x = [B, N, num_heads, C'] // after transpose
        # x = [B, N, C] (C = num_heads * C') // after reshape
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        # <CR MIN> Learnable projection matrix
        # (d_model) X (d_model)
        x = self.proj(x)
        return x


class MemoryEfficientAttention(BasicSelfAttention):
    # NOTE: Mem-eff attention from xformers is actually Flash Attention 2
        
    def forward(self, x: torch.Tensor, causal: bool = False) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = unbind(qkv, 2)
        if self.qk_norm:
            q = self.norm(q)
            k = self.norm(k)
            # LN done in float32, cast back to bf16
            q = q.to(dtype=v.dtype)
            k = k.to(dtype=v.dtype)

        attn_bias = LowerTriangularMask() if causal else None
        x = memory_efficient_attention(q, k, v, attn_bias=attn_bias, scale=self.scale)
        x = x.reshape([B, N, C])

        x = self.proj(x)
        return x



# ======================================== < Cross Attention for World Model > BEGIN ========================================
class CrossAttention(nn.Module):
    def __init__(
        self,
        num_heads: int,
        d_model: int,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        qk_norm: bool = True,
        use_mup: bool = True,
        attn_drop: float = 0.0,
    ) -> None:
        super().__init__()

        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # Scaling by 8 to be equal when head_dim=64
        # <CR MIN> if use_mup: 8 / d_k
        # else: (1 / sqrt(self.head_dim => d_k))
        self.scale = 8/self.head_dim if use_mup else self.head_dim**-0.5
        self.qkv = nn.Linear(d_model, d_model * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(d_model, d_model, bias=proj_bias)
        self.qk_norm = qk_norm
        if self.qk_norm:
            # qk normalization https://arxiv.org/pdf/2302.05442
            # Note that LN is done in fp32, so they have to be
            self.norm = nn.LayerNorm(self.head_dim, eps=1e-05)

    def forward(self, Q_input: torch.Tensor, KV_input: torch.Tensor, causal: bool = False) -> torch.Tensor:
        # <CR MIN> B: Batch N: Number of tokens(=sequence length) C: Channel (embedding dimension)
        # Q_input = [B N C]
        # KV_input = [B N C]
        B, N, C = Q_input.shape
        # [4 3 d_model]
        # [4 3 d_model]
        
        # <CR MIN> q, k, v = [B, num_heads, N, C // num_heads (=C')]
        q = Q_input.reshape(B, self.num_heads, N, C // self.num_heads)
        k = KV_input.reshape(B, self.num_heads, N, C // self.num_heads)
        v = KV_input.reshape(B, self.num_heads, N, C // self.num_heads)

        if self.qk_norm:
            # <CR MIN> Normalization conducted and for more information, go through the paper above
            q = self.norm(q)
            k = self.norm(k)
            # LN done in float32, cast back to bf16
            q = q.to(dtype=v.dtype)
            k = k.to(dtype=v.dtype)
        q *= self.scale
        # <CR MIN> k.transpose(-2, -1) = [B, num_heads, C', N]
        # q @ k.transpose -> N x C' @ C' x N -> N x N (Omitted batches)
        # attn = [B, num_heads, N, N]
        # In this procdure, torch.Tensor dispatches this instruction to a CUDA kenrnel and GPU handles
        # Multi-threading to compute the value more efficiently
        attn = q @ k.transpose(-2, -1)

        # <CR MIN> For temporal attention, masks upcoming token that the model can infer with previous tokens
        if causal:
            # <CR MIN> Very large negative number
            mask_value = -torch.finfo(attn.dtype).max
            i, j = attn.shape[-2:]
            # <CR MIN> torch.tril(torch.ones(i,j)).bool()
            # T F F F
            # T T F F
            # T T T F
            # T T T T 

            # '~' inverts   
            # F T T T
            # F F T T
            # F F F T
            # F F F F
            
            # to(attn.device) loads this tensor to attn.device
            mask = ~torch.tril(torch.ones(i, j)).bool().to(attn.device)
            # <CR MIN> Applies mask and set the value to mask_value that it can be zeroed-out with softmax afterward
            attn = attn.masked_fill(mask, mask_value)

        # <CR MIN> dim designates the dimension to conduct softmax on (In this case, the last dimension )
        attn = attn.softmax(dim=-1)

        # <CR MIN> 
        # attn = [B, num_heads, N, N], v = [B, num_heads, N, C'] => attn @ v = [B, num_heads, N, C']
        # x = [B, N, num_heads, C'] // after transpose
        # x = [B, N, C] (C = num_heads * C') // after reshape
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        # <CR MIN> Learnable projection matrix
        # (d_model) X (d_model)
        x = self.proj(x)
        return x

# ========================================= < Cross Attention for World Model > END =========================================




class FrameActionCrossAttn(nn.Module):
    """
    Q: per-frame reps  x_TSC  [B, T, S, C]
    K,V: per-frame actions   actions_TC [B, T, J, C]
    Returns: cond_TSC with SAME shape [B, T, S, C]
    Each frame t uses ONLY its own action at t (no temporal mixing).
    """
    def __init__(self, d_model, num_heads=4, attn_drop=0.0):
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.mha    = nn.MultiheadAttention(d_model, num_heads,
                                            batch_first=True, dropout=attn_drop)
        self.q_ln   = nn.LayerNorm(d_model)
        self.kv_ln  = nn.LayerNorm(d_model)
        self.out    = nn.Linear(d_model, d_model, bias=True)

        # DEBUGGING - Adding joint embedding to differentiate KV

        # J is hard coded to be 25
        # self.joint_embed = nn.Embedding(J, d_model)
        self.joint_embed = nn.Embedding(25, d_model)
        


    def forward(self, x_TSC, actions_TJC):


        B, T, S, C = x_TSC.shape
        _, _, J, _ = actions_TJC.shape

        # DEBUGGING - Adding joint embedding to differentiate KV
        j_idx = torch.arange(J, device=actions_TJC.device)
        actions_TJC = actions_TJC + self.joint_embed(j_idx)[None,None,:,:]

        
        # Flatten (B,T) so each frame is its own "batch item"
        
        # DEBUGGING - Inactivated layer norm
        #Q = self.q_proj(self.q_ln(x_TSC)).reshape(B*T, S, C)        # [BT, S, C]
        Q = self.q_proj(x_TSC).reshape(B*T, S, C)        # [BT, S, C]

        # Per-frame K,V of length 1: only the action at the same time step t
        
        # DEBUGGING - Inactivated layer norm
        KV = self.kv_ln(actions_TJC).reshape(B*T, J, C)              # [BT, J, C]
        #KV = actions_TJC.reshape(B*T, J, C)              # [BT, J, C]


        K  = self.k_proj(KV)                 # [BT, J, C]
        V = self.v_proj(KV)                  # [BT, J, C]

        # Cross-attn: queries S attend to J keys/values (the frame's action - J(=25) long)
        Y, attn_map = self.mha(Q, K, V)                                    # [BT, S, C]


        # attn_map is for DEBUGGING
        print("Q_var: ", Q.var(dim=1).mean())
        print("K_var:", K.var(dim=-1).mean())
        print("attn_map: ", attn_map[0])

        # Residual
        Y = Y + Q

        Y = self.out(Y).reshape(B, T, S, C)                         # [B, T, S, C]
        return Y

if XFORMERS_DISABLED:
    SelfAttention = BasicSelfAttention
else:
    SelfAttention = MemoryEfficientAttention