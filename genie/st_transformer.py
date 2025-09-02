from torch import nn, Tensor
from einops import rearrange

from genie.attention import SelfAttention, FrameActionCrossAttn


class Mlp(nn.Module):
    def __init__(
        self,
        d_model: int,
        mlp_ratio: float = 4.0,
        mlp_bias: bool = True,
        mlp_drop: float = 0.0,
    ) -> None:
        super().__init__()
        hidden_dim = int(d_model * mlp_ratio)
        self.fc1 = nn.Linear(d_model, hidden_dim, bias=mlp_bias)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, d_model, bias=mlp_bias)
        self.drop = nn.Dropout(mlp_drop)

    def forward(self, x: Tensor) -> Tensor:
        x = self.drop(self.act(self.fc1(x)))
        x = self.drop(self.fc2(x))
        return x


class STBlock(nn.Module):
    # See Figure 4 of https://arxiv.org/pdf/2402.15391.pdf
    def __init__(
        self,
        num_heads: int,
        d_model: int,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        qk_norm: bool = True,
        use_mup: bool = True,
        attn_drop: float = 0.0,
        mlp_ratio: float = 4.0,
        mlp_bias: bool = True,
        mlp_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.Identity() if qk_norm else nn.LayerNorm(d_model, eps=1e-05)
        # sequence dim is over each frame's 16x16 patch tokens
        self.spatial_attn = SelfAttention(
            num_heads=num_heads,
            d_model=d_model,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            qk_norm=qk_norm,
            use_mup=use_mup,
            attn_drop=attn_drop,
        )

        # sequence dim is over time sequence (16)
        self.temporal_attn = SelfAttention(
            num_heads=num_heads,
            d_model=d_model,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            qk_norm=qk_norm,
            use_mup=use_mup,
            attn_drop=attn_drop,
        )
        
        self.norm2 = nn.Identity() if qk_norm else nn.LayerNorm(d_model, eps=1e-05)
        self.mlp = Mlp(d_model=d_model, mlp_ratio=mlp_ratio, mlp_bias=mlp_bias, mlp_drop=mlp_drop)
        
    def forward(self, x_TSC: Tensor) -> Tensor:

        # <CR MIN> The axis that is multiplied to batch is intended to be fixed
        # e.g. for spatial attention, (B T) makes up a batch for spatial attention
        # flattening batch and time dimension gets S elements to go through attention algorithm with each other.  
        # and the object of batch is named as dimensions 'other than' batch.
        # e.g. x_SC = [B, S, C], x_TC = [B, T, C] (B usually gets flattened with T or S to implement spatial or temporal attn)

        # Process attention spatially
        T, S = x_TSC.size(1), x_TSC.size(2)
        x_SC = rearrange(x_TSC, 'B T S C -> (B T) S C')
        # <CR MIN> Since the sequence is spatial, causal is fault by default
        # x_SC = [B, N, C]
        # Residual
        x_SC = x_SC + self.spatial_attn(self.norm1(x_SC))

        # Process attention temporally
        x_TC = rearrange(x_SC, '(B T) S C -> (B S) T C', T=T)
        # <CR MIN> Since the sequence is temporal, causal should be set to True
        # causal applies temporal masking that the model can keep its focus on previous tokens
        # x_TC = [B, N, C]
        # Residual
        x_TC = x_TC + self.temporal_attn(x_TC, causal=True)

        # Apply the MLP
        # <CR MIN> Still, residual and MLP is to expand depth of the model
        x_TC = x_TC + self.mlp(self.norm2(x_TC))
        x_TSC = rearrange(x_TC, '(B S) T C -> B T S C', S=S)
        return x_TSC

# ========================================== < Cross-attention Block for World Model > BEGIN ==========================================

class CABlock(nn.Module):
    def __init__(
        self,
        num_heads: int,
        d_model: int,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        qk_norm: bool = True,
        use_mup: bool = True,
        attn_drop: float = 0.0,
        mlp_ratio: float = 4.0,
        mlp_bias: bool = True,
        mlp_drop: float = 0.0,
    ) -> None:

        super().__init__()
        self.norm1 = nn.Identity() if qk_norm else nn.LayerNorm(d_model, eps=1e-05)
    

        # < CHECK > Cross-attention between 1 frame (pooled) and 1 action 
        self.cross_attn = FrameActionCrossAttn(d_model = d_model, num_heads=num_heads, attn_drop=attn_drop)
    
        self.norm2 = nn.Identity() if qk_norm else nn.LayerNorm(d_model, eps=1e-05)
        self.mlp = Mlp(d_model=d_model, mlp_ratio=mlp_ratio, mlp_bias=mlp_bias, mlp_drop=mlp_drop)
        
    def forward(self, x_TSC: Tensor, actions_TJC: Tensor) -> Tensor:

        # x_TSC = [4 T 1024 d_model]
        # actions_TJC = [4 T 25 d_model]

        # No residual for cross-attention in this level - internally implemented in the cross_atn
        # One frame attends to a J(=25) long action
        x_TSC = self.cross_attn(x_TSC, actions_TJC)

        # Apply the MLP
        # <CR MIN> Still, residual and MLP is to expand depth of the model
        x_TSC = x_TSC + self.mlp(self.norm2(x_TSC))
        return x_TSC

# =========================================== < Cross-attention Block for World Model > END ===========================================


class STTransformerDecoder(nn.Module):
    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        d_model: int,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        qk_norm: bool = True,
        use_mup: bool = True,
        attn_drop: float = 0.0,
        mlp_ratio: float = 4.0,
        mlp_bias: bool = True,
        mlp_drop: float = 0.0,
    ):
        super().__init__()

        # <CR MIN> num_layers = 32 by default

        # <CR MIN> All the configurations are passed as command line arguments
        self.layers = nn.ModuleList([STBlock(
            num_heads=num_heads,
            d_model=d_model,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            qk_norm=qk_norm,
            use_mup=use_mup,
            attn_drop=attn_drop,
            mlp_ratio=mlp_ratio,
            mlp_bias=mlp_bias,
            mlp_drop=mlp_drop,
        ) for _ in range(num_layers)])

    def forward(self, tgt):
        x = tgt
        for layer in self.layers:
            x = layer(x)

        return x

# ========================================= < Decoder for World Model > BEGIN =========================================

class STTransformerDecoderWorldModel(nn.Module):
    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        d_model: int,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        qk_norm: bool = True,
        use_mup: bool = True,
        attn_drop: float = 0.0,
        mlp_ratio: float = 4.0,
        mlp_bias: bool = True,
        mlp_drop: float = 0.0,
    ):
        super().__init__()

        # <CR MIN> num_layers = 32 by default














        # <TEST> Setting the number of self layer to be 4
        # Cross attention 적용 해보느라고 모듈로 연산 들어가니깐 5
        num_layers = 5










        # <CR MIN> All the configurations are passed as command line arguments
        # < CHECK > Cross-attention is conducted every 3 layers, and ensures to take CABlock for the last layer
        self.layers = nn.ModuleList([STBlock(
            num_heads=num_heads,
            d_model=d_model,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            qk_norm=qk_norm,
            use_mup=use_mup,
            attn_drop=attn_drop,
            mlp_ratio=mlp_ratio,
            mlp_bias=mlp_bias,
            mlp_drop=mlp_drop,
    
        ) if (num_layers - 1 - i) % num_layers != 0     # DEBUGGING - 3=>num_layers (Applying CA only on the last layer)
        else CABlock(
            num_heads=num_heads,
            d_model=d_model,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            qk_norm=qk_norm,
            use_mup=use_mup,
            attn_drop=attn_drop,
            mlp_ratio=mlp_ratio,
            mlp_bias=mlp_bias,
            mlp_drop=mlp_drop,
        )
        for i in range(num_layers)])

    # < CHECK > 
    def forward(self, tgt, actions_TJC):
        x = tgt
        for layer in self.layers:
            if isinstance(layer, CABlock):
                # DEBUGGING
                # x = layer(x, actions_TJC)
                continue
            else:
                x = layer(x)

        return x

# ========================================== < Decoder for World Model > END ==========================================
