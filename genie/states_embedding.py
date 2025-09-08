# This encoder encodes the latent action into d_model, which is transformer internal embedding
# 'Action encoder' that encodes raw actions (in the window size of 17) still has to be implemented.

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def wrap_angle(theta):
    """wraps radian input into [-pi, pi]"""
    return (theta + math.pi) % (2 * math.pi) - math.pi

def fourier_features(theta, harmonics=3):
    """
    theta: [B T J], radian 
    returns: [B T J 2*harmonics],  (sin, cos)
    """
    ks = torch.arange(1, harmonics+1, device=theta.device, dtype=theta.dtype)
    # broadcasting: [..., 1] * [k] -> [..., k]
    ktheta = theta.unsqueeze(-1) * ks
    return torch.cat([torch.sin(ktheta), torch.cos(ktheta)], dim=-1)

class JointAngleEmbedding(nn.Module):
    """
    gets : [B, T, J] 
    returns : [B, T, J, C]
    - harmonics: the number of each sin/cos harmonics
    - include_velocity: indicates whether Δθ is included
    - per_joint: indicates whether linear layer is applied to each joints separately (When false, joints share same parameters)
    """
    def __init__(self, num_joints, embed_dim, harmonics=3,
                 per_joint=False, dropout=0.0):
        super().__init__()
        self.J = num_joints
        self.C = embed_dim
        self.H = harmonics
        self.per_joint = per_joint

        in_dim = 2*self.H + 1  # sin/cos(θ) + raw θ/π

        if per_joint:
            self.proj = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(in_dim, embed_dim),
                    nn.GELU(),
                    nn.LayerNorm(embed_dim),
                    nn.Dropout(dropout),
                )
                for _ in range(num_joints)
            ])
        else:
            self.proj_shared = nn.Sequential(
                nn.Linear(in_dim, embed_dim),
                nn.GELU(),
                nn.LayerNorm(embed_dim),
                nn.Dropout(dropout),
            )

    @staticmethod
    def _safe_wrap(x):
        # modulo wrappint to prevent NaN
        x = torch.remainder(x, 2*math.pi)
        return wrap_angle(x)

    def forward(self, actions_joint_TJ):
        """
        actions_joint_TJ: [B, T, J] radian
        returns: [B, T, J, C]
        """
        assert actions_joint_TJ.dim() == 3, "expected [B, T, J]"
        B, T, J = actions_joint_TJ.shape
        assert J == self.J, f"num_joints mismatch: got {J}, expected {self.J}"

        theta = self._safe_wrap(actions_joint_TJ)                   # [B,T,J]
        base_feats = []
        
        # vertorizing features
        # raw θ/π added to apply linear range
        # After these two lines below, base_feats = [[B T J 1], [B T J 2H]]
        base_feats.append((theta / math.pi).unsqueeze(-1))          # [B,T,J,1]
        base_feats.append(fourier_features(theta, self.H))          # [B,T,J,2H]

        # Concatenation of elements in the list along dim=-1
        feats = torch.cat(base_feats, dim=-1)                        # [B,T,J,1+2H]

        if self.per_joint:
            # Projection applied joint-wise
            out_list = []
            for j in range(J):
                xj = feats[:, :, j, :]                              # [B,T,in_dim]
                out_j = self.proj[j](xj)                            # [B,T,C]
                out_list.append(out_j.unsqueeze(2))                 # [B,T,1,C]
            out = torch.cat(out_list, dim=2)                        # [B,T,J,C]
        else:
            # Sharing parameters
            out = self.proj_shared(feats)                           # [B,T,J,C]

        return out  # actions_joint_TJC


class GripperEmbedding(nn.Module):
    """
    Input : [B, T, J] floats (0.0 or 1.0)
    Output: [B, T, J, C] embeddings
    """
    def __init__(self, embed_dim, dropout=0.0):
        super().__init__()
        self.embedding = nn.Embedding(2, embed_dim)  # 2 states: open/closed
        self.norm = nn.LayerNorm(embed_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, grippers_BTJ):
        # round to {0,1} in case of tiny float noise
        idx = grippers_BTJ.round().long()     # [B, T, J]
        out = self.embedding(idx)             # [B, T, J, C]
        out = self.norm(out)
        return self.drop(out)


# ====================================== < Velocity encoder > BEGIN ======================================

def wrap_pi(x):
    return (x + math.pi) % (2*math.pi) - math.pi

class VelocityEmbedding(nn.Module):
    """
    Input : [B, T, J] velocities (float)
    Output: [B, T, J, C]

    Args:
      embed_dim: output C
      angular: True if values are angular velocities (Δθ); uses wrap + Fourier.
      wrap_input: if angular=True and your inputs are NOT guaranteed wrapped to [-π,π), set True.
      harmonics: number of Fourier harmonics when angular=True
      vmax: expected |v|max for linear velocities; used to normalize to [-1,1]. If None, uses tanh scaling.
      use_rbf: add RBF features (linear case only) for finer resolution
      num_rbf: number of RBF centers in [-1,1]
      per_joint: use separate projector per joint (False = shared)
    """
    def __init__(self,
                 num_joints: int,
                 embed_dim: int,
                 angular: bool = False,
                 wrap_input: bool = False,
                 harmonics: int = 3,
                 vmax: float | None = None,
                 use_rbf: bool = False,
                 num_rbf: int = 8,
                 per_joint: bool = False,
                 dropout: float = 0.0):
        super().__init__()
        self.J = num_joints
        self.C = embed_dim
        self.angular = angular
        self.wrap_input = wrap_input
        self.H = harmonics
        self.vmax = vmax
        self.use_rbf = use_rbf
        self.num_rbf = num_rbf
        self.per_joint = per_joint

        if angular:
            # features: [v/π] + sin/cos(k v) -> 1 + 2H
            in_dim = 1 + 2*self.H
        else:
            # linear features: [v_norm, |v_norm|, v_norm^2, sign] (+ RBFs optional)
            # <CR MIN> RBF: Radial Basis Function -> expands a scalar value into a higher-dimensional, smooth feature vector
            in_dim = 4 + (self.num_rbf if self.use_rbf else 0)

        def make_proj():
            return nn.Sequential(
                nn.Linear(in_dim, embed_dim),
                nn.GELU(),
                nn.LayerNorm(embed_dim),
                nn.Dropout(dropout),
            )

        if per_joint:
            self.proj = nn.ModuleList([make_proj() for _ in range(num_joints)])
        else:
            self.proj_shared = make_proj()

        if not angular and use_rbf:
            # fixed RBF centers in [-1, 1]
            centers = torch.linspace(-1.0, 1.0, steps=num_rbf)
            self.register_buffer("rbf_mu", centers)
            self.rbf_sigma = 0.25  # you can tweak

    def _norm_linear_v(self, v):
        if self.vmax is not None and self.vmax > 0:
            v_norm = torch.clamp(v / self.vmax, -1.5, 1.5)
        else:
            # scale-free: squashes large values, keeps sign
            v_norm = torch.tanh(v / 5.0)
        return v_norm

    def _rbf(self, v_norm):
        # v_norm: [...], returns [..., num_rbf]
        diff = v_norm.unsqueeze(-1) - self.rbf_mu  # [..., K]
        return torch.exp(-0.5 * (diff / self.rbf_sigma) ** 2)

    def forward(self, actions_velocity_TJ: torch.Tensor):
        """
        actions_velocity_TJ: [B, T, J]
        returns: [B, T, J, C]
        """
        assert actions_velocity_TJ.dim() == 3, "expected [B, T, J]"
        B, T, J = actions_velocity_TJ.shape
        assert J == self.J, f"num_joints mismatch: got {J}, expected {self.J}"

        v = actions_velocity_TJ

        if self.angular:
            # ensure shortest-arc representation if requested
            if self.wrap_input:
                v = wrap_pi(v)
            feats = torch.cat([
                (v / math.pi).unsqueeze(-1),    # [-1,1] roughly for |v|<=π
                fourier_features(v, self.H)
            ], dim=-1)                           # [B,T,J, 1+2H]
        else:
            v_norm = self._norm_linear_v(v)      # ~[-1,1]
            pieces = [
                v_norm.unsqueeze(-1),
                v_norm.abs().unsqueeze(-1),
                (v_norm ** 2).unsqueeze(-1),
                torch.sign(v_norm).unsqueeze(-1),
            ]
            if self.use_rbf:
                pieces.append(self._rbf(v_norm)) # [B,T,J,K]
            feats = torch.cat(pieces, dim=-1)    # [B,T,J, in_dim]

        if self.per_joint:
            outs = []
            for j in range(J):
                out_j = self.proj[j](feats[:, :, j, :])   # [B,T,C]
                outs.append(out_j.unsqueeze(2))           # [B,T,1,C]
            out = torch.cat(outs, dim=2)                  # [B,T,J,C]
        else:
            out = self.proj_shared(feats)                 # [B,T,J,C]
        return out