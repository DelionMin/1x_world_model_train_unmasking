import torch
import torch.nn as nn
import torch.nn.functional as F

class WindowMLPCompressor(nn.Module):
    def __init__(self, d_model: int, num_windows: int = 3, hidden_mult: float = 2.0,
                 flatten_time: bool = True, dropout: float = 0.0,
                 window_sizes=(5, 6), device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")):
        super().__init__()
        self.d_model = d_model
        self.num_windows = num_windows
        self.hidden_mult = hidden_mult
        self.flatten_time = flatten_time
        self.dropout = nn.Dropout(dropout)

        self.mlps = nn.ModuleDict()
        for w in sorted(set(window_sizes)):
            in_dim = (w * d_model) if flatten_time else d_model
            hid = int(hidden_mult * d_model)
            mlp = nn.Sequential(
                nn.Linear(in_dim, hid),
                nn.GELU(),
                self.dropout,
                nn.Linear(hid, d_model),
            ).to(device)
            self.mlps[f"win_{w}"] = mlp

    def _get_mlp(self, win_size: int):
        return self.mlps[f"win_{win_size}"]


    def forward(self, x):  # x: [B, T, J, C]
        device = x.device
        B, T, J, C = x.shape
        assert C == self.d_model, "d_model mismatch"

        sizes = [6, 5, 6, 6, 5, 6]
        assert sum(sizes) == T, f"sum(sizes)={sum(sizes)} vs T={T}"

        t0 = 0
        latents = []

        for w in sizes:
            t1 = t0 + w
            chunk = x[:, t0:t1, :, :]
            t0 = t1

            if self.flatten_time:
                chunk_ = chunk.permute(0, 2, 1, 3).contiguous()
                chunk_ = chunk_.reshape(B, J, w * C)
            else:
                chunk_ = chunk.mean(dim=1)

            mlp = self._get_mlp(w)
            BJ, in_dim = chunk_.shape[0] * chunk_.shape[1], chunk_.shape[2]

            out = mlp(chunk_.reshape(BJ, in_dim)).reshape(B, J, C)
            latents.append(out.unsqueeze(1))

        y = torch.cat(latents, dim=1).to(device)
        return y
