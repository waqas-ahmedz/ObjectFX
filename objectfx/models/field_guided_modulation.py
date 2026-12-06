import torch
import torch.nn as nn
import torch.nn.functional as F


class FieldGuidedModulation(nn.Module):
    def __init__(
        self,
        token_dim=3072,
        pool_size=3,
    ):
        super().__init__()
        self.pool_size = pool_size
        self.gate_mlp  = nn.Sequential(
            nn.Linear(token_dim + 3, token_dim // 4), nn.SiLU(),
            nn.Linear(token_dim // 4, 1),
        )
        self.xi = nn.Parameter(torch.tensor(-10.0))
        for m in self.gate_mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def _pool_field(
        self,
        field,
        grid_h,
        grid_w,
    ):
        fg = F.interpolate(field.float(), size=(grid_h, grid_w), mode="bilinear", align_corners=False)
        if self.pool_size > 1:
            pad = self.pool_size // 2
            fg  = F.avg_pool2d(fg, kernel_size=self.pool_size, stride=1, padding=pad)
        return fg.reshape(field.shape[0], grid_h * grid_w, 1)

    def _pos_grid(
        self,
        grid_h,
        grid_w,
        device,
        dtype,
    ):
        rows = torch.linspace(0, 1, grid_h, device=device, dtype=dtype)
        cols = torch.linspace(0, 1, grid_w, device=device, dtype=dtype)
        gr, gc = torch.meshgrid(rows, cols, indexing="ij")
        return torch.stack([gr.flatten(), gc.flatten()], dim=-1)

    def forward(
        self,
        object_tokens,
        effect_field,
        grid_h,
        grid_w,
    ):
        B   = object_tokens.shape[0]
        r   = self._pool_field(effect_field, grid_h, grid_w).to(
                  dtype=object_tokens.dtype, device=object_tokens.device)
        pos = self._pos_grid(grid_h, grid_w, object_tokens.device, object_tokens.dtype)
        pos = pos.unsqueeze(0).expand(B, -1, -1)
        gate  = 2.0 * torch.sigmoid(self.gate_mlp(torch.cat([object_tokens, r, pos], dim=-1))) - 1.0
        alpha = torch.sigmoid(self.xi)
        return object_tokens * (1.0 + alpha * gate)