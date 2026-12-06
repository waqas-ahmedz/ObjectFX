import torch
import torch.nn as nn
import torch.nn.functional as F


class EFPTransformerBlock(nn.Module):
    def __init__(
        self,
        d_e,
        n_heads,
        mlp_ratio=4.0,
        dropout=0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_e)
        self.attn = nn.MultiheadAttention(
            d_e,
            n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(d_e)
        self.ffn = nn.Sequential(
            nn.Linear(d_e, int(d_e * mlp_ratio)), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(int(d_e * mlp_ratio), d_e), nn.Dropout(dropout),
        )

    def forward(
        self,
        x,
    ):
        a, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + a
        x = x + self.ffn(self.norm2(x))
        return x


class EffectFieldPredictor(nn.Module):
    def __init__(
        self,
        lat_ch=16,
        lat_size=64,
        patch_size=4,
        d_e=256,
        n_heads=8,
        n_layers=6,
        mlp_ratio=4.0,
        dropout=0.0,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.lat_size = lat_size
        self.grid_size = lat_size // patch_size
        self.N_p = self.grid_size ** 2

        patch_in = 2 * lat_ch * patch_size * patch_size
        self.patch_embed = nn.Linear(patch_in, d_e)
        self.bbox_embed = nn.Sequential(
            nn.Linear(4, d_e),
            nn.SiLU(),
            nn.Linear(d_e, d_e),
        )
        self.pos_embed = nn.Parameter(
            torch.randn(1, self.N_p + 1, d_e) * 0.02
        )
        self.blocks = nn.ModuleList([
            EFPTransformerBlock(
                d_e,
                n_heads,
                mlp_ratio,
                dropout,
            )
            for _ in range(n_layers)
        ])
        self.norm_out = nn.LayerNorm(d_e)
        self.proj_head = nn.Sequential(
            nn.Conv2d(d_e, 128, 3, padding=1), nn.SiLU(),
            nn.Conv2d(128, 64, 3, padding=1), nn.SiLU(),
            nn.Conv2d(64, 32, 3, padding=1), nn.SiLU(),
        )
        self.upsample = nn.Upsample(
            size=(lat_size, lat_size),
            mode="bilinear",
            align_corners=False,
        )
        self.out_conv = nn.Conv2d(32, 1, 1)
        self._init_weights()

    def _init_weights(
        self,
    ):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.xavier_uniform_(self.patch_embed.weight)
        nn.init.zeros_(self.patch_embed.bias)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

            elif isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        nn.init.constant_(self.out_conv.bias, -2.0)

    def _patchify(
        self,
        x,
    ):
        B, C, H, W = x.shape
        p = self.patch_size
        x = x.reshape(
            B,
            C,
            H // p,
            p,
            W // p,
            p,
        ).permute(0, 2, 4, 1, 3, 5)

        return x.reshape(B, self.N_p, C * p * p)

    def forward(
        self,
        bg_lat,
        scene_obj_lat,
        bbox_norm,
    ):
        B = bg_lat.shape[0]
        P = self.patch_embed(
            self._patchify(
                torch.cat([scene_obj_lat, bg_lat], dim=1)
            )
        )
        e_b = self.bbox_embed(
            bbox_norm.to(bg_lat.dtype)
        ).unsqueeze(1)
        X = torch.cat([P, e_b], dim=1) + self.pos_embed

        for blk in self.blocks:
            X = blk(X)

        X = self.norm_out(X)
        g = self.grid_size
        P_out = X[:, :self.N_p, :].permute(0, 2, 1).reshape(B, -1, g, g)
        feat = self.upsample(self.proj_head(P_out))

        return torch.sigmoid(self.out_conv(feat))