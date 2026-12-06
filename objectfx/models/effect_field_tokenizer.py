import torch
import torch.nn as nn
import torch.nn.functional as F


class EffectFieldTokenizer(nn.Module):
    def __init__(
        self,
        token_dim=3072,
        n_queries=2,
        n_heads=8,
        field_grid=8,
    ):
        super().__init__()

        self.field_grid = field_grid

        self.field_proj = nn.Linear(
            3,
            token_dim,
        )

        self.queries = nn.Parameter(
            torch.randn(
                1,
                n_heads * n_queries,
                token_dim,
            )
            * 0.02
        )

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=token_dim,
            num_heads=8,
            batch_first=True,
        )

        self.norm = nn.LayerNorm(
            token_dim
        )

        nn.init.trunc_normal_(
            self.queries,
            std=0.02,
        )

        nn.init.xavier_uniform_(
            self.field_proj.weight
        )

        nn.init.zeros_(
            self.field_proj.bias
        )

    def _field_tokens(
        self,
        field,
    ):
        B = field.shape[0]
        g = self.field_grid

        fs = F.adaptive_avg_pool2d(
            field.float(),
            (g, g),
        )

        rows = torch.linspace(
            0,
            1,
            g,
            device=field.device,
            dtype=field.dtype,
        )

        cols = torch.linspace(
            0,
            1,
            g,
            device=field.device,
            dtype=field.dtype,
        )

        gr, gc = torch.meshgrid(
            rows,
            cols,
            indexing="ij",
        )

        pos = torch.stack(
            [
                gr.flatten(),
                gc.flatten(),
            ],
            dim=-1,
        ).unsqueeze(0).expand(B, -1, -1)

        fv = fs.reshape(
            B,
            1,
            g * g,
        ).transpose(1, 2).to(pos.dtype)

        return self.field_proj(
            torch.cat(
                [
                    fv,
                    pos,
                ],
                dim=-1,
            ).to(self.field_proj.weight.dtype)
        )

    def forward(
        self,
        effect_field,
        object_tokens,
    ):
        B = effect_field.shape[0]

        ftok = self._field_tokens(
            effect_field
        ).to(object_tokens.dtype)

        kv = torch.cat(
            [
                ftok,
                object_tokens,
            ],
            dim=1,
        )

        q = self.queries.expand(
            B,
            -1,
            -1,
        ).to(object_tokens.dtype)

        out, _ = self.cross_attn(
            q,
            kv,
            kv,
        )

        return self.norm(out)