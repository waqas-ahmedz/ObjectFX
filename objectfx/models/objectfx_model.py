import torch
import torch.nn as nn
import torch.nn.functional as F

from .effect_field_predictor import EffectFieldPredictor
from .field_guided_modulation import FieldGuidedModulation
from .effect_field_tokenizer import EffectFieldTokenizer
from .spatially_decomposed_attention import SpatiallyDecomposedAttention
from .condition_encoder import encode_image_to_tokens


def _scale_ids(
    ids,
    cond_grid,
    main_grid=32,
):
    ids         = ids.clone()
    ids[:, 1:] *= main_grid / cond_grid
    return ids


def _routing_ids(
    n,
    device,
    dtype,
):
    g   = 8
    ids = torch.zeros(n, 3, device=device, dtype=dtype)
    pos = torch.stack(
        torch.meshgrid(
            torch.arange(g, device=device, dtype=dtype),
            torch.arange(g, device=device, dtype=dtype),
            indexing="ij",
        ), dim=-1,
    ).reshape(-1, 2)
    k           = min(n, pos.shape[0])
    ids[:k, 1]  = pos[:k, 0]
    ids[:k, 2]  = pos[:k, 1]
    return ids


class ObjectFXModel(nn.Module):
    def __init__(
        self,
        token_dim=3072,
        lat_ch=16,
        lat_size=64,
        efp_patch=4,
        efp_dim=256,
        efp_heads=8,
        efp_layers=6,
        fgm_pool=3,
        eft_queries=2,
        eft_heads=8,
        eft_grid=8,
        sda_lambda=10.0,
        n_cond_types=4,
        cond_size=256,
    ):
        super().__init__()
        self.token_dim  = token_dim
        self.lat_size   = lat_size
        self.cond_size  = cond_size
        self.efp        = EffectFieldPredictor(lat_ch=lat_ch, lat_size=lat_size, patch_size=efp_patch,
                                               d_e=efp_dim, n_heads=efp_heads, n_layers=efp_layers)
        self.fgm        = FieldGuidedModulation(token_dim=token_dim, pool_size=fgm_pool)
        self.eft        = EffectFieldTokenizer(token_dim=token_dim, n_queries=eft_queries,
                                               n_heads=eft_heads, field_grid=eft_grid)
        self.sda        = SpatiallyDecomposedAttention(init_lambda=sda_lambda)
        self.type_embed = nn.Embedding(n_cond_types, token_dim)

    def forward(
        self,
        pipe,
        bg_latent,
        scene_obj_lat,
        masked_scene,
        scene_object,
        seg_object,
        object_mask,
        bbox_norm,
        device,
        dtype=torch.bfloat16,
        N_txt=512,
    ):
        effect_field = self.efp(bg_latent.to(dtype), scene_obj_lat.to(dtype), bbox_norm.to(dtype))

        cs      = self.cond_size
        interp  = lambda t: F.interpolate(t.float(), size=(cs, cs), mode="bilinear", align_corners=False).to(dtype)
        fdev    = next(pipe.transformer.parameters()).device

        ms_tok, ms_ids = encode_image_to_tokens(pipe, interp(masked_scene).to(fdev), fdev, dtype)
        so_tok, so_ids = encode_image_to_tokens(pipe, interp(scene_object).to(fdev), fdev, dtype)
        oc_tok, oc_ids = encode_image_to_tokens(pipe, interp(seg_object).to(fdev), fdev, dtype)

        cg     = cs // 16
        ms_ids = _scale_ids(ms_ids, cg)
        so_ids = _scale_ids(so_ids, cg)
        oc_ids = _scale_ids(oc_ids, cg)

        ms_tok = ms_tok.to(device)
        so_tok = so_tok.to(device)
        oc_tok = oc_tok.to(device)

        N_img   = ms_tok.shape[1]
        grid_hw = int(N_img ** 0.5)

        def _te(
            n,
            t,
        ):
            return self.type_embed(torch.full((n,), t, device=device, dtype=torch.long)).to(dtype).contiguous()

        ms_tok  = ms_tok + _te(N_img, 0)
        so_tok  = so_tok + _te(N_img, 1)
        oc_tok  = oc_tok + _te(N_img, 2)
        so_mod  = self.fgm(so_tok, effect_field, grid_h=grid_hw, grid_w=grid_hw)
        routing = self.eft(effect_field, so_mod)
        N_rt    = routing.shape[1]
        routing = routing + _te(N_rt, 3)

        cond_latents = torch.cat([ms_tok, so_mod, oc_tok, routing], dim=1)
        cond_ids     = torch.cat([ms_ids.to(device), so_ids.to(device),
                                  oc_ids.to(device), _routing_ids(N_rt, device, dtype)], dim=0)
        N_ms         = ms_tok.shape[1]
        N_suppress   = so_mod.shape[1] + oc_tok.shape[1] + N_rt
        flux_toks    = (512 // 8 // 2) ** 2
        flux_grid    = int(flux_toks ** 0.5)

        sda_bias = self.sda(effect_field=effect_field, object_mask=object_mask,
                            grid_h=flux_grid, grid_w=flux_grid,
                            N_txt=N_txt + N_ms, N_obj=N_suppress,
                            device=device, dtype=dtype)
        return {
            "effect_field":      effect_field,
            "condition_latents": cond_latents,
            "condition_ids":     cond_ids,
            "sda_bias":          sda_bias,
            "N_img_flux":        flux_toks,
        }

    def param_count(
        self,
    ):
        total = sum(p.numel() for p in self.parameters())
        parts = {k: sum(p.numel() for p in m.parameters())
                 for k, m in [("efp", self.efp), ("fgm", self.fgm),
                               ("eft", self.eft), ("sda", self.sda),
                               ("type_embed", self.type_embed)]}
        return total, parts