import torch
import weakref
import torch.nn.functional as F
from typing import Optional, Dict, Any
from diffusers.models.transformers.transformer_flux import (
    FluxTransformer2DModel, Transformer2DModelOutput,
    USE_PEFT_BACKEND, scale_lora_layers, unscale_lora_layers,
)


class ObjectFXAttnProcessor:
    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, image_rotary_emb=None, **kwargs):
        from diffusers.models.embeddings import apply_rotary_emb

        B, _, _   = hidden_states.shape
        is_double = encoder_hidden_states is not None
        parent    = getattr(attn, "_ofx_parent_ref", lambda: None)()
        sda_bias  = getattr(parent, "_sda_bias",  None) if parent else None
        sda_N_img = getattr(parent, "_sda_N_img", None) if parent else None
        sda_N_ms  = getattr(parent, "_sda_N_ms",  256)  if parent else 256

        query = attn.to_q(hidden_states)
        key   = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)
        inner_dim = key.shape[-1]
        head_dim  = inner_dim // attn.heads
        query = query.view(B, -1, attn.heads, head_dim).transpose(1, 2)
        key   = key  .view(B, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(B, -1, attn.heads, head_dim).transpose(1, 2)

        if hasattr(attn, "norm_q") and attn.norm_q is not None:
            query = attn.norm_q(query)
        if hasattr(attn, "norm_k") and attn.norm_k is not None:
            key   = attn.norm_k(key)

        if is_double:
            eq = attn.add_q_proj(encoder_hidden_states).view(B, -1, attn.heads, head_dim).transpose(1, 2)
            ek = attn.add_k_proj(encoder_hidden_states).view(B, -1, attn.heads, head_dim).transpose(1, 2)
            ev = attn.add_v_proj(encoder_hidden_states).view(B, -1, attn.heads, head_dim).transpose(1, 2)
            if hasattr(attn, "norm_added_q") and attn.norm_added_q is not None:
                eq = attn.norm_added_q(eq)
            if hasattr(attn, "norm_added_k") and attn.norm_added_k is not None:
                ek = attn.norm_added_k(ek)
            query = torch.cat([eq, query], dim=2)
            key   = torch.cat([ek, key],   dim=2)
            value = torch.cat([ev, value],  dim=2)

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb)
            key   = apply_rotary_emb(key,   image_rotary_emb)

        sda_mask = None
        if sda_bias is not None and sda_N_img is not None and is_double:
            N_txt = encoder_hidden_states.shape[1]
            N_seq = query.shape[2]
            row_s = N_txt
            row_e = N_txt + sda_N_img
            sup_s = N_txt + sda_N_img + sda_N_ms
            if sup_s < N_seq and row_e <= N_seq:
                sda_mask = torch.zeros(B, attn.heads, N_seq, N_seq,
                                       device=hidden_states.device, dtype=hidden_states.dtype)
                col_s  = (N_txt + sda_N_ms) + sda_N_img
                bslice = sda_bias[:, :sda_N_img, col_s:]
                N_use  = min(bslice.shape[2], N_seq - sup_s)
                sda_mask[:, :, row_s:row_e, sup_s:sup_s + N_use] = (
                    bslice[:, :, :N_use].unsqueeze(1).expand(-1, attn.heads, -1, -1))

        hidden_states = F.scaled_dot_product_attention(
            query, key, value, attn_mask=sda_mask, dropout_p=0.0, is_causal=False)
        hidden_states = hidden_states.transpose(1, 2).reshape(B, -1, attn.heads * head_dim).to(query.dtype)

        if is_double:
            N_txt   = encoder_hidden_states.shape[1]
            enc_out = hidden_states[:, :N_txt]
            img_out = hidden_states[:, N_txt:]
            img_out = attn.to_out[1](attn.to_out[0](img_out))
            enc_out = attn.to_add_out(enc_out)
            return img_out, enc_out
        else:
            if attn.to_out is not None and len(attn.to_out) > 0:
                hidden_states = attn.to_out[1](attn.to_out[0](hidden_states))
            return hidden_states


def register_sda_processors(transformer: FluxTransformer2DModel, N_img: int):
    proc = ObjectFXAttnProcessor()
    tref = weakref.ref(transformer)
    for _, module in transformer.named_modules():
        if hasattr(module, "set_processor"):
            module.set_processor(proc)
            module._ofx_parent_ref = tref
    transformer._sda_N_img = N_img
    transformer._sda_N_ms  = 256
    transformer._sda_bias  = None


def objectfx_transformer_forward(self, hidden_states, encoder_hidden_states,
                                  pooled_projections, timestep, img_ids, txt_ids,
                                  condition_latents=None, condition_ids=None, sda_bias=None,
                                  guidance=None, joint_attention_kwargs=None, return_dict=True):
    if joint_attention_kwargs is not None:
        joint_attention_kwargs = joint_attention_kwargs.copy()
        lora_scale = joint_attention_kwargs.pop("scale", 1.0)
    else:
        lora_scale = 1.0

    if USE_PEFT_BACKEND:
        scale_lora_layers(self, lora_scale)

    hidden_states = self.x_embedder(hidden_states)
    timestep      = timestep.to(hidden_states.dtype) * 1000
    if guidance is not None:
        guidance = guidance.to(hidden_states.dtype) * 1000
        temb     = self.time_text_embed(timestep, guidance, pooled_projections)
    else:
        temb = self.time_text_embed(timestep, pooled_projections)

    encoder_hidden_states = self.context_embedder(encoder_hidden_states)
    if txt_ids.ndim == 3: txt_ids = txt_ids[0]
    if img_ids.ndim == 3: img_ids = img_ids[0]

    if condition_latents is not None and condition_ids is not None:
        ids = torch.cat([txt_ids, img_ids, condition_ids], dim=0)
    else:
        ids = torch.cat([txt_ids, img_ids], dim=0)

    image_rotary_emb = self.pos_embed(ids)
    N_cond           = condition_latents.shape[1] if condition_latents is not None else 0

    if condition_latents is not None:
        hidden_states = torch.cat([hidden_states, condition_latents], dim=1)

    sda_d    = sda_bias.detach() if sda_bias is not None else None
    use_ckpt = getattr(self, "use_checkpoint", True) and self.training

    def _make_double(block, transformer):
        tref = weakref.ref(transformer)
        def fn(hs, enc, tb, rot, sb):
            t = tref()
            if t is not None:
                t._sda_bias = sb
            e, h = block(hidden_states=hs, encoder_hidden_states=enc, temb=tb, image_rotary_emb=rot)
            return e, h
        return fn

    for block in self.transformer_blocks:
        dev = next(block.parameters()).device
        if use_ckpt:
            encoder_hidden_states, hidden_states = torch.utils.checkpoint.checkpoint(
                _make_double(block, self),
                hidden_states, encoder_hidden_states, temb, image_rotary_emb, sda_d,
                use_reentrant=False)
        else:
            self._sda_bias = sda_d.to(dev) if sda_d is not None else None
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states.to(dev),
                encoder_hidden_states=encoder_hidden_states.to(dev),
                temb=temb.to(dev), image_rotary_emb=image_rotary_emb)

    hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
    self._sda_bias = None

    def _make_single(block):
        def fn(hs, tb, rot):
            dev = next(block.parameters()).device
            return block(hidden_states=hs.to(dev), temb=tb.to(dev), image_rotary_emb=rot)
        return fn

    for block in self.single_transformer_blocks:
        if use_ckpt:
            hidden_states = torch.utils.checkpoint.checkpoint(
                _make_single(block), hidden_states, temb, image_rotary_emb, use_reentrant=False)
        else:
            dev = next(block.parameters()).device
            hidden_states = block(hidden_states=hidden_states.to(dev),
                                  temb=temb.to(dev), image_rotary_emb=image_rotary_emb)

    self._sda_bias = None
    dev0           = encoder_hidden_states.device
    hidden_states  = hidden_states.to(dev0)
    hidden_states  = hidden_states[:, encoder_hidden_states.shape[1]:, :]
    N_img_orig     = hidden_states.shape[1] - N_cond
    hidden_states  = hidden_states[:, :N_img_orig, :]
    hidden_states  = self.norm_out(hidden_states, temb)
    output         = self.proj_out(hidden_states)

    if USE_PEFT_BACKEND:
        unscale_lora_layers(self, lora_scale)
    if not return_dict:
        return (output,)
    return Transformer2DModelOutput(sample=output)


def patch_flux_transformer(transformer: FluxTransformer2DModel):
    import types
    transformer.forward = types.MethodType(objectfx_transformer_forward, transformer)
    return transformer
