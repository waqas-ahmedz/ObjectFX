import os
import json
import random
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from diffusers import FlowMatchEulerDiscreteScheduler

from objectfx.pipelines.prepare_inputs import prepare_inputs


def _to_pil(t):
    arr = t[0].float().cpu().permute(1, 2, 0).numpy()
    return Image.fromarray(((arr + 1) * 127.5).clip(0, 255).astype(np.uint8))


def _enc(pipe, img, dtype):
    vdt = next(pipe.vae.parameters()).dtype
    lat = pipe.vae.encode(img.to(vdt)).latent_dist.sample()
    return ((lat - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor).to(dtype)


def _dec(pipe, lat):
    vdt = next(pipe.vae.parameters()).dtype
    with torch.no_grad():
        x = lat.to(vdt) / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
        return pipe.vae.decode(x).sample.clamp(-1, 1)


@torch.no_grad()
def _sample(pipe, model, batch, device, dtype, n_steps=10, seed=42):
    B       = 1
    bg_lat  = _enc(pipe, batch["background"].to(device), dtype)
    so_lat  = _enc(pipe, batch["scene_object"].to(device), dtype)
    out     = model(pipe=pipe, bg_latent=bg_lat, scene_obj_lat=so_lat,
                    masked_scene=batch["masked_scene"].to(device, dtype),
                    scene_object=batch["scene_object"].to(device, dtype),
                    seg_object  =batch["seg_object"]  .to(device, dtype),
                    object_mask =batch["object_mask"] .to(device, dtype),
                    bbox_norm   =batch["bbox_norm"]   .to(device, dtype),
                    device=device, dtype=dtype)
    H_lat, W_lat = bg_lat.shape[2], bg_lat.shape[3]
    vae_ch       = pipe.vae.config.latent_channels
    sched        = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000)
    sched.set_timesteps(n_steps)
    sigmas       = sched.sigmas.to(device, dtype)
    timesteps    = sched.timesteps.to(device)
    latent       = torch.randn(B, vae_ch, H_lat, W_lat, device=device, dtype=dtype,
                               generator=torch.Generator(device).manual_seed(seed))
    try:    text_dim = pipe.text_encoder_2.config.d_model
    except: text_dim = 4096
    txt_emb = torch.zeros(B, 512, text_dim, device=device, dtype=dtype)
    txt_ids = torch.zeros(512, 3, device=device, dtype=dtype)
    pooled  = torch.zeros(B, 768, device=device, dtype=dtype)
    img_ids = pipe._prepare_latent_image_ids(B, H_lat // 2, W_lat // 2, device, dtype)
    if img_ids.dim() == 3:
        img_ids = img_ids[0]
    ge = getattr(pipe.transformer.config, "guidance_embeds", False)
    for i, t in enumerate(timesteps):
        packed = pipe._pack_latents(latent, B, vae_ch, H_lat, W_lat)
        kw = dict(hidden_states=packed, encoder_hidden_states=txt_emb,
                  pooled_projections=pooled, timestep=t.unsqueeze(0).to(dtype) / 1000.0,
                  img_ids=img_ids, txt_ids=txt_ids,
                  condition_latents=out["condition_latents"], condition_ids=out["condition_ids"],
                  sda_bias=out["sda_bias"], return_dict=False)
        if ge:
            kw["guidance"] = torch.full((B,), 3.5, device=device, dtype=dtype)
        pred_p = pipe.transformer(**kw)[0]
        pred_l = pipe._unpack_latents(pred_p, H_lat * 8, W_lat * 8, pipe.vae_scale_factor)
        if pred_l.shape[1] != vae_ch:
            pred_l = pred_l[:, :vae_ch]
        sn     = sigmas[i + 1] if i + 1 < len(sigmas) else torch.zeros(1, device=device)
        latent = latent + (sn - sigmas[i]) * pred_l
    return _dec(pipe, latent), out["effect_field"]


def save_visual_log(step, pipe, cefr_model, manifests, save_dir, device, dtype, n_steps=10):
    log_dir = os.path.join(save_dir, "image_logs")
    os.makedirs(log_dir, exist_ok=True)
    cefr_model.eval()
    pipe.transformer.eval()
    try:
        samples = []
        for ds_name, manifest_path in manifests.items():
            if not manifest_path or not os.path.exists(manifest_path):
                continue
            with open(manifest_path) as f:
                data = json.load(f)
            s = random.Random(42).choice(data)
            try:
                inp = prepare_inputs(background=s["background"], object_crop=s["object_crop"],
                                     object_mask=s["object_mask"], bbox=s["bbox"],
                                     bbox_ref=s["bbox_ref"], composite=s["composite"],
                                     effect_mask=None, size=512)
            except Exception:
                continue
            batch = {k: v.unsqueeze(0) for k, v in inp.items() if isinstance(v, torch.Tensor)}
            try:
                gen_t, field = _sample(pipe, cefr_model, batch, device, dtype, n_steps)
            except Exception:
                continue
            gen_pil   = _to_pil(gen_t)
            gt_pil    = inp["composite_pil"] or Image.new("RGB", (512, 512), (80, 80, 80))
            fu        = F.interpolate(field.float().cpu(), size=(512, 512), mode="bilinear")[0, 0].numpy()
            fu        = (fu - fu.min()) / (fu.max() - fu.min() + 1e-8)
            bg_arr    = np.array(inp["bg_pil"])
            heat      = np.zeros_like(bg_arr)
            heat[:, :, 0] = (fu * 255).astype(np.uint8)
            field_pil = Image.fromarray((bg_arr * 0.45 + heat * 0.55).astype(np.uint8))
            bn        = inp["bbox_norm"].tolist()
            bg_box    = inp["bg_pil"].copy()
            d         = ImageDraw.Draw(bg_box)
            W_, H_    = bg_box.size
            d.rectangle([bn[0]*W_, bn[1]*H_, bn[2]*W_, bn[3]*H_], outline=(255, 0, 0), width=3)
            samples.append({"label": f"[{ds_name}] {s['name'][:40]}",
                            "bg": bg_box, "gen": gen_pil, "gt": gt_pil, "field": field_pil})
        if not samples:
            return
        W, H   = 220, 220
        pad, lh = 5, 22
        cols   = ["Background", "Generated", "Ground Truth", "Effect Field"]
        cw     = len(cols) * (W + pad) + pad
        ch     = len(samples) * (H + lh + pad) + pad + 45
        canvas = Image.new("RGB", (cw, ch), (255, 255, 255))
        draw   = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, cw, 40], fill=(30, 30, 30))
        draw.text((8, 10), f"ObjectFX  step {step:,}", fill=(220, 220, 220))
        for ci, col in enumerate(cols):
            x = pad + ci * (W + pad)
            draw.rectangle([x, 41, x + W, 41 + lh - 2], fill=(50, 50, 50))
            draw.text((x + 4, 44), col, fill=(200, 200, 200))
        for ri, item in enumerate(samples):
            y    = 45 + pad + ri * (H + lh + pad)
            imgs = [item["bg"], item["gen"], item["gt"], item["field"]]
            for ci, img in enumerate(imgs):
                x = pad + ci * (W + pad)
                canvas.paste(img.resize((W, H), Image.LANCZOS), (x, y + lh))
            draw.text((pad + 3, y + H + lh + 2), item["label"], fill=(100, 100, 100))
        canvas.save(os.path.join(log_dir, f"step_{step:08d}.png"))
    finally:
        cefr_model.train()
        pipe.transformer.train()
