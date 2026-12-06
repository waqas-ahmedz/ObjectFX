import torch


def _sigma(B, device, dtype, t_min=0.02, t_max=0.98):
    s = torch.rand(B, device=device, dtype=dtype)
    return (t_min + s * (t_max - t_min)).view(B, 1, 1, 1)


def _noisy(clean, sigma):
    noise  = torch.randn_like(clean)
    return (1.0 - sigma) * clean + sigma * noise, noise - clean


def _encode(vae, img):
    with torch.no_grad():
        lat = vae.encode(img.to(next(vae.parameters()).dtype)).latent_dist.sample()
        lat = (lat - vae.config.shift_factor) * vae.config.scaling_factor
    return lat


def _decode_grad(vae, lat):
    dtype = next(vae.parameters()).dtype
    x     = lat.to(dtype) / vae.config.scaling_factor + vae.config.shift_factor
    return vae.decode(x).sample.clamp(-1, 1)


def _null_text(B, seq_len, dim, device, dtype):
    return (torch.zeros(B, seq_len, dim, device=device, dtype=dtype),
            torch.zeros(seq_len, 3,       device=device, dtype=dtype),
            torch.zeros(B, 768,           device=device, dtype=dtype))


def train_step(batch, pipe, model, loss_fn, optimizer, device,
               dtype=torch.bfloat16, global_step=0, bpf_every_n=5,
               text_seq_len=512, grad_clip=1.0, accelerator=None):
    optimizer.zero_grad()

    to   = lambda k: batch[k].to(device, dtype)
    composite    = to("composite")
    background   = to("background")
    masked_scene = to("masked_scene")
    scene_object = to("scene_object")
    object_crop  = to("seg_object")
    object_mask  = to("object_mask")
    effect_mask  = to("effect_mask")
    edit_mask    = to("edit_mask")
    bbox_norm    = to("bbox_norm")
    B            = composite.shape[0]

    vae           = pipe.vae
    gt_lat        = _encode(vae, composite)
    bg_lat        = _encode(vae, background)
    so_lat        = _encode(vae, scene_object)

    out     = model(pipe=pipe, bg_latent=bg_lat, scene_obj_lat=so_lat,
                    masked_scene=masked_scene, scene_object=scene_object,
                    seg_object=object_crop,  object_mask=object_mask,
                    bbox_norm=bbox_norm, device=device, dtype=dtype, N_txt=text_seq_len)

    sigma       = _sigma(B, device, dtype)
    noisy, tgt  = _noisy(gt_lat.to(dtype), sigma)
    vae_ch      = vae.config.latent_channels
    H_lat, W_lat = gt_lat.shape[-2], gt_lat.shape[-1]
    packed      = pipe._pack_latents(noisy, B, vae_ch, H_lat, W_lat)
    img_ids     = pipe._prepare_latent_image_ids(B, H_lat // 2, W_lat // 2, device, dtype)
    if img_ids.dim() == 3:
        img_ids = img_ids[0]

    try:    text_dim = pipe.text_encoder_2.config.d_model
    except: text_dim = 4096

    txt_emb, txt_ids, pooled = _null_text(B, text_seq_len, text_dim, device, dtype)
    t_flux = sigma.squeeze().to(dtype)
    if t_flux.dim() == 0:
        t_flux = t_flux.unsqueeze(0)

    ge = getattr(pipe.transformer.config, "guidance_embeds", False)
    kw = dict(hidden_states=packed, encoder_hidden_states=txt_emb,
              pooled_projections=pooled, timestep=t_flux,
              img_ids=img_ids, txt_ids=txt_ids,
              condition_latents=out["condition_latents"],
              condition_ids=out["condition_ids"],
              sda_bias=out["sda_bias"], return_dict=False)
    if ge:
        kw["guidance"] = torch.full((B,), 3.5, device=device, dtype=dtype)

    pred_packed = pipe.transformer(**kw)[0]
    pred_lat    = pipe._unpack_latents(pred_packed, H_lat * 8, W_lat * 8, pipe.vae_scale_factor)
    if pred_lat.shape[1] != vae_ch:
        pred_lat = pred_lat[:, :vae_ch]

    generated = None
    if (global_step + 1) % bpf_every_n == 0:
        pred_clean = noisy.detach() - sigma.detach() * pred_lat
        generated  = _decode_grad(vae, pred_clean.to(dtype))

    losses = loss_fn(
        pred=pred_lat, target=tgt, predicted_field=out["effect_field"],
        batch={"object_mask": object_mask, "effect_mask": effect_mask,
               "edit_mask": edit_mask, "background": background, "composite": composite},
        generated=generated,
    )

    if accelerator is not None:
        accelerator.backward(losses["total"])
    else:
        losses["total"].backward()

    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        ws = dist.get_world_size()
        for p in pipe.transformer.parameters():
            if p.requires_grad and p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad.div_(ws)

    lp = [p for p in pipe.transformer.parameters() if p.requires_grad]
    cp = list(accelerator.unwrap_model(model).parameters() if accelerator else model.parameters())
    if grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(lp + cp, grad_clip)
    optimizer.step()
    return {k: v.item() for k, v in losses.items()}
