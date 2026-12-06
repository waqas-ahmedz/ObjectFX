import os
import sys
import json
import tempfile

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from diffusers import FluxPipeline, FlowMatchEulerDiscreteScheduler
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file

from objectfx.models.objectfx_model import ObjectFXModel
from objectfx.models.flux_transformer import patch_flux_transformer, register_sda_processors
from objectfx.pipelines.prepare_inputs import prepare_inputs


FLUX_PATH = "models/flux1-dev"
CKPT_PATH = "checkpoints/objectfx/step_00200000"

BACKGROUND = "examples/bg.jpg"
OBJECT = "examples/obj.png"
OBJECT_MASK = "examples/mask.png"
BBOX = [120, 200, 360, 440]
OUTPUT = "results/result.png"

MANIFEST = None
OUTPUT_DIR = "results"
NAME_FILTER = ""
LIMIT = None

STEPS = 28
GUIDANCE = 3.5
SEED = 42
GPU = 0
SAVE_ORIGINAL_SIZE = False
SAVE_FIELD = "results/effect_field.png"


LORA_RANK = 16
LORA_ALPHA = 16
LORA_TARGETS = ["to_q", "to_k", "to_v", "to_out.0", "add_q_proj", "add_k_proj", "add_v_proj"]
DTYPE = torch.bfloat16


def load_module_state(ckpt_path):
    safe = os.path.join(ckpt_path, "objectfx_modules.safetensors")
    if os.path.exists(safe):
        return load_file(safe, device="cpu")
    aux = torch.load(os.path.join(ckpt_path, "aux.pt"), map_location="cpu", weights_only=True)
    return aux["model"] if "model" in aux else aux["cefr_model"]


def load_model(device):
    pipe = FluxPipeline.from_pretrained(FLUX_PATH, torch_dtype=DTYPE)
    for comp in pipe.components.values():
        if hasattr(comp, "parameters"):
            for p in comp.parameters():
                p.requires_grad_(False)

    lora_cfg = LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, target_modules=LORA_TARGETS,
                          lora_dropout=0.0, bias="none")
    pipe.transformer = get_peft_model(pipe.transformer, lora_cfg)
    lora_file = os.path.join(CKPT_PATH, "lora_weights", "adapter_model.safetensors")
    set_peft_model_state_dict(pipe.transformer, load_file(lora_file, device="cpu"))

    pipe.transformer = pipe.transformer.to(device)
    pipe.vae = pipe.vae.to(device)
    pipe.text_encoder.to("cpu")
    pipe.text_encoder_2.to("cpu")
    patch_flux_transformer(pipe.transformer)
    register_sda_processors(pipe.transformer, N_img=1024)
    pipe.transformer.eval()

    model = ObjectFXModel().to(device, DTYPE)
    model.load_state_dict(load_module_state(CKPT_PATH), strict=True)
    model.eval()
    return pipe, model


def prepare_object_files(object_path, mask_path, workdir):
    obj = Image.open(object_path)
    if mask_path:
        rgb = obj.convert("RGB")
        mask = Image.open(mask_path).convert("L")
    elif obj.mode in ("RGBA", "LA") or "transparency" in obj.info:
        rgba = obj.convert("RGBA")
        mask = rgba.getchannel("A")
        rgb = Image.new("RGB", rgba.size, (0, 0, 0))
        rgb.paste(rgba.convert("RGB"), mask=mask)
    else:
        rgb = obj.convert("RGB")
        mask = Image.fromarray(((np.array(rgb).max(axis=2) > 10) * 255).astype(np.uint8))
    rgb_path = os.path.join(workdir, "object_rgb.png")
    mask_out = os.path.join(workdir, "object_mask.png")
    rgb.save(rgb_path)
    mask.save(mask_out)
    return rgb_path, mask_out


@torch.no_grad()
def run_inference(pipe, model, background, object_rgb, object_mask, bbox, bbox_ref=512, seed=SEED, device="cuda:0"):
    dtype = DTYPE
    torch.manual_seed(seed)

    inputs = prepare_inputs(background=background, seg_object=object_rgb, object_mask=object_mask,
                            bbox=bbox, bbox_ref=bbox_ref, size=512, composite=None, effect_mask=None)

    B = 1
    bg_t = inputs["background"].unsqueeze(0).to(device, dtype)
    so_t = inputs["scene_object"].unsqueeze(0).to(device, dtype)
    oc_t = inputs["seg_object"].unsqueeze(0).to(device, dtype)
    ms_t = inputs["masked_scene"].unsqueeze(0).to(device, dtype)
    om_t = inputs["object_mask"].unsqueeze(0).to(device, dtype)
    bbox_n = inputs["bbox_norm"].unsqueeze(0).to(device, dtype)

    def encode(img):
        vae_dtype = next(pipe.vae.parameters()).dtype
        lat = pipe.vae.encode(img.to(vae_dtype)).latent_dist.sample()
        return ((lat - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor).to(dtype)

    bg_lat = encode(bg_t)
    so_lat = encode(so_t)
    H_lat, W_lat = bg_lat.shape[2], bg_lat.shape[3]
    vae_ch = pipe.vae.config.latent_channels

    out = model(pipe=pipe, bg_latent=bg_lat, scene_obj_lat=so_lat, masked_scene=ms_t,
                scene_object=so_t, seg_object=oc_t, object_mask=om_t, bbox_norm=bbox_n,
                device=device, dtype=dtype)

    scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000)
    scheduler.set_timesteps(STEPS)
    sigmas = scheduler.sigmas.to(device, dtype)
    timesteps = scheduler.timesteps.to(device)

    latent = torch.randn(B, vae_ch, H_lat, W_lat, device=device, dtype=dtype,
                         generator=torch.Generator(device).manual_seed(seed))
    try:
        text_dim = pipe.text_encoder_2.config.d_model
    except Exception:
        text_dim = 4096
    txt_emb = torch.zeros(B, 512, text_dim, device=device, dtype=dtype)
    txt_ids = torch.zeros(512, 3, device=device, dtype=dtype)
    pooled = torch.zeros(B, 768, device=device, dtype=dtype)

    img_ids = pipe._prepare_latent_image_ids(B, H_lat // 2, W_lat // 2, device, dtype)
    if img_ids.dim() == 3:
        img_ids = img_ids[0]
    ge = getattr(pipe.transformer.config, "guidance_embeds", False)

    for i, t in enumerate(timesteps):
        packed = pipe._pack_latents(latent, B, vae_ch, H_lat, W_lat)
        kw = dict(hidden_states=packed, encoder_hidden_states=txt_emb, pooled_projections=pooled,
                  timestep=t.unsqueeze(0).to(dtype) / 1000.0, img_ids=img_ids, txt_ids=txt_ids,
                  condition_latents=out["condition_latents"], condition_ids=out["condition_ids"],
                  sda_bias=out["sda_bias"], return_dict=False)
        if ge:
            kw["guidance"] = torch.full((B,), GUIDANCE, device=device, dtype=dtype)
        pred = pipe.transformer(**kw)[0]
        pred = pipe._unpack_latents(pred, H_lat * 8, W_lat * 8, pipe.vae_scale_factor)
        if pred.shape[1] != vae_ch:
            pred = pred[:, :vae_ch]
        sigma = sigmas[i]
        sigma_next = sigmas[i + 1] if i + 1 < len(sigmas) else torch.zeros(1, device=device)
        latent = latent + (sigma_next - sigma) * pred

    vae_dtype = next(pipe.vae.parameters()).dtype
    x = latent.to(vae_dtype) / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
    gen = pipe.vae.decode(x).sample.clamp(-1, 1)
    arr = gen[0].float().cpu().permute(1, 2, 0).numpy()
    image = Image.fromarray(((arr + 1) * 127.5).clip(0, 255).astype(np.uint8))

    return {
        "generated": image,
        "effect_field": out["effect_field"].float().cpu(),
        "crop_box": inputs["crop_box_512"],
        "orig_size": inputs["orig_size"],
    }


def save_result(res, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    img = res["generated"]
    if SAVE_ORIGINAL_SIZE:
        img = img.crop(res["crop_box"]).resize(res["orig_size"], Image.LANCZOS)
    img.save(path)
    print("saved", path)


def save_field(res, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    f = res["effect_field"][0, 0].numpy()
    Image.fromarray((f * 255).clip(0, 255).astype(np.uint8)).resize((512, 512), Image.BILINEAR).save(path)
    print("saved", path)


def main():
    device = torch.device(f"cuda:{GPU}")
    pipe, model = load_model(device)

    if MANIFEST is None:
        with tempfile.TemporaryDirectory() as tmp:
            object_rgb, object_mask = prepare_object_files(OBJECT, OBJECT_MASK, tmp)
            res = run_inference(pipe, model, BACKGROUND, object_rgb, object_mask, BBOX, device=device)
        save_result(res, OUTPUT)
        if SAVE_FIELD:
            save_field(res, SAVE_FIELD)
        return

    with open(MANIFEST) as f:
        samples = json.load(f)
    if NAME_FILTER:
        samples = [s for s in samples if NAME_FILTER.lower() in s["name"].lower()]
    if LIMIT:
        samples = samples[:LIMIT]
    for i, s in enumerate(samples):
        res = run_inference(pipe, model, s["background"], s.get("seg_object") or s["object_crop"],
                            s["object_mask"], s["bbox"], bbox_ref=s.get("bbox_ref", 512),
                            seed=SEED + i, device=device)
        save_result(res, os.path.join(OUTPUT_DIR, f"{s['name']}_generated.png"))


if __name__ == "__main__":
    main()
