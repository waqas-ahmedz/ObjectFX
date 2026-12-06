import numpy as np
import torch
import cv2
from PIL import Image
from scipy.ndimage import gaussian_filter


def load_image(x, mode="RGB"):
    if isinstance(x, str):
        return Image.open(x).convert(mode)
    return x.convert(mode)


def to_tensor(img_np):
    t = torch.from_numpy(img_np.astype(np.float32) / 127.5 - 1.0)
    return t.unsqueeze(0) if t.ndim == 2 else t.permute(2, 0, 1)


def mask_to_tensor(mask_np):
    return torch.from_numpy((mask_np > 127).astype(np.float32)).unsqueeze(0)


def pad_to_square(img, fill=(0, 0, 0)):
    w, h        = img.size
    canvas_size = max(w, h)
    new_img     = Image.new("RGB", (canvas_size, canvas_size), fill)
    offset_x    = (canvas_size - w) // 2
    offset_y    = (canvas_size - h) // 2
    new_img.paste(img, (offset_x, offset_y))
    return new_img, offset_x, offset_y, canvas_size


def _paste_and_build_masks(bg_np, obj_crop_np, bbox_px, size, sam_mask_np=None):
    x1, y1, x2, y2 = bbox_px
    bh, bw          = y2 - y1, x2 - x1
    if sam_mask_np is not None:
        crop_mask = (sam_mask_np > 127).astype(np.float32)
    else:
        crop_mask = (obj_crop_np.max(axis=2) > 10).astype(np.float32)
    crop_r  = cv2.resize(obj_crop_np, (bw, bh), interpolation=cv2.INTER_LANCZOS4)
    mask_r  = cv2.resize((crop_mask * 255).astype(np.uint8), (bw, bh),
                         interpolation=cv2.INTER_NEAREST).astype(np.float32) / 255.0
    mask_r  = gaussian_filter(mask_r, sigma=1.0).clip(0, 1)
    full_mask = np.zeros((size, size), dtype=np.float32)
    full_mask[y1:y2, x1:x2] = mask_r
    comp    = bg_np.copy().astype(np.float32)
    comp[y1:y2, x1:x2] = (bg_np[y1:y2, x1:x2].astype(np.float32) * (1 - mask_r[:, :, None])
                           + crop_r.astype(np.float32) * mask_r[:, :, None])
    scene_obj = np.zeros((size, size, 3), dtype=np.float32)
    scene_obj[y1:y2, x1:x2] = crop_r.astype(np.float32) * mask_r[:, :, None]
    return (comp.clip(0, 255).astype(np.uint8),
            scene_obj.clip(0, 255).astype(np.uint8),
            (full_mask * 255).astype(np.uint8))


def _build_edit_mask(obj_mask_np, effect_mask_np=None, dilation_px=20):
    obj      = (obj_mask_np > 127).astype(np.uint8)
    combined = obj
    if effect_mask_np is not None and effect_mask_np.max() > 0:
        combined = np.clip(obj + (effect_mask_np > 127).astype(np.uint8), 0, 1).astype(np.uint8)
    kernel = np.ones((dilation_px, dilation_px), np.uint8)
    return (cv2.dilate(combined, kernel, iterations=1) * 255).astype(np.uint8)


def _masked_scene(bg_np, edit_mask_np):
    m = (edit_mask_np > 127).astype(np.float32)[:, :, None]
    return (bg_np.astype(np.float32) * (1.0 - m)).clip(0, 255).astype(np.uint8)


def prepare_inputs(background, seg_object, object_mask, bbox, bbox_ref,
                   size=512, composite=None, effect_mask=None, dilation_px=20):
    bg_orig                          = load_image(background, "RGB")
    orig_w, orig_h                   = bg_orig.size
    bg_padded, pad_x, pad_y, canvas  = pad_to_square(bg_orig)
    bg_pil                           = bg_padded.resize((size, size), Image.LANCZOS)
    crop_pil                         = load_image(seg_object, "RGB").resize((size, size), Image.LANCZOS)
    bg_np                            = np.array(bg_pil)
    crop_np                          = np.array(crop_pil)

    scale = size / canvas
    x1    = max(0,    int((bbox[0] + pad_x) * scale))
    y1    = max(0,    int((bbox[1] + pad_y) * scale))
    x2    = min(size, int((bbox[2] + pad_x) * scale))
    y2    = min(size, int((bbox[3] + pad_y) * scale))
    x2, y2   = max(x1 + 1, x2), max(y1 + 1, y2)
    bbox_px  = (x1, y1, x2, y2)
    bbox_norm = torch.tensor([x1 / size, y1 / size, x2 / size, y2 / size], dtype=torch.float32)

    crop_off_x   = int(pad_x * scale)
    crop_off_y   = int(pad_y * scale)
    crop_box_512 = (crop_off_x, crop_off_y,
                    crop_off_x + int(orig_w * scale), crop_off_y + int(orig_h * scale))

    eff_np = (np.array(load_image(effect_mask, "L").resize((size, size), Image.NEAREST))
              if effect_mask is not None else np.zeros((size, size), dtype=np.uint8))

    obj_mask_pil = load_image(object_mask, "L").resize((size, size), Image.NEAREST) if object_mask else None
    obj_mask_sam = np.array(obj_mask_pil) if obj_mask_pil is not None else np.zeros((size, size), dtype=np.uint8)
    naive_np, scene_obj_np, obj_mask_scene = _paste_and_build_masks(bg_np, crop_np, bbox_px, size, sam_mask_np=obj_mask_sam)
    cond_edit_np = _build_edit_mask(obj_mask_scene, None, dilation_px)
    masked_np    = _masked_scene(bg_np, cond_edit_np)
    edit_np      = _build_edit_mask(obj_mask_scene, eff_np, dilation_px)

    comp_pil = comp_t = None
    if composite is not None:
        comp_pil = load_image(composite, "RGB").resize((size, size), Image.LANCZOS)
        comp_t   = to_tensor(np.array(comp_pil))

    return {
        "background":      to_tensor(bg_np),
        "composite":       comp_t,
        "naive_composite": to_tensor(naive_np),
        "masked_scene":    to_tensor(masked_np),
        "scene_object":    to_tensor(scene_obj_np),
        "seg_object":      to_tensor(crop_np),
        "object_mask":     mask_to_tensor(obj_mask_scene),
        "effect_mask":     mask_to_tensor(eff_np),
        "edit_mask":       mask_to_tensor(edit_np),
        "bbox_norm":       bbox_norm,
        "bbox_px":         bbox_px,
        "bg_pil":          bg_pil,
        "naive_pil":       Image.fromarray(naive_np),
        "composite_pil":   comp_pil,
        "masked_pil":      Image.fromarray(masked_np),
        "scene_obj_pil":   Image.fromarray(scene_obj_np),
        "crop_box_512":    crop_box_512,
        "orig_size":       (orig_w, orig_h),
    }
