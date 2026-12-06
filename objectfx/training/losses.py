import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


def region_adaptive_loss(pred, target, object_mask, effect_mask, edit_mask,
                         lambda_obj=2.0, lambda_effect=1.5, lambda_bg=0.1):
    H, W = pred.shape[-2], pred.shape[-1]
    obj  = F.interpolate(object_mask.float(), (H, W), mode="nearest")
    eff  = F.interpolate(effect_mask.float(), (H, W), mode="nearest")
    bg   = 1.0 - F.interpolate(edit_mask.float(), (H, W), mode="nearest")
    err  = (pred - target) ** 2

    def _l(mask):
        return (err * mask).sum() / mask.sum().clamp(min=1e-6)

    return lambda_obj * _l(obj) + lambda_effect * _l(eff) + lambda_bg * _l(bg)


def field_prediction_loss(predicted_field, effect_mask, lambda_field=1.0):
    H_f, W_f = predicted_field.shape[-2], predicted_field.shape[-1]
    mask      = F.interpolate(effect_mask.float(), size=(H_f, W_f),
                              mode="bilinear", align_corners=False).clamp(0, 1)
    mask_soft = mask * 0.9 + 0.05
    return lambda_field * F.binary_cross_entropy(
        predicted_field.float().clamp(1e-6, 1 - 1e-6), mask_soft, reduction="mean")


class BackgroundPerceptualLoss(nn.Module):
    def __init__(self, lambda_bpf=0.2):
        super().__init__()
        self.lambda_bpf = lambda_bpf
        self._lpips     = None

    def _get_lpips(self, device):
        if self._lpips is None:
            import lpips
            self._lpips = lpips.LPIPS(net="vgg").to(device)
            for p in self._lpips.parameters():
                p.requires_grad_(False)
        return self._lpips

    def forward(self, generated, background, edit_mask):
        H, W = generated.shape[-2], generated.shape[-1]
        bg_m = 1.0 - F.interpolate(edit_mask.float(), (H, W), mode="nearest")
        fn   = self._get_lpips(generated.device)
        return self.lambda_bpf * fn(generated * bg_m, background * bg_m).mean()


class ObjectFXLoss(nn.Module):
    def __init__(self, lambda_obj=2.0, lambda_effect=1.5, lambda_bg=0.1,
                 lambda_field=1.0, lambda_bpf=0.2, use_bpf=True, bpf_every_n=5):
        super().__init__()
        self.lambda_obj    = lambda_obj
        self.lambda_effect = lambda_effect
        self.lambda_bg     = lambda_bg
        self.lambda_field  = lambda_field
        self.use_bpf       = use_bpf
        self.bpf_every_n   = bpf_every_n
        self.bpf           = BackgroundPerceptualLoss(lambda_bpf) if use_bpf else None

    def forward(self, pred, target, predicted_field, batch, generated=None):
        L_ral = region_adaptive_loss(pred, target, batch["object_mask"],
                                     batch["effect_mask"], batch["edit_mask"],
                                     self.lambda_obj, self.lambda_effect, self.lambda_bg)
        L_fpl = field_prediction_loss(predicted_field, batch["effect_mask"], self.lambda_field)
        L_bpf = torch.tensor(0.0, device=pred.device)
        if generated is not None and self.use_bpf and self.bpf is not None:
            try:
                L_bpf = self.bpf(generated, batch["background"].to(generated.device),
                                 batch["edit_mask"].to(generated.device))
            except Exception:
                pass
        total = L_ral + L_fpl + L_bpf
        return {"ral": L_ral, "fpl": L_fpl, "bpf": L_bpf, "total": total}
