import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatiallyDecomposedAttention(nn.Module):
    def __init__(
        self,
        init_lambda=10.0,
    ):
        super().__init__()

        initial_lambda = torch.tensor(
            init_lambda
        ).log()

        self.log_lambda = nn.Parameter(
            initial_lambda,
            requires_grad=True,
        )

    @property
    def suppression_strength(
        self,
    ):
        strength = self.log_lambda.exp()

        return strength

    def forward(
        self,
        effect_field,
        object_mask,
        grid_h,
        grid_w,
        N_txt,
        N_obj,
        device,
        dtype,
    ):
        batch_size = effect_field.shape[0]

        N_img = (
            grid_h
            * grid_w
        )

        resized_effect_field = F.interpolate(
            effect_field.float(),
            size=(
                grid_h,
                grid_w,
            ),
            mode="bilinear",
            align_corners=False,
        )

        resized_object_mask = F.interpolate(
            object_mask.float(),
            size=(
                grid_h,
                grid_w,
            ),
            mode="nearest",
        )

        background_confidence = (
            1.0
            - resized_effect_field
            - resized_object_mask
        )

        background_confidence = background_confidence.clamp(
            0,
            1,
        )

        background_confidence = background_confidence.reshape(
            batch_size,
            N_img,
        )

        beta = background_confidence.to(
            device=device,
            dtype=dtype,
        )

        suppression_strength = self.suppression_strength

        lam = suppression_strength.to(
            device=device,
            dtype=dtype,
        )

        total_key_tokens = (
            N_txt
            + N_img
            + N_obj
        )

        bias = torch.zeros(
            batch_size,
            N_img,
            total_key_tokens,
            device=device,
            dtype=dtype,
        )

        object_key_start = (
            N_txt
            + N_img
        )

        suppression_bias = (
            -lam
            * beta.unsqueeze(-1)
        )

        bias[
            :,
            :,
            object_key_start:
        ] = suppression_bias

        return bias