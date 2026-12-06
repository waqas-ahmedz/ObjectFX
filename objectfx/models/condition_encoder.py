from typing import Any, Tuple

import torch
from torch import Tensor


def _get_vae_dtype(pipe: Any) -> torch.dtype:
    vae_parameter = next(pipe.vae.parameters())
    return vae_parameter.dtype


def _prepare_image(
    image: Tensor,
    device: torch.device | str,
    dtype: torch.dtype,
) -> Tensor:
    prepared_image = image.to(
        device=device,
        dtype=dtype,
    )
    return prepared_image


def _sample_vae_latent(
    pipe: Any,
    image: Tensor,
) -> Tensor:
    encoded_image = pipe.vae.encode(image)
    latent_distribution = encoded_image.latent_dist
    latent = latent_distribution.sample()

    return latent


def _normalize_vae_latent(
    pipe: Any,
    latent: Tensor,
) -> Tensor:
    shift_factor = pipe.vae.config.shift_factor
    scaling_factor = pipe.vae.config.scaling_factor

    shifted_latent = latent - shift_factor
    normalized_latent = shifted_latent * scaling_factor

    return normalized_latent


def _encode_image_latent(
    pipe: Any,
    image: Tensor,
) -> Tensor:
    with torch.no_grad():
        latent = _sample_vae_latent(
            pipe=pipe,
            image=image,
        )

        latent = _normalize_vae_latent(
            pipe=pipe,
            latent=latent,
        )

    return latent


def _unpack_latent_shape(
    latent: Tensor,
) -> Tuple[int, int, int, int]:
    batch_size, channels, height, width = latent.shape

    return (
        batch_size,
        channels,
        height,
        width,
    )


def _pack_latent_tokens(
    pipe: Any,
    latent: Tensor,
    batch_size: int,
    channels: int,
    height: int,
    width: int,
) -> Tensor:
    packed_tokens = pipe._pack_latents(
        latent,
        batch_size,
        channels,
        height,
        width,
    )

    return packed_tokens


def _project_latent_tokens(
    pipe: Any,
    packed_tokens: Tensor,
) -> Tensor:
    with torch.no_grad():
        projected_tokens = pipe.transformer.x_embedder(
            packed_tokens
        )

    return projected_tokens


def _prepare_image_ids(
    pipe: Any,
    batch_size: int,
    latent_height: int,
    latent_width: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> Tensor:
    token_height = latent_height // 2
    token_width = latent_width // 2

    image_ids = pipe._prepare_latent_image_ids(
        batch_size,
        token_height,
        token_width,
        device,
        dtype,
    )

    return image_ids


def _remove_batch_dimension_from_ids(
    image_ids: Tensor,
) -> Tensor:
    if image_ids.dim() == 3:
        image_ids = image_ids[0]

    return image_ids


def encode_image_to_tokens(
    pipe: Any,
    image: Tensor,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[Tensor, Tensor]:
    vae_dtype = _get_vae_dtype(pipe)

    prepared_image = _prepare_image(
        image=image,
        device=device,
        dtype=vae_dtype,
    )

    latent = _encode_image_latent(
        pipe=pipe,
        image=prepared_image,
    )

    batch_size, channels, height, width = _unpack_latent_shape(
        latent
    )

    packed_tokens = _pack_latent_tokens(
        pipe=pipe,
        latent=latent,
        batch_size=batch_size,
        channels=channels,
        height=height,
        width=width,
    )

    tokens = _project_latent_tokens(
        pipe=pipe,
        packed_tokens=packed_tokens,
    )

    image_ids = _prepare_image_ids(
        pipe=pipe,
        batch_size=batch_size,
        latent_height=height,
        latent_width=width,
        device=device,
        dtype=dtype,
    )

    image_ids = _remove_batch_dimension_from_ids(
        image_ids
    )

    return tokens, image_ids