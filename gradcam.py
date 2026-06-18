"""
Grad-CAM saliency maps for CNNs and a token-space variant for ViT backbones.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter

# Full-resolution Gaussian smoothing (pixels at 224×224); higher = softer heatmaps.
_CAM_GAUSSIAN_SIGMA = 2.0


def _target_score_for_pneumonia(logits: torch.Tensor, model_name: str) -> torch.Tensor:
    """Scalar score to backprop for pneumonia-focused explanations."""
    if model_name == "efficientnet" and logits.ndim == 2 and logits.shape[1] == 1:
        return logits.squeeze()
    if logits.ndim == 2 and logits.shape[1] >= 2:
        return logits[:, 1]
    if logits.ndim == 2 and logits.shape[1] == 1:
        return logits.squeeze()
    raise ValueError(f"Unexpected logits shape {tuple(logits.shape)} for {model_name}")


def _gradcam_target_module(model: nn.Module, model_name: str) -> nn.Module:
    if model_name == "densenet":
        # Hooking the full `features` output conflicts with torchvision DenseNet's
        # `F.relu(features, inplace=True)` during backward. Use the last dense block instead.
        return model.features.denseblock4
    if model_name == "efficientnet":
        return model.features
    if model_name == "vit":
        return model.blocks[-1].norm1
    raise ValueError(f"No Grad-CAM target for model_name={model_name!r}")


def _vit_patch_grid(model: nn.Module, num_patch_tokens: int) -> tuple[int, int]:
    grid = getattr(model, "patch_embed", None)
    if grid is not None:
        gs = getattr(grid, "grid_size", None)
        if gs is not None and len(gs) == 2:
            gh, gw = int(gs[0]), int(gs[1])
            if gh * gw == num_patch_tokens:
                return gh, gw
    side = int(round(num_patch_tokens**0.5))
    if side * side == num_patch_tokens:
        return side, side
    raise ValueError(f"Cannot infer ViT patch grid for {num_patch_tokens} patch tokens")


def _tensor_to_cam(activations: torch.Tensor, gradients: torch.Tensor, model_name: str, model: nn.Module) -> torch.Tensor:
    """Return a single 2D saliency map [H, W] in float32 (first batch item)."""
    if activations.ndim == 4:
        # Standard convolutional Grad-CAM
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activations).sum(dim=1).squeeze(0)
    elif activations.ndim == 3:
        # ViT tokens: channels weighted by mean gradient per token (Grad-CAM style)
        weights = gradients.mean(dim=2, keepdim=True)
        cam_tokens = (weights * activations).sum(dim=2).squeeze(0)
        num_prefix = int(getattr(model, "num_prefix_tokens", 1))
        patch_cam = cam_tokens[num_prefix:]
        gh, gw = _vit_patch_grid(model, int(patch_cam.numel()))
        cam = patch_cam.reshape(gh, gw)
    else:
        raise ValueError(f"Unsupported activation rank {activations.ndim}")

    cam = torch.clamp(cam, min=0)
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    cam = F.interpolate(cam.unsqueeze(0).unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False)
    cam = cam.squeeze()
    dev, dt = cam.device, cam.dtype
    smoothed = gaussian_filter(cam.detach().cpu().numpy().astype(np.float64), sigma=_CAM_GAUSSIAN_SIGMA, mode="nearest")
    cam = torch.as_tensor(smoothed, dtype=dt, device=dev)
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    return cam


def _heatmap_rgb(cam_224: np.ndarray) -> np.ndarray:
    """Map [0,1] saliency to RGB (yellow → red for high activation)."""
    t = np.clip(cam_224.astype(np.float32), 0.0, 1.0)
    r = np.clip(255.0 * (0.35 + 0.65 * t), 0.0, 255.0)
    g = np.clip(255.0 * (0.25 + 0.75 * t * t), 0.0, 255.0)
    b = np.clip(255.0 * (1.0 - t) * 0.35, 0.0, 255.0)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def _blend_overlay(original_rgb: np.ndarray, heat_rgb: np.ndarray, alpha: float = 0.48) -> np.ndarray:
    out = (1.0 - alpha) * original_rgb.astype(np.float32) + alpha * heat_rgb.astype(np.float32)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def compute_gradcam_overlay(
    model: nn.Module,
    model_name: str,
    image_tensor_224: torch.Tensor,
    original_image_path: Path,
    out_path: Path,
    device: torch.device,
    blend_alpha: float = 0.48,
) -> Optional[Path]:
    """
    Run Grad-CAM for the pneumonia logit, blend onto the original image geometry, save PNG.
    Returns out_path on success, or None if computation fails.
    """
    target = _gradcam_target_module(model, model_name)
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_m: nn.Module, _inp: tuple, out: torch.Tensor) -> None:
        activations.append(out.detach())

    def full_bwd_hook(_m: nn.Module, _gi: tuple[torch.Tensor, ...], go: tuple[torch.Tensor, ...]) -> None:
        if go and go[0] is not None:
            gradients.append(go[0].detach())

    h_fwd = target.register_forward_hook(fwd_hook)
    h_bwd = target.register_full_backward_hook(full_bwd_hook)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        x = image_tensor_224.clone().detach().to(device)
        x.requires_grad_(True)
        logits = model(x)
        score = _target_score_for_pneumonia(logits, model_name).sum()
        score.backward(retain_graph=False)

        if not activations or not gradients:
            return None
        act = activations[0]
        grad = gradients[0]
        if act.shape[0] != 1:
            act = act[:1]
            grad = grad[:1]

        cam = _tensor_to_cam(act, grad, model_name, model)
        cam_np = cam.detach().cpu().numpy()

        orig = Image.open(original_image_path).convert("RGB")
        w, h = orig.size
        orig_arr = np.array(orig).astype(np.float32)

        cam_img = Image.fromarray((cam_np * 255.0).astype(np.uint8), mode="L").resize((w, h), Image.BILINEAR)
        cam_resized = np.array(cam_img).astype(np.float32) / 255.0
        heat_rgb = _heatmap_rgb(cam_resized)
        blended = _blend_overlay(orig_arr, heat_rgb, alpha=blend_alpha)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(blended).save(out_path, format="PNG")
        return out_path
    except Exception:
        return None
    finally:
        h_fwd.remove()
        h_bwd.remove()
        model.zero_grad(set_to_none=True)
