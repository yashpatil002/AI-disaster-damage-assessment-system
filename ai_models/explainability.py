"""Model explainability helpers.

Implements **Grad-CAM** for the ResNet-18 damage classifier so that a
non-technical user can see *which parts of a building crop* drove the damage
prediction.

The heatmap is computed from the gradient of the predicted class score with
respect to the activations of the last convolutional block of the backbone.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def _last_conv_module(model):
    """Return the last convolutional module of a ResNet-18 backbone."""
    backbone = getattr(model, "backbone", None)
    if backbone is None:
        return None
    layer4 = getattr(backbone, "layer4", None)
    if layer4 is not None:
        return layer4
    # fall back to the last module that has children
    last = None
    for module in backbone.modules():
        if isinstance(module, (torch_nn.Conv2d,)):
            last = module
    return last


try:  # torch is a hard dependency of the project, but keep the import safe
    import torch
    import torch.nn as torch_nn
except Exception:  # pragma: no cover
    torch = None
    torch_nn = ()


def grad_cam(model, input_tensor, class_index: int | None = None):
    """Compute a Grad-CAM heatmap for a single image tensor.

    Parameters
    ----------
    model:
        The damage classifier (must expose ``backbone`` and ``head``).
    input_tensor:
        A ``(1, 3, H, W)`` normalised tensor.
    class_index:
        The class to explain.  ``None`` means the model's own prediction.

    Returns
    -------
    ``(heatmap_uint8, predicted_class)`` where ``heatmap_uint8`` is a
    ``(H, W)`` uint8 array in the range 0-255.
    """
    if torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required for Grad-CAM.")

    model = model
    model.eval()
    module = _last_conv_module(model)
    if module is None:
        raise RuntimeError("Could not locate a convolutional layer for Grad-CAM.")

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def forward_hook(_module, _inputs, output):
        activations.append(output)
        output.register_hook(lambda grad: gradients.append(grad))

    handle = module.register_forward_hook(forward_hook)
    try:
        model.zero_grad(set_to_none=True)
        # Grad-CAM needs gradients, so explicitly re-enable them even if the
        # caller runs inside a no_grad context.
        with torch.enable_grad():
            x = input_tensor.clone().detach().requires_grad_(True)
            logits = model(x)
            if class_index is None:
                class_index = int(logits.argmax(dim=1).item())
            score = logits[0, class_index]
            score.backward()
    finally:
        handle.remove()

    if not activations or not gradients:
        raise RuntimeError("Grad-CAM produced no activations.")

    acts = activations[-1].detach()[0]          # (C, h, w)
    grads = gradients[-1].detach()[0]            # (C, h, w)
    weights = grads.mean(dim=(1, 2))            # (C,)
    cam = (weights[:, None, None] * acts).sum(dim=0)   # (h, w)
    cam = torch.relu(cam)

    cam = cam.cpu().numpy()
    cam = cv2.resize(cam, (input_tensor.shape[-1], input_tensor.shape[-2]),
                     interpolation=cv2.INTER_LINEAR)
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    return (cam * 255).astype(np.uint8), class_index


def overlay_cam(image_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """Blend a Grad-CAM heatmap over an RGB image (OpenCV BGR output)."""
    if cam.shape != image_rgb.shape[:2]:
        cam = cv2.resize(cam, (image_rgb.shape[1], image_rgb.shape[0]),
                         interpolation=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap(cam, cv2.COLORMAP_JET)
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    mask = (cam.astype(np.float32) / 255.0 * alpha)[..., None]
    out = (bgr * (1 - mask) + heat * mask).astype(np.uint8)
    return out


def crop_from_detection(rgb: np.ndarray, det: dict, padding: float = 0.08,
                        size: int = 96):
    """Cut (and resize) the region of an image described by a detection box."""
    x0, y0 = int(det["x_min"]), int(det["y_min"])
    x1, y1 = int(det["x_max"]), int(det["y_max"])
    pad = int(padding * max(x1 - x0, y1 - y0))
    h, w = rgb.shape[:2]
    x0p, y0p = max(0, x0 - pad), max(0, y0 - pad)
    x1p, y1p = min(w, x1 + pad), min(h, y1 + pad)
    crop = rgb[y0p:y1p, x0p:x1p]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)


def save_grad_cam(model, rgb: np.ndarray, det: dict, dest: Path,
                  size: int = 96) -> Path | None:
    """Generate and save a Grad-CAM overlay for one detected building."""
    if torch is None:  # pragma: no cover
        return None
    from ai_models.preprocessing.image_utils import normalize

    crop = crop_from_detection(rgb, det, size=size)
    if crop is None:
        return None
    tensor = torch.from_numpy(normalize(crop)).unsqueeze(0)
    try:
        cam, cls_index = grad_cam(model, tensor)
    except Exception:
        return None
    overlay = overlay_cam(crop, cam)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(dest.suffix or ".png", overlay)
    if not ok:
        return None
    dest.write_bytes(buf.tobytes())
    return dest
