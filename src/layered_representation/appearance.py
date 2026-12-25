"""Estimate material color and shading for a selected image layer."""

from __future__ import annotations

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve


def screening_gradient(luminance, rgb, mask, prior, confidence=None):
    """Estimate log shading from brightness and color changes inside the mask."""

    log_rgb = np.log(np.maximum(rgb, 0.006))
    chroma = log_rgb - log_rgb.mean(axis=2, keepdims=True)
    indices = np.full(mask.shape, -1)
    indices[mask] = np.arange(mask.sum())
    starts, ends, changes = [], [], []
    for front, back in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        joined = mask[front] & mask[back]
        gradient = (luminance[back] - luminance[front])[joined]
        color_edge = np.linalg.norm((chroma[back] - chroma[front])[joined], axis=1)
        change = gradient * np.exp(-0.5 * (color_edge / 0.13) ** 2)
        if confidence is not None:
            weight = np.minimum(confidence[front], confidence[back])[joined]
            prior_change = (prior[back] - prior[front])[joined]
            change = weight * change + (1 - weight) * prior_change
        starts.append(indices[front][joined])
        ends.append(indices[back][joined])
        changes.append(change)
    start, end, change = (np.concatenate(items) for items in (starts, ends, changes))
    count = int(mask.sum())
    gradient_matrix = sparse.coo_matrix(
        (np.tile([-1.0, 1.0], start.size),
         (np.repeat(np.arange(start.size), 2), np.column_stack((start, end)).ravel())),
        shape=(start.size, count),
    ).tocsr()
    strength = 0.01
    system = gradient_matrix.T @ gradient_matrix + strength * sparse.eye(count)
    estimate = prior.copy()
    estimate[mask] = spsolve(system.tocsc(), gradient_matrix.T @ change + strength * prior[mask])
    return estimate


def estimate_appearance(
    linear_rgb: np.ndarray, mask: np.ndarray, *, boundary_width: float = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Return albedo and shading estimates, with zeros outside the mask."""

    rgb = np.asarray(linear_rgb, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if rgb.shape != (*mask.shape, 3) or mask.ndim != 2 or not mask.any():
        raise ValueError("Use an RGB image and a nonempty mask of the same size.")
    if not np.isfinite(boundary_width) or boundary_width < 0:
        raise ValueError("Boundary width must be a finite nonnegative number.")

    luminance = np.log(np.maximum(rgb.mean(axis=2), 0.006))
    sigma = max(2.0, np.sqrt(mask.sum()) * 0.09)
    confidence = None
    if boundary_width:
        distance = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
        confidence = 0.25 + 0.75 * np.clip((distance - 1) / boundary_width, 0, 1)
    weights = mask.astype(float) if confidence is None else mask * confidence
    area = ndimage.gaussian_filter(weights, sigma)
    prior = ndimage.gaussian_filter(luminance * weights, sigma) / np.maximum(area, 1e-8)
    gradient = screening_gradient(luminance, rgb, mask, prior, confidence)

    shading = np.zeros(mask.shape, dtype=float)
    shading[mask] = np.exp((prior[mask] + gradient[mask]) / 2)
    albedo = np.zeros_like(rgb)
    albedo[mask] = rgb[mask] / shading[mask, None]
    return albedo, shading


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Convert sRGB values in the range zero to one to linear RGB."""

    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Convert linear RGB to display values in the range zero to one."""

    linear = np.clip(linear, 0, 1)
    return np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)


def recolor(source: np.ndarray, mask: np.ndarray, shading: np.ndarray, color: np.ndarray) -> np.ndarray:
    """Apply an sRGB color inside the mask and copy the other pixels."""

    result = source.copy()
    shade = shading[mask]
    if shade.size:
        normalized = shade / max(float(np.median(shade)), 1e-8)
        result[mask] = linear_to_srgb(normalized[:, None] * srgb_to_linear(np.asarray(color)))
    return result
