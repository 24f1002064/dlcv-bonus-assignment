"""Create, export, and composite RGBA layers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from .semantics import safe_name, semantic_group


@dataclass
class Segment:
    """One visible panoptic region."""

    segment_id: int
    label: str
    mask: np.ndarray
    score: float | None = None


@dataclass
class Layer:
    """One full-canvas RGBA layer and its metadata."""

    layer_id: int
    segment_id: int
    label: str
    semantic_group: str
    relative_depth: float
    pixel_count: int
    score: float | None
    rgba: np.ndarray
    filename: str = ""

    def metadata(self) -> dict[str, Any]:
        """Return JSON-safe layer metadata."""

        result = asdict(self)
        result.pop("rgba")
        return result


def _validate_image_and_depth(image: np.ndarray, depth: np.ndarray) -> None:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must have shape (height, width, 3)")
    if depth.shape != image.shape[:2]:
        raise ValueError("depth must match the image height and width")


def build_layers(
    image: np.ndarray,
    depth: np.ndarray,
    segments: Iterable[Segment],
    *,
    larger_depth_is_near: bool = True,
    include_uncovered_background: bool = True,
) -> list[Layer]:
    """Build visible RGBA layers and sort them from near to far."""

    image = np.asarray(image, dtype=np.uint8)
    depth = np.asarray(depth, dtype=np.float32)
    _validate_image_and_depth(image, depth)

    height, width = image.shape[:2]
    covered = np.zeros((height, width), dtype=bool)
    pending: list[Layer] = []

    for segment in segments:
        mask = np.asarray(segment.mask, dtype=bool)
        if mask.shape != (height, width):
            raise ValueError(f"segment {segment.segment_id} has an invalid mask shape")
        if not np.any(mask):
            continue

        covered |= mask
        values = depth[mask]
        finite = values[np.isfinite(values)]
        relative_depth = float(np.median(finite)) if finite.size else 0.0

        rgba = np.zeros((height, width, 4), dtype=np.uint8)
        rgba[mask, :3] = image[mask]
        rgba[mask, 3] = 255
        pending.append(
            Layer(
                layer_id=-1,
                segment_id=segment.segment_id,
                label=segment.label,
                semantic_group=semantic_group(segment.label),
                relative_depth=relative_depth,
                pixel_count=int(mask.sum()),
                score=segment.score,
                rgba=rgba,
            )
        )

    uncovered = ~covered
    if include_uncovered_background and np.any(uncovered):
        finite_depth = depth[np.isfinite(depth)]
        if finite_depth.size:
            far_depth = float(finite_depth.min() if larger_depth_is_near else finite_depth.max())
        else:
            far_depth = 0.0
        rgba = np.zeros((height, width, 4), dtype=np.uint8)
        rgba[uncovered, :3] = image[uncovered]
        rgba[uncovered, 3] = 255
        pending.append(
            Layer(
                layer_id=-1,
                segment_id=-1,
                label="uncovered background",
                semantic_group="background",
                relative_depth=far_depth,
                pixel_count=int(uncovered.sum()),
                score=None,
                rgba=rgba,
            )
        )

    pending.sort(key=lambda item: item.relative_depth, reverse=larger_depth_is_near)
    for index, layer in enumerate(pending):
        layer.layer_id = index
    return pending


def composite_layers(layers_near_to_far: Iterable[Layer]) -> np.ndarray:
    """Composite a near-to-far layer list and return an RGB image."""

    layers = list(layers_near_to_far)
    if not layers:
        raise ValueError("at least one layer is required")

    height, width = layers[0].rgba.shape[:2]
    canvas_rgb = np.zeros((height, width, 3), dtype=np.float32)
    canvas_alpha = np.zeros((height, width, 1), dtype=np.float32)

    for layer in reversed(layers):
        if layer.rgba.shape != (height, width, 4):
            raise ValueError("all layers must have the same shape")
        source_rgb = layer.rgba[..., :3].astype(np.float32) / 255.0
        source_alpha = layer.rgba[..., 3:4].astype(np.float32) / 255.0
        canvas_rgb = source_rgb * source_alpha + canvas_rgb * (1.0 - source_alpha)
        canvas_alpha = source_alpha + canvas_alpha * (1.0 - source_alpha)

    return np.clip(np.rint(canvas_rgb * 255.0), 0, 255).astype(np.uint8)


def reconstruction_metrics(
    reference: np.ndarray, reconstruction: np.ndarray
) -> dict[str, float | bool | None]:
    """Calculate simple reconstruction metrics."""

    reference = np.asarray(reference, dtype=np.float32)
    reconstruction = np.asarray(reconstruction, dtype=np.float32)
    if reference.shape != reconstruction.shape:
        raise ValueError("reference and reconstruction must have the same shape")

    error = reference - reconstruction
    mse = float(np.mean(error * error))
    mae = float(np.mean(np.abs(error)))
    psnr = None if mse == 0.0 else float(20.0 * math.log10(255.0 / math.sqrt(mse)))
    return {"mae": mae, "mse": mse, "psnr_db": psnr, "exact": mse == 0.0}


def export_layers(
    output_dir: Path | str,
    layers: Iterable[Layer],
    *,
    source_image: str,
    model_info: dict[str, str],
    metrics: dict[str, float | bool | None],
) -> Path:
    """Save RGBA layers and their manifest."""

    output_dir = Path(output_dir)
    layer_dir = output_dir / "layers"
    layer_dir.mkdir(parents=True, exist_ok=True)

    layer_list = list(layers)
    for layer in layer_list:
        filename = (
            f"{layer.layer_id:03d}_{layer.semantic_group}_"
            f"{safe_name(layer.label)}.png"
        )
        layer.filename = str(Path("layers") / filename)
        Image.fromarray(layer.rgba, mode="RGBA").save(layer_dir / filename)

    manifest = {
        "source_image": source_image,
        "order": "near_to_far",
        "models": model_info,
        "metrics": metrics,
        "layers": [layer.metadata() for layer in layer_list],
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return manifest_path


def depth_preview(depth: np.ndarray, *, larger_depth_is_near: bool = True) -> np.ndarray:
    """Convert a relative depth map to an 8-bit grayscale preview."""

    depth = np.asarray(depth, dtype=np.float32)
    finite = depth[np.isfinite(depth)]
    if not finite.size:
        return np.zeros(depth.shape, dtype=np.uint8)
    low, high = np.percentile(finite, [2.0, 98.0])
    if high <= low:
        return np.zeros(depth.shape, dtype=np.uint8)
    normalized = np.clip((depth - low) / (high - low), 0.0, 1.0)
    if not larger_depth_is_near:
        normalized = 1.0 - normalized
    return np.rint(normalized * 255.0).astype(np.uint8)


def segmentation_preview(segments: Iterable[Segment], shape: tuple[int, int]) -> np.ndarray:
    """Create a deterministic color preview of panoptic segments."""

    height, width = shape
    preview = np.zeros((height, width, 3), dtype=np.uint8)
    for segment in segments:
        mask = np.asarray(segment.mask, dtype=bool)
        seed = (segment.segment_id * 2654435761) % (2**32)
        generator = np.random.default_rng(seed)
        color = generator.integers(48, 256, size=3, dtype=np.uint8)
        preview[mask] = color
    return preview
