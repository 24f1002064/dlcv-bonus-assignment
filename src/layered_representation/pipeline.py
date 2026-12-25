"""End-to-end basic layered representation pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .layers import (
    build_layers,
    composite_layers,
    depth_preview,
    export_layers,
    reconstruction_metrics,
    segmentation_preview,
)
from .models import DEFAULT_DEPTH_MODEL, DEFAULT_SEGMENTATION_MODEL, ModelBundle


@dataclass
class PipelineResult:
    """Paths and metrics from one pipeline run."""

    output_dir: Path
    manifest_path: Path
    layer_count: int
    metrics: dict[str, float | bool | None]


class LayeredRepresentationPipeline:
    """Create visible semantic RGBA layers ordered from near to far."""

    def __init__(
        self,
        *,
        segmentation_model: str = DEFAULT_SEGMENTATION_MODEL,
        depth_model: str = DEFAULT_DEPTH_MODEL,
        device: str = "auto",
        local_files_only: bool = False,
    ) -> None:
        self.models = ModelBundle(
            segmentation_model_id=segmentation_model,
            depth_model_id=depth_model,
            device=device,
            local_files_only=local_files_only,
        )

    def run(self, image_path: Path | str, output_dir: Path | str) -> PipelineResult:
        """Run the pipeline for one image."""

        image_path = Path(image_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        image = Image.open(image_path).convert("RGB")
        image_array = np.asarray(image, dtype=np.uint8)
        segments = self.models.segment(image)
        depth = self.models.estimate_depth(image)

        layers = build_layers(
            image_array,
            depth,
            segments,
            larger_depth_is_near=True,
        )
        reconstruction = composite_layers(layers)
        metrics = reconstruction_metrics(image_array, reconstruction)

        Image.fromarray(reconstruction, mode="RGB").save(
            output_dir / "reconstruction.png"
        )
        Image.fromarray(depth_preview(depth), mode="L").save(output_dir / "depth.png")
        Image.fromarray(
            segmentation_preview(segments, image_array.shape[:2]),
            mode="RGB",
        ).save(output_dir / "segmentation.png")

        manifest_path = export_layers(
            output_dir,
            layers,
            source_image=str(image_path),
            model_info={
                "segmentation": self.models.segmentation_model_id,
                "depth": self.models.depth_model_id,
                "device": self.models.device,
            },
            metrics=metrics,
        )
        return PipelineResult(
            output_dir=output_dir,
            manifest_path=manifest_path,
            layer_count=len(layers),
            metrics=metrics,
        )
