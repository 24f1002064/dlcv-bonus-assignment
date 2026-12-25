"""Command-line interface for the basic pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from .models import DEFAULT_DEPTH_MODEL, DEFAULT_SEGMENTATION_MODEL
from .pipeline import LayeredRepresentationPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create semantic, depth-ordered RGBA layers from one RGB image."
    )
    parser.add_argument("image", type=Path, help="Input RGB image")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/latest"),
        help="Output directory",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda", "mps"),
        help="Inference device",
    )
    parser.add_argument(
        "--segmentation-model",
        default=DEFAULT_SEGMENTATION_MODEL,
        help="Hugging Face panoptic segmentation model",
    )
    parser.add_argument(
        "--depth-model",
        default=DEFAULT_DEPTH_MODEL,
        help="Hugging Face depth estimation model",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Use cached model files without network checks",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    pipeline = LayeredRepresentationPipeline(
        segmentation_model=args.segmentation_model,
        depth_model=args.depth_model,
        device=args.device,
        local_files_only=args.local_files_only,
    )
    result = pipeline.run(args.image, args.output)
    print(f"Created {result.layer_count} layers in {result.output_dir}")
    print(f"Manifest: {result.manifest_path}")
    print(f"Reconstruction metrics: {result.metrics}")
