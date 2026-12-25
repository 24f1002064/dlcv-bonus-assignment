"""Adapters for the pretrained segmentation and depth models."""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as functional

from .layers import Segment


DEFAULT_SEGMENTATION_MODEL = "facebook/mask2former-swin-small-coco-panoptic"
DEFAULT_DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


def resolve_device(requested: str) -> str:
    """Resolve the requested inference device."""

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class ModelBundle:
    """Load and run the two pretrained vision models."""

    segmentation_model_id: str = DEFAULT_SEGMENTATION_MODEL
    depth_model_id: str = DEFAULT_DEPTH_MODEL
    device: str = "auto"
    local_files_only: bool = False

    def __post_init__(self) -> None:
        from transformers import (
            AutoImageProcessor,
            AutoModelForDepthEstimation,
            Mask2FormerForUniversalSegmentation,
        )

        self.device = resolve_device(self.device)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="The following named arguments are not valid.*",
            )
            self.segmentation_processor = AutoImageProcessor.from_pretrained(
                self.segmentation_model_id,
                local_files_only=self.local_files_only,
                use_fast=False,
            )
        self.segmentation_model = (
            Mask2FormerForUniversalSegmentation.from_pretrained(
                self.segmentation_model_id,
                local_files_only=self.local_files_only,
            )
            .to(self.device)
            .eval()
        )
        self.depth_processor = AutoImageProcessor.from_pretrained(
            self.depth_model_id,
            local_files_only=self.local_files_only,
            use_fast=False,
        )
        self.depth_model = (
            AutoModelForDepthEstimation.from_pretrained(
                self.depth_model_id,
                local_files_only=self.local_files_only,
            )
            .to(self.device)
            .eval()
        )

    @torch.inference_mode()
    def segment(self, image: Image.Image) -> list[Segment]:
        """Return panoptic segments for one RGB image."""

        inputs = self.segmentation_processor(images=image, return_tensors="pt")
        inputs = {name: value.to(self.device) for name, value in inputs.items()}
        outputs = self.segmentation_model(**inputs)
        height, width = image.height, image.width
        result = self.segmentation_processor.post_process_panoptic_segmentation(
            outputs,
            target_sizes=[(height, width)],
            label_ids_to_fuse=set(),
        )[0]
        segmentation = result["segmentation"].detach().cpu().numpy()

        segments: list[Segment] = []
        for info in result["segments_info"]:
            segment_id = int(info["id"])
            label_id = int(info["label_id"])
            label = self.segmentation_model.config.id2label.get(label_id, str(label_id))
            score = info.get("score")
            segments.append(
                Segment(
                    segment_id=segment_id,
                    label=label,
                    mask=segmentation == segment_id,
                    score=float(score) if score is not None else None,
                )
            )
        return segments

    @torch.inference_mode()
    def estimate_depth(self, image: Image.Image) -> np.ndarray:
        """Return a full-resolution relative inverse-depth map."""

        inputs = self.depth_processor(images=image, return_tensors="pt")
        inputs = {name: value.to(self.device) for name, value in inputs.items()}
        outputs = self.depth_model(**inputs)
        prediction = outputs.predicted_depth.unsqueeze(1)
        prediction = functional.interpolate(
            prediction,
            size=(image.height, image.width),
            mode="bicubic",
            align_corners=False,
        )
        return prediction.squeeze().detach().float().cpu().numpy()
