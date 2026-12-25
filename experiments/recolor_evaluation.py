"""Measure recoloring errors caused by inaccurate object masks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from idea_pilot import load_image, mit_samples, save_panels, scale_error
from layered_representation.appearance import estimate_appearance, linear_to_srgb, recolor, srgb_to_linear
from layered_representation.models import ModelBundle


COLOR = np.array([0.18, 0.55, 0.70])
METHODS = ("Baseline", "Boundary weighting", "Boundary refinement")
MASK_NAMES = ("Reference", "Added 5%", "Missed 5%", "Added 15%", "Missed 15%", "Predicted")


def overlap(a, b):
    return float(np.count_nonzero(a & b) / np.count_nonzero(a | b))


def adjust_mask(reference, fraction, add):
    """Add or remove the specified fraction of the reference area at the boundary."""

    count = round(reference.sum() * fraction)
    padded = np.pad(reference, 1)
    distance = ndimage.distance_transform_edt(~padded if add else padded)[1:-1, 1:-1]
    candidates = np.flatnonzero(~reference if add else reference)
    closest = np.argsort(distance.ravel()[candidates], kind="stable")[:count]
    mask = reference.copy()
    mask.flat[candidates[closest]] = add
    return mask


def refine_boundary(source, mask, width=3):
    """Use nearby color to revise only a narrow band around the mask."""

    interior = ndimage.binary_erosion(mask, iterations=width)
    exterior = ~ndimage.binary_dilation(mask, iterations=width)
    if not interior.any() or not exterior.any():
        return mask
    labels = np.where(mask, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    labels[interior] = cv2.GC_FGD
    labels[exterior] = cv2.GC_BGD
    pixels = np.rint(source * 255).astype(np.uint8)
    background, foreground = (np.zeros((1, 65), np.float64) for _ in range(2))
    cv2.grabCut(pixels, labels, None, background, foreground, 3, cv2.GC_INIT_WITH_MASK)
    return (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)


def measure(name, condition, mask, reference, valid, rgb, source, albedo, shading, target, label):
    previews = []
    rows = []
    area = int(reference.sum())
    refined = refine_boundary(source, mask)
    common = valid & mask & refined
    for method, edit_mask, width in zip(METHODS, (mask, mask, refined), (0, 4, 0)):
        if edit_mask.any():
            estimated_albedo, estimated_shade = estimate_appearance(rgb, edit_mask, boundary_width=width)
            edited = recolor(source, edit_mask, estimated_shade, COLOR)
        else:
            edited = source
        assert np.array_equal(edited[~edit_mask], source[~edit_mask])
        rows.append({
            "object": name, "mask": condition, "method": method, "predicted_label": label,
            "input_iou": overlap(mask, reference),
            "iou": overlap(edit_mask, reference),
            "extra_fraction": float((edit_mask & ~reference).sum() / area),
            "missed_fraction": float((reference & ~edit_mask).sum() / area),
            "shading_error": scale_error(estimated_shade, shading, common) if common.any() else None,
            "albedo_error": scale_error(estimated_albedo, albedo, common) if common.any() else None,
            "recolor_error": float(np.abs(edited - target).sum() * 255 / (area * 3)),
        })
        previews.append(edited)
    return rows, previews


def summarize(records):
    summaries = []
    for condition in (*MASK_NAMES, "Predicted with IoU ≥ 0.5"):
        for method in METHODS:
            subset = [
                row for row in records if row["method"] == method
                and (row["mask"] == condition or (
                    condition == "Predicted with IoU ≥ 0.5"
                    and row["mask"] == "Predicted" and row["input_iou"] >= 0.5
                ))
            ]
            summary = {"mask": condition, "method": method, "count": len(subset)}
            for field in ("iou", "extra_fraction", "missed_fraction", "shading_error", "albedo_error", "recolor_error"):
                values = [row[field] for row in subset if row[field] is not None]
                summary[field] = float(np.mean(values)) if values else None
            summaries.append(summary)
    return summaries


def run(data, photos, models, output):
    records = []
    examples = []
    for name, scene, rgb, albedo, shading, reference, valid in mit_samples(data, photos):
        if scene != "photo background":
            continue
        source = linear_to_srgb(rgb)
        target = recolor(source, reference, shading, COLOR)
        image = Image.fromarray(np.rint(source * 255).astype(np.uint8))
        segments = models.segment(image)
        best = max(segments, key=lambda segment: overlap(segment.mask, reference), default=None)
        predicted = np.zeros_like(reference) if best is None else best.mask
        label = None if best is None else best.label
        masks = {
            "Reference": reference,
            "Added 5%": adjust_mask(reference, 0.05, add=True),
            "Missed 5%": adjust_mask(reference, 0.05, add=False),
            "Added 15%": adjust_mask(reference, 0.15, add=True),
            "Missed 15%": adjust_mask(reference, 0.15, add=False),
            "Predicted": predicted,
        }
        for condition, mask in masks.items():
            rows, edits = measure(name, condition, mask, reference, valid, rgb, source, albedo, shading, target, label if condition == "Predicted" else None)
            records.extend(rows)
            if condition == "Predicted":
                examples.append((rows[0]["iou"], name, [source, reference, mask, target, *edits]))
        print(f"{name}: predicted mask IoU {overlap(predicted, reference):.2f}", flush=True)
    if not examples:
        raise ValueError(f"No MIT Intrinsic Images samples found in {data}")

    examples.sort(key=lambda item: item[0])
    ordered = [examples[0], examples[len(examples) // 2], examples[-1]]
    save_panels(output / "reference-comparison.png",
                ["Input", "Reference mask", "Predicted mask", "Reference edit", *METHODS],
                [(f"{name} · IoU {iou:.2f}", panels) for iou, name, panels in ordered])
    return records


def vase_demo(folder, output):
    source = load_image(folder / "source.png", "RGB") / 255.0
    mask = load_image(folder / "layers/000_objects_vase.png", "RGBA")[..., 3] > 0
    y, x = np.where(mask)
    crop = np.s_[max(0, y.min() - 28):y.max() + 29, max(0, x.min() - 22):x.max() + 23]
    source, mask = source[crop], mask[crop]
    rgb = srgb_to_linear(source)
    flat = recolor(source, mask, mask.astype(float), COLOR)
    edits = []
    refined_mask = refine_boundary(source, mask)
    for edit_mask, width in zip((mask, mask, refined_mask), (0, 4, 0)):
        _, shading = estimate_appearance(rgb, edit_mask, boundary_width=width)
        edits.append(recolor(source, edit_mask, shading, COLOR))
    save_panels(output / "vase-recolor.png", ["Source", "Flat color", *METHODS],
                [("Vase", [source, flat, *edits])])


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mit-data", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=project / "outputs/recolor-evaluation")
    args = parser.parse_args()
    photos = sorted((project / "outputs/coco-review-input").glob("*.jpg"))
    if not photos:
        parser.error("The experiment needs the local COCO review sample.")
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setRNGSeed(0)
    model = ModelBundle(device="auto", local_files_only=True)
    records = run(args.mit_data, photos, model, args.output)
    vase_demo(project / "outputs/coco-review-results/0000_000000000139", args.output)
    (args.output / "results.json").write_text(json.dumps({
        "object_count": len({row["object"] for row in records}),
        "summary": summarize(records), "records": records,
    }, indent=2, allow_nan=False) + "\n")
    print(f"Saved results in {args.output}")


if __name__ == "__main__":
    main()
