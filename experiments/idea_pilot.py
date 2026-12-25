"""Compare gap filling and appearance separation on small image sets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image
from scipy import ndimage

from layered_representation.appearance import screening_gradient

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_image(path, mode):
    with Image.open(path) as image:
        return np.array(image.convert(mode))


def load_linear_png(path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image.astype(np.float32) / np.iinfo(image.dtype).max


def save_panels(path, columns, rows):
    figure, axes = plt.subplots(
        len(rows), len(columns), squeeze=False,
        figsize=(2.35 * len(columns), 2.55 * len(rows)), layout="constrained",
    )
    for row_index, (label, panels) in enumerate(rows):
        for column_index, (axis, panel) in enumerate(zip(axes[row_index], panels)):
            axis.imshow(panel, cmap="gray" if panel.ndim == 2 else None)
            axis.axis("off")
            title = columns[column_index] if row_index == 0 else ""
            if column_index == 0:
                title = f"{title}\n{label}".strip()
            axis.set_title(title, fontsize=10)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def gap_pilot(images, output):
    errors = []
    examples = {}
    for index, path in enumerate(images):
        source = load_image(path, "RGB")
        height, width = source.shape[:2]
        y, x = np.ogrid[:height, :width]
        for size, fraction in (("small", 0.045), ("large", 0.15)):
            cx, cy = width * (0.36 + 0.12 * (index % 3)), height * 0.57
            radius = min(height, width) * fraction
            hole = ((x - cx) / radius) ** 2 + ((y - cy) / (radius * 0.8)) ** 2 <= 1
            masked = source.copy()
            masked[hole] = 0
            mask = hole.astype(np.uint8)
            nearest = ndimage.distance_transform_edt(hole, return_distances=False, return_indices=True)
            copies = {
                "Nearest pixel": source[tuple(nearest)],
                "OpenCV Telea": cv2.inpaint(masked, mask, 3, cv2.INPAINT_TELEA),
                "OpenCV NS": cv2.inpaint(masked, mask, 3, cv2.INPAINT_NS),
            }
            row = {"image": path.name, "size": size}
            for name, filled in copies.items():
                assert np.array_equal(filled[~hole], source[~hole])
                row[name] = float(np.abs(filled[hole].astype(np.float32) - source[hole]).mean())
            errors.append(row)
            score = row["OpenCV Telea"]
            if size not in examples or score > examples[size][0]:
                examples[size] = (score, (f"{size.title()} hole · {path.stem}", [source, masked, *copies.values()]))
    save_panels(output / "gap-fill.png", ["Reference", "Input", *copies], [row for _, row in examples.values()])
    return errors


def appearance_methods(rgb, mask, *, compare_context=False):
    luminance = np.log(np.maximum(rgb.mean(axis=2), 0.006))
    sigma = max(2, np.sqrt(mask.sum()) * 0.09)
    area = ndimage.gaussian_filter(mask.astype(float), sigma)
    within_layer = ndimage.gaussian_filter(luminance * mask, sigma) / np.maximum(area, 1e-8)
    color_edges = screening_gradient(luminance, rgb, mask, within_layer)
    whole_image = ndimage.gaussian_filter(luminance, sigma)
    estimates = {
        "Input brightness": luminance,
        "Whole image blur": whole_image,
        "Blur inside layer": within_layer,
        "Color-edge gradients": color_edges,
        "Equal blend": (within_layer + color_edges) / 2,
    }
    if compare_context:
        full_context = screening_gradient(luminance, rgb, np.ones_like(mask), whole_image)
        estimates["Whole image equal blend"] = (whole_image + full_context) / 2
    for name, log_shading in estimates.items():
        shading = np.exp(log_shading)
        yield name, rgb / shading[..., None], shading


def scale_error(estimate, reference, mask):
    predicted = estimate[mask].ravel().astype(float)
    target = reference[mask].ravel().astype(float)
    scale = np.dot(predicted, target) / max(np.dot(predicted, predicted), 1e-12)
    error = np.linalg.norm(scale * predicted - target)
    return float(error / max(np.linalg.norm(target), 1e-12))


def mit_samples(root, photos):
    for index, path in enumerate(sorted(root.rglob("reflectance.png"))):
        folder = path.parent
        rgb = load_linear_png(folder / "diffuse.png")
        albedo = load_linear_png(path)
        shading = load_linear_png(folder / "shading.png")
        mask = load_linear_png(folder / "mask.png") > 0.5
        y, x = np.where(mask)
        bounds = np.s_[max(0, y.min() - 12):y.max() + 13, max(0, x.min() - 12):x.max() + 13]
        height, width = mask[bounds].shape
        factor = min(1.0, 200 / max(height, width))
        size = (round(width * factor), round(height * factor))
        rgb, albedo, shading = (cv2.resize(array[bounds], size, interpolation=cv2.INTER_AREA)
                                for array in (rgb, albedo, shading))
        mask = cv2.resize(mask[bounds].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
        valid = ndimage.binary_erosion(mask, iterations=2)
        photo = load_image(photos[index % len(photos)], "RGB") / 255.0
        backdrop = cv2.resize(photo, size, interpolation=cv2.INTER_AREA) ** 2.2
        yield folder.name, "lab background", rgb, albedo, shading, mask, valid
        composite = np.where(mask[..., None], rgb, backdrop)
        yield folder.name, "photo background", composite, albedo, shading, mask, valid
        expanded = ndimage.binary_dilation(mask, iterations=2)
        yield folder.name, "photo background + expanded mask", composite, albedo, shading, expanded, valid


def intrinsic_pilot(root, photos, output):
    errors = []
    examples = []
    for name, condition, rgb, albedo, shading, mask, valid in mit_samples(root, photos):
        target_shading = np.where(mask, shading, 0)
        panels = [rgb ** (1 / 2.2), target_shading]
        color_panels = [rgb ** (1 / 2.2), np.clip(albedo, 0, 1) ** (1 / 2.2)]
        for method, estimate_albedo, estimate_shading in appearance_methods(rgb, mask, compare_context=True):
            errors.append({
                "object": name, "condition": condition, "method": method,
                "albedo_error": scale_error(estimate_albedo, albedo, valid),
                "shading_error": scale_error(estimate_shading, shading, valid),
            })
            if method == "Whole image equal blend":
                continue
            panels.append(np.where(mask, estimate_shading, 0))
            observed = estimate_albedo[valid]
            exposure = np.percentile(observed, 95) or 1.0
            preview = np.clip(estimate_albedo * (0.8 / exposure), 0, 1) ** (1 / 2.2)
            color_panels.append(np.where(mask[..., None], preview, 0))
        if condition == "photo background" and len(examples) < 4:
            examples.append((name, panels, color_panels))
    if not errors:
        raise ValueError(f"No MIT Intrinsic Images samples found in {root}")
    method_names = ["Input brightness", "Whole image blur", "Blur inside layer",
                    "Color-edge gradients", "Equal blend"]
    save_panels(output / "shading.png", ["Input", "Reference shading", *method_names],
                [(name, panels) for name, panels, _ in examples])
    save_panels(output / "albedo.png", ["Input", "Reference albedo", *method_names],
                [(name, panels) for name, _, panels in examples])
    return errors


def recolor_demo(result, output):
    source = load_image(result / "source.png", "RGB")
    layer = load_image(result / "layers/000_objects_vase.png", "RGBA")
    mask = layer[..., 3] == 255
    y, x = np.where(mask)
    crop = np.s_[max(0, y.min() - 34):y.max() + 35, max(0, x.min() - 84):x.max() + 30]
    rgb = (source / 255.0) ** 2.2
    variants = []
    for _, _, shading in appearance_methods(rgb, mask):
        normalized = shading[mask] / np.median(shading[mask])
        edited = source.copy()
        teal = np.array([0.09, 0.47, 0.45])
        edited[mask] = np.rint(np.clip(normalized[:, None] * teal, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
        variants.append(edited)
    save_panels(output / "vase-recolor.png", ["Original", "Input brightness", "Whole image blur",
                "Blur inside layer", "Color-edge gradients", "Equal blend"],
                [("Vase", [panel[crop] for panel in (source, *variants)])])
    cut = source.copy()
    cut[mask] = 0
    filled = cv2.inpaint(cut, mask.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    moved = filled.copy()
    moved[y, x - 55] = source[y, x]
    save_panels(output / "vase-move.png", ["Original", "Exposed hole", "Fill", "Move"],
                [("Vase", [panel[crop] for panel in (source, cut, filled, moved)])])


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mit-data", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=project / "outputs/idea-pilot")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    photos = sorted((project / "outputs/coco-review-input").glob("*.jpg"))
    if not photos:
        raise ValueError("The pilot needs the local COCO review sample.")
    gap = gap_pilot(photos, args.output)
    recolor_demo(project / "outputs/coco-review-results/0000_000000000139", args.output)
    intrinsic = intrinsic_pilot(args.mit_data, photos, args.output)
    (args.output / "measurements.json").write_text(json.dumps({"gap": gap, "intrinsic": intrinsic}, indent=2) + "\n")


if __name__ == "__main__":
    main()
