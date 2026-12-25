# Layered Representations from a Single Image

This project converts one RGB image into an ordered stack of semantic RGBA layers.

View the [executed recoloring notebook](results/layer-recoloring-review.ipynb) for the demo and the results on 20 objects. The [experiment notes](experiments/README.md#recoloring-with-mask-errors) explain how to reproduce these results.

The first implementation provides the required basic pipeline:

1. Panoptic segmentation finds semantic regions and object instances.
2. Monocular depth estimation assigns a relative depth to each region.
3. The pipeline creates a full-canvas RGBA PNG for each region.
4. The pipeline orders the layers from near to far.
5. Alpha compositing reconstructs the input image.
6. A JSON manifest records labels, semantic groups, depth values, and output files.

The basic version represents visible pixels. The recoloring experiment uses the exported layers to estimate material color and shading.

## Models

The default pipeline uses:

- `facebook/mask2former-swin-small-coco-panoptic` for panoptic segmentation.
- `depth-anything/Depth-Anything-V2-Small-hf` for relative depth estimation.

The first run downloads model weights from Hugging Face.

## Setup

Use Python 3.10, 3.11, or 3.12.

```bash
cd layered-representations
uv venv --python 3.12 .venv
source .venv/bin/activate
uv sync --extra dev
python -m ipykernel install --user \
  --name dlcv-layered \
  --display-name "Python (DLCV Layered Project)"
```

Select `Python (DLCV Layered Project)` as the notebook kernel.

## Run

```bash
python -m layered_representation path/to/image.jpg --output outputs/example
```

Select a device when required:

```bash
python -m layered_representation path/to/image.jpg \
  --output outputs/example \
  --device cpu
```

Valid device values include `auto`, `cpu`, `cuda`, and `mps`.

After the first model download, use cached files without network checks:

```bash
python -m layered_representation path/to/image.jpg \
  --output outputs/example \
  --local-files-only
```

## Output

Each run creates:

- `layers/`: Ordered full-canvas RGBA PNG files.
- `manifest.json`: Layer labels, semantic groups, and depth values.
- `reconstruction.png`: Reconstructed image.
- `segmentation.png`: Panoptic segmentation preview.
- `depth.png`: Relative depth preview.

The files in `layers/` use near-to-far numbering. The reconstruction function composites them in reverse order.

## Notebook

Open `notebooks/01_basic_pipeline.ipynb` for a guided run.

Open `notebooks/02_batch_evaluation.ipynb` to evaluate an image folder.

Open `notebooks/03_layer_recoloring.ipynb` to inspect the recoloring experiment and set a new color for the vase. See the [experiment instructions](experiments/README.md#recoloring-with-mask-errors) to generate the notebook inputs.

## Batch evaluation

Run the pipeline on an image folder:

```bash
layer-evaluate examples/input \
  --output outputs/batch-evaluation \
  --local-files-only
```

The command loads each model one time. It then processes all supported images in
the folder. Use `--recursive` to include nested folders. Use `--limit 50` to test
a small dataset subset.

The evaluation creates:

- `report.html`: Visual comparisons for source, segmentation, depth, and reconstruction.
- `summary.json`: Machine-readable run metrics.
- `summary.csv`: Metrics and empty manual-review columns.
- One output directory for each source image.

Give each successful image three manual scores from 1 to 5 in `summary.csv`:

- Segmentation quality.
- Layer-order quality.
- Editability.

Use the notes column to record mask, depth, and occlusion failures.

## Tests

The unit tests do not download model weights.

```bash
pytest
```
