# Layered Representations from a Single Image

Create editable RGBA layers from a single photo. Mask2Former finds visible regions. The pipeline uses Depth Anything V2 estimates to order the layers from near to far. The recoloring experiment tests how mask errors affect edits that preserve shading.

[Project report](output/pdf/dlcv-project-report.pdf) · [Recoloring demo and results](results/layer-recoloring-review.ipynb)

## Setup

Run the commands from the project folder.

```bash
uv sync --python 3.12 --extra dev
source .venv/bin/activate
```

For notebooks, register and select the **Python (DLCV Layered Project)** kernel.

```bash
python -m ipykernel install --user --name dlcv-layered \
  --display-name "Python (DLCV Layered Project)"
```

## Run

```bash
layer-image examples/input/example.jpg --output outputs/example
layer-evaluate examples/input --output outputs/batch-evaluation
```

The first run downloads the model weights. Use `--local-files-only` to use cached weights.

Each image run saves numbered RGBA files in `layers/`, layer labels and depth values in `manifest.json`, and segmentation, depth, and reconstruction previews.

For a batch run, open `report.html` to inspect the previews. Use `summary.csv` to record scores and notes.

## Notebooks

- [Single-image pipeline](notebooks/01_basic_pipeline.ipynb)
- [Batch evaluation](notebooks/02_batch_evaluation.ipynb)
- [Layer recoloring](notebooks/03_layer_recoloring.ipynb)

See the [experiment notes](experiments/README.md) for the data, commands, and results.

## Tests

```bash
pytest
```
