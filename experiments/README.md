# Experiments

## Recoloring with mask errors

Both experiments use 20 objects from [MIT Intrinsic Images](https://www.cs.toronto.edu/~rgrosse/intrinsic/) on [COCO](https://cocodataset.org/#download) backgrounds.

- The appearance pilot compares shading and material color estimates across the full crop and within the object mask.
- The recoloring evaluation compares reference masks, masks with deliberate boundary errors, and Mask2Former masks.

See the [project report](../output/pdf/dlcv-project-report.pdf) for the methods, metrics, and results.

## Run

Complete the [project setup](../README.md#setup). From the project folder, download the ten COCO images and run batch evaluation.

```bash
curl -fL --create-dirs \
  -o 'outputs/coco-review-input/000000#1.jpg' \
  'https://s3.amazonaws.com/images.cocodataset.org/val2017/000000{000139,000285,000724,000776,000785,001000,174482,252219,397133,458054}.jpg'
layer-evaluate outputs/coco-review-input --output outputs/coco-review-results
```

Download the MIT Intrinsic Images data.

```bash
mkdir -p outputs/idea-pilot-data
curl -fL https://people.csail.mit.edu/rgrosse/intrinsic/intrinsic-data.tar.gz \
  -o outputs/idea-pilot-data/intrinsic-data.tar.gz
tar -xzf outputs/idea-pilot-data/intrinsic-data.tar.gz -C outputs/idea-pilot-data
```

Run the experiments.

```bash
uv run --extra dev --with opencv-python-headless python experiments/idea_pilot.py \
  --mit-data outputs/idea-pilot-data/MIT-intrinsic/data
uv run --extra dev --with opencv-python-headless python experiments/recolor_evaluation.py \
  --mit-data outputs/idea-pilot-data/MIT-intrinsic/data
```

The pilot saves figures and scores in `outputs/idea-pilot/`. The [recoloring notebook](../notebooks/03_layer_recoloring.ipynb) reads `outputs/recolor-evaluation/`.
