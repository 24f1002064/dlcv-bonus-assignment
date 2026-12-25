# Pilot results for the layered image project

## Recommendation

Test how much the object mask helps separate material color from shading. Use the estimated shading to change the color of one layer. The project brief lists this separation as a stretch goal. The pilot uses fixed image-processing methods and requires no model training.

## Ideas checked

| Idea | Evidence | Decision |
| --- | --- | --- |
| Depth order at object boundaries | InstaOrder already evaluates object-level depth and occlusion. It uses median depth per object as a baseline. [InstaOrder paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Lee_Instance-Wise_Occlusion_and_Depth_Orders_in_Natural_Scenes_CVPR_2022_paper.pdf#page=7) | Use depth order in the baseline. |
| Fill a hole after moving an object | The pilot fills two test holes on each of ten COCO images. Telea gives mean errors of 24.52 and 39.63 levels out of 255 for the small and large holes. Nearest-pixel copying gives 27.55 and 43.75. The vase demo still shows residual content around its original position. [OpenCV inpainting](https://docs.opencv.org/4.x/df/d3d/tutorial_py_inpainting.html) [ObjectDrop](https://arxiv.org/abs/2403.18818) | Use the vase move as a demo. |
| Separate material color from shading within each object mask | Restrict the same estimation method to the selected layer. On objects placed over photo backgrounds, this lowers both mean errors. The mask helps on both measures for 15 of 20 objects. [MIT Intrinsic Images](https://www.cs.toronto.edu/~rgrosse/intrinsic/) [Layered photo retouching](https://geometry.cs.ucl.ac.uk/projects/2017/layered-retouching/) | Use this as the course experiment. |

## Appearance test

The input is one diffuse RGB photo. The method estimates a gray shading map. It divides the input by that map to estimate material color, also called albedo. One estimate smooths brightness within the mask. A second estimate uses color changes as evidence of material boundaries. The blend gives both estimates equal weight in log space.

The test uses 20 photographed objects with reference material color and shading. It keeps the object pixels fixed and changes the background to a COCO photo. The full-context method and the masked method use the same selected crop, smoothing scale, and reference pixels. Smaller error is better.

| Method | Shading error | Albedo error |
| --- | ---: | ---: |
| Input brightness | 0.389 | 0.419 |
| Full-crop brightness smoothing | 0.367 | 0.475 |
| Brightness smoothing inside the mask | 0.339 | 0.418 |
| Color-edge gradients inside the mask | 0.320 | 0.347 |
| Equal blend, full crop | 0.341 | 0.421 |
| Equal blend, inside the mask | 0.312 | 0.367 |

The score is the root mean square error relative to the reference magnitude. The calculation first fits one scale factor for each map to account for the ambiguity between lighting intensity and material color. It excludes the outer two pixels of the reference mask. Each object has its own score, and the table gives the mean across objects.

This is an exploratory test on controlled photos with reference masks. The composites keep the original lighting fixed. A second test extends the reference masks by two pixels. This checks a small boundary error. Real COCO predictions can also omit or merge whole parts. The real vase recolor is a visual demo with no measured reference. It shows that the current shading model can lose highlights on shiny surfaces. Appearance separation has extensive prior work. The contribution here is a reproducible test of the effect of layer masks in this pipeline.

## Run the pilot

Run from the project folder. The Python environment requires OpenCV, NumPy, SciPy, Pillow, and Matplotlib. The pilot uses the existing COCO review inputs and results in `outputs/`.

```bash
mkdir -p outputs/idea-pilot-data
curl -fL https://people.csail.mit.edu/rgrosse/intrinsic/intrinsic-data.tar.gz \
  -o outputs/idea-pilot-data/intrinsic-data.tar.gz
tar -xzf outputs/idea-pilot-data/intrinsic-data.tar.gz -C outputs/idea-pilot-data
../.venv/bin/python experiments/idea_pilot.py \
  --mit-data outputs/idea-pilot-data/MIT-intrinsic/data
```

The script saves per-image measurements and comparison figures in `outputs/idea-pilot/`.

## Recoloring with mask errors

The second experiment compares reference masks, Mask2Former masks, and masks with deliberate boundary errors. It uses 20 photographed objects from MIT Intrinsic Images. Each object is placed onto a COCO photo. The reference edit uses the annotated mask and measured shading. The Mask2Former experiment selects the predicted segment with the most overlap with the reference mask. This lets us measure mask quality after the object of interest has been identified.

| Input mask | Baseline recolor error | Boundary weighting | Boundary refinement |
| --- | ---: | ---: | ---: |
| Reference | 18.97 | 19.49 | 19.09 |
| 5% extra pixels | 22.80 | 23.36 | 19.18 |
| 5% missed pixels | 20.05 | 20.40 | 19.04 |
| 15% extra pixels | 30.46 | 30.72 | 27.12 |
| 15% missed pixels | 23.03 | 23.34 | 21.96 |
| Model predictions | 32.72 | 33.11 | 32.45 |

Recolor error is the total absolute RGB error in display levels divided by the reference object area and the number of color channels. This counts both spill and missed pixels. For the two deliberate error sizes, extra background pixels cause more recolor error than the same number of missed object pixels. Giving boundary pixels less influence in the shading estimate increases the average recolor error in each condition. Applying OpenCV GrabCut only near the mask boundary improves the result on the deliberate errors. The average gain on predicted masks is small. Three of the twenty predicted masks have an intersection over union below 0.5 before refinement.

Run from the project folder after you prepare the data for the pilot and run the COCO batch evaluation. The command uses the workspace Python environment with OpenCV and the cached Mask2Former and Depth Anything weights.

```bash
PYTHONPATH=src ../.venv/bin/python experiments/recolor_evaluation.py \
  --mit-data outputs/idea-pilot-data/MIT-intrinsic/data
```

Open `notebooks/03_layer_recoloring.ipynb` with the DLCV project kernel. The notebook reads the results from `outputs/recolor-evaluation/`. The controlled results use composited scenes. The vase recolor uses a real photo and has no reference edit.
