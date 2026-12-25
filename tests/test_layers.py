import numpy as np

from layered_representation.layers import (
    Segment,
    build_layers,
    composite_layers,
    reconstruction_metrics,
)


def test_build_order_and_exact_reconstruction() -> None:
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    image[:, :2] = [255, 0, 0]
    image[:, 2:] = [0, 0, 255]
    depth = np.ones((4, 4), dtype=np.float32)
    depth[:, :2] = 10.0

    left = np.zeros((4, 4), dtype=bool)
    left[:, :2] = True
    right = ~left
    segments = [
        Segment(segment_id=1, label="person", mask=left, score=0.9),
        Segment(segment_id=2, label="sky-other", mask=right, score=0.8),
    ]

    layers = build_layers(image, depth, segments)
    assert [layer.label for layer in layers] == ["person", "sky-other"]
    assert [layer.semantic_group for layer in layers] == ["people", "background"]

    reconstruction = composite_layers(layers)
    np.testing.assert_array_equal(reconstruction, image)
    metrics = reconstruction_metrics(image, reconstruction)
    assert metrics["mae"] == 0.0
    assert metrics["mse"] == 0.0
    assert metrics["psnr_db"] is None
    assert metrics["exact"] is True


def test_uncovered_pixels_become_background() -> None:
    image = np.full((3, 3, 3), 127, dtype=np.uint8)
    depth = np.arange(9, dtype=np.float32).reshape(3, 3)
    mask = np.zeros((3, 3), dtype=bool)
    mask[1, 1] = True

    layers = build_layers(
        image,
        depth,
        [Segment(segment_id=7, label="cat", mask=mask)],
    )
    assert len(layers) == 2
    assert any(layer.label == "uncovered background" for layer in layers)
    np.testing.assert_array_equal(composite_layers(layers), image)
