from pathlib import Path

from PIL import Image

from layered_representation.evaluation import BatchEvaluator, find_images
from layered_representation.pipeline import PipelineResult


class FakePipeline:
    def run(self, image_path: Path, output_dir: Path) -> PipelineResult:
        output_dir.mkdir(parents=True, exist_ok=True)
        source = Image.open(image_path).convert("RGB")
        source.save(output_dir / "segmentation.png")
        source.convert("L").save(output_dir / "depth.png")
        source.save(output_dir / "reconstruction.png")
        (output_dir / "manifest.json").write_text("{}\n")
        return PipelineResult(
            output_dir=output_dir,
            manifest_path=output_dir / "manifest.json",
            layer_count=3,
            metrics={"mae": 0.0, "mse": 0.0, "psnr_db": None, "exact": True},
        )


def _make_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 6), color).save(path)


def test_find_images_is_stable_and_supports_recursion(tmp_path: Path) -> None:
    _make_image(tmp_path / "b.PNG", (0, 0, 0))
    _make_image(tmp_path / "a.jpg", (255, 255, 255))
    _make_image(tmp_path / "nested" / "c.webp", (127, 127, 127))
    (tmp_path / "notes.txt").write_text("not an image")

    assert [path.name for path in find_images(tmp_path)] == ["a.jpg", "b.PNG"]
    assert [path.name for path in find_images(tmp_path, recursive=True)] == [
        "a.jpg",
        "b.PNG",
        "c.webp",
    ]


def test_batch_evaluator_writes_all_reports(tmp_path: Path) -> None:
    input_dir = tmp_path / "inputs"
    output_dir = tmp_path / "report"
    _make_image(input_dir / "first.jpg", (255, 0, 0))
    _make_image(input_dir / "second.png", (0, 0, 255))

    result = BatchEvaluator(FakePipeline()).run(input_dir, output_dir)

    assert result.image_count == 2
    assert result.success_count == 2
    assert result.failure_count == 0
    assert result.summary_json.exists()
    assert result.summary_csv.exists()
    assert result.report_html.exists()
    assert "first.jpg" in result.report_html.read_text()
    assert (output_dir / "0000_first" / "source.png").exists()


def test_batch_evaluator_records_one_failure_and_continues(tmp_path: Path) -> None:
    input_dir = tmp_path / "inputs"
    output_dir = tmp_path / "report"
    input_dir.mkdir()
    (input_dir / "bad.jpg").write_text("not an image")
    _make_image(input_dir / "good.jpg", (0, 255, 0))

    result = BatchEvaluator(FakePipeline()).run(input_dir, output_dir)

    assert result.image_count == 2
    assert result.success_count == 1
    assert result.failure_count == 1
    assert "UnidentifiedImageError" in result.report_html.read_text()
    assert (output_dir / "0001_good" / "reconstruction.png").exists()
