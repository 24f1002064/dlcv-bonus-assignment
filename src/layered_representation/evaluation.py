"""Run the pipeline on an image folder and create evaluation reports."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from html import escape
import json
from pathlib import Path
import time
from typing import Iterable, Protocol

from PIL import Image

from .models import DEFAULT_DEPTH_MODEL, DEFAULT_SEGMENTATION_MODEL
from .pipeline import LayeredRepresentationPipeline, PipelineResult
from .semantics import safe_name


IMAGE_EXTENSIONS = frozenset(
    {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
)


class PipelineRunner(Protocol):
    """Define the pipeline interface used by the evaluator."""

    def run(
        self,
        image_path: Path | str,
        output_dir: Path | str,
    ) -> PipelineResult: ...


@dataclass
class EvaluationRecord:
    """One row in a batch evaluation report."""

    index: int
    source_image: str
    output_dir: str
    width: int | None
    height: int | None
    layer_count: int | None
    runtime_seconds: float
    mae: float | None
    mse: float | None
    psnr_db: float | None
    exact_reconstruction: bool | None
    status: str
    error: str = ""
    segmentation_quality: str = ""
    order_quality: str = ""
    editability: str = ""
    notes: str = ""


@dataclass
class BatchEvaluationResult:
    """Paths and counts from one batch evaluation."""

    output_dir: Path
    summary_json: Path
    summary_csv: Path
    report_html: Path
    image_count: int
    success_count: int
    failure_count: int


def find_images(
    input_dir: Path | str,
    *,
    recursive: bool = False,
    limit: int | None = None,
) -> list[Path]:
    """Return supported image files in a stable order."""

    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {input_dir}")
    iterator: Iterable[Path]
    iterator = input_dir.rglob("*") if recursive else input_dir.iterdir()
    images = sorted(
        (
            path
            for path in iterator
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.as_posix().lower(),
    )
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        images = images[:limit]
    return images


class BatchEvaluator:
    """Evaluate one pipeline instance on multiple images."""

    def __init__(self, pipeline: PipelineRunner) -> None:
        self.pipeline = pipeline

    def run(
        self,
        input_dir: Path | str,
        output_dir: Path | str,
        *,
        recursive: bool = False,
        limit: int | None = None,
    ) -> BatchEvaluationResult:
        """Process an image folder and write summary reports."""

        input_dir = Path(input_dir).resolve()
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        image_paths = find_images(input_dir, recursive=recursive, limit=limit)
        if not image_paths:
            raise ValueError(f"No supported images found in {input_dir}")

        records: list[EvaluationRecord] = []
        for index, image_path in enumerate(image_paths):
            records.append(self._evaluate_image(index, image_path, output_dir))

        summary_json = output_dir / "summary.json"
        summary_csv = output_dir / "summary.csv"
        report_html = output_dir / "report.html"
        _write_json(summary_json, input_dir, records)
        _write_csv(summary_csv, records)
        _write_html(report_html, input_dir, records)

        success_count = sum(record.status == "ok" for record in records)
        return BatchEvaluationResult(
            output_dir=output_dir,
            summary_json=summary_json,
            summary_csv=summary_csv,
            report_html=report_html,
            image_count=len(records),
            success_count=success_count,
            failure_count=len(records) - success_count,
        )

    def _evaluate_image(
        self,
        index: int,
        image_path: Path,
        output_dir: Path,
    ) -> EvaluationRecord:
        item_dir = output_dir / f"{index:04d}_{safe_name(image_path.stem)}"
        started = time.perf_counter()
        width: int | None = None
        height: int | None = None
        try:
            item_dir.mkdir(parents=True, exist_ok=True)
            with Image.open(image_path) as source:
                width, height = source.size
                source.convert("RGB").save(item_dir / "source.png")

            result = self.pipeline.run(image_path, item_dir)
            runtime = time.perf_counter() - started
            return _success_record(index, image_path, result, width, height, runtime)
        except Exception as error:  # The batch must record one failure and continue.
            runtime = time.perf_counter() - started
            return EvaluationRecord(
                index=index,
                source_image=str(image_path),
                output_dir=str(item_dir),
                width=width,
                height=height,
                layer_count=None,
                runtime_seconds=round(runtime, 4),
                mae=None,
                mse=None,
                psnr_db=None,
                exact_reconstruction=None,
                status="error",
                error=f"{type(error).__name__}: {error}",
            )


def _success_record(
    index: int,
    image_path: Path,
    result: PipelineResult,
    width: int,
    height: int,
    runtime: float,
) -> EvaluationRecord:
    metrics = result.metrics
    return EvaluationRecord(
        index=index,
        source_image=str(image_path),
        output_dir=str(result.output_dir.resolve()),
        width=width,
        height=height,
        layer_count=result.layer_count,
        runtime_seconds=round(runtime, 4),
        mae=_optional_float(metrics.get("mae")),
        mse=_optional_float(metrics.get("mse")),
        psnr_db=_optional_float(metrics.get("psnr_db")),
        exact_reconstruction=bool(metrics.get("exact")),
        status="ok",
    )


def _optional_float(value: object) -> float | None:
    return None if value is None else float(value)


def _write_json(path: Path, input_dir: Path, records: list[EvaluationRecord]) -> None:
    successful = [record for record in records if record.status == "ok"]
    payload = {
        "input_dir": str(input_dir),
        "image_count": len(records),
        "success_count": len(successful),
        "failure_count": len(records) - len(successful),
        "mean_runtime_seconds": (
            round(sum(record.runtime_seconds for record in successful) / len(successful), 4)
            if successful
            else None
        ),
        "records": [asdict(record) for record in records],
    }
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def _write_csv(path: Path, records: list[EvaluationRecord]) -> None:
    fieldnames = list(EvaluationRecord.__dataclass_fields__)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(asdict(record) for record in records)


def _relative_asset(report_path: Path, record: EvaluationRecord, name: str) -> str:
    item_dir = Path(record.output_dir)
    try:
        relative = item_dir.relative_to(report_path.parent)
    except ValueError:
        return ""
    return (relative / name).as_posix()


def _write_html(path: Path, input_dir: Path, records: list[EvaluationRecord]) -> None:
    cards = "\n".join(_record_card(path, record) for record in records)
    success_count = sum(record.status == "ok" for record in records)
    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Layered representation evaluation</title>
  <style>
    :root {{ color-scheme: light dark; font-family: system-ui, sans-serif; }}
    body {{ margin: 0 auto; max-width: 1500px; padding: 24px; }}
    .summary {{ display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 24px; }}
    .metric {{ border: 1px solid #8886; border-radius: 8px; padding: 10px 14px; }}
    .card {{ border: 1px solid #8886; border-radius: 12px; margin: 20px 0; padding: 16px; }}
    .images {{ display: grid; gap: 12px; grid-template-columns: repeat(4, minmax(0, 1fr)); }}
    figure {{ margin: 0; }}
    img {{ background: #222; height: 240px; object-fit: contain; width: 100%; }}
    figcaption {{ font-size: 0.85rem; margin-top: 5px; }}
    table {{ border-collapse: collapse; margin-top: 14px; width: 100%; }}
    td, th {{ border: 1px solid #8886; padding: 7px; text-align: left; }}
    .error {{ color: #d33; white-space: pre-wrap; }}
    @media (max-width: 900px) {{ .images {{ grid-template-columns: repeat(2, 1fr); }} }}
  </style>
</head>
<body>
  <h1>Layered representation evaluation</h1>
  <p>Input directory: <code>{escape(str(input_dir))}</code></p>
  <div class="summary">
    <div class="metric"><strong>{len(records)}</strong><br>images</div>
    <div class="metric"><strong>{success_count}</strong><br>successful</div>
    <div class="metric"><strong>{len(records) - success_count}</strong><br>failed</div>
  </div>
  {cards}
</body>
</html>
"""
    path.write_text(document)


def _record_card(report_path: Path, record: EvaluationRecord) -> str:
    title = escape(Path(record.source_image).name)
    if record.status != "ok":
        return f"""<section class="card">
  <h2>{record.index:04d}: {title}</h2>
  <p class="error">{escape(record.error)}</p>
</section>"""

    figures = []
    for filename, label in (
        ("source.png", "Source"),
        ("segmentation.png", "Segmentation"),
        ("depth.png", "Depth"),
        ("reconstruction.png", "Reconstruction"),
    ):
        source = escape(_relative_asset(report_path, record, filename))
        figures.append(
            f'<figure><img src="{source}" alt="{label}"><figcaption>{label}</figcaption></figure>'
        )
    return f"""<section class="card">
  <h2>{record.index:04d}: {title}</h2>
  <div class="images">{"".join(figures)}</div>
  <table>
    <tr><th>Size</th><th>Layers</th><th>Runtime</th><th>Exact reconstruction</th></tr>
    <tr><td>{record.width} × {record.height}</td><td>{record.layer_count}</td><td>{record.runtime_seconds:.2f} s</td><td>{record.exact_reconstruction}</td></tr>
  </table>
  <p>Manual review: segmentation ___ / 5 · order ___ / 5 · editability ___ / 5</p>
</section>"""


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""

    parser = argparse.ArgumentParser(
        description="Evaluate the layered representation pipeline on an image folder."
    )
    parser.add_argument("input_dir", type=Path, help="Directory with input images")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/batch-evaluation"),
        help="Report output directory",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda", "mps"),
        help="Inference device",
    )
    parser.add_argument("--recursive", action="store_true", help="Search nested directories")
    parser.add_argument("--limit", type=int, help="Process at most this many images")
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
    """Run the batch evaluation command."""

    args = build_parser().parse_args()
    pipeline = LayeredRepresentationPipeline(
        segmentation_model=args.segmentation_model,
        depth_model=args.depth_model,
        device=args.device,
        local_files_only=args.local_files_only,
    )
    result = BatchEvaluator(pipeline).run(
        args.input_dir,
        args.output,
        recursive=args.recursive,
        limit=args.limit,
    )
    print(
        f"Processed {result.image_count} images: "
        f"{result.success_count} successful, {result.failure_count} failed."
    )
    print(f"HTML report: {result.report_html}")
    print(f"CSV review sheet: {result.summary_csv}")


if __name__ == "__main__":
    main()
