"""Run TV1's assigned stitching error cases and save evidence for review."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # thư mục python/
from pipeline.stitching import (  # noqa: E402
    MIN_OVERLAP_RATIO,
    StitchingError,
    load_images,
    save_result,
    stitch_images,
)


ROOT = Path(__file__).resolve().parents[2] / "pictures"
ERROR_CASES = ROOT / "input" / "error_cases"
DEFAULT_OUTPUT = ROOT / "results" / "tv1_validation"


def _write_json(path: Path, data: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run_tv1_validation(
    output_dir: str | Path = DEFAULT_OUTPUT,
) -> dict[str, object]:
    """Run KT05, KT06, and KT12 and persist machine-readable evidence."""
    output_root = Path(output_dir)
    cases: list[dict[str, object]] = []

    for test_id, folder_name in (
        ("KT05", "E01_khac_canh"),
        ("KT06", "E02_chong_lap_it"),
    ):
        image_paths = sorted((ERROR_CASES / folder_name).glob("img*.jpg"))
        images, _ = load_images(image_paths)
        result = stitch_images(images)
        evidence_dir = output_root / test_id
        summary_path = save_result(result, evidence_dir)
        pair = result.pairs[0]
        reason = pair.reason or ""
        fallback_matches_reference = np.array_equal(
            result.panorama, images[result.reference_index]
        )

        if test_id == "KT05":
            passed = (
                not result.accepted
                and "inlier" in reason.casefold()
                and fallback_matches_reference
            )
            metrics: dict[str, object] = {
                "ratio_test_matches": pair.matches_after_ratio_test,
                "inliers": pair.inliers,
                "inlier_ratio": pair.inlier_ratio,
            }
            expected = "rejected, báo lý do ít inlier và giữ ảnh tham chiếu dự phòng"
        else:
            passed = (
                not result.accepted
                and pair.overlap_ratio is not None
                and pair.overlap_ratio < MIN_OVERLAP_RATIO
                and "chồng lấp quá nhỏ" in reason.casefold()
                and fallback_matches_reference
            )
            metrics = {
                "overlap_ratio": pair.overlap_ratio,
                "minimum_overlap_ratio": MIN_OVERLAP_RATIO,
                "inliers": pair.inliers,
            }
            expected = (
                "rejected, báo vùng chồng lấp thấp và giữ ảnh tham chiếu dự phòng"
            )

        cases.append(
            {
                "test_id": test_id,
                "passed": passed,
                "expected": expected,
                "actual_status": result.status,
                "message": result.message,
                "pair_reason": reason,
                "metrics": metrics,
                "evidence": str(summary_path),
            }
        )

    grayscale_files = (
        ERROR_CASES / "E08_anh_xam" / "anh_xam_1kenh.png",
        ERROR_CASES / "E08_anh_xam" / "anh_xam_jpeg.jpg",
    )
    grayscale_checks: list[dict[str, object]] = []
    for image_path in grayscale_files:
        try:
            load_images([image_path])
        except StitchingError as error:
            passed = error.code == "color_image_required"
            check = {
                "input": str(image_path),
                "passed": passed,
                "actual_status": "rejected",
                "error_code": error.code,
                "message": str(error),
                "next_step": "Chọn một ảnh màu hợp lệ rồi chạy lại.",
            }
        else:
            check = {
                "input": str(image_path),
                "passed": False,
                "actual_status": "accepted",
                "error_code": None,
                "message": "Ảnh xám không bị từ chối như mong đợi.",
                "next_step": "Kiểm tra lại bước xác thực ảnh màu.",
            }
        evidence_path = output_root / "KT12" / f"{image_path.stem}.json"
        _write_json(evidence_path, check)
        check["evidence"] = str(evidence_path)
        grayscale_checks.append(check)

    cases.append(
        {
            "test_id": "KT12",
            "passed": all(bool(check["passed"]) for check in grayscale_checks),
            "expected": "từ chối ảnh xám PNG/JPEG với mã color_image_required",
            "checks": grayscale_checks,
        }
    )

    report: dict[str, object] = {
        "owner": "TV1",
        "overall": "passed" if all(bool(case["passed"]) for case in cases) else "failed",
        "cases": cases,
    }
    _write_json(output_root / "report.json", report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        description="Chạy các ca stitching TV1: KT05, KT06 và KT12."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Thư mục lưu report và ảnh bằng chứng.",
    )
    args = parser.parse_args(argv)

    try:
        report = run_tv1_validation(args.output_dir)
    except StitchingError as error:
        print(f"Lỗi [{error.code}]: {error}", file=sys.stderr)
        return 2
    except OSError as error:
        print(f"Lỗi đọc/ghi bằng chứng: {error}", file=sys.stderr)
        return 2

    for case in report["cases"]:
        status = "PASS" if case["passed"] else "FAIL"
        print(f"{case['test_id']}: {status} — {case['expected']}")
        if "message" in case:
            print(f"  Thực tế: {case['message']}")
        if "checks" in case:
            for check in case["checks"]:
                print(f"  {Path(check['input']).name}: {check['message']}")
    print(f"Report: {args.output_dir / 'report.json'}")
    return 0 if report["overall"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
