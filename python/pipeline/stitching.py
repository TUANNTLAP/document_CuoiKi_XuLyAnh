"""Feature-based alignment and panorama stitching for the project pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

PICTURES = Path(__file__).resolve().parents[2] / "pictures"  # dữ liệu: input/, results/


MAX_IMAGES = 3
MIN_IMAGE_SIDE = 32
MIN_COLOR_FRACTION = 0.05
RATIO_TEST_THRESHOLD = 0.75
RANSAC_REPROJECTION_THRESHOLD = 4.0
MIN_INLIERS = 12
MIN_INLIER_RATIO = 0.20
MIN_OVERLAP_RATIO = 0.10
MAX_CANVAS_SIDE_FACTOR = 4.0
MAX_CANVAS_PIXELS = 80_000_000
MAX_VISUALIZED_MATCHES = 1_000
CLEAN_SCENES = (
    ("S1", "S01_nha_tho_toi"),
    ("S2", "S02_song_thanh_pho"),
    ("S3", "S03_cau_da_co"),
    ("S4", "S04_thuyen_buom_ground_truth"),
)


class StitchingError(ValueError):
    """An input or configuration error that should be shown to the user."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class PairDiagnostics:
    source_index: int
    reference_index: int
    reference_keypoints: int
    source_keypoints: int
    matches_before_filtering: int
    matches_after_ratio_test: int
    inliers: int
    inlier_ratio: float
    overlap_ratio: float | None
    accepted: bool
    reason: str | None
    homography: np.ndarray | None = field(repr=False)
    visualizations: dict[str, np.ndarray] = field(repr=False)

    def to_dict(self) -> dict[str, object]:
        return {
            "source_index": self.source_index,
            "reference_index": self.reference_index,
            "reference_keypoints": self.reference_keypoints,
            "source_keypoints": self.source_keypoints,
            "matches_before_filtering": self.matches_before_filtering,
            "matches_after_ratio_test": self.matches_after_ratio_test,
            "inliers": self.inliers,
            "inlier_ratio": self.inlier_ratio,
            "overlap_ratio": self.overlap_ratio,
            "accepted": self.accepted,
            "reason": self.reason,
            "homography_source_to_reference": (
                self.homography.tolist() if self.homography is not None else None
            ),
        }


@dataclass
class StitchResult:
    accepted: bool
    status: str
    message: str
    reference_index: int
    panorama: np.ndarray
    valid_mask: np.ndarray
    homographies: list[np.ndarray | None]
    pairs: list[PairDiagnostics]
    warp_overlay: np.ndarray

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "accepted": self.accepted,
            "message": self.message,
            "reference_index": self.reference_index,
            "homographies_source_to_reference": [
                homography.tolist() if homography is not None else None
                for homography in self.homographies
            ],
            "pairs": [pair.to_dict() for pair in self.pairs],
        }


def _validate_image(image: np.ndarray, index: int) -> None:
    if not isinstance(image, np.ndarray):
        raise StitchingError("invalid_image", f"Ảnh {index + 1} không phải dữ liệu ảnh hợp lệ.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise StitchingError(
            "color_image_required",
            f"Ảnh {index + 1} phải là ảnh màu 3 kênh BGR; ảnh xám/ảnh có alpha không được hỗ trợ.",
        )
    height, width = image.shape[:2]
    if height < MIN_IMAGE_SIDE or width < MIN_IMAGE_SIDE:
        raise StitchingError(
            "image_too_small",
            f"Ảnh {index + 1} quá nhỏ ({width}x{height}); mỗi chiều cần ít nhất {MIN_IMAGE_SIDE}px.",
        )
    if image.dtype != np.uint8:
        raise StitchingError("invalid_image_dtype", f"Ảnh {index + 1} phải có kiểu uint8.")

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.hypot(lab[:, :, 1] - 128, lab[:, :, 2] - 128)
    color_fraction = float(np.mean(chroma > 8))
    if color_fraction < MIN_COLOR_FRACTION:
        raise StitchingError(
            "color_image_required",
            f"Ảnh {index + 1} xám hoặc gần như xám (pixel có màu {color_fraction:.1%}); "
            "ứng dụng chỉ nhận ảnh màu.",
        )


def load_images(paths: Sequence[str | Path]) -> tuple[list[np.ndarray], list[Path]]:
    """Read and validate one to three color images from disk."""
    if not 1 <= len(paths) <= MAX_IMAGES:
        raise StitchingError(
            "invalid_image_count",
            f"Cần tải từ 1 đến {MAX_IMAGES} ảnh; đã nhận {len(paths)} ảnh.",
        )

    images: list[np.ndarray] = []
    resolved_paths = [Path(path) for path in paths]
    for index, path in enumerate(resolved_paths):
        if path.suffix.lower() in {".jpg", ".jpeg"}:
            _validate_jpeg_integrity(path, index)
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise StitchingError(
                "unreadable_image",
                f"Không đọc được ảnh {path}; hãy kiểm tra định dạng và tình trạng tệp.",
            )
        _validate_image(image, index)
        images.append(image)
    return images, resolved_paths


def _validate_jpeg_integrity(path: Path, index: int) -> None:
    data = path.read_bytes()
    if (
        len(data) < 4
        or not data.startswith(b"\xff\xd8")
        or not data.rstrip(b"\r\n\t ").endswith(b"\xff\xd9")
    ):
        raise StitchingError(
            "unreadable_image",
            f"Tệp ảnh {index + 1} có vẻ bị hỏng hoặc bị cắt cụt (JPEG thiếu marker đầu/cuối).",
        )


def _empty_visualization(
    reference: np.ndarray,
    source: np.ndarray,
    reference_keypoints: Sequence[cv2.KeyPoint],
    source_keypoints: Sequence[cv2.KeyPoint],
    matches: Sequence[cv2.DMatch],
) -> np.ndarray:
    shown_matches = sorted(matches, key=lambda match: match.distance)[:MAX_VISUALIZED_MATCHES]
    return cv2.drawMatches(
        reference,
        list(reference_keypoints),
        source,
        list(source_keypoints),
        list(shown_matches),
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )


def _estimate_pair(
    reference: np.ndarray,
    source: np.ndarray,
    reference_index: int,
    source_index: int,
    detector: cv2.SIFT,
) -> PairDiagnostics:
    reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    source_gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    reference_keypoints, reference_descriptors = detector.detectAndCompute(reference_gray, None)
    source_keypoints, source_descriptors = detector.detectAndCompute(source_gray, None)
    reference_keypoints = reference_keypoints or []
    source_keypoints = source_keypoints or []

    raw_matches: list[cv2.DMatch] = []
    ratio_matches: list[cv2.DMatch] = []
    if reference_descriptors is not None and source_descriptors is not None:
        neighbors = cv2.BFMatcher(cv2.NORM_L2).knnMatch(
            reference_descriptors, source_descriptors, k=2
        )
        for pair in neighbors:
            if pair:
                raw_matches.append(pair[0])
            if len(pair) == 2 and pair[0].distance < RATIO_TEST_THRESHOLD * pair[1].distance:
                ratio_matches.append(pair[0])

    before_visualization = _empty_visualization(
        reference, source, reference_keypoints, source_keypoints, raw_matches
    )
    ratio_visualization = _empty_visualization(
        reference, source, reference_keypoints, source_keypoints, ratio_matches
    )

    homography: np.ndarray | None = None
    inlier_matches: list[cv2.DMatch] = []
    reason: str | None = None
    overlap_ratio: float | None = None
    inlier_ratio = 0.0
    if len(ratio_matches) < MIN_INLIERS:
        reason = (
            f"Không đủ điểm tương đồng sau ratio test "
            f"({len(ratio_matches)}; cần ít nhất {MIN_INLIERS})."
        )
    else:
        source_points = np.float32(
            [source_keypoints[match.trainIdx].pt for match in ratio_matches]
        ).reshape(-1, 1, 2)
        reference_points = np.float32(
            [reference_keypoints[match.queryIdx].pt for match in ratio_matches]
        ).reshape(-1, 1, 2)
        homography, inlier_mask = cv2.findHomography(
            source_points,
            reference_points,
            cv2.RANSAC,
            RANSAC_REPROJECTION_THRESHOLD,
            maxIters=5_000,
            confidence=0.995,
        )
        if homography is None or inlier_mask is None:
            homography = None
            reason = "Không ước lượng được homography ổn định bằng RANSAC."
        else:
            homography = homography.astype(np.float64)
            if abs(homography[2, 2]) > 1e-12:
                homography /= homography[2, 2]
            inlier_matches = [
                match
                for match, is_inlier in zip(ratio_matches, inlier_mask.ravel())
                if is_inlier
            ]
            inlier_ratio = len(inlier_matches) / len(ratio_matches)
            if not np.isfinite(homography).all() or abs(np.linalg.det(homography)) < 1e-12:
                reason = "Homography suy biến hoặc chứa giá trị không hợp lệ."
                homography = None
            elif len(inlier_matches) < MIN_INLIERS or inlier_ratio < MIN_INLIER_RATIO:
                reason = (
                    f"Quá ít điểm inlier ({len(inlier_matches)}/{len(ratio_matches)}, "
                    f"{inlier_ratio:.1%})."
                )
            else:
                overlap_ratio, geometry_error = _measure_overlap(reference, source, homography)
                if geometry_error:
                    reason = geometry_error
                elif overlap_ratio is not None and overlap_ratio < MIN_OVERLAP_RATIO:
                    reason = (
                        f"Vùng chồng lấp quá nhỏ ({overlap_ratio:.1%}; "
                        f"cần ít nhất {MIN_OVERLAP_RATIO:.0%})."
                    )

    inlier_visualization = _empty_visualization(
        reference, source, reference_keypoints, source_keypoints, inlier_matches
    )
    return PairDiagnostics(
        source_index=source_index,
        reference_index=reference_index,
        reference_keypoints=len(reference_keypoints),
        source_keypoints=len(source_keypoints),
        matches_before_filtering=len(raw_matches),
        matches_after_ratio_test=len(ratio_matches),
        inliers=len(inlier_matches),
        inlier_ratio=inlier_ratio,
        overlap_ratio=overlap_ratio,
        accepted=reason is None,
        reason=reason,
        homography=homography,
        visualizations={
            "matches_before_filtering": before_visualization,
            "matches_after_ratio_test": ratio_visualization,
            "matches_inliers": inlier_visualization,
        },
    )


def _measure_overlap(
    reference: np.ndarray, source: np.ndarray, homography: np.ndarray
) -> tuple[float | None, str | None]:
    reference_height, reference_width = reference.shape[:2]
    source_height, source_width = source.shape[:2]
    source_corners = np.float32(
        [
            [0, 0],
            [source_width - 1, 0],
            [source_width - 1, source_height - 1],
            [0, source_height - 1],
        ]
    ).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(source_corners, homography).reshape(-1, 2)
    if not np.isfinite(projected).all():
        return None, "Homography chiếu ảnh ra tọa độ không hữu hạn."
    projected_polygon = projected.astype(np.float32)
    reference_polygon = np.float32(
        [
            [0, 0],
            [reference_width - 1, 0],
            [reference_width - 1, reference_height - 1],
            [0, reference_height - 1],
        ]
    )
    projected_area = abs(cv2.contourArea(projected_polygon))
    reference_area = float(reference_width * reference_height)
    if (
        projected_area <= 1
        or not cv2.isContourConvex(projected_polygon)
        or np.max(np.abs(projected_polygon))
        > max(reference_width, reference_height) * MAX_CANVAS_SIDE_FACTOR
    ):
        return None, "Homography suy biến hoặc tạo khung ảnh bất hợp lý."
    intersection_area, _ = cv2.intersectConvexConvex(reference_polygon, projected_polygon)
    overlap_ratio = float(intersection_area) / min(reference_area, projected_area)
    return overlap_ratio, None


def _canvas_geometry(
    images: Sequence[np.ndarray], homographies: Sequence[np.ndarray]
) -> tuple[np.ndarray, tuple[int, int]]:
    points: list[np.ndarray] = []
    for image, homography in zip(images, homographies):
        height, width = image.shape[:2]
        corners = np.float32(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
        ).reshape(-1, 1, 2)
        points.append(cv2.perspectiveTransform(corners, homography).reshape(-1, 2))
    all_points = np.concatenate(points, axis=0)
    if not np.isfinite(all_points).all():
        raise StitchingError("invalid_homography", "Homography tạo ra tọa độ ảnh không hợp lệ.")

    minimum = np.floor(all_points.min(axis=0)).astype(np.int64)
    maximum = np.ceil(all_points.max(axis=0)).astype(np.int64)
    width, height = (maximum - minimum + 1).tolist()
    max_source_side = max(max(image.shape[:2]) for image in images)
    if (
        width <= 0
        or height <= 0
        or max(width, height) > max_source_side * MAX_CANVAS_SIDE_FACTOR
        or width * height > MAX_CANVAS_PIXELS
    ):
        raise StitchingError(
            "panorama_too_large",
            "Phép biến đổi tạo ảnh ghép quá lớn; hãy kiểm tra các ảnh và ảnh tham chiếu.",
        )
    translation = np.array(
        [[1.0, 0.0, -minimum[0]], [0.0, 1.0, -minimum[1]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return translation, (int(width), int(height))


def _merge_images(
    images: Sequence[np.ndarray], homographies: Sequence[np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    translation, canvas_size = _canvas_geometry(images, homographies)
    warped_images: list[np.ndarray] = []
    warped_masks: list[np.ndarray] = []
    for image, homography in zip(images, homographies):
        transform = translation @ homography
        warped_images.append(
            cv2.warpPerspective(image, transform, canvas_size, flags=cv2.INTER_LINEAR)
        )
        source_mask = np.full(image.shape[:2], 255, dtype=np.uint8)
        warped_masks.append(
            cv2.warpPerspective(
                source_mask, transform, canvas_size, flags=cv2.INTER_NEAREST
            )
        )

    valid_mask = np.maximum.reduce(warped_masks)
    weighted_sum = np.zeros_like(warped_images[0], dtype=np.float32)
    weight_sum = np.zeros(valid_mask.shape, dtype=np.float32)
    overlay = np.zeros_like(warped_images[0], dtype=np.float32)
    overlay_count = np.zeros(valid_mask.shape, dtype=np.float32)
    for image, mask in zip(warped_images, warped_masks):
        binary_mask = (mask > 0).astype(np.uint8)
        weights = cv2.distanceTransform(binary_mask, cv2.DIST_L2, 3)
        weights = np.maximum(weights, 1.0) * binary_mask
        weighted_sum += image.astype(np.float32) * weights[:, :, None]
        weight_sum += weights
        overlay += image.astype(np.float32) * binary_mask[:, :, None]
        overlay_count += binary_mask

    panorama = np.zeros_like(warped_images[0])
    valid = weight_sum > 0
    panorama[valid] = np.clip(
        weighted_sum[valid] / weight_sum[valid, None], 0, 255
    ).astype(np.uint8)
    overlay[valid] = np.clip(overlay[valid] / overlay_count[valid, None], 0, 255)
    overlay_image = overlay.astype(np.uint8)

    nonzero = cv2.findNonZero(valid_mask)
    if nonzero is not None:
        x, y, width, height = cv2.boundingRect(nonzero)
        crop = np.s_[y : y + height, x : x + width]
        panorama = panorama[crop]
        valid_mask = valid_mask[crop]
        overlay_image = overlay_image[crop]
    return panorama, valid_mask, overlay_image


def stitch_images(
    images: Sequence[np.ndarray], reference_index: int = 0
) -> StitchResult:
    """Align up to three BGR images to a reference and blend them into one panorama."""
    if not 1 <= len(images) <= MAX_IMAGES:
        raise StitchingError(
            "invalid_image_count",
            f"Cần tải từ 1 đến {MAX_IMAGES} ảnh; đã nhận {len(images)} ảnh.",
        )
    for index, image in enumerate(images):
        _validate_image(image, index)
    if not 0 <= reference_index < len(images):
        raise StitchingError(
            "invalid_reference_index",
            f"Ảnh tham chiếu phải nằm trong khoảng 1 đến {len(images)}.",
        )

    reference = images[reference_index]
    identity = np.eye(3, dtype=np.float64)
    if len(images) == 1:
        mask = np.full(reference.shape[:2], 255, dtype=np.uint8)
        return StitchResult(
            accepted=True,
            status="accepted",
            message="Chỉ có một ảnh; bỏ qua căn chỉnh và chuyển ảnh tham chiếu sang bước kế tiếp.",
            reference_index=reference_index,
            panorama=reference.copy(),
            valid_mask=mask,
            homographies=[identity],
            pairs=[],
            warp_overlay=reference.copy(),
        )

    detector = cv2.SIFT_create(nfeatures=5_000)
    pairs: list[PairDiagnostics] = []
    homographies: list[np.ndarray | None] = [None] * len(images)
    homographies[reference_index] = identity
    for source_index, source in enumerate(images):
        if source_index == reference_index:
            continue
        pair = _estimate_pair(
            reference, source, reference_index, source_index, detector
        )
        pairs.append(pair)
        if pair.accepted:
            homographies[source_index] = pair.homography

    failures = [pair for pair in pairs if not pair.accepted]
    if failures:
        reasons = "; ".join(
            f"Ảnh {pair.source_index + 1}: {pair.reason}" for pair in failures
        )
        return StitchResult(
            accepted=False,
            status="rejected",
            message=f"Không thể ghép tin cậy. {reasons} Chọn chỉ ảnh tham chiếu để tiếp tục.",
            reference_index=reference_index,
            panorama=reference.copy(),
            valid_mask=np.full(reference.shape[:2], 255, dtype=np.uint8),
            homographies=homographies,
            pairs=pairs,
            warp_overlay=reference.copy(),
        )

    complete_homographies = [
        homography for homography in homographies if homography is not None
    ]
    panorama, valid_mask, warp_overlay = _merge_images(images, complete_homographies)
    return StitchResult(
        accepted=True,
        status="accepted",
        message="Đã căn chỉnh các ảnh vào hệ tọa độ ảnh tham chiếu và hợp nhất thành công.",
        reference_index=reference_index,
        panorama=panorama,
        valid_mask=valid_mask,
        homographies=homographies,
        pairs=pairs,
        warp_overlay=warp_overlay,
    )


def _write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Không thể ghi ảnh kết quả: {path}")


def save_result(result: StitchResult, output_dir: str | Path) -> Path:
    """Persist the panorama, valid-pixel mask, and per-pair diagnostic images."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _write_image(output / "panorama.jpg", result.panorama)
    _write_image(output / "warp_overlay.jpg", result.warp_overlay)
    _write_image(output / "valid_mask.png", result.valid_mask)
    for pair in result.pairs:
        pair_dir = output / f"pair_{pair.source_index + 1}_vs_{pair.reference_index + 1}"
        for name, visualization in pair.visualizations.items():
            _write_image(pair_dir / f"{name}.jpg", visualization)
    summary_path = output / "summary.json"
    summary_path.write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary_path


def stitch_clean_scenes(
    scenes_dir: str | Path,
    output_dir: str | Path,
    reference_index: int = 0,
) -> list[tuple[str, StitchResult, Path]]:
    """Stitch every provided clean scene and save each result in its own folder."""
    scenes_root = Path(scenes_dir)
    output_root = Path(output_dir)
    results: list[tuple[str, StitchResult, Path]] = []
    for output_name, scene_name in CLEAN_SCENES:
        image_paths = sorted(
            (scenes_root / scene_name / "clean").glob("view*.jpg")
        )
        if not 2 <= len(image_paths) <= MAX_IMAGES:
            raise StitchingError(
                "invalid_clean_scene",
                f"Cảnh {output_name} cần từ 2 đến {MAX_IMAGES} ảnh clean; "
                f"tìm thấy {len(image_paths)} ảnh trong "
                f"{scenes_root / scene_name / 'clean'}.",
            )
        images, _ = load_images(image_paths)
        result = stitch_images(images, reference_index=reference_index)
        summary_path = save_result(result, output_root / output_name)
        results.append((output_name, result, summary_path))
    return results


def _prompt_reference_index(
    image_paths: Sequence[str | Path], current_index: int
) -> int | None:
    print("Ghép bị từ chối. Chọn ảnh tham chiếu để thử ghép lại:")
    for index, path in enumerate(image_paths):
        current = " (đang chọn)" if index == current_index else ""
        print(f"  {index + 1}: {path}{current}")
    print("Nhấn Enter để giữ ảnh tham chiếu hiện tại và dùng ảnh đó làm dự phòng.")

    while True:
        try:
            answer = input(f"Chọn ảnh tham chiếu [1-{len(image_paths)}]: ").strip()
        except EOFError:
            print("Không nhận được lựa chọn; giữ ảnh tham chiếu hiện tại.")
            return None
        if not answer:
            return None
        try:
            selected = int(answer)
        except ValueError:
            print("Vui lòng nhập số thứ tự ảnh.")
            continue
        if 1 <= selected <= len(image_paths):
            return selected - 1
        print(f"Số thứ tự phải nằm trong khoảng 1 đến {len(image_paths)}.")


def _stitch_with_reference_selection(
    images: Sequence[np.ndarray],
    image_paths: Sequence[str | Path],
    reference_index: int,
    interactive: bool,
) -> StitchResult:
    result = stitch_images(images, reference_index=reference_index)
    if result.accepted or len(images) < 2 or not interactive:
        return result

    selected_reference = _prompt_reference_index(image_paths, result.reference_index)
    if selected_reference is not None and selected_reference != result.reference_index:
        print("Đang thử ghép lại với ảnh tham chiếu mới.")
        result = stitch_images(images, reference_index=selected_reference)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        description="Căn chỉnh và hợp nhất ảnh màu cùng cảnh."
    )
    parser.add_argument(
        "images", nargs="*", help="Đường dẫn ảnh đầu vào (1–3 ảnh)."
    )
    parser.add_argument(
        "--all-clean",
        action="store_true",
        help="Ghép lần lượt bộ ảnh clean của S1–S4.",
    )
    parser.add_argument(
        "--reference",
        type=int,
        default=1,
        help="Số thứ tự ảnh tham chiếu, bắt đầu từ 1 (mặc định: 1).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PICTURES / "results" / "stitching",
        help="Thư mục lưu ảnh ghép và các hình chẩn đoán.",
    )
    args = parser.parse_args(argv)

    if args.all_clean and args.images:
        parser.error("Không truyền đường dẫn ảnh riêng khi dùng --all-clean.")
    if not args.all_clean and not args.images:
        parser.error("Cần truyền ảnh đầu vào hoặc dùng --all-clean.")

    if args.all_clean:
        try:
            batch_results = stitch_clean_scenes(
                PICTURES / "input" / "scenes",
                args.output_dir,
                reference_index=args.reference - 1,
            )
        except StitchingError as error:
            print(f"Lỗi [{error.code}]: {error}", file=sys.stderr)
            return 2
        except OSError as error:
            print(f"Lỗi ghi kết quả: {error}", file=sys.stderr)
            return 2

        for scene_name, result, summary_path in batch_results:
            print(f"{scene_name}: {result.status} — {result.message}")
            print(f"  Ảnh ghép: {summary_path.parent / 'panorama.jpg'}")
            print(f"  Chẩn đoán: {summary_path}")
        return 0 if all(result.accepted for _, result, _ in batch_results) else 1

    try:
        images, image_paths = load_images(args.images)
        interactive = sys.stdin.isatty()
        result = _stitch_with_reference_selection(
            images,
            image_paths,
            args.reference - 1,
            interactive=interactive,
        )
        if not result.accepted and len(images) > 1 and not interactive:
            print(
                "Có thể chạy lại với --reference N để chọn ảnh tham chiếu khác.",
                file=sys.stderr,
            )
        summary_path = save_result(result, args.output_dir)
    except StitchingError as error:
        print(f"Lỗi [{error.code}]: {error}", file=sys.stderr)
        return 2
    except OSError as error:
        print(f"Lỗi ghi kết quả: {error}", file=sys.stderr)
        return 2

    print(f"Trạng thái: {result.status}")
    print(result.message)
    print(f"Ảnh ghép / ảnh tham chiếu: {args.output_dir / 'panorama.jpg'}")
    print(f"Chẩn đoán: {summary_path}")
    return 0 if result.accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
