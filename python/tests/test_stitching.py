import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from pipeline.stitching import (
    StitchingError,
    _prompt_reference_index,
    _stitch_with_reference_selection,
    load_images,
    save_result,
    stitch_clean_scenes,
    stitch_images,
)
from scripts.validate import run_tv1_validation


ROOT = Path(__file__).resolve().parents[2] / "pictures"
INPUT = ROOT / "input"


def _read(paths: list[Path]) -> list[np.ndarray]:
    images = [cv2.imread(str(path), cv2.IMREAD_COLOR) for path in paths]
    assert all(image is not None for image in images)
    return images


def test_s04_panorama_aligns_using_ground_truth() -> None:
    scene = INPUT / "scenes" / "S04_thuyen_buom_ground_truth"
    images = _read([scene / "clean" / f"view{i}.jpg" for i in range(1, 4)])

    result = stitch_images(images)

    assert result.accepted
    assert result.panorama.shape[0] > images[0].shape[0]
    assert result.panorama.shape[1] > images[0].shape[1]
    assert np.count_nonzero(result.valid_mask) > images[0].shape[0] * images[0].shape[1]
    ground_truth = json.loads((scene / "homography_ground_truth.json").read_text(encoding="utf-8"))
    sample_points = np.float32([[[100, 100]], [[800, 200]], [[400, 600]]])
    for image_index in (1, 2):
        expected = np.asarray(
            ground_truth["views"][f"view{image_index + 1}"]["H_i_to_1"],
            dtype=np.float64,
        )
        actual = result.homographies[image_index]
        assert actual is not None
        expected_points = cv2.perspectiveTransform(sample_points, expected)
        actual_points = cv2.perspectiveTransform(sample_points, actual)
        mean_error = np.linalg.norm(expected_points - actual_points, axis=2).mean()
        assert mean_error < 5.0


@pytest.mark.parametrize(
    "scene_name",
    ["S01_nha_tho_toi", "S02_song_thanh_pho", "S03_cau_da_co", "S04_thuyen_buom_ground_truth"],
)
@pytest.mark.parametrize("degradation", ["clean", "noise", "blur", "jpeg", "uneven_light"])
def test_provided_scene_variants_stitch(scene_name: str, degradation: str) -> None:
    folder = INPUT / "scenes" / scene_name / degradation
    paths = sorted(folder.glob("view*.jpg"))
    if len(paths) < 2:
        pytest.skip(f"No multi-view files in {folder}")

    result = stitch_images(_read(paths))

    assert result.accepted, f"{scene_name}/{degradation}: {result.message}"
    assert result.status == "accepted"
    assert result.panorama.size > 0


def test_different_scenes_and_tiny_overlap_are_rejected() -> None:
    unrelated_paths = sorted((INPUT / "error_cases" / "E01_khac_canh").glob("img*.jpg"))
    unrelated_images = _read(unrelated_paths)
    unrelated_result = stitch_images(unrelated_images)
    assert not unrelated_result.accepted
    assert "inlier" in (unrelated_result.pairs[0].reason or "").casefold()
    assert np.array_equal(unrelated_result.panorama, unrelated_images[0])

    low_overlap_paths = sorted(
        (INPUT / "error_cases" / "E02_chong_lap_it").glob("img*.jpg")
    )
    low_overlap_images = _read(low_overlap_paths)
    low_overlap_result = stitch_images(low_overlap_images)
    assert not low_overlap_result.accepted
    assert low_overlap_result.pairs[0].inliers >= 12
    assert low_overlap_result.pairs[0].overlap_ratio is not None
    assert low_overlap_result.pairs[0].overlap_ratio < 0.10
    assert "chồng lấp quá nhỏ" in (low_overlap_result.pairs[0].reason or "")
    assert np.array_equal(low_overlap_result.panorama, low_overlap_images[0])


def test_single_image_skips_alignment_and_duplicate_pair_is_valid() -> None:
    image = _read([INPUT / "single" / "clean" / "building.jpg"])[0]
    single_result = stitch_images([image])
    assert single_result.accepted
    assert single_result.pairs == []
    assert np.array_equal(single_result.panorama, image)

    duplicate_images = _read(
        [
            INPUT / "error_cases" / "E07_hai_anh_giong_het" / "img1.jpg",
            INPUT / "error_cases" / "E07_hai_anh_giong_het" / "img2.jpg",
        ]
    )
    assert stitch_images(duplicate_images).accepted


@pytest.mark.parametrize(
    ("relative_path", "error_code"),
    [
        ("error_cases/E04_file_khong_phai_anh/khong_phai_anh.jpg", "unreadable_image"),
        ("error_cases/E05_anh_bi_hong/anh_bi_cat_cut.jpg", "unreadable_image"),
        ("error_cases/E06_anh_qua_nho/tiny_24x24.png", "image_too_small"),
        ("error_cases/E08_anh_xam/anh_xam_1kenh.png", "color_image_required"),
        ("error_cases/E08_anh_xam/anh_xam_jpeg.jpg", "color_image_required"),
    ],
)
def test_bad_files_are_rejected_with_actionable_errors(
    relative_path: str, error_code: str
) -> None:
    with pytest.raises(StitchingError) as error:
        load_images([INPUT / relative_path])
    assert error.value.code == error_code


def test_more_than_three_images_is_rejected() -> None:
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[:, :, 2] = 255
    with pytest.raises(StitchingError, match="1 đến 3 ảnh"):
        stitch_images([image, image, image, image])


def test_saved_result_contains_pipeline_and_visualization_outputs(tmp_path: Path) -> None:
    images = _read(
        [
            INPUT / "scenes" / "S01_nha_tho_toi" / "clean" / "view1.jpg",
            INPUT / "scenes" / "S01_nha_tho_toi" / "clean" / "view2.jpg",
        ]
    )
    result = stitch_images(images)
    summary = save_result(result, tmp_path)

    assert summary.is_file()
    assert json.loads(summary.read_text(encoding="utf-8"))["status"] == "accepted"
    assert (tmp_path / "panorama.jpg").is_file()
    assert (tmp_path / "warp_overlay.jpg").is_file()
    assert (tmp_path / "valid_mask.png").is_file()
    pair_dir = tmp_path / "pair_2_vs_1"
    assert (pair_dir / "matches_before_filtering.jpg").is_file()
    assert (pair_dir / "matches_after_ratio_test.jpg").is_file()
    assert (pair_dir / "matches_inliers.jpg").is_file()


def test_clean_scenes_batch_saves_each_scene_separately(tmp_path: Path) -> None:
    results = stitch_clean_scenes(INPUT / "scenes", tmp_path)

    assert [scene_name for scene_name, _, _ in results] == [
        "S1",
        "S2",
        "S3",
        "S4",
    ]
    for scene_name, result, summary_path in results:
        scene_output = tmp_path / scene_name
        assert result.accepted, f"{scene_name}: {result.message}"
        assert summary_path == scene_output / "summary.json"
        assert (scene_output / "panorama.jpg").is_file()
        assert (scene_output / "warp_overlay.jpg").is_file()
        assert (scene_output / "valid_mask.png").is_file()


def test_reference_prompt_retries_invalid_choice_and_returns_selected_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answers = iter(["text", "0", "2"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))

    selected = _prompt_reference_index(
        [Path("view1.jpg"), Path("view2.jpg")], current_index=0
    )

    assert selected == 1


def test_reference_prompt_enter_keeps_current_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("builtins.input", lambda _: "")

    assert _prompt_reference_index([Path("view1.jpg"), Path("view2.jpg")], 1) is None


def test_rejected_stitch_retries_with_selected_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_paths = sorted((INPUT / "error_cases" / "E01_khac_canh").glob("img*.jpg"))
    images = _read(image_paths)

    def select_second_reference(paths: list[Path], current_index: int) -> int:
        assert len(paths) == 2
        assert current_index == 0
        return 1

    monkeypatch.setattr("pipeline.stitching._prompt_reference_index", select_second_reference)

    result = _stitch_with_reference_selection(
        images, image_paths, reference_index=0, interactive=True
    )

    assert not result.accepted
    assert result.reference_index == 1
    assert np.array_equal(result.panorama, images[1])


def test_tv1_validation_runner_saves_report_and_case_evidence(tmp_path: Path) -> None:
    report = run_tv1_validation(tmp_path)

    assert report["overall"] == "passed"
    cases = {case["test_id"]: case for case in report["cases"]}
    assert set(cases) == {"KT05", "KT06", "KT12"}
    assert all(case["passed"] for case in cases.values())
    assert (tmp_path / "report.json").is_file()
    assert (tmp_path / "KT05" / "summary.json").is_file()
    assert (tmp_path / "KT06" / "summary.json").is_file()
    assert (tmp_path / "KT12" / "anh_xam_1kenh.json").is_file()
    assert (tmp_path / "KT12" / "anh_xam_jpeg.json").is_file()
