"""Tạo kết quả minh hoạ từng bước (mã 38, TV2): chạy ĐÚNG các hàm của pipeline trên 3 bộ ảnh mẫu
(1 ảnh, 2 ảnh, 3 ảnh) và lưu ảnh trung gian + ảnh tổng hợp vào pictures/results/showcase/<bộ>/.

    python python\\scripts\\make_showcase.py            # cả 3 bộ (~3 phút trên CPU)
    python python\\scripts\\make_showcase.py coffee     # chỉ một bộ: coffee | S03 | S02

Bước 1–3 chạy bằng module trong python/pipeline/ (giống hệt web app). Bước 4 không chạy ở đây để không
thêm ảnh vào thư viện tìm kiếm của người dùng; kết quả bước 4 xem pictures/results/retrieval/report.md.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import depth, restoration  # noqa: E402
from pipeline.paths import INPUT_DIR  # noqa: E402
from pipeline.stitching import stitch_images  # noqa: E402

OUT = INPUT_DIR.parent / "results" / "showcase"
SCENES = INPUT_DIR / "scenes"
SETS = {
    "coffee": {"title": "Ảnh đơn coffee (có ảnh sạch)", "images": [INPUT_DIR / "single" / "noise" / "coffee.jpg"],
               "clean": INPUT_DIR / "single" / "clean" / "coffee.jpg"},
    "S03": {"title": "Bộ 2 ảnh S03 cầu đá cổ", "images": [SCENES / "S03_cau_da_co" / "noise" / f"view{i}.jpg" for i in (1, 2)],
            "clean": None},
    "S02": {"title": "Bộ 3 ảnh S02 sông thành phố", "images": [SCENES / "S02_song_thanh_pho" / "noise" / f"view{i}.jpg" for i in (1, 2, 3)],
            "clean": None},
}
ROW_HEIGHT = 230


def titled(image: np.ndarray, label: str, height: int = ROW_HEIGHT) -> np.ndarray:
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    scale = height / image.shape[0]
    tile = cv2.resize(image, (max(1, int(image.shape[1] * scale)), height), interpolation=cv2.INTER_AREA)
    bar = np.full((24, tile.shape[1], 3), 40, np.uint8)
    cv2.putText(bar, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, tile])


def row(tiles: list[np.ndarray], heading: str) -> np.ndarray:
    gap = np.full((tiles[0].shape[0], 6, 3), 255, np.uint8)
    parts = []
    for tile in tiles:
        parts += [tile, gap]
    body = np.hstack(parts[:-1])
    bar = np.full((30, body.shape[1], 3), (96, 72, 24), np.uint8)
    cv2.putText(bar, heading, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, body])


def stack(rows: list[np.ndarray]) -> np.ndarray:
    width = max(r.shape[1] for r in rows)
    padded = [np.hstack([r, np.full((r.shape[0], width - r.shape[1], 3), 255, np.uint8)]) if r.shape[1] < width else r for r in rows]
    spacer = np.full((8, width, 3), 255, np.uint8)
    out = []
    for r in padded:
        out += [r, spacer]
    return np.vstack(out[:-1])


def run(name: str, spec: dict) -> dict:
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    images = [cv2.imread(str(p)) for p in spec["images"]]
    clean = cv2.imread(str(spec["clean"])) if spec["clean"] else None
    for i, img in enumerate(images, 1):
        cv2.imwrite(str(folder / f"01_input_{i}.jpg"), img)
    timing: dict[str, float] = {}

    start = time.perf_counter()
    stitch = stitch_images(images, reference_index=0)
    timing["stitching"] = time.perf_counter() - start
    base = stitch.panorama
    cv2.imwrite(str(folder / "02_panorama.jpg"), base)
    cv2.imwrite(str(folder / "02_warp_overlay.jpg"), stitch.warp_overlay)
    cv2.imwrite(str(folder / "02_valid_mask.png"), stitch.valid_mask)
    matches = next((v for p in stitch.pairs for k, v in p.visualizations.items() if "inlier" in k), None)
    if matches is not None:
        cv2.imwrite(str(folder / "02_matches_inliers.jpg"), matches)

    start = time.perf_counter()
    outputs = restoration.restore(base)
    timing["restoration"] = time.perf_counter() - start
    cv2.imwrite(str(folder / "03_restored_baseline.jpg"), outputs["baseline"])
    cv2.imwrite(str(folder / "03_restored.jpg"), outputs["restored"])
    compare = restoration.comparison(base, outputs, clean)
    cv2.imwrite(str(folder / "03_compare_crops.png"), compare["crop_strip"])
    for key in ("diff_baseline", "diff_restored"):
        if key in compare:
            cv2.imwrite(str(folder / f"03_{key}.png"), compare[key])
    metrics = restoration.evaluate(clean, {"noisy": base, **outputs}) if "diff_restored" in compare else {}

    start = time.perf_counter()
    result = depth.estimate_depth(outputs["restored"])
    timing["depth"] = time.perf_counter() - start
    cv2.imwrite(str(folder / "04_depth_map.jpg"), depth.depth_to_color(result.depth))
    cv2.imwrite(str(folder / "04_foreground_mask.png"), result.foreground_mask)
    cv2.imwrite(str(folder / "04_object_edges.png"), result.edges)
    effects = {}
    for strength in (0.3, 0.6, 1.0):
        effected, soft = depth.apply_effect(outputs["restored"], result.depth, strength)
        effects[strength] = effected
        cv2.imwrite(str(folder / f"04_effect_{int(strength * 100):03d}.jpg"), effected)
        if strength == 0.6:
            cv2.imwrite(str(folder / "04_soft_mask.png"), soft)

    step1 = [titled(base, "panorama" if len(images) > 1 else "input"), titled(stitch.warp_overlay, "warp overlay"),
             titled(stitch.valid_mask, "valid mask")]
    if matches is not None:
        step1.append(titled(matches, "inlier matches"))
    rows = [row(step1, f"Buoc 1 - can chinh va hop nhat ({stitch.status})")]
    rows.append(row([titled(base, "input"), titled(outputs["baseline"], "baseline"), titled(outputs["restored"], "enhanced DRUNet")]
                    + ([titled(compare["diff_restored"], "diff vs clean (enhanced)")] if "diff_restored" in compare else []),
                    "Buoc 2 - phuc hoi anh"))
    rows.append(row([titled(depth.depth_to_color(result.depth), "depth map"),
                     titled(result.foreground_mask, "soft foreground"), titled(result.edges, "object edges")]
                    + [titled(effects[s], f"effect {s:.1f}") for s in (0.3, 1.0)], "Buoc 3 - chieu sau va hieu ung"))
    overview = stack(rows)
    cv2.imwrite(str(folder / "overview.jpg"), overview, [cv2.IMWRITE_JPEG_QUALITY, 88])

    summary = {"set": name, "title": spec["title"], "inputs": [str(p.relative_to(INPUT_DIR.parent)).replace("\\", "/") for p in spec["images"]],
               "clean": str(spec["clean"].relative_to(INPUT_DIR.parent)).replace("\\", "/") if spec["clean"] else None,
               "stitch_status": stitch.status, "stitch_message": stitch.message, "metrics": metrics,
               "crop_box": list(compare["box"]), "clean_note": compare.get("clean_note"),
               "seconds": {k: round(v, 1) for k, v in timing.items()}}
    (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(name, stitch.status, {k: round(v, 1) for k, v in timing.items()}, metrics and {k: round(v["psnr"], 2) for k, v in metrics.items()})
    return summary


def write_readme(summaries: list[dict]) -> None:
    lines = ["# Kết quả minh hoạ từng bước (mã 38)", "",
             "Sinh bởi `python python\\scripts\\make_showcase.py`: chạy đúng các hàm của pipeline (bước 1–3) trên ba bộ ảnh mẫu.",
             "Bước 4 (tìm kiếm) xem `pictures/results/retrieval/report.md` và `pictures/results/screenshots/`.",
             "Ảnh đầu vào lấy từ `pictures/input/` (nguồn và giấy phép: mục \"Nguồn ảnh\" của `pictures/input/README.md`).", "",
             "| Bộ | Đầu vào | Bước 1 | Phục hồi (PSNR ảnh hỏng → baseline → DRUNet) | Thời gian ghép / phục hồi / độ sâu |", "|---|---|---|---|---|"]
    for s in summaries:
        m = s["metrics"]
        psnr = f"{m['noisy']['psnr']:.2f} → {m['baseline']['psnr']:.2f} → {m['restored']['psnr']:.2f} dB" if m else "không có ảnh sạch cùng khung"
        sec = s["seconds"]
        lines.append(f"| [{s['set']}]({s['set']}/overview.jpg) – {s['title']} | {len(s['inputs'])} ảnh | {s['stitch_status']} | {psnr} | "
                     f"{sec['stitching']} s / {sec['restoration']} s / {sec['depth']} s |")
    lines += ["", "Mỗi thư mục chứa: `01_input_*` (đầu vào), `02_*` (bước 1), `03_*` (bước 2: baseline, enhanced, crop phóng to, ảnh sai khác),",
              "`04_*` (bước 3: depth map, vùng chọn mềm, biên, hiệu ứng cường độ 0,3 / 0,6 / 1,0), `overview.jpg` và `summary.json`.",
              "Chạy trên CPU; thời gian chỉ mang tính tham khảo."]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    wanted = sys.argv[1:] or list(SETS)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in wanted:
        run(name, SETS[name])
    summaries = [json.loads((OUT / n / "summary.json").read_text(encoding="utf-8")) for n in SETS if (OUT / n / "summary.json").exists()]
    write_readme(summaries)


if __name__ == "__main__":
    main()
