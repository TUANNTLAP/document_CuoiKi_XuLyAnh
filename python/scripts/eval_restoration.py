"""Đánh giá bước 2 (TV2): PSNR/SSIM/thời gian của ảnh nhiễu, baseline, NLM và DRUNet.

Chạy từ thư mục gốc:  python python\\scripts\\eval_restoration.py
Kết quả: pictures/results/restoration/{metrics.json, metrics.md, <ảnh>/...} (ảnh nhiễu, baseline,
DRUNet, ảnh sai khác so với ảnh sạch, crop phóng to).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import restoration as R  # noqa: E402
from pipeline.paths import INPUT_DIR, PICTURE_RESULTS  # noqa: E402

OUT = PICTURE_RESULTS / "restoration"
METHODS = {
    "baseline": R.baseline_denoise,
    "nlm": R.nlm_denoise,
    "drunet": R.drunet_denoise,
}


def pairs() -> list[tuple[str, Path, Path]]:
    items = [(f"single_{p.stem}", p, p.parents[1] / "noise" / p.name)
             for p in sorted((INPUT_DIR / "single" / "clean").glob("*.jpg"))]
    items += [(scene.name, scene / "clean" / "view1.jpg", scene / "noise" / "view1.jpg")
              for scene in sorted((INPUT_DIR / "scenes").iterdir()) if scene.is_dir()]
    return items


def diff_image(clean: np.ndarray, result: np.ndarray) -> np.ndarray:
    d = np.abs(clean.astype(np.int16) - result.astype(np.int16)).max(axis=2)
    return cv2.applyColorMap(np.clip(d * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


def crop_box(shape, size=128):
    h, w = shape[:2]
    return h // 2 - size // 2, w // 2 - size // 2, size


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, clean_path, noisy_path in pairs():
        clean, noisy = cv2.imread(str(clean_path)), cv2.imread(str(noisy_path))
        results = {"noisy": (noisy, 0.0)}
        for method, fn in METHODS.items():
            start = time.perf_counter()
            results[method] = (fn(noisy), time.perf_counter() - start)
        metrics = R.evaluate(clean, {k: v[0] for k, v in results.items()})
        folder = OUT / name
        folder.mkdir(exist_ok=True)
        y, x, s = crop_box(clean.shape)
        crops = []
        for key, (image, _) in {"clean": (clean, 0), **results}.items():
            cv2.imwrite(str(folder / f"{key}.jpg"), image)
            crops.append(cv2.resize(image[y:y + s, x:x + s], (256, 256), interpolation=cv2.INTER_NEAREST))
            if key not in ("clean", "noisy"):
                cv2.imwrite(str(folder / f"diff_{key}.png"), diff_image(clean, image))
        cv2.imwrite(str(folder / "crops_clean_noisy_baseline_nlm_drunet.png"), np.hstack(crops))
        row = {"image": name, "sigma_estimated": R.estimate_noise_sigma(noisy)}
        for key, (_, seconds) in results.items():
            row[key] = {**metrics[key], "seconds": seconds}
        rows.append(row)
        print(name, {k: round(row[k]["psnr"], 2) for k in results})

    keys = ["noisy", *METHODS]
    mean = {k: {m: float(np.mean([r[k][m] for r in rows])) for m in ("psnr", "ssim", "seconds")} for k in keys}
    (OUT / "metrics.json").write_text(json.dumps({"rows": rows, "mean": mean}, indent=2), encoding="utf-8")
    lines = ["# Phục hồi nhiễu – PSNR (dB) / SSIM / thời gian (s)", "",
             "| Ảnh | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for r in rows:
        lines.append(f"| {r['image']} | " + " | ".join(
            f"{r[k]['psnr']:.2f} / {r[k]['ssim']:.3f} / {r[k]['seconds']:.1f}" for k in keys) + " |")
    lines.append("| **Trung bình** | " + " | ".join(
        f"**{mean[k]['psnr']:.2f} / {mean[k]['ssim']:.3f} / {mean[k]['seconds']:.1f}**" for k in keys) + " |")
    (OUT / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
