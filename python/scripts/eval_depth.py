"""Sinh hình minh hoạ bước 3 (TV2): depth map, vùng chọn mềm, biên và hiệu ứng ở nhiều cường độ.

Chạy từ thư mục gốc:  python python\\scripts\\eval_depth.py
Kết quả: pictures/results/depth/<ảnh>/{input,depth_map,foreground_mask,object_edges,effect_*}.jpg|png
và một ảnh ghép overview_<ảnh>.jpg. Dùng ảnh sạch trong pictures/input (hoặc truyền đường dẫn ảnh).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import depth  # noqa: E402
from pipeline.paths import INPUT_DIR, PICTURE_RESULTS  # noqa: E402

OUT = PICTURE_RESULTS / "depth"
INTENSITIES = (0.3, 0.6, 1.0)


def default_images() -> list[Path]:
    images = sorted((INPUT_DIR / "single" / "clean").glob("*.jpg"))
    images += [p / "clean" / "view1.jpg" for p in sorted((INPUT_DIR / "scenes").iterdir()) if p.is_dir()]
    return images


def label(image: np.ndarray, text: str) -> np.ndarray:
    out = image.copy()
    cv2.putText(out, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main(paths: list[Path]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for path in paths:
        name = path.parent.parent.name if path.name.startswith("view") else path.stem
        image = cv2.imread(str(path))
        start = time.perf_counter()
        result = depth.estimate_depth(image)
        seconds = time.perf_counter() - start
        folder = OUT / name
        folder.mkdir(exist_ok=True)
        panels = [label(image, "anh phuc hoi")]
        cv2.imwrite(str(folder / "input.jpg"), image)
        color = depth.depth_to_color(result.depth)
        cv2.imwrite(str(folder / "depth_map.jpg"), color)
        cv2.imwrite(str(folder / "foreground_mask.png"), result.foreground_mask)
        cv2.imwrite(str(folder / "object_edges.png"), result.edges)
        overlay = image.copy()
        overlay[result.edges > 0] = (0, 255, 0)
        panels += [label(color, "depth map"), label(cv2.cvtColor(result.foreground_mask, cv2.COLOR_GRAY2BGR),
                                                    "vung chon mem"), label(overlay, "bien doi tuong")]
        for intensity in INTENSITIES:
            effect, _ = depth.apply_effect(image, result.depth, intensity)
            cv2.imwrite(str(folder / f"effect_{int(intensity * 100):03d}.jpg"), effect)
            panels.append(label(effect, f"hieu ung {intensity:.1f}"))
        rows = [np.hstack(panels[i:i + 4]) if len(panels[i:i + 4]) == 4 else
                np.hstack(panels[i:i + 4] + [np.zeros_like(panels[0])] * (4 - len(panels[i:i + 4])))
                for i in (0, 4)]
        cv2.imwrite(str(OUT / f"overview_{name}.jpg"), np.vstack(rows))
        print(f"{name}: depth {seconds:.1f}s, vung gan {(result.foreground_mask > 127).mean():.0%}")


if __name__ == "__main__":
    main([Path(a) for a in sys.argv[1:]] or default_images())
