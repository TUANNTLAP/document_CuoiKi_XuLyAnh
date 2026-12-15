"""Đánh giá bước 4 (việc 26): tìm ảnh bằng câu mô tả với queries.csv.

Quy trình giống app: với mỗi cảnh S01–S04, lấy các ảnh hỏng (mặc định thư mục noise/), ghép bằng
pipeline.stitching, phục hồi bằng pipeline.restoration, rồi thêm ảnh ĐÃ PHỤC HỒI vào chỉ mục cùng
20 ảnh của bộ sưu tập. Sau đó chạy từng câu trong pictures/input/queries.csv.

Chạy từ thư mục gốc (lần đầu tải mô hình ~1,5 GB vào python/models/):
    python python/scripts/eval_retrieval.py
    python python/scripts/eval_retrieval.py --degradation blur --top-k 5
Kết quả: pictures/results/retrieval/report.json và report.md (dùng cho báo cáo).
Thư viện/chỉ mục dùng thư mục tạm riêng, không đụng tới dữ liệu của app.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # thư mục python/
from pipeline import restoration, retrieval  # noqa: E402
from pipeline.errors import PipelineError  # noqa: E402
from pipeline.paths import INPUT_DIR, PICTURE_RESULTS  # noqa: E402
from pipeline.stitching import stitch_images  # noqa: E402


def build_index(degradation: str, work: Path) -> list[dict]:
    scenes = []
    for scene_dir in sorted((INPUT_DIR / "scenes").glob("S*")):
        views = sorted((scene_dir / degradation).glob("view*.jpg"))
        images = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in views]
        stitch = stitch_images(images, reference_index=0)
        restored = restoration.restore(stitch.panorama)["restored"]
        path = work / f"{scene_dir.name}_restored.jpg"
        cv2.imwrite(str(path), restored)
        entry = retrieval.add_image(path, {"kind": "restored", "scene": scene_dir.name,
                                           "name": scene_dir.name, "degradation": degradation})
        scenes.append({"scene": scene_dir.name, "views": len(views), "stitch": stitch.status, "id": entry["id"]})
    return scenes


def matches(result: dict, expected: str) -> bool:
    return result.get("scene") == expected or result.get("file") == expected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--degradation", default="noise", choices=["clean", "noise", "blur", "jpeg", "uneven_light"])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--backend", default=None, help="openclip (mặc định) | viclip-ot | debug-caption")
    parser.add_argument("--output-dir", type=Path, default=PICTURE_RESULTS / "retrieval")
    args = parser.parse_args(argv)

    work = Path(tempfile.mkdtemp(prefix="eval_retrieval_"))
    retrieval.configure(backend=args.backend, data_dir=work / "data")
    print("Mô hình:", retrieval.METHOD_INFO["method"])

    t0 = time.perf_counter()
    try:
        scenes = build_index(args.degradation, work)
        retrieval.refresh_index()
    except PipelineError as error:
        print(f"Lỗi [{error.code}]: {error}")
        return 2
    index_seconds = round(time.perf_counter() - t0, 2)

    rows, per_lang = [], {}
    with (INPUT_DIR / "queries.csv").open(encoding="utf-8-sig", newline="") as handle:
        queries = list(csv.DictReader(handle))
    for q in queries:
        row = {"id": q["id"], "query": q["query"], "language": q["language"], "expected": q["expected"]}
        start = time.perf_counter()
        try:
            results = retrieval.search(q["query"], top_k=max(args.top_k, 10))
        except PipelineError as error:
            row.update({"error_code": error.code, "message": str(error)})
            rows.append(row)
            continue
        row["query_ms"] = round((time.perf_counter() - start) * 1000, 1)
        row["top"] = [{"name": r.get("scene") or r["file"], "score": r["score"]} for r in results[:args.top_k]]
        if q["expected"]:
            rank = next((n + 1 for n, r in enumerate(results) if matches(r, q["expected"])), None)
            row["rank"] = rank
            stats = per_lang.setdefault(q["language"], {"n": 0, "r1": 0, "rk": 0, "mrr": 0.0})
            stats["n"] += 1
            stats["r1"] += int(rank == 1)
            stats["rk"] += int(rank is not None and rank <= args.top_k)
            stats["mrr"] += 1.0 / rank if rank else 0.0
        rows.append(row)

    summary = {lang: {"queries": s["n"], "recall@1": round(s["r1"] / s["n"], 3),
                      f"recall@{args.top_k}": round(s["rk"] / s["n"], 3), "mrr": round(s["mrr"] / s["n"], 3)}
               for lang, s in per_lang.items()}
    report = {"method": retrieval.METHOD_INFO, "model_status": retrieval.status(), "degradation": args.degradation,
              "top_k": args.top_k, "index_seconds": index_seconds, "scenes": scenes,
              "summary_by_language": summary, "queries": rows}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"# Đánh giá tìm kiếm – {retrieval.METHOD_INFO['method']}", "",
             f"Ảnh chỉ mục: 20 ảnh bộ sưu tập + {len(scenes)} ảnh cảnh đã ghép và phục hồi từ `{args.degradation}/`. "
             f"Thời gian lập chỉ mục (gồm nạp mô hình): {index_seconds} s.", "",
             f"| Ngôn ngữ | Số câu | Recall@1 | Recall@{args.top_k} | MRR |", "|---|---|---|---|---|"]
    for lang, s in summary.items():
        lines.append(f"| {lang} | {s['queries']} | {s['recall@1']} | {s[f'recall@{args.top_k}']} | {s['mrr']} |")
    lines += ["", "| Mã | Câu truy vấn | Mong đợi | Hạng | Top-3 (điểm) |", "|---|---|---|---|---|"]
    for r in rows:
        if "error_code" in r:
            got = f"lỗi `{r['error_code']}`"
            lines.append(f"| {r['id']} | `{r['query']}` | {r['expected'] or '–'} | – | {got} |")
        else:
            top3 = ", ".join(f"{t['name']} ({t['score']:.3f})" for t in r["top"][:3])
            lines.append(f"| {r['id']} | {r['query']} | {r['expected'] or '–'} | {r.get('rank') or '–'} | {top3} |")
    (args.output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines[:6 + len(summary)]))
    print("Báo cáo:", args.output_dir / "report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
