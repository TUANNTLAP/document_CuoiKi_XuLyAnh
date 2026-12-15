#!/usr/bin/env python3
"""
Chuẩn bị bộ ảnh đầu vào cho đồ án cuối kỳ
"Intelligent Media Restoration & Semantic Archiving Studio".

Chạy (từ thư mục gốc):  python python/scripts/prepare_inputs.py          (cần: numpy, opencv-python; có mạng)
Kết quả: thư mục pictures/input (xem input/README.md).

Ảnh gốc được tải từ các repo công khai (ghi nguồn trong input/manifest.json
và input/README.md), sau đó script tạo:
  - các bộ 2–3 ảnh cùng cảnh có vùng chồng lấp (ảnh thật + 1 bộ tổng hợp có homography chuẩn)
  - mỗi ảnh có bản sạch và 4 kiểu hỏng: nhiễu, nhòe, nén JPEG, chiếu sáng không đều
  - ảnh đơn, các tình huống lỗi, bộ sưu tập cho bước tìm kiếm, danh sách câu truy vấn
Mọi phép hỏng ảnh dùng seed cố định nên chạy lại cho kết quả giống hệt.
"""
import csv
import json
import os
import subprocess
import sys
import tempfile
import urllib.request

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "pictures"))
OUT = os.path.join(ROOT, "input")
CACHE = os.path.join(tempfile.gettempdir(), "final_project_raw_images")
MAX_SIDE = 1024
SEED = 2026
JPEG_Q_SAVE = 95
MIN_COLOR_FRACTION = 0.15  # ảnh có < 15% pixel mang màu coi là ảnh xám → loại (chỉ dùng ảnh màu)  # chất lượng lưu cho ảnh sạch và các ảnh hỏng (trừ kiểu "jpeg")

SRC = {
    "opencv_extra": ("https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/stitching/",
                     "OpenCV opencv_extra – testdata/stitching (bộ ảnh kiểm thử ghép ảnh)"),
    "opencv_samples": ("https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/",
                       "OpenCV – samples/data"),
    "skimage": ("https://raw.githubusercontent.com/scikit-image/scikit-image/v0.21.0/skimage/data/",
                "scikit-image v0.21.0 – skimage/data (xem skimage/data/README.txt về giấy phép)"),
}

DEGRADATIONS = {
    "noise": "Nhiễu Gauss cộng, sigma = 25 (thang 0–255)",
    "blur": "Nhòe chuyển động, kernel dài 15 px, góc ngẫu nhiên theo seed + nhiễu nhẹ sigma = 2",
    "jpeg": "Nén JPEG chất lượng 10 (lưu trực tiếp, không nén lại)",
    "uneven_light": "Chiếu sáng không đều: nhân với trường sáng mượt (gradient + vignette, hệ số 0.08–1.0), gamma 1.2, nhiễu sigma = 4",
}

manifest = {"description": "Bộ ảnh đầu vào đồ án cuối kỳ – sinh bởi prepare_inputs.py",
            "seed": SEED, "max_side": MAX_SIDE, "degradations": DEGRADATIONS,
            "sources": {k: {"url": v[0], "note": v[1]} for k, v in SRC.items()}, "files": []}


# ----------------------------------------------------------------- tiện ích
def download(src, name):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{src}__{name}")
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    url = SRC[src][0] + name
    try:
        urllib.request.urlretrieve(url, path)
    except Exception:
        subprocess.run(["curl", "-sSfL", "--max-time", "60", "-o", path, url], check=True)
    return path


def color_fraction(img):
    """Tỉ lệ pixel có độ bão hoà màu đáng kể (chroma Lab > 8)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    return float((np.hypot(lab[..., 1] - 128, lab[..., 2] - 128) > 8).mean())


def is_color(img):
    return img.ndim == 3 and color_fraction(img) >= MIN_COLOR_FRACTION


def load(src, name, max_side=MAX_SIDE, require_color=True):
    img = cv2.imread(download(src, name), cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"Không đọc được {name} từ {src}")
    if require_color and not is_color(img):
        raise ValueError(f"{name} là ảnh xám/gần như xám (color_fraction={color_fraction(img):.3f}) – bộ ảnh chỉ dùng ảnh màu")
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img


def save(img, rel, quality=JPEG_Q_SAVE, **meta):
    path = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if rel.lower().endswith((".jpg", ".jpeg")):
        cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    else:
        cv2.imwrite(path, img)
    h, w = img.shape[:2]
    manifest["files"].append({"path": rel.replace(os.sep, "/"), "width": w, "height": h, **meta})
    return path


def rng_for(*keys):
    return np.random.default_rng([SEED] + [abs(hash_str(k)) % (2**31) for k in keys])


def hash_str(s):
    h = 0
    for ch in str(s):
        h = (h * 131 + ord(ch)) % (2**61 - 1)
    return h


# ----------------------------------------------------------------- các kiểu hỏng ảnh
def add_noise(img, sigma, rng):
    n = rng.normal(0, sigma, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)


def deg_noise(img, rng):
    return add_noise(img, 25, rng), {"sigma": 25}


def deg_blur(img, rng):
    length = 15
    angle = float(rng.uniform(0, 180))
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1
    M = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
    k = cv2.warpAffine(k, M, (length, length))
    k /= k.sum()
    out = cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT)
    return add_noise(out, 2, rng), {"kernel": "motion", "length": length, "angle_deg": round(angle, 2), "noise_sigma": 2}


def deg_uneven(img, rng):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    theta = float(rng.uniform(0, 2 * np.pi))
    g = (np.cos(theta) * (xx / w - 0.5) + np.sin(theta) * (yy / h - 0.5))  # -0.7..0.7
    g = (g - g.min()) / (g.max() - g.min() + 1e-6)
    cx, cy = rng.uniform(0.3, 0.7) * w, rng.uniform(0.3, 0.7) * h
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / np.sqrt(w * w + h * h)
    vig = np.clip(1 - 1.6 * r ** 2, 0, 1)
    L = 0.08 + 0.92 * (0.7 * g + 0.3 * vig)
    L = cv2.GaussianBlur(L, (0, 0), 15)
    x = img.astype(np.float32) / 255.0
    x = (x ** 1.2) * L[..., None]
    out = add_noise((x * 255).astype(np.uint8), 4, rng)
    return out, {"light_min": 0.08, "light_max": 1.0, "gradient_angle_deg": round(np.degrees(theta), 1),
                 "gamma": 1.2, "noise_sigma": 4}


def write_variants(clean, base_dir, fname, meta):
    """Lưu ảnh sạch + 4 kiểu hỏng vào base_dir/<kiểu>/fname."""
    save(clean, os.path.join(base_dir, "clean", fname), degradation="clean", **meta)
    for kind, fn in (("noise", deg_noise), ("blur", deg_blur), ("uneven_light", deg_uneven)):
        out, p = fn(clean, rng_for(base_dir, fname, kind))
        save(out, os.path.join(base_dir, kind, fname), degradation=kind, params=p, **meta)
    save(clean, os.path.join(base_dir, "jpeg", fname), quality=10, degradation="jpeg", params={"quality": 10}, **meta)


# ----------------------------------------------------------------- bộ ảnh tổng hợp có homography chuẩn
def synth_views(src_img, centers, out_size=(1024, 683), scale=1.1, rots=None, jitter=0.0, rng=None):
    """Cắt các khung nhìn phối cảnh từ một ảnh lớn. Trả về ảnh và ma trận nguồn->khung nhìn."""
    w, h = out_size
    rect = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    views, Ts, quads = [], [], []
    for i, (cx, cy) in enumerate(centers):
        a = np.radians(rots[i] if rots else 0.0)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
        half = np.float32([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]]) * scale
        q = half @ R.T + np.float32([cx, cy])
        if jitter and rng is not None:
            q = q + rng.uniform(-jitter, jitter, q.shape).astype(np.float32)
        H, W = src_img.shape[:2]
        assert q[:, 0].min() >= 0 and q[:, 1].min() >= 0 and q[:, 0].max() < W and q[:, 1].max() < H, "khung nhìn vượt biên"
        T = cv2.getPerspectiveTransform(q.astype(np.float32), rect)
        views.append(cv2.warpPerspective(src_img, T, (w, h), flags=cv2.INTER_AREA))
        Ts.append(T)
        quads.append(q.round(1).tolist())
    return views, Ts, quads


def overlap_ratio(Ta, Tb, size):
    """Tỉ lệ diện tích khung b nằm trong khung a."""
    w, h = size
    m = np.full((h, w), 255, np.uint8)
    Hb2a = Ta @ np.linalg.inv(Tb)
    warped = cv2.warpPerspective(m, Hb2a, (w, h))
    return float((warped > 0).sum()) / (w * h)


# ----------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    scenes_info = []

    # 1) Bộ ảnh thật cùng cảnh
    real_sets = [
        ("S01_nha_tho_toi", "opencv_extra", ["a2.png", "a3.png"],
         "Nội thất nhà thờ, ánh sáng yếu, 2 ảnh xoay ngang", "dark cathedral interior with gothic arches",
         "bên trong nhà thờ tối với mái vòm gothic"),
        ("S02_song_thanh_pho", "opencv_extra", ["boat3.jpg", "boat4.jpg", "boat5.jpg"],
         "Bờ sông với dãy cung điện dài, mặt nước phản chiếu có băng trôi, 3 ảnh lia ngang",
         "long palace buildings along a river embankment reflected in the water",
         "dãy cung điện dài bên bờ sông phản chiếu trên mặt nước"),
        ("S03_cau_da_co", "opencv_extra", ["s1.jpg", "s2.jpg"],
         "Cầu đá cổ nhiều vòm, 2 ảnh", "ancient stone aqueduct bridge with arches over a river",
         "cây cầu đá cổ nhiều vòm bắc qua sông"),
    ]
    for sid, src, names, desc, cap_en, cap_vi in real_sets:
        # view1 = ảnh tham chiếu ở giữa để mọi ảnh còn lại đều chồng lấp với nó
        order = [names[1], names[0], names[2]] if len(names) == 3 else names
        for i, n in enumerate(order, 1):
            img = load(src, n)
            write_variants(img, os.path.join("scenes", sid), f"view{i}.jpg",
                           {"scene": sid, "view": i, "type": "real", "source": src, "original": SRC[src][0] + n})
        scenes_info.append({"id": sid, "views": len(names), "type": "ảnh thật", "description": desc,
                            "caption_en": cap_en, "caption_vi": cap_vi})

    # 2) Bộ tổng hợp có homography chuẩn (ground truth cho bước căn chỉnh)
    sid = "S04_thuyen_buom_ground_truth"
    big = load("opencv_extra", "boat1.jpg", max_side=2400)  # 2400 x 1600
    rng = rng_for(sid)
    views, Ts, quads = synth_views(big, [(1250, 800), (700, 830), (1760, 790)], rots=[0, -4, 3], jitter=25, rng=rng)
    gt = {"note": "H_i_to_1 ánh xạ toạ độ pixel (x, y, 1) của view i sang view1. "
                  "quad_in_source: 4 góc (TL, TR, BR, BL) của khung nhìn trên ảnh nguồn boat1.jpg đã thu về 2400 px.",
          "source": SRC["opencv_extra"][0] + "boat1.jpg", "views": {}}
    for i, (v, T, q) in enumerate(zip(views, Ts, quads), 1):
        H = Ts[0] @ np.linalg.inv(T)
        H /= H[2, 2]
        gt["views"][f"view{i}"] = {"H_i_to_1": H.round(6).tolist(), "quad_in_source": q,
                                   "overlap_with_view1": round(overlap_ratio(Ts[0], T, (1024, 683)), 3)}
        write_variants(v, os.path.join("scenes", sid), f"view{i}.jpg",
                       {"scene": sid, "view": i, "type": "synthetic", "source": "opencv_extra",
                        "original": SRC["opencv_extra"][0] + "boat1.jpg"})
    with open(os.path.join(OUT, "scenes", sid, "homography_ground_truth.json"), "w", encoding="utf-8") as f:
        json.dump(gt, f, indent=2, ensure_ascii=False)
    scenes_info.append({"id": sid, "views": 3, "type": "tổng hợp (biết homography)",
                        "description": "3 khung nhìn phối cảnh cắt từ 1 ảnh thuyền buồm bên pháo đài độ phân giải cao, có xoay ±4° và méo phối cảnh; homography chuẩn trong homography_ground_truth.json",
                        "caption_en": "tall sailing ship moored near a fortress with a golden spire",
                        "caption_vi": "thuyền buồm cổ neo gần pháo đài có ngọn tháp vàng"})

    # 3) Ảnh đơn
    singles = [("fruits", "opencv_samples", "fruits.jpg"), ("building", "opencv_samples", "building.jpg"),
               ("butterfly", "opencv_samples", "butterfly.jpg"), ("coffee", "skimage", "coffee.png")]
    for name, src, fn in singles:
        write_variants(load(src, fn), "single", f"{name}.jpg",
                       {"type": "single", "source": src, "original": SRC[src][0] + fn})

    # 4) Tình huống lỗi
    e = "error_cases"
    save(load("opencv_extra", "a2.png"), f"{e}/E01_khac_canh/img1.jpg", case="E01", source="opencv_extra")
    save(load("opencv_extra", "s1.jpg"), f"{e}/E01_khac_canh/img2.jpg", case="E01", source="opencv_extra")
    lv, lT, _ = synth_views(big, [(640, 800), (1720, 800)], rots=[0, 2])
    ov = overlap_ratio(lT[0], lT[1], (1024, 683))
    for i, v in enumerate(lv, 1):
        save(v, f"{e}/E02_chong_lap_it/img{i}.jpg", case="E02", source="opencv_extra", overlap=round(ov, 3))
    for i, n in enumerate(["boat2.jpg", "boat3.jpg", "boat4.jpg", "boat5.jpg"], 1):
        save(load("opencv_extra", n), f"{e}/E03_qua_3_anh/img{i}.jpg", case="E03", source="opencv_extra")
    d = os.path.join(OUT, e, "E04_file_khong_phai_anh")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "khong_phai_anh.jpg"), "w", encoding="utf-8") as f:
        f.write("Đây là file văn bản bị đổi đuôi thành .jpg để thử báo lỗi định dạng.\n")
    with open(os.path.join(d, "ghi_chu.txt"), "w", encoding="utf-8") as f:
        f.write("File .txt thường – thử tải lên file không phải ảnh.\n")
    manifest["files"] += [{"path": f"{e}/E04_file_khong_phai_anh/khong_phai_anh.jpg", "case": "E04"},
                          {"path": f"{e}/E04_file_khong_phai_anh/ghi_chu.txt", "case": "E04"}]
    ok, buf = cv2.imencode(".jpg", load("opencv_samples", "home.jpg"), [cv2.IMWRITE_JPEG_QUALITY, 95])
    d = os.path.join(OUT, e, "E05_anh_bi_hong")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "anh_bi_cat_cut.jpg"), "wb") as f:
        f.write(buf.tobytes()[: len(buf) // 3])
    manifest["files"].append({"path": f"{e}/E05_anh_bi_hong/anh_bi_cat_cut.jpg", "case": "E05"})
    tiny = cv2.resize(load("opencv_samples", "orange.jpg"), (24, 24), interpolation=cv2.INTER_AREA)
    save(tiny, f"{e}/E06_anh_qua_nho/tiny_24x24.png", case="E06", source="opencv_samples")
    gray = cv2.cvtColor(load("opencv_extra", "a1.png", require_color=False), cv2.COLOR_BGR2GRAY)
    save(gray, f"{e}/E08_anh_xam/anh_xam_1kenh.png", case="E08", source="opencv_extra")
    save(cv2.cvtColor(load("opencv_extra", "s1.jpg"), cv2.COLOR_BGR2GRAY), f"{e}/E08_anh_xam/anh_xam_jpeg.jpg",
         case="E08", source="opencv_extra")
    a = load("opencv_extra", "boat3.jpg")
    save(a, f"{e}/E07_hai_anh_giong_het/img1.jpg", case="E07", source="opencv_extra")
    save(a, f"{e}/E07_hai_anh_giong_het/img2.jpg", case="E07", source="opencv_extra")

    # 5) Bộ sưu tập cho bước tìm kiếm (ảnh gây nhiễu – các cảnh S01–S04 sẽ được thêm sau khi chạy pipeline)
    coll = [
        ("c01_fruits", "opencv_samples", "fruits.jpg", "a pile of colorful fruits", "đống trái cây nhiều màu"),
        ("c02_baboon", "opencv_samples", "baboon.jpg", "close-up face of a baboon with a colorful nose", "cận cảnh mặt khỉ đầu chó mũi sặc sỡ"),
        ("c03_building", "opencv_samples", "building.jpg", "facade of a tall building with many windows", "mặt tiền toà nhà cao nhiều cửa sổ"),
        ("c04_palace", "opencv_samples", "home.jpg", "ornate yellow palace with towers under a blue sky", "cung điện màu vàng có tháp dưới bầu trời xanh"),
        ("c05_orange", "opencv_samples", "orange.jpg", "a single orange fruit", "một quả cam"),
        ("c06_apple", "opencv_samples", "apple.jpg", "a single red apple", "một quả táo đỏ"),
        ("c07_butterfly", "opencv_samples", "butterfly.jpg", "a butterfly on a flower", "con bướm đậu trên hoa"),
        ("c08_candies", "opencv_samples", "smarties.png", "colorful round candies on a table", "kẹo tròn nhiều màu trên bàn"),
        ("c09_circuit_board", "opencv_samples", "board.jpg", "close-up of a green electronic circuit board", "cận cảnh bảng mạch điện tử màu xanh"),
        ("c10_graffiti", "opencv_samples", "graf1.png", "graffiti painted on a wall", "tranh vẽ graffiti trên tường"),
        ("c11_aloe", "opencv_samples", "aloeL.jpg", "an aloe plant in a terracotta pot", "cây lô hội trong chậu đất nung"),
        ("c12_toy_whale", "opencv_samples", "rubberwhale1.png", "toys and a rubber whale on a table", "đồ chơi và cá voi cao su trên bàn"),
        ("c13_dog", "opencv_samples", "chicky_512.png", "a small fluffy dog with its tongue out", "chú chó nhỏ lông xù thè lưỡi"),
        ("c14_street", "opencv_samples", "leuvenA.jpg", "cobblestone street with old brick houses", "con phố lát đá với những ngôi nhà gạch cổ"),
        ("c15_cartoon_fish", "opencv_samples", "HappyFish.jpg", "cartoon drawing of a colorful fish", "hình vẽ hoạt hình con cá nhiều màu"),
        ("c16_coffee", "skimage", "coffee.png", "a cup of coffee on a saucer", "tách cà phê trên đĩa"),
        ("c17_cat", "skimage", "chelsea.png", "a tabby cat looking at the camera", "con mèo mướp nhìn vào máy ảnh"),
        ("c18_rocket", "skimage", "rocket.jpg", "a rocket on the launch pad", "tên lửa trên bệ phóng"),
        ("c19_motorcycle", "skimage", "motorcycle_left.png", "a motorcycle parked indoors", "chiếc xe máy đậu trong nhà"),
        ("c20_squirrel", "opencv_samples", "squirrel_cls.jpg", "a red squirrel eating on a tree branch", "con sóc đỏ đang ăn trên cành cây"),
    ]
    cap_rows = []
    for cid, src, fn, en, vi in coll:
        try:
            img = load(src, fn)
        except Exception as ex:  # ảnh lỗi tải hoặc ảnh xám bị bỏ qua, không làm hỏng cả bộ
            print("Bỏ qua", fn, ex)
            continue
        save(img, f"collection/{cid}.jpg", type="collection", source=src, original=SRC[src][0] + fn)
        cap_rows.append([f"{cid}.jpg", en, vi, SRC[src][0] + fn])
    with open(os.path.join(OUT, "collection", "captions.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "caption_en", "caption_vi", "source_url"])
        w.writerows(cap_rows)

    # 6) Câu truy vấn mẫu
    q = []
    for s in scenes_info:
        q.append([f"Q_{s['id'][:3]}_en", s["caption_en"], "en", s["id"], "Cảnh có trong pipeline"])
        q.append([f"Q_{s['id'][:3]}_vi", s["caption_vi"], "vi", s["id"], "Chỉ đúng nếu mô hình hỗ trợ tiếng Việt"])
    q += [["Q_c17_en", "a cat", "en", "c17_cat.jpg", "Ảnh trong bộ sưu tập"],
          ["Q_c16_vi", "một tách cà phê", "vi", "c16_coffee.jpg", "Ảnh trong bộ sưu tập"],
          ["Q_ERR_empty", "", "-", "", "Lỗi: truy vấn trống → ứng dụng phải báo lỗi"],
          ["Q_ERR_space", "   ", "-", "", "Lỗi: chỉ có khoảng trắng → coi như trống"],
          ["Q_lang_ja", "古い石の橋", "ja", "S03_cau_da_co", "Ngôn ngữ có thể không được hỗ trợ → ghi nhận vào hạn chế"],
          ["Q_none", "an underwater coral reef with sharks", "en", "", "Không có cảnh phù hợp → điểm tương đồng đều thấp"]]
    with open(os.path.join(OUT, "queries.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "query", "language", "expected", "note"])
        w.writerows(q)

    # Kiểm tra: mọi ảnh trong scenes/, single/, collection/ đều là ảnh màu
    for fe in manifest["files"]:
        if fe["path"].startswith(("scenes/", "single/", "collection/")) and fe.get("degradation", "clean") == "clean":
            im = cv2.imread(os.path.join(OUT, fe["path"]))
            fe["color_fraction"] = round(color_fraction(im), 3)
            assert is_color(im), f"{fe['path']} không phải ảnh màu"
    manifest["color_rule"] = f"Chỉ dùng ảnh màu: ảnh sạch phải có ≥ {MIN_COLOR_FRACTION:.0%} pixel có chroma Lab > 8 (trừ error_cases/E08)"
    manifest["scenes"] = scenes_info
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    make_preview(scenes_info)
    write_readme(scenes_info, len(cap_rows), ov)
    print("Xong:", len(manifest["files"]), "file trong", OUT)


README_TEMPLATE = """# Ảnh đầu vào – Đồ án cuối kỳ (Intelligent Media Restoration & Semantic Archiving Studio)

Thư mục này được sinh bởi `python/scripts/prepare_inputs.py` (chạy lại từ thư mục gốc: `python python/scripts/prepare_inputs.py`, cần numpy, opencv-python và mạng).
Mọi phép làm hỏng ảnh dùng seed cố định ({seed}) nên chạy lại cho kết quả giống hệt. Ảnh được thu nhỏ về cạnh dài tối đa {max_side} px.
Xem nhanh: `_preview.jpg`. Chi tiết từng file (nguồn, tham số hỏng ảnh): `manifest.json`.

## Cấu trúc

```
input/
├── scenes/                  # Bộ 2–3 ảnh cùng cảnh có vùng chồng lấp (bước 1 → 4)
│   └── Sxx_<ten>/
│       ├── clean/           # ảnh sạch (dùng làm ảnh tham chiếu sạch khi tính sai khác/PSNR/SSIM)
│       ├── noise/           # nhiễu
│       ├── blur/            # nhòe
│       ├── jpeg/            # nén JPEG
│       └── uneven_light/    # chiếu sáng không đều / thiếu sáng
├── single/                  # Ảnh đơn (bỏ qua bước 1), cùng 5 thư mục con như trên
├── error_cases/             # Tình huống lỗi cho mục 4 của đề
├── collection/              # Bộ sưu tập để lập chỉ mục tìm kiếm + captions.csv
├── queries.csv              # Câu truy vấn mẫu và cảnh mong đợi
├── manifest.json
└── _preview.jpg
```

**view1 luôn là ảnh tham chiếu** (ảnh ở giữa với bộ 3 ảnh), view2/view3 đều chồng lấp với view1.

**Chỉ dùng ảnh màu (3 kênh).** Ảnh nguồn xám hoặc gần như xám (dưới {min_color:.0%} số pixel có màu) bị loại khỏi
`scenes/`, `single/`, `collection/`; script tự kiểm tra điều này mỗi lần chạy. Ảnh xám chỉ còn ở `error_cases/E08_anh_xam/`
để thử thông báo lỗi.

## Các cảnh

| Cảnh | Số ảnh | Loại | Mô tả |
|---|---|---|---|
{scene_rows}

Đã thử nhanh SIFT + ratio test 0.75 + RANSAC: mọi cặp view_i → view1 đều ghép được ở cả 5 phiên bản
(nhòe là khó nhất, số inlier giảm mạnh). S04 có homography chuẩn trong `homography_ground_truth.json`
để đo sai số căn chỉnh (pixel) của nhóm.

## Kiểu hỏng ảnh (nhóm chọn **một** kiểu chính cho bước 2)

| Thư mục | Cách tạo |
|---|---|
{deg_rows}

Gợi ý so sánh với ảnh sạch sau khi ghép: dùng phép biến đổi ước lượng được trên ảnh hỏng để warp các ảnh trong `clean/`
theo cùng cách → có ảnh ghép sạch tương ứng để tính ảnh sai khác, PSNR, SSIM.

## Tình huống lỗi (`error_cases/`)

| Thư mục | Mục đích | Ứng dụng nên |
|---|---|---|
| E01_khac_canh | 2 ảnh màu khác cảnh (nhà thờ + cầu đá) | rejected, lý do ít inlier; đề nghị chỉ xử lý ảnh tham chiếu |
| E02_chong_lap_it | 2 khung nhìn cùng cảnh, chồng lấp chỉ ~{e02:.0%} | rejected hoặc cảnh báo vì vùng chồng lấp quá nhỏ (số inlier có thể vẫn đủ → cần thêm tiêu chí diện tích chồng lấp) |
| E03_qua_3_anh | 4 ảnh | báo lỗi: chỉ nhận 1–3 ảnh |
| E04_file_khong_phai_anh | file văn bản đổi đuôi .jpg, file .txt | báo lỗi định dạng |
| E05_anh_bi_hong | JPEG bị cắt cụt | báo lỗi không đọc được ảnh |
| E06_anh_qua_nho | ảnh 24×24 | báo ảnh quá nhỏ / không đủ đặc trưng |
| E07_hai_anh_giong_het | 2 ảnh trùng nhau | accepted (biến đổi đơn vị) hoặc cảnh báo ảnh trùng |
| E08_anh_xam | ảnh xám 1 kênh (PNG) và ảnh xám lưu JPEG 3 kênh | báo lỗi: ứng dụng chỉ nhận ảnh màu |

Truy vấn trống / chỉ khoảng trắng / ngôn ngữ không hỗ trợ: xem các dòng `Q_ERR_*`, `Q_lang_*` trong `queries.csv`.

## Bộ sưu tập (`collection/`)

{n_coll} ảnh đủ loại chủ đề làm ảnh gây nhiễu; mô tả tiếng Anh/Việt trong `captions.csv`.
Khi chạy pipeline, thêm ảnh đã phục hồi (và ảnh hiệu ứng) của các cảnh S01–S04 vào bộ sưu tập rồi thử các câu trong `queries.csv`:
cảnh mong đợi nên nằm trong top-K.

## Nguồn ảnh

Ảnh **không do nhóm tự chụp**; được tải từ các repo công khai dưới đây và chỉ dùng cho mục đích học tập.
Đường dẫn gốc của từng ảnh nằm trong trường `original` của `manifest.json`.

{src_rows}

Đề cho phép dùng ảnh tự chụp hoặc ảnh được phép sử dụng; nếu nộp kèm bộ ảnh này, ghi rõ nguồn như trên
(hoặc chỉ nộp script `python/scripts/prepare_inputs.py` như "cách lấy ảnh"). Nên bổ sung 1–2 bộ ảnh tự chụp bằng điện thoại
(2–3 ảnh lia ngang cùng cảnh, chồng lấp ~40–60%) và đặt theo cùng cấu trúc `scenes/Sxx_<ten>/clean/viewN.jpg`.
"""


def write_readme(scenes_info, n_coll, e02):
    scene_rows = "\n".join(f"| {s['id']} | {s['views']} | {s['type']} | {s['description']} |" for s in scenes_info)
    deg_rows = "\n".join(f"| {k} | {v} |" for k, v in DEGRADATIONS.items())
    src_rows = "\n".join(f"- **{v[1]}** – {v[0]}" for v in SRC.values())
    txt = README_TEMPLATE.format(min_color=MIN_COLOR_FRACTION, seed=SEED, max_side=MAX_SIDE, scene_rows=scene_rows, deg_rows=deg_rows,
                                 src_rows=src_rows, n_coll=n_coll, e02=e02)
    with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8") as f:
        f.write(txt)


def make_preview(scenes_info):
    rows = []
    kinds = ["clean", "noise", "blur", "jpeg", "uneven_light"]
    th = 150
    for s in scenes_info:
        tiles = []
        for i in range(1, s["views"] + 1):
            tiles.append(cv2.imread(os.path.join(OUT, "scenes", s["id"], "clean", f"view{i}.jpg")))
        for k in kinds[1:]:
            tiles.append(cv2.imread(os.path.join(OUT, "scenes", s["id"], k, "view1.jpg")))
        labels = [f"clean v{i}" for i in range(1, s["views"] + 1)] + [f"{k} v1" for k in kinds[1:]]
        row = []
        for t, lab in zip(tiles, labels):
            r = th / t.shape[0]
            t = cv2.resize(t, (int(t.shape[1] * r), th), interpolation=cv2.INTER_AREA)
            t = cv2.copyMakeBorder(t, 0, 22, 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            cv2.putText(t, lab, (4, th + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
            row.append(t)
        row = np.hstack(row)
        head = np.full((24, row.shape[1], 3), 255, np.uint8)
        cv2.putText(head, s["id"], (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 60, 0), 1, cv2.LINE_AA)
        rows.append(np.vstack([head, row]))
    W = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 4, 0, W - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]
    cv2.imwrite(os.path.join(OUT, "_preview.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
