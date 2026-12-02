import io
import os
import re
import base64
import cv2
import numpy as np
from flask import Flask, request, jsonify
from PIL import Image

# Pillow 10+ ভার্সনে ddddocr-এর ANTIALIAS ফিক্স
if not hasattr(Image, "ANTIALIAS"):
    Image.ANTIALIAS = Image.Resampling.LANCZOS

import ddddocr

app = Flask(__name__)

# Render 512MB RAM-এর জন্য মাত্র ১টি হালকা মডেল (Zero Swapping, ~0.03s স্পিড)
ocr_digits = ddddocr.DdddOcr(show_ad=False, beta=True)
if hasattr(ocr_digits, "set_ranges"):
    ocr_digits.set_ranges(0)  # শুধু 0-9 ডিজিট রিড করবে

API_SECRET = os.environ.get("API_SECRET", "").strip()


def load_rgb_image(raw_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(raw_bytes))
    if img.mode in ("RGBA", "LA", "P"):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
    else:
        bg = img.convert("RGB")
    return np.array(bg, dtype=np.uint8)


def build_solid_mask(rgb: np.ndarray) -> np.ndarray:
    h, w, _ = rgb.shape

    # চারপাশের বর্ডার থেকে ব্যাকগ্রাউন্ড রঙ নির্ণয়
    border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0)
    bg_color = np.median(border, axis=0).astype(np.float32)

    # ব্যাকগ্রাউন্ড থেকে কালার ডিসট্যান্স ম্যাপ
    dist = np.linalg.norm(rgb.astype(np.float32) - bg_color, axis=2)
    dist_u8 = np.clip(dist * (255.0 / 442.0), 0, 255).astype(np.uint8)

    thresh_val, _ = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh_val = max(26, int(thresh_val))
    mask = (dist_u8 >= thresh_val).astype(np.uint8) * 255

    # ছড়ানো ক্ষুদ্র নয়েজ ডট মুছে ফেলা
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    clean = np.zeros_like(mask)
    for i in range(1, num_labels):
        y = stats[i, cv2.CC_STAT_TOP]
        bh = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]
        near_edge = (y <= 2 or (y + bh) >= h - 2)
        if area <= 4 or (near_edge and area <= 8):
            continue
        clean[labels == i] = 255

    # Morphological Closing: স্টিপল সাদা ডট ভরাট করে অক্ষর সলিড করা
    k_sq = np.ones((3, 3), np.uint8)
    k_cr = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    dilated = cv2.dilate(clean, k_sq, iterations=1)
    closed = cv2.erode(dilated, k_cr, iterations=1)
    return closed


def tighten_box(mask: np.ndarray, x1: int, y1: int, x2: int, y2: int):
    sub = mask[y1:y2 + 1, x1:x2 + 1]
    ys, xs = np.where(sub > 0)
    if len(xs) < 8:
        return None
    return {
        "x1": int(x1 + xs.min()),
        "y1": int(y1 + ys.min()),
        "x2": int(x1 + xs.max()),
        "y2": int(y1 + ys.max()),
        "area": int(len(xs)),
    }


def split_wide_box(mask: np.ndarray, box: dict, med_h: float, depth: int = 0):
    bw = box["x2"] - box["x1"] + 1
    bh = box["y2"] - box["y1"] + 1
    if depth >= 2 or bh < max(8, int(med_h * 0.55)) or bw <= max(16, int(med_h * 1.24)):
        return [box]

    sub = (mask[box["y1"]:box["y2"] + 1, box["x1"]:box["x2"] + 1] > 0).astype(np.int32)
    col_sums = sub.sum(axis=0)

    s_idx = int(bw * 0.28)
    e_idx = max(s_idx + 1, int(bw * 0.72))
    center = bw / 2.0

    best_rel = min(range(s_idx, e_idx), key=lambda i: (col_sums[i], abs(i - center)))
    split_x = box["x1"] + best_rel

    left = tighten_box(mask, box["x1"], box["y1"], split_x, box["y2"])
    right = tighten_box(mask, split_x + 1, box["y1"], box["x2"], box["y2"])
    if not left or not right:
        return [box]

    return split_wide_box(mask, left, med_h, depth + 1) + split_wide_box(mask, right, med_h, depth + 1)


def extract_char_boxes(closed: np.ndarray):
    h, w = closed.shape
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)

    comps = []
    for i in range(1, num_labels):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])

        if area < 8 or bw < 2 or bh < 2:
            continue
        if bw > w * 0.72 and bh <= 3:
            continue
        if bh > h * 0.95 and bw <= 2:
            continue

        comps.append({"x1": x, "y1": y, "x2": x + bw - 1, "y2": y + bh - 1, "area": area})

    if not comps:
        return [], 0.0, 0.0

    # মূল টেক্সট ব্যান্ডের বাইরের নয়েজ বাদ
    tall = [c for c in comps if (c["y2"] - c["y1"] + 1) >= max(8, int(h * 0.28)) and c["area"] >= 22]
    if tall:
        band_min_y = min(c["y1"] for c in tall)
        band_max_y = max(c["y2"] for c in tall)
        filtered = [c for c in comps if (band_min_y - 5) <= ((c["y1"] + c["y2"]) / 2.0) <= (band_max_y + 5)]
        if filtered:
            comps = filtered

    # ভার্টিকালি অ্যালাইনড অংশ মার্জ ('=' এর দুই দাগ বা '?' এর ডট)
    comps.sort(key=lambda c: c["x1"])
    merged = []
    for c in comps:
        did_merge = False
        for idx in range(len(merged) - 1, -1, -1):
            m = merged[idx]
            w1 = m["x2"] - m["x1"] + 1
            w2 = c["x2"] - c["x1"] + 1
            ov_x = min(m["x2"], c["x2"]) - max(m["x1"], c["x1"]) + 1
            gap_y = max(c["y1"] - m["y2"], m["y1"] - c["y2"])
            comb_h = max(m["y2"], c["y2"]) - min(m["y1"], c["y1"]) + 1
            if ov_x > 0 and (ov_x / min(w1, w2)) >= 0.30 and gap_y <= max(12, int(h * 0.35)) and comb_h <= int(h * 0.92):
                merged[idx] = {
                    "x1": min(m["x1"], c["x1"]),
                    "y1": min(m["y1"], c["y1"]),
                    "x2": max(m["x2"], c["x2"]),
                    "y2": max(m["y2"], c["y2"]),
                    "area": m["area"] + c["area"],
                }
                did_merge = True
                break
        if not did_merge:
            merged.append(c)

    # গড় উচ্চতা ও এরিয়া
    full_boxes = [b for b in merged if (b["y2"] - b["y1"] + 1) >= max(8, int(h * 0.28)) and b["area"] >= 22]
    med_h = float(np.median([b["y2"] - b["y1"] + 1 for b in full_boxes])) if full_boxes else max(12.0, h * 0.45)
    med_area = float(np.median([b["area"] for b in full_boxes])) if full_boxes else max(40.0, med_h * med_h * 0.35)

    # পাশাপাশি ভেঙে যাওয়া ক্ষুদ্র ফ্র্যাগমেন্ট জোড়া দেওয়া (+, =, ?)
    merged.sort(key=lambda b: b["x1"])
    max_gap_x = max(4, int(round(med_h * 0.24)))
    max_comb_w = max(16, int(round(med_h * 1.05)))

    while len(merged) > 1:
        best_i = -1
        best_gap = 9999
        for i in range(len(merged) - 1):
            a, b = merged[i], merged[i + 1]
            aw, ah = a["x2"] - a["x1"] + 1, a["y2"] - a["y1"] + 1
            bw, bh = b["x2"] - b["x1"] + 1, b["y2"] - b["y1"] + 1

            a_full = (ah >= med_h * 0.72 and aw >= med_h * 0.38 and a["area"] >= med_area * 0.45)
            b_full = (bh >= med_h * 0.72 and bw >= med_h * 0.38 and b["area"] >= med_area * 0.45)
            if a_full and b_full:
                continue

            gap_x = b["x1"] - a["x2"] - 1
            comb_w = max(a["x2"], b["x2"]) - min(a["x1"], b["x1"]) + 1
            comb_h = max(a["y2"], b["y2"]) - min(a["y1"], b["y1"]) + 1
            if gap_x <= max_gap_x and comb_w <= max_comb_w and comb_h <= int(h * 0.92):
                if gap_x < best_gap:
                    best_gap = gap_x
                    best_i = i

        if best_i == -1:
            break

        a, b = merged[best_i], merged[best_i + 1]
        merged[best_i] = {
            "x1": min(a["x1"], b["x1"]),
            "y1": min(a["y1"], b["y1"]),
            "x2": max(a["x2"], b["x2"]),
            "y2": max(a["y2"], b["y2"]),
            "area": a["area"] + b["area"],
        }
        merged.pop(best_i + 1)

    # জোড়া লাগা সংখ্যা আলাদা করা
    final_boxes = []
    for b in merged:
        bw = b["x2"] - b["x1"] + 1
        bh = b["y2"] - b["y1"] + 1
        if b["area"] < 12 and bw < 6 and bh < 6:
            continue
        final_boxes.extend(split_wide_box(closed, b, med_h))

    final_boxes.sort(key=lambda b: b["x1"])
    return final_boxes, med_h, med_area


def score_operator_box(closed: np.ndarray, box: dict, med_h: float):
    bw = box["x2"] - box["x1"] + 1
    bh = box["y2"] - box["y1"] + 1
    ar = bw / max(1.0, float(bh))
    hr = bh / max(1.0, med_h)

    # ১. মাইনাস ('-') স্কোর: ছোট চ্যাপ্টা আনুভূমিক দাগ
    if hr < 0.48 and ar > 1.15:
        minus_score = 1.7 + min(ar, 4.0) * 0.18 - hr
    elif hr < 0.58 and ar > 1.50:
        minus_score = 1.25
    else:
        minus_score = 0.0

    # ২. প্লাস ('+') স্কোর: মাঝখানে ক্রস + চার কোনা ফাঁকা + সিমেট্রি
    crop = (closed[box["y1"]:box["y2"] + 1, box["x1"]:box["x2"] + 1] > 0).astype(np.float32)
    grid = cv2.resize(crop, (21, 21), interpolation=cv2.INTER_AREA)

    center_row = float(grid[8:13, :].mean())
    center_col = float(grid[:, 8:13].mean())
    core = float(grid[8:13, 8:13].mean())

    tl = float(grid[0:6, 0:6].mean())
    tr = float(grid[0:6, 15:21].mean())
    bl = float(grid[15:21, 0:6].mean())
    br = float(grid[15:21, 15:21].mean())
    corners_mean = (tl + tr + bl + br) / 4.0
    corners_max = max(tl, tr, bl, br)

    h_sym = 1.0 - float(np.abs(grid - np.fliplr(grid)).mean())
    v_sym = 1.0 - float(np.abs(grid - np.flipud(grid)).mean())

    plus_score = (
        min(center_row, center_col) * 1.2
        + core * 0.55
        + (h_sym + v_sym) * 0.45
        - corners_mean * 2.6
        - corners_max * 0.85
    )
    if 0.60 <= ar <= 1.45:
        plus_score += 0.25
    if 0.48 <= hr <= 0.94:
        plus_score += 0.15

    if minus_score >= plus_score:
        return "-", minus_score
    return "+", plus_score


def render_boxes_png(closed: np.ndarray, boxes: list) -> bytes:
    x1 = min(b["x1"] for b in boxes)
    y1 = min(b["y1"] for b in boxes)
    x2 = max(b["x2"] for b in boxes)
    y2 = max(b["y2"] for b in boxes)

    # সাদা ব্যাকগ্রাউন্ডে কালো সলিড টেক্সট
    sub = closed[y1:y2 + 1, x1:x2 + 1]
    inv = np.where(sub > 0, 0, 255).astype(np.uint8)

    bh, bw = inv.shape
    scale = max(1.5, min(3.0, 44.0 / max(1, bh)))
    nw = max(8, int(round(bw * scale)))
    nh = max(12, int(round(bh * scale)))
    resized = cv2.resize(inv, (nw, nh), interpolation=cv2.INTER_AREA)

    pad = 16
    canvas = np.full((nh + pad * 2, nw + pad * 2), 255, dtype=np.uint8)
    canvas[pad:pad + nh, pad:pad + nw] = resized

    ok, buf = cv2.imencode(".png", canvas)
    return buf.tobytes() if ok else b""


def read_digit_group(closed: np.ndarray, boxes: list) -> str:
    if not boxes:
        return ""

    # প্রথমে পুরো সংখ্যা একসাথে রিড
    png = render_boxes_png(closed, boxes)
    txt = re.sub(r"\D", "", str(ocr_digits.classification(png)))
    if len(txt) == len(boxes):
        return txt

    # বক্স সংখ্যার সাথে না মিললে প্রতি ডিজিট আলাদা করে রিড
    digits = []
    for b in boxes:
        s_png = render_boxes_png(closed, [b])
        s_txt = re.sub(r"\D", "", str(ocr_digits.classification(s_png)))
        if s_txt:
            digits.append(s_txt[0])
    joined = "".join(digits)
    if len(joined) == len(boxes):
        return joined

    return txt if (1 <= len(txt) <= 2) else joined[:2]


def solve_bdris_captcha(raw_bytes: bytes):
    rgb = load_rgb_image(raw_bytes)
    closed = build_solid_mask(rgb)
    boxes, med_h, med_area = extract_char_boxes(closed)

    # দুই প্রান্তের ক্ষুদ্র বাড়তি নয়েজ বাদ
    while len(boxes) > 5 and boxes[0]["area"] < med_area * 0.18 and (boxes[0]["y2"] - boxes[0]["y1"] + 1) < med_h * 0.45:
        boxes.pop(0)
    while len(boxes) > 5 and boxes[-1]["area"] < med_area * 0.18 and (boxes[-1]["y2"] - boxes[-1]["y1"] + 1) < med_h * 0.45:
        boxes.pop()

    if len(boxes) < 4:
        return False, "", "", f"Too few boxes ({len(boxes)})"

    # ডানদিকের '=' এবং '?' বাদ দিয়ে শুধু [N1 op N2] আলাদা করা
    last_h = boxes[-1]["y2"] - boxes[-1]["y1"] + 1
    if len(boxes) >= 5:
        expr_boxes = boxes[:-2]
    elif last_h < med_h * 0.65:
        expr_boxes = boxes[:-1]
    else:
        expr_boxes = boxes

    m = len(expr_boxes)
    if m < 3 or m > 5:
        return False, "", "", f"Unexpected expr boxes ({m}/{len(boxes)})"

    # অপারেটরের সম্ভাব্য পজিশন (3 বক্স -> idx 1, 5 বক্স -> idx 2, 4 বক্স -> idx 1 বা 2)
    if m == 3:
        cand_indices = [1]
    elif m == 5:
        cand_indices = [2]
    else:
        cand_indices = [1, 2]

    best_idx = cand_indices[0]
    best_op = "+"
    best_score = -999.0

    for idx in cand_indices:
        op, sc = score_operator_box(closed, expr_boxes[idx], med_h)
        if sc > best_score:
            best_score = sc
            best_op = op
            best_idx = idx

    left_boxes = expr_boxes[:best_idx]
    right_boxes = expr_boxes[best_idx + 1:]

    n1_str = read_digit_group(closed, left_boxes)
    n2_str = read_digit_group(closed, right_boxes)

    if not n1_str.isdigit() or not n2_str.isdigit():
        return False, f"{n1_str}{best_op}{n2_str}", "", "Digit OCR failed"

    n1, n2 = int(n1_str), int(n2_str)
    ans = (n1 + n2) if best_op == "+" else (n1 - n2)

    # নেগেটিভ হলে (যেমন বিয়োগে ভুল) মাইনাস-প্লাস যাচাই
    if ans < 0:
        if best_op == "-":
            best_op = "+"
            ans = n1 + n2
        else:
            return False, f"{n1}{best_op}{n2}", "", "Negative result"

    return True, f"{n1}{best_op}{n2}=?", str(ans), None


@app.route("/", methods=["GET"])
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": True, "engine": "opencv+ddddocr-digits-ready"})


@app.route("/solve", methods=["POST"])
def solve():
    if API_SECRET and request.headers.get("X-API-KEY", "") != API_SECRET:
        return jsonify({"status": False, "error": "Unauthorized"}), 401

    img_bytes = b""
    if "file" in request.files:
        img_bytes = request.files["file"].read()
    elif request.is_json:
        data = request.get_json(silent=True) or {}
        b64 = str(data.get("image", ""))
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        if b64:
            try:
                img_bytes = base64.b64decode(b64)
            except Exception:
                return jsonify({"status": False, "error": "Invalid base64"}), 400
    else:
        img_bytes = request.get_data()

    if not img_bytes or len(img_bytes) < 20:
        return jsonify({"status": False, "error": "Empty image data"}), 400

    try:
        ok, text, ans, err = solve_bdris_captcha(img_bytes)
        if ok:
            return jsonify({"status": True, "text": text, "ans": ans})
        return jsonify({"status": False, "text": text, "ans": "", "error": err or "Solve failed"})
    except Exception as e:
        return jsonify({"status": False, "text": "", "ans": "", "error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port)
