import io
import os
import re
import base64
from flask import Flask, request, jsonify
from PIL import Image, ImageFilter

# Pillow 10+ ভার্সনে ddddocr-এর ANTIALIAS এরর ফিক্স
if not hasattr(Image, "ANTIALIAS"):
    Image.ANTIALIAS = Image.Resampling.LANCZOS

import ddddocr

app = Flask(__name__)

# সার্ভার স্টার্ট হওয়ার সময় একবারই মডেল মেমোরিতে লোড হবে (~0.05s ইনফারেন্স)
ocr_std = ddddocr.DdddOcr(show_ad=False)
ocr_beta = ddddocr.DdddOcr(show_ad=False, beta=True)

API_SECRET = os.environ.get("API_SECRET", "").strip()


def to_clean_png_bytes(raw_bytes: bytes, denoise: bool = False) -> bytes:
    img = Image.open(io.BytesIO(raw_bytes))
    if img.mode in ("RGBA", "LA", "P"):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
    else:
        bg = img.convert("RGB")

    if denoise:
        # স্টিপল নয়েজ ডট হালকা ক্লিন করার জন্য
        bg = bg.filter(ImageFilter.MedianFilter(size=3))

    buf = io.BytesIO()
    bg.save(buf, format="PNG")
    return buf.getvalue()


def parse_math(raw_text: str):
    if not raw_text:
        return ""

    text = re.sub(r"[\r\n]+", " ", str(raw_text)).strip()
    expr = re.split(r"[=\?]", text)[0].strip()

    replacements = {
        "—": "-", "–": "-", "−": "-", "_": "-", "~": "-",
        "t": "+", "T": "+", "x": "+", "X": "+", "*": "+", "×": "+", "†": "+",
        "O": "0", "o": "0", "Q": "0", "D": "0",
        "l": "1", "I": "1", "|": "1", "!": "1",
        "Z": "2", "z": "2",
        "S": "5", "s": "5",
        "B": "8",
    }
    for k, v in replacements.items():
        expr = expr.replace(k, v)

    expr = re.sub(r"[^0-9\+\-\s]", " ", expr)
    expr = re.sub(r"\s+", " ", expr).strip()

    if not expr or expr[0] in "+-":
        return ""

    m = re.match(r"^(\d{1,2})\s*([\+\-])\s*(\d{1,2})\b", expr)
    if not m:
        return ""

    n1, op, n2 = int(m.group(1)), m.group(2), int(m.group(3))
    ans = (n1 + n2) if op == "+" else (n1 - n2)
    if 0 <= ans <= 200:
        return str(ans)
    return ""


@app.route("/", methods=["GET"])
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": True, "engine": "ddddocr-ready"})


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
        clean_png = to_clean_png_bytes(img_bytes, denoise=False)
    except Exception as e:
        return jsonify({"status": False, "error": f"Invalid image: {e}"}), 400

    tried_texts = []

    # ১. স্ট্যান্ডার্ড মডেল (ক্লিন PNG)
    t1 = ocr_std.classification(clean_png)
    ans1 = parse_math(t1)
    if ans1:
        return jsonify({"status": True, "text": t1, "ans": ans1, "model": "std"})
    if t1:
        tried_texts.append(t1)

    # ২. বেটা মডেল (ক্লিন PNG)
    t2 = ocr_beta.classification(clean_png)
    ans2 = parse_math(t2)
    if ans2:
        return jsonify({"status": True, "text": t2, "ans": ans2, "model": "beta"})
    if t2:
        tried_texts.append(t2)

    # ৩. ডিনয়েজড PNG + বেটা/স্ট্যান্ডার্ড ফলব্যাক
    denoised_png = to_clean_png_bytes(img_bytes, denoise=True)
    for name, model in (("beta_dn", ocr_beta), ("std_dn", ocr_std)):
        t = model.classification(denoised_png)
        ans = parse_math(t)
        if ans:
            return jsonify({"status": True, "text": t, "ans": ans, "model": name})
        if t:
            tried_texts.append(t)

    return jsonify({
        "status": False,
        "text": " / ".join(dict.fromkeys(tried_texts)),
        "ans": "",
        "error": "Math expression not detected"
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port)
