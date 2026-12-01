#!/usr/bin/env python
"""
Run Calligrapher on Manga109 / COO onomatopoeia and save sample sheets.

For each SFX in a manifest it:
  1. crops a square window around the SFX polygon (with context margin),
  2. builds the inpaint mask (the polygon, dilated) and a style reference
     (the original SFX, outside-polygon pixels set to white),
  3. asks Calligrapher to fill the mask with the English word in the
     reference's style, and
  4. pastes the result back into the original crop (feathered, inside the mask).

Two modes:
  --mode plain  Calligrapher as released (FLUX.1-Fill-dev + style adapter).
                The reference is also pasted above the image as an in-context strip,
                like the repo's infer_calligrapher_self_custom.py.
  --mode glyph  Calligrapher + TextFLUX LoRA. A rendered glyph image
                (white English letters on black, laid out inside the mask) is placed
                left of the image, like the repo's multilingual demo. This is the
                path where our own layout (curved baseline etc.) can be fed in later.
  --mode glyphstrip  EXPERIMENTAL. Glyph mode plus the reference strip from plain mode,
                placed above the panel half: canvas = [black | strip] over [glyph | panel].
                Neither Calligrapher nor TextFLUX was trained on this layout; it tests
                whether the strip carries fill/outline style through to glyph mode.

Run it from (or point --repo at) a clone of github.com/Calligrapher2025/Calligrapher
with path_dict.json filled in. See README.md next to this file.

Manifest: JSON Lines, one SFX per line:
  {"id": "ARMS_p012_s03", "image": "images/ARMS/012.jpg",
   "polygon": [[x, y], ...], "ja": "ドドド", "en": "RUMBLE", "book": "ARMS"}
  - polygon in page pixel coordinates; "en" and "book" are optional.
  - "image" may be relative to --image-root.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sfx_glossary import lookup  # noqa: E402

WHITE = (255, 255, 255)


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def load_manifest(path, image_root):
    recs = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            r = json.loads(line)
            for k in ("id", "image", "polygon", "ja"):
                if k not in r:
                    raise ValueError(f"{path}:{ln}: missing field '{k}'")
            if image_root and not os.path.isabs(r["image"]):
                r["image"] = os.path.join(image_root, r["image"])
            r["polygon"] = np.asarray(r["polygon"], dtype=np.float32).reshape(-1, 2)
            recs.append(r)
    return recs


def select_records(recs, min_side, max_n, per_book, seed, shorten=True):
    """Keep SFX that are big enough and have an English word; spread across books."""
    keep, skipped_small, skipped_word = [], 0, 0
    for r in recs:
        x0, y0 = r["polygon"].min(0)
        x1, y1 = r["polygon"].max(0)
        if max(x1 - x0, y1 - y0) < min_side:
            skipped_small += 1
            continue
        if r.get("en"):
            en, src = r["en"], "manifest"
        else:
            en, src = lookup(r["ja"], with_source=True)
        if not en:
            skipped_word += 1
            continue
        r["en"], r["en_source"] = en.upper(), src
        if shorten:
            r["en"] = shorten_repeats(r["en"])
        keep.append(r)
    rng = random.Random(seed)
    rng.shuffle(keep)
    out, count = [], {}
    for r in keep:
        b = r.get("book", "")
        if per_book and count.get(b, 0) >= per_book:
            continue
        count[b] = count.get(b, 0) + 1
        out.append(r)
        if max_n and len(out) >= max_n:
            break
    print(f"[select] {len(recs)} records -> {len(out)} selected "
          f"({skipped_small} too small, {skipped_word} no English word)")
    return out


def select_by_ids(recs, ids_arg, shorten=True):
    """Pick SFX by id, in the order given. English from the manifest or the glossary."""
    if os.path.isfile(ids_arg):
        with open(ids_arg, encoding="utf-8") as f:
            ids = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    else:
        ids = [x.strip() for x in ids_arg.split(",") if x.strip()]
    by_id = {r["id"]: r for r in recs}
    out = []
    for i in ids:
        if i not in by_id:
            print(f"[ids] {i}: not in manifest, skipped")
            continue
        r = by_id[i]
        if r.get("en"):
            en, src = r["en"], "manifest"
        else:
            en, src = lookup(r["ja"], with_source=True)
        if not en:
            print(f"[ids] {i} ({r['ja']}): no English word; add \"en\" to its manifest line. Skipped")
            continue
        r["en"], r["en_source"] = en.upper(), src
        if shorten:
            r["en"] = shorten_repeats(r["en"])
        out.append(r)
    print(f"[ids] {len(out)} of {len(ids)} ids selected")
    return out


def shorten_repeats(en):
    """Shorten an English SFX made of one repeated word, since long repeats get
    garbled: KLANG KLANG -> KLANG, BAM BAM BAM -> BAM BAM. Repeats of very short
    words (HA HA) are kept."""
    words = en.split()
    if len(words) >= 2 and len(set(words)) == 1:
        if len(words) == 2:
            return en if len(words[0]) <= 2 else words[0]
        return " ".join(words[:2])
    return en


def square_window(poly, page_w, page_h, margin):
    """Square window (x0, y0, side) around the polygon, shifted to stay on the page."""
    x0, y0 = poly.min(0)
    x1, y1 = poly.max(0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = int(math.ceil(max(x1 - x0, y1 - y0) * margin))
    side = max(side, 64)
    wx = int(round(cx - side / 2))
    wy = int(round(cy - side / 2))
    if side <= page_w:
        wx = min(max(wx, 0), page_w - side)
    if side <= page_h:
        wy = min(max(wy, 0), page_h - side)
    return wx, wy, side


def crop_window(img, wx, wy, side):
    """Crop a square window, padding with white where it leaves the page."""
    canvas = Image.new("RGB", (side, side), WHITE)
    src = img.crop((max(wx, 0), max(wy, 0), min(wx + side, img.width), min(wy + side, img.height)))
    canvas.paste(src, (max(-wx, 0), max(-wy, 0)))
    return canvas


def poly_mask(poly, w, h):
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 255)
    return m


def pad_to_aspect(img, max_h_over_w=1.0, fill=WHITE):
    """Pad (never crop) so that height/width <= max_h_over_w; keeps tall SFX from
    making a huge context strip."""
    w, h = img.size
    if h / w <= max_h_over_w:
        return img
    new_w = int(math.ceil(h / max_h_over_w))
    canvas = Image.new("RGB", (new_w, h), fill)
    canvas.paste(img, ((new_w - w) // 2, 0))
    return canvas


def pad_square(img, fill=WHITE):
    w, h = img.size
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), fill)
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas


def make_inputs(rec, size, margin, dilate_frac, ref_mode):
    page = Image.open(rec["image"]).convert("RGB")
    poly = rec["polygon"]
    wx, wy, side = square_window(poly, page.width, page.height, margin)
    crop = crop_window(page, wx, wy, side)                      # native resolution
    poly_c = poly - np.array([wx, wy], np.float32)              # polygon in crop coords

    # model-resolution source and mask
    scale = size / side
    source = crop.resize((size, size), Image.LANCZOS)
    m = poly_mask(poly_c * scale, size, size)
    k = max(3, int(round(dilate_frac * size)) | 1)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    mask = Image.fromarray(m).convert("RGB")

    # style reference: tight bbox of the SFX on the original page
    x0, y0 = np.floor(poly.min(0)).astype(int)
    x1, y1 = np.ceil(poly.max(0)).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, page.width), min(y1, page.height)
    ref = page.crop((x0, y0, x1, y1))
    if ref_mode == "polygon_white":
        pm = poly_mask(poly - np.array([x0, y0], np.float32), ref.width, ref.height)
        ref_np = np.array(ref)
        ref_np[pm == 0] = 255
        ref = Image.fromarray(ref_np)

    return {
        "crop": crop, "window": (wx, wy, side),
        "source": source, "mask": mask, "mask_np": m, "ref": ref,
    }


# ----------------------------------------------------------------------------
# glyph layout (white letters on black, inside the mask) for --mode glyph
# ----------------------------------------------------------------------------
def _load_font(font_path, size):
    for p in [font_path, "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        if p and os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _fit_font(font_path, text, max_w, max_h):
    lo, hi = 4, 400
    while lo < hi:
        mid = (lo + hi + 1) // 2
        f = _load_font(font_path, mid)
        l, t, r, b = f.getbbox(text)
        if r - l <= max_w and b - t <= max_h:
            lo = mid
        else:
            hi = mid - 1
    return _load_font(font_path, lo)


def render_glyph(mask_np, text, font_path, stack_angle=45):
    """Lay the English word out inside the mask's minimum-area rectangle.
    One line rotated with the box, unless the box is steeper than `stack_angle`
    degrees from horizontal, in which case letters are stacked upright top to
    bottom (common in manga lettering) instead of writing the word sideways.
    stack_angle=80 reproduces the original rule (stack only near-vertical boxes).
    This is a straight-line placeholder for the curved-baseline layout."""
    vertical_deg = 90 - stack_angle
    h, w = mask_np.shape
    canvas = Image.new("RGB", (w, h), (0, 0, 0))
    cnts, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return canvas
    cnt = max(cnts, key=cv2.contourArea)
    (cx, cy), _, _ = cv2.minAreaRect(cnt)
    pts = cv2.boxPoints(cv2.minAreaRect(cnt))
    e1, e2 = pts[1] - pts[0], pts[2] - pts[1]
    long_e, short_len = (e1, np.linalg.norm(e2)) if np.linalg.norm(e1) >= np.linalg.norm(e2) else (e2, np.linalg.norm(e1))
    long_len = float(np.linalg.norm(long_e))
    ang = math.degrees(math.atan2(long_e[1], long_e[0]))       # image coords (y down)
    if ang > 90:
        ang -= 180
    if ang <= -90:
        ang += 180

    if abs(abs(ang) - 90) <= vertical_deg:                     # tall box -> stacked letters
        letters = list(text)
        n = len(letters)
        cell = min(short_len * 0.85, long_len * 0.92 / max(n, 1))
        font = _fit_font(font_path, "W", cell, cell)
        layer = Image.new("RGBA", (int(short_len) + 2, int(long_len) + 2), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        total = cell * n
        y = (layer.height - total) / 2
        for ch in letters:
            if ch != " ":
                d.text((layer.width / 2, y + cell / 2), ch, font=font, fill=(255, 255, 255, 255), anchor="mm")
            y += cell
        canvas.paste(layer, (int(cx - layer.width / 2), int(cy - layer.height / 2)), layer)
        return canvas

    font = _fit_font(font_path, text, long_len * 0.92, short_len * 0.8)
    l, t, r, b = font.getbbox(text)
    layer = Image.new("RGBA", (int(r - l) + 4, int(b - t) + 4), (0, 0, 0, 0))
    ImageDraw.Draw(layer).text((2 - l, 2 - t), text, font=font, fill=(255, 255, 255, 255))
    layer = layer.rotate(-ang, expand=True, resample=Image.BICUBIC)
    canvas.paste(layer, (int(cx - layer.width / 2), int(cy - layer.height / 2)), layer)
    return canvas


# ----------------------------------------------------------------------------
# paste back
# ----------------------------------------------------------------------------
def paste_back(crop, result, mask_np, gray=True, feather_frac=0.01):
    side = crop.width
    res = result.resize((side, side), Image.LANCZOS)
    if gray:
        res = res.convert("L").convert("RGB")
    a = cv2.resize(mask_np, (side, side), interpolation=cv2.INTER_NEAREST).astype(np.float32) / 255.0
    k = max(3, int(round(feather_frac * side)) | 1)
    a = cv2.GaussianBlur(a, (k, k), 0)[..., None]
    out = np.array(crop, np.float32) * (1 - a) + np.array(res, np.float32) * a
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


# ----------------------------------------------------------------------------
# sheets
# ----------------------------------------------------------------------------
def _tile(img, s):
    img = img.convert("RGB")
    t = Image.new("RGB", (s, s), (235, 235, 235))
    im = img.copy()
    im.thumbnail((s, s), Image.LANCZOS)
    t.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
    return t


def sample_row(panels, labels, title, s=256, font_path=None):
    font = _load_font(font_path, 16)
    head = 26
    row = Image.new("RGB", (s * len(panels), s + head * 2), WHITE)
    d = ImageDraw.Draw(row)
    d.text((6, 4), title, fill=(0, 0, 0), font=font)
    for i, (p, lab) in enumerate(zip(panels, labels)):
        row.paste(_tile(p, s), (i * s, head))
        d.text((i * s + 6, head + s + 4), lab, fill=(60, 60, 60), font=font)
    return row


def stack_rows(rows, run_dir, per_page=10):
    """Save rows as sheet_00.jpg, sheet_01.jpg, ... with per_page rows each."""
    for k in range(0, len(rows), per_page):
        page = rows[k:k + per_page]
        w = max(r.width for r in page)
        h = sum(r.height for r in page)
        sheet = Image.new("RGB", (w, h), WHITE)
        y = 0
        for r in page:
            sheet.paste(r, (0, y))
            y += r.height
        sheet.save(os.path.join(run_dir, f"sheet_{k // per_page:02d}.jpg"), quality=92)


def overlay_mask(source, mask_np):
    s = np.array(source).astype(np.float32)
    m = (mask_np > 0)[..., None]
    tint = np.array([255, 80, 80], np.float32)
    s = np.where(m, s * 0.55 + tint * 0.45, s)
    return Image.fromarray(s.astype(np.uint8))


# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------
def load_model(repo, mode, memory):
    import torch
    sys.path.insert(0, repo)
    from models.transformer_flux_inpainting import FluxTransformer2DModel
    from pipeline_calligrapher import CalligrapherPipeline
    from models.calligrapher import Calligrapher

    with open(os.path.join(repo, "path_dict.json")) as f:
        paths = json.load(f)

    t0 = time.time()
    transformer = FluxTransformer2DModel.from_pretrained(
        paths["base_model_path"], subfolder="transformer", torch_dtype=torch.bfloat16)
    pipe = CalligrapherPipeline.from_pretrained(
        paths["base_model_path"], transformer=transformer, torch_dtype=torch.bfloat16)

    if mode in ("glyph", "glyphstrip"):
        from safetensors.torch import load_file
        lora = load_file(paths["textflux_path"])
        pipe.load_lora_weights(lora)
        pipe.fuse_lora(lora_scale=1.0)
        pipe.unload_lora_weights()          # keeps the fused weights
        print("[model] TextFLUX LoRA fused")

    dev = "cuda"
    kw = dict(device=dev, num_tokens=128)
    if memory == "none":
        pipe.to(dev)
        model = Calligrapher(pipe, paths["image_encoder_path"], paths["calligrapher_path"], **kw)
    else:
        # Calligrapher.__init__ calls pipe.to(device), which would put the whole 12B
        # transformer on one GPU. Keep weights on CPU while it installs its adapters.
        pipe.to = lambda *a, **k: pipe
        try:
            model = Calligrapher(pipe, paths["image_encoder_path"], paths["calligrapher_path"], **kw)
        finally:
            del pipe.to
        pipe.transformer.to("cpu")          # adapters were created on the GPU
        torch.cuda.empty_cache()
        if memory == "seq":
            # 12 GB cards: stream weights layer by layer from CPU RAM (slow but fits).
            pipe.enable_sequential_cpu_offload(gpu_id=0)
        elif memory == "fp8":
            # 24 GB cards (experimental): fp8 weight storage + whole-model offload.
            pipe.transformer.enable_layerwise_casting(
                storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
            pipe.enable_model_cpu_offload(gpu_id=0)
        else:
            raise ValueError(memory)
    print(f"[model] loaded in {time.time() - t0:.0f}s (mode={mode}, memory={memory})")
    return model


def _dump(dump, img, msk, ref_enc):
    """Record exactly what the model receives (for --save-inputs)."""
    if dump is not None:
        dump.update(canvas=img, canvas_mask=msk, ref_enc=ref_enc)


def generate_plain(model, inp, en, size, steps, seed, dump=None):
    from utils import generate_context_reference_image, resize_img_and_pad
    ref_sq = pad_square(inp["ref"])
    ref_enc = resize_img_and_pad(ref_sq, (512, 512))
    ctx = generate_context_reference_image(pad_to_aspect(inp["ref"], 1.0), size)
    ch = ctx.height
    img = Image.new("RGB", (size, ch + size), WHITE)
    img.paste(ctx, (0, 0))
    img.paste(inp["source"], (0, ch))
    msk = Image.new("RGB", (size, ch + size), (0, 0, 0))
    msk.paste(inp["mask"], (0, ch))
    _dump(dump, img, msk, ref_enc)
    if model is None:
        return None
    out = model.generate(image=img, mask_image=msk, ref_image=ref_enc,
                         prompt=f"The text is '{en}'.", scale=1.0,
                         num_inference_steps=steps, width=size, height=ch + size, seed=seed)[0]
    return out.crop((0, ch, size, ch + size))


def generate_glyph(model, inp, glyph, en, size, steps, seed, guidance, dump=None):
    from utils import resize_img_and_pad
    from utils_multilingual import generate_prompt, prompt_template2
    ref_enc = resize_img_and_pad(pad_square(inp["ref"]), (512, 512))
    img = Image.fromarray(np.hstack([np.array(glyph), np.array(inp["source"])]))
    msk = Image.fromarray(np.hstack([np.zeros_like(np.array(inp["mask"])), np.array(inp["mask"])]))
    _dump(dump, img, msk, ref_enc)
    if model is None:
        return None
    out = model.generate(image=img, mask_image=msk, ref_image=ref_enc,
                         prompt=prompt_template2, prompt_2=generate_prompt([en]),
                         scale=1.0, guidance_scale=guidance, num_inference_steps=steps,
                         width=2 * size, height=size, seed=seed)[0]
    return out.crop((size, 0, 2 * size, size))


def generate_glyphstrip(model, inp, glyph, en, size, steps, seed, guidance, dump=None):
    """EXPERIMENTAL: glyph mode + plain mode's reference strip above the panel half.

        +---------+---------+
        |  black  |  strip  |   strip = reference, scaled to width `size` (kept)
        +---------+---------+
        |  glyph  |  panel  |   only the SFX mask on the panel is repainted
        +---------+---------+
    """
    from utils import generate_context_reference_image, resize_img_and_pad
    from utils_multilingual import generate_prompt, prompt_template2
    ref_enc = resize_img_and_pad(pad_square(inp["ref"]), (512, 512))
    ctx = generate_context_reference_image(pad_to_aspect(inp["ref"], 1.0), size)
    ch = ctx.height
    img = Image.new("RGB", (2 * size, ch + size), (0, 0, 0))
    img.paste(ctx, (size, 0))
    img.paste(glyph, (0, ch))
    img.paste(inp["source"], (size, ch))
    msk = Image.new("RGB", (2 * size, ch + size), (0, 0, 0))
    msk.paste(inp["mask"], (size, ch))
    _dump(dump, img, msk, ref_enc)
    if model is None:
        return None
    out = model.generate(image=img, mask_image=msk, ref_image=ref_enc,
                         prompt=prompt_template2, prompt_2=generate_prompt([en]),
                         scale=1.0, guidance_scale=guidance, num_inference_steps=steps,
                         width=2 * size, height=ch + size, seed=seed)[0]
    return out.crop((size, ch, 2 * size, ch + size))


def _repo_utils_available(repo):
    """True if the Calligrapher repo's utils can be imported (needed to build canvases)."""
    if repo not in sys.path:
        sys.path.insert(0, repo)
    try:
        import utils  # noqa: F401
        import utils_multilingual  # noqa: F401
        return True
    except Exception:
        return False


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--image-root", default="")
    ap.add_argument("--out", default="calli_out")
    ap.add_argument("--repo", default=".", help="path to the Calligrapher repo clone")
    ap.add_argument("--mode", choices=["plain", "glyph", "glyphstrip"], default="plain",
                    help="glyphstrip is experimental (glyph + reference strip)")
    ap.add_argument("--memory", choices=["seq", "fp8", "none"], default="seq",
                    help="seq: 12 GB cards; fp8: 24 GB cards (experimental); none: >=48 GB")
    ap.add_argument("--n", type=int, default=20, help="max SFX to process (before sharding)")
    ap.add_argument("--min-side", type=int, default=200, help="min longest side of SFX bbox, px")
    ap.add_argument("--per-book", type=int, default=3)
    ap.add_argument("--size", type=int, default=512, help="model resolution (512 or 768)")
    ap.add_argument("--margin", type=float, default=1.6, help="window side / SFX longest side")
    ap.add_argument("--dilate", type=float, default=0.03, help="mask dilation, fraction of size")
    ap.add_argument("--ref-mode", choices=["polygon_white", "bbox"], default="polygon_white")
    ap.add_argument("--font", default="", help="TTF for glyph layout (default: repo resources/Arial-Unicode-Regular.ttf)")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=30.0, help="glyph mode guidance scale")
    ap.add_argument("--seeds", type=int, default=2, help="samples per SFX")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--prep-only", action="store_true", help="build inputs + sheet, no model")
    ap.add_argument("--ids", default="",
                    help="run exactly these SFX ids (comma-separated, or a file with one id per line); "
                         "skips --n/--min-side/--per-book selection")
    ap.add_argument("--stack-angle", type=float, default=45,
                    help="glyph layout: stack letters upright when the SFX is steeper than this many "
                         "degrees from horizontal (80 = original behaviour)")
    ap.add_argument("--keep-repeats", action="store_true",
                    help="don't shorten repeated words (KLANG KLANG stays KLANG KLANG)")
    ap.add_argument("--no-save-inputs", action="store_true",
                    help="don't save the exact canvas/mask/reference the model receives")
    args = ap.parse_args()

    repo = os.path.abspath(args.repo)
    font = args.font or os.path.join(repo, "resources", "Arial-Unicode-Regular.ttf")
    all_recs = load_manifest(args.manifest, args.image_root)
    if args.ids:
        recs = select_by_ids(all_recs, args.ids, shorten=not args.keep_repeats)
    else:
        recs = select_records(all_recs, args.min_side, args.n, args.per_book, args.seed,
                              shorten=not args.keep_repeats)
    recs = recs[args.shard::args.num_shards]
    prefix = "prep_" if args.prep_only else ""
    run_dir = os.path.join(args.out, f"{prefix}{args.mode}_shard{args.shard}")
    os.makedirs(run_dir, exist_ok=True)

    model = None if args.prep_only else load_model(repo, args.mode, args.memory)
    if model is not None:
        sys.path.insert(0, repo)

    rows, log = [], []
    for i, rec in enumerate(recs):
        sd = os.path.join(run_dir, rec["id"])
        os.makedirs(sd, exist_ok=True)
        inp = make_inputs(rec, args.size, args.margin, args.dilate, args.ref_mode)
        inp["crop"].save(os.path.join(sd, "crop.png"))
        inp["ref"].save(os.path.join(sd, "ref.png"))
        inp["mask"].save(os.path.join(sd, "mask.png"))
        glyph = (render_glyph(inp["mask_np"], rec["en"], font, args.stack_angle)
                 if args.mode in ("glyph", "glyphstrip") else None)
        if glyph is not None:
            glyph.save(os.path.join(sd, "glyph.png"))

        panels = [inp["source"], overlay_mask(inp["source"], inp["mask_np"]), inp["ref"]]
        labels = ["original", "mask", "reference"]
        if glyph is not None:
            panels.append(glyph)
            labels.append("glyph layout")

        if not args.no_save_inputs and (model is not None or _repo_utils_available(repo)):
            dump = {}
            if args.mode == "plain":
                generate_plain(None, inp, rec["en"], args.size, args.steps, 0, dump=dump)
            elif args.mode == "glyph":
                generate_glyph(None, inp, glyph, rec["en"], args.size, args.steps, 0, args.guidance, dump=dump)
            else:
                generate_glyphstrip(None, inp, glyph, rec["en"], args.size, args.steps, 0, args.guidance, dump=dump)
            dump["canvas"].save(os.path.join(sd, "model_canvas.png"))
            dump["canvas_mask"].save(os.path.join(sd, "model_canvas_mask.png"))
            dump["ref_enc"].save(os.path.join(sd, "model_ref.png"))

        for j in range(args.seeds if model is not None else 0):
            seed = args.seed * 1000 + j
            t0 = time.time()
            if args.mode == "plain":
                res = generate_plain(model, inp, rec["en"], args.size, args.steps, seed)
            elif args.mode == "glyph":
                res = generate_glyph(model, inp, glyph, rec["en"], args.size, args.steps, seed, args.guidance)
            else:
                res = generate_glyphstrip(model, inp, glyph, rec["en"], args.size, args.steps, seed, args.guidance)
            dt = time.time() - t0
            comp = paste_back(inp["crop"], res, inp["mask_np"])
            res.save(os.path.join(sd, f"result_s{seed}.png"))
            comp.save(os.path.join(sd, f"composite_s{seed}.png"))
            panels.append(comp)
            labels.append(f"seed {seed} ({dt:.0f}s)")
            log.append({"id": rec["id"], "ja": rec["ja"], "en": rec["en"], "en_source": rec.get("en_source"), "seed": seed, "sec": round(dt, 1)})
            print(f"[{i + 1}/{len(recs)}] {rec['id']} {rec['ja']} -> {rec['en']} seed {seed}: {dt:.0f}s", flush=True)

        rows.append(sample_row(panels, labels, f"{rec['id']}   {rec['ja']} -> {rec['en']}", font_path=font))
        if len(rows) % 5 == 0:
            stack_rows(rows, run_dir)   # partial sheets while running

    stack_rows(rows, run_dir)
    with open(os.path.join(run_dir, "log.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "samples": log}, f, ensure_ascii=False, indent=1)
    print(f"[done] {len(recs)} SFX -> {run_dir}/sheet_*.jpg")


if __name__ == "__main__":
    main()
