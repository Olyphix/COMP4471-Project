#!/usr/bin/env python
"""Panel context for an SFX: which panel it is in, the dialogue in that panel, and the
images a VLM is shown.

Uses Manga109's own annotations (annotations/<book>.xml):
  <frame xmin.. ymin.. xmax.. ymax..>  panel boxes
  <text  xmin.. ymin.. xmax.. ymax..>  speech text, already transcribed in Japanese

panel_box(): the frame that contains most of the SFX polygon.
  - more than --outside (20%) of the polygon outside that frame: union of frame and
    polygon box (SFX often cross panel borders)
  - no frame overlaps the polygon at all: a window 3x the SFX size around it
dialogue(): all <text> on the page in Japanese reading order (panels right page first,
  rows top to bottom, right to left), flagged in_panel when inside the panel, minus text
  boxes that sit on the SFX itself.
views(): two PNGs of the panel: "clean" and "marked" (each SFX outlined in red with its
  number), long side <= max_side.

Quick visual check (writes PNGs + dialogue for a few ids, no API):
  python sfx_context.py --manifest trans40_manifest.jsonl \
      --image-root "/path/to/Manga109_released_2026_05_21/images" \
      --ann-root "/path/to/Manga109_released_2026_05_21/annotations" \
      --n 5 --out ctx_check
"""
import argparse
import io
import json
import os
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image

RED = (220, 0, 0)


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def load_manifest(path, image_root=""):
    """Same format as run_calligrapher_sfx.load_manifest, without importing that module."""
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
            r["image_rel"] = r["image"]
            if image_root and not os.path.isabs(r["image"]):
                r["image"] = os.path.join(image_root, r["image"])
            r["polygon"] = np.asarray(r["polygon"], dtype=np.float32).reshape(-1, 2)
            if "book" not in r:
                r["book"] = r["image_rel"].replace("\\", "/").split("/")[0]
            if "page" not in r:
                r["page"] = int(os.path.splitext(os.path.basename(r["image_rel"]))[0])
            recs.append(r)
    return recs


def read_ids(path_or_list):
    if os.path.isfile(path_or_list):
        with open(path_or_list, encoding="utf-8") as f:
            return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    return [x.strip() for x in path_or_list.split(",") if x.strip()]


class Annotations:
    """Lazy per-book cache of Manga109 frames and texts."""

    def __init__(self, ann_root):
        self.root = ann_root
        self.books = {}

    def page(self, book, page):
        if book not in self.books:
            path = os.path.join(self.root, f"{book}.xml")
            pages = {}
            if os.path.exists(path):
                root = ET.parse(path).getroot()
                for p in root.iter("page"):
                    d = {"w": int(p.attrib.get("width", 0)), "h": int(p.attrib.get("height", 0)),
                         "frames": [], "texts": []}
                    for el in p:
                        try:
                            box = tuple(int(el.attrib[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
                        except KeyError:
                            continue
                        if el.tag == "frame":
                            d["frames"].append({"id": el.attrib.get("id", ""), "box": box})
                        elif el.tag == "text":
                            d["texts"].append({"id": el.attrib.get("id", ""), "box": box,
                                               "text": (el.text or "").strip()})
                    pages[int(p.attrib["index"])] = d
            else:
                print(f"[warn] no annotation file {path}: falling back to SFX-only windows, no dialogue")
            self.books[book] = pages
        return self.books[book].get(int(page), {"w": 0, "h": 0, "frames": [], "texts": []})


# ----------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------
def _poly_mask(poly, w, h):
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
    return m


def _bbox(poly):
    x0, y0 = poly.min(0)
    x1, y1 = poly.max(0)
    return float(x0), float(y0), float(x1), float(y1)


def _clip(box, w, h):
    x0, y0, x1, y1 = box
    return (int(max(0, x0)), int(max(0, y0)), int(min(w, x1)), int(min(h, y1)))


def panel_box(rec, page, img_wh, outside=0.20, pad=0.01, context="panel"):
    """(box, info) for the region shown to the VLM. info = {"how", "frame"}."""
    w, h = img_wh
    if context == "page":
        return (0, 0, w, h), {"how": "page", "frame": None}
    poly = rec["polygon"]
    m = _poly_mask(poly, w, h)
    area = max(int(m.sum()), 1)
    best, best_frac = None, 0.0
    for fr in page["frames"]:
        x0, y0, x1, y1 = _clip(fr["box"], w, h)
        frac = m[y0:y1, x0:x1].sum() / area
        if frac > best_frac:
            best, best_frac = fr, frac
    px, py = pad * w, pad * h
    if best is None or best_frac == 0:
        bx0, by0, bx1, by1 = _bbox(poly)
        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
        side = max(3 * max(bx1 - bx0, by1 - by0), 0.4 * min(w, h))
        box = (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
        return _clip(box, w, h), {"how": "sfx-window", "frame": None}
    fx0, fy0, fx1, fy1 = best["box"]
    how = "frame"
    if best_frac < 1 - outside:
        bx0, by0, bx1, by1 = _bbox(poly)
        fx0, fy0, fx1, fy1 = min(fx0, bx0), min(fy0, by0), max(fx1, bx1), max(fy1, by1)
        how = "frame+sfx"
    return _clip((fx0 - px, fy0 - py, fx1 + px, fy1 + py), w, h), {"how": how, "frame": best["id"]}


def _frame_order_key(fbox, page_w, page_h):
    """Japanese reading order for panels: right page before left page (Manga109 images
    are two-page spreads when wider than tall), then rows top to bottom, then right to left."""
    x0, y0, x1, y1 = fbox
    half = 0
    if page_w > page_h and (x0 + x1) / 2 < page_w / 2:
        half = 1
    return (half, round(y0 / (page_h / 8)), -x1)


def dialogue(page, box, sfx_polys=(), page_wh=None, max_lines=40):
    """Speech text on the page in reading order, as [(text, in_panel)].
    in_panel = the text box's centre is inside `box`. Text boxes mostly covered by an
    SFX polygon's box are dropped (that text is usually the SFX itself)."""
    x0, y0, x1, y1 = box
    w, h = page_wh or (page.get("w") or 1, page.get("h") or 1)
    sboxes = [_bbox(p) for p in sfx_polys]
    frames = sorted(page["frames"], key=lambda f: _frame_order_key(f["box"], w, h))
    rank = {f["id"]: k for k, f in enumerate(frames)}
    out = []
    for t in page["texts"]:
        if not t["text"]:
            continue
        tx0, ty0, tx1, ty1 = t["box"]
        cx, cy = (tx0 + tx1) / 2, (ty0 + ty1) / 2
        ta = max((tx1 - tx0) * (ty1 - ty0), 1)
        covered = False
        for sx0, sy0, sx1, sy1 in sboxes:
            iw = max(0, min(tx1, sx1) - max(tx0, sx0))
            ih = max(0, min(ty1, sy1) - max(ty0, sy0))
            if iw * ih / ta > 0.5:
                covered = True
        if covered:
            continue
        fr = next((f for f in frames if f["box"][0] <= cx <= f["box"][2] and f["box"][1] <= cy <= f["box"][3]),
                  None)
        fk = rank[fr["id"]] if fr else len(frames)
        in_panel = x0 <= cx <= x1 and y0 <= cy <= y1
        out.append(((fk, -tx1, ty0), t["text"].replace("\n", " "), in_panel))
    out.sort(key=lambda x: x[0])
    return [(s, p) for _, s, p in out][:max_lines]


# ----------------------------------------------------------------------------
# images
# ----------------------------------------------------------------------------
def _png(arr, max_side):
    im = Image.fromarray(arr)
    im.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def views(page_rgb, box, marks, max_side=1024):
    """marks: [(number, polygon in page coords)]. Returns (clean_png, marked_png)."""
    x0, y0, x1, y1 = box
    crop = np.ascontiguousarray(page_rgb[y0:y1, x0:x1])
    marked = crop.copy()
    long_side = max(crop.shape[:2])
    t = max(2, round(long_side / 300))
    placed = []
    r = max(12, round(long_side / (45 if len(marks) <= 3 else 75)))
    for num, poly in marks:
        p = np.round(poly - [x0, y0]).astype(np.int32)
        cv2.polylines(marked, [p], True, RED, t, cv2.LINE_AA)
        if len(marks) > 1 or num != 1:
            # number label in a red disc touching a corner of the SFX box (top-left first,
            # then the other corners if it would overlap an earlier label), kept inside the crop
            bx0, by0 = p[:, 0].min(), p[:, 1].min()
            bx1, by1 = p[:, 0].max(), p[:, 1].max()
            d = round(r * 0.75)
            best = None
            for cx, cy in ((bx0 - d, by0 - d), (bx1 + d, by0 - d), (bx0 - d, by1 + d), (bx1 + d, by1 + d)):
                cx = int(np.clip(cx, r, crop.shape[1] - r))
                cy = int(np.clip(cy, r, crop.shape[0] - r))
                clash = min([np.hypot(cx - qx, cy - qy) for qx, qy in placed] or [1e9])
                if best is None or clash > best[0]:
                    best = (clash, cx, cy)
                if clash >= 2.2 * r:
                    break
            _, px, py = best
            placed.append((px, py))
            cv2.circle(marked, (px, py), r, RED, -1, cv2.LINE_AA)
            s = str(num)
            fs = r / 16
            (tw, th), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, round(fs * 2)))
            cv2.putText(marked, s, (px - tw // 2, py + th // 2), cv2.FONT_HERSHEY_SIMPLEX, fs,
                        (255, 255, 255), max(1, round(fs * 2)), cv2.LINE_AA)
    return _png(crop, max_side), _png(marked, max_side)


def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def sfx_closeup(page_rgb, poly, pad=0.15, max_side=512):
    h, w = page_rgb.shape[:2]
    x0, y0, x1, y1 = _bbox(poly)
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    bx = _clip((x0 - px, y0 - py, x1 + px, y1 + py), w, h)
    return _png(np.ascontiguousarray(page_rgb[bx[1]:bx[3], bx[0]:bx[2]]), max_side)


# ----------------------------------------------------------------------------
# grouping: SFX in the same panel are translated together
# ----------------------------------------------------------------------------
def build_contexts(recs, ann, outside=0.20, context="panel"):
    """Returns [ctx] where ctx = {"key", "image", "box", "info", "recs": [...], "dialogue"}.
    Records sharing a page and frame form one group; numbering follows reading order."""
    groups = {}
    sizes = {}
    for r in recs:
        if r["image"] not in sizes:
            with Image.open(r["image"]) as im:
                sizes[r["image"]] = im.size
        page = ann.page(r["book"], r["page"])
        box, info = panel_box(r, page, sizes[r["image"]], outside, context=context)
        key = (r["image"], info["frame"] if info["frame"] is not None and info["how"] == "frame"
               else ("box", box, r["id"]))
        g = groups.setdefault(key, {"image": r["image"], "box": box, "info": info, "recs": [],
                                    "page": page})
        g["recs"].append(r)
    out = []
    for key, g in groups.items():
        g["recs"].sort(key=lambda r: (-_bbox(r["polygon"])[2], _bbox(r["polygon"])[1]))
        if len(g["recs"]) > 1:   # union of the members' boxes
            bs = [panel_box(r, g["page"], sizes[g["image"]], outside, context=context)[0]
                  for r in g["recs"]]
            g["box"] = (min(b[0] for b in bs), min(b[1] for b in bs),
                        max(b[2] for b in bs), max(b[3] for b in bs))
        g["dialogue"] = dialogue(g["page"], g["box"], [r["polygon"] for r in g["recs"]], sizes[g["image"]])
        g["key"] = "__".join(r["id"] for r in g["recs"])
        del g["page"]
        out.append(g)
    return out


def _utf8_console():
    """Windows consoles may not be UTF-8; never crash on printing Japanese."""
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


def build_page_contexts(recs, ann):
    """One group per page (the method of Lippmann et al. 2024, PBP-VIS-NUM, adapted to SFX):
    the whole page, every SFX of the page numbered in Japanese reading order, all the
    page's dialogue. Returns the same structure as build_contexts."""
    pages = {}
    for r in recs:
        pages.setdefault(r["image"], []).append(r)
    out = []
    for image, rs in pages.items():
        with Image.open(image) as im:
            w, h = im.size
        page = ann.page(rs[0]["book"], rs[0]["page"])
        frames = sorted(page["frames"], key=lambda f: _frame_order_key(f["box"], w, h))

        def order(r):
            cx, cy = r["polygon"].mean(0)
            k = next((n for n, f in enumerate(frames)
                      if f["box"][0] <= cx <= f["box"][2] and f["box"][1] <= cy <= f["box"][3]), len(frames))
            return (k, -_bbox(r["polygon"])[2], _bbox(r["polygon"])[1])

        rs = sorted(rs, key=order)
        dlg = [(s, False) for s, _ in dialogue(page, (0, 0, w, h), [r["polygon"] for r in rs], (w, h))]
        out.append({"key": os.path.splitext(rs[0]["image_rel"].replace("\\", "/"))[0].replace("/", "_p"),
                    "image": image, "box": (0, 0, w, h), "info": {"how": "page", "frame": None},
                    "recs": rs, "dialogue": dlg})
    return out


def main():
    _utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--image-root", default="")
    ap.add_argument("--ann-root", required=True, help="Manga109 annotations/ folder")
    ap.add_argument("--ids", default="")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--context", choices=["panel", "page"], default="panel")
    ap.add_argument("--out", default="ctx_check")
    a = ap.parse_args()
    recs = load_manifest(a.manifest, a.image_root)
    if a.ids:
        keep = set(read_ids(a.ids))
        recs = [r for r in recs if r["id"] in keep]
    recs = recs[:a.n] if a.n > 0 else recs
    os.makedirs(a.out, exist_ok=True)
    ann = Annotations(a.ann_root)
    for g in build_contexts(recs, ann, context=a.context):
        clean, marked = views(load_rgb(g["image"]), g["box"], [(i + 1, r["polygon"]) for i, r in enumerate(g["recs"])])
        base = os.path.join(a.out, g["key"][:120])
        open(base + "_clean.png", "wb").write(clean)
        open(base + "_marked.png", "wb").write(marked)
        with open(base + ".txt", "w", encoding="utf-8") as f:
            f.write(f"{g['info']}  box={g['box']}\n")
            for i, r in enumerate(g["recs"], 1):
                f.write(f"SFX {i}: {r['ja']}\n")
            f.write("dialogue (* = in this panel):\n" +
                    "\n".join(("* " if p else "  ") + d for d, p in g["dialogue"]) + "\n")
        n_in = sum(p for _, p in g["dialogue"])
        print(f"{g['key']}: {g['info']['how']}, {len(g['recs'])} SFX, "
              f"{n_in} dialogue lines in panel, {len(g['dialogue'])} on page")
    print(f"[done] {a.out}")


if __name__ == "__main__":
    main()
