#!/usr/bin/env python
"""Side-by-side comparison sheets for several runs on the same SFX ids.

One row per SFX: original crop, style reference, then the seed-0 composite of
each run (with its seconds per image). Runs are output-folder prefixes such as
plain, plain_rect, glyph, glyph_rect (the *_shard* folders are searched).

usage:
  python compare_runs.py --root $B/calli_out/big_test --ids big_test_ids.txt \
      --runs $B/calli_out/mask_test::glyph glyph
  (a run is a folder prefix inside --root, or <other folder>::<prefix>)
  -> <root>/compare_00.jpg, compare_01.jpg, ...
"""
import argparse
import glob
import json
import os

from PIL import Image, ImageDraw, ImageFont


def split_run(root, run):
    """'glyph' -> (root, 'glyph'); 'other/folder::glyph' -> ('other/folder', 'glyph')."""
    if "::" in run:
        folder, name = run.split("::", 1)
        return folder, name
    return root, run


def find(root, run, sfx_id, name):
    root, run = split_run(root, run)
    hits = sorted(glob.glob(os.path.join(root, f"{run}_shard*", sfx_id, name)))
    return hits[0] if hits else None


def label(run):
    if "::" in run:
        folder, name = run.split("::", 1)
        return f"{os.path.basename(os.path.normpath(folder))}/{name}"
    return run


def load_times(root, run):
    root, run = split_run(root, run)
    out = {}
    for lj in glob.glob(os.path.join(root, f"{run}_shard*", "log.json")):
        with open(lj, encoding="utf-8") as f:
            for s in json.load(f)["samples"]:
                out.setdefault(s["id"], (s["sec"], s["ja"], s["en"]))
    return out


def font(size):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ids", required=True, help="file with one id per line")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--tile", type=int, default=300)
    ap.add_argument("--per-page", type=int, default=6)
    a = ap.parse_args()

    with open(a.ids, encoding="utf-8") as f:
        ids = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    times = {r: load_times(a.root, r) for r in a.runs}
    S, head, fnt = a.tile, 24, font(15)
    rows = []
    for i in ids:
        first = next((r for r in a.runs if find(a.root, r, i, "crop.png")), None)
        cols = [("original", find(a.root, first, i, "crop.png") if first else None),
                ("reference", find(a.root, first, i, "ref.png") if first else None)]
        for r in a.runs:
            t = times[r].get(i)
            cols.append((f"{label(r)} ({t[0]:.0f}s)" if t else f"{label(r)} (missing)",
                         find(a.root, r, i, "composite_s0.png")))
        en = " / ".join(dict.fromkeys(times[r][i][2] for r in a.runs if i in times[r])) or "?"
        row = Image.new("RGB", (S * len(cols), S + 2 * head), "white")
        d = ImageDraw.Draw(row)
        d.text((4, 3), f"{i}  -> {en}", fill="black", font=fnt)
        for k, (lab, p) in enumerate(cols):
            if p:
                im = Image.open(p).convert("RGB")
                im.thumbnail((S, S))
                row.paste(im, (k * S + (S - im.width) // 2, head + (S - im.height) // 2))
            d.text((k * S + 4, head + S + 3), lab, fill=(70, 70, 70), font=fnt)
        rows.append(row)
    for n in range(0, len(rows), a.per_page):
        page = rows[n:n + a.per_page]
        sheet = Image.new("RGB", (max(r.width for r in page), sum(r.height for r in page)), "white")
        y = 0
        for r in page:
            sheet.paste(r, (0, y))
            y += r.height
        out = os.path.join(a.root, f"compare_{n // a.per_page:02d}.jpg")
        sheet.save(out, quality=92)
        print("wrote", out)


if __name__ == "__main__":
    main()
