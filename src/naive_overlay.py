#!/usr/bin/env python
"""Naive overlay baseline: draw the English word in plain Arial (black, white outline)
on top of the ORIGINAL panel, without removing the Japanese. Same crop window, same
layout (render_glyph) and same English as the Calligrapher glyph run, so the judge
sees identical framing. OnomatoBridge reports this baseline as NED 0.892 / JPDet 0.511.

Writes <out>/naive_shard0/<id>/{crop,mask,composite_s0}.png and log.json, the same
layout as run_calligrapher_sfx.py, so judge_sfx.py and compare_runs.py read it.

usage: python naive_overlay.py --manifest bench384_manifest.jsonl \
           --image-root /path/to/Manga109_released_2026_05_21/images \
           --ids bench384_ids.txt --out /path/to/calli_out/bench_naive \
           --font /path/to/Calligrapher/resources/Arial-Unicode-Regular.ttf
"""
import argparse
import json
import os

import cv2
import numpy as np
from PIL import Image

from run_calligrapher_sfx import load_manifest, make_inputs, render_glyph, select_by_ids


def overlay(crop, glyph, outline_frac=0.012):
    side = crop.width
    g = np.array(glyph.convert("L").resize((side, side), Image.LANCZOS)) > 128
    k = max(3, int(round(outline_frac * side)) | 1)
    halo = cv2.dilate(g.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    out = np.array(crop).copy()
    out[halo] = 255
    out[g] = 0
    return Image.fromarray(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--image-root", default="")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--font", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--margin", type=float, default=1.6)
    ap.add_argument("--dilate", type=float, default=0.03)
    ap.add_argument("--stack-angle", type=float, default=45)
    args = ap.parse_args()

    recs = select_by_ids(load_manifest(args.manifest, args.image_root), args.ids)
    run_dir = os.path.join(args.out, "naive_shard0")
    os.makedirs(run_dir, exist_ok=True)
    log = []
    for i, rec in enumerate(recs):
        sd = os.path.join(run_dir, rec["id"])
        os.makedirs(sd, exist_ok=True)
        inp = make_inputs(rec, args.size, args.margin, args.dilate, "polygon_white")
        glyph = render_glyph(inp["mask_np"], rec["en"], args.font, args.stack_angle)
        inp["crop"].save(os.path.join(sd, "crop.png"))
        inp["mask"].save(os.path.join(sd, "mask.png"))
        overlay(inp["crop"], glyph).save(os.path.join(sd, "composite_s0.png"))
        log.append({"id": rec["id"], "ja": rec["ja"], "en": rec["en"], "seed": 0, "sec": 0})
        if (i + 1) % 50 == 0:
            print(f"[{i + 1}/{len(recs)}]", flush=True)
    with open(os.path.join(run_dir, "log.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "samples": log}, f, ensure_ascii=False, indent=1)
    print(f"[done] {len(recs)} SFX -> {run_dir}")


if __name__ == "__main__":
    main()
