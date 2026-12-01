#!/usr/bin/env python
"""User-study images in OnomatoBridge's format (Style / Residual / Readability, 1-5).

Takes judge_sfx.py's items.csv, samples N SFX at random (all items, not only the
accepted ones, unless --only-accepted), and for each SFX and each method makes one
image: original | result, with the intended English word underneath. The images are
shuffled and numbered, so raters don't know which method made which; key.csv
maps the numbers back. For multi-seed runs the auto-selected seed is used (the
pipeline's real output); without selection, seed 0.

usage: python make_study.py --items /path/to/calli_out/eval/items.csv \
           --runs calligrapher,naive --n 20 --out /path/to/calli_out/study
"""
import argparse
import csv
import os
import random

from PIL import Image, ImageDraw, ImageFont

QUESTIONS = """For each image: LEFT is the original Japanese manga panel, RIGHT is an
automatic translation of the sound effect into English (the intended word is printed below).
Rate 1 (worst) to 5 (best):

1. Style: how well does the English lettering match the look of the original Japanese
   sound effect (stroke shape, thickness, texture, energy)?
2. Residual: how free is the result of leftover Japanese strokes or other artifacts?
   (1 = lots of leftovers, 5 = none)
3. Readability: how easily can you read the English text?
"""


def font(size):
    for f in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def pair(orig, res, en, h=512):
    a, b = Image.open(orig).convert("RGB"), Image.open(res).convert("RGB")
    a = a.resize((int(a.width * h / a.height), h), Image.LANCZOS)
    b = b.resize((int(b.width * h / b.height), h), Image.LANCZOS)
    gap, foot = 16, 56
    im = Image.new("RGB", (a.width + b.width + gap, h + foot), (255, 255, 255))
    im.paste(a, (0, 0))
    im.paste(b, (a.width + gap, 0))
    d = ImageDraw.Draw(im)
    f = font(26)
    d.text((a.width // 2, h + 28), "original", font=f, fill=(90, 90, 90), anchor="mm")
    d.text((a.width + gap + b.width // 2, h + 28), f"translated  (intended: {en})", font=f,
           fill=(0, 0, 0), anchor="mm")
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True)
    ap.add_argument("--runs", default="calligrapher,naive")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only-accepted", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.items, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    runs = [r.strip() for r in args.runs.split(",") if r.strip()]
    pick = {}
    for rn in runs:
        rr = [x for x in rows if x["run"] == rn]
        has_sel = any(x["selected"] for x in rr)
        for x in rr:
            if has_sel and x["selected"] != "True":
                continue
            if not has_sel and int(x["seed"]) != min(int(y["seed"]) for y in rr if y["id"] == x["id"]):
                continue
            pick[(rn, x["id"])] = x
    ids = sorted(i for i in {i for (_, i) in pick} if all((rn, i) in pick for rn in runs))
    if args.only_accepted:
        ids = [i for i in ids if pick.get((runs[0], i), {}).get("accepted") == "True"]
    rng = random.Random(args.seed)
    ids = rng.sample(ids, min(args.n, len(ids)))
    jobs = [(rn, i) for i in ids for rn in runs]
    rng.shuffle(jobs)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "key.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["question", "run", "id", "ja", "en", "seed"])
        for q, (rn, i) in enumerate(jobs, 1):
            x = pick[(rn, i)]
            pair(x["crop"], x["image"], x["en"]).save(os.path.join(args.out, f"q{q:03d}.jpg"), quality=92)
            w.writerow([q, rn, i, x["ja"], x["en"], x["seed"]])
    with open(os.path.join(args.out, "questions.txt"), "w", encoding="utf-8") as f:
        f.write(QUESTIONS)
    print(f"[done] {len(jobs)} images ({len(ids)} SFX x {len(runs)} methods) in {args.out}; key.csv maps them back")


if __name__ == "__main__":
    main()
