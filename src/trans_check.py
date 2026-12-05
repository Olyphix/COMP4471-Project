#!/usr/bin/env python
"""Human check of the translator: page-aware words (Sec. 4.2, condition PAGE) vs the
text-only benchmark targets (bench384_translations.tsv, OnomatoBridge's condition).

Three steps (run from calligrapher_manga):

  pick     draw the SFX for the check from BENCH384 (fixed seed) -> trans50_ids.txt
  build    after translate_sfx.py has run on them: one image per SFX (its panel, and the whole
           page below it, with the SFX outlined in red), key.csv, and the Google Apps Script that
           builds the form. Word order (which one is "Word 1") is random per item.
  analyze  read the form's responses.csv and write summary.md

Raters see, per SFX: the image, the Japanese, and two English words in random order
(one word if both are the same). They answer
  "X<n> better"      Word 1 fits better / Word 2 fits better / About the same   (only if different)
  "X<n> word 1 OK"   Yes / No: could an English edition reasonably letter this word here?
  "X<n> word 2 OK"   Yes / No                                                    (only if different)
Raters are not told which word comes from which translator.

usage (PowerShell, from calligrapher_manga):
  python trans_check.py pick --ids bench384_ids.txt --manifest bench384_manifest.jsonl --n 50 --out trans50_ids.txt
  python translate_sfx.py --manifest bench384_manifest.jsonl --ids trans50_ids.txt --cond PAGE `
      --full-manifest sfx_manifest.jsonl --model google/gemini-3.8-flash --out ../tests/translation_check/translations `
      --image-root "<Manga109>/images" `
      --ann-root "<Manga109>/annotations"
  python trans_check.py build --ids trans50_ids.txt --manifest bench384_manifest.jsonl `
      --trans ../tests/translation_check/translations --out ../tests/translation_check `
      --image-root "<Manga109>/images" `
      --ann-root "<Manga109>/annotations"
  python trans_check.py analyze --dir ../tests/translation_check
"""
import argparse
import csv
import glob
import json
import os
import random
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

RED = (230, 0, 0)
KEY_FIELDS = ["item", "id", "ja", "word1", "word2", "source1", "source2", "same",
              "page_word", "text_word", "page_kind", "page_depicts", "page_source"]


def letters(s):
    return re.sub(r"[^A-Z]", "", (s or "").upper())


# ----------------------------------------------------------------------------- pick
def cmd_pick(a):
    from sfx_context import load_manifest, read_ids
    from sfx_glossary import loose
    from translate_sfx import PROMPT_EXAMPLES
    ids = read_ids(a.ids)
    recs = {r["id"]: r for r in load_manifest(a.manifest)}
    ex = {loose(e) for e in PROMPT_EXAMPLES}
    pool = [i for i in ids if i in recs and loose(recs[i]["ja"]) not in ex]
    print(f"[pick] {len(ids)} ids, {len(ids) - len(pool)} dropped (Japanese is one of the prompt's examples)")
    rng = random.Random(a.seed)
    chosen = sorted(rng.sample(pool, a.n))
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(f"# translation check: {a.n} SFX drawn from {os.path.basename(a.ids)} with seed {a.seed}\n")
        f.write("\n".join(chosen) + "\n")
    books = {recs[i]["book"] for i in chosen}
    print(f"[pick] {len(chosen)} SFX from {len(books)} books -> {a.out}")


# ----------------------------------------------------------------------------- build
def load_translations(path):
    files = [path] if os.path.isfile(path) else sorted(glob.glob(os.path.join(path, "PAGE__*.jsonl")))
    if not files:
        sys.exit(f"no PAGE__*.jsonl in {path}: run translate_sfx.py with --cond PAGE first")
    if len(files) > 1:
        sys.exit(f"several PAGE files in {path}: {files}; pass one with --trans")
    out = {}
    with open(files[0], encoding="utf-8") as f:
        for ln in f:
            try:
                d = json.loads(ln)
            except json.JSONDecodeError:
                continue
            out[d["id"]] = d          # a later line (rerun) wins
    print(f"[build] translations: {files[0]} ({len(out)} SFX)")
    return out


def rater_image(page_rgb, poly, box, width=1480, panel_h=900, page_h=1100):
    """The SFX's panel (top) and the whole page (below), the SFX outlined in red in both,
    on white. The translator sees the whole page, so the raters do too."""
    import cv2
    from PIL import Image
    x0, y0, x1, y1 = box

    def outlined(arr, off, scale_side):
        arr = np.ascontiguousarray(arr).copy()
        t = max(3, round(max(arr.shape[:2]) / scale_side))
        cv2.polylines(arr, [np.round(poly - off).astype(np.int32)], True, RED, t, cv2.LINE_AA)
        return arr

    def fit(arr, mw, mh):
        im = Image.fromarray(arr)
        s = min(mw / im.width, mh / im.height)
        return im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)

    panel = fit(outlined(page_rgb[y0:y1, x0:x1], [x0, y0], 200), width, panel_h)
    page = fit(outlined(page_rgb, [0, 0], 150), width, page_h)
    gap = 40
    canvas = Image.new("RGB", (width, panel.height + gap + page.height), "white")
    canvas.paste(panel, ((width - panel.width) // 2, 0))
    y = panel.height + gap // 2
    canvas.paste(Image.new("RGB", (width, 3), (150, 150, 150)), (0, y))
    canvas.paste(page, ((width - page.width) // 2, panel.height + gap))
    return canvas


def cmd_build(a):
    from PIL import Image
    from sfx_context import Annotations, load_manifest, panel_box, read_ids
    ids = read_ids(a.ids)
    recs = {r["id"]: r for r in load_manifest(a.manifest, a.image_root)}
    trans = load_translations(a.trans)
    missing = [i for i in ids if i not in trans or not letters(trans[i].get("english"))]
    if missing:
        sys.exit(f"[build] no page-aware word for {len(missing)} SFX (rerun translate_sfx.py, it resumes): "
                 + ", ".join(missing[:10]))
    no_target = [i for i in ids if not letters(recs[i].get("en"))]
    if no_target:
        sys.exit(f"[build] no benchmark target in {a.manifest} for: {no_target[:10]}")

    ann = Annotations(a.ann_root)
    os.makedirs(a.out, exist_ok=True)
    rng = random.Random(a.seed)
    order = ids[:]
    rng.shuffle(order)                       # item order shown to raters
    rows, items = [], []
    for n, sid in enumerate(order, 1):
        r, tr = recs[sid], trans[sid]
        page_word, text_word = tr["english"].strip().upper(), r["en"].strip().upper()
        same = letters(page_word) == letters(text_word)
        if same:
            w1, w2, s1, s2 = page_word, "", "both", ""
        elif rng.random() < 0.5:
            w1, w2, s1, s2 = page_word, text_word, "page", "text"
        else:
            w1, w2, s1, s2 = text_word, page_word, "text", "page"
        page_rgb = np.array(Image.open(r["image"]).convert("RGB"))
        h, w = page_rgb.shape[:2]
        box, _ = panel_box(r, ann.page(r["book"], r["page"]), (w, h))
        img = rater_image(page_rgb, r["polygon"], tuple(int(v) for v in box))
        img.save(os.path.join(a.out, f"x{n:03d}.jpg"), quality=90)
        rows.append({"item": n, "id": sid, "ja": r["ja"], "word1": w1, "word2": w2, "source1": s1,
                     "source2": s2, "same": same, "page_word": page_word, "text_word": text_word,
                     "page_kind": tr.get("kind", ""), "page_depicts": tr.get("depicts", ""),
                     "page_source": tr.get("source", "")})
        items.append({"n": n, "ja": r["ja"], "w1": w1, "w2": w2})

    with open(os.path.join(a.out, "key.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=KEY_FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    with open(os.path.join(HERE, "build_translation_form.gs.in"), encoding="utf-8") as f:
        gs = f.read().replace("__ITEMS__", json.dumps(items, ensure_ascii=False, indent=1))
    with open(os.path.join(a.out, "build_translation_form.gs"), "w", encoding="utf-8") as f:
        f.write(gs)
    n_same = sum(r["same"] for r in rows)
    fallback = sum(1 for r in rows if r["page_source"] not in ("model", "retry"))
    print(f"[build] {len(rows)} items: {len(rows) - n_same} with two different words, {n_same} identical")
    if fallback:
        print(f"[build] note: {fallback} page-aware words came from a fallback (alternative, glossary or invalid; see page_source in key.csv)")
    print(f"[build] wrote x001.jpg..x{len(rows):03d}.jpg, key.csv, build_translation_form.gs -> {a.out}")
    print("[build] key.csv says which word is which: do not show it to the raters.")


# ----------------------------------------------------------------------------- analyze
def find_col(row, title):
    t = title.lower()
    for k in row:
        if k.strip().lower() == t:
            return k
    return None


def yes(v):
    v = (v or "").strip().lower()
    if v not in ("yes", "no"):
        raise ValueError(f"expected Yes/No, got {v!r}")
    return v == "yes"


def pref_value(v, src1):
    """+1 page-aware better, -1 text-only better, 0 about the same."""
    v = (v or "").strip().lower()
    if v.startswith("word 1"):
        return 1 if src1 == "page" else -1
    if v.startswith("word 2"):
        return -1 if src1 == "page" else 1
    if v.startswith("about"):
        return 0
    raise ValueError(f"unexpected preference answer {v!r}")


def kappa(x, y):
    x, y = np.asarray(x), np.asarray(y)
    cats = sorted(set(x) | set(y))
    po = np.mean(x == y)
    pe = sum(np.mean(x == c) * np.mean(y == c) for c in cats)
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")


def boot_ci(vals, rng, b=10000):
    vals = np.asarray(vals, dtype=float)
    idx = rng.integers(0, len(vals), size=(b, len(vals)))
    m = vals[idx].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def signflip_p(vals, rng, b=100000):
    """Two-sided sign-flip permutation p for mean(vals) = 0."""
    vals = np.asarray(vals, dtype=float)
    vals = vals[vals != 0]
    if len(vals) == 0:
        return 1.0
    obs = abs(vals.mean())
    signs = rng.choice([-1.0, 1.0], size=(b, len(vals)))
    return float((np.abs((signs * vals).mean(1)) >= obs - 1e-12).mean())


def cmd_analyze(a):
    key_path = os.path.join(a.dir, "key.csv")
    resp_path = a.responses or os.path.join(a.dir, "responses.csv")
    with open(key_path, encoding="utf-8") as f:
        key = list(csv.DictReader(f))
    for k in key:
        k["item"] = int(k["item"])
        k["same"] = k["same"].strip().lower() == "true"
    with open(resp_path, encoding="utf-8-sig") as f:
        resp = list(csv.DictReader(f))
    if not resp:
        sys.exit("no responses")
    name_col = find_col(resp[0], "Your name or initials")
    raters = [f"R{i + 1}" for i in range(len(resp))]    # names are not written to the summary

    # acc[r][item] = {"page": bool, "text": bool};  pref[r][item] = -1/0/+1 (different words only)
    acc, pref = [], []
    for row in resp:
        ar, pr = {}, {}
        for k in key:
            n = k["item"]
            a1 = yes(row[find_col(row, f"X{n} word 1 OK")])
            if k["same"]:
                ar[n] = {"page": a1, "text": a1}
                continue
            a2 = yes(row[find_col(row, f"X{n} word 2 OK")])
            ar[n] = {k["source1"]: a1, k["source2"]: a2}
            pr[n] = pref_value(row[find_col(row, f"X{n} better")], k["source1"])
        acc.append(ar)
        pref.append(pr)

    rng = np.random.default_rng(a.seed)
    items = [k["item"] for k in key]
    diff = [k["item"] for k in key if not k["same"]]
    R = len(resp)
    L = []
    L.append("# Translator check: page-aware vs text-only English words\n")
    L.append(f"{len(items)} SFX from BENCH384, {R} rater(s); raters did not know which word came from which "
             f"translator. {len(diff)} SFX got two different words, {len(items) - len(diff)} the same word "
             f"(letters only).\n")

    # acceptability
    pa = np.array([np.mean([acc[r][n]["page"] for r in range(R)]) for n in items])
    ta = np.array([np.mean([acc[r][n]["text"] for r in range(R)]) for n in items])
    lo, hi = boot_ci(pa, rng)
    lo2, hi2 = boot_ci(ta, rng)
    dlo, dhi = boot_ci(pa - ta, rng)
    L.append("## Acceptable as English lettering for this scene\n")
    L.append("| | page-aware (ours) | text-only (benchmark targets) |\n|---|---|---|")
    L.append(f"| mean over raters and SFX | {pa.mean():.1%} [{lo:.1%}, {hi:.1%}] | {ta.mean():.1%} [{lo2:.1%}, {hi2:.1%}] |")
    L.append(f"| accepted by every rater | {np.mean(pa == 1):.1%} | {np.mean(ta == 1):.1%} |")
    L.append(f"| rejected by every rater | {np.mean(pa == 0):.1%} | {np.mean(ta == 0):.1%} |")
    L.append(f"\nDifference (page-aware minus text-only): {pa.mean() - ta.mean():+.1%}, 95% CI "
             f"[{dlo:+.1%}, {dhi:+.1%}], sign-flip p = {signflip_p(pa - ta, rng):.3f}. "
             f"95% CIs are bootstrap over SFX (10,000 resamples).\n")
    if diff:
        pd_ = np.array([np.mean([acc[r][n]["page"] for r in range(R)]) for n in diff])
        td_ = np.array([np.mean([acc[r][n]["text"] for r in range(R)]) for n in diff])
        L.append(f"On the {len(diff)} SFX with different words only: page-aware {pd_.mean():.1%}, "
                 f"text-only {td_.mean():.1%}.\n")

    # preference
    if diff:
        L.append("## Which word fits the scene better (different words only)\n")
        cnt = {1: 0, 0: 0, -1: 0}
        for r in range(R):
            for n in diff:
                cnt[pref[r][n]] += 1
        tot = sum(cnt.values())
        L.append(f"All {tot} judgments: page-aware better {cnt[1]} ({cnt[1] / tot:.0%}), "
                 f"about the same {cnt[0]} ({cnt[0] / tot:.0%}), text-only better {cnt[-1]} ({cnt[-1] / tot:.0%}).\n")
        s = np.array([np.mean([pref[r][n] for r in range(R)]) for n in diff])
        lo, hi = boot_ci(s, rng)
        L.append(f"Per SFX, mean score (+1 page-aware better, -1 text-only better, 0 same): {s.mean():+.2f}, "
                 f"95% CI [{lo:+.2f}, {hi:+.2f}], sign-flip p = {signflip_p(s, rng):.3f}. "
                 f"Majority per SFX: page-aware {np.sum(s > 0)}, tie {np.sum(s == 0)}, text-only {np.sum(s < 0)}.\n")
        for r in range(R):
            c = [pref[r][n] for n in diff]
            L.append(f"- {raters[r]}: page-aware {c.count(1)}, same {c.count(0)}, text-only {c.count(-1)}")
        L.append("")

    # agreement
    if R >= 2:
        L.append("## Agreement between raters\n")
        for i in range(R):
            for j in range(i + 1, R):
                # one judgment per word shown (an identical word was shown once)
                shown = [(n, s) for n in items for s in (("page",) if n not in diff else ("page", "text"))]
                xa = [acc[i][n][s] for n, s in shown]
                ya = [acc[j][n][s] for n, s in shown]
                po, kp = kappa(xa, ya)
                line = f"- {raters[i]} vs {raters[j]}: acceptability agreement {po:.0%} (Cohen's kappa {kp:.2f})"
                if diff:
                    po2, kp2 = kappa([pref[i][n] for n in diff], [pref[j][n] for n in diff])
                    line += f"; preference agreement {po2:.0%} (kappa {kp2:.2f})"
                L.append(line)
        L.append("")

    # by kind (translator's own label)
    kinds = {}
    for k in key:
        kd = "mimetic (gitaigo)" if k["page_kind"] == "gitaigo" else "sound (giongo/giseigo)"
        kinds.setdefault(kd, []).append(k["item"])
    L.append("## By kind (the page-aware translator's own label)\n")
    for kd, ns in sorted(kinds.items()):
        ix = [items.index(n) for n in ns]
        dn = [n for n in ns if n in diff]
        L.append(f"- {kd}: {len(ns)} SFX, {len(dn)} with different words; acceptable page-aware "
                 f"{pa[ix].mean():.0%}, text-only {ta[ix].mean():.0%}")
    L.append("")

    # item table
    L.append("## Items\n")
    L.append("| item | Japanese | page-aware | text-only | page OK | text OK | pref |\n|---|---|---|---|---|---|---|")
    for k in key:
        n = k["item"]
        i = items.index(n)
        p = "" if k["same"] else f"{np.mean([pref[r][n] for r in range(R)]):+.1f}"
        L.append(f"| {n} | {k['ja']} | {k['page_word']} | {k['text_word']} | {pa[i]:.1f} | {ta[i]:.1f} | {p} |")
    out = a.summary or os.path.join(a.dir, "summary.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:30]))
    print(f"\n[analyze] -> {out}")
    if name_col:
        print("[analyze] rater names are not written to the summary (R1, R2, ... in response order).")


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick")
    p.add_argument("--ids", default="bench384_ids.txt")
    p.add_argument("--manifest", default="bench384_manifest.jsonl")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=4472)
    p.add_argument("--out", default="trans50_ids.txt")
    b = sub.add_parser("build")
    b.add_argument("--ids", default="trans50_ids.txt")
    b.add_argument("--manifest", default="bench384_manifest.jsonl")
    b.add_argument("--trans", required=True, help="translate_sfx.py --out folder, or its PAGE__*.jsonl")
    b.add_argument("--image-root", required=True)
    b.add_argument("--ann-root", required=True)
    b.add_argument("--seed", type=int, default=4472)
    b.add_argument("--out", default="../tests/translation_check")
    z = sub.add_parser("analyze")
    z.add_argument("--dir", default="../tests/translation_check")
    z.add_argument("--responses", default="")
    z.add_argument("--summary", default="")
    z.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"pick": cmd_pick, "build": cmd_build, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
