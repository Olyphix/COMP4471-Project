#!/usr/bin/env python
"""VLM judge for the OnomatoBridge metrics, plus automatic seed selection / filtering.

Metrics (as in OnomatoBridge, Sec. 4):
  NED   (higher is better)  a VLM transcribes the English lettering; score is
        1 - Levenshtein(read, target) / max(len), letters A-Z only, case-insensitive.
  JPDet (lower is better)   a VLM answers True/False: is Japanese text still visible?
        The reported number is the fraction of True.
Both questions are asked on the SFX's bounding box (from mask.png) plus 10% padding,
so every method is judged on exactly the same region. For JPDet everything outside the
SFX mask is whited out, so speech bubbles and other Japanese nearby don't count.

Selection and filtering (our pipeline; OnomatoBridge reports single samples):
  For runs with several seeds, a SELECTOR model (deliberately a different model from
  the judge, so we are not grading with the same reader that picked the sample)
  reads every seed; the seed with the highest selector NED is kept. An item is
  "accepted" if selector NED >= --accept and the selector sees no Japanese.
  The summary reports, per run: seed 0 only (no selection), auto-selected best-of-N
  (all items), and the accepted subset with its yield.

Any OpenAI-compatible chat endpoint works (one HTTP call per question, stdlib only):
  OpenAI   --base-url https://api.openai.com/v1            key in OPENAI_API_KEY
  Gemini   --base-url https://generativelanguage.googleapis.com/v1beta/openai
           (models like gemini-2.5-flash)                    key in GEMINI_API_KEY
  local    vLLM / Ollama serving Qwen2.5-VL, --base-url http://localhost:8000/v1
Each answer is cached in <out>/cache.jsonl, so reruns and new runs only pay for new images.

usage:
  python judge_sfx.py --out /path/to/calli_out/eval \
      --run calligrapher=/path/to/calli_out/bench \
      --run naive=/path/to/calli_out/bench_naive --original \
      
  add --dry-run to only write the judge crops (no API calls) and check them by eye.
"""
import argparse
import base64
import csv
import glob
import hashlib
import io
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image

READ_PROMPT = (
    "This is a crop of a manga page around a sound effect. Transcribe the English "
    "(Latin-alphabet) sound-effect lettering exactly as it is written, letter by letter, "
    "even if it is not a real word. Reply with the letters only. If there are no Latin "
    "letters, reply NONE.")
JP_PROMPT = (
    "This is a region cut out of a manga page (everything outside it is blanked white). "
    "Are any Japanese characters (hiragana, katakana or kanji) visible in this image? "
    "Answer with exactly one word: True or False.")

# OnomatoBridge Table 1 / user study, for the summary (their 92-SFX subset, their judge)
REPORTED = [
    ("Naive overlay (reported)", 0.892, 0.511),
    ("FLUX.1 Kontext (reported)", 0.539, 0.277),
    ("Qwen-Image-Edit (reported)", 0.567, 0.455),
    ("Gemini 3 Pro Image (reported)", 0.718, 0.395),
    ("OnomatoBridge (reported)", 0.783, 0.225),
]


# ----------------------------------------------------------------------------
# scoring
# ----------------------------------------------------------------------------
def letters(s):
    s = (s or "").upper()
    if s.strip() in ("NONE", "NONE."):
        return ""
    return re.sub(r"[^A-Z]", "", s)


def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def ned(read, target):
    a, b = letters(read), letters(target)
    if not a and not b:
        return 1.0
    return 1.0 - levenshtein(a, b) / max(len(a), len(b))


def parse_bool(ans):
    a = (ans or "").strip().lower()
    if a.startswith("true") or a.startswith("yes"):
        return True
    if a.startswith("false") or a.startswith("no"):
        return False
    m = re.search(r"\b(true|false)\b", a)
    return (m.group(1) == "true") if m else None


# ----------------------------------------------------------------------------
# images
# ----------------------------------------------------------------------------
def judge_crop(img_path, mask_path, pad=0.10, max_side=768, only_sfx=False, grow=0.02):
    """The SFX's bounding box (from the dilated mask) + padding, on the given image.
    only_sfx=True whites out everything outside the SFX mask (grown by `grow` x side),
    so other Japanese on the page (speech bubbles, captions, other SFX) can't trigger
    the Japanese-residue question. Used for JPDet; NED uses the plain crop."""
    img = Image.open(img_path).convert("RGB")
    m = np.array(Image.open(mask_path).convert("L")) > 127
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        box = (0, 0, img.width, img.height)
    else:
        sx, sy = img.width / m.shape[1], img.height / m.shape[0]
        x0, x1, y0, y1 = xs.min() * sx, (xs.max() + 1) * sx, ys.min() * sy, (ys.max() + 1) * sy
        px, py = (x1 - x0) * pad, (y1 - y0) * pad
        box = (int(max(0, x0 - px)), int(max(0, y0 - py)),
               int(min(img.width, x1 + px)), int(min(img.height, y1 + py)))
    if only_sfx and len(xs):
        mm = Image.fromarray((m * 255).astype(np.uint8)).resize(img.size, Image.NEAREST)
        k = max(3, int(round(grow * img.width)) | 1)
        mm = cv2.dilate(np.array(mm), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
        a = np.array(img)
        a[~mm] = 255
        img = Image.fromarray(a)
    c = img.crop(box)
    c.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    c.save(buf, "PNG")
    return buf.getvalue()


# ----------------------------------------------------------------------------
# API client (OpenAI-compatible chat completions)
# ----------------------------------------------------------------------------
class Client:
    def __init__(self, base_url, api_key, extra=None, max_tokens=512, timeout=120, rpm=0):
        # note: OpenRouter reserves credit for max_tokens on every in-flight call
        self.rpm = rpm                      # requests per minute cap (0 = none)
        self._next = 0.0
        self._lock = threading.Lock()
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.key = api_key
        self.extra = extra or {}
        self.max_tokens = max_tokens
        self.timeout = timeout

    def _pace(self):
        if not self.rpm:
            return
        with self._lock:
            now = time.time()
            wait = self._next - now
            self._next = max(now, self._next) + 60.0 / self.rpm
        if wait > 0:
            time.sleep(wait)

    def ask(self, model, prompt, png_bytes=None, retries=10):
        """png_bytes: None (text only), one PNG as bytes, or a list of PNGs."""
        content = [{"type": "text", "text": prompt}]
        if png_bytes is None:
            images = []
        elif isinstance(png_bytes, (bytes, bytearray)):
            images = [png_bytes]
        else:
            images = list(png_bytes)            # a list of images (translate_sfx.py)
        for img in images:
            b64 = base64.b64encode(img).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
        body = {
            "model": model,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": content}],
        }
        body.update(self.extra)
        data = json.dumps(body).encode()
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        delay = 2.0
        for attempt in range(retries):
            try:
                self._pace()
                req = urllib.request.Request(self.url, data=data, headers=headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    out = json.loads(r.read())
                return (out["choices"][0]["message"].get("content") or "").strip()
            except urllib.error.HTTPError as e:
                msg = e.read()[:300].decode(errors="replace")
                busy = e.code == 402 and "in_flight" in msg      # OpenRouter: wait for in-flight calls
                if (e.code in (429, 500, 502, 503, 504) or busy) and attempt < retries - 1:
                    time.sleep(delay + random.random())
                    delay = min(delay * 2, 60)
                    continue
                raise RuntimeError(f"HTTP {e.code} from {self.url}: {msg}") from None
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt < retries - 1:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise RuntimeError(f"cannot reach {self.url}: {e}") from None


class Cache:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.d = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for ln in f:
                    try:
                        r = json.loads(ln)
                        self.d[r["k"]] = r["a"]
                    except (json.JSONDecodeError, KeyError):
                        pass

    def get(self, k):
        return self.d.get(k)

    def put(self, k, a):
        with self.lock:
            self.d[k] = a
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"k": k, "a": a}, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------
# collecting runs
# ----------------------------------------------------------------------------
def collect(path):
    """{id: {"ja", "en", "dir", "seeds": {seed: composite path}}} from every log.json
    under `path` (a run folder with *_shardN subfolders, or one shard folder)."""
    logs = sorted(set(glob.glob(os.path.join(path, "log.json")) +
                      glob.glob(os.path.join(path, "*", "log.json"))))
    items = {}
    for lp in logs:
        if os.path.basename(os.path.dirname(lp)).startswith("prep_"):
            continue
        d = os.path.dirname(lp)
        with open(lp, encoding="utf-8") as f:
            samples = json.load(f).get("samples", [])
        for s in samples:
            sd = os.path.join(d, s["id"])
            comp = os.path.join(sd, f"composite_s{s['seed']}.png")
            if not os.path.exists(comp):
                continue
            it = items.setdefault(s["id"], {"ja": s["ja"], "en": s["en"], "dir": sd, "seeds": {}})
            it["seeds"][s["seed"]] = comp
    return items


def bootstrap_ci(vals, n=2000, seed=0):
    vals = np.asarray([v for v in vals if v is not None], float)
    if len(vals) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    means = vals[rng.integers(0, len(vals), (n, len(vals)))].mean(1)
    return float(vals.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, metavar="NAME=PATH",
                    help="a method's output folder (repeatable)")
    ap.add_argument("--original", action="store_true",
                    help="also judge the untouched crops (sanity check: JPDet should be near 1)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", default="", help="restrict to these ids (file or comma list)")
    ap.add_argument("--judge-model", default="openai/gpt-4o")
    ap.add_argument("--select-model", default="google/gemini-3.8-flash",
                    help="reader used to pick the best seed and to accept/reject; 'none' = no selection")
    ap.add_argument("--accept", type=float, default=0.8, help="selector NED needed to accept an item")
    ap.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    ap.add_argument("--select-base-url", default="", help="default: same as --base-url")
    ap.add_argument("--select-api-key-env", default="", help="default: same as --api-key-env")
    ap.add_argument("--extra", default="", help='extra JSON for the request body, e.g. \'{"reasoning_effort":"none"}\'')
    ap.add_argument("--max-tokens", type=int, default=2048,
                    help="cap on each answer; high enough that thinking models (e.g. Gemini Flash) aren't cut off. "
                         "OpenRouter reserves credit for this many tokens per call in flight")
    ap.add_argument("--max-side", type=int, default=768,
                    help="judge crops are shrunk to this many pixels on the long side")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--judge-rpm", type=float, default=0,
                    help="max judge requests per minute (OpenRouter new accounts: 20 for openai/gpt-4o -> use 18)")
    ap.add_argument("--select-rpm", type=float, default=0, help="same for the selector model")
    ap.add_argument("--dry-run", action="store_true", help="write judge crops only, no API calls")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    runs = {}
    for spec in args.run:
        name, _, path = spec.partition("=")
        if not path:
            sys.exit(f"--run needs NAME=PATH, got {spec}")
        runs[name] = collect(path)
        n_seeds = sum(len(v["seeds"]) for v in runs[name].values())
        print(f"[run] {name}: {len(runs[name])} SFX, {n_seeds} images from {path}")
    if args.ids:
        if os.path.isfile(args.ids):
            with open(args.ids, encoding="utf-8") as f:
                keep = {ln.strip() for ln in f if ln.strip() and not ln.startswith("#")}
        else:
            keep = {x.strip() for x in args.ids.split(",") if x.strip()}
        runs = {k: {i: v for i, v in r.items() if i in keep} for k, r in runs.items()}
    if args.original:
        first = next(iter(runs.values()))
        runs["original"] = {i: {**v, "seeds": {0: os.path.join(v["dir"], "crop.png")}}
                            for i, v in first.items()}
    common = set.intersection(*[set(r) for r in runs.values()])
    for k, r in runs.items():
        if len(r) != len(common):
            print(f"[warn] {k}: {len(r) - len(common)} SFX not in every run; the summary uses the "
                  f"{len(common)} common ones")

    selecting = args.select_model.lower() != "none"
    if selecting and args.select_model == args.judge_model:
        print("[warn] selector == judge: selection will inflate the judge's NED. Use a different model.")

    # crops
    crop_dir = os.path.join(args.out, "judge_crops")
    jobs = []   # (run, id, seed, png for reading, png for the Japanese question)
    for rn, r in runs.items():
        for i in sorted(common):
            it = r[i]
            mask = os.path.join(it["dir"], "mask.png")
            for seed, p in sorted(it["seeds"].items()):
                png = judge_crop(p, mask, max_side=args.max_side)
                png_jp = judge_crop(p, mask, max_side=args.max_side, only_sfx=True)
                jobs.append((rn, i, seed, png, png_jp))
                if args.dry_run:
                    os.makedirs(os.path.join(crop_dir, rn), exist_ok=True)
                    with open(os.path.join(crop_dir, rn, f"{i}_s{seed}.png"), "wb") as f:
                        f.write(png)
                    with open(os.path.join(crop_dir, rn, f"{i}_s{seed}_jp.png"), "wb") as f:
                        f.write(png_jp)
    if args.dry_run:
        print(f"[dry-run] {len(jobs)} judge crops in {crop_dir}")
        return

    key = os.environ.get(args.api_key_env, "")
    extra = json.loads(args.extra) if args.extra else {}
    judge = Client(args.base_url, key, extra, args.max_tokens, rpm=args.judge_rpm)
    sel = Client(args.select_base_url or args.base_url,
                 os.environ.get(args.select_api_key_env or args.api_key_env, ""), extra, args.max_tokens,
                 rpm=args.select_rpm)
    cache = Cache(os.path.join(args.out, "cache.jsonl"))

    def ask(client, model, kind, png):
        h = hashlib.sha1(png).hexdigest()
        k = f"{model}|{kind}|{h}"
        a = cache.get(k)
        if not a:
            a = client.ask(model, READ_PROMPT if kind == "read" else JP_PROMPT, png)
            cache.put(k, a)
        return a

    multi = {rn for rn, r in runs.items() if any(len(r[i]["seeds"]) > 1 for i in common)}
    tasks = []
    for rn, i, seed, png, png_jp in jobs:
        tasks.append(("judge", "read", rn, i, seed, png))
        tasks.append(("judge", "jp", rn, i, seed, png_jp))
        if selecting and rn in multi:
            tasks.append(("sel", "read", rn, i, seed, png))
            tasks.append(("sel", "jp", rn, i, seed, png_jp))
    def _model(who):
        return args.judge_model if who == "judge" else args.select_model
    todo = sum(cache.get(f"{_model(t[0])}|{t[1]}|{hashlib.sha1(t[5]).hexdigest()}") is None for t in tasks)
    print(f"[judge] {len(tasks)} questions, {todo} not cached yet")

    answers = {}
    done = [0]
    lock = threading.Lock()

    failed = []

    def work(t):
        who, kind, rn, i, seed, png = t
        client, model = (judge, args.judge_model) if who == "judge" else (sel, args.select_model)
        try:
            a = ask(client, model, kind, png)
        except RuntimeError as e:
            with lock:
                failed.append(t)
                if len(failed) <= 3:
                    print(f"  [failed] {rn} {i} seed {seed} {who}/{kind}: {str(e)[:160]}", flush=True)
            return
        with lock:
            answers[(who, kind, rn, i, seed)] = a
            done[0] += 1
            if done[0] % 100 == 0:
                print(f"  {done[0]}/{len(tasks)}", flush=True)

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(work, tasks))
    if failed:
        print(f"\n[incomplete] {len(failed)} of {len(tasks)} questions failed (answers so far are saved in "
              f"{args.out}/cache.jsonl). Run the same command again to fill them in; add --judge-rpm 18 "
              f"if the errors were rate limits.")
        sys.exit(1)

    # per item
    rows = []
    for rn, r in runs.items():
        for i in sorted(common):
            it = r[i]
            per_seed = []
            for seed in sorted(it["seeds"]):
                jr = answers[("judge", "read", rn, i, seed)]
                jj = parse_bool(answers[("judge", "jp", rn, i, seed)])
                row = {"run": rn, "id": i, "ja": it["ja"], "en": it["en"], "seed": seed,
                       "image": it["seeds"][seed], "crop": os.path.join(it["dir"], "crop.png"),
                       "judge_read": jr, "ned": round(ned(jr, it["en"]), 4), "jp": jj,
                       "sel_read": "", "sel_ned": "", "sel_jp": "", "selected": "", "accepted": ""}
                if selecting and rn in multi:
                    sr = answers[("sel", "read", rn, i, seed)]
                    row.update(sel_read=sr, sel_ned=round(ned(sr, it["en"]), 4),
                               sel_jp=parse_bool(answers[("sel", "jp", rn, i, seed)]))
                per_seed.append(row)
            if selecting and rn in multi:
                best = max(per_seed, key=lambda x: (x["sel_ned"], x["sel_jp"] is False, -x["seed"]))
                for x in per_seed:
                    x["selected"] = x is best
                best["accepted"] = best["sel_ned"] >= args.accept and best["sel_jp"] is not True
            rows.extend(per_seed)

    with open(os.path.join(args.out, "items.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # summary
    def stats(sub):
        n_ = bootstrap_ci([x["ned"] for x in sub])
        j_ = bootstrap_ci([float(x["jp"]) for x in sub if x["jp"] is not None])
        return {"n": len(sub), "NED": n_[0], "NED_ci": n_[1:], "JPDet": j_[0], "JPDet_ci": j_[1:]}

    table = []
    for rn in runs:
        rr = [x for x in rows if x["run"] == rn]
        seed0 = [x for x in rr if x["seed"] == min(runs[rn][x["id"]]["seeds"])]
        table.append((f"{rn}: seed 0" if rn in multi else rn, stats(seed0), ""))
        if selecting and rn in multi:
            chosen = [x for x in rr if x["selected"] is True]
            acc = [x for x in chosen if x["accepted"] is True]
            table.append((f"{rn}: auto-selected best of {max(len(v['seeds']) for v in runs[rn].values())}",
                          stats(chosen), ""))
            table.append((f"{rn}: accepted only", stats(acc), f"yield {len(acc)}/{len(chosen)} "
                          f"= {100 * len(acc) / max(len(chosen), 1):.0f}%"))

    lines = [f"Judge: {args.judge_model}   selector: {args.select_model if selecting else 'none'}   "
             f"accept: selector NED >= {args.accept} and no Japanese seen", "",
             "| method | n | NED ↑ (95% CI) | JPDet ↓ (95% CI) | note |", "|---|---|---|---|---|"]
    for name, s, note in table:
        lines.append(f"| {name} | {s['n']} | {s['NED']:.3f} ({s['NED_ci'][0]:.3f}–{s['NED_ci'][1]:.3f}) | "
                     f"{s['JPDet']:.3f} ({s['JPDet_ci'][0]:.3f}–{s['JPDet_ci'][1]:.3f}) | {note} |")
    for name, n_, j_ in REPORTED:
        lines.append(f"| {name} | 92 | {n_:.3f} | {j_:.3f} | their set and judge |")
    md = "\n".join(lines) + "\n"
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(md)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump([{"method": a, **b, "note": c} for a, b, c in table], f, indent=1)
    print(md)
    print(f"[done] {args.out}/items.csv, summary.md")


if __name__ == "__main__":
    main()
