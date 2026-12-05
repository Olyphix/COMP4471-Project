#!/usr/bin/env python
"""Translation stage: Japanese manga SFX -> English lettering word, under several
input conditions, through any OpenAI-compatible endpoint (default: OpenRouter).

Conditions (--cond, comma-separated):
  G     glossary lookup (sfx_glossary.py), the stand-in used so far. No API call.
  T     VLM, Japanese text only (OnomatoBridge's condition).
  P     VLM + the panel: a clean image and the same image with each SFX outlined in
        red and numbered (sfx_context.py). SFX in the same panel go in one call.
  PD    P + the page's dialogue from Manga109 <text> (reading order; lines inside the
        SFX's panel are marked).
  PDnb  PD without the letter budget (tests whether the budget costs meaning).
  PAGE  the main method: Lippmann et al. 2024's best Japanese-English setting
        (PBP-VIS-NUM: whole page image, lines numbered in reading order, all lines of
        the page in one call) adapted to SFX: the whole page, plus the same page with
        every SFX outlined and numbered in reading order, and the page's dialogue.
        One call per page. --full-manifest sfx_manifest.jsonl also includes the other
        SFX on those pages, as the paper translates whole pages.
All VLM conditions use the same prompt core and the same JSON answer format:
  {"id", "jp_read", "kind": giongo|giseigo|gitaigo, "depicts", "english", "alternatives"}

Letter budget (all VLM conditions except PDnb): at most 6 letters when the Japanese has
1-2 characters (not counting ッ and punctuation), else 8. Calligrapher misspells long
words more often, so the translator is asked for short, drawable words.

Validation: english must be A-Z with at most one hyphen, no spaces, within the budget.
An invalid answer is retried once with the problem stated; then the first valid
alternative is used; then the glossary; otherwise the item is kept and flagged.
Every answer is appended to <out>/<cond>__<model>.jsonl at once, so a rerun skips
what is done (same prompt version). Translations are NOT printed (keep the gold
annotation blind); use --show to print them.

usage (Windows, from calligrapher_manga):
  set OPENROUTER_API_KEY=sk-or-...
  python translate_sfx.py --manifest trans40_manifest.jsonl ^
      --image-root "/path/to/Manga109_released_2026_05_21/images" ^
      --ann-root "/path/to/Manga109_released_2026_05_21/annotations" ^
      --cond PAGE --model google/gemini-3.8-flash --out translations
  add --dry-run to write the exact prompts and images to <out>/dryrun/ without calling the API.
  python translate_sfx.py --list-models gemini   lists vision models on OpenRouter with prices.
"""
import argparse
import json
import os
import re
import sys
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from judge_sfx import Client  # noqa: E402
from sfx_context import (Annotations, build_contexts, build_page_contexts, load_manifest, load_rgb,  # noqa: E402
                         read_ids, views)  # noqa: E402
from sfx_glossary import lookup  # noqa: E402

PROMPT_VERSION = "v1"
# the prompt's example words; must not overlap the evaluation set (checked at start-up)
PROMPT_EXAMPLES = ["バタン", "パリン", "ウワーン", "ワンワン", "ニヤリ", "キラキラ", "ゾクッ"]
VLM_CONDS = ("T", "P", "PD", "PDnb", "PAGE")
IMG_CONDS = ("P", "PD", "PDnb", "PAGE")
SKIP_CHARS = set("ッっ・…!！?？☆★♡♥〜～~。、 　")
WORD_RE = re.compile(r"^[A-Z]+(-[A-Z]+)?$")

CORE = """You are an experienced manga letterer localising Japanese sound effects (SFX) for an English edition. Each English SFX will be hand-lettered in place of the Japanese one, in the same style.

Japanese SFX are of three kinds:
- giongo: a real sound made by an object or an action (バタン = SLAM, パリン = SHATTER)
- giseigo: a sound from a person's or animal's voice (ウワーン = WAAAH for crying, ワンワン = WOOF)
- gitaigo: a mimetic word for a state, feeling, look or manner that makes no real sound (ニヤリ = a sly smile, キラキラ = sparkling, ゾクッ = a chill down the spine). English letterers render these either as a descriptive word (SMIRK, SPARKLE, SHIVER) or as an English comic sound, whichever reads naturally.
The same Japanese word can mean different things in different scenes, so decide its meaning from the context you are given.

Rules for "english":
- one word in capital letters A-Z; one hyphen is allowed (KA-BOOM); no spaces, digits or punctuation
- no repetition (BAM, not BAM BAM); stretch a sound with repeated letters only if it matters (WHOOOSH)
{budget_rule}- it must read naturally as English comic lettering
Give 2 alternatives that follow the same rules."""

BUDGET_RULE = "- at most the number of letters given for each SFX (the hyphen does not count); shorter is fine\n"

ANSWER = """Reply with only a JSON array, one object per numbered SFX, nothing else:
[{"id": 1, "jp_read": "<the Japanese as you read it>", "kind": "giongo|giseigo|gitaigo", "depicts": "<what it conveys here, under 15 words>", "english": "<WORD>", "alternatives": ["<WORD>", "<WORD>"]}]"""

T_CONTEXT = "No image is available; you only have the Japanese transcription.\n\nSFX:\n{items}"
P_CONTEXT = ("Image 1 is a manga panel. Image 2 is the same panel with each SFX outlined in red"
             "{numbered}. The Japanese transcriptions below come from an annotator; if the image clearly "
             "shows a different reading, put the reading you see in jp_read.\n\nSFX:\n{items}")
PAGE_CONTEXT = ("Image 1 is a manga page. Image 2 is the same page with each SFX outlined in red and "
                "numbered in reading order. The Japanese transcriptions below come from an annotator; if the "
                "image clearly shows a different reading, put the reading you see in jp_read. Use the whole "
                "page (the scene, the characters, the story so far) to decide what each SFX means.\n\nSFX:\n{items}")
PAGE_DIALOGUE = "\n\nDialogue on this page, in reading order (Japanese):\n{lines}"
D_CONTEXT = ("\n\nDialogue on this page, in reading order (Japanese). Lines marked * are inside this panel; "
             "the others are from the rest of the page:\n{lines}")
NO_DIALOGUE = "\n\nThere is no dialogue on this page."


def n_chars(ja):
    return sum(1 for c in ja if c not in SKIP_CHARS)


def letter_budget(ja):
    return 6 if n_chars(ja) <= 2 else 8


def clean_word(s):
    s = (s or "").strip().strip("\"'“”‘’`").upper()
    return s.rstrip("!.?…")


def problems(word, budget):
    """List of rule violations for an english word (empty = valid)."""
    if not word:
        return ["empty"]
    out = []
    if not WORD_RE.match(word):
        out.append(f"'{word}' must be capital letters A-Z with at most one hyphen, no spaces or symbols")
    n = len(re.sub(r"[^A-Z]", "", word))
    if budget and n > budget:
        out.append(f"'{word}' has {n} letters, more than the {budget} allowed")
    return out


def parse_answer(text):
    """JSON array (or one object) from a model reply; tolerant to ``` fences and prose."""
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    for opener, closer in (("[", "]"), ("{", "}")):
        i, j = t.find(opener), t.rfind(closer)
        if i != -1 and j > i:
            try:
                v = json.loads(t[i:j + 1])
                return v if isinstance(v, list) else [v]
            except json.JSONDecodeError:
                continue
    return None


def model_slug(m):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", m)


# ----------------------------------------------------------------------------
# prompts
# ----------------------------------------------------------------------------
def build_prompt(cond, recs, dialogue_lines):
    use_budget = cond != "PDnb"
    items = []
    for k, r in enumerate(recs, 1):
        b = f" (max {letter_budget(r['ja'])} letters)" if use_budget else ""
        items.append(f"{k}. {r['ja']}{b}")
    items = "\n".join(items)
    head = CORE.format(budget_rule=BUDGET_RULE if use_budget else "")
    if cond == "T":
        ctx = T_CONTEXT.format(items=items)
    elif cond == "PAGE":
        ctx = PAGE_CONTEXT.format(items=items)
        ctx += PAGE_DIALOGUE.format(lines="\n".join(s for s, _ in dialogue_lines)) if dialogue_lines else NO_DIALOGUE
    else:
        ctx = P_CONTEXT.format(numbered=" and numbered" if len(recs) > 1 else " (it is SFX 1)",
                               items=items)
        if cond in ("PD", "PDnb"):
            if dialogue_lines:
                ctx += D_CONTEXT.format(lines="\n".join(("* " if p else "  ") + s for s, p in dialogue_lines))
            else:
                ctx += NO_DIALOGUE
    return f"{head}\n\n{ctx}\n\n{ANSWER}"


# ----------------------------------------------------------------------------
# OpenRouter model check
# ----------------------------------------------------------------------------
def openrouter_models():
    with urllib.request.urlopen("https://openrouter.ai/api/v1/models", timeout=60) as r:
        return json.loads(r.read())["data"]


def check_model(model, need_image):
    try:
        ms = {m["id"]: m for m in openrouter_models()}
    except Exception as e:  # noqa: BLE001
        print(f"[warn] could not fetch the OpenRouter model list ({e}); not checking {model}")
        return
    if model not in ms:
        near = [i for i in ms if model.split("/")[-1].split("-")[0] in i][:10]
        sys.exit(f"[error] {model} is not an OpenRouter model id. Similar: {near}\n"
                 f"        Run: python translate_sfx.py --list-models <word>")
    mods = ms[model].get("architecture", {}).get("input_modalities", [])
    if need_image and "image" not in mods:
        sys.exit(f"[error] {model} does not take image input on OpenRouter (input: {mods})")
    p = ms[model].get("pricing", {})
    print(f"[model] {model}: input {mods}, ${float(p.get('prompt', 0)) * 1e6:.2f}/M in, "
          f"${float(p.get('completion', 0)) * 1e6:.2f}/M out")


def list_models(word):
    for m in sorted(openrouter_models(), key=lambda m: m["id"]):
        mods = m.get("architecture", {}).get("input_modalities", [])
        if word.lower() in m["id"].lower() and "image" in mods:
            p = m.get("pricing", {})
            print(f"{m['id']:55s} ${float(p.get('prompt', 0)) * 1e6:7.2f}/M in  "
                  f"${float(p.get('completion', 0)) * 1e6:7.2f}/M out")


# ----------------------------------------------------------------------------
def _utf8_console():
    """Windows consoles may not be UTF-8; never crash on printing Japanese."""
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


def main():
    _utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="trans40_manifest.jsonl")
    ap.add_argument("--image-root", default="")
    ap.add_argument("--ann-root", default="", help="Manga109 annotations/ folder (needed for P/PD)")
    ap.add_argument("--ids", default="", help="restrict to these ids (file or comma list)")
    ap.add_argument("--cond", default="PAGE")
    ap.add_argument("--model", default="google/gemini-3.8-flash")
    ap.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    ap.add_argument("--extra", default="", help='extra JSON for the request body')
    ap.add_argument("--max-tokens", type=int, default=16384,
                    help="room for thinking models; raise if answers come back empty")
    ap.add_argument("--context", choices=["panel", "page"], default="panel",
                    help="image region for P/PD (page = the whole page; for an ablation)")
    ap.add_argument("--max-side", type=int, default=0,
                    help="long side of the images sent (default 1024 for panels, 1600 for PAGE)")
    ap.add_argument("--full-manifest", default="",
                    help="PAGE: also number and translate every other SFX on the same pages, taken "
                         "from this manifest (e.g. sfx_manifest.jsonl); the paper translates a whole page at once")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="translations")
    ap.add_argument("--dry-run", action="store_true", help="write prompts + images, no API calls")
    ap.add_argument("--show", action="store_true", help="print the translations (breaks blinding)")
    ap.add_argument("--list-models", default=None, metavar="WORD",
                    help="list OpenRouter vision models whose id contains WORD, then exit")
    a = ap.parse_args()

    if a.list_models is not None:
        list_models(a.list_models)
        return

    conds = [c.strip() for c in a.cond.split(",") if c.strip()]
    bad = [c for c in conds if c not in ("G",) + VLM_CONDS]
    if bad:
        sys.exit(f"unknown condition(s) {bad}")
    recs = load_manifest(a.manifest, a.image_root)
    if a.ids:
        keep = set(read_ids(a.ids))
        recs = [r for r in recs if r["id"] in keep]
    os.makedirs(a.out, exist_ok=True)
    print(f"[data] {len(recs)} SFX from {a.manifest}")
    from sfx_glossary import loose
    ex = {loose(e) for e in PROMPT_EXAMPLES}
    clash = [r["ja"] for r in recs if loose(r["ja"]) in ex]
    if clash:
        print(f"[warn] the prompt's example words also appear in this set: {clash}")

    need_vlm = any(c in VLM_CONDS for c in conds)
    need_img = any(c in IMG_CONDS for c in conds)
    if need_img and not a.ann_root:
        sys.exit("--ann-root (Manga109 annotations/) is needed for P/PD/PDnb/PAGE")
    if need_vlm and not a.dry_run and "openrouter.ai" in a.base_url:
        check_model(a.model, need_img)
    client = None
    if need_vlm and not a.dry_run:
        key = os.environ.get(a.api_key_env, "")
        if not key:
            sys.exit(f"set the API key first: set {a.api_key_env}=...   (PowerShell: $env:{a.api_key_env}=\"...\")")
        client = Client(a.base_url, key, json.loads(a.extra) if a.extra else {}, a.max_tokens)

    ann = Annotations(a.ann_root) if need_img else None
    ctxs = build_contexts(recs, ann, context=a.context) if any(c in ("P", "PD", "PDnb") for c in conds) else None
    page_ctxs = None
    if "PAGE" in conds:
        page_recs = recs
        if a.full_manifest:
            pages = {r["image_rel"] for r in recs}
            have = {r["id"] for r in recs}
            extra = [r for r in load_manifest(a.full_manifest, a.image_root)
                     if r["image_rel"] in pages and r["id"] not in have]
            page_recs = recs + extra
            print(f"[PAGE] +{len(extra)} other SFX on the same pages from {a.full_manifest}")
        page_ctxs = build_page_contexts(page_recs, ann)
    lock = threading.Lock()

    for cond in conds:
        model = "glossary" if cond == "G" else a.model
        path = os.path.join(a.out, f"{cond}__{model_slug(model)}.jsonl")
        done = set()
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for ln in f:
                    try:
                        d = json.loads(ln)
                    except json.JSONDecodeError:
                        continue
                    if d.get("prompt_version") == PROMPT_VERSION:
                        done.add(d["id"])

        def write(row):
            with lock:
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if a.show:
                    print(f"  [{cond}] {row['ja']} -> {row['english']} ({row['source']})")

        def base_row(r, budget):
            return {"id": r["id"], "cond": cond, "model": model, "prompt_version": PROMPT_VERSION,
                    "ja": r["ja"], "group": r.get("group", ""), "budget": budget}

        if cond == "G":
            n = 0
            for r in recs:
                if r["id"] in done or a.dry_run:
                    continue
                en, src = lookup(r["ja"], with_source=True)
                write({**base_row(r, None), "english": clean_word(en) if en else "", "alternatives": [],
                       "kind": "", "depicts": "", "jp_read": "", "source": f"glossary:{src}" if en else "none",
                       "problems": problems(clean_word(en), None) if en else ["no glossary entry"]})
                n += 1
            print(f"[G] {n} written, {len(done)} already done -> {path}")
            continue

        # VLM conditions: one job per call
        if cond == "T":
            jobs = [{"key": r["id"], "recs": [r], "images": None, "dialogue": [], "info": None, "box": None}
                    for r in recs]
        elif cond == "PAGE":
            jobs = [{"key": g["key"], "recs": g["recs"], "image": g["image"], "box": g["box"],
                     "dialogue": g["dialogue"], "info": g["info"]} for g in page_ctxs]
        else:
            jobs = [{"key": g["key"], "recs": g["recs"], "image": g["image"], "box": g["box"],
                     "dialogue": g["dialogue"], "info": g["info"]} for g in ctxs]
        jobs = [j for j in jobs if not all(r["id"] in done for r in j["recs"])]
        print(f"[{cond}] {len(jobs)} calls to make ({len(done)} SFX already done) -> {path}")

        def run(job):
            recs_j = job["recs"]
            prompt = build_prompt(cond, recs_j, job["dialogue"] if cond in ("PD", "PDnb", "PAGE") else [])
            max_side = a.max_side or (1600 if cond == "PAGE" else 1024)
            imgs = None
            if cond != "T":
                imgs = list(views(load_rgb(job["image"]), job["box"],
                                  [(k + 1, r["polygon"]) for k, r in enumerate(recs_j)], max_side))
            if a.dry_run:
                d = os.path.join(a.out, "dryrun", cond)
                os.makedirs(d, exist_ok=True)
                base = os.path.join(d, job["key"][:120])
                with open(base + "_prompt.txt", "w", encoding="utf-8") as f:
                    f.write(prompt)
                for k, png in enumerate(imgs or [], 1):
                    with open(f"{base}_img{k}.png", "wb") as f:
                        f.write(png)
                return
            budgets = {k: (letter_budget(r["ja"]) if cond != "PDnb" else None) for k, r in enumerate(recs_j, 1)}
            raw = client.ask(a.model, prompt, imgs)
            ans = parse_answer(raw)
            raws = [raw]

            def by_id(ans_):
                out = {}
                for k, o in enumerate(ans_ or [], 1):
                    if isinstance(o, dict):
                        try:
                            out[int(o.get("id", k))] = o
                        except (TypeError, ValueError):
                            out[k] = o
                return out

            got = by_id(ans)
            errs = []
            for k in budgets:
                o = got.get(k)
                if o is None:
                    errs.append(f"SFX {k}: missing from the answer")
                else:
                    for p in problems(clean_word(o.get("english")), budgets[k]):
                        errs.append(f"SFX {k}: {p}")
            retried = False
            if errs or ans is None:
                retried = True
                fix = ("\n\nYour previous answer could not be used:\n- " +
                       ("\n- ".join(errs) if ans is not None else "it was not a valid JSON array") +
                       "\nAnswer again for every numbered SFX, following the rules and the JSON format exactly.")
                raw2 = client.ask(a.model, prompt + fix, imgs)
                raws.append(raw2)
                got2 = by_id(parse_answer(raw2))
                for k in budgets:     # take the retry where it is better
                    o1, o2 = got.get(k), got2.get(k)
                    ok1 = o1 is not None and not problems(clean_word(o1.get("english")), budgets[k])
                    if not ok1 and o2 is not None:
                        got[k] = o2
            for k, r in enumerate(recs_j, 1):
                o = got.get(k) or {}
                b = budgets[k]
                word = clean_word(o.get("english"))
                alts = [clean_word(x) for x in (o.get("alternatives") or []) if isinstance(x, str)]
                src = "retry" if retried else "model"
                probs = problems(word, b)
                if probs:
                    alt = next((x for x in alts if not problems(x, b)), None)
                    gl = clean_word(lookup(r["ja"]) or "")
                    if alt:
                        word, src = alt, "alternative"
                    elif gl and not problems(gl, b):
                        word, src = gl, "glossary"
                    else:
                        src = "invalid"
                row = {**base_row(r, b), "english": word, "alternatives": alts,
                       "kind": str(o.get("kind", "")).lower().strip(), "depicts": o.get("depicts", ""),
                       "jp_read": o.get("jp_read", ""), "source": src, "problems": probs,
                       "n_in_call": len(recs_j), "panel": job["info"], "box": job["box"],
                       "n_dialogue": len(job["dialogue"]) if cond in ("PD", "PDnb", "PAGE") else 0,
                       "raw": raws}
                write(row)

        errors = []

        def safe(job):
            try:
                run(job)
            except Exception as e:  # noqa: BLE001
                errors.append((job["key"], str(e)))
                print(f"  [error] {job['key']}: {e}", flush=True)

        with ThreadPoolExecutor(max(1, a.workers)) as ex:
            list(ex.map(safe, jobs))
        if a.dry_run:
            print(f"[{cond}] dry run: prompts/images in {os.path.join(a.out, 'dryrun', cond)}")
        elif errors:
            print(f"[{cond}] {len(errors)} calls failed; rerun the same command to retry them")

    if not a.dry_run:
        print(f"[done] results in {a.out}/  (not printed, to keep the gold annotation blind)")


if __name__ == "__main__":
    main()
