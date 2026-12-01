#!/usr/bin/env python
"""Put a translation condition's English words into a manifest's "en" field, so
run_calligrapher_sfx.py renders the VLM's translations (end-to-end demo).

usage: python apply_translations.py trans40_manifest.jsonl translations/PD__google_gemini-3.8-flash.jsonl ^
           trans40_PD_manifest.jsonl
SFX whose translation is empty or flagged "invalid" are left out (listed on screen).
"""
import json
import sys


def main(manifest, translations, out):
    tr = {}
    with open(translations, encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            tr[r["id"]] = r     # last line wins
    n, skipped = 0, []
    with open(manifest, encoding="utf-8") as f, open(out, "w", encoding="utf-8") as g:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            t = tr.get(r["id"])
            if not t or not t.get("english") or t.get("source") == "invalid":
                skipped.append(r["id"])
                continue
            r["en"] = t["english"]
            g.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    print(f"{n} SFX with English written to {out}")
    if skipped:
        print(f"left out (no usable translation): {skipped}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:4])
