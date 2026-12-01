#!/usr/bin/env python
"""Build the benchmark manifest: the SFX listed in an id file, with the English
target from a translations TSV (<japanese>\t<english>) put in each line's "en".

usage: python make_bench_manifest.py sfx_manifest.jsonl bench384_ids.txt \
           bench384_translations.tsv bench384_manifest.jsonl
"""
import json
import sys


def main(manifest, ids_file, tsv, out):
    with open(ids_file, encoding="utf-8") as f:
        ids = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    tr = {}
    with open(tsv, encoding="utf-8") as f:
        for ln in f:
            ln = ln.rstrip("\n")
            if not ln or ln.startswith("#") or "\t" not in ln:
                continue
            ja, en = ln.split("\t", 1)
            tr[ja] = en.strip()
    want = set(ids)
    rows, missing = {}, []
    with open(manifest, encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            if r["id"] in want:
                if r["ja"] not in tr:
                    missing.append(r["ja"])
                    continue
                r["en"] = tr[r["ja"]]
                rows[r["id"]] = r
    with open(out, "w", encoding="utf-8") as f:
        for i in ids:
            if i in rows:
                f.write(json.dumps(rows[i], ensure_ascii=False) + "\n")
    print(f"{len(rows)} of {len(ids)} SFX written to {out}")
    if missing:
        print("no translation for:", sorted(set(missing)))
    not_found = want - set(rows) - set()
    if len(rows) + len(missing) < len(ids):
        print("ids not in manifest:", sorted(want - set(rows))[:10])


if __name__ == "__main__":
    main(*sys.argv[1:5])
