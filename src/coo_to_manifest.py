#!/usr/bin/env python
"""Export COO onomatopoeia annotations (Manga109 annotations_COO/*.xml) to the
JSON Lines manifest used by run_calligrapher_sfx.py.

Each line: {"id", "image", "polygon", "ja", "book", "page", "linked"}
  image   = "<book>/<page:03d>.jpg", relative to Manga109's images/ folder
  linked  = true if this polygon is one part of a truncated SFX joined by an
            <onomatopoeia_link*> element (its text is only a fragment)

usage: python coo_to_manifest.py <Manga109 root> <out.jsonl> [--keep-linked]
"""
import argparse
import json
import os
import xml.etree.ElementTree as ET


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="Manga109 root containing annotations_COO/ and images/")
    ap.add_argument("out")
    ap.add_argument("--keep-linked", action="store_true", help="also export parts of linked SFX")
    a = ap.parse_args()

    ann = os.path.join(a.root, "annotations_COO")
    n_total = n_linked = n_written = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for fn in sorted(os.listdir(ann)):
            if not fn.endswith(".xml"):
                continue
            book = fn[:-4]
            root = ET.parse(os.path.join(ann, fn)).getroot()
            linked = set()
            for el in root.iter():
                if el.tag.startswith("onomatopoeia_link"):
                    linked.update(v for k, v in el.attrib.items() if k.startswith("link"))
            for page in root.iter("page"):
                pidx = int(page.attrib["index"])
                for o in page.findall("onomatopoeia"):
                    pts, i = [], 0
                    while f"x{i}" in o.attrib:
                        pts.append([int(o.attrib[f"x{i}"]), int(o.attrib[f"y{i}"])])
                        i += 1
                    text = (o.text or "").strip()
                    if not text or len(pts) < 3:
                        continue
                    n_total += 1
                    is_linked = o.attrib["id"] in linked
                    n_linked += is_linked
                    if is_linked and not a.keep_linked:
                        continue
                    f.write(json.dumps({
                        "id": f"{book}_p{pidx:03d}_{o.attrib['id']}",
                        "image": f"{book}/{pidx:03d}.jpg",
                        "polygon": pts, "ja": text, "book": book,
                        "page": pidx, "linked": is_linked,
                    }, ensure_ascii=False) + "\n")
                    n_written += 1
    print(f"{n_total} SFX, {n_linked} are parts of linked SFX, {n_written} written to {a.out}")


if __name__ == "__main__":
    main()
