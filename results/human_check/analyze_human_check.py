#!/usr/bin/env python
"""Validate the VLM judge against human transcriptions.

Inputs: key.csv (made with the images: item, id, target, judge_read, judge_ned, judge_jp)
        responses.csv (the Google Form's responses sheet, downloaded as CSV)

Reports, over the 50 items:
  - mean NED from the humans' readings vs from the judge's readings (with a bootstrap CI
    of the difference), their correlation, and how often judge and human read exactly
    the same letters;
  - the same between raters, if there are several;
  - agreement on "is Japanese still visible" (judge's JPDet vs the humans').

usage: python analyze_human_check.py key.csv responses.csv [summary.md]
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "calligrapher_manga"))
from judge_sfx import letters, ned  # noqa: E402


def col(row, n, kind):
    for k, v in row.items():
        if k.strip().lower() == f"t{n} {kind}".lower():
            return (v or "").strip()
    raise KeyError(f"column 'T{n} {kind}' not found")


def boot(x, f=np.mean, n=5000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    v = [f(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return float(f(x)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def main(key_path, resp_path, out=None):
    key = list(csv.DictReader(open(key_path, encoding="utf-8")))
    resp = list(csv.DictReader(open(resp_path, encoding="utf-8-sig")))
    raters = []
    for r in resp:
        name = next((v for k, v in r.items() if "name" in k.lower()), f"rater{len(raters)+1}")
        raters.append((name.strip() or f"rater{len(raters)+1}", r))
    lines = [f"Human check of the judge: {len(key)} items, {len(raters)} rater(s): "
             + ", ".join(n for n, _ in raters), ""]

    judge_ned = np.array([float(k["judge_ned"]) for k in key])
    H = np.array([[ned(col(r, int(k["item"]), "letters"), k["target"]) for k in key] for _, r in raters])
    hum_ned = H.mean(0)
    m_j, m_h = judge_ned.mean(), hum_ned.mean()
    d = boot(judge_ned - hum_ned)
    lines.append("| | mean NED (95% CI) |")
    lines.append("|---|---|")
    jm = boot(judge_ned); hm = boot(hum_ned)
    lines.append(f"| judge (GPT-4o) | {jm[0]:.3f} ({jm[1]:.3f}-{jm[2]:.3f}) |")
    lines.append(f"| humans (mean over raters) | {hm[0]:.3f} ({hm[1]:.3f}-{hm[2]:.3f}) |")
    lines.append(f"| judge - humans | {d[0]:+.3f} ({d[1]:+.3f} to {d[2]:+.3f}) |")
    lines.append("")
    r = np.corrcoef(judge_ned, hum_ned)[0, 1] if judge_ned.std() > 0 and hum_ned.std() > 0 else float("nan")
    within = np.mean(np.abs(judge_ned - hum_ned) <= 0.1)
    exact = np.mean([[letters(col(rr, int(k["item"]), "letters")) == letters(k["judge_read"]) for k in key]
                     for _, rr in raters])
    lines.append(f"- correlation of per-item NED (judge vs humans): r = {r:.2f}")
    lines.append(f"- items where judge NED is within 0.1 of the human NED: {within:.0%}")
    lines.append(f"- judge reads exactly the same letters as a human: {exact:.0%} of readings")
    if len(raters) > 1:
        pairs = []
        for a in range(len(raters)):
            for b in range(a + 1, len(raters)):
                pairs.append(np.mean([letters(col(raters[a][1], int(k["item"]), "letters")) ==
                                      letters(col(raters[b][1], int(k["item"]), "letters")) for k in key]))
        lines.append(f"- humans read exactly the same letters as each other: {np.mean(pairs):.0%} of item pairs")

    jj = np.array([k["judge_jp"] == "True" for k in key])
    hj = np.array([[col(rr, int(k["item"]), "japanese").lower().startswith("y") for k in key] for _, rr in raters])
    hmaj = hj.mean(0) >= 0.5
    lines.append("")
    lines.append(f"- Japanese visible: judge says yes on {jj.mean():.0%} of items, humans (majority) on "
                 f"{hmaj.mean():.0%}; they agree on {np.mean(jj == hmaj):.0%} of items")

    worst = np.argsort(-(np.abs(judge_ned - hum_ned)))[:8]
    lines.append("")
    lines.append("Largest judge/human disagreements:")
    lines.append("")
    lines.append("| item | target | judge read | human read(s) | judge NED | human NED |")
    lines.append("|---|---|---|---|---|---|")
    for i in worst:
        k = key[i]
        hr = " / ".join(col(rr, int(k['item']), 'letters') for _, rr in raters)
        lines.append(f"| {k['item']} | {k['target']} | {k['judge_read'].splitlines()[0] if k['judge_read'] else ''} | {hr} | "
                     f"{judge_ned[i]:.2f} | {hum_ned[i]:.2f} |")
    md = "\n".join(lines) + "\n"
    print(md)
    if out:
        open(out, "w", encoding="utf-8").write(md)


if __name__ == "__main__":
    main(*sys.argv[1:4])
