#!/usr/bin/env python3
"""Quantify sample-level overlap between a calibration set and an eval set.

For each benchmark, point --calib at the calibration json and --eval at the
evaluation file (json/jsonl/parquet), and give the identifier field(s) that
uniquely name a sample. Reports how many calibration samples also appear in the
evaluation set -- i.e. data leakage on the matched (diagonal) cell.

Identifier suggestions (use whichever the files actually carry):
  MathVista : --key pid
  MMBench   : --key index          (VLMEvalKit row index) OR --key question
  MMMU      : --key id             OR --key question
  OKVQA     : --key question_id    OR --key question

Falls back to a normalized (question[, image]) signature with --key auto.

Usage:
  python scripts/blip2/check_calib_eval_overlap.py \
      --calib /data/.../MathVista_calibration/mathvista_calibration_train.json \
      --eval  /data/.../MathVista_eval_testmini_mc/mathvista_multi_choice_eval.json \
      --key pid
"""

from __future__ import annotations

import argparse
import json
import os
import re


def load_rows(path):
    low = path.lower()
    if low.endswith(".parquet"):
        import pandas as pd
        return pd.read_parquet(path).to_dict("records")
    if low.endswith(".jsonl"):
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        for k in ("data", "annotations", "rows", "samples"):
            if isinstance(data.get(k), list):
                return data[k]
    return data


def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def sig(row, key):
    if key != "auto":
        if isinstance(row, dict) and key in row and str(row[key]).strip():
            return "id::" + norm(row[key])
        # fall through to auto if the chosen key is missing on this row
    # auto: normalized question (+ image basename if present)
    q = ""
    for f in ("question", "query", "text", "text_input", "caption"):
        if isinstance(row, dict) and row.get(f):
            q = norm(row[f]); break
    img = ""
    for f in ("image", "image_1", "img", "pid"):
        if isinstance(row, dict) and row.get(f):
            img = os.path.basename(norm(row[f])); break
    return "qi::" + q + "||" + img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--key", default="auto",
                    help="Identifier field (pid/index/id/question_id/question) or 'auto'.")
    ap.add_argument("--calib_max", type=int, default=None,
                    help="Only consider the first N calibration rows (match your NUM_DATA draw).")
    ap.add_argument("--dump", default=None, help="Optional: write overlapping signatures here.")
    args = ap.parse_args()

    cal = load_rows(args.calib)
    ev = load_rows(args.eval)
    if args.calib_max:
        cal = cal[: args.calib_max]

    cal_sig = [sig(r, args.key) for r in cal]
    ev_set = set(sig(r, args.key) for r in ev)

    overlap = [s for s in cal_sig if s in ev_set]
    n_cal = len(cal_sig)
    n_uniq_cal = len(set(cal_sig))
    n_ov = len(set(overlap))

    print("calib rows:            %d (unique ids: %d)" % (n_cal, n_uniq_cal))
    print("eval rows:             %d (unique ids: %d)" % (len(ev), len(ev_set)))
    print("key:                   %s" % args.key)
    print("calib∩eval (unique):   %d" % n_ov)
    print("=> %.1f%% of the calibration draw is also in the eval set" %
          (100.0 * n_ov / max(n_uniq_cal, 1)))
    if n_ov == 0:
        print("[CLEAN] no sample-level overlap detected.")
    else:
        print("[LEAK]  calibration and evaluation share samples on this benchmark.")
    if args.dump and overlap:
        with open(args.dump, "w", encoding="utf-8") as f:
            for s in sorted(set(overlap)):
                f.write(s + "\n")
        print("wrote overlapping ids ->", args.dump)


if __name__ == "__main__":
    main()
