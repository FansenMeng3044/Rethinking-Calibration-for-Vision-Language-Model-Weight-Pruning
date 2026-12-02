#!/usr/bin/env python3
"""Write an eval json with the calibration samples removed (de-leak one cell).

Use only for the matched (diagonal) run, e.g. MathVista-as-source -> MathVista
eval: exclude the exact calibration draw so the model is never scored on samples
it was calibrated on. Other cells keep the full eval.

  python scripts/blip2/make_eval_excluding_calib.py \
      --calib mathvista_calibration_train.json --calib_max 128 \
      --eval  mathvista_multi_choice_eval.json \
      --out   mathvista_multi_choice_eval_minus_calib128.json \
      --key pid
"""
from __future__ import annotations
import argparse, json, re


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    if isinstance(d, dict):
        for k in ("data", "annotations", "rows", "samples"):
            if isinstance(d.get(k), list):
                return d[k]
    return d


def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def ident(row, key):
    if key != "auto" and isinstance(row, dict) and str(row.get(key, "")).strip():
        return "id::" + norm(row[key])
    q = next((norm(row[f]) for f in ("question", "query", "text_input", "text") if row.get(f)), "")
    return "q::" + q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--key", default="pid")
    ap.add_argument("--calib_max", type=int, default=128,
                    help="Match the pruning draw (rows[:N]).")
    args = ap.parse_args()

    cal = load(args.calib)[: args.calib_max]
    ev = load(args.eval)
    ban = {ident(r, args.key) for r in cal}
    kept = [r for r in ev if ident(r, args.key) not in ban]

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(kept, f, ensure_ascii=False, indent=2)
    print("eval rows: %d -> kept %d (removed %d calibration overlaps)"
          % (len(ev), len(kept), len(ev) - len(kept)))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
