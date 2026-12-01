#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Offline evaluation for the ASL letter classifier.

Scores one or more .tflite files on the SAME stratified held-out split and
reports per-letter precision, recall and F1, plus macro and weighted averages
and the confusion list. Writes a markdown report you can paste into the
portfolio docs.

Why a held-out split and not the whole CSV: the models were trained on 75% of
keypoint.csv with random_state=42. Scoring on all 1,919 rows mixes training
samples back in and flatters every model. The default below reproduces that
exact split, so the 480 rows used here are rows no model ever trained on.

Why precision AND recall, not just accuracy: they point at opposite ends of the
same mistake. Low recall on R means R was rarely produced at all. Low precision
on U means other letters were being answered as U. R recall 0.25 together with
U precision 0.35 is one fact seen from both sides: R was being called U.

Run from the hand-recognition-mediapipe folder:

    python evaluate_model.py
    python evaluate_model.py --models model/keypoint_classifier/keypoint_classifier.tflite
    python evaluate_model.py --out report.md
    python evaluate_model.py --all-rows          # also score every row, as a sanity check

Needs scikit-learn. TensorFlow is used if present, otherwise ai-edge-litert.
"""
import argparse
import csv
import os
import sys
from collections import Counter
from datetime import datetime

import numpy as np

MODEL_DIR = "model/keypoint_classifier"
DATA_CSV = f"{MODEL_DIR}/keypoint.csv"
LABEL_CSV = f"{MODEL_DIR}/keypoint_classifier_label.csv"

DEFAULT_MODELS = [
    f"{MODEL_DIR}/keypoint_classifier.tflite",
    f"{MODEL_DIR}/keypoint_classifier_PRE_RERUN.tflite",
    f"{MODEL_DIR}/keypoint_classifier_BACKUP_dec2025.tflite",
]


def get_interpreter_class():
    """TensorFlow if installed, otherwise the standalone LiteRT runtime."""
    try:
        import tensorflow as tf
        return tf.lite.Interpreter
    except ImportError:
        pass
    try:
        from ai_edge_litert.interpreter import Interpreter
        return Interpreter
    except ImportError:
        sys.exit("need either tensorflow or ai-edge-litert installed "
                 "(pip install ai-edge-litert)")


def load_data():
    if not os.path.exists(DATA_CSV):
        sys.exit(f"missing {DATA_CSV} (run this from the hand-recognition-mediapipe folder)")
    X = np.loadtxt(DATA_CSV, delimiter=",", dtype="float32", usecols=list(range(1, 43)))
    y = np.loadtxt(DATA_CSV, delimiter=",", dtype="int32", usecols=(0))
    with open(LABEL_CSV, encoding="utf-8-sig") as f:
        labels = [row[0] for row in csv.reader(f) if row]
    return X, y, labels


def predict(Interp, path, Xs):
    it = Interp(model_path=path)
    it.allocate_tensors()
    i = it.get_input_details()[0]["index"]
    o = it.get_output_details()[0]["index"]
    out = np.empty(len(Xs), dtype="int32")
    for n, row in enumerate(Xs):
        it.set_tensor(i, np.array([row], dtype=np.float32))
        it.invoke()
        out[n] = int(np.argmax(np.squeeze(it.get_tensor(o))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None,
                    help="tflite files to score (default: current, PRE_RERUN, BACKUP)")
    ap.add_argument("--train-size", type=float, default=0.75,
                    help="must match the notebook (default 0.75)")
    ap.add_argument("--seed", type=int, default=42,
                    help="must match the notebook's random_state (default 42)")
    ap.add_argument("--all-rows", action="store_true",
                    help="also score all rows, including the ones trained on")
    ap.add_argument("--out", default="letter_classifier_evaluation.md",
                    help="markdown report path, or 'none' to skip")
    args = ap.parse_args()

    from sklearn.model_selection import train_test_split
    from sklearn.metrics import precision_recall_fscore_support

    Interp = get_interpreter_class()
    X, y, L = load_data()

    models = args.models or [m for m in DEFAULT_MODELS if os.path.exists(m)]
    missing = [m for m in models if not os.path.exists(m)]
    if missing:
        sys.exit("not found: " + ", ".join(missing))
    if not models:
        sys.exit("no models to score")

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, train_size=args.train_size, random_state=args.seed, stratify=y)
    classes = sorted(set(yte))
    names = [L[c] for c in classes]

    print(f"{len(y)} rows, {len(set(y))} classes")
    print(f"held-out {len(yte)} rows (trained on {len(ytr)}), "
          f"train_size={args.train_size}, seed={args.seed}\n")

    results = {}
    for m in models:
        tag = os.path.basename(m)
        p = predict(Interp, m, Xte)
        pr, rc, f1, sup = precision_recall_fscore_support(
            yte, p, labels=classes, zero_division=0)
        mac = precision_recall_fscore_support(yte, p, average="macro", zero_division=0)
        wgt = precision_recall_fscore_support(yte, p, average="weighted", zero_division=0)
        row = {"pred": p, "acc": float((p == yte).mean()),
               "pr": pr, "rc": rc, "f1": f1, "sup": sup,
               "macro": mac[:3], "weighted": wgt[:3],
               "size": os.path.getsize(m)}
        if args.all_rows:
            row["acc_all"] = float((predict(Interp, m, X) == y).mean())
        results[tag] = row
        print(f"{tag}")
        print(f"  held-out accuracy {row['acc']:.4f}"
              + (f" | all rows {row['acc_all']:.4f}" if args.all_rows else ""))
        print(f"  macro    P {mac[0]:.4f}  R {mac[1]:.4f}  F1 {mac[2]:.4f}")
        print(f"  weighted P {wgt[0]:.4f}  R {wgt[1]:.4f}  F1 {wgt[2]:.4f}\n")

    tags = list(results)
    # Short column names: every file starts with keypoint_classifier, so strip that
    # and whatever is left is the distinguishing part.
    short = {}
    for t in tags:
        s = t.replace("keypoint_classifier", "").replace(".tflite", "").strip("_")
        short[t] = s or "current"
    print("columns: " + ",  ".join(f"{short[t]} = {t}" for t in tags) + "\n")

    for metric, key in (("precision", "pr"), ("recall", "rc")):
        print(f"{metric} per letter")
        print(f"{'ltr':<5}{'n':>4}" + "".join(f"{short[t][:12]:>14}" for t in tags))
        for k, c in enumerate(classes):
            print(f"{L[c]:<5}{results[tags[0]]['sup'][k]:>4}"
                  + "".join(f"{results[t][key][k]:>14.3f}" for t in tags))
        print()

    for t in tags:
        conf = Counter((L[a], L[b]) for a, b in zip(yte, results[t]["pred"]) if a != b)
        print(f"\nconfusions, {t} (true -> predicted):")
        if not conf:
            print("  none")
        for (a, b), n in conf.most_common():
            print(f"  {a} -> {b}: {n}")

    if args.out and args.out.lower() != "none":
        write_report(args, results, classes, L, yte)
        print(f"\nreport written to {args.out}")


def write_report(args, results, classes, L, yte):
    tags = list(results)
    w = []
    w.append("# Letter classifier evaluation\n")
    w.append(f"Generated {datetime.now():%Y-%m-%d %H:%M} by `evaluate_model.py`. "
             "Do not hand-edit; rerun the script instead.\n")
    w.append(f"Held-out split: {len(yte)} samples, train_size={args.train_size}, "
             f"random_state={args.seed}, stratified. These rows were not used for training "
             "by any model trained with the notebook's own split.\n")

    w.append("## Overall\n")
    head = "| model | bytes | accuracy | macro P | macro R | macro F1 | weighted P | weighted R | weighted F1 |"
    w.append(head)
    w.append("|---|---|---|---|---|---|---|---|---|")
    for t in tags:
        r = results[t]
        w.append(f"| `{t}` | {r['size']:,} | {r['acc']:.4f} | "
                 f"{r['macro'][0]:.3f} | {r['macro'][1]:.3f} | {r['macro'][2]:.3f} | "
                 f"{r['weighted'][0]:.3f} | {r['weighted'][1]:.3f} | {r['weighted'][2]:.3f} |")
    w.append("")

    w.append("## Per letter\n")
    w.append("Precision answers: when this label was produced, how often was it right. "
             "Recall answers: of the times this letter was signed, how often was it produced. "
             "A letter with low recall is being missed; the letter with matching low precision "
             "is where it went.\n")
    w.append("| letter | n | " + " | ".join(f"P {t}" for t in tags)
             + " | " + " | ".join(f"R {t}" for t in tags) + " |")
    w.append("|---" * (2 + 2 * len(tags)) + "|")
    for k, c in enumerate(classes):
        w.append(f"| {L[c]} | {results[tags[0]]['sup'][k]} | "
                 + " | ".join(f"{results[t]['pr'][k]:.3f}" for t in tags) + " | "
                 + " | ".join(f"{results[t]['rc'][k]:.3f}" for t in tags) + " |")
    w.append("")

    w.append("## Confusions\n")
    for t in tags:
        conf = Counter((L[a], L[b]) for a, b in zip(yte, results[t]["pred"]) if a != b)
        w.append(f"**`{t}`**\n")
        if not conf:
            w.append("No errors on the held-out split.\n")
            continue
        w.append("| true | predicted | count |")
        w.append("|---|---|---|")
        for (a, b), n in conf.most_common():
            w.append(f"| {a} | {b} | {n} |")
        w.append("")

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(w) + "\n")


if __name__ == "__main__":
    main()
