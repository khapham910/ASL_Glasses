#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Live per-letter accuracy harness for the ASL alphabet classifier.

Runs BOTH the old and the new model on the same frames, so one session gives you
a direct A/B on identical hand poses rather than two sessions you have to trust
were signed the same way.

It prompts you for one letter at a time, you hold the sign and press SPACE to
record what each model predicted at that instant. Results go to a CSV plus a
printed per-letter table you can paste into the Phase 1 documentation.

Run from the hand-recognition-mediapipe folder:

    python letter_accuracy_test.py                 # 5 reps of every letter
    python letter_accuracy_test.py --reps 10       # 10 reps each
    python letter_accuracy_test.py --letters RUVODGH   # only the tricky ones
    python letter_accuracy_test.py --camera 0      # skip the camera picker

Keys:   SPACE = record this rep     S = skip this rep     Q or ESC = quit and report
"""
import argparse
import csv
import os
import sys
from collections import defaultdict
from datetime import datetime

import cv2 as cv
import mediapipe as mp

# Reuse the app's own preprocessing so the measurement matches what the app does.
# app.py only calls main() under __main__, so importing it is safe.
from app import calc_landmark_list, pre_process_landmark, calc_bounding_rect
from model import KeyPointClassifier

MODEL_DIR = "model/keypoint_classifier"
NEW_MODEL = f"{MODEL_DIR}/keypoint_classifier.tflite"
OLD_MODEL = f"{MODEL_DIR}/keypoint_classifier_BACKUP_dec2025.tflite"
LABEL_CSV = f"{MODEL_DIR}/keypoint_classifier_label.csv"


def load_labels(path):
    with open(path, encoding="utf-8-sig") as f:
        return [row[0] for row in csv.reader(f) if row]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5, help="repetitions per letter")
    ap.add_argument("--letters", type=str, default=None,
                    help="subset of letters, e.g. RUVODGH (default: all)")
    ap.add_argument("--camera", type=int, default=None, help="camera index")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--out", type=str, default=None, help="output csv path")
    args = ap.parse_args()

    labels = load_labels(LABEL_CSV)

    if not os.path.exists(NEW_MODEL):
        sys.exit(f"missing {NEW_MODEL}")
    has_old = os.path.exists(OLD_MODEL)
    if not has_old:
        print(f"note: {OLD_MODEL} not found, running the new model only\n")

    clf_new = KeyPointClassifier(model_path=NEW_MODEL)
    clf_old = KeyPointClassifier(model_path=OLD_MODEL) if has_old else None

    targets = list(args.letters.upper()) if args.letters else list(labels)
    unknown = [t for t in targets if t not in labels]
    if unknown:
        sys.exit(f"not in the label file: {', '.join(unknown)}")

    cam = args.camera if args.camera is not None else 0
    cap = cv.VideoCapture(cam)
    if not cap.isOpened():
        sys.exit(f"could not open camera {cam}. Try --camera 1")
    cap.set(cv.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, args.height)

    hands = mp.solutions.hands.Hands(
        static_image_mode=False, max_num_hands=1,
        min_detection_confidence=0.7, min_tracking_confidence=0.5)

    plan = [(t, r + 1) for t in targets for r in range(args.reps)]
    records = []
    idx = 0

    print(f"{len(plan)} captures planned ({len(targets)} letters x {args.reps} reps)")
    print("SPACE = record   S = skip   Q/ESC = stop and report\n")

    while idx < len(plan):
        target, rep = plan[idx]
        ok, image = cap.read()
        if not ok:
            break
        image = cv.flip(image, 1)
        debug = image.copy()

        pred_new = pred_old = None
        rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = hands.process(rgb)
        rgb.flags.writeable = True

        if results.multi_hand_landmarks:
            hl = results.multi_hand_landmarks[0]
            brect = calc_bounding_rect(debug, hl)
            lm = calc_landmark_list(debug, hl)
            feat = pre_process_landmark(lm)
            pred_new = labels[clf_new(feat)]
            if clf_old:
                pred_old = labels[clf_old(feat)]
            cv.rectangle(debug, (brect[0], brect[1]), (brect[2], brect[3]), (0, 0, 0), 1)

        cv.putText(debug, f"SIGN:  {target}", (10, 40),
                   cv.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 4, cv.LINE_AA)
        cv.putText(debug, f"SIGN:  {target}", (10, 40),
                   cv.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv.LINE_AA)
        cv.putText(debug, f"rep {rep}/{args.reps}   capture {idx+1}/{len(plan)}",
                   (10, 72), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv.LINE_AA)

        def colour(p):
            if p is None:
                return (150, 150, 150)
            return (0, 200, 0) if p == target else (0, 0, 255)

        cv.putText(debug, f"new: {pred_new if pred_new else '-'}", (10, 110),
                   cv.FONT_HERSHEY_SIMPLEX, 0.8, colour(pred_new), 2, cv.LINE_AA)
        if clf_old:
            cv.putText(debug, f"old: {pred_old if pred_old else '-'}", (10, 142),
                       cv.FONT_HERSHEY_SIMPLEX, 0.8, colour(pred_old), 2, cv.LINE_AA)
        cv.putText(debug, "SPACE record   S skip   Q quit",
                   (10, debug.shape[0] - 15), cv.FONT_HERSHEY_SIMPLEX, 0.5,
                   (255, 255, 255), 1, cv.LINE_AA)

        cv.imshow("Letter accuracy test", debug)
        key = cv.waitKey(10) & 0xFF

        if key in (27, ord("q"), ord("Q")):
            break
        if key == ord(" "):
            if pred_new is None:
                print("  no hand detected, not recorded")
                continue
            records.append({"target": target, "rep": rep,
                            "pred_new": pred_new, "pred_old": pred_old or ""})
            mark_n = "hit " if pred_new == target else f"MISS->{pred_new}"
            mark_o = "" if not clf_old else ("  old hit " if pred_old == target else f"  old MISS->{pred_old}")
            print(f"  {target} rep{rep}: new {mark_n}{mark_o}")
            idx += 1
        elif key in (ord("s"), ord("S")):
            print(f"  {target} rep{rep}: skipped")
            idx += 1

    cap.release()
    cv.destroyAllWindows()

    if not records:
        print("\nnothing recorded")
        return

    out = args.out or f"letter_accuracy_{datetime.now():%Y%m%d_%H%M}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["target", "rep", "pred_new", "pred_old"])
        w.writeheader()
        w.writerows(records)

    hit_n, hit_o, tot = defaultdict(int), defaultdict(int), defaultdict(int)
    confusion = defaultdict(int)
    for r in records:
        tot[r["target"]] += 1
        if r["pred_new"] == r["target"]:
            hit_n[r["target"]] += 1
        else:
            confusion[(r["target"], r["pred_new"])] += 1
        if r["pred_old"] == r["target"]:
            hit_o[r["target"]] += 1

    print(f"\n{len(records)} captures recorded, saved to {out}\n")
    header = f"{'letter':<8}{'n':>4}{'new':>8}"
    if clf_old:
        header += f"{'old':>8}"
    print(header)
    print("-" * len(header))
    for t in [x for x in labels if tot[x]]:
        line = f"{t:<8}{tot[t]:>4}{hit_n[t]/tot[t]*100:>7.0f}%"
        if clf_old:
            line += f"{hit_o[t]/tot[t]*100:>7.0f}%"
        print(line)
    n = len(records)
    line = f"{'OVERALL':<8}{n:>4}{sum(hit_n.values())/n*100:>7.1f}%"
    if clf_old:
        line += f"{sum(hit_o.values())/n*100:>7.1f}%"
    print("-" * len(header))
    print(line)

    if confusion:
        print("\nwhat the new model said instead (true -> predicted):")
        for (a, b), c in sorted(confusion.items(), key=lambda kv: -kv[1]):
            print(f"  {a} -> {b}: {c}")


if __name__ == "__main__":
    main()
