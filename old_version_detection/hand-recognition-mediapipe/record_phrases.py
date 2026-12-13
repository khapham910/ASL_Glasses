#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Phrase recorder for RQ1 (letters to sentence).

Shows one phrase at a time. Press SPACE, fingerspell the phrase, press SPACE
again. Every frame in between is saved: the time, the 21 hand points (pixel and
MediaPipe normalised x, y, z), handedness, and the letter model's prediction
with its confidence. A left hand is mirrored before the letter model, like in
app.py; the stored landmarks stay raw. Such clips have "left_hand_mirrored": true
in the header. The phrase you were asked to sign is saved with it, so
every clip carries its own answer key.

The point of recording is that the word assembly pipeline can later be
replayed on these clips as often as needed (tuning, with versus without
comparisons) without signing again.

Run from the hand-recognition-mediapipe folder:

    python record_phrases.py                    # all phrases, 2 takes each
    python record_phrases.py --takes 3          # 3 takes (normal, slow, fast)
    python record_phrases.py --camera 1

Keys:
    SPACE  start / stop recording the current phrase
    R      discard the last saved clip and record it again
    N      skip the current phrase (comes back next session)
    D      show or hide the letter and confidence overlay
    Q/ESC  quit (progress is kept, the next run continues where you stopped)

Files:
    recordings/clips/<timestamp>_<phrase>_t<take>.jsonl   one clip per file
    recordings/index.jsonl                                  kept / discarded log

Clip format (JSON lines): first line is the header (type "clip"), then one
line per frame (type "frame"), last line type "end".
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime

PHRASES_FILE = "word_assembly/phrases.txt"
REC_DIR = "recordings"
CLIP_DIR = os.path.join(REC_DIR, "clips")
INDEX_FILE = os.path.join(REC_DIR, "index.jsonl")
LABEL_CSV = "model/keypoint_classifier/keypoint_classifier_label.csv"
LETTER_MODEL = "model/keypoint_classifier/keypoint_classifier.tflite"


def model_fingerprint(path):
    """First 12 hex characters of the file's SHA-256, so a clip names the exact model used.

    The old letter model starts 0be8adb6da0e, the v2 model (default from December 13, 2026)
    starts e7bf609f0558. Returns None when the file is missing.
    """
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:12]
    except OSError:
        return None
SPEEDS = ["normal", "slow", "fast"]


# ---------- helpers without camera code (testable on their own) ----------

def load_lines(path):
    with open(path, encoding="utf-8-sig") as f:
        return [l.strip() for l in f if l.strip() and not l.lstrip().startswith("#")]


def load_index(path=INDEX_FILE):
    """Latest status per clip file: {clip_file: entry}."""
    status = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    e = json.loads(line)
                    status[e["clip"]] = e
    return status


def done_jobs(status):
    """(phrase, take) pairs that already have a kept clip."""
    return {(e["phrase"], e["take"]) for e in status.values() if e["status"] == "kept"}


def make_jobs(phrases, takes, already_done):
    jobs = [(p, t) for t in range(1, takes + 1) for p in phrases]
    return [j for j in jobs if j not in already_done]


def speed_for(take):
    return SPEEDS[(take - 1) % len(SPEEDS)]


def clip_filename(phrase, take, now=None):
    now = now or datetime.now()
    slug = re.sub(r"[^A-Z0-9]+", "-", phrase.upper()).strip("-")[:40]
    return f"{now:%Y%m%d_%H%M%S}_{slug}_t{take}.jsonl"


def append_index(entry, path=INDEX_FILE):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


class ClipWriter:
    """Writes one clip as it is recorded, so nothing is lost on a crash."""

    def __init__(self, path, header):
        self.path = path
        self.f = open(path, "w", encoding="utf-8")
        self.f.write(json.dumps({"type": "clip", **header}) + "\n")
        self.frames = 0
        self.hand_frames = 0
        self.t_last = 0.0

    def write_frame(self, frame):
        self.f.write(json.dumps({"type": "frame", **frame}) + "\n")
        self.frames += 1
        self.hand_frames += 1 if frame.get("hand") else 0
        self.t_last = frame["t"]

    def close(self):
        fps = self.frames / self.t_last if self.t_last > 0 else 0.0
        self.f.write(json.dumps({"type": "end", "frames": self.frames,
                                 "hand_frames": self.hand_frames,
                                 "duration": round(self.t_last, 3),
                                 "fps": round(fps, 1)}) + "\n")
        self.f.close()
        return self.frames, self.hand_frames, self.t_last


def hand_frame(t, lm_px, lm_norm, handed, handed_score, letter, conf):
    return {"t": round(t, 4), "hand": True,
            "lm_px": lm_px,
            "lm_norm": [[round(x, 5), round(y, 5), round(z, 5)] for x, y, z in lm_norm],
            "handedness": handed, "handedness_score": round(handed_score, 3),
            "letter": letter, "conf": round(conf, 4)}


def empty_frame(t):
    return {"t": round(t, 4), "hand": False}


# ---------- camera loop ----------

def draw_text(img, text, org, scale, colour, thick=2):
    import cv2 as cv
    cv.putText(img, text, org, cv.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv.LINE_AA)
    cv.putText(img, text, org, cv.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv.LINE_AA)


def main():
    import csv
    import cv2 as cv
    import mediapipe as mp
    # Same preprocessing as the app, so recordings match what the app sees.
    from app import calc_landmark_list, pre_process_landmark
    from model import KeyPointClassifier
    from hand_orientation import mirror_if_left

    ap = argparse.ArgumentParser()
    ap.add_argument("--takes", type=int, default=2, help="takes per phrase (1 normal, 2 slow, 3 fast)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--phrases", default=PHRASES_FILE)
    args = ap.parse_args()

    os.makedirs(CLIP_DIR, exist_ok=True)
    phrases = load_lines(args.phrases)
    with open(LABEL_CSV, encoding="utf-8-sig") as f:
        labels = [row[0] for row in csv.reader(f) if row]
    clf = KeyPointClassifier()

    status = load_index()
    jobs = make_jobs(phrases, args.takes, done_jobs(status))
    total = len(phrases) * args.takes
    if not jobs:
        print("All phrases recorded for this number of takes. Use --takes N to add more.")
        return
    print(f"{total - len(jobs)} of {total} clips already recorded, {len(jobs)} to go.")

    cap = cv.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit(f"could not open camera {args.camera}. Try --camera 1")
    cap.set(cv.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, args.height)
    # Same settings as app.py defaults.
    hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1,
                                     min_detection_confidence=0.7,
                                     min_tracking_confidence=0.5)

    i = 0
    writer = None
    t0 = 0.0
    show_debug = True
    last_saved = None  # (clip_file, job) of the last kept clip, for R
    kept_now = total - len(jobs)

    while i < len(jobs):
        phrase, take = jobs[i]
        ok, image = cap.read()
        if not ok:
            print("camera stopped")
            break
        image = cv.flip(image, 1)            # mirrored, like app.py
        debug = image.copy()
        rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = hands.process(rgb)
        now = time.monotonic()

        letter, conf = None, 0.0
        if results.multi_hand_landmarks:
            hl = results.multi_hand_landmarks[0]
            lm_px = calc_landmark_list(debug, hl)
            hd = results.multi_handedness[0].classification[0]
            # Same left hand mirror as app.py before the letter model.
            idx, conf = clf.predict(mirror_if_left(pre_process_landmark(lm_px), hd.label))
            letter = labels[idx]
            if writer:
                writer.write_frame(hand_frame(now - t0, lm_px,
                                              [(p.x, p.y, p.z) for p in hl.landmark],
                                              hd.label, hd.score, letter, conf))
            for x, y in lm_px:
                cv.circle(debug, (x, y), 3, (255, 255, 255), -1)
        elif writer:
            writer.write_frame(empty_frame(now - t0))

        # ---- overlay ----
        draw_text(debug, phrase, (10, 45), 1.2, (255, 255, 255))
        draw_text(debug, f"take {take} ({speed_for(take)})   clip {kept_now + 1}/{total}",
                  (10, 80), 0.6, (255, 255, 255), 1)
        if writer:
            draw_text(debug, f"REC {now - t0:4.1f}s", (10, 120), 0.9, (0, 0, 255))
        else:
            draw_text(debug, "SPACE to start", (10, 120), 0.9, (0, 200, 0))
        if show_debug:
            txt = f"{letter} {conf:.2f}" if letter else "no hand"
            draw_text(debug, txt, (debug.shape[1] - 200, 45), 0.9, (255, 255, 255))
        draw_text(debug, "SPACE start/stop  R redo last  N skip  D overlay  Q quit",
                  (10, debug.shape[0] - 15), 0.5, (255, 255, 255), 1)
        cv.imshow("Phrase recorder", debug)

        key = cv.waitKey(1) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            break
        if key in (ord("d"), ord("D")):
            show_debug = not show_debug
        elif key == ord(" "):
            if writer is None:
                name = clip_filename(phrase, take)
                writer = ClipWriter(os.path.join(CLIP_DIR, name), {
                    "phrase": phrase, "take": take, "speed": speed_for(take),
                    "created": datetime.now().isoformat(timespec="seconds"),
                    "camera": args.camera, "width": debug.shape[1], "height": debug.shape[0],
                    "mirrored": True, "min_detection_confidence": 0.7,
                    "min_tracking_confidence": 0.5,
                    "letter_model": LETTER_MODEL,
                    "letter_model_sha256": model_fingerprint(LETTER_MODEL),
                    "left_hand_mirrored": True,
                    "labels": labels})
                t0 = time.monotonic()
                print(f"recording: {phrase} (take {take})")
            else:
                frames, hand_frames, dur = writer.close()
                name = os.path.basename(writer.path)
                writer = None
                append_index({"clip": name, "phrase": phrase, "take": take, "status": "kept"})
                last_saved = (name, (phrase, take))
                kept_now += 1
                print(f"  saved {name}: {frames} frames, {hand_frames} with a hand, {dur:.1f}s")
                i += 1
        elif key in (ord("r"), ord("R")) and writer is None and last_saved:
            name, job = last_saved
            append_index({"clip": name, "phrase": job[0], "take": job[1], "status": "discarded"})
            print(f"  discarded {name}, record it again")
            jobs.insert(i, job)              # record that phrase next
            kept_now -= 1
            last_saved = None
        elif key in (ord("n"), ord("N")) and writer is None:
            print(f"  skipped: {phrase} (take {take})")
            i += 1

    if writer:  # quit in the middle of a clip: keep the file, mark it discarded
        writer.close()
        append_index({"clip": os.path.basename(writer.path), "phrase": jobs[i][0],
                      "take": jobs[i][1], "status": "discarded"})
    cap.release()
    cv.destroyAllWindows()
    kept = len(done_jobs(load_index()))
    print(f"\n{kept} of {total} clips recorded so far.")


if __name__ == "__main__":
    main()
