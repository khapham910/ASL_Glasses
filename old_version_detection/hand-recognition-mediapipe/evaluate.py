#!/usr/bin/env python
"""
Evaluate the letters to sentence pipeline on recorded clips (RQ1).

Replays every clip through the word assembly pipeline (no camera, no model
training) and scores the output against the phrase the signer was asked to
sign:

    CER   character error rate: Levenshtein distance over characters,
          spaces included, divided by the length of the target
    WER   word error rate: Levenshtein distance over words, divided by the
          number of target words

Each clip is run six times, once per ablation configuration, to show what
each part of the pipeline adds:

    full              all parts on (default Settings)
    no bounce         use_bounce=False
    no early commit   use_early_commit=False
    no merge          use_merge=False
    no correction     use_correction=False
    no bounce + no correction
                      use_bounce=False, use_correction=False (both repair
                      missed double letters, so each can hide the other)
    none              all four off

Clips with the phrase "NO SIGN" have an empty target. CER and WER are not
defined for them, so they are scored apart as false letters (letters output,
and letters per minute).

With --letter-model the letter and confidence of every hand frame are
recomputed from the stored landmarks (lm_px) with that model, instead of the
predictions the recorder stored. The letter names come from a label file
that belongs to the model (--labels, default keypoint_classifier_label.csv
next to the model file), never from the clip header, because a retrained
model may order its classes differently. This allows a before and after comparison of
a retrained model on exactly the same clips.

Run from the hand-recognition-mediapipe folder:

    python evaluate.py
    python evaluate.py --clips "recordings/clips/*.jsonl"
    python evaluate.py --letter-model model/keypoint_classifier/keypoint_classifier.tflite
    python evaluate.py --letter-model new.tflite --labels new_labels.csv
"""
import argparse
import csv
import glob
import itertools
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from hand_orientation import mirror_if_left
from word_assembly import Trie
from word_assembly.metrics import align, cer, edit_counts, wer
from word_assembly.pipeline import Pipeline, Settings, read_clip

ONE_SIGNER = "Results come from one signer (Kha) and few clips. Not general."
TUNING_NOTE = "Tuning numbers, not RQ1 results."
NO_SIGN = "NO SIGN"
LABEL_FILE = "keypoint_classifier_label.csv"

_ALL_OFF = dict(use_bounce=False, use_early_commit=False,
                use_merge=False, use_correction=False)

CONFIGS = [
    ("full", Settings()),
    ("no bounce", replace(Settings(), use_bounce=False)),
    ("no early commit", replace(Settings(), use_early_commit=False)),
    ("no merge", replace(Settings(), use_merge=False)),
    ("no correction", replace(Settings(), use_correction=False)),
    ("no bounce + no correction", replace(Settings(), use_bounce=False, use_correction=False)),
    ("none", replace(Settings(), **_ALL_OFF)),
]


def run(frames, trie, settings):
    """Same loop as replay_clip(): update per frame, flush, join the sentences."""
    pipe = Pipeline(trie, settings)
    events = []
    for fr in frames:
        events += pipe.update(fr)
    events += pipe.flush()
    return " ".join(e[1] for e in events if e[0] == "sentence")


def is_test_clip(path):
    """A test clip sits directly in recordings/clips/ (for example recordings/clips/x.jsonl)."""
    p = Path(path).resolve()
    return p.parent.name == "clips" and p.parent.parent.name == "recordings"


def set_name(paths):
    """'test' when every clip is a test clip, else 'tuning'."""
    if paths and all(is_test_clip(p) for p in paths):
        return "test"
    return "tuning"


def normalise(text):
    """Upper case, single spaces, no leading or trailing space."""
    return " ".join((text or "").split()).upper()


def reference(header):
    phrase = normalise((header or {}).get("phrase", ""))
    return "" if phrase == NO_SIGN else phrase


def default_labels_path(model_path):
    return os.path.join(os.path.dirname(model_path), LABEL_FILE)


def load_labels(labels_path):
    with open(labels_path, encoding="utf-8-sig") as f:
        return [row[0].strip() for row in csv.reader(f) if row and row[0].strip()]


class Reclassifier:
    """Recompute letter and confidence from stored landmarks with a given model.

    A frame whose stored handedness is "Left" is mirrored (x values negated
    after pre_process_landmark) before the model, exactly like app.py. Frames
    without a handedness field are treated as right hands.

    TensorFlow and app.py are imported only here, so the default run needs
    neither.
    """

    def __init__(self, model_path, labels_path=None):
        from app import pre_process_landmark
        from model.keypoint_classifier.keypoint_classifier import KeyPointClassifier
        self.pre = pre_process_landmark
        self.clf = KeyPointClassifier(model_path=model_path)
        self.labels_path = labels_path or default_labels_path(model_path)
        self.labels = load_labels(self.labels_path)
        n_out = int(self.clf.output_details[0]["shape"][-1])
        if len(self.labels) != n_out:
            raise ValueError(f"Label file {self.labels_path} has {len(self.labels)} labels, "
                             f"but the model {model_path} has {n_out} outputs.")

    def frames(self, frames):
        out = []
        for fr in frames:
            if fr.get("hand") and fr.get("lm_px"):
                # Same left hand mirror as app.py, so replay matches the live app.
                vec = mirror_if_left(self.pre(fr["lm_px"]), fr.get("handedness"))
                idx, conf = self.clf.predict(vec)
                fr = dict(fr)
                fr["letter"] = self.labels[idx]
                fr["conf"] = round(conf, 4)     # the recorder rounds the same way
            out.append(fr)
        return out


def evaluate(paths, trie, letter_model=None, configs=CONFIGS, labels=None, reclass=None):
    """Run every clip under every configuration. Returns one dict per clip.

    A file without a clip header (empty or broken) is skipped with a warning.
    """
    if reclass is None and letter_model:
        reclass = Reclassifier(letter_model, labels)
    clips = []
    for p in paths:
        try:
            header, frames = read_clip(p)
        except (ValueError, KeyError, OSError) as e:
            print(f"Warning: skipping {p}, it could not be read ({e})", file=sys.stderr)
            continue
        if header is None:
            print(f"Warning: skipping {p}, it has no clip header", file=sys.stderr)
            continue
        if reclass:
            frames = reclass.frames(frames)
        ref = reference(header)
        times = [fr["t"] for fr in frames]
        duration = (max(times) - min(times)) if times else 0.0
        results = {}
        for name, settings in configs:
            out = normalise(run(frames, trie, settings))
            results[name] = {
                "output": out,
                "cer": cer(ref, out) if ref else None,
                "wer": wer(ref, out) if ref else None,
                "counts": edit_counts(ref, out) if ref else None,
            }
        clips.append({"path": p, "name": os.path.basename(p),
                      "phrase": (header or {}).get("phrase", ""), "ref": ref,
                      "duration": duration, "results": results})
    return clips


def ablation(clips, configs=CONFIGS):
    """Per configuration: mean CER, mean WER and total edits over scored clips."""
    rows = []
    scored = [c for c in clips if c["ref"]]
    for name, _ in configs:
        rs = [c["results"][name] for c in scored]
        tot = Counter()
        for r in rs:
            tot.update({k: r["counts"].get(k, 0) for k in ("sub", "ins", "del")})
        rows.append({
            "config": name,
            "mean_cer": sum(r["cer"] for r in rs) / len(rs) if rs else None,
            "mean_wer": sum(r["wer"] for r in rs) / len(rs) if rs else None,
            "sub": tot["sub"], "ins": tot["ins"], "del": tot["del"],
        })
    base = rows[0] if rows else None
    for r in rows:
        for k in ("cer", "wer"):
            a, b = r[f"mean_{k}"], base[f"mean_{k}"]
            r[f"d_{k}"] = (a - b) if a is not None and b is not None else None
    return rows


def per_letter(clips, config="full"):
    """Character alignment of target and output, spaces removed."""
    correct, missed, extra = Counter(), Counter(), Counter()
    replaced = defaultdict(Counter)
    for c in clips:
        if not c["ref"]:
            continue
        ref = c["ref"].replace(" ", "")
        hyp = c["results"][config]["output"].replace(" ", "")
        for op, r, h in align(ref, hyp):
            if op == "ok":
                correct[r] += 1
            elif op == "sub":
                replaced[r][h] += 1
            elif op == "del":
                missed[r] += 1
            elif op == "ins":
                extra[h] += 1
    letters = sorted(set(correct) | set(replaced) | set(missed) | set(extra))
    return [{"letter": l, "correct": correct[l],
             "replaced": dict(sorted(replaced[l].items())),
             "missed": missed[l], "extra": extra[l]} for l in letters]


def false_letters(clips, configs=CONFIGS):
    """NO SIGN clips: letters output and letters per minute per configuration."""
    rows = []
    for c in clips:
        if c["ref"]:
            continue
        for name, _ in configs:
            n = len(c["results"][name]["output"].replace(" ", ""))
            minutes = c["duration"] / 60.0
            rows.append({"clip": c["name"], "config": name, "letters": n,
                         "per_minute": n / minutes if minutes > 0 else None,
                         "output": c["results"][name]["output"]})
    return rows


def _f(x, fmt="{:.3f}"):
    return "n/a" if x is None else fmt.format(x)


def _signed(x):
    return "n/a" if x is None else f"{x:+.3f}"


def _out(s):
    return s if s else "(empty)"


def report(clips, set_label, letter_source, vocab, configs=CONFIGS, label_source=None):
    names = [n for n, _ in configs]
    lines = [f"# Evaluation, {set_label} set", "",
             f"* set: {set_label}",
             f"* clips: {len(clips)}",
             f"* letter source: {letter_source}",
             f"* label source: {label_source or 'stored letters (no reclassification)'}",
             f"* vocabulary: {vocab}",
             f"* {ONE_SIGNER}"]
    if set_label == "tuning":
        lines.append(f"* {TUNING_NOTE}")
    lines += ["", "## Per clip", ""]
    for c in clips:
        lines += [f"### {c['name']}", "",
                  f"target: {c['phrase']}" + ("  (empty reference)" if not c["ref"] else ""), "",
                  "| config | output | CER | WER |", "|---|---|---|---|"]
        for n in names:
            r = c["results"][n]
            lines.append(f"| {n} | {_out(r['output'])} | {_f(r['cer'])} | {_f(r['wer'])} |")
        lines.append("")

    lines += ["## Ablation", "",
              "Means over clips with a non empty target. sub, ins and del are character level "
              "edit totals (spaces included) over the same clips.", "",
              "| config | mean CER | mean WER | sub | ins | del | CER vs full | WER vs full |",
              "|---|---|---|---|---|---|---|---|"]
    for r in ablation(clips, configs):
        lines.append(f"| {r['config']} | {_f(r['mean_cer'])} | {_f(r['mean_wer'])} | "
                     f"{r['sub']} | {r['ins']} | {r['del']} | {_signed(r['d_cer'])} | "
                     f"{_signed(r['d_wer'])} |")

    lines += ["", "## Per letter (full config)", "",
              "Character alignment of target and output with spaces removed.", "",
              "| letter | correct | replaced by | missed | extra |", "|---|---|---|---|---|"]
    for r in per_letter(clips, names[0]):
        rep = ", ".join(f"{k}:{v}" for k, v in r["replaced"].items()) or "none"
        lines.append(f"| {r['letter']} | {r['correct']} | {rep} | {r['missed']} | {r['extra']} |")

    fl = false_letters(clips, configs)
    lines += ["", "## NO SIGN clips (false letters)", ""]
    if fl:
        lines += ["| clip | config | output | letters | letters per minute |",
                  "|---|---|---|---|---|"]
        for r in fl:
            lines.append(f"| {r['clip']} | {r['config']} | {_out(r['output'])} | "
                         f"{r['letters']} | {_f(r['per_minute'], '{:.1f}')} |")
    else:
        lines.append("No NO SIGN clips in this set.")
    lines.append("")
    return "\n".join(lines)


CSV_FIELDS = ["clip", "set", "config", "target", "output", "cer", "wer", "sub", "ins", "del"]


def csv_rows(clips, set_label, configs=CONFIGS):
    rows = []
    for c in clips:
        for n, _ in configs:
            r = c["results"][n]
            counts = r["counts"] or {}
            rows.append({"clip": c["name"], "set": set_label, "config": n,
                         "target": c["phrase"], "output": r["output"],
                         "cer": "" if r["cer"] is None else f"{r['cer']:.4f}",
                         "wer": "" if r["wer"] is None else f"{r['wer']:.4f}",
                         "sub": counts.get("sub", ""), "ins": counts.get("ins", ""),
                         "del": counts.get("del", "")})
    return rows


def write_results(text, rows, out_dir, set_label, stamp=None):
    stamp = stamp or time.strftime("%Y%m%d_%H%M%S")
    os.makedirs(out_dir, exist_ok=True)
    # Never overwrite: a second run in the same second gets _2, _3, ...
    for n in itertools.count(1):
        base = os.path.join(out_dir, f"eval_{set_label}_{stamp}" + ("" if n == 1 else f"_{n}"))
        if not (os.path.exists(base + ".md") or os.path.exists(base + ".csv")):
            break
    with open(base + ".md", "w", encoding="utf-8") as f:
        f.write(text)
    with open(base + ".csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return base + ".md", base + ".csv"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="recordings_tuning/clips/*_drop.jsonl")
    ap.add_argument("--vocab", default="word_assembly/vocabulary.txt")
    ap.add_argument("--letter-model", default=None)
    ap.add_argument("--labels", default=None,
                    help="label file of --letter-model (default: " + LABEL_FILE
                         + " next to the model file)")
    ap.add_argument("--out", default="results/")
    args = ap.parse_args(argv)
    if args.labels and not args.letter_model:
        ap.error("--labels only applies together with --letter-model")

    paths = sorted(glob.glob(args.clips))
    if not paths:
        print(f"No clips found in {args.clips}")
        return None
    reclass, label_source = None, None
    if args.letter_model:
        try:
            reclass = Reclassifier(args.letter_model, args.labels)
        except (ValueError, OSError) as e:
            sys.exit(f"Error: {e}")
        label_source = reclass.labels_path
    trie = Trie.from_file(args.vocab)
    clips = evaluate(paths, trie, reclass=reclass)
    if not clips:
        print("No readable clips found.")
        return None
    label = set_name([c["path"] for c in clips])
    source = args.letter_model or "stored predictions"
    text = report(clips, label, source, args.vocab, label_source=label_source)
    print(text)
    md, cs = write_results(text, csv_rows(clips, label), args.out, label)
    print(f"Written {md} and {cs}")
    return md, cs


if __name__ == "__main__":
    main()
