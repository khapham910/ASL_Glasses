#!/usr/bin/env python
"""
Word speed test: how long does it take until a word comes out right?

Replays recorded clips through the word assembly pipeline (no camera, no
model training) and, for one target word, reports three times:

    signing time   first letter of the word committed -> last letter committed
    wait time      last letter committed -> word shown as finished and correct
    total time     first letter committed -> word finished and correct

"Finished and correct" means the word appears, after merge and correction,
in the list of finished words of the current sentence (Pipeline.display()).
So the wait time is the cost of the word break rule (early commit or pause).

It also reports compute time: how long Pipeline.update() takes per frame on
this computer, to show whether the pipeline itself adds any delay.

Run from the hand-recognition-mediapipe folder:

    python speed_test.py                          # COFFEE, all clips that contain it
    python speed_test.py --word LOVE
    python speed_test.py --clips "recordings_tuning/clips/*.jsonl"
"""
import argparse
import glob
import time

from word_assembly import Trie
from word_assembly.pipeline import Pipeline, read_clip


def measure(path, trie, word):
    header, frames = read_clip(path)
    pipe = Pipeline(trie)
    letters = []            # (time, letter) of every committed letter
    word_start = None       # time the current word's first letter was committed
    start_of_last = None
    result = None
    compute = []
    sentences = []

    for fr in frames:
        t0 = time.perf_counter()
        events = pipe.update(fr)
        compute.append(time.perf_counter() - t0)

        for e in events:
            if e[0] == "letter":
                letters.append((fr["t"], e[1]))
            elif e[0] == "retract" and letters:
                letters.pop()
            elif e[0] == "sentence":
                sentences.append(e[1])
        buffer = pipe.display()[1]
        if buffer and word_start is None:
            word_start = fr["t"]
        if not buffer and word_start is not None:
            start_of_last, word_start = word_start, None

        finished = pipe.display()[0].split()
        if result is None and word in finished and start_of_last is not None:
            in_word = [lt for lt in letters if lt[0] >= start_of_last]
            result = {"start": start_of_last,
                      "last_letter": in_word[-1][0] if in_word else start_of_last,
                      "ready": fr["t"],
                      "letters": "".join(l for _, l in in_word)}

    sentences += [e[1] for e in pipe.flush() if e[0] == "sentence"]
    output = " ".join(sentences)
    first_hand = next((fr["t"] for fr in frames if fr.get("hand")), None)
    return header, output, letters, first_hand, result, compute


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--word", default="COFFEE")
    ap.add_argument("--clips", default="recordings*/clips/*.jsonl")
    ap.add_argument("--vocabulary", default="word_assembly/vocabulary.txt")
    args = ap.parse_args()
    word = args.word.upper()

    trie = Trie.from_file(args.vocabulary)
    paths = [p for p in sorted(glob.glob(args.clips))
             if word in read_clip(p)[0]["phrase"].split()]
    if not paths:
        print(f"No clips with {word} found in {args.clips}")
        return

    all_compute = []
    for p in paths:
        header, output, letters, first_hand, r, compute = measure(p, trie, word)
        all_compute += compute
        print(f"\n{p}")
        print(f"  target  {header['phrase']}")
        print(f"  output  {output}")
        print(f"  letters " + " ".join(f"{l}@{t:.2f}" for t, l in letters))
        if first_hand is not None:
            print(f"  first hand seen at {first_hand:.2f} s")
        if r is None:
            print(f"  {word} never came out correct in this clip")
            continue
        print(f"  {word}: letters committed {r['letters']}")
        print(f"    signing time {r['last_letter'] - r['start']:5.2f} s"
              f"   (first letter {r['start']:.2f} s, last letter {r['last_letter']:.2f} s)")
        print(f"    wait time    {r['ready'] - r['last_letter']:5.2f} s"
              f"   (word shown at {r['ready']:.2f} s)")
        print(f"    total time   {r['ready'] - r['start']:5.2f} s")

    ms = sorted(c * 1000 for c in all_compute)
    print(f"\nCompute per frame over {len(ms)} frames: "
          f"mean {sum(ms) / len(ms):.3f} ms, 95th percentile {ms[int(0.95 * (len(ms) - 1))]:.3f} ms, "
          f"max {ms[-1]:.3f} ms")
    print("Results come from one signer and few clips. Not general.")


if __name__ == "__main__":
    main()
