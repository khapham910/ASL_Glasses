"""Turn the Kaggle ASL alphabet images into the 42 landmark numbers the letter model uses.

Hand detection only. Nothing is trained here.

For every image in the 24 letter folders of ASL_Alphabet_Dataset/ this script does what
app.py does with a camera frame:

    cv.flip(image, 1), BGR to RGB, MediaPipe Hands (static_image_mode=True, one hand,
    min_detection_confidence 0.5), then calc_landmark_list and pre_process_landmark,
    both imported from app.py, so the 42 numbers are made exactly as live.

Mirroring. If MediaPipe calls the hand "Left", every x value (even indices 0, 2, ... 40)
of the pre processed vector is negated. pre_process_landmark subtracts the wrist and
divides by the largest absolute value, so negating x afterwards is an exact mirror image
and turns a left hand into a right hand like Kha's. The values stay in [-1, 1].

Retry. An image where no hand is found is tried once more with a border of 20% of the
image width on the left and right and 20% of the height on top and bottom
(cv.copyMakeBorder with BORDER_CONSTANT, black). Tight crops make MediaPipe miss hands.
A constant border was chosen over BORDER_REPLICATE because replicating the edge pixels
smears any finger that touches the edge into long stripes. pre_process_landmark is
relative to the wrist and scaled, so the border does not shift the 42 numbers (apart
from whole pixel rounding in calc_landmark_list).

Output: one CSV row per image, also for images without a hand, so a resumed run never
retries them. Columns:

    file        letter/name, relative to the dataset folder
    group       group key used for the split (see "Groups" below)
    name_group  group key from the file name alone
    md5         md5 of the file bytes
    letter, class_id
    status      found, no_hand or unreadable
    handedness  Left or Right as MediaPipe says (empty when no hand)
    hand_score  MediaPipe handedness score
    mirrored    1 when the x values were negated
    retried     1 when the bordered second try was needed
    v0 .. v41   the 42 numbers (empty when no hand)

Groups. Evidence from the dataset as downloaded (December 12, 2026), 194,255 images,
counted per file name pattern over all 25 folders:

    "A (123).jpg"           93,312 files (numbers from 1 up to 3,516 to 4,548 per letter)
    "A123.jpg"              72,000 files (3,000 per letter, numbers 1 to 3000)
    "a_12_rotate_3.jpeg"    16,750 files (1,675 bases, each with exactly 10 copies,
                            rotate_1 to rotate_10, no unrotated original present)
    "123.jpg"                8,442 files (large photos, for example 1920x1920)
    "A0001_test.jpg"           720 files (30 per letter)
    "nothing123.jpg"         3,030 files (only in nothing, which is skipped)

Rules taken from that evidence:

    1. "<l>_<n>_rotate_<m>" becomes "<l>_<n>": the 10 rotated copies share one key.
    2. "_flip" and "_aug<n>" suffixes are removed as well. No file in this download has
       them, the rule is there in case another copy of the set does.
    3. "A (123)" is NOT treated as a copy marker. In every letter the numbers run from 1
       upwards with only 510 numbers missing over all 24 letters, so the number in
       brackets is the file's own index, not "copy n".
    4. Every other name is its own group. Key = letter + "/" + base name.

The name rules miss one real kind of copy. An md5 check of the folders A and U found
that each of the 3,000 "A123.jpg" style files is byte for byte identical to an
"A (n).jpg" file, and the numbers do not match in general (U553.jpg equals
"U (1123).jpg"; for A they happen to match). U also had 38 pairs of identical
"U (n).jpg" files. The other letters were not checked by hand. So after the run, all
files with the same md5 within one letter are merged into one group (union of the name
groups). That is what the "group" column holds. Mirrored or resized copies, and
neighbouring frames from one video, are still not detected; the summary repeats this.

Resume. On start the existing output is read, incomplete last lines from a crash are
dropped, and every file already listed (found, no_hand or unreadable) is skipped. Rows
are appended and flushed every --every images.

Usage (from hand-recognition-mediapipe):

    python data_prep/extract_kaggle_landmarks.py --limit 20 --out /tmp/trial.csv
    python data_prep/extract_kaggle_landmarks.py --workers 4
"""
import argparse
import csv
import hashlib
import os
import re
import sys
import time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

DEFAULT_DATASET = os.path.normpath(os.path.join(HERE, "..", "..", "ASL_Alphabet_Dataset"))
DEFAULT_OUT = os.path.join(HERE, "data_prep", "kaggle_landmarks.csv")
LABEL_FILE = os.path.join(HERE, "model", "keypoint_classifier", "keypoint_classifier_label.csv")
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
BORDER_FRACTION = 0.20
N_VALUES = 42

COLUMNS = (["file", "group", "name_group", "md5", "letter", "class_id", "status",
            "handedness", "hand_score", "mirrored", "retried"]
           + [f"v{i}" for i in range(N_VALUES)])

_ROTATE = re.compile(r"^(?P<base>.+?)_rotate_\d+$", re.IGNORECASE)
_FLIP = re.compile(r"^(?P<base>.+?)_flip$", re.IGNORECASE)
_AUG = re.compile(r"^(?P<base>.+?)_aug\d+$", re.IGNORECASE)


# Labels and file lists #################################################################

def load_labels(path=LABEL_FILE):
    """Label names in class order, read like the app reads them (utf-8-sig, stripped)."""
    with open(path, encoding="utf-8-sig") as f:
        return [row[0].strip() for row in csv.reader(f) if row and row[0].strip()]


def map_folders(dataset_dir, labels):
    """Return ({folder name: (letter, class_id)}, [skipped folder names]).

    Folder names are matched to label names without regard to case. Folders that are
    not a label (for example "nothing") are skipped and listed.
    """
    by_name = {name.upper(): (name, i) for i, name in enumerate(labels)}
    mapping, skipped = {}, []
    for entry in sorted(os.listdir(dataset_dir)):
        if not os.path.isdir(os.path.join(dataset_dir, entry)):
            continue
        hit = by_name.get(entry.strip().upper())
        if hit is None:
            skipped.append(entry)
        else:
            mapping[entry] = hit
    return mapping, skipped


def is_image(name):
    return (not name.startswith(".")
            and os.path.splitext(name)[1].lower() in IMAGE_EXTS)


def spread(items, n):
    """n items spread evenly over the sorted list (all of them when n is None)."""
    if n is None or n >= len(items):
        return list(items)
    if n <= 0:
        return []
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def list_jobs(dataset_dir, mapping, limit=None):
    """[(relative file, letter, class_id)] in a fixed order.

    With limit, N files per letter are taken evenly spread over the sorted names, so a
    trial run sees every file name family, not only the first one alphabetically.
    """
    jobs = []
    for folder, (letter, class_id) in sorted(mapping.items()):
        names = sorted(n for n in os.listdir(os.path.join(dataset_dir, folder)) if is_image(n))
        for name in spread(names, limit):
            jobs.append((f"{folder}/{name}", letter, class_id))
    return jobs


def group_key(filename, letter):
    """Name based group key, letter + "/" + base. See the module docstring for the rules."""
    base = os.path.splitext(os.path.basename(filename))[0].strip()
    for pattern in (_ROTATE, _FLIP, _AUG):
        m = pattern.match(base)
        if m:
            base = m.group("base")
    return f"{letter}/{base.lower()}"


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# Landmarks #############################################################################

def mirror_x(vector):
    """Negate the x values (even indices) of a pre processed 42 value vector."""
    return [-v if i % 2 == 0 else v for i, v in enumerate(vector)]


class MediaPipeDetector:
    """One MediaPipe Hands object, made once and reused for every image."""

    def __init__(self):
        import mediapipe as mp
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

    def detect(self, rgb):
        """Return (hand_landmarks, "Left" or "Right", score) or None."""
        results = self.hands.process(rgb)
        if not results.multi_hand_landmarks:
            return None
        cls = results.multi_handedness[0].classification[0]
        return results.multi_hand_landmarks[0], cls.label, float(cls.score)

    def close(self):
        self.hands.close()


def _app_helpers():
    from app import calc_landmark_list, pre_process_landmark
    return calc_landmark_list, pre_process_landmark


def landmarks_to_vector(image, hand_landmarks, handedness):
    """(42 numbers, mirrored flag), made with app.py's own helpers."""
    calc_landmark_list, pre_process_landmark = _app_helpers()
    vector = pre_process_landmark(calc_landmark_list(image, hand_landmarks))
    if handedness == "Left":
        return mirror_x(vector), True
    return vector, False


def add_border(image, fraction=BORDER_FRACTION):
    import cv2 as cv
    h, w = image.shape[:2]
    top = bottom = int(round(h * fraction))
    left = right = int(round(w * fraction))
    return cv.copyMakeBorder(image, top, bottom, left, right,
                             cv.BORDER_CONSTANT, value=(0, 0, 0))


def process_image(path, detector):
    """Result dict for one image (status, handedness, hand_score, mirrored, retried, vector)."""
    import cv2 as cv
    out = {"status": "unreadable", "handedness": "", "hand_score": "",
           "mirrored": 0, "retried": 0, "vector": None}
    image = cv.imread(path)
    if image is None:
        return out
    image = cv.flip(image, 1)
    rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
    hit = detector.detect(rgb)
    if hit is None:
        out["retried"] = 1
        image = add_border(image)
        rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        hit = detector.detect(rgb)
    if hit is None:
        out["status"] = "no_hand"
        return out
    hand_landmarks, handedness, score = hit
    vector, mirrored = landmarks_to_vector(image, hand_landmarks, handedness)
    out.update(status="found", handedness=handedness, hand_score=f"{score:.4f}",
               mirrored=int(mirrored), vector=vector)
    return out


def make_row(job, dataset_dir, detector):
    rel, letter, class_id = job
    path = os.path.join(dataset_dir, rel)
    try:
        md5 = file_md5(path)
    except OSError:
        md5 = ""
    res = process_image(path, detector)
    key = group_key(rel, letter)
    row = {"file": rel, "group": key, "name_group": key, "md5": md5,
           "letter": letter, "class_id": class_id, "status": res["status"],
           "handedness": res["handedness"], "hand_score": res["hand_score"],
           "mirrored": res["mirrored"], "retried": res["retried"]}
    vec = res["vector"]
    for i in range(N_VALUES):
        row[f"v{i}"] = "" if vec is None else repr(float(vec[i]))
    return row


# Worker pool (optional) ###################################################################

_worker_detector = None
_worker_dataset = None


def _worker_init(dataset_dir):
    global _worker_detector, _worker_dataset
    _worker_detector = MediaPipeDetector()
    _worker_dataset = dataset_dir


def _worker_run(job):
    return make_row(job, _worker_dataset, _worker_detector)


# Output file ##############################################################################

def read_existing(out_path):
    """Complete rows already in the output. A torn last line from a crash is dropped."""
    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        return []
    with open(out_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != COLUMNS:
            raise SystemExit(f"{out_path} has a different header; refusing to append to it.")
        rows, torn = [], 0
        for values in reader:
            if len(values) == len(COLUMNS) and values[COLUMNS.index("status")] in (
                    "found", "no_hand", "unreadable"):
                rows.append(dict(zip(COLUMNS, values)))
            else:
                torn += 1
    if torn:
        print(f"Dropping {torn} incomplete row(s) from {out_path}")
        write_rows(out_path, rows)
    return rows


def write_rows(out_path, rows):
    tmp = out_path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out_path)


def merge_groups(rows):
    """Set "group": name groups joined when files in one letter have the same md5.

    The final key of a merged group is the smallest name group in it, so the result does
    not depend on row order. Returns the number of md5 values shared across letters
    (exact duplicates with different labels; reported, not merged).
    """
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            lo, hi = sorted((ra, rb))
            parent[hi] = lo

    first_by_md5 = {}
    letters_by_md5 = defaultdict(set)
    for r in rows:
        find(r["name_group"])
        if not r["md5"]:
            continue
        letters_by_md5[r["md5"]].add(r["letter"])
        k = (r["letter"], r["md5"])
        if k in first_by_md5:
            union(first_by_md5[k], r["name_group"])
        else:
            first_by_md5[k] = r["name_group"]
    for r in rows:
        r["group"] = find(r["name_group"])
    return sum(1 for s in letters_by_md5.values() if len(s) > 1)


def summarise(rows, letters, skipped, cross_letter_md5, ms_per_image=None):
    lines = []
    if skipped:
        lines.append("Skipped folders (not a label): " + ", ".join(skipped))
    lines.append(f"{'letter':6} {'total':>7} {'found':>7} {'rate':>7} {'retry':>6} "
                 f"{'unread':>6} {'mirror':>7} {'Left':>7}")
    by_letter = defaultdict(list)
    for r in rows:
        by_letter[r["letter"]].append(r)
    tot = Counter()
    for letter in letters:
        rs = by_letter.get(letter, [])
        n = len(rs)
        found = [r for r in rs if r["status"] == "found"]
        f = len(found)
        retry_found = sum(1 for r in found if str(r["retried"]) == "1")
        unread = sum(1 for r in rs if r["status"] == "unreadable")
        mir = sum(1 for r in found if str(r["mirrored"]) == "1")
        left = sum(1 for r in found if r["handedness"] == "Left")
        tot.update(n=n, f=f, retry=retry_found, unread=unread, mir=mir, left=left)
        lines.append(f"{letter:6} {n:7d} {f:7d} {_pct(f, n):>7} {retry_found:6d} "
                     f"{unread:6d} {_pct(mir, f):>7} {_pct(left, f):>7}")
    lines.append(f"{'all':6} {tot['n']:7d} {tot['f']:7d} {_pct(tot['f'], tot['n']):>7} "
                 f"{tot['retry']:6d} {tot['unread']:6d} {_pct(tot['mir'], tot['f']):>7} "
                 f"{_pct(tot['left'], tot['f']):>7}")
    lines.append("rate = found / total. retry = found only on the bordered second try. "
                 "mirror and Left are shares of the found rows.")

    for label, subset in (("all rows", rows),
                          ("found rows", [r for r in rows if r["status"] == "found"])):
        sizes = Counter(r["group"] for r in subset)
        multi = sum(1 for s in sizes.values() if s > 1)
        name_sizes = Counter(r["name_group"] for r in subset)
        name_multi = sum(1 for s in name_sizes.values() if s > 1)
        lines.append(f"Groups over {label}: {len(sizes)} groups, {multi} with more than "
                     f"one file (from file names alone: {len(name_sizes)} groups, "
                     f"{name_multi} with more than one file).")
    lines.append(f"md5 values shared by files in different letter folders: {cross_letter_md5}")
    lines.append("Groups catch rotated copies and exact byte duplicates only. Mirrored or "
                 "resized copies and near identical video frames are not detected.")
    if ms_per_image is not None:
        lines.append(f"Time this run: {ms_per_image:.1f} ms per image (wall clock).")
    return "\n".join(lines)


def _pct(a, b):
    return f"{100.0 * a / b:.1f}%" if b else "n/a"


# Main #####################################################################################

def run(dataset_dir, out_path, limit=None, every=2000, workers=1, detector=None):
    """Extract, append, merge groups, write the summary. Returns the summary text.

    detector is only for tests; with None a MediaPipe detector (or a pool) is made.
    """
    labels = load_labels()
    mapping, skipped = map_folders(dataset_dir, labels)
    for name in skipped:
        print(f"Skipping folder {name!r}: not in {os.path.basename(LABEL_FILE)}")

    existing = read_existing(out_path)
    done = {r["file"] for r in existing}
    jobs = [j for j in list_jobs(dataset_dir, mapping, limit) if j[0] not in done]
    print(f"{len(done)} files already in {out_path}, {len(jobs)} to do.")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if not existing:
        write_rows(out_path, [])

    start = time.perf_counter()
    processed = 0
    if jobs:
        own_detector = None
        pool = None
        if workers > 1 and detector is None:
            import multiprocessing as mpc
            pool = mpc.get_context("spawn").Pool(
                workers, initializer=_worker_init, initargs=(dataset_dir,))
            results = pool.imap(_worker_run, jobs, chunksize=8)
        else:
            if detector is None:
                detector = own_detector = MediaPipeDetector()
            results = (make_row(j, dataset_dir, detector) for j in jobs)
        try:
            with open(out_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=COLUMNS)
                for row in results:
                    writer.writerow(row)
                    existing.append(row)
                    processed += 1
                    if processed % every == 0:
                        f.flush()
                        os.fsync(f.fileno())
                        rate = (time.perf_counter() - start) * 1000 / processed
                        print(f"  {processed}/{len(jobs)} saved, {rate:.1f} ms per image",
                              flush=True)
        finally:
            if pool is not None:
                pool.close()
                pool.join()
            if own_detector is not None:
                own_detector.close()
    elapsed = time.perf_counter() - start
    ms = elapsed * 1000 / processed if processed else None

    cross = merge_groups(existing)
    write_rows(out_path, existing)
    text = summarise(existing, labels, skipped, cross, ms)
    with open(out_path + ".summary.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    return text


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", default=DEFAULT_DATASET)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--limit", type=int, default=None,
                   help="only N images per letter (trial runs)")
    p.add_argument("--every", type=int, default=2000, help="save progress every N images")
    p.add_argument("--workers", type=int, default=1,
                   help="processes, each with its own MediaPipe Hands (default 1)")
    a = p.parse_args(argv)
    run(a.dataset, a.out, a.limit, max(1, a.every), max(1, a.workers))


if __name__ == "__main__":
    main()
