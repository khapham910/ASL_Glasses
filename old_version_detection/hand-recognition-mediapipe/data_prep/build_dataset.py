"""Merge the Kaggle landmark rows with Kha's own samples and fix a train/val/test split.

Inputs
* --kaggle  the CSV written by extract_kaggle_landmarks.py. Only rows with
            status == "found" are kept. Columns used: file, group, class_id, v0..v41
            (and letter, if present, to check it against the label file), and md5
            for the cross label check below.
* --kha     model/keypoint_classifier/keypoint.csv (no header, column 0 is the class
            id, then 42 values). Every row is its own group, named kha_row_<n> where n
            is the 0 based row number in that file.

Cross label copies (on by default, --keep-cross-label turns it off)
* A Kaggle photo whose exact bytes (md5) also sit in a different letter folder has
  two labels, and at least one of them is wrong. Every row with such an md5 is
  dropped, in all folders. The script prints how many rows this drops per letter.
  Kha still has to confirm this choice, which is why it can be switched off.

Like Kha filter (--like-kha LETTERS, default "T,N", an empty string turns it off)
* Kha found that many Kaggle photos of T and N show a different handshape from his
  own T and N. For the letters given, a Kaggle row is kept only when it looks like
  Kha's version of that letter.
* Reference set: Kha's rows in the train split only, all 24 letters. Kha's val and
  test rows are never used, so his test part stays untouched by this choice.
* A Kaggle row passes when its nearest Kha reference row (Euclidean distance on the
  42 values) has the same letter. Ties go to the reference row that comes first.
* Decided per group, so copies of one photo stay together: a group is kept only when
  more than half of its rows pass (a strict majority, so a 2 row group with 1 pass is
  dropped). All rows of a kept group are kept, all rows of a dropped group are dropped.
* Order: Kha's rows are split first, then the filter runs, then the Kaggle rows that
  are left are split. Each (source, class_id) pair is split on its own, so this order
  gives the same Kha split as before. Letters not in the list are not touched.
* The script prints, per filtered letter, the Kaggle rows before, kept, dropped and
  the keep rate.

The split
* 60% train, 30% val, 10% test, done separately for every (source, class_id) pair.
* Whole groups go to one split, so copies of one photo never sit in train and test.
* How groups are assigned, inside one (source, class_id) pair:
  1. the groups are shuffled with the seed (no sorting by size, so large groups such
     as the 10 file rotate groups land in every split in about their overall share),
  2. each group goes to the split that is furthest below its target row count.
* Rule 2 keeps every split within one group size of its target, so the 1% tolerance
  can only be missed when a pair has few rows compared to its largest group. Only
  then, and only for that pair, the assignment is redone with the larger groups
  first (the old order). The script prints how many pairs needed this.
* The result is written into the column split, so the split is fixed on disk.

Group names
* Kaggle file names such as 1.jpg repeat in every letter folder. If the same group
  name turns up under more than one class within a source, those rows are different
  photos, so the group name gets the class id as a prefix ("<class_id>:<group>").
  The summary prints how many groups this touched.

Output: data_prep/letters_merged.csv.gz with columns
source, file, group, split, class_id, v0..v41. Values are written with 9 significant
digits after a cast to float32, which keeps every float32 value exactly (the
model trains on float32).

All recordings in Kha's part come from one signer (Kha).
"""
import argparse
import gzip
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

DEFAULT_KAGGLE = os.path.join(HERE, "kaggle_landmarks.csv")
DEFAULT_KHA = os.path.join(ROOT, "model", "keypoint_classifier", "keypoint.csv")
DEFAULT_OUT = os.path.join(HERE, "letters_merged.csv.gz")
DEFAULT_LABELS = os.path.join(ROOT, "model", "keypoint_classifier", "keypoint_classifier_label.csv")

NUM_VALUES = 42
NUM_CLASSES = 24
VALUE_COLS = [f"v{i}" for i in range(NUM_VALUES)]
OUT_COLS = ["source", "file", "group", "split", "class_id"] + VALUE_COLS
SPLITS = ("train", "val", "test")
FRACTIONS = {"train": 0.6, "val": 0.3, "test": 0.1}
SIZE_WARN_BYTES = 90 * 1024 * 1024
SPLIT_TOLERANCE = 0.01
DEFAULT_LIKE_KHA = "T,N"
NN_CHUNK = 2048


class DatasetError(ValueError):
    """Raised when the input or the merged dataset breaks a rule."""


def load_labels(path):
    with open(path, encoding="utf-8-sig") as f:
        return [line.strip() for line in f if line.strip()]


def drop_cross_label(df):
    """Drop every row whose md5 also occurs under another class_id.

    Returns (kept rows, dict class_id -> rows dropped, number of such md5 values).

    Looks at all rows given (also rows without a hand), so a copy is caught even
    when only one of the two files gave landmarks.
    """
    if "md5" not in df.columns:
        raise DatasetError("the Kaggle file has no md5 column, so cross label copies cannot "
                           "be found. Run with --keep-cross-label to skip this check.")
    md5 = df["md5"].astype(str)
    has = df["md5"].notna() & (md5 != "")
    n_cls = df[has].groupby(md5[has])["class_id"].nunique()
    bad_md5 = set(n_cls[n_cls > 1].index)
    bad = has & md5.isin(bad_md5)
    per_class = df[bad].groupby("class_id").size().to_dict()
    return df[~bad].copy(), per_class, len(bad_md5)


def load_kaggle(path, labels=None, drop_cross=True):
    df = pd.read_csv(path, dtype={"file": str, "group": str, "letter": str, "status": str,
                                  "md5": str})
    missing = [c for c in ["file", "group", "class_id", "status"] + VALUE_COLS if c not in df.columns]
    if missing:
        raise DatasetError(f"{path}: missing columns {missing}")
    n_all = len(df)
    if drop_cross:
        before_found = int((df["status"] == "found").sum())
        df, per_class, n_md5 = drop_cross_label(df)
        n_found_dropped = before_found - int((df["status"] == "found").sum())
        print(f"cross label copies: {n_md5} md5 values found in more than one letter folder, "
              f"{sum(per_class.values())} rows dropped ({n_found_dropped} of them with status found)")
        for cid in sorted(per_class, key=lambda c: int(c)):
            name = labels[int(cid)] if labels is not None and 0 <= int(cid) < len(labels) else cid
            print(f"  {name}: {per_class[cid]} rows dropped")
    else:
        print("cross label copies: kept (--keep-cross-label)")
    df = df[df["status"] == "found"].copy()
    if labels is not None and "letter" in df.columns and len(df):
        ids = pd.to_numeric(df["class_id"], errors="coerce")
        named = ids.map(lambda i: labels[int(i)] if pd.notna(i) and 0 <= i < len(labels) else None)
        bad = df[named.values != df["letter"].values]
        if len(bad):
            r = bad.iloc[0]
            raise DatasetError(f"{path}: {len(bad)} rows where letter does not match the label "
                               f"file, first: letter {r['letter']!r} with class_id {r['class_id']}")
    out = pd.DataFrame({"source": "kaggle", "file": df["file"].values,
                        "group": df["group"].values, "class_id": df["class_id"].values})
    for c in VALUE_COLS:
        out[c] = df[c].values
    print(f"kaggle: {n_all} rows read, {len(out)} kept, {n_all - len(out)} dropped")
    return out


def load_kha(path):
    raw = pd.read_csv(path, header=None)
    if raw.shape[1] != NUM_VALUES + 1:
        raise DatasetError(f"{path}: expected {NUM_VALUES + 1} columns, found {raw.shape[1]}")
    names = [f"kha_row_{i}" for i in range(len(raw))]
    out = pd.DataFrame({"source": "kha", "file": names, "group": names,
                        "class_id": raw.iloc[:, 0].values})
    for i, c in enumerate(VALUE_COLS):
        out[c] = raw.iloc[:, i + 1].values
    print(f"kha: {len(out)} rows read")
    return out


def check_rows(df):
    """Class ids 0..23 only, 42 finite values per row. Fails loudly."""
    ids = pd.to_numeric(df["class_id"], errors="coerce")
    bad_id = ids.isna() | (ids != ids.round()) | (ids < 0) | (ids >= NUM_CLASSES)
    if bad_id.any():
        r = df[bad_id].iloc[0]
        raise DatasetError(f"{int(bad_id.sum())} rows with a class id outside 0..{NUM_CLASSES - 1}, "
                           f"first: {r['source']} {r['file']} class_id {r['class_id']!r}")
    vals = df[VALUE_COLS].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    bad_v = ~np.isfinite(vals).all(axis=1)
    if bad_v.any():
        r = df[bad_v].iloc[0]
        raise DatasetError(f"{int(bad_v.sum())} rows without {NUM_VALUES} finite values, "
                           f"first: {r['source']} {r['file']}")
    if df["group"].isna().any() or (df["group"].astype(str) == "").any():
        raise DatasetError("some rows have an empty group")
    df["class_id"] = ids.astype(int)
    df[VALUE_COLS] = vals


def make_groups_unique(df):
    """Prefix the class id to group names that appear under more than one class."""
    df["group"] = df["group"].astype(str)
    n_classes = df.groupby(["source", "group"])["class_id"].transform("nunique")
    shared = n_classes > 1
    n_groups = df.loc[shared, ["source", "group"]].drop_duplicates().shape[0]
    df.loc[shared, "group"] = df.loc[shared, "class_id"].astype(str) + ":" + df.loc[shared, "group"]
    return n_groups


def _greedy(order, group_sizes, total):
    target = {s: FRACTIONS[s] * total for s in SPLITS}
    count = {s: 0 for s in SPLITS}
    result = {}
    for g in order:
        s = max(SPLITS, key=lambda k: target[k] - count[k])  # ties go to the earlier split
        result[g] = s
        count[s] += group_sizes[g]
    worst = max(abs(count[s] / total - FRACTIONS[s]) for s in SPLITS) if total else 0.0
    return result, worst


def assign_groups(group_sizes, seed, return_fallback=False):
    """Assign groups to splits. group_sizes: dict group -> rows. Returns dict group -> split.

    Groups are taken in seeded random order, never sorted by size. Only when that
    misses the tolerance, the larger groups are placed first instead (and the better
    of the two results is kept). With return_fallback=True the result is
    (mapping, fallback_used). Deterministic for a given seed and the same groups.
    """
    rng = np.random.default_rng(seed)
    names = sorted(group_sizes)
    order = [names[i] for i in rng.permutation(len(names))]
    total = sum(group_sizes.values())
    result, worst = _greedy(order, group_sizes, total)
    fallback = False
    if worst > SPLIT_TOLERANCE:
        big_first = sorted(order, key=lambda g: -group_sizes[g])  # stable: ties keep the shuffle
        alt, alt_worst = _greedy(big_first, group_sizes, total)
        if alt_worst < worst:
            result, fallback = alt, True
    return (result, fallback) if return_fallback else result


def split_dataset(df, seed=42):
    """Add the column split, per (source, class_id), whole groups only."""
    df = df.copy()
    df["split"] = ""
    n_fallback = 0
    for (source, cid), part in sorted(df.groupby(["source", "class_id"]),
                                      key=lambda kv: (kv[0][0], kv[0][1])):
        sizes = part.groupby("group").size().to_dict()
        # one seed per pair, derived from the main seed, so pairs do not share a shuffle
        mapping, fb = assign_groups(sizes, seed + 1000 * int(cid) + (0 if source == "kha" else 1),
                                    return_fallback=True)
        n_fallback += int(fb)
        df.loc[part.index, "split"] = part["group"].map(mapping).values
    print(f"(source, class) pairs that needed the larger groups first fallback: {n_fallback}")
    return df


def check_split(df):
    if not df["split"].isin(SPLITS).all():
        raise DatasetError("some rows have no split")
    per_group = df.groupby(["source", "group"])["split"].nunique()
    crossing = per_group[per_group > 1]
    if len(crossing):
        raise DatasetError(f"{len(crossing)} groups appear in more than one split, "
                           f"first: {crossing.index[0]}")


def parse_letters(text, labels):
    """'T,N' -> sorted list of class ids. Empty or None -> []. Unknown letters fail."""
    if not text or not text.strip():
        return []
    if labels is None:
        raise DatasetError("--like-kha needs the label file to turn letters into class ids")
    ids = []
    for name in text.split(","):
        name = name.strip().upper()
        if not name:
            continue
        if name not in labels:
            raise DatasetError(f"--like-kha: letter {name!r} is not in the label file")
        ids.append(labels.index(name))
    return sorted(set(ids))


def nearest_labels(query, ref_values, ref_labels, chunk=NN_CHUNK):
    """For every query row, the label of its nearest reference row (Euclidean).

    Works in chunks of query rows so memory stays small. Ties go to the first
    reference row (np.argmin).
    """
    query = np.asarray(query, dtype=np.float64)
    ref = np.asarray(ref_values, dtype=np.float64)
    ref_labels = np.asarray(ref_labels)
    if len(ref) == 0:
        raise DatasetError("the like Kha filter has no Kha train rows to compare with")
    ref_sq = (ref ** 2).sum(axis=1)
    out = np.empty(len(query), dtype=ref_labels.dtype)
    for start in range(0, len(query), chunk):
        q = query[start:start + chunk]
        # squared distance = |q|^2 - 2 q.r + |r|^2; |q|^2 does not change the argmin
        d = ref_sq[None, :] - 2.0 * (q @ ref.T)
        out[start:start + chunk] = ref_labels[np.argmin(d, axis=1)]
    return out


def like_kha_filter(kaggle, kha, class_ids):
    """Keep only Kaggle groups of the given classes that look like Kha's rows.

    kaggle: Kaggle rows (no split needed). kha: Kha rows with the split column set;
    only rows with split == "train" are used as the reference. Returns (kept rows,
    list of (class_id, before, kept, dropped) per filtered class).
    """
    if not class_ids or kaggle.empty:
        return kaggle, []
    ref = kha[kha["split"] == "train"]
    target = kaggle["class_id"].isin(class_ids)
    if not target.any():
        return kaggle, [(cid, 0, 0, 0) for cid in class_ids]
    part = kaggle[target]
    near = nearest_labels(part[VALUE_COLS].to_numpy(dtype=float),
                          ref[VALUE_COLS].to_numpy(dtype=float),
                          ref["class_id"].to_numpy(dtype=int))
    passed = pd.Series(near == part["class_id"].to_numpy(dtype=int), index=part.index)
    # group decision: keep when more than half of the group's rows pass
    keys = [part["class_id"], part["group"]]
    share = passed.groupby(keys).transform("mean")
    keep_row = share > 0.5
    drop_idx = part.index[~keep_row.to_numpy()]
    kept = kaggle.drop(index=drop_idx)
    stats = []
    for cid in class_ids:
        before = int((part["class_id"] == cid).sum())
        n_drop = int((kaggle.loc[drop_idx, "class_id"] == cid).sum())
        stats.append((cid, before, before - n_drop, n_drop))
    return kept, stats


def print_like_kha(stats, labels=None):
    print("like Kha filter (reference: Kha train rows only, group kept when more than half "
          "of its rows pass):")
    for cid, before, kept, dropped in stats:
        name = labels[cid] if labels is not None and 0 <= cid < len(labels) else cid
        rate = kept / before if before else 0.0
        print(f"  {name}: kaggle rows before {before}, kept {kept}, dropped {dropped}, "
              f"keep rate {rate:.3f}")


def summary_table(df):
    lines = [f"{'source':8} {'class':>5} {'rows':>6} {'train':>6} {'val':>6} {'test':>6}"
             f" {'train%':>7} {'val%':>6} {'test%':>6}"]
    for (source, cid), part in sorted(df.groupby(["source", "class_id"])):
        n = len(part)
        c = part["split"].value_counts()
        k = [int(c.get(s, 0)) for s in SPLITS]
        lines.append(f"{source:8} {cid:>5} {n:>6} {k[0]:>6} {k[1]:>6} {k[2]:>6}"
                     f" {k[0] / n:>7.3f} {k[1] / n:>6.3f} {k[2] / n:>6.3f}")
    for source, part in sorted(df.groupby("source")):
        c = part["split"].value_counts()
        lines.append(f"{source:8} {'all':>5} {len(part):>6} "
                     + " ".join(f"{int(c.get(s, 0)):>6}" for s in SPLITS))
    return "\n".join(lines)


def write_gz(df, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    # mtime 0 keeps the .gz byte identical between runs with the same input
    with open(path, "wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz:
            out = df[OUT_COLS].copy()
            out[VALUE_COLS] = out[VALUE_COLS].astype(np.float32)
            data = out.to_csv(index=False, float_format="%.9g", lineterminator="\n")
            gz.write(data.encode("utf-8"))
    return os.path.getsize(path)


def build(kaggle_path, kha_path, out_path, seed=42, labels_path=DEFAULT_LABELS,
          drop_cross=True, like_kha=DEFAULT_LIKE_KHA):
    labels = load_labels(labels_path) if labels_path and os.path.exists(labels_path) else None
    like_ids = parse_letters(like_kha, labels)
    parts = []
    if kaggle_path:
        parts.append(load_kaggle(kaggle_path, labels, drop_cross=drop_cross))
    if kha_path:
        parts.append(load_kha(kha_path))
    if not parts:
        raise DatasetError("no input given")
    df = pd.concat(parts, ignore_index=True)
    if df.empty:
        raise DatasetError("no rows left after filtering")
    check_rows(df)
    n_shared = make_groups_unique(df)
    print(f"groups found under more than one class and prefixed with the class id: {n_shared}")
    multi = (df.groupby(["source", "group"]).size() > 1).groupby("source").sum()
    for source, n in multi.items():
        print(f"{source}: {int(n)} groups with more than one file")
    # Kha first, so his train rows exist as the reference for the like Kha filter;
    # every (source, class_id) pair is split on its own, so the order changes nothing else
    kha_df = split_dataset(df[df["source"] == "kha"], seed)
    kag_df = df[df["source"] == "kaggle"]
    if like_ids:
        if kha_df.empty:
            raise DatasetError("--like-kha needs Kha's rows; pass --like-kha '' to turn it off")
        kag_df, stats = like_kha_filter(kag_df, kha_df, like_ids)
        print_like_kha(stats, labels)
    else:
        print("like Kha filter: off")
    kag_df = split_dataset(kag_df, seed) if len(kag_df) else kag_df.assign(split="")
    df = pd.concat([kag_df, kha_df]).sort_index()
    check_split(df)
    print(summary_table(df))
    size = write_gz(df, out_path)
    print(f"wrote {out_path}: {len(df)} rows, {size / 1024 / 1024:.1f} MB")
    if size > SIZE_WARN_BYTES:
        print(f"WARNING: {out_path} is over 90 MB. GitHub refuses files over 100 MB. "
              "Stop and ask Kha before pushing it.", file=sys.stderr)
    return df, size


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kaggle", default=DEFAULT_KAGGLE)
    ap.add_argument("--kha", default=DEFAULT_KHA)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=42)
    cross = ap.add_mutually_exclusive_group()
    cross.add_argument("--drop-cross-label", dest="drop_cross", action="store_true", default=True,
                       help="drop Kaggle rows whose md5 is also in another letter folder (default)")
    cross.add_argument("--keep-cross-label", dest="drop_cross", action="store_false",
                       help="keep those rows")
    ap.add_argument("--like-kha", default=DEFAULT_LIKE_KHA, metavar="LETTERS",
                    help="comma separated letters whose Kaggle rows are kept only when the "
                         "nearest Kha train row has the same letter (default T,N; '' turns it off)")
    args = ap.parse_args(argv)
    try:
        build(args.kaggle, args.kha, args.out, args.seed, drop_cross=args.drop_cross,
              like_kha=args.like_kha)
    except DatasetError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
