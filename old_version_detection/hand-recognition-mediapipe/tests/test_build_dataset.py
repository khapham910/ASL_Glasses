"""data_prep/build_dataset.py: filtering, split proportions, groups, determinism, validation.

Synthetic data only. No Kaggle images and no real landmark file.
"""
import gzip
import os

import numpy as np
import pandas as pd
import pytest

from data_prep import build_dataset as bd

LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "K", "L", "M",
           "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y"]


def write_labels(tmp_path):
    p = tmp_path / "labels.csv"
    # same quirks as the real file: byte order mark, CRLF, no final newline
    p.write_bytes(("﻿" + "\r\n".join(LETTERS)).encode("utf-8"))
    return str(p)


def kaggle_frame(classes=(0, 1, 2), rows=300, seed=0, extra_status=True):
    """rows per class, groups of size 1 to 4, file names repeat across classes."""
    rng = np.random.default_rng(seed)
    recs = []
    for cid in classes:
        n, g = 0, 0
        while n < rows:
            size = min(int(rng.integers(1, 5)), rows - n)
            for k in range(size):
                recs.append({"file": f"{g}_rotate_{k}.jpg", "group": f"{g}",
                             "md5": f"md5_{cid}_{g}_{k}", "letter": LETTERS[cid],
                             "class_id": cid, "status": "found", "handedness": "Right",
                             "hand_score": 0.9, "mirrored": False, "retried": False})
                n += 1
            g += 1
        if extra_status:
            for st in ("no_hand", "unreadable"):
                recs.append({"file": f"bad_{st}.jpg", "group": f"bad_{st}",
                             "md5": f"md5_{cid}_{st}", "letter": LETTERS[cid],
                             "class_id": cid, "status": st, "handedness": "", "hand_score": np.nan,
                             "mirrored": False, "retried": True})
    df = pd.DataFrame(recs)
    vals = rng.normal(size=(len(df), 42))
    for i in range(42):
        df[f"v{i}"] = vals[:, i]
    bad = df["status"] != "found"
    df.loc[bad, [f"v{i}" for i in range(42)]] = np.nan
    return df


def kha_frame(classes=(0, 1, 2), rows=300, seed=1):
    rng = np.random.default_rng(seed)
    ids = np.repeat(np.array(classes), rows)
    return pd.DataFrame(np.column_stack([ids, rng.normal(size=(len(ids), 42))]))


def write_inputs(tmp_path, kaggle=None, kha=None):
    kaggle = kaggle_frame() if kaggle is None else kaggle
    kha = kha_frame() if kha is None else kha
    kp, hp = tmp_path / "kaggle.csv", tmp_path / "kha.csv"
    kaggle.to_csv(kp, index=False)
    kha.to_csv(hp, index=False, header=False)
    return str(kp), str(hp)


def run_build(tmp_path, seed=42, name="out.csv.gz", drop_cross=True, **inputs):
    kp, hp = write_inputs(tmp_path, **inputs)
    out = str(tmp_path / name)
    df, size = bd.build(kp, hp, out, seed=seed, labels_path=write_labels(tmp_path),
                        drop_cross=drop_cross)
    return out, df


def read_out(path):
    return pd.read_csv(path, dtype={"group": str, "file": str})


def test_output_columns_and_sources(tmp_path):
    out, _ = run_build(tmp_path)
    df = read_out(out)
    assert list(df.columns) == bd.OUT_COLS
    assert set(df["source"]) == {"kaggle", "kha"}
    assert (df["source"] == "kha").sum() == 900
    kha = df[df["source"] == "kha"]
    assert (kha["file"] == kha["group"]).all()
    assert kha["file"].iloc[0] == "kha_row_0"


def test_non_found_rows_are_dropped(tmp_path):
    out, _ = run_build(tmp_path)
    df = read_out(out)
    k = df[df["source"] == "kaggle"]
    assert len(k) == 900
    assert not k["file"].str.startswith("bad_").any()


@pytest.mark.parametrize("seed", [42, 7])
def test_split_proportions_per_source_and_class(tmp_path, seed):
    out, _ = run_build(tmp_path, seed=seed)
    df = read_out(out)
    for (source, cid), part in df.groupby(["source", "class_id"]):
        frac = part["split"].value_counts(normalize=True)
        for s, target in bd.FRACTIONS.items():
            assert abs(frac.get(s, 0) - target) <= 0.01, (source, cid, s, frac.get(s, 0))


def test_no_group_in_two_splits(tmp_path):
    out, _ = run_build(tmp_path)
    df = read_out(out)
    assert (df.groupby(["source", "group"])["split"].nunique() == 1).all()
    # copies of one photo (same original group) stay together
    k = df[df["source"] == "kaggle"]
    assert (k.groupby(["class_id", "group"])["split"].nunique() == 1).all()


def test_group_names_shared_across_classes_are_made_unique(tmp_path):
    out, _ = run_build(tmp_path)
    df = read_out(out)
    k = df[df["source"] == "kaggle"]
    assert (k.groupby("group")["class_id"].nunique() == 1).all()
    # a name such as "5" that occurs in several classes gets the class id prefix,
    # a name that occurs in one class only keeps its name
    src = kaggle_frame()
    src = src[src["status"] == "found"]
    shared = set(src.groupby("group")["class_id"].nunique().loc[lambda s: s > 1].index)
    assert shared
    for _, r in k.iterrows():
        orig = r["group"].split(":", 1)[-1]
        assert (":" in r["group"]) == (orig in shared)
        if ":" in r["group"]:
            assert r["group"] == f"{r['class_id']}:{orig}"


def test_deterministic_with_seed(tmp_path):
    a, _ = run_build(tmp_path, seed=42, name="a.csv.gz")
    b, _ = run_build(tmp_path, seed=42, name="b.csv.gz")
    c, _ = run_build(tmp_path, seed=43, name="c.csv.gz")
    with open(a, "rb") as fa, open(b, "rb") as fb:
        assert fa.read() == fb.read()
    assert not read_out(a)["split"].equals(read_out(c)["split"])


def test_assign_groups_keeps_whole_groups_and_targets():
    sizes = {f"g{i}": (i % 4) + 1 for i in range(400)}
    m = bd.assign_groups(sizes, 42)
    assert set(m) == set(sizes)
    total = sum(sizes.values())
    for s, f in bd.FRACTIONS.items():
        got = sum(v for g, v in sizes.items() if m[g] == s)
        assert abs(got / total - f) <= 0.01
    assert m == bd.assign_groups(sizes, 42)


def test_values_roundtrip_float32(tmp_path):
    kaggle = kaggle_frame()
    out, _ = run_build(tmp_path, kaggle=kaggle)
    df = read_out(out)
    k = df[df["source"] == "kaggle"].sort_values(["class_id", "file"])
    src = kaggle[kaggle["status"] == "found"].sort_values(["class_id", "file"])
    a = k[bd.VALUE_COLS].to_numpy(dtype=np.float32)
    b = src[bd.VALUE_COLS].to_numpy(dtype=np.float32)
    assert np.array_equal(a, b)


def test_output_is_gzip(tmp_path):
    out, _ = run_build(tmp_path)
    with gzip.open(out, "rt") as f:
        assert f.readline().startswith("source,file,group,split,class_id,v0")


def test_rejects_class_id_out_of_range(tmp_path):
    kha = kha_frame()
    kha.iloc[5, 0] = 24
    with pytest.raises(bd.DatasetError, match="class id"):
        run_build(tmp_path, kha=kha)


def test_rejects_non_finite_values(tmp_path):
    kha = kha_frame()
    kha.iloc[3, 7] = np.inf
    with pytest.raises(bd.DatasetError, match="finite"):
        run_build(tmp_path, kha=kha)


def test_rejects_missing_values_in_found_rows(tmp_path):
    kaggle = kaggle_frame()
    kaggle.loc[0, "v10"] = np.nan
    with pytest.raises(bd.DatasetError, match="finite"):
        run_build(tmp_path, kaggle=kaggle)


def test_rejects_kha_file_with_wrong_column_count(tmp_path):
    kha = kha_frame().iloc[:, :40]
    with pytest.raises(bd.DatasetError, match="columns"):
        run_build(tmp_path, kha=kha)


def test_rejects_letter_that_does_not_match_class_id(tmp_path):
    kaggle = kaggle_frame()
    kaggle.loc[0, "letter"] = "Z"
    with pytest.raises(bd.DatasetError, match="letter"):
        run_build(tmp_path, kaggle=kaggle)


def test_check_split_rejects_group_in_two_splits():
    df = pd.DataFrame({"source": ["kha", "kha"], "group": ["g", "g"], "split": ["train", "test"]})
    with pytest.raises(bd.DatasetError, match="more than one split"):
        bd.check_split(df)


def test_main_returns_error_code_on_bad_data(tmp_path, capsys):
    kha = kha_frame()
    kha.iloc[0, 0] = -1
    kp, hp = write_inputs(tmp_path, kha=kha)
    assert bd.main(["--kaggle", kp, "--kha", hp, "--out", str(tmp_path / "x.csv.gz")]) == 1
    assert "ERROR" in capsys.readouterr().err
    assert not os.path.exists(tmp_path / "x.csv.gz")


def test_summary_table_printed(tmp_path, capsys):
    run_build(tmp_path)
    text = capsys.readouterr().out
    assert "train%" in text and "kaggle" in text and "MB" in text


# ---------------------------------------------------------------------------
# Loop 5 fix round 1: no size sort, so group sizes and file name families are
# spread over all splits; cross label md5 copies are dropped by default.
# ---------------------------------------------------------------------------

def mixed_sizes(n10=150, n2=1000, n1=2500, n_family=500):
    """About 6,000 rows like one real Kaggle class: 10 row rotate groups, 2 row md5
    pairs, singletons. The first n_family singletons carry a family marker."""
    sizes, kind = {}, {}
    for i in range(n10):
        sizes[f"rot{i}"], kind[f"rot{i}"] = 10, "rot10"
    for i in range(n2):
        sizes[f"pair{i}"], kind[f"pair{i}"] = 2, "pair2"
    for i in range(n1):
        g = f"single{i}"
        sizes[g], kind[g] = 1, ("family" if i < n_family else "single")
    return sizes, kind


def kind_share_per_split(sizes, kind, mapping):
    total = {s: sum(v for g, v in sizes.items() if mapping[g] == s) for s in bd.SPLITS}
    out = {}
    for k in set(kind.values()):
        overall = sum(v for g, v in sizes.items() if kind[g] == k) / sum(sizes.values())
        per = {s: sum(v for g, v in sizes.items() if kind[g] == k and mapping[g] == s) / total[s]
               for s in bd.SPLITS}
        out[k] = (overall, per)
    return out


@pytest.mark.parametrize("seed", [42, 7, 123])
def test_group_sizes_and_families_spread_over_all_splits(seed):
    sizes, kind = mixed_sizes()
    m = bd.assign_groups(sizes, seed)
    total = sum(sizes.values())
    for s, f in bd.FRACTIONS.items():
        got = sum(v for g, v in sizes.items() if m[g] == s)
        assert abs(got / total - f) <= 0.01, (s, got / total)
    for k, (overall, per) in kind_share_per_split(sizes, kind, m).items():
        for s, share in per.items():
            # no split gets less than half or more than one and a half times its fair share
            assert 0.5 * overall <= share <= 1.5 * overall, (k, s, share, overall)


def test_ten_row_groups_reach_test_split():
    # the old size sort put every 10 row group in train or val; now test gets its share
    sizes, kind = mixed_sizes()
    m = bd.assign_groups(sizes, 42)
    n_rot = sum(1 for g in sizes if kind[g] == "rot10")
    in_test = sum(1 for g in sizes if kind[g] == "rot10" and m[g] == "test")
    assert in_test >= 0.5 * 0.1 * n_rot


def test_assign_groups_does_not_use_fallback_on_large_classes():
    sizes, _ = mixed_sizes()
    for seed in range(10):
        _, fb = bd.assign_groups(sizes, seed, return_fallback=True)
        assert not fb


def test_fallback_only_when_needed_and_meets_tolerance():
    # 105 rows with ten 10 row groups: random order sometimes ends badly
    sizes = {**{f"big{i}": 10 for i in range(10)}, **{f"s{i}": 1 for i in range(5)}}
    total = sum(sizes.values())
    used = 0
    for seed in range(50):
        m, fb = bd.assign_groups(sizes, seed, return_fallback=True)
        used += int(fb)
        worst = max(abs(sum(v for g, v in sizes.items() if m[g] == s) / total - f)
                    for s, f in bd.FRACTIONS.items())
        # best reachable here: train 63 (60 + 3), val 31 (30 + 1), test 11 (10 + 1)
        assert worst <= 0.01, (seed, worst)
    assert 0 < used < 50


def test_mixed_groups_in_full_build(tmp_path):
    """Full build with groups of 1, 2 and 10 rows: proportions, no group in two
    splits, and 10 row groups present in every split."""
    rng = np.random.default_rng(3)
    recs = []
    for cid in (0, 1):
        sizes, kind = mixed_sizes(n10=60, n2=400, n1=1000, n_family=200)
        for g, n in sizes.items():
            for k in range(n):
                fam = "#" if kind[g] == "family" else kind[g]
                recs.append({"file": f"{cid}_{g}_{k}_{fam}.jpg", "group": g,
                             "md5": f"{cid}_{g}" if kind[g] == "pair2" else f"{cid}_{g}_{k}",
                             "letter": LETTERS[cid], "class_id": cid, "status": "found"})
    kaggle = pd.DataFrame(recs)
    vals = rng.normal(size=(len(kaggle), 42))
    for i in range(42):
        kaggle[f"v{i}"] = vals[:, i]
    out, _ = run_build(tmp_path, kaggle=kaggle)
    df = read_out(out)
    assert (df.groupby(["source", "group"])["split"].nunique() == 1).all()
    for (source, cid), part in df.groupby(["source", "class_id"]):
        frac = part["split"].value_counts(normalize=True)
        for s, target in bd.FRACTIONS.items():
            assert abs(frac.get(s, 0) - target) <= 0.01, (source, cid, s)
    k = df[df["source"] == "kaggle"]
    for fam in ("rot10", "#"):
        rows = k["file"].str.endswith(f"_{fam}.jpg")
        overall = rows.mean()
        for s in bd.SPLITS:
            share = rows[k["split"] == s].mean()
            assert 0.5 * overall <= share <= 1.5 * overall, (fam, s, share, overall)


def cross_label_frame():
    kaggle = kaggle_frame()
    found = kaggle.index[kaggle["status"] == "found"]
    a = found[kaggle.loc[found, "class_id"] == 0][0]
    b = found[kaggle.loc[found, "class_id"] == 1][0]
    c = found[kaggle.loc[found, "class_id"] == 2][:2]
    kaggle.loc[b, "md5"] = kaggle.loc[a, "md5"]          # same photo under A and B
    kaggle.loc[c[1], "md5"] = kaggle.loc[c[0], "md5"]    # same photo twice under C: kept
    return kaggle, {(0, kaggle.loc[a, "file"]), (1, kaggle.loc[b, "file"])}


def test_cross_label_rows_dropped_by_default(tmp_path, capsys):
    kaggle, gone = cross_label_frame()
    out, _ = run_build(tmp_path, kaggle=kaggle)
    df = read_out(out)
    k = df[df["source"] == "kaggle"]
    assert len(k) == 898
    assert not set(zip(k["class_id"], k["file"])) & gone
    per_class = k["class_id"].value_counts().to_dict()
    assert per_class == {0: 299, 1: 299, 2: 300}
    text = capsys.readouterr().out
    assert "1 md5 values" in text and "2 rows dropped" in text
    assert "A: 1 rows dropped" in text and "B: 1 rows dropped" in text
    assert "C: " not in text


def test_cross_label_rows_kept_when_switched_off(tmp_path, capsys):
    kaggle, _ = cross_label_frame()
    out, _ = run_build(tmp_path, kaggle=kaggle, drop_cross=False)
    df = read_out(out)
    assert (df["source"] == "kaggle").sum() == 900
    assert "kept (--keep-cross-label)" in capsys.readouterr().out


def test_cross_label_flags_in_main(tmp_path):
    kaggle, _ = cross_label_frame()
    kp, hp = write_inputs(tmp_path, kaggle=kaggle)
    common = ["--kaggle", kp, "--kha", hp]
    assert bd.main(common + ["--out", str(tmp_path / "d.csv.gz")]) == 0
    assert bd.main(common + ["--drop-cross-label", "--out", str(tmp_path / "e.csv.gz")]) == 0
    assert bd.main(common + ["--keep-cross-label", "--out", str(tmp_path / "k.csv.gz")]) == 0
    n = lambda name: (read_out(str(tmp_path / name))["source"] == "kaggle").sum()
    assert n("d.csv.gz") == n("e.csv.gz") == 898
    assert n("k.csv.gz") == 900


def test_cross_label_needs_md5_column(tmp_path):
    kaggle = kaggle_frame().drop(columns=["md5"])
    with pytest.raises(bd.DatasetError, match="md5"):
        run_build(tmp_path, kaggle=kaggle)
    out, _ = run_build(tmp_path, kaggle=kaggle, drop_cross=False)
    assert (read_out(out)["source"] == "kaggle").sum() == 900


# ---------------------------------------------------------------------------
# Loop 5 fix round 2: like Kha filter. Kaggle rows of the chosen letters are kept
# only when the nearest Kha train row has the same letter, decided per group.
# ---------------------------------------------------------------------------

A, N, T = 0, 12, 18


def point(x, y=0.0):
    v = np.zeros(42)
    v[0], v[1] = x, y
    return v


def frame(source, rows):
    """rows: list of (group, class_id, vector, split or None)."""
    recs = []
    for i, (g, cid, vec, split) in enumerate(rows):
        r = {"source": source, "file": f"{source}_{i}", "group": g, "class_id": cid}
        if split is not None:
            r["split"] = split
        r.update({c: float(vec[j]) for j, c in enumerate(bd.VALUE_COLS)})
        recs.append(r)
    return pd.DataFrame(recs)


def kha_ref(extra=()):
    """Kha train rows: A around x=0, T around x=10."""
    rows = [(f"kA{i}", A, point(0.0, 0.1 * i), "train") for i in range(3)]
    rows += [(f"kT{i}", T, point(10.0, 0.1 * i), "train") for i in range(3)]
    return frame("kha", rows + list(extra))


def test_like_kha_keeps_rows_near_kha_letter_and_drops_others():
    kaggle = frame("kaggle", [
        ("t_good1", T, point(9.0), None),     # near Kha T: kept
        ("t_good2", T, point(11.0), None),
        ("t_bad1", T, point(1.0), None),      # near Kha A: dropped
        ("t_bad2", T, point(-2.0), None),
        ("a_far", A, point(10.0), None),      # A is not filtered: untouched even near T
    ])
    kept, stats = bd.like_kha_filter(kaggle, kha_ref(), [T])
    assert set(kept["group"]) == {"t_good1", "t_good2", "a_far"}
    assert stats == [(T, 4, 2, 2)]


def test_like_kha_reference_uses_kha_train_rows_only():
    kaggle = frame("kaggle", [("t_bad", T, point(1.0), None)])
    # Kha val and test T rows sit exactly on the Kaggle row; they must not save it
    extra = [("kT_test", T, point(1.0), "test"), ("kT_val", T, point(1.0), "val")]
    kept, stats = bd.like_kha_filter(kaggle, kha_ref(extra), [T])
    assert kept.empty
    assert stats == [(T, 1, 0, 1)]
    # the same row as a train row does change the result (so the test above means something)
    kept2, _ = bd.like_kha_filter(kaggle, kha_ref([("kT_tr", T, point(1.0), "train")]), [T])
    assert len(kept2) == 1


def test_like_kha_decides_per_group_by_majority():
    kaggle = frame("kaggle", [
        ("g3", T, point(9.0), None), ("g3", T, point(10.0), None), ("g3", T, point(0.0), None),
        ("g2", T, point(9.0), None), ("g2", T, point(0.0), None),
        ("g1", T, point(0.0), None), ("g1", T, point(0.0), None), ("g1", T, point(10.0), None),
    ])
    kept, stats = bd.like_kha_filter(kaggle, kha_ref(), [T])
    # 2 of 3 pass: whole group kept; 1 of 2: not a majority, whole group dropped;
    # 1 of 3: whole group dropped
    assert list(kept["group"]) == ["g3"] * 3
    assert stats == [(T, 8, 3, 5)]


def test_like_kha_letters_filtered_independently():
    kha = kha_ref([(f"kN{i}", N, point(-10.0, 0.1 * i), "train") for i in range(3)])
    kaggle = frame("kaggle", [
        ("n_ok", N, point(-9.0), None), ("n_bad", N, point(9.0), None),
        ("t_ok", T, point(9.0), None), ("t_bad", T, point(-9.0), None),
    ])
    kept, stats = bd.like_kha_filter(kaggle, kha, [N, T])
    assert set(kept["group"]) == {"n_ok", "t_ok"}
    assert stats == [(N, 2, 1, 1), (T, 2, 1, 1)]


def test_nearest_labels_chunked_matches_brute_force():
    rng = np.random.default_rng(5)
    ref = rng.normal(size=(50, 42))
    lab = rng.integers(0, 24, size=50)
    q = rng.normal(size=(37, 42))
    brute = lab[np.argmin(((q[:, None, :] - ref[None, :, :]) ** 2).sum(axis=2), axis=1)]
    assert np.array_equal(bd.nearest_labels(q, ref, lab, chunk=4), brute)
    assert np.array_equal(bd.nearest_labels(q, ref, lab), brute)


def test_parse_letters():
    assert bd.parse_letters("T,N", LETTERS) == [N, T]
    assert bd.parse_letters(" t , n ", LETTERS) == [N, T]
    assert bd.parse_letters("", LETTERS) == []
    assert bd.parse_letters(None, LETTERS) == []
    with pytest.raises(bd.DatasetError, match="not in the label file"):
        bd.parse_letters("T,Z", LETTERS)


def like_kha_inputs(rows=200, seed=11):
    """Kha: A around x=0 and T around x=10, plus B elsewhere. Kaggle: T groups half near
    Kha's T and half near Kha's A (groups of 1 to 3 rows), A and B rows untouched."""
    rng = np.random.default_rng(seed)
    centers = {A: point(0.0), 1: point(0.0, 10.0), T: point(10.0)}
    kha_ids, kha_vals = [], []
    for cid, c in centers.items():
        for _ in range(rows):
            kha_ids.append(cid)
            kha_vals.append(c + rng.normal(scale=0.3, size=42))
    kha = pd.DataFrame(np.column_stack([kha_ids, np.array(kha_vals)]))
    recs = []
    for cid in centers:
        g = 0
        n = 0
        while n < rows:
            size = int(rng.integers(1, 4))
            near = centers[A] if (cid == T and g % 2) else centers[cid]
            for k in range(size):
                vec = near + rng.normal(scale=0.3, size=42)
                r = {"file": f"{g}_{k}.jpg", "group": f"{g}", "md5": f"m{cid}_{g}_{k}",
                     "letter": LETTERS[cid], "class_id": cid, "status": "found",
                     "near": "A" if near is centers[A] and cid == T else "own"}
                r.update({f"v{i}": vec[i] for i in range(42)})
                recs.append(r)
                n += 1
            g += 1
    return pd.DataFrame(recs), kha


def test_like_kha_full_build_default(tmp_path, capsys):
    kaggle, kha = like_kha_inputs()
    out, _ = run_build(tmp_path, kaggle=kaggle, kha=kha)
    df = read_out(out)
    k = df[df["source"] == "kaggle"]
    src_t = kaggle[kaggle["class_id"] == T]
    good = src_t[src_t["near"] == "own"]
    assert len(good) < len(src_t)
    # every T row near Kha's T kept, every T row near Kha's A gone
    assert sorted(k.loc[k["class_id"] == T, "file"]) == sorted(good["file"])
    # other letters untouched
    for cid in (A, 1):
        assert (k["class_id"] == cid).sum() == (kaggle["class_id"] == cid).sum()
    assert (df["source"] == "kha").sum() == len(kha)
    # groups whole and in one split, proportions still within tolerance
    assert (df.groupby(["source", "group"])["split"].nunique() == 1).all()
    for (source, cid), part in df.groupby(["source", "class_id"]):
        frac = part["split"].value_counts(normalize=True)
        for s, target in bd.FRACTIONS.items():
            # the filtered pair is small (about 100 rows in groups of up to 3 rows)
            tol = 0.02 if (source, cid) == ("kaggle", T) else 0.01
            assert abs(frac.get(s, 0) - target) <= tol, (source, cid, s)
    text = capsys.readouterr().out
    assert (f"T: kaggle rows before {len(src_t)}, kept {len(good)}, "
            f"dropped {len(src_t) - len(good)}") in text
    assert "N: kaggle rows before 0" in text


def test_like_kha_disabled_with_empty_string(tmp_path, capsys):
    kaggle, kha = like_kha_inputs()
    kp, hp = write_inputs(tmp_path, kaggle=kaggle, kha=kha)
    out = str(tmp_path / "off.csv.gz")
    bd.build(kp, hp, out, labels_path=write_labels(tmp_path), like_kha="")
    df = read_out(out)
    assert (df["source"] == "kaggle").sum() == len(kaggle)
    assert "like Kha filter: off" in capsys.readouterr().out


def test_like_kha_does_not_change_kha_split(tmp_path):
    kaggle, kha = like_kha_inputs()
    kp, hp = write_inputs(tmp_path, kaggle=kaggle, kha=kha)
    labels = write_labels(tmp_path)
    on, off = str(tmp_path / "on.csv.gz"), str(tmp_path / "off.csv.gz")
    bd.build(kp, hp, on, labels_path=labels)
    bd.build(kp, hp, off, labels_path=labels, like_kha="")
    a, b = read_out(on), read_out(off)
    ka, kb = a[a["source"] == "kha"], b[b["source"] == "kha"]
    assert ka["split"].tolist() == kb["split"].tolist()
    # unfiltered Kaggle letters get the same split too
    for cid in (A, 1):
        sa = a[(a["source"] == "kaggle") & (a["class_id"] == cid)]
        sb = b[(b["source"] == "kaggle") & (b["class_id"] == cid)]
        assert sa["split"].tolist() == sb["split"].tolist()


def test_like_kha_flag_in_main(tmp_path):
    kaggle, kha = like_kha_inputs()
    kp, hp = write_inputs(tmp_path, kaggle=kaggle, kha=kha)
    common = ["--kaggle", kp, "--kha", hp]
    # main uses the real label file, which has the same 24 letters
    assert bd.main(common + ["--out", str(tmp_path / "d.csv.gz")]) == 0
    assert bd.main(common + ["--like-kha", "", "--out", str(tmp_path / "e.csv.gz")]) == 0
    assert bd.main(common + ["--like-kha", "Z", "--out", str(tmp_path / "z.csv.gz")]) == 1
    n = lambda name: (read_out(str(tmp_path / name))["source"] == "kaggle").sum()
    assert n("e.csv.gz") == len(kaggle)
    assert n("d.csv.gz") < len(kaggle)


def test_like_kha_default_leaves_letters_without_t_and_n_alone(tmp_path):
    # the earlier synthetic data has only A, B and C: the default filter changes nothing
    a, _ = run_build(tmp_path, name="a.csv.gz")
    kp, hp = write_inputs(tmp_path)
    b = str(tmp_path / "b.csv.gz")
    bd.build(kp, hp, b, labels_path=write_labels(tmp_path), like_kha="")
    with open(a, "rb") as fa, open(b, "rb") as fb:
        assert fa.read() == fb.read()
