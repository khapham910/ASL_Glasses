"""data_prep/extract_kaggle_landmarks.py on a tiny synthetic dataset.

No real dataset and no MediaPipe: the detector is a fake that returns scripted
landmarks. landmarks_to_vector uses app.py's own helpers, so importing it pulls in
TensorFlow and MediaPipe (slow, but no camera is opened).
"""
import csv
import os
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import pytest

from data_prep import extract_kaggle_landmarks as ek

LABELS = ek.load_labels()


# Helpers ##################################################################################

def fake_landmarks(xs, ys):
    return SimpleNamespace(landmark=[SimpleNamespace(x=x, y=y) for x, y in zip(xs, ys)])


def hand_shape(w=128, h=128):
    """21 points on whole pixel positions, so int(x * w) is exact and mirrors cleanly."""
    ks = [64, 70, 76, 80, 84, 60, 58, 57, 56, 54, 52, 51, 50, 48, 46, 45, 44, 42, 40, 39, 38]
    ls = [110, 100, 90, 80, 72, 70, 50, 40, 30, 68, 48, 36, 26, 70, 52, 42, 34, 74, 60, 54, 48]
    return [k / w for k in ks], [l / h for l in ls]


class FakeDetector:
    """detect() answers from a script: a list of results used in turn, then `default`."""

    def __init__(self, default="Right", script=None):
        self.default = default
        self.script = list(script or [])
        self.calls = []

    def detect(self, rgb):
        self.calls.append(rgb.shape)
        answer = self.script.pop(0) if self.script else self.default
        if answer is None:
            return None
        xs, ys = hand_shape()
        return fake_landmarks(xs, ys), answer, 0.97


def make_dataset(root, folders=("A", "b", "nothing"), per_folder=3):
    root.mkdir(parents=True, exist_ok=True)
    img = np.full((40, 40, 3), 128, np.uint8)
    for folder in folders:
        d = root / folder
        d.mkdir()
        for i in range(per_folder):
            img[0, 0, 0] = i  # different bytes per file, so no md5 merging by accident
            img[0, 0, 1] = ord(folder[0])
            cv.imwrite(str(d / f"{folder} ({i + 1}).jpg"), img)
        (d / ".DS_Store").write_bytes(b"\x00\x01")
        (d / "notes.txt").write_text("x")
    return root


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# Label mapping ############################################################################

def test_labels_are_24_letters_without_j_and_z():
    assert len(LABELS) == 24
    assert LABELS[0] == "A" and "J" not in LABELS and "Z" not in LABELS


def test_folders_map_by_name_ignoring_case(tmp_path):
    for name in ("a", "U", "y", "nothing", "space"):
        (tmp_path / name).mkdir()
    (tmp_path / "readme.md").write_text("x")
    mapping, skipped = ek.map_folders(str(tmp_path), LABELS)
    assert mapping == {"a": ("A", 0), "U": ("U", LABELS.index("U")),
                       "y": ("Y", LABELS.index("Y"))}
    assert sorted(skipped) == ["nothing", "space"]


def test_class_id_comes_from_name_not_folder_order(tmp_path):
    # Only K and B: sorted folder order would give B=0, K=1, but the label file says otherwise.
    for name in ("K", "B"):
        (tmp_path / name).mkdir()
    mapping, _ = ek.map_folders(str(tmp_path), LABELS)
    assert mapping["B"] == ("B", 1)
    assert mapping["K"] == ("K", 9)


def test_only_image_files_are_listed(tmp_path):
    d = tmp_path / "A"
    d.mkdir()
    for name in ("x.jpg", "y.JPEG", "z.png", ".DS_Store", "notes.txt", "._x.jpg", "w.gif"):
        (d / name).write_bytes(b"0")
    jobs = ek.list_jobs(str(tmp_path), {"A": ("A", 0)})
    assert sorted(j[0] for j in jobs) == ["A/x.jpg", "A/y.JPEG", "A/z.png"]


def test_limit_spreads_over_sorted_names():
    items = [f"f{i:02d}" for i in range(10)]
    assert ek.spread(items, 5) == ["f00", "f02", "f04", "f06", "f08"]
    assert ek.spread(items, None) == items
    assert ek.spread(items, 50) == items


# Mirroring ################################################################################

def test_mirror_x_negates_only_even_indices():
    v = [0.1 * (i % 7) - 0.3 for i in range(42)]
    m = ek.mirror_x(v)
    for i in range(42):
        assert m[i] == (-v[i] if i % 2 == 0 else v[i])


def test_left_hand_is_mirrored_and_matches_a_true_mirror_image():
    image = np.zeros((128, 128, 3), np.uint8)
    xs, ys = hand_shape()
    vec, mirrored = ek.landmarks_to_vector(image, fake_landmarks(xs, ys), "Left")
    assert mirrored is True
    # The same hand reflected in the image (x -> 1 - x) must give the same numbers.
    reflected = [1.0 - x for x in xs]
    expected, flag = ek.landmarks_to_vector(image, fake_landmarks(reflected, ys), "Right")
    assert flag is False
    assert vec == pytest.approx(expected, abs=1e-12)
    assert all(-1.0 <= v <= 1.0 for v in vec)
    assert max(abs(v) for v in vec) == pytest.approx(1.0)


def test_right_hand_is_left_alone():
    from app import calc_landmark_list, pre_process_landmark
    image = np.zeros((128, 128, 3), np.uint8)
    lm = fake_landmarks(*hand_shape())
    vec, mirrored = ek.landmarks_to_vector(image, lm, "Right")
    assert mirrored is False
    assert vec == pre_process_landmark(calc_landmark_list(image, lm))


# Group keys ###############################################################################

@pytest.mark.parametrize("name, key", [
    ("u_7_rotate_6.jpeg", "U/u_7"),
    ("u_7_rotate_10.jpeg", "U/u_7"),
    ("U_7_ROTATE_1.JPEG", "U/u_7"),
    ("u_7_flip.jpg", "U/u_7"),
    ("u_7_aug3.jpg", "U/u_7"),
    ("U (734).jpg", "U/u (734)"),
    ("U (735).jpg", "U/u (735)"),
    ("U734.jpg", "U/u734"),
    ("U0001_test.jpg", "U/u0001_test"),
    ("12.jpg", "U/12"),
])
def test_group_key_rules(name, key):
    assert ek.group_key(f"U/{name}", "U") == key


def test_rotate_copies_share_a_key_and_bracket_numbers_do_not():
    assert ek.group_key("u_1_rotate_1.jpeg", "U") == ek.group_key("u_1_rotate_9.jpeg", "U")
    assert ek.group_key("u_1_rotate_1.jpeg", "U") != ek.group_key("u_11_rotate_1.jpeg", "U")
    assert ek.group_key("U (1).jpg", "U") != ek.group_key("U (2).jpg", "U")


def test_same_bytes_in_one_letter_merge_groups_across_letters_do_not():
    rows = [
        {"name_group": "U/u553", "md5": "aaa", "letter": "U"},
        {"name_group": "U/u (1123)", "md5": "aaa", "letter": "U"},
        {"name_group": "U/u (9)", "md5": "bbb", "letter": "U"},
        {"name_group": "V/v (9)", "md5": "bbb", "letter": "V"},
        {"name_group": "U/x", "md5": "", "letter": "U"},
    ]
    cross = ek.merge_groups(rows)
    assert rows[0]["group"] == rows[1]["group"] == "U/u (1123)"
    assert rows[2]["group"] == "U/u (9)" and rows[3]["group"] == "V/v (9)"
    assert rows[4]["group"] == "U/x"
    assert cross == 1


# Whole run ################################################################################

def test_run_skips_nothing_and_non_images(tmp_path):
    ds = make_dataset(tmp_path / "ds")
    out = tmp_path / "out.csv"
    text = ek.run(str(ds), str(out), detector=FakeDetector())
    rows = read_csv(out)
    assert len(rows) == 6
    assert {r["letter"] for r in rows} == {"A", "B"}
    assert {r["class_id"] for r in rows} == {"0", "1"}
    assert not any("nothing" in r["file"] for r in rows)
    assert "Skipped folders (not a label): nothing" in text
    assert os.path.exists(str(out) + ".summary.txt")
    assert all(r["status"] == "found" and r["v41"] != "" for r in rows)


def test_left_rows_are_flagged_mirrored(tmp_path):
    ds = make_dataset(tmp_path / "ds", folders=("A",), per_folder=2)
    out = tmp_path / "out.csv"
    ek.run(str(ds), str(out), detector=FakeDetector(default="Left"))
    rows = read_csv(out)
    assert all(r["handedness"] == "Left" and r["mirrored"] == "1" for r in rows)
    assert all(r["hand_score"] == "0.9700" for r in rows)


def test_unreadable_and_no_hand_are_recorded_and_not_retried(tmp_path):
    ds = make_dataset(tmp_path / "ds", folders=("A",), per_folder=2)
    (ds / "A" / "broken.jpg").write_bytes(b"not an image")
    out = tmp_path / "out.csv"
    det = FakeDetector(default=None)
    ek.run(str(ds), str(out), detector=det)
    rows = {r["file"]: r for r in read_csv(out)}
    assert rows["A/broken.jpg"]["status"] == "unreadable"
    assert rows["A/broken.jpg"]["v0"] == ""
    no_hand = [r for r in rows.values() if r["status"] == "no_hand"]
    assert len(no_hand) == 2
    assert all(r["retried"] == "1" and r["v0"] == "" for r in no_hand)
    assert len(det.calls) == 4  # two tries per readable image, none for the broken one

    det2 = FakeDetector()
    ek.run(str(ds), str(out), detector=det2)
    assert det2.calls == []
    assert len(read_csv(out)) == 3


def test_retry_uses_a_twenty_percent_border(tmp_path):
    ds = make_dataset(tmp_path / "ds", folders=("A",), per_folder=1)
    out = tmp_path / "out.csv"
    det = FakeDetector(script=[None, "Right"])
    ek.run(str(ds), str(out), detector=det)
    assert det.calls == [(40, 40, 3), (56, 56, 3)]
    row = read_csv(out)[0]
    assert row["status"] == "found" and row["retried"] == "1"


def test_resume_skips_processed_files_and_drops_a_torn_line(tmp_path):
    ds = make_dataset(tmp_path / "ds", folders=("A", "b"), per_folder=3)
    out = tmp_path / "out.csv"
    det = FakeDetector()
    ek.run(str(ds), str(out), limit=1, detector=det)
    assert len(read_csv(out)) == 2
    assert len(det.calls) == 2

    # Simulate a crash in the middle of writing a row.
    with open(out, "a", encoding="utf-8") as f:
        f.write("A/A (3).jpg,A/a (3),A/a (3),abc,A,0,fou")

    det2 = FakeDetector()
    ek.run(str(ds), str(out), detector=det2)
    rows = read_csv(out)
    assert len(rows) == 6
    assert len({r["file"] for r in rows}) == 6
    assert len(det2.calls) == 4  # only the 4 files not done before

    det3 = FakeDetector()
    ek.run(str(ds), str(out), detector=det3)
    assert det3.calls == []
    assert len(read_csv(out)) == 6


def test_resume_refuses_a_file_with_another_header(tmp_path):
    ds = make_dataset(tmp_path / "ds", folders=("A",), per_folder=1)
    out = tmp_path / "out.csv"
    out.write_text("a,b,c\n1,2,3\n")
    with pytest.raises(SystemExit):
        ek.run(str(ds), str(out), detector=FakeDetector())


def test_exact_duplicate_files_share_a_group_after_the_run(tmp_path):
    ds = make_dataset(tmp_path / "ds", folders=("A",), per_folder=2)
    src = ds / "A" / "A (1).jpg"
    (ds / "A" / "A77.jpg").write_bytes(src.read_bytes())
    out = tmp_path / "out.csv"
    text = ek.run(str(ds), str(out), detector=FakeDetector())
    rows = {r["file"]: r for r in read_csv(out)}
    assert rows["A/A77.jpg"]["group"] == rows["A/A (1).jpg"]["group"]
    assert rows["A/A77.jpg"]["name_group"] != rows["A/A (1).jpg"]["name_group"]
    assert rows["A/A (2).jpg"]["group"] != rows["A/A (1).jpg"]["group"]
    assert "2 groups, 1 with more than one file" in text
