"""Left hand mirroring before the letter model (hand_orientation.mirror_if_left)."""
import ast
import os

import evaluate
from hand_orientation import mirror_if_left

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def vector():
    # 42 distinct values: x at even indices, y at odd indices.
    return [round(0.01 * (i + 1), 2) * (1 if i % 3 else -1) for i in range(42)]


def test_left_negates_only_even_indices():
    v = vector()
    out = mirror_if_left(v, "Left")
    assert len(out) == 42
    for i in range(42):
        if i % 2 == 0:
            assert out[i] == -v[i]
        else:
            assert out[i] == v[i]


def test_right_and_missing_label_unchanged():
    v = vector()
    for label in ("Right", "", None, "left"):
        assert mirror_if_left(v, label) == v


def test_input_not_mutated_and_new_list_returned():
    v = vector()
    keep = list(v)
    for label in ("Left", "Right"):
        out = mirror_if_left(v, label)
        assert v == keep
        assert out is not v


def test_mirror_twice_gives_original():
    v = vector()
    assert mirror_if_left(mirror_if_left(v, "Left"), "Left") == v


def test_mirror_of_real_pre_processed_hand_stays_in_range():
    from app import pre_process_landmark
    lm = [[830, 407], [783, 387], [743, 338], [715, 298], [692, 262], [751, 268],
          [733, 208], [716, 227], [710, 257], [781, 260], [759, 203], [738, 237],
          [733, 269], [815, 258], [802, 206], [775, 240], [760, 272], [852, 260],
          [867, 198], [873, 157], [876, 117]]
    pre = pre_process_landmark(lm)
    out = mirror_if_left(pre, "Left")
    assert max(abs(x) for x in out) == 1.0
    assert out[0] == 0 and out[1] == 0      # wrist stays at the origin


# ---------- evaluate.Reclassifier ----------

class FakeClf:
    """Records every input and answers class 1 when the first finger x is positive."""

    def __init__(self):
        self.inputs = []

    def predict(self, vec):
        self.inputs.append(list(vec))
        return (1 if vec[2] > 0 else 0), 0.9


def fake_reclassifier():
    rc = object.__new__(evaluate.Reclassifier)
    rc.pre = lambda lm: [float(c) for p in lm for c in p]   # identity like preprocessing
    rc.clf = FakeClf()
    rc.labels = ["LEFTWARD", "RIGHTWARD"]
    return rc


def hand(handed=None, x=0.5):
    lm = [[0.0, 0.0]] + [[x, 0.1 * i] for i in range(1, 21)]
    fr = {"t": 0.0, "hand": True, "lm_px": lm, "letter": "A", "conf": 0.5}
    if handed is not None:
        fr["handedness"] = handed
    return fr


def test_reclassifier_mirrors_left_frames_only():
    rc = fake_reclassifier()
    frames = [hand("Right"), hand("Left"), hand(None), {"t": 0.1, "hand": False}]
    out = rc.frames(frames)
    assert [f.get("letter") for f in out] == ["RIGHTWARD", "LEFTWARD", "RIGHTWARD", None]
    right_in, left_in, none_in = rc.clf.inputs
    assert left_in == mirror_if_left(right_in, "Left")
    assert none_in == right_in
    # odd indices (y) untouched
    assert left_in[1::2] == right_in[1::2]


def test_reclassifier_does_not_change_stored_frames():
    rc = fake_reclassifier()
    fr = hand("Left")
    before = {k: (list(map(list, v)) if k == "lm_px" else v) for k, v in fr.items()}
    rc.frames([fr])
    assert fr == before


# ---------- app.py: mirror only the letter model input ----------

def test_app_mirrors_only_the_letter_model_input():
    src = open(os.path.join(HERE, "app.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "id", None) == "mirror_if_left"]
    assert len(calls) == 1
    # That one call is the argument of keypoint_classifier.predict.
    preds = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and n.func.attr == "predict"
             and getattr(n.func.value, "id", None) == "keypoint_classifier"]
    assert len(preds) == 1
    assert preds[0].args[0] is calls[0]
    # Logging and the general classifier still get the raw list.
    assert "logging_csv(\n                                scheduled_class_id,\n" \
           "                                scheduled_mode,\n" \
           "                                pre_processed_landmark_list," in src
    assert "general_keypoint_classifier(pre_processed_landmark_list)" in src


def test_record_phrases_marks_new_clips():
    src = open(os.path.join(HERE, "record_phrases.py"), encoding="utf-8").read()
    assert '"left_hand_mirrored": True' in src
    assert "mirror_if_left(pre_process_landmark(lm_px), hd.label)" in src


REAL_CLIP = os.path.join(HERE, "recordings_tuning", "clips", "sign_tuning_I_LOVE_COFFEE_drop.jsonl")
OLD_MODEL = os.path.join(HERE, "model", "keypoint_classifier_old", "keypoint_classifier.tflite")


def test_real_model_left_copy_of_right_hand_gives_same_letter(monkeypatch):
    import pytest
    if not (os.path.exists(REAL_CLIP) and os.path.exists(OLD_MODEL)):
        pytest.skip("tuning clip or old model not present")
    pytest.importorskip("tensorflow")
    monkeypatch.chdir(HERE)
    _, frames = evaluate.read_clip(REAL_CLIP)
    right = [f for f in frames if f.get("hand") and f.get("handedness") == "Right"][:40]
    assert right
    # Mirror each hand in pixel space around its wrist and call it Left:
    # after the mirror step the model must see exactly the original input.
    left = []
    for f in right:
        wx = f["lm_px"][0][0]
        left.append(dict(f, handedness="Left",
                         lm_px=[[2 * wx - x, y] for x, y in f["lm_px"]]))
    rc = evaluate.Reclassifier(OLD_MODEL)
    a, b = rc.frames(right), rc.frames(left)
    for fa, fb in zip(a, b):
        assert fa["letter"] == fb["letter"]
        assert abs(fa["conf"] - fb["conf"]) < 1e-3
