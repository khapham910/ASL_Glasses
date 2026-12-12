"""train_letter_model.py: refusal to touch the current model, and a tiny export smoke run.

The smoke run trains a throwaway network for 3 epochs on synthetic, clearly separable
data in a temporary folder. It is not the project model and writes nothing in model/.
"""
import json
import os

import numpy as np
import pandas as pd
import pytest

import train_letter_model as tlm

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_LABELS = os.path.join(HERE, "model", "keypoint_classifier", "keypoint_classifier_label.csv")


def synthetic_data(path, n_classes=24, per_class=40, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(scale=3.0, size=(n_classes, 42))
    recs = []
    for cid in range(n_classes):
        x = centres[cid] + rng.normal(scale=0.05, size=(per_class, 42))
        for i, row in enumerate(x):
            source = "kha" if i % 2 else "kaggle"
            k = (i // 2) % 10  # both sources get every split
            split = "train" if k < 6 else ("val" if k < 9 else "test")
            recs.append({"source": source, "file": f"f{cid}_{i}", "group": f"f{cid}_{i}",
                         "split": split, "class_id": cid, **{f"v{j}": row[j] for j in range(42)}})
    pd.DataFrame(recs).to_csv(path, index=False)
    return str(path)


def test_module_has_entry_points():
    # the module must be importable without starting any training
    assert hasattr(tlm, "main") and hasattr(tlm, "run")


@pytest.mark.parametrize("sub", ["", "sub", os.path.join("..", "keypoint_classifier")])
def test_refuses_current_model_folder(sub):
    out = os.path.join(tlm.CURRENT_MODEL_DIR, sub) if sub else tlm.CURRENT_MODEL_DIR
    with pytest.raises(tlm.RefuseError):
        tlm.check_out_dir(out)


def test_main_refuses_before_reading_data(tmp_path, capsys):
    before = sorted(os.listdir(tlm.CURRENT_MODEL_DIR))
    code = tlm.main(["--data", str(tmp_path / "missing.csv"), "--out",
                     os.path.join(HERE, "model", "keypoint_classifier")])
    assert code == 2
    assert "ERROR" in capsys.readouterr().err
    assert sorted(os.listdir(tlm.CURRENT_MODEL_DIR)) == before


def test_other_folders_allowed(tmp_path):
    tlm.check_out_dir(str(tmp_path / "v2"))
    tlm.check_out_dir(os.path.join(HERE, "model", "keypoint_classifier_v2"))


def test_label_file_written_with_lf_and_final_newline(tmp_path):
    labels = tlm.load_labels(REAL_LABELS)
    assert len(labels) == 24 and labels[0] == "A" and labels[-1] == "Y"
    p = tmp_path / "l.csv"
    tlm.write_labels(labels, str(p))
    assert p.read_bytes() == ("\n".join(labels) + "\n").encode("utf-8")


@pytest.fixture(scope="module")
def smoke_run(tmp_path_factory):
    pytest.importorskip("tensorflow")
    d = tmp_path_factory.mktemp("train")
    data = synthetic_data(d / "data.csv")
    out = str(d / "v2")
    metrics = tlm.run(data, out, REAL_LABELS, epochs=3, patience=20, batch=64, seed=42, verbose=0)
    return out, metrics


def test_smoke_run_writes_tflite_and_saved_model(smoke_run):
    out, _ = smoke_run
    assert os.path.getsize(os.path.join(out, "keypoint_classifier.tflite")) > 0
    assert os.path.isfile(os.path.join(out, "keypoint_classifier_saved_model", "saved_model.pb"))


def test_smoke_run_label_file_matches_training_list(smoke_run):
    out, _ = smoke_run
    raw = open(os.path.join(out, "keypoint_classifier_label.csv"), "rb").read()
    assert raw.endswith(b"\n") and b"\r" not in raw and not raw.startswith(b"\xef\xbb\xbf")
    assert raw.decode("utf-8").splitlines() == tlm.load_labels(REAL_LABELS)


def test_smoke_run_metrics(smoke_run):
    out, metrics = smoke_run
    on_disk = json.load(open(os.path.join(out, "metrics.json")))
    assert on_disk == json.loads(json.dumps(metrics))
    for key in ("test_accuracy", "test_accuracy_keras", "test_accuracy_per_source",
                "test_accuracy_per_letter_per_source", "val_accuracy", "epochs_run",
                "rows_per_split_per_source", "tensorflow_version", "tflite_keras_agreement"):
        assert key in on_disk, key
    assert on_disk["epochs_run"] == 3
    assert set(on_disk["test_accuracy_per_source"]) == {"kaggle", "kha"}
    assert len(on_disk["test_accuracy_per_letter_per_source"]["kha"]) == 24
    assert on_disk["rows_per_split_per_source"]["train"]["kha"] == 24 * 12
    assert on_disk["tflite_keras_agreement"] >= tlm.MIN_AGREEMENT


def test_smoke_run_confusion_files(smoke_run):
    out, metrics = smoke_run
    for source in ("kaggle", "kha"):
        m = pd.read_csv(os.path.join(out, f"confusion_{source}.csv"), index_col=0)
        assert m.shape == (24, 24)
        assert list(m.columns) == tlm.load_labels(REAL_LABELS)
        assert int(m.values.sum()) == metrics["test_accuracy_per_source"][source]["rows"]


def test_smoke_run_tflite_agrees_with_saved_model(smoke_run, tmp_path):
    import tensorflow as tf
    out, _ = smoke_run
    data = synthetic_data(tmp_path / "d.csv")
    test = pd.read_csv(data)
    X = test[test["split"] == "test"][tlm.VALUE_COLS].to_numpy(dtype=np.float32)
    loaded = tf.saved_model.load(os.path.join(out, "keypoint_classifier_saved_model"))
    ref = np.argmax(loaded.serve(tf.constant(X)).numpy(), axis=1)
    got = np.argmax(tlm.tflite_predict(os.path.join(out, "keypoint_classifier.tflite"), X), axis=1)
    assert (ref == got).mean() >= tlm.MIN_AGREEMENT


# ---- class weighting (loop 5) ----

THREE = ["A", "B", "C"]


def test_class_weights_formula_imbalanced():
    y = np.array([0] * 300 + [1] * 100 + [2] * 30)
    w = tlm.class_weights(y, THREE)
    assert w[0] == pytest.approx(430 / 900)
    assert w[1] == pytest.approx(430 / 300)
    assert w[2] == pytest.approx(430 / 90)
    # total weight per class is the same: rows * weight = total / n_classes
    for c, rows in ((0, 300), (1, 100), (2, 30)):
        assert rows * w[c] == pytest.approx(430 / 3)


def test_class_weights_balanced_data_gives_one():
    w = tlm.class_weights(np.repeat(np.arange(24), 12), [str(i) for i in range(24)])
    assert all(v == pytest.approx(1.0) for v in w.values())


def test_class_weights_zero_row_class_raises_with_letter_name():
    with pytest.raises(tlm.ClassWeightError, match=r"\['B'\]"):
        tlm.class_weights(np.array([0, 0, 2]), THREE)


def test_fit_class_weight_modes():
    y = np.array([0, 0, 1, 2])
    assert tlm.fit_class_weight("none", y, THREE) is None
    assert tlm.fit_class_weight("balanced", y, THREE) == tlm.class_weights(y, THREE)
    with pytest.raises(ValueError):
        tlm.fit_class_weight("bogus", y, THREE)


def test_print_class_weights(capsys):
    y = np.array([0] * 300 + [1] * 100 + [2] * 30)
    tlm.print_class_weights(tlm.class_weights(y, THREE), y, THREE)
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1].split() == ["C", "30", f"{430 / 90:.4f}"]
    assert lines[-3].split() == ["A", "300", f"{430 / 900:.4f}"]


def test_precision_recall():
    yt = np.array([0, 0, 0, 1, 1, 2])
    yp = np.array([0, 0, 1, 1, 0, 0])
    pr = tlm.precision_recall(yt, yp, THREE)
    # A: true at 0,1,2, predicted at 0,1,4,5, hits 0,1. B: true 3,4, predicted 2,3, hit 3
    assert pr["A"] == {"rows": 3, "predicted": 4, "precision": 0.5, "recall": 2 / 3}
    assert pr["B"] == {"rows": 2, "predicted": 2, "precision": 0.5, "recall": 0.5}
    assert pr["C"] == {"rows": 1, "predicted": 0, "precision": None, "recall": 0.0}
    none = tlm.precision_recall(np.array([0]), np.array([0]), THREE)
    assert none["B"] == {"rows": 0, "predicted": 0, "precision": None, "recall": None}


def imbalanced_csv(path, train_counts, val_counts, test_counts):
    recs = []
    for split, counts in (("train", train_counts), ("val", val_counts), ("test", test_counts)):
        for cid, k in enumerate(counts):
            for i in range(k):
                recs.append({"source": "kha", "file": f"{split}{cid}_{i}", "group": "g",
                             "split": split, "class_id": cid, **{f"v{j}": float(cid) for j in range(42)}})
    pd.DataFrame(recs).to_csv(path, index=False)
    return str(path)


class _StopFit(Exception):
    pass


@pytest.fixture
def fit_spy(monkeypatch):
    """Replace build_model by a fake whose fit records its kwargs and stops the run."""
    seen = {}

    class Fake:
        def fit(self, *args, **kwargs):
            seen.update(kwargs)
            raise _StopFit

    monkeypatch.setattr(tlm, "build_model", lambda n: Fake())
    return seen


def three_labels(tmp_path):
    p = tmp_path / "labels.csv"
    tlm.write_labels(THREE, str(p))
    return str(p)


@pytest.mark.parametrize("val_test", [(5, 5, 5), (1, 50, 200)])
def test_run_weights_come_from_train_only(tmp_path, fit_spy, val_test):
    pytest.importorskip("tensorflow")
    data = imbalanced_csv(tmp_path / "d.csv", [300, 100, 30], list(val_test), list(val_test[::-1]))
    with pytest.raises(_StopFit):
        tlm.run(data, str(tmp_path / "out"), three_labels(tmp_path), epochs=1, verbose=0)
    cw = fit_spy["class_weight"]
    assert cw[0] == pytest.approx(430 / 900)
    assert cw[1] == pytest.approx(430 / 300)
    assert cw[2] == pytest.approx(430 / 90)


def test_run_class_weight_none_passes_none(tmp_path, fit_spy):
    pytest.importorskip("tensorflow")
    data = imbalanced_csv(tmp_path / "d.csv", [300, 100, 30], [5, 5, 5], [5, 5, 5])
    with pytest.raises(_StopFit):
        tlm.run(data, str(tmp_path / "out"), three_labels(tmp_path), epochs=1, verbose=0,
                class_weight="none")
    assert "class_weight" in fit_spy and fit_spy["class_weight"] is None


def test_run_zero_train_rows_fails_before_writing(tmp_path, fit_spy):
    data = imbalanced_csv(tmp_path / "d.csv", [300, 0, 30], [5, 5, 5], [5, 5, 5])
    out = tmp_path / "out"
    with pytest.raises(tlm.ClassWeightError, match="B"):
        tlm.run(data, str(out), three_labels(tmp_path), epochs=1, verbose=0)
    assert not out.exists() and fit_spy == {}


def test_main_zero_train_rows_clear_error(tmp_path, fit_spy, capsys):
    data = imbalanced_csv(tmp_path / "d.csv", [300, 0, 30], [5, 5, 5], [5, 5, 5])
    code = tlm.main(["--data", data, "--out", str(tmp_path / "out"),
                     "--labels", three_labels(tmp_path)])
    assert code == 2
    err = capsys.readouterr().err
    assert "ERROR" in err and "no train rows" in err and "'B'" in err


def test_main_class_weight_flag(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(tlm, "run", lambda *a, **k: seen.update(k))
    assert tlm.main(["--out", str(tmp_path / "o")]) == 0
    assert seen["class_weight"] == "balanced"
    assert tlm.main(["--out", str(tmp_path / "o"), "--class-weight", "none"]) == 0
    assert seen["class_weight"] == "none"
    with pytest.raises(SystemExit):
        tlm.main(["--class-weight", "inverse"])


def test_smoke_run_metrics_class_weights(smoke_run):
    out, _ = smoke_run
    on_disk = json.load(open(os.path.join(out, "metrics.json")))
    labels = tlm.load_labels(REAL_LABELS)
    assert on_disk["class_weight_mode"] == "balanced"
    assert on_disk["settings"]["class_weight"] == "balanced"
    assert list(on_disk["class_weights"]) == labels
    # the synthetic data is balanced (12 train rows per class), so every weight is 1
    assert all(v == pytest.approx(1.0) for v in on_disk["class_weights"].values())


def test_smoke_run_metrics_precision_recall(smoke_run):
    out, _ = smoke_run
    on_disk = json.load(open(os.path.join(out, "metrics.json")))
    pr = on_disk["test_precision_recall_per_letter_per_source"]
    assert set(pr) == {"kaggle", "kha"}
    for source, letters in pr.items():
        assert list(letters) == tlm.load_labels(REAL_LABELS)
        assert sum(v["rows"] for v in letters.values()) == on_disk["test_accuracy_per_source"][source]["rows"]
        assert sum(v["predicted"] for v in letters.values()) == on_disk["test_accuracy_per_source"][source]["rows"]
        for name, v in letters.items():
            assert set(v) == {"rows", "predicted", "precision", "recall"}
            acc = on_disk["test_accuracy_per_letter_per_source"][source][name]["accuracy"]
            assert v["recall"] == pytest.approx(acc)
