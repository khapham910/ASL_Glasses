"""Train the letter model on the merged dataset and export it, as a script.

This is the network, early stopping and export of keypoint_classification_EN.ipynb,
without the notebook. Meant for the cloud run, never for Kha's MacBook.

    python train_letter_model.py
    python train_letter_model.py --data data_prep/letters_merged.csv.gz --out model/keypoint_classifier_v2

What it does
* reads the merged CSV (columns source, file, group, split, class_id, v0..v41),
  trains on split train and stops early on split val (val_loss, restore_best_weights),
* weights each class in the training loss by default (--class-weight balanced):
  weight = train rows / (classes * train rows of that class), from the train split only,
  so a small class such as T counts as much in total as a large one. Validation and test
  metrics stay unweighted. --class-weight none trains without weights,
* saves the SavedModel and a .tflite (dynamic range quantised, as in the notebook),
* checks that the .tflite gives the same argmax as the Keras model on every test row
  and stops if fewer than 99.9% agree,
* writes keypoint_classifier_label.csv (the training class list, LF endings),
  metrics.json (with the class weights and per letter precision and recall per source)
  and confusion_<source>.csv into --out.

It refuses to write into model/keypoint_classifier/, which holds the model in use.
Nothing trains on import; all work happens in main().
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CURRENT_MODEL_DIR = os.path.join(HERE, "model", "keypoint_classifier")

DEFAULT_DATA = os.path.join(HERE, "data_prep", "letters_merged.csv.gz")
DEFAULT_OUT = os.path.join(HERE, "model", "keypoint_classifier_v2")
DEFAULT_LABELS = os.path.join(CURRENT_MODEL_DIR, "keypoint_classifier_label.csv")

NUM_VALUES = 42
VALUE_COLS = [f"v{i}" for i in range(NUM_VALUES)]
MIN_AGREEMENT = 0.999
CLASS_WEIGHT_MODES = ("balanced", "none")


class RefuseError(RuntimeError):
    pass


class ClassWeightError(ValueError):
    pass


def check_out_dir(out):
    """Exit if out is the current model folder or inside it."""
    out_r = os.path.realpath(out)
    cur = os.path.realpath(CURRENT_MODEL_DIR)
    if out_r == cur or out_r.startswith(cur + os.sep):
        raise RefuseError(f"--out {out} resolves to {out_r}, the folder of the model in use. "
                          "Pick a new folder, for example model/keypoint_classifier_v2.")


def load_labels(path):
    with open(path, encoding="utf-8-sig") as f:
        return [line.strip() for line in f if line.strip()]


def write_labels(labels, path):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(labels) + "\n")


def load_data(path, num_classes):
    import pandas as pd
    df = pd.read_csv(path, dtype={"source": str, "file": str, "group": str, "split": str})
    missing = [c for c in ["source", "split", "class_id"] + VALUE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    bad = ~df["class_id"].between(0, num_classes - 1)
    if bad.any():
        raise ValueError(f"{path}: {int(bad.sum())} rows with a class id outside 0..{num_classes - 1}")
    for s in ("train", "val", "test"):
        if not (df["split"] == s).any():
            raise ValueError(f"{path}: no rows in split {s}")
    return df


def class_weights(y_train, labels):
    """Balanced weight per class id from the train labels only.

    weight = total train rows / (number of classes * train rows of the class).
    Example: 300, 100 and 30 rows give 430/900, 430/300 and 430/90.
    Raises ValueError naming every class that has no train rows, because its weight
    would be undefined and the model could never learn it.
    """
    y = np.asarray(y_train, dtype=int)
    n = len(labels)
    counts = np.bincount(y, minlength=n)[:n]
    empty = [labels[c] for c in range(n) if counts[c] == 0]
    if empty:
        raise ClassWeightError(f"no train rows for class(es) {empty}; cannot compute balanced class "
                         "weights. Fix the dataset or its split before training.")
    total = int(counts.sum())
    return {c: total / (n * int(counts[c])) for c in range(n)}


def fit_class_weight(mode, y_train, labels):
    """The class_weight argument for model.fit: a dict for balanced, None for none."""
    if mode == "balanced":
        return class_weights(y_train, labels)
    if mode == "none":
        return None
    raise ValueError(f"class weight mode {mode!r} is not one of {CLASS_WEIGHT_MODES}")


def print_class_weights(weights, y_train, labels):
    counts = np.bincount(np.asarray(y_train, dtype=int), minlength=len(labels))
    print("class weights (from the train split):")
    print(f"  {'letter':6} {'train rows':>10} {'weight':>8}")
    for cid, name in enumerate(labels):
        print(f"  {name:6} {int(counts[cid]):>10} {weights[cid]:>8.4f}")


def precision_recall(y_true, y_pred, labels):
    """Per letter rows, predicted count, precision and recall. None where undefined."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = {}
    for cid, name in enumerate(labels):
        true_c = y_true == cid
        pred_c = y_pred == cid
        tp = int((true_c & pred_c).sum())
        rows, predicted = int(true_c.sum()), int(pred_c.sum())
        out[name] = {"rows": rows, "predicted": predicted,
                     "precision": tp / predicted if predicted else None,
                     "recall": tp / rows if rows else None}
    return out


def build_model(num_classes):
    import tensorflow as tf
    model = tf.keras.models.Sequential([
        tf.keras.layers.Input((NUM_VALUES,)),
        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def export(model, out):
    """The notebook's export cell: guard, SavedModel, then .tflite."""
    import tensorflow as tf
    assert hasattr(model, "fit"), (
        "`model` is not a trained Keras model any more. Exporting now would write "
        "whatever is on disk into the .tflite.")
    saved = os.path.join(out, "keypoint_classifier_saved_model")
    if os.path.exists(saved):
        shutil.rmtree(saved)
    if hasattr(model, "export"):
        model.export(saved)               # Keras 3 (TensorFlow 2.16+)
    else:
        tf.saved_model.save(model, saved)  # Keras 2
    converter = tf.lite.TFLiteConverter.from_saved_model(saved)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    blob = converter.convert()
    tflite_path = os.path.join(out, "keypoint_classifier.tflite")
    with open(tflite_path, "wb") as f:
        f.write(blob)
    return tflite_path


def tflite_predict(tflite_path, X):
    """Probabilities from the .tflite, one row at a time, as the app runs it."""
    import tensorflow as tf
    interp = tf.lite.Interpreter(model_path=tflite_path)
    interp.allocate_tensors()
    in_i = interp.get_input_details()[0]["index"]
    out_i = interp.get_output_details()[0]["index"]
    probs = []
    for row in X:
        interp.set_tensor(in_i, np.array([row], dtype=np.float32))
        interp.invoke()
        probs.append(np.squeeze(interp.get_tensor(out_i)).copy())
    return np.array(probs)


def confusion(y_true, y_pred, n):
    m = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[int(t), int(p)] += 1
    return m


def write_confusion(m, labels, path):
    import pandas as pd
    df = pd.DataFrame(m, index=labels, columns=labels)
    df.index.name = "true\\predicted"
    df.to_csv(path, lineterminator="\n")


def run(data, out, labels_path, epochs=1000, patience=20, batch=64, seed=42, verbose=2,
        class_weight="balanced"):
    check_out_dir(out)
    if class_weight not in CLASS_WEIGHT_MODES:
        raise ValueError(f"class_weight must be one of {CLASS_WEIGHT_MODES}, not {class_weight!r}")
    labels = load_labels(labels_path)
    n = len(labels)
    df = load_data(data, n)
    # weights before anything is written, so a class without train rows stops the run early
    weights = fit_class_weight(class_weight, df.loc[df["split"] == "train", "class_id"], labels)

    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    os.makedirs(out, exist_ok=True)
    write_labels(labels, os.path.join(out, "keypoint_classifier_label.csv"))

    def xy(part):
        return part[VALUE_COLS].to_numpy(dtype=np.float32), part["class_id"].to_numpy(dtype=np.int32)

    train, val, test = (df[df["split"] == s] for s in ("train", "val", "test"))
    X_tr, y_tr = xy(train)
    X_va, y_va = xy(val)
    X_te, y_te = xy(test)

    if weights is None:
        print("class weights: none (every train row counts the same)")
    else:
        print_class_weights(weights, y_tr, labels)

    model = build_model(n)
    es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                          restore_best_weights=True, verbose=1)
    history = model.fit(X_tr, y_tr, epochs=epochs, batch_size=batch,
                        validation_data=(X_va, y_va), callbacks=[es], verbose=verbose,
                        class_weight=weights)
    hist = history.history
    epochs_run = len(hist["loss"])
    best_epoch = int(np.argmin(hist["val_loss"])) + 1
    val_loss, val_acc = model.evaluate(X_va, y_va, batch_size=256, verbose=0)

    tflite_path = export(model, out)

    keras_pred = np.argmax(model.predict(X_te, verbose=0), axis=1)
    tfl_pred = np.argmax(tflite_predict(tflite_path, X_te), axis=1)
    agreement = float((keras_pred == tfl_pred).mean())
    print(f"tflite and keras agree on {agreement:.4%} of {len(X_te)} test rows")
    if agreement < MIN_AGREEMENT:
        raise RuntimeError(f"tflite argmax agrees with keras on only {agreement:.4%} of the test "
                           f"rows (need {MIN_AGREEMENT:.1%}). Do not use {tflite_path}.")

    test_sources = test["source"].to_numpy()
    per_source, per_letter, prec_rec = {}, {}, {}
    for source in sorted(set(test_sources)):
        mask = test_sources == source
        yt, yp = y_te[mask], tfl_pred[mask]
        per_source[source] = {"rows": int(mask.sum()), "accuracy": float((yt == yp).mean())}
        per_letter[source] = {}
        for cid, name in enumerate(labels):
            sel = yt == cid
            per_letter[source][name] = ({"rows": int(sel.sum()), "accuracy": float((yp[sel] == cid).mean())}
                                        if sel.any() else {"rows": 0, "accuracy": None})
        prec_rec[source] = precision_recall(yt, yp, labels)
        write_confusion(confusion(yt, yp, n), labels, os.path.join(out, f"confusion_{source}.csv"))

    rows = {s: {src: int(c) for src, c in part["source"].value_counts().sort_index().items()}
            for s, part in (("train", train), ("val", val), ("test", test))}
    metrics = {
        "note": "Test accuracy, precision and recall from the .tflite, unweighted. "
                "Class weights only change the training loss. Rows from source kha come from one signer (Kha). "
                "Kaggle test rows may have near duplicates in train that file names do not reveal.",
        "test_accuracy": float((tfl_pred == y_te).mean()),
        "test_accuracy_keras": float((keras_pred == y_te).mean()),
        "test_accuracy_per_source": per_source,
        "test_accuracy_per_letter_per_source": per_letter,
        "test_precision_recall_per_letter_per_source": prec_rec,
        "class_weight_mode": class_weight,
        "class_weights": (None if weights is None
                          else {labels[c]: float(w) for c, w in sorted(weights.items())}),
        "val_accuracy": float(val_acc),
        "val_loss": float(val_loss),
        "epochs_run": epochs_run,
        "best_epoch": best_epoch,
        "rows_per_split_per_source": rows,
        "tflite_keras_agreement": agreement,
        "labels": labels,
        "tensorflow_version": tf.__version__,
        "settings": {"epochs": epochs, "patience": patience, "batch": batch, "seed": seed,
                     "class_weight": class_weight,
                     "data": os.path.relpath(data, HERE) if os.path.isabs(data) else data},
    }
    with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
        f.write("\n")
    print(f"test accuracy (tflite): {metrics['test_accuracy']:.4f}")
    for source, v in per_source.items():
        print(f"  {source}: {v['accuracy']:.4f} on {v['rows']} rows")
    print(f"wrote {out}")
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--labels", default=DEFAULT_LABELS)
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--class-weight", choices=CLASS_WEIGHT_MODES, default="balanced",
                    help="balanced (default): weight each class by train rows / (classes * "
                         "class train rows), from the train split only. none: no weights.")
    args = ap.parse_args(argv)
    try:
        run(args.data, args.out, args.labels, args.epochs, args.patience, args.batch, args.seed,
            class_weight=args.class_weight)
    except (RefuseError, ClassWeightError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
