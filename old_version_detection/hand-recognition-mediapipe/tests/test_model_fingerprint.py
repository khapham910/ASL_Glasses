import os

import record_phrases

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_fingerprint_is_short_sha256(tmp_path):
    f = tmp_path / "m.tflite"
    f.write_bytes(b"abc")
    assert record_phrases.model_fingerprint(str(f)) == "ba7816bf8f01"


def test_fingerprint_missing_file_is_none(tmp_path):
    assert record_phrases.model_fingerprint(str(tmp_path / "nope.tflite")) is None


def test_old_and_default_models_differ():
    old = record_phrases.model_fingerprint(
        os.path.join(HERE, "model", "keypoint_classifier_old", "keypoint_classifier.tflite"))
    new = record_phrases.model_fingerprint(os.path.join(HERE, record_phrases.LETTER_MODEL))
    if old is None or new is None:
        return
    assert old == "0be8adb6da0e" and new == "e7bf609f0558"
