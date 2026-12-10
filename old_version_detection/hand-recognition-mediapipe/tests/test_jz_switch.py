"""J/Z on/off switch in app.py.

Importing app pulls in TensorFlow, MediaPipe and OpenCV, so this file is slower
than the others. No camera is opened: only the pure helper is called.
"""
from collections import deque

import pytest

app = pytest.importorskip("app")

D, I, S = 3, 8, 17  # indices in keypoint_classifier_label.csv


def test_switch_is_off_by_default():
    assert app.JZ_ENABLED is False


def test_off_never_primes_after_i_then_s():
    # Kha's case: I held, then hand closes into S.
    ids = deque([I, I, I, S, S], maxlen=5)
    assert app.jz_priming_letter(ids, False) is None


def test_off_never_primes_on_d_or_i():
    assert app.jz_priming_letter(deque([D, D, D]), False) is None
    assert app.jz_priming_letter(deque([I, I, I]), False) is None


def test_on_keeps_old_behaviour_latest_priming_wins():
    assert app.jz_priming_letter(deque([I, I, I, S, S]), True) == I
    assert app.jz_priming_letter(deque([I, D, S]), True) == D
    assert app.jz_priming_letter(deque([D, I]), True) == I
    assert app.jz_priming_letter(deque([S, S, 0]), True) is None
    assert app.jz_priming_letter(deque(), True) is None


def test_jz_flag_defaults_off(monkeypatch):
    monkeypatch.setattr("sys.argv", ["app.py"])
    assert app.get_args().jz is False
    monkeypatch.setattr("sys.argv", ["app.py", "--jz"])
    assert app.get_args().jz is True
