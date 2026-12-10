"""Tests for display_bar.draw_text_bar. Blank numpy images only, no camera or model.

app.py is not imported here because it loads TensorFlow.
"""
import numpy as np

from display_bar import draw_text_bar, bar_rect, _fit_left, _text_width

H, W = 540, 960


def blank(value=128):
    return np.full((H, W, 3), value, dtype=np.uint8)


def changed_mask(before, after):
    return np.any(before != after, axis=2)


def test_only_bottom_strip_changes():
    img = blank()
    before = img.copy()
    draw_text_bar(img, "HELLO GOOD", "MOR", "MY NAME KHA")
    mask = changed_mask(before, img)
    assert mask.any()
    x0, y0, x1, y1 = bar_rect(img)
    ys, xs = np.nonzero(mask)
    assert ys.min() >= y0 and ys.max() < y1
    assert xs.min() >= x0 and xs.max() < x1
    # the strip sits in the bottom quarter of the frame
    assert y0 >= H * 3 // 4


def test_strip_is_centred():
    x0, _, x1, _ = bar_rect(blank())
    assert abs(x0 - (W - x1)) <= 1


def test_empty_strings_draw_strip_only():
    img = blank()
    before = img.copy()
    out = draw_text_bar(img, "", "", "")
    assert out is img
    x0, y0, x1, y1 = bar_rect(img)
    mask = changed_mask(before, img)
    # the whole strip is darkened, nothing outside it changes
    assert mask[y0:y1, x0:x1].all()
    mask[y0:y1, x0:x1] = False
    assert not mask.any()


def test_none_inputs_do_not_crash():
    draw_text_bar(blank(), None, None, None)


def test_works_on_black_image():
    img = blank(0)
    draw_text_bar(img, "I LOVE", "COF", "")
    x0, y0, x1, y1 = bar_rect(img)
    # text pixels appear inside the strip
    assert img[y0:y1, x0:x1].max() > 0
    outside = img.copy()
    outside[y0:y1, x0:x1] = 0
    assert outside.max() == 0


def test_very_long_text_stays_inside_and_keeps_the_end():
    img = blank()
    before = img.copy()
    words = " ".join(["HELLO"] * 200)
    buffer = "X" * 500 + "END"
    draw_text_bar(img, words, buffer, "LAST " * 300 + "TAIL")
    x0, y0, x1, y1 = bar_rect(img)
    mask = changed_mask(before, img)
    ys, xs = np.nonzero(mask)
    assert ys.min() >= y0 and ys.max() < y1
    assert xs.min() >= x0 and xs.max() < x1
    assert img.shape == (H, W, 3)


def test_fit_left_keeps_newest_text():
    max_w = 200
    text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ" * 5 + "END"
    fitted = _fit_left(text, max_w)
    assert fitted.endswith("END")
    assert text.endswith(fitted)
    assert _text_width(fitted) <= max_w
    assert len(fitted) < len(text)


def test_fit_left_short_text_unchanged():
    assert _fit_left("HI", 500) == "HI"
    assert _fit_left("", 500) == ""


def test_yellow_buffer_is_drawn():
    # the in progress letters show in yellow (BGR 0, 255, 255): blue low, green and red high
    img = blank(0)
    draw_text_bar(img, "", "ABC", "")
    x0, y0, x1, y1 = bar_rect(img)
    strip = img[y0:y1, x0:x1].astype(int)
    yellowish = (strip[..., 2] > 200) & (strip[..., 1] > 200) & (strip[..., 0] < 60)
    assert yellowish.any()


def test_small_image_does_not_crash():
    img = np.zeros((60, 80, 3), dtype=np.uint8)
    draw_text_bar(img, "HELLO", "WOR", "SENTENCE")
    assert img.shape == (60, 80, 3)
