"""Text bar for the live app: shows the words the pipeline has built.

Pure drawing helper, cv2 and numpy only, so it can be tested on a blank image
without a camera or a model.

Layout: a dark strip in the lower middle of the frame.
    line 1  finished words of this sentence (white), then letters in progress (yellow)
    line 2  the last finished sentence (grey)
If a line is wider than the strip, it is cut from the left so the newest text
stays visible.
"""
import cv2 as cv
import numpy as np

FONT = cv.FONT_HERSHEY_SIMPLEX
SCALE = 0.7
THICK = 2
PAD = 10                      # pixels between strip edge and text
LINE_GAP = 8                  # pixels between the two lines
WIDTH_FRACTION = 0.8          # strip width as part of the frame width
BOTTOM_MARGIN = 10            # pixels between strip and bottom edge of the frame
ALPHA = 0.6                   # strip darkness (1.0 is solid black)

WHITE = (255, 255, 255)
YELLOW = (0, 255, 255)        # BGR
GREY = (170, 170, 170)


def _text_width(text):
    if not text:
        return 0
    (w, _), _ = cv.getTextSize(text, FONT, SCALE, THICK)
    return w


def _fit_left(text, max_w):
    """Drop characters from the left until text fits in max_w pixels."""
    while text and _text_width(text) > max_w:
        text = text[1:]
    return text


def bar_rect(image):
    """(x0, y0, x1, y1) of the strip for this image size."""
    h, w = image.shape[:2]
    (_, line_h), base = cv.getTextSize("Ag", FONT, SCALE, THICK)
    strip_h = 2 * (line_h + base) + LINE_GAP + 2 * PAD
    strip_w = int(w * WIDTH_FRACTION)
    x0 = (w - strip_w) // 2
    y1 = h - BOTTOM_MARGIN
    y0 = max(0, y1 - strip_h)
    return x0, y0, x0 + strip_w, y1


def draw_text_bar(image, words, buffer, last_sentence):
    """Draw the text bar on image (in place) and return it.

    words          finished words of the current sentence, one string
    buffer         letters of the word in progress
    last_sentence  text of the last finished sentence, or ""
    """
    words = words or ""
    buffer = buffer or ""
    last_sentence = last_sentence or ""

    x0, y0, x1, y1 = bar_rect(image)
    if x1 <= x0 or y1 <= y0:
        return image

    # Dark, semi transparent strip, blended only inside its own rectangle.
    roi = image[y0:y1, x0:x1]
    dark = np.zeros_like(roi)
    image[y0:y1, x0:x1] = cv.addWeighted(dark, ALPHA, roi, 1.0 - ALPHA, 0)

    max_w = (x1 - x0) - 2 * PAD
    (_, line_h), base = cv.getTextSize("Ag", FONT, SCALE, THICK)
    tx = x0 + PAD
    y_line1 = y0 + PAD + line_h
    y_line2 = y_line1 + base + LINE_GAP + line_h

    # Line 1: words in white, buffer in yellow, one space between them.
    sep = " " if words and buffer else ""
    full = words + sep + buffer
    shown = _fit_left(full, max_w)
    cut = len(full) - len(shown)          # characters dropped from the left
    white_part = (words + sep)[cut:] if cut < len(words + sep) else ""
    yellow_part = shown[len(white_part):]
    if white_part:
        cv.putText(image, white_part, (tx, y_line1), FONT, SCALE, WHITE,
                   THICK, cv.LINE_AA)
    if yellow_part:
        cv.putText(image, yellow_part, (tx + _text_width(white_part), y_line1),
                   FONT, SCALE, YELLOW, THICK, cv.LINE_AA)

    # Line 2: last finished sentence in grey.
    line2 = _fit_left(last_sentence, max_w)
    if line2:
        cv.putText(image, line2, (tx, y_line2), FONT, SCALE, GREY, THICK,
                   cv.LINE_AA)

    return image
