"""
Left hand mirroring for the ASL letter model.

The letter model (v2) was trained with left hands from the Kaggle set turned into
right hand form: after pre_process_landmark (42 values, wrist relative, divided by
the largest absolute value) every x value is negated when MediaPipe calls the hand
"Left". The same step must run before the letter model live (app.py), in replay
(evaluate.py) and in the recorder (record_phrases.py), or a left hand reaches the
model as a mirror image. This matches mirror_x in data_prep/extract_kaggle_landmarks.py.

Only the letter model input is mirrored. The general classifiers, the J/Z motion
model and the keypoint logging stay raw.

Pure Python, no camera or model imports.
"""

LEFT = "Left"


def mirror_if_left(pre_processed, handedness_label):
    """Return a new list with x values (even indices 0, 2, ... 40) negated for a left hand.

    For any other label (Right, empty, None) an unchanged copy is returned.
    The input list is never changed.
    """
    if handedness_label == LEFT:
        return [-v if i % 2 == 0 else v for i, v in enumerate(pre_processed)]
    return list(pre_processed)
