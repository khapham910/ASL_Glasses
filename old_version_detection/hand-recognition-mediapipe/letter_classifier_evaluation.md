# Letter classifier evaluation

Generated 2026-11-16 19:32 by `evaluate_model.py`. Do not hand-edit; rerun the script instead.

Held-out split: 480 samples, train_size=0.75, random_state=42, stratified. These rows were not used for training by any model trained with the notebook's own split.

## Overall

| model | bytes | accuracy | macro P | macro R | macro F1 | weighted P | weighted R | weighted F1 |
|---|---|---|---|---|---|---|---|---|
| `keypoint_classifier.tflite` | 55,440 | 0.9771 | 0.979 | 0.976 | 0.977 | 0.978 | 0.977 | 0.977 |
| `keypoint_classifier_PRE_RERUN.tflite` | 55,440 | 0.9771 | 0.979 | 0.976 | 0.977 | 0.978 | 0.977 | 0.977 |
| `keypoint_classifier_BACKUP_dec2025.tflite` | 50,464 | 0.8187 | 0.854 | 0.823 | 0.806 | 0.861 | 0.819 | 0.806 |

## Per letter

Precision answers: when this label was produced, how often was it right. Recall answers: of the times this letter was signed, how often was it produced. A letter with low recall is being missed; the letter with matching low precision is where it went.

| letter | n | P keypoint_classifier.tflite | P keypoint_classifier_PRE_RERUN.tflite | P keypoint_classifier_BACKUP_dec2025.tflite | R keypoint_classifier.tflite | R keypoint_classifier_PRE_RERUN.tflite | R keypoint_classifier_BACKUP_dec2025.tflite |
|---|---|---|---|---|---|---|---|
| A | 30 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.767 |
| B | 15 | 1.000 | 1.000 | 0.556 | 1.000 | 1.000 | 1.000 |
| C | 28 | 1.000 | 1.000 | 0.737 | 0.964 | 0.964 | 1.000 |
| D | 30 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| E | 17 | 1.000 | 1.000 | 0.654 | 1.000 | 1.000 | 1.000 |
| F | 18 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| G | 15 | 1.000 | 1.000 | 1.000 | 0.933 | 0.933 | 0.400 |
| H | 15 | 0.938 | 0.938 | 0.727 | 1.000 | 1.000 | 0.533 |
| I | 24 | 1.000 | 1.000 | 0.786 | 0.917 | 0.917 | 0.917 |
| K | 15 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| L | 19 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| M | 15 | 1.000 | 1.000 | 0.882 | 1.000 | 1.000 | 1.000 |
| N | 25 | 0.926 | 0.926 | 0.920 | 1.000 | 1.000 | 0.920 |
| O | 25 | 0.962 | 0.962 | 1.000 | 1.000 | 1.000 | 0.280 |
| P | 15 | 0.933 | 0.933 | 0.909 | 0.933 | 0.933 | 0.667 |
| Q | 15 | 1.000 | 1.000 | 0.750 | 1.000 | 1.000 | 1.000 |
| R | 24 | 0.857 | 0.857 | 0.857 | 1.000 | 1.000 | 0.250 |
| S | 16 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.875 |
| T | 24 | 1.000 | 1.000 | 0.800 | 1.000 | 1.000 | 1.000 |
| U | 18 | 0.929 | 0.929 | 0.355 | 0.722 | 0.722 | 0.611 |
| V | 22 | 0.955 | 0.955 | 0.720 | 0.955 | 0.955 | 0.818 |
| W | 19 | 1.000 | 1.000 | 0.905 | 1.000 | 1.000 | 1.000 |
| X | 15 | 1.000 | 1.000 | 0.938 | 1.000 | 1.000 | 1.000 |
| Y | 21 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.714 |

## Confusions

**`keypoint_classifier.tflite`**

| true | predicted | count |
|---|---|---|
| U | R | 4 |
| I | N | 2 |
| G | P | 1 |
| U | V | 1 |
| P | H | 1 |
| V | U | 1 |
| C | O | 1 |

**`keypoint_classifier_PRE_RERUN.tflite`**

| true | predicted | count |
|---|---|---|
| U | R | 4 |
| I | N | 2 |
| G | P | 1 |
| U | V | 1 |
| P | H | 1 |
| V | U | 1 |
| C | O | 1 |

**`keypoint_classifier_BACKUP_dec2025.tflite`**

| true | predicted | count |
|---|---|---|
| R | U | 17 |
| O | C | 10 |
| O | E | 8 |
| Y | I | 6 |
| U | V | 6 |
| H | B | 6 |
| G | B | 6 |
| A | T | 6 |
| P | Q | 5 |
| G | H | 3 |
| V | U | 3 |
| N | M | 2 |
| I | N | 2 |
| S | X | 1 |
| R | V | 1 |
| V | W | 1 |
| A | P | 1 |
| H | W | 1 |
| S | E | 1 |
| U | R | 1 |

