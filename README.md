# ASL Glasses

A wearable device that reads American Sign Language in real time and speaks the translation aloud. This repository is the software side of the project: an existing laptop based ASL alphabet reader (Mediapipe hand landmarks, TFLite classifiers) that is being extended and eventually moved onto wearable hardware, built for the Fontys Delta programme, embedded systems and AI track.

This is not a from scratch project. The core hand landmark pipeline and static sign classifier are built on top of [hand-gesture-recognition-using-mediapipe](https://github.com/Kazuhito00/hand-gesture-recognition-using-mediapipe) by Kazuhito00, see `hand-recognition-mediapipe/README.md` and `hand-recognition-mediapipe/LICENSE` for that project's own documentation and license.

## What it does today

* Recognizes the static ASL alphabet, A to Z minus J and Z, from a single hand's Mediapipe landmarks
* Recognizes J and Z separately, using a motion classifier that tracks the fingertip path over time instead of a single frame
* Recognizes a set of word and phrase signs (Hello, Victory, I Love You, Yes, Where), a mix of static poses and short motions
* Runs live on a laptop webcam through OpenCV, with on screen labels for the recognized sign
* Includes a manual data collection mode for capturing new training samples and the notebooks used to retrain each classifier

## What this project is building toward

Two tracks of work. First, improving the reader itself: better accuracy and coverage of static signs, and more reliable motion based signs, since speed and amplitude sensitivity is a known weak point today. Second, moving the reader onto wearable glasses hardware and removing the current manual, key press driven mode switching in favor of automatic sign lookup and detection.

## Setup

Requires Python 3.10 (the pinned `requirements.txt` versions target 3.10) and a webcam.

```bash
git clone <this-repo-url>
cd final_signlanguagedetecting_sem2
python3 -m venv venv
source venv/bin/activate    # on Windows: venv\Scripts\activate
pip install -r requirements.txt
cd hand-recognition-mediapipe
python app.py
```

## Running the app

```bash
python app.py
```

Optional flags:
* `--device` — camera device index (default 0)
* `--width`, `--height` — capture resolution (default 960x540)
* `--min_detection_confidence`, `--min_tracking_confidence` — Mediapipe hand detection thresholds

Keys while running:
* `1` / `2` — switch between the ASL alphabet mode and the general word/phrase sign mode
* `n` — normal (recognition) mode
* `k` — keypoint logging mode, for capturing new static sign training samples
* `h` — point history logging mode, for capturing new motion sign training samples
* `m` — open the mode menu
* digit keys — select a class ID while in a logging mode

## Repository layout

```
hand-recognition-mediapipe/
  app.py                  main application
  model/                  one folder per classifier: .tflite model, label CSV, training CSV, training notebook
  utils/                  shared helpers (FPS calculation, etc.)
requirements.txt
```

## License

This repository is licensed under the Apache License 2.0, see `LICENSE`. It builds directly on `hand-gesture-recognition-using-mediapipe`, also Apache 2.0 licensed, credit and the original license terms are preserved in `hand-recognition-mediapipe/`.
