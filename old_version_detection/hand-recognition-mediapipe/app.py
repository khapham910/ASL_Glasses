#!/usr/bin/env python
# -*- coding: utf-8 -*-
import csv
import copy
import argparse
import itertools
from collections import Counter
from collections import deque
import time  # for capture spacing & label hold

import cv2 as cv
import numpy as np
import mediapipe as mp

from utils import CvFpsCalc
from model import KeyPointClassifier
from model import JZMotionClassifier
from model import GeneralKeyPointClassifier
from model import GeneralPointHistoryClassifier
from word_assembly.pipeline import Pipeline
from display_bar import draw_text_bar
from hand_orientation import mirror_if_left

VOCABULARY_PATH = 'word_assembly/vocabulary.txt'

# Automatic J and Z detection is off: in Kha's live test, moving from I into another
# letter (for example S) gave a false J. Off until the J/Z fix. Turn on with --jz.
JZ_ENABLED = False


def jz_priming_letter(recent_hand_ids, jz_enabled):
    """Return the static letter id that primes a J or Z motion, or None.

    3 is D (primes Z), 8 is I (primes J). The most recent of the two wins.
    When jz_enabled is False this always returns None, so the motion
    tracker never starts and no J or Z can be accepted.
    """
    if not jz_enabled:
        return None
    for hid in reversed(recent_hand_ids):
        if hid in (3, 8):  # 3 = D, 8 = I
            return hid
    return None


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--device", type=int, default=-1)
    parser.add_argument("--width", help='cap width', type=int, default=960)
    parser.add_argument("--height", help='cap height', type=int, default=540)

    parser.add_argument('--use_static_image_mode', action='store_true')
    parser.add_argument("--min_detection_confidence",
                        help='min_detection_confidence',
                        type=float,
                        default=0.7)
    parser.add_argument("--min_tracking_confidence",
                        help='min_tracking_confidence',
                        type=float,
                        default=0.5)
    parser.add_argument('--jz', action='store_true',
                        help='turn on automatic J and Z motion detection (off by default)')

    args = parser.parse_args()
    return args


def choose_camera(max_index=5):
    """
    Let user choose camera index interactively.
    Try indices 0..max_index-1, show preview, press 'y' to select, any other key to skip.
    """
    for idx in range(max_index):
        cap = cv.VideoCapture(idx)
        if not cap.isOpened():
            cap.release()
            continue

        print(f"Testing camera {idx}. Press 'y' to select, any other key to try next.")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            cv.putText(frame, f"Camera {idx} - press 'y' to select",
                       (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7,
                       (255, 255, 255), 2, cv.LINE_AA)
            cv.imshow("Camera selection", frame)

            key = cv.waitKey(30) & 0xFF
            if key == ord('y'):
                cv.destroyWindow("Camera selection")
                return idx
            elif key != 255:  # any other key pressed
                break

        cap.release()
        cv.destroyWindow("Camera selection")

    raise RuntimeError("No camera selected / no working camera found.")


def main():
    # Argument parsing #################################################################
    args = get_args()
    jz_enabled = JZ_ENABLED or args.jz
    print(f"Automatic J/Z detection: {'on' if jz_enabled else 'off'}")

    cap_device = args.device
    cap_width = args.width
    cap_height = args.height

    use_static_image_mode = args.use_static_image_mode
    min_detection_confidence = args.min_detection_confidence
    min_tracking_confidence = args.min_tracking_confidence

    use_brect = True

    if cap_device < 0:
        cap_device = choose_camera(max_index=2)

    # Camera preparation ###############################################################
    cap = cv.VideoCapture(cap_device)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, cap_width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, cap_height)

    # Model load #############################################################
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=use_static_image_mode,
        max_num_hands=1,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )

    keypoint_classifier = KeyPointClassifier()

    jz_motion_classifier = JZMotionClassifier(
        model_path='model/jz_motion_classifier/jz_classifier.tflite',
        score_th=0.5,
        invalid_value=-1,
    )
    general_keypoint_classifier = GeneralKeyPointClassifier()
    general_point_history_classifier = GeneralPointHistoryClassifier()

    # Read labels ###########################################################
    with open('model/keypoint_classifier/keypoint_classifier_label.csv',
              encoding='utf-8-sig') as f:
        keypoint_classifier_labels = [row[0] for row in csv.reader(f)]
    with open('model/general_keypoint_classifier/general_keypoint_label.csv',
              encoding='utf-8-sig') as f:
        general_keypoint_classifier_labels = [row[0] for row in csv.reader(f)]
    with open('model/general_point_history_classifier/general_point_history_label.csv',
              encoding='utf-8-sig') as f:
        general_point_history_classifier_labels = [row[0] for row in csv.reader(f)]

    # FPS Measurement ########################################################
    cvFpsCalc = CvFpsCalc(buffer_len=10)

    # Coordinate history #################################################################
    history_length = 16
    point_history = deque(maxlen=history_length)
    motion_count = 0

    general_motion_history = deque(maxlen=history_length)

    # --- General motion guarding state (for Yes/Where) ---
    general_dyn_id_history = deque(maxlen=8)  # history of last motion predictions
    general_dyn_lock = False          # True while we are "locked" to a motion label
    general_dyn_lock_label = -1       # which motion label is locked (0=yes,1=where)
    general_dyn_lock_frames = 0       # how many frames to keep the lock
    GENERAL_DYN_LOCK_HOLD = 30        # frames to hold motion label (~1s at 30 FPS)

    # Keep a short history of last static hand_sign_ids (for D/I priming)
    recent_hand_ids = deque(maxlen=5)

    #  ########################################################################
    mode = 0   # 0 = idle, 1 = logging keypoints, 2 = logging point history

    # Popup input states
    current_class_id = None        # integer label used when logging
    label_input_mode = False       # True when we're typing a class ID
    label_buffer = ""              # string the user is currently typing

    settings_input_mode = False    # True when editing capture repeats
    settings_buffer = ""           # typed number for capture repeats

    # Capture scheduler settings
    capture_repeat_count = 1       # how many times to capture per request
    capture_interval_sec = 3.0     # seconds between captures

    # Scheduler runtime state
    scheduled_captures = 0
    scheduled_class_id = None
    scheduled_mode = None
    scheduled_app_mode = None
    next_capture_time = 0.0

    # Globals for manual J/Z motion tracking (data collection)
    state = "IDLE"
    jz_label = None
    motion_path = []  # list of (x, y)
    still_counter = 0
    prev_index_tip = None
    prev_pinky_tip = None

    # Constants for manual motion tracking
    end_speed_thresh = 8.0
    still_frames = 5
    min_path_len = 10
    max_path_len = 64

    # Automatic J/Z detection state (runtime)
    auto_state = 'IDLE'
    auto_motion_path = []
    auto_still_counter = 0
    auto_prev_tip = None
    auto_letter_mode = None  # "J" or "Z"

    # Thresholds for auto segmentation
    auto_start_speed = 20.0
    auto_end_speed = 8.0
    auto_still_frames = 3
    auto_min_path_len = 10
    auto_max_path_len = 64

    # For displaying last J/Z prediction for a short time
    jz_current_char = ""
    jz_display_frames = 0

    # 0 = ASL alphabet (your current model)
    # 1 = General signs
    app_mode = 0
    menu_active = False

    # --- word assembly pipeline (letter mode only) ---
    # Fed one frame dict per camera frame while app_mode == 0. A fresh
    # pipeline is made whenever we switch back into letter mode.
    pipe = Pipeline.from_vocabulary(VOCABULARY_PATH)
    last_sentence = ""         # text of the last ("sentence", text, raw) event

    # --- label hold state (general mode only) ---
    label_hold_sec = 1.5       # you can change this
    stable_hand_label = ""     # what we actually display
    last_label_change_time = time.time()

    while True:
        fps = cvFpsCalc.get()

        # Process Key (ESC: end) #################################################
        key = cv.waitKey(10) & 0xFF
        if key == 27:  # ESC
            break

        # ===== MENU HANDLING (m / M) =====
        if menu_active:
            # Inside menu: 1 = ASL, 2 = General, q/m = close
            if key == ord('1'):
                if app_mode != 0:
                    # back into letter mode: start the pipeline fresh
                    pipe = Pipeline.from_vocabulary(VOCABULARY_PATH)
                    last_sentence = ""
                app_mode = 0
                menu_active = False
                cv.destroyWindow("Model Menu")
            elif key == ord('2'):
                app_mode = 1
                menu_active = False
                cv.destroyWindow("Model Menu")
            elif key in (ord('q'), ord('Q'), ord('m'), ord('M')):
                menu_active = False
                cv.destroyWindow("Model Menu")

            # Refresh menu window if still open
            if menu_active:
                show_mode_menu(app_mode)

        else:
            # ===== SETTINGS INPUT MODE (S) =====
            if settings_input_mode:
                if key in (13, 10):  # Enter
                    if settings_buffer != "":
                        try:
                            new_val = int(settings_buffer)
                            if new_val > 0:
                                capture_repeat_count = new_val
                        except ValueError:
                            pass
                    settings_input_mode = False
                    settings_buffer = ""
                    cv.destroyWindow("Capture Settings")

                elif key in (8, 127):  # Backspace / Delete
                    settings_buffer = settings_buffer[:-1]

                elif key in (ord('q'), ord('Q')):  # cancel
                    settings_input_mode = False
                    settings_buffer = ""
                    cv.destroyWindow("Capture Settings")

                elif 48 <= key <= 57:  # digit 0–9
                    settings_buffer += chr(key)

                # update settings window
                if settings_input_mode:
                    show_settings_window(capture_repeat_count, settings_buffer)

            else:
                # Not in menu or settings: open menu with m/M
                if key in (ord('m'), ord('M')) and not label_input_mode:
                    menu_active = True
                    show_mode_menu(app_mode)

                else:
                    # manual J/Z recording (data collection) only in ASL mode
                    if app_mode == 0 and mode == 2 and state == "IDLE":
                        if key in (ord('j'), ord('J')):
                            jz_label = 0  # 0 = J
                            state = "TRACKING"
                            motion_path = []
                            still_counter = 0
                            print("Started J motion recording")
                        elif key in (ord('z'), ord('Z')):
                            jz_label = 1
                            state = "TRACKING"
                            motion_path = []
                            still_counter = 0
                            print("Started Z motion tracking")

                    # ===== CLASS ID INPUT MODE (K / H) =====
                    if label_input_mode:
                        if key in (13, 10):  # Enter
                            if label_buffer != "":
                                current_class_id = int(label_buffer)

                                # schedule repeated captures
                                scheduled_captures = capture_repeat_count
                                scheduled_class_id = current_class_id
                                scheduled_mode = mode
                                scheduled_app_mode = app_mode
                                next_capture_time = 0.0  # first capture ASAP

                            label_buffer = ""
                            cv.destroyWindow("Class ID")

                        elif key in (8, 127):  # Backspace / Delete
                            label_buffer = label_buffer[:-1]

                        elif key in (ord('q'), ord('Q')):  # cancel input
                            label_input_mode = False
                            label_buffer = ""
                            cv.destroyWindow("Class ID")

                        elif 48 <= key <= 57:  # digit 0–9
                            label_buffer += chr(key)

                        if label_input_mode:
                            show_class_id_window(label_buffer)

                    else:
                        # ----- normal mode: commands -----
                        if key in (ord('k'), ord('K')):
                            # logging keypoints
                            mode = 1
                            label_input_mode = True
                            label_buffer = ""
                            show_class_id_window(label_buffer)
                        elif key in (ord('h'), ord('H')):
                            # logging point history
                            mode = 2
                            label_input_mode = True
                            label_buffer = ""
                            show_class_id_window(label_buffer)
                        elif key in (ord('s'), ord('S')):
                            # open capture settings popup
                            settings_input_mode = True
                            settings_buffer = str(capture_repeat_count)
                            show_settings_window(capture_repeat_count, settings_buffer)
                        else:
                            number, mode = select_mode(key, mode)

        # Camera capture #####################################################
        ret, image = cap.read()
        if not ret:
            break
        image = cv.flip(image, 1)  # Mirror display
        debug_image = copy.deepcopy(image)

        # Detection implementation #############################################################
        image_rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)

        image_rgb.flags.writeable = False
        results = hands.process(image_rgb)
        image_rgb.flags.writeable = True

        #  ####################################################################
        if results.multi_hand_landmarks is not None:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks,
                                                  results.multi_handedness):
                # Bounding box calculation
                brect = calc_bounding_rect(debug_image, hand_landmarks)
                # Landmark calculation
                landmark_list = calc_landmark_list(debug_image, hand_landmarks)

                index_tip = landmark_list[8]  # [x, y]
                pinky_tip = landmark_list[20]

                if prev_index_tip is not None:
                    speed_index = point_dist(index_tip, prev_index_tip)
                    speed_pinky = point_dist(pinky_tip, prev_pinky_tip)
                else:
                    speed_index = speed_pinky = 0.0

                prev_index_tip = index_tip
                prev_pinky_tip = pinky_tip

                if speed_index > speed_pinky:
                    active_tip = index_tip
                    active_speed = speed_index
                else:
                    active_tip = pinky_tip
                    active_speed = speed_pinky

                cv.putText(debug_image,
                           f"SPD:{active_speed:.1f}",
                           (10, 180),
                           cv.FONT_HERSHEY_SIMPLEX,
                           0.6, (255, 255, 255), 1, cv.LINE_AA)

                # --- UPDATE GENERAL MOTION HISTORY FOR RUNTIME DYNAMIC MODEL ---
                if app_mode == 1:
                    # general mode: always track index fingertip
                    general_motion_history.append(index_tip)
                else:
                    # not in general mode -> push dummy
                    general_motion_history.append([0, 0])

                # J/Z training motion tracking (finger locked per label)
                if state == "TRACKING":
                    # Choose which fingertip to track based on label:
                    #   0 = J  -> pinky tip
                    #   1 = Z  -> index tip
                    if jz_label == 0:
                        track_point = pinky_tip
                        track_speed = speed_pinky
                    elif jz_label == 1:
                        track_point = index_tip
                        track_speed = speed_index
                    else:
                        # Safety: unknown label, abort tracking
                        track_point = None
                        track_speed = 0.0

                    if track_point is not None:
                        motion_path.append(track_point)
                        if len(motion_path) > max_path_len:
                            motion_path = motion_path[-max_path_len:]

                        # stillness check based on the tracked finger only
                        if track_speed < end_speed_thresh:
                            still_counter += 1
                        else:
                            still_counter = 0

                        print("state:", state,
                              "label:", jz_label,
                              "spd:", track_speed,
                              "still:", still_counter,
                              "len:", len(motion_path))

                        if still_counter >= still_frames:
                            if len(motion_path) >= min_path_len and jz_label is not None:
                                save_motion_sample(motion_path, label_id=jz_label)
                                print(f"Saved J/Z sample with label {jz_label}, length {len(motion_path)}")

                            # reset for next recording
                            state = "IDLE"
                            jz_label = None
                            motion_path = []
                            still_counter = 0
                    else:
                        # No valid track point → reset
                        state = "IDLE"
                        jz_label = None
                        motion_path = []
                        still_counter = 0

                # --- UPDATE POINT HISTORY FOR H-MODE (MOTION DATASETS) ---
                if mode == 2:
                    # Always use index fingertip for motion datasets
                    point_history.append(index_tip)
                    motion_count = min(motion_count + 1, history_length)
                else:
                    point_history.append([0, 0])
                    motion_count = 0

                # Conversion to relative coordinates / normalized coordinates
                pre_processed_landmark_list = pre_process_landmark(
                    landmark_list)
                pre_processed_point_history_list = pre_process_point_history(
                    debug_image, point_history)

                pre_processed_general_motion_list = pre_process_point_history(
                    debug_image, general_motion_history)

                # ========= SCHEDULED REPEATED CAPTURE =========
                if scheduled_captures > 0 and scheduled_class_id is not None:
                    now = time.time()
                    if next_capture_time == 0.0:
                        next_capture_time = now  # first capture immediately

                    if now >= next_capture_time:
                        # --- write current sample ---
                        if scheduled_app_mode == 0:
                            # ASL alphabet data
                            logging_csv(
                                scheduled_class_id,
                                scheduled_mode,
                                pre_processed_landmark_list,
                                pre_processed_point_history_list
                            )
                        else:
                            # General signs data (separate CSV)
                            logging_csv_general(
                                scheduled_class_id,
                                scheduled_mode,
                                pre_processed_landmark_list,
                                pre_processed_general_motion_list
                            )

                        print(f"[CAPTURE] class={scheduled_class_id}, "
                              f"mode={scheduled_mode}, remaining={scheduled_captures-1}")

                        scheduled_captures -= 1

                        # --- reset motion buffer for next sample ---
                        point_history.clear()
                        motion_count = 0

                        if scheduled_captures > 0:
                            next_capture_time = now + capture_interval_sec
                        else:
                            next_capture_time = 0.0
                            scheduled_class_id = None

                # ============================================
                #  HAND SIGN CLASSIFICATION BY APP MODE
                # ============================================
                hand_label = ""   # what we will draw in the bbox
                jz_accepted = None  # "J" or "Z" only on the frame it is accepted

                if app_mode == 0:
                    # -------- ASL ALPHABET MODE --------
                    # The letter model was trained with left hands mirrored into
                    # right hand form, so mirror a left hand here too. Only this
                    # input is mirrored; logging and the other models stay raw.
                    hand_sign_id, hand_sign_conf = keypoint_classifier.predict(
                        mirror_if_left(pre_processed_landmark_list,
                                       handedness.classification[0].label))

                    # --- STATIC LETTER PRIMING HISTORY ---
                    recent_hand_ids.append(hand_sign_id)

                    # ========== AUTO J/Z MOTION DETECTION WITH LOCKED LETTER/FINGER ==========
                    if auto_state == "IDLE":
                        # Decide which letter we are about to write based on recent static pose.
                        # Returns None when J/Z is switched off, so tracking never starts.
                        last_priming = jz_priming_letter(recent_hand_ids, jz_enabled)

                        # Map priming to letter + fingertip
                        if last_priming == 8:
                            # I position -> J, use pinky
                            auto_letter_mode = "J"
                            auto_current_tip = pinky_tip
                        elif last_priming == 3:
                            # D position -> Z, use index
                            auto_letter_mode = "Z"
                            auto_current_tip = index_tip
                        else:
                            auto_letter_mode = None
                            auto_current_tip = None

                        if auto_current_tip is not None:
                            if auto_prev_tip is not None:
                                auto_speed = point_dist(auto_current_tip, auto_prev_tip)
                            else:
                                auto_speed = 0.0
                            auto_prev_tip = auto_current_tip

                            # Start tracking only if we truly move
                            if auto_speed > auto_start_speed:
                                auto_state = "TRACKING"
                                auto_motion_path = [auto_current_tip]
                                auto_still_counter = 0
                        else:
                            auto_prev_tip = None

                    elif auto_state == "TRACKING":
                        # While tracking, IGNORE new priming – stay locked on one letter & finger
                        if auto_letter_mode == "J":
                            auto_current_tip = pinky_tip
                        elif auto_letter_mode == "Z":
                            auto_current_tip = index_tip
                        else:
                            auto_current_tip = None

                        if auto_current_tip is None:
                            # Lost finger → abort this motion
                            auto_state = "IDLE"
                            auto_letter_mode = None
                            auto_motion_path = []
                            auto_still_counter = 0
                            auto_prev_tip = None
                        else:
                            if auto_prev_tip is not None:
                                auto_speed = point_dist(auto_current_tip, auto_prev_tip)
                            else:
                                auto_speed = 0.0
                            auto_prev_tip = auto_current_tip

                            auto_motion_path.append(auto_current_tip)
                            if len(auto_motion_path) > auto_max_path_len:
                                auto_motion_path = auto_motion_path[-auto_max_path_len:]

                            if auto_speed < auto_end_speed:
                                auto_still_counter += 1
                            else:
                                auto_still_counter = 0

                            if (auto_still_counter >= auto_still_frames and
                                    len(auto_motion_path) >= auto_min_path_len):

                                feat = path_to_feature(auto_motion_path, target_len=32)
                                jz_id = jz_motion_classifier(feat)  # 0=J,1=Z,-1=unknown

                                # ===== GUARD: ONLY ACCEPT LETTER THAT MATCHES LOCKED MODE =====
                                if auto_letter_mode == "J" and jz_id == 0:
                                    jz_current_char = "J"
                                    jz_display_frames = 20
                                    jz_accepted = "J"
                                    print("AUTO J accepted (pinky path, primed by I)")
                                elif auto_letter_mode == "Z" and jz_id == 1:
                                    jz_current_char = "Z"
                                    jz_display_frames = 20
                                    jz_accepted = "Z"
                                    print("AUTO Z accepted (index path, primed by D)")
                                else:
                                    # Classifier says the *other* letter -> ignore
                                    print(f"AUTO J/Z rejected: mode={auto_letter_mode}, model={jz_id}")

                                # Reset after this motion
                                auto_state = "IDLE"
                                auto_letter_mode = None
                                auto_motion_path = []
                                auto_still_counter = 0
                                auto_prev_tip = None

                    else:
                        # Safety reset
                        auto_state = "IDLE"
                        auto_letter_mode = None
                        auto_motion_path = []
                        auto_still_counter = 0
                        auto_prev_tip = None

                    # ===== FEED THE WORD ASSEMBLY PIPELINE =====
                    pipe_frame = {
                        "t": time.monotonic(),
                        "hand": True,
                        "letter": keypoint_classifier_labels[hand_sign_id],
                        "conf": hand_sign_conf,
                        "lm_px": landmark_list,
                        "handedness": handedness.classification[0].label,
                    }
                    if jz_accepted:
                        pipe_frame["motion_letter"] = jz_accepted
                    for event in pipe.update(pipe_frame):
                        if event[0] == "sentence":
                            last_sentence = event[1]

                    # ===== LABEL FOR DISPLAY =====
                    # Quiet display: only show a letter the stabiliser holds,
                    # or a J/Z while it is displayed. No raw model guesses.
                    if jz_current_char:
                        hand_label = jz_current_char
                    elif pipe.stab.holding:
                        hand_label = pipe.stab.holding
                    else:
                        hand_label = ""

                else:
                    # -------- GENERAL SIGNS MODE --------

                    # 1) Static general sign (always runs)
                    static_id = general_keypoint_classifier(pre_processed_landmark_list)
                    static_label = general_keypoint_classifier_labels[static_id]

                    # 2) Dynamic general sign (Yes / Where) – guarded
                    motion_speed_thresh = 8.0  # tweak this if needed

                    dyn_id = -1
                    # Only run motion classifier when moving AND history is "full"
                    if (active_speed > motion_speed_thresh and
                            len(pre_processed_general_motion_list) == history_length * 2):

                        dyn_id = general_point_history_classifier(
                            pre_processed_general_motion_list
                        )
                        # GeneralPointHistoryClassifier should return -1 on low score

                    # Push current dyn_id (even if -1) into history for smoothing
                    general_dyn_id_history.append(dyn_id)

                    # --- Default label is always the static one ---
                    hand_label = static_label

                    if general_dyn_lock:
                        # While locked: keep showing the motion label
                        if 0 <= general_dyn_lock_label < len(general_point_history_classifier_labels):
                            hand_label = general_point_history_classifier_labels[general_dyn_lock_label]

                        general_dyn_lock_frames -= 1
                        if general_dyn_lock_frames <= 0:
                            # lock expired → go back to normal behaviour
                            general_dyn_lock = False
                            general_dyn_lock_label = -1
                    else:
                        # No lock active → check if motion label is strong & stable
                        valid_dyn_ids = [i for i in general_dyn_id_history if i >= 0]

                        if valid_dyn_ids:
                            most_id, count = Counter(valid_dyn_ids).most_common(1)[0]
                            # Require at least 3 occurrences in the last N frames
                            if count >= 3 and 0 <= most_id < len(general_point_history_classifier_labels):
                                # Accept this motion label and lock it for a while
                                hand_label = general_point_history_classifier_labels[most_id]
                                general_dyn_lock = True
                                general_dyn_lock_label = most_id
                                general_dyn_lock_frames = GENERAL_DYN_LOCK_HOLD

                    jz_current_char = ""  # no J/Z in this mode

                if app_mode == 0:
                    # letter mode: the stabiliser already holds, no extra label hold
                    stable_hand_label = hand_label
                else:
                    # ----- Apply label hold so predictions stay visible -----
                    stable_hand_label, last_label_change_time = apply_label_hold(
                        hand_label,
                        stable_hand_label,
                        last_label_change_time,
                        hold_sec=label_hold_sec
                    )

                # Drawing part
                debug_image = draw_bounding_rect(use_brect, debug_image, brect)
                debug_image = draw_landmarks(debug_image, landmark_list)
                debug_image = draw_info_text(
                    debug_image,
                    brect,
                    handedness,
                    stable_hand_label,
                )
        else:
            # NO HAND
            point_history.append([0, 0])
            general_motion_history.append([0, 0])
            # clear label when no hand
            stable_hand_label, last_label_change_time = apply_label_hold(
                "", stable_hand_label, last_label_change_time, hold_sec=0.0
            )

            # letter mode: the pipeline also needs no hand frames (pauses end words)
            if app_mode == 0:
                for event in pipe.update({"t": time.monotonic(), "hand": False}):
                    if event[0] == "sentence":
                        last_sentence = event[1]

            prev_index_tip = None
            prev_pinky_tip = None

            if state == "TRACKING":
                state = "IDLE"
                jz_label = None
                motion_path = []
                still_counter = 0

            auto_prev_tip = None
            if auto_state == "TRACKING":
                auto_state = "IDLE"
                auto_motion_path = []
                auto_still_counter = 0
            auto_letter_mode = None

            # Reset general motion guard when no hand
            general_dyn_id_history.append(-1)
            general_dyn_lock = False
            general_dyn_lock_label = -1
            general_dyn_lock_frames = 0

        # decrement display counter for J/Z overlay
        if jz_display_frames > 0:
            jz_display_frames -= 1
            if jz_display_frames == 0:
                jz_current_char = ""

        debug_image = draw_point_history(debug_image, point_history)
        debug_image = draw_info(debug_image, fps, mode,
                                current_class_id,
                                label_input_mode, label_buffer,
                                motion_count, history_length, app_mode,
                                scheduled_captures, next_capture_time)

        # Text bar with the words built so far (letter mode only)
        if app_mode == 0:
            bar_words, bar_buffer = pipe.display()
            debug_image = draw_text_bar(debug_image, bar_words, bar_buffer,
                                        last_sentence)

        # Screen reflection #############################################################
        cv.imshow('Hand Gesture Recognition', debug_image)

    cap.release()
    cv.destroyAllWindows()


def point_dist(p1, p2):
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    return (dx * dx + dy * dy) ** 0.5


# Resampling to fixed length
def resample_path(path, target_len=32):
    path = np.array(path, dtype=np.float32)
    T = len(path)
    if T == target_len:
        return path

    orig_idx = np.linspace(0, T - 1, num=T)
    new_idx = np.linspace(0, T - 1, num=target_len)

    x = np.interp(new_idx, orig_idx, path[:, 0])
    y = np.interp(new_idx, orig_idx, path[:, 1])

    return np.stack([x, y], axis=1)


def normalize_path(path):
    origin = path[0].copy()
    path = path - origin

    dists = np.sqrt(path[:, 0] ** 2 + path[:, 1] ** 2)
    max_dist = np.max(dists)
    if max_dist > 0:
        path = path / max_dist

    return path


def path_to_feature(path, target_len=32):
    path = resample_path(path, target_len=target_len)
    path = normalize_path(path)
    return path.flatten()


def save_motion_sample(path, label_id, csv_path='model/jz_motion_classifier/jz_motion.csv'):
    feat = path_to_feature(path, target_len=32)
    row = [label_id] + feat.tolist()
    with open(csv_path, 'a', encoding='utf-8-sig', newline="") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def select_mode(key, mode):
    number = -1
    if key == 110:  # n
        mode = 0
    return number, mode


def calc_bounding_rect(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]

    landmark_array = np.empty((0, 2), int)

    for _, landmark in enumerate(landmarks.landmark):
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)

        landmark_point = [np.array((landmark_x, landmark_y))]

        landmark_array = np.append(landmark_array, landmark_point, axis=0)

    x, y, w, h = cv.boundingRect(landmark_array)

    return [x, y, x + w, y + h]


def calc_landmark_list(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]

    landmark_point = []

    for _, landmark in enumerate(landmarks.landmark):
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)

        landmark_point.append([landmark_x, landmark_y])

    return landmark_point


def pre_process_landmark(landmark_list):
    temp_landmark_list = copy.deepcopy(landmark_list)

    base_x, base_y = 0, 0
    for index, landmark_point in enumerate(temp_landmark_list):
        if index == 0:
            base_x, base_y = landmark_point[0], landmark_point[1]

        temp_landmark_list[index][0] -= base_x
        temp_landmark_list[index][1] -= base_y

    temp_landmark_list = list(
        itertools.chain.from_iterable(temp_landmark_list))

    max_value = max(list(map(abs, temp_landmark_list))) or 1

    def normalize_(n):
        return n / max_value

    temp_landmark_list = list(map(normalize_, temp_landmark_list))

    return temp_landmark_list


def pre_process_point_history(image, point_history):
    image_width, image_height = image.shape[1], image.shape[0]

    temp_point_history = copy.deepcopy(point_history)

    base_x, base_y = 0, 0
    for index, point in enumerate(temp_point_history):
        if index == 0:
            base_x, base_y = point[0], point[1]

        temp_point_history[index][0] = (temp_point_history[index][0] -
                                        base_x) / image_width
        temp_point_history[index][1] = (temp_point_history[index][1] -
                                        base_y) / image_height

    temp_point_history = list(
        itertools.chain.from_iterable(temp_point_history))

    return temp_point_history


def logging_csv(class_id, mode, landmark_list, point_history_list):
    """Letter (ASL alphabet) data logging."""
    if class_id is None or class_id < 0:
        return
    if mode == 1:
        csv_path = 'model/keypoint_classifier/keypoint.csv'
        with open(csv_path, 'a', newline="") as f:
            writer = csv.writer(f)
            writer.writerow([class_id, *landmark_list])
    elif mode == 2:
        csv_path = 'model/point_history_classifier/point_history.csv'
        with open(csv_path, 'a', newline="") as f:
            writer = csv.writer(f)
            writer.writerow([class_id, *point_history_list])


def logging_csv_general(class_id, mode, landmark_list, point_history_list):
    """General-sign data logging to separate CSVs."""
    if class_id is None or class_id < 0:
        return
    if mode == 1:
        csv_path = 'model/general_keypoint_classifier/general_keypoint.csv'
        with open(csv_path, 'a', newline="") as f:
            writer = csv.writer(f)
            writer.writerow([class_id, *landmark_list])
    elif mode == 2:
        csv_path = 'model/general_point_history_classifier/general_point_history.csv'
        with open(csv_path, 'a', newline="") as f:
            writer = csv.writer(f)
            writer.writerow([class_id, *point_history_list])


def draw_landmarks(image, landmark_point):
    if len(landmark_point) > 0:
        # (unchanged drawing code)
        cv.line(image, tuple(landmark_point[2]), tuple(landmark_point[3]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[2]), tuple(landmark_point[3]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[3]), tuple(landmark_point[4]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[3]), tuple(landmark_point[4]),
                (255, 255, 255), 2)

        cv.line(image, tuple(landmark_point[5]), tuple(landmark_point[6]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[5]), tuple(landmark_point[6]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[6]), tuple(landmark_point[7]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[6]), tuple(landmark_point[7]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[7]), tuple(landmark_point[8]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[7]), tuple(landmark_point[8]),
                (255, 255, 255), 2)

        cv.line(image, tuple(landmark_point[9]), tuple(landmark_point[10]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[9]), tuple(landmark_point[10]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[10]), tuple(landmark_point[11]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[10]), tuple(landmark_point[11]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[11]), tuple(landmark_point[12]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[11]), tuple(landmark_point[12]),
                (255, 255, 255), 2)

        cv.line(image, tuple(landmark_point[13]), tuple(landmark_point[14]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[13]), tuple(landmark_point[14]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[14]), tuple(landmark_point[15]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[14]), tuple(landmark_point[15]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[15]), tuple(landmark_point[16]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[15]), tuple(landmark_point[16]),
                (255, 255, 255), 2)

        cv.line(image, tuple(landmark_point[17]), tuple(landmark_point[18]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[17]), tuple(landmark_point[18]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[18]), tuple(landmark_point[19]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[18]), tuple(landmark_point[19]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[19]), tuple(landmark_point[20]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[19]), tuple(landmark_point[20]),
                (255, 255, 255), 2)

        cv.line(image, tuple(landmark_point[0]), tuple(landmark_point[1]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[0]), tuple(landmark_point[1]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[1]), tuple(landmark_point[2]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[1]), tuple(landmark_point[2]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[2]), tuple(landmark_point[5]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[2]), tuple(landmark_point[5]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[5]), tuple(landmark_point[9]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[5]), tuple(landmark_point[9]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[9]), tuple(landmark_point[13]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[9]), tuple(landmark_point[13]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[13]), tuple(landmark_point[17]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[13]), tuple(landmark_point[17]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[17]), tuple(landmark_point[0]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[17]), tuple(landmark_point[0]),
                (255, 255, 255), 2)

    for index, landmark in enumerate(landmark_point):
        r = 5
        if index in (4, 8, 12, 16, 20):
            r = 8
        cv.circle(image, (landmark[0], landmark[1]), r, (255, 255, 255), -1)
        cv.circle(image, (landmark[0], landmark[1]), r, (0, 0, 0), 1)

    return image


def draw_bounding_rect(use_brect, image, brect):
    if use_brect:
        cv.rectangle(image, (brect[0], brect[1]), (brect[2], brect[3]),
                     (0, 0, 0), 1)
    return image


def draw_info_text(image, brect, handedness, hand_sign_text):
    cv.rectangle(image, (brect[0], brect[1]), (brect[2], brect[1] - 22),
                 (0, 0, 0), -1)

    info_text = handedness.classification[0].label[0:]
    if hand_sign_text != "":
        info_text = info_text + ':' + hand_sign_text
    cv.putText(image, info_text, (brect[0] + 5, brect[1] - 4),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv.LINE_AA)

    return image


def draw_point_history(image, point_history):
    for index, point in enumerate(point_history):
        if point[0] != 0 and point[1] != 0:
            cv.circle(image, (point[0], point[1]), 1 + int(index / 2),
                      (152, 251, 152), 2)
    return image


def show_class_id_window(label_buffer):
    canvas = np.zeros((80, 300, 3), dtype=np.uint8)
    text = "Class ID: " + (label_buffer if label_buffer else "_")
    cv.putText(canvas, text, (10, 50),
               cv.FONT_HERSHEY_SIMPLEX, 0.8,
               (255, 255, 255), 1, cv.LINE_AA)
    cv.imshow("Class ID", canvas)


def show_settings_window(current_value, buffer_text):
    """Popup for capture repeat settings."""
    canvas = np.zeros((120, 420, 3), dtype=np.uint8)
    cv.putText(canvas, "Capture settings", (10, 30),
               cv.FONT_HERSHEY_SIMPLEX, 0.8,
               (255, 255, 255), 1, cv.LINE_AA)
    cv.putText(canvas, f"Current repeats: {current_value}", (10, 60),
               cv.FONT_HERSHEY_SIMPLEX, 0.7,
               (200, 200, 200), 1, cv.LINE_AA)
    line = "New repeats: " + (buffer_text if buffer_text else "_")
    cv.putText(canvas, line, (10, 90),
               cv.FONT_HERSHEY_SIMPLEX, 0.7,
               (255, 255, 255), 1, cv.LINE_AA)
    cv.imshow("Capture Settings", canvas)


def show_mode_menu(current_mode):
    canvas = np.zeros((140, 420, 3), dtype=np.uint8)

    lines = [
        "Select model (press key):",
        "[1] ASL Alphabet" + ("  <==" if current_mode == 0 else ""),
        "[2] General Signs" + ("  <==" if current_mode == 1 else ""),
        "[Q] Close menu"
    ]
    for i, line in enumerate(lines):
        cv.putText(canvas, line, (10, 30 + i * 30),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7,
                   (255, 255, 255), 1, cv.LINE_AA)

    cv.imshow("Model Menu", canvas)


def draw_info(image, fps, mode, class_id, label_input_mode=False,
              label_buffer="", motion_count=None, history_length=16,
              app_mode=0, scheduled_captures=0, next_capture_time=0.0):
    cv.putText(image, "FPS:" + str(fps), (10, 30), cv.FONT_HERSHEY_SIMPLEX,
               1.0, (0, 0, 0), 4, cv.LINE_AA)
    cv.putText(image, "FPS:" + str(fps), (10, 30), cv.FONT_HERSHEY_SIMPLEX,
               1.0, (255, 255, 255), 2, cv.LINE_AA)
    model_names = ["ASL Alphabet", "General Signs"]
    cv.putText(image, "MODEL:" + model_names[app_mode], (10, 50),
               cv.FONT_HERSHEY_SIMPLEX, 0.6,
               (255, 255, 255), 1, cv.LINE_AA)

    mode_string = ['Logging Key Point', 'Logging Point History']
    if 1 <= mode <= 2:
        cv.putText(image, "MODE:" + mode_string[mode - 1], (10, 90),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                   cv.LINE_AA)
        if class_id is not None:
            cv.putText(image, "NUM:" + str(class_id), (10, 110),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                       cv.LINE_AA)
    if mode == 2 and motion_count is not None:
        text = f"HIST: {motion_count}/{history_length}"
        cv.putText(image, text, (10, 150),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                   cv.LINE_AA)
    if label_input_mode:
        txt = "INPUT CLASS ID: " + (label_buffer if label_buffer else "_")
        cv.putText(image, txt, (10, 130),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                   cv.LINE_AA)

    # --- Capture countdown display ---
    # Only show if we still have scheduled captures
    if scheduled_captures > 0 and next_capture_time > 0.0:
        remaining = max(0.0, next_capture_time - time.time())
        txt = f"NEXT CAPTURE: {remaining:4.1f}s | LEFT: {scheduled_captures}"
        cv.putText(image, txt, (10, 210),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6,
                   (255, 255, 255), 1, cv.LINE_AA)
    return image


def apply_label_hold(new_label, current_label, last_change_time, hold_sec=1.5):
    """
    Keep current_label for at least hold_sec seconds before switching to new_label.
    If new_label == "", we just clear it immediately.
    """
    now = time.time()

    # No prediction -> clear
    if not new_label:
        return "", last_change_time

    # Same as current -> nothing to do
    if new_label == current_label:
        return current_label, last_change_time

    # Different label: only switch if we have held long enough or nothing yet
    if current_label == "" or (now - last_change_time) >= hold_sec:
        return new_label, now
    else:
        return current_label, last_change_time


if __name__ == '__main__':
    main()
