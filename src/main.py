import cv2
import numpy as np
from typing import Dict, Tuple, List
from seguridad import *
from tracker import *
import time


# ===============================
# Camera calibration parameters
# ===============================

INTRINSICS = np.array([
    [959.22570921, 0.0, 658.65906918],
    [0.0, 983.62314541, 428.03318876],
    [0.0, 0.0, 1.0]
], dtype=np.float32)

DIST_COEFFS = np.array([
    -0.21447996,
     1.03154416,
     0.00384366,
    -0.00718473,
    -1.62975804
    ], dtype=np.float32)



# =========================================================
# MAIN 
# =========================================================

def main(camera_index=0, width=1280, height=720):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Could not open the camera (index {camera_index}).")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    window_name = "Live Camera - press 'q' to quit"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)


    # Camera calibration parameters
    INTRINSICS = np.array([
        [959.22570921, 0.0, 658.65906918],
        [0.0, 983.62314541, 428.03318876],
        [0.0, 0.0, 1.0]
    ], dtype=np.float32)

    DIST_COEFFS = np.array([
        -0.21447996,
        1.03154416,
        0.00384366,
        -0.00718473,
        -1.62975804
        ], dtype=np.float32)

    # Security variables
    pattern_sequence = []
    last_pattern = None
    stable_counter = 0

    STABLE_FRAMES = 15
    MAX_SEQUENCE = 4

    CORRECT_PATTERN = [
        "TRIANGLE GREEN",
        "SQUARE RED",
        "RECTANGLE YELLOW",
        "CIRCLE BLUE"
    ]

    security_unlocked = False


    # Tracker variables
    hand_track_window = None
    hand_roi_hist = None
    tracker_initialized = False

    # Morse variables
    hand_present = False
    prev_hand_present = False

    signal_frames = 0
    silence_frames = 0

    morse_sequence = []

    DOT_FRAMES = 30     # point
    LETTER_GAP = 150      # end of sequence

    MORSE_VOWELS = {
    ".-": "A",
    ".": "E",
    "..": "I",
    "---": "O",
    "..-": "U"
    }


    try:
        prev_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            frame = cv2.undistort(frame, INTRINSICS, DIST_COEFFS)

            if not security_unlocked:
                # ==============================================
                # SECURITY 
                # ==============================================
                frame, detections = detect_color_shape(frame)

                cv2.putText(frame, "SECURITY MODE", (30, 40),cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 2)

                # Current pattern selection
                if len(detections) > 0:
                    color_name, shape_name, _, _ = detections[0]
                    current_pattern = f"{shape_name} {color_name}"
                else:
                    current_pattern = None

                # Temporal stability
                if current_pattern == last_pattern and current_pattern is not None:
                    stable_counter += 1
                else:
                    stable_counter = 0
                    last_pattern = current_pattern

                # Add pattern to the sequence
                if stable_counter == STABLE_FRAMES:
                    # Avoid consecutive duplicates
                    if len(pattern_sequence) == 0 or pattern_sequence[-1] != current_pattern:
                        expected_pattern = CORRECT_PATTERN[len(pattern_sequence)]

                        if current_pattern == expected_pattern:
                            pattern_sequence.append(current_pattern)
                            print("Secuencia actual:", pattern_sequence)

                        else:
                            print("Patrón incorrecto:", current_pattern)
                            print("Se esperaba:", expected_pattern)
                            print("Reiniciando secuencia")
                            pattern_sequence = []
                            last_pattern = None

                    stable_counter = 0

                if len(pattern_sequence) == MAX_SEQUENCE:
                    print("CLAVE CORRECTA. ACCESO CONCEDIDO")
                    security_unlocked = True
                    pattern_sequence = []
                    last_pattern = None
                    stable_counter = 0

            else:
                # ==============================================
                # HAND TRACKER
                # ==============================================
                cv2.putText(frame,"TRACKING MODE", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

                if not tracker_initialized:
                    result = init_hand_tracker(frame)

                    if result[0] is not None:
                        hand_track_window, hand_roi_hist = result
                        tracker_initialized = True

                else:
                    frame, hand_track_window, back_proj  = track_hand(frame, hand_track_window, hand_roi_hist)

                    hand_present = is_hand_present(back_proj, hand_track_window)

                    # if (signal_frames + silence_frames) % 10 == 0:
                    #     state = "HAND ON" if hand_present else "HAND OFF"
                    #     print(f"[DEBUG] {state} | signal_frames={signal_frames} | silence_frames={silence_frames}")

                    # =========================
                    # MORSE LOGIC
                    # =========================

                    if hand_present:
                        signal_frames += 1
                        silence_frames = 0
                    else:
                        if prev_hand_present:
                            if signal_frames < DOT_FRAMES:
                                morse_sequence.append(".")
                                print("PUNTO")
                            else:
                                morse_sequence.append("-")
                                print("RAYA")

                            signal_frames = 0

                        silence_frames += 1

                        if silence_frames == LETTER_GAP and len(morse_sequence) > 0:
                            morse_str = "".join(morse_sequence)
                            print("SECUENCIA MORSE:", morse_str)

                            if morse_str in MORSE_VOWELS:
                                print("VOCAL DETECTADA:", MORSE_VOWELS[morse_str])
                            else:
                                print("NO ES VOCAL")

                            morse_sequence = []


                    prev_hand_present = hand_present

            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time)
            prev_time = curr_time

            cv2.putText(frame,f"FPS: {fps:.1f}",(30, 70),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0, 255, 0), 2)

            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main(camera_index=0, width=1280, height=720)