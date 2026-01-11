import cv2
import numpy as np
from typing import Dict, Tuple, List

# =========================================================
# Hand tracker initialization
# =========================================================

def init_hand_tracker(frame: np.ndarray):
    x, y, w, h = cv2.selectROI("Select hand (press ENTER)",frame,fromCenter=False,showCrosshair=True)

    cv2.destroyWindow("Select hand (press ENTER)")

    if w == 0 or h == 0:
        return None, None

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    roi = hsv[y:y+h, x:x+w]

    roi_hist = cv2.calcHist([roi], [0], None, [180], [0, 180])
    cv2.normalize(roi_hist, roi_hist, 0, 255, cv2.NORM_MINMAX)

    track_window = (x, y, w, h)
    return track_window, roi_hist


# =========================================================
# Hand tracking (CamShift)
# =========================================================

def track_hand(frame: np.ndarray, track_window, roi_hist):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    back_proj = cv2.calcBackProject([hsv], [0], roi_hist, [0, 180], scale=1)

    term_crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1)

    _, s, _ = cv2.split(hsv)
    _, sat_mask = cv2.threshold(s, 50, 255, cv2.THRESH_BINARY)
    back_proj = cv2.bitwise_and(back_proj, back_proj, mask=sat_mask)

    ret, track_window = cv2.CamShift(back_proj, track_window, term_crit)

    pts = cv2.boxPoints(ret)
    pts = np.intp(pts)

    cv2.polylines(frame, [pts], True, (255, 0, 0), 2)

    return frame, track_window, back_proj


# =========================================================
# Hand presence validation (CamShift refinement)
# =========================================================

def is_hand_present(back_proj: np.ndarray,track_window,pixel_threshold: int = 70,ratio_threshold: float = 0.50,min_area: int = 2500) -> bool:
    x, y, w, h = track_window

    if w <= 0 or h <= 0:
        return False

    if w * h < min_area:
        return False

    roi_bp = back_proj[y:y+h, x:x+w]

    if roi_bp.size == 0:
        return False

    strong_pixels = roi_bp > pixel_threshold
    strong_ratio = np.sum(strong_pixels) / roi_bp.size

    return strong_ratio > ratio_threshold