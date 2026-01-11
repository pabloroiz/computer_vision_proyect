import cv2
import numpy as np
from typing import Dict, Tuple, List

# =========================================================
# Color segmentation (HSV)
# =========================================================
def build_color_masks(hsv: np.ndarray) -> Dict[str, np.ndarray]:
    mask_green = cv2.inRange(hsv, (40, 70, 70), (80, 255, 255))
    mask_blue = cv2.inRange(hsv, (100, 120, 70), (140, 255, 255))
    mask_yellow = cv2.inRange(hsv, (20, 120, 120), (35, 255, 255))

    mask_red_1 = cv2.inRange(hsv, (0, 120, 70), (10, 255, 255))
    mask_red_2 = cv2.inRange(hsv, (170, 120, 70), (180, 255, 255))
    mask_red = cv2.bitwise_or(mask_red_1, mask_red_2)

    return {
        "GREEN": mask_green,
        "BLUE": mask_blue,
        "YELLOW": mask_yellow,
        "RED": mask_red
    }


# =========================================================
# Morphological cleaning
# =========================================================
def clean_mask(mask: np.ndarray, ksize: int = 5) -> np.ndarray:
    kernel = np.ones((ksize, ksize), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


# =========================================================
# Geometric classification using contours
# =========================================================

def classify_shape_from_contour(contour: np.ndarray) -> Tuple[str, int]:
    area = cv2.contourArea(contour)
    peri = cv2.arcLength(contour, True)

    if peri == 0:
        return "UNKNOWN", 0

    circularity = 4 * np.pi * area / (peri * peri)

    approx = cv2.approxPolyDP(contour, 0.05 * peri, True)
    num_vertices = len(approx)

    # --- CIRCLE FIRST ---
    if circularity > 0.80:
        return "CIRCLE", num_vertices

    # --- POLYGONS ---
    if num_vertices == 3:
        return "TRIANGLE", num_vertices

    if num_vertices == 4:
        x, y, w, h = cv2.boundingRect(approx)
        ratio = w / float(h)
        if 0.9 < ratio < 1.1:
            return "SQUARE", num_vertices
        return "RECTANGLE", num_vertices

    return "UNKNOWN", num_vertices


# =========================================================
# Color and shape detector
# =========================================================

def detect_color_shape(frame: np.ndarray):
    detections = []
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    masks = build_color_masks(hsv)

    for color_name, mask in masks.items():
        mask = clean_mask(mask)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            continue

        contour = max(contours, key=cv2.contourArea)

        if cv2.contourArea(contour) < 2000:
            continue

        shape_name, num_vertices = classify_shape_from_contour(contour)
        x, y, w, h = cv2.boundingRect(contour)


        detections.append((color_name, shape_name, num_vertices, (x, y, w, h)))

    return frame, detections