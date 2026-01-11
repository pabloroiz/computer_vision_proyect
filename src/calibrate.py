import os
import copy
from typing import List
import cv2
import numpy as np


# ============================================================
# Cargar imágenes
# ============================================================

def load_images(filenames: List) -> List:
    return [cv2.imread(filename) for filename in filenames]


imgs_path = [os.path.join("data/calibration/", f) for f in os.listdir("data/calibration/")]
imgs = load_images(imgs_path)


# ============================================================
# Detección de esquinas
# ============================================================

pattern_size = (7,7) 

corners = [cv2.findChessboardCorners(img, pattern_size) for img in imgs]

# ============================================================
# Dibujar esquinas detectadas
# ============================================================

imgs_copy = copy.deepcopy(imgs)

for i, (img, cor) in enumerate(zip(imgs_copy, corners)):
    if cor[0]:
        cv2.drawChessboardCorners(img, pattern_size, cor[1], True)


def show_image(img: np.array, img_name: str = "Image"):
    cv2.imshow(img_name, img)
    cv2.waitKey()
    cv2.destroyAllWindows()

for i, img in enumerate(imgs_copy):
    show_image(img, f"Image {i}")


# ============================================================
# Puntos 3D del tablero
# ============================================================

def get_chessboard_points(chessboard_shape, dx, dy):
    cols, rows = chessboard_shape

    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)

    objp[:, 0] *= dx
    objp[:, 1] *= dy

    return objp.reshape(-1, 1, 3)


chessboard_shape = (7,7)
dx = 19 
dy = 19 

chessboard_points = get_chessboard_points(chessboard_shape, dx, dy)


# ============================================================
# Calibración de la cámara
# ============================================================

valid_corners = [cor[1] for cor in corners if cor[0]]
valid_corners = np.asarray(valid_corners, dtype=np.float32)

object_points = [chessboard_points for _ in range(len(valid_corners))]

h, w = imgs[0].shape[:2]
image_size = (w, h)

rms, intrinsics, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(object_points,list(valid_corners),image_size,None,None)

extrinsics = list(map(lambda rvec, tvec: np.hstack((cv2.Rodrigues(rvec)[0], tvec)),rvecs,tvecs))

print("Intrinsics:\n", intrinsics)
print("Distortion coefficients:\n", dist_coeffs)
print("Root mean squared reprojection error:\n", rms)
