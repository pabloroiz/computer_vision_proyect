<a href="https://x.com/nearcyan/status/1706914605262684394">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/lab-project-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/lab-project-light.png">
    <img alt="Lab Session Image" src="assets/lab-project-light.png">
  </picture>
</a>

**Welcome to the Lab Project of Computer *Vision I* at Comillas ICAI**.  
This repository contains the final project developed for the course, focused on real-time color and shape detection, visual security, and hand tracking using OpenCV.

---

## Project Overview

This project implements a real-time computer vision system that combines color segmentation, geometric shape classification, a visual security system based on pattern sequences, and hand tracking using CamShift. The system operates on a live camera feed and switches automatically between security and tracking modes.

---

## Project Structure

.
├── assets
    └── ...
├── template
    └── ...
├── data
│   └── calibration
│       ├── 001.jpg
│       ├── 002.jpg
│       ├── 003.jpg
│       ├── 004.jpg
│       ├── 005.jpg
│       ├── 006.jpg
│       ├── 007.jpg
│       ├── 008.jpg
│       └── 009.jpg
├── src
│   ├── calibrate.py
│   ├── main.py
│   ├── seguridad.py
│   └── tracker.py
├── demo_vision.mp4
├── Informe_Proyecto_Final_Vision.pdf
├── Lab_Project.pdf
├── Vision.drawio
└── README.md

---


## Main Features

- Color segmentation in HSV space (GREEN, BLUE, YELLOW, RED)
- Geometric shape classification (TRIANGLE, SQUARE, RECTANGLE, CIRCLE)
- Morphological operations for noise removal
- Security mode based on color + shape sequences with temporal stability
- Hand tracking using CamShift after successful authentication
- Real-time visualization with system state feedback

---

## Security Pattern

The correct access sequence is:
1. TRIANGLE GREEN
2. SQUARE RED
3. RECTANGLE YELLOW
4. CIRCLE BLUE

Each pattern must remain stable for a predefined number of frames to be accepted.

---

## Morse Code Interaction

After the security mode is unlocked, the system enables a simple **Morse code interaction** using hand detection.

- **Dot (·)**: hand detected for a short time  
- **Dash (–)**: hand detected for a longer time  

The classification is based on the **number of consecutive frames** in which the hand is detected, allowing robust temporal interpretation using only vision.

---

## Execution

Run the application:
python main.py

Press q or ESC to exit.

---

<h2 align="center" style="margin-bottom: 0px;">Here we go: Lab Project!</h2>
<p align="center">
  <img src="https://i.giphy.com/media/3orif60PUpLFuG4Sru/giphy.gif" width="300" style="margin-bottom: 0px;" />
</p>
<h3 align="center" style="margin-top: 0px;">Hint: Don't be like Homer</h3>
