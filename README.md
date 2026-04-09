# FLAME Face Animation System

This project implements a real-time 3D facial expression animation system using the **FLAME** parametric face model and **MediaPipe** face tracking.

## Overview

The system captures facial expressions from a webcam or image sequence, extracts 52 blendshapes using MediaPipe, maps them to FLAME expression coefficients, and renders a 3D mesh in real-time.

### Key Features
- **Real-time Tracking**: Uses MediaPipe Face Landmarker for high-fidelity facial tracking.
- **Parametric Animation**: Leverages the FLAME model for realistic 3D face deformations.
- **Demo Mode**: Automatically falls back to a simulated animation if no webcam is detected.
- **Export Capabilities**: Saves animations as MP4 videos and 3D models as GLB files.

## System Architecture

1.  **Webcam/Input**: Captures video frames.
2.  **MediaPipe**: Extracts 52 blendshape scores (e.g., `mouthOpen`, `eyeBlink`).
3.  **Mapping**: Translates MediaPipe scores to FLAME expression parameters.
4.  **FLAME Model**: Generates a 3D mesh based on shape and expression coefficients.
5.  **Renderer**: Visualizes the 3D mesh using PyVista and saves the output.

## Installation

### 1. Prerequisites
- Python 3.9 - 3.11
- FFmpeg (for video saving)

### 2. Install Dependencies
```bash
pip install torch torchvision mediapipe opencv-python-headless pyvista trimesh pyrender imageio imageio-ffmpeg tqdm
```

### 3. Setup Models
Ensure the MediaPipe task file is placed in `models/flame/`:
- `models/flame/face_landmarker.task`

## Usage

Run the main application:
```bash
python main.py
```

If a webcam is available, it will start real-time tracking. Otherwise, it will run a demo animation and save the results to the `output/` directory.

## Output
- `output/demo_animation.mp4`: A video of the animated 3D face.
- `output/demo_face_model.glb`: A 3D model of the final expression.

---
*Developed for Ribit 2.0 Project*
