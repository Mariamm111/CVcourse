# CVcourse
A collection of the projects I have made for the computer vision course

# TIER 1: SmartScan – Automatic Document & ID Scanner

## Overview
SmartScan is a Python-based document scanning project developed using OpenCV. It transforms angled photographs of documents into flat, readable digital scans using computer vision and image processing techniques.

## Features
- Grayscale conversion and image preprocessing.
- Canny edge detection with adjustable thresholds.
- Automatic document contour and corner detection.
- Perspective correction using homography and `warpPerspective`.
- Three scanning modes:
  - **Classic Scan:** Black-and-white enhancement.
  - **Color Scan:** Contrast enhancement while preserving colors.
  - **Study Notes Mode:** Preserves colors and annotations.
- Export scanned documents as PDF files.

## Technologies Used
- Python
- OpenCV
- NumPy
- Matplotlib
- Pillow (PIL)
- Google Colab

## How to Run
1. Open the notebook in Google Colab.
2. Place the input image (`img1`) in the `/content/` directory.
3. Update the image filename or path if necessary.
4. Run all notebook cells in order.
5. Adjust Canny edge detection thresholds if needed.
6. Select a scanning mode.
7. Export the final scanned document as a PDF.

## Objective
To provide an accessible document digitization solution for students and educational institutions by reducing perspective distortion and improving document readability.

# TIER 1: SmartScan – Automated Bubble-Sheet Exam Grader

SmartScan is a computer vision-based application that automatically reads and grades multiple-choice answer sheets using image processing techniques.

## Features
- Detects 100 questions with 5 answer choices (A–E).
- Identifies selected, blank, multiple, and ambiguous answers.
- Calculates student scores and percentages.
- Generates annotated answer sheets with color-coded results.
- Exports grading reports as CSV files.

## Technologies Used
- Python
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Google Colab

## How to Run
1. Open the notebook in Google Colab.
2. Upload the answer-sheet image.
3. Configure the answer key and student ID.
4. Run the notebook cells in order.
5. View the results and download the generated reports.

## Note
Bubble coordinates are calibrated to a specific answer-sheet layout. An instructor-provided answer key is required for actual grading.

# TIER 1: Egyptian Currency Coin Counter & Sorter

A classical computer vision pipeline in Python & OpenCV that detects, classifies, and totals scattered Egyptian coins from a single overhead photograph—combining geometric circle detection, automatic bi-metallic scale calibration, and 2D feature-space classification.

---

## ✨ Key Features

- **Automatic Bi-Metallic Scale Calibration:** Identifies the bi-metallic signature of a **1 EGP** coin (high-saturation brass core surrounded by a low-saturation silver rim) to dynamically calibrate pixel-to-millimeter ratios without needing an external ruler.
- **Ambient Lighting Normalization:** Samples background corners in HSV color space to remove warm indoor lighting casts before measuring metallic saturation.
- **2D Feature-Space Classification:** Resolves size overlaps (such as the ~23 mm **50 PT** brass coin vs. the ~23 mm **10 PT** silver coin) using normalized Euclidean distance across `(Calibrated Diameter, Metallic Saturation)` with softmax confidence scoring.
- **Diagnostic Dashboard:** Outputs an annotated image with confidence tags alongside a live 2D feature-space scatter plot showing how each coin clusters around its denomination prototype.

---

## 🛠️ Computer Vision Pipeline

```text
Overhead Image ──▶ Grayscale + Gaussian Blur ──▶ HoughCircles Detection
                                                          │
Total Value & ◀── 2D Prototype Classifier ◀── Bi-Metallic Calibration +
Diagnostics        (Diameter + HSV Sat)        Background Normalization
```

### Supported Denominations

| Denomination | Physical Diameter | Material / Color Profile | Value (EGP) |
| :--- | :---: | :--- | :---: |
| **1 EGP** | 25.0 mm | Bi-metallic (Brass center, silver ring) | 1.00 |
| **50 PT** | 23.0 mm | Brass / Gold-toned | 0.50 |
| **10 PT** | 23.0 mm | Silver / Nickel-toned (vintage) | 0.10 |
| **25 PT** | 21.0 mm | Silver / Nickel-toned | 0.25 |

---

## 🚀 Quick Start (Google Colab)

1. Open the notebook in **Google Colab**.
2. Upload an overhead photo of coins on a plain background (`coins.jpg` or via the interactive upload cell).
3. Run all cells sequentially to view the detected circles, confidence breakdown, and total EGP value.

### Dependencies
```bash
pip install opencv-python numpy matplotlib ipywidgets
```

---

## 📸 Best Practices for Input Photos

- Capture from directly overhead (90° angle) to minimize perspective distortion.
- Leave a small gap between coins so adjacent edges do not merge during `HoughCircles` detection.
- Include at least one **1 EGP** coin in the frame for automatic millimeter scale calibration.

---

## 🔮 Future Improvements

- Add **ArUco marker calibration** so photos without a 1 EGP coin still retain exact millimeter scaling.
- Implement **watershed segmentation** to separate touching or overlapping coins.


# TIER 2: Smart Parking Occupancy Counter

A classical computer vision pipeline that monitors marked parking bays from a single fixed elevated camera, classifies each bay as **Empty** or **Occupied** over time, and logs full-day parking utilization metrics without relying on deep learning object detectors.

---

## Overview

Urban and campus parking lots frequently rely on expensive in-ground magnetic loops or overhead ultrasonic sensors per stall. This project replaces per-stall hardware with a single fixed-view camera and a lightweight 4-stage classical computer vision pipeline:

1. **One-Time Camera & Bay ROI Calibration:** Defines inward-padded Regions of Interest (ROIs) for each parking stall and learns a per-bay empty asphalt edge baseline from early-morning frames.
2. **Dual-Signal Feature Extraction (MOG2 + Canny Edge Delta):** Combines slow-adapting MOG2 foreground segmentation with per-bay Canny edge density deltas to detect both newly arriving vehicles and cars parked since before recording began.
3. **Per-Bay Occupancy Classification:** Fuses foreground ratio and edge-density delta thresholds to classify each stall independently.
4. **Temporal Smoothing:** Applies a 3-frame strict majority-vote sliding window per bay to eliminate single-frame false alarms caused by passing pedestrians, cloud shadows, or lighting flicker.

---

## Dataset

* **Source:** [PKLot Dataset](https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset) (`ammarnassanalhajali/pklot-dataset` via `kagglehub`)
* **Camera View Evaluated:** `Camera_2` (UFPR05 lot — 40 marked parking bays, 640×640 resolution)
* **Sequence Tested:** `2013-02-22` (154 chronological frames captured at 5-minute intervals from `06:05` to `18:55`, totaling **6,160 bay-frame evaluations**)

---

## Pipeline Architecture & Engineering Iterations

### V1 Baseline
* **Method:** Global Canny edge threshold (`edge_ratio > 0.085`) + standard MOG2 background subtraction (`history=60`, default learning rate) + 3-frame smoothing.
* **Limitations Identified:**
  * Painted stall markings, curbs, and cracks inside specific ROIs caused false positives when empty (`Empty F1 = 0.65`).
  * Standard MOG2 absorbed stationary cars into the background model after ~30 minutes, causing false negatives during peak morning hours.

### V2 Calibrated Pipeline (Final)
* **Per-Bay Edge Baseline Subtraction:** Computes each bay's static empty-asphalt edge density during the first 3 morning frames (`06:05–06:15`) and triggers occupancy on relative edge increase (`edge_delta > 0.045`).
* **Slow-Adapting Background Model:** Increases background history (`history=300`) with a low learning rate (`learningRate=0.001`) after warm-up so parked cars remain foreground throughout the workday while gradual sun-angle shifts are absorbed.
* **Strict Majority Temporal Filter:** Requires `> 50%` agreement across a 3-frame `deque` window before flipping a bay's state.

---

## Experimental Results (`2013-02-22`, 40 Bays × 154 Frames)

| Pipeline Version | Overall Accuracy | Macro F1 | Empty F1 | Occupied F1 |
| :--- | :---: | :---: | :---: | :---: |
| **V1 Baseline** (Global Thresholds) | 85.57% | 0.78 | 0.65 | 0.91 |
| **V2 Calibrated** (Per-Bay Baseline + Slow MOG2) | **96.10%** | **0.94** | **0.90** | **0.98** |

### V2 Classification Report
```text
              precision    recall  f1-score   support

   Empty (0)       0.90      0.91      0.90      1237
Occupied (1)       0.98      0.97      0.98      4923

    accuracy                           0.96      6160
   macro avg       0.94      0.94      0.94      6160
weighted avg       0.96      0.96      0.96      6160
