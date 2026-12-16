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
