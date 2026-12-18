# CVcourse
A collection of the projects I have made for the computer vision course

# TIER 1: PRJ1 SmartScan – Automatic Document & ID Scanner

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

# TIER 1: PRJ2 SmartScan – Automated Bubble-Sheet Exam Grader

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

# TIER 1: PRJ3 Egyptian Currency Coin Counter & Sorter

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


# TIER 2: PRJ4 Smart Parking Occupancy Counter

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
```
# TIER 2: PRJ5 Photogrammetric Fruit & Produce Sizer

A computer vision pipeline for real-world agricultural sizing and quality grading from a single calibrated top-down photograph. Built with OpenCV and NumPy, this tool segments produce against variable lighting, corrects for 3D spherical parallax bias, extracts metric dimensions (mm and $\text{cm}^2$), and classifies ripeness and surface defects via HSV color profiling.

---

## 🎯 Problem & Motivation
Manual sizing and visual grading in post-harvest sorting are slow, subjective, and labor-intensive. Standard 2D planar photogrammetry can estimate the size of flat produce (e.g., dates, leafy greens) directly against a reference plane, but introduces systematic overestimation on spherical fruit (e.g., apples, plums, tomatoes) because the fruit's equator sits closer to the camera lens than the ground reference plane. 

This project solves both **shadow-robust segmentation** and **3D pinhole parallax correction** in a lightweight, reproducible Python pipeline.

---

## ⚙️ Pipeline Architecture

1. **Color-Space Shadow Suppression & Hybrid Segmentation**
   * Converts RGB images to HSV color space to decouple chromaticity from illumination.
   * Computes a hybrid foreground signal $\max(S, 255 - V)$ that captures high-saturation bright produce (yellow apples) and low-value dark produce (purple plums) while suppressing low-saturation drop shadows on white surfaces.
   * Applies Gaussian smoothing, Otsu's automatic thresholding within the valid region of interest (ROI), and morphological closing/opening to seal specular glare spots.

2. **Planar Scale Calibration**
   * Establishes a pixel-to-millimeter conversion factor ($\text{px/mm}$) from a known reference scale on the $Z = 0$ ground plane.

3. **3D Spherical Parallax Correction**
   * A sphere of true radius $r_{\text{true}}$ resting on $Z = 0$ has its widest cross-section at height $Z = r_{\text{true}}$. Under pinhole projection from camera height $H$, its apparent radius $r_{\text{app}}$ is magnified by $\frac{H}{H - r_{\text{true}}}$.
   * Recovering the true physical diameter removes the ~11–12% positive bias inherent in naive 2D back-projection:
     $$r_{\text{true}} = \frac{r_{\text{app}} \cdot H}{H + r_{\text{app}}}$$

4. **Morphological Sizing & Quality Grading (Stretch Goal)**
   * Fits minimum enclosing circles (equatorial diameter), ellipses (major/minor axes), and contour areas ($\text{cm}^2$).
   * Erodes interior masks to avoid edge anti-aliasing and analyzes interior HSV distributions to classify produce variety, ripeness, specular bloom/glare, and skin russeting/blemish percentage.

---

## 📊 Sample Results (`fruit.jpg`)

Tested on a `2128 × 3056` top-down capture (`10.38 px/mm`, camera height $H \approx 380\text{ mm}$):

| ID | Produce Type | Raw 2D Diam. | 3D-Corrected Diam. | Surface Analysis | Assigned Grade |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **#1** | Yellow Apple | 87.6 mm | **78.5 mm** | Russet: < 5% | Extra Fancy (Prime) |
| **#2** | Dark Plum | 55.0 mm | **51.3 mm** | Specular Glare Masked | Grade A (Ripe Dark) |
| **#3** | Yellow Apple | 82.2 mm | **74.1 mm** | Stem-End Russeting | Grade B (Russeting) |
| **#4** | Dark Plum | 54.0 mm | **50.4 mm** | Specular Glare Masked | Grade A (Ripe Dark) |

---

## 🚀 Getting Started

### Prerequisites
```bash
pip install opencv-python numpy matplotlib
```
# TIER 2: PRJ6 Pilgrim ID & Luggage-Tag Rectifier

A computer vision pipeline that rectifies and enhances photos of ID cards and luggage tags captured under harsh, uneven outdoor lighting (such as Hajj and Umrah crowd-logistics environments) so printed text becomes reliably readable by OCR.

---

## Problem Statement

Field photos of pilgrim IDs and luggage tags are rarely flat or evenly lit. Perspective tilt, harsh sunlight, strong shadows, and color casts severely degrade off-the-shelf OCR accuracy. This project combines geometric perspective rectification with an ISP-inspired enhancement stage to produce clean, OCR-ready images.

---

## Pipeline Overview

1. **Card Detection & Homography Rectification**
   - Grayscale conversion with Gaussian blur to suppress fine text and barcode stripes.
   - Canny edge detection followed by morphological closing (`cv2.MORPH_CLOSE`) to seal gaps in the outer card border.
   - External contour filtering with a minimum area threshold (15% of the image area) to ignore internal rectangles like barcodes, QR codes, and ID photos.
   - 4-point perspective transform (with a `minAreaRect` fallback for rounded or shadowed corners) to warp the card to a flat top-down view.

2. **ISP Stage: Color & Illumination Correction**
   - **Gray-World White Balance** to neutralize outdoor color casts (warm sunlight vs. cool shadow).
   - **CLAHE** (Contrast Limited Adaptive Histogram Equalization) applied strictly to the **L (Lightness)** channel in LAB color space to boost local text contrast without distorting colors.
   - **Shadow Removal / Illumination Normalization** using large-kernel Gaussian background division to flatten uneven lighting gradients for OCR.

3. **OCR Evaluation (Stretch Goal)**
   - Runs **Tesseract OCR** (`pytesseract`, `--psm 6`) on both the raw photo and the rectified, enhanced output to compare readability and report character accuracy.

---

## Requirements

- Python 3.8+ (designed to run directly in Google Colab)
- OpenCV (`opencv-python`)
- NumPy (`numpy`)
- Matplotlib (`matplotlib`)
- Tesseract OCR & `pytesseract`

Install dependencies in Colab:
```bash
sudo apt install -y tesseract-ocr
pip install -q pytesseract
```
# TIER 2: PRJ7 Multi-Exposure HDR Fusion for Harsh Desert Lighting

A Google Colab computer-vision pipeline that merges multi-exposure smartphone brackets into a single High Dynamic Range (HDR) image, recovering detail in both blinding highlights and deep shadows common in harsh outdoor Egyptian lighting.

## Problem Statement
Single-exposure camera sensors cannot simultaneously capture detail in direct midday sunlight and deep architectural shadows. Outdoor Egyptian scenes—such as sunlit buildings bordered by shaded streets and bright skies—frequently suffer from clipped highlights or crushed shadows. This project implements an end-to-end HDR merging and tone-mapping pipeline to recover both.

## Pipeline Overview
1. **Capture Exposure Bracket:** A sequence of 3–5 images of the same scene taken at different shutter speeds/EV stops (underexposed to overexposed).
2. **EXIF Extraction & Sorting:** Reads `ExposureTime` metadata from each JPEG and sorts frames from darkest to brightest (with a brightness-based fallback if EXIF is stripped).
3. **Image Alignment (`AlignMTB`):** Aligns handheld frames using OpenCV's Median Threshold Bitmap algorithm to compensate for small horizontal and vertical shifts.
4. **Linearization (Undo Gamma):** Converts sRGB pixel values back to linear radiance using an inverse gamma curve ($\gamma = 2.2$).
5. **Weighted HDR Merge:** Combines the linearized images into a 32-bit floating-point irradiance map using a hat weighting function that prioritizes well-exposed midtones and down-weights clipped blacks and whites.
6. **Tone Mapping (HDR → 8-bit LDR):** Compresses the 32-bit HDR map back into a displayable 8-bit image using:
   - **Drago Tone Mapping** (logarithmic compression)
   - **Reinhard Tone Mapping** (global photographic tone reproduction)
   - **Mertens Exposure Fusion** (included as a direct multi-exposure baseline)

## Tech Stack
- **Python 3** (Google Colab)
- **OpenCV (`cv2`)** — image alignment, HDR I/O, tone mapping, Mertens fusion
- **NumPy** — linearization, hat-weighting, floating-point irradiance merge
- **Pillow (`PIL`)** — EXIF shutter-speed extraction
- **Matplotlib** — side-by-side comparison grids

## Dataset
Self-captured 4-frame handheld exposure bracket (`img1.jpg` – `img5.jpg`) of a high-contrast outdoor residential scene (bright sky, sunlit facades, shadowed street and trees).

## Key Engineering Notes
- **Why manual $\gamma = 2.2$ linearization over `CalibrateDebevec`:** On only 4 slightly shifted smartphone JPEGs (which already have internal camera processing), `CalibrateDebevec` can mis-estimate the Camera Response Function and cause severe color-channel distortion. Using a standard sRGB inverse-gamma curve with a hat-weighted merge produced clean, artifact-free HDR results.
- **Handheld Ghosting:** `AlignMTB` corrects translational `(x, y)` shifts but not rotational tilt. Using a tripod or bracing the phone against a ledge eliminates minor double-image edges.

## How to Run
1. Open the notebook in **Google Colab**.
2. Run **Cell 1** to upload your exposure bracket (`img1.jpg` – `img4.jpg` or any 3–5 bracketed JPEGs).
3. Run **Cells 2–5** to extract exposure times, align frames, compute the 32-bit HDR merge (`merged_desert.hdr`), and visualize the tone-mapped comparisons.
4. Run **Cell 6** to save and download `hdr_drago.jpg`, `hdr_reinhard.jpg`, or `hdr_mertens.jpg`.

## Results
| Method | Notes |
| --- | --- |
| Original (Middle Exposure) | Baseline single shot; slightly washed-out sky and darker shadowed street. |
| Linear Merge + Drago | Strong local contrast; sensitive to `bias` and multiplier tuning. |
| Linear Merge + Reinhard | Natural sky recovery and lifted street shadows with minimal clipping. |
| Mertens Exposure Fusion | Sharpest overall color and contrast for handheld smartphone brackets. |

## Future Improvements / Stretch Goals
- Add rotation/homography-aware alignment (e.g., ECC or ORB feature matching) for fully handheld brackets.
- Implement ghost removal for moving cars, pedestrians, and swaying trees.
- Expand dataset with tripod-mounted RAW (`.dng`) brackets across multiple desert lighting conditions.


# TIER 3: PRJ8 Egyptian Crop Leaf-Disease Classifier

An agricultural-tech computer vision capstone project that classifies common crop leaf diseases (e.g., tomato, date palm) from smartphone photos. This repository compares a **classical ML baseline** against a **transfer-learned CNN** on the exact same stratified data split to measure the real-world accuracy delta.

---

## 🎯 Problem & Motivation
Early detection of leaf diseases helps farmers reduce crop loss and avoid unnecessary pesticide use. This project tests two approaches side by side:
1. **Week 11 — Classical Baseline:** Handcrafted color (HSV histograms) and texture (Local Binary Patterns) features paired with a cosine/L2-normalized **k-Nearest Neighbors (kNN)** classifier.
2. **Week 12 — Transfer Learning:** A pretrained **MobileNetV2** backbone with frozen feature layers and a newly trained classification head (`Dropout(0.3) → Linear`).

---

## 📊 Results (Fill In After Running Cell 8)

All models are evaluated on the **identical stratified test split** (`splits.csv`).

| Model | Features / Architecture | Test Accuracy | Macro-F1 | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Week 11 Baseline** | HSV + LBP + kNN (`k = __`) | `__%` | `__` | Fast CPU baseline |
| **Week 12 CNN** | Frozen MobileNetV2 + Linear Head | `__%` | `__` | Trained 8 epochs on Colab T4 GPU |
| **Accuracy Delta** | `CNN − kNN` | **`+__%`** | **`+__`** | Transfer learning gain |



---

## 🗂️ Dataset
* **Public Dataset:** PlantVillage (Tomato subset — 10 classes including Healthy, Early/Late Blight, Leaf Mold, Septoria Leaf Spot, Bacterial Spot, Spider Mites, Target Spot, Yellow Leaf Curl Virus, and Mosaic Virus), sourced from Kaggle (`emmarex/plantdisease`).
* **Local Holdout Set *(optional)*:** Self-captured phone photos of local leaves in natural sunlight to test real-world generalization.
* **Split Strategy:** 70% Train / 15% Validation / 15% Test (stratified, saved once to `splits.csv` with `SEED = 42` so both pipelines are 100% reproducible).

---

## 🚀 How to Run (Google Colab)
1. Open the notebook in **Google Colab**.
2. Go to **Runtime → Change runtime type → T4 GPU**.
3. Upload your Kaggle API token (`kaggle.json`) when prompted in **Cell 2** (or point `DATA_DIR` to your Google Drive folder).
4. Run the cells in order:
   * **Cell 1–3:** Setup, dataset download, and shared stratified split (`splits.csv`).
   * **Cell 4–5:** Week 11 parallel HSV + LBP feature extraction and kNN baseline + confusion matrix.
   * **Cell 6–7:** Week 12 PyTorch `DataLoader` (`num_workers=0`) and frozen MobileNetV2 training.
   * **Cell 8:** Final test evaluation, accuracy-delta chart, and comparison metrics.
   * **Cell 9:** Quick in-Colab **Gradio** web demo (`share=True`).

---

## 🛠️ Tech Stack
* **Python**, **PyTorch** & **torchvision** (MobileNetV2 transfer learning)
* **scikit-learn**, **scikit-image** (LBP), **OpenCV** (HSV color histograms)
* **NumPy**, **Pandas**, **Matplotlib**, **Seaborn**
* **Gradio** (interactive upload demo / Hugging Face Spaces stretch goal)

---


## 📄 Stretch Goal: Hugging Face Spaces Demo
To deploy the trained model (`best_mobilenetv2.pt`) as a live web app where users upload a leaf photo for an instant diagnosis, see `app.py` and `requirements.txt` for Gradio on Hugging Face Spaces.

# TIER 1:PRJ9 Ring-Road Lane & Vehicle-Edge Detector

A classical, **auditable** computer vision pipeline for highway lane-marking detection, vehicle-edge alerting, and lane-departure warning (LDW) — designed for Cairo Ring-Road-style dashcam footage where every threshold and decision rule can be inspected line by line, unlike a black-box CNN.

---

## Key Features
- **100% Explainable Pipeline:** Pure OpenCV + NumPy. No neural networks, no hidden weights, no GPU required.
- **Centralized Audit Config:** Every tunable threshold lives in a single `CONFIG` dictionary for straightforward regulatory review and parameter tuning.
- **Temporal Smoothing:** Exponential Moving Average (EMA) stabilizes left and right lane estimates across frames and bridges brief gaps in faded paint or shadows.
- **Vehicle-Edge Alerting:** Monitors Canny edge density in a central forward zone directly ahead of the vehicle to flag close-range obstacles/vehicles.
- **Lane-Departure Warning (LDW):** Estimates lateral offset from the lane center (in meters, assuming a 3.6 m standard highway lane) and triggers a visual drift alert when exceeding `±0.45 m`.
- **Quantitative Robustness Reporting:** Automatically logs FPS, left/right/both lane detection hit rates, LDW alert rate, and vehicle-edge alert rate across test clips.

---

## Pipeline Architecture
```text
Dashcam Frame
  → Grayscale + Gaussian Blur
  → Canny Edge Detection
  → Trapezoidal ROI Mask
  → Probabilistic Hough Transform (HoughLinesP)
  → Slope-Based Left/Right Lane Separation & Length-Weighted Fit
  → Temporal Smoothing (EMA across frames)
  → Vehicle-Edge Density Check + LDW Overlay
```

# TIER 3: PRJ10 Medical Imaging Screening Classifier

A binary medical image screening pipeline built with **PyTorch** and **transfer learning** to classify medical images (e.g., retinal fundus photographs from **APTOS 2019 Diabetic Retinopathy** or **Chest X-Ray Pneumonia**) into **Normal** vs. **Abnormal**, with class-imbalance handling, occlusion-map interpretability, and severity-stratified evaluation.

---

## Project Overview

* **Problem:** Automated binary screening of medical images (`0 = Normal`, `1 = Abnormal`).
* **Model Architecture:** Transfer-learned **ResNet50** (frozen ImageNet-pretrained backbone + custom MLP classification head with Dropout).
* **Imbalance Handling:** Stratified train/validation/test splits and weighted binary cross-entropy loss (`pos_weight`).
* **Evaluation:** Confusion matrix, precision, recall (sensitivity), specificity, F1-score, and ROC-AUC.
* **Interpretability:** Sliding-window **occlusion sensitivity maps** to visualize which regions drive abnormality predictions.
* **Stretch Goal:** Stratified performance breakdown by **severity grade** (`0–4`) to reveal how detection sensitivity varies from mild to severe cases.

---

## Dataset

Default dataset: **[APTOS 2019 Diabetic Retinopathy](https://www.kaggle.com/datasets/mariaherrerot/aptos2019)** (automatically downloaded via `kagglehub`).

| Original Grade | Clinical Meaning | Binary Screening Label |
| :---: | :--- | :---: |
| `0` | No Diabetic Retinopathy | `0` (Normal) |
| `1` | Mild DR | `1` (Abnormal) |
| `2` | Moderate DR | `1` (Abnormal) |
| `3` | Severe DR | `1` (Abnormal) |
| `4` | Proliferative DR | `1` (Abnormal) |

> **Alternative Dataset:** To use **Chest X-Ray Pneumonia** (`paultimothymooney/chest-xray-pneumonia`), swap the `kagglehub.dataset_download()` ID, load images with `torchvision.datasets.ImageFolder`, and stratify the final evaluation using the `_bacteria_` / `_virus_` filename tags.

---

## Pipeline Summary

1. **Setup & Reproducibility:** Configure Colab T4 GPU, install dependencies, and fix random seeds.
2. **Data Loading & EDA:** Download the dataset via `kagglehub`, map severity grades to binary labels, and plot class distributions.
3. **Stratified Split:** 70% Train / 15% Validation / 15% Test split stratified on the original severity grade.
4. **Preprocessing & Augmentation:** Resize to `224×224`, random horizontal flip, rotation (`±15°`), color jitter (train only), and ImageNet normalization.
5. **Model Training:** Freeze ResNet50 backbone, train the custom classification head with `Adam` (`lr=1e-3`) and `BCEWithLogitsLoss(pos_weight=...)`, saving the best checkpoint by validation loss.
6. **Evaluation:** Generate the classification report, confusion matrix, and ROC curve on the held-out test set.
7. **Interpretability:** Compute and overlay an occlusion sensitivity heatmap on a sample abnormal image.
8. **Stratified Analysis:** Report specificity (Grade `0`) and recall (Grades `1–4`) across each severity level.

---

## Requirements

* **Google Colab** with **T4 GPU** enabled (`Runtime → Change runtime type → T4 GPU`).
* **Kaggle account** (for `kagglehub` dataset download).
* Python packages:
  ```bash
  pip install kagglehub scikit-learn matplotlib seaborn pillow torch torchvision tqdm
  ```
