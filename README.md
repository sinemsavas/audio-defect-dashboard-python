# 🎧 Audio Quality Inspection Dashboard

A rule-based audio defect detection system designed to analyze vinyl recordings and identify common artefacts such as **clicks, pops, and crackles**, supported by an interactive Streamlit dashboard.

---

## Overview

This project provides an end-to-end pipeline for:

* Detecting audio defects in `.wav` files
* Classifying recordings as **clean** or **scratched**
* Visualizing results in an interactive dashboard
* Generating PDF reports
* Sending email reports manually

The system is based on **signal processing techniques**

---

## 📂 Project Structure

```
.
├── DATA/                         # Audio dataset (sample files)
├── audio_defect_dashboard.py     # Streamlit dashboard
├── main.py                       # Core detection pipeline
├── dataset_results.json          # Generated results
├── audio_defect_report_dashboard.pdf  # Example report
├── listen_event.py               # Event playback tool
├── email_sender.py               # Email helper
├── info.json                     # Single-file analysis
├── test.py                       # Experimental/test script
├── training data4.wav            # Example audio file
└── README.md
```

---

## Dataset

This project uses a subset of the following dataset:

**Detecting Scratch Noise in Vinyl Playback**
Author: Sean Daly (Kaggle)

* ~3400 audio samples
* Each sample: 4 seconds
* Sample rate: 22050 Hz
* Contains both clean and scratched recordings

For this project:

* A small subset (13 files) is used in the `DATA/` folder
* Mainly for demonstration and testing

Example detection output includes crackle-heavy files 

---

## Features

### Audio Analysis

* RMS-based transient detection
* Classification:

  * Pop
  * Click
  * Crackle
* Frequency deviation detection

### Dashboard (Streamlit)

* Audio playback
* Waveform visualization
* Event markers (pop / click / crackle)
* Event zoom view
* Dataset filtering
* Summary statistics

### Reporting

* PDF report generation
* Email report (manual trigger from dashboard)

### Validation Tool

* `listen_event.py` lets you listen to detected artefacts 

---

## Installation

Install dependencies:

```bash
pip install librosa numpy scipy matplotlib streamlit soundfile reportlab
```

---

## Usage

### 1. Run Detection

```bash
python main.py
```

This will:

* Process all `.wav` files in `DATA/`
* Generate:

  * `dataset_results.json`
  * PDF report (optional)

---

### 2. Launch Dashboard

```bash
streamlit run audio_defect_dashboard.py
```

Then open in your browser:

```
http://localhost:8501
```

---

### 3. Send Email Report

Inside the dashboard:

1. Enter recipient email
2. Click **Send Email Report**

---

## 📧 Email Configuration (IMPORTANT)

Before using email functionality, update credentials in:

`main.py`

```python
from_email = "your_email@gmail.com"
app_password = "your_app_password"
```

⚠️ Notes:

* Use a **Gmail App Password**
* Do NOT use your real password
* Enable 2FA in your Google account

Email sending logic is implemented using SMTP 

---

## Methodology

The system uses a rule-based pipeline:

### 1. Feature Extraction

* RMS (energy)
* Spectral centroid
* Zero-crossing rate (ZCR)

### 2. Event Detection

* Detect sudden energy changes
* Threshold: mean + standard deviation

### 3. Classification

* **Click** → high frequency + high ZCR
* **Pop** → low frequency + high energy
* **Crackle** → everything else

### 4. Decision Logic

* Event density thresholds
* Frequency stability checks
* Final classification:

  * `clean`
  * `scratched`

---

##  Output

Each audio file produces:

* Pop / Click / Crackle counts
* Event timestamps
* Frequency exit counts
* Final prediction

Stored in:

```
dataset_results.json
```

---

## 🔮 Future Improvements

* Machine learning-based classification
* Real-time detection
* Better noise robustness
* UI improvements
* Multi-file upload support

---

## 👩‍💻 Author

Sinem Savas
Audio Signal Processing Project

---

## 📜 License

This project is intended for academic and research purposes.
