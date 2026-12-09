# 🌾 Agricultural Runoff Monitoring Using Satellite Images

<div align="center">

![Project Banner](screenshots/project-banner.png)

### AI-Powered Satellite Image Analysis for Agricultural Runoff Risk Assessment

An intelligent environmental monitoring application that uses satellite imagery and machine learning to classify land cover and estimate potential agricultural runoff risk.

<br>

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![NumPy](https://img.shields.io/badge/NumPy-Processing-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Docker](https://img.shields.io/badge/Docker-Supported-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)

[![GitHub Stars](https://img.shields.io/github/stars/kushagrawho/Agricultural-Runoff-Monitoring?style=flat-square)](https://github.com/kushagrawho/Agricultural-Runoff-Monitoring/stargazers)
[![GitHub Forks](https://img.shields.io/github/forks/kushagrawho/Agricultural-Runoff-Monitoring?style=flat-square)](https://github.com/kushagrawho/Agricultural-Runoff-Monitoring/network/members)
[![Last Commit](https://img.shields.io/github/last-commit/kushagrawho/Agricultural-Runoff-Monitoring?style=flat-square)](https://github.com/kushagrawho/Agricultural-Runoff-Monitoring/commits/main)
[![Repository Size](https://img.shields.io/github/repo-size/kushagrawho/Agricultural-Runoff-Monitoring?style=flat-square)](https://github.com/kushagrawho/Agricultural-Runoff-Monitoring)

</div>

---

## 📌 Project Overview

Agricultural runoff is a major environmental concern. Excess water flowing over agricultural land can carry soil, fertilizers, pesticides, and other pollutants into nearby rivers, lakes, and other water bodies.

**Agricultural Runoff Monitoring Using Satellite Images** is a machine learning-based project designed to analyze satellite imagery, identify different land-cover categories, and estimate areas that may be vulnerable to agricultural runoff.

The application allows users to upload satellite data in `.npy` format and receive visual prediction results through a simple web interface.

By combining satellite-band analysis, spectral indices, and a pre-trained Random Forest model, the system generates informative maps that support preliminary environmental monitoring.

## 🎯 Problem Statement

Agricultural runoff can negatively affect both agricultural productivity and surrounding ecosystems.

Some major concerns include:

- Soil erosion and loss of fertile topsoil.
- Transportation of fertilizers and pesticides.
- Nutrient pollution in nearby water bodies.
- Degradation of aquatic ecosystems.
- Difficulty identifying potentially vulnerable areas through field monitoring alone.

There is a need for accessible analytical approaches that can help identify land-cover conditions and areas that may require closer environmental assessment.

## 💡 Proposed Solution

This project uses satellite imagery and machine learning to estimate agricultural runoff vulnerability.

The system analyzes four satellite bands, calculates vegetation and water indices, performs land-cover classification, identifies water regions, and estimates runoff-risk categories.

The complete workflow is accessible through a web application where users upload `.npy` files and view the generated results.

## ✨ Key Features

| Feature | Description |
|---|---|
| 📤 Satellite Data Upload | Upload satellite imagery in `.npy` format |
| 🛰️ Band Processing | Process Blue, Green, Red, and NIR bands |
| 🌿 NDVI Analysis | Visualize vegetation conditions |
| 💧 NDWI Analysis | Identify water-related features |
| 🗺️ Land-Cover Classification | Classify different land-cover categories |
| 🌊 Water Detection | Generate a water-region mask |
| 📏 Distance Calculation | Calculate distance from detected water regions |
| ⚠️ Runoff-Risk Estimation | Generate low, medium, and high risk categories |
| 📊 Prediction Summary | Display the distribution of estimated risk categories |

---
## Architecture

The diagram below illustrates how data and requests flow through the project components:

![Project Architecture Diagram](./screenshots/architecture.png)

## 🖥️ Application Preview

<div align="center">

### Application Interface

![Application Interface](screenshots/application-home.png)

*The web interface for uploading satellite data and viewing prediction results.*

### Upload Satellite Data

![NPY Upload](screenshots/npy-upload.png)

*Upload a satellite data file in `.npy` format to begin analysis.*

</div>

---

## 📸 Project Showcase

The application generates multiple visual outputs to help interpret satellite data and the model's predictions.

<table>
<tr>
<td width="50%" align="center">

### 🛰️ RGB Satellite Image

<img src="screenshots/rgb-output.png" width="100%" alt="RGB Satellite Image">

Original satellite-band visualization.

</td>
<td width="50%" align="center">

### 🌿 NDVI Map

<img src="screenshots/ndvi-map.png" width="100%" alt="NDVI Map">

Vegetation condition analysis.

</td>
</tr>

<tr>
<td width="50%" align="center">

### 💧 NDWI Map

<img src="screenshots/ndwi-map.png" width="100%" alt="NDWI Map">

Water-related feature visualization.

</td>
<td width="50%" align="center">

### 🗺️ Land-Cover Classification

<img src="screenshots/land-cover-map.png" width="100%" alt="Land Cover Map">

Predicted land-cover categories.

</td>
</tr>

<tr>
<td width="50%" align="center">

### 🌊 Water Mask

<img src="screenshots/water-mask.png" width="100%" alt="Water Mask">

Detected water regions.

</td>
<td width="50%" align="center">

### 📏 Distance to Water

<img src="screenshots/distance-to-water.png" width="100%" alt="Distance to Water">

Distance from the nearest detected water region.

</td>
</tr>

<tr>
<td width="50%" align="center">

### ⚠️ Runoff-Risk Map

<img src="screenshots/runoff-risk-map.png" width="100%" alt="Runoff Risk Map">

Estimated agricultural runoff vulnerability.

</td>
<td width="50%" align="center">

### 📊 Prediction Summary

<img src="screenshots/prediction-summary.png" width="100%" alt="Prediction Summary">

Distribution of low, medium, and high risk.

</td>
</tr>
</table>

---

## ⚙️ How It Works

The project follows a sequence of satellite-data processing and machine learning operations.

```mermaid
flowchart TD
    A["Satellite Data (.npy)"] --> B["Data Preprocessing"]
    B --> C["Satellite Band Extraction"]
    C --> D["NDVI and NDWI Calculation"]
    D --> E["Random Forest Classification"]
    E --> F["Land-Cover Prediction"]
    F --> G["Water Region Detection"]
    G --> H["Distance to Water Calculation"]
    H --> I["Runoff-Risk Estimation"]
    I --> J["Visual Prediction Results"]

    style A fill:#d9f2df,stroke:#278344,color:#163b25
    style E fill:#d9f2df,stroke:#278344,color:#163b25
    style I fill:#fff0cc,stroke:#b8860b,color:#493700
    style J fill:#d9f2df,stroke:#278344,color:#163b25
```

### 1. Satellite Band Processing

The uploaded satellite data contains four spectral bands:

- **Blue**
- **Green**
- **Red**
- **Near Infrared (NIR)**

These bands provide information about surface characteristics and vegetation.

### 2. Normalized Difference Vegetation Index (NDVI)

NDVI is used to analyze vegetation conditions.

Formula:

\[
NDVI = \frac{NIR-Red}{NIR+Red}
\]

The resulting values help distinguish vegetation conditions across the analyzed area.

### 3. Normalized Difference Water Index (NDWI)

NDWI is used to identify water-related features.

Formula:

\[
NDWI = \frac{Green-NIR}{Green+NIR}
\]

### 4. Land-Cover Classification

A pre-trained Random Forest model classifies the satellite pixels into six categories.

| Class ID | Category |
|---|---|
| 0 | Water |
| 1 | Cropland |
| 2 | Flooded Vegetation |
| 3 | Grassland |
| 4 | Bare Soil |
| 5 | Other |

### 5. Water Detection

The predicted land-cover information and NDWI values are used to identify water regions.

### 6. Distance to Water

The system calculates the distance of pixels from the nearest detected water region using a distance transformation.

The calculation uses a pixel size of 10 metres.

### 7. Runoff-Risk Estimation

The system combines land-cover predictions, vegetation conditions, and distance from water to estimate runoff-risk categories.

The output contains:

- 🟢 Low Risk
- 🟡 Medium Risk
- 🔴 High Risk

The final result is a model-based estimate of potential runoff vulnerability.

---

## 🧠 Machine Learning Model

The project uses a pre-trained **Random Forest classifier** for land-cover classification.

The model works with six input features:

1. Blue band
2. Green band
3. Red band
4. Near Infrared band
5. NDVI
6. NDWI

The predicted land-cover categories are subsequently used in the runoff-risk estimation process.

### Download the Pre-trained Model

The trained model is hosted separately on Kaggle because of its large file size.

<div align="center">

<a href="https://www.kaggle.com/datasets/singhkushagra1b/agricultural-runoff-model">

<img src="https://img.shields.io/badge/⬇%20DOWNLOAD%20MODEL-KAGGLE-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white">

</a>

**[Open Agricultural Runoff Model on Kaggle](https://www.kaggle.com/datasets/singhkushagra1b/agricultural-runoff-model)**

</div>

After downloading the dataset:

1. Extract the downloaded file if it is compressed.
2. Locate `model.joblib`.
3. Create a folder named `model` inside the `Project` directory.
4. Place the model file inside that folder.

Expected location:

```text
Project/
└── model/
    └── model.joblib
```

**Important:** The model file must be named exactly `model.joblib`. The application requires this file to perform predictions.

---

## 🛠️ Technologies Used

<div align="center">

| Technology | Purpose |
|---|---|
| ![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) | Main programming language |
| ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) | Backend application |
| ![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white) | Numerical and array processing |
| ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white) | Machine learning |
| ![Joblib](https://img.shields.io/badge/Joblib-Model%20Loading-555555) | Model loading |
| ![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557C) | Output visualization |
| ![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white) | Distance transformation |
| ![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white) | Containerization |
| HTML / CSS / JavaScript | Web interface |

</div>

---

## 📁 Project Structure

```text
Agricultural-Runoff-Monitoring/
│
├── Project/
│   │
│   ├── app.py
│   ├── inference.py
│   ├── index.html
│   ├── requirements.txt
│   ├── Dockerfile
│   │
│   ├── model/
│   │   └── model.joblib
│   │
│   ├── samples/
│   │   └── sample satellite data files
│   │
│   └── screenshots/
│       ├── project-banner.png
│       ├── application-home.png
│       ├── npy-upload.png
│       ├── rgb-output.png
│       ├── ndvi-map.png
│       ├── ndwi-map.png
│       ├── land-cover-map.png
│       ├── water-mask.png
│       ├── distance-to-water.png
│       ├── runoff-risk-map.png
│       └── prediction-summary.png
│
└── README.md
```

*The model is downloaded separately from Kaggle and should be placed in the `Project/model/` directory.*

---

## 🚀 Installation and Setup

Follow these steps to run the project locally.

### Prerequisites

Make sure the following are installed:

- Python 3.10 or later
- Git
- pip

### Step 1: Clone the Repository

```bash
git clone https://github.com/kushagrawho/Agricultural-Runoff-Monitoring.git
```

### Step 2: Navigate to the Project Folder

```bash
cd Agricultural-Runoff-Monitoring/Project
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Download the Machine Learning Model

Download the model from:

https://www.kaggle.com/datasets/singhkushagra1b/agricultural-runoff-model

Place the downloaded `model.joblib` file inside:

```text
Project/model/model.joblib
```

### Step 6: Start the Application

From the `Project` directory, run:

```bash
uvicorn app:app --host 0.0.0.0 --port 7860
```

### Step 7: Open the Application

Visit the following address in your browser:

```text
http://localhost:7860
```

You can now upload a satellite `.npy` file and view the prediction results.

---

## 📥 Input Data Requirements

The application accepts satellite data in NumPy `.npy` format.

The input should contain four bands:

| Band Index | Band |
|---|---|
| 0 | Blue |
| 1 | Green |
| 2 | Red |
| 3 | Near Infrared |

The expected array dimensions are:

```python
(height, width, 4)
```

or:

```python
(4, height, width)
```

Example of reading the input file:

```python
import numpy as np

data = np.load("satellite_data.npy")

print("Shape:", data.shape)
print("Data type:", data.dtype)
```

Input requirements:

- File extension must be `.npy`.
- Data must contain valid numerical values.
- All four required satellite bands must be present.
- The band order must match the expected input format.

---

## 🌱 Applications and Usefulness

### 🌾 Agricultural Monitoring

Helps identify cropland, vegetation, bare soil, and other land-cover conditions.

### 💧 Water-Related Analysis

Helps visualize detected water regions and their spatial relationship with surrounding land.

### ⚠️ Runoff Vulnerability Assessment

Highlights areas that may be more vulnerable to agricultural runoff based on model predictions and analysis rules.

### 🌍 Environmental Monitoring

Can support preliminary environmental assessment and help identify areas that may need further investigation.

### 🎓 Academic and Research Applications

Demonstrates how satellite imagery, spectral indices, machine learning, and visualization can be combined to address environmental monitoring problems.

---

## 🔮 Future Scope

Possible improvements include:

- Support for additional satellite data formats.
- Improved model performance using larger and more diverse datasets.
- More detailed prediction evaluation.
- Enhanced environmental indicators.
- Improved visualization and reporting.
- Comparison of predictions across multiple satellite observations.
- Integration of additional environmental factors into risk estimation.

---

## ⚠️ Disclaimer

The runoff-risk results generated by this application are model-based estimates.

They are derived from satellite-band information, vegetation and water indices, land-cover classification, and distance from detected water regions.

They do not represent direct measurements of actual runoff, soil erosion, or water pollution.

Real-world runoff conditions may also depend on rainfall, soil properties, terrain slope, drainage, agricultural practices, and other environmental factors.

The outputs should therefore be used for preliminary analysis and educational or research purposes, not as a replacement for field measurements or professional environmental assessment.

---

## 👨‍💻 Author

<div align="center">

### Kushagra Singh

[![GitHub](https://img.shields.io/badge/GitHub-kushagrawho-181717?style=for-the-badge&logo=github)](https://github.com/kushagrawho)

[![Repository](https://img.shields.io/badge/Project-Agricultural%20Runoff%20Monitoring-228B22?style=for-the-badge&logo=github)](https://github.com/kushagrawho/Agricultural-Runoff-Monitoring)

[![Kaggle](https://img.shields.io/badge/Model-Kaggle-20BEFF?style=for-the-badge&logo=kaggle)](https://www.kaggle.com/datasets/singhkushagra1b/agricultural-runoff-model)

</div>

---

<div align="center">

### 🌍 Turning Satellite Data into Environmental Insights

Built with Python, Machine Learning, and Satellite Image Analysis.

**If you find this project useful, please consider giving it a ⭐ on GitHub!**

</div>
