# 🌾 Agricultural Runoff Monitoring Using Satellite Images

An AI/ML-based web application that analyzes satellite imagery to identify agricultural land conditions and estimate potential surface runoff risk using a pre-trained machine learning model.

The application allows users to upload satellite data in `.npy` format and view visual results such as vegetation indices, water-related information, land-cover classification, and runoff-risk maps.

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Problem Statement](#-problem-statement)
- [Proposed Solution](#-proposed-solution)
- [How It Works](#-how-it-works)
- [Features](#-features)
- [Technologies Used](#-technologies-used)
- [Application Screenshots](#-application-screenshots)
- [Prediction Outputs](#-prediction-outputs)
- [Project Structure](#-project-structure)
- [Installation and Setup](#-installation-and-setup)
- [Downloading the Pre-trained Model](#-downloading-the-pre-trained-model)
- [Running the Application](#-running-the-application)
- [Input Data Format](#-input-data-format)
- [Applications and Usefulness](#-applications-and-usefulness)
- [Future Improvements](#-future-improvements)

---

## 🌍 Project Overview

Agricultural runoff occurs when excess water flows over agricultural land and carries soil, fertilizers, pesticides, and other materials into nearby water bodies.

This project uses satellite-image-based analysis and machine learning to identify land-cover characteristics and estimate areas that may be more vulnerable to agricultural runoff.

The application processes uploaded satellite data and generates visual outputs that help users understand:

- Vegetation conditions
- Water-related features
- Land-cover categories
- Distance from water regions
- Potential agricultural runoff risk

The main objective is to make satellite-image analysis more accessible through a simple web-based interface.

---

## 🚨 Problem Statement

Agricultural runoff is an important environmental concern because it can contribute to:

- Soil erosion
- Water pollution
- Nutrient loss from agricultural fields
- Transportation of fertilizers and pesticides into nearby water bodies
- Degradation of aquatic ecosystems

Identifying potentially vulnerable agricultural areas can help support better environmental monitoring and agricultural planning.

Traditional field-based monitoring can require considerable time and resources. Satellite imagery combined with machine learning provides an opportunity to analyze larger areas and identify patterns that may indicate runoff vulnerability.

---

## 💡 Proposed Solution

This project provides a satellite-image analysis system that uses a pre-trained Random Forest machine learning model to classify land-cover conditions and estimate potential runoff risk.

Users upload a satellite image array in `.npy` format through the web application.

The system then:

1. Loads the uploaded satellite data.
2. Preprocesses the satellite bands.
3. Calculates vegetation and water indices.
4. Uses a pre-trained machine learning model for land-cover classification.
5. Identifies water regions.
6. Calculates distance from water regions.
7. Estimates runoff-risk categories.
8. Displays visual results and a summary of the prediction.

---

## ⚙️ How It Works

The application follows this processing pipeline:

```text
       Satellite Data (.npy)
                |
                v
        Data Preprocessing
                |
                v
       Satellite Band Extraction
                |
                v
       Vegetation and Water Indices
                |
                v
       Machine Learning Model
                |
                v
        Land-Cover Classification
                |
                v
          Water Detection
                |
                v
        Distance to Water
                |
                v
       Agricultural Runoff Risk
                |
                v
        Visual Prediction Results
```

### 1. Satellite Band Processing

The uploaded array contains four satellite bands:

- Blue
- Green
- Red
- Near Infrared (NIR)

These bands are used to calculate additional spectral indices.

### 2. Vegetation Index (NDVI)

The Normalized Difference Vegetation Index (NDVI) is used to understand vegetation conditions.

Formula:

```text
NDVI = (NIR - Red) / (NIR + Red)
```

### 3. Water Index (NDWI)

The Normalized Difference Water Index (NDWI) helps identify water-related features.

Formula:

```text
NDWI = (Green - NIR) / (Green + NIR)
```

### 4. Land-Cover Classification

A pre-trained Random Forest model classifies pixels into the following categories:

| Class | Land-Cover Category |
|---|---|
| 0 | Water |
| 1 | Cropland |
| 2 | Flooded Vegetation |
| 3 | Grassland |
| 4 | Bare Soil |
| 5 | Other |

### 5. Water Detection and Distance Calculation

The system identifies water regions and calculates the distance of other pixels from the nearest detected water region.

The distance calculation uses a pixel size of 10 metres.

### 6. Runoff-Risk Estimation

The system uses land-cover predictions, vegetation conditions, and distance from water to estimate runoff-risk categories.

The final output represents three categories:

- **Low Risk**
- **Medium Risk**
- **High Risk**

The results are intended as an estimate of potential runoff vulnerability, not a direct measurement of actual runoff.

---

## ✨ Features

- Simple web-based interface
- Upload satellite data in `.npy` format
- Automatic satellite-band preprocessing
- NDVI visualization
- NDWI visualization
- Land-cover classification
- Water-region identification
- Distance-to-water visualization
- Agricultural runoff-risk estimation
- Low, medium, and high risk visualization
- Prediction summary with risk percentages

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| FastAPI | Backend web framework |
| NumPy | Satellite array processing |
| Scikit-learn | Machine learning model support |
| Random Forest | Land-cover classification |
| Joblib | Loading the pre-trained model |
| Matplotlib | Generating visualizations |
| SciPy | Distance transformation calculations |
| HTML, CSS, JavaScript | Web application interface |
| Docker | Containerization and deployment |

---

## 🖥️ Application Screenshots

### Application Interface

![Application Interface](screenshots/application-home.png)

### Satellite Data Upload

![Satellite Data Upload](screenshots/npy-upload.png)

---

## 📊 Prediction Outputs

The application generates multiple visual outputs after processing the uploaded satellite data.

### 1. RGB Satellite Image

Displays the RGB representation of the uploaded satellite data.

![RGB Satellite Image](screenshots/rgb-output.png)

### 2. NDVI Map

Displays vegetation conditions using the Normalized Difference Vegetation Index.

![NDVI Map](screenshots/ndvi-map.png)

### 3. NDWI Map

Displays water-related features using the Normalized Difference Water Index.

![NDWI Map](screenshots/ndwi-map.png)

### 4. Land-Cover Classification

Displays the predicted land-cover categories.

![Land Cover Classification](screenshots/land-cover-map.png)

### 5. Water Mask

Displays the water regions identified by the system.

![Water Mask](screenshots/water-mask.png)

### 6. Distance to Water

Displays the calculated distance of pixels from the nearest detected water region.

![Distance to Water](screenshots/distance-to-water.png)

### 7. Agricultural Runoff-Risk Map

Displays the estimated runoff-risk categories.

![Agricultural Runoff Risk Map](screenshots/runoff-risk-map.png)

### 8. Prediction Summary

Displays the percentage distribution of low-, medium-, and high-risk areas.

![Prediction Summary](screenshots/prediction-summary.png)

---

## 📁 Project Structure

The main project directory is organized as follows:

```text
Agricultural-Runoff-Monitoring-using-Satellite-Images/
│
├── Project/
│   │
│   ├── app.py                  # FastAPI application
│   ├── inference.py            # Satellite processing and prediction
│   ├── index.html              # Web application interface, if present
│   ├── requirements.txt        # Python dependencies
│   ├── Dockerfile              # Docker configuration
│   │
│   ├── model/
│   │   └── model.joblib        # Pre-trained ML model (download separately)
│   │
│   ├── samples/                # Sample satellite input files, if included
│   │
│   └── screenshots/            # Application and prediction screenshots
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

*Note: The structure above describes the main application files. Optional files and folders may differ depending on the repository version.*

---

## 🚀 Installation and Setup

Follow these instructions to download and run the project on your local machine.

### Prerequisites

Install the following before starting:

- Python 3.10 or later
- Git
- pip (Python package manager)

### Step 1: Clone the Repository

Open a terminal or command prompt and execute:

```bash
git clone https://github.com/kushagrawho/Agricultural-Runoff-Monitoring.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Agricultural-Runoff-Monitoring/Project
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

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

---

## 🤖 Downloading the Pre-trained Model

The pre-trained machine learning model is hosted separately on Kaggle because of its large file size.

**Download the model from Kaggle:**

[Download Agricultural Runoff Model – Kaggle](https://www.kaggle.com/datasets/singhkushagra1b/agricultural-runoff-model)

Follow these steps:

1. Open the Kaggle dataset link.
2. Download the dataset containing `model.joblib`.
3. Extract the downloaded files if they are compressed.
4. Create a folder named `model` inside the `Project` directory if it does not already exist.
5. Place `model.joblib` inside that folder.

After downloading, the expected structure should be:

```text
Project/
│
├── model/
│   └── model.joblib
│
├── app.py
├── inference.py
├── requirements.txt
└── ...
```

**Important:** The model file must be named exactly `model.joblib` and must be placed inside the `Project/model/` directory.

The model is required for prediction. The application will not be able to perform predictions if this file is missing.

---

## ▶️ Running the Application

After installing dependencies and placing the model file in the correct directory, start the application from the `Project` directory:

```bash
uvicorn app:app --host 0.0.0.0 --port 7860
```

Open your browser and visit:

```text
http://localhost:7860
```

The application should be accessible through the local web address.

---

## 📥 Input Data Format

The application accepts satellite data files in `.npy` format.

The uploaded array should contain four satellite bands:

1. Blue
2. Green
3. Red
4. Near Infrared (NIR)

The expected input is a three-dimensional NumPy array with the four bands represented either in the last dimension or the first dimension.

Examples:

```python
(height, width, 4)
```

or

```python
(4, height, width)
```

The uploaded file must:

- Have the `.npy` extension.
- Contain valid numerical satellite data.
- Include all four required bands.
- Follow the expected band ordering.

Example of loading an input file using NumPy:

```python
import numpy as np

satellite_data = np.load("satellite_data.npy")

print(satellite_data.shape)
print(satellite_data.dtype)
```

---

## 🌱 Applications and Usefulness

This project can support environmental monitoring and agricultural analysis in several ways:

### Agricultural Monitoring

Helps identify cropland, vegetation, bare soil, and other land-cover categories.

### Water-Related Analysis

Helps visualize water regions and their spatial relationship with surrounding land.

### Runoff Vulnerability Assessment

Highlights areas that may have greater potential vulnerability to agricultural runoff based on the model's classification and analysis rules.

### Environmental Planning

Can support preliminary assessment and help identify areas that may require closer environmental monitoring.

### Research and Education

Provides an example of combining satellite imagery, spectral indices, machine learning, and visualization for environmental analysis.

---

## 🔮 Future Improvements

Potential future improvements include:

- Support for additional satellite-data formats.
- Improved model accuracy using larger and more diverse datasets.
- Enhanced prediction evaluation and validation.
- More detailed environmental indicators.
- Improved visualization and reporting.
- Comparison of predictions across different satellite observations.

---

## ⚠️ Disclaimer

The generated runoff-risk maps represent model-based estimates derived from satellite-band information, land-cover classification, vegetation indices, and distance from detected water regions.

They should be treated as preliminary analytical outputs rather than direct measurements of runoff, soil erosion, or water pollution.

Actual runoff conditions can also depend on rainfall intensity, soil properties, slope, drainage, agricultural practices, and other environmental factors.

---

## 👨‍💻 Author

**Kushagra Singh**

GitHub: [kushagrawho](https://github.com/kushagrawho)

Project Repository: [Agricultural Runoff Monitoring Using Satellite Images](https://github.com/kushagrawho/Agricultural-Runoff-Monitoring)

Pre-trained Model: [Kaggle Dataset](https://www.kaggle.com/datasets/singhkushagra1b/agricultural-runoff-model)

---

⭐ If you find this project useful, consider giving the repository a star on GitHub!
