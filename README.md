# Industrial Surface Defect Detection Using Deep Learning

An AI-powered industrial surface inspection system that detects and segments defects in manufacturing images using deep learning.

The application combines **SegFormer-B2, SegFormer-B4, and a custom U-Net** through weighted ensemble learning to identify four defect categories at pixel level.

<p align="center">
  <a href="https://industrial-defect-detection-iszsjafxdcgdgmmbmajrp2.streamlit.app/">
    <strong>🚀 Try the Live Application</strong>
  </a>
  |
  <a href="https://github.com/25ds1000054-crypto/Industrial-defect-detection">
    <strong>GitHub Repository</strong>
  </a>
</p>

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Application Features](#2-application-features)
3. [Model Architecture](#3-model-architecture)
4. [Ensemble Learning](#4-ensemble-learning)
5. [Test-Time Augmentation](#5-test-time-augmentation)
6. [Image Preprocessing](#6-image-preprocessing)
7. [Defect Segmentation and Thresholding](#7-defect-segmentation-and-thresholding)
8. [Evaluation Results](#8-evaluation-results)
9. [Technology Stack](#9-technology-stack)
10. [Project Structure](#10-project-structure)
11. [Installation and Local Execution](#11-installation-and-local-execution)
12. [Using the Application](#12-using-the-application)
13. [Deployment](#13-deployment)
14. [Future Improvements](#14-future-improvements)
15. [Key Learnings](#15-key-learnings)
16. [Author](#16-author)

---

## 1. Project Overview

Traditional industrial quality inspection often relies on manual inspection or conventional image-processing techniques. These approaches can be time-consuming and may struggle to identify small or irregular surface defects.

This project implements a deep learning-based image segmentation system that:

- Accepts industrial surface images as input.
- Detects four different defect categories.
- Generates pixel-level segmentation masks.
- Combines predictions from three deep learning models.
- Uses test-time augmentation to improve prediction robustness.
- Displays detected defects and visual segmentation results through a Streamlit web application.

### Defect Categories

The system identifies four defect classes:

| Class | Description |
|---|---|
| Defect A | First defect category |
| Defect B | Second defect category |
| Defect C | Third defect category |
| Defect D | Fourth defect category |

Each category is predicted independently using a multi-label segmentation approach. Multiple defect categories can be present in the same image.

### Live Application

**[🚀 Open Industrial Surface Defect Detection](https://industrial-defect-detection-iszsjafxdcgdgmmbmajrp2.streamlit.app/)**

---

## 2. Application Features

The Streamlit application provides an interactive interface for industrial surface defect inspection.

| Feature | Description |
|---|---|
| Image Upload | Upload an industrial surface image for inspection |
| Image Preprocessing | Convert, resize and normalize the input image |
| Multi-model Inference | Generate predictions using three trained models |
| Test-Time Augmentation | Use original and horizontally flipped image predictions |
| Weighted Ensemble | Combine predictions from all three models |
| Multi-class Segmentation | Generate four independent defect masks |
| Thresholding | Apply class-specific probability thresholds |
| Visualization | Display individual masks and combined defect overlays |

---

## 3. Model Architecture

Three models are used to build the final ensemble.

### SegFormer-B2

SegFormer-B2 is a transformer-based semantic segmentation architecture.

**Why it was selected:**

- Captures contextual information across the image.
- Uses a hierarchical transformer encoder.
- Provides a balance between model complexity and performance.

### SegFormer-B4

SegFormer-B4 is a larger variant of the SegFormer architecture.

**Why it was selected:**

- Captures complex visual features.
- Provides complementary predictions to SegFormer-B2.
- Achieved the best individual validation performance among the three models in this project.

### Custom U-Net

U-Net is a convolutional neural network designed for image segmentation.

**Why it was selected:**

- Captures local spatial features.
- Uses an encoder-decoder architecture.
- Skip connections help preserve spatial information.
- Provides complementary predictions to transformer-based models.

### Model Comparison

| Model | Validation Macro Dice |
|---|---:|
| SegFormer-B2 | 0.61849 |
| SegFormer-B4 | 0.62872 |
| Custom U-Net | 0.52055 |
| **Weighted Ensemble** | **0.69319** |

The ensemble achieved a better validation result than the individual models.

*Note: These are the validation results recorded during model experimentation. They should not be interpreted as guaranteed performance on every unseen dataset.*

---

## 4. Ensemble Learning

Instead of relying on a single model, predictions from all three models are combined using weighted averaging.

### Ensemble Weights

| Model | Weight |
|---|---:|
| SegFormer-B2 | 0.24 |
| SegFormer-B4 | 0.56 |
| Custom U-Net | 0.20 |

The ensemble prediction is calculated as:

\[
P_{ensemble} =
0.24P_{B2} + 0.56P_{B4} + 0.20P_{UNet}
\]

Where:

- \(P_{B2}\) represents SegFormer-B2 probabilities.
- \(P_{B4}\) represents SegFormer-B4 probabilities.
- \(P_{UNet}\) represents U-Net probabilities.

The weights were selected based on model validation performance and experimentation.

---

## 5. Test-Time Augmentation

Horizontal flip test-time augmentation (TTA) is applied during inference.

### Process

1. Generate predictions using the original image.
2. Flip the image horizontally.
3. Generate predictions using the flipped image.
4. Flip the resulting prediction back to its original orientation.
5. Average both predictions.

\[
P_{TTA} =
\frac{P_{original} + P_{flipped}}{2}
\]

This provides additional predictions from a transformed version of the same image without retraining the models.

---

## 6. Image Preprocessing

The input images undergo the following preprocessing steps:

1. Convert the input image to grayscale.
2. Resize the image to 128 × 800.
3. Convert the grayscale image into three channels.
4. Normalize using ImageNet mean and standard deviation.
5. Convert the image into a PyTorch tensor.
6. Pass the tensor to the trained models.

### Input Dimensions

| Property | Value |
|---|---|
| Height | 128 |
| Width | 800 |
| Channels | 3 |

### ImageNet Normalization

```python
mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]
```

---

## 7. Defect Segmentation and Thresholding

The model generates probability maps for all four defect categories.

Sigmoid activation converts model logits into probabilities between 0 and 1.

Each class uses an independent threshold:

| Defect Class | Threshold |
|---|---:|
| Defect A | 0.25 |
| Defect B | 0.15 |
| Defect C | 0.45 |
| Defect D | 0.50 |

A pixel is classified as defective when its predicted probability is greater than or equal to its corresponding class threshold.

```python
mask = probabilities >= threshold
```

The resulting binary masks are used to calculate the number of detected pixels and generate visual segmentation outputs.

---

## 8. Evaluation Results

The models were evaluated using the Dice coefficient, which measures the overlap between predicted segmentation masks and ground-truth masks.

\[
Dice = \frac{2|A \cap B|}{|A| + |B|}
\]

Where:

- A represents the predicted mask.
- B represents the ground-truth mask.

### Recorded Results

| Evaluation | Score |
|---|---:|
| SegFormer-B2 | 0.61849 |
| SegFormer-B4 | 0.62872 |
| Custom U-Net | 0.52055 |
| **Weighted Ensemble** | **0.69319** |
| Public Competition Score | **0.68363** |

The weighted ensemble provided the strongest recorded validation performance.

---

## 9. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Model Architectures | SegFormer, U-Net |
| Transformer Models | Hugging Face Transformers |
| Image Processing | NumPy, Pillow |
| Visualization | Matplotlib |
| Web Application | Streamlit |
| Version Control | Git, GitHub |
| Large Model Storage | Git LFS |
| Deployment | Streamlit Community Cloud |

---

## 10. Project Structure

```text
Industrial-defect-detection/
│
├── backend/
│   ├── app.py
│   ├── inference.py
│   └── model_architectures.py
│
├── Models/
│   ├── best_segformer_b2.zip
│   ├── best_segformer_b4.zip
│   └── best_unet_scratch.zip
│
├── requirements.txt
├── .gitattributes
└── README.md
```

### Important Files

| File | Responsibility |
|---|---|
| `backend/app.py` | Streamlit application interface |
| `backend/inference.py` | Image preprocessing, model loading, TTA and ensemble inference |
| `backend/model_architectures.py` | Model architecture definitions |
| `Models/` | Trained model checkpoints |
| `requirements.txt` | Python dependencies |
| `.gitattributes` | Git LFS tracking configuration |

---

## 11. Installation and Local Execution

Follow these steps to run the application locally.

### Prerequisites

- Python 3.13.14 (local development environment used)
- Git
- Git LFS

### Step 1: Clone the Repository

```bash
git clone https://github.com/25ds1000054-crypto/Industrial-defect-detection.git

cd Industrial-defect-detection
```

### Step 2: Download Model Checkpoints

The trained model checkpoints are stored using Git Large File Storage (Git LFS).

Initialize Git LFS and pull the model files:

```bash
git lfs install
git lfs pull
```

Verify that the model checkpoint files are available inside the `Models` directory.

**Note:** The checkpoint filenames use the `.zip` extension, but the files are loaded directly as PyTorch checkpoints in the inference code. Do not extract them.

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
streamlit run backend/app.py
```

The application will be available at:

```text
http://localhost:8501
```

---

## 12. Using the Application

1. Open the deployed application.
2. Upload an industrial surface image.
3. Start the prediction process using the application interface.
4. Wait for the ensemble models to generate predictions.
5. Review the defect detection results.
6. Inspect individual segmentation masks.
7. View the combined defect overlay.

### Live Demo

**[🚀 Open Industrial Defect Detection Application](https://industrial-defect-detection-iszsjafxdcgdgmmbmajrp2.streamlit.app/)**

---

## 13. Deployment

The application is deployed using **Streamlit Community Cloud**.

### Deployment Workflow

1. Store the project source code in GitHub.
2. Track large model checkpoints using Git LFS.
3. Configure Python dependencies through `requirements.txt`.
4. Connect the GitHub repository to Streamlit Community Cloud.
5. Set the application entry point to `backend/app.py`.
6. Deploy the application.

The deployed application loads the trained checkpoints and performs inference when an image is submitted.

### Deployment Information

| Property | Value |
|---|---|
| Hosting Platform | Streamlit Community Cloud |
| Source Repository | GitHub |
| Application Entry Point | `backend/app.py` |
| Model Storage | Git LFS |
| Application URL | [Open Live App](https://industrial-defect-detection-iszsjafxdcgdgmmbmajrp2.streamlit.app/) |

*Note: Streamlit Community Cloud's free hosting may put inactive applications to sleep. The application can restart when a visitor accesses it.*

---

## 14. Future Improvements

Potential enhancements include:

- Improve segmentation performance for underrepresented defect classes.
- Experiment with additional segmentation architectures.
- Optimize inference speed and memory consumption.
- Add downloadable segmentation masks.
- Add prediction confidence visualization.
- Improve model monitoring and error handling.
- Explore more reliable always-on deployment infrastructure.

---

## 15. Key Learnings

Through this project, I gained practical experience in:

- Image segmentation and pixel-level classification.
- Transformer-based segmentation architectures.
- CNN-based encoder-decoder architectures.
- Multi-model ensemble learning.
- Test-time augmentation.
- Class-specific probability thresholding.
- PyTorch model inference and checkpoint management.
- Building ML applications using Streamlit.
- Git and GitHub version control.
- Managing large model checkpoints using Git LFS.
- Deploying machine learning applications using Streamlit Community Cloud.

---

## 16. Author

**Saran A R**

GitHub: [25ds1000054-crypto](https://github.com/25ds1000054-crypto)

---

⭐ If you find this project useful, consider giving the repository a star!

