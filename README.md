# Pneumonia Detection Web App

Simple Flask website for detecting pneumonia from chest X‑ray images using four trained models:

`https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia`

Integrated models:
- `models/densenet.pth` (PyTorch DenseNet)
- `models/efficientnet.pth` (PyTorch EfficientNet)
- `models/vit_pneumonia_model/` (PyTorch Vision Transformer)
- `models/ensemble_model.pkl` (scikit-learn logistic regression ensemble)

The site:
- **Takes an image** (chest X‑ray) and optional **text notes** as input.
- **Sends the image to all three deep learning models**.
- **Combines model outputs through the ensemble model** for final decision.
- **Displays per-model outputs**, final label, and final severity score.

> **Important**: This is a  educational project only. It must **not** be used for real medical decisions.

---

## 1. Setup

### 1.1. Create a virtual environment (recommended)

```bash
cd pneumonia-detection
python -m venv .venv
.venv\Scripts\activate
```

### 1.2. Install dependencies

```bash
pip install -r requirements.txt
```

> On some machines, installing TensorFlow may require extra steps (CUDA, specific Python version, etc.). If you hit issues, check the official TensorFlow install guide for Windows.

### 1.3. Important: use a virtual environment

Use a **virtual environment** to avoid conflicts with your system Python (e.g. protobuf or numpy version clashes). In PowerShell:

```powershell
cd pneumonia-detection
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train_model.py
```

If you see `ImportError: cannot import name 'runtime_version' from 'google.protobuf'`, run:

```powershell
pip install "protobuf>=4.21.0,<5.0.0"
```

---

## 2. Download and prepare the dataset

1. Go to the Kaggle dataset page  
   `https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia`
2. Download and unzip it.
3. Place the extracted folder (usually named `chest_xray`) inside this project folder, so you have:

```text
pneumonia-detection/
  chest_xray/
    train/
      NORMAL/
      PNEUMONIA/
    val/
      NORMAL/
      PNEUMONIA/
    test/
      NORMAL/
      PNEUMONIA/
```

If your folder is somewhere else, remember its path (you can pass it to the training script).

---

## 3. Train the model

The model training script is `train_model.py`. By default it expects the dataset in a `chest_xray` folder under this project.

### 3.1. Run with default settings

```bash
python train_model.py
```

This will:
- Load images from `chest_xray/train` and `chest_xray/val`.
- Train a small CNN for a few epochs.
- Save the model to `models/pneumonia_model.h5`.

### 3.2. Custom dataset path or epochs (optional)

```bash
set DATASET_ROOT=full\path\to\chest_xray
set EPOCHS=10
python train_model.py
```

On PowerShell:

```powershell
$env:DATASET_ROOT="full\path\to\chest_xray"
$env:EPOCHS="10"
python train_model.py
```

---

## 4. Run the website

Make sure `models/pneumonia_model.h5` exists (created by the training step).

```bash
python app.py
```

The Flask dev server will start (by default on `http://127.0.0.1:5000`).

Open that URL in your browser.

---

## 5. Using the site

1. Open the page in your browser.
2. **Upload a chest X‑ray image** (JPG/PNG).
3. Optionally type some **patient notes** (e.g. symptoms).  
   - Currently, the notes are **displayed back to you for context** but are **not used by the model**, because the Kaggle dataset only contains images.
4. Click **Analyze**.

The result section shows:
- **Predicted label**: `Pneumonia` or `Normal`.
- **Severity score (0–1)**: this is the model’s probability of pneumonia.
- **Severity interpretation**:
  - `≥ 0.9` → **Very severe**
  - `0.7–0.9` → **Severe**
  - `0.4–0.7` → **Moderate**
  - `< 0.4` → **Mild / Normal**

---

## 6. Notes and limitations

- The CNN is intentionally simple (for a small demo). You can tweak the architecture, image size, and training parameters in `train_model.py`.
- The **severity score** is directly the model’s predicted probability that the image has pneumonia.
- This project is **not** a medical device and must not be used for real diagnoses.

