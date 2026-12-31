# PlantVillage MobileNetV2 Leaf Classifier

A binary image-classification project that detects whether a plant leaf is **healthy** or **diseased**. It uses transfer learning with MobileNetV2, two-stage training, data augmentation, and a held-out test set.

## Project preview

| Training curve | Confusion matrix |
|---|---|
| ![Accuracy and loss curve](assets/accuracy_curve.png) | ![Confusion matrix](assets/confusion_matrix_graph.png) |

| Healthy examples | Diseased examples |
|---|---|
| ![Healthy and diseased input samples](assets/input_sample.png) | ![Misclassified test examples](assets/confusion_matrix.png) |

### Sample predictions

| Diseased | Diseased | Healthy |
|---|---|---|
| ![Diseased prediction](assets/sample_prediction_1.png) | ![Diseased prediction](assets/sample_prediction_2.png) | ![Healthy prediction](assets/sample_prediction_3.png) |

## Dataset

The project downloads the original PlantVillage dataset from the public GitHub repository:

https://github.com/spMohanty/PlantVillage-Dataset

Each image is assigned to one of two binary classes:

- `0` - Healthy
- `1` - Diseased

A category is classified as healthy when its original category name ends with `healthy`; all remaining categories are classified as diseased.

The script builds a balanced subset of **5,000 images** by sampling up to **2,500 images from each class**. The data is split with stratification:

| Split | Images |
|---|---:|
| Training | 3,500 |
| Validation | 750 |
| Test | 750 |

The test set is held out and never used for training or early stopping.

## Preprocessing and augmentation

1. Download `PlantVillage-Dataset.zip` when it is not already present.
2. Read images directly from the ZIP archive.
3. Convert all images to RGB.
4. Resize images to `128 x 128`.
5. Shuffle and balance the healthy/diseased records.
6. Split the balanced data into train, validation, and test sets.
7. During training, apply horizontal/vertical flips, rotations up to 10%, and zoom up to 10%.
8. Rescale pixel values from `[0, 255]` to `[-1, 1]`, as required by MobileNetV2.

## Model architecture

The model uses transfer learning:

- MobileNetV2 pretrained on ImageNet
- Original classifier head removed (`include_top=False`)
- Global average pooling
- Dropout with a rate of `0.3`
- One sigmoid output neuron

Prediction rule:

- Probability greater than `0.5` = Diseased
- Probability equal to or below `0.5` = Healthy

### Training approach

**Phase 1 - Train the classifier head**

- Freeze the ImageNet MobileNetV2 base
- Train for up to 10 epochs
- Adam optimizer with learning rate `1e-3`
- Binary cross-entropy loss
- Early stopping on validation loss with patience 3
- Learning-rate reduction on validation-loss plateau

**Phase 2 - Fine-tune the model**

- Unfreeze MobileNetV2 starting from layer 100
- Keep all earlier base layers frozen
- Keep batch-normalization layers frozen
- Train for up to 15 epochs
- Adam optimizer with learning rate `1e-5`
- Early stopping on validation loss with patience 4

## Results

The generated confusion matrix contains 750 test examples:

- True positives (diseased): 367
- True negatives (healthy): 374
- False positives: 1
- False negatives: 8
- Test accuracy: **98.80%**

For the exact run represented by the repository assets:

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Healthy | 0.979 | 0.997 | 0.988 |
| Diseased | 0.997 | 0.979 | 0.988 |

ROC-AUC is calculated in the script, but it is not reported in the checked-in assets.

## Repository structure

```text
plantvill/
├── src/
│   └── plantvillage_mobilenet.py
├── notebooks/
│   └── plantvillage_mobilenet.ipynb
├── models/
│   └── plant_disease_mobilenetv2.keras
├── assets/
│   ├── accuracy_curve.png
│   ├── confusion_matrix.png
│   ├── confusion_matrix_graph.png
│   ├── input_sample.png
│   ├── sample_prediction_1.png
│   ├── sample_prediction_2.png
│   └── sample_prediction_3.png
├── requirements.txt
└── README.md
```

## Setup

### Requirements

- Python 3.10 or 3.11
- pip
- Internet access for the first dataset download
- Enough disk space for the ZIP, extracted arrays, and TensorFlow model

### Local installation

```bash
git clone https://github.com/shakibul-edu/plantvill.git
cd plantvill
python -m venv .venv
```

Activate the virtual environment:

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**macOS/Linux**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the project

### Run the Python script

From the repository root:

```bash
python src/plantvillage_mobilenet.py
```

The script will:

- Download the PlantVillage dataset if needed
- Sample and split the images
- Train and fine-tune the model
- Evaluate it on the test set
- Save `plant_disease_mobilenetv2.keras` in the repository root

Training requires a TensorFlow-compatible CPU or GPU. First-time setup must also download pretrained MobileNetV2 weights.

### Run the notebook

Open the notebook in Jupyter or Google Colab:

```bash
jupyter notebook notebooks/plantvillage_mobilenet.ipynb
```

The notebook is designed for an interactive workflow and contains the complete training and evaluation pipeline. The script and notebook use the same preprocessing, model, and two-stage training approach.

## Predict on a custom image

The script and notebook define `predict_leaf(image_source, threshold=0.5)`. It accepts a local file path or raw image bytes.

```python
import tensorflow as tf
from PIL import Image
import numpy as np

model = tf.keras.models.load_model("models/plant_disease_mobilenetv2.keras")

def predict_leaf(image_path):
    image = Image.open(image_path).convert("RGB").resize((128, 128))
    array = np.expand_dims(np.asarray(image, dtype=np.uint8), axis=0)
    disease_probability = float(model.predict(array, verbose=0)[0][0])
    label = "Diseased" if disease_probability > 0.5 else "Healthy"
    confidence = disease_probability if disease_probability > 0.5 else 1 - disease_probability
    print(f"{label}: {confidence * 100:.1f}%")

predict_leaf("path/to/leaf.jpg")
```

## Notes

- The script follows the Kaggle/PlantVillage category convention and creates only a binary label; it does not classify the specific crop disease.
- Training and evaluation are randomized with fixed seeds for sampling and splits where applicable.
- In Google Colab, the script can additionally save the model to Google Drive and download it.
- The repository model is a trained artifact; retraining is optional if you only want to run inference.
