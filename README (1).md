# Malaria Detection from Red Blood Cell Images (CNN + Grad-CAM)

A convolutional neural network (CNN) that classifies microscope images of red blood cells as **healthy** or **malaria-infected**. It handles class imbalance, image noise and variability, and uses **Grad-CAM** heat-maps so medical experts can check what the model looked at.

Problem statement: Biocon Ltd. is working on automated diagnosis of blood samples. Develop an advanced CNN model to classify red blood cell images as healthy or malaria-infected, addressing class imbalance, image noise and variability, while incorporating model interpretability (e.g. Grad-CAM) to assist medical experts in validating predictions.

---

## Dataset

**NIH Malaria Cell Images** (U.S. National Library of Medicine)

- 27,558 single-cell images: 13,779 parasitized and 13,779 uninfected
- Also available on Kaggle as "Cell Images for Detecting Malaria"
- Downloaded automatically by the code from `https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip`

The original dataset is balanced (50/50). Real lab samples are not, so the code deliberately keeps only 25% of the infected images, giving roughly **80% healthy / 20% infected**. Set `SIMULATE_IMBALANCE = False` to use the full balanced data.

## How the requirements are addressed

| Requirement | Solution |
|---|---|
| Class imbalance | Simulated 80/20 data, class weights during training, evaluation with recall / precision / F1 instead of accuracy alone |
| Image noise | Random pixel noise added to training images |
| Variability (staining, lighting, orientation) | Random flip, rotation, zoom, brightness and contrast changes |
| Advanced CNN | 3 convolution layers, batch normalization, global average pooling, dropout, early stopping |
| Interpretability | Grad-CAM heat-maps on the last convolution layer |

## Pipeline

1. Load images and resize to 64 x 64
2. Simulate class imbalance
3. Split: 70% train, 15% validation, 15% test (same class ratio in each part)
4. Compute class weights (infected cells count about 2.5x more than healthy)
5. Augment training images (flip, rotate, zoom, brightness, contrast, noise)
6. Train the CNN with early stopping (stops when validation loss stops improving)
7. Evaluate on the unseen test set
8. Generate Grad-CAM heat-maps

## Model

```
Input 64x64x3 -> Rescaling (0-1)
-> Conv2D(32) -> BatchNorm -> MaxPool
-> Conv2D(64) -> BatchNorm -> MaxPool
-> Conv2D(128)  [named "last_conv", used by Grad-CAM]
-> GlobalAveragePooling -> Dropout(0.3)
-> Dense(1, sigmoid)  = probability the cell is infected
```

Loss: binary cross-entropy. Optimizer: Adam (learning rate 1e-3).

## How to run

### Option 1: Google Colab (recommended)

1. Upload `malaria_cnn.ipynb` to [Google Colab](https://colab.research.google.com)
2. Runtime > Change runtime type > GPU
3. Runtime > Run all (about 5 to 10 minutes)

### Option 2: Locally

```bash
pip install tensorflow scikit-learn matplotlib pillow
python malaria_cnn.py
```

## Output files

| File | Contents |
|---|---|
| `training_curve.png` | Training vs validation loss |
| `confusion_matrix.png` | Test set predictions vs true labels |
| `gradcam.png` | Original cells and Grad-CAM overlays, with predicted probability |
| `malaria_cnn.keras` | Trained model |

## Evaluation metrics

Accuracy is misleading on imbalanced data (a model that always says "healthy" would score about 80%), so the report focuses on:

- **Recall (infected):** of all truly infected cells, how many were caught. Missing an infection is the costly mistake.
- **Precision (infected):** of the cells flagged as infected, how many really were.
- **F1-score:** balance of precision and recall.
- **ROC-AUC:** how well the model separates the two classes at any threshold.

### Results

Fill these in from your own run:

| Metric | Value |
|---|---|
| Test accuracy | |
| Recall (infected) | |
| Precision (infected) | |
| F1-score (infected) | |
| ROC-AUC | |

## Grad-CAM (interpretability)

Grad-CAM shows which parts of an image pushed the model towards "infected". Red areas mean high influence. For a trustworthy prediction, the red area should sit on the purple parasite spot inside the cell. If it highlights the background or the cell edge, the prediction should be treated with suspicion. This lets a doctor validate the model instead of trusting it blindly.

## Limitations

- Trained on a single dataset (one microscope and staining setup). It needs validation on Biocon's own images before any real use.
- Classifies single, already-cropped cells. It does not find cells in a full blood smear.
- Intended as decision support for medical experts, not a replacement for them.

## Possible improvements

- Transfer learning with a pretrained model (e.g. ResNet, MobileNet)
- Tuning the decision threshold to prioritize recall
- Testing on images from other labs and microscopes
- Cell detection and segmentation on full blood smear images

## Project files

```
malaria_cnn.ipynb   Colab notebook (main file)
malaria_cnn.py      Same code as a plain Python script
README.md           This file
```

## Tech stack

Python, TensorFlow / Keras, scikit-learn, NumPy, Matplotlib, Pillow
