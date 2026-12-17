# Deep Learning — PR 4: Project A — CNN from Scratch (CIFAR-10 Image Classifier)

> **Project Choice Declaration:** **Project A — CNN from Scratch: CIFAR-10 Image Classifier**  
> **Institute:** Red & White Skill Education  
> **Subject:** Deep Learning · Practical Report 4 (PR 4)  
> **Author:** Jatin Kumar

---

## Project Overview

This project builds and compares Convolutional Neural Network (CNN) architectures on the **CIFAR-10** image classification benchmark in an easy, step-by-step progression — starting from manual `3×3` convolution with SciPy and classical **LeNet-5 (1998)**, advancing to a custom stacked-`3×3` VGG-style CNN, adding **Data Augmentation** (`ImageDataGenerator` & Keras preprocessing layers), and finishing with **Transfer Learning (`MobileNetV2` Feature Extraction + Fine-Tuning)** and a **Residual Block** in the Keras Functional API.

---

## Dataset — CIFAR-10

- **Source:** Built directly into TensorFlow/Keras via `tensorflow.keras.datasets.cifar10.load_data()` (originally collected by Alex Krizhevsky, Vinod Nair, and Geoffrey Hinton).
- **Size:** 60,000 RGB colour images of size `32×32×3` (`uint8`, pixel values `0–255`):
  - **Training Split:** 45,000 images (from the 50,000 training set)
  - **Validation Split:** 5,000 images (fixed 10% holdout for fair comparison)
  - **Test Set:** 10,000 images (1,000 per class)
- **10 Classes:** `0=Airplane`, `1=Automobile`, `2=Bird`, `3=Cat`, `4=Deer`, `5=Dog`, `6=Frog`, `7=Horse`, `8=Ship`, `9=Truck`
- **Preprocessing:** Normalised pixels to `[0.0, 1.0]` (`float32 / 255.0`) and one-hot encoded labels to `(N, 10)` using `keras.utils.to_categorical`.

---

## Six Core Topics Covered (Simple Explanations)

1. **CNN vs ANN & Convolution Operations (`Task A1 & A2`):**
   - A standard ANN flattens a `32×32×3` image into `3,072` separate numbers and loses all 2D spatial layout. A CNN slides shared `3×3` filters across the image, giving **translation invariance** with far fewer parameters (`9` shared weights vs `1,024` weights per channel in an MLP).
   - Manual `3×3` edge detection with `scipy.signal.convolve2d(..., mode='valid')` demonstrates the dot-product sliding operation (`32×32` $\to$ `30×30`), matching the formula $\lfloor (N - K)/S \rfloor + 1$. `SAME` padding zero-pads borders (`34×34`) to keep spatial dimensions unchanged (`32×32`), while `stride=2` halves dimensions (`32×32` $\to$ `16×16`).
2. **Pooling, Flatten & LeNet-5 (`Task A3`):**
   - `MaxPooling2D(2,2)` keeps the strongest edge activation in each `2×2` patch (`32×32` $\to$ `16×16`), whereas `AveragePooling2D(2,2)` takes the smoother mean. `Flatten()` converts `(16, 16, 16)` to a `4,096`-element 1D vector.
   - **LeNet-5 (1998)** is implemented from specification (`Conv2D(6, 5×5, tanh)` $\to$ `AvgPool` $\to$ `Conv2D(16, 5×5, tanh)` $\to$ `AvgPool` $\to$ `Flatten` $\to$ `Dense(120)` $\to$ `Dense(84)` $\to$ `Dense(10)`), with manual parameter verification matching `62,006` parameters.
3. **Backpropagation in CNN & Training (`Task A4`):**
   - Explains gradient flow backwards through Dense, Conv2D (input-patch correlation), **MaxPooling2D (max location switch — 100% gradient to the max index, 0 to the rest)**, **AveragePooling2D (equal `1/4` split)**, and Flatten (reshape).
   - Trained a custom stacked-`3×3` CNN (`175,018` parameters, using `GlobalAveragePooling2D`) with `EarlyStopping(patience=10, restore_best_weights=True)` and `ReduceLROnPlateau(factor=0.5, patience=5)`.
4. **Data Augmentation (`Task A5`):**
   - Applied random rotation, shifts, horizontal flips, and zoom using both `ImageDataGenerator` and built-in Keras preprocessing layers (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomTranslation`) to reduce the train/validation overfitting gap.
5. **Transfer Learning — Feature Extraction & Fine-Tuning (`Task A6.1–A6.5`):**
   - Resized CIFAR-10 images from `32×32` to `96×96` and scaled to `[-1, 1]` for ImageNet pre-trained **MobileNetV2** (`2,423,242` total parameters).
   - **Feature Extraction (`20` epochs):** Froze all `2,257,984` MobileNetV2 weights and trained only the `165,258`-parameter head (`lr=0.001`), reaching **85.22%** test accuracy.
   - **Fine-Tuning (`10` epochs):** Unfroze the top 30 MobileNetV2 layers (`1,691,658` trainable parameters) and trained at a very low `lr=1e-5` so pre-trained weights gently adapt without breaking, pushing test accuracy to **86.10%**.
6. **Non-Linear Architecture — Residual Block (`Task A6.6`):**
   - Built a skip-connection block in the Keras Functional API combining a `1×1` shortcut path with two `3×3` ReLU convolutions via `Add()`, demonstrating how ResNet-style bypass paths protect deep gradients from vanishing.

---

## Visual Results & Captions

### 1. CIFAR-10 Sample Grid & Pixel Normalisation
![CIFAR-10 Samples](plots/cifar10_samples.png)
*5×10 sample grid across all 10 CIFAR-10 classes. Visually similar pairs like Cat/Dog and Automobile/Truck are naturally harder to separate at `32×32` resolution.*

![Pixel Distribution](plots/pixel_distribution.png)
*Pixel intensity distribution before (`0–255` `uint8`) and after (`0.0–1.0` `float32`) normalisation for smooth gradient convergence.*

### 2. Convolution, Padding & Feature Maps
![Manual Convolution](plots/manual_convolution.png)
*Manual `3×3` Laplacian edge-detection convolution using SciPy (`32×32` $\to$ `30×30`).*

![16 Feature Maps](plots/feature_maps_conv2d.png)
*16 activation feature maps extracted from a single `Conv2D(16, (3,3), padding='same')` layer.*

![MaxPooling Feature Maps](plots/feature_maps_maxpool.png)
*Feature maps halved from `32×32` to `16×16` using `MaxPooling2D(2,2)` (retaining sharp edge activations).*

### 3. Custom CNN Training Curves, Confusion Matrix & Misclassifications
![CNN Training Curves](plots/cnn_training_curves.png)
*Custom CNN training vs validation loss and accuracy with `EarlyStopping` (Epoch 24) and `ReduceLROnPlateau` (Epoch 20) annotated (`Best Val Acc: 0.7808`).*

![Confusion Matrix](plots/cnn_confusion_matrix.png)
*10×10 confusion matrix on the 10,000-image CIFAR-10 test set (`77.14%` accuracy). Top confused pairs: `Cat <-> Dog` (290 errors), `Bird <-> Deer` (148 errors), and `Bird <-> Frog` (122 errors).*

![Misclassified Samples](plots/misclassified_samples.png)
*10 misclassified CIFAR-10 test images illustrating why low `32×32` resolution blurs fine animal and vehicle details.*

### 4. Data Augmentation
![Augmentation Grid](plots/augmentation_grid.png)
*Original CIFAR-10 horse image alongside 9 random `ImageDataGenerator` transformations.*

![Augmentation Comparison](plots/aug_comparison_curves.png)
*4-line comparison showing how `ImageDataGenerator` narrows the train-vs-validation overfitting gap compared to training without augmentation.*

![Keras Augmentation Comparison](plots/keras_aug_curves.png)
*Comparison of No Augmentation (`77.14%`), `ImageDataGenerator` (`76.59%`), and Keras Preprocessing Layers (`64.15%`, where `RandomRotation(0.1)` applies strong `±36°` rotations over 15 epochs).*

### 5. Transfer Learning & Final 6-Model Results
![Transfer Learning Curves](plots/transfer_learning_curves.png)
*Concatenated MobileNetV2 training history across 20 epochs of Feature Extraction (`Val Acc: 0.8602`) and 10 epochs of Fine-Tuning (`Val Acc: 0.8648`, starting at the vertical dashed line).*

![Results Comparison Chart](plots/results_table.png)
*Visual comparison of test accuracy and parameter count across all 6 models.*

---

## Final 6-Model Results Table

| Model | Architecture | Augmentation | Transfer Learning | Test Accuracy | Parameters |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **LeNet-5 (Task A3.3)** | 2 Conv(5×5) + AvgPool + 3 Dense (`tanh`) | None | None (Scratch) | 53.00% | 62,006 |
| **CNN Scratch No Aug (Task A4)** | 5 Conv(3×3) + MaxPool + GAP + Dense | None | None (Scratch) | 77.14% | 175,018 |
| **CNN Scratch + Aug (Task A5.3)** | 5 Conv(3×3) + MaxPool + GAP + Dense | `ImageDataGenerator` | None (Scratch) | 76.59% | 175,018 |
| **CNN + Keras Aug Layers (Task A5.4)** | 5 Conv(3×3) + MaxPool + GAP + Dense | Keras Preprocessing Layers | None (Scratch) | 64.15% | 175,018 |
| **MobileNetV2 Feature Extraction (Task A6.3)** | MobileNetV2 (frozen) + GAP + Dense(128) | None | Feature Extraction | 85.22% | 2,423,242 |
| **MobileNetV2 Fine-Tuned (Task A6.4)** | MobileNetV2 (top-30 unfrozen) + Head | None | Fine-Tuning (`lr=1e-5`) | **86.10%** | 2,423,242 |

---

## Repository Structure

```text
Project 4/
├── DL_PR4A.ipynb                      # Complete executed Jupyter Notebook (Tasks A1–A6)
├── DL_PR4A.html                       # Exported HTML report of the executed notebook
├── requirements.txt                   # Python dependencies
├── README.md                          # Project documentation & results
├── models/
│   ├── cifar10_custom_cnn.h5          # Custom CNN baseline (77.14%)
│   ├── cifar10_cnn_augmented.h5       # Custom CNN + ImageDataGenerator (76.59%)
│   ├── cifar10_cnn_keras_aug.h5       # Custom CNN + Keras Augmentation Layers (64.15%)
│   ├── cifar10_mobilenetv2_finetuned.h5  # Fine-tuned MobileNetV2 (86.10%)
│   └── cifar10_best_model.h5          # Best performing saved model (86.10%)
└── plots/
    ├── cifar10_samples.png
    ├── pixel_distribution.png
    ├── manual_convolution.png
    ├── zero_padding_demo.png
    ├── feature_maps_conv2d.png
    ├── feature_maps_before_pool.png
    ├── feature_maps_maxpool.png
    ├── feature_maps_avgpool.png
    ├── cnn_training_curves.png
    ├── cnn_confusion_matrix.png
    ├── misclassified_samples.png
    ├── augmentation_grid.png
    ├── aug_comparison_curves.png
    ├── keras_aug_curves.png
    ├── transfer_learning_curves.png
    └── results_table.png
```

---

## Setup & Usage

```bash
git clone https://github.com/JATINKUMAR2005/Deep-Learning-PROJECT-4-Deep-Learning-PR-4-Project-A-CNN-from-Scratch-CIFAR-10-Image-Classifier-.git
cd Deep-Learning-PROJECT-4-Deep-Learning-PR-4-Project-A-CNN-from-Scratch-CIFAR-10-Image-Classifier-
pip install -r requirements.txt
jupyter notebook DL_PR4A.ipynb
```

---

## Video

- **File Naming Convention:** `DL_PR4A_JatinKumar_GRID.mp4`
- **Duration & Format:** 5–10 minutes (`MP4` or `MOV`, `< 500 MB`) with webcam picture-in-picture overlay and screen recording of `DL_PR4A.ipynb`.
- **Video Link:** *[Add your Google Drive ("Anyone with the link can view") or Unlisted YouTube link here after uploading]*
- **Key Concepts Explained in Video:**
  1. Why CNNs preserve 2D spatial structure until flattening after feature extraction
  2. `VALID` vs `SAME` padding and the output size formula
  3. Why `MaxPooling2D` passes 100% of the gradient only to the max index and zeros the rest
  4. LeNet-5's historical role and differences from modern CNNs
  5. How Data Augmentation reduces overfitting
  6. Feature Extraction vs Fine-Tuning (frozen layers and why Fine-Tuning requires `lr=1e-5`)
  7. How Residual skip connections prevent vanishing gradients in deep networks

---

## Tools Used

Python 3, TensorFlow 2.x / Keras, NumPy, Pandas, Matplotlib, Seaborn, SciPy, Scikit-learn, Jupyter Notebook (`nbconvert`)
