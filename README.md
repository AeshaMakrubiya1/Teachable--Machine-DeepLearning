# CIFAR-10 Image Classification with Convolutional Neural Networks 🌐

A practical deep-learning project that explores image classification on the **CIFAR-10** dataset. The notebook builds and evaluates convolutional neural networks (CNNs), demonstrates core convolution operations, compares data-augmentation strategies, and applies transfer learning with MobileNetV2.

## Project overview

The goal is to classify small colour images into one of ten object categories. The project progresses from dataset exploration and CNN fundamentals to model training, evaluation, and transfer learning.

### CIFAR-10 classes

- Airplane
- Automobile
- Bird
- Cat
- Deer
- Dog
- Frog
- Horse
- Ship
- Truck

## Dataset

The project uses the CIFAR-10 dataset provided by `tensorflow.keras.datasets`.

| Split | Images | Image dimensions |
|---|---:|---|
| Training | 50,000 | 32 × 32 × 3 |
| Test | 10,000 | 32 × 32 × 3 |
| Classes | 10 | — |

Images are converted to `float32` and normalized from the 0–255 pixel range to 0–1. Labels are also converted to one-hot encoded vectors for categorical classification.

## Models and recorded results

The following test accuracies are taken from the saved notebook outputs. They are included as a reference for the recorded run; results can vary with software versions, hardware, and training conditions.

| Model | Approach | Test accuracy |
|---|---|---:|
| Custom CNN | Trained from scratch | 78.28% |
| Custom CNN + ImageDataGenerator | Training-time image augmentation | 82.04% |
| Custom CNN + Keras augmentation | Augmentation layers in the model | 78.62% |
| MobileNetV2 | Frozen feature extractor | 85.73% |
| MobileNetV2 | Fine-tuned top 30 layers | **89.44%** |

**Best recorded result:** MobileNetV2 fine-tuning achieved 89.44% test accuracy in the saved notebook run.

The LeNet-5-style architecture is defined and summarized in the notebook, but it is not trained or evaluated in the recorded workflow. The results table therefore does not report a LeNet-5 accuracy.

## Model architecture details

### Custom CNN

The custom CNN uses:
- Two 32-filter convolution layers
- Max pooling
- Two 64-filter convolution layers
- Max pooling
- A 128-filter convolution layer
- Global average pooling
- A 256-unit dense layer
- A 10-unit softmax output layer

The notebook includes a parameter-count check to keep this model below two million parameters.

### MobileNetV2 transfer learning

The transfer-learning workflow:
1. Resizes CIFAR-10 images to 96 × 96.
2. Loads MobileNetV2 with ImageNet weights and excludes its original classification head.
3. Freezes the pretrained base and trains a new classification head.
4. Unfreezes the top 30 base-model layers and fine-tunes with a lower learning rate.

## Technology stack

- Python
- TensorFlow and Keras
- NumPy
- pandas
- Matplotlib
- scikit-learn
- SciPy

## 📸 Preview
![Img](Img.png)

## Getting started

### 1. Clone or download the project

Place `Teachable_machine.ipynb` in your working directory.

### 2. Install dependencies

```bash
pip install tensorflow numpy pandas matplotlib scikit-learn scipy jupyter
```

### 3. Launch Jupyter

```bash
jupyter notebook
```

Open `Teachable_machine.ipynb` and run the notebook cells in order.

The first run downloads CIFAR-10 through Keras. The transfer-learning section also requires access to the pretrained MobileNetV2 ImageNet weights, which Keras may download automatically.

## Configuration

The notebook defines the main training settings near the beginning:

| Setting | Default |
|---|---:|
| Random seed | 42 |
| Batch size | 64 |
| Baseline CNN maximum epochs | 100 |
| Augmented CNN maximum epochs | 100 |
| MobileNetV2 feature-extraction epochs | 20 |
| MobileNetV2 fine-tuning epochs | 10 |
| MobileNetV2 input size | 96 × 96 |

Early stopping monitors validation loss and restores the best weights. A learning-rate reduction callback lowers the learning rate when validation loss stops improving.


## Future improvements

- Use a dedicated validation split consistently across all model experiments.
- Tune learning rates, batch sizes, and augmentation strengths systematically.
- Add per-class performance comparisons for every model.
- Save the best trained model and document its inference procedure.
- Compare additional architectures under the same training and evaluation protocol.

