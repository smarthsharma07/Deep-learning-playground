# MNIST Digit Classification — ANN Playground

A small deep-learning practice project exploring how a **fully connected Artificial Neural Network (ANN)** can classify handwritten digits from the MNIST dataset.

This is a learning playground rather than an attempt to build or tune the best possible MNIST model. The goal is to get familiar with the basic TensorFlow/Keras workflow: loading image data, normalizing pixel values, building a neural network, training it, and evaluating its predictions.

## What this project does

- Loads the MNIST handwritten-digit dataset using `tf.keras.datasets`.
- Displays a sample image.
- Normalizes pixel values from the range `0–255` to `0–1`.
- Builds and trains a simple feed-forward ANN.
- Evaluates predictions on the test set using accuracy, a classification report, and a confusion matrix.
- Plots training and validation loss and accuracy.
- Runs a prediction on an individual test image.

## Model architecture

The model uses a straightforward dense network:

```text
28 × 28 image
      │
   Flatten
      │
 Dense(128, ReLU)
      │
  Dense(32, ReLU)
      │
 Dense(10, Softmax)
      │
 Predicted digit (0–9)
```

The `Flatten` layer converts each `28 × 28` image into a vector of 784 values. The final layer has 10 outputs, one for each digit. `Softmax` converts those outputs into class probabilities.

## Dataset

The project uses the [MNIST database of handwritten digits](https://keras.io/api/datasets/mnist/), loaded directly through Keras:

```python
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
```

The dataset is downloaded automatically the first time this code runs, so there is no need to add the dataset files to this repository.

## Getting started

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd mnist-ann-playground
```

### 2. Create and activate a virtual environment (recommended)

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install tensorflow numpy matplotlib scikit-learn
```

### 4. Run the script

Save the Python implementation in the repository as `mnist_ann.py`, then run:

```bash
python mnist_ann.py
```

The script will train the ANN, print the evaluation metrics, display the learning curves, and show an example prediction. The first run may take longer because Keras needs to download MNIST.

## Example result

One run of this implementation achieved:

| Metric | Result |
|---|---:|
| Test accuracy | **97.67%** |

This is an observed result from one run, not a fixed guarantee. Results can vary with training conditions and software versions. The project is intended for learning and experimentation, not as a tuned benchmark model.

## Concepts explored

- Image tensors and the MNIST dataset
- Pixel normalization
- Flattening image inputs
- Dense layers and ReLU activation
- Softmax output for multi-class classification
- Sparse categorical cross-entropy
- Training versus validation metrics
- Accuracy, precision, recall, F1-score, and confusion matrices
- Making predictions on individual images

## Repository structure

```text
mnist-ann-playground/
├── mnist_classification_using_ANN.py
└── README.md
```

## Possible next step

Use this ANN as a simple starting point, then build a CNN version of the MNIST classifier and compare how the two approaches learn from image data.

---
