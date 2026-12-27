# Deep Learning Playground

A collection of hands-on deep learning implementations, experiments, and learning projects. This repository is my workspace for understanding neural networks by building them, testing ideas, studying the underlying concepts, and documenting what I learn along the way.

The goal is to keep related learning work organized in one place rather than creating a separate GitHub repository for every small experiment.

## Repository structure

```text
Deep-Learning-Playground/
│
├── cat_dog_classifier/
│   ├── .gitignore
│   ├── cat_dog_classifier.pt
│   ├── dog_vs_cat_classifier.py
│   └── README.md
│
├── cutomer_churn_prediction_using_ANN/
│   ├── Churn_Modelling.csv
│   ├── customer_churn_ANN.py
│   └── Readme.md
│
├── handwritten_digits_classification_using_ANN/
│   ├── mnist_classification_using_ANN.py
│   └── README.md
│
├── next word predictor/
│   ├── main.py
│   └── README.md
│
├── LICENSE
└── README.md
```

## Project index

| Project | Description | Status |
|---|---|---|
| [Customer Churn Prediction using ANN](cutomer_churn_prediction_using_ANN/Readme.md) | A feed-forward neural network built with TensorFlow/Keras to predict whether a bank customer will churn. Includes preprocessing, model training, evaluation, and learning-curve visualizations. | Initial implementation |
| [MNIST Digit Classification using ANN](handwritten_digits_classification_using_ANN/README.md) | A fully connected neural network built with TensorFlow/Keras to classify handwritten digits from the MNIST dataset. Explores image normalization, flattening, dense layers, softmax classification, and model evaluation. | Initial implementation |
| [Cat and Dog Image Classifier](cat_dog_classifier/README.md) | A CUDA-ready PyTorch CNN with 32, 64, and 128-filter convolutional layers, training/validation, test metrics, and a saved model checkpoint. | Initial implementation |
| [Next Word Predictor](next%20word%20predictor/README.md) | A word-level LSTM language model built with TensorFlow/Keras and trained on an FAQ corpus to predict and autocomplete multi-word sequences from seed prompts. | Initial implementation |

More projects and experiments will be added as I progress through deep learning concepts and try them in code.

## Topics and tools

This repository may include practical work involving:

- Artificial neural networks and multilayer perceptrons
- Convolutional neural networks (CNNs) and image classification
- Recurrent neural networks (LSTMs) and sequence modeling
- Forward propagation, loss functions, backpropagation, and gradient descent
- Activation functions, optimizers, and weight initialization
- Data preprocessing, model evaluation, and visualization
- Regularization and techniques for improving generalization
- Deep learning architectures and applications as I explore them

Primary tools currently used include **Python**, **NumPy**, **Pandas**, **scikit-learn**, **TensorFlow/Keras**, **PyTorch**, and **Matplotlib**. The exact dependencies will vary by project and should be documented in that project's README.

## Getting started

1. Clone the repository:

   ```bash
   git clone <repository-url>
   cd deep-learning-playground
   ```

2. Open the folder for the project you want to run in the repository root.

3. Follow that folder's README for its dataset, environment setup, dependencies, and run instructions.

## Notes

- Projects may use different Python or library versions. Check the project-level instructions rather than assuming one environment works for everything.
- Experiments and results may change as implementations are revisited and improved.
- Contributions are not currently the focus; this repository primarily documents my personal learning and experimentation.
