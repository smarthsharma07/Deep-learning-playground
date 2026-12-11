# Customer Churn Prediction using an Artificial Neural Network

A beginner-friendly binary classification project that uses TensorFlow/Keras to predict whether a bank customer is likely to leave (`Exited = 1`) or stay (`Exited = 0`). The project is implemented in a single Python script and uses a CSV dataset.

## Project structure

Keep the Python script and dataset in the same directory:

```text
customer-churn-ann/
├── customer_churn_Ann.py
├── Churn_Modelling.csv
└── README.md
```

## What the project does

1. Loads the customer churn dataset with Pandas.
2. Removes identifier columns (`RowNumber`, `CustomerId`, and `Surname`).
3. One-hot encodes the categorical features `Geography` and `Gender`.
4. Separates the predictors (`X`) from the target column (`Exited`).
5. Splits the data into training and test sets.
6. Standardizes the features using `StandardScaler`. The scaler is fitted on the training data and then applied to the test data.
7. Builds and trains a feed-forward neural network using TensorFlow/Keras, with a sigmoid output for binary classification.
8. Evaluates predictions and plots training/validation loss and accuracy.

## Dataset

- `Churn_Modelling.csv` The dataset has been taken from `kaggle.com` as a sample dataset. The link to the dataset is provided below: 
`https://www.kaggle.com/datasets/rjmanoj/credit-card-customer-churn-prediction?resource=download`

## Requirements

- Python 3.9 or later
- NumPy
- Pandas
- scikit-learn
- TensorFlow
- Matplotlib

Install the dependencies:

```bash
python -m pip install numpy pandas scikit-learn tensorflow matplotlib
```

## Run

1. Clone or download this repository.
2. Put `Churn_Modelling` in the project directory.
3. Install the dependencies listed above.
4. Run the script:

```bash
python customer_churn_ann.py
```

The script prints a preview of the processed data, model summary, evaluation metrics, classification report, and confusion matrix. It also displays training and validation loss/accuracy plots.

## Evaluation

In the run shown during development, the model achieved **85.9% test accuracy** on a 20% hold-out test split. The classification report for that run showed:

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| 0 — Stayed | 0.88 | 0.95 | 0.91 |
| 1 — Churned | 0.72 | 0.50 | 0.59 |

These are results from one run, not a guaranteed benchmark. Accuracy alone can be misleading when churn classes are imbalanced, so precision, recall, and F1-score especially for the churn class should also be considered.

## Notes

- The model is trained on standardized features; use the same fitted scaler to transform any new customer data before making predictions.
- The default binary classification threshold is 0.5. Changing it affects the precision/recall trade-off.
- For reproducible results, set seeds for Python, NumPy, and TensorFlow in the script.
