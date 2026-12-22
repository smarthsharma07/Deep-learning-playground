# Cat and Dog Image Classifier

A CNN that classifies images as cats or dogs. It uses PyTorch, supports CUDA
training on an NVIDIA GPU, and reports loss, accuracy, precision, recall,
F1 score, and ROC AUC.

## Dataset

The images are arranged in class folders:

```text
cat_dog_classifier/
├── train/
│   ├── cats/
│   └── dogs/
└── test/
    ├── cats/
    └── dogs/
```

The training script uses 80% of the training images for training and 20% for
validation. The test folders are used for final evaluation.

**Dataset credit:** Dogs vs. Cats image dataset from Kaggle:
[Kaggle Dogs vs. Cats competition](https://www.kaggle.com/c/dogs-vs-cats/data).
Please follow Kaggle's dataset terms and attribution requirements.

## Model

The CNN has three convolutional layers with 32, 64, and 128 filters,
respectively. Each uses ReLU activation and max pooling. Global average pooling
and a dense classifier produce the cat/dog prediction.

On CUDA, training uses automatic mixed precision. The default batch size is
1024 at 128 x 128 image resolution, chosen after testing the model on a 6 GB
RTX 3050. If another process is using GPU memory or you get an out-of-memory
error, lower the batch size (for example, `--batch-size 512`).

## Requirements

- Python
- PyTorch built with CUDA support for NVIDIA GPU training
- NumPy
- Pillow
- scikit-learn

To check whether your selected Python environment can access CUDA:

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

## Run

Open PowerShell in this folder and run:

```powershell
python .\dog_vs_cat_classifier.py
```

The script trains for up to 20 epochs by default, uses early stopping, evaluates
the best validation checkpoint on the test set, and saves the checkpoint as
`cat_dog_classifier.pt`.

Optional settings:

```powershell
python .\dog_vs_cat_classifier.py --epochs 10 --batch-size 512
python .\dog_vs_cat_classifier.py --image-size 160 --output .\models\cat_dog.pt
```

The default data directory is this script's folder. Use `--data-dir` if the
`train/` and `test/` folders are elsewhere. The script requires CUDA unless
`--allow-cpu` is specified.

## Reported test metrics

Metrics from the reported test run:

| Metric | Score |
| --- | ---: |
| Loss | 0.5774 |
| Accuracy | 0.6896 |
| Precision | 0.6759 |
| Recall | 0.7284 |
| F1 score | 0.7012 |
| ROC AUC | 0.7681 |
