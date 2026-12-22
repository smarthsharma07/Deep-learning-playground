import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split


SEED = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class CatDogDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(
        self, root: Path, image_size: int, class_names: list[str] | None = None
    ) -> None:
        self.root = root
        self.image_size = image_size
        discovered_classes = sorted(
            path.name for path in root.iterdir() if path.is_dir()
        )
        if class_names is not None and discovered_classes != class_names:
            raise ValueError(
                f"Expected classes {class_names} in {root}, "
                f"found {discovered_classes}."
            )
        self.class_names = class_names or discovered_classes
        if len(self.class_names) != 2:
            raise ValueError(
                f"Expected exactly two class folders in {root}, "
                f"found {self.class_names}."
            )

        self.samples: list[tuple[Path, int]] = []
        for label, class_name in enumerate(self.class_names):
            class_dir = root / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"Class folder not found: {class_dir}")
            self.samples.extend(
                (path, label)
                for path in sorted(class_dir.iterdir())
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )

        if not self.samples:
            raise ValueError(f"No supported images found in {root}.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB").resize(
                (self.image_size, self.image_size), Image.Resampling.BILINEAR
            )
            pixels = np.asarray(image, dtype=np.uint8)
        image_tensor = torch.from_numpy(pixels.transpose(2, 0, 1).copy())
        return image_tensor, label


class CatDogCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


def load_datasets(
    data_dir: Path,
    image_size: int,
    batch_size: int,
    workers: int,
    use_cuda: bool,
) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    train_dir = data_dir / "train"
    test_dir = data_dir / "test"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Test directory not found: {test_dir}")

    full_train_set = CatDogDataset(train_dir, image_size)
    test_set = CatDogDataset(test_dir, image_size, full_train_set.class_names)
    train_size = int(len(full_train_set) * 0.8)
    validation_size = len(full_train_set) - train_size
    train_set, validation_set = random_split(
        full_train_set,
        [train_size, validation_size],
        generator=torch.Generator().manual_seed(SEED),
    )
    loader_options = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": use_cuda,
        "persistent_workers": workers > 0,
    }
    train_loader = DataLoader(
        train_set,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
        **loader_options,
    )
    validation_loader = DataLoader(validation_set, shuffle=False, **loader_options)
    test_loader = DataLoader(test_set, shuffle=False, **loader_options)

    print(f"Class order: {full_train_set.class_names} (dog is the positive class)")
    print(
        f"Images: {len(train_set)} train, {len(validation_set)} validation, "
        f"{len(test_set)} test"
    )
    print(
        f"Batch size: {batch_size} "
        f"({len(train_loader)} training batches per epoch)"
    )
    return train_loader, validation_loader, test_loader, full_train_set.class_names


def calculate_metrics(
    labels: list[np.ndarray],
    probabilities: list[np.ndarray],
    total_loss: float,
    total_samples: int,
) -> dict[str, float]:
    actual = np.concatenate(labels)
    predicted_scores = np.concatenate(probabilities)
    predicted = predicted_scores >= 0.5
    true_positive = int(np.count_nonzero(predicted & (actual == 1)))
    false_positive = int(np.count_nonzero(predicted & (actual == 0)))
    false_negative = int(np.count_nonzero(~predicted & (actual == 1)))
    precision = true_positive / (true_positive + false_positive) if (
        true_positive + false_positive
    ) else 0.0
    recall = true_positive / (true_positive + false_negative) if (
        true_positive + false_negative
    ) else 0.0
    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "loss": total_loss / total_samples,
        "accuracy": float(np.mean(predicted == actual)),
        "precision": precision,
        "recall": recall,
        "f1": f1_score,
        "auc": float(roc_auc_score(actual, predicted_scores)),
    }


def run_epoch(
    model: CatDogCNN,
    data_loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int | None = None,
) -> dict[str, float]:
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    total_samples = 0
    all_labels: list[np.ndarray] = []
    all_probabilities: list[np.ndarray] = []

    for batch_number, (images, labels) in enumerate(data_loader, start=1):
        images = images.to(device, non_blocking=device.type == "cuda")
        images = images.float().div_(255.0)
        labels = labels.to(device, non_blocking=device.type == "cuda")
        batch_size = labels.size(0)
        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            with torch.autocast(
                device_type=device.type, enabled=device.type == "cuda"
            ):
                logits = model(images)
                loss = loss_function(logits, labels.float().unsqueeze(1))

            if is_training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        total_loss += loss.item() * batch_size
        total_samples += batch_size
        all_labels.append(labels.detach().cpu().numpy())
        all_probabilities.append(
            torch.sigmoid(logits.detach().float()).cpu().numpy().reshape(-1)
        )

        if is_training and (
            batch_number % 100 == 0 or batch_number == len(data_loader)
        ):
            prefix = f"Epoch {epoch} " if epoch is not None else ""
            print(
                f"\r{prefix}batch {batch_number}/{len(data_loader)} "
                f"- loss: {loss.item():.4f}",
                end="\n" if batch_number == len(data_loader) else "",
                flush=True,
            )

    return calculate_metrics(
        all_labels, all_probabilities, total_loss, total_samples
    )


def format_metrics(metrics: dict[str, float]) -> str:
    return " ".join(
        f"{name}={value:.4f}" for name, value in metrics.items()
    )


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Train and evaluate a batched CUDA-ready cat/dog CNN."
    )
    parser.add_argument("--data-dir", type=Path, default=script_dir)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Number of background image-loading workers.",
    )
    parser.add_argument(
        "--output", type=Path, default=script_dir / "cat_dog_classifier.pt"
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow CPU training if a CUDA-enabled PyTorch build is unavailable.",
    )
    args = parser.parse_args()
    if min(args.image_size, args.batch_size, args.epochs) < 1 or args.workers < 0:
        parser.error("Image size, batch size, and epochs must be positive; workers cannot be negative.")
    return args


def main() -> None:
    args = parse_args()
    torch.manual_seed(SEED)

    use_cuda = torch.cuda.is_available()
    if not use_cuda and not args.allow_cpu:
        raise RuntimeError(
            "CUDA is not available in the installed PyTorch build. "
            "Install the CUDA-enabled PyTorch build, or pass --allow-cpu "
            "to run on CPU."
        )
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        torch.backends.cudnn.benchmark = True
        print(f"Using CUDA: {torch.cuda.get_device_name(device)}")
    else:
        print("CUDA unavailable; using CPU because --allow-cpu was specified.")

    train_loader, validation_loader, test_loader, class_names = load_datasets(
        args.data_dir,
        args.image_size,
        args.batch_size,
        args.workers,
        use_cuda,
    )
    model = CatDogCNN().to(device)
    loss_function = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    best_validation_loss = float("inf")
    epochs_without_improvement = 0
    patience = 4

    for epoch in range(1, args.epochs + 1):
        start_time = time.perf_counter()
        train_metrics = run_epoch(
            model,
            train_loader,
            loss_function,
            device,
            scaler,
            optimizer=optimizer,
            epoch=epoch,
        )
        validation_metrics = run_epoch(
            model, validation_loader, loss_function, device, scaler
        )
        scheduler.step(validation_metrics["loss"])
        elapsed = time.perf_counter() - start_time
        print(
            f"Epoch {epoch}/{args.epochs} ({elapsed:.1f}s) "
            f"train: {format_metrics(train_metrics)} | "
            f"validation: {format_metrics(validation_metrics)}"
        )

        if validation_metrics["loss"] < best_validation_loss:
            best_validation_loss = validation_metrics["loss"]
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "image_size": args.image_size,
                    "class_names": class_names,
                },
                args.output,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print("Early stopping: validation loss did not improve.")
                break

    checkpoint = torch.load(args.output, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    print("\nEvaluation on the provided test set:")
    test_metrics = run_epoch(model, test_loader, loss_function, device, scaler)
    print(format_metrics(test_metrics))
    print(f"Saved best validation model to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
