"""Transfer-learning CIFAR-10 benchmark with five shared linear/binary heads.

This is a separate experimental track; it does NOT replace the BNN-DFA baseline.

Backbone:
    ImageNet-pretrained ResNet18 fine-tuned on CIFAR-10.

Representation:
    Frozen 512-dimensional penultimate-layer features.

All five heads use the same train, validation and test representations.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader

from torchvision import datasets, transforms, models

from experiments.CIFAR10_experiments.cifar_dfa_least_squares import (
    fit_and_evaluate_ridge,
)

from experiments.CIFAR10_experiments.cifar_dfa_binarized_ls import (
    evaluate_binarized_head,
)

from experiments.CIFAR10_experiments.cifar_dfa_direct_binary import (
    evaluate_direct_binary_head,
)

from experiments.CIFAR10_experiments.cifar_dfa_ste_binary import (
    evaluate_ste_head,
)

from experiments.CIFAR10_experiments.cifar_dfa_qubo import (
    fit_fixed_qubo,
    evaluate_qubo,
)

from experiments.CIFAR10_experiments.tune_qubo_validation import (
    tune_from_representations,
    write_tuning_csv,
)


MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

NUM_CLASSES = 10
FEATURE_DIMENSION = 512


# ---------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------

def seed_everything(seed: int) -> None:

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------
# Feature extractor
# ---------------------------------------------------------

class ResNetFeatures(nn.Module):
    """ResNet18 penultimate-layer feature extractor."""

    def __init__(self, pretrained: bool = True):

        super().__init__()

        weights = (
            models.ResNet18_Weights.DEFAULT
            if pretrained
            else None
        )

        self.net = models.resnet18(
            weights=weights
        )

        self.net.fc = nn.Identity()

    def forward(self, x):

        return self.net(x)


# ---------------------------------------------------------
# Metrics
# ---------------------------------------------------------

def accuracy(logits, labels):

    return (
        logits.argmax(dim=1) == labels
    ).float().mean().item() * 100.0


# ---------------------------------------------------------
# Argument validation
# ---------------------------------------------------------

def validate_arguments(args, parser):

    if args.epochs <= 0:
        parser.error("--epochs must be positive")

    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")

    if args.num_reads <= 0:
        parser.error("--num-reads must be positive")

    if args.num_sweeps <= 0:
        parser.error("--num-sweeps must be positive")

    if not 0 < args.validation_fraction < 1:
        parser.error(
            "--validation-fraction must be between 0 and 1"
        )

    if (
        not np.isfinite(args.scale_multiplier)
        or args.scale_multiplier <= 0
    ):
        parser.error(
            "--scale-multiplier must be finite and positive"
        )

    if args.seed < 0 or args.seed >= 2**32:
        parser.error(
            "--seed must be in the range [0, 2**32 - 1]"
        )


# ---------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------

def create_datasets(args):

    augmentation = transforms.Compose([
        transforms.Resize(96),
        transforms.RandomCrop(96, padding=8),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    evaluation_transform = transforms.Compose([
        transforms.Resize(96),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    raw_train = datasets.CIFAR10(
        str(args.data_dir),
        train=True,
        download=True,
    )

    raw_test = datasets.CIFAR10(
        str(args.data_dir),
        train=False,
        download=True,
    )

    labels = np.asarray(
        raw_train.targets
    )

    from sklearn.model_selection import train_test_split

    train_indices, validation_indices = train_test_split(
        np.arange(len(raw_train)),
        test_size=args.validation_fraction,
        random_state=args.seed,
        stratify=labels,
    )

    class DatasetView(torch.utils.data.Dataset):

        def __init__(self, base, indices, transform):

            self.base = base
            self.indices = indices
            self.transform = transform

        def __len__(self):

            return len(self.indices)

        def __getitem__(self, index):

            image, label = self.base[
                int(self.indices[index])
            ]

            return self.transform(image), label

    train_augmented = DatasetView(
        raw_train,
        train_indices,
        augmentation,
    )

    train_evaluation = DatasetView(
        raw_train,
        train_indices,
        evaluation_transform,
    )

    validation_dataset = DatasetView(
        raw_train,
        validation_indices,
        evaluation_transform,
    )

    test_dataset = DatasetView(
        raw_test,
        np.arange(len(raw_test)),
        evaluation_transform,
    )

    return (
        train_augmented,
        train_evaluation,
        validation_dataset,
        test_dataset,
    )


# ---------------------------------------------------------
# Backbone training
# ---------------------------------------------------------

def train_backbone(
    model,
    train_loader,
    validation_loader,
    device,
    epochs,
):

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.01,
        momentum=0.9,
        weight_decay=5e-4,
        nesterov=True,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
    )

    best_validation_accuracy = -1.0
    best_state = None

    started = time.perf_counter()

    for epoch in range(epochs):

        model.train()

        loss_sum = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(images)

            loss = F.cross_entropy(
                logits,
                labels,
                label_smoothing=0.05,
            )

            loss.backward()
            optimizer.step()

            loss_sum += loss.item() * len(labels)

            correct += (
                logits.argmax(dim=1) == labels
            ).sum().item()

            total += len(labels)

        model.eval()

        validation_correct = 0
        validation_total = 0

        with torch.no_grad():

            for images, labels in validation_loader:

                images = images.to(device)
                labels = labels.to(device)

                logits = model(images)

                validation_correct += (
                    logits.argmax(dim=1) == labels
                ).sum().item()

                validation_total += len(labels)

        validation_accuracy = (
            100.0
            * validation_correct
            / validation_total
        )

        scheduler.step()

        improved = (
            validation_accuracy > best_validation_accuracy
        )

        if improved:

            best_validation_accuracy = validation_accuracy

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        print(
            f"Epoch {epoch + 1:02d}/{epochs}: "
            f"train_loss={loss_sum / total:.4f} "
            f"train_acc={100.0 * correct / total:.2f}% "
            f"val_acc={validation_accuracy:.2f}%"
            + (" *BEST*" if improved else "")
        )

    if best_state is None:

        raise RuntimeError(
            "Backbone training did not produce a valid checkpoint"
        )

    model.load_state_dict(best_state)

    training_seconds = (
        time.perf_counter() - started
    )

    return (
        model,
        best_validation_accuracy,
        training_seconds,
    )


# ---------------------------------------------------------
# Frozen feature extraction
# ---------------------------------------------------------

def extract_representations(
    model,
    evaluation_loaders,
    device,
):

    extractor = ResNetFeatures(
        pretrained=False
    ).to(device)

    backbone_state = {
        key: value
        for key, value in model.state_dict().items()
        if not key.startswith("fc.")
    }

    extractor.net.load_state_dict(
        backbone_state,
        strict=True,
    )

    extractor.eval()

    features = []
    labels = []

    started = time.perf_counter()

    with torch.no_grad():

        for loader in evaluation_loaders:

            split_features = []
            split_labels = []

            for images, targets in loader:

                batch_features = extractor(
                    images.to(device)
                )

                split_features.append(
                    batch_features.cpu()
                )

                split_labels.append(
                    targets.cpu()
                )

            features.append(
                torch.cat(split_features)
            )

            labels.append(
                torch.cat(split_labels)
            )

    extraction_seconds = (
        time.perf_counter() - started
    )

    H_train, H_validation, H_test = features

    y_train, y_validation, y_test = labels

    if H_train.shape[1] != FEATURE_DIMENSION:

        raise RuntimeError(
            f"Expected {FEATURE_DIMENSION}-dimensional "
            f"ResNet18 features, got {H_train.shape[1]}"
        )

    # Fit standardization using training features only.
    mean = H_train.mean(
        dim=0,
        keepdim=True,
    )

    std = H_train.std(
        dim=0,
        keepdim=True,
    ).clamp_min(1e-5)

    H_train = (H_train - mean) / std

    H_validation = (
        H_validation - mean
    ) / std

    H_test = (
        H_test - mean
    ) / std

    return (
        H_train,
        H_validation,
        H_test,
        y_train,
        y_validation,
        y_test,
        extraction_seconds,
    )


# ---------------------------------------------------------
# Main experiment
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--num-reads",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--num-sweeps",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--scale-multiplier",
        type=float,
        default=0.5,
        help=(
            "Fixed-mode QUBO scale multiplier. "
            "Ignored when --qubo-tune is enabled."
        ),
    )

    parser.add_argument(
        "--qubo-tune",
        action="store_true",
        help="Enable validation-only QUBO tuning.",
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/cifar10/raw"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/resnet18_cifar10"),
    )

    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Train ResNet18 without ImageNet pretrained weights.",
    )

    args = parser.parse_args()

    validate_arguments(
        args,
        parser,
    )

    seed_everything(args.seed)

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
    )

    print(
        f"ResNet18 CIFAR-10 | "
        f"seed={args.seed} | device={device}"
    )

    if not args.no_pretrained:

        print(
            "ImageNet pretrained weights may be downloaded "
            "on the first run."
        )

    # -----------------------------------------------------
    # Dataset and loaders
    # -----------------------------------------------------

    (
        train_augmented,
        train_evaluation,
        validation_dataset,
        test_dataset,
    ) = create_datasets(args)

    train_generator = torch.Generator()
    train_generator.manual_seed(args.seed)

    train_loader = DataLoader(
        train_augmented,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        generator=train_generator,
    )

    evaluation_loaders = [
        DataLoader(
            dataset,
            batch_size=args.batch_size * 2,
            shuffle=False,
            num_workers=0,
        )
        for dataset in (
            train_evaluation,
            validation_dataset,
            test_dataset,
        )
    ]

    # -----------------------------------------------------
    # Backbone
    # -----------------------------------------------------

    weights = (
        None
        if args.no_pretrained
        else models.ResNet18_Weights.DEFAULT
    )

    model = models.resnet18(
        weights=weights
    )

    model.fc = nn.Linear(
        model.fc.in_features,
        NUM_CLASSES,
    )

    model = model.to(device)

    (
        model,
        best_validation_accuracy,
        backbone_training_seconds,
    ) = train_backbone(
        model,
        train_loader,
        evaluation_loaders[1],
        device,
        args.epochs,
    )

    # -----------------------------------------------------
    # Shared frozen representations
    # -----------------------------------------------------

    (
        H_train,
        H_validation,
        H_test,
        y_train,
        y_validation,
        y_test,
        feature_extraction_seconds,
    ) = extract_representations(
        model,
        evaluation_loaders,
        device,
    )

    print(
        f"\nFrozen representation: "
        f"{H_train.shape[1]} dimensions"
    )

    print(
        f"Backbone best validation accuracy: "
        f"{best_validation_accuracy:.2f}%"
    )

    print(
        f"Backbone training: "
        f"{backbone_training_seconds:.2f}s"
    )

    print(
        f"Feature extraction: "
        f"{feature_extraction_seconds:.2f}s"
    )

    # -----------------------------------------------------
    # Head fitting
    # -----------------------------------------------------

    rows = []

    def report(name, accuracies, seconds):

        rows.append({
            "head": name,
            "train_accuracy": accuracies["train"],
            "validation_accuracy": accuracies["validation"],
            "test_accuracy": accuracies["test"],
            "fit_seconds": float(seconds),
        })

    # Real least-squares head.
    ridge_weights, accuracies, fit_seconds = (
        fit_and_evaluate_ridge(
            H_train,
            y_train,
            H_validation,
            y_validation,
            H_test,
            y_test,
            lambda_relative=1e-4,
        )
    )

    report(
        "Real LS",
        accuracies,
        fit_seconds,
    )

    # Binarized least-squares head.
    _, accuracies, fit_seconds = (
        evaluate_binarized_head(
            H_train,
            y_train,
            H_validation,
            y_validation,
            H_test,
            y_test,
            ridge_weights,
        )
    )

    report(
        "Binarized LS",
        accuracies,
        fit_seconds,
    )

    # Direct binary head.
    _, accuracies, fit_seconds = (
        evaluate_direct_binary_head(
            H_train,
            y_train,
            H_validation,
            y_validation,
            H_test,
            y_test,
            steps=1500,
            lr=0.01,
            seed=args.seed,
        )
    )

    report(
        "Direct Binary",
        accuracies,
        fit_seconds,
    )

    # Straight-through estimator head.
    _, accuracies, fit_seconds = (
        evaluate_ste_head(
            H_train,
            y_train,
            H_validation,
            y_validation,
            H_test,
            y_test,
            epochs=500,
            lr=0.003,
            seed=args.seed,
        )
    )

    report(
        "STE Binary",
        accuracies,
        fit_seconds,
    )

    # -----------------------------------------------------
    # QUBO head
    # -----------------------------------------------------

    if args.qubo_tune:

        winner, tuning_rows = tune_from_representations(
            H_train,
            y_train,
            H_validation,
            y_validation,
            args.seed,
            (25, 50),
            (250, 500),
            (0.25, 0.5),
        )

        if winner is None:

            raise RuntimeError(
                "All QUBO validation candidates failed."
            )

        qubo_weights = winner["_weights"]
        qubo_scales = winner["_scales"]
        qubo_bias = winner["_bias"]

        num_reads = winner["num_reads"]
        num_sweeps = winner["num_sweeps"]

        selected_multiplier = winner["scale_multiplier"]
        selected_solver_seed = int(winner["solver_seed"])

        qubo_fit_seconds = float(
            winner["tuning_total_seconds"]
        )

        qubo_selected_candidate_seconds = float(
            winner["runtime_sec"]
        )

        qubo_head_name = "QUBO Binary (validation-tuned)"

    else:

        num_reads = args.num_reads
        num_sweeps = args.num_sweeps

        selected_multiplier = args.scale_multiplier
        selected_solver_seed = int(args.seed)

        (
            qubo_weights,
            qubo_scales,
            qubo_bias,
            qubo_fit_seconds,
        ) = fit_fixed_qubo(
            H_train,
            y_train,
            num_reads=num_reads,
            num_sweeps=num_sweeps,
            seed=args.seed,
            scale_multiplier=selected_multiplier,
        )

        tuning_rows = None

        qubo_selected_candidate_seconds = qubo_fit_seconds

        qubo_head_name = "QUBO Binary (fixed config)"

    qubo_accuracies = {
        "train": evaluate_qubo(
            H_train,
            y_train,
            qubo_weights,
            qubo_scales,
            qubo_bias,
        ),

        "validation": evaluate_qubo(
            H_validation,
            y_validation,
            qubo_weights,
            qubo_scales,
            qubo_bias,
        ),

        "test": evaluate_qubo(
            H_test,
            y_test,
            qubo_weights,
            qubo_scales,
            qubo_bias,
        ),
    }

    report(
        qubo_head_name,
        qubo_accuracies,
        qubo_fit_seconds,
    )

    # -----------------------------------------------------
    # Results display
    # -----------------------------------------------------

    print("\n" + "=" * 82)

    print(
        f"{'HEAD':22s} "
        f"{'TRAIN':>10s} "
        f"{'VALIDATION':>12s} "
        f"{'TEST':>10s} "
        f"{'TIME(s)':>10s}"
    )

    for row in rows:

        print(
            f"{row['head']:22s} "
            f"{row['train_accuracy']:9.2f}% "
            f"{row['validation_accuracy']:11.2f}% "
            f"{row['test_accuracy']:9.2f}% "
            f"{row['fit_seconds']:10.2f}"
        )

    print("=" * 82)

    print(
        f"QUBO settings: "
        f"reads={num_reads}, "
        f"sweeps={num_sweeps}, "
        f"multiplier={selected_multiplier}"
    )

    # -----------------------------------------------------
    # Timing summary
    # -----------------------------------------------------

    head_fitting_seconds = sum(
        row["fit_seconds"]
        for row in rows
    )

    total_pipeline_seconds = (
        backbone_training_seconds
        + feature_extraction_seconds
        + head_fitting_seconds
    )

    print("\nPipeline timing")

    print(
        f"Backbone training: "
        f"{backbone_training_seconds:.2f}s"
    )

    print(
        f"Feature extraction: "
        f"{feature_extraction_seconds:.2f}s"
    )

    print(
        f"All head fitting: "
        f"{head_fitting_seconds:.2f}s"
    )

    print(
        f"End-to-end pipeline: "
        f"{total_pipeline_seconds:.2f}s"
    )

    # -----------------------------------------------------
    # Save checkpoint and CSV
    # -----------------------------------------------------

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = (
        args.output_dir
        / f"resnet18_cifar10_seed_{args.seed}.pt"
    )

    torch.save(
        {
            "state_dict": model.state_dict(),
            "seed": args.seed,
            "best_validation_accuracy": best_validation_accuracy,
            "epochs": args.epochs,
            "validation_fraction": args.validation_fraction,
            "feature_dimension": FEATURE_DIMENSION,
            "pretrained": not args.no_pretrained,
        },
        checkpoint_path,
    )

    results_path = (
        args.output_dir
        / f"heads_seed_{args.seed}.csv"
    )

    with open(
        results_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "head",
                "train_accuracy",
                "validation_accuracy",
                "test_accuracy",
                "fit_seconds",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    # Save tuning candidates CSV when tuning is enabled.
    tuning_csv_path = None
    if tuning_rows is not None:
        tuning_csv_path = write_tuning_csv(
            rows=tuning_rows,
            seed=args.seed,
            epochs=args.epochs,
            validation_fraction=args.validation_fraction,
            output_dir=args.output_dir,
            representation_artifact_id=f"resnet18_cifar10_seed_{args.seed}",
            n_train=len(y_train),
            n_validation=len(y_validation),
            n_test=len(y_test),
        )

    # Save pipeline timing separately.
    timing_path = (
        args.output_dir
        / f"pipeline_timing_seed_{args.seed}.csv"
    )

    with open(
        timing_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "seed",
                "backbone_training_seconds",
                "feature_extraction_seconds",
                "all_head_fitting_seconds",
                "end_to_end_seconds",
                "qubo_fit_seconds",
                "qubo_selected_candidate_seconds",
                "qubo_num_reads",
                "qubo_num_sweeps",
                "qubo_scale_multiplier",
                "qubo_solver_seed_selected",
                "qubo_tuning_enabled",
            ],
        )

        writer.writeheader()

        writer.writerow({
            "seed": args.seed,
            "backbone_training_seconds": backbone_training_seconds,
            "feature_extraction_seconds": feature_extraction_seconds,
            "all_head_fitting_seconds": head_fitting_seconds,
            "end_to_end_seconds": total_pipeline_seconds,
            "qubo_fit_seconds": qubo_fit_seconds,
            "qubo_selected_candidate_seconds": qubo_selected_candidate_seconds,
            "qubo_num_reads": num_reads,
            "qubo_num_sweeps": num_sweeps,
            "qubo_scale_multiplier": selected_multiplier,
            "qubo_solver_seed_selected": selected_solver_seed,
            "qubo_tuning_enabled": args.qubo_tune,
        })

    # Save explicit reproducibility config JSON alongside results.
    backbone_param_count = sum(
        p.numel()
        for name, p in model.named_parameters()
        if not name.startswith("fc.")
    )
    qubo_binary_weight_count = int(qubo_weights.numel())
    qubo_scale_count = int(qubo_scales.numel())
    qubo_bias_count = int(qubo_bias.numel())

    config_path = args.output_dir / f"config_seed_{args.seed}.json"
    config_payload = {
        "seed": args.seed,
        "dataset": "CIFAR-10",
        "split_counts": {
            "train": int(len(y_train)),
            "validation": int(len(y_validation)),
            "test": int(len(y_test)),
        },
        "validation_fraction": args.validation_fraction,
        "preprocessing": {"mean": list(MEAN), "std": list(STD), "resize": 96},
        "backbone": {
            "architecture": "ResNet18",
            "pretrained": not args.no_pretrained,
            "feature_dimension": FEATURE_DIMENSION,
            "parameter_count": int(backbone_param_count),
        },
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "optimizer": "SGD",
            "lr": 0.01,
            "momentum": 0.9,
            "weight_decay": 5e-4,
            "nesterov": True,
            "scheduler": "CosineAnnealingLR",
            "label_smoothing": 0.05,
        },
        "qubo": {
            "head_name": qubo_head_name,
            "tuning_enabled": bool(args.qubo_tune),
            "num_reads_selected": int(num_reads),
            "num_sweeps_selected": int(num_sweeps),
            "scale_multiplier_selected": float(selected_multiplier),
            "solver_seed_selected": int(selected_solver_seed),
            "binary_weight_count": qubo_binary_weight_count,
            "scale_count": qubo_scale_count,
            "bias_count": qubo_bias_count,
            "total_head_parameters": qubo_binary_weight_count + qubo_scale_count + qubo_bias_count,
            "tuning_csv": str(tuning_csv_path) if tuning_csv_path is not None else "",
        },
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "device": str(device),
            "platform": platform.platform(),
        },
    }
    config_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    print(
        f"\nSaved checkpoint: {checkpoint_path}"
    )

    print(
        f"Saved head results: {results_path}"
    )

    print(
        f"Saved pipeline timing: {timing_path}"
    )

    print(
        f"Saved run config: {config_path}"
    )


if __name__ == "__main__":

    main()