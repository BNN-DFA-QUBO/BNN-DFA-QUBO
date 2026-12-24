"""CIFAR-10 BNN+DFA with QUBO Binary Head.

Optimizes binary weights using simulated annealing on an Ising objective,
followed by class-specific continuous scale and bias fitting.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

import torch

from experiments.CIFAR10_experiments.cifar_representation import (
    load_or_train_cifar10_representation,
)

from experiments.CIFAR10_experiments.results_utils import (
    append_result,
)

from experiments.CIFAR10_experiments.tune_qubo_validation import (
    DEFAULT_NUM_READS,
    DEFAULT_NUM_SWEEPS,
    DEFAULT_SCALE_MULTIPLIERS,
    _parse_grid,
    tune_from_representations,
    validate_grid,
    write_tuning_csv,
)

from experiments.MNIST_experiments.bnn_dfa_qubo import (
    calculate_final_scale_and_bias,
    create_binary_targets,
)

from models.qubo_head import (
    calculate_ridge_ls_scales,
    optimize_binary_classifier,
)

from utils.CIFAR10.data import get_device

from utils.CIFAR10.representation import (
    BACKBONE_PARAMETER_COUNT,
    DEFAULT_REPRESENTATION_DIR,
)

from utils.MNIST.seed import set_seed


NUM_CLASSES = 10


# ============================================================
# VALIDATION
# ============================================================

def validate_fixed_configuration(
    num_reads: int,
    num_sweeps: int,
    scale_multiplier: float,
    seed: int,
) -> None:

    if (
        not isinstance(num_reads, int)
        or isinstance(num_reads, bool)
        or num_reads <= 0
    ):
        raise ValueError("num_reads must be a positive integer")

    if (
        not isinstance(num_sweeps, int)
        or isinstance(num_sweeps, bool)
        or num_sweeps <= 0
    ):
        raise ValueError("num_sweeps must be a positive integer")

    if (
        not isinstance(scale_multiplier, (int, float))
        or isinstance(scale_multiplier, bool)
        or not math.isfinite(float(scale_multiplier))
        or scale_multiplier <= 0
    ):
        raise ValueError(
            "scale_multiplier must be finite and positive"
        )

    if (
        not isinstance(seed, int)
        or isinstance(seed, bool)
        or not 0 <= seed <= 2**32 - 1
    ):
        raise ValueError(
            "seed must be an integer between 0 and 4294967295"
        )


# ============================================================
# FIXED-CONFIGURATION QUBO
# ============================================================

def fit_fixed_qubo(
    H_train: torch.Tensor,
    y_train: torch.Tensor,
    num_reads: int = 100,
    num_sweeps: int = 1000,
    seed: int = 42,
    scale_multiplier: float = 1.0,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    float,
]:
    """
    Fit a QUBO binary classifier using fixed solver parameters.

    Procedure:
        1. Calculate training-only Ridge-LS initialization scales.
        2. Apply the requested scale multiplier.
        3. Optimize binary classifier weights using simulated annealing.
        4. Refit final continuous scales and biases with binary weights fixed.

    The multiplier affects the QUBO optimization objective. It is not
    applied again after the binary weights have been optimized.
    """

    validate_fixed_configuration(
        num_reads=num_reads,
        num_sweeps=num_sweeps,
        scale_multiplier=scale_multiplier,
        seed=seed,
    )

    if not isinstance(H_train, torch.Tensor):
        raise TypeError("H_train must be a torch.Tensor")

    if not isinstance(y_train, torch.Tensor):
        raise TypeError("y_train must be a torch.Tensor")

    if H_train.ndim != 2:
        raise ValueError("H_train must have shape [samples, features]")

    if y_train.ndim != 1:
        raise ValueError("y_train must have shape [samples]")

    if H_train.shape[0] != y_train.shape[0]:
        raise ValueError(
            "H_train and y_train must contain the same number of samples"
        )

    if H_train.shape[0] == 0 or H_train.shape[1] == 0:
        raise ValueError("Training representations cannot be empty")

    if not torch.isfinite(H_train).all():
        raise ValueError("H_train contains NaN or infinite values")

    if not torch.isfinite(y_train.float()).all():
        raise ValueError("y_train contains NaN or infinite values")

    labels = y_train.long()

    if not torch.equal(y_train, labels):
        raise ValueError("y_train must contain integer class labels")

    if (
        labels.min().item() < 0
        or labels.max().item() >= NUM_CLASSES
    ):
        raise ValueError(
            f"Labels must be between 0 and {NUM_CLASSES - 1}"
        )

    if torch.unique(labels).numel() != NUM_CLASSES:
        raise ValueError(
            "Training data must contain all 10 CIFAR-10 classes"
        )

    started = time.perf_counter()

    H_train = H_train.float()
    labels = labels.cpu()

    # --------------------------------------------------------
    # Step 1: Binary targets
    # --------------------------------------------------------

    targets = create_binary_targets(
        labels,
        num_classes=NUM_CLASSES,
    )

    # --------------------------------------------------------
    # Step 2: Training-only Ridge-LS scales
    # --------------------------------------------------------

    base_scales = calculate_ridge_ls_scales(
        H_train,
        labels,
        num_classes=NUM_CLASSES,
        lambda_relative=1e-4,
    )

    base_scales = torch.where(
        base_scales > 1e-8,
        base_scales,
        torch.full_like(base_scales, 1e-8),
    )

    # --------------------------------------------------------
    # Step 3: Apply multiplier BEFORE QUBO optimization
    # --------------------------------------------------------

    qubo_scales = (
        base_scales * float(scale_multiplier)
    )

    if not torch.isfinite(qubo_scales).all():
        raise ValueError(
            "Scaled QUBO initialization contains non-finite values"
        )

    if (qubo_scales <= 0).any():
        raise ValueError(
            "Scaled QUBO initialization must be positive"
        )

    print(
        "\n[QUBO] Fixed configuration:"
        f"\n  Reads: {num_reads}"
        f"\n  Sweeps: {num_sweeps}"
        f"\n  Scale multiplier: {scale_multiplier}"
    )

    # --------------------------------------------------------
    # Step 4: Binary optimization
    # --------------------------------------------------------

    binary_weights = optimize_binary_classifier(
        H=H_train,
        targets=targets,
        scales=qubo_scales,
        num_classes=NUM_CLASSES,
        num_reads=num_reads,
        num_sweeps=num_sweeps,
        seed=seed,
    )

    # Verify binary values.
    unique_weights = torch.unique(binary_weights)

    if not torch.all(
        (unique_weights == -1)
        | (unique_weights == 1)
    ):
        raise RuntimeError(
            "QUBO optimizer returned non-binary weights"
        )

    # --------------------------------------------------------
    # Step 5: Refit final scales and biases
    # --------------------------------------------------------

    binary_weights, final_scales, biases = (
        calculate_final_scale_and_bias(
            H=H_train,
            labels=labels,
            binary_weights=binary_weights,
            num_classes=NUM_CLASSES,
        )
    )

    if not torch.isfinite(final_scales).all():
        raise RuntimeError(
            "Final QUBO scales contain non-finite values"
        )

    if not torch.isfinite(biases).all():
        raise RuntimeError(
            "Final QUBO biases contain non-finite values"
        )

    fit_seconds = (
        time.perf_counter() - started
    )

    return (
        binary_weights,
        final_scales,
        biases,
        fit_seconds,
    )


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def evaluate_qubo(
    H: torch.Tensor,
    y: torch.Tensor,
    w: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
) -> float:
    """Evaluate a fitted QUBO classifier."""

    H = H.float()
    y = y.long()

    scores = (
        H @ (w * scales.unsqueeze(0))
        + biases
    )

    predictions = scores.argmax(dim=1)

    return float(
        (predictions == y)
        .float()
        .mean()
        .item()
        * 100.0
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="CIFAR-10 BNN+DFA QUBO binary head"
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
        "--validation-fraction",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--representation-dir",
        type=Path,
        default=DEFAULT_REPRESENTATION_DIR,
    )

    parser.add_argument(
        "--qubo-tuning",
        action="store_true",
        help="Enable validation-based QUBO grid tuning",
    )

    parser.add_argument(
        "--num-reads",
        type=int,
        default=100,
        help="Fixed-mode simulated annealing reads",
    )

    parser.add_argument(
        "--num-sweeps",
        type=int,
        default=1000,
        help="Fixed-mode simulated annealing sweeps",
    )

    parser.add_argument(
        "--scale-multiplier",
        type=float,
        default=0.5,
        help=(
            "Fixed-mode QUBO scale multiplier. "
            "Ignored when --qubo-tuning is enabled."
        ),
    )

    parser.add_argument(
        "--num-reads-grid",
        type=lambda value: _parse_grid(
            value,
            int,
            "num-reads-grid",
        ),
        default=DEFAULT_NUM_READS,
    )

    parser.add_argument(
        "--num-sweeps-grid",
        type=lambda value: _parse_grid(
            value,
            int,
            "num-sweeps-grid",
        ),
        default=DEFAULT_NUM_SWEEPS,
    )

    parser.add_argument(
        "--scale-multipliers",
        type=lambda value: _parse_grid(
            value,
            float,
            "scale-multipliers",
        ),
        default=DEFAULT_SCALE_MULTIPLIERS,
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Validate arguments
    # --------------------------------------------------------

    if args.epochs <= 0:
        parser.error("--epochs must be positive")

    if not 0 < args.validation_fraction < 1:
        parser.error(
            "--validation-fraction must be between 0 and 1"
        )

    if args.qubo_tuning:

        try:
            validate_grid(
                args.num_reads_grid,
                args.num_sweeps_grid,
                args.scale_multipliers,
            )
        except ValueError as exc:
            parser.error(str(exc))

    else:

        try:
            validate_fixed_configuration(
                num_reads=args.num_reads,
                num_sweeps=args.num_sweeps,
                scale_multiplier=args.scale_multiplier,
                seed=args.seed,
            )
        except ValueError as exc:
            parser.error(str(exc))

    # --------------------------------------------------------
    # Seed and device
    # --------------------------------------------------------

    set_seed(args.seed)

    device = get_device()

    print(
        f"Seed={args.seed} | Device={device}"
    )

    # --------------------------------------------------------
    # Load or train shared representation
    # --------------------------------------------------------

    representation, rep_path, rep_source = (
        load_or_train_cifar10_representation(
            seed=args.seed,
            epochs=args.epochs,
            validation_fraction=args.validation_fraction,
            device=device,
            output_dir=args.representation_dir,
        )
    )

    H_train = representation["H_train"]
    y_train = representation["y_train"]

    H_val = representation["H_validation"]
    y_val = representation["y_validation"]

    H_test = representation["H_test"]
    y_test = representation["y_test"]

    metadata = representation["metadata"]

    # --------------------------------------------------------
    # QUBO tuning or fixed configuration
    # --------------------------------------------------------

    tuning_rows = None
    winner = None
    tuning_csv_path = None

    if args.qubo_tuning:

        print("\n[QUBO] Validation-based tuning enabled")

        winner, tuning_rows = tune_from_representations(
            H_train,
            y_train,
            H_val,
            y_val,
            args.seed,
            args.num_reads_grid,
            args.num_sweeps_grid,
            args.scale_multipliers,
        )

        tuning_csv_path = write_tuning_csv(
            rows=tuning_rows,
            seed=args.seed,
            epochs=args.epochs,
            validation_fraction=args.validation_fraction,
            output_dir=Path(
                os.environ.get(
                    "CIFAR10_QUBO_TUNING_DIR",
                    "data/results_diagnostic/cifar10_qubo",
                )
            ),
            representation_artifact_id=representation.get(
                "artifact_id",
                "",
            ),
            n_train=len(y_train),
            n_validation=len(y_val),
            n_test=len(y_test),
        )

        print(
            f"[QUBO-TUNE] Saved candidate CSV: "
            f"{tuning_csv_path}"
        )

        if winner is None:
            raise RuntimeError(
                "All QUBO tuning candidates failed"
            )

        w_bin = winner["_weights"]
        scales = winner["_scales"]
        biases = winner["_bias"]

        selected_reads = winner["num_reads"]
        selected_sweeps = winner["num_sweeps"]
        selected_multiplier = float(
            winner["scale_multiplier"]
        )

        fit_time = float(
            winner["tuning_total_seconds"]
        )

        selected_candidate_time = float(
            winner["runtime_sec"]
        )

        qubo_method = (
            "QUBO Binary (validation-tuned)"
        )

        selection_metric = "validation_accuracy"

        notes = (
            f"selected: reads={selected_reads}, "
            f"sweeps={selected_sweeps}, "
            f"scale_mult={selected_multiplier}"
        )

    else:

        print("\n[QUBO] Fixed configuration enabled")

        selected_reads = args.num_reads
        selected_sweeps = args.num_sweeps
        selected_multiplier = args.scale_multiplier

        (
            w_bin,
            scales,
            biases,
            fit_time,
        ) = fit_fixed_qubo(
            H_train,
            y_train,
            num_reads=selected_reads,
            num_sweeps=selected_sweeps,
            seed=args.seed,
            scale_multiplier=selected_multiplier,
        )

        selected_candidate_time = fit_time

        qubo_method = (
            "QUBO Binary (fixed config)"
        )

        selection_metric = ""

        notes = (
            f"fixed: reads={selected_reads}, "
            f"sweeps={selected_sweeps}, "
            f"scale_mult={selected_multiplier}"
        )

    # --------------------------------------------------------
    # Evaluate final selected model
    # --------------------------------------------------------

    train_acc = evaluate_qubo(
        H_train,
        y_train,
        w_bin,
        scales,
        biases,
    )

    val_acc = evaluate_qubo(
        H_val,
        y_val,
        w_bin,
        scales,
        biases,
    )

    test_acc = evaluate_qubo(
        H_test,
        y_test,
        w_bin,
        scales,
        biases,
    )

    print(f"\n{qubo_method} Results:")

    print(
        f"Train Accuracy:      {train_acc:.2f}%"
    )

    print(
        f"Validation Accuracy: {val_acc:.2f}%"
    )

    print(
        f"Test Accuracy:       {test_acc:.2f}%"
    )

    print(
        f"QUBO fitting time:   {fit_time:.4f}s"
    )

    # --------------------------------------------------------
    # Parameter accounting
    # --------------------------------------------------------

    backbone_params = int(
        metadata.get(
            "backbone_parameter_count",
            BACKBONE_PARAMETER_COUNT,
        )
    )

    head_params = int(
        w_bin.numel()
        + scales.numel()
        + biases.numel()
    )

    total_params = (
        backbone_params + head_params
    )

    # --------------------------------------------------------
    # Timing metadata
    # --------------------------------------------------------

    raw_backbone_time = representation.get("training_seconds")
    raw_extraction_time = representation.get("feature_extraction_seconds")

    backbone_training_time = (
        float(raw_backbone_time)
        if raw_backbone_time is not None
        else None
    )
    feature_extraction_time = (
        float(raw_extraction_time)
        if raw_extraction_time is not None
        else None
    )

    if backbone_training_time is not None and feature_extraction_time is not None:
        timing_status = "complete"
        end_to_end_time = backbone_training_time + feature_extraction_time + fit_time
    elif backbone_training_time is not None:
        timing_status = "missing_extraction_time"
        end_to_end_time = None
    elif feature_extraction_time is not None:
        timing_status = "missing_backbone_time"
        end_to_end_time = None
    else:
        timing_status = "missing_backbone_and_extraction_time"
        end_to_end_time = None

    current_run_total_time = (
        (backbone_training_time if rep_source == "trained" and backbone_training_time is not None else 0.0)
        + (feature_extraction_time if rep_source == "trained" and feature_extraction_time is not None else 0.0)
        + fit_time
    )

    qubo_grid_protocol = (
        f"reads={list(args.num_reads_grid)};"
        f"sweeps={list(args.num_sweeps_grid)};"
        f"scale_multipliers={list(args.scale_multipliers)}"
        if args.qubo_tuning
        else (
            f"fixed:reads={selected_reads};"
            f"sweeps={selected_sweeps};"
            f"scale_multiplier={selected_multiplier}"
        )
    )

    # --------------------------------------------------------
    # Save result
    # --------------------------------------------------------

    append_result(
        experiment="cifar_dfa_qubo",

        method=qubo_method,

        seed=args.seed,

        test_accuracy=test_acc,

        validation_accuracy=val_acc,

        training_accuracy=train_acc,

        parameter_count=total_params,

        backbone_training_time_sec=backbone_training_time,

        feature_extraction_time_sec=feature_extraction_time,

        head_fit_time_sec=fit_time,

        end_to_end_training_time_sec=end_to_end_time,

        current_run_total_time_sec=current_run_total_time,

        backbone_parameter_count=backbone_params,

        head_parameter_count=head_params,

        total_parameter_count=total_params,

        pipeline_timing_status=timing_status,

        qubo_time_sec=fit_time,

        qubo_selected_candidate_time_sec=selected_candidate_time,

        qubo_tuning_enabled=args.qubo_tuning,

        qubo_num_reads_selected=selected_reads,

        qubo_num_sweeps_selected=selected_sweeps,

        qubo_grid_protocol=qubo_grid_protocol,

        qubo_scale_multiplier_selected=selected_multiplier,

        qubo_solver_seed_selected=(
            winner["solver_seed"]
            if winner is not None
            else args.seed
        ),

        qubo_validation_accuracy=val_acc,

        qubo_validation_fraction=args.validation_fraction,

        qubo_grid_size=(
            len(tuning_rows)
            if tuning_rows is not None
            else 1
        ),

        qubo_selection_metric=selection_metric,

        representation_artifact_id=representation.get(
            "artifact_id",
            "",
        ),

        representation_path=str(
            rep_path.resolve()
        ),

        representation_cache_status=rep_source,

        n_train=len(y_train),

        n_validation=len(y_val),

        n_test=len(y_test),

        dataset_fingerprint=metadata.get(
            "dataset_fingerprint",
            "",
        ),

        split_protocol=metadata.get(
            "split_protocol",
            "",
        ),

        representation_sha256=representation.get(
            "representation_sha256",
            "",
        ),

        notes=(
            notes
            + (
                f"; tuning_csv={tuning_csv_path}"
                if tuning_csv_path is not None
                else ""
            )
        ),
    )


if __name__ == "__main__":
    main()