"""QUBO/Ising binary classifier head for Stroke DFA representations.

Hidden units are standardized using training representations only.

The QUBO search combines:
- Simulated annealing at multiple alpha scales.
- Class-mean, Ridge and random binary initializations.
- Greedy single-spin coordinate refinement.
- Validation-based candidate selection and threshold calibration.

Test labels are not used for candidate construction, ranking,
scale selection or threshold selection.
"""

import sys
import math
import time
from numbers import Integral, Real
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import neal

from models.ls_heads import fit_ridge_regression

from utils.stroke_representation import (
    load_stroke_head_representation,
    build_in_memory_representation,
)

from utils.stroke_binary_features import standardize_hidden_features

from utils.stroke_metrics import (
    find_best_threshold,
    calculate_metrics,
)

from utils.seed import set_seed

from experiments.stroke_experiments.stroke_bnn_dfa import train_dfa

from experiments.stroke_experiments.stroke_results_utils import (
    append_result,
    Timer,
)

from utils.stroke_config import (
    QUBO_NUM_READS,
    QUBO_NUM_SWEEPS,
    QUBO_RANDOM_SEED_STARTS,
    QUBO_ALPHA_MULTIPLIERS,
    QUBO_TOP_CANDIDATES_PER_SCALE,
)


_MAX_SOLVER_SEED = (2 ** 32) - 1

# The expected Stroke DFA backbone parameter count for the
# existing experiment configuration.
DEFAULT_BACKBONE_PARAMETER_COUNT = 1408


# ---------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------

def _validate_positive_integer(value, name):

    if (
        not isinstance(value, Integral)
        or isinstance(value, (bool, np.bool_))
        or value <= 0
    ):
        raise ValueError(
            f"{name} must be a positive integer"
        )

    return int(value)


def _validate_seed(seed):

    if (
        not isinstance(seed, Integral)
        or isinstance(seed, (bool, np.bool_))
        or not 0 <= int(seed) <= _MAX_SOLVER_SEED
    ):
        raise ValueError(
            f"seed must be an integer in [0, {_MAX_SOLVER_SEED}]"
        )

    return int(seed)


def _validate_positive_real(value, name):

    if (
        not isinstance(value, Real)
        or isinstance(value, (bool, np.bool_))
        or not math.isfinite(float(value))
        or float(value) <= 0
    ):
        raise ValueError(
            f"{name} must be finite and positive"
        )

    return float(value)


def _validate_solver_response(
    response,
    expected_variables,
    context,
):
    """Validate solver samples and return their variable ordering."""

    try:
        sample_count = len(response)
        variables = list(response.variables)
        samples = np.asarray(response.record.sample)

    except Exception as exc:

        raise RuntimeError(
            f"{context} returned an invalid solver response"
        ) from exc

    if sample_count == 0:

        raise RuntimeError(
            f"{context} returned no samples"
        )

    if len(set(variables)) != len(variables):

        raise RuntimeError(
            f"{context} response contains duplicate variables"
        )

    missing = sorted(
        set(expected_variables).difference(variables)
    )

    if missing:

        raise RuntimeError(
            f"{context} response is missing variables: {missing}"
        )

    if (
        samples.ndim != 2
        or samples.shape[0] != sample_count
        or samples.shape[1] != len(variables)
    ):

        raise RuntimeError(
            f"{context} response has an invalid sample matrix"
        )

    positions = [
        variables.index(variable)
        for variable in expected_variables
    ]

    for row_index in range(sample_count):

        for variable, column_index in zip(
            expected_variables,
            positions,
        ):

            spin = samples[row_index, column_index]

            if (
                isinstance(spin, (bool, np.bool_))
                or not isinstance(spin, Real)
                or not math.isfinite(float(spin))
                or float(spin) not in (-1.0, 1.0)
            ):

                raise RuntimeError(
                    f"{context} returned invalid spin {spin!r} "
                    f"for variable {variable}"
                )

    return variables, samples


def _validate_solver_sample(
    sample,
    expected_variables,
    context,
):
    """Validate a single returned Ising sample."""

    try:
        variables = set(sample.keys())

    except Exception as exc:

        raise RuntimeError(
            f"{context} sample is not a variable mapping"
        ) from exc

    missing = sorted(
        set(expected_variables).difference(variables)
    )

    if missing:

        raise RuntimeError(
            f"{context} sample is missing variables: {missing}"
        )

    validated = {}

    for variable in expected_variables:

        spin = sample[variable]

        if (
            isinstance(spin, (bool, np.bool_))
            or not isinstance(spin, Real)
            or not math.isfinite(float(spin))
            or float(spin) not in (-1.0, 1.0)
        ):

            raise RuntimeError(
                f"{context} returned invalid spin {spin!r}"
            )

        validated[variable] = int(spin)

    return validated


# ---------------------------------------------------------
# Ising model construction
# ---------------------------------------------------------

def build_ising_model(H, target, alpha):
    """Build the Ising energy for centered signed-target squared error."""

    H64 = torch.as_tensor(H).detach().to(
        device="cpu",
        dtype=torch.float64,
    )

    target64 = torch.as_tensor(target).detach().reshape(-1).to(
        device="cpu",
        dtype=torch.float64,
    )

    if (
        H64.ndim != 2
        or H64.shape[0] != target64.shape[0]
        or H64.shape[0] == 0
        or H64.shape[1] == 0
    ):

        raise ValueError(
            "QUBO requires aligned, non-empty features and targets"
        )

    if (
        not torch.isfinite(H64).all()
        or not torch.isfinite(target64).all()
    ):

        raise ValueError(
            "QUBO requires finite features and targets"
        )

    alpha = _validate_positive_real(alpha, "alpha")

    H_centered = (
        H64 - H64.mean(dim=0, keepdim=True)
    )

    target_centered = (
        target64 - target64.mean()
    )

    gram = H_centered.T @ H_centered

    if not torch.isfinite(gram).all():

        raise ValueError(
            "Non-finite feature Gram matrix during QUBO construction"
        )

    quadratic = (alpha ** 2) * gram

    linear = (
        -2.0
        * alpha
        * (H_centered.T @ target_centered)
    )

    if (
        not torch.isfinite(quadratic).all()
        or not torch.isfinite(linear).all()
    ):

        raise ValueError(
            "Non-finite QUBO coefficients"
        )

    hidden_size = H64.shape[1]

    h = {
        i: float(linear[i].item())
        for i in range(hidden_size)
    }

    J = {}

    for i in range(hidden_size):

        for j in range(i + 1, hidden_size):

            coefficient = (
                2.0 * float(quadratic[i, j].item())
            )

            if abs(coefficient) > 1e-12:

                J[(i, j)] = coefficient

    return h, J


def _binary_sign(values, fallback=None):

    values = torch.as_tensor(
        values,
        dtype=torch.float32,
    )

    signs = torch.sign(values)

    if fallback is not None:

        fallback = torch.as_tensor(
            fallback,
            dtype=torch.float32,
        )

        signs = torch.where(
            signs == 0,
            torch.sign(fallback),
            signs,
        )

    return torch.where(
        signs == 0,
        torch.ones_like(signs),
        signs,
    )


def _ising_energy(bits, h, J):

    linear_energy = sum(
        float(h.get(i, 0.0)) * int(bits[i])
        for i in range(len(bits))
    )

    quadratic_energy = sum(
        float(value) * int(bits[i]) * int(bits[j])
        for (i, j), value in J.items()
    )

    return float(
        linear_energy + quadratic_energy
    )


# ---------------------------------------------------------
# Coordinate refinement
# ---------------------------------------------------------

def _refine_ising_bits(
    bits,
    h,
    J,
    max_passes=50,
):
    """Greedy single-spin coordinate descent."""

    spins = [
        int(value)
        for value in bits
    ]

    neighbors = [
        []
        for _ in spins
    ]

    for (i, j), coupling in J.items():

        neighbors[i].append(
            (j, float(coupling))
        )

        neighbors[j].append(
            (i, float(coupling))
        )

    for _ in range(max_passes):

        changed = False

        for i in range(len(spins)):

            local_field = float(
                h.get(i, 0.0)
            )

            local_field += sum(
                coupling * spins[j]
                for j, coupling in neighbors[i]
            )

            delta_energy = (
                -2.0 * spins[i] * local_field
            )

            if delta_energy < -1e-10:

                spins[i] *= -1
                changed = True

        if not changed:
            break

    return tuple(spins)


# ---------------------------------------------------------
# Single QUBO optimization
# ---------------------------------------------------------

def optimize_binary_class(
    H,
    target,
    alpha,
    num_reads,
    seed,
    num_sweeps=QUBO_NUM_SWEEPS,
):
    """Return the lowest-energy binary weight vector from one solve."""

    num_reads = _validate_positive_integer(
        num_reads,
        "num_reads",
    )

    num_sweeps = _validate_positive_integer(
        num_sweeps,
        "num_sweeps",
    )

    seed = _validate_seed(seed)

    alpha = _validate_positive_real(
        alpha,
        "alpha",
    )

    h, J = build_ising_model(
        H,
        target,
        alpha,
    )

    try:

        response = (
            neal.SimulatedAnnealingSampler().sample_ising(
                h,
                J,
                num_reads=num_reads,
                num_sweeps=num_sweeps,
                seed=seed,
            )
        )

    except Exception as exc:

        raise RuntimeError(
            "Simulated annealing failed"
        ) from exc

    hidden_size = torch.as_tensor(H).shape[1]

    expected_variables = list(
        range(hidden_size)
    )

    _validate_solver_response(
        response,
        expected_variables,
        "simulated annealing",
    )

    try:

        sample = response.first.sample

    except Exception as exc:

        raise RuntimeError(
            "Solver response has no first sample"
        ) from exc

    sample = _validate_solver_sample(
        sample,
        expected_variables,
        "simulated annealing",
    )

    return torch.tensor(
        [
            float(sample[i])
            for i in expected_variables
        ],
        dtype=torch.float32,
    )


# ---------------------------------------------------------
# Multi-scale candidate generation
# ---------------------------------------------------------

def sample_binary_candidates(
    H,
    target,
    base_alpha,
    num_reads,
    seed,
    alpha_multipliers=QUBO_ALPHA_MULTIPLIERS,
    top_k=QUBO_TOP_CANDIDATES_PER_SCALE,
    num_sweeps=QUBO_NUM_SWEEPS,
    random_seed_starts=QUBO_RANDOM_SEED_STARTS,
):
    """Generate distinct candidates across all configured alpha scales."""

    num_reads = _validate_positive_integer(
        num_reads,
        "num_reads",
    )

    num_sweeps = _validate_positive_integer(
        num_sweeps,
        "num_sweeps",
    )

    seed = _validate_seed(seed)

    top_k = _validate_positive_integer(
        top_k,
        "top_k",
    )

    if (
        not isinstance(random_seed_starts, Integral)
        or isinstance(random_seed_starts, (bool, np.bool_))
        or random_seed_starts < 0
    ):

        raise ValueError(
            "random_seed_starts must be a non-negative integer"
        )

    base_alpha = _validate_positive_real(
        base_alpha,
        "base_alpha",
    )

    H_cpu = torch.as_tensor(H).detach().to(
        device="cpu",
        dtype=torch.float32,
    )

    target_cpu = torch.as_tensor(target).detach().reshape(-1).to(
        device="cpu",
        dtype=torch.float32,
    )

    if (
        H_cpu.ndim != 2
        or H_cpu.shape[0] != target_cpu.shape[0]
        or H_cpu.shape[0] == 0
        or H_cpu.shape[1] == 0
    ):

        raise ValueError(
            "Candidate generation requires aligned non-empty data"
        )

    if (
        not torch.isfinite(H_cpu).all()
        or not torch.isfinite(target_cpu).all()
    ):

        raise ValueError(
            "Candidate generation requires finite inputs"
        )

    try:

        alpha_multipliers = tuple(
            alpha_multipliers
        )

    except TypeError as exc:

        raise ValueError(
            "alpha_multipliers must be a non-empty sequence"
        ) from exc

    if not alpha_multipliers:

        raise ValueError(
            "At least one alpha multiplier is required"
        )

    alpha_multipliers = tuple(
        _validate_positive_real(
            multiplier,
            "QUBO alpha multiplier",
        )
        for multiplier in alpha_multipliers
    )

    if len(set(alpha_multipliers)) != len(alpha_multipliers):

        raise ValueError(
            "QUBO alpha multipliers must be unique"
        )

    positive_mask = target_cpu > 0
    negative_mask = target_cpu < 0

    if (
        not positive_mask.any()
        or not negative_mask.any()
    ):

        raise ValueError(
            "QUBO requires signed targets from both classes"
        )

    hidden_size = H_cpu.shape[1]

    rng = np.random.default_rng(seed)

    sampler = neal.SimulatedAnnealingSampler()

    candidates = []

    # Important:
    # The same binary vector at different alpha scales represents
    # a different classifier and must not be discarded.
    seen = set()

    class_mean_direction = (
        H_cpu[positive_mask].mean(dim=0)
        - H_cpu[negative_mask].mean(dim=0)
    )

    class_mean_seed = _binary_sign(
        class_mean_direction
    )

    ridge_coefficients = fit_ridge_regression(
        H_cpu,
        target_cpu,
        lambda_relative=1e-3,
    )[:-1, 0].to(
        dtype=torch.float32
    )

    ridge_seed = _binary_sign(
        ridge_coefficients,
        class_mean_direction,
    )

    for scale_index, multiplier in enumerate(
        alpha_multipliers
    ):

        alpha = base_alpha * multiplier

        h, J = build_ising_model(
            H_cpu,
            target_cpu,
            alpha,
        )

        solver_seed = (
            seed + 104729 * scale_index
        ) % (_MAX_SOLVER_SEED + 1)

        try:

            response = sampler.sample_ising(
                h,
                J,
                num_reads=num_reads,
                num_sweeps=num_sweeps,
                seed=solver_seed,
            )

        except Exception as exc:

            raise RuntimeError(
                f"Annealing failed at alpha multiplier {multiplier}"
            ) from exc

        response_variables, samples = (
            _validate_solver_response(
                response,
                list(range(hidden_size)),
                "simulated annealing",
            )
        )

        variable_positions = {
            variable: index
            for index, variable in enumerate(
                response_variables
            )
        }

        energies = np.asarray(
            response.record.energy,
            dtype=np.float64,
        )

        if (
            energies.ndim != 1
            or len(energies) != len(samples)
            or not np.isfinite(energies).all()
        ):

            raise RuntimeError(
                "Solver returned invalid energy values"
            )

        best_indices = np.argsort(
            energies
        )[:min(top_k, len(energies))]

        # ---------------------------------------------
        # Annealing candidates and refined candidates
        # ---------------------------------------------

        for index in best_indices:

            row = samples[index]

            bits = tuple(
                1 if int(
                    row[variable_positions[i]]
                ) == 1 else -1
                for i in range(hidden_size)
            )

            alternatives = (
                (bits, "annealing"),
                (
                    _refine_ising_bits(
                        bits,
                        h,
                        J,
                    ),
                    "coordinate_refinement",
                ),
            )

            for candidate_bits, source in alternatives:

                candidate_key = (
                    candidate_bits,
                    float(alpha),
                )

                if candidate_key in seen:
                    continue

                seen.add(candidate_key)

                candidates.append({
                    "weights": torch.tensor(
                        candidate_bits,
                        dtype=torch.float32,
                    ),

                    "alpha": float(alpha),

                    "alpha_multiplier": float(
                        multiplier
                    ),

                    "energy": _ising_energy(
                        candidate_bits,
                        h,
                        J,
                    ),

                    "candidate_source": source,
                })

        # ---------------------------------------------
        # Training-only initializations
        # ---------------------------------------------

        seeded_vectors = [
            (
                "class_mean_seed",
                tuple(
                    int(v)
                    for v in class_mean_seed.tolist()
                ),
            ),

            (
                "ridge_seed",
                tuple(
                    int(v)
                    for v in ridge_seed.tolist()
                ),
            ),
        ]

        for random_index in range(
            int(random_seed_starts)
        ):

            random_bits = tuple(
                int(v)
                for v in rng.choice(
                    np.array([-1, 1]),
                    size=hidden_size,
                )
            )

            seeded_vectors.append((
                f"random_seed_{random_index}",
                random_bits,
            ))

        for source, seed_bits in seeded_vectors:

            refined_bits = _refine_ising_bits(
                seed_bits,
                h,
                J,
                max_passes=50,
            )

            alternatives = (
                (seed_bits, source),
                (
                    refined_bits,
                    f"{source}_qubo_refined",
                ),
            )

            for candidate_bits, candidate_source in alternatives:

                candidate_key = (
                    candidate_bits,
                    float(alpha),
                )

                if candidate_key in seen:
                    continue

                seen.add(candidate_key)

                candidates.append({
                    "weights": torch.tensor(
                        candidate_bits,
                        dtype=torch.float32,
                    ),

                    "alpha": float(alpha),

                    "alpha_multiplier": float(
                        multiplier
                    ),

                    "energy": _ising_energy(
                        candidate_bits,
                        h,
                        J,
                    ),

                    "candidate_source": candidate_source,
                })

    if not candidates:

        raise RuntimeError(
            "QUBO search returned no distinct candidates"
        )

    return candidates


# ---------------------------------------------------------
# Alpha calibration and bias recovery
# ---------------------------------------------------------

def calculate_alpha(
    H,
    labels,
    lambda_relative=1e-4,
):
    """Estimate QUBO score scale using training-only Ridge regression."""

    H64 = torch.as_tensor(H).detach().to(
        device="cpu",
        dtype=torch.float64,
    )

    labels64 = torch.as_tensor(labels).detach().reshape(-1).to(
        device="cpu",
        dtype=torch.float64,
    )

    if (
        H64.ndim != 2
        or H64.shape[0] != labels64.shape[0]
        or H64.shape[0] == 0
        or H64.shape[1] == 0
    ):

        raise ValueError(
            "Alpha calibration requires aligned non-empty inputs"
        )

    if (
        not torch.isfinite(H64).all()
        or not torch.isfinite(labels64).all()
    ):

        raise ValueError(
            "Alpha calibration requires finite inputs"
        )

    if not torch.isin(
        labels64,
        torch.tensor(
            [0.0, 1.0],
            dtype=torch.float64,
        ),
    ).all():

        raise ValueError(
            "Labels must be encoded as {0,1}"
        )

    signed_targets = (
        2.0 * labels64 - 1.0
    )

    try:

        coefficients = fit_ridge_regression(
            H64,
            signed_targets,
            lambda_relative=lambda_relative,
        )[:-1, 0]

    except ValueError as exc:

        if "Feature energy is zero or non-finite" in str(exc):

            raise ValueError(
                "Alpha calibration failed: hidden features have "
                "zero or non-finite energy."
            ) from exc

        raise

    alpha = (
        torch.linalg.vector_norm(coefficients)
        / (H64.shape[1] ** 0.5)
    )

    alpha_value = float(
        alpha.item()
    )

    if (
        not np.isfinite(alpha_value)
        or alpha_value <= 1e-8
    ):

        raise ValueError(
            "Alpha calibration is degenerate. "
            "Inspect the hidden representation."
        )

    return alpha_value


def recover_bias(
    H,
    target,
    weights,
    alpha,
):
    """Recover intercept using training data only."""

    return (
        target.mean()
        - alpha * (H.mean(dim=0) @ weights)
    ).item()


# ---------------------------------------------------------
# Representation loading
# ---------------------------------------------------------

def _load_representation(representation_source):
    """Load either an in-memory representation or a saved representation."""

    if isinstance(representation_source, dict):

        data = representation_source

    else:

        representation_path = Path(
            representation_source
        )

        if not representation_path.exists():

            raise FileNotFoundError(
                f"Representation file not found: "
                f"{representation_path}"
            )

        data = load_stroke_head_representation(
            representation_path
        )

    required_keys = {
        "H_train",
        "H_val",
        "H_test",
        "y_train",
        "y_val",
        "y_test",
    }

    missing = required_keys.difference(
        data.keys()
    )

    if missing:

        raise ValueError(
            f"Representation is missing required keys: "
            f"{sorted(missing)}"
        )

    return data


# ---------------------------------------------------------
# Validation-based QUBO model selection
# ---------------------------------------------------------

def train_qubo(
    representation_path,
    seed,
):

    seed = _validate_seed(seed)

    set_seed(seed)

    qubo_search_started = time.perf_counter()

    data = _load_representation(
        representation_path
    )

    H_train, H_val, H_test, transform = (
        standardize_hidden_features(
            data["H_train"],
            data["H_val"],
            data["H_test"],
        )
    )

    y_train = torch.as_tensor(
        data["y_train"]
    ).float().reshape(-1)

    y_val = torch.as_tensor(
        data["y_val"]
    ).float().reshape(-1)

    y_test = torch.as_tensor(
        data["y_test"]
    ).float().reshape(-1)

    if (
        len(H_train) != len(y_train)
        or len(H_val) != len(y_val)
        or len(H_test) != len(y_test)
    ):

        raise ValueError(
            "Representation features and labels have mismatched lengths"
        )

    if (
        not torch.isfinite(H_train).all()
        or not torch.isfinite(H_val).all()
        or not torch.isfinite(H_test).all()
    ):

        raise ValueError(
            "Standardized representations contain non-finite values"
        )

    for split_name, labels in (
        ("Training", y_train),
        ("Validation", y_val),
        ("Test", y_test),
    ):

        if not torch.isin(
            labels,
            torch.tensor([0.0, 1.0]),
        ).all():

            raise ValueError(
                f"{split_name} labels must be binary {{0,1}}"
            )

    if len(torch.unique(y_train)) != 2:

        raise ValueError(
            "Training data must contain both classes"
        )

    if len(torch.unique(y_val)) != 2:

        raise ValueError(
            "Validation data must contain both classes"
        )

    target_train = (
        2.0 * y_train - 1.0
    )

    # Alpha calibration uses training data only.
    base_alpha = calculate_alpha(
        H_train,
        y_train,
    )

    candidate_generation_started = time.perf_counter()

    candidates = sample_binary_candidates(
        H=H_train,
        target=target_train,
        base_alpha=base_alpha,
        num_reads=QUBO_NUM_READS,
        seed=seed,
    )

    candidate_generation_seconds = (
        time.perf_counter()
        - candidate_generation_started
    )

    validation_selection_started = time.perf_counter()

    best = None

    for candidate in candidates:

        weights = candidate["weights"]

        alpha = candidate["alpha"]

        bias = recover_bias(
            H_train,
            target_train,
            weights,
            alpha,
        )

        val_scores = (
            alpha * (H_val @ weights)
            + bias
        )

        # Threshold selection uses validation labels only.
        threshold, val_ba = find_best_threshold(
            y_val.numpy(),
            val_scores.numpy(),
        )

        val_metrics = calculate_metrics(
            y_val.numpy(),
            val_scores.numpy(),
            threshold,
        )

        validation_selection_score = float(
            np.mean([
                val_ba,
                val_metrics["f1"],
                val_metrics["pr_auc"],
                val_metrics["roc_auc"],
            ])
        )

        # Do not compare Ising energies across alpha scales.
        # Select candidates using validation metrics.
        selection_key = (
            validation_selection_score,
            float(val_ba),
            float(val_metrics["f1"]),
            float(val_metrics["pr_auc"]),
            float(val_metrics["roc_auc"]),
        )

        if (
            best is None
            or selection_key > best["selection_key"]
        ):

            best = {
                "selection_key": selection_key,

                "validation_selection_score":
                    validation_selection_score,

                "candidate": candidate,

                "weights": weights,

                "alpha": alpha,

                "bias": float(bias),

                "threshold": float(threshold),

                "validation_balanced_accuracy":
                    float(val_ba),

                "validation_f1":
                    float(val_metrics["f1"]),

                "validation_pr_auc":
                    float(val_metrics["pr_auc"]),

                "validation_roc_auc":
                    float(val_metrics["roc_auc"]),
            }

    if best is None:

        raise RuntimeError(
            "Validation selection failed: no candidate was evaluated"
        )

    validation_selection_seconds = (
        time.perf_counter()
        - validation_selection_started
    )

    qubo_search_seconds = (
        time.perf_counter()
        - qubo_search_started
    )

    # Test evaluation happens only after model selection.
    test_scores = (
        best["alpha"] * (
            H_test @ best["weights"]
        )
        + best["bias"]
    )

    metrics = calculate_metrics(
        y_test.numpy(),
        test_scores.numpy(),
        best["threshold"],
    )

    selected_multiplier = float(
        best["candidate"]["alpha_multiplier"]
    )

    selected_scale_index = list(
        QUBO_ALPHA_MULTIPLIERS
    ).index(selected_multiplier)

    selected_solver_seed = (
        int(seed) + 104729 * selected_scale_index
    ) % (_MAX_SOLVER_SEED + 1)

    return {
        "method": "QUBO Binary",

        "seed": int(
            data.get(
                "training_seed",
                data.get("seed", seed),
            )
        ),

        "head_seed": int(seed),

        "threshold": best["threshold"],

        "validation_balanced_accuracy":
            best["validation_balanced_accuracy"],

        "validation_selection_score":
            best["validation_selection_score"],

        "validation_f1":
            best["validation_f1"],

        "validation_pr_auc":
            best["validation_pr_auc"],

        "validation_roc_auc":
            best["validation_roc_auc"],

        "binary_weights":
            best["weights"].numpy(),

        "alpha":
            float(best["alpha"]),

        "base_alpha":
            float(base_alpha),

        "alpha_multiplier":
            selected_multiplier,

        "bias":
            float(best["bias"]),

        "qubo_num_reads":
            QUBO_NUM_READS,

        "qubo_num_reads_per_scale":
            QUBO_NUM_READS,

        "qubo_num_sweeps":
            QUBO_NUM_SWEEPS,

        "qubo_solver_seed_base":
            int(seed),

        "qubo_solver_seed_selected":
            int(selected_solver_seed),

        "qubo_solver_seed_rule":
            "(head_seed + 104729 * alpha_grid_index) mod 2**32",

        "qubo_random_seed_starts":
            QUBO_RANDOM_SEED_STARTS,

        "qubo_top_candidates_per_scale":
            QUBO_TOP_CANDIDATES_PER_SCALE,

        "qubo_total_reads":
            QUBO_NUM_READS * len(
                QUBO_ALPHA_MULTIPLIERS
            ),

        "qubo_alpha_multipliers":
            list(QUBO_ALPHA_MULTIPLIERS),

        "qubo_candidate_count":
            len(candidates),

        "qubo_search_seconds":
            float(qubo_search_seconds),

        "qubo_candidate_generation_seconds":
            float(candidate_generation_seconds),

        "qubo_validation_selection_seconds":
            float(validation_selection_seconds),

        "qubo_energy":
            float(best["candidate"]["energy"]),

        "qubo_candidate_source":
            best["candidate"]["candidate_source"],

        "hidden_feature_transform":
            transform["transform"],

        "standardized_constant_units":
            transform["constant_units"],

        **metrics,
    }


# ---------------------------------------------------------
# Experiment entry point
# ---------------------------------------------------------

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--representation",
        type=Path,
        default=None,
        help=(
            "Path to an existing representation. "
            "If omitted, the backbone is trained in memory."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Experiment seed",
    )

    args = parser.parse_args()

    if args.representation is not None:

        if not args.representation.exists():

            raise FileNotFoundError(
                f"Representation file not found: "
                f"{args.representation}"
            )

        rep_source = args.representation

        backbone_time = 0.0

        # Use stored metadata if available.
        backbone_params = DEFAULT_BACKBONE_PARAMETER_COUNT
        try:
            loaded_rep = load_stroke_head_representation(rep_source)
            meta = loaded_rep.get("metadata", {}) if isinstance(loaded_rep, dict) else {}
            stored_count = loaded_rep.get(
                "backbone_parameter_count",
                meta.get("backbone_parameter_count") if isinstance(meta, dict) else None,
            )
            if stored_count is not None:
                backbone_params = int(stored_count)
        except Exception:
            backbone_params = DEFAULT_BACKBONE_PARAMETER_COUNT

    else:

        print(
            "Training fresh BNN-DFA backbone in memory "
            f"with seed {args.seed}..."
        )

        with Timer() as backbone_timer:

            dfa_result = train_dfa(
                args.seed,
                overwrite=True,
                output_dir=None,
            )

        backbone_time = backbone_timer.seconds

        backbone_params = sum(
            parameter.numel()
            for parameter in dfa_result["model"].parameters()
        )

        rep_source = build_in_memory_representation(
            dfa_result,
            feature_names=dfa_result["feature_names"],
        )

    with Timer() as head_timer:

        result = train_qubo(
            rep_source,
            args.seed,
        )

    print("\nQUBO Binary")

    print(
        f"Validation BA: "
        f"{result['validation_balanced_accuracy'] * 100:.4f}%"
    )

    print(
        f"Test BA: "
        f"{result['balanced_accuracy'] * 100:.4f}%"
    )

    print(
        f"F1: {result['f1'] * 100:.4f}%"
    )

    print(
        f"ROC-AUC: {result['roc_auc'] * 100:.4f}%"
    )

    print(
        f"PR-AUC: {result['pr_auc'] * 100:.4f}%"
    )

    print(
        f"Base alpha: {result['base_alpha']:.6f}"
    )

    print(
        f"Selected alpha: {result['alpha']:.6f} "
        f"(multiplier {result['alpha_multiplier']})"
    )

    print(
        f"Candidates: {result['qubo_candidate_count']}"
    )

    print(
        f"Candidate generation: "
        f"{result['qubo_candidate_generation_seconds']:.4f}s"
    )

    print(
        f"Validation selection: "
        f"{result['qubo_validation_selection_seconds']:.4f}s"
    )

    print(
        f"Total QUBO search: "
        f"{result['qubo_search_seconds']:.4f}s"
    )

    # -----------------------------------------------------
    # Parameter accounting
    # -----------------------------------------------------

    binary_weight_count = len(
        result["binary_weights"]
    )

    # Effective classifier-head parameter accounting:
    # binary weights + selected alpha + recovered bias.
    head_params = (
        binary_weight_count + 2
    )

    total_params = (
        backbone_params + head_params
    )

    print("\nParameter accounting")

    print(
        f"Backbone parameters: {backbone_params}"
    )

    print(
        f"Binary head weights: {binary_weight_count}"
    )

    print(
        f"Alpha scale + bias: 2"
    )

    print(
        f"Total effective head parameters: {head_params}"
    )

    print(
        f"Total effective model parameters: {total_params}"
    )

    # -----------------------------------------------------
    # Timing
    # -----------------------------------------------------

    total_time = (
        backbone_time + head_timer.seconds
    )

    print("\nTiming")

    print(
        f"Backbone training: {backbone_time:.4f}s"
    )

    print(
        f"Head fitting and representation loading: "
        f"{head_timer.seconds:.4f}s"
    )

    print(
        f"End-to-end time: {total_time:.4f}s"
    )

    # -----------------------------------------------------
    # Results
    # -----------------------------------------------------

    append_result(
        experiment="stroke_dfa_qubo",

        method=(
            "BNN + DFA + QUBO "
            "(Ridge LS scale initialization)"
        ),

        seed=result["seed"],

        balanced_accuracy=result["balanced_accuracy"],

        f1_score=result["f1"],

        precision=result["precision"],

        recall=result["recall"],

        roc_auc=result["roc_auc"],

        pr_auc=result["pr_auc"],

        validation_balanced_accuracy=
            result["validation_balanced_accuracy"],

        threshold=result["threshold"],

        training_time_sec=backbone_time,

        backbone_training_time_sec=backbone_time,

        head_fit_time_sec=head_timer.seconds,

        qubo_time_sec=result["qubo_search_seconds"],

        current_run_total_time_sec=total_time,

        end_to_end_training_time_sec=total_time,

        # Corrected: total includes the classifier head.
        parameter_count=total_params,

        backbone_parameter_count=backbone_params,

        head_parameter_count=head_params,

        total_parameter_count=total_params,

        qubo_tuning_enabled=False,

        qubo_num_reads_selected=
            result["qubo_num_reads"],

        qubo_num_sweeps_selected=
            result["qubo_num_sweeps"],

        qubo_scale_multiplier_selected=
            result["alpha_multiplier"],
    )