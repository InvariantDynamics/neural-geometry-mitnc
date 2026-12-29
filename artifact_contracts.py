"""
artifact_contracts.py — Executable Artifact Schemas for the Neural Geometry Research Program.

This module defines the deterministic, versioned, checksum-aware data contracts that every
experiment in the neural geometry interpretability pipeline MUST produce. These schemas enforce
reproducibility by construction: any artifact that does not pass validation cannot be admitted
to the evidence register.

Schema Version: 1.0.0
Author: Neural Geometry Research Infrastructure Team
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum, auto
from typing import Any, Optional, Union

import numpy as np

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1: SCHEMA VERSION CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════

SCHEMA_VERSION: str = "1.0.0"
SCHEMA_CREATED_AT: str = "2025-06-01T00:00:00Z"
SCHEMA_CHECKSUM_ALGORITHM: str = "sha256"
MINIMUM_PYTHON_VERSION: str = "3.10"

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2: ENUMERATIONS
# ═══════════════════════════════════════════════════════════════════════════════


class Phase(Enum):
    """Experimental phase gates. Each phase has a distinct contract freeze status."""
    P0_CONTRACT_FREEZE = "P0_CONTRACT_FREEZE"
    P1_FOUNDATION = "P1_FOUNDATION"
    P2_SCALING = "P2_SCALING"
    P3_DOMAIN = "P3_DOMAIN"
    P4_PRODUCT = "P4_PRODUCT"


class StateType(Enum):
    """The type of internal state captured from the model."""
    RESIDUAL_STREAM = "RESIDUAL_STREAM"
    MLP_OUTPUT = "MLP_OUTPUT"
    ATTENTION_OUTPUT = "ATTENTION_OUTPUT"
    SAE_LATENT = "SAE_LATENT"


class TokenPositionPolicy(Enum):
    """Policy for selecting which token positions to capture activations from."""
    LAST_TOKEN = "LAST_TOKEN"
    ALL_TOKENS = "ALL_TOKENS"
    POSITION_RANGE = "POSITION_RANGE"


class NormalizationType(Enum):
    """Normalization applied to activations before downstream analysis."""
    NONE = "NONE"
    L2 = "L2"
    LAYER_NORM = "LAYER_NORM"


class GroundTruthType(Enum):
    """How the ground-truth concept structure was determined."""
    EXACT = "EXACT"                          # e.g., mathematically defined circle
    CONSTRUCTED = "CONSTRUCTED"              # e.g., synthetic data with known structure
    DOMAIN_REFERENCE = "DOMAIN_REFERENCE"    # e.g., human-validated taxonomy
    WEAK_PRIOR = "WEAK_PRIOR"                # e.g., assumed from literature


class Split(Enum):
    """Dataset splits for cross-fitting and evaluation."""
    TRAIN = "TRAIN"
    VAL = "VAL"
    TEST = "TEST"
    HOLDOUT = "HOLDOUT"


class CompressionType(Enum):
    """Compression algorithm for serialized activation shards."""
    NONE = "NONE"
    ZSTD = "ZSTD"
    LZ4 = "LZ4"


class DistanceMetric(Enum):
    """Distance metric between probability distributions."""
    HELLINGER = "HELLINGER"
    BHATTACHARYYA = "BHATTACHARYYA"
    KL = "KL"
    JS = "JS"


class ManifoldType(Enum):
    """Topological type of the fitted manifold."""
    CIRCLE = "CIRCLE"
    LINE = "LINE"
    GRID = "GRID"
    CYLINDER = "CYLINDER"
    TREE = "TREE"
    SPLINE = "SPLINE"
    GRAPH_GEODESIC = "GRAPH_GEODESIC"
    DIFFUSION_MAP = "DIFFUSION_MAP"


class EvaluationSplit(Enum):
    """Splits permitted for evaluation (must differ from fitting split)."""
    VAL = "VAL"
    TEST = "TEST"
    HOLDOUT = "HOLDOUT"


class InterventionType(Enum):
    """Type of geometric intervention applied."""
    LINEAR_CHORD = "LINEAR_CHORD"
    TANGENT = "TANGENT"
    GEODESIC = "GEODESIC"
    PULLBACK = "PULLBACK"


class BootstrapMethod(Enum):
    """Bootstrap confidence interval method."""
    BCA = "BCA"              # Bias-corrected and accelerated
    PERCENTILE = "PERCENTILE"
    BASIC = "BASIC"


class TopologyMethod(Enum):
    """Method used for topology validation."""
    PERSISTENT_HOMOLOGY = "PERSISTENT_HOMOLOGY"
    MAPPER = "MAPPER"
    BETTI_ESTIMATE = "BETTI_ESTIMATE"


class StatTestType(Enum):
    """Type of statistical hypothesis test."""
    PERMUTATION = "PERMUTATION"
    BOOTSTRAP_CI = "BOOTSTRAP_CI"
    MANTEL = "MANTEL"
    DISTANCE_CORRELATION = "DISTANCE_CORRELATION"
    WILCOXON = "WILCOXON"


class CorrectionMethod(Enum):
    """Multiple comparison correction method."""
    BH = "BH"                    # Benjamini-Hochberg
    WESTFALL_YOUNG = "Westfall_Young"


class EvidenceClass(Enum):
    """Class of evidence supporting a claim."""
    IMPLEMENTED = "IMPLEMENTED"
    PLANNED = "PLANNED"
    RESEARCH_HYPOTHESIS = "RESEARCH_HYPOTHESIS"
    EXTERNAL_ANCHOR = "EXTERNAL_ANCHOR"
    SPECULATIVE = "SPECULATIVE"


class ReplicationStatus(Enum):
    """Replication status of a claim."""
    NOT_ATTEMPTED = "NOT_ATTEMPTED"
    PARTIAL = "PARTIAL"
    FULL = "FULL"
    FAILED = "FAILED"


class RobustnessStatus(Enum):
    """Status of a robustness check."""
    PASS = "PASS"
    FAIL = "FAIL"
    WARNING = "WARNING"


class CorrectionMethodOptional(Enum):
    """Optional correction method for multiple comparisons."""
    BH = "BH"
    WESTFALL_YOUNG = "Westfall_Young"


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3: SUPPORTING DATACLASS TYPES
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True, kw_only=True)
class ModelConfig:
    """Configuration for the model under investigation.

    Fields:
        family: Model family name, e.g., "llama-3.1", "gpt2", "mistral".
        size: Model size variant, e.g., "8b", "70b", "405b".
        checkpoint_path: Absolute or relative path to the model weights directory/file.
        checkpoint_hash: SHA-256 hash of the consolidated model weights file.
        architecture_version: Version identifier for the architecture configuration.
        context_length: Maximum context length (in tokens) the model supports.
    """
    family: str
    size: str
    checkpoint_path: str
    checkpoint_hash: str
    architecture_version: str
    context_length: int

    def __post_init__(self) -> None:
        if not self.checkpoint_hash or len(self.checkpoint_hash) != 64:
            raise ValueError(
                f"checkpoint_hash must be a 64-character SHA-256 hex string, "
                f"got {self.checkpoint_hash!r}"
            )
        if self.context_length <= 0:
            raise ValueError(f"context_length must be positive, got {self.context_length}")


@dataclass(frozen=True, kw_only=True)
class BenchmarkConfig:
    """Configuration for the benchmark / concept family under test.

    Fields:
        task_name: Human-readable task identifier, e.g., "circle_recovery_weekdays".
        concept_family: Concept family name, e.g., "weekdays", "months", "cardinal_directions".
        ground_truth_type: How the ground-truth structure was established.
        expected_topology: Expected topological type, e.g., "S1", "R1", "T2".
        expected_intrinsic_dim: Expected intrinsic dimensionality of the concept manifold.
    """
    task_name: str
    concept_family: str
    ground_truth_type: GroundTruthType
    expected_topology: str
    expected_intrinsic_dim: int

    def __post_init__(self) -> None:
        if self.expected_intrinsic_dim < 0:
            raise ValueError(
                f"expected_intrinsic_dim must be non-negative, got {self.expected_intrinsic_dim}"
            )


@dataclass(frozen=True, kw_only=True)
class MetricConfig:
    """Configuration for metric computation.

    Fields:
        ps_components: List of Projection Shadow components to compute,
            e.g., ["arc_length", "angular_consistency", "radial_variance"].
        bootstrap_replicates: Number of bootstrap replicates for CI estimation.
        confidence_level: Confidence level (e.g., 0.95 for 95%% CIs).
        correction_method: Multiple comparison correction method name.
    """
    ps_components: list[str]
    bootstrap_replicates: int
    confidence_level: float
    correction_method: str

    def __post_init__(self) -> None:
        if not self.ps_components:
            raise ValueError("ps_components must not be empty")
        if self.bootstrap_replicates < 100:
            raise ValueError(
                f"bootstrap_replicates must be >= 100, got {self.bootstrap_replicates}"
            )
        if not (0.0 < self.confidence_level < 1.0):
            raise ValueError(
                f"confidence_level must be in (0, 1), got {self.confidence_level}"
            )


@dataclass(frozen=True, kw_only=True)
class InterventionConfig:
    """Configuration for intervention experiments.

    Fields:
        types: List of intervention types to evaluate.
        matched_budget_method: Method for budget matching across intervention types,
            e.g., "l2_norm_matched", "dimension_count_matched".
        evaluation_metrics: Metrics to compute for each intervention,
            e.g., ["ome", "utility_retention", "off_target_divergence"].
    """
    types: list[InterventionType]
    matched_budget_method: str
    evaluation_metrics: list[str]

    def __post_init__(self) -> None:
        if not self.types:
            raise ValueError("At least one intervention type must be specified")
        if not self.evaluation_metrics:
            raise ValueError("At least one evaluation metric must be specified")


@dataclass(frozen=True, kw_only=True)
class ComputeEnvironment:
    """Description of the compute environment where the run was executed.

    Fields:
        gpu_type: GPU model, e.g., "H100", "A100-80GB", "RTX4090".
        gpu_count: Number of GPUs allocated.
        cuda_version: CUDA runtime version, e.g., "12.4".
        driver_version: NVIDIA driver version, e.g., "550.54.15".
        cpu_count: Number of CPU cores.
        ram_gb: System RAM in gigabytes.
        provider: Cloud/compute provider, e.g., "aws", "lambda", "runpod", "local".
    """
    gpu_type: str
    gpu_count: int
    cuda_version: str
    driver_version: str
    cpu_count: int
    ram_gb: int
    provider: str

    def __post_init__(self) -> None:
        if self.gpu_count < 0:
            raise ValueError(f"gpu_count must be non-negative, got {self.gpu_count}")
        if self.cpu_count < 1:
            raise ValueError(f"cpu_count must be >= 1, got {self.cpu_count}")
        if self.ram_gb < 1:
            raise ValueError(f"ram_gb must be >= 1, got {self.ram_gb}")


@dataclass(frozen=True, kw_only=True)
class ProjectionSpec:
    """Specification for a projection or dimensionality reduction applied to activations.

    Fields:
        method: Projection method name, e.g., "PCA", "SAE", "UMAP", "RAW".
        params: Method-specific parameters (e.g., {"n_components": 2} for PCA).
    """
    method: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class BootstrapParams:
    """Parameters for bootstrap confidence interval estimation.

    Fields:
        method: Bootstrap CI method (BCA, PERCENTILE, or BASIC).
        replicates: Number of bootstrap replicates.
        confidence_level: Confidence level (e.g., 0.95).
        random_seed: Seed for the bootstrap random number generator.
    """
    method: BootstrapMethod
    replicates: int
    confidence_level: float
    random_seed: int

    def __post_init__(self) -> None:
        if self.replicates < 100:
            raise ValueError(f"replicates must be >= 100, got {self.replicates}")
        if not (0.0 < self.confidence_level < 1.0):
            raise ValueError(
                f"confidence_level must be in (0, 1), got {self.confidence_level}"
            )


@dataclass(frozen=True, kw_only=True)
class TopologyValidationResult:
    """Result of topology validation for a fitted manifold.

    Fields:
        method: Topology estimation method used.
        estimated_betti: Estimated Betti numbers [b0, b1, b2, ...].
        barcode_file: Path to the persistence barcode data file.
        persistence_diagram_file: Path to the persistence diagram image/data file.
        agreement_with_ground_truth: Optional agreement score with ground truth
            (1.0 = perfect agreement, 0.0 = no agreement).
    """
    method: TopologyMethod
    estimated_betti: list[int]
    barcode_file: str
    persistence_diagram_file: str
    agreement_with_ground_truth: Optional[float] = None

    def __post_init__(self) -> None:
        if any(b < 0 for b in self.estimated_betti):
            raise ValueError(f"All Betti numbers must be non-negative, got {self.estimated_betti}")
        if self.agreement_with_ground_truth is not None and not (
            0.0 <= self.agreement_with_ground_truth <= 1.0
        ):
            raise ValueError(
                f"agreement_with_ground_truth must be in [0, 1], "
                f"got {self.agreement_with_ground_truth}"
            )


@dataclass(frozen=True, kw_only=True)
class FitQualityMetrics:
    """Numerical quality metrics for a manifold fit.

    Fields:
        reconstruction_error: Mean reconstruction error (lower is better).
        explained_variance: Fraction of variance explained [0, 1].
        geodesic_distance_correlation: Correlation between fitted and true geodesic distances.
        neighborhood_preservation: Fraction of local neighborhoods preserved [0, 1].
    """
    reconstruction_error: float
    explained_variance: float
    geodesic_distance_correlation: float
    neighborhood_preservation: float

    def __post_init__(self) -> None:
        for name, value, low, high in [
            ("explained_variance", self.explained_variance, 0.0, 1.0),
            ("neighborhood_preservation", self.neighborhood_preservation, 0.0, 1.0),
        ]:
            if not (low <= value <= high):
                raise ValueError(f"{name} must be in [{low}, {high}], got {value}")


@dataclass(frozen=True, kw_only=True)
class TrajectoryPoint:
    """A single point in an intervention trajectory.

    Fields:
        step_index: Index of this point along the trajectory.
        activation_checkpoint: Serialized activation tensor metadata at this step.
            Stored as a dict with keys: shape, dtype, checksum.
        output_distribution: Serialized output distribution tensor metadata at this step.
            Stored as a dict with keys: shape, dtype, checksum.
        ome_cumulative: Cumulative OME (Observed Manifold Effect) up to this step.
        entropy: Output entropy at this step.
    """
    step_index: int
    activation_checkpoint: dict[str, Any]
    output_distribution: dict[str, Any]
    ome_cumulative: float
    entropy: float

    def __post_init__(self) -> None:
        if self.step_index < 0:
            raise ValueError(f"step_index must be non-negative, got {self.step_index}")
        for tensor_name in ("activation_checkpoint", "output_distribution"):
            tensor = getattr(self, tensor_name)
            required_keys = {"shape", "dtype", "checksum"}
            if not isinstance(tensor, dict):
                raise TypeError(f"{tensor_name} must be a dict, got {type(tensor)}")
            if not required_keys.issubset(tensor.keys()):
                raise ValueError(
                    f"{tensor_name} must contain keys {required_keys}, got {set(tensor.keys())}"
                )


@dataclass(frozen=True, kw_only=True)
class RobustnessCheck:
    """A single robustness check result.

    Fields:
        perturbation_type: Type of perturbation applied, e.g., "seed_change",
            "model_family_transfer", "hyperparameter_sweep".
        perturbation_params: Parameters describing the perturbation.
        metric_change: Relative change in the primary metric under perturbation.
        status: Whether the check passed, failed, or produced a warning.
    """
    perturbation_type: str
    perturbation_params: dict[str, Any]
    metric_change: float
    status: RobustnessStatus


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4: TENSOR METADATA HELPER
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True, kw_only=True)
class NDArrayMetadata:
    """Lightweight, serializable metadata describing an ndarray without holding the data.

    Fields:
        shape: Tuple of dimension sizes.
        dtype: NumPy dtype string, e.g., "float32", "float16".
        checksum: SHA-256 hash of the serialized tensor bytes.
    """
    shape: tuple[int, ...]
    dtype: str
    checksum: str

    def __post_init__(self) -> None:
        if not self.checksum or len(self.checksum) != 64:
            raise ValueError(
                f"checksum must be a 64-character SHA-256 hex string, got {self.checksum!r}"
            )
        if any(s <= 0 for s in self.shape):
            raise ValueError(f"All shape dimensions must be positive, got {self.shape}")

    @classmethod
    def from_array(cls, arr: np.ndarray, checksum: str) -> "NDArrayMetadata":
        """Construct NDArrayMetadata from an actual array and its pre-computed checksum."""
        return cls(shape=tuple(arr.shape), dtype=str(arr.dtype), checksum=checksum)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5: MAIN ARTIFACT SCHEMAS
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True, kw_only=True)
class RunConfig:
    """Top-level configuration for an experimental run.

    This is the root artifact that ties together all other artifacts in a single
    experimental run. It serves as the entry point for reproducibility audits.

    Fields:
        run_id: Unique identifier for this run (UUID4).
        schema_version: Semantic version of the schema this run conforms to.
        created_at: ISO 8601 timestamp of artifact creation.
        experiment_name: Human-readable experiment name following the naming convention
            <concept_family>_<task>_<model_family>_<model_size>, e.g.,
            "circle_recovery_weekdays_llama31_8b".
        phase: Experimental phase gate.
        model_config: Configuration of the model under investigation.
        benchmark_config: Configuration of the benchmark task.
        metric_config: Configuration for metric computation.
        intervention_config: Optional configuration for intervention experiments.
        seed: Random seed for reproducibility.
        code_commit_hash: Git SHA of the code repository at execution time.
        software_versions: Mapping of package names to installed versions.
        compute_environment: Description of the compute environment.
    """
    run_id: uuid.UUID
    schema_version: str
    created_at: str
    experiment_name: str
    phase: Phase
    model_config: ModelConfig
    benchmark_config: BenchmarkConfig
    metric_config: MetricConfig
    intervention_config: Optional[InterventionConfig]
    seed: int
    code_commit_hash: str
    software_versions: dict[str, str]
    compute_environment: ComputeEnvironment

    def __post_init__(self) -> None:
        # Validate schema version
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"schema_version mismatch: artifact has {self.schema_version}, "
                f"module expects {SCHEMA_VERSION}"
            )
        # Validate experiment name is non-empty
        if not self.experiment_name:
            raise ValueError("experiment_name must not be empty")
        # Validate code commit hash looks like a git SHA
        if not self.code_commit_hash or len(self.code_commit_hash) < 7:
            raise ValueError(
                f"code_commit_hash must be at least 7 characters, got {self.code_commit_hash!r}"
            )
        # Validate software versions is non-empty
        if not self.software_versions:
            raise ValueError("software_versions must not be empty")
        # Validate timestamp format roughly
        try:
            datetime.fromisoformat(self.created_at.replace("Z", "+00:00"))
        except ValueError:
            raise ValueError(f"created_at must be a valid ISO 8601 timestamp, got {self.created_at!r}")

    def artifact_checksum(self) -> str:
        """Compute a deterministic SHA-256 checksum of this artifact.

        Returns:
            Hex-encoded SHA-256 digest of the JSON-serialized artifact.
        """
        data = json.dumps(asdict(self), sort_keys=True, default=str, ensure_ascii=False)
        return hashlib.sha256(data.encode("utf-8")).hexdigest()


@dataclass(frozen=True, kw_only=True)
class FrameManifest:
    """Defines the observation frame — what layer, what projection, what state.

    The FrameManifest is the lens through which we observe the model. It specifies
    exactly which internal state is captured, from which layer, and how it is
    projected or transformed before analysis.

    Fields:
        frame_id: Unique identifier for this frame (UUID4).
        model_family: Model family name, e.g., "llama-3.1".
        checkpoint_hash: SHA-256 of the model weights file used.
        tokenizer_hash: SHA-256 of the tokenizer configuration file.
        layer_index: Layer index from which activations are captured (0-based).
        state_type: Type of internal state captured.
        projection: Optional projection or dimensionality reduction specification.
        token_position_policy: Which token positions to capture.
        normalization: Normalization applied to captured activations.
        tensor_dtype: Data type of the captured tensor, e.g., "float32", "bfloat16".
        capture_timestamp: ISO 8601 timestamp when the frame was defined.
    """
    frame_id: uuid.UUID
    model_family: str
    checkpoint_hash: str
    tokenizer_hash: str
    layer_index: int
    state_type: StateType
    projection: Optional[ProjectionSpec]
    token_position_policy: TokenPositionPolicy
    normalization: NormalizationType
    tensor_dtype: str
    capture_timestamp: str

    def __post_init__(self) -> None:
        # Validate checkpoint hash
        if not self.checkpoint_hash or len(self.checkpoint_hash) != 64:
            raise ValueError(
                f"checkpoint_hash must be a 64-character SHA-256 hex string, "
                f"got {self.checkpoint_hash!r}"
            )
        # Validate tokenizer hash
        if not self.tokenizer_hash or len(self.tokenizer_hash) != 64:
            raise ValueError(
                f"tokenizer_hash must be a 64-character SHA-256 hex string, "
                f"got {self.tokenizer_hash!r}"
            )
        # Validate layer index
        if self.layer_index < 0:
            raise ValueError(f"layer_index must be non-negative, got {self.layer_index}")
        # Validate tensor_dtype is non-empty
        if not self.tensor_dtype:
            raise ValueError("tensor_dtype must not be empty")
        # Validate timestamp
        try:
            datetime.fromisoformat(self.capture_timestamp.replace("Z", "+00:00"))
        except ValueError:
            raise ValueError(
                f"capture_timestamp must be a valid ISO 8601 timestamp, got {self.capture_timestamp!r}"
            )

    def artifact_checksum(self) -> str:
        """Compute a deterministic SHA-256 checksum of this artifact."""
        data = json.dumps(asdict(self), sort_keys=True, default=str, ensure_ascii=False)
        return hashlib.sha256(data.encode("utf-8")).hexdigest()


@dataclass(frozen=True, kw_only=True)
class DatasetManifest:
    """Defines the prompt dataset used for activation capture.

    The DatasetManifest describes the complete set of prompts used to elicit
    activations, including the concept family, ground truth type, and train/val/test
    splitting strategy.

    Fields:
        dataset_id: Unique identifier for this dataset (UUID4).
        schema_version: Schema version this manifest conforms to.
        concept_family: Concept family name, e.g., "weekdays", "months".
        ground_truth_type: How the ground-truth structure was determined.
        prompt_templates: List of prompt template strings with placeholders.
        prompt_set_hash: SHA-256 hash of the full prompt set (after template expansion).
        num_prompts: Total number of prompts after template expansion.
        num_concepts: Number of distinct concepts in the family.
        concepts: List of concept string names.
        train_split_ratio: Fraction of data for training (for cross-fitting).
        val_split_ratio: Fraction of data for validation.
        test_split_ratio: Fraction of data for testing.
        split_seeds: Mapping of split name to random seed used for that split.
    """
    dataset_id: uuid.UUID
    schema_version: str
    concept_family: str
    ground_truth_type: GroundTruthType
    prompt_templates: list[str]
    prompt_set_hash: str
    num_prompts: int
    num_concepts: int
    concepts: list[str]
    train_split_ratio: float
    val_split_ratio: float
    test_split_ratio: float
    split_seeds: dict[str, int]

    def __post_init__(self) -> None:
        # Validate schema version
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"schema_version mismatch: artifact has {self.schema_version}, "
                f"module expects {SCHEMA_VERSION}"
            )
        # Validate prompt set hash
        if not self.prompt_set_hash or len(self.prompt_set_hash) != 64:
            raise ValueError(
                f"prompt_set_hash must be a 64-character SHA-256 hex string, "
                f"got {self.prompt_set_hash!r}"
            )
        # Validate counts
        if self.num_prompts <= 0:
            raise ValueError(f"num_prompts must be positive, got {self.num_prompts}")
        if self.num_concepts <= 0:
            raise ValueError(f"num_concepts must be positive, got {self.num_concepts}")
        if len(self.concepts) != self.num_concepts:
            raise ValueError(
                f"len(concepts)={len(self.concepts)} does not match "
                f"num_concepts={self.num_concepts}"
            )
        # Validate split ratios sum to 1.0 (with small tolerance)
        total_ratio = self.train_split_ratio + self.val_split_ratio + self.test_split_ratio
        if not abs(total_ratio - 1.0) < 1e-6:
            raise ValueError(
                f"Split ratios must sum to 1.0, got {total_ratio} "
                f"(train={self.train_split_ratio}, val={self.val_split_ratio}, "
                f"test={self.test_split_ratio})"
            )
        for name, ratio in [
            ("train_split_ratio", self.train_split_ratio),
            ("val_split_ratio", self.val_split_ratio),
            ("test_split_ratio", self.test_split_ratio),
        ]:
            if not (0.0 <= ratio <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {ratio}")
        # Validate split seeds
        required_splits = {"train", "val", "test"}
        if not required_splits.issubset(self.split_seeds.keys()):
            raise ValueError(
                f"split_seeds must contain keys {required_splits}, got {set(self.split_seeds.keys())}"
            )

    def artifact_checksum(self) -> str:
        """Compute a deterministic SHA-256 checksum of this artifact."""
        data = json.dumps(asdict(self), sort_keys=True, default=str, ensure_ascii=False)
        return hashlib.sha256(data.encode("utf-8")).hexdigest()


@dataclass(frozen=True, kw_only=True)
class ActivationShard:
    """A batch of captured activations.

    An ActivationShard stores the actual activation tensor data (by reference to a
    file) along with metadata describing its shape, type, checksum, and provenance.

    Fields:
        shard_id: Unique identifier for this shard (UUID4).
        frame_id: Reference to the FrameManifest defining the observation frame.
        dataset_id: Reference to the DatasetManifest defining the prompt set.
        split: Which data split this shard belongs to.
        activations: Metadata for the activation tensor (shape, dtype, checksum).
        checksum: SHA-256 hash of the serialized tensor file contents.
        storage_path: Path to the serialized tensor file.
        compression: Compression algorithm used for the tensor file.
        num_samples: Number of prompt samples in this shard.
        capture_duration_ms: Wall-clock time (ms) to capture this shard.
    """
    shard_id: uuid.UUID
    frame_id: uuid.UUID
    dataset_id: uuid.UUID
    split: Split
    activations: NDArrayMetadata
    checksum: str
    storage_path: str
    compression: CompressionType
    num_samples: int
    capture_duration_ms: int

    def __post_init__(self) -> None:
        # Validate checksum
        if not self.checksum or len(self.checksum) != 64:
            raise ValueError(
                f"checksum must be a 64-character SHA-256 hex string, got {self.checksum!r}"
            )
        # Validate storage path
        if not self.storage_path:
            raise ValueError("storage_path must not be empty")
        # Validate num_samples
        if self.num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {self.num_samples}")
        if self.capture_duration_ms < 0:
            raise ValueError(
                f"capture_duration_ms must be non-negative, got {self.capture_duration_ms}"
            )

    def artifact_checksum(self) -> str:
        """Compute a deterministic SHA-256 checksum of this artifact."""
        data = json.dumps(asdict(self), sort_keys=True, default=str, ensure_ascii=False)
        return hashlib.sha256(data.encode("utf-8")).hexdigest()


@dataclass(frozen=True, kw_only=True)
class BehaviorDistribution:
    """Output probability distributions for behavior evaluation.

    Stores the model's output probability distributions for each prompt in a
    dataset, enabling quantitative comparison of behavioral changes under
    interventions.

    Fields:
        behavior_id: Unique identifier for this behavior artifact (UUID4).
        dataset_id: Reference to the DatasetManifest.
        frame_id: Reference to the FrameManifest.
        output_vocab: Ordered list of output tokens/vocabulary items.
        distributions: Metadata for the distributions tensor
            (shape: [num_prompts, vocab_size], dtype, checksum).
        distance_metric: Metric used to compare distributions.
        checksum: SHA-256 of the serialized distributions file.
        storage_path: Path to the serialized distributions file.
    """
    behavior_id: uuid.UUID
    dataset_id: uuid.UUID
    frame_id: uuid.UUID
    output_vocab: list[str]
    distributions: NDArrayMetadata
    distance_metric: DistanceMetric
    checksum: str
    storage_path: str

    def __post_init__(self) -> None:
        # Validate checksum
        if not self.checksum or len(self.checksum) != 64:
            raise ValueError(
                f"checksum must be a 64-character SHA-256 hex string, got {self.checksum!r}"
            )
        # Validate storage path
        if not self.storage_path:
            raise ValueError("storage_path must not be empty")
        # Validate output vocab is non-empty
        if not self.output_vocab:
            raise ValueError("output_vocab must not be empty")
        # Validate distributions shape is 2D
        if len(self.distributions.shape) != 2:
            raise ValueError(
                f"distributions must be 2D [num_prompts, vocab_size], "
                f"got shape {self.distributions.shape}"
            )
        # Validate consistency between shape and vocab
        if self.distributions.shape[1] != len(self.output_vocab):
            raise ValueError(
                f"distributions.shape[1]={self.distributions.shape[1]} must match "
                f"len(output_vocab)={len(self.output_vocab)}"
            )

    def artifact_checksum(self) -> str:
        """Compute a deterministic SHA-256 checksum of this artifact."""
        data = json.dumps(asdict(self), sort_keys=True, default=str, ensure_ascii=False)
        return hashlib.sha256(data.encode("utf-8")).hexdigest()


@dataclass(frozen=True, kw_only=True)
class ManifoldFit:
    """The fitted manifold for a concept family.

    Represents the result of fitting a geometric manifold to activation data for
    a specific concept family. Includes topology validation and quality metrics.

    Fields:
        fit_id: Unique identifier for this fit (UUID4).
        activation_shard_id: Reference to the ActivationShard used for fitting.
        manifold_type: Topological type of the fitted manifold.
        estimator: Name of the estimation algorithm, e.g., "periodic_cubic_spline".
        estimator_params: Algorithm-specific hyperparameters.
        intrinsic_dim: Estimated intrinsic dimensionality.
        topology_validation: Result of topology validation.
        fit_quality: Numerical quality metrics for the fit.
        fitted_on_split: Which data split was used for fitting.
    """
    fit_id: uuid.UUID
    activation_shard_id: uuid.UUID
    manifold_type: ManifoldType
    estimator: str
    estimator_params: dict[str, Any]
    intrinsic_dim: int
    topology_validation: TopologyValidationResult
    fit_quality: FitQualityMetrics
    fitted_on_split: Split

    def __post_init__(self) -> None:
        # Validate intrinsic_dim
        if self.intrinsic_dim < 0:
            raise ValueError(f"intrinsic_dim must be non-negative, got {self.intrinsic_dim}")
        # Validate estimator is non-empty
        if not self.estimator:
            raise ValueError("estimator must not be empty")
        # Validate fitted_on_split is TRAIN or VAL (fitting on TEST/HOLDOUT is forbidden)
        if self.fitted_on_split not in {Split.TRAIN, Split.VAL}:
            raise ValueError(
                f"fitted_on_split must be TRAIN or VAL, got {self.fitted_on_split}"
            )

    def artifact_checksum(self) -> str:
        """Compute a deterministic SHA-256 checksum of this artifact."""
        data = json.dumps(asdict(self), sort_keys=True, default=str, ensure_ascii=False)
        return hashlib.sha256(data.encode("utf-8")).hexdigest()


@dataclass(kw_only=True)
class MetricBundle:
    """Collection of observability metrics computed from a fitted manifold.

    The MetricBundle is the primary evidence artifact for manifold observability
    claims. It must be computed on a split disjoint from the one used for fitting
    (enforced by validate_cross_fitting).

    Fields:
        bundle_id: Unique identifier for this metric bundle (UUID4).
        computed_from: Mapping of artifact references that this bundle was computed from.
            Must contain keys: manifold_fit_id, behavior_id, frame_id.
        computed_on_split: Which data split the metrics were computed on.
            Must differ from the manifold fit split.
        metrics: Dictionary of named metric values. Standard keys include:
            - projection_shadow: float in [0, 1]
            - structural_observability: float in [0, 1]
            - topology_recoverability: float in [0, 1]
            - metric_recoverability: float in [0, 1]
            - control_identifiability: float in [0, 1]
            - lgd_mean: float (mean local geodesic distance)
            - lgd_std: float (std of local geodesic distances)
        bootstrap_params: Parameters used for bootstrap confidence interval estimation.
        confidence_intervals: Mapping of metric name to (lower, upper) confidence interval.
    """
    bundle_id: uuid.UUID
    computed_from: dict[str, uuid.UUID]
    computed_on_split: EvaluationSplit
    metrics: dict[str, float]
    bootstrap_params: BootstrapParams
    confidence_intervals: dict[str, tuple[float, float]]

    def __post_init__(self) -> None:
        # Validate computed_from has required keys
        required_keys = {"manifold_fit_id", "behavior_id", "frame_id"}
        if not required_keys.issubset(self.computed_from.keys()):
            raise ValueError(
                f"computed_from must contain keys {required_keys}, got {set(self.computed_from.keys())}"
            )
        # Validate all values are UUIDs
        for key, val in self.computed_from.items():
            if not isinstance(val, uuid.UUID):
                raise TypeError(f"computed_from[{key!r}] must be a UUID, got {type(val)}")
        # Validate standard metric ranges
        bounded_metrics = {
            "projection_shadow": (0.0, 1.0),
            "structural_observability": (0.0, 1.0),
            "topology_recoverability": (0.0, 1.0),
            "metric_recoverability": (0.0, 1.0),
            "control_identifiability": (0.0, 1.0),
        }
        for metric_name, (low, high) in bounded_metrics.items():
            if metric_name in self.metrics:
                value = self.metrics[metric_name]
                if not (low <= value <= high):
                    raise ValueError(
                        f"Metric {metric_name} must be in [{low}, {high}], got {value}"
                    )
        # Validate confidence_intervals
        for metric_name, (lower, upper) in self.confidence_intervals.items():
            if lower > upper:
                raise ValueError(
                    f"Confidence interval for {metric_name} has lower > upper: "
                    f"({lower}, {upper})"
                )

    def validate_cross_fitting(self, fitted_on_split: Split) -> None:
        """Validate that this MetricBundle was computed on a split disjoint from fitting.

        Cross-fitting is a core reproducibility requirement: metrics MUST be computed
        on a different split than the one used to fit the manifold. This prevents
        overfitting and circular reasoning.

        Args:
            fitted_on_split: The split that was used for manifold fitting.

        Raises:
            ValueError: If the splits are not disjoint (i.e., they are the same).
        """
        computed = self.computed_on_split.value
        fitted = fitted_on_split.value
        if computed == fitted:
            raise ValueError(
                f"Cross-fitting violation: MetricBundle computed on split {computed} "
                f"but manifold was fitted on split {fitted}. "
                f"Metrics MUST be computed on a disjoint split."
            )
        # Additional safety: computed_on_split must not be TRAIN
        if computed == Split.TRAIN.value:
            raise ValueError(
                f"MetricBundle cannot be computed on TRAIN split (got {computed}). "
                f"Use VAL, TEST, or HOLDOUT."
            )

    def artifact_checksum(self) -> str:
        """Compute a deterministic SHA-256 checksum of this artifact."""
        data = json.dumps(asdict(self), sort_keys=True, default=str, ensure_ascii=False)
        return hashlib.sha256(data.encode("utf-8")).hexdigest()


@dataclass(kw_only=True)
class InterventionTrace:
    """Record of an intervention experiment.

    An InterventionTrace documents the complete trajectory of a geometric
    intervention, including steering parameters, trajectory points, outcome
    metrics, and behavioral effects.

    Fields:
        trace_id: Unique identifier for this intervention trace (UUID4).
        frame_id: Reference to the FrameManifest defining the observation frame.
        intervention_type: Type of geometric intervention applied.
        designed_on_split: Which split the intervention was designed on.
        evaluated_on_split: Which split the intervention was evaluated on.
            Must differ from designed_on_split.
        steering_parameters: Dictionary of steering parameters including
            direction vector, strength, target layer, etc.
        trajectory_metadata: List of TrajectoryPoint records along the intervention path.
        ome: Observed Manifold Effect — the primary intervention effect size.
        utility_retention: Fraction of original model utility retained [0, 1].
        off_target_divergence: Measure of unintended behavioral divergence.
        entropy_profile: Per-step output entropy values.
        behavior_adherence: How well the intervention followed the intended behavior [0, 1].
    """
    trace_id: uuid.UUID
    frame_id: uuid.UUID
    intervention_type: InterventionType
    designed_on_split: Split
    evaluated_on_split: Split
    steering_parameters: dict[str, Any]
    trajectory_metadata: list[TrajectoryPoint]
    ome: float
    utility_retention: float
    off_target_divergence: float
    entropy_profile: list[float]
    behavior_adherence: float

    def __post_init__(self) -> None:
        # Validate utility_retention is in [0, 1]
        if not (0.0 <= self.utility_retention <= 1.0):
            raise ValueError(
                f"utility_retention must be in [0, 1], got {self.utility_retention}"
            )
        # Validate behavior_adherence is in [0, 1]
        if not (0.0 <= self.behavior_adherence <= 1.0):
            raise ValueError(
                f"behavior_adherence must be in [0, 1], got {self.behavior_adherence}"
            )
        # Validate entropy_profile is non-empty
        if not self.entropy_profile:
            raise ValueError("entropy_profile must not be empty")
        # Validate trajectory_metadata is non-empty
        if not self.trajectory_metadata:
            raise ValueError("trajectory_metadata must not be empty")
        # Validate trajectory step indices are sequential
        expected_indices = list(range(len(self.trajectory_metadata)))
        actual_indices = [tp.step_index for tp in self.trajectory_metadata]
        if actual_indices != expected_indices:
            raise ValueError(
                f"trajectory step indices must be sequential 0..N-1, "
                f"got {actual_indices}"
            )
        # Validate splits differ
        self._validate_splits()

    def _validate_splits(self) -> None:
        """Internal validation that designed and evaluated splits differ."""
        if self.designed_on_split == self.evaluated_on_split:
            raise ValueError(
                f"designed_on_split ({self.designed_on_split.value}) must differ from "
                f"evaluated_on_split ({self.evaluated_on_split.value})"
            )

    def validate_cross_fitting(self) -> None:
        """Explicitly validate the cross-fitting constraint.

        The intervention must be designed on one split and evaluated on a
        disjoint split. This method is idempotent — it performs the same
        checks as __post_init__ but can be called explicitly for audit.

        Raises:
            ValueError: If designed_on_split and evaluated_on_split are the same.
        """
        self._validate_splits()
        # Additional check: must not evaluate on TRAIN
        if self.evaluated_on_split == Split.TRAIN:
            raise ValueError(
                f"evaluated_on_split cannot be TRAIN. "
                f"Use VAL, TEST, or HOLDOUT for evaluation."
            )

    def artifact_checksum(self) -> str:
        """Compute a deterministic SHA-256 checksum of this artifact."""
        data = json.dumps(asdict(self), sort_keys=True, default=str, ensure_ascii=False)
        return hashlib.sha256(data.encode("utf-8")).hexdigest()


@dataclass(frozen=True, kw_only=True)
class StatTestReport:
    """Statistical hypothesis test result.

    Records the outcome of a single statistical test, including the test
    statistic, p-value, effect size, and confidence interval.

    Fields:
        report_id: Unique identifier for this test report (UUID4).
        hypothesis_id: Human-readable hypothesis identifier, e.g., "H1_shadow_coupling".
        test_type: Type of statistical test performed.
        primary_metric: Name of the primary metric being tested.
        test_statistic: Value of the test statistic.
        p_value: Uncorrected p-value.
        effect_size: Effect size estimate.
        effect_size_type: Type of effect size (e.g., "cohens_d", "pearson_r", "spearman_rho").
        confidence_interval: (lower, upper) confidence interval for the effect.
        correction_method: Multiple comparison correction method applied, if any.
        corrected_p_value: P-value after correction, if correction was applied.
        pre_registered: Whether this test was pre-registered before seeing the data.
        exploratory: Whether this is an exploratory (not confirmatory) analysis.
    """
    report_id: uuid.UUID
    hypothesis_id: str
    test_type: StatTestType
    primary_metric: str
    test_statistic: float
    p_value: float
    effect_size: float
    effect_size_type: str
    confidence_interval: tuple[float, float]
    correction_method: Optional[str] = None
    corrected_p_value: Optional[float] = None
    pre_registered: bool = False
    exploratory: bool = False

    def __post_init__(self) -> None:
        # Validate hypothesis_id
        if not self.hypothesis_id:
            raise ValueError("hypothesis_id must not be empty")
        # Validate p-value is in [0, 1]
        if not (0.0 <= self.p_value <= 1.0):
            raise ValueError(f"p_value must be in [0, 1], got {self.p_value}")
        # Validate corrected_p_value if present
        if self.corrected_p_value is not None and not (0.0 <= self.corrected_p_value <= 1.0):
            raise ValueError(
                f"corrected_p_value must be in [0, 1], got {self.corrected_p_value}"
            )
        # Validate confidence interval
        lower, upper = self.confidence_interval
        if lower > upper:
            raise ValueError(
                f"confidence_interval lower must be <= upper, got ({lower}, {upper})"
            )
        # Validate pre-registered and exploratory are not both True
        if self.pre_registered and self.exploratory:
            raise ValueError(
                "A test cannot be both pre_registered=True and exploratory=True"
            )
        # Validate effect_size_type
        valid_types = {"cohens_d", "pearson_r", "spearman_rho", "hedges_g", "r_squared"}
        if self.effect_size_type not in valid_types:
            raise ValueError(
                f"effect_size_type must be one of {valid_types}, got {self.effect_size_type!r}"
            )

    def artifact_checksum(self) -> str:
        """Compute a deterministic SHA-256 checksum of this artifact."""
        data = json.dumps(asdict(self), sort_keys=True, default=str, ensure_ascii=False)
        return hashlib.sha256(data.encode("utf-8")).hexdigest()


@dataclass(kw_only=True)
class ValidationReport:
    """Overall validation of a claim or hypothesis.

    A ValidationReport synthesizes multiple statistical tests, robustness checks,
    and replication results to produce an overall assessment of a claim's
    evidentiary status.

    Fields:
        report_id: Unique identifier for this validation report (UUID4).
        claim_id: Human-readable claim identifier, e.g., "C1_manifold_observability".
        evidence_class: Class of evidence supporting this claim.
        supporting_tests: List of StatTestReport artifacts that support this claim.
        replication_status: Current replication status of this claim.
        robustness_checks: List of RobustnessCheck results.
            Each check includes seed_sensitivity, model_family_transfer, and
            hyperparameter_sensitivity sub-entries.
        limitations: List of known limitations or caveats for this claim.
        recommended_language: Recommended citation language for this result,
            e.g., "We find evidence consistent with..." or "Our results strongly
            support the hypothesis that...".
    """
    report_id: uuid.UUID
    claim_id: str
    evidence_class: EvidenceClass
    supporting_tests: list[StatTestReport]
    replication_status: ReplicationStatus
    robustness_checks: list[RobustnessCheck]
    limitations: list[str]
    recommended_language: str

    def __post_init__(self) -> None:
        # Validate claim_id
        if not self.claim_id:
            raise ValueError("claim_id must not be empty")
        # Validate supporting_tests is non-empty unless evidence is speculative/planned
        if (
            not self.supporting_tests
            and self.evidence_class not in {EvidenceClass.SPECULATIVE, EvidenceClass.PLANNED}
        ):
            raise ValueError(
                f"supporting_tests must not be empty for evidence_class={self.evidence_class.value}"
            )
        # Validate recommended_language
        if not self.recommended_language:
            raise ValueError("recommended_language must not be empty")
        # Validate limitations
        if not self.limitations:
            raise ValueError(
                "limitations must not be empty — every claim has limitations"
            )

    def artifact_checksum(self) -> str:
        """Compute a deterministic SHA-256 checksum of this artifact."""
        data = json.dumps(asdict(self), sort_keys=True, default=str, ensure_ascii=False)
        return hashlib.sha256(data.encode("utf-8")).hexdigest()


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6: MODULE-LEVEL VALIDATION HELPERS
# ═══════════════════════════════════════════════════════════════════════════════


def validate_full_experiment_run(
    run_config: RunConfig,
    frame_manifest: FrameManifest,
    dataset_manifest: DatasetManifest,
    activation_shard: ActivationShard,
    behavior_distribution: BehaviorDistribution,
    manifold_fit: ManifoldFit,
    metric_bundle: MetricBundle,
    intervention_trace: Optional[InterventionTrace],
    stat_test_reports: list[StatTestReport],
    validation_report: ValidationReport,
) -> dict[str, Any]:
    """Validate a complete experimental run across all artifacts.

    This is the top-level validation function that checks cross-artifact consistency:
    - UUID references point to the correct artifacts
    - Schema versions match
    - Splits are used consistently
    - Manifold fit and metric bundle respect cross-fitting constraints

    Args:
        run_config: The top-level run configuration.
        frame_manifest: The observation frame manifest.
        dataset_manifest: The dataset manifest.
        activation_shard: The activation shard (must match frame and dataset).
        behavior_distribution: The behavior distribution (must match frame and dataset).
        manifold_fit: The manifold fit result.
        metric_bundle: The metric bundle (must pass cross-fitting validation).
        intervention_trace: Optional intervention trace.
        stat_test_reports: List of statistical test reports.
        validation_report: The final validation report.

    Returns:
        Dictionary with validation results including:
            - valid: bool
            - errors: list of error messages
            - warnings: list of warning messages
    """
    errors: list[str] = []
    warnings: list[str] = []

    # 1. Schema version consistency
    for artifact_name, artifact in [
        ("run_config", run_config),
        ("dataset_manifest", dataset_manifest),
    ]:
        sv = getattr(artifact, "schema_version", None)
        if sv and sv != SCHEMA_VERSION:
            errors.append(
                f"{artifact_name}.schema_version={sv} does not match module SCHEMA_VERSION={SCHEMA_VERSION}"
            )

    # 2. UUID reference consistency: ActivationShard
    if activation_shard.frame_id != frame_manifest.frame_id:
        errors.append(
            f"ActivationShard.frame_id={activation_shard.frame_id} does not match "
            f"FrameManifest.frame_id={frame_manifest.frame_id}"
        )
    if activation_shard.dataset_id != dataset_manifest.dataset_id:
        errors.append(
            f"ActivationShard.dataset_id={activation_shard.dataset_id} does not match "
            f"DatasetManifest.dataset_id={dataset_manifest.dataset_id}"
        )

    # 3. UUID reference consistency: BehaviorDistribution
    if behavior_distribution.frame_id != frame_manifest.frame_id:
        errors.append(
            f"BehaviorDistribution.frame_id={behavior_distribution.frame_id} does not match "
            f"FrameManifest.frame_id={frame_manifest.frame_id}"
        )
    if behavior_distribution.dataset_id != dataset_manifest.dataset_id:
        errors.append(
            f"BehaviorDistribution.dataset_id={behavior_distribution.dataset_id} does not match "
            f"DatasetManifest.dataset_id={dataset_manifest.dataset_id}"
        )

    # 4. UUID reference consistency: ManifoldFit
    if manifold_fit.activation_shard_id != activation_shard.shard_id:
        errors.append(
            f"ManifoldFit.activation_shard_id={manifold_fit.activation_shard_id} does not match "
            f"ActivationShard.shard_id={activation_shard.shard_id}"
        )

    # 5. UUID reference consistency: MetricBundle
    mf_id = metric_bundle.computed_from.get("manifold_fit_id")
    if mf_id and mf_id != manifold_fit.fit_id:
        errors.append(
            f"MetricBundle.computed_from[manifold_fit_id]={mf_id} does not match "
            f"ManifoldFit.fit_id={manifold_fit.fit_id}"
        )

    # 6. Cross-fitting validation: MetricBundle
    try:
        metric_bundle.validate_cross_fitting(manifold_fit.fitted_on_split)
    except ValueError as e:
        errors.append(f"MetricBundle cross-fitting validation failed: {e}")

    # 7. Cross-fitting validation: InterventionTrace
    if intervention_trace is not None:
        if intervention_trace.frame_id != frame_manifest.frame_id:
            errors.append(
                f"InterventionTrace.frame_id={intervention_trace.frame_id} does not match "
                f"FrameManifest.frame_id={frame_manifest.frame_id}"
            )
        try:
            intervention_trace.validate_cross_fitting()
        except ValueError as e:
            errors.append(f"InterventionTrace cross-fitting validation failed: {e}")

    # 8. Check replication status vs. evidence class consistency
    if (
        validation_report.evidence_class == EvidenceClass.IMPLEMENTED
        and validation_report.replication_status == ReplicationStatus.NOT_ATTEMPTED
    ):
        warnings.append(
            "ValidationReport has evidence_class=IMPLEMENTED but replication_status=NOT_ATTEMPTED"
        )

    # 9. Check that claim_id in validation report references hypothesis_ids in tests
    test_hypothesis_ids = {r.hypothesis_id for r in stat_test_reports}
    if validation_report.supporting_tests:
        report_ids = {r.hypothesis_id for r in validation_report.supporting_tests}
        unmatched = report_ids - test_hypothesis_ids
        if unmatched:
            warnings.append(
                f"ValidationReport references hypothesis_ids not in stat_test_reports: {unmatched}"
            )

    valid = len(errors) == 0
    return {
        "valid": valid,
        "errors": errors,
        "warnings": warnings,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7: EXAMPLE INSTANTIATION
# ═══════════════════════════════════════════════════════════════════════════════


def create_example_experimental_run() -> dict[str, Any]:
    """Create a complete example experimental run demonstrating all 10 schemas.

    This function constructs a full, consistent set of artifacts that pass all
    cross-validations. It serves as both documentation and a test fixture.

    Returns:
        Dictionary mapping artifact names to instantiated artifact objects.
    """

    # Shared identifiers
    run_id = uuid.UUID("a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11")
    frame_id = uuid.UUID("b1eebc99-9c0b-4ef8-bb6d-6bb9bd380a12")
    dataset_id = uuid.UUID("c2eebc99-9c0b-4ef8-bb6d-6bb9bd380a13")
    shard_id = uuid.UUID("d3eebc99-9c0b-4ef8-bb6d-6bb9bd380a14")
    behavior_id = uuid.UUID("e4eebc99-9c0b-4ef8-bb6d-6bb9bd380a15")
    fit_id = uuid.UUID("f5eebc99-9c0b-4ef8-bb6d-6bb9bd380a16")
    bundle_id = uuid.UUID("a6eebc99-9c0b-4ef8-bb6d-6bb9bd380a17")
    trace_id = uuid.UUID("b7eebc99-9c0b-4ef8-bb6d-6bb9bd380a18")
    report_id_1 = uuid.UUID("c8eebc99-9c0b-4ef8-bb6d-6bb9bd380a19")
    validation_id = uuid.UUID("d9eebc99-9c0b-4ef8-bb6d-6bb9bd380a1a")

    # Example checksums (64-char hex)
    ckpt_hash = "a" * 64
    tok_hash = "b" * 64
    prompt_hash = "c" * 64
    tensor_hash_1 = "d" * 64
    tensor_hash_2 = "e" * 64
    tensor_hash_3 = "f" * 64
    behavior_hash = "0" * 64

    # 1. RunConfig
    run_config = RunConfig(
        run_id=run_id,
        schema_version=SCHEMA_VERSION,
        created_at="2025-06-01T12:00:00Z",
        experiment_name="circle_recovery_weekdays_llama31_8b",
        phase=Phase.P1_FOUNDATION,
        model_config=ModelConfig(
            family="llama-3.1",
            size="8b",
            checkpoint_path="/models/llama-3.1-8b/consolidated.safetensors",
            checkpoint_hash=ckpt_hash,
            architecture_version="transformer_v4.2",
            context_length=8192,
        ),
        benchmark_config=BenchmarkConfig(
            task_name="circle_recovery_weekdays",
            concept_family="weekdays",
            ground_truth_type=GroundTruthType.EXACT,
            expected_topology="S1",
            expected_intrinsic_dim=1,
        ),
        metric_config=MetricConfig(
            ps_components=["arc_length", "angular_consistency", "radial_variance"],
            bootstrap_replicates=10000,
            confidence_level=0.95,
            correction_method="benjamini_hochberg",
        ),
        intervention_config=InterventionConfig(
            types=[InterventionType.GEODESIC, InterventionType.LINEAR_CHORD],
            matched_budget_method="l2_norm_matched",
            evaluation_metrics=["ome", "utility_retention", "off_target_divergence"],
        ),
        seed=42,
        code_commit_hash="abc1234def5678",
        software_versions={
            "torch": "2.3.0",
            "transformers": "4.41.0",
            "numpy": "1.26.4",
            "scipy": "1.13.0",
            "neural_geometry": "0.5.0",
        },
        compute_environment=ComputeEnvironment(
            gpu_type="H100",
            gpu_count=1,
            cuda_version="12.4",
            driver_version="550.54.15",
            cpu_count=32,
            ram_gb=256,
            provider="lambda",
        ),
    )

    # 2. FrameManifest
    frame_manifest = FrameManifest(
        frame_id=frame_id,
        model_family="llama-3.1",
        checkpoint_hash=ckpt_hash,
        tokenizer_hash=tok_hash,
        layer_index=16,
        state_type=StateType.RESIDUAL_STREAM,
        projection=ProjectionSpec(
            method="PCA",
            params={"n_components": 3, "whiten": False},
        ),
        token_position_policy=TokenPositionPolicy.LAST_TOKEN,
        normalization=NormalizationType.L2,
        tensor_dtype="float32",
        capture_timestamp="2025-06-01T12:05:00Z",
    )

    # 3. DatasetManifest
    concepts = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dataset_manifest = DatasetManifest(
        dataset_id=dataset_id,
        schema_version=SCHEMA_VERSION,
        concept_family="weekdays",
        ground_truth_type=GroundTruthType.EXACT,
        prompt_templates=[
            "The day after %s is",
            "Before %s comes",
            "Two days after %s is",
        ],
        prompt_set_hash=prompt_hash,
        num_prompts=2100,
        num_concepts=len(concepts),
        concepts=concepts,
        train_split_ratio=0.6,
        val_split_ratio=0.2,
        test_split_ratio=0.2,
        split_seeds={"train": 42, "val": 43, "test": 44},
    )

    # 4. ActivationShard
    activation_shard = ActivationShard(
        shard_id=shard_id,
        frame_id=frame_id,
        dataset_id=dataset_id,
        split=Split.TRAIN,
        activations=NDArrayMetadata(
            shape=(1260, 4096),
            dtype="float32",
            checksum=tensor_hash_1,
        ),
        checksum=tensor_hash_1,
        storage_path="/data/activations/weekdays_train_layer16.zstd",
        compression=CompressionType.ZSTD,
        num_samples=1260,
        capture_duration_ms=15420,
    )

    # 5. BehaviorDistribution
    output_vocab = concepts + ["Yesterday", "Tomorrow", "Today"]
    behavior_distribution = BehaviorDistribution(
        behavior_id=behavior_id,
        dataset_id=dataset_id,
        frame_id=frame_id,
        output_vocab=output_vocab,
        distributions=NDArrayMetadata(
            shape=(2100, len(output_vocab)),
            dtype="float32",
            checksum=behavior_hash,
        ),
        distance_metric=DistanceMetric.HELLINGER,
        checksum=behavior_hash,
        storage_path="/data/behavior/weekdays_distributions.npy",
    )

    # 6. ManifoldFit
    manifold_fit = ManifoldFit(
        fit_id=fit_id,
        activation_shard_id=shard_id,
        manifold_type=ManifoldType.CIRCLE,
        estimator="periodic_cubic_spline",
        estimator_params={
            "knots": 12,
            "period": 2.0,
            "smoothness_penalty": 0.1,
        },
        intrinsic_dim=1,
        topology_validation=TopologyValidationResult(
            method=TopologyMethod.PERSISTENT_HOMOLOGY,
            estimated_betti=[1, 1],
            barcode_file="/results/barcodes/weekdays_train_h1.svg",
            persistence_diagram_file="/results/pd/weekdays_train.pdf",
            agreement_with_ground_truth=0.94,
        ),
        fit_quality=FitQualityMetrics(
            reconstruction_error=0.032,
            explained_variance=0.987,
            geodesic_distance_correlation=0.991,
            neighborhood_preservation=0.956,
        ),
        fitted_on_split=Split.TRAIN,
    )

    # 7. MetricBundle (computed on VAL, fit was on TRAIN -> valid cross-fitting)
    metric_bundle = MetricBundle(
        bundle_id=bundle_id,
        computed_from={
            "manifold_fit_id": fit_id,
            "behavior_id": behavior_id,
            "frame_id": frame_id,
        },
        computed_on_split=EvaluationSplit.VAL,
        metrics={
            "projection_shadow": 0.87,
            "structural_observability": 0.92,
            "topology_recoverability": 0.94,
            "metric_recoverability": 0.89,
            "control_identifiability": 0.78,
            "lgd_mean": 0.45,
            "lgd_std": 0.12,
        },
        bootstrap_params=BootstrapParams(
            method=BootstrapMethod.BCA,
            replicates=10000,
            confidence_level=0.95,
            random_seed=123,
        ),
        confidence_intervals={
            "projection_shadow": (0.82, 0.91),
            "structural_observability": (0.88, 0.95),
            "topology_recoverability": (0.90, 0.97),
            "metric_recoverability": (0.84, 0.93),
            "control_identifiability": (0.71, 0.84),
        },
    )

    # 8. InterventionTrace (designed on TRAIN, evaluated on TEST)
    intervention_trace = InterventionTrace(
        trace_id=trace_id,
        frame_id=frame_id,
        intervention_type=InterventionType.GEODESIC,
        designed_on_split=Split.TRAIN,
        evaluated_on_split=Split.TEST,
        steering_parameters={
            "direction": [0.382, 0.923, -0.015],
            "strength": 2.5,
            "layer": 16,
            "token_positions": [-1],
        },
        trajectory_metadata=[
            TrajectoryPoint(
                step_index=0,
                activation_checkpoint={
                    "shape": (1, 4096),
                    "dtype": "float32",
                    "checksum": tensor_hash_2,
                },
                output_distribution={
                    "shape": (1, 10),
                    "dtype": "float32",
                    "checksum": tensor_hash_3,
                },
                ome_cumulative=0.0,
                entropy=2.34,
            ),
            TrajectoryPoint(
                step_index=1,
                activation_checkpoint={
                    "shape": (1, 4096),
                    "dtype": "float32",
                    "checksum": tensor_hash_3,
                },
                output_distribution={
                    "shape": (1, 10),
                    "dtype": "float32",
                    "checksum": tensor_hash_2,
                },
                ome_cumulative=0.45,
                entropy=1.87,
            ),
        ],
        ome=0.45,
        utility_retention=0.94,
        off_target_divergence=0.08,
        entropy_profile=[2.34, 1.87],
        behavior_adherence=0.91,
    )

    # 9. StatTestReport
    stat_test_report = StatTestReport(
        report_id=report_id_1,
        hypothesis_id="H1_shadow_coupling",
        test_type=StatTestType.PERMUTATION,
        primary_metric="projection_shadow",
        test_statistic=3.42,
        p_value=0.0012,
        effect_size=0.68,
        effect_size_type="cohens_d",
        confidence_interval=(0.45, 0.91),
        correction_method="BH",
        corrected_p_value=0.0024,
        pre_registered=True,
        exploratory=False,
    )

    # 10. ValidationReport
    validation_report = ValidationReport(
        report_id=validation_id,
        claim_id="C1_manifold_observability_weekdays",
        evidence_class=EvidenceClass.IMPLEMENTED,
        supporting_tests=[stat_test_report],
        replication_status=ReplicationStatus.FULL,
        robustness_checks=[
            RobustnessCheck(
                perturbation_type="seed_sensitivity",
                perturbation_params={"seed_range": [40, 45]},
                metric_change=0.03,
                status=RobustnessStatus.PASS,
            ),
            RobustnessCheck(
                perturbation_type="model_family_transfer",
                perturbation_params={
                    "source_model": "llama-3.1-8b",
                    "target_model": "mistral-7b",
                },
                metric_change=0.08,
                status=RobustnessStatus.PASS,
            ),
            RobustnessCheck(
                perturbation_type="hyperparameter_sensitivity",
                perturbation_params={"layer_index_range": [14, 18]},
                metric_change=0.05,
                status=RobustnessStatus.WARNING,
            ),
        ],
        limitations=[
            "Results limited to Llama-3.1-8B at layer 16; other layers may differ.",
            "Weekday concept family may not generalize to all cyclic temporal concepts.",
            "PCA projection to 3D may lose fine-grained subspace structure.",
        ],
        recommended_language=(
            "Our results provide strong evidence that the weekday concept "
            "is represented as a near-circular manifold in the residual stream "
            "of Llama-3.1-8B at layer 16, with high projection shadow "
            "(0.87, 95%% CI [0.82, 0.91]) and topology recoverability "
            "(0.94, 95%% CI [0.90, 0.97])."
        ),
    )

    return {
        "run_config": run_config,
        "frame_manifest": frame_manifest,
        "dataset_manifest": dataset_manifest,
        "activation_shard": activation_shard,
        "behavior_distribution": behavior_distribution,
        "manifold_fit": manifold_fit,
        "metric_bundle": metric_bundle,
        "intervention_trace": intervention_trace,
        "stat_test_report": stat_test_report,
        "validation_report": validation_report,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 8: __main__ — DEMONSTRATION AND SELF-TEST
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 72)
    print("Neural Geometry Research Program — Artifact Contracts v" + SCHEMA_VERSION)
    print("=" * 72)

    # Create example run
    artifacts = create_example_experimental_run()

    # Print artifact summaries
    for name, artifact in artifacts.items():
        checksum = artifact.artifact_checksum()
        print(f"\n--- {name} ---")
        print(f"  Type: {type(artifact).__name__}")
        print(f"  Checksum: {checksum[:16]}...{checksum[-16:]}")
        if hasattr(artifact, "run_id"):
            print(f"  run_id: {artifact.run_id}")
        if hasattr(artifact, "frame_id"):
            print(f"  frame_id: {artifact.frame_id}")
        if hasattr(artifact, "dataset_id"):
            print(f"  dataset_id: {artifact.dataset_id}")
        if hasattr(artifact, "shard_id"):
            print(f"  shard_id: {artifact.shard_id}")
        if hasattr(artifact, "fit_id"):
            print(f"  fit_id: {artifact.fit_id}")
        if hasattr(artifact, "bundle_id"):
            print(f"  bundle_id: {artifact.bundle_id}")
        if hasattr(artifact, "trace_id"):
            print(f"  trace_id: {artifact.trace_id}")
        if hasattr(artifact, "report_id"):
            print(f"  report_id: {artifact.report_id}")

    # Run full cross-artifact validation
    print("\n" + "=" * 72)
    print("Cross-Artifact Validation")
    print("=" * 72)
    result = validate_full_experiment_run(
        run_config=artifacts["run_config"],
        frame_manifest=artifacts["frame_manifest"],
        dataset_manifest=artifacts["dataset_manifest"],
        activation_shard=artifacts["activation_shard"],
        behavior_distribution=artifacts["behavior_distribution"],
        manifold_fit=artifacts["manifold_fit"],
        metric_bundle=artifacts["metric_bundle"],
        intervention_trace=artifacts["intervention_trace"],
        stat_test_reports=[artifacts["stat_test_report"]],
        validation_report=artifacts["validation_report"],
    )

    print(f"\nValid: {result['valid']}")
    if result["errors"]:
        print(f"Errors ({len(result['errors'])}):")
        for err in result["errors"]:
            print(f"  [ERROR] {err}")
    if result["warnings"]:
        print(f"Warnings ({len(result['warnings'])}):")
        for warn in result["warnings"]:
            print(f"  [WARN] {warn}")
    if not result["errors"] and not result["warnings"]:
        print("No errors or warnings — all artifacts are consistent.")

    # Demonstrate cross-fitting validation
    print("\n" + "=" * 72)
    print("Cross-Fitting Demonstration")
    print("=" * 72)
    mb: MetricBundle = artifacts["metric_bundle"]
    mf: ManifoldFit = artifacts["manifold_fit"]
    print(f"ManifoldFit.fitted_on_split = {mf.fitted_on_split.value}")
    print(f"MetricBundle.computed_on_split = {mb.computed_on_split.value}")
    try:
        mb.validate_cross_fitting(mf.fitted_on_split)
        print("Cross-fitting validation: PASSED")
    except ValueError as e:
        print(f"Cross-fitting validation: FAILED — {e}")

    it: InterventionTrace = artifacts["intervention_trace"]
    print(f"\nInterventionTrace.designed_on_split = {it.designed_on_split.value}")
    print(f"InterventionTrace.evaluated_on_split = {it.evaluated_on_split.value}")
    try:
        it.validate_cross_fitting()
        print("Cross-fitting validation: PASSED")
    except ValueError as e:
        print(f"Cross-fitting validation: FAILED — {e}")

    print("\n" + "=" * 72)
    print("All artifact schemas loaded successfully.")
    print("=" * 72)
