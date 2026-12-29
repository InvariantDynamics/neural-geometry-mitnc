"""Deterministic real-model geometry diagnostics (metadata-only, outside Git).

Runs on already-cached offline Hugging Face snapshots (HF_HUB_OFFLINE=1) for
the pinned Pythia models, extracts final-layer hidden-state representations for
deterministic cyclic/relational prompt sets, computes:

1. Vietoris-Rips persistent homology (``max_dim=1``, GF(2)) via
   ``neural_geometry.persistent_homology`` with an explicit filtration rule:
   ``max_edge_length = median pairwise Euclidean distance`` of the final-layer
   representation point cloud (so every clique whose filtration is at or below
   the median pairwise distance is built; the essential classes at that
   threshold are reported as ``beta_0`` and ``beta_1``).
2. Behavior-manifold alignment ``rho_geo`` via
   ``neural_geometry.behavior_manifold.rho_geo`` using the Hellinger metric
   between the model's next-label distributions, plus a deterministic shuffled
   control (seed 73021).

Outputs are metadata-only summaries with SHA-256 bindings. No prompt text,
activations, hidden states, logits, weights, or raw payloads are written. All
outputs must stay outside the repository (``assert_path_outside_repo``). This is
an exploratory diagnostic and does not establish falsification, mechanism, or
any product/scientific claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from neural_geometry.behavior_manifold import rho_geo
from neural_geometry.persistent_homology import (
    pairwise_euclidean_distances,
    vietoris_rips_persistence,
)
from neural_geometry.prompt_sets import load_prompt_set
from neural_geometry.smoke_gpt2 import (
    assert_path_outside_repo,
    model_cache_snapshot_path,
)


SCHEMA_VERSION = "sno.real_model_geometry_diagnostics.v0"
SUMMARY_SCHEMA_VERSION = "sno.real_model_geometry_diagnostics_summary.v0"
EVIDENCE_CLASS = "REAL_MODEL_METADATA_ONLY_DIAGNOSTIC"
CLAIM_CLASSIFICATION = (
    "exploratory_geometry_diagnostics_not_falsification_or_mechanism_evidence"
)
DEFAULT_HF_HUB_CACHE = Path(
    "$NG_LAB_ROOT/cache/huggingface/hub"
)
DEFAULT_MODELS = (
    "EleutherAI/pythia-70m-deduped",
    "EleutherAI/pythia-160m-deduped",
    "EleutherAI/pythia-410m-deduped",
)
PROMPT_SET_IDS = ("weekdays_v0", "months_v0")
MODEL_REVISIONS = {
    "EleutherAI/pythia-70m-deduped": "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c",
    "EleutherAI/pythia-160m-deduped": "582159a2dfe3e712a8d47ae83dec95ae3bde8e7e",
    "EleutherAI/pythia-410m-deduped": "c4fc8d586d62df497f1f9b69d66d3ca419992d3e",
}
SHUFFLE_SEED = 73021
MAX_DIM = 1
FILTRATION_RULE = (
    "max_edge_length = median pairwise Euclidean distance of the final-layer "
    "representation point cloud; every simplex with filtration <= max_edge_length "
    "(inclusive, 1e-15 tolerance) is built and essential classes at that threshold "
    "are reported as beta_0 and beta_1"
)
FORBIDDEN_PAYLOAD_MARKERS = (
    "prompt_text",
    "prompt_texts",
    "raw_activations",
    "raw_hidden_states",
    "raw_logits",
    "model_weights",
    ".safetensors",
)
FORBIDDEN_PAYLOAD_KEYS = frozenset(
    {
        "activation",
        "activations",
        "hidden_state",
        "hidden_states",
        "logit",
        "logits",
        "prompt",
        "prompt_text",
        "prompt_texts",
        "tensor",
        "tensors",
        "weights",
    }
)


def canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(np.asarray(array, dtype=np.float64))
    digest = hashlib.sha256()
    digest.update(json.dumps(list(contiguous.shape)).encode("utf-8"))
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def deterministic_shuffle_permutation(
    count: int, *, seed: int = SHUFFLE_SEED
) -> list[int]:
    if count < 3:
        raise ValueError("shuffle permutation requires at least three items")
    return [int(index) for index in np.random.default_rng(seed).permutation(count)]


def _walk_keys(value: Any) -> list[str]:
    keys: list[str] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            keys.append(str(key).lower())
            keys.extend(_walk_keys(child))
    elif isinstance(value, list):
        for child in value:
            keys.extend(_walk_keys(child))
    return keys


def assert_no_forbidden_payload(payload: Any) -> None:
    for key in _walk_keys(payload):
        if key in FORBIDDEN_PAYLOAD_KEYS:
            raise ValueError(f"diagnostics summary contains forbidden raw payload key: {key}")
        if any(marker in key for marker in FORBIDDEN_PAYLOAD_MARKERS):
            raise ValueError(f"diagnostics summary contains forbidden raw payload marker: {key}")
    serialized = json.dumps(payload, sort_keys=True).lower()
    for marker in FORBIDDEN_PAYLOAD_MARKERS:
        if marker in serialized:
            raise ValueError(
                f"diagnostics summary contains forbidden raw payload marker: {marker}"
            )


def build_prompt_set_report(
    *,
    prompt_set_id: str,
    prompt_set_file_sha256: str,
    representation: np.ndarray,
    behavior_distributions: Sequence[Sequence[float]],
    layer_index: int,
    layer_count: int,
    shuffle_seed: int = SHUFFLE_SEED,
) -> dict[str, Any]:
    """Pure metadata-only summary for one prompt set's representation geometry."""
    points = np.asarray(representation, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] < 1:
        raise ValueError("representation must be an n-by-d array with n >= 3")
    if not np.isfinite(points).all():
        raise ValueError("representation must be finite")
    count = int(points.shape[0])
    if len(behavior_distributions) != count:
        raise ValueError("behavior distributions must align with representation rows")
    normalized_distributions: list[list[float]] = []
    for distribution in behavior_distributions:
        values = np.asarray(distribution, dtype=np.float64).reshape(-1)
        if values.size == 0 or not np.isfinite(values).all() or np.any(values < 0.0):
            raise ValueError("behavior distributions must be finite nonnegative vectors")
        total = float(values.sum())
        if total <= 0.0:
            raise ValueError("behavior distributions must have positive mass")
        normalized_distributions.append([float(value) for value in values / total])

    distance_matrix = pairwise_euclidean_distances(points)
    upper = distance_matrix[np.triu_indices(count, k=1)]
    max_edge_length = float(np.median(upper))
    persistence = vietoris_rips_persistence(
        points, max_dim=MAX_DIM, max_edge_length=max_edge_length
    )
    matched = rho_geo(
        points, normalized_distributions, behavior_metric="hellinger"
    )
    permutation = deterministic_shuffle_permutation(count, seed=shuffle_seed)
    shuffled_distributions = [
        normalized_distributions[index] for index in permutation
    ]
    shuffled = rho_geo(
        points, shuffled_distributions, behavior_metric="hellinger"
    )

    h1_lifetimes = [
        float(pair["lifetime"])
        for pair in persistence["pairs"]
        if pair["dimension"] == 1
    ]
    finite_pair_counts = {
        "0": sum(1 for pair in persistence["pairs"] if pair["dimension"] == 0),
        "1": sum(1 for pair in persistence["pairs"] if pair["dimension"] == 1),
    }
    matched_rho = float(matched["rho_geo"])
    shuffled_rho = float(shuffled["rho_geo"])
    report: dict[str, Any] = {
        "prompt_set_id": prompt_set_id,
        "prompt_set_file_sha256": prompt_set_file_sha256,
        "prompt_count": count,
        "layer_index": int(layer_index),
        "layer_count": int(layer_count),
        "layer_role": "final_hidden_state_after_final_layer_norm",
        "representation_shape": [int(points.shape[0]), int(points.shape[1])],
        "representation_sha256": array_sha256(points),
        "behavior_distribution_sha256": canonical_json_sha256(
            normalized_distributions
        ),
        "behavior_support": "cyclic_label_leading_token_softmax",
        "pairwise_euclidean_distance": {
            "min": float(np.min(upper)),
            "median": max_edge_length,
            "max": float(np.max(upper)),
            "pair_count": int(upper.size),
        },
        "persistent_homology": {
            "method": persistence["method"],
            "max_dim": MAX_DIM,
            "max_edge_length": max_edge_length,
            "filtration_rule": FILTRATION_RULE,
            "beta_0": int(persistence["betti_numbers"]["0"]),
            "beta_1": int(persistence["betti_numbers"]["1"]),
            "simplex_counts": persistence["simplex_counts"],
            "finite_pair_count": finite_pair_counts,
            "max_finite_h1_lifetime": max(h1_lifetimes) if h1_lifetimes else None,
            "persistence_report_sha256": canonical_json_sha256(persistence),
        },
        "behavior_alignment": {
            "method": "neural_geometry.behavior_manifold.rho_geo",
            "behavior_metric": "hellinger",
            "matched": {
                "rho_geo": matched_rho,
                "pearson": float(matched["pearson"]),
                "pair_count": int(matched["pair_count"]),
                "activation_distance_method": matched["activation_distance_method"],
                "neighbors": matched["neighbors"],
                "behavior_distance_min": float(matched["behavior_distance_min"]),
                "behavior_distance_max": float(matched["behavior_distance_max"]),
            },
            "shuffled_control": {
                "rho_geo": shuffled_rho,
                "pearson": float(shuffled["pearson"]),
                "pair_count": int(shuffled["pair_count"]),
                "activation_distance_method": shuffled["activation_distance_method"],
                "neighbors": shuffled["neighbors"],
                "behavior_distance_min": float(shuffled["behavior_distance_min"]),
                "behavior_distance_max": float(shuffled["behavior_distance_max"]),
                "shuffle_seed": int(shuffle_seed),
                "permutation_sha256": canonical_json_sha256(permutation),
            },
            "matched_beats_shuffled": bool(matched_rho > shuffled_rho),
            "matched_positive": bool(matched_rho > 0.0),
        },
    }
    assert_no_forbidden_payload(report)
    return report


def build_model_report(
    *,
    model_id: str,
    revision: str | None,
    model_config_sha256: str | None,
    hidden_layer_count: int | None,
    hidden_size: int | None,
    prompt_set_reports: Sequence[Mapping[str, Any]],
    status: str = "completed",
    error: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble one model's metadata-only diagnostics report."""
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "evidence_class": EVIDENCE_CLASS,
        "claim_classification": CLAIM_CLASSIFICATION,
        "model_id": model_id,
        "revision": revision,
        "model_config_sha256": model_config_sha256,
        "hidden_layer_count": hidden_layer_count,
        "hidden_size": hidden_size,
        "layer_role": "final_hidden_state_after_final_layer_norm",
        "status": status,
        "offline_local_files_only": True,
        "offline_environment": {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        },
        "prompt_set_count": len(prompt_set_reports),
        "prompt_sets": list(prompt_set_reports),
        "raw_neural_payload_persisted": False,
        "prompt_strings_included": False,
        "limitations": [
            "Metadata-only diagnostic summary; prompt strings, representation arrays, token score arrays, and weight payloads are not persisted.",
            "Persistent homology uses max_dim=1 over GF(2) with max_edge_length equal to the median pairwise Euclidean distance; beta_1=0 is a valid negative observation and is retained.",
            "Behavior distributions are softmax probabilities over the cyclic prompt-set label leading tokens; rho_geo uses Euclidean activation distances (neighbors=None) and the Hellinger behavior metric.",
            "The shuffled control applies a deterministic seed-73021 permutation of behavior distributions to the same representation points.",
            "Exploratory diagnostic only; does not establish falsification, mechanism, scaling, allometry, or any product or scientific claim.",
        ],
    }
    if error is not None:
        report["error"] = {
            "error_type": str(error.get("error_type")),
            "error_message": str(error.get("error_message")),
        }
    assert_no_forbidden_payload(report)
    return report


def serialize_report(payload: Mapping[str, Any]) -> str:
    assert_no_forbidden_payload(payload)
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def configure_offline_environment(hf_hub_cache: Path) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(hf_hub_cache.resolve().parent)


def _revision_for(model_id: str, hf_hub_cache: Path) -> str | None:
    if model_id in MODEL_REVISIONS:
        return MODEL_REVISIONS[model_id]
    ref = hf_hub_cache / ("models--" + model_id.replace("/", "--")) / "refs" / "main"
    if ref.is_file():
        value = ref.read_text(encoding="utf-8").strip()
        if value:
            return value
    return None


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_model(
    model_id: str,
    *,
    hf_hub_cache: Path,
    repo_root: Path,
    prompt_set_ids: Sequence[str] = PROMPT_SET_IDS,
) -> dict[str, Any]:
    """Load one cached snapshot offline and build its metadata-only report."""
    configure_offline_environment(hf_hub_cache)
    revision = _revision_for(model_id, hf_hub_cache)
    if revision is None:
        raise RuntimeError(f"no revision recorded for {model_id} in local cache")
    snapshot = model_cache_snapshot_path(hf_hub_cache, model_id, revision)
    if not snapshot.is_dir():
        raise RuntimeError(f"cached model snapshot is missing: {snapshot}")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        cache_dir=str(hf_hub_cache),
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        cache_dir=str(hf_hub_cache),
        local_files_only=True,
    )
    model.to("cpu")
    model.eval()
    model_config_sha256 = hashlib.sha256(
        model.config.to_json_string().encode("utf-8")
    ).hexdigest()
    layer_count = int(model.config.num_hidden_layers)
    hidden_size = int(model.config.hidden_size)

    prompt_reports: list[dict[str, Any]] = []
    for prompt_set_id in prompt_set_ids:
        prompt_set = load_prompt_set(repo_root, prompt_set_id)
        encoded = tokenizer(
            prompt_set.prompt_texts, return_tensors="pt", padding=True
        )
        label_token_ids: list[int] = []
        for label in prompt_set.labels:
            token_ids = tokenizer.encode(
                " " + str(label), add_special_tokens=False
            )
            if not token_ids:
                raise RuntimeError(
                    f"label {label!r} in {prompt_set_id} tokenized to nothing"
                )
            label_token_ids.append(int(token_ids[0]))
        if len(set(label_token_ids)) != len(label_token_ids):
            raise RuntimeError(
                f"label leading tokens collide in {prompt_set_id}; behavior support is ambiguous"
            )

        with torch.inference_mode():
            outputs = model(
                **dict(encoded), output_hidden_states=True, use_cache=False
            )
            hidden_states = outputs.hidden_states
            final_state = hidden_states[-1]
            final_layer_index = len(hidden_states) - 1
            lengths = encoded["attention_mask"].sum(dim=1).to(dtype=torch.long) - 1
            batch = torch.arange(final_state.shape[0], device=final_state.device)
            representation = (
                final_state[batch, lengths, :].float().cpu().numpy()
            )
            final_logits = outputs.logits[batch, lengths, :].float()
            label_logits = final_logits[:, torch.tensor(label_token_ids, dtype=torch.long)]
            distributions = (
                torch.softmax(label_logits, dim=-1).cpu().numpy().tolist()
            )
            del outputs, hidden_states, final_state, final_logits, label_logits
            if hasattr(torch, "mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()

        prompt_reports.append(
            build_prompt_set_report(
                prompt_set_id=prompt_set_id,
                prompt_set_file_sha256=prompt_set.checksum,
                representation=representation,
                behavior_distributions=distributions,
                layer_index=final_layer_index,
                layer_count=layer_count,
            )
        )
        del representation, distributions

    del model, tokenizer
    return build_model_report(
        model_id=model_id,
        revision=revision,
        model_config_sha256=model_config_sha256,
        hidden_layer_count=layer_count,
        hidden_size=hidden_size,
        prompt_set_reports=prompt_reports,
        status="completed",
    )


def _model_slug(model_id: str) -> str:
    return model_id.split("/")[-1]


def _summary_entry(
    model_id: str,
    report_path: Path,
    report: Mapping[str, Any],
) -> dict[str, Any]:
    prompt_summaries: list[dict[str, Any]] = []
    for item in report.get("prompt_sets", []):
        if not isinstance(item, Mapping):
            continue
        homology = item.get("persistent_homology", {})
        alignment = item.get("behavior_alignment", {})
        matched = alignment.get("matched", {})
        control = alignment.get("shuffled_control", {})
        prompt_summaries.append(
            {
                "prompt_set_id": item.get("prompt_set_id"),
                "prompt_count": item.get("prompt_count"),
                "max_edge_length": homology.get("max_edge_length"),
                "beta_0": homology.get("beta_0"),
                "beta_1": homology.get("beta_1"),
                "matched_rho_geo": matched.get("rho_geo"),
                "shuffled_rho_geo": control.get("rho_geo"),
                "matched_beats_shuffled": alignment.get("matched_beats_shuffled"),
                "negative_beta_1_zero": homology.get("beta_1") == 0,
                "negative_matched_not_positive": (
                    float(matched.get("rho_geo", 0.0)) <= 0.0
                ),
            }
        )
    return {
        "model_id": model_id,
        "status": report.get("status"),
        "report_path": report_path.name,
        "report_sha256": _sha256_file(report_path),
        "revision": report.get("revision"),
        "hidden_layer_count": report.get("hidden_layer_count"),
        "hidden_size": report.get("hidden_size"),
        "error": report.get("error"),
        "prompt_sets": prompt_summaries,
    }


def build_combined_summary(
    entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "evidence_class": EVIDENCE_CLASS,
        "claim_classification": CLAIM_CLASSIFICATION,
        "offline_local_files_only": True,
        "prompt_set_ids": list(PROMPT_SET_IDS),
        "shuffle_seed": SHUFFLE_SEED,
        "max_dim": MAX_DIM,
        "filtration_rule": FILTRATION_RULE,
        "model_count": len(entries),
        "completed_model_count": sum(
            1 for entry in entries if entry.get("status") == "completed"
        ),
        "failed_model_count": sum(
            1 for entry in entries if entry.get("status") != "completed"
        ),
        "all_models_completed": all(
            entry.get("status") == "completed" for entry in entries
        ),
        "models": list(entries),
        "raw_neural_payload_persisted": False,
        "prompt_strings_included": False,
    }
    assert_no_forbidden_payload(summary)
    return summary


def _readme_text() -> str:
    models = "\n".join(f"- `{model_id}`" for model_id in DEFAULT_MODELS)
    prompt_sets = ", ".join(f"`{item}`" for item in PROMPT_SET_IDS)
    return (
        "# 2026-12-25 M2 geometry diagnostics (real cached models, metadata only)\n"
        "\n"
        "Deterministic offline diagnostics generated by\n"
        "`neural-geometry/scripts/run_real_model_geometry_diagnostics.py` from\n"
        "already-cached Hugging Face snapshots (`HF_HUB_OFFLINE=1`, no downloads).\n"
        "\n"
        "## Models\n"
        "\n"
        f"{models}\n"
        "\n"
        "## Prompt sets\n"
        "\n"
        f"{prompt_sets} (cyclic/relational prompt sets loaded from\n"
        "`neural-geometry/protocols/prompt_sets/`).\n"
        "\n"
        "## Methods\n"
        "\n"
        "- Representation: final-layer hidden state at the final non-padding token,\n"
        "  `max_edge_length`-independent Euclidean point cloud.\n"
        "- Persistent homology: `neural_geometry.persistent_homology.vietoris_rips_persistence`\n"
        "  with `max_dim=1` over GF(2). Filtration rule: `max_edge_length` =\n"
        "  median pairwise Euclidean distance of the representation point cloud;\n"
        "  `beta_0` and `beta_1` are the essential classes at that threshold.\n"
        "- Behavior alignment: `neural_geometry.behavior_manifold.rho_geo` with\n"
        "  Hellinger behavior distances between next-label distributions, compared\n"
        "  with a deterministic shuffled control (`seed=73021`).\n"
        "\n"
        "## Files\n"
        "\n"
        "- `pythia-70m-deduped.json`, `pythia-160m-deduped.json`,\n"
        "  `pythia-410m-deduped.json` — per-model metadata-only reports.\n"
        "- `summary.json` — combined index with per-report SHA-256 bindings and\n"
        "  negative-result flags.\n"
        "\n"
        "## Boundary\n"
        "\n"
        "Metadata-only diagnostic: no prompt strings, activations, hidden states,\n"
        "logits, weights, or raw payloads are persisted. Negative and null results\n"
        "(`beta_1 = 0`, non-positive `rho_geo`, matched not beating shuffled) are\n"
        "retained verbatim. This is exploratory evidence, not a scientific claim or\n"
        "a falsification result.\n"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hf-hub-cache",
        type=Path,
        default=DEFAULT_HF_HUB_CACHE,
        help="Local Hugging Face hub cache directory (default: lab cache).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Outside-Git output directory for per-model reports, summary.json, README.md.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="Model IDs to diagnose (must already be cached locally).",
    )
    args = parser.parse_args(argv)

    hf_hub_cache = Path(args.hf_hub_cache).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    assert_path_outside_repo(output_dir, REPO_ROOT)
    configure_offline_environment(hf_hub_cache)
    output_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    for model_id in args.models:
        slug = _model_slug(model_id)
        report_path = output_dir / f"{slug}.json"
        assert_path_outside_repo(report_path, REPO_ROOT)
        try:
            report = run_model(
                model_id,
                hf_hub_cache=hf_hub_cache,
                repo_root=REPO_ROOT,
            )
        except Exception as error:  # noqa: BLE001 - failures are recorded verbatim
            revision = _revision_for(model_id, hf_hub_cache)
            report = build_model_report(
                model_id=model_id,
                revision=revision,
                model_config_sha256=None,
                hidden_layer_count=None,
                hidden_size=None,
                prompt_set_reports=[],
                status="failed",
                error={
                    "error_type": error.__class__.__name__,
                    "error_message": str(error),
                },
            )
        report_path.write_text(serialize_report(report), encoding="utf-8")
        entries.append(_summary_entry(model_id, report_path, report))

    summary = build_combined_summary(entries)
    summary_path = output_dir / "summary.json"
    assert_path_outside_repo(summary_path, REPO_ROOT)
    summary_path.write_text(serialize_report(summary), encoding="utf-8")

    readme_path = output_dir / "README.md"
    assert_path_outside_repo(readme_path, REPO_ROOT)
    readme_path.write_text(_readme_text(), encoding="utf-8")

    print(serialize_report(summary), end="")
    return 0 if summary["all_models_completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
