from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, cast

from neural_geometry.model_registry import DEFAULT_REGISTRY_ID, load_model_spec
from neural_geometry.prompt_sets import PromptSet, load_prompt_set
from neural_geometry.structure_recovery import build_structure_recovery_report

DEFAULT_MODEL_KEY = "gpt2"
DEFAULT_PROMPT_SET_ID = "weekdays_v0"
WandbMode = Literal["online", "offline", "disabled", "shared"]


@dataclass(frozen=True)
class LabPaths:
    lab_root: Path
    hf_hub_cache: Path
    run_root: Path
    wandb_dir: Path
    wandb_mode: WandbMode
    wandb_entity: str | None
    wandb_project: str


@dataclass(frozen=True)
class DistanceUnits:
    unit_ids: list[str]
    labels: list[str]
    structure_indices: list[int] | None
    aggregation: dict[str, Any] | None
    source_prompt_count: int


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def stable_run_id(model_key: str, model_id: str, revision: str, prompt_set_id: str, created_at: str) -> str:
    digest = hashlib.sha256(f"{model_key}|{model_id}|{revision}|{prompt_set_id}|{created_at}".encode("utf-8")).hexdigest()[:16]
    return f"smoke_gpt2_{digest}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(path: Path) -> str:
    return sha256_file(path)


def default_lab_paths() -> LabPaths:
    lab_root = Path(os.environ.get("NG_LAB_ROOT", Path.home() / "Research" / "neural-geometry-lab")).expanduser()
    hf_hub_cache = Path(os.environ.get("HF_HUB_CACHE", lab_root / "cache" / "huggingface" / "hub")).expanduser()
    run_root = Path(os.environ.get("NG_RUN_ROOT", lab_root / "runs")).expanduser()
    wandb_dir = Path(os.environ.get("WANDB_DIR", lab_root / "cache" / "wandb")).expanduser()
    wandb_mode = os.environ.get("WANDB_MODE", "offline")
    if wandb_mode not in {"online", "offline", "disabled", "shared"}:
        raise RuntimeError(f"unsupported WANDB_MODE: {wandb_mode!r}")
    return LabPaths(
        lab_root=lab_root,
        hf_hub_cache=hf_hub_cache,
        run_root=run_root,
        wandb_dir=wandb_dir,
        wandb_mode=cast(WandbMode, wandb_mode),
        wandb_entity=os.environ.get("WANDB_ENTITY"),
        wandb_project=os.environ.get("WANDB_PROJECT", "neural-geometry"),
    )


def assert_path_outside_repo(path: Path, repo_root: Path) -> None:
    resolved_path = path.resolve()
    resolved_repo = repo_root.resolve()
    if resolved_path == resolved_repo or resolved_repo in resolved_path.parents:
        raise RuntimeError(f"refuse to write generated artifacts inside repo: {resolved_path}")


def ensure_lab_dirs(paths: LabPaths, repo_root: Path) -> None:
    for path in (paths.lab_root, paths.hf_hub_cache, paths.run_root, paths.wandb_dir):
        assert_path_outside_repo(path, repo_root)
        path.mkdir(parents=True, exist_ok=True)


def model_cache_snapshot_path(hf_hub_cache: Path, model_id: str, revision: str) -> Path:
    cache_name = "models--" + model_id.replace("/", "--")
    return hf_hub_cache / cache_name / "snapshots" / revision


def parse_layer_indices(layer_arg: str | None, default_layer_indices: list[int]) -> list[int]:
    if layer_arg is None:
        return list(default_layer_indices)
    return [int(value) for value in layer_arg.split(",") if value.strip()]


def observer_frame(model_id: str, revision: str, layers: list[int], prompt_set: PromptSet) -> dict[str, Any]:
    return {
        "model": model_id,
        "revision": revision,
        "layer_set": layers,
        "state": "transformer_hidden_states",
        "token_index": prompt_set.default_token_position,
        "input_distribution": prompt_set.input_distribution,
        "concept_family": prompt_set.concept_family,
        "ground_truth_topology": prompt_set.ground_truth_topology,
        "projection": "none",
        "metric": "summary_statistics_and_pairwise_distances",
        "density_measure": "none",
        "intervention_family": "none",
    }


def select_final_non_padding_token(hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    import torch

    token_indices = attention_mask.sum(dim=1).to(dtype=torch.long) - 1
    batch_indices = torch.arange(hidden_state.shape[0], device=hidden_state.device)
    return hidden_state[batch_indices, token_indices, :]


def summarize_hidden_states(
    hidden_states: tuple[torch.Tensor, ...], layer_indices: list[int], attention_mask: torch.Tensor
) -> list[dict[str, Any]]:
    import torch

    summaries: list[dict[str, Any]] = []
    for layer_index in layer_indices:
        if layer_index >= len(hidden_states):
            raise ValueError(f"layer index {layer_index} out of range for {len(hidden_states)} hidden-state tensors")
        final_token = select_final_non_padding_token(hidden_states[layer_index], attention_mask).detach().float().cpu()
        summaries.append(
            {
                "layer_index": layer_index,
                "shape": list(final_token.shape),
                "mean": float(final_token.mean().item()),
                "std": float(final_token.std(unbiased=False).item()),
                "min": float(final_token.min().item()),
                "max": float(final_token.max().item()),
                "l2_norm_mean": float(torch.linalg.vector_norm(final_token, dim=-1).mean().item()),
            }
        )
    return summaries


def cyclic_neighbor_pairs(count: int) -> list[tuple[int, int]]:
    if count < 3:
        raise ValueError("cyclic neighbor summary requires at least three prompts")
    return [(index, (index + 1) % count) for index in range(count)]


def line_neighbor_pairs(count: int) -> list[tuple[int, int]]:
    if count < 2:
        raise ValueError("line neighbor summary requires at least two prompts")
    return [(index, index + 1) for index in range(count - 1)]


def structure_neighbor_pairs(prompt_set: PromptSet) -> list[tuple[int, int]]:
    units = distance_unit_metadata(prompt_set)
    unit_count = len(units.unit_ids)
    if not prompt_set.structure:
        return cyclic_neighbor_pairs(unit_count)
    if units.structure_indices is None:
        raise ValueError(f"prompt set {prompt_set.prompt_set_id} has structure without structure indices")
    position_by_structure_index = {structure_index: position for position, structure_index in enumerate(units.structure_indices)}
    if len(position_by_structure_index) != unit_count:
        raise ValueError(f"prompt set {prompt_set.prompt_set_id} has duplicate structure indices in distance units")
    structure_type = prompt_set.structure["type"]
    if structure_type == "cycle":
        return [
            (position_by_structure_index[index], position_by_structure_index[(index + 1) % unit_count])
            for index in range(unit_count)
        ]
    if structure_type == "line":
        return [
            (position_by_structure_index[index], position_by_structure_index[index + 1])
            for index in range(unit_count - 1)
        ]
    raise ValueError(f"unsupported structure type: {structure_type!r}")


def adjacency_neighbor_rule(prompt_set: PromptSet) -> str:
    order = "declared structure index"
    if prompt_set.structure and prompt_set.structure["type"] == "line":
        return f"linear successor in {order} order"
    return f"cyclic successor in {order} order"


def pairwise_distance_matrix(vectors: torch.Tensor, metric: str) -> torch.Tensor:
    import torch
    import torch.nn.functional as F

    vectors = vectors.detach().float().cpu()
    if metric == "cosine_distance":
        normalized = F.normalize(vectors, p=2, dim=-1)
        distances = 1.0 - normalized @ normalized.T
        distances.fill_diagonal_(0.0)
        return distances.clamp_min(0.0)
    if metric == "euclidean_distance":
        return torch.cdist(vectors, vectors, p=2)
    raise ValueError(f"unsupported distance metric: {metric}")


def rounded_matrix(matrix: torch.Tensor) -> list[list[float]]:
    return [[round(float(value), 8) for value in row] for row in matrix.tolist()]


def mean_for_pairs(matrix: torch.Tensor, pairs: list[tuple[int, int]]) -> float:
    import torch

    values = torch.tensor([float(matrix[i, j].item()) for i, j in pairs], dtype=torch.float32)
    return float(values.mean().item())


def non_neighbor_pairs(count: int, neighbor_pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    neighbor_set = {tuple(sorted(pair)) for pair in neighbor_pairs}
    return [
        (left, right)
        for left in range(count)
        for right in range(left + 1, count)
        if (left, right) not in neighbor_set
    ]


def distance_unit_metadata(prompt_set: PromptSet) -> DistanceUnits:
    if prompt_set.aggregation:
        if (
            prompt_set.structure_unit_ids is None
            or prompt_set.structure_unit_labels is None
            or prompt_set.structure_unit_indices is None
        ):
            raise ValueError(f"prompt set {prompt_set.prompt_set_id} has aggregation without structure units")
        return DistanceUnits(
            unit_ids=prompt_set.structure_unit_ids,
            labels=prompt_set.structure_unit_labels,
            structure_indices=prompt_set.structure_unit_indices,
            aggregation=prompt_set.aggregation,
            source_prompt_count=len(prompt_set.prompt_ids),
        )
    return DistanceUnits(
        unit_ids=prompt_set.prompt_ids,
        labels=prompt_set.labels,
        structure_indices=prompt_set.structure_indices,
        aggregation=None,
        source_prompt_count=len(prompt_set.prompt_ids),
    )


def aggregate_prompt_vectors(vectors: torch.Tensor, prompt_set: PromptSet) -> torch.Tensor:
    import torch

    if not prompt_set.aggregation:
        return vectors
    if prompt_set.structure_indices is None or prompt_set.structure_unit_indices is None:
        raise ValueError(f"prompt set {prompt_set.prompt_set_id} has aggregation without structure indices")
    rows: list[torch.Tensor] = []
    for unit_index in prompt_set.structure_unit_indices:
        source_rows = [index for index, structure_index in enumerate(prompt_set.structure_indices) if structure_index == unit_index]
        if not source_rows:
            raise ValueError(f"prompt set {prompt_set.prompt_set_id} has empty aggregation unit {unit_index}")
        rows.append(vectors[source_rows].mean(dim=0))
    return torch.stack(rows, dim=0)


def summarize_pairwise_distances(
    hidden_states: tuple[torch.Tensor, ...], layer_indices: list[int], prompt_set: PromptSet, attention_mask: torch.Tensor
) -> list[dict[str, Any]]:
    units = distance_unit_metadata(prompt_set)
    unit_count = len(units.unit_ids)
    neighbor_pairs = structure_neighbor_pairs(prompt_set)
    other_pairs = non_neighbor_pairs(unit_count, neighbor_pairs)
    layer_summaries: list[dict[str, Any]] = []
    for layer_index in layer_indices:
        if layer_index >= len(hidden_states):
            raise ValueError(f"layer index {layer_index} out of range for {len(hidden_states)} hidden-state tensors")
        final_token = select_final_non_padding_token(hidden_states[layer_index], attention_mask).detach().float().cpu()
        distance_vectors = aggregate_prompt_vectors(final_token, prompt_set)
        cosine = pairwise_distance_matrix(distance_vectors, "cosine_distance")
        euclidean = pairwise_distance_matrix(distance_vectors, "euclidean_distance")
        layer_summaries.append(
            {
                "layer_index": layer_index,
                "state_shape": list(distance_vectors.shape),
                "source_state_shape": list(final_token.shape),
                "source_prompt_count": units.source_prompt_count,
                "distance_unit_count": unit_count,
                "adjacency_neighbor_rule": adjacency_neighbor_rule(prompt_set),
                "pair_count": unit_count * (unit_count - 1) // 2,
                "structure_neighbor_pair_count": len(neighbor_pairs),
                "non_neighbor_pair_count": len(other_pairs),
                "structure_neighbor_cosine_distance_mean": mean_for_pairs(cosine, neighbor_pairs),
                "non_neighbor_cosine_distance_mean": mean_for_pairs(cosine, other_pairs),
                "structure_neighbor_euclidean_distance_mean": mean_for_pairs(euclidean, neighbor_pairs),
                "non_neighbor_euclidean_distance_mean": mean_for_pairs(euclidean, other_pairs),
                "cosine_distance_matrix": rounded_matrix(cosine),
                "euclidean_distance_matrix": rounded_matrix(euclidean),
            }
        )
    return layer_summaries


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def maybe_log_wandb(paths: LabPaths, manifest: dict[str, Any], summary: dict[str, Any]) -> None:
    try:
        import wandb
    except ImportError:
        return

    run = wandb.init(
        project=paths.wandb_project,
        entity=paths.wandb_entity,
        dir=str(paths.wandb_dir),
        mode=paths.wandb_mode,
        config={
            "evidence_class": manifest["evidence_class"],
            "model_id": manifest["model_id"],
            "model_revision": manifest["model_revision"],
            "prompt_set_id": manifest["prompt_set_id"],
            "prompt_set_sha256": manifest["prompt_set_sha256"],
            "concept_family": manifest["concept_family"],
            "ground_truth_topology": manifest["ground_truth_topology"],
            "prompt_count": manifest["prompt_count"],
            "layer_indices": manifest["layer_indices"],
            "observer_frame": manifest["observer_frame"],
            "distance_summary_present": "distance_summary" in manifest["artifact_paths"],
            "structure_recovery_report_present": "structure_recovery_report" in manifest["artifact_paths"],
        },
    )
    try:
        wandb.log(
            {
                "prompt_count": manifest["prompt_count"],
                "layer_count": len(manifest["layer_indices"]),
                "summary_file_sha256_present": int(bool(summary.get("sha256"))),
                "distance_summary_file_sha256_present": int("distance_summary_sha256" in manifest["artifact_checksums"]),
                "structure_recovery_report_sha256_present": int(
                    "structure_recovery_report_sha256" in manifest["artifact_checksums"]
                ),
            }
        )
    finally:
        run.finish()


def run_smoke(args: argparse.Namespace) -> Path:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo_root = Path(args.repo_root).resolve()
    paths = default_lab_paths()
    ensure_lab_dirs(paths, repo_root)

    model_spec = load_model_spec(repo_root, args.model_key, args.model_registry)
    model_id = args.model_id or model_spec.model_id
    revision = args.revision or model_spec.revision
    layer_indices = parse_layer_indices(args.layers, model_spec.default_layer_indices)
    prompt_set = load_prompt_set(repo_root, args.prompt_set)
    prompts = prompt_set.prompt_texts
    created_at = utc_timestamp()
    run_id = args.run_id or stable_run_id(args.model_key, model_id, revision, prompt_set.prompt_set_id, created_at)
    run_dir = paths.run_root / run_id
    assert_path_outside_repo(run_dir, repo_root)
    run_dir.mkdir(parents=True, exist_ok=False)

    snapshot_path = model_cache_snapshot_path(paths.hf_hub_cache, model_id, revision)
    if not snapshot_path.exists():
        raise RuntimeError(
            f"expected downloaded model snapshot at {snapshot_path}; run hf download with --cache-dir {paths.hf_hub_cache}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        cache_dir=str(paths.hf_hub_cache),
        local_files_only=args.local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        cache_dir=str(paths.hf_hub_cache),
        local_files_only=args.local_files_only,
    )
    model.eval()

    encoded = tokenizer(prompts, return_tensors="pt", padding=True)
    with torch.inference_mode():
        outputs = model(**encoded, output_hidden_states=True)
    hidden_summaries = summarize_hidden_states(outputs.hidden_states, layer_indices, encoded["attention_mask"])
    distance_summaries = summarize_pairwise_distances(
        outputs.hidden_states, layer_indices, prompt_set, encoded["attention_mask"]
    )
    distance_units = distance_unit_metadata(prompt_set)

    summary_payload: dict[str, Any] = {
        "schema_version": "sno.smoke_hidden_state_summary.v0",
        "run_id": run_id,
        "created_at": created_at,
        "model_id": model_id,
        "model_revision": revision,
        "model_key": args.model_key,
        "model_family": model_spec.family,
        "prompt_set_id": prompt_set.prompt_set_id,
        "prompt_set_sha256": prompt_set.checksum,
        "prompt_ids": prompt_set.prompt_ids,
        "prompt_count": len(prompts),
        "tokenized_shape": list(encoded["input_ids"].shape),
        "hidden_state_tensor_count": len(outputs.hidden_states),
        "layers": hidden_summaries,
        "limitations": [
            "summary statistics only; raw activations are not persisted",
            "selected prompt set is not a benchmark distribution",
            "no projection, topology, intervention, or SNO validity claim is produced",
            *prompt_set.limitations,
        ],
    }
    summary_path = run_dir / "hidden_state_summary.json"
    write_json(summary_path, summary_payload)
    summary_sha = sha256_json(summary_path)

    neighbor_pairs = structure_neighbor_pairs(prompt_set)
    distance_payload: dict[str, Any] = {
        "schema_version": "sno.smoke_distance_summary.v0",
        "run_id": run_id,
        "created_at": created_at,
        "model_id": model_id,
        "model_revision": revision,
        "prompt_set_id": prompt_set.prompt_set_id,
        "prompt_set_sha256": prompt_set.checksum,
        "prompt_ids": prompt_set.prompt_ids,
        "distance_unit_ids": distance_units.unit_ids,
        "distance_unit_labels": distance_units.labels,
        "distance_unit_structure_indices": distance_units.structure_indices,
        "aggregation": distance_units.aggregation,
        "prompt_text_persisted": False,
        "concept_family": prompt_set.concept_family,
        "ground_truth_topology": prompt_set.ground_truth_topology,
        "adjacency_model": {
            "topology": prompt_set.ground_truth_topology,
            "neighbor_rule": adjacency_neighbor_rule(prompt_set),
            "neighbor_pairs": [
                [distance_units.unit_ids[left], distance_units.unit_ids[right]] for left, right in neighbor_pairs
            ],
        },
        "distance_metrics": ["cosine_distance", "euclidean_distance"],
        "layers": distance_summaries,
        "limitations": [
            "derived pairwise distances only; raw activations are not persisted",
            "distance matrices are smoke diagnostics, not topology validation",
            "selected prompt set is not a benchmark distribution",
            "no Projection Shadow, intervention, H1, or H2 claim is produced",
            *prompt_set.limitations,
        ],
    }
    distance_path = run_dir / "distance_summary.json"
    write_json(distance_path, distance_payload)
    distance_sha = sha256_json(distance_path)

    structure_path: Path | None = None
    structure_sha: str | None = None
    if args.structure_report:
        structure_payload = build_structure_recovery_report(
            run_id=run_id,
            created_at=created_at,
            model_id=model_id,
            model_revision=revision,
            prompt_set=prompt_set,
            distance_layers=distance_summaries,
            permutations=args.structure_permutations,
            seed=args.structure_seed,
        )
        report_path = run_dir / "structure_recovery_report.json"
        write_json(report_path, structure_payload)
        structure_path = report_path
        structure_sha = sha256_json(report_path)

    manifest: dict[str, Any] = {
        "schema_version": "sno.smoke_run_manifest.v0",
        "run_id": run_id,
        "created_at": created_at,
        "evidence_class": "EXPLORATORY",
        "model_id": model_id,
        "model_revision": revision,
        "model_key": args.model_key,
        "model_family": model_spec.family,
        "model_registry_id": args.model_registry,
        "model_snapshot_path": str(snapshot_path),
        "cache_root": str(paths.hf_hub_cache),
        "prompt_set_id": prompt_set.prompt_set_id,
        "prompt_set_path": str(prompt_set.path),
        "prompt_set_sha256": prompt_set.checksum,
        "prompt_ids": prompt_set.prompt_ids,
        "prompt_count": len(prompts),
        "distance_unit_ids": distance_units.unit_ids,
        "distance_unit_count": len(distance_units.unit_ids),
        "aggregation": distance_units.aggregation,
        "prompt_text_persisted": False,
        "concept_family": prompt_set.concept_family,
        "ground_truth_topology": prompt_set.ground_truth_topology,
        "layer_indices": layer_indices,
        "token_positions": prompt_set.default_token_position,
        "observer_frame": observer_frame(model_id, revision, layer_indices, prompt_set),
        "artifact_paths": {
            "hidden_state_summary": str(summary_path),
            "distance_summary": str(distance_path),
        },
        "artifact_checksums": {
            "hidden_state_summary_sha256": summary_sha,
            "distance_summary_sha256": distance_sha,
        },
        "wandb": {
            "mode": paths.wandb_mode,
            "entity": paths.wandb_entity,
            "project": paths.wandb_project,
            "raw_activations_logged": False,
            "prompts_logged": False,
        },
        "limitations": [
            "exploratory smoke run only",
            "does not validate hidden-state semantics beyond framework tensor availability",
            "does not compute Projection Shadow, topology, intervention paths, or H1/H2 evidence",
            *prompt_set.limitations,
        ],
    }
    if structure_path and structure_sha:
        manifest["artifact_paths"]["structure_recovery_report"] = str(structure_path)
        manifest["artifact_checksums"]["structure_recovery_report_sha256"] = structure_sha
    manifest_path = run_dir / "manifest.json"
    write_json(manifest_path, manifest)

    summary_payload["sha256"] = summary_sha
    maybe_log_wandb(paths, manifest, summary_payload)

    print(json.dumps({"run_id": run_id, "run_dir": str(run_dir), "manifest": str(manifest_path)}, indent=2))
    return run_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a local GPT-2-family hidden-state smoke check.")
    parser.add_argument("--model-key", default=DEFAULT_MODEL_KEY)
    parser.add_argument("--model-registry", default=DEFAULT_REGISTRY_ID)
    parser.add_argument("--model-id")
    parser.add_argument("--revision")
    parser.add_argument("--prompt-set", default=DEFAULT_PROMPT_SET_ID)
    parser.add_argument("--layers")
    parser.add_argument("--structure-report", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--structure-permutations", type=int, default=1000)
    parser.add_argument("--structure-seed", type=int, default=17)
    parser.add_argument("--repo-root", default=Path.cwd())
    parser.add_argument("--run-id")
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_smoke(args)


if __name__ == "__main__":
    main()
