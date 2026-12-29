from __future__ import annotations

import hashlib
import html
import json
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from neural_geometry.artifact_io import (
    assert_path_outside_repo,
    canonical_json_sha256,
    load_json_object,
    write_json_object,
)

CONTRACT_SCHEMA_VERSION = "sno.neural_atlas_reconstruction_playback_contract.v1"
READ_MODEL_SCHEMA_VERSION = "sno.neural_atlas_reconstruction_playback_read_model.v1"
READ_MODEL_EVIDENCE_CLASS = (
    "NEURAL_ATLAS_METADATA_ONLY_SYNTHETIC_RECONSTRUCTION_PLAYBACK"
)
READ_MODEL_CLAIM_CLASSIFICATION = (
    "synthetic_reconstruction_playback_not_measurement_model_or_scientific_evidence"
)
MANIFEST_SCHEMA_VERSION = "sno.neural_atlas_reconstruction_playback_manifest.v1"
FIXTURE_SCHEMA_VERSION = "sno.neural_atlas_reconstruction_playback_gallery_fixture.v1"
CONTRACT_PATH = Path(
    "protocols/product_contracts/neural_atlas_reconstruction_playback_v1.json"
)
PACKAGE_FILE_SET = (
    "reconstruction_playback_read_model.json",
    "index.html",
    "manifest.json",
    "validation.json",
)
DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_HTML_TEXT = (
    "Synthetic Reconstruction Explorer",
    "SYNTHETIC",
    "PLAYBACK_ONLY",
    "Partial-geography coverage",
    "Inferred candidate set",
    "Held-out diagnostic metrics",
    "One-step acquisition playback",
    "Active choice versus named control",
    "mean outcome over enumerated available actions",
    "not an independent random-policy experiment",
    "Candidate geometry = inferred synthetic structure, never latent truth",
    "No run button or execution endpoint",
    "Table equivalent",
)
PROHIBITED_HTML_SUBSTRINGS = (
    "http://",
    "https://",
    "fetch(",
    "xmlhttprequest",
    "<iframe",
    "<object",
    "<embed",
    "proven reconstruction",
    "validated topology recovery",
    "production ready",
)


def _dict_list(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str) and item]


def _missing_fields(payload: dict[str, Any], required: Iterable[str]) -> list[str]:
    return sorted(field for field in required if field not in payload)


def _duplicates(values: Iterable[str]) -> list[str]:
    return sorted(value for value, count in Counter(values).items() if count > 1)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prohibited_key_paths(
    value: Any, *, prohibited_keys: set[str], path: str = "$"
) -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            next_path = f"{path}.{key}"
            if str(key).lower() in prohibited_keys:
                found.append(next_path)
            found.extend(
                _prohibited_key_paths(
                    item, prohibited_keys=prohibited_keys, path=next_path
                )
            )
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(
                _prohibited_key_paths(
                    item,
                    prohibited_keys=prohibited_keys,
                    path=f"{path}[{index}]",
                )
            )
    return found


def _resolve_pointer(payload: Any, pointer: str) -> Any:
    if not pointer.startswith("/"):
        raise ValueError("invalid JSON pointer")
    current = payload
    for raw_part in pointer[1:].split("/"):
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if isinstance(current, list):
            current = current[int(part)]
        elif isinstance(current, dict):
            current = current[part]
        else:
            raise ValueError("pointer traverses a scalar")
    return current


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def validate_reconstruction_playback_contract(
    contract: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    fixed = {
        "schema_version": CONTRACT_SCHEMA_VERSION,
        "contract_id": CONTRACT_SCHEMA_VERSION,
        "read_model_schema_version": READ_MODEL_SCHEMA_VERSION,
        "read_model_evidence_class": READ_MODEL_EVIDENCE_CLASS,
        "read_model_claim_classification": READ_MODEL_CLAIM_CLASSIFICATION,
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "authority_state": "PLAYBACK_ONLY",
        "scientific_claim_ready": False,
        "raw_payloads_included": False,
        "browser_network_access": False,
        "research_recomputation_allowed": False,
        "live_acquisition_allowed": False,
        "allowed_control_id": "mean_enumerated_available_action_outcome",
    }
    for field, expected in fixed.items():
        if contract.get(field) != expected:
            errors.append(f"invalid_contract_field:{field}")
    for field in (
        "allowed_acquisition_states",
        "allowed_candidate_states",
        "allowed_case_states",
        "allowed_metric_states",
        "allowed_next_observation_states",
        "allowed_split_roles",
        "package_file_set",
        "prohibited_claims",
        "prohibited_keys",
        "required_source_binding_fields",
        "required_top_level_fields",
    ):
        values = _string_list(contract.get(field))
        if not values or len(values) != len(set(values)):
            errors.append(f"invalid_or_duplicate_contract_values:{field}")
    if tuple(_string_list(contract.get("package_file_set"))) != PACKAGE_FILE_SET:
        errors.append("invalid_package_file_set")
    return {
        "schema_version": "sno.neural_atlas_reconstruction_playback_contract_validation.v1",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "scientific_claim_ready": False,
    }


def build_reconstruction_playback_read_model(
    *, fixture: dict[str, Any], contract: dict[str, Any]
) -> dict[str, Any]:
    contract_validation = validate_reconstruction_playback_contract(contract)
    if not contract_validation["valid"]:
        raise ValueError(
            f"invalid reconstruction-playback contract: {contract_validation['errors']}"
        )
    if fixture.get("schema_version") != FIXTURE_SCHEMA_VERSION:
        raise ValueError("reconstruction adapter requires the v1 gallery fixture")
    frame_input = fixture.get("observer_frame")
    if not isinstance(frame_input, dict):
        raise ValueError("fixture observer frame is required")
    cases_input = _dict_list(fixture.get("cases"))
    if not cases_input:
        raise ValueError("reconstruction fixture must declare cases")

    observer_frame = dict(frame_input)
    observer_frame["canonical_sha256"] = canonical_json_sha256(observer_frame)
    frame_id = str(observer_frame.get("observer_frame_id"))
    fixture_id = str(fixture.get("fixture_id"))
    fixture_digest = canonical_json_sha256(fixture)
    fixture_evidence = str(fixture.get("evidence_class"))
    fixture_claim = str(fixture.get("claim_classification"))
    source_bindings: list[dict[str, Any]] = []

    def bind(
        *, binding_id: str, pointer: str, rendered_fields: list[str]
    ) -> str:
        source_bindings.append(
            {
                "source_binding_id": binding_id,
                "artifact_id": fixture_id,
                "canonical_sha256": fixture_digest,
                "json_pointer": pointer,
                "observer_frame_id": frame_id,
                "split_role": "SYNTHETIC_PLAYBACK",
                "evidence_class": fixture_evidence,
                "claim_classification": fixture_claim,
                "rendered_fields": rendered_fields,
            }
        )
        return binding_id

    cases: list[dict[str, Any]] = []
    for case_index, raw_case in enumerate(cases_input):
        case = dict(raw_case)
        case_id = str(case.get("case_id"))
        coverage = dict(case.get("coverage_summary", {}))
        coverage["source_binding_id"] = bind(
            binding_id=f"binding_{case_id}_coverage",
            pointer=f"/cases/{case_index}/coverage_summary",
            rendered_fields=[
                "observed_patch_count",
                "heldout_patch_count",
                "masked_patch_count",
                "coverage_fraction",
                "missingness_status",
                "uncertainty_label",
            ],
        )
        candidates: list[dict[str, Any]] = []
        for candidate_index, raw_candidate in enumerate(
            _dict_list(case.get("candidates"))
        ):
            candidate = dict(raw_candidate)
            candidate["source_binding_id"] = bind(
                binding_id=f"binding_{case_id}_candidate_{candidate.get('candidate_id')}",
                pointer=f"/cases/{case_index}/candidates/{candidate_index}",
                rendered_fields=[
                    "label",
                    "rank",
                    "score",
                    "posterior_probability",
                    "candidate_state",
                    "ambiguity_group",
                    "heldout_patch_recall",
                    "inferred_structure",
                    "latent_truth",
                ],
            )
            candidates.append(candidate)
        ambiguity = dict(case.get("ambiguity", {}))
        ambiguity["source_binding_id"] = bind(
            binding_id=f"binding_{case_id}_ambiguity",
            pointer=f"/cases/{case_index}/ambiguity",
            rendered_fields=[
                "score_margin",
                "candidate_entropy_before",
                "candidate_entropy_after",
                "ambiguity_state",
            ],
        )
        diagnostics: list[dict[str, Any]] = []
        for metric_index, raw_metric in enumerate(
            _dict_list(case.get("heldout_diagnostics"))
        ):
            metric = dict(raw_metric)
            metric["source_binding_id"] = bind(
                binding_id=f"binding_{case_id}_metric_{metric.get('metric_id')}",
                pointer=f"/cases/{case_index}/heldout_diagnostics/{metric_index}",
                rendered_fields=["metric_id", "value", "metric_state"],
            )
            diagnostics.append(metric)
        acquisition = dict(case.get("acquisition_playback", {}))
        acquisition["source_binding_id"] = bind(
            binding_id=f"binding_{case_id}_acquisition",
            pointer=f"/cases/{case_index}/acquisition_playback",
            rendered_fields=[
                "action_id",
                "label",
                "acquisition_state",
                "prior_entropy",
                "expected_entropy_reduction",
                "actual_entropy_reduction",
                "posterior_entropy",
                "observed_outcome",
                "live_execution_authorized",
            ],
        )
        control = dict(case.get("named_control", {}))
        control["source_binding_id"] = bind(
            binding_id=f"binding_{case_id}_control",
            pointer=f"/cases/{case_index}/named_control",
            rendered_fields=[
                "control_id",
                "mean_actual_entropy_reduction",
                "comparison_outcome",
                "independent_random_policy_experiment",
            ],
        )
        next_observation = dict(case.get("next_observation", {}))
        next_observation["source_binding_id"] = bind(
            binding_id=f"binding_{case_id}_next_observation",
            pointer=f"/cases/{case_index}/next_observation",
            rendered_fields=[
                "state",
                "action_id",
                "label",
                "rationale",
                "execution_authorized",
            ],
        )
        cases.append(
            {
                "case_id": case_id,
                "label": case.get("label"),
                "case_state": case.get("case_state"),
                "coverage_summary": coverage,
                "candidates": candidates,
                "ambiguity": ambiguity,
                "heldout_diagnostics": diagnostics,
                "acquisition_playback": acquisition,
                "named_control": control,
                "next_observation": next_observation,
                "playback_only": True,
                "synthetic": True,
            }
        )

    return {
        "schema_version": READ_MODEL_SCHEMA_VERSION,
        "read_model_id": "neural_atlas_reconstruction_playback_gallery_read_model_v1",
        "created_at": str(fixture.get("created_at")),
        "evidence_class": READ_MODEL_EVIDENCE_CLASS,
        "claim_classification": READ_MODEL_CLAIM_CLASSIFICATION,
        "authority_state": "PLAYBACK_ONLY",
        "scientific_claim_ready": False,
        "raw_payloads_included": False,
        "research_recomputation_performed": False,
        "live_acquisition_authorized": False,
        "contract_ref": {
            "contract_id": CONTRACT_SCHEMA_VERSION,
            "path": str(CONTRACT_PATH),
            "canonical_sha256": canonical_json_sha256(contract),
        },
        "source_fixture_ref": {
            "artifact_id": fixture_id,
            "canonical_sha256": fixture_digest,
            "evidence_class": fixture_evidence,
            "claim_classification": fixture_claim,
        },
        "subject_id": str(fixture.get("subject_id")),
        "observer_frame": observer_frame,
        "default_case_id": fixture.get("default_case_id"),
        "cases": cases,
        "source_bindings": source_bindings,
        "limitations": _string_list(fixture.get("limitations")),
    }


def validate_reconstruction_playback_read_model(
    read_model: dict[str, Any], *, contract: dict[str, Any], fixture: dict[str, Any]
) -> dict[str, Any]:
    errors: list[str] = []
    contract_validation = validate_reconstruction_playback_contract(contract)
    if not contract_validation["valid"]:
        errors.append("contract_invalid")
    fixed = {
        "schema_version": READ_MODEL_SCHEMA_VERSION,
        "evidence_class": READ_MODEL_EVIDENCE_CLASS,
        "claim_classification": READ_MODEL_CLAIM_CLASSIFICATION,
        "authority_state": "PLAYBACK_ONLY",
        "scientific_claim_ready": False,
        "raw_payloads_included": False,
        "research_recomputation_performed": False,
        "live_acquisition_authorized": False,
    }
    for field, expected in fixed.items():
        if read_model.get(field) != expected:
            errors.append(f"invalid_read_model_field:{field}")
    for field in _string_list(contract.get("required_top_level_fields")):
        if field not in read_model:
            errors.append(f"missing_top_level_field:{field}")

    contract_ref = read_model.get("contract_ref")
    if not isinstance(contract_ref, dict):
        errors.append("missing_contract_ref")
    else:
        if contract_ref.get("canonical_sha256") != canonical_json_sha256(contract):
            errors.append("contract_digest_mismatch")
        if contract_ref.get("path") != str(CONTRACT_PATH):
            errors.append("contract_path_mismatch")
    source_ref = read_model.get("source_fixture_ref")
    fixture_digest = canonical_json_sha256(fixture)
    if not isinstance(source_ref, dict):
        errors.append("missing_source_fixture_ref")
    else:
        if source_ref.get("canonical_sha256") != fixture_digest:
            errors.append("source_fixture_digest_mismatch")
        if source_ref.get("artifact_id") != fixture.get("fixture_id"):
            errors.append("source_fixture_identity_mismatch")

    frame = read_model.get("observer_frame")
    frame_input = fixture.get("observer_frame")
    if not isinstance(frame, dict) or not isinstance(frame_input, dict):
        errors.append("invalid_observer_frame")
        frame_id = ""
    else:
        frame_id = str(frame.get("observer_frame_id"))
        expected_frame = dict(frame_input)
        expected_frame["canonical_sha256"] = canonical_json_sha256(expected_frame)
        if frame != expected_frame:
            errors.append("observer_frame_drift")

    prohibited = set(_string_list(contract.get("prohibited_keys")))
    for path in _prohibited_key_paths(read_model, prohibited_keys=prohibited):
        errors.append(f"prohibited_raw_key:{path}")

    bindings = _dict_list(read_model.get("source_bindings"))
    binding_ids = [str(item.get("source_binding_id")) for item in bindings]
    for duplicate in _duplicates(binding_ids):
        errors.append(f"duplicate_source_binding:{duplicate}")
    binding_by_id = {
        str(item.get("source_binding_id")): item for item in bindings
    }
    required_binding_fields = _string_list(
        contract.get("required_source_binding_fields")
    )
    for binding in bindings:
        binding_id = str(binding.get("source_binding_id"))
        for field in _missing_fields(binding, required_binding_fields):
            errors.append(f"missing_binding_field:{binding_id}:{field}")
        if binding.get("canonical_sha256") != fixture_digest:
            errors.append(f"binding_digest_mismatch:{binding_id}")
        if binding.get("observer_frame_id") != frame_id:
            errors.append(f"binding_frame_mismatch:{binding_id}")
        if binding.get("split_role") != "SYNTHETIC_PLAYBACK":
            errors.append(f"binding_split_role_invalid:{binding_id}")
        pointer = binding.get("json_pointer")
        if not isinstance(pointer, str):
            errors.append(f"binding_pointer_invalid:{binding_id}")
        else:
            try:
                _resolve_pointer(fixture, pointer)
            except (ValueError, KeyError, IndexError):
                errors.append(f"binding_pointer_unresolved:{binding_id}")

    cases = _dict_list(read_model.get("cases"))
    case_ids = [str(case.get("case_id")) for case in cases]
    for duplicate in _duplicates(case_ids):
        errors.append(f"duplicate_case:{duplicate}")
    if read_model.get("default_case_id") not in case_ids:
        errors.append("default_case_missing")
    allowed_case_states = set(_string_list(contract.get("allowed_case_states")))
    allowed_candidate_states = set(
        _string_list(contract.get("allowed_candidate_states"))
    )
    allowed_metric_states = set(_string_list(contract.get("allowed_metric_states")))
    allowed_acquisition_states = set(
        _string_list(contract.get("allowed_acquisition_states"))
    )
    allowed_next_states = set(
        _string_list(contract.get("allowed_next_observation_states"))
    )
    negative_case_seen = False
    insufficient_case_seen = False
    all_item_bindings: set[str] = set()
    candidate_count = 0
    metric_count = 0
    for case in cases:
        case_id = str(case.get("case_id"))
        state = str(case.get("case_state"))
        if state not in allowed_case_states:
            errors.append(f"case_state_invalid:{case_id}")
        negative_case_seen |= state == "PLAYBACK_FAILED_CONTROL"
        insufficient_case_seen |= state == "PLAYBACK_INSUFFICIENT_EVIDENCE"
        if case.get("playback_only") is not True or case.get("synthetic") is not True:
            errors.append(f"case_boundary_invalid:{case_id}")

        coverage = case.get("coverage_summary")
        if not isinstance(coverage, dict):
            errors.append(f"coverage_missing:{case_id}")
        else:
            coverage_fraction = coverage.get("coverage_fraction")
            counts = [
                coverage.get("observed_patch_count"),
                coverage.get("heldout_patch_count"),
                coverage.get("masked_patch_count"),
            ]
            if not _number(coverage_fraction) or not 0 <= float(coverage_fraction) <= 1:
                errors.append(f"coverage_fraction_invalid:{case_id}")
            if not all(isinstance(value, int) and value >= 0 for value in counts):
                errors.append(f"coverage_counts_invalid:{case_id}")
            elif sum(counts) <= 0 or abs(counts[0] / sum(counts) - float(coverage_fraction)) > 1e-9:
                errors.append(f"coverage_fraction_drift:{case_id}")
            all_item_bindings.add(str(coverage.get("source_binding_id")))

        candidates = _dict_list(case.get("candidates"))
        candidate_count += len(candidates)
        candidate_ids = [str(item.get("candidate_id")) for item in candidates]
        for duplicate in _duplicates(candidate_ids):
            errors.append(f"duplicate_candidate:{case_id}:{duplicate}")
        scored = [item for item in candidates if item.get("candidate_state") != "UNSCORED"]
        ranks = [item.get("rank") for item in scored]
        if ranks and ranks != list(range(1, len(ranks) + 1)):
            errors.append(f"candidate_rank_sequence_invalid:{case_id}")
        previous_score: float | None = None
        for candidate in candidates:
            candidate_id = str(candidate.get("candidate_id"))
            candidate_state = str(candidate.get("candidate_state"))
            if candidate_state not in allowed_candidate_states:
                errors.append(f"candidate_state_invalid:{case_id}:{candidate_id}")
            if candidate.get("inferred_structure") is not True or candidate.get(
                "latent_truth"
            ) is not False:
                errors.append(f"candidate_claim_boundary_invalid:{case_id}:{candidate_id}")
            score = candidate.get("score")
            probability = candidate.get("posterior_probability")
            recall = candidate.get("heldout_patch_recall")
            if candidate_state == "UNSCORED":
                if any(value is not None for value in (candidate.get("rank"), score, probability, recall)):
                    errors.append(f"unscored_candidate_has_values:{case_id}:{candidate_id}")
            else:
                if not all(_number(value) for value in (score, probability, recall)):
                    errors.append(f"candidate_numeric_missing:{case_id}:{candidate_id}")
                elif not all(0 <= float(value) <= 1 for value in (score, probability, recall)):
                    errors.append(f"candidate_numeric_range_invalid:{case_id}:{candidate_id}")
                if _number(score):
                    if previous_score is not None and float(score) > previous_score:
                        errors.append(f"candidate_order_invalid:{case_id}")
                    previous_score = float(score)
            all_item_bindings.add(str(candidate.get("source_binding_id")))
        if scored:
            probabilities = [item.get("posterior_probability") for item in scored]
            if not all(_number(value) for value in probabilities) or abs(
                sum(float(value) for value in probabilities) - 1.0
            ) > 1e-9:
                errors.append(f"candidate_probability_sum_invalid:{case_id}")

        ambiguity = case.get("ambiguity")
        if not isinstance(ambiguity, dict):
            errors.append(f"ambiguity_missing:{case_id}")
        else:
            margin = ambiguity.get("score_margin")
            if state == "PLAYBACK_INSUFFICIENT_EVIDENCE":
                if any(
                    ambiguity.get(field) is not None
                    for field in (
                        "score_margin",
                        "candidate_entropy_before",
                        "candidate_entropy_after",
                    )
                ):
                    errors.append(f"insufficient_ambiguity_has_values:{case_id}")
            elif not _number(margin) or not 0 <= float(margin) <= 1:
                errors.append(f"ambiguity_margin_invalid:{case_id}")
            elif len(scored) >= 2 and _number(scored[0].get("score")) and _number(
                scored[1].get("score")
            ) and abs(
                float(margin)
                - (float(scored[0]["score"]) - float(scored[1]["score"]))
            ) > 1e-9:
                errors.append(f"ambiguity_margin_drift:{case_id}")
            all_item_bindings.add(str(ambiguity.get("source_binding_id")))

        metrics = _dict_list(case.get("heldout_diagnostics"))
        metric_count += len(metrics)
        for metric in metrics:
            metric_id = str(metric.get("metric_id"))
            metric_state = str(metric.get("metric_state"))
            if metric_state not in allowed_metric_states:
                errors.append(f"metric_state_invalid:{case_id}:{metric_id}")
            if metric_state == "NOT_OBSERVED" and metric.get("value") is not None:
                errors.append(f"not_observed_metric_has_value:{case_id}:{metric_id}")
            if metric_state != "NOT_OBSERVED" and not _number(metric.get("value")):
                errors.append(f"observed_metric_missing_value:{case_id}:{metric_id}")
            all_item_bindings.add(str(metric.get("source_binding_id")))

        acquisition = case.get("acquisition_playback")
        if not isinstance(acquisition, dict):
            errors.append(f"acquisition_missing:{case_id}")
        else:
            acquisition_state = str(acquisition.get("acquisition_state"))
            if acquisition_state not in allowed_acquisition_states:
                errors.append(f"acquisition_state_invalid:{case_id}")
            if acquisition.get("live_execution_authorized") is not False:
                errors.append(f"live_acquisition_authority_present:{case_id}")
            entropy_fields = (
                "prior_entropy",
                "expected_entropy_reduction",
                "actual_entropy_reduction",
                "posterior_entropy",
            )
            if acquisition_state == "UNAVAILABLE_INSUFFICIENT_EVIDENCE":
                if acquisition.get("action_id") is not None or any(
                    acquisition.get(field) is not None for field in entropy_fields
                ):
                    errors.append(f"unavailable_acquisition_has_values:{case_id}")
            elif not acquisition.get("action_id") or not all(
                _number(acquisition.get(field)) for field in entropy_fields
            ):
                errors.append(f"played_acquisition_incomplete:{case_id}")
            elif abs(
                float(acquisition["prior_entropy"])
                - float(acquisition["posterior_entropy"])
                - float(acquisition["actual_entropy_reduction"])
            ) > 1e-9:
                errors.append(f"acquisition_entropy_reduction_drift:{case_id}")
            all_item_bindings.add(str(acquisition.get("source_binding_id")))

        control = case.get("named_control")
        if not isinstance(control, dict):
            errors.append(f"named_control_missing:{case_id}")
        else:
            if control.get("control_id") != contract.get("allowed_control_id"):
                errors.append(f"named_control_invalid:{case_id}")
            if control.get("independent_random_policy_experiment") is not False:
                errors.append(f"control_claim_upgrade:{case_id}")
            if state == "PLAYBACK_INSUFFICIENT_EVIDENCE":
                if control.get("mean_actual_entropy_reduction") is not None:
                    errors.append(f"unavailable_control_has_value:{case_id}")
            elif not _number(control.get("mean_actual_entropy_reduction")):
                errors.append(f"control_value_missing:{case_id}")
            all_item_bindings.add(str(control.get("source_binding_id")))
        if isinstance(acquisition, dict) and isinstance(control, dict):
            actual_reduction = acquisition.get("actual_entropy_reduction")
            control_reduction = control.get("mean_actual_entropy_reduction")
            comparison = control.get("comparison_outcome")
            if _number(actual_reduction) and _number(control_reduction):
                if comparison == "ACTIVE_ABOVE_NAMED_CONTROL" and not (
                    float(actual_reduction) > float(control_reduction)
                ):
                    errors.append(f"control_comparison_drift:{case_id}")
                if comparison == "ACTIVE_BELOW_NAMED_CONTROL" and not (
                    float(actual_reduction) < float(control_reduction)
                ):
                    errors.append(f"control_comparison_drift:{case_id}")
            if state == "PLAYBACK_FAILED_CONTROL" and (
                acquisition.get("acquisition_state") != "PLAYED_BACK_BELOW_CONTROL"
                or comparison != "ACTIVE_BELOW_NAMED_CONTROL"
            ):
                errors.append(f"failed_control_case_coherence_invalid:{case_id}")
            if state == "PLAYBACK_INSUFFICIENT_EVIDENCE" and (
                acquisition.get("acquisition_state")
                != "UNAVAILABLE_INSUFFICIENT_EVIDENCE"
                or comparison != "NOT_COMPARABLE"
            ):
                errors.append(f"insufficient_case_coherence_invalid:{case_id}")

        next_observation = case.get("next_observation")
        if not isinstance(next_observation, dict):
            errors.append(f"next_observation_missing:{case_id}")
        else:
            if next_observation.get("state") not in allowed_next_states:
                errors.append(f"next_observation_state_invalid:{case_id}")
            if next_observation.get("execution_authorized") is not False:
                errors.append(f"next_observation_authority_present:{case_id}")
            if next_observation.get("state") == "UNAVAILABLE" and next_observation.get(
                "action_id"
            ) is not None:
                errors.append(f"unavailable_next_observation_has_action:{case_id}")
            all_item_bindings.add(str(next_observation.get("source_binding_id")))

    if not negative_case_seen:
        errors.append("negative_control_case_missing")
    if not insufficient_case_seen:
        errors.append("insufficient_evidence_case_missing")
    if all_item_bindings != set(binding_ids):
        errors.append("source_binding_coverage_mismatch")
    if read_model.get("limitations") != fixture.get("limitations"):
        errors.append("limitations_drift")
    try:
        expected = build_reconstruction_playback_read_model(
            fixture=fixture, contract=contract
        )
        if read_model != expected:
            errors.append("read_model_drift_from_fixture")
    except ValueError:
        errors.append("expected_read_model_build_failed")

    return {
        "schema_version": "sno.neural_atlas_reconstruction_playback_validation.v1",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "case_count": len(cases),
        "candidate_count": candidate_count,
        "heldout_metric_count": metric_count,
        "source_binding_count": len(bindings),
        "scientific_claim_ready": False,
        "live_acquisition_authorized": False,
    }


def _escape(value: Any) -> str:
    return "—" if value is None else html.escape(str(value))


def _number_text(value: Any, digits: int = 2) -> str:
    return "—" if not _number(value) else f"{float(value):.{digits}f}"


def _state_badge(value: Any) -> str:
    normalized = str(value).lower()
    return f'<span class="state state-{_escape(normalized)}">{_escape(value)}</span>'


def render_reconstruction_playback(read_model: dict[str, Any]) -> str:
    cases = _dict_list(read_model.get("cases"))
    options = "".join(
        f'<option value="{_escape(case.get("case_id"))}"'
        + (" selected" if case.get("case_id") == read_model.get("default_case_id") else "")
        + f'>{_escape(case.get("label"))} · {_escape(case.get("case_state"))}</option>'
        for case in cases
    )
    case_sections: list[str] = []
    for case in cases:
        case_id = str(case.get("case_id"))
        coverage = case.get("coverage_summary")
        coverage = coverage if isinstance(coverage, dict) else {}
        coverage_fraction = float(coverage.get("coverage_fraction", 0))
        candidates = _dict_list(case.get("candidates"))
        candidate_rows: list[str] = []
        candidate_table_rows: list[str] = []
        for candidate in candidates:
            score = candidate.get("score")
            width = 0 if score is None else max(1, round(float(score) * 100))
            rank = "—" if candidate.get("rank") is None else f"#{candidate.get('rank')}"
            candidate_rows.append(
                f'<button class="candidate-row inspectable" data-binding-id="{_escape(candidate.get("source_binding_id"))}">'
                f'<span class="rank">{rank}</span><span><strong>{_escape(candidate.get("label"))}</strong>'
                f'<small>inferred synthetic structure · ambiguity group {_escape(candidate.get("ambiguity_group"))}</small></span>'
                f'<span class="score-track"><i style="width:{width}%"></i></span><span class="score">{_number_text(score)}</span>'
                f'{_state_badge(candidate.get("candidate_state"))}</button>'
            )
            candidate_table_rows.append(
                f'<tr><th>{_escape(candidate.get("candidate_id"))}</th><td>{rank}</td><td>{_number_text(score)}</td>'
                f'<td>{_number_text(candidate.get("posterior_probability"))}</td><td>{_number_text(candidate.get("heldout_patch_recall"))}</td>'
                f'<td>{_escape(candidate.get("candidate_state"))}</td><td>true</td><td>false</td></tr>'
            )

        diagnostics = _dict_list(case.get("heldout_diagnostics"))
        metric_cards = "".join(
            f'<button class="metric-card inspectable" data-binding-id="{_escape(metric.get("source_binding_id"))}">'
            f'<span class="eyebrow">{_escape(metric.get("metric_id"))}</span><strong>{_number_text(metric.get("value"))}</strong>'
            f'{_state_badge(metric.get("metric_state"))}</button>'
            for metric in diagnostics
        )
        metric_table_rows = "".join(
            f'<tr><th>{_escape(metric.get("metric_id"))}</th><td>{_number_text(metric.get("value"))}</td><td>{_escape(metric.get("metric_state"))}</td></tr>'
            for metric in diagnostics
        )
        ambiguity = case.get("ambiguity")
        ambiguity = ambiguity if isinstance(ambiguity, dict) else {}
        acquisition = case.get("acquisition_playback")
        acquisition = acquisition if isinstance(acquisition, dict) else {}
        control = case.get("named_control")
        control = control if isinstance(control, dict) else {}
        next_observation = case.get("next_observation")
        next_observation = (
            next_observation if isinstance(next_observation, dict) else {}
        )
        actual = acquisition.get("actual_entropy_reduction")
        control_value = control.get("mean_actual_entropy_reduction")
        actual_width = 0 if actual is None else min(100, round(float(actual) * 100))
        control_width = (
            0 if control_value is None else min(100, round(float(control_value) * 100))
        )
        hidden = "" if case_id == read_model.get("default_case_id") else " hidden"
        case_sections.append(
            f'''<section class="case-view" data-case-id="{_escape(case_id)}"{hidden}>
<div class="case-head"><div><span class="eyebrow">SYNTHETIC CASE</span><h2>{_escape(case.get("label"))}</h2></div>{_state_badge(case.get("case_state"))}</div>
<section class="panel"><header><div><h3>Partial-geography coverage</h3><p>Aggregate patch counts only; observed, held-out, and masked remain distinct.</p></div></header><div class="coverage-grid"><button class="coverage-ring inspectable" data-binding-id="{_escape(coverage.get("source_binding_id"))}" style="--coverage:{coverage_fraction * 360:.3f}deg"><strong>{coverage_fraction:.0%}</strong><span>coverage</span></button><div class="patch-counts"><div><strong>{int(coverage.get("observed_patch_count",0))}</strong><span>observed</span></div><div><strong>{int(coverage.get("heldout_patch_count",0))}</strong><span>held-out</span></div><div><strong>{int(coverage.get("masked_patch_count",0))}</strong><span>masked</span></div></div><div class="coverage-notes"><span>{_escape(coverage.get("missingness_status"))}</span><span>{_escape(coverage.get("uncertainty_label"))}</span></div></div><details><summary>Table equivalent · partial-geography coverage</summary><table><thead><tr><th>Coverage</th><th>Observed</th><th>Held-out</th><th>Masked</th><th>Missingness</th><th>Uncertainty</th></tr></thead><tbody><tr><td>{coverage_fraction:.2f}</td><td>{int(coverage.get("observed_patch_count",0))}</td><td>{int(coverage.get("heldout_patch_count",0))}</td><td>{int(coverage.get("masked_patch_count",0))}</td><td>{_escape(coverage.get("missingness_status"))}</td><td>{_escape(coverage.get("uncertainty_label"))}</td></tr></tbody></table></details></section>
<section class="panel"><header><div><h3>Inferred candidate set</h3><p>Candidate geometry = inferred synthetic structure, never latent truth.</p></div><button class="ambiguity inspectable" data-binding-id="{_escape(ambiguity.get("source_binding_id"))}">margin {_number_text(ambiguity.get("score_margin"))} · {_escape(ambiguity.get("ambiguity_state"))}</button></header><div class="candidate-list">{''.join(candidate_rows)}</div><details><summary>Table equivalent · inferred candidates</summary><table><thead><tr><th>Candidate</th><th>Rank</th><th>Score</th><th>Posterior</th><th>Held-out recall</th><th>State</th><th>Inferred</th><th>Latent truth</th></tr></thead><tbody>{''.join(candidate_table_rows)}</tbody></table></details></section>
<section class="panel"><header><div><h3>Held-out diagnostic metrics</h3><p>Fixture diagnostics only; failures and not-observed values stay visible.</p></div></header><div class="metric-grid">{metric_cards}</div><details><summary>Table equivalent · held-out diagnostics</summary><table><thead><tr><th>Metric</th><th>Value</th><th>State</th></tr></thead><tbody>{metric_table_rows}</tbody></table></details></section>
<section class="panel"><header><div><h3>One-step acquisition playback</h3><p>A recorded synthetic step; no observation is acquired by this interface.</p></div>{_state_badge(acquisition.get("acquisition_state"))}</header><button class="playback-strip inspectable" data-binding-id="{_escape(acquisition.get("source_binding_id"))}"><span><small>PRIOR H</small><strong>{_number_text(acquisition.get("prior_entropy"))}</strong></span><b>→</b><span><small>ACTION</small><strong>{_escape(acquisition.get("action_id"))}</strong><em>{_escape(acquisition.get("label"))}</em></span><b>→</b><span><small>EXPECTED ΔH</small><strong>{_number_text(acquisition.get("expected_entropy_reduction"))}</strong></span><span><small>ACTUAL ΔH</small><strong>{_number_text(actual)}</strong></span><b>→</b><span><small>POSTERIOR H</small><strong>{_number_text(acquisition.get("posterior_entropy"))}</strong></span></button><details><summary>Table equivalent · acquisition playback</summary><table><tbody><tr><th>Action</th><td>{_escape(acquisition.get("action_id"))}</td><th>State</th><td>{_escape(acquisition.get("acquisition_state"))}</td></tr><tr><th>Expected ΔH</th><td>{_number_text(acquisition.get("expected_entropy_reduction"))}</td><th>Actual ΔH</th><td>{_number_text(actual)}</td></tr><tr><th>Outcome</th><td colspan="3">{_escape(acquisition.get("observed_outcome"))}</td></tr></tbody></table></details></section>
<section class="panel"><header><div><h3>Active choice versus named control</h3><p>The named control is the mean outcome over enumerated available actions, not an independent random-policy experiment.</p></div>{_state_badge(control.get("comparison_outcome"))}</header><div class="comparison"><button class="compare-row inspectable" data-binding-id="{_escape(acquisition.get("source_binding_id"))}"><span>Recorded active choice</span><i><b style="width:{actual_width}%"></b></i><strong>{_number_text(actual)}</strong></button><button class="compare-row inspectable" data-binding-id="{_escape(control.get("source_binding_id"))}"><span>Mean enumerated action outcome</span><i><b style="width:{control_width}%"></b></i><strong>{_number_text(control_value)}</strong></button></div><details><summary>Table equivalent · active choice and named control</summary><table><tbody><tr><th>Recorded active choice actual ΔH</th><td>{_number_text(actual)}</td></tr><tr><th>{_escape(control.get("control_id"))}</th><td>{_number_text(control_value)}</td></tr><tr><th>Independent random-policy experiment</th><td>false</td></tr><tr><th>Comparison</th><td>{_escape(control.get("comparison_outcome"))}</td></tr></tbody></table></details></section>
<section class="panel next-panel"><header><div><h3>Next-observation guidance</h3><p>Playback annotation only; it grants no acquisition authority.</p></div>{_state_badge(next_observation.get("state"))}</header><button class="next-card inspectable" data-binding-id="{_escape(next_observation.get("source_binding_id"))}"><strong>{_escape(next_observation.get("action_id"))} · {_escape(next_observation.get("label"))}</strong><span>{_escape(next_observation.get("rationale"))}</span><small>execution authorized: false</small></button><details><summary>Table equivalent · next-observation guidance</summary><table><tbody><tr><th>State</th><td>{_escape(next_observation.get("state"))}</td><th>Action</th><td>{_escape(next_observation.get("action_id"))}</td></tr><tr><th>Label</th><td colspan="3">{_escape(next_observation.get("label"))}</td></tr><tr><th>Rationale</th><td colspan="3">{_escape(next_observation.get("rationale"))}</td></tr><tr><th>Execution authorized</th><td colspan="3">false</td></tr></tbody></table></details></section>
</section>'''
        )

    model_json = json.dumps(read_model, sort_keys=True, separators=(",", ":"))
    safe_model_json = (
        model_json.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    )
    content = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'"><title>Neural Atlas — Synthetic Reconstruction Playback</title><style>
:root{{--bg:#071014;--panel:#0b171c;--panel2:#0e1d23;--line:#233840;--text:#dce8e8;--muted:#81979c;--cyan:#79d7d0;--amber:#d6ad61;--red:#d36f67;--violet:#9c8acb;--mono:ui-monospace,SFMono-Regular,Menlo,monospace;--sans:Inter,ui-sans-serif,system-ui,sans-serif}}*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);font:13px/1.45 var(--sans);min-width:1024px}}button,select{{font:inherit;color:inherit}}.shell{{display:grid;grid-template-columns:184px minmax(620px,1fr) 300px;min-height:100vh}}aside,.inspector{{background:#081216;border-right:1px solid var(--line);padding:18px}}.inspector{{border-right:0;border-left:1px solid var(--line);overflow-wrap:anywhere}}.brand{{font:700 12px var(--mono);letter-spacing:.12em;color:var(--cyan);margin-bottom:24px}}nav button{{width:100%;background:none;border:0;border-left:2px solid transparent;text-align:left;padding:10px 8px;margin:2px 0;color:var(--muted)}}nav button.active{{color:var(--text);border-left-color:var(--cyan);background:#102128}}nav small{{float:right;font:9px var(--mono);text-transform:uppercase}}main{{padding:18px;min-width:0}}.context{{display:flex;gap:8px;align-items:center;border-bottom:1px solid var(--line);padding-bottom:12px;margin-bottom:16px}}.chip,.state{{font:700 9px var(--mono);letter-spacing:.06em;text-transform:uppercase;border:1px solid var(--line);padding:3px 6px}}h1{{font-size:20px;margin:0}}h2{{font-size:16px;margin:0}}h3{{font-size:13px;margin:0}}p{{color:var(--muted)}}.instrument-head{{display:flex;justify-content:space-between;gap:16px;align-items:flex-end;margin-bottom:14px}}label{{display:grid;gap:4px;font:9px var(--mono);color:var(--muted)}}select{{min-width:310px;background:var(--panel2);border:1px solid var(--line);padding:8px}}.case-head{{display:flex;justify-content:space-between;align-items:center;margin:12px 0}}.panel{{background:var(--panel);border:1px solid var(--line);margin-bottom:12px}}.panel>header{{display:flex;justify-content:space-between;align-items:center;gap:12px;padding:11px 12px;border-bottom:1px solid var(--line)}}.panel>header p{{margin:3px 0 0}}.coverage-grid{{display:grid;grid-template-columns:140px 1fr 1.3fr;align-items:center;gap:16px;padding:14px}}.coverage-ring{{--coverage:0deg;width:110px;height:110px;border-radius:50%;border:0;background:conic-gradient(var(--cyan) var(--coverage),#1b2b31 0);position:relative;display:grid;place-content:center;cursor:pointer}}.coverage-ring:before{{content:"";position:absolute;inset:10px;border-radius:50%;background:var(--panel)}}.coverage-ring>*{{position:relative}}.coverage-ring strong{{font:700 21px var(--mono)}}.coverage-ring span{{font:9px var(--mono);color:var(--muted)}}.patch-counts{{display:grid;grid-template-columns:repeat(3,1fr);gap:7px}}.patch-counts div{{border:1px solid var(--line);padding:10px}}.patch-counts strong,.patch-counts span{{display:block}}.patch-counts strong{{font:18px var(--mono)}}.patch-counts span,.coverage-notes span{{font:9px var(--mono);color:var(--muted)}}.coverage-notes{{display:grid;gap:8px}}.coverage-notes span{{border-left:2px solid var(--amber);padding:6px 8px;background:var(--panel2)}}.candidate-list{{display:grid}}.candidate-row{{display:grid;grid-template-columns:42px 1.5fr 1fr 48px 170px;gap:10px;align-items:center;background:none;border:0;border-bottom:1px solid var(--line);padding:9px 12px;text-align:left;cursor:pointer}}.candidate-row small{{display:block;color:var(--muted);font:9px var(--mono)}}.rank,.score{{font:700 12px var(--mono)}}.score-track,.compare-row i{{height:7px;background:#1a2b31;display:block}}.score-track i,.compare-row i b{{height:100%;display:block;background:var(--cyan)}}.ambiguity{{background:var(--panel2);border:1px solid var(--line);padding:6px 8px;font:9px var(--mono);cursor:pointer}}.metric-grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;padding:10px}}.metric-card{{display:grid;gap:8px;text-align:left;background:var(--panel2);border:1px solid var(--line);padding:10px;cursor:pointer}}.metric-card strong{{font:18px var(--mono)}}.eyebrow{{font:9px var(--mono);color:var(--muted)}}.playback-strip{{width:100%;display:grid;grid-template-columns:90px 24px 1.4fr 24px 100px 100px 24px 100px;gap:8px;align-items:center;background:var(--panel2);border:0;padding:14px;text-align:left;cursor:pointer}}.playback-strip span{{display:grid;gap:3px}}.playback-strip small{{font:8px var(--mono);color:var(--muted)}}.playback-strip strong{{font:13px var(--mono)}}.playback-strip em{{font-size:10px;color:var(--muted)}}.comparison{{display:grid;gap:7px;padding:10px}}.compare-row{{display:grid;grid-template-columns:230px 1fr 50px;gap:10px;align-items:center;background:var(--panel2);border:1px solid var(--line);padding:9px;text-align:left;cursor:pointer}}.compare-row:nth-child(2) i b{{background:var(--violet)}}.next-card{{display:grid;gap:6px;width:100%;background:var(--panel2);border:0;padding:13px;text-align:left;cursor:pointer}}.next-card span,.next-card small{{color:var(--muted)}}.state-playback_pass,.state-inferred_lead,.state-valid_diagnostic,.state-played_back,.state-active_above_named_control{{color:var(--cyan);border-color:#356a67}}.state-playback_ambiguous,.state-ambiguous,.state-plausible,.state-recommended_in_playback{{color:var(--amber);border-color:#765e31}}.state-playback_failed_control,.state-failed_diagnostic,.state-played_back_below_control,.state-active_below_named_control{{color:var(--red);border-color:#713d38}}.state-playback_insufficient_evidence,.state-unscored,.state-not_observed,.state-unavailable,.state-unavailable_insufficient_evidence,.state-not_comparable{{color:var(--violet);border-color:#574b79}}details{{border-top:1px solid var(--line);padding:8px 10px}}summary{{cursor:pointer;font:10px var(--mono);color:var(--muted)}}table{{width:100%;border-collapse:collapse;margin-top:8px;font-size:11px}}th,td{{border:1px solid var(--line);padding:6px;text-align:left;vertical-align:top}}.inspectable:hover,.inspectable:focus{{outline:1px solid var(--cyan);outline-offset:-2px}}.inspector h2{{font-size:15px;margin-bottom:4px}}.inspector-grid{{display:grid;gap:0;margin-top:14px}}.inspector-grid div{{display:grid;grid-template-columns:90px 1fr;gap:8px;padding:8px 0;border-top:1px solid var(--line)}}.inspector-grid dt{{font:9px var(--mono);color:var(--muted)}}.inspector-grid dd{{margin:0;font:10px var(--mono)}}.limitations{{margin-top:16px;padding-top:8px;border-top:1px solid var(--line)}}.limitations li{{color:var(--muted);margin-bottom:8px}}footer{{border-top:1px solid var(--line);margin-top:14px;padding-top:8px}}[hidden]{{display:none!important}}@media(max-width:1100px){{.shell{{grid-template-columns:150px minmax(574px,1fr) 280px}}.coverage-grid{{grid-template-columns:120px 1fr}}.coverage-notes{{grid-column:1/-1}}.candidate-row{{grid-template-columns:36px 1.4fr 80px 40px 130px}}.playback-strip{{grid-template-columns:70px 18px 1fr 18px 78px 78px 18px 78px}}}}@media print{{body{{background:white;color:#111;min-width:0}}aside{{display:none}}.shell{{display:block}}main{{padding:0}}.panel,.candidate-row,.metric-card,.playback-strip,.compare-row,.next-card{{background:white;border-color:#999}}p,.eyebrow,.candidate-row small{{color:#333}}}}@media(prefers-reduced-motion:reduce){{*{{scroll-behavior:auto!important;transition:none!important}}}}
</style></head><body><div class="shell"><aside><div class="brand">HORIZON GEOMETRY LAB</div><nav aria-label="Neural Atlas instruments"><button>Overview <small>Increment 1</small></button><button>Frames <small>Live</small></button><button>Atlas <small>Live</small></button><button>Shadows <small>Live</small></button><button>Tomology <small>Live</small></button><button class="active">Reconstruction <small>Live</small></button></nav></aside><main><div class="context"><span class="chip">SYNTHETIC</span><span class="chip">PLAYBACK_ONLY</span><span class="chip">VIEW_ONLY</span><span class="chip">NO RAW PAYLOADS</span></div><div class="instrument-head"><div><span class="eyebrow">SYNTHETIC DIAGNOSTIC INSTRUMENT</span><h1>Synthetic Reconstruction Explorer</h1><p>Given a declared partial geography, which inferred candidates remain plausible?</p></div><label>PLAYBACK CASE<select id="case-select">{options}</select></label></div>{''.join(case_sections)}<footer><p><strong>No run button or execution endpoint.</strong> Candidate geometry = inferred synthetic structure, never latent truth. No live acquisition, optimization, steering, retry, or scientific claim promotion.</p></footer></main><aside class="inspector" aria-live="polite"><span class="eyebrow">SELECTED PLAYBACK MARK</span><h2>Evidence inspector</h2><p>Select coverage, a candidate, a diagnostic, the recorded acquisition, named control, or next-observation annotation.</p><dl class="inspector-grid"><div><dt>BINDING</dt><dd id="i-binding">—</dd></div><div><dt>ARTIFACT</dt><dd id="i-artifact">—</dd></div><div><dt>DIGEST</dt><dd id="i-digest">—</dd></div><div><dt>JSON POINTER</dt><dd id="i-pointer">—</dd></div><div><dt>OBSERVER FRAME</dt><dd id="i-frame">—</dd></div><div><dt>SPLIT ROLE</dt><dd id="i-split">—</dd></div><div><dt>EVIDENCE CLASS</dt><dd id="i-evidence">—</dd></div><div><dt>CLAIM CLASS</dt><dd id="i-claim">—</dd></div><div><dt>RENDERED FIELDS</dt><dd id="i-fields">—</dd></div></dl><ul class="limitations">{''.join(f'<li>{_escape(item)}</li>' for item in _string_list(read_model.get("limitations")))}</ul></aside></div><script type="application/json" id="read-model">{safe_model_json}</script><script>const model=JSON.parse(document.getElementById('read-model').textContent);const bindings=new Map(model.source_bindings.map(x=>[x.source_binding_id,x]));function inspect(id){{const b=bindings.get(id);if(!b)return;const fields={{'i-binding':b.source_binding_id,'i-artifact':b.artifact_id,'i-digest':b.canonical_sha256,'i-pointer':b.json_pointer,'i-frame':b.observer_frame_id,'i-split':b.split_role,'i-evidence':b.evidence_class,'i-claim':b.claim_classification,'i-fields':b.rendered_fields.join(', ')}};for(const [key,value] of Object.entries(fields))document.getElementById(key).textContent=value;}}document.querySelectorAll('.inspectable').forEach(x=>x.addEventListener('click',()=>inspect(x.dataset.bindingId)));document.getElementById('case-select').addEventListener('change',e=>{{document.querySelectorAll('.case-view').forEach(x=>x.hidden=x.dataset.caseId!==e.target.value);const selected=model.cases.find(x=>x.case_id===e.target.value);inspect(selected.coverage_summary.source_binding_id);}});const initial=model.cases.find(x=>x.case_id===model.default_case_id);inspect(initial.named_control.source_binding_id);</script></body></html>'''
    return content


def validate_reconstruction_playback_html(
    content: str,
    *,
    read_model: dict[str, Any],
    contract: dict[str, Any],
    fixture: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    model_validation = validate_reconstruction_playback_read_model(
        read_model, contract=contract, fixture=fixture
    )
    if not model_validation["valid"]:
        errors.append("read_model_invalid")
    if content != render_reconstruction_playback(read_model):
        errors.append("html_not_exact_regeneration")
    for required in REQUIRED_HTML_TEXT:
        if required not in content:
            errors.append(f"required_html_text_missing:{required}")
    lowered = content.lower()
    for token in PROHIBITED_HTML_SUBSTRINGS:
        if token in lowered:
            errors.append(f"prohibited_html_substring:{token}")
    for key in _string_list(contract.get("prohibited_keys")):
        if f'"{key.lower()}"' in lowered:
            errors.append(f"prohibited_raw_key_rendered:{key}")
    if re.search(r"<button[^>]*>\s*(run|execute|acquire)\b", lowered):
        errors.append("execution_button_rendered")
    return {
        "schema_version": "sno.neural_atlas_reconstruction_playback_html_validation.v1",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "browser_network_access_required": False,
        "scientific_claim_ready": False,
        "live_acquisition_authorized": False,
    }


def _validation_receipt(
    *,
    read_model: dict[str, Any],
    content: str,
    contract: dict[str, Any],
    fixture: dict[str, Any],
) -> dict[str, Any]:
    model_validation = validate_reconstruction_playback_read_model(
        read_model, contract=contract, fixture=fixture
    )
    html_validation = validate_reconstruction_playback_html(
        content,
        read_model=read_model,
        contract=contract,
        fixture=fixture,
    )
    return {
        "schema_version": "sno.neural_atlas_reconstruction_playback_package_validation.v1",
        "created_at": read_model.get("created_at"),
        "read_model_id": read_model.get("read_model_id"),
        "read_model_validation": model_validation,
        "html_validation": html_validation,
        "valid": bool(model_validation["valid"] and html_validation["valid"]),
        "scientific_claim_ready": False,
        "authority_state": "PLAYBACK_ONLY",
        "live_acquisition_authorized": False,
    }


def write_reconstruction_playback_package(
    *,
    repo_root: Path,
    output_dir: Path,
    read_model: dict[str, Any],
    contract: dict[str, Any],
    fixture: dict[str, Any],
) -> dict[str, Any]:
    assert_path_outside_repo(output_dir, repo_root)
    if output_dir.exists():
        if not output_dir.is_dir() or any(output_dir.iterdir()):
            raise ValueError("reconstruction output directory must be absent or empty")
    else:
        output_dir.mkdir(parents=True)
    content = render_reconstruction_playback(read_model)
    receipt = _validation_receipt(
        read_model=read_model,
        content=content,
        contract=contract,
        fixture=fixture,
    )
    if not receipt["valid"]:
        raise ValueError("refuse to write invalid reconstruction-playback package")
    model_path = output_dir / "reconstruction_playback_read_model.json"
    html_path = output_dir / "index.html"
    validation_path = output_dir / "validation.json"
    write_json_object(model_path, read_model)
    html_path.write_text(content)
    write_json_object(validation_path, receipt)
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "package_id": "neural_atlas_reconstruction_playback_package_v1",
        "created_at": read_model.get("created_at"),
        "read_model_id": read_model.get("read_model_id"),
        "authority_state": "PLAYBACK_ONLY",
        "scientific_claim_ready": False,
        "raw_payloads_included": False,
        "live_acquisition_authorized": False,
        "files": [
            {"role": "read_model", "path": model_path.name, "sha256": _file_sha256(model_path)},
            {"role": "html", "path": html_path.name, "sha256": _file_sha256(html_path)},
            {"role": "validation", "path": validation_path.name, "sha256": _file_sha256(validation_path)},
        ],
    }
    write_json_object(output_dir / "manifest.json", manifest)
    return manifest


def load_reconstruction_playback_package(
    *, report_dir: Path, contract: dict[str, Any], fixture: dict[str, Any]
) -> dict[str, Any]:
    if not report_dir.is_dir():
        raise ValueError("reconstruction-playback package directory is missing")
    names = {path.name for path in report_dir.iterdir()}
    if names != set(PACKAGE_FILE_SET):
        raise ValueError("reconstruction-playback package file set mismatch")
    for path in report_dir.iterdir():
        if path.is_symlink() or not path.is_file():
            raise ValueError("reconstruction-playback package contains unsafe paths")
    manifest = load_json_object(report_dir / "manifest.json")
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError("reconstruction-playback manifest schema mismatch")
    if (
        manifest.get("authority_state") != "PLAYBACK_ONLY"
        or manifest.get("scientific_claim_ready") is not False
        or manifest.get("raw_payloads_included") is not False
        or manifest.get("live_acquisition_authorized") is not False
    ):
        raise ValueError("reconstruction-playback manifest claim boundary drift")
    entries = _dict_list(manifest.get("files"))
    roles = [str(item.get("role")) for item in entries]
    paths = [str(item.get("path")) for item in entries]
    if len(entries) != 3 or set(roles) != {"read_model", "html", "validation"} or _duplicates(roles):
        raise ValueError("reconstruction-playback manifest role set mismatch")
    if set(paths) != set(PACKAGE_FILE_SET) - {"manifest.json"} or _duplicates(paths):
        raise ValueError("reconstruction-playback manifest path set mismatch")
    for entry in entries:
        path = report_dir / str(entry.get("path"))
        digest = entry.get("sha256")
        if not isinstance(digest, str) or not DIGEST_RE.fullmatch(digest):
            raise ValueError("reconstruction-playback manifest digest invalid")
        if _file_sha256(path) != digest:
            raise ValueError(f"reconstruction-playback digest mismatch: {path.name}")
    read_model = load_json_object(report_dir / "reconstruction_playback_read_model.json")
    content = (report_dir / "index.html").read_text()
    receipt = load_json_object(report_dir / "validation.json")
    expected_receipt = _validation_receipt(
        read_model=read_model,
        content=content,
        contract=contract,
        fixture=fixture,
    )
    if receipt != expected_receipt or not receipt.get("valid"):
        raise ValueError("reconstruction-playback validation receipt is stale or invalid")
    if manifest.get("created_at") != read_model.get("created_at") or manifest.get(
        "read_model_id"
    ) != read_model.get("read_model_id"):
        raise ValueError("reconstruction-playback package identity drift")
    return read_model
