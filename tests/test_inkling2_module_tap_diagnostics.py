from __future__ import annotations

import copy
import json
import math
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from neural_geometry.artifact_io import canonical_json_sha256
from neural_geometry.inkling2_model_catalog import build_inkling2_model_catalog
from neural_geometry.inkling2_module_tap_diagnostics import (
    CLAIM_UPGRADE,
    CROSS_TAP_IDENTITY_EXCLUDED_VISITS,
    DIAGNOSTIC_ONLY,
    DIAGNOSTICS_SCHEMA_VERSION,
    GATE_EFFECT,
    IDENTICAL_PRELUDE_VISIT_INDICES,
    LIMITATIONS,
    LOOP_CORE_LAYERS,
    LOOP_TRANSITION_PAIRS,
    SUB_BLOCK_TRANSITIONS,
    TAP_IDS,
    VECTOR_DISTANCE,
    build_module_tap_diagnostics,
    main,
    validate_module_tap_diagnostics,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = (
    REPO_ROOT
    / "protocols/measurement_contracts"
    / "neural_geometry_inkling2_mini_execution_protocol_v2.json"
)
METRIC_NAMES = (
    "PSE_v1",
    "Spearman_fidelity",
    "LGD_v1",
    "neighbor_edge_recall",
)
SUB_BLOCK_TRANSITION_IDS = [item[0] for item in SUB_BLOCK_TRANSITIONS]
LOOP_VISIT_COUNT = 48
VISIT_COUNT = 49
GROUP_COUNT = 26


def _schedule_key(visit_index: int) -> int:
    """Keep the identical-prelude visits (and their successors) shared."""
    if visit_index in (6, 18, 30):
        return 6
    if visit_index in (7, 19, 31):
        return 7
    return visit_index


def _loop_pass(visit_index: int) -> int:
    if 6 <= visit_index <= 41:
        return (visit_index - 6) // 12
    return 0


def _entry_vector(group_index: int, visit_index: int) -> list[float]:
    key = _schedule_key(visit_index)
    group = float(group_index + 1)
    return [
        0.01 * key + 0.05 * group,
        -0.02 * key + 0.10 * group,
        0.15 + 0.002 * group * (key + 1),
        -0.20 - 0.001 * key + 0.003 * group,
    ]


def _post_attention_vector(group_index: int, visit_index: int) -> list[float]:
    entry = _entry_vector(group_index, visit_index)
    key = _schedule_key(visit_index)
    pass_term = (
        0.0
        if visit_index in IDENTICAL_PRELUDE_VISIT_INDICES
        else 0.01 * _loop_pass(visit_index)
    )
    return [
        entry[0] + 0.25 + 0.001 * key + pass_term,
        entry[1] - 0.125,
        entry[2] + 0.0625,
        entry[3] - 0.03125,
    ]


def _post_mlp_vector(group_index: int, visit_index: int) -> list[float]:
    if visit_index in (17, 29):
        # Loop-reset boundaries: the next visit resets to the prelude state,
        # so the layer output is tracked separately from the next entry.
        entry = _entry_vector(group_index, visit_index)
        pass_index = _loop_pass(visit_index)
        return [
            entry[0] + 0.30 + 0.01 * pass_index,
            entry[1] + 0.05,
            entry[2] - 0.02,
            entry[3] + 0.01,
        ]
    # The layer output is the next visit's entry state by construction.
    return _entry_vector(group_index, visit_index + 1)


def _load_roster() -> list[dict[str, Any]]:
    protocol = json.loads(PROTOCOL_PATH.read_text())
    roster = protocol["prompt_roster"]
    assert isinstance(roster, list)
    assert len(roster) == GROUP_COUNT
    assert len({entry["group_id"] for entry in roster}) == GROUP_COUNT
    return roster


def _build_row(roster_entry: dict[str, Any], group_index: int) -> dict[str, Any]:
    taps: dict[str, Any] = {}
    for tap_id in TAP_IDS:
        vectors: dict[str, list[float] | None] = {}
        statuses: dict[str, str] = {}
        for visit_index in range(VISIT_COUNT):
            if tap_id == "visit_entry":
                if group_index == 1 and visit_index == 30:
                    statuses[str(visit_index)] = "ABSTAIN_IDENTICAL_UNIT_STATES"
                    vectors[str(visit_index)] = None
                else:
                    statuses[str(visit_index)] = "MEASURED_VECTOR"
                    vectors[str(visit_index)] = _entry_vector(
                        group_index, visit_index
                    )
            elif tap_id == "post_attention":
                if visit_index == VISIT_COUNT - 1:
                    statuses[str(visit_index)] = "NOT_APPLICABLE_FINAL_READOUT"
                    vectors[str(visit_index)] = None
                elif group_index == 0 and visit_index == 10:
                    statuses[str(visit_index)] = "ABSTAIN_CONSTANT_DISTANCE_RANKS"
                    vectors[str(visit_index)] = None
                else:
                    statuses[str(visit_index)] = "MEASURED_VECTOR"
                    vectors[str(visit_index)] = _post_attention_vector(
                        group_index, visit_index
                    )
            else:
                if visit_index == VISIT_COUNT - 1:
                    statuses[str(visit_index)] = "NOT_APPLICABLE_FINAL_READOUT"
                    vectors[str(visit_index)] = None
                else:
                    statuses[str(visit_index)] = "MEASURED_VECTOR"
                    vectors[str(visit_index)] = _post_mlp_vector(
                        group_index, visit_index
                    )
        measured_count = sum(
            1 for status in statuses.values() if status == "MEASURED_VECTOR"
        )
        abstained_count = sum(
            1 for status in statuses.values() if status.startswith("ABSTAIN")
        )
        not_applicable_count = sum(
            1
            for status in statuses.values()
            if status == "NOT_APPLICABLE_FINAL_READOUT"
        )
        observed_visit_indices = (
            list(range(VISIT_COUNT))
            if tap_id == "visit_entry"
            else list(range(LOOP_VISIT_COUNT))
        )
        taps[tap_id] = {
            "observed_visit_indices": observed_visit_indices,
            "vectors": vectors,
            "vector_status": statuses,
            "scale_fit": {str(v): 1.0 for v in observed_visit_indices},
            "measured_count": measured_count,
            "abstained_count": abstained_count,
            "not_applicable_count": not_applicable_count,
        }
    unit_count = int(roster_entry["unit_count"])
    return {
        "schema_version": "sno.inkling2_module_tap_capture_vectors.v1",
        "group_id": roster_entry["group_id"],
        "prompt_set_id": roster_entry["prompt_set_id"],
        "role": roster_entry["role"],
        "is_negative_control": roster_entry["is_negative_control"],
        "family_component_id": roster_entry["family_component_id"],
        "prompt_count": roster_entry["prompt_count"],
        "unit_count": unit_count,
        "active_token_count": int(roster_entry["prompt_count"]) * 3,
        "pair_count": unit_count * (unit_count - 1) // 2,
        "prompt_set_sha256": roster_entry["prompt_set_sha256"],
        "prompt_sequence_sha256": roster_entry["prompt_sequence_sha256"],
        "taps": taps,
        "measured_vector_count": sum(
            tap["measured_count"] for tap in taps.values()
        ),
        "abstained_vector_count": sum(
            tap["abstained_count"] for tap in taps.values()
        ),
        "not_applicable_count": sum(
            tap["not_applicable_count"] for tap in taps.values()
        ),
    }


def _build_tap_package() -> dict[str, Any]:
    roster = _load_roster()
    rows = [
        _build_row(entry, index) for index, entry in enumerate(roster)
    ]
    return {
        "schema_version": "sno.inkling2_module_tap_capture_ingestion.v1",
        "valid": True,
        "package_dir": "/tmp/inkling2-module-tap-capture",
        "package_id": "inkling2-module-tap-capture-test",
        "one_shot_run_id": (
            "pythia410m-inkling2-mini-module-tap-capture-20261227-v1"
        ),
        "protocol_id": (
            "neural_geometry_inkling2_module_tap_capture_protocol_v1"
        ),
        "protocol_canonical_sha256": (
            "e98a7b777cc6ad0a586d1774232630502d4165d10c3ed77bca96b1b11a43c95a"
        ),
        "payloads": {
            "plan": {},
            "rows": rows,
            "summary": {},
            "manifest": {},
        },
        "files": {},
    }


def _diagnostics() -> dict[str, Any]:
    return build_module_tap_diagnostics(
        tap_package=_build_tap_package(),
        catalog=build_inkling2_model_catalog(),
    )


def test_builds_complete_diagnostic_structure_and_controls() -> None:
    tap_package = _build_tap_package()
    catalog = build_inkling2_model_catalog()
    diagnostics = build_module_tap_diagnostics(
        tap_package=tap_package, catalog=catalog
    )

    assert diagnostics["schema_version"] == DIAGNOSTICS_SCHEMA_VERSION
    assert diagnostics["diagnostic_only"] is True
    assert diagnostics["claim_upgrade"] is False
    assert diagnostics["gate_effect"] == "none"
    assert (
        diagnostics["computed_from"]
        == "module_tap_capture_package_stored_formal_v1_vectors"
    )
    assert diagnostics["metric_names"] == list(METRIC_NAMES)
    assert diagnostics["vector_distance"] == VECTOR_DISTANCE
    assert diagnostics["source_package_id"] == tap_package["package_id"]
    assert diagnostics["source_one_shot_run_id"] == tap_package["one_shot_run_id"]
    assert diagnostics["source_protocol_id"] == tap_package["protocol_id"]
    assert diagnostics["source_binding_id"] == "binding_module_tap_diagnostics"
    assert diagnostics["group_count"] == GROUP_COUNT
    assert diagnostics["visit_state_count"] == VISIT_COUNT
    assert diagnostics["tap_ids"] == list(TAP_IDS)
    assert diagnostics["tap_visit_count_per_group"] == 145

    # Sub-block transitions: 48 visits x 3 transitions.
    subblock = diagnostics["subblock_transitions"]
    assert len(subblock) == 48
    assert [entry["visit_index"] for entry in subblock] == list(range(48))
    assert subblock[0]["attention_kind"] == "sliding_window"
    assert subblock[5]["attention_kind"] == "full_attention"
    assert subblock[47]["layer_index"] == 23
    assert subblock[47]["attention_kind"] == "full_attention"
    for visit_index, entry in enumerate(subblock):
        assert entry["visit_index"] == visit_index
        assert len(entry["transitions"]) == 3
        assert [t["transition_id"] for t in entry["transitions"]] == (
            SUB_BLOCK_TRANSITION_IDS
        )
        for transition in entry["transitions"]:
            assert transition["status"] == "MEASURED"
            assert transition["group_count"] == GROUP_COUNT
            assert (
                transition["usable_group_count"]
                + transition["excluded_group_count"]
                == GROUP_COUNT
            )
            assert transition["mean_vector_rmse"] > 0.0
            assert transition["zero_delta"] is False
            assert set(transition["per_metric_mean_absolute_delta"]) == set(
                METRIC_NAMES
            )
            assert set(transition["per_metric_max_absolute_delta"]) == set(
                METRIC_NAMES
            )
    # The single abstained post-attention cell excludes one group for the
    # transitions that touch post_attention at visit 10.
    visit_10 = subblock[10]["transitions"]
    assert visit_10[0]["usable_group_count"] == GROUP_COUNT - 1
    assert visit_10[0]["excluded_group_count"] == 1
    assert visit_10[1]["usable_group_count"] == GROUP_COUNT - 1
    assert visit_10[1]["excluded_group_count"] == 1
    assert visit_10[2]["usable_group_count"] == GROUP_COUNT
    # The single abstained visit-entry cell excludes one group at visit 30.
    visit_30 = subblock[30]["transitions"]
    assert visit_30[0]["usable_group_count"] == GROUP_COUNT - 1
    assert visit_30[1]["usable_group_count"] == GROUP_COUNT
    assert visit_30[2]["usable_group_count"] == GROUP_COUNT - 1

    # Loop-pass transitions: 12 loop-core layers x 3 taps x 3 pass pairs.
    loop_entries = diagnostics["loop_pass_transitions"]
    assert len(loop_entries) == 12
    assert [entry["layer_index"] for entry in loop_entries] == list(LOOP_CORE_LAYERS)
    for position, entry in enumerate(loop_entries):
        layer_index = LOOP_CORE_LAYERS[position]
        assert entry["layer_index"] == layer_index
        assert entry["visit_by_pass"] == {
            "0": layer_index,
            "1": layer_index + 12,
            "2": layer_index + 24,
        }
        assert set(entry["taps"]) == set(TAP_IDS)
        for tap_id in TAP_IDS:
            transitions = entry["taps"][tap_id]
            assert len(transitions) == 3
            for transition, (from_pass, to_pass) in zip(
                transitions, LOOP_TRANSITION_PAIRS
            ):
                assert transition["from_pass"] == from_pass
                assert transition["to_pass"] == to_pass
                assert transition["from_visit"] == layer_index + 12 * from_pass
                assert transition["to_visit"] == layer_index + 12 * to_pass
                assert transition["status"] == "MEASURED"
                assert transition["group_count"] == GROUP_COUNT
    # Layer 6 visits (6, 18, 30) are the identical prelude state, so their
    # loop-pass transitions are exactly zero.
    for tap_id in TAP_IDS:
        for transition in loop_entries[0]["taps"][tap_id]:
            assert transition["zero_delta"] is True
            assert transition["max_vector_rmse"] == 0.0
    # Layer 7 shares its prelude-derived entry state across passes; its
    # post-attention and post-MLP states are pass-specific.
    for transition in loop_entries[1]["taps"]["visit_entry"]:
        assert transition["zero_delta"] is True
    for tap_id in ("post_attention", "post_mlp"):
        for transition in loop_entries[1]["taps"][tap_id]:
            assert transition["zero_delta"] is False
            assert transition["max_vector_rmse"] > 0.0
    # Layers 8..17 are pass-specific for all three taps.
    for entry in loop_entries[2:]:
        for tap_id in TAP_IDS:
            for transition in entry["taps"][tap_id]:
                assert transition["zero_delta"] is False
                assert transition["max_vector_rmse"] > 0.0

    # Identical-prelude invariance control.
    prelude = diagnostics["identical_prelude_check"]
    assert set(prelude) == set(TAP_IDS)
    for tap_id in TAP_IDS:
        entry = prelude[tap_id]
        assert entry["status"] == "MEASURED"
        assert entry["visit_indices"] == list(IDENTICAL_PRELUDE_VISIT_INDICES)
        assert entry["max_absolute_difference"] == 0.0
        assert entry["identical"] is True
        assert entry["note"] == (
            "Visits 6, 18, and 30 capture the identical prelude state by "
            "construction; this is an observer invariance control."
        )
    assert prelude["visit_entry"]["group_count"] == GROUP_COUNT - 1
    assert prelude["visit_entry"]["excluded_group_count"] == 1
    assert prelude["post_attention"]["group_count"] == GROUP_COUNT
    assert prelude["post_mlp"]["group_count"] == GROUP_COUNT

    # Cross-tap identity: post_mlp(v) == visit_entry(v + 1).
    cross = diagnostics["cross_tap_identity_check"]
    assert cross["status"] == "MEASURED"
    assert cross["excluded_visit_indices"] == list(
        CROSS_TAP_IDENTITY_EXCLUDED_VISITS
    )
    assert cross["compared_visit_count"] == 45
    assert cross["group_count"] == GROUP_COUNT
    assert len(cross["per_visit"]) == 45
    assert cross["max_absolute_difference"] == 0.0
    assert cross["identical"] is True
    expected_pairs = [
        (visit, visit + 1)
        for visit in range(48)
        if visit not in CROSS_TAP_IDENTITY_EXCLUDED_VISITS
    ]
    assert [
        (item["from_visit"], item["to_visit"]) for item in cross["per_visit"]
    ] == expected_pairs
    for item in cross["per_visit"]:
        assert item["usable_group_count"] == GROUP_COUNT
        assert item["max_absolute_difference"] == 0.0
        assert item["identical"] is True

    # Attention-kind summary computed dynamically from the catalog.
    attention = diagnostics["attention_kind_summary"]
    assert [entry["attention_kind"] for entry in attention] == [
        "sliding_window",
        "full_attention",
    ]
    sliding, full = attention
    assert sliding["visit_count"] == 40
    assert len(sliding["visit_indices"]) == 40
    assert len(sliding["layer_indices"]) == 20
    assert full["visit_count"] == 8
    assert full["visit_indices"] == [5, 11, 17, 23, 29, 35, 41, 47]
    assert full["layer_indices"] == [5, 11, 17, 23]
    for entry in attention:
        assert entry["attention_transition_mean_rmse"] > 0.0
        assert entry["mlp_transition_mean_rmse"] > 0.0
        assert entry["whole_layer_transition_mean_rmse"] > 0.0
    # Attention-kind summary averages per-transition mean RMSE over visits.
    expected_full_attention = float(
        np.mean(
            [
                subblock[visit]["transitions"][0]["mean_vector_rmse"]
                for visit in full["visit_indices"]
            ]
        )
    )
    assert math.isclose(
        full["attention_transition_mean_rmse"],
        expected_full_attention,
        rel_tol=0.0,
        abs_tol=1e-15,
    )

    # Counts.
    counts = diagnostics["counts"]
    assert counts["tap_count"] == 3
    assert counts["group_count"] == 26
    assert counts["visit_state_count"] == 49
    assert counts["tap_visit_count_per_group"] == 145
    assert counts["measured_vector_count"] == 3768
    assert counts["abstained_vector_count"] == 2
    assert counts["not_applicable_count"] == 52
    assert counts["subblock_visit_count"] == 48
    assert counts["subblock_transition_count"] == 144
    assert counts["loop_pass_layer_count"] == 12
    assert counts["identical_prelude_identical_by_tap"] == {
        "visit_entry": True,
        "post_attention": True,
        "post_mlp": True,
    }
    assert counts["cross_tap_identity_identical"] is True

    # Limitations.
    assert diagnostics["limitations"] == LIMITATIONS
    assert len(diagnostics["limitations"]) >= 4

    # Constants / claim posture.
    assert DIAGNOSTIC_ONLY is True
    assert CLAIM_UPGRADE is False
    assert GATE_EFFECT == "none"

    # Deterministic rebuild.
    rebuilt = build_module_tap_diagnostics(
        tap_package=tap_package, catalog=catalog
    )
    assert canonical_json_sha256(diagnostics) == canonical_json_sha256(rebuilt)


def test_transition_rmse_and_per_metric_deltas_match_manual_computation() -> None:
    tap_package = _build_tap_package()
    catalog = build_inkling2_model_catalog()
    diagnostics = build_module_tap_diagnostics(
        tap_package=tap_package, catalog=catalog
    )
    rows = sorted(
        tap_package["payloads"]["rows"], key=lambda row: row["group_id"]
    )
    visit = 0
    entry = diagnostics["subblock_transitions"][visit]["transitions"][0]
    assert entry["transition_id"] == "visit_entry_to_post_attention"

    expected_rmse: list[float] = []
    expected_abs: list[list[float]] = []
    for row in rows:
        from_vector = row["taps"]["visit_entry"]["vectors"][str(visit)]
        to_vector = row["taps"]["post_attention"]["vectors"][str(visit)]
        delta = np.asarray(to_vector, dtype=np.float64) - np.asarray(
            from_vector, dtype=np.float64
        )
        expected_rmse.append(float(np.sqrt(np.mean(delta**2))))
        expected_abs.append([abs(float(value)) for value in delta])

    assert entry["group_vector_rmse"] == expected_rmse
    assert entry["usable_group_count"] == len(expected_rmse) == GROUP_COUNT
    assert entry["mean_vector_rmse"] == float(np.mean(expected_rmse))
    assert entry["max_vector_rmse"] == float(np.max(expected_rmse))
    abs_array = np.asarray(expected_abs, dtype=np.float64)
    for index, name in enumerate(METRIC_NAMES):
        assert entry["per_metric_mean_absolute_delta"][name] == float(
            abs_array[:, index].mean()
        )
        assert entry["per_metric_max_absolute_delta"][name] == float(
            abs_array[:, index].max()
        )


def test_validation_accepts_built_diagnostics_and_rejects_tampering() -> None:
    tap_package = _build_tap_package()
    catalog = build_inkling2_model_catalog()
    diagnostics = build_module_tap_diagnostics(
        tap_package=tap_package, catalog=catalog
    )

    report = validate_module_tap_diagnostics(
        diagnostics, tap_package=tap_package, catalog=catalog
    )
    assert report == {
        "schema_version": "sno.inkling2_module_tap_diagnostics_validation.v1",
        "valid": True,
        "errors": [],
        "subblock_visit_count": 48,
        "loop_pass_layer_count": 12,
        "claim_upgrade": False,
        "diagnostic_only": True,
    }

    # Tampered numeric value.
    tampered = copy.deepcopy(diagnostics)
    tampered["subblock_transitions"][0]["transitions"][0][
        "mean_vector_rmse"
    ] += 1.0
    report = validate_module_tap_diagnostics(
        tampered, tap_package=tap_package, catalog=catalog
    )
    assert report["valid"] is False
    assert report["errors"]
    assert "diagnostics_canonical_digest_mismatch" in report["errors"]

    # Tampered claim posture.
    tampered = copy.deepcopy(diagnostics)
    tampered["claim_upgrade"] = True
    report = validate_module_tap_diagnostics(
        tampered, tap_package=tap_package, catalog=catalog
    )
    assert report["valid"] is False
    assert "invalid_field:claim_upgrade" in report["errors"]

    # Tampered cross-tap identity.
    tampered = copy.deepcopy(diagnostics)
    tampered["cross_tap_identity_check"]["max_absolute_difference"] = 0.5
    report = validate_module_tap_diagnostics(
        tampered, tap_package=tap_package, catalog=catalog
    )
    assert report["valid"] is False

    # Non-finite value.
    tampered = copy.deepcopy(diagnostics)
    tampered["subblock_transitions"][0]["transitions"][0][
        "max_vector_rmse"
    ] = float("nan")
    report = validate_module_tap_diagnostics(
        tampered, tap_package=tap_package, catalog=catalog
    )
    assert report["valid"] is False
    assert any(
        error.startswith("non_finite_value:") for error in report["errors"]
    )

    # Missing required section.
    tampered = copy.deepcopy(diagnostics)
    del tampered["attention_kind_summary"]
    report = validate_module_tap_diagnostics(
        tampered, tap_package=tap_package, catalog=catalog
    )
    assert report["valid"] is False
    assert "invalid_attention_kind_summary" in report["errors"]

    # Rows in reverse order still regenerate identically (sorted by group_id).
    reordered = copy.deepcopy(tap_package)
    reordered["payloads"]["rows"].reverse()
    diagnostics_from_reordered = build_module_tap_diagnostics(
        tap_package=reordered, catalog=catalog
    )
    assert canonical_json_sha256(diagnostics_from_reordered) == (
        canonical_json_sha256(diagnostics)
    )


def test_builder_rejects_malformed_inputs() -> None:
    tap_package = _build_tap_package()
    catalog = build_inkling2_model_catalog()

    bad = copy.deepcopy(tap_package)
    bad["valid"] = False
    with pytest.raises(ValueError):
        build_module_tap_diagnostics(tap_package=bad, catalog=catalog)

    bad = copy.deepcopy(tap_package)
    bad["payloads"]["rows"] = bad["payloads"]["rows"][:-1]
    with pytest.raises(ValueError):
        build_module_tap_diagnostics(tap_package=bad, catalog=catalog)

    bad = copy.deepcopy(tap_package)
    del bad["payloads"]["rows"][0]["taps"]["post_mlp"]
    with pytest.raises(ValueError):
        build_module_tap_diagnostics(tap_package=bad, catalog=catalog)

    bad = copy.deepcopy(tap_package)
    bad["payloads"]["rows"][0]["taps"]["post_mlp"]["vectors"]["0"] = None
    with pytest.raises(ValueError):
        build_module_tap_diagnostics(tap_package=bad, catalog=catalog)

    bad_catalog = copy.deepcopy(catalog)
    bad_catalog["visits"] = bad_catalog["visits"][:-1]
    with pytest.raises(ValueError):
        build_module_tap_diagnostics(
            tap_package=tap_package, catalog=bad_catalog
        )

    bad_catalog = copy.deepcopy(catalog)
    bad_catalog["layers"] = bad_catalog["layers"][:-1]
    with pytest.raises(ValueError):
        build_module_tap_diagnostics(
            tap_package=tap_package, catalog=bad_catalog
        )

    with pytest.raises(ValueError):
        build_module_tap_diagnostics(
            tap_package=tap_package, catalog="not-a-catalog"  # type: ignore[arg-type]
        )


def _install_fake_capture(monkeypatch: pytest.MonkeyPatch, package: dict[str, Any]):
    fake_module = types.ModuleType(
        "neural_geometry.inkling2_module_tap_capture"
    )
    calls: dict[str, Any] = {}

    def load_inkling2_module_tap_package(*, package_dir: Path, repo_root: Path):
        calls["package_dir"] = package_dir
        calls["repo_root"] = repo_root
        return package

    fake_module.load_inkling2_module_tap_package = (  # type: ignore[attr-defined]
        load_inkling2_module_tap_package
    )
    monkeypatch.setitem(
        sys.modules, "neural_geometry.inkling2_module_tap_capture", fake_module
    )
    return calls


def test_main_prints_valid_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tap_package = _build_tap_package()
    calls = _install_fake_capture(monkeypatch, tap_package)
    package_dir = tmp_path / "tap-package"
    package_dir.mkdir()

    exit_code = main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "--package-dir",
            str(package_dir),
        ]
    )
    assert exit_code == 0
    assert calls["package_dir"] == package_dir.resolve()
    assert calls["repo_root"] == REPO_ROOT.resolve()

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    expected = build_module_tap_diagnostics(
        tap_package=tap_package, catalog=build_inkling2_model_catalog()
    )
    assert payload == expected
    assert payload["schema_version"] == DIAGNOSTICS_SCHEMA_VERSION
    assert payload["diagnostic_only"] is True
    assert payload["claim_upgrade"] is False


def test_main_writes_output_outside_repo_and_refuses_inside_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tap_package = _build_tap_package()
    _install_fake_capture(monkeypatch, tap_package)
    package_dir = tmp_path / "tap-package"
    package_dir.mkdir()
    output_path = tmp_path / "diagnostics.json"

    exit_code = main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "--package-dir",
            str(package_dir),
            "--output",
            str(output_path),
        ]
    )
    assert exit_code == 0
    assert output_path.exists()
    payload = json.loads(output_path.read_text())
    expected = build_module_tap_diagnostics(
        tap_package=tap_package, catalog=build_inkling2_model_catalog()
    )
    assert payload == expected
    assert capsys.readouterr().out == ""

    inside_repo = REPO_ROOT / "should-not-be-written-module-tap-diagnostics.json"
    with pytest.raises(RuntimeError):
        main(
            [
                "--repo-root",
                str(REPO_ROOT),
                "--package-dir",
                str(package_dir),
                "--output",
                str(inside_repo),
            ]
        )
    assert not inside_repo.exists()
