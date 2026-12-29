from __future__ import annotations

import json
from pathlib import Path

import pytest

from neural_geometry.prompt_sets import load_prompt_set, prompt_set_path
from neural_geometry.prompt_sets import validate_prompt_set, validate_prompt_set_main, validate_prompt_sets


REPLICATION_CYCLIC_PROMPT_SET_PAIRS = [
    ("clock_hours_v0", "clock_hours_shuffled_labels_v0", 12, 36),
    ("compass_octants_v0", "compass_octants_shuffled_labels_v0", 8, 24),
    ("chromatic_notes_v0", "chromatic_notes_shuffled_labels_v0", 12, 36),
    ("mod10_residues_v0", "mod10_residues_shuffled_labels_v0", 10, 30),
]

ABLATION_CYCLIC_PROMPT_SET_PAIRS = [
    ("compass_octants_fullword_v0", "compass_octants_fullword_shuffled_labels_v0", 8, 24),
    ("chromatic_notes_symbolic_v0", "chromatic_notes_symbolic_shuffled_labels_v0", 12, 36),
    ("diatonic_notes_v0", "diatonic_notes_shuffled_labels_v0", 7, 21),
]


def cycle_edges_from_assignments(assignments: list[int]) -> set[tuple[int, int]]:
    position_by_cycle_index = {cycle_index: position for position, cycle_index in enumerate(assignments)}
    cycle_size = len(assignments)
    return {
        (
            min(position_by_cycle_index[index], position_by_cycle_index[(index + 1) % cycle_size]),
            max(position_by_cycle_index[index], position_by_cycle_index[(index + 1) % cycle_size]),
        )
        for index in range(cycle_size)
    }


def test_weekdays_prompt_set_loads_with_public_fixture_metadata() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "weekdays_v0")

    assert prompt_set.prompt_set_id == "weekdays_v0"
    assert prompt_set.evidence_class == "EXPLORATORY_FIXTURE"
    assert prompt_set.concept_family == "weekday_cyclic_order"
    assert prompt_set.ground_truth_topology == "S1"
    assert prompt_set.input_distribution == "fixed_public_weekday_sequence_prompts"
    assert prompt_set.default_token_position == "final_token"
    assert prompt_set.structure == {
        "type": "cycle",
        "cycle_size": 7,
        "index_field": "cycle_index",
        "label_field": "label",
        "distance": "cyclic_shortest_path",
    }
    assert prompt_set.labels == ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    assert prompt_set.cycle_indices == [0, 1, 2, 3, 4, 5, 6]
    assert len(prompt_set.prompt_ids) == 7
    assert len(prompt_set.prompt_texts) == 7
    assert len(set(prompt_set.prompt_ids)) == 7
    assert prompt_set.checksum


def test_validate_prompt_set_reports_machine_readable_contract() -> None:
    report = validate_prompt_set(Path.cwd(), "weekdays_v0")

    assert report["schema_version"] == "sno.prompt_set_validation.v0"
    assert report["prompt_set_id"] == "weekdays_v0"
    assert report["prompt_count"] == 7
    assert report["structure_type"] == "cycle"
    assert report["structure_unit_count"] == 7
    assert report["valid"] is True


def test_validate_prompt_sets_reports_collection() -> None:
    report = validate_prompt_sets(Path.cwd(), ["weekdays_v0", "letters_multitemplate_v0"])

    assert report["schema_version"] == "sno.prompt_set_collection_validation.v0"
    assert report["prompt_set_count"] == 2
    assert report["valid"] is True


def test_validate_prompt_set_cli_validates_all_prompt_sets(capsys) -> None:  # type: ignore[no-untyped-def]
    validate_prompt_set_main(["--all"])

    assert '"schema_version": "sno.prompt_set_collection_validation.v0"' in capsys.readouterr().out


def test_prompt_set_path_rejects_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="invalid prompt_set_id"):
        prompt_set_path(tmp_path, "../private")


def test_shuffled_weekdays_control_has_wrong_cycle_order() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "weekdays_shuffled_labels_v0")

    assert prompt_set.evidence_class == "EXPLORATORY_CONTROL_FIXTURE"
    assert prompt_set.cycle_indices == [0, 3, 1, 5, 2, 6, 4]
    assert sorted(prompt_set.cycle_indices or []) == list(range(7))


def test_weekday_identity_control_preserves_labels_and_removes_successor_relation() -> None:
    positive = load_prompt_set(Path.cwd(), "weekdays_v0")
    control = load_prompt_set(Path.cwd(), "weekdays_identity_control_v0")

    assert control.evidence_class == "EXPLORATORY_CONTROL_FIXTURE"
    assert control.concept_family == "weekday_cyclic_order_identity_control"
    assert control.ground_truth_topology == "S1_IDENTITY_CONTROL"
    assert control.labels == positive.labels
    assert control.cycle_indices == positive.cycle_indices
    assert all(" is " in text for text in control.prompt_texts)
    assert not any("comes before" in text for text in control.prompt_texts)


def test_weekday_line_order_control_reuses_prompts_with_line_observer_frame() -> None:
    positive = load_prompt_set(Path.cwd(), "weekdays_v0")
    control = load_prompt_set(Path.cwd(), "weekdays_line_order_control_v0")

    assert control.evidence_class == "EXPLORATORY_CONTROL_FIXTURE"
    assert control.ground_truth_topology == "I"
    assert control.structure and control.structure["type"] == "line"
    assert control.structure_indices == list(range(7))
    assert control.cycle_indices is None
    assert control.prompt_texts == positive.prompt_texts


def test_months_prompt_set_loads_cycle_metadata() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "months_v0")

    assert prompt_set.prompt_set_id == "months_v0"
    assert prompt_set.evidence_class == "EXPLORATORY_FIXTURE"
    assert prompt_set.concept_family == "month_cyclic_order"
    assert prompt_set.ground_truth_topology == "S1"
    assert prompt_set.structure == {
        "type": "cycle",
        "cycle_size": 12,
        "index_field": "cycle_index",
        "label_field": "label",
        "distance": "cyclic_shortest_path",
    }
    assert prompt_set.labels == [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ]
    assert prompt_set.cycle_indices == list(range(12))
    assert len(prompt_set.prompt_ids) == 12
    assert len(prompt_set.prompt_texts) == 12


def test_shuffled_months_control_has_wrong_cycle_order() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "months_shuffled_labels_v0")

    assert prompt_set.evidence_class == "EXPLORATORY_CONTROL_FIXTURE"
    assert prompt_set.concept_family == "month_cyclic_order_shuffled_control"
    assert prompt_set.cycle_indices == [0, 5, 2, 9, 4, 11, 1, 8, 3, 10, 6, 7]
    assert sorted(prompt_set.cycle_indices or []) == list(range(12))


@pytest.mark.parametrize(
    ("positive_id", "identity_id", "line_id", "cycle_size"),
    [
        ("weekdays_v0", "weekdays_identity_control_v0", "weekdays_line_order_control_v0", 7),
        ("months_v0", "months_identity_control_v0", "months_line_order_control_v0", 12),
    ],
)
def test_matched_counterfactual_cyclic_controls_load_with_expected_contracts(
    positive_id: str, identity_id: str, line_id: str, cycle_size: int
) -> None:
    positive = load_prompt_set(Path.cwd(), positive_id)
    identity = load_prompt_set(Path.cwd(), identity_id)
    line = load_prompt_set(Path.cwd(), line_id)

    assert identity.evidence_class == "EXPLORATORY_CONTROL_FIXTURE"
    assert identity.ground_truth_topology == "S1_IDENTITY_CONTROL"
    assert identity.structure and identity.structure["type"] == "cycle"
    assert identity.structure["cycle_size"] == cycle_size
    assert identity.cycle_indices == list(range(cycle_size))
    assert identity.labels == positive.labels
    assert identity.prompt_texts != positive.prompt_texts

    assert line.evidence_class == "EXPLORATORY_CONTROL_FIXTURE"
    assert line.ground_truth_topology == "I"
    assert line.structure and line.structure["type"] == "line"
    assert line.structure["line_size"] == cycle_size
    assert line.structure_indices == list(range(cycle_size))
    assert line.labels == positive.labels
    assert line.prompt_texts == positive.prompt_texts


def test_month_identity_control_preserves_labels_and_removes_successor_relation() -> None:
    positive = load_prompt_set(Path.cwd(), "months_v0")
    control = load_prompt_set(Path.cwd(), "months_identity_control_v0")

    assert control.evidence_class == "EXPLORATORY_CONTROL_FIXTURE"
    assert control.concept_family == "month_cyclic_order_identity_control"
    assert control.ground_truth_topology == "S1_IDENTITY_CONTROL"
    assert control.labels == positive.labels
    assert control.cycle_indices == positive.cycle_indices
    assert all(" is " in text for text in control.prompt_texts)
    assert not any("comes before" in text for text in control.prompt_texts)


def test_month_line_order_control_reuses_prompts_with_line_observer_frame() -> None:
    positive = load_prompt_set(Path.cwd(), "months_v0")
    control = load_prompt_set(Path.cwd(), "months_line_order_control_v0")

    assert control.evidence_class == "EXPLORATORY_CONTROL_FIXTURE"
    assert control.ground_truth_topology == "I"
    assert control.structure and control.structure["type"] == "line"
    assert control.structure_indices == list(range(12))
    assert control.cycle_indices is None
    assert control.prompt_texts == positive.prompt_texts


@pytest.mark.parametrize(
    ("positive_id", "control_id", "cycle_size", "prompt_count"), REPLICATION_CYCLIC_PROMPT_SET_PAIRS
)
def test_replication_cyclic_prompt_set_pairs_are_grouped_and_matched(
    positive_id: str, control_id: str, cycle_size: int, prompt_count: int
) -> None:
    positive = load_prompt_set(Path.cwd(), positive_id)
    control = load_prompt_set(Path.cwd(), control_id)

    assert positive.evidence_class == "EXPLORATORY_FIXTURE"
    assert control.evidence_class == "EXPLORATORY_CONTROL_FIXTURE"
    assert positive.ground_truth_topology == "S1"
    assert control.ground_truth_topology == "S1_SHUFFLED_CONTROL"
    assert positive.structure and positive.structure["type"] == "cycle"
    assert control.structure and control.structure["type"] == "cycle"
    assert positive.structure["cycle_size"] == cycle_size
    assert control.structure["cycle_size"] == cycle_size
    assert positive.aggregation == {
        "method": "mean_final_token_state",
        "group_field": "label",
        "unit_order": "structure_index",
    }
    assert control.aggregation == positive.aggregation
    assert len(positive.prompt_ids) == prompt_count
    assert len(control.prompt_ids) == prompt_count
    assert positive.structure_unit_indices == list(range(cycle_size))
    assert control.structure_unit_indices == list(range(cycle_size))
    assert positive.structure_indices == [index for index in range(cycle_size) for _ in range(3)]
    assert sorted(set(control.structure_indices or [])) == list(range(cycle_size))
    assert [text for text in positive.prompt_texts] == [text for text in control.prompt_texts]


@pytest.mark.parametrize(("positive_id", "control_id", "cycle_size", "prompt_count"), REPLICATION_CYCLIC_PROMPT_SET_PAIRS)
def test_replication_shuffled_controls_remove_natural_cycle_edges(
    positive_id: str, control_id: str, cycle_size: int, prompt_count: int
) -> None:
    del positive_id, prompt_count
    control = load_prompt_set(Path.cwd(), control_id)
    first_template_assignments = list((control.structure_indices or [])[::3])
    natural_edges = {tuple(sorted((index, (index + 1) % cycle_size))) for index in range(cycle_size)}
    shuffled_edges = cycle_edges_from_assignments(first_template_assignments)

    assert len(first_template_assignments) == cycle_size
    assert sorted(first_template_assignments) == list(range(cycle_size))
    assert natural_edges.isdisjoint(shuffled_edges)


@pytest.mark.parametrize(("positive_id", "control_id", "cycle_size", "prompt_count"), ABLATION_CYCLIC_PROMPT_SET_PAIRS)
def test_ablation_cyclic_prompt_set_pairs_are_grouped_and_matched(
    positive_id: str, control_id: str, cycle_size: int, prompt_count: int
) -> None:
    positive = load_prompt_set(Path.cwd(), positive_id)
    control = load_prompt_set(Path.cwd(), control_id)

    assert positive.evidence_class == "EXPLORATORY_FIXTURE"
    assert control.evidence_class == "EXPLORATORY_CONTROL_FIXTURE"
    assert positive.ground_truth_topology == "S1"
    assert control.ground_truth_topology == "S1_SHUFFLED_CONTROL"
    assert positive.structure and positive.structure["cycle_size"] == cycle_size
    assert control.structure and control.structure["cycle_size"] == cycle_size
    assert positive.aggregation == {
        "method": "mean_final_token_state",
        "group_field": "label",
        "unit_order": "structure_index",
    }
    assert control.aggregation == positive.aggregation
    assert len(positive.prompt_ids) == prompt_count
    assert len(control.prompt_ids) == prompt_count
    assert positive.structure_indices == [index for index in range(cycle_size) for _ in range(3)]
    assert sorted(set(control.structure_indices or [])) == list(range(cycle_size))
    assert positive.prompt_texts == control.prompt_texts


@pytest.mark.parametrize(("positive_id", "control_id", "cycle_size", "prompt_count"), ABLATION_CYCLIC_PROMPT_SET_PAIRS)
def test_ablation_shuffled_controls_remove_natural_cycle_edges(
    positive_id: str, control_id: str, cycle_size: int, prompt_count: int
) -> None:
    del positive_id, prompt_count
    control = load_prompt_set(Path.cwd(), control_id)
    first_template_assignments = list((control.structure_indices or [])[::3])
    natural_edges = {tuple(sorted((index, (index + 1) % cycle_size))) for index in range(cycle_size)}
    shuffled_edges = cycle_edges_from_assignments(first_template_assignments)

    assert len(first_template_assignments) == cycle_size
    assert sorted(first_template_assignments) == list(range(cycle_size))
    assert natural_edges.isdisjoint(shuffled_edges)


def test_compass_fullword_ablation_removes_abbreviation_label_surface() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "compass_octants_fullword_v0")

    assert prompt_set.structure_unit_labels == [
        "north",
        "northeast",
        "east",
        "southeast",
        "south",
        "southwest",
        "west",
        "northwest",
    ]
    assert all(label.lower() == label for label in prompt_set.structure_unit_labels or [])
    assert not any(label.isupper() for label in prompt_set.structure_unit_labels or [])


def test_chromatic_symbolic_ablation_uses_symbolic_sharp_surface() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "chromatic_notes_symbolic_v0")

    assert prompt_set.structure_unit_labels == ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    assert any("C#" in text for text in prompt_set.prompt_texts)
    assert not any(" sharp" in text for text in prompt_set.prompt_texts)


def test_diatonic_ablation_uses_natural_note_subset() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "diatonic_notes_v0")

    assert prompt_set.structure_unit_labels == ["C", "D", "E", "F", "G", "A", "B"]
    assert prompt_set.structure and prompt_set.structure["cycle_size"] == 7
    assert not any("#" in label for label in prompt_set.structure_unit_labels or [])


def test_mod10_addition_prompt_set_loads_operation_metadata() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "mod10_addition_v0")

    assert prompt_set.operation is not None
    assert prompt_set.operation["type"] == "modular_addition"
    assert prompt_set.operation["modulus"] == 10
    assert prompt_set.operation["candidate_fourier_periods"] == [2, 5, 10]
    assert prompt_set.structure_unit_labels == [str(index) for index in range(10)]
    assert prompt_set.structure_unit_indices == list(range(10))
    assert [record["expected_result_index"] for record in prompt_set.prompt_records] == list(range(10))


def test_mod10_addition_shuffled_control_preserves_prompts_and_breaks_cycle_edges() -> None:
    positive = load_prompt_set(Path.cwd(), "mod10_addition_v0")
    control = load_prompt_set(Path.cwd(), "mod10_addition_shuffled_labels_v0")
    natural_edges = {tuple(sorted((index, (index + 1) % 10))) for index in range(10)}
    shuffled_edges = cycle_edges_from_assignments(control.structure_indices or [])

    assert control.evidence_class == "EXPLORATORY_CONTROL_FIXTURE"
    assert positive.operation is not None
    assert control.operation is not None
    assert control.operation == positive.operation | {"manifold_role": "computational_diagnostic_control", "interpretation": control.operation["interpretation"]}
    assert positive.prompt_texts == control.prompt_texts
    assert positive.structure_indices == list(range(10))
    assert sorted(control.structure_indices or []) == list(range(10))
    assert natural_edges.isdisjoint(shuffled_edges)


def test_months_offset_addition_prompt_set_loads_non_decimal_operation_metadata() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "months_offset_addition_v0")

    assert prompt_set.operation is not None
    assert prompt_set.operation["type"] == "cyclic_offset_addition"
    assert prompt_set.operation["modulus"] == 12
    assert prompt_set.operation["candidate_fourier_periods"] == [2, 5, 10]
    assert prompt_set.structure_unit_labels == [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ]
    assert prompt_set.structure_unit_indices == list(range(12))
    assert [record["expected_result_index"] for record in prompt_set.prompt_records] == list(range(12))


def test_months_offset_addition_shuffled_control_preserves_prompts_and_breaks_cycle_edges() -> None:
    positive = load_prompt_set(Path.cwd(), "months_offset_addition_v0")
    control = load_prompt_set(Path.cwd(), "months_offset_addition_shuffled_labels_v0")
    natural_edges = {tuple(sorted((index, (index + 1) % 12))) for index in range(12)}
    shuffled_edges = cycle_edges_from_assignments(control.structure_indices or [])

    assert control.evidence_class == "EXPLORATORY_CONTROL_FIXTURE"
    assert positive.prompt_texts == control.prompt_texts
    assert positive.structure_indices == list(range(12))
    assert sorted(control.structure_indices or []) == list(range(12))
    assert natural_edges.isdisjoint(shuffled_edges)


def test_months_offset_addition_multitemplate_pair_preserves_prompts_and_breaks_cycle_edges() -> None:
    positive = load_prompt_set(Path.cwd(), "months_offset_addition_multitemplate_v0")
    control = load_prompt_set(Path.cwd(), "months_offset_addition_multitemplate_shuffled_labels_v0")
    natural_edges = {tuple(sorted((index, (index + 1) % 12))) for index in range(12)}
    first_template_assignments = list((control.structure_indices or [])[::4])
    shuffled_edges = cycle_edges_from_assignments(first_template_assignments)

    assert positive.operation is not None
    assert positive.operation["type"] == "cyclic_offset_addition"
    assert positive.operation["modulus"] == 12
    assert positive.operation["candidate_fourier_periods"] == [2, 3, 4, 6, 10, 12]
    assert positive.aggregation == {
        "method": "mean_final_token_state",
        "group_field": "label",
        "unit_order": "structure_index",
    }
    assert control.evidence_class == "EXPLORATORY_CONTROL_FIXTURE"
    assert positive.prompt_texts == control.prompt_texts
    assert len(positive.prompt_ids) == 48
    assert len(control.prompt_ids) == 48
    assert positive.structure_indices == [index for index in range(12) for _ in range(4)]
    assert sorted(first_template_assignments) == list(range(12))
    assert natural_edges.isdisjoint(shuffled_edges)
    assert all("1 months" not in text for text in positive.prompt_texts)
    assert [record["expected_result_index"] for record in positive.prompt_records[::4]] == list(range(12))


def test_months_offset_addition_multitemplate_answered_pair_marks_answer_visible_identity_probe() -> None:
    positive = load_prompt_set(Path.cwd(), "months_offset_addition_multitemplate_answered_v0")
    control = load_prompt_set(Path.cwd(), "months_offset_addition_multitemplate_answered_shuffled_labels_v0")
    natural_edges = {tuple(sorted((index, (index + 1) % 12))) for index in range(12)}
    first_template_assignments = list((control.structure_indices or [])[::4])
    shuffled_edges = cycle_edges_from_assignments(first_template_assignments)

    assert positive.evidence_class == "EXPLORATORY_FIXTURE"
    assert control.evidence_class == "EXPLORATORY_CONTROL_FIXTURE"
    assert positive.operation is not None
    assert positive.operation["manifold_role"] == "answer_visible_result_identity_geometry_positive_control"
    assert positive.prompt_texts == control.prompt_texts
    assert len(positive.prompt_ids) == 48
    assert len(control.prompt_ids) == 48
    assert positive.structure_indices == [index for index in range(12) for _ in range(4)]
    assert sorted(first_template_assignments) == list(range(12))
    assert natural_edges.isdisjoint(shuffled_edges)
    assert all(record["text"].endswith(f" {record['expected_label']}") for record in positive.prompt_records)
    assert any("not hidden computation" in limitation for limitation in positive.limitations)


def test_months_offset_addition_multitemplate_choices_pair_preserves_prompts_and_breaks_cycle_edges() -> None:
    positive = load_prompt_set(Path.cwd(), "months_offset_addition_multitemplate_choices_v0")
    control = load_prompt_set(Path.cwd(), "months_offset_addition_multitemplate_choices_shuffled_labels_v0")
    natural_edges = {tuple(sorted((index, (index + 1) % 12))) for index in range(12)}
    first_template_assignments = list((control.structure_indices or [])[::4])
    shuffled_edges = cycle_edges_from_assignments(first_template_assignments)

    assert positive.evidence_class == "EXPLORATORY_FIXTURE"
    assert control.evidence_class == "EXPLORATORY_CONTROL_FIXTURE"
    assert positive.operation is not None
    assert positive.operation["manifold_role"] == "answer_choice_behavior_conditioned_computation_diagnostic"
    assert positive.prompt_texts == control.prompt_texts
    assert len(positive.prompt_ids) == 48
    assert len(control.prompt_ids) == 48
    assert positive.structure_indices == [index for index in range(12) for _ in range(4)]
    assert sorted(first_template_assignments) == list(range(12))
    assert natural_edges.isdisjoint(shuffled_edges)
    assert all("Choices: January" in text for text in positive.prompt_texts)
    assert all("Answer with only the month name" in text for text in positive.prompt_texts)
    assert not any(record["text"].endswith(f" {record['expected_label']}") for record in positive.prompt_records)
    assert any("answer choices expose" in limitation for limitation in positive.limitations)


def test_letters_prompt_set_loads_line_metadata() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "letters_v0")

    assert prompt_set.prompt_set_id == "letters_v0"
    assert prompt_set.evidence_class == "EXPLORATORY_FIXTURE"
    assert prompt_set.concept_family == "letter_interval_order"
    assert prompt_set.ground_truth_topology == "I"
    assert prompt_set.structure == {
        "type": "line",
        "line_size": 12,
        "index_field": "line_index",
        "label_field": "label",
        "distance": "line_shortest_path",
    }
    assert prompt_set.labels == ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"]
    assert prompt_set.structure_indices == list(range(12))
    assert prompt_set.cycle_indices is None
    assert len(prompt_set.prompt_ids) == 12


def test_shuffled_letters_control_has_wrong_line_order() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "letters_shuffled_labels_v0")

    assert prompt_set.evidence_class == "EXPLORATORY_CONTROL_FIXTURE"
    assert prompt_set.concept_family == "letter_interval_order_shuffled_control"
    assert prompt_set.structure_indices == [0, 5, 2, 9, 4, 11, 1, 8, 3, 10, 6, 7]
    assert sorted(prompt_set.structure_indices or []) == list(range(12))


def test_letters_multitemplate_prompt_set_loads_grouped_line_metadata() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "letters_multitemplate_v0")

    assert prompt_set.prompt_set_id == "letters_multitemplate_v0"
    assert prompt_set.aggregation == {
        "method": "mean_final_token_state",
        "group_field": "label",
        "unit_order": "structure_index",
    }
    assert len(prompt_set.prompt_ids) == 48
    assert prompt_set.structure_indices == [index for index in range(12) for _ in range(4)]
    assert prompt_set.structure_unit_ids == [f"label_{letter}" for letter in "ABCDEFGHIJKL"]
    assert prompt_set.structure_unit_labels == list("ABCDEFGHIJKL")
    assert prompt_set.structure_unit_indices == list(range(12))
    assert prompt_set.cycle_indices is None


def test_letters_multitemplate_control_uses_shuffled_grouped_line_metadata() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "letters_multitemplate_shuffled_labels_v0")

    assert prompt_set.evidence_class == "EXPLORATORY_CONTROL_FIXTURE"
    assert prompt_set.structure_indices == [index for index in [0, 5, 2, 9, 4, 11, 1, 8, 3, 10, 6, 7] for _ in range(4)]
    assert prompt_set.structure_unit_indices == list(range(12))
    assert prompt_set.structure_unit_labels == ["A", "G", "C", "I", "E", "B", "K", "L", "H", "D", "J", "F"]


def test_duplicate_structure_indices_still_require_grouped_aggregation(tmp_path: Path) -> None:
    fixture_dir = tmp_path / "protocols" / "prompt_sets"
    fixture_dir.mkdir(parents=True)
    payload = {
        "schema_version": "sno.prompt_set.v0",
        "prompt_set_id": "duplicate_line_v0",
        "evidence_class": "EXPLORATORY_FIXTURE",
        "concept_family": "test_duplicate_line",
        "ground_truth_topology": "I",
        "input_distribution": "test",
        "default_token_position": "final_token",
        "structure": {
            "type": "line",
            "line_size": 2,
            "index_field": "line_index",
            "label_field": "label",
            "distance": "line_shortest_path",
        },
        "prompts": [
            {"prompt_id": "a_1", "label": "A", "line_index": 0, "text": "Letter A"},
            {"prompt_id": "a_2", "label": "A", "line_index": 0, "text": "Again A"},
        ],
    }
    (fixture_dir / "duplicate_line_v0.json").write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="duplicate line_index"):
        load_prompt_set(tmp_path, "duplicate_line_v0")


def test_structured_prompt_set_must_cover_every_index(tmp_path: Path) -> None:
    fixture_dir = tmp_path / "protocols" / "prompt_sets"
    fixture_dir.mkdir(parents=True)
    payload = {
        "schema_version": "sno.prompt_set.v0",
        "prompt_set_id": "missing_index_v0",
        "evidence_class": "EXPLORATORY_FIXTURE",
        "concept_family": "test_missing_index_line",
        "ground_truth_topology": "I",
        "input_distribution": "test",
        "default_token_position": "final_token",
        "structure": {
            "type": "line",
            "line_size": 3,
            "index_field": "line_index",
            "label_field": "label",
            "distance": "line_shortest_path",
        },
        "prompts": [
            {"prompt_id": "a", "label": "A", "line_index": 0, "text": "Letter A"},
            {"prompt_id": "c", "label": "C", "line_index": 2, "text": "Letter C"},
        ],
    }
    (fixture_dir / "missing_index_v0.json").write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="must cover every line_index"):
        load_prompt_set(tmp_path, "missing_index_v0")


def test_prompt_set_rejects_activation_payload_fields(tmp_path: Path) -> None:
    fixture_dir = tmp_path / "protocols" / "prompt_sets"
    fixture_dir.mkdir(parents=True)
    payload = {
        "schema_version": "sno.prompt_set.v0",
        "prompt_set_id": "activation_payload_v0",
        "evidence_class": "EXPLORATORY_FIXTURE",
        "concept_family": "test_payload",
        "ground_truth_topology": "I",
        "input_distribution": "test",
        "default_token_position": "final_token",
        "prompts": [
            {"prompt_id": "a", "text": "Letter A", "hidden_states": [0.1, 0.2]},
        ],
    }
    (fixture_dir / "activation_payload_v0.json").write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="must not embed activation"):
        load_prompt_set(tmp_path, "activation_payload_v0")


def test_grouped_prompt_set_requires_structure_index_order(tmp_path: Path) -> None:
    fixture_dir = tmp_path / "protocols" / "prompt_sets"
    fixture_dir.mkdir(parents=True)
    payload = {
        "schema_version": "sno.prompt_set.v0",
        "prompt_set_id": "bad_group_order_v0",
        "evidence_class": "EXPLORATORY_FIXTURE",
        "concept_family": "test_group_order",
        "ground_truth_topology": "I",
        "input_distribution": "test",
        "default_token_position": "final_token",
        "structure": {
            "type": "line",
            "line_size": 2,
            "index_field": "line_index",
            "label_field": "label",
            "distance": "line_shortest_path",
            "aggregation": {
                "method": "mean_final_token_state",
                "group_field": "label",
                "unit_order": "prompt_order",
            },
        },
        "prompts": [
            {"prompt_id": "a_1", "label": "A", "line_index": 0, "text": "Letter A"},
            {"prompt_id": "b_1", "label": "B", "line_index": 1, "text": "Letter B"},
        ],
    }
    (fixture_dir / "bad_group_order_v0.json").write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="unit_order must be structure_index"):
        load_prompt_set(tmp_path, "bad_group_order_v0")
