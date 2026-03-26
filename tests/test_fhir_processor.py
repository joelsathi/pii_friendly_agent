"""Tests for agent/fhir_processor.py — FHIR JSON → filtered Markdown."""

import json
import textwrap
from unittest.mock import patch

import pytest
from agent.fhir_processor import FHIRProcessor


# ── helpers ───────────────────────────────────────────────────────────────────

def _make_patient(extra: dict | None = None) -> dict:
    p = {
        "resourceType": "Patient",
        "id": "pat-001",
        "name": [{"family": "Doe", "given": ["John"]}],
        "birthDate": "1980-05-15",
        "gender": "male",
        "active": True,
        "telecom": [{"system": "phone", "value": "555-1234"}],
        "address": [{"city": "Boston", "state": "MA"}],
    }
    if extra:
        p.update(extra)
    return p


def _make_observation() -> dict:
    return {
        "resourceType": "Observation",
        "id": "obs-001",
        "status": "final",
        "code": {
            "coding": [{"system": "http://loinc.org", "code": "8867-4", "display": "Heart rate"}]
        },
        "valueQuantity": {"value": 72, "unit": "/min"},
        "effectiveDateTime": "2024-01-15T10:30:00Z",
        "subject": {"reference": "Patient/pat-001"},
    }


def _make_bundle(resources: list[dict]) -> dict:
    return {
        "resourceType": "Bundle",
        "type": "searchset",
        "total": len(resources),
        "entry": [{"resource": r} for r in resources],
    }


# ── fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def processor_with_config(tmp_path) -> FHIRProcessor:
    """Processor with an include config for Patient (id, name, birthDate, gender)."""
    cfg = textwrap.dedent("""\
        resources:
          Patient:
            mode: include
            fields:
              - id
              - name
              - birthDate
              - gender
          Observation:
            mode: include
            fields:
              - id
              - status
              - code
              - valueQuantity
              - effectiveDateTime
    """)
    cfg_file = tmp_path / "fhir_config.yaml"
    cfg_file.write_text(cfg)
    return FHIRProcessor(config_path=str(cfg_file))


@pytest.fixture
def processor_no_config(tmp_path) -> FHIRProcessor:
    """Processor with an empty config — all fields pass through."""
    cfg_file = tmp_path / "fhir_config.yaml"
    cfg_file.write_text("resources: {}\n")
    return FHIRProcessor(config_path=str(cfg_file))


@pytest.fixture
def processor_exclude(tmp_path) -> FHIRProcessor:
    """Processor that excludes telecom and address from Patient."""
    cfg = textwrap.dedent("""\
        resources:
          Patient:
            mode: exclude
            fields:
              - telecom
              - address
              - photo
    """)
    cfg_file = tmp_path / "fhir_config.yaml"
    cfg_file.write_text(cfg)
    return FHIRProcessor(config_path=str(cfg_file))


# ── field filtering: include mode ─────────────────────────────────────────────

class TestIncludeMode:
    def test_only_configured_fields_present(self, processor_with_config: FHIRProcessor):
        md = processor_with_config.process(json.dumps(_make_patient()))
        assert "birthDate" in md
        assert "gender" in md
        # telecom and address must be filtered out
        assert "telecom" not in md
        assert "address" not in md

    def test_resource_type_and_id_always_present(self, processor_with_config: FHIRProcessor):
        md = processor_with_config.process(json.dumps(_make_patient()))
        assert "Patient" in md
        assert "pat-001" in md

    def test_observation_filtering(self, processor_with_config: FHIRProcessor):
        md = processor_with_config.process(json.dumps(_make_observation()))
        assert "obs-001" in md
        assert "Heart rate" in md
        assert "72" in md
        # subject not in config → should be absent
        assert "subject" not in md


# ── field filtering: exclude mode ────────────────────────────────────────────

class TestExcludeMode:
    def test_excluded_fields_absent(self, processor_exclude: FHIRProcessor):
        md = processor_exclude.process(json.dumps(_make_patient()))
        assert "telecom" not in md
        assert "address" not in md

    def test_non_excluded_fields_present(self, processor_exclude: FHIRProcessor):
        md = processor_exclude.process(json.dumps(_make_patient()))
        assert "birthDate" in md
        assert "gender" in md


# ── no config — pass-through ──────────────────────────────────────────────────

class TestNoConfig:
    def test_all_fields_present(self, processor_no_config: FHIRProcessor):
        md = processor_no_config.process(json.dumps(_make_patient()))
        assert "telecom" in md
        assert "address" in md
        assert "birthDate" in md


# ── input formats ─────────────────────────────────────────────────────────────

class TestInputFormats:
    def test_json_string(self, processor_with_config: FHIRProcessor):
        md = processor_with_config.process(json.dumps(_make_patient()))
        assert "Patient" in md

    def test_list_of_text_content_dicts(self, processor_with_config: FHIRProcessor):
        payload = [{"type": "text", "text": json.dumps(_make_patient())}]
        md = processor_with_config.process(payload)
        assert "Patient" in md

    def test_object_with_text_attr(self, processor_with_config: FHIRProcessor):
        class TextBlock:
            text = json.dumps(_make_patient())

        md = processor_with_config.process(TextBlock())
        assert "Patient" in md

    def test_non_json_string_passthrough(self, processor_with_config: FHIRProcessor):
        md = processor_with_config.process("plain error message")
        assert "plain error message" in md

    def test_none_returns_placeholder(self, processor_with_config: FHIRProcessor):
        md = processor_with_config.process(None)
        assert "No data" in md or md == "*No data returned.*"


# ── bundle ────────────────────────────────────────────────────────────────────

class TestBundle:
    def test_bundle_header(self, processor_with_config: FHIRProcessor):
        bundle = _make_bundle([_make_patient(), _make_observation()])
        md = processor_with_config.process(json.dumps(bundle))
        assert "Bundle" in md
        assert "2" in md  # 2 results

    def test_bundle_resources_filtered(self, processor_with_config: FHIRProcessor):
        bundle = _make_bundle([_make_patient()])
        md = processor_with_config.process(json.dumps(bundle))
        assert "telecom" not in md
        assert "birthDate" in md

    def test_empty_bundle(self, processor_with_config: FHIRProcessor):
        bundle = {"resourceType": "Bundle", "type": "searchset", "total": 0, "entry": []}
        md = processor_with_config.process(json.dumps(bundle))
        assert "0" in md or "No entries" in md


# ── OperationOutcome ──────────────────────────────────────────────────────────

class TestOperationOutcome:
    def test_outcome_rendered(self, processor_with_config: FHIRProcessor):
        outcome = {
            "resourceType": "OperationOutcome",
            "issue": [
                {
                    "severity": "error",
                    "code": "not-found",
                    "details": {"text": "Patient not found"},
                }
            ],
        }
        md = processor_with_config.process(json.dumps(outcome))
        assert "OperationOutcome" in md
        assert "error" in md
        assert "Patient not found" in md


# ── Markdown output quality ───────────────────────────────────────────────────

class TestMarkdownOutput:
    def test_output_is_string(self, processor_with_config: FHIRProcessor):
        md = processor_with_config.process(json.dumps(_make_patient()))
        assert isinstance(md, str)
        assert len(md) > 0

    def test_human_name_formatted(self, processor_no_config: FHIRProcessor):
        md = processor_no_config.process(json.dumps(_make_patient()))
        # HumanName should not appear as raw JSON
        assert "Doe" in md or "John" in md

    def test_loinc_code_formatted(self, processor_with_config: FHIRProcessor):
        md = processor_with_config.process(json.dumps(_make_observation()))
        assert "Heart rate" in md  # display value extracted from coding

    def test_quantity_formatted(self, processor_with_config: FHIRProcessor):
        md = processor_with_config.process(json.dumps(_make_observation()))
        assert "72" in md
        assert "/min" in md
