"""Regression tests for MCP/claim-audit usability improvements (#1-#7)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from rosolver import Project
from rosolver.data import Dataset
from rosolver.dimensions import Dimension
from rosolver.mcp import MCPServer, TOOL_SPECIFICATIONS, read_mcp_resource


def test_csv_replicate_assay_retains_identifier_columns(tmp_path):
    """#5: the same replicate CSV works for claim audit and validation."""
    p = tmp_path / "replicates.csv"
    p.write_text(
        "sample_id,bvc_corr,u_bvc_corr\n"
        "S0001,0.031,0.030\n"
        "S0002,0.042,0.031\n"
        "S0003,0.025,0.029\n",
        encoding="utf-8",
    )
    ds = Dataset.from_csv(
        p, coordinates=None, fields=["bvc_corr"],
        uncertainties={"bvc_corr": "u_bvc_corr"},
        allow_string_columns=True,
    )
    assert ds.string_columns["sample_id"] == ["S0001", "S0002", "S0003"]
    assert np.allclose(ds.fields["bvc_corr"], [0.031, 0.042, 0.025])
    assert np.allclose(ds.uncertainties["bvc_corr"], [0.030, 0.031, 0.029])

    # Without the flag the legacy strict behaviour is unchanged.
    with pytest.raises(ValueError, match="Non-numeric value"):
        Dataset.from_csv(p, fields=["bvc_corr"])


def test_domain_currency_units_in_strict_mode():
    """#6: financial units share the Model/Claim unit policy."""
    assert Dimension.from_unit("USD", strict=True).to_dict() == {"CUR": 1}
    assert Dimension.from_unit("USDT", strict=True).to_dict() == {"CUR": 1}
    assert Dimension.from_unit("USD/m^2", strict=True).to_dict() == {"CUR": 1, "L": -2}


def test_annotated_claims_resource_documents_linkage_and_thresholds():
    """#1/#2: the schema resource is self-explanatory."""
    mime, text = read_mcp_resource("rosolver://schema/claims")
    assert mime == "text/yaml"
    for token in (
        "expected_dataset",
        "required_observables",
        "mean_upper_bound_",
        "replicate mean",
        "mechanistic_plausible",
        "requires_empirical",
        "coverage_factor",
        "model_name",
        "sample_id",
    ):
        assert token in text.lower()


def test_generic_csv_adapter_is_exposed_through_mcp_routes():
    """The current generic_csv adapter must be dispatchable via the MCP tool schema and resource."""
    spec = next(s for s in TOOL_SPECIFICATIONS
                if s["name"] == "rosolver_import_external")
    enum = spec["inputSchema"]["properties"]["adapter"]["enum"]
    assert "generic_csv" in enum          # current name
    assert "csv" in enum                   # backward-compatible alias

    mime, text = read_mcp_resource("rosolver://schema/adapters")
    assert mime == "application/json"
    keys = json.loads(text)["external_adapters"]
    assert "generic_csv" in keys
    assert "csv" in keys


def test_audit_tool_exposes_resolved_by_claim():
    """#4: rebuttal closure can be recorded through the MCP tool."""
    spec = next(s for s in TOOL_SPECIFICATIONS
                if s["name"] == "rosolver_audit_claims")
    assert "resolved_by_claim" in spec["inputSchema"]["properties"]


def test_explicit_mean_upper_bound_threshold_is_supported(tmp_path):
    """#2: explicit threshold key is checked against the replicate mean."""
    csv = tmp_path / "assay.csv"
    csv.write_text(
        "sample_id,bvc_corr,u_bvc_corr\n"
        "S1,0.031,0.030\n"
        "S2,0.042,0.031\n"
        "S3,0.025,0.029\n"
        "S4,0.038,0.030\n",
        encoding="utf-8",
    )
    proj = Project.create(tmp_path / "project")
    proj.add_dataset(csv, name="bvc_assay", category="experimental")
    manifest = {
        "study_title": "threshold semantics",
        "source_reference": "unit test",
        "claims": [
            {
                "id": "C1",
                "title": "low correlation",
                "kind": "qualitative_observation",
                "expected_dataset": "bvc_assay",
                "required_observables": ["bvc_corr"],
                "metadata": {
                    "mechanistic_plausible": True,
                    "mechanistic_note": "Structural proof of non-identifiability.",
                },
                "claimed_metrics": {"mean_upper_bound_bvc_corr": 0.05},
            }
        ],
    }
    from rosolver import ClaimManifest

    round_rec = proj.audit_claims(ClaimManifest.from_dict(manifest))
    verdict = round_rec.verdicts[0]
    assert verdict.overall_verdict.value == "Supported"
    assert verdict.metrics["threshold_semantics"] == "replicate_mean"
    assert verdict.metrics["threshold_upper_key"] == "mean_upper_bound_bvc_corr"
    assert verdict.metrics["n_replicates"] == 4


def test_mcp_verify_gci_accepts_external_csv_path(tmp_path):
    """#8: verify(gci, csv_path=...) must reach VerificationStudy.grid_convergence."""
    mesh = tmp_path / "mesh_study.csv"
    mesh.write_text(
        "h,qoi\n0.01,1.9572\n0.02,1.9480\n0.04,1.9112\n",
        encoding="utf-8",
    )
    proj_dir = tmp_path / "project"
    Project.create(proj_dir, name="csv gci project")
    srv = MCPServer()
    resp = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "rosolver_verify",
                "arguments": {
                    "method": "gci",
                    "project_dir": str(proj_dir),
                    "csv_path": str(mesh),
                    "spacing_col": "h",
                    "qoi_col": "qoi",
                    "formal_order": 2.0,
                },
            },
        }
    )
    assert resp is not None
    result = resp["result"]
    assert result.get("isError") is False, result
    payload = result["structuredContent"]
    assert payload["status"] == "Passed"
    assert payload["result"]["observed_order"] == pytest.approx(2.0, abs=0.5)
