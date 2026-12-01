"""Regression tests for MCP/claim-audit usability improvements (#1-#7)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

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


def test_every_handler_argument_is_advertised_in_its_tool_schema():
    """No MCP route argument may be read by a handler but hidden from clients."""
    import rosolver.mcp.tools as mcp_tools

    source = Path(mcp_tools.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    declared = {
        s["name"]: set(s["inputSchema"].get("properties", {}))
        for s in TOOL_SPECIFICATIONS
    }
    gaps: dict[str, set[str]] = {}
    for node in tree.body:
        if not (isinstance(node, ast.FunctionDef) and node.name.startswith("tool_")):
            continue
        keys: set[str] = set()
        for sub in ast.walk(node):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "get"
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id == "args"
                and sub.args
                and isinstance(sub.args[0], ast.Constant)
            ):
                keys.add(sub.args[0].value)
            if (
                isinstance(sub, ast.Subscript)
                and isinstance(sub.value, ast.Name)
                and sub.value.id == "args"
                and isinstance(sub.slice, ast.Constant)
            ):
                keys.add(sub.slice.value)
            # Dynamic per-solver / Stefan keys read via ``for k in (...)``.
            if isinstance(sub, ast.For) and isinstance(sub.iter, (ast.Tuple, ast.List)):
                for elt in sub.iter.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        keys.add(elt.value)
        name = node.name.replace("tool_", "rosolver_", 1)
        missing = keys - declared.get(name, set())
        if missing:
            gaps[name] = missing
    assert not gaps, f"Undiscoverable MCP arguments: {gaps}"


def test_csv_with_string_id_works_in_mcp_calibrate_and_screen(tmp_path):
    """Calibrate, screen_candidates, and generic_csv accept CSVs containing string ID columns."""
    csv_p = tmp_path / "trades_with_id.csv"
    csv_p.write_text(
        "trade_id,x,y\n"
        "T001,1.0,2.5\n"
        "T002,2.0,5.0\n"
        "T003,3.0,7.5\n"
        "T004,4.0,10.0\n",
        encoding="utf-8",
    )
    srv = MCPServer()
    # 1. rosolver_calibrate with single-string free_params + stringified fixed_params + ID column
    resp = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "rosolver_calibrate",
                "arguments": {
                    "data_path": str(csv_p),
                    "equation": "y = c_slope * x + c_bias",
                    "free_params": "c_slope",
                    "fixed_params": {"c_bias": "0.0"},
                    "target": "y",
                },
            },
        }
    )
    res = resp["result"]
    assert res["isError"] is False, res
    assert res["structuredContent"]["result"]["params"]["c_slope"] == pytest.approx(2.5)

    # 2. rosolver_screen_candidates on the same CSV with single-string equations
    resp2 = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "rosolver_screen_candidates",
                "arguments": {
                    "csv_path": str(csv_p),
                    "target": "y",
                    "dims": {"x": "m", "y": "m"},
                    "equations": "1.0 * x",
                },
            },
        }
    )
    res2 = resp2["result"]
    assert res2["isError"] is False, res2
    assert res2["structuredContent"]["n_admissible"] == 1


def test_corrupt_cell_does_not_demote_numeric_variable_to_strings(tmp_path):
    """allow_string_columns=True must never turn a numeric column into List[str] on a stray bad token."""
    from rosolver.data import load_tabular_csv

    bad_csv = tmp_path / "mixed.csv"
    bad_csv.write_text(
        "sample_id,x,y\n"
        "S1,1.0,2.0\n"
        "S2,-,4.0\n"
        "S3,3.0,6.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Non-numeric value '-'"):
        load_tabular_csv(bad_csv, missing_policy="raise", allow_string_columns=True)

    with pytest.raises(ValueError, match="Non-numeric value '-'"):
        Dataset.from_csv(bad_csv, fields=["x", "y"], missing_policy="raise", allow_string_columns=True)

    # Under 'drop', S2 is dropped while x and y remain numeric float arrays (never strings).
    cleaned = load_tabular_csv(bad_csv, missing_policy="drop", allow_string_columns=True)
    assert cleaned["sample_id"] == ["S1", "S3"]
    assert isinstance(cleaned["x"], np.ndarray) and cleaned["x"].dtype.kind == "f"
    assert np.allclose(cleaned["x"], [1.0, 3.0])


def test_string_scalars_and_stringified_numbers_in_formulate_and_simulate():
    """String relations/constants must not split character-by-character; stringified floats coerce."""
    import rosolver
    from rosolver.simulate import simulate

    deriv = rosolver.formulate(
        relations="F = fn(m, a)",
        target="F",
        dims={"F": "kg*m/s^2", "m": "kg", "a": "m/s^2"},
    )
    sim = simulate(
        deriv,
        sweep={"m": (1.0, 3.0, 3)},
        values={},
        family={"a": ["2.0", "4.0"]},
    )
    assert "a=2" in sim.curves and "a=4" in sim.curves
    srv = MCPServer()
    resp = srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "rosolver_simulate",
                "arguments": {
                    "solver": "ode",
                    "rhs": {"y": "-k * y"},
                    "y0": {"y": "10.0"},
                    "params": {"k": "0.5"},
                    "t_span": [0.0, 1.0],
                },
            },
        }
    )
    assert resp["result"]["isError"] is False, resp
