# Rosolver MCP Server (`rosolver-mcp`)

`rosolver-mcp` exposes Rosolver's entire deterministic scientific modeling, calibration, numerical simulation, verification, validation, and reporting engine over the **Model Context Protocol (MCP)** (`stdio` JSON-RPC 2.0) with **zero extra runtime dependencies**.

> **Design Principle:** *AI proposes. Rosolver evaluates. Scientific evidence determines acceptance.*  
> Every expression is AST-validated ([rosolver/_parsing.py](../../rosolver/_parsing.py)), every YAML spec loads via `yaml.safe_load`, large array outputs are automatically summarized to protect the LLM context window, and 5-state `VerificationStatus` outcomes (`Passed`, `Failed`, `Inconclusive`, `Warning`, `NotAssessed`) are returned explicitly.

---

## 1. Starting & Registering the Server

After `pip install -e .`, three equivalent entry points are available:

```bash
rosolver-mcp
python -m rosolver.mcp
rosolver mcp
```

Inspect all registered tool schemas locally:

```bash
rosolver-mcp --list-tools
```

### MCP Client Configuration (Antigravity, Claude Desktop, Cursor, Gemini CLI)

```json
{
  "mcpServers": {
    "rosolver": {
      "command": "rosolver-mcp",
      "args": []
    }
  }
}
```

Or using a virtual environment Python interpreter directly:

```json
{
  "mcpServers": {
    "rosolver": {
      "command": ".venv/bin/python",
      "args": ["-m", "rosolver.mcp"]
    }
  }
}
```

---

## 2. AI-Native Tool Surface (15 Tools)

Unlike a raw CLI wrapper, every computational tool supports **both** instant **stateless inline payloads** (arrays, equations, YAML strings) **and** persistent SHA-256 hash-verified **`Project` workspaces** (`project_dir`).

| Tool | Purpose | Key Modes / Inputs |
| --- | --- | --- |
| `rosolver_capabilities` | Discover version, SI units, templates, schemes, adapters, & status taxonomy | `{}` |
| `rosolver_check_dimensions` | Verify equation dimensional homogeneity & extract Buckingham-$\Pi$ groups | `dims`, optional `equation`, optional `target` + `candidates` |
| `rosolver_formulate` | Qualitative dependency DAG + dimensional closure + Clairaut derivation | `relations`, `target`, `wrt`, `dims`, `constants`, `templates`, or `project_dir` |
| `rosolver_validate_model` | Deterministic AST/schema/unit/DAG & SHA-256 validator for AI-drafted models | `model_yaml` / `model_dict` / `model_path` / `project_dir`, optional `register_in_project` |
| `rosolver_calibrate` | Single-equation OLS/WLS/NLLS + `IdentifiabilityReport`, BIC candidate ranking, or sparse-$\Pi$ selection | `mode` (`single` \| `rank_candidates` \| `sparse_pi`), `data` or `data_path`, `sigma_y`, `bounds`, `loss` |
| `rosolver_simulate` | Solve `Model` specs, multi-state ODEs (+`EventSpec`), 1D FVM PDEs, moving-boundary `Stefan1D` (+shedding), or parametric curve sweeps | `solver` (`model` \| `ode` \| `pde` \| `stefan` \| `sweep`), compact `max_preview_points` |
| `rosolver_verify` | 7-engine V&V suite: Roache/Celik GCI (values, external CSV, or PDE study), SymPy MMS, timestep sensitivity, PDE/ODE conservation, stiffness, & Aitken co-simulation | `method` (`gci` \| `mms` \| `timestep` \| `conservation_pde` \| `conservation_ode` \| `stiffness` \| `coupling`) |
| `rosolver_validate_results` | Experimental `ValidationStudy` ($S \pm u_{\text{num}}$ vs $D \pm u_{\text{exp}}$ + $u_{\text{input}}$) | Inline `simulation`+`experiment`, `sim_csv`+`exp_csv`, or `project_dir`+`run_id` |
| `rosolver_project` | Workspace lifecycle, SHA-256 integrity check, ledger inspection, & exact `replay_run` | `action` (`init` \| `info` \| `verify_integrity` \| `add_model` \| `add_dataset` \| `ledger` \| `get_run` \| `replay_run`) |
| `rosolver_report` | Generate deterministic Markdown/JSON/YAML/LaTeX/PDF `ScientificReport` + `.manifest.json` | `project_dir`, `output`, `format` (`markdown` \| `json` \| `yaml` \| `latex` \| `pdf`), `report_type` (10 canonical scopes), `figures` |
| `rosolver_check_scales` | Buckingham-$\Pi$ scale-separation, term magnitude balance, normalization shortcut & Euler homogeneity audit | `equation`, `dims`, `characteristic_scales`, optional `normalization_check` / `homogeneity_check` |
| `rosolver_audit_claims` | Deterministic two-axis scientific claim audit (Mechanistic Fidelity + Empirical Concordance) & referee question generation | `manifest_yaml` / `manifest_dict` / `manifest_path` / `project_dir` |
| `rosolver_submit_rebuttal` | Stateful `R1 -> R2` author-rebuttal ingestion and deterministic re-verification with anti-override invariants | `project_dir`, `rebuttal_yaml` / `rebuttal_dict` / `rebuttal_path` |
| `rosolver_import_external` | Ingest OpenFOAM `postProcessing/`, FEniCSx VTK/XDMF/CSV, HDF5, or generic CSV/JSON/NPZ solver outputs + optional multi-grid Roache/Celik GCI | `adapter` (`openfoam` \| `fenicsx` \| `hdf5` \| `generic_csv`; `csv` is a backward-compatible alias), `source` / `sources`, `spacings`, `field`, `reducer` |
| `rosolver_screen_candidates` | 4-stage PySR / symbolic-regression Pareto-front screening (AST -> dimensions -> scales -> WLS/BIC) + `ClaimManifest` export | `pysr_csv` or `expressions`, `target`, `dims`, optional `characteristic_scales`, `data` |

---

## 3. Built-In MCP Resources & Prompts

### Resources (`resources/list`, `resources/read`)
- `rosolver://schema/model` — Reference `Model` YAML specification (`text/yaml`)
- `rosolver://templates/catalog` — Registered candidate templates (`application/json`)
- `rosolver://units/supported` — Base dimensions & SI derived units (`application/json`)
- `rosolver://status/taxonomy` — 5-state `VerificationStatus` semantics & ASME V&V 20 scope (`application/json`)
- `rosolver://schema/claims` — `ClaimManifest` & `RebuttalSubmission` schema (`application/json`)
- `rosolver://schema/adapters` — External CFD/FEM/HDF5 & PySR adapter reference (`application/json`)

### Prompts (`prompts/list`, `prompts/get`)
- `formulate_and_verify_model` — Guides an AI agent through dimensional check -> `Model` validation -> simulation -> MMS/GCI/conservation verification -> `ScientificReport`.
- `audit_external_solver` — Guides an AI agent through external CSV/OpenFOAM/FEniCSx/HDF5 Roache/Celik GCI & experimental `ValidationStudy`.
- `peer_review_manuscript` — Guides an AI agent through extracting a `ClaimManifest`, running `rosolver_check_scales` & `rosolver_audit_claims`, issuing clarification requests, and re-verifying `R1 -> R2` rebuttals.
- `screen_symbolic_candidates` — Guides an AI agent through 4-stage `rosolver_screen_candidates` Pareto screening of PySR or inline symbolic expressions.

---

## 4. Parameter cookbook (worked MCP calls)

Common parameter mistakes and the exact spellings accepted by the tools:

### `rosolver_import_external` (CSV exports)

- The coordinate parameter is **`coordinate`** (singular string), not `coordinates`.
- Fields are a list: `fields=["T"]`.
- Multi-grid GCI needs `sources` (a list of paths), `spacings`, `field`, and a
  `reducer` such as `"l2"` or `"mean"`.

```python
# "csv" remains accepted as a legacy alias of "generic_csv".
await tools.rosolver.rosolver_import_external({
    "adapter": "generic_csv", "action": "inspect",
    "source": "/path/T_n160.csv",
    "coordinate": "x", "fields": ["T"],
})
await tools.rosolver.rosolver_import_external({
    "adapter": "generic_csv", "action": "gci",
    "sources": ["/path/T_n40.csv", "/path/T_n80.csv", "/path/T_n160.csv"],
    "spacings": [0.025, 0.0125, 0.00625],
    "field": "T", "reducer": "l2", "formal_order": 2.0,
    "project_dir": "/path/to/project",
})
```

### `rosolver_verify` (external mesh-study CSV)

- `csv_path` with `spacing_col` (default `h`) and `qoi_col` (default `qoi`)
  runs the Roache/Celik GCI on a converged, non-vanishing QoI.
- A QoI that tends to zero (e.g. raw L2 error values) correctly returns
  `Failed` with `GCI_fine exceeds tolerance`; use a normalised QoI instead.

```python
await tools.rosolver.rosolver_verify({
    "method": "gci", "csv_path": "/path/mesh_study.csv",
    "spacing_col": "h", "qoi_col": "qoi", "formal_order": 2.0,
})
```

### `rosolver_validate_results`

- Inline arrays: `simulation=[...]`, `experiment=[...]`.
- Uncertainties: `u_num`, `u_exp`, `u_input`; coverage: `coverage_factor`.
- CSV mode: `sim_csv` / `exp_csv` / `exp_dataset` plus `field` and optional
  `coord`. Identifier columns such as `sample_id` are retained, not rejected.
- Project mode needs a simulation run: `project_dir` + `run_id`.

```python
await tools.rosolver.rosolver_validate_results({
    "simulation": sim, "experiment": ref,
    "u_num": u_num, "u_exp": u_exp,
    "coverage_factor": 2.0, "study_name": "external solver vs analytical",
})
```

### `rosolver_report` and `rosolver_audit_claims`

- The output parameter is **`output`** (not `output_path`). Relative paths are
  resolved inside the project directory.
- `rosolver_audit_claims` accepts `manifest_path`, `manifest_yaml`, or
  `manifest_dict`, plus an optional `resolved_by_claim` mapping for closing
  clarification requests.

```python
await tools.rosolver.rosolver_report({
    "project_dir": dir, "report_type": "integrated_project",
    "format": "markdown", "output": "reports/final_report.md",
})
await tools.rosolver.rosolver_audit_claims({
    "project_dir": dir,
    "resolved_by_claim": {"C2_empirical_assay": ["CR-R1-001"]},
})
```

### Units and custom domains

`Dimension.from_unit(..., strict=True)` accepts physical SI units plus domain
currency units `CUR`, `USD`, `USDT`, `EUR`, `GBP`, `JPY`. They map to the
dimension base `CUR`, so financial models and physical models share one unit
policy. See `rosolver://units/supported` for the full list.
