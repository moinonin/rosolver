# Rosolver Standard: Documenting Assumptions & Technical Notes

This document defines the repository-wide standard for recording **scientific assumptions** and authoring **technical notes** (`docs/notes/`) across all Rosolver models, case studies, reports, and claim audits (`ENG_SPEC.md` P4.3).

---

## 1. Standardized Assumptions Register

Every model, case study, and technical note MUST record its assumptions explicitly in a traceable register—never buried in prose or conflated with general limitations.

### 1.1 Mandatory Fields

| Field | Format | Requirement |
| --- | --- | --- |
| **ID** | `A1`, `A2`, ... | Stable identifier cross-referenced in `model.yaml`, `ScientificReport`, `ClaimManifest`, and `docs/notes/`. |
| **Category** | Controlled vocabulary | One of: `Physical`, `Constitutive`, `Boundary/IC`, `Numerical`, `Statistical`, `Scope`. |
| **Statement** | Concise falsifiable clause | Must state what is assumed (not vague caveats). |
| **Validity Envelope** | Quantitative bound / regime | Dimensionless group, range, or condition where the assumption holds (e.g., `Ste << 1`, `K >= S + c*Q_eoq`, `r >= 1.3`). |
| **Impact if Violated** | Failure mode + mitigation | What breaks outside the envelope and which model/extension is required. |
| **Verification Link** | Check / Claim / Test ID | Exact invariant, V&V check, `ClaimSpec` ID, or `tests/` function auditing or bounding the assumption (`NotAssessed` if unverified). |

### 1.2 Backwards-Compatible Format in `model.yaml`

`Model.assumptions` stores `List[str]`. Use the structured single-line tag format so every YAML assumption remains valid in `Model.validate(strict=True)` while remaining machine- and human-scannable:

```yaml
assumptions:
  - "[A1 | Physical] Constant deterministic demand D within a cycle. Validity: CV = 0 (stochastic tested up to CV = 0.25). Violated -> safety stock and stochastic (R,Q) required. Verified by: test_simulation_serves_demand_and_earns_profit."
  - "[A2 | Numerical] Daily midpoint (trapezoidal) holding-cost quadrature. Validity: synchronous cycles H/N in Z+. Violated -> O(dt) review-quantization bias. Verified by: test_synchronous_integer_cycles_match_continuous_eoq_to_machine_precision."
  - "[A3 | Scope] Single-product inventory without quantity discounts or perishability. Validity: independent SKU capital budget. Violated -> multi-SKU constrained EOQ required. Verified by: NotAssessed (scope boundary)."
```

### 1.3 Markdown Assumptions Table (Reports & Study READMEs)

```markdown
| ID | Category | Statement | Validity Envelope | Impact if Violated | Verification Link |
| --- | --- | --- | --- | --- | --- |
| `A1` | Physical | Constant demand rate $D$ within deterministic cycle | $\mathrm{CV} = 0$ (robust to $\mathrm{CV} \le 0.25$) | Stockouts require safety stock / stochastic $(R,Q)$ | `test_simulation_serves_demand_and_earns_profit` |
```

### 1.4 Assumptions vs. Limitations

- **Assumptions (`A1..An`)** are explicit modeling hypotheses embedded in equations, closures, BCs/ICs, or discretizations. Each has a validity envelope and, wherever possible, a verification test or claim audit.
- **Limitations** describe out-of-scope phenomena, missing physics/economics, data gaps, or non-certification disclaimers (ASME V&V 20-2009 traceability is not formal regulatory certification).

---

## 2. Standardized Technical Notes (`docs/notes/`)

### 2.1 File Naming & Storage Rules

- Source file: `docs/notes/<study_slug>_notes.tex` (e.g., `docs/notes/stock_optimization_notes.tex`).
- Compiled PDF: `docs/notes/<study_slug>_notes.pdf` (optional published artifact; build intermediates `*.aux`, `*.log`, `*.fls`, `*.fdb_latexmk`, `*.out`, `*.toc`, `*.bbl`, `*.synctex.gz` are git-ignored).
- Starter template: [docs/notes/_template_study_notes.tex](../notes/_template_study_notes.tex).
- **Zero Absolute Paths**: All file references and `\includegraphics` paths MUST be repository-relative (never `/Users/...`, `/home/...`, or `file:///...`).
- **Figure Location Policy**:
  - Runtime study executions write figures exclusively to `outputs/<study_slug>/reports/figures/` (git-ignored).
  - Only curated figures explicitly embedded in a committed `docs/notes/<study_slug>_notes.tex` are promoted to `figures/` with a study prefix (`<slug>_fig1_*.png`).

### 2.2 Canonical 8-Section Note Anatomy

Every technical note in `docs/notes/` MUST follow this 8-section structure:

1. **Title Block & Provenance Header** — Study title, `<study_slug>`, `rosolver` version, `model.yaml` path, exact reproducible CLI command (`python -m examples.<study_slug>.run_study`), and date.
2. **Executive Summary & V&V Scorecard** — Concise findings box + summary table of 5-state `VerificationStatus` (`Passed`, `Failed`, `Inconclusive`, `Warning`, `NotAssessed`) and/or `ClaimVerdictKind` outcomes.
3. **Problem Statement & Dependency Architecture** — Physical/domain formulation, variable & parameter table with exact units/dimensions (`SI` or custom dimensions), and dependency DAG.
4. **Assumptions & Validity Register (`A1..An`)** — Mandatory standardized table matching `model.yaml` IDs (`ID | Category | Statement | Validity Envelope | Impact if Violated | Verification Link`).
5. **Mathematical Formulation & Dimensional Closure** — Governing equations, symbolic derivations (`formulate`), Buckingham-$\Pi$ groups, Clairaut/Euler homogeneity, and scale-balance checks (`check_equation_scales`).
6. **Numerical Discretization & Implementation** — Solver backend (`ODESystem`, `ConservationLaw1D`, `Stefan1D`, discrete simulator), scheme, tolerances, stability limits, and conserved invariants.
7. **Verification, Validation & Sensitivity Results** — Quantitative convergence (MMS/GCI), analytical/experimental `ValidationStudy`, claim audits (`ClaimAuditEngine`), parametric sweeps, and curated figures.
8. **Limitations, Failure Regimes & Reproducibility** — Explicit scope exclusions, ASME V&V 20 non-certification framing, known breakdown regimes, linked `tests/test_<study_slug>.py`, and exact reproduction commands.

### 2.3 Visual & LaTeX Conventions

Use the shared palette and callout boxes defined in [docs/notes/_template_study_notes.tex](../notes/_template_study_notes.tex):

- Palette: `navy` (`#1B365D`), `slate` (`#2C5282`), `tint` (`#F4F7FA`), `amber` (`#8A5A00`), `greenink` (`#1E5631`), `crimson` (`#9B2C2C`).
- Callout boxes: `resultbox` (verified outcomes), `insightbox` (key modeling/dimensional insights), `auditbox` (falsifications, warnings, or violated assumptions).
- Compile headlessly from `docs/notes/`:
  ```bash
  latexmk -pdf -interaction=nonstopmode <study_slug>_notes.tex
  latexmk -c <study_slug>_notes.tex
  ```

---

## 3. Pre-Commit Checklist for New Studies & Notes

1. `examples/<study_slug>/model.yaml` passes `Model.validate(strict=True)` and uses tagged `[A# | Category]` assumptions.
2. `docs/notes/<study_slug>_notes.tex` follows the 8-section anatomy from [docs/notes/_template_study_notes.tex](../notes/_template_study_notes.tex) and lists every `A1..An` ID.
3. All paths are repository-relative (zero `/Users/`, `/home/`, `file:///` leaks).
4. Linked test suite `tests/test_<study_slug>.py` passes headlessly under `pytest -q`.
5. Note is indexed in [docs/notes/README.md](../notes/README.md) and [docs/index.md](../index.md).
