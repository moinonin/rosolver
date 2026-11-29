# Rosolver Technical & Case-Study Notes (`docs/notes/`)

All technical notes follow the 8-section anatomy and standardized `A1..An` Assumptions Register defined in [Assumptions & Technical Notes Standard](../scientific_reference/assumptions_and_notes_standard.md).

## Index of Notes

| Study / Topic | LaTeX Source | PDF | Linked Example / Module |
| --- | --- | --- | --- |
| Chain-Rule & Dimensional Formulation | [eqform_class_notes.tex](eqform_class_notes.tex) | [PDF](eqform_class_notes.pdf) | [examples/ch1_reproductions.py](../../examples/ch1_reproductions.py) |
| Stefan Front-Tracking & Rime/Glaze Coupling | [stefan_front_tracking_notes.tex](stefan_front_tracking_notes.tex) | [PDF](stefan_front_tracking_notes.pdf) | [examples/stefan_validation.py](../../examples/stefan_validation.py) |
| Verification, GCI, MMS & Coupling Stability | [verification_and_stability_notes.tex](verification_and_stability_notes.tex) | [PDF](verification_and_stability_notes.pdf) | [examples/verification_suite.py](../../examples/verification_suite.py) |
| Turbomachinery Ice Accretion & Shedding | [icing_accretion_shedding_notes.tex](icing_accretion_shedding_notes.tex) | [PDF](icing_accretion_shedding_notes.pdf) | [examples/icing_turbomachinery.py](../../examples/icing_turbomachinery.py) |
| Cardiovascular Lifespan & Hemodynamics | [cardiovascular_lifespan_notes.tex](cardiovascular_lifespan_notes.tex) | [PDF](cardiovascular_lifespan_notes.pdf) | [examples/cardiovascular_lifespan_study/run_study.py](../../examples/cardiovascular_lifespan_study/run_study.py) |
| Multi-Scale Ice Nucleation & Growth | [ice_nucleation_growth_notes.tex](ice_nucleation_growth_notes.tex) | [PDF](ice_nucleation_growth_notes.pdf) | [examples/ice_nucleation_growth_study/run_study.py](../../examples/ice_nucleation_growth_study/run_study.py) |
| Pond Freezing Scale & Claim Audit | [pond_freezing_audit_notes.tex](pond_freezing_audit_notes.tex) | [PDF](pond_freezing_audit_notes.pdf) | [examples/pond_freezing_audit_study/run_study.py](../../examples/pond_freezing_audit_study/run_study.py) |
| Stock-Quantity Optimization (EOQ & Capital Ceiling) | [stock_optimization_notes.tex](stock_optimization_notes.tex) | [PDF](stock_optimization_notes.pdf) | [examples/stock_optimization_study/run_study.py](../../examples/stock_optimization_study/run_study.py) |
| **Starter Template (New Studies)** | [_template_study_notes.tex](_template_study_notes.tex) | — | Copy to `<study_slug>_notes.tex` |

## Compiling a Note Headlessly

```bash
cd docs/notes
latexmk -pdf -interaction=nonstopmode <study_slug>_notes.tex
latexmk -c <study_slug>_notes.tex
```

All LaTeX build intermediates (`*.aux`, `*.log`, `*.fls`, `*.fdb_latexmk`, `*.out`, `*.toc`, `*.bbl`, `*.synctex.gz`) are excluded via [.gitignore](../../.gitignore).
