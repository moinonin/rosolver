# **Rosolver: Research and Development Roadmap**

## **From scientific equation discovery to a trustworthy autonomous scientific discovery platform**

Research + commercialization

24-month roadmap

Discovery-first

## **1. Strategic vision**

I recommend positioning Rosolver around a specific scientific problem:

**How can we autonomously discover mathematical models from observations while establishing that the discovered models are physically admissible, identifiable, numerically reliable and independently reproducible?**

This is a more defensible research proposition than simply developing an AI system that discovers equations.

The distinction matters.

Symbolic regression can already discover mathematical expressions. Scientific machine learning can incorporate physical constraints. Numerical verification and validation are also established disciplines.

Rosolver's research opportunity is to investigate whether these capabilities can be integrated into a systematic, evidence-producing discovery process.

### **Proposed positioning**

# **ROSOLVER**

## Trustworthy Autonomous Scientific Discovery

A computational framework for discovering, calibrating, verifying and validating mathematical models from scientific observations.

**Core proposition**

Every discovered model should carry not just an equation, but a traceable body of evidence establishing what the equation explains, under which conditions it is reliable, and where its limitations lie.

I would make this the central identity of the project, with three complementary objectives:

1. **Scientific:** Develop and experimentally evaluate a new methodology for trustworthy scientific equation discovery.
2. **Technical:** Turn Rosolver into a reusable, extensible scientific discovery engine.
3. **Commercial:** Make the methodology accessible to researchers, engineering organizations and scientific software developers.

# **2. Research questions and hypotheses**

I would organize the research around one primary question and six supporting questions.

## **Primary research question**

**RQ0: Does integrating physical constraints, parameter identifiability, numerical verification and independent validation into symbolic equation discovery produce more reliable and generalizable scientific models than conventional symbolic regression?**

This should govern the entire research programme.

## **Supporting research questions**

| ID  | Research question                                                                                     | Expected contribution                      |
| --- | ----------------------------------------------------------------------------------------------------- | ------------------------------------------ |
| RQ1 | Can dimensional and physical constraints improve equation discovery?                                  | Physically admissible candidate generation |
| RQ2 | Can identifiability analysis distinguish predictive models from merely well-fitted models?            | Identifiability-aware discovery            |
| RQ3 | Can numerical verification reject equations that fit data but produce unreliable numerical behaviour? | Verification-guided model selection        |
| RQ4 | Can uncertainty-aware validation establish the domain of validity of discovered equations?            | Evidence-based generalization              |
| RQ5 | Can independent discovery methods converge on equivalent physical relationships?                      | Robustness and reproducibility             |
| RQ6 | Can the complete discovery process be represented as machine-checkable scientific evidence?           | Auditable scientific discoveries           |

### **Hypotheses to test**

These should be treated as research hypotheses, not established conclusions.

- **H1:** Physical admissibility constraints reduce the number of physically invalid candidate equations.
- **H2:** Identifiability-aware ranking reduces selection of overparameterized or poorly identifiable models.
- **H3:** Verification-guided selection improves numerical reliability beyond data-fitting metrics alone.
- **H4:** Validation with independent experimental conditions better identifies model extrapolation failures.
- **H5:** An evidence-producing discovery workflow improves reproducibility compared with conventional equation discovery workflows.

One important methodological distinction: dimensional consistency is necessary for many physical equations, but it does not prove that an equation is physically correct. Rosolver must not confuse admissibility with truth.

# **3. Novelty: where Rosolver can make an original contribution**

This is the most important strategic section.

I would avoid positioning Rosolver as the first autonomous equation discovery system. That would be difficult to defend.

There is already substantial work on symbolic regression, including recent developments in physics-informed discovery, neural-symbolic methods and autonomous scientific discovery.

For example:

- SRBench provides a living benchmark for symbolic regression algorithms.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://cavalab.org\&sz=32)

  CAVA Lab+1

- LLM-SRBench evaluates scientific equation discovery with language models. Its reported best symbolic accuracy was 31.5%.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

  Proceedings of Machine Learning Research

- Science-Gym investigates agents that must collect data, design experiments and discover equations.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://doi.org\&sz=32)

  DOI

- A 2026 publication on verification and validation for trustworthy scientific machine learning establishes a framework spanning problem definition, verification, validation and continuous credibility building.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://doi.org\&sz=32)

  DOI



These developments are important because they establish both the opportunity and the competition.

## **3.1 Five proposed contributions**

# **01**

**Evidence-gated equation discovery**

A candidate equation advances only after passing explicitly defined physical, statistical and numerical acceptance tests.

*Research novelty:* Investigate whether evidence-gated selection improves scientific reliability compared with conventional multi-objective symbolic regression.

# **02**

**Identifiability-aware equation discovery**

Integrate parameter identifiability into candidate ranking rather than treating it as a post-calibration diagnostic.

*Research novelty:* Investigate whether discovery can avoid mathematically plausible but practically unidentifiable models.

# **03**

**Verification-guided discovery**

Evaluate candidate equations as executable models, not merely expressions that fit observations.

*Research novelty:* Investigate the use of conservation audits, manufactured solutions, numerical convergence and stability diagnostics as model-selection evidence.

# **04**

**Domain-of-validity discovery**

Establish the conditions under which a discovered equation remains reliable.

*Research novelty:* Connect uncertainty quantification, distribution-shift testing, independent validation and sensitivity analysis to the discovery process.

# **05**

**Machine-checkable scientific evidence**

Generate a structured evidence record linking every scientific claim to its equations, datasets, model versions, numerical results and verification history.

*Research novelty:* Develop and evaluate a reproducible scientific claim protocol.

The strongest potential contribution is the combination of these five ideas, with experimentally demonstrated benefits.

## **3.2 The proposed scientific artifact: Discovery Evidence Record**

I recommend introducing a formal object into Rosolver:

`DiscoveryEvidenceRecord`

Every candidate model should produce an independently inspectable record.

For example:

```
discovery_id: DISC-000001

candidate:
  equation: "q = k * delta_T / L"
  variables:
    q: "W/m^2"
    k: "W/(m*K)"
    delta_T: "K"
    L: "m"

provenance:
  dataset_hash: "sha256:..."
  discovery_method: "PySR"
  random_seed: 42
  model_version: "0.3.0"

evidence:
  dimensional_consistency:
    status: passed

  parameter_identifiability:
    status: passed
    diagnostics: {}

  calibration:
    status: completed
    metrics: {}

  numerical_verification:
    status: passed
    tests: []

  independent_validation:
    status: pending

  uncertainty:
    status: pending

conclusion:
  classification: provisional
  validity_domain: null
```

This is an illustrative schema, not a claim that the current Rosolver implementation already supports all these fields.

The important design principle is that the record must distinguish between:

- Not evaluated.
- Passed.
- Failed.
- Inconclusive.
- Not applicable.

A candidate should never become scientifically validated merely because it passed dimensional analysis or a numerical test.

This evidence record can become both a research contribution and a commercial differentiator.

# **4. Methodology: how to conduct the research**

I recommend a controlled experimental programme rather than developing more features first.

The methodology should establish whether Rosolver's integrated approach actually produces better scientific models.

## **4.1 Experimental architecture**

## **Rosolver discovery experiment**

**Ground-truth physical systems**

Known analytical equations and independently generated numerical observations

**Baseline A**

Conventional symbolic regression

**Baseline B**

Physics-constrained symbolic regression

**Baseline C**

LLM-assisted equation discovery

**Rosolver**

Full evidence-gated discovery

**Independent evaluation**

Exact recovery, prediction, physical validity, identifiability, numerical reliability and uncertainty

**Comparative scientific evidence**

Reproducible benchmarks, statistical analysis and discovery reports

The baseline methods should use comparable data, computational budgets and search opportunities.

In particular, the comparison must not give Rosolver more scientific prior information than its competitors without explicitly accounting for that difference.

## **4.2 Benchmark families**

I would establish five benchmark families.

| Benchmark | Physical system             | What it tests                                           |
| --------- | --------------------------- | ------------------------------------------------------- |
| B1        | Analytical heat transfer    | Equation recovery and dimensional consistency           |
| B2        | Nonlinear dynamical systems | Identifiability and parameter estimation                |
| B3        | Conservation-law PDEs       | Governing equation discovery and numerical verification |
| B4        | Coupled physical systems    | Structural complexity and model generalization          |
| B5        | Noisy experimental systems  | Robustness, uncertainty and domain validity             |

### **Suggested benchmark problems**

[Moran: Fig. 15.1 W-409 | PDF](https://images.openai.com/static-rsc-4/KGaJ7ZJtju9g_C1ZC1EjJkcEspBuDa8fvL5ArLxcoqHOSnHZlsR0yH6MlX2vd8uNd6f45shSMtewojdFuvd-6BPxenMpmToFUvnsxoBE1XqY5RLik5jSHlYK3UkBvgZJBHNbVmBsFzbozOSb7c2wlKvu1D0xm3405tNgYs0MUYw?purpose=inline)

**B1 — Heat transfer**

Fourier conduction, Newton's cooling law, transient heat conduction and Stefan moving-boundary problems.

Ground truth: analytical solutions and trusted numerical references.

[MAM2046W - Second year nonlinear dynamics](https://images.openai.com/static-rsc-4/T1dlySrWtedMp8wEhh55wBc6JglsienB9zZ7XGKQzaYhz7TO6AXbDNXFAyPPwR8SQkCgTfpNBxO1H5naO3T7vofiQdQ9pWZqdqB-X6HhiAJmp3D3rRaG9rR52Jf8LmzkS8T8rUGl9zkqFJgbKDA638rjKQHblgm_vWOksm7whPU?purpose=inline)

**B2 — Dynamical systems**

Logistic growth, Lotka–Volterra, damped oscillators and coupled ODE systems.

Ground truth: known governing equations and parameter values.

[Solution profile of Example one subjected to discontinuous (shock)... | Download Scientific Diagram](https://images.openai.com/static-rsc-4/88EoU8WuYfQrAnFR8eqdccI_dFTzVyBA-IgXihlImafZZ6E9mgBZ51fgH01mQuOnOTTpQh_K8yMcKa5FftciseSp_3IrmE8rUa2LtnpQafLz5YYvrb25-eR8vNttug2GB_S0nFzW3DruliWoC7tobZm66THtspuDZjtJ3B5P2yk?purpose=inline)

**B3 — Conservation-law PDEs**

Burgers equation, advection-diffusion, reaction-diffusion and heat equations.

Ground truth: analytical or manufactured solutions and independently implemented solvers.

[COMSOL 6.3 - Introduction](https://images.openai.com/static-rsc-4/1MrrWHKpcHUOMhTgFfLpE6JyEgDEB91Y2U4MuAW5WKwy-Mz1V3dYmFxE1ipzAiH1BVqGqsJxLXEfJUAZmlHWG1ik_gaNkMoHaInB3vpBIQjvjLJSl4grsEvxbIvtITiwnbNtH_A4fXyPHbYylOskgmzDvxppU9GvZHfnOFsr6tU?purpose=inline)

**B4 — Coupled systems**

Fluid-thermal coupling, reaction-transport systems and multiphysics balances.

Ground truth: independently generated coupled-system references.

[Beruf Physiklaborant/in EFZ – Ausbildung und Lehre](https://images.openai.com/static-rsc-4/z_H0WAd-4bgQOZYP5GmGDjs64yF0Zp9w4VXWbOYLfVDy8WcHIOiO1sm6FVCi97T4VvajzmiMz-DqZbqQSN8nBBYT5Bfyu2cube915c84QvAkF_G7C0q_qFGM-YRm8NKN3Tgrsa05Vjs5Lc-f3_88ucceb-tnuDHoqgXdcxwyYCA?purpose=inline)

**B5 — Experimental observations**

Real measurement data with sensor uncertainty, sparse observations and measurement noise.

Ground truth: independent measurements, uncertainty estimates and documented experimental conditions.

Use established datasets where appropriate, including SRBench and LLM-SRBench, rather than presenting a completely new benchmark as the sole evaluation basis.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://cavalab.org\&sz=32)

CAVA Lab+1



## **4.3 Experimental variables**

The benchmark should systematically vary:

| Variable              | Suggested experimental levels                               |
| --------------------- | ----------------------------------------------------------- |
| Measurement noise     | 0%, 1%, 5%, 10%, 20%                                        |
| Training observations | 10%, 25%, 50%, 75%, 100%                                    |
| Parameter correlation | Low, moderate, high                                         |
| Model complexity      | Simple, moderate, coupled                                   |
| Missing observations  | 0%, 10%, 30%                                                |
| Distribution shift    | Interpolation, moderate extrapolation, severe extrapolation |
| Scientific prior      | None, dimensional, structural, physical                     |

These are proposed experimental levels. Their suitability should be tested in a pilot study.

Run repeated experiments with multiple random seeds and report uncertainty intervals, not just the best-performing run.

## **4.4 Evaluation metrics**

This is where Rosolver can differentiate itself from conventional symbolic regression benchmarks.

| Dimension             | Metrics                                                        |
| --------------------- | -------------------------------------------------------------- |
| Equation discovery    | Exact symbolic recovery, structural similarity                 |
| Predictive accuracy   | RMSE, MAE, normalized error                                    |
| Physical validity     | Dimensional violations, conservation residuals                 |
| Identifiability       | Fisher information, parameter correlations, profile likelihood |
| Numerical reliability | MMS convergence order, GCI, stability                          |
| Uncertainty           | Interval coverage, interval width, calibration                 |
| Generalization        | Held-out condition error, extrapolation degradation            |
| Reproducibility       | Identical artifact hashes, execution replay success            |
| Efficiency            | Discovery time, CPU/GPU usage, computational cost              |

An especially important distinction:

**Exact symbolic recovery and predictive accuracy are not interchangeable.**

Two mathematically different equations may produce nearly identical predictions over a restricted domain. Rosolver should assess both.

## **4.5 The ablation study**

This is essential for establishing whether the individual components actually contribute value.

Compare these configurations:

| Configuration | Enabled components                 |
| ------------- | ---------------------------------- |
| A0            | Conventional symbolic regression   |
| A1            | A0 + dimensional screening         |
| A2            | A1 + physical constraints          |
| A3            | A2 + identifiability-aware ranking |
| A4            | A3 + numerical verification        |
| A5            | A4 + uncertainty-aware validation  |
| A6            | Full Rosolver evidence workflow    |

The critical question is not whether A6 produces more diagnostics.

It is whether A6 improves model selection, predictive reliability, physical validity or reproducibility sufficiently to justify its additional computational cost.

# **5. R&D architecture and implementation priorities**

Rosolver v0.2.0 already has substantial infrastructure. I would preserve its existing modules rather than rewrite the project.

Its existing capabilities include the `CandidateImporter`, `ClaimAuditEngine`, `ValidationStudy`, `Project`, `Model`, numerical solvers, verification modules and MCP server.&#x20;

Pasted text(4).txt



The next phase should concentrate on orchestrating these capabilities into a complete discovery lifecycle.

## **5.1 Proposed architecture**

## **ROSOLVER DISCOVERY ENGINE**

**A. Discovery orchestration**

Experiment manager · Dataset manager · Discovery controller · Candidate registry

**B. Discovery methods**

PySR · SINDy · AI-assisted discovery · Custom symbolic search

**C. Physical constraints**

Dimensions · Buckingham Pi · Conservation · Physical bounds

**D. Calibration**

OLS/WLS/NLLS · Identifiability · Sensitivity · Uncertainty

**E. Numerical evaluation**

Executable models · MMS · GCI · Conservation · Stability

**F. Validation and generalization**

Independent datasets · Distribution shifts · Prediction uncertainty · Domain of validity

**G. Evidence and provenance**

DiscoveryEvidenceRecord · ClaimAuditEngine · SHA-256 provenance · Reports · Reproducibility

**Interfaces**

CLI

Python API

MCP

## **5.2 Implementation backlog**

I would prioritize implementation as follows.

| Priority | Module         | Required development                           |
| -------- | -------------- | ---------------------------------------------- |
| P0       | `discovery/`   | Unified discovery orchestration                |
| P0       | `benchmarks/`  | Reproducible benchmark datasets and runners    |
| P0       | `evidence/`    | DiscoveryEvidenceRecord and evidence lifecycle |
| P0       | `evaluation/`  | Comparative metrics and ablation engine        |
| P1       | `constraints/` | Unified physical constraint interface          |
| P1       | `calibration/` | Identifiability-aware candidate ranking        |
| P1       | `validation/`  | Distribution-shift and uncertainty evaluation  |
| P1       | `experiments/` | Repeated trials, seeds and experiment tracking |
| P2       | `agents/`      | Optional AI-assisted discovery orchestration   |
| P2       | `design/`      | Optimal experimental design                    |
| P2       | `rom/`         | Reduced-order model integration                |

These are proposed modules. Existing functionality should be reused behind stable interfaces wherever possible.

### **Important architectural decision**

I would introduce a common candidate interface.

For example:

```
class DiscoveryCandidate:    equation: str    variables: dict    parameters: dict    def dimensional_check(self):        ...    def calibrate(self, dataset):        ...    def analyze_identifiability(self):        ...    def execute(self, conditions):        ...    def verify(self):        ...    def validate(self, dataset):        ...    def generate_evidence(self):        ...
```

This is an architectural sketch, not a request to duplicate existing functionality.

Every discovery method should produce candidates that can enter the same evaluation pipeline.

That would allow Rosolver to support different discovery algorithms without tying its scientific methodology to PySR.

## **5.3 CLI design**

The CLI should be the primary interface for the first commercial release.

I would preserve the current commands and introduce a dedicated discovery workflow.

Proposed commands:

```
# Create a discovery project
rosolver discovery init heat_discovery

# Register a dataset
rosolver discovery data add heat_discovery \
    --file data/heat_transfer.csv

# Define physical variables and dimensions
rosolver discovery variables heat_discovery \
    --spec variables.yaml

# Configure discovery
rosolver discovery configure heat_discovery \
    --method pysr \
    --constraints dimensional,physical

# Execute equation discovery
rosolver discovery run heat_discovery

# Rank candidate equations
rosolver discovery rank heat_discovery \
    --criteria physical,identifiability,accuracy

# Execute numerical verification
rosolver discovery verify heat_discovery

# Validate against independent observations
rosolver discovery validate heat_discovery \
    --data data/independent.csv

# Generate evidence records
rosolver discovery evidence heat_discovery

# Generate a scientific report
rosolver discovery report heat_discovery \
    --format markdown
```

The discovery workflow should also support machine-readable JSON outputs and CI exit codes, consistent with the existing CLI.

## **5.4 AI agents: introduce them carefully**

I would not make an LLM the central scientific decision-maker.

Instead, introduce an optional agent orchestration layer that can:

- Interpret a research question.
- Suggest measurable variables.
- Propose candidate mathematical structures.
- Select discovery algorithms.
- Configure experiments.
- Interpret failed verification results.
- Propose additional experiments.
- Produce scientific reports.

The scientific evaluation engine should remain deterministic wherever possible.

An LLM can propose a new equation, but it should not be able to approve its own equation.

This separation is important for scientific reproducibility and commercial credibility.

# **6. The autonomous discovery research programme**

Once the core discovery engine is established, I would extend it into something more ambitious.

**Rosolver should eventually investigate not only how to discover equations from available observations, but also how to decide what observations should be collected next.**

This is the transition from automated equation fitting to active scientific discovery.

## **6.1 Closed-loop discovery**

## **Autonomous discovery loop**

**1. Form a scientific hypothesis**

**2. Discover candidate equations**

**3. Evaluate candidate models**

**4. Identify unresolved uncertainty**

**5. Design the next experiment**

**6. Collect new observations**

Return to hypothesis evaluation and repeat until the predefined scientific stopping criteria are met.

This direction is supported by emerging autonomous discovery research. Science-Gym, for example, explicitly includes data collection and experimental design in addition to equation discovery.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://doi.org\&sz=32)

DOI+1



### **The research opportunity**

Investigate whether Rosolver can select experiments that maximally distinguish competing scientific models.

Suppose two candidate equations explain existing measurements equally well:

\\[ M_1: y = f_1(x,\theta) \\]

\\[ M_2: y = f_2(x,\phi) \\]

Rather than collecting more observations at arbitrary conditions, Rosolver would identify conditions under which their predictions differ most meaningfully, accounting for measurement uncertainty and experimental constraints.

This could use:

- Fisher information.
- D-optimal experimental design.
- Bayesian information gain.
- Expected reduction in predictive uncertainty.
- Model discrimination criteria.

The output would be an experiment recommendation, not an assertion that the underlying scientific truth has been established.

### **Why this matters commercially**

This creates a different product proposition.

Instead of selling only software that analyzes experimental data, Rosolver could eventually help engineering organizations determine:

- What to measure.
- Where to measure.
- How frequently to measure.
- Which experiments are most informative.
- When there is sufficient evidence to accept or reject a model.

That has considerably broader potential.

# **7. The 24-month development and research roadmap**

I recommend four major phases with explicit research and product gates.

## **24-month roadmap**

1. **Phase I — Research foundation**

   Months 1–4
   - Formalize the research hypotheses.
   - Review and classify existing equation-discovery methods.
   - Define the DiscoveryEvidenceRecord.
   - Implement discovery orchestration.
   - Establish initial analytical benchmarks.
   - Reproduce conventional symbolic regression baselines.

   **Milestone:** Reproducible baseline benchmark suite.
2. **Phase II — Evidence-gated discovery**

   Months 5–9
   - Integrate physical constraint screening.
   - Integrate identifiability-aware ranking.
   - Connect candidate models to numerical verification.
   - Implement uncertainty-aware validation.
   - Complete the ablation experiments.
   - Prepare the first manuscript.

   **Milestone:** Demonstrated performance comparison between conventional and evidence-gated discovery.
3. **Phase III — Autonomous experimentation**

   Months 10–15
   - Implement optimal experimental design.
   - Develop model discrimination workflows.
   - Introduce optional AI-assisted discovery.
   - Implement iterative discovery and experiment selection.
   - Benchmark against autonomous discovery approaches.
   - Release the first research-grade public version.

   **Milestone:** Working closed-loop discovery prototype.
4. **Phase IV — Generalization and commercialization**

   Months 16–24
   - Extend to PDE and coupled-system discovery.
   - Evaluate additional scientific domains.
   - Develop the stable Python API and MCP interface.
   - Introduce commercial licensing and enterprise workflows.
   - Publish the integrated methodology.
   - Recruit research collaborators and pilot users.

   **Milestone:** A research-validated scientific discovery platform with an initial commercial offering.

## **7.1 Milestone acceptance criteria**

I would establish measurable gates instead of treating completion of software features as proof of research progress.

| Milestone                  | Minimum evidence                                                   |
| -------------------------- | ------------------------------------------------------------------ |
| M1: Baselines              | Independent reproduction of selected benchmark results             |
| M2: Discovery engine       | Multiple discovery algorithms using one common candidate interface |
| M3: Physical screening     | Measured reduction in invalid candidate equations                  |
| M4: Identifiability        | Demonstrated ability to flag poorly identifiable models            |
| M5: Numerical verification | Candidate models executable and independently testable             |
| M6: Validation             | Independent holdout evaluation and uncertainty reporting           |
| M7: Autonomous loop        | Repeated experiment selection with measurable information gain     |
| M8: Commercial release     | Documented workflows, API stability, installation and support      |

I would not set arbitrary accuracy targets before establishing baseline performance. First measure the baselines, then pre-register meaningful improvement thresholds.

# **8. Experimental governance and scientific credibility**

This area deserves special attention because Rosolver is intended to make scientific reliability one of its central propositions.

The recent 2026 V&V framework for scientific machine learning emphasizes that verification, calibration, validation, uncertainty quantification and reproducibility must be considered throughout model development.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://doi.org\&sz=32)

DOI



I would implement the following governance principles.

### **8.1 Independent evaluation**

The system that discovers a candidate must not control its final evaluation.

Use separate evaluation code and, where possible, independently implemented numerical references.

### **8.2 Data leakage prevention**

Maintain three distinct data roles:

- Discovery data: used to generate equations.
- Calibration data: used to estimate parameters.
- Validation data: used for independent evaluation.

For time-dependent or experimental systems, split by experimental run or operating condition, not merely random rows.

### **8.3 Reproducibility**

Every experiment should record:

- Dataset hashes.
- Dataset provenance.
- Random seeds.
- Discovery algorithm and configuration.
- Software versions.
- Hardware and computational budget.
- Candidate equations.
- Calibration results.
- Verification and validation outcomes.
- Evidence record hashes.

### **8.4 Negative results**

Do not discard failed candidates.

Record why a candidate failed, which constraint rejected it and whether the failure was numerical, statistical or physical.

Failed discovery attempts can provide valuable scientific information.

### **8.5 Independent scientific review**

Introduce external reviewers for selected benchmark results.

The existing R1 → R2 claim workflow can provide a useful foundation, but scientific peer review must remain independent of the software's internal verdict.

# **9. Publication strategy**

I would develop the publications in a deliberate sequence. Each paper should answer a different scientific question and produce evidence needed for the next one.

## **Paper 1 — The foundational methodology**

Highest priority

**Proposed title:**

*Evidence-Gated Scientific Equation Discovery: Integrating Physical Constraints, Identifiability, Verification and Validation.*

Research contribution:

- Formalize the evidence-gated discovery methodology.
- Define the candidate lifecycle.
- Introduce the DiscoveryEvidenceRecord.
- Establish benchmark protocols.
- Compare conventional and integrated discovery.
- Conduct component ablation studies.

Potential journals:

- Machine Learning: Science and Technology — particularly relevant to trustworthy scientific ML.
- Computer Methods in Applied Mechanics and Engineering.
- Journal of Computational Science.

The strongest target depends on the experimental results and the depth of the methodological contribution.

## **Paper 2 — Identifiability-aware discovery**

**Proposed title:**

*Identifiability-Aware Symbolic Regression for Reliable Scientific Model Discovery.*

Research contribution:

- Candidate parameter identifiability.
- Sensitivity-informed model ranking.
- Parameter uncertainty.
- Competing model discrimination.
- Generalization under sparse observations.

Potential journals:

- *SIAM Journal on Scientific Computing*.
- *Journal of Computational Physics*.
- *Inverse Problems*.

## **Paper 3 — Autonomous scientific experimentation**

**Proposed title:**

*Closing the Loop Between Scientific Equation Discovery and Optimal Experimental Design.*

Research contribution:

- Active experiment selection.
- Model discrimination.
- Information gain.
- Adaptive data acquisition.
- Experimental efficiency.

Potential journals:

- *Nature Machine Intelligence*.
- *Machine Learning: Science and Technology*.
- *Artificial Intelligence*.

These are ambitious targets, not predictions of acceptance.

## **Paper 4 — The software and reproducibility contribution**

**Proposed title:**

*Rosolver: An Open Framework for Reproducible and Evidence-Based Scientific Equation Discovery.*

Research contribution:

- Software architecture.
- Scientific workflow.
- Benchmark implementation.
- Reproducible execution.
- Evidence records.
- API and CLI.
- Independent reproduction examples.

Potential venues:

- *Journal of Open Source Software*.
- *Journal of Open Research Software*.
- *SoftwareX*.

## **Paper 5 — A domain-specific scientific demonstration**

Once the methodology has matured, apply it to a genuinely difficult engineering problem.

I would choose ice accretion and shedding.

This would demonstrate that Rosolver is not merely a benchmark framework for recovering equations from synthetic data, but can contribute to new scientific understanding.

### **Publication sequence**

1. **Months 4–9**

   Paper 1: Foundational evidence-gated methodology.
2. **Months 8–13**

   Paper 2: Identifiability-aware discovery.
3. **Months 12–18**

   Paper 3: Autonomous experimental design.
4. **Months 15–21**

   Paper 4: Rosolver software and reproducibility.
5. **Months 18–24+**

   Paper 5: Engineering application and independent validation.

The papers can overlap in preparation, but avoid dividing one set of results into several minimally different publications.

# **10. Commercialization strategy**

I would commercialize Rosolver as a research and engineering platform, not as a generic AI assistant.

There are three possible customer groups.

[¿Qué es el problema de Navier-Stokes que OpenAI dijo haber resuelto? | TN](https://images.openai.com/static-rsc-4/oasc0h6SpSNDN6rOWVdT4RCsEgtiXqqeRBptNuoKdYGEg4TeddyhG8H9ZHrft2CQAiWzHdugkCx7yhKauCQSjZEhcmImP3IPv_pF_p_JswfdHvz-9Kw_72uEdhDzD-6VRH8p_AlB59uf3is51bObbT8_u7EMhZDqch9Jyo4iYpc?purpose=inline)

**A. Universities and research laboratories**

Needs:

- Equation discovery.
- Experimental analysis.
- Reproducible research.
- Scientific reporting.
- Benchmarking.

Product: Rosolver Research.

[FLOEFD for Creo | Embedded CFD Simulation for Faster, Accurate Design | Siemens](https://images.openai.com/static-rsc-4/MyPMEowlH3SvRvcZQ8M95XVPFs5twh7C9ij8ofHqJEbySMP9awO5TPDpqr9xUX9PSGOPal_JBS5fqGscWDpC_QEnkWkDYz8evKyiTPNCoQqyREud28X15Hr6reQ_YjIXPcJNxa-GbSUZnQ_YHlLPz4n_2NTG_UXRN22WH6t4jmc?purpose=inline)

**B. Engineering and R&D organizations**

Needs:

- Model calibration.
- Parameter identification.
- Reduced-order models.
- Verification and validation.
- Engineering design support.

Product: Rosolver Engineering.

[Career Areas | Lawrence Livermore National Laboratory](https://images.openai.com/static-rsc-4/xZe7Q2zDDEOANVAhTfJBGINIl4_UZKCRbpQ1DHa8UoHkiaMM0WbXQ1XBEUHjRZcLH9IYdX2AM7WBmCfDOEq6VetxPgpIdTh2moSuslFlALG1ERpRz3-2Tg1w1rnl3_tfM8JKvYNH3X68h38HWAewsG4raoWumgDm2oPkr08pEHs?purpose=inline)

**C. Scientific software developers and AI laboratories**

Needs:

- Programmatic model discovery.
- MCP integration.
- Automated scientific workflows.
- Evidence generation.
- CI/CD integration.

Product: Rosolver API and Enterprise.

## **10.1 Proposed product editions**

| Edition     | Intended user          | Capabilities                                                 |
| ----------- | ---------------------- | ------------------------------------------------------------ |
| Community   | Individual researchers | Core solvers, basic discovery, local workflows               |
| Research    | Academic groups        | Advanced discovery, calibration, V&V and reporting           |
| Engineering | Industrial R&D         | External solver integration, advanced validation, ROM        |
| Enterprise  | Organizations          | Private deployment, collaboration, governance and automation |

I would retain a meaningful open-source core.

The commercially valuable components could be:

- Enterprise collaboration and project governance.
- Advanced autonomous discovery workflows.
- Managed benchmark infrastructure.
- Enterprise solver integrations.
- Private deployment and support.
- Large-scale computational execution.

Do not put the fundamental scientific verification methodology behind a paywall simply to create artificial product differentiation. Its credibility benefits from independent scrutiny and reproducibility.

## **10.2 Commercial validation before extensive product development**

Before investing in a large user interface or cloud infrastructure, obtain feedback from:

1. Three university research groups.
2. Two computational engineering organizations.
3. Two scientific software or AI research teams.

Ask them to test a specific workflow, such as discovering and validating a heat-transfer equation.

Measure:

- Time saved.
- Reduction in manual verification work.
- Reproducibility improvements.
- Ease of integrating existing datasets.
- Willingness to adopt or pay for the workflow.

A desktop application is not the immediate priority. The CLI, Python API and MCP server provide a suitable initial product surface.

# **11. Risks and research safeguards**

| Risk                                                | Consequence                         | Mitigation                                              |
| --------------------------------------------------- | ----------------------------------- | ------------------------------------------------------- |
| Overly broad ambition                               | Development becomes fragmented      | Keep discovery as the primary research objective        |
| Benchmark overfitting                               | Inflated performance claims         | Blind holdouts and external benchmarks                  |
| Dimensional constraints mistaken for physical truth | False scientific confidence         | Separate admissibility from validation                  |
| Circular verification                               | Candidate approves itself           | Independent evaluation implementations                  |
| Excessive AI autonomy                               | Unreproducible scientific decisions | Deterministic scientific acceptance gates               |
| Computational cost                                  | Poor scalability                    | Staged screening and resource budgets                   |
| Weak experimental evidence                          | Limited scientific impact           | Secure independent data and collaborations              |
| Novelty overlap                                     | Weak publication contribution       | Continuous literature review and precise novelty claims |

One particular risk deserves emphasis.

**Rosolver must never turn scientific evidence into a binary trust score without retaining the underlying evidence.**

A model can pass several tests and still be wrong.

A good scientific platform should expose that uncertainty rather than conceal it.

# **12. Immediate execution plan: first 90 days**

I would resist implementing everything in the roadmap immediately.

The first 90 days should establish the scientific foundation and produce a working research prototype.

## **First 90 days**

**Days 1–30: Formalization**

Research

- Freeze the primary research question and hypotheses.
- Review SRBench, LLM-SRBench and Science-Gym.
- Define the evidence-gated discovery methodology.
- Specify DiscoveryEvidenceRecord.
- Select the first 10–15 benchmark systems.
- Document baseline experimental protocols.

**Days 31–60: Implementation**

Engineering

- Introduce the discovery orchestration module.
- Integrate multiple discovery methods through one candidate interface.
- Connect dimensional and physical screening.
- Integrate identifiability diagnostics.
- Connect candidates to existing calibration and verification.
- Generate initial evidence records.

**Days 61–90: Experimental evaluation**

Research validation

- Run conventional symbolic regression baselines.
- Run Rosolver evidence-gated discovery.
- Conduct initial ablation experiments.
- Test noisy and out-of-distribution observations.
- Evaluate reproducibility across random seeds.
- Prepare initial research figures and manuscript outline.

## **12.1 First demonstrator**

I would choose transient heat conduction as the first complete demonstration.

It is sufficiently simple to establish mathematical ground truth, but rich enough to test the discovery pipeline.

Start with:

\\[ \rho c_p \frac{\partial T}{\partial t} = \nabla\cdot(k\nabla T)+Q \\]

Then progressively investigate:

1. Discovery of thermal conductivity relationships.
2. Discovery of temperature-dependent material properties.
3. Parameter identification.
4. Recovery of transient governing relationships.
5. Numerical verification using manufactured solutions.
6. Independent validation using held-out observations.
7. Uncertainty and extrapolation assessment.

This would reuse Rosolver's existing heat-transfer, FVM, calibration and verification capabilities.

Do not begin with a complicated multiphysics problem. First demonstrate that the methodology works on a controlled system.

# **13. Research resources and literature**

These should form the initial reading list for the research programme.

| Resource                                                                                                                            | Why it matters                                        |
| ----------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------- |
| [SRBench](https://cavalab.org/symbolic-regression/?utm_source=chatgpt.com)                                                          | Established symbolic regression benchmarking          |
| [LLM-SRBench](https://proceedings.mlr.press/v267/shojaee25a.html?utm_source=chatgpt.com)                                            | Equation discovery using language models              |
| [Science-Gym](https://doi.org/10.1007/s10994-025-06914-x?utm_source=chatgpt.com)                                                    | Autonomous scientific discovery and experiment design |
| [Verification and validation for trustworthy scientific ML (2026)](https://doi.org/10.1088/2632-2153/ae59ec?utm_source=chatgpt.com) | Scientific credibility and V&V methodology            |
| [Comprehensive symbolic regression survey (2026)](https://doi.org/10.1007/s11831-026-10681-w?utm_source=chatgpt.com)                | Contemporary methods and research gaps                |
| [Governing equation discovery in geosciences](https://www.nature.com/articles/s43247-024-01760-6?utm_source=chatgpt.com)            | Practical scientific equation discovery               |

The 2026 V&V publication is particularly important. Read it before finalizing Rosolver's research methodology because it provides a contemporary framework against which your proposed contribution should be distinguished.

# **14. Final strategic decisions**

Here is how I would allocate development effort.

Proposed R&D allocation

Indicative allocation of effort during the first 12 months.

Benchmarking and experiments

Commercial validation

Discovery methodology

Evidence and V&V

Software engineering

My priorities would be:

1. Establish scientific credibility before introducing autonomous agents.
2. Build the benchmark suite before claiming improved discovery.
3. Integrate existing Rosolver modules rather than rewriting them.
4. Make the evidence record a first-class scientific artifact.
5. Publish the methodology independently of commercial success.
6. Introduce active experimental design as the next major research extension.

## **My most important recommendation**

I would give Rosolver a research identity beyond symbolic regression.

There is an important distinction:

- Symbolic regression discovers mathematical expressions.
- Scientific modelling establishes mathematical representations of physical systems.
- Verification establishes whether the computational implementation solves the intended mathematical problem.
- Validation establishes whether the model adequately represents the physical system for its intended purpose.
- Scientific discovery investigates whether the resulting model provides new, defensible knowledge.

**Rosolver should connect all five.**

The real ambition should be to establish a framework in which a scientific discovery is not simply an equation generated by an algorithm, but an equation accompanied by a reproducible chain of mathematical, computational and empirical evidence.

That is a research programme worth pursuing, and it also gives the software a meaningful commercial identity.

## **The next concrete deliverable**

**Rosolver v0.3 — Scientific Discovery Engine**

I recommend making the next development specification focus exclusively on:

1. Discovery orchestration.
2. Unified candidate representation.
3. Physical admissibility screening.
4. Identifiability-aware ranking.
5. Verification and validation integration.
6. DiscoveryEvidenceRecord.
7. Benchmark execution and comparative evaluation.

**Release objective:** A researcher should be able to provide observations, discover candidate equations, evaluate them against independent scientific criteria and obtain a reproducible evidence report through one CLI workflow.

This is the foundation I would establish before pursuing the larger autonomous discovery ambitions.
