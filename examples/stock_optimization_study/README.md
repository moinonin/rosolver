# Stock-Quantity Optimization Study

Determines the profit-maximising stock quantity for a business that buys a product at a
fixed cost, sells it at a mark-up, and funds the first purchase from a limited starting
capital.

## Model

For a purchase batch `Q`:

- selling price: `p = c (1 + m)`
- profit rate: `pi(Q) = (p - c) D - S D / Q - h c Q / 2`
- economic order quantity: `Q_eoq = sqrt(2 S D / (h c))`
- capital ceiling: `Q_cap = (K - S) / c`
- constrained optimum: `Q* = min(Q_eoq, Q_cap, D H)`

where `c` is the unit cost, `m` the mark-up, `D` the sale rate, `K` the starting capital,
`S` the fixed order cost, `h` the daily holding-cost rate, and `H` the planning horizon.

The analytic result is cross-checked against a day-by-day `(R, Q)` inventory and cash-flow
simulation that tracks stock-outs, ordering fees, holding costs, terminal stock, and ROI.

## Run

```bash
python -m examples.stock_optimization_study.run_study
python -m examples.stock_optimization_study.run_study --output outputs/stock_optimization_study
python -m examples.stock_optimization_study.run_study --quick
```

Outputs (`outputs/stock_optimization_study/`, SHA-256 `Project` workspace):

- `project.json` & `logs/ledger.jsonl` — hash-verified model provenance and execution ledger
- `models/markup_inventory_cycle.yaml` — validated continuous-cycle ODE & algebraic EOQ `Model`
- `claims/manifest.yaml` & `claims/rounds/round_001.json` — deterministic claim audit record
- `reports/final_report.md` — full study with tables, figures, findings, and limitations
- `reports/final_report.manifest.json` — machine-readable report manifest
- `reports/figures/*.png` — profit curve, capital sensitivity, batch drivers, cost-regime heatmap,
  scenario trajectories, tornado chart, and stochastic-demand robustness
- `summary.json` — workspace-relative paths, parameters, symbolic/ODE/claim audits, scenarios, and checks

## Interpretation

`Q*` is the amount to buy per replenishment batch, not the average level on the shelf.
Average stock is roughly `Q*/2` when demand is steady. Reorder when stock plus on-order
quantity falls to the lead-time demand plus a safety buffer. If the capital ceiling is
below `Q_eoq`, the business cannot reach the unconstrained optimum and should either
raise capital or accept more frequent, smaller orders.

## What changes the batch quantity?

Capital is **not** the main input. The batch is the EOQ unless capital or the horizon
binds:

| Input | Effect on Q* |
| --- | --- |
| Sale rate `D` | rises with elasticity +0.5 |
| Order cost `S` | rises with elasticity +0.5 |
| Purchase price `c` | falls with elasticity -0.5 |
| Holding rate `h` | falls with elasticity -0.5 |
| Mark-up `m` | **no effect** (profit only) |
| Starting capital `K` | **no effect while non-binding**; caps at `(K-S)/c` |
| Horizon `H` | no effect unless `D·H` is the limiting ceiling |

Capital stops binding at `K = S + c·Q_eoq`. In the base case that is
`$250 + 12 × 1,443.4 = $17,570.5`, so at `$25,000` capital has no influence on the
optimal batch. Mark-up changes how much each unit earns, not how many units to order.

