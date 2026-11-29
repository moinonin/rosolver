"""
Optimal stock quantity for a mark-up business under a starting-capital constraint.

The business buys a product at ``unit_cost``, sells it at ``unit_cost * (1 + markup)``,
faces a constant sale rate ``demand_rate``, pays a fixed ``order_cost`` per purchase
batch, and pays a daily ``holding_rate`` on the capital tied up in inventory. It has
``starting_capital`` available to fund the first purchase.

End-to-end Rosolver pipeline demonstrated in this study:
  1. Declarative ``Model`` validation (``model.yaml``) & SHA-256 ``Project`` workspace
  2. First-principles symbolic & dimensional closure (``formulate`` over ``USD, Item, T``)
  3. Euler dimensional homogeneity & marginal scale-balance audits (``rosolver.claims``)
  4. Continuous-time single-cycle ``ODESystem`` + ``EventSpec`` reorder trigger & invariant audit
  5. Discrete daily ``(R, Q)`` inventory & double-entry cash-flow simulation (all lead times L >= 0)
  6. Integer-cycle exact trapezoidal validation (``ValidationStudy``) & claim audit (``ClaimAuditEngine``)
  7. Scenario, parameter tornado, capital-binding regime, & stochastic-demand robustness charts
  8. Reproducible ``ScientificReport`` (Markdown + JSON manifest) & relative-path JSON summary

Model (steady-state, per unit time)::

    selling_price      p = (1 + m) c
    unit_margin        p - c = m c
    profit_rate(Q)     pi(Q) = (p - c) D - S D / Q - h c Q / 2
    unconstrained EOQ  Q_eoq = sqrt(2 S D / (h c))
    capital cap        Q_cap = (K - S) / c
    constrained opt    Q*    = min(Q_eoq, Q_cap, D H)

Usage:
    python -m examples.stock_optimization_study.run_study
    python -m examples.stock_optimization_study.run_study --output outputs/stock_optimization_study
    python -m examples.stock_optimization_study.run_study --quick
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import platform
import shutil
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import rosolver
from rosolver import (
    ClaimAuditEngine,
    ClaimKind,
    ClaimManifest,
    ClaimSpec,
    Dimension,
    EventSpec,
    Model,
    Project,
    ScientificReport,
    ValidationStudy,
    VerificationStatus,
    audit_ode_invariants,
    check_equation_scales,
    check_homogeneity_elasticities,
    formulate,
    standardize_result,
)

CURRENCY = "$"
DEFAULT_OUTPUT = Path("outputs/stock_optimization_study")
MODEL_PATH = Path(__file__).resolve().parent / "model.yaml"


# ---------------------------------------------------------------------------
# Parameters and closed-form economics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StockParameters:
    """Economic parameters of a single-product, mark-up resale business."""

    unit_cost: float = 12.00          # c: purchase price per unit
    markup: float = 0.35              # m: mark-up as a fraction of unit cost
    demand_rate: float = 40.0         # D: units sold per day
    starting_capital: float = 25_000.0  # K: cash available to fund stock
    order_cost: float = 250.0         # S: fixed cost per purchase batch
    holding_rate: float = 0.0008      # h: daily holding cost per unit of stock value
    horizon_days: int = 365           # H: planning horizon
    lead_time_days: int = 5           # L: supplier lead time
    safety_days: float = 1.0          # extra days of cover held as reorder buffer
    salvage_fraction: float = 1.0     # terminal stock valued at cost (1.0 = full credit)
    cash_holding_share: float = 1.0   # share of holding cost paid daily from cash in [0, 1]

    def __post_init__(self) -> None:
        if not self.unit_cost > 0:
            raise ValueError("unit_cost must be positive")
        if not self.markup > -1:
            raise ValueError("markup must be greater than -1")
        if not self.demand_rate > 0:
            raise ValueError("demand_rate must be positive")
        if not self.starting_capital >= 0:
            raise ValueError("starting_capital must be non-negative")
        if not self.order_cost >= 0:
            raise ValueError("order_cost must be non-negative")
        if not self.holding_rate >= 0:
            raise ValueError("holding_rate must be non-negative")
        if not self.horizon_days > 0:
            raise ValueError("horizon_days must be positive")
        if not 0 <= self.lead_time_days < self.horizon_days:
            raise ValueError("lead_time_days must be in [0, horizon_days)")
        if not self.safety_days >= 0:
            raise ValueError("safety_days must be non-negative")
        if not 0 <= self.salvage_fraction <= 1:
            raise ValueError("salvage_fraction must be in [0, 1]")
        if not 0 <= self.cash_holding_share <= 1:
            raise ValueError("cash_holding_share must be in [0, 1]")

    @property
    def selling_price(self) -> float:
        return self.unit_cost * (1.0 + self.markup)

    @property
    def unit_margin(self) -> float:
        return self.selling_price - self.unit_cost

    @property
    def max_initial_stock(self) -> float:
        """Largest first batch whose purchase and order fee fit inside starting capital."""
        return max(0.0, (self.starting_capital - self.order_cost) / self.unit_cost)

    @property
    def reorder_point(self) -> float:
        """Inventory position that triggers a replenishment order."""
        return self.demand_rate * (self.lead_time_days + self.safety_days)

    @property
    def horizon_demand(self) -> float:
        return self.demand_rate * self.horizon_days


def analytic_eoq(params: StockParameters) -> float:
    """Unconstrained economic order quantity (handles zero order/holding cost limits cleanly)."""
    if params.order_cost == 0.0:
        return 0.0
    if params.holding_rate == 0.0:
        return float("inf")
    return math.sqrt(
        2.0 * params.order_cost * params.demand_rate / (params.holding_rate * params.unit_cost)
    )


def analytic_profit_rate(params: StockParameters, order_qty: float) -> float:
    """Steady-state profit per day for an order quantity ``order_qty``."""
    q = float(order_qty)
    if q <= 0.0:
        if q == 0.0 and params.order_cost == 0.0:
            return params.unit_margin * params.demand_rate
        raise ValueError("order_qty must be positive")
    if math.isinf(q):
        if params.holding_rate == 0.0:
            return params.unit_margin * params.demand_rate
        return float("-inf")
    return (
        params.unit_margin * params.demand_rate
        - params.order_cost * params.demand_rate / q
        - 0.5 * params.holding_rate * params.unit_cost * q
    )


def analytic_horizon_profit(params: StockParameters, order_qty: float) -> float:
    """Steady-state horizon profit (profit rate multiplied by horizon length)."""
    return analytic_profit_rate(params, order_qty) * params.horizon_days


def analytic_optimum(params: StockParameters) -> Dict[str, Any]:
    """Closed-form optimum under the starting-capital and horizon-demand ceilings."""
    eoq = analytic_eoq(params)
    cap = params.max_initial_stock
    q_star = min(eoq, cap, params.horizon_demand)
    capital_binding = cap < eoq
    if q_star <= 0.0:
        profit_rate = (
            params.unit_margin * params.demand_rate
            if (params.order_cost == 0.0 and cap > 0.0)
            else 0.0
        )
        return {
            "q_eoq": eoq,
            "q_cap": cap,
            "q_star": 0.0,
            "capital_binding": capital_binding,
            "profit_rate": profit_rate,
            "profit_horizon": profit_rate * params.horizon_days,
            "cycle_days": 0.0,
            "annual_orders": 0.0,
        }
    profit_rate = analytic_profit_rate(params, q_star)
    return {
        "q_eoq": eoq,
        "q_cap": cap,
        "q_star": q_star,
        "capital_binding": capital_binding,
        "profit_rate": profit_rate,
        "profit_horizon": profit_rate * params.horizon_days,
        "cycle_days": q_star / params.demand_rate,
        "annual_orders": 365.0 * params.demand_rate / q_star,
    }


def batch_elasticity(params: StockParameters, field: str, rel_step: float = 1e-3) -> float:
    """Elasticity of the closed-form batch quantity with respect to one input.

    A value of +0.5 means a 10% increase in the input raises Q* by about 5%.
    """
    base = float(getattr(params, field))
    if base == 0.0:
        return 0.0
    step = base * rel_step
    if field in ("horizon_days",):
        step = max(1.0, round(step))
    low = replace(params, **{field: base - step})
    high = replace(params, **{field: base + step})
    q_low = analytic_optimum(low)["q_star"]
    q_high = analytic_optimum(high)["q_star"]
    if q_low <= 0.0 or q_high <= 0.0:
        return 0.0
    return (math.log(q_high) - math.log(q_low)) / (math.log(base + step) - math.log(base - step))


def build_driver_rows(params: StockParameters) -> List[Dict[str, Any]]:
    """Explain how each input enters the optimal batch quantity."""
    specs = [
        ("Purchase price c", "unit_cost", "EOQ driver: dearer stock → smaller batch"),
        ("Sale rate D", "demand_rate", "EOQ driver: faster sales → larger batch"),
        ("Order cost S", "order_cost", "EOQ driver: costlier orders → larger batch"),
        ("Holding rate h", "holding_rate", "EOQ driver: costlier holding → smaller batch"),
        ("Mark-up m", "markup", "Profit only: does not change Q*"),
        ("Starting capital K", "starting_capital", "Ceiling only: no effect while K ≥ S + c·EOQ"),
        ("Horizon H", "horizon_days", "Demand ceiling only: binds if D·H < EOQ"),
    ]
    rows: List[Dict[str, Any]] = []
    for label, field, role in specs:
        base = float(getattr(params, field))
        low_value = base * 0.75
        high_value = base * 1.25
        if field == "horizon_days":
            low_value = max(1, int(round(low_value)))
            high_value = int(round(high_value))
        q_low = analytic_optimum(replace(params, **{field: low_value}))["q_star"]
        q_high = analytic_optimum(replace(params, **{field: high_value}))["q_star"]
        rows.append(
            {
                "label": label,
                "field": field,
                "role": role,
                "elasticity": batch_elasticity(params, field),
                "low_value": low_value,
                "high_value": high_value,
                "q_low": q_low,
                "q_high": q_high,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# First-principles Rosolver symbolic & dimensional formulation
# ---------------------------------------------------------------------------


def derive_eoq_symbolically(params: StockParameters) -> Dict[str, Any]:
    """Derive EOQ scaling via Rosolver's Chain-Rule + Dimensional Closure + Euler Homogeneity."""
    # 1. Dimensional closure over custom Operations-Research base dimensions (USD, Item, T):
    #    Phi_ord = S * D  has dimension [USD * Item / T]
    #    h_hold  = h * c  has dimension [USD / (Item * T)]
    #    Target  Q        has dimension [Item] -> unique zero-nullity monomial sqrt(Phi_ord / h_hold)
    derivation = formulate(
        relations=["Q = fn(Phi_ord, h_hold)"],
        dims={
            "Q": "Item",
            "Phi_ord": "USD*Item/T",
            "h_hold": "USD/(Item*T)",
        },
        target="Q",
        wrt="Phi_ord",
        zero_initials=True,
    )

    # 2. Verify full 4-parameter + mark-up Euler dimensional elasticity sum rule D * E == d_Q
    homogeneity = check_homogeneity_elasticities(
        target_dim=Dimension.parse("Item"),
        input_dims={
            "S": Dimension.parse("USD"),
            "D": Dimension.parse("Item/T"),
            "h": Dimension.parse("1/T"),
            "c": Dimension.parse("USD/Item"),
            "m": Dimension.dimensionless(),
        },
        elasticities={"S": 0.5, "D": 0.5, "h": -0.5, "c": -0.5, "m": 0.0},
        tol=1e-9,
    )

    # 3. Verify marginal first-order condition scale balance S*D/Q^2 - 0.5*h*c = 0 at Q = Q_eoq
    q_eoq = analytic_eoq(params)
    foc_scales = check_equation_scales(
        "S * D / Q**2 - 0.5 * h * c = 0",
        dims={
            "S": "USD",
            "D": "Item/T",
            "Q": "Item",
            "h": "1/T",
            "c": "USD/Item",
        },
        operating_envelope={
            "S": params.order_cost,
            "D": params.demand_rate,
            "Q": q_eoq,
            "h": params.holding_rate,
            "c": params.unit_cost,
        },
    )

    return {
        "derivation": derivation,
        "homogeneity": homogeneity,
        "foc_scales": foc_scales,
    }


# ---------------------------------------------------------------------------
# Day-by-day (R, Q) inventory & double-entry cash-flow simulation
# ---------------------------------------------------------------------------


def simulate_policy(
    params: StockParameters,
    order_qty: float,
    demand: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Simulate a periodic-review ``(R, Q)`` policy for ``horizon_days`` days.

    Fixes and guarantees:
      - Supports all supplier lead times ``0 <= lead_time_days < horizon_days``: an order
        placed at the close of day ``d`` arrives after ``lead_time_days`` days of demand
        (immediately at close of day ``d`` when ``lead_time_days == 0``, or at close of
        day ``d + L`` ready for day ``d + L + 1`` when ``L >= 1``).
      - Uses standard inventory-position ``(R, Q)`` control without artificially blocking
        multi-order pipelines when ``Q < D * L``, and tapers the reorder trigger over the
        final ``L + safety_days`` days so unneeded end-of-horizon batches are not ordered.
      - Uses 2nd-order daily midpoint (trapezoidal) inventory for holding-cost accrual,
        deducts ``cash_holding_share`` out-of-pocket holding cost from daily ``cash``,
        and credits paid in-transit ``on_order_total`` in ``profit_path`` so double-entry
        stock vs. flow profit reconciles to machine precision at every day ``0..H``.
    """
    q = float(order_qty)
    if q <= 0.0:
        raise ValueError("order_qty must be positive")
    cap = params.max_initial_stock
    if q > cap + 1e-9:
        raise ValueError(f"order_qty={q:.2f} exceeds the affordable first batch {cap:.2f}")

    if demand is not None:
        demand_arr = np.asarray(demand, dtype=float)
        if demand_arr.shape != (params.horizon_days,):
            raise ValueError("demand must provide exactly one value per horizon day")
        if np.any(demand_arr < 0.0):
            raise ValueError("demand values must be non-negative")
    else:
        demand_arr = None

    c, s, h = params.unit_cost, params.order_cost, params.holding_rate
    p = params.selling_price
    salv = params.salvage_fraction
    phi_cash = params.cash_holding_share
    reorder_point = params.reorder_point
    horizon = params.horizon_days
    lead = params.lead_time_days

    arrivals = np.zeros(horizon + lead + 2, dtype=float)

    # Initial purchase: cash leaves immediately, stock is available on day 0.
    initial_outlay = c * q + s
    if initial_outlay > params.starting_capital + 1e-6:
        raise ValueError("initial purchase plus order fee exceeds starting capital")

    cash = params.starting_capital - initial_outlay
    inventory = q
    on_order_total = 0.0
    orders_placed = 1
    purchase_spend = c * q
    order_fees = s
    holding_cost = 0.0
    imputed_holding_cost = 0.0
    revenue = 0.0
    units_sold = 0.0
    stockout_units = 0.0
    lost_sales_value = 0.0
    deferred_reorders = 0
    mid_inventory_sum = 0.0

    profit_0 = cash + (inventory + on_order_total) * c * salv - params.starting_capital
    flow_0 = -order_fees - c * (1.0 - salv) * (inventory + on_order_total)
    max_ledger_discrepancy = abs(profit_0 - flow_0)

    inventory_path = [inventory]
    cash_path = [cash]
    profit_path = [profit_0]

    for day in range(1, horizon + 1):
        daily_demand = float(demand_arr[day - 1]) if demand_arr is not None else params.demand_rate
        inv_before = inventory
        sold = min(inventory, daily_demand)
        inventory -= sold
        units_sold += sold
        revenue += sold * p
        cash += sold * p
        shortfall = daily_demand - sold
        if shortfall > 0.0:
            stockout_units += shortfall
            lost_sales_value += shortfall * p

        # Trapezoidal (midpoint) daily holding cost on on-hand stock
        mid_inv = 0.5 * (inv_before + inventory)
        mid_inventory_sum += mid_inv
        daily_hold = mid_inv * c * h
        holding_cost += daily_hold
        cash -= phi_cash * daily_hold
        imputed_holding_cost += (1.0 - phi_cash) * daily_hold

        # Deliveries scheduled to arrive after `lead` full days of demand
        if arrivals[day] > 0.0:
            inventory += arrivals[day]
            on_order_total -= arrivals[day]
            arrivals[day] = 0.0

        # Periodic-review (R, Q) replenishment check
        remaining_days = horizon - day
        can_arrive_in_time = (day + lead) < horizon
        if remaining_days > lead + params.safety_days:
            needs_reorder = (inventory + on_order_total) <= (reorder_point + 1e-12)
        else:
            # End-of-horizon taper: only reorder if stock + pipeline won't cover expected remaining demand
            needs_reorder = (inventory + on_order_total) < (params.demand_rate * remaining_days - 1e-9)

        if can_arrive_in_time and needs_reorder:
            if cash >= c * q + s - 1e-9:
                cash -= c * q + s
                purchase_spend += c * q
                order_fees += s
                orders_placed += 1
                if lead == 0:
                    inventory += q
                else:
                    arrivals[day + lead] += q
                    on_order_total += q
            else:
                deferred_reorders += 1

        # Double-entry economic profit (stock balance sheet == flow income statement)
        total_paid_stock = inventory + on_order_total
        profit_stock = (
            cash + total_paid_stock * c * salv - params.starting_capital - imputed_holding_cost
        )
        profit_flow = (
            (p - c) * units_sold
            - order_fees
            - holding_cost
            - c * (1.0 - salv) * total_paid_stock
        )
        max_ledger_discrepancy = max(max_ledger_discrepancy, abs(profit_stock - profit_flow))

        inventory_path.append(inventory)
        cash_path.append(cash)
        profit_path.append(profit_stock)

    ending_inventory = inventory
    profit = profit_path[-1]
    total_demand = float(demand_arr.sum()) if demand_arr is not None else params.horizon_demand
    fill_rate = 1.0 - stockout_units / total_demand if total_demand > 0.0 else 1.0
    avg_inventory = mid_inventory_sum / float(horizon)
    roi = profit / params.starting_capital if params.starting_capital > 0.0 else float("inf")
    annualised_roi = (1.0 + roi) ** (365.0 / horizon) - 1.0 if roi > -1.0 else float("-inf")

    return {
        "feasible": True,
        "order_qty": q,
        "orders_placed": orders_placed,
        "units_sold": units_sold,
        "purchase_spend": purchase_spend,
        "order_fees": order_fees,
        "holding_cost": holding_cost,
        "revenue": revenue,
        "profit": profit,
        "stockout_units": stockout_units,
        "lost_sales_value": lost_sales_value,
        "deferred_reorders": deferred_reorders,
        "fill_rate": fill_rate,
        "ending_inventory": ending_inventory,
        "on_order_ending": on_order_total,
        "ending_cash": cash,
        "avg_inventory": avg_inventory,
        "peak_inventory": float(np.max(inventory_path)),
        "avg_capital_tied": avg_inventory * c,
        "capital_utilisation": (
            initial_outlay / params.starting_capital
            if params.starting_capital > 0.0
            else float("inf")
        ),
        "roi": roi,
        "annualised_roi": annualised_roi,
        "max_ledger_discrepancy": max_ledger_discrepancy,
        "inventory_path": inventory_path,
        "cash_path": cash_path,
        "profit_path": profit_path,
    }


def optimize_numeric(
    params: StockParameters,
    grid_points: int = 900,
) -> Dict[str, Any]:
    """Grid-search the simulated optimum (including exact integer-cycle candidates), then refine locally.

    Returns the best order quantity, its simulated metrics, and the scanned curve.
    """
    q_max = min(params.max_initial_stock, params.horizon_demand)
    if q_max <= 0.0:
        raise ValueError("starting capital cannot fund any positive initial stock")
    lo = max(1e-6, 0.02 * q_max)
    uniform_qs = np.linspace(lo, q_max, grid_points)

    # Include exact integer-cycle divisions Q_N = D*H / N inside [lo, q_max] so sawtooth peaks are never missed
    n_min = max(1, int(math.ceil(params.horizon_demand / q_max)))
    n_max = max(n_min, min(250, int(math.floor(params.horizon_demand / lo))))
    cycle_qs = np.array(
        [params.horizon_demand / float(n) for n in range(n_min, n_max + 1) if lo <= params.horizon_demand / float(n) <= q_max],
        dtype=float,
    )
    qs = np.unique(np.concatenate([uniform_qs, cycle_qs]))
    profits = np.array([simulate_policy(params, float(q))["profit"] for q in qs])
    best = int(np.argmax(profits))

    step = (q_max - lo) / max(grid_points - 1, 1)
    fine = np.unique(
        np.concatenate(
            [
                np.linspace(max(lo, qs[best] - step), min(q_max, qs[best] + step), 61),
                np.array([qs[best]]),
            ]
        )
    )
    fine_profits = np.array([simulate_policy(params, float(q))["profit"] for q in fine])
    fine_best = int(np.argmax(fine_profits))

    q_opt = float(fine[fine_best])
    return {
        "q_opt": q_opt,
        "profit": float(fine_profits[fine_best]),
        "metrics": simulate_policy(params, q_opt),
        "scan_q": qs,
        "scan_profit": profits,
    }


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------


def _style_axes(ax: plt.Axes, xlabel: str, ylabel: str, title: str) -> None:
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
    ax.grid(True, alpha=0.25, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_profit_curve(
    params: StockParameters,
    optimum: Dict[str, Any],
    analytic: Mapping[str, Any],
    path: Path,
) -> Path:
    q_max = min(params.max_initial_stock, params.horizon_demand)
    q_axis = np.linspace(max(1.0, 0.02 * q_max), q_max, 500)
    analytic_curve = np.array([analytic_horizon_profit(params, float(q)) for q in q_axis])

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(
        optimum["scan_q"],
        optimum["scan_profit"],
        color="#1f77b4",
        linewidth=2.4,
        label="Simulated profit (daily cash-flow model)",
    )
    ax.plot(
        q_axis,
        analytic_curve,
        color="#ff7f0e",
        linewidth=1.6,
        linestyle="--",
        label="Analytic steady-state profit",
    )
    ax.axvspan(q_max, q_max * 1.08, color="#d62728", alpha=0.10)
    ax.axvline(analytic["q_eoq"], color="#2ca02c", linestyle=":", linewidth=1.8, label=f"EOQ = {analytic['q_eoq']:,.0f}")
    ax.axvline(analytic["q_cap"], color="#d62728", linestyle="-.", linewidth=1.6, label=f"Capital cap = {analytic['q_cap']:,.0f}")
    ax.axvline(optimum["q_opt"], color="#111111", linewidth=1.8, label=f"Simulated optimum = {optimum['q_opt']:,.0f}")

    star = optimum["metrics"]
    ax.scatter([optimum["q_opt"]], [star["profit"]], s=110, color="#111111", zorder=5)
    ax.annotate(
        f"Q* = {optimum['q_opt']:,.0f} units\nprofit = {_money(star['profit'])}",
        xy=(optimum["q_opt"], star["profit"]),
        xytext=(18, -46),
        textcoords="offset points",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#999999", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#555555"),
    )
    y_max = max(float(np.max(analytic_curve)), float(np.max(optimum["scan_profit"])))
    ax.set_ylim(-0.16 * y_max, 1.05 * y_max)
    _style_axes(
        ax,
        "Order quantity Q (units per purchase batch)",
        f"Profit over {params.horizon_days} days ({CURRENCY})",
        "Profit vs. stock quantity — optimum and capital ceiling",
    )
    ax.legend(loc="lower center", fontsize=8.5)
    return _save(fig, path)


def plot_capital_sensitivity(params: StockParameters, path: Path) -> Path:
    capitals = np.linspace(max(3_000.0, 4.0 * params.order_cost), 60_000.0, 24)
    q_opt: List[float] = []
    profits: List[float] = []
    eoq = analytic_eoq(params)
    for capital in capitals:
        variant = replace(params, starting_capital=float(capital))
        analytic = analytic_optimum(variant)
        q_opt.append(analytic["q_star"])
        profits.append(simulate_policy(variant, analytic["q_star"])["profit"])

    fig, (ax_q, ax_p) = plt.subplots(1, 2, figsize=(12.4, 5.2))
    ax_q.plot(capitals, q_opt, color="#1f77b4", linewidth=2.4, marker="o", markersize=3.5, label="Constrained optimum Q*")
    ax_q.plot(capitals, (capitals - params.order_cost) / params.unit_cost, color="#d62728", linestyle="--", linewidth=1.4, label="Capital ceiling (K - S)/c")
    ax_q.axhline(eoq, color="#2ca02c", linestyle=":", linewidth=1.6, label=f"Unconstrained EOQ = {eoq:,.0f}")
    ax_q.set_ylim(bottom=0)
    _style_axes(ax_q, "Starting capital K", "Optimal order quantity Q* (units)", "Optimum stock vs. starting capital")
    ax_q.legend(fontsize=8)

    ax_p.plot(capitals, profits, color="#9467bd", linewidth=2.4, marker="o", markersize=3.5)
    _style_axes(ax_p, "Starting capital K", f"Profit over {params.horizon_days} days ({CURRENCY})", "Achievable profit vs. starting capital")
    return _save(fig, path)


def plot_batch_drivers(
    params: StockParameters,
    drivers: Sequence[Mapping[str, Any]],
    path: Path,
) -> Path:
    """Show which inputs move Q* and how capital only matters while it binds."""
    ordered = sorted(drivers, key=lambda r: abs(float(r["elasticity"])))
    fig, (ax_bar, ax_cap) = plt.subplots(1, 2, figsize=(13.0, 5.6))

    y = np.arange(len(ordered))
    values = [float(r["elasticity"]) for r in ordered]
    colors = ["#2ca02c" if v > 1e-6 else "#d62728" if v < -1e-6 else "#8c8c8c" for v in values]
    ax_bar.barh(y, values, color=colors, alpha=0.85, height=0.62)
    for i, value in enumerate(values):
        ax_bar.text(
            value + (0.02 if value >= 0 else -0.02),
            i,
            f"{value:+.2f}",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=8.5,
        )
    ax_bar.axvline(0.0, color="#333333", linewidth=1.0)
    ax_bar.set_yticks(y, [r["label"] for r in ordered])
    ax_bar.set_xlim(-0.72, 0.72)
    _style_axes(
        ax_bar,
        "Elasticity of Q* (percent change in Q* per percent change in input)",
        "",
        "What moves the optimal batch quantity",
    )

    eoq = analytic_eoq(params)
    threshold = params.order_cost + params.unit_cost * eoq
    capitals = np.linspace(max(params.order_cost * 2.0, 1_000.0), 30_000.0, 300)
    elasticities = np.where(
        capitals < threshold,
        capitals / np.maximum(capitals - params.order_cost, 1e-9),
        0.0,
    )
    ax_cap.plot(capitals, elasticities, color="#1f77b4", linewidth=2.4)
    ax_cap.axvline(threshold, color="#d62728", linestyle="--", linewidth=1.5)
    ax_cap.axhline(0.0, color="#333333", linewidth=0.8)
    ax_cap.annotate(
        f"stops binding at\nK = S + c·EOQ = {_money(threshold)}",
        xy=(threshold, 0.55),
        xytext=(-20, 0),
        textcoords="offset points",
        ha="right",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbbbbb"),
    )
    _style_axes(
        ax_cap,
        f"Starting capital K ({CURRENCY})",
        "Elasticity of Q* w.r.t. capital",
        "Capital matters only while it binds",
    )
    return _save(fig, path)


def plot_sensitivity_heatmap(params: StockParameters, path: Path) -> Path:
    holding_rates = np.geomspace(0.0002, 0.0025, 18)
    order_costs = np.linspace(40.0, 600.0, 16)
    grid = np.zeros((order_costs.size, holding_rates.size))
    for i, s in enumerate(order_costs):
        for j, h in enumerate(holding_rates):
            variant = replace(params, order_cost=float(s), holding_rate=float(h))
            grid[i, j] = analytic_optimum(variant)["q_star"]

    fig, ax = plt.subplots(figsize=(9.6, 6.2))
    contour = ax.contourf(holding_rates, order_costs, grid, levels=18, cmap="viridis")
    lines = ax.contour(holding_rates, order_costs, grid, levels=8, colors="white", linewidths=0.7, alpha=0.55)
    ax.clabel(lines, inline=True, fontsize=7, fmt="%.0f")
    ax.scatter([params.holding_rate], [params.order_cost], color="#ff4d4d", edgecolor="white", s=70, zorder=4)
    ax.annotate("base case", xy=(params.holding_rate, params.order_cost), xytext=(8, 10), textcoords="offset points", color="white", fontsize=8.5)
    ax.set_xscale("log")
    _style_axes(ax, "Daily holding rate h (log scale)", f"Fixed order cost S ({CURRENCY})", "Optimal stock Q* across holding-cost and order-cost regimes")
    fig.colorbar(contour, ax=ax, label="Optimal order quantity Q* (units)")
    return _save(fig, path)


def plot_scenarios(
    params: StockParameters,
    q_opt: float,
    scenarios: Sequence[Tuple[str, float]],
    path: Path,
) -> Tuple[Path, List[Dict[str, Any]]]:
    colors = ["#d62728", "#ff7f0e", "#2ca02c", "#1f77b4", "#9467bd", "#8c564b"]
    fig, (ax_inv, ax_profit) = plt.subplots(1, 2, figsize=(13.2, 5.4))
    rows: List[Dict[str, Any]] = []

    for color, (label, qty) in zip(colors, scenarios):
        sim = simulate_policy(params, qty)
        days = np.arange(params.horizon_days + 1)
        ax_inv.plot(days, sim["inventory_path"], color=color, linewidth=1.7, label=f"{label} (Q={qty:,.0f})")
        ax_profit.plot(days, sim["profit_path"], color=color, linewidth=1.7, label=f"{label} (Q={qty:,.0f})")
        rows.append(
            {
                "label": label,
                "qty": qty,
                "orders": sim["orders_placed"],
                "profit": sim["profit"],
                "fill_rate": sim["fill_rate"],
                "avg_inventory": sim["avg_inventory"],
                "ending_inventory": sim["ending_inventory"],
                "roi": sim["roi"],
            }
        )

    _style_axes(ax_inv, "Day", "Units on hand", "Inventory trajectory by stock policy")
    ax_inv.legend(fontsize=7.5)
    _style_axes(ax_profit, "Day", f"Cumulative economic profit ({CURRENCY})", "Cumulative profit by stock policy")
    ax_profit.legend(fontsize=7.5)
    return _save(fig, path), rows


def plot_tornado(
    params: StockParameters,
    base_q: float,
    base_profit: float,
    path: Path,
    *,
    grid_points: int = 320,
) -> Tuple[Path, List[Dict[str, Any]]]:
    factors = [
        ("Demand rate D", "demand_rate"),
        ("Unit cost c", "unit_cost"),
        ("Mark-up m", "markup"),
        ("Starting capital K", "starting_capital"),
        ("Order cost S", "order_cost"),
        ("Holding rate h", "holding_rate"),
    ]
    rows: List[Dict[str, Any]] = []
    for label, field in factors:
        base_value = getattr(params, field)
        low_value = base_value * 0.75
        high_value = base_value * 1.25
        low_params = replace(params, **{field: low_value})
        high_params = replace(params, **{field: high_value})
        # Always evaluate honestly through optimize_numeric (no analytic binding shortcut)
        low_opt = optimize_numeric(low_params, grid_points=grid_points)
        high_opt = optimize_numeric(high_params, grid_points=grid_points)
        low_q = low_opt["q_opt"]
        high_q = high_opt["q_opt"]
        low_profit = low_opt["profit"]
        high_profit = high_opt["profit"]
        rows.append(
            {
                "label": label,
                "low_value": low_value,
                "high_value": high_value,
                "low_q": low_q,
                "high_q": high_q,
                "low_profit": low_profit,
                "high_profit": high_profit,
                "swing": abs(high_profit - low_profit),
            }
        )

    rows.sort(key=lambda r: r["swing"])
    global_span = max(
        max(abs(r["low_profit"] - base_profit), abs(r["high_profit"] - base_profit)) for r in rows
    )
    fig, ax = plt.subplots(figsize=(10, 5.6))
    y = np.arange(len(rows))
    for i, row in enumerate(rows):
        left = row["low_profit"] - base_profit
        right = row["high_profit"] - base_profit
        ax.barh(i, left, color="#d62728", alpha=0.8, height=0.62)
        ax.barh(i, right, color="#2ca02c", alpha=0.8, height=0.62)
        if abs(left) > 0.02 * global_span:
            ax.text(
                left,
                i,
                f" {_money(row['low_profit'])}",
                va="center",
                ha="right" if left < 0 else "left",
                fontsize=7.5,
            )
        if abs(right) > 0.02 * global_span:
            ax.text(
                right,
                i,
                f" {_money(row['high_profit'])}",
                va="center",
                ha="right" if right < 0 else "left",
                fontsize=7.5,
            )
    ax.axvline(0.0, color="#333333", linewidth=1.0)
    ax.set_yticks(y, [r["label"] for r in rows])
    ax.margins(x=0.16)
    _style_axes(ax, f"Profit change vs. base case ({CURRENCY})", "", "Profit sensitivity to ±25% parameter changes")
    return _save(fig, path), rows


def plot_stochastic(
    params: StockParameters,
    q_opt: float,
    path: Path,
    *,
    n_reps: int = 80,
    demand_cv: float = 0.25,
    seed: int = 2026,
) -> Tuple[Path, Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    demand_paths = [
        np.clip(rng.normal(params.demand_rate, demand_cv * params.demand_rate, params.horizon_days), 0.0, None)
        for _ in range(n_reps)
    ]
    q_axis = np.linspace(0.4 * q_opt, 1.8 * q_opt, 60)
    q_axis = np.clip(q_axis, 1.0, params.max_initial_stock)
    mean_profit: List[float] = []
    p10: List[float] = []
    p90: List[float] = []
    for qty in q_axis:
        vals = [simulate_policy(params, float(qty), demand=d)["profit"] for d in demand_paths]
        mean_profit.append(float(np.mean(vals)))
        p10.append(float(np.percentile(vals, 10)))
        p90.append(float(np.percentile(vals, 90)))

    mean_arr = np.asarray(mean_profit)
    best = int(np.argmax(mean_arr))
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.fill_between(q_axis, p10, p90, color="#1f77b4", alpha=0.18, label="10th-90th percentile")
    ax.plot(q_axis, mean_profit, color="#1f77b4", linewidth=2.4, label=f"Mean profit ({n_reps} demand scenarios)")
    ax.axvline(q_opt, color="#111111", linestyle="--", linewidth=1.5, label=f"Deterministic optimum = {q_opt:,.0f}")
    ax.scatter([q_axis[best]], [mean_arr[best]], s=100, color="#d62728", zorder=5, label=f"Stochastic mean optimum = {q_axis[best]:,.0f}")
    _style_axes(
        ax,
        "Order quantity Q (units)",
        f"Profit over {params.horizon_days} days ({CURRENCY})",
        "Robustness to daily demand variability (CV = 25%)",
    )
    ax.legend(fontsize=8.5)
    return _save(fig, path), {
        "q_mean_optimum": float(q_axis[best]),
        "mean_profit_at_optimum": float(mean_arr[best]),
        "q_grid": q_axis.tolist(),
        "mean_profit": mean_profit,
        "p10": p10,
        "p90": p90,
        "demand_cv": demand_cv,
        "n_reps": n_reps,
    }


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _money(value: float) -> str:
    return f"{CURRENCY}{value:,.2f}"


def _fmt_param(value: float) -> str:
    """Readable parameter value that keeps small rates (e.g. h) meaningful."""
    if abs(value) < 0.01:
        return f"{value:.5f}"
    if abs(value) < 1.0:
        return f"{value:.4f}"
    return f"{value:,.2f}"


def _table(title: str, headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> Dict[str, Any]:
    return {"title": title, "headers": list(headers), "rows": [list(r) for r in rows]}


# ---------------------------------------------------------------------------
# Study orchestration
# ---------------------------------------------------------------------------


def run_study(
    output_dir: Optional[Union[str, Path]] = None,
    *,
    quick: bool = False,
) -> Dict[str, Any]:
    """Run the full stock-optimization study in a SHA-256 Rosolver Project workspace."""
    start = time.perf_counter()
    root = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT
    if root.exists() and (root / "project.json").exists():
        shutil.rmtree(root)

    # 1. Validate declarative Model & initialize SHA-256 Project workspace
    model = Model.from_file(MODEL_PATH)
    model.validate(strict=True)
    project = Project.create(
        root,
        name="Mark-Up Inventory Stock Optimization Study",
        description=(
            "Symbolic dimensional closure, continuous-cycle ODE conservation, discrete (R, Q) "
            "cash-flow simulation, integer-cycle validation, and claim verification for EOQ under a capital ceiling."
        ),
        overwrite=True,
    )
    project.add_model(model, filename="markup_inventory_cycle.yaml")

    figures_dir = root / "reports" / "figures"
    reports_dir = root / "reports"
    figures_dir.mkdir(parents=True, exist_ok=True)

    params = StockParameters()
    analytic = analytic_optimum(params)

    # 2. First-principles symbolic derivation, Euler homogeneity & marginal scale checks
    sym_bundle = derive_eoq_symbolically(params)
    sym_rec = project.record_run(
        "symbolic_derivation",
        standardize_result(sym_bundle["derivation"], kind="symbolic_derivation", model_name=model.name, model_version=model.version),
        model=model,
        configuration={"target": "Q", "dims": ["USD", "Item", "T"]},
    )

    # 3. Continuous-time single-cycle ODE simulation + reorder EventSpec + balance-sheet conservation
    ode_sys = model.to_ode_system()
    p_ode = model.parameter_values()
    y0_ode = model.resolved_ode_initial_conditions(None, ode_sys.states, params=p_ode)
    reorder_event = EventSpec(
        name="reorder_trigger",
        expr=f"I - {params.reorder_point:.8f}",
        direction=-1,
        terminal=False,
    )
    cycle_duration = analytic["q_eoq"] / params.demand_rate
    ode_traj = ode_sys.solve(
        (0.0, cycle_duration),
        y0_ode,
        params=p_ode,
        method="RK45",
        rtol=1e-10,
        atol=1e-12,
        events=[reorder_event],
    )
    inv_audit = audit_ode_invariants(
        ode_sys,
        ode_traj,
        invariants={
            "total_equity_K": "C + c * I - W",
            "margin_accounting": "W + H_acc + c * m * I",
        },
        params=p_ode,
        tol=1e-10,
    )
    ode_max_res = max((e.max_abs_residual for e in inv_audit.entries.values()), default=0.0)
    ode_rec = project.record_run(
        "conservation",
        standardize_result(inv_audit, kind="conservation", model_name=model.name, model_version=model.version),
        model=model,
        configuration={"cycle_days": round(cycle_duration, 4), "reorder_point": params.reorder_point},
    )

    # 4. Discrete (R, Q) optimization & exact integer-cycle trapezoidal ValidationStudy
    optimum = optimize_numeric(params, grid_points=240 if quick else 900)
    q_opt = optimum["q_opt"]
    base_metrics = optimum["metrics"]
    drivers = build_driver_rows(params)
    capital_threshold = params.order_cost + params.unit_cost * analytic["q_eoq"]

    # Synchronous zero-buffer integer-day cycle benchmark (exact code verification: H=360, safety_days=0)
    sync_params = replace(params, horizon_days=360, safety_days=0.0)
    integer_cycles = np.array([8, 9, 10, 12, 15, 18, 20], dtype=float)
    q_exact_cycles = sync_params.horizon_demand / integer_cycles
    sim_cycle_profits = np.array([simulate_policy(sync_params, float(q))["profit"] for q in q_exact_cycles])
    ana_cycle_profits = np.array([analytic_horizon_profit(sync_params, float(q)) for q in q_exact_cycles])
    cycle_validation = ValidationStudy.compare(
        coordinates=q_exact_cycles,
        simulation=sim_cycle_profits,
        experiment=ana_cycle_profits,
        field="horizon_profit",
        u_num=1e-8,
        u_exp=1e-8,
        coverage_factor=2.0,
        study_name="Synchronous Integer-Cycle Discrete vs Continuous EOQ Code Verification",
    )
    val_rec = project.record_run(
        "validation",
        standardize_result(cycle_validation, kind="validation", model_name=model.name, model_version=model.version),
        model=model,
        configuration={"integer_cycles": integer_cycles.tolist()},
    )

    # 5. Deterministic Sprint 10 Claim Verification round across core economic claims
    claim_manifest = ClaimManifest(
        study_title="Optimal Stock Quantity for a Mark-Up Business",
        source_reference="examples/stock_optimization_study/run_study.py",
        claims=[
            ClaimSpec(
                id="C1-EOQ-ELASTICITY",
                title="EOQ power-law elasticities satisfy Euler dimensional homogeneity with zero mark-up sensitivity",
                kind=ClaimKind.DIMENSIONAL_SCALING,
                target_symbol="Q",
                variables_units={
                    "Q": "Item",
                    "S": "USD",
                    "D": "Item/T",
                    "h": "1/T",
                    "c": "USD/Item",
                    "m": "1",
                },
                elasticities={"S": 0.5, "D": 0.5, "h": -0.5, "c": -0.5, "m": 0.0},
            ),
            ClaimSpec(
                id="C2-MARGINAL-COST-BALANCE",
                title="Unconstrained EOQ equates marginal ordering cost rate and marginal holding cost rate",
                kind=ClaimKind.EQUATION_LAW,
                equations=["S * D / Q**2 - 0.5 * h * c = 0"],
                variables_units={
                    "S": "USD",
                    "D": "Item/T",
                    "Q": "Item",
                    "h": "1/T",
                    "c": "USD/Item",
                },
                operating_envelope={
                    "S": params.order_cost,
                    "D": params.demand_rate,
                    "Q": analytic["q_eoq"],
                    "h": params.holding_rate,
                    "c": params.unit_cost,
                },
            ),
            ClaimSpec(
                id="C3-BALANCE-SHEET-INVARIANT",
                title="Continuous replenishment cycle conserves double-entry equity C + c*I - W = K",
                kind=ClaimKind.CONSERVATION_INVARIANT,
                model_name=model.name,
                equations=["C + c * I - W", "W + H_acc + c * m * I"],
                discretization_spec={"t_end": 30.0, "dt": 0.5},
            ),
        ],
    )
    claim_round = ClaimAuditEngine.run_round(project, manifest=claim_manifest)

    # 6. Scenario set & figures
    cap = params.max_initial_stock
    scenario_defs: List[Tuple[str, float]] = [
        ("Severe under-stock", max(1.0, 0.4 * q_opt)),
        ("Under-stock", max(1.0, 0.7 * q_opt)),
        ("Optimal", q_opt),
        ("Mild over-stock", min(1.3 * q_opt, cap)),
        ("Heavy over-stock", min(1.6 * q_opt, cap)),
    ]
    if cap > 1.62 * q_opt:
        scenario_defs.append(("Capital ceiling", cap))

    fig_profit = plot_profit_curve(params, optimum, analytic, figures_dir / "profit_curve.png")
    fig_capital = plot_capital_sensitivity(params, figures_dir / "capital_sensitivity.png")
    fig_drivers = plot_batch_drivers(params, drivers, figures_dir / "batch_drivers.png")
    fig_heatmap = plot_sensitivity_heatmap(params, figures_dir / "sensitivity_heatmap.png")
    fig_scenarios, scenario_rows = plot_scenarios(params, q_opt, scenario_defs, figures_dir / "scenario_trajectories.png")
    fig_tornado, tornado_rows = plot_tornado(
        params,
        q_opt,
        base_metrics["profit"],
        figures_dir / "profit_tornado.png",
        grid_points=160 if quick else 320,
    )
    fig_stochastic, stochastic = plot_stochastic(
        params,
        q_opt,
        figures_dir / "stochastic_profit.png",
        n_reps=12 if quick else 80,
    )

    # ------------------------------------------------------------------
    # Verification checks
    # ------------------------------------------------------------------
    neighbors = [0.9 * q_opt, 1.1 * q_opt]
    neighbor_profits = [simulate_policy(params, q)["profit"] for q in neighbors]
    eoq_gap = abs(q_opt - analytic["q_star"]) / analytic["q_star"]
    cap_ok = q_opt <= params.max_initial_stock * (1.0 + 1e-6)
    stochastic_gap = abs(stochastic["q_mean_optimum"] - q_opt) / q_opt
    claims_all_supported = all(
        v.assessment.overall_verdict.value == "Supported" for v in claim_round.verdicts
    )

    checks = [
        {
            "label": "Closed-form EOQ agrees with simulated finite-horizon optimum",
            "passed": eoq_gap <= 0.05,
            "detail": (
                f"Analytic Q* = {analytic['q_star']:,.1f} units; simulated integer-cycle Q* = {q_opt:,.1f} units "
                f"(gap {eoq_gap * 100:.2f}%, integer N = {params.horizon_demand / q_opt:.0f} batches)."
            ),
        },
        {
            "label": "Exact integer-cycle trapezoidal simulation matches analytic profit to machine precision",
            "passed": cycle_validation.passed and cycle_validation.max_abs_error < 1e-8,
            "detail": (
                f"Max |Pi_sim(D*H/N) - Pi_analytic(D*H/N)| across 7 integer batch counts = "
                f"{cycle_validation.max_abs_error:.2e} {CURRENCY}."
            ),
        },
        {
            "label": "Double-entry stock vs. flow profit ledger & ODE balance sheet conserved",
            "passed": base_metrics["max_ledger_discrepancy"] < 1e-9 and inv_audit.passed,
            "detail": (
                f"Discrete daily ledger max discrepancy = {base_metrics['max_ledger_discrepancy']:.2e} {CURRENCY}; "
                f"continuous ODE invariant max residual = {ode_max_res:.2e}."
            ),
        },
        {
            "label": "Optimal stock is affordable with starting capital",
            "passed": cap_ok,
            "detail": (
                f"Q* = {q_opt:,.1f} units costs {_money(params.unit_cost * q_opt + params.order_cost)} "
                f"including the first order fee; capital K = {_money(params.starting_capital)}."
            ),
        },
        {
            "label": "Optimum beats ±10% stock deviations",
            "passed": all(p < base_metrics["profit"] for p in neighbor_profits),
            "detail": (
                f"Profit at Q* = {_money(base_metrics['profit'])}; at 0.9Q* = {_money(neighbor_profits[0])}; "
                f"at 1.1Q* = {_money(neighbor_profits[1])}."
            ),
        },
        {
            "label": "Base-case demand is fully served",
            "passed": base_metrics["fill_rate"] >= 0.999,
            "detail": f"Fill rate = {base_metrics['fill_rate'] * 100:.2f}% with {base_metrics['stockout_units']:.1f} unmet units.",
        },
        {
            "label": "Optimum is robust to 25% daily demand variability",
            "passed": stochastic_gap <= 0.15,
            "detail": (
                f"Stochastic mean optimum = {stochastic['q_mean_optimum']:,.1f} units vs deterministic "
                f"{q_opt:,.1f} units (gap {stochastic_gap * 100:.1f}%, tolerance 15%)."
            ),
        },
        {
            "label": "All 3 economic & conservation claims verified by ClaimAuditEngine",
            "passed": claims_all_supported,
            "detail": (
                "Verified claims: "
                + ", ".join(
                    f"{v.claim_id}={v.assessment.overall_verdict.value}" for v in claim_round.verdicts
                )
                + "."
            ),
        },
    ]
    overall = VerificationStatus.PASSED if all(c["passed"] for c in checks) else VerificationStatus.WARNING

    # Verify workspace SHA-256 integrity before emitting final report
    project.verify_integrity(strict=True)

    # ------------------------------------------------------------------
    # Tables
    # ------------------------------------------------------------------
    parameter_rows = [
        ["`c`", _money(params.unit_cost), "Purchase price per unit"],
        ["`m`", f"{params.markup * 100:.1f}%", "Mark-up on unit cost"],
        ["`p`", _money(params.selling_price), "Selling price = c(1 + m)"],
        ["`D`", f"{params.demand_rate:,.0f} units/day", "Product sale rate"],
        ["`K`", _money(params.starting_capital), "Starting capital"],
        ["`S`", _money(params.order_cost), "Fixed cost per purchase batch"],
        ["`h`", f"{params.holding_rate * 100:.4f}%/day", "Holding cost per unit of stock value"],
        ["`H`", f"{params.horizon_days} days", "Planning horizon"],
        ["`L`", f"{params.lead_time_days} days", "Supplier lead time"],
        ["`Q_cap`", f"{params.max_initial_stock:,.1f} units", "Maximum affordable first batch (K - S)/c"],
    ]

    optimum_rows = [
        ["Economic order quantity (EOQ)", f"{analytic['q_eoq']:,.1f} units"],
        ["Capital ceiling", f"{analytic['q_cap']:,.1f} units"],
        ["Constrained analytic optimum", f"{analytic['q_star']:,.1f} units"],
        ["Simulated finite-horizon optimum Q*", f"{q_opt:,.1f} units"],
        ["Order cycle", f"{base_metrics['order_qty'] / params.demand_rate:.1f} days"],
        ["Purchase batches over horizon", f"{base_metrics['orders_placed']}"],
        ["Time-weighted average inventory", f"{base_metrics['avg_inventory']:,.1f} units"],
        ["Average capital tied in stock", _money(base_metrics["avg_capital_tied"])],
        ["Capital utilisation at first order", f"{base_metrics['capital_utilisation'] * 100:.1f}%"],
        ["Revenue over horizon", _money(base_metrics["revenue"])],
        ["Ordering fees", _money(base_metrics["order_fees"])],
        ["Holding cost (trapezoidal)", _money(base_metrics["holding_cost"])],
        ["Profit over horizon", _money(base_metrics["profit"])],
        ["Return on starting capital", f"{base_metrics['roi'] * 100:.2f}%"],
        ["Annualised return", f"{base_metrics['annualised_roi'] * 100:.1f}%"],
        ["Fill rate", f"{base_metrics['fill_rate'] * 100:.2f}%"],
        ["Double-entry ledger discrepancy", f"{base_metrics['max_ledger_discrepancy']:.2e} {CURRENCY}"],
    ]

    scenario_table_rows = [
        [
            row["label"],
            f"{row['qty']:,.0f}",
            str(row["orders"]),
            f"{row['avg_inventory']:,.0f}",
            f"{row['fill_rate'] * 100:.1f}%",
            _money(row["profit"]),
            f"{(row['profit'] - base_metrics['profit']):,.2f}",
            f"{row['roi'] * 100:.1f}%",
        ]
        for row in scenario_rows
    ]

    sensitivity_table_rows = [
        [
            row["label"],
            _fmt_param(row["low_value"]),
            f"{row['low_q']:,.0f}",
            _money(row["low_profit"]),
            _fmt_param(row["high_value"]),
            f"{row['high_q']:,.0f}",
            _money(row["high_profit"]),
            _money(row["swing"]),
        ]
        for row in sorted(tornado_rows, key=lambda r: -r["swing"])
    ]

    capital_cases = [5_000.0, 7_500.0, 10_000.0, 15_000.0, 25_000.0, 40_000.0, 60_000.0]
    capital_rows: List[Dict[str, Any]] = []
    for capital in capital_cases:
        variant = replace(params, starting_capital=capital)
        variant_opt = analytic_optimum(variant)
        variant_numeric = optimize_numeric(variant, grid_points=180 if quick else 350)
        variant_q = variant_numeric["q_opt"]
        variant_profit = variant_numeric["profit"]
        variant_sim = variant_numeric["metrics"]
        capital_rows.append(
            {
                "capital": capital,
                "q_star": variant_q,
                "binding": variant_opt["capital_binding"],
                "orders": variant_sim["orders_placed"],
                "profit": variant_profit,
                "roi": variant_profit / capital,
            }
        )
    capital_table_rows = [
        [
            _money(row["capital"]),
            f"{row['q_star']:,.0f}",
            "Yes" if row["binding"] else "No",
            str(row["orders"]),
            _money(row["profit"]),
            f"{row['roi'] * 100:.2f}%",
        ]
        for row in capital_rows
    ]

    report_tables = [
        _table("Table 1 — Base-case parameters", ["Symbol", "Value", "Meaning"], parameter_rows),
        _table("Table 2 — Optimal policy and financial outcome", ["Metric", "Value"], optimum_rows),
        _table(
            "Table 3 — Stock-policy scenarios",
            ["Policy", "Q (units)", "Orders", "Avg stock", "Fill rate", "Profit", "Δ vs optimal", "ROI"],
            scenario_table_rows,
        ),
        _table(
            "Table 4 — Sensitivity to ±25% parameter changes",
            ["Parameter", "Low", "Q* low", "Profit low", "High", "Q* high", "Profit high", "Swing"],
            sensitivity_table_rows,
        ),
        _table(
            "Table 5 — Starting-capital scenarios",
            ["Capital K", "Optimal Q*", "Capital binding?", "Orders", "Profit", "ROI"],
            capital_table_rows,
        ),
        _table(
            "Table 6 — What changes the optimal batch quantity?",
            ["Input", "Role in Q*", "Elasticity", "Q* at −25%", "Q* at +25%"],
            [
                [
                    row["label"],
                    row["role"],
                    f"{row['elasticity']:+.2f}",
                    f"{row['q_low']:,.1f}",
                    f"{row['q_high']:,.1f}",
                ]
                for row in drivers
            ],
        ),
    ]

    figures = [
        {"path": f"figures/{fig_profit.name}", "caption": "Simulated and analytic profit vs. order quantity, with the EOQ, capital ceiling, and optimum marked."},
        {"path": f"figures/{fig_capital.name}", "caption": "Optimal stock and achievable profit as starting capital increases; capital binds below the EOQ."},
        {"path": f"figures/{fig_drivers.name}", "caption": "Elasticity of the optimal batch to each input, and the range where capital actually constrains the batch."},
        {"path": f"figures/{fig_heatmap.name}", "caption": "Optimal order quantity across holding-rate and order-cost regimes."},
        {"path": f"figures/{fig_scenarios.name}", "caption": "Inventory and cumulative-profit trajectories for under-stocked, optimal, and over-stocked policies."},
        {"path": f"figures/{fig_tornado.name}", "caption": "Tornado chart: profit change when each parameter moves ±25% and stock is re-optimised."},
        {"path": f"figures/{fig_stochastic.name}", "caption": "Profit distribution and mean optimum under 25% daily demand variability."},
    ]

    findings = [
        {
            "label": check["label"],
            "status": "Passed" if check["passed"] else "Warning",
            "detail": check["detail"],
        }
        for check in checks
    ]
    findings.append(
        {
            "label": "Operating recommendation",
            "status": "Passed",
            "detail": (
                f"Order about {q_opt:,.0f} units per purchase batch (every "
                f"{q_opt / params.demand_rate:.1f} days, {base_metrics['orders_placed']} batches/year), "
                f"reorder when inventory position (on-hand + on-order) falls to {params.reorder_point:,.0f} units. "
                f"Expected profit over {params.horizon_days} days is {_money(base_metrics['profit'])}."
            ),
        }
    )
    findings.append(
        {
            "label": "Batch-quantity drivers: capital is a ceiling, not a driver",
            "status": "Passed",
            "detail": (
                f"Q* is set by the EOQ sqrt(2SD/(hc)): demand and order cost raise it; unit cost "
                f"and holding rate lower it (elasticity ±0.50). Mark-up changes profit but not Q*. "
                f"Starting capital only caps Q* at (K-S)/c and stops binding at "
                f"{_money(capital_threshold)}; current K = {_money(params.starting_capital)}."
            ),
        }
    )

    model_info = {
        "name": model.name,
        "version": model.version,
        "domain": model.domain,
        "sha256": list(project.models.values())[0].file_sha256 if isinstance(project.models, Mapping) else project.models[0].file_sha256,
        "description": (
            "A single-product reseller buys stock at a fixed unit cost, sells at a mark-up, "
            "and chooses the purchase-batch size that maximises profit under a starting-capital "
            "ceiling. Profit trades fixed ordering costs against holding costs on capital tied up "
            "in inventory."
        ),
        "equations": [
            {"id": "eq-price", "type": "definition", "expression": "p = (1 + m) c"},
            {"id": "eq-profit-rate", "type": "objective", "expression": "pi(Q) = (p - c) D - S D / Q - h c Q / 2"},
            {"id": "eq-eoq", "type": "optimum", "expression": "Q_eoq = sqrt(2 S D / (h c))"},
            {"id": "eq-constrained", "type": "optimum", "expression": "Q* = min(Q_eoq, (K - S)/c, D H)"},
            {"id": "eq-profit-horizon", "type": "objective", "expression": "Pi_H(Q) = H pi(Q)"},
        ],
        "variables": [
            {"symbol": "Q", "role": "decision variable", "unit": "Item", "dimension": "Item", "description": "Purchase-batch (stock) quantity"},
            {"symbol": "p", "role": "derived", "unit": f"{CURRENCY}/Item", "dimension": "USD/Item", "description": "Selling price"},
            {"symbol": "pi", "role": "objective", "unit": f"{CURRENCY}/day", "dimension": "USD/T", "description": "Profit rate"},
            {"symbol": "Pi_H", "role": "objective", "unit": CURRENCY, "dimension": "USD", "description": "Profit over the planning horizon"},
        ],
        "parameters": [
            {"symbol": "c", "role": "parameter", "status": "fixed", "unit": f"{CURRENCY}/Item", "dimension": "USD/Item", "description": "Purchase price per unit", "value": params.unit_cost},
            {"symbol": "m", "role": "parameter", "status": "fixed", "unit": "1", "dimension": "1", "description": "Mark-up on unit cost", "value": params.markup},
            {"symbol": "D", "role": "parameter", "status": "fixed", "unit": "Item/day", "dimension": "Item/T", "description": "Sale rate", "value": params.demand_rate},
            {"symbol": "K", "role": "parameter", "status": "fixed", "unit": CURRENCY, "dimension": "USD", "description": "Starting capital", "value": params.starting_capital},
            {"symbol": "S", "role": "parameter", "status": "fixed", "unit": CURRENCY, "dimension": "USD", "description": "Fixed order cost", "value": params.order_cost},
            {"symbol": "h", "role": "parameter", "status": "fixed", "unit": "1/day", "dimension": "1/T", "description": "Daily holding-cost rate", "value": params.holding_rate},
            {"symbol": "H", "role": "parameter", "status": "fixed", "unit": "day", "dimension": "T", "description": "Planning horizon", "value": params.horizon_days},
            {"symbol": "L", "role": "parameter", "status": "fixed", "unit": "day", "dimension": "T", "description": "Supplier lead time", "value": params.lead_time_days},
        ],
        "assumptions": list(model.assumptions) + [
            "Unmet demand is lost (no back-ordering); terminal stock is credited at salvage_fraction * c.",
            "Replenishment orders use standard inventory-position (R, Q) control with end-of-horizon taper.",
            "Paid inventory in transit (on_order_total) is valued consistently on the balance sheet.",
        ],
    }

    numeric_config = {
        "simulation": "daily trapezoidal (R, Q) inventory & double-entry cash-flow model + continuous RK4 ODE cycle",
        "reorder_point_units": params.reorder_point,
        "grid_points": 240 if quick else 900,
        "local_refinement_points": 61,
        "stochastic_replications": 12 if quick else 80,
        "demand_cv": 0.25,
        "random_seed": 2026,
    }

    software = {
        "rosolver": rosolver.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "generated_by": "examples/stock_optimization_study/run_study.py",
    }

    report = ScientificReport(
        title="Optimal Stock Quantity for a Mark-Up Business",
        report_type="integrated_project",
        description=(
            "This study determines the stock quantity (purchase-batch size) that maximises profit for a "
            "business that buys a product at a fixed price and sells it at a mark-up. The decision balances "
            "fixed ordering costs against the holding cost of capital tied up in stock, subject to a "
            "starting-capital ceiling. Rosolver's dimensional closure, continuous ODE invariant audit, "
            "exact integer-cycle validation, and claim-verification engine cross-check a daily (R, Q) "
            "cash-flow simulation across capital levels, cost regimes, parameter perturbations, and stochastic demand."
        ),
        status=overall,
        model_info=model_info,
        numerical_config=numeric_config,
        runs=[
            {
                "run_id": sym_rec.id,
                "run_type": "symbolic_derivation",
                "status": "Passed",
                "timestamp": sym_rec.timestamp,
                "metrics": {
                    "euler_max_residual": sym_bundle["homogeneity"].max_abs_residual,
                    "foc_balance_ratio": sym_bundle["foc_scales"].dominant_balance_ratio,
                },
                "output_result": "reports/final_report.md",
            },
            {
                "run_id": ode_rec.id,
                "run_type": "conservation",
                "status": inv_audit.status.value,
                "timestamp": ode_rec.timestamp,
                "metrics": {
                    "max_abs_residual": ode_max_res,
                    "reorder_events_detected": len(ode_traj.t_events.get("reorder_trigger", [])),
                },
                "output_result": "reports/final_report.md",
            },
            {
                "run_id": val_rec.id,
                "run_type": "validation",
                "status": cycle_validation.status.value,
                "timestamp": val_rec.timestamp,
                "metrics": {
                    "q_star_units": round(q_opt, 1),
                    "eoq_units": round(analytic["q_eoq"], 1),
                    "profit": round(base_metrics["profit"], 2),
                    "integer_cycle_max_err": cycle_validation.max_abs_error,
                    "roi": round(base_metrics["roi"], 4),
                },
                "output_result": "reports/final_report.md",
            },
        ],
        findings=findings,
        tables=report_tables,
        figures=figures,
        warnings=[
            "Demand is treated as constant in the base case; the stochastic panel uses independent daily "
            "normal demand with 25% coefficient of variation and does not model seasonality or promotions."
        ],
        limitations=[
            "Single-product model; shared capital and cross-product substitution are not represented.",
            "No quantity discounts, perishability, shelf-life, or supplier capacity limits.",
            "Mark-up and sale rate are inputs, not jointly optimised; price elasticity is out of scope.",
            "Holding rate is a single aggregate that must be calibrated to the business's storage, spoilage, and financing costs.",
            "Results follow transparent operations-research and ASME V&V 20 traceability logic and are not a formal regulatory or accounting certification.",
        ],
        software=software,
        source_files=[
            "examples/stock_optimization_study/model.yaml",
            "examples/stock_optimization_study/run_study.py",
        ],
    )

    report.save(reports_dir / "final_report.md", also_manifest=True)

    # Store workspace-relative paths only (zero absolute user/temp paths in summary.json)
    rel_report_path = "reports/final_report.md"
    rel_figures = [f"reports/{f['path']}" for f in figures]

    summary = {
        "status": overall.value,
        "report_path": rel_report_path,
        "figures": rel_figures,
        "parameters": asdict(params),
        "analytic": {k: (v if isinstance(v, bool) else float(v)) for k, v in analytic.items()},
        "symbolic": {
            "primary_candidate": str(sym_bundle["derivation"].integrated_equation),
            "euler_max_abs_residual": sym_bundle["homogeneity"].max_abs_residual,
            "pi_groups": sym_bundle["homogeneity"].pi_group_expressions,
            "foc_dominant_balance_ratio": sym_bundle["foc_scales"].dominant_balance_ratio,
        },
        "ode_cycle": {
            "cycle_days": cycle_duration,
            "reorder_event_times": [float(t) for t in ode_traj.t_events.get("reorder_trigger", [])],
            "balance_sheet_max_residual": ode_max_res,
        },
        "integer_cycle_validation": {
            "max_abs_error": cycle_validation.max_abs_error,
            "rmse": cycle_validation.rmse,
            "status": cycle_validation.status.value,
        },
        "claims": {
            "round": claim_round.round_index,
            "verdicts": {
                v.claim_id: v.assessment.overall_verdict.value for v in claim_round.verdicts
            },
        },
        "numeric": {
            "q_opt": q_opt,
            "profit": base_metrics["profit"],
            "orders": base_metrics["orders_placed"],
            "fill_rate": base_metrics["fill_rate"],
            "roi": base_metrics["roi"],
            "annualised_roi": base_metrics["annualised_roi"],
            "avg_inventory": base_metrics["avg_inventory"],
            "avg_capital_tied": base_metrics["avg_capital_tied"],
            "holding_cost": base_metrics["holding_cost"],
            "order_fees": base_metrics["order_fees"],
            "capital_utilisation": base_metrics["capital_utilisation"],
            "max_ledger_discrepancy": base_metrics["max_ledger_discrepancy"],
        },
        "scenarios": [
            {
                "label": row["label"],
                "qty": row["qty"],
                "orders": row["orders"],
                "profit": row["profit"],
                "fill_rate": row["fill_rate"],
                "roi": row["roi"],
            }
            for row in scenario_rows
        ],
        "sensitivity": [
            {k: v for k, v in row.items() if k not in ("low_profit", "high_profit")}
            for row in tornado_rows
        ],
        "batch_drivers": drivers,
        "capital_binding_threshold": capital_threshold,
        "capital_scenarios": capital_rows,
        "stochastic": {
            "q_mean_optimum": stochastic["q_mean_optimum"],
            "mean_profit": stochastic["mean_profit_at_optimum"],
        },
        "checks": checks,
        "ledger_entries": len(project.ledger()),
        "runtime_s": time.perf_counter() - start,
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=False), encoding="utf-8")
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m examples.stock_optimization_study.run_study",
        description="Determine the profit-maximising stock quantity for a mark-up business.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Target directory for the generated project and report (default: outputs/stock_optimization_study).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use smaller grids and fewer Monte Carlo replications for a fast smoke run.",
    )
    args = parser.parse_args(argv)

    summary = run_study(output_dir=args.output, quick=args.quick)
    numeric = summary["numeric"]
    analytic = summary["analytic"]
    print(f"Stock-optimization study finished: {summary['status']}")
    print(f"Report: {Path(args.output) / summary['report_path']}")
    print(
        f"Optimal batch: {numeric['q_opt']:,.1f} units "
        f"(EOQ {analytic['q_eoq']:,.1f}; capital cap {analytic['q_cap']:,.1f})"
    )
    print(
        f"Profit over {summary['parameters']['horizon_days']} days: {_money(numeric['profit'])} "
        f"(ROI {numeric['roi'] * 100:.2f}%)"
    )
    print(f"Order cycle: {numeric['q_opt'] / summary['parameters']['demand_rate']:.1f} days; fill rate {numeric['fill_rate'] * 100:.2f}%")
    return 0 if summary["status"] == VerificationStatus.PASSED.value else 1


if __name__ == "__main__":
    raise SystemExit(main())
