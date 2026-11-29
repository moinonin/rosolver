"""Tests for the mark-up inventory stock-quantity optimization study."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest

from examples.stock_optimization_study.run_study import (
    MODEL_PATH,
    StockParameters,
    analytic_eoq,
    analytic_horizon_profit,
    analytic_optimum,
    batch_elasticity,
    build_driver_rows,
    derive_eoq_symbolically,
    optimize_numeric,
    run_study,
    simulate_policy,
)
from rosolver import Model, Project


def test_eoq_matches_closed_form() -> None:
    params = StockParameters()
    expected = math.sqrt(
        2.0 * params.order_cost * params.demand_rate / (params.holding_rate * params.unit_cost)
    )
    assert analytic_eoq(params) == pytest.approx(expected, rel=1e-12)
    assert params.selling_price == pytest.approx(16.20)
    assert params.unit_margin == pytest.approx(4.20)


def test_capital_constraint_caps_optimum() -> None:
    params = replace(StockParameters(), starting_capital=6_000.0)
    optimum = analytic_optimum(params)
    assert optimum["capital_binding"] is True
    assert optimum["q_star"] == pytest.approx(params.max_initial_stock, rel=1e-12)
    assert optimum["q_star"] < analytic_eoq(params)


def test_unconstrained_case_uses_eoq() -> None:
    params = StockParameters()
    optimum = analytic_optimum(params)
    assert optimum["capital_binding"] is False
    assert optimum["q_star"] == pytest.approx(analytic_eoq(params), rel=1e-12)


def test_simulation_serves_demand_and_earns_profit() -> None:
    params = StockParameters()
    sim = simulate_policy(params, analytic_optimum(params)["q_star"])
    assert sim["profit"] > 0.0
    assert sim["fill_rate"] == pytest.approx(1.0, abs=1e-9)
    assert sim["stockout_units"] == 0.0
    assert sim["ending_inventory"] >= 0.0
    assert sim["roi"] > 0.0
    assert len(sim["inventory_path"]) == params.horizon_days + 1
    assert sim["orders_placed"] >= 1


def test_simulation_rejects_unaffordable_batch() -> None:
    params = StockParameters()
    with pytest.raises(ValueError):
        simulate_policy(params, params.max_initial_stock + 10.0)


def test_numeric_optimum_beats_neighbouring_batches() -> None:
    params = StockParameters()
    result = optimize_numeric(params, grid_points=240)
    q_opt = result["q_opt"]
    profit = result["profit"]
    assert simulate_policy(params, 0.8 * q_opt)["profit"] < profit
    assert simulate_policy(params, 1.2 * q_opt)["profit"] < profit
    assert q_opt <= params.max_initial_stock * (1.0 + 1e-9)


def test_batch_quantity_drivers_and_capital_ceiling() -> None:
    params = StockParameters()
    assert batch_elasticity(params, "demand_rate") == pytest.approx(0.5, abs=1e-3)
    assert batch_elasticity(params, "order_cost") == pytest.approx(0.5, abs=1e-3)
    assert batch_elasticity(params, "unit_cost") == pytest.approx(-0.5, abs=1e-3)
    assert batch_elasticity(params, "holding_rate") == pytest.approx(-0.5, abs=1e-3)
    assert batch_elasticity(params, "markup") == pytest.approx(0.0, abs=1e-9)
    assert batch_elasticity(params, "starting_capital") == pytest.approx(0.0, abs=1e-9)

    constrained = replace(params, starting_capital=10_000.0)
    assert batch_elasticity(constrained, "starting_capital") == pytest.approx(
        constrained.starting_capital / (constrained.starting_capital - constrained.order_cost),
        rel=1e-3,
    )

    rows = {row["field"]: row for row in build_driver_rows(params)}
    assert rows["markup"]["q_low"] == pytest.approx(rows["markup"]["q_high"], rel=1e-9)
    assert rows["starting_capital"]["q_low"] == pytest.approx(
        rows["starting_capital"]["q_high"], rel=1e-9
    )
    assert rows["demand_rate"]["q_high"] > rows["demand_rate"]["q_low"]
    assert rows["unit_cost"]["q_high"] < rows["unit_cost"]["q_low"]
    threshold = params.order_cost + params.unit_cost * analytic_eoq(params)
    assert threshold == pytest.approx(17_570.5, abs=0.2)


def test_study_writes_report_figures_and_summary(tmp_path) -> None:
    summary = run_study(tmp_path, quick=True)

    report_path = tmp_path / "reports" / "final_report.md"
    manifest_path = tmp_path / "reports" / "final_report.manifest.json"
    summary_path = tmp_path / "summary.json"

    assert summary["status"] == "Passed"
    assert report_path.exists()
    assert manifest_path.exists()
    assert summary_path.exists()
    assert len(summary["figures"]) == 7

    for figure in summary["figures"]:
        assert (tmp_path / "reports" / figure.split("reports/")[-1]).exists()

    report = report_path.read_text(encoding="utf-8")
    assert "Optimal Stock Quantity" in report
    assert "figures/profit_curve.png" in report
    assert str(tmp_path) not in report  # no absolute local paths in generated documentation

    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert str(tmp_path) not in summary_path.read_text(encoding="utf-8")
    assert payload["numeric"]["q_opt"] > 0
    assert payload["analytic"]["q_eoq"] > 0
    assert payload["stochastic"]["q_mean_optimum"] > 0
    assert payload["claims"]["verdicts"] == {
        "C1-EOQ-ELASTICITY": "Supported",
        "C2-MARGINAL-COST-BALANCE": "Supported",
        "C3-BALANCE-SHEET-INVARIANT": "Supported",
    }
    assert all(check["passed"] for check in payload["checks"])

    reopened = Project.open(tmp_path)
    reopened.verify_integrity(strict=True)
    assert len(reopened.ledger()) >= 5


def test_lead_time_zero_delivers_immediately_and_serves_full_demand() -> None:
    params = replace(StockParameters(), lead_time_days=0, safety_days=0.0)
    sim = simulate_policy(params, 200.0)
    assert sim["fill_rate"] == pytest.approx(1.0, abs=1e-12)
    assert sim["stockout_units"] == 0.0
    assert sim["on_order_ending"] == 0.0
    assert sim["orders_placed"] == math.ceil(params.horizon_demand / 200.0)
    assert sim["max_ledger_discrepancy"] < 1e-9


def test_double_entry_profit_path_has_no_transit_sawtooth_and_conserves_ledger() -> None:
    params = StockParameters()
    sim_cash_hold = simulate_policy(params, 1000.0)
    sim_imputed_hold = simulate_policy(replace(params, cash_holding_share=0.0), 1000.0)

    assert sim_cash_hold["max_ledger_discrepancy"] < 1e-9
    assert sim_imputed_hold["max_ledger_discrepancy"] < 1e-9
    # Total economic profit is identical when cash never starves reorders
    assert sim_cash_hold["profit"] == pytest.approx(sim_imputed_hold["profit"], rel=1e-12)

    # On any day with zero stockouts, daily economic profit change is >= (p-c)*D - S - max_daily_hold
    # (never drops by purchase principal -c*Q = -$12,000 when a replenishment order is placed)
    diffs = [
        sim_cash_hold["profit_path"][i + 1] - sim_cash_hold["profit_path"][i]
        for i in range(params.horizon_days)
    ]
    assert min(diffs) > -params.order_cost - 50.0


def test_zero_cost_and_insolvent_capital_edge_cases() -> None:
    free_hold = replace(StockParameters(), holding_rate=0.0)
    assert math.isinf(analytic_eoq(free_hold))
    opt_free_hold = analytic_optimum(free_hold)
    assert opt_free_hold["q_star"] == pytest.approx(free_hold.max_initial_stock)
    assert opt_free_hold["capital_binding"] is True

    free_order = replace(StockParameters(), order_cost=0.0)
    assert analytic_eoq(free_order) == 0.0
    opt_free_order = analytic_optimum(free_order)
    assert opt_free_order["q_star"] == 0.0
    assert opt_free_order["profit_rate"] == pytest.approx(
        free_order.unit_margin * free_order.demand_rate
    )

    insolvent = replace(StockParameters(), starting_capital=100.0, order_cost=250.0)
    opt_insolvent = analytic_optimum(insolvent)
    assert opt_insolvent["q_star"] == 0.0
    assert opt_insolvent["profit_horizon"] == 0.0
    assert batch_elasticity(insolvent, "starting_capital") == 0.0


def test_synchronous_integer_cycles_match_continuous_eoq_to_machine_precision() -> None:
    sync_params = replace(StockParameters(), horizon_days=360, safety_days=0.0)
    for n_batches in (8, 9, 10, 12, 15, 18, 20):
        q = sync_params.horizon_demand / n_batches
        sim = simulate_policy(sync_params, q)
        expected_profit = analytic_horizon_profit(sync_params, q)
        assert sim["orders_placed"] == n_batches
        assert sim["ending_inventory"] == pytest.approx(0.0, abs=1e-10)
        assert sim["avg_inventory"] == pytest.approx(0.5 * q, rel=1e-12)
        assert sim["profit"] == pytest.approx(expected_profit, abs=1e-9)


def test_rosolver_model_and_symbolic_closure() -> None:
    model = Model.from_file(MODEL_PATH)
    assert model.validate(strict=True) == []
    bundle = derive_eoq_symbolically(StockParameters())
    assert bundle["homogeneity"].passed is True
    assert bundle["homogeneity"].max_abs_residual == pytest.approx(0.0, abs=1e-12)
    assert bundle["foc_scales"].passed is True
    assert bundle["foc_scales"].dominant_balance_ratio == pytest.approx(1.0, rel=1e-12)
