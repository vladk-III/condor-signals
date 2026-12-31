"""Runs against synthetic condors; no network, no training."""
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

os.environ["STOCK_PREDICTOR_PERSIST_DIR"] = tempfile.mkdtemp()
os.environ["WORK_DIR"] = tempfile.mkdtemp()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "engine"))
import run  # noqa: E402

p = run.p


def condor(credit, sd=3.04, **extra):
    legs = {n: {"strike": k, "premium": 1.0} for n, k in
            [("Long Put", 90.0), ("Short Put", 95.0), ("Short Call", 105.0), ("Long Call", 110.0)]}
    c = {"legs": legs, "net_credit": credit, "max_loss": 5 - credit, "coverage": 0.9, "mid_credit": credit,
         "natural_credit": credit, "ci_low": 95.0, "ci_high": 105.0, "lower_breakeven": 95 - credit,
         "upper_breakeven": 105 + credit, "ticker": "SPY", "tenor": "daily", "dte": 1,
         "expiration_date": "2026-12-30", "spot_at_trade": 100.0, "trade_time": "2026-12-29T10:05",
         "source": "yahoo_live", "model_name": p.IC_TRADE_MODEL, "period_key": "2026-12-29", "snapshot_date": "2026-12-29", **extra}
    c["expected_value"], c["p_full_credit"], _ = p.condor_expected_value(c, 100, sd)
    return c


def test_trade_needs_both_rules():
    assert run.signal(condor(0.60))[0] == "TRADE"        # R 0.136, clears both
    assert run.signal(condor(0.40))[0] == "SKIP"         # ✓ flag, but R 0.087 < 0.11
    assert run.signal(condor(0.40))[1].startswith("✓")
    assert run.signal(condor(0.60, sd=6))[0] == "SKIP"   # R clears the floor, EV negative
    assert run.signal(condor(0.60, earnings_date="2026-12-30"))[0] == "CAUTION"


@pytest.mark.parametrize("sd", [2.0, 3.04, 4.0, 5.0])
def test_min_credit_is_the_exact_boundary(sd):
    cents = run.min_credit(condor(0.60, sd=sd))
    assert run.signal(condor(cents / 100, sd=sd))[0] == "TRADE"
    assert run.signal(condor((cents - 1) / 100, sd=sd))[0] != "TRADE"


def test_drawdown_counts_a_first_loss():
    d = pd.DataFrame({"period_key": list("abcd"), "pnl": [-20.0, 50, -45, 30], "credit": 10.0, "risk": 90.0,
                      "in_range": True, "kept_full_credit": True})
    assert run.stats(d)["max_drawdown"] == -45
    assert run.stats(d.head(1))["max_drawdown"] == -20
    assert run.stats(d.iloc[[1]])["max_drawdown"] == 0


def test_json_has_no_nan():
    assert json.dumps(run.clean({"a": np.nan, "b": np.float64(1.5), "c": [np.inf], "d": np.bool_(True)}),
                      allow_nan=False) == '{"a": null, "b": 1.5, "c": [null], "d": true}'


def test_accuracy_scores_every_model_on_the_same_forecasts(monkeypatch):
    def row(model, ticker, predicted, actual=101.0):
        return {"model_name": model, "ticker": ticker, "horizon": "next_day", "period_key": "2026-12-29",
                "outcome_date": "2026-12-30", "start_price": 100.0, "predicted_price": predicted,
                "predicted_return": predicted / 100 - 1, "ci_low_price": 98.0, "ci_high_price": 102.0,
                "actual_price": actual}
    monkeypatch.setattr(p, "graded_predictions_with_bps", lambda: pd.DataFrame([
        row(p.BPS_MODEL_NAME, "SPY", 100.5), row(p.BPS_MODEL_NAME, "QQQ", 99.5, 97.0),
        row("Hierarchical", "SPY", 98.0), row("Hierarchical", "QQQ", 101.0, 97.0),
        row("Hierarchical", "TSLA", 500.0), row(p.BPS_MODEL_NAME, "IWM", 101.0), row("GP", "IWM", 101.0), row("GP", "SPY", 101.0), row("GP", "QQQ", 97.0, 97.0)]))
    made = {"SPY": "2026-12-29T15:00:00+00:00", "QQQ": "2026-12-30T01:00:00+00:00",   # 8pm ET the evening before
            "IWM": "2026-12-30T15:00:00+00:00"}
    monkeypatch.setattr(p, "read_table", lambda _: pd.DataFrame(
        [{"ticker": t, "horizon": "next_day", "period_key": "2026-12-29", "run_timestamp": at}
         for t, at in made.items()]))
    out = run.forecast_accuracy()["next_day"]
    assert (out["left_out"], out["periods"]) == (1, 1)   # IWM was logged on its outcome day
    bps, hier, gp, still = out["models"]
    assert (bps["n"], bps["error"], bps["direction"], bps["inside"]) == (2, pytest.approx(0.015), 1.0, 0.5)
    assert (hier["n"], hier["error"], hier["direction"]) == (2, pytest.approx(0.035), 0.0)   # TSLA has no blend
    assert gp["error"] == pytest.approx(0)
    assert still["error"] == pytest.approx(0.02)
    assert [t["name"] for t in out["tickers"]] == ["SPY", "QQQ"]


def test_logged_condor_is_settled_and_tracked():
    c = condor(0.60)
    shadow = {**condor(0.90), "model_name": p._coverage_model_name(0.7, p.IC_TRADE_MODEL),
              "baseline_for": p.IC_TRADE_MODEL, "coverage": 0.7}
    p.log_iron_condors([{**c, "shadows": [shadow], "baselines": []},
                        {**condor(0.60), "ticker": "QQQ", "shadows": [], "baselines": []}])
    p.write_table(p.CLOSES_CSV, pd.DataFrame([["SPY", "2026-12-30", 107.0, 0, 0]], columns=p.CLOSES_COLUMNS))
    run.performance_json()
    out = json.load(open(run.PERFORMANCE_JSON))
    spy, qqq = {t["ticker"]: t for t in out["trades"]}["SPY"], {t["ticker"]: t for t in out["trades"]}["QQQ"]
    assert spy["pnl"] == pytest.approx(60 - 200)          # $2 past the short call
    assert qqq["pnl"] is None                             # still pending
    floor = next(s for s in out["views"]["traded"]["strategies"] if s["rule"] == "rr_floor")
    assert (floor["n"], floor["total"], floor["max_drawdown"]) == (1, pytest.approx(-140), pytest.approx(-140))
    seventy = next(s for s in out["views"]["0.7"]["strategies"] if s["rule"] == "all")
    assert seventy["total"] == pytest.approx(90 - 200)


def test_impossible_forecasts_are_dropped_from_training(monkeypatch):
    rows = pd.DataFrame({a: [0.5, -0.2] for a in p.BPS_CORE_AGENTS})
    rows.loc[1, p.BPS_CORE_AGENTS[0]] = -597.7
    monkeypatch.setattr(run, "_notebook_training_series", lambda *_: rows)
    monkeypatch.setattr(run, "logged_too_late", lambda d: pd.Series(False, d.index))
    assert run.training_series(None, "end_of_week").index.tolist() == [0]
    monkeypatch.setattr(run, "DROP_IMPOSSIBLE_FORECASTS", False)
    assert len(run.training_series(None, "end_of_week")) == 2


def test_seed_spread_compares_the_latest_period_in_standard_deviations():
    def history(shift):
        return pd.DataFrame({"period_key": ["a", "b", "b"], "ticker": ["SPY", "SPY", "QQQ"],
                             "forecast": [9 * shift, 0.0, shift], "predictive_std": [1.0, 0.02, 0.02]})
    forecast_gap, width_gap = run.seed_spread([history(0.0), history(0.001), history(-0.003)])
    assert forecast_gap == pytest.approx(0.004 / 0.02)
    assert width_gap == 0


def test_weekly_training_leaves_out_forecasts_saved_after_the_outcome(monkeypatch):
    rows = pd.DataFrame({"ticker": ["SPY", "SPY"], "period_key": ["2026-10-19", "2026-10-26"],
                         "outcome_date": ["2026-10-23", "2026-10-30"], **{a: [0.1, 0.1] for a in p.BPS_CORE_AGENTS}})
    monkeypatch.setattr(run, "_notebook_training_series", lambda *_: rows)
    monkeypatch.setattr(p, "read_table", lambda _: pd.DataFrame(
        {"ticker": "SPY", "horizon": "end_of_week", "period_key": rows["period_key"],
         "run_timestamp": ["2026-10-23T15:17:34+00:00", "2026-10-26T14:44:57+00:00"]}))
    assert run.training_series(None, "end_of_week")["period_key"].tolist() == ["2026-10-26"]
    assert len(run.training_series(None, "next_day")) == 2   # daily training is unchanged


def test_first_weekly_forecast_is_kept_and_daily_ones_are_replaced(monkeypatch):
    def log(price, week="2026-12-28"):
        return pd.DataFrame([{"model_name": "GP", "ticker": "XOM", "horizon": h, "period_key": k, "predicted_price": price}
                             for h, k in (("end_of_week", week), ("next_day", "2026-12-30"))])
    p.write_table(p.PRED_LOG_CSV, log(1.0))
    monkeypatch.setattr(p, "predict_now", lambda: p.write_table(p.PRED_LOG_CSV, log(2.0)) or "today's")
    assert run.predict() == "today's"
    saved = p.read_table(p.PRED_LOG_CSV).set_index("horizon")["predicted_price"]
    assert saved.to_dict() == {"end_of_week": 1.0, "next_day": 2.0}
    monkeypatch.setattr(p, "predict_now", lambda: p.write_table(
        p.PRED_LOG_CSV, pd.concat([p.read_table(p.PRED_LOG_CSV), log(3.0, "2027-01-04").head(1)])))
    run.predict()
    weekly = p.read_table(p.PRED_LOG_CSV).query("horizon == 'end_of_week'")
    assert dict(zip(weekly["period_key"], weekly["predicted_price"])) == {"2026-12-28": 1.0, "2027-01-04": 3.0}


def test_pooling_averages_runs_and_adds_their_disagreement():
    def history(forecast):
        return pd.DataFrame({"start_price": [100.0], "actual": [0.0], "ess": [1000.0], "predictive_std": [0.03],
                             "forecast": [forecast], **{c: [0.0] for c in ("forecast_vol_units", "variance", "intercept")}})
    h = run.pool_histories([history(-0.04), history(0.04)]).iloc[0]
    assert (h["forecast"], h["predictive_std"], h["ess"]) == (0, pytest.approx(0.05), pytest.approx(2000))
    assert h["ci_high_price"] == pytest.approx(100 * (1 + 1.645 * 0.05))
    state = {c: np.zeros(3) for c in ("m_particles", "C_particles", "S_particles", "n_particles_state")}
    pooled = run.pool_states([{**state, "weights": np.array([1.0, 0, 0]), "n_particles": 3}] * 2)
    assert pooled["weights"].tolist() == [0.5, 0, 0, 0.5, 0, 0] and pooled["n_particles"] == 6


def test_weeks_without_forecasts_count_as_one_day_of_forgetting():
    daily = pd.DataFrame({"period_key": ["2026-11-16", "2026-11-17", "2026-12-30"],
                          "outcome_date": ["2026-11-17", "2026-11-18", "2026-12-31"]})
    k = run.days_to_forget(daily)
    assert (k("2026-11-16", "2026-11-17"), k("2026-11-17", "2026-11-18")) == (1, 1)   # as before
    assert run._calendar_days("2026-11-18", "2026-12-30") == 28 and k("2026-11-18", "2026-12-30") == 1
    assert k("2026-12-31", "2026-12-31") == 0
    weekly = run.days_to_forget(pd.DataFrame({"period_key": ["2026-10-26", "2026-11-16"],
                                              "outcome_date": ["2026-10-30", "2026-11-20"]}))
    assert (weekly("2026-10-26", "2026-10-30"), weekly("2026-10-30", "2026-11-16")) == (4, 1)


def test_filter_uses_the_gap_rule_and_puts_the_calendar_back(monkeypatch):
    seen = {}
    monkeypatch.setattr(run, "pooled_filter", lambda d, **_: seen.update(k=p.trading_days_after("2026-11-17", "2026-12-30")))
    run.particle_filter(pd.DataFrame({"period_key": ["2026-11-16", "2026-12-30"],
                                      "outcome_date": ["2026-11-17", "2026-12-31"]}))
    assert seen["k"] == 1 and p.trading_days_after("2026-11-17", "2026-12-30") == 29


def test_split_week_is_left_out():
    d = pd.DataFrame({"ticker": ["ETHA", "ETHA", "XOM"], "horizon": "end_of_week",
                      "period_key": ["2026-10-05", "2026-10-12", "2026-10-05"]})
    assert run.without_bad_rows(d)[["ticker", "period_key"]].values.tolist() == [["ETHA", "2026-10-12"], ["XOM", "2026-10-05"]]
    assert run.without_bad_rows(pd.DataFrame()).empty
