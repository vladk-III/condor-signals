"""The daily pipeline, run by GitHub Actions.

  python engine/run.py morning   train, forecast, blend, price and log condors
  python engine/run.py quotes    re-price today's condors (no training, no logging)
  python engine/run.py close     settle expired condors, refresh the history

All modelling lives in predictor.py (the Colab notebook's own code). This file
only replaces the notebook's buttons, and writes what the app reads:
  state/app/today.json         today's signals and legs
  state/app/performance.json   historical tracking
  state/*.csv                  the logs that used to live on Google Drive
"""
import datetime
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE = os.environ.setdefault("STOCK_PREDICTOR_PERSIST_DIR", os.path.join(ROOT, "state"))
WORK = os.environ.get("WORK_DIR", os.path.join(ROOT, "work"))
os.makedirs(WORK, exist_ok=True)
os.makedirs(os.path.join(STATE, "app"), exist_ok=True)
os.chdir(WORK)   # predictor.py keeps the collector files in the working directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import predictor as p  # noqa: E402

# A checkout of the collector repo. Read from disk rather than from
# raw.githubusercontent.com, which can serve a file several minutes old.
if os.environ.get("DATA_DIR"):
    p.OPTIONS_CSV_URL, p.STRIKES_CSV_URL, p.DAILY_CSV_URL = (
        os.path.join(os.environ["DATA_DIR"], f)
        for f in ("options_data.csv", "strike_level_data.csv", "daily_data.csv"))

# The settings used in the notebook.
BPS_SETTINGS = {"beta": 0.90, "delta": 0.90, "n_particles": 2000, "burn_in": 0}
# On 2026-08-31 the Hierarchical model logged impossible weekly forecasts (GLD
# down 1,700%), which made every weekly range several times too wide.
# True leaves out of BPS training any forecast beyond MAX_FORECAST expected
# moves; False trains exactly as the notebook does.
DROP_IMPOSSIBLE_FORECASTS = True
MAX_FORECAST = 10
RR_FLOOR = 0.11            # the "Reward/Risk >= 0.11" rule
TODAY_JSON = os.path.join(STATE, "app", "today.json")
PERFORMANCE_JSON = os.path.join(STATE, "app", "performance.json")
LEG_ORDER = [("Long Put", "BUY", "PUT"), ("Short Put", "SELL", "PUT"),
             ("Short Call", "SELL", "CALL"), ("Long Call", "BUY", "CALL")]
STRATEGIES = p.PERF_STRATEGIES[:-1] + [("rr_floor", f"Reward/Risk ≥ {RR_FLOOR:.2f}")] + p.PERF_STRATEGIES[-1:]


# Rows whose two prices aren't comparable, so the "move" between them never
# happened. ETHA had a 1-for-3 reverse split on 2026-10-06 ($20.58 -> $61.35).
BAD_ROWS = {("ETHA", "end_of_week", "2026-10-05")}


def without_bad_rows(d):
    if d.empty:
        return d
    bad = [k in BAD_ROWS for k in zip(d["ticker"], d["horizon"], d["period_key"].astype(str))]
    return d[~np.array(bad)].reset_index(drop=True)


# Neither the models, the blend nor the accuracy scores see them.
_notebook_dataset, _notebook_graded = p.build_pooled_dataset, p.graded_predictions
p.build_pooled_dataset = lambda group: without_bad_rows(_notebook_dataset(group))
p.graded_predictions = lambda: without_bad_rows(_notebook_graded())

_notebook_training_series = p.build_bps_training_series


def logged_too_late(d):
    """True where the saved forecast was made on or after its outcome's day.
    In the notebook, a Friday run overwrote Monday's weekly forecast with one
    trained on that Friday's price, so it isn't a forecast at all."""
    log = p.read_table(p.PRED_LOG_CSV)
    key = ["ticker", "horizon", "period_key"]
    made = pd.to_datetime(log["run_timestamp"], format="mixed", utc=True).dt.tz_convert(p.ET)
    made = made.dt.strftime("%Y-%m-%d").groupby([log[k].astype(str) for k in key]).max()
    made = made.reindex(pd.MultiIndex.from_frame(d[key].astype(str))).to_numpy(dtype=object)
    return pd.Series(made, d.index).fillna("") >= d["outcome_date"].astype(str)


def training_series(graded, horizon):
    rows = _notebook_training_series(graded, horizon)
    if horizon == "end_of_week" and not rows.empty:
        rows = rows[~logged_too_late(rows.assign(horizon=horizon))].reset_index(drop=True)
    if not DROP_IMPOSSIBLE_FORECASTS or rows.empty:
        return rows
    return rows[rows[p.BPS_CORE_AGENTS].abs().max(axis=1) <= MAX_FORECAST].reset_index(drop=True)


p.build_bps_training_series = training_series


# One BPS run's forecast depends noticeably on its random seed, so each blend is
# BPS_RUNS runs pooled into one: all their particles, each run counting equally.
BPS_RUNS = 16
CHECK_GROUPS = 4
MAX_SEED_SPREAD = 0.10     # of the forecast's standard deviation
bps_checks = {}
_notebook_particle_filter = p.run_bps_particle_filter


def pool_histories(histories):
    """The history a pooled blend would have had: average forecast, and a
    variance that adds how much the runs disagree."""
    out = histories[0].copy()
    stack = lambda c: np.stack([h[c].to_numpy(float) for h in histories])  # noqa: E731
    for c in ("forecast", "forecast_vol_units", "variance", "intercept",
              *(c for c in out if c.startswith("weight_"))):
        out[c] = stack(c).mean(axis=0)
    out["predictive_std"] = np.sqrt((stack("predictive_std") ** 2).mean(axis=0) + stack("forecast").var(axis=0))
    out["ess"] = len(histories) ** 2 / (1 / stack("ess")).sum(axis=0)
    out["error"] = out["actual"] - out["forecast"]
    out["predicted_price"] = out["start_price"] * (1 + out["forecast"])
    out["ci_low_price"] = out["start_price"] * (1 + out["forecast"] - 1.645 * out["predictive_std"])
    out["ci_high_price"] = out["start_price"] * (1 + out["forecast"] + 1.645 * out["predictive_std"])
    return out


def pool_states(states):
    out = dict(states[0])
    for c in ("m_particles", "C_particles", "S_particles", "n_particles_state"):
        out[c] = np.concatenate([s[c] for s in states])
    out["weights"] = np.concatenate([s["weights"] for s in states]) / len(states)
    out["n_particles"] = sum(s["n_particles"] for s in states)
    return out


def seed_spread(histories):
    """How far forecasts disagree on the latest period: the largest gap between
    their means, and between their range widths, over any ticker, both as a
    share of the forecast's standard deviation."""
    last = histories[0]["period_key"].max()
    runs = [h[h["period_key"] == last].set_index("ticker") for h in histories]
    mean, sd = (pd.concat([h[c] for h in runs], axis=1) for c in ("forecast", "predictive_std"))
    gap = lambda x: float(((x.max(axis=1) - x.min(axis=1)) / sd.mean(axis=1)).max())  # noqa: E731
    return gap(mean), gap(sd)


_calendar_days = p.trading_days_after


def days_to_forget(training_df):
    """The k in the filter's C / beta^k and n * delta^k. The notebook counts
    every trading day since the last forecast or outcome, so weeks with no
    forecasts wipe the blend's memory although it learned nothing in them.
    Here a stretch with no forecast awaiting its outcome counts as one day;
    while one is open (Monday to Friday, say) every trading day still counts."""
    spans = set(zip(training_df["period_key"].astype(str), training_df["outcome_date"].astype(str)))

    def k(last, date):
        days = _calendar_days(last, date)
        waiting = any(made <= str(last) and str(date) <= due for made, due in spans)
        return days if waiting else min(days, 1)
    return k


def particle_filter(training_df, **kwargs):
    p.trading_days_after = days_to_forget(training_df)   # the filter's only use of it is k
    try:
        return pooled_filter(training_df, **kwargs)
    finally:
        p.trading_days_after = _calendar_days


def pooled_filter(training_df, **kwargs):
    runs = [_notebook_particle_filter(training_df, **{**kwargs, "seed": 42 + i,
                                                      "progress_job": None if i else kwargs.get("progress_job")})
            for i in range(BPS_RUNS)]
    histories, states = zip(*runs)
    history, state = pool_histories(histories), pool_states(states)
    # Would other seeds give the same pooled forecast? Compare separate groups of
    # runs; a group's random error is sqrt(CHECK_GROUPS) times the whole pool's.
    groups = [pool_histories(histories[i::CHECK_GROUPS]) for i in range(CHECK_GROUPS)]
    forecast_gap, width_gap = (g / CHECK_GROUPS ** 0.5 for g in seed_spread(groups))
    z = (history["error"] / history["predictive_std"]).abs()
    bps_checks[kwargs["progress_label"]] = {
        "mixed": max(forecast_gap, width_gap) <= MAX_SEED_SPREAD, "max_spread": MAX_SEED_SPREAD,
        "forecast_gap": forecast_gap, "width_gap": width_gap, "runs": BPS_RUNS,
        "min_ess": float(history["ess"].min() / state["n_particles"]),
        "coverage": float((z <= 1.645).mean()), "last_outcome": history["outcome_date"].max()}
    return history, state


p.run_bps_particle_filter = particle_filter


# ---------------------------------------------------------
# Output helpers
# ---------------------------------------------------------
def clean(x):
    """JSON-safe copy: numpy types to Python, NaN/inf to None."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return round(float(x), 6) if math.isfinite(x) else None
    return None if x is None or x is pd.NaT else str(x)


def write_json(path, data):
    with open(path + ".tmp", "w") as f:
        json.dump(clean(data), f, ensure_ascii=False, allow_nan=False)
    os.replace(path + ".tmp", path)


def now_iso():
    return datetime.datetime.now(p.ET).isoformat(timespec="seconds")


# ---------------------------------------------------------
# Signals
# ---------------------------------------------------------
def signal(c):
    """TRADE needs both rules: the ✓ flag (Reward/Risk clears break-even by the
    margin, no earnings, live quotes) and Reward/Risk >= RR_FLOOR. A ⚠ flag that
    clears the floor is CAUTION; everything else is SKIP."""
    flag = p.condor_trade_flag(c)
    clears = p.condor_reward_risk(c["net_credit"], c["max_loss"]) >= RR_FLOOR - 1e-9
    verdict = "SKIP"
    if clears and flag.startswith("✓"):
        verdict = "TRADE"
    elif clears and flag.startswith("⚠"):
        verdict = "CAUTION"
    return verdict, flag, bool(clears)


def min_credit(c):
    """Lowest credit ($ per contract) that still passes both rules, rounded up
    to the cent. The break-even ratio doesn't depend on the credit."""
    be = p.condor_breakeven_rr(c)
    if pd.isna(be):
        return None
    need = max(be + p.TRADE_EDGE_MARGIN, RR_FLOOR)
    width = c["max_loss"] + c["net_credit"]
    return math.ceil(round(width * need / (1 + need) * 100, 6))


def condor_json(c):
    verdict, flag, clears = signal(c)
    return {
        "coverage": c.get("coverage"), "signal": verdict, "flag": flag, "clears_floor": clears,
        "legs": [{"action": a, "type": t, "strike": c["legs"][n]["strike"], "price": c["legs"][n]["premium"]}
                 for n, a, t in LEG_ORDER],
        "credit": c["net_credit"] * 100, "mid_credit": c["mid_credit"] * 100,
        "natural_credit": c["natural_credit"] * 100, "min_credit": min_credit(c),
        "max_loss": c["max_loss"] * 100, "reward_risk": p.condor_reward_risk(c["net_credit"], c["max_loss"]),
        "breakeven_rr": p.condor_breakeven_rr(c), "expected_value": c.get("expected_value"),
        "p_keep_credit": c.get("p_full_credit"), "range": [c["ci_low"], c["ci_high"]],
        "breakevens": [c["lower_breakeven"], c["upper_breakeven"]], "quote_flag": c.get("quote_flag") or None,
    }


def trade_json(c):
    return {**condor_json(c), "ticker": c["ticker"], "tenor": c["tenor"], "dte": c["dte"],
            "expiration": c["expiration_date"], "spot": c["spot_at_trade"], "priced_at": c["trade_time"],
            "matches_forecast_expiry": c.get("expiration_is_next_trading_day", True),
            "earnings_date": c.get("earnings_date") or None, "exdiv_date": c.get("exdiv_date") or None,
            "predicted_return": c.get("predicted_return"), "predicted_std": c.get("predicted_std"),
            "other_levels": sorted((condor_json(s) for s in c.get("shadows", [])), key=lambda s: -s["coverage"])}


def price_condors(predictions, source):
    """The notebook's 'Trade Iron Condors' button with its default settings:
    BPS blend, daily + weekly, range scaling and calibration on, best
    expected-value coverage level per ticker."""
    cal_table = p.range_calibration_table()
    condors, skipped = [], {}
    for tenor in p.IC_TENORS:
        why = {}
        condors += p.build_live_iron_condors(
            predictions, model_name=p.IC_TRADE_MODEL, price_source=source, tenor=tenor, scale_range=True,
            skipped=why, coverage=p.IC_COVERAGE_BEST_EV,
            calibration=p.range_calibration(p.IC_TRADE_MODEL, tenor, cal_table))
        skipped.update(why)
    rank = {"TRADE": 0, "CAUTION": 1, "SKIP": 2}
    condors.sort(key=lambda c: (rank[signal(c)[0]], -p._ev_score(c)))
    return condors, skipped


def predict():
    """predict_now(), but a week's first saved forecast is kept, like its first
    trade. Today's signals still use the new forecast."""
    key = ["model_name", "ticker", "horizon", "period_key"]
    before = p.read_table(p.PRED_LOG_CSV)
    predictions = p.predict_now()
    if not before.empty:
        weekly = before[before["horizon"] == "end_of_week"]
        log = pd.concat([weekly, p.read_table(p.PRED_LOG_CSV)], ignore_index=True)
        p.write_table(p.PRED_LOG_CSV, log[~log.duplicated(key)])
    return predictions


def blended_forecasts(predictions):
    """One BPS forecast per ticker, saved so 'quotes' can re-price without
    the trained models."""
    out = []
    for ticker, g in predictions.groupby("ticker"):
        r = g.iloc[0]
        start, lo, hi, mean, std = p.get_live_blended_ci(ticker, g, r["horizon"])
        if start is None:
            continue
        out.append({"ticker": ticker, "horizon": r["horizon"], "period_key": r["period_key"],
                    "target_date": r["target_date"], "dte": r["dte"], "start_price": start,
                    "predicted_price": start * (1 + mean), "ci_low": lo, "ci_high": hi,
                    "predicted_return": mean, "predicted_std": std})
    return out


# ---------------------------------------------------------
# Historical tracking
# ---------------------------------------------------------
def picks_for(trades, rule):
    if rule == "rr_floor":
        return trades[trades["rr"] >= RR_FLOOR - 1e-9] if not trades.empty else trades
    return p.strategy_picks(trades, rule)[0]


def stats(d):
    """performance_stats plus average risk and max drawdown (largest fall of
    the per-period cumulative P&L below its previous high, from $0)."""
    st = p.performance_stats(d)
    if st["n"] == 0:
        return st
    cum = d.groupby("period_key")["pnl"].sum().sort_index().cumsum()
    peak = np.maximum(cum.cummax(), 0)
    return {**st, "risk": float(d["risk"].mean()), "max_drawdown": float((cum - peak).min())}


def error_stats(d):
    """Forecast vs actual moves, both as a share of the starting price."""
    error, moved = (d["predicted_return"] - d["actual_return"]).abs(), d["actual_return"] != 0
    inside = d["actual_price"].between(d["ci_low_price"], d["ci_high_price"])
    return {"n": len(d), "error": float(error.mean()),
            "direction": float((d["predicted_return"] > 0).eq(d["actual_return"] > 0)[moved].mean()),
            "inside": float(inside.mean())}


def forecast_accuracy(limit=100):
    """How close the forecasts came, per horizon. Every BPS forecast here was
    made before its outcome was known. All models are scored on the same
    forecasts, next to the simplest guess: that the price won't move."""
    graded = p.graded_predictions_with_bps()
    if graded.empty:
        return {}
    key = ["ticker", "horizon", "period_key"]
    graded = graded.drop_duplicates(["model_name", *key], keep="last").copy()
    graded["actual_return"] = graded["actual_price"] / graded["start_price"] - 1
    out = {}
    for horizon in p.BPS_HORIZONS:
        d = graded[graded["horizon"] == horizon]
        bps = d[d["model_name"] == p.BPS_MODEL_NAME]
        late = logged_too_late(bps)
        bps = bps[~late]
        if bps.empty:
            continue
        d = d.merge(bps[key], on=key)
        still = {"name": "No change", "n": len(bps), "error": float(bps["actual_return"].abs().mean())}
        latest = bps.sort_values(["period_key", "ticker"], ascending=[False, True]).head(limit)
        out[horizon] = {
            "label": p.HORIZON_LABELS[horizon], "left_out": int(late.sum()),
            "periods": bps["period_key"].nunique(),
            "models": [{"name": m, **error_stats(d[d["model_name"] == m])}
                       for m in (p.BPS_MODEL_NAME, *p.BPS_CORE_AGENTS)] + [still],
            "tickers": sorted(({"name": t, **error_stats(g), "no_change": float(g["actual_return"].abs().mean())}
                               for t, g in bps.groupby("ticker")), key=lambda r: r["error"]),
            "forecasts": [{"ticker": r.ticker, "date": r.period_key, "outcome_date": r.outcome_date,
                           "start": r.start_price, "predicted": r.predicted_price, "actual": r.actual_price,
                           "range": [r.ci_low_price, r.ci_high_price]} for r in latest.itertuples()]}
    return out


def performance_json():
    graded = p.graded_iron_condor_log()
    trades = p.performance_trades(graded, p.IC_TRADE_MODEL) if not graded.empty else pd.DataFrame()
    views = {}
    for level, label in p.PERF_LEVEL_VIEWS:
        d = p.performance_level(trades, level)
        view = {"label": label, "strategies": [], "tickers": [], "dte": []}
        for rule, name in STRATEGIES:
            picks = picks_for(d, rule) if not d.empty else d
            row = {"rule": rule, "name": name, **stats(picks), "curve": []}
            if not picks.empty:
                cum = picks.groupby("period_key")["pnl"].sum().sort_index().cumsum()
                row["curve"] = [[k, v] for k, v in cum.items()]
            view["strategies"].append(row)
        if not d.empty:
            view["tickers"] = sorted(({"name": t, **stats(g)} for t, g in d.groupby("ticker")),
                                     key=lambda r: -r["total"])
            view["dte"] = [{"name": k, **stats(g)} for k, g in d.groupby(d["dte"].map(p._dte_label))]
        views[level] = view
    write_json(PERFORMANCE_JSON, {"updated": now_iso(), "rr_floor": RR_FLOOR, "views": views,
                                  "accuracy": forecast_accuracy(),
                                  "trades": track_record(graded)})


def track_record(graded, limit=150):
    """The condors traded at their chosen level, newest first; pnl is null
    until the expiration close is in."""
    log = p._read_ic_log()
    log = log[(log["model_name"] == p.IC_TRADE_MODEL)] if not log.empty else log
    if log.empty:
        return []
    key = p.IC_LOG_KEY_COLS
    done = {}
    if not graded.empty:
        done = {tuple(r[k] for k in key): r for r in graded.astype({k: str for k in key}).to_dict("records")}
    rows = []
    for r in log.sort_values(["period_key", "ticker"], ascending=[False, True]).head(limit).to_dict("records"):
        g = done.get(tuple(str(r[k]) for k in key), {})
        rows.append({"ticker": r["ticker"], "date": p._ic_trade_date(r), "expiration": str(r["expiration_date"])[:10],
                     "tenor": r["tenor"], "dte": r["dte"], "coverage": r["coverage"],
                     "strikes": [r["long_put_strike"], r["short_put_strike"], r["short_call_strike"],
                                 r["long_call_strike"]],
                     "credit": g.get("net_credit", r["net_credit"]) * 100,
                     "max_loss": g.get("max_loss", r["max_loss"]) * 100,
                     "reward_risk": p.condor_reward_risk(r["net_credit"], r["max_loss"]),
                     "close": g.get("actual_price"), "pnl": g.get("pnl"), "split": g.get("split_flag", False)})
    return rows


# ---------------------------------------------------------
# Stages
# ---------------------------------------------------------
def sync():
    messages = p.sync_all_from_github()
    print("\n".join(messages))
    if any("error" in m or "incomplete" in m for m in messages[:4]):
        sys.exit("The collector's files could not be downloaded.")


def morning():
    sync()
    today = datetime.datetime.now(p.ET).date()
    latest = str(p.read_table(p.DAILY_CSV)["snapshot_date"].max())
    if latest != today.isoformat() and not os.environ.get("ALLOW_STALE"):
        sys.exit(f"The newest pull is {latest}, not today ({today}) -- not trading on old data.")
    training = p.train_bayesian_models()
    predictions = predict()
    trained_at = now_iso()
    blend = p.train_bps_blend(**BPS_SETTINGS)
    blend = {hz: {**b, "label": p.HORIZON_LABELS[hz], **bps_checks.get(p.HORIZON_LABELS[hz], {})}
             for hz, b in blend.items()}
    predictions = predictions.dropna(subset=["predicted_return"])
    condors, skipped = price_condors(predictions, os.environ.get("PRICE_SOURCE", "yahoo_live"))
    kept_weekly = p.log_iron_condors(condors)
    write_json(TODAY_JSON, {
        "data_date": latest, "forecast_at": now_iso(), "priced_at": now_iso(), "rr_floor": RR_FLOOR,
        "condors": [trade_json(c) for c in condors], "skipped": skipped, "weekly_kept": kept_weekly,
        "forecasts": blended_forecasts(predictions),
        "models": {"trained_at": trained_at, "training": training, "blend": blend, "settings": BPS_SETTINGS}})
    performance_json()


def quotes():
    """New prices on this morning's forecasts. Nothing is logged: the history
    keeps the morning's trade, as if you had traded once."""
    with open(TODAY_JSON) as f:
        today = json.load(f)
    if today["data_date"] != datetime.datetime.now(p.ET).date().isoformat():
        sys.exit(f"The last forecasts are from {today['data_date']} -- run the models first.")
    saved = {f["ticker"]: f for f in today["forecasts"]}
    p.get_live_blended_ci = lambda ticker, _g, _hz="next_day": tuple(
        saved[ticker][k] for k in ("start_price", "ci_low", "ci_high", "predicted_return", "predicted_std"))
    condors, skipped = price_condors(pd.DataFrame(today["forecasts"]), "yahoo_live")
    if not condors:
        sys.exit(f"Yahoo returned no usable chains: {skipped}")
    write_json(TODAY_JSON, {**today, "priced_at": now_iso(), "condors": [trade_json(c) for c in condors],
                            "skipped": skipped})


def close():
    sync()
    p.train_bps_blend(**BPS_SETTINGS)   # grades the forecasts; fast, and needs no other models
    performance_json()


if __name__ == "__main__":
    {"morning": morning, "quotes": quotes, "close": close}[sys.argv[1]]()
