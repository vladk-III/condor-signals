"""
Options-Based Price Predictor -- Dash app for Google Colab.
Paste this whole cell into Colab and run it.

Korean modern aesthetic. Delta-implied price analysis.

Options data (options_data.csv, strike_level_data.csv, daily_data.csv) all
comes from the GitHub Actions collector -- nothing is collected in this app,
just synced fresh each session via the "Sync from GitHub" button.

Trained models and the prediction log DO need to persist across Colab
sessions (unlike the GitHub-sourced CSVs, they have no other copy), so
mount Google Drive before running this cell:
    from google.colab import drive
    drive.mount('/content/drive')
If you skip this, the app still works within a single session, but every
trained model and the whole Historic Tracker log resets on the next restart
-- and every iron condor logged via "Trade Iron Condors" (iron_condor_log.csv)
is lost too.
"""

import os
import datetime
import heapq
import time
from zoneinfo import ZoneInfo
import threading
import joblib
import numpy as np
import pandas as pd
import dash
from dash import dcc, html, Input, Output, State, dash_table
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pymc as pm
import arviz as az
from sklearn.preprocessing import StandardScaler
from scipy.stats import norm
import holidays

# ---------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------
TICKERS = [
    "SPY", "QQQ", "SPX", "TSLA", "NVDA", "IBIT", "AAPL", "AMZN", "TLT", "INTC",
    "IWM", "MU", "MSTR", "MSFT", "GLD", "VIX", "ETHA", "META", "SLV", "NFLX",
    "PFE", "SOFI", "COIN", "GOOGL", "PLTR", "SHOP", "SQ", "XOM", "AMD", "BAC",
    "FIG", "RKLB", "SPCX",
]
DAILY_TICKERS = {"SPY", "QQQ", "IWM", "AAPL", "AMZN", "GOOGL", "META", "MSFT", "NVDA", "TSLA", "IBIT"}

GITHUB_RAW_BASE = "https://raw.githubusercontent.com/vladk-III/Options/main/"
OPTIONS_CSV_URL = GITHUB_RAW_BASE + "options_data.csv"
STRIKES_CSV_URL = GITHUB_RAW_BASE + "strike_level_data.csv"
DAILY_CSV_URL = GITHUB_RAW_BASE + "daily_data.csv"

DATA_DIR = "./"
os.makedirs(DATA_DIR, exist_ok=True)
OPTIONS_CSV = os.path.join(DATA_DIR, "options_data.csv")
STRIKE_CSV = os.path.join(DATA_DIR, "strike_level_data.csv")
DAILY_CSV = os.path.join(DATA_DIR, "daily_data.csv")

PERSIST_DIR = os.environ.get("STOCK_PREDICTOR_PERSIST_DIR", "/content/drive/MyDrive/stock_predictor")
if PERSIST_DIR.startswith("/content/drive") and not os.path.isdir("/content/drive"):
    print("WARNING: Google Drive doesn't look mounted (/content/drive not found). "
          "Models and the prediction log will be created locally instead and will "
          "NOT survive a runtime restart. Run drive.mount('/content/drive') first.")
os.makedirs(PERSIST_DIR, exist_ok=True)
PRED_LOG_CSV = os.path.join(PERSIST_DIR, "predictions_log.csv")
MODEL_DIR = os.path.join(PERSIST_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURE_COLS = [
    "avg_call_iv", "avg_put_iv", "iv_skew", "call_volume", "put_volume",
    "put_call_volume_ratio", "call_open_interest", "put_open_interest",
    "put_call_oi_ratio", "num_contracts",
    "avg_call_delta", "avg_put_delta", "avg_gamma",
    "avg_call_theta", "avg_put_theta", "avg_vega",
    "avg_call_rho", "avg_put_rho",
]
OPTIONS_COLUMNS = ["ticker", "week_start", "snapshot_type", "snapshot_date", "price"] + FEATURE_COLS
STRIKE_COLUMNS = [
    "ticker", "snapshot_date", "week_start", "week_position", "role", "expiration_date",
    "initial_length_bucket", "trading_days_to_expiration", "trading_days_to_target",
    "option_type", "strike_offset", "strike", "last_price", "bid", "ask", "volume",
    "open_interest", "implied_volatility", "delta", "gamma", "theta", "vega", "rho",
]
DAILY_COLUMNS = ["ticker", "snapshot_date", "price"]

BAYES_FEATURE_COLS = [
    "avg_call_iv", "avg_put_iv", "iv_skew", "avg_call_delta", "avg_put_delta",
    "avg_gamma", "avg_call_theta", "avg_put_theta", "avg_vega",
    "call_volume", "put_volume", "put_call_volume_ratio",
    "call_open_interest", "put_open_interest", "put_call_oi_ratio",
    "trading_days_to_expiration",
]
MIN_SAMPLES_FOR_BAYES = 8

# ---------------------------------------------------------
# 1b. LIVE TRAINING PROGRESS (shared by any "Train ..." button)
# ---------------------------------------------------------
# Training (NUTS sampling, particle filtering, etc.) runs in a background
# thread so the UI stays responsive; a dcc.Interval polls these module-level
# logs to show progress while the thread runs. Every line is also print()'d,
# so it shows up in the Colab cell output too.
PROGRESS_LOG = {"bayes": [], "bps": [], "rnn": []}
PROGRESS_STATE = {job: {"running": False, "result": None, "consumed": True}
                   for job in PROGRESS_LOG}
PROGRESS_LOCK = threading.Lock()

def log_progress(job, msg):
    line = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with PROGRESS_LOCK:
        PROGRESS_LOG[job].append(line)

def reset_progress(job):
    with PROGRESS_LOCK:
        PROGRESS_LOG[job] = []
        PROGRESS_STATE[job] = {"running": True, "result": None, "consumed": False}

def finish_progress(job, result):
    with PROGRESS_LOCK:
        PROGRESS_STATE[job]["running"] = False
        PROGRESS_STATE[job]["result"] = result

def get_progress_text(job):
    with PROGRESS_LOCK:
        return "\n".join(PROGRESS_LOG[job]) if PROGRESS_LOG[job] else "Waiting to start…"

def is_progress_running(job):
    with PROGRESS_LOCK:
        return PROGRESS_STATE[job]["running"]

def pop_progress_result(job):
    """Returns the finished result exactly once (so the polling callback
    doesn't re-render the summary on every subsequent tick), or None if
    still running / already consumed."""
    with PROGRESS_LOCK:
        st = PROGRESS_STATE[job]
        if st["running"] or st["consumed"]:
            return None
        st["consumed"] = True
        return st["result"]

GP_WIDE_ROLES = ["aligned", "weekly", "monthly"]
GP_WIDE_OFFSETS = [-2, -1, 0, 1, 2]
GP_WIDE_FEATURE_COLS = (
    [f"{role}_dte" for role in GP_WIDE_ROLES] +
    [f"{role}_strike{offset:+d}_{side}_{metric}"
     for role in GP_WIDE_ROLES
     for offset in GP_WIDE_OFFSETS
     for side in ("c", "p")
     for metric in ("delta", "theta")]
)

for path, cols in [(OPTIONS_CSV, OPTIONS_COLUMNS), (STRIKE_CSV, STRIKE_COLUMNS), (DAILY_CSV, DAILY_COLUMNS)]:
    if not os.path.exists(path):
        pd.DataFrame(columns=cols).to_csv(path, index=False)

# target_date / dte: the pull the forecast is for (the chain's expiration
# date) and how many trading days away it is. Older rows don't have them --
# those are next-pull ("next_day") forecasts, graded the legacy way.
PRED_LOG_COLUMNS = ["run_timestamp", "model_name", "ticker", "horizon", "period_key",
                    "start_price", "predicted_price", "predicted_return",
                    "predicted_std", "ci_low_price", "ci_high_price", "target_date", "dte",
                    # iv / vol_scale: the chain's ATM implied vol and the expected move
                    # (iv x sqrt(dte/252)) the forecast was scaled by -- the blend
                    # works in these same units.
                    "iv", "vol_scale"]
if not os.path.exists(PRED_LOG_CSV):
    pd.DataFrame(columns=PRED_LOG_COLUMNS).to_csv(PRED_LOG_CSV, index=False)

RNN_LOG_CSV = os.path.join(PERSIST_DIR, "rnn_predictions_log.csv")
RNN_LOG_COLUMNS = ["run_timestamp", "ticker", "as_of", "horizon", "base_price",
                    "predicted_price", "predicted_std", "ci_low_price", "ci_high_price"]
if not os.path.exists(RNN_LOG_CSV):
    pd.DataFrame(columns=RNN_LOG_COLUMNS).to_csv(RNN_LOG_CSV, index=False)

IC_LOG_CSV = os.path.join(PERSIST_DIR, "iron_condor_log.csv")
IC_LOG_COLUMNS = [
    "run_timestamp", "model_name", "source", "ticker", "period_key", "expiration_date",
    "expiration_is_next_trading_day",
    "short_put_strike", "short_put_premium", "long_put_strike", "long_put_premium",
    "short_call_strike", "short_call_premium", "long_call_strike", "long_call_premium",
    "net_credit", "max_loss", "lower_breakeven", "upper_breakeven", "ci_low", "ci_high",
    "predicted_return", "predicted_std", "tenor",
    # trade_time: when the condor was priced (ET). dte: trading days from the
    # trade date to expiration. ci_low_raw/ci_high_raw: the forecast's own
    # 90% range; ci_low/ci_high are what strikes were actually placed
    # against (equal to raw when range scaling is off). range_scale: the
    # sqrt(time-to-expiry / forecast window) factor applied (1.0 = off).
    # exdiv_date: an ex-dividend date Yahoo listed inside the condor's life
    # at trade time (early-assignment risk on the short call), if any.
    "trade_time", "dte", "ci_low_raw", "ci_high_raw", "range_scale", "spot_at_trade", "exdiv_date",
    # baseline_for: on 'Baseline: ...' and 'Coverage ...' rows, the model
    # whose trade it shadows.
    "baseline_for",
    # coverage: the range level the shorts were placed at (0.9 = 90%).
    # overnight_share: the ticker's share of daily variance that happens
    # overnight, used in the range scaling. earnings_date: an earnings date
    # Yahoo listed inside the condor's life at trade time, if any.
    "coverage", "overnight_share", "earnings_date",
    # expected_value: the condor's average P&L ($ per contract) over the
    # forecast's own price distribution at expiry; p_full_credit: the
    # forecast's probability the close lands between the short strikes.
    "expected_value", "p_full_credit",
    # range_calibration: the width multiplier applied to this condor's range
    # at trade time, relative to the uncalibrated normal range at the same
    # coverage (1.0 = none) -- see section 7d-3.
    "range_calibration",
    # Credits: net_credit is the ESTIMATED FILL used everywhere (max loss,
    # rankings, P&L): mid - fill_fraction x (mid - natural). mid_credit is
    # every leg at its bid/ask midpoint, natural_credit shorts at the bid and
    # wings at the ask. fill_credit is what you actually got ($ per
    # contract), entered in the Track Record -- it settles P&L and teaches
    # fill_fraction. quote_flag notes legs priced off a stale last trade.
    "mid_credit", "natural_credit", "fill_fraction", "fill_credit", "quote_flag",
]
if not os.path.exists(IC_LOG_CSV):
    pd.DataFrame(columns=IC_LOG_COLUMNS).to_csv(IC_LOG_CSV, index=False)

# Official 4:00pm ET closes (plus dividend / split actions) from Yahoo.
# Used ONLY to settle iron condors -- stock predictions stay on the
# collector's ~10am pulls. Kept on Drive and filled in incrementally: Sync
# only asks Yahoo for tickers with an expired condor whose close is missing
# (see sync_settlement_closes), so each close is fetched once.
CLOSES_CSV = os.path.join(PERSIST_DIR, "settlement_closes.csv")
CLOSES_COLUMNS = ["ticker", "date", "close", "dividend", "split"]
# Yahoo symbols where they differ from ours: index prices for closes, and
# the listed option root for live chains (SPX weeklies trade as ^SPX on Yahoo).
YF_PRICE_SYMBOL = {"SPX": "^GSPC", "VIX": "^VIX"}

# Share of each ticker's daily price variance that happens OVERNIGHT
# (close -> next open) rather than during the session (open -> close),
# estimated on Sync from Yahoo's daily bars. Used by the condor range
# scaling: a forecast window and a condor window contain the same
# overnight gaps, so only their extra SESSION time should widen the range.
OVERNIGHT_CSV = os.path.join(PERSIST_DIR, "overnight_share.csv")
OVERNIGHT_COLUMNS = ["ticker", "overnight_share", "n_days", "as_of"]
OVERNIGHT_DEFAULT = 0.25            # typical for US large caps; used until an estimate exists
OVERNIGHT_BOUNDS = (0.10, 0.60)     # keep one odd window from producing an extreme share
OVERNIGHT_LOOKBACK_DAYS = 60        # trading days of bars per estimate
OVERNIGHT_MIN_DAYS = 30
OVERNIGHT_REFRESH_DAYS = 5          # re-estimate a ticker at most this often
YF_CHAIN_SYMBOL = {"SPX": "^SPX", "VIX": "^VIX"}


# ---------------------------------------------------------
# 1c. TRADING CALENDAR + HORIZONS
# ---------------------------------------------------------
# Same NYSE calendar the collector uses (holidays.financial_holidays).
ET = ZoneInfo("America/New_York")
NYSE_HOLIDAYS = holidays.financial_holidays("NYSE")
SESSION_OPEN_MIN, SESSION_CLOSE_MIN = 9 * 60 + 30, 16 * 60   # minutes after midnight ET
SYNCED_SNAPSHOT_TIME = datetime.time(10, 0)   # assumed time of the collector's pull

# Forecast horizons. Every stock forecast targets the collector pull ON the
# expiration date of the chain it was made from, so its window is exactly
# that chain's DTE in trading days (pull to pull):
#   next_day    -- daily tickers whose nearest listed expiry is 1 trading day out
#   multi_day   -- daily tickers whose nearest expiry is 2+ trading days out
#                  (Mon/Wed/Fri names on Mondays and Wednesdays, holiday gaps)
#   end_of_week -- weekly tickers, start-of-week pull -> Friday's pull
HORIZONS = ["next_day", "multi_day", "end_of_week"]
HORIZON_LABELS = {"next_day": "Next day (1-DTE)", "multi_day": "Expiry (2+ DTE)",
                  "end_of_week": "End of week"}
HORIZON_SHORT = {"next_day": "Tomorrow", "multi_day": "Expiry (2+ DTE)", "end_of_week": "End of Week"}
HORIZON_OPTIONS = [{"label": HORIZON_LABELS[h], "value": h} for h in HORIZONS]

def _horizon_for_dte(dte):
    return "next_day" if dte <= 1 else "multi_day"

def _to_date(d):
    if isinstance(d, datetime.date) and not isinstance(d, datetime.datetime):
        return d
    return pd.Timestamp(d).date()

def is_trading_day(d):
    d = _to_date(d)
    return d.weekday() < 5 and d not in NYSE_HOLIDAYS

def trading_days_after(start, end):
    """Trading days d with start < d <= end (0 if end <= start) -- the
    collector's trading_days_between, so DTEs agree."""
    start, end = _to_date(start), _to_date(end)
    n, d = 0, start
    while d < end:
        d += datetime.timedelta(days=1)
        if is_trading_day(d):
            n += 1
    return n

def next_trading_day(d):
    d = _to_date(d) + datetime.timedelta(days=1)
    while not is_trading_day(d):
        d += datetime.timedelta(days=1)
    return d

def session_fraction_remaining(ts):
    """Share of ts's regular session (9:30-16:00 ET) still ahead of ts:
    1.0 before the open, 0.0 after the close or on a non-trading day."""
    if not is_trading_day(ts.date()):
        return 0.0
    m = ts.hour * 60 + ts.minute + ts.second / 60
    return float(np.clip((SESSION_CLOSE_MIN - m) / (SESSION_CLOSE_MIN - SESSION_OPEN_MIN), 0.0, 1.0))

def trading_time_to_close(ts, expiration):
    """Trading days of market exposure from ts until the 4:00pm close on
    `expiration`: the rest of ts's session plus every full session after
    it up to and including expiration day."""
    return session_fraction_remaining(ts) + trading_days_after(ts.date(), expiration)

def overnights_to_close(ts, expiration):
    """Overnight gaps (close -> next open) between ts and the 4:00pm close
    on `expiration`: one before each trading day after ts's date, plus the
    one still ahead of ts if it's before today's open."""
    before_open = (is_trading_day(ts.date()) and
                   ts.hour * 60 + ts.minute < SESSION_OPEN_MIN)
    return trading_days_after(ts.date(), expiration) + (1 if before_open else 0)

def variance_days(sessions, overnights, share):
    """A window's price variance in units of one full trading day
    (overnight gap + session): `share` of a day's variance comes from each
    overnight gap, (1 - share) from each full session."""
    return share * overnights + (1.0 - share) * sessions

def drop_weekend_rows(df, col="snapshot_date"):
    """Weekend/holiday pulls (manual workflow runs) only repeat the prior
    close -- dropping them keeps them from posing as extra trading days."""
    if df.empty or col not in df.columns:
        return df
    keep = pd.to_datetime(df[col]).dt.date.map(is_trading_day)
    return df[keep.values]

# ---------------------------------------------------------
# 1d. DATA STORE -- every table loaded once, kept in memory
# ---------------------------------------------------------
# All CSVs (the GitHub collector files, the Drive logs, settlement closes)
# are read from disk once -- on Sync, or lazily the first time something
# needs them -- and served from memory after that. Writes go to disk
# atomically (temp file + rename, so a crash or Drive hiccup can never
# leave a half-written log) and drop that one table from memory, so the
# next read picks up exactly what was saved. Callers get a copy, so a
# callback adding a column can't leak into everyone else's view.
_TABLES = {}
_TABLES_LOCK = threading.Lock()

def read_table(path):
    with _TABLES_LOCK:
        if path not in _TABLES:
            _TABLES[path] = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
        return _TABLES[path].copy()

def write_table(path, df):
    tmp = f"{path}.tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)
    with _TABLES_LOCK:
        _TABLES.pop(path, None)

def reload_all_tables():
    """Drops every cached table and re-reads them all from disk (GitHub
    files, Drive logs, settlement closes). Returns {file name: rows}."""
    with _TABLES_LOCK:
        _TABLES.clear()
    return {os.path.basename(p): len(read_table(p))
            for p in (OPTIONS_CSV, STRIKE_CSV, DAILY_CSV, PRED_LOG_CSV, RNN_LOG_CSV, IC_LOG_CSV, CLOSES_CSV)}


# ---------------------------------------------------------
# 1e. DATA HYGIENE -- weekend pulls, price jumps, splits
# ---------------------------------------------------------
# Run on every Sync against the freshly downloaded collector files, before
# anything is saved. A "jump" is a pull-to-pull move of at least
# JUMP_MIN_MOVE (20%) that is also more than JUMP_SIGMAS (8) robust
# standard deviations of that ticker's own pull-to-pull moves -- big enough
# to catch splits and bad prints, not ordinary earnings moves on volatile
# names (MSTR's 8-sigma is ~40%). Every jump quarantines that ticker's rows
# from QUARANTINE_DAYS trading days before to QUARANTINE_DAYS after the
# jump pull, in all three files, plus the whole week containing it in
# options_data (so no start->end weekly pair can straddle it).
#
# When the move is within 3% of a standard split ratio (2:1, 1:3, ...) it
# is labelled a likely split and every pull BEFORE it is also rescaled by
# that ratio (underlying price only), so returns computed across the
# quarantine gap -- momentum, the RNN, any multi-day target -- don't see a
# fake +200% or -67% move. Non-split jumps are quarantined but not
# rescaled: those moves really happened.
JUMP_MIN_MOVE = 0.20
JUMP_SIGMAS = 8.0
QUARANTINE_DAYS = 2
SPLIT_RATIOS = [2, 3, 4, 5, 8, 10, 15, 20, 25, 1.5]
QUARANTINE_CSV = os.path.join(DATA_DIR, "quarantine_report.csv")
QUARANTINE_COLUMNS = ["ticker", "jump_date", "prev_date", "price_before", "price_after", "ratio",
                      "likely_split", "quarantine_from", "quarantine_to", "rows_removed"]

def _likely_split(ratio):
    """'1:3 reverse split' style label if ratio is within 3% of a standard
    split ratio, else None. ratio = price after / price before."""
    for n in SPLIT_RATIOS:
        if abs(ratio / n - 1) < 0.03:
            return f"1:{n:g} reverse split"
        if abs(ratio * n - 1) < 0.03:
            return f"{n:g}:1 split"
    return None

def _shift_trading_days(d, n):
    d = _to_date(d)
    step = 1 if n > 0 else -1
    for _ in range(abs(n)):
        d += datetime.timedelta(days=step)
        while not is_trading_day(d):
            d += datetime.timedelta(days=step)
    return d

def detect_price_jumps(daily_df):
    """One row per detected jump (see section notes), from daily pulls."""
    jumps = []
    for ticker, t in daily_df.groupby("ticker"):
        t = t.sort_values("snapshot_date").reset_index(drop=True)
        if len(t) < 3:
            continue
        logr = np.log(t["price"].astype(float)).diff()
        mad = (logr - logr.median()).abs().median()
        robust_sigma = 1.4826 * mad if pd.notna(mad) and mad > 0 else logr.std()
        threshold = max(np.log1p(JUMP_MIN_MOVE), JUMP_SIGMAS * (robust_sigma or 0))
        for i in np.where(logr.abs() > threshold)[0]:
            before, after = float(t.loc[i - 1, "price"]), float(t.loc[i, "price"])
            jd = t.loc[i, "snapshot_date"]
            jumps.append({"ticker": ticker, "jump_date": jd, "prev_date": t.loc[i - 1, "snapshot_date"],
                          "price_before": before, "price_after": after, "ratio": after / before,
                          "likely_split": _likely_split(after / before),
                          "quarantine_from": _shift_trading_days(jd, -QUARANTINE_DAYS).isoformat(),
                          "quarantine_to": _shift_trading_days(jd, QUARANTINE_DAYS).isoformat()})
    return pd.DataFrame(jumps, columns=QUARANTINE_COLUMNS[:-1])

def apply_data_hygiene(options_df, strikes_df, daily_df):
    """Weekend pulls dropped, jumps quarantined, likely splits rescaled.
    Returns (options_df, strikes_df, daily_df, report_df)."""
    strikes_df, daily_df = drop_weekend_rows(strikes_df), drop_weekend_rows(daily_df)
    report = detect_price_jumps(daily_df)
    removed = []
    for j in report.itertuples():
        lo, hi = j.quarantine_from, j.quarantine_to
        in_window = lambda df: (df["ticker"] == j.ticker) & df["snapshot_date"].astype(str).between(lo, hi)
        jump_week = (_to_date(j.jump_date) - datetime.timedelta(days=_to_date(j.jump_date).weekday())).isoformat()
        opt_mask = in_window(options_df) | ((options_df["ticker"] == j.ticker) &
                                            (options_df["week_start"].astype(str) == jump_week))
        n = int(in_window(daily_df).sum() + in_window(strikes_df).sum() + opt_mask.sum())
        daily_df = daily_df[~in_window(daily_df)].copy()
        strikes_df = strikes_df[~in_window(strikes_df)].copy()
        options_df = options_df[~opt_mask].copy()
        if j.likely_split:
            # Put pre-split pulls on the post-split price scale.
            pre_d = (daily_df["ticker"] == j.ticker) & (daily_df["snapshot_date"].astype(str) < lo)
            daily_df.loc[pre_d, "price"] = daily_df.loc[pre_d, "price"] * j.ratio
            pre_o = (options_df["ticker"] == j.ticker) & (options_df["snapshot_date"].astype(str) < lo)
            options_df.loc[pre_o, "price"] = options_df.loc[pre_o, "price"] * j.ratio
        removed.append(n)
    report["rows_removed"] = removed
    return options_df, strikes_df, daily_df, report

def render_quarantine_notice(report):
    """A small banner listing quarantined price jumps, or nothing."""
    if report is None or report.empty:
        return ""
    items = []
    for r in report.itertuples():
        split = f" — {r.likely_split}; earlier prices rescaled ×{r.ratio:.2f}" if isinstance(r.likely_split, str) else ""
        items.append(html.Li(f"{r.ticker}: ${r.price_before:,.2f} → ${r.price_after:,.2f} "
                             f"(×{r.ratio:.2f}) on {r.jump_date}{split}. Rows {r.quarantine_from} to "
                             f"{r.quarantine_to} quarantined ({int(r.rows_removed)} rows); no forecasts "
                             f"for {r.ticker} until it has a clean latest pull."))
    return html.Div([
        html.Div("⚠ Data check: large price jumps quarantined",
                 style={"fontWeight": "600", "color": "#B5654E", "fontSize": "0.82rem"}),
        html.Ul(items, style={"fontSize": "0.78rem", "color": "#7A6A5A", "marginBottom": "0"}),
    ], style={"background": "#FBF1EC", "border": "1px solid #EAC9C4", "borderRadius": "14px",
              "padding": "10px 18px"})

def quarantine_summary(report):
    if report is None or report.empty:
        return "data check: no price jumps"
    parts = [f"{r.ticker} {r.jump_date} ×{r.ratio:.2f}" + (f" ({r.likely_split}, history rescaled)"
             if isinstance(r.likely_split, str) else "") for r in report.itertuples()]
    return f"data check: {len(report)} jump(s) quarantined ±{QUARANTINE_DAYS} trading days -- " + "; ".join(parts)

def _drop_weekend_rows_on_disk():
    for path in (DAILY_CSV, STRIKE_CSV):
        df = pd.read_csv(path)
        cleaned = drop_weekend_rows(df)
        if len(cleaned) != len(df):
            cleaned.to_csv(path, index=False)
_drop_weekend_rows_on_disk()


# ---------------------------------------------------------
# 2. KOREAN MODERN THEME (CSS)
# ---------------------------------------------------------
KOREAN_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Quicksand:wght@400;500;600;700&family=Poppins:wght@300;400;500;600&display=swap');

body {
    font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif !important;
    background-color: #F5EFE4 !important;
    color: #3C2E26 !important;
}
.container {max-width: 1200px;}

.app-header {
    background: linear-gradient(135deg, #5A4636 0%, #7A5A42 55%, #9B7A5A 100%);
    border-radius: 22px;
    padding: 32px 40px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}
.app-header::after {
    content: '';
    position: absolute;
    top: -50px; right: -50px;
    width: 200px; height: 200px;
    border-radius: 50%;
    background: rgba(217, 168, 118, 0.15);
}
.app-header h2 {
    color: #F5EFE4 !important;
    font-family: 'Quicksand', sans-serif !important;
    font-weight: 600 !important;
    letter-spacing: 1px;
    margin: 0 !important;
    font-size: 1.7rem !important;
}
.app-header .subtitle {
    color: #E0C9AE;
    font-weight: 300;
    font-size: 0.85rem;
    letter-spacing: 1.5px;
    margin-top: 6px;
}

.card-kr {
    background: #FFFFFF;
    border: 1px solid #EDE3D3;
    border-radius: 20px;
    padding: 28px 32px;
    margin-bottom: 20px;
    box-shadow: 0 3px 14px rgba(122, 90, 66, 0.06);
    transition: box-shadow 0.2s ease;
}
.card-kr:hover {
    box-shadow: 0 5px 22px rgba(122, 90, 66, 0.10);
}
.card-kr h4 {
    font-family: 'Quicksand', sans-serif !important;
    font-weight: 600 !important;
    color: #5A4636 !important;
    margin-bottom: 4px !important;
    font-size: 1.2rem !important;
}
.card-kr .card-subtitle {
    color: #A0917F;
    font-size: 0.82rem;
    font-weight: 300;
    line-height: 1.5;
    margin-bottom: 18px;
}

.tab-container .nav-link {
    font-family: 'Quicksand', sans-serif !important;
    font-weight: 500 !important;
    color: #A0917F !important;
    border: none !important;
    border-bottom: 3px solid transparent !important;
    padding: 10px 20px !important;
    letter-spacing: 0.3px;
    font-size: 0.92rem !important;
    background: transparent !important;
}
.tab-container .nav-link.active {
    color: #5A4636 !important;
    border-bottom: 3px solid #D9B156 !important;
    background: transparent !important;
}

.btn-kr-primary {
    background: #C97B5A !important;
    border: none !important;
    border-radius: 14px !important;
    padding: 10px 24px !important;
    color: #FFFFFF !important;
    font-family: 'Quicksand', sans-serif !important;
    font-weight: 600 !important;
    letter-spacing: 0.3px;
    font-size: 0.88rem !important;
    transition: all 0.2s ease;
}
.btn-kr-primary:hover {
    background: #B56845 !important;
    transform: translateY(-1px);
}
.btn-kr-secondary {
    background: transparent !important;
    border: 1.5px solid #8FA888 !important;
    color: #6E8868 !important;
    border-radius: 14px !important;
    padding: 10px 24px !important;
    font-family: 'Quicksand', sans-serif !important;
    font-weight: 600 !important;
    letter-spacing: 0.3px;
    font-size: 0.88rem !important;
}
.btn-kr-secondary:hover {
    background: #8FA888 !important;
    color: white !important;
}

.hero-pick {
    background: linear-gradient(135deg, #FFFDF9 0%, #F7EFE0 100%);
    border: 1px solid #EDE3D3;
    border-radius: 22px;
    padding: 36px;
    text-align: center;
    position: relative;
}
.hero-pick .ticker-name {
    font-family: 'Quicksand', sans-serif;
    font-size: 3.2rem;
    font-weight: 700;
    color: #5A4636;
    letter-spacing: 3px;
    margin: 8px 0;
}
.hero-pick .price-target {
    font-size: 1.3rem;
    font-weight: 300;
    color: #7A6A5A;
}
.hero-pick .return-badge {
    display: inline-block;
    padding: 4px 18px;
    border-radius: 20px;
    font-family: 'Quicksand', sans-serif;
    font-weight: 600;
    font-size: 0.95rem;
    margin-top: 8px;
}
.return-positive {background: #E4EDE0; color: #5C7A56;}
.return-negative {background: #F5E2DD; color: #B5654E;}

.implied-price-card {
    border-radius: 20px;
    padding: 20px 24px;
    text-align: center;
}
.implied-price-card.pastel-rose {background: #EAC9C4;}
.implied-price-card.pastel-terracotta {background: #E8C39E;}
.implied-price-card.pastel-sage {background: #C3CFB8;}
.implied-price-value {
    font-family: 'Quicksand', sans-serif;
    font-size: 2rem;
    font-weight: 700;
    color: #4A372A;
}
.implied-price-label {
    font-size: 0.76rem;
    color: #6B5A4A;
    font-weight: 500;
    letter-spacing: 0.4px;
    text-transform: uppercase;
}

.sync-bar {
    background: #FFFFFF;
    border: 1px solid #EDE3D3;
    border-radius: 18px;
    padding: 12px 20px;
    margin-bottom: 24px;
    display: flex;
    align-items: center;
}

.dash-table-container .dash-spreadsheet-container .dash-spreadsheet-inner th {
    background-color: #7A5A42 !important;
    color: #F5EFE4 !important;
    font-family: 'Quicksand', sans-serif !important;
    font-weight: 600 !important;
    letter-spacing: 0.3px;
}
.dash-table-container .dash-spreadsheet-container .dash-spreadsheet-inner td {
    font-family: 'Poppins', sans-serif !important;
    font-weight: 300 !important;
}
"""

PLOTLY_TEMPLATE = {
    "layout": {
        "font": {"family": "Poppins, sans-serif", "color": "#3C2E26"},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "#FFFDF9",
        "colorway": ["#C97B5A", "#8FA888", "#D9B156", "#B57D8A", "#7A5A42", "#A8C0B8"],
        "xaxis": {"gridcolor": "#EDE3D3", "linecolor": "#EDE3D3"},
        "yaxis": {"gridcolor": "#EDE3D3", "linecolor": "#EDE3D3"},
    }
}


# ---------------------------------------------------------
# 3. SYNC FROM GITHUB
# ---------------------------------------------------------
def sync_all_from_github():
    """The one data-loading step: downloads the three collector files from
    GitHub, runs the data-hygiene checks (weekend pulls, price jumps /
    splits) before anything is saved, pulls any missing settlement closes
    from Yahoo, then reloads every table -- collector files, Drive logs and
    closes -- into memory. Nothing re-reads a CSV after this until the next
    Sync or a write."""
    messages, raw = [], {}
    for label, url, path in [
        ("options_data.csv", OPTIONS_CSV_URL, OPTIONS_CSV),
        ("strike_level_data.csv", STRIKES_CSV_URL, STRIKE_CSV),
        ("daily_data.csv", DAILY_CSV_URL, DAILY_CSV),
    ]:
        try:
            raw[path] = pd.read_csv(url)
        except Exception as e:
            messages.append(f"{label}: error ({e})")
    if len(raw) == 3:
        options_df, strikes_df, daily_df, report = apply_data_hygiene(raw[OPTIONS_CSV], raw[STRIKE_CSV],
                                                                      raw[DAILY_CSV])
        write_table(OPTIONS_CSV, options_df)
        write_table(STRIKE_CSV, strikes_df)
        write_table(DAILY_CSV, daily_df)
        write_table(QUARANTINE_CSV, report)
        messages.append(quarantine_summary(report))
    else:
        messages.append("GitHub download incomplete -- kept the previous files")
    messages.append(sync_settlement_closes())
    messages.append(sync_overnight_shares())
    counts = reload_all_tables()
    messages.append("loaded: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    return messages


def settlement_closes_needed(now=None):
    """{ticker: earliest trade date} for every logged condor that has
    expired (expiration before today, or today once the session is over)
    but whose expiration close isn't in settlement_closes.csv yet. Those are
    the only tickers Sync asks Yahoo about."""
    now = now or datetime.datetime.now(ET)
    session_done = now.hour * 60 + now.minute >= SESSION_CLOSE_MIN + 15
    log = _read_ic_log()
    if log.empty:
        return {}
    have = load_settlement_closes()
    have_keys = set(zip(have["ticker"], have["date"].astype(str)))
    today = now.date().isoformat()
    needed = {}
    for _, row in log.iterrows():
        exp = str(row["expiration_date"])[:10]
        if exp > today or (exp == today and not session_done):
            continue   # hasn't settled yet
        if (row["ticker"], exp) in have_keys:
            continue   # already on file
        start = _ic_trade_date(row)
        needed[row["ticker"]] = min(needed.get(row["ticker"], start), start)
    return needed


def sync_settlement_closes():
    """Fetches settlement data from Yahoo only where it's missing: one
    request per ticker that has an expired-but-unsettled condor, covering
    that ticker's earliest pending trade date through today. Results are
    merged into settlement_closes.csv on Drive, so a close is fetched once
    and kept (a split that Yahoo applies later won't rewrite it).

    Bars come from auto_adjust=False -- the raw closes that actually
    printed, i.e. what option settlement uses. Listed options aren't
    adjusted for ordinary cash dividends (the stock drops on the ex-date,
    strikes stay put), so dividend-adjusted closes would mis-settle every
    condor spanning an ex-date. Dividend and split actions in the same
    window feed the ex-div / split flags. Today's bar is kept only once the
    session is over (after 4:15pm ET); before that its 'Close' is just the
    live price. Returns a status string."""
    now = datetime.datetime.now(ET)
    needed = settlement_closes_needed(now)
    if not needed:
        return "settlement closes: nothing pending -- no Yahoo requests"
    import yfinance as yf
    session_done = now.hour * 60 + now.minute >= SESSION_CLOSE_MIN + 15
    rows, failed = [], []
    for ticker, start in sorted(needed.items()):
        try:
            hist = yf.Ticker(YF_PRICE_SYMBOL.get(ticker, ticker)).history(
                start=(_to_date(start) - datetime.timedelta(days=3)).isoformat(),
                auto_adjust=False, actions=True)
        except Exception:
            hist = None
        if hist is None or hist.empty:
            failed.append(ticker)
            continue
        for ts, r in hist.iterrows():
            d = ts.date()
            if d > now.date() or (d == now.date() and not session_done):
                continue
            rows.append({"ticker": ticker, "date": d.isoformat(), "close": float(r["Close"]),
                         "dividend": float(r.get("Dividends", 0) or 0),
                         "split": float(r.get("Stock Splits", 0) or 0)})
    if rows:
        fresh = pd.DataFrame(rows, columns=CLOSES_COLUMNS)
        merged = pd.concat([load_settlement_closes(), fresh], ignore_index=True)
        merged["date"] = merged["date"].astype(str)
        merged = merged.drop_duplicates(subset=["ticker", "date"], keep="first")   # keep the first print
        write_table(CLOSES_CSV, merged.sort_values(["ticker", "date"]))
    fetched = sorted(set(needed) - set(failed))
    note = f"; failed: {', '.join(failed)} (still pending)" if failed else ""
    return (f"settlement closes: {len(needed)} Yahoo request(s) for pending condors "
            f"({', '.join(fetched) or 'none succeeded'}){note}")


def load_settlement_closes():
    df = read_table(CLOSES_CSV)
    return df if not df.empty else pd.DataFrame(columns=CLOSES_COLUMNS)


def estimate_overnight_share(bars):
    """Overnight share of daily variance from daily OHLC bars: variance of
    log(open / previous close) over the variance of that plus
    log(close / open), on the last OVERNIGHT_LOOKBACK_DAYS bars. Returns
    (share, n_days), or (nan, n) when there are too few bars. A Friday ->
    Monday gap counts as one overnight, the same way the range scaling
    counts it."""
    b = bars.dropna(subset=["Open", "Close"])
    b = b[(b["Open"] > 0) & (b["Close"] > 0)].tail(OVERNIGHT_LOOKBACK_DAYS + 1)
    on = np.log(b["Open"] / b["Close"].shift(1)).dropna()
    intraday = np.log(b["Close"] / b["Open"]).iloc[1:]
    n = len(on)
    if n < OVERNIGHT_MIN_DAYS:
        return np.nan, n
    v_on, v_in = float(on.var()), float(intraday.var())
    if not np.isfinite(v_on + v_in) or v_on + v_in <= 0:
        return np.nan, n
    return float(np.clip(v_on / (v_on + v_in), *OVERNIGHT_BOUNDS)), n


def sync_overnight_shares(now=None):
    """Re-estimates the overnight share for tickers whose estimate is
    missing or older than OVERNIGHT_REFRESH_DAYS: one Yahoo request each
    (dividend-adjusted bars, so ex-dividend gaps don't count as overnight
    moves). Returns a status string."""
    now = now or datetime.datetime.now(ET)
    have = read_table(OVERNIGHT_CSV)
    if have.empty:
        have = pd.DataFrame(columns=OVERNIGHT_COLUMNS)
    fresh_cut = (now.date() - datetime.timedelta(days=OVERNIGHT_REFRESH_DAYS)).isoformat()
    current = set(have.loc[have["as_of"].astype(str) >= fresh_cut, "ticker"])
    todo = [t for t in TICKERS if t not in current and t not in IC_EXCLUDED_TICKERS]
    if not todo:
        return "overnight share: all current -- no Yahoo requests"
    import yfinance as yf
    rows, failed = [], []
    for ticker in todo:
        bars = None
        for wait in (0,) + YF_RETRY_DELAYS:
            if wait:
                time.sleep(wait)
            try:
                bars = yf.Ticker(YF_PRICE_SYMBOL.get(ticker, ticker)).history(period="4mo", auto_adjust=True)
                break
            except Exception as err:
                if not _is_rate_limit(err):
                    break
        share, n = estimate_overnight_share(bars) if bars is not None and not bars.empty else (np.nan, 0)
        if pd.isna(share):
            failed.append(ticker)
            continue
        rows.append({"ticker": ticker, "overnight_share": round(share, 4), "n_days": n,
                     "as_of": now.date().isoformat()})
    if rows:
        merged = pd.concat([have[~have["ticker"].isin([r["ticker"] for r in rows])], pd.DataFrame(rows)],
                           ignore_index=True)
        write_table(OVERNIGHT_CSV, merged[OVERNIGHT_COLUMNS].sort_values("ticker"))
    note = f"; no estimate for {', '.join(failed)} (using {OVERNIGHT_DEFAULT:.0%})" if failed else ""
    return f"overnight share: re-estimated {len(rows)} ticker(s){note}"


def overnight_share(ticker):
    """This ticker's overnight share of daily variance, or the default."""
    df = read_table(OVERNIGHT_CSV)
    if not df.empty:
        hit = df.loc[df["ticker"] == ticker, "overnight_share"]
        if not hit.empty and pd.notna(hit.iloc[-1]):
            return float(hit.iloc[-1])
    return OVERNIGHT_DEFAULT


def last_synced_label():
    if not os.path.exists(OPTIONS_CSV):
        return "never"
    mtime = datetime.datetime.fromtimestamp(os.path.getmtime(OPTIONS_CSV))
    return mtime.strftime("%Y-%m-%d %H:%M")


# ---------------------------------------------------------
# 4. DELTA-IMPLIED PRICE ANALYSIS
# ---------------------------------------------------------
def compute_implied_price(strikes_df, ticker):
    t = strikes_df[strikes_df["ticker"] == ticker]
    if t.empty:
        return None

    latest_date = t["snapshot_date"].max()
    t = t[t["snapshot_date"] == latest_date].dropna(subset=["delta", "strike"])
    if t.empty:
        return None

    results = []
    for exp_date, grp in t.groupby("expiration_date"):
        calls = grp[grp["option_type"] == "call"].sort_values("strike")
        puts = grp[grp["option_type"] == "put"].sort_values("strike")
        if len(calls) < 2:
            continue

        dte = grp["trading_days_to_expiration"].iloc[0]
        bucket = grp["initial_length_bucket"].iloc[0]
        role = grp["role"].iloc[0]

        implied_price = None
        for i in range(len(calls) - 1):
            d0, d1 = calls.iloc[i]["delta"], calls.iloc[i + 1]["delta"]
            s0, s1 = calls.iloc[i]["strike"], calls.iloc[i + 1]["strike"]
            if pd.notna(d0) and pd.notna(d1) and d0 >= 0.5 >= d1:
                frac = (0.5 - d0) / (d1 - d0) if d1 != d0 else 0.5
                implied_price = s0 + frac * (s1 - s0)
                break

        upside_target = None
        for i in range(len(calls) - 1):
            d0, d1 = calls.iloc[i]["delta"], calls.iloc[i + 1]["delta"]
            s0, s1 = calls.iloc[i]["strike"], calls.iloc[i + 1]["strike"]
            if pd.notna(d0) and pd.notna(d1) and d0 >= 0.25 >= d1:
                frac = (0.25 - d0) / (d1 - d0) if d1 != d0 else 0.5
                upside_target = s0 + frac * (s1 - s0)
                break

        downside_floor = None
        if len(puts) >= 2:
            for i in range(len(puts) - 1):
                d0, d1 = abs(puts.iloc[i]["delta"]), abs(puts.iloc[i + 1]["delta"])
                s0, s1 = puts.iloc[i]["strike"], puts.iloc[i + 1]["strike"]
                if pd.notna(d0) and pd.notna(d1) and d0 >= 0.25 >= d1:
                    frac = (0.25 - d0) / (d1 - d0) if d1 != d0 else 0.5
                    downside_floor = s0 + frac * (s1 - s0)
                    break

        results.append({
            "expiration_date": exp_date, "role": role, "bucket": bucket, "dte": dte,
            "implied_price": implied_price, "upside_target": upside_target,
            "downside_floor": downside_floor,
        })

    return {"snapshot_date": latest_date, "expirations": results} if results else None


def build_delta_figure(strikes_df, ticker):
    t = strikes_df[strikes_df["ticker"] == ticker]
    if t.empty:
        fig = go.Figure()
        fig.update_layout(title="No data yet -- sync from GitHub first.", template=PLOTLY_TEMPLATE)
        return fig

    latest_date = t["snapshot_date"].max()
    t = t[(t["snapshot_date"] == latest_date) & (t["option_type"] == "call")].dropna(subset=["delta"])

    colors = ["#D9B156", "#7A5A42", "#8FA888", "#B57D8A", "#C97B5A"]
    fig = go.Figure()
    for i, (exp_date, grp) in enumerate(t.groupby("expiration_date")):
        grp = grp.sort_values("strike")
        dte = int(grp["trading_days_to_expiration"].iloc[0])
        color = colors[i % len(colors)]
        fig.add_trace(go.Scatter(
            x=grp["strike"], y=grp["delta"], mode="lines+markers",
            name=f"exp {exp_date} ({dte}d)", line=dict(color=color, width=2.5),
            marker=dict(size=7, color=color),
        ))

    fig.add_hline(y=0.5, line_dash="dot", line_color="#D9B156", line_width=1.5,
                  annotation_text="δ = 0.50 (implied price)", annotation_position="top right",
                  annotation_font_color="#B5924A", annotation_font_size=11)
    fig.add_hline(y=0.25, line_dash="dot", line_color="#A0917F", line_width=1,
                  annotation_text="δ = 0.25 (upside target)", annotation_position="bottom right",
                  annotation_font_color="#A0917F", annotation_font_size=10)

    fig.update_layout(
        title=f"{ticker} — Call delta across strikes ({latest_date})",
        xaxis_title="Strike price ($)", yaxis_title="Call delta",
        template=PLOTLY_TEMPLATE, height=420,
        margin=dict(l=60, r=20, t=50, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=-0.35),
    )
    return fig


def build_iv_surface_figure(strikes_df, ticker):
    t = strikes_df[strikes_df["ticker"] == ticker]
    if t.empty:
        fig = go.Figure()
        fig.update_layout(title="No data yet.", template=PLOTLY_TEMPLATE)
        return fig

    latest_date = t["snapshot_date"].max()
    t = t[t["snapshot_date"] == latest_date].dropna(subset=["implied_volatility"])
    if t.empty:
        fig = go.Figure()
        fig.update_layout(title=f"No usable IV for {ticker}.", template=PLOTLY_TEMPLATE)
        return fig

    fig = go.Figure()
    for option_type, color in [("call", "#8FA888"), ("put", "#B57D8A")]:
        side = t[t["option_type"] == option_type]
        for exp_date, grp in side.groupby("expiration_date"):
            grp = grp.sort_values("strike_offset")
            fig.add_trace(go.Scatter3d(
                x=grp["strike_offset"], y=grp["trading_days_to_expiration"], z=grp["implied_volatility"],
                mode="lines+markers", name=f"{option_type} exp {exp_date}",
                line=dict(color=color, width=5), marker=dict(size=4, color=color),
            ))

    fig.update_layout(
        title=f"{ticker} — Implied volatility surface ({latest_date})",
        scene=dict(
            xaxis_title="Strike offset", yaxis_title="Trading days to exp.", zaxis_title="IV",
            bgcolor="#FDFBF7",
        ),
        height=550, margin=dict(l=0, r=0, t=50, b=0), template=PLOTLY_TEMPLATE,
    )
    return fig


# ---------------------------------------------------------
# 5. FEATURE ENGINEERING
# ---------------------------------------------------------
def aggregate_strike_features(day_rows):
    if day_rows.empty:
        return {c: np.nan for c in BAYES_FEATURE_COLS}
    calls = day_rows[day_rows["option_type"] == "call"]
    puts = day_rows[day_rows["option_type"] == "put"]
    call_iv = calls["implied_volatility"].mean() if len(calls) else np.nan
    put_iv = puts["implied_volatility"].mean() if len(puts) else np.nan
    call_vol = calls["volume"].sum() if len(calls) else 0
    put_vol = puts["volume"].sum() if len(puts) else 0
    call_oi = calls["open_interest"].sum() if len(calls) else 0
    put_oi = puts["open_interest"].sum() if len(puts) else 0
    return {
        "avg_call_iv": call_iv, "avg_put_iv": put_iv,
        "iv_skew": (put_iv - call_iv) if pd.notna(call_iv) and pd.notna(put_iv) else np.nan,
        "avg_call_delta": calls["delta"].mean() if len(calls) else np.nan,
        "avg_put_delta": puts["delta"].mean() if len(puts) else np.nan,
        "avg_gamma": day_rows["gamma"].mean(),
        "avg_call_theta": calls["theta"].mean() if len(calls) else np.nan,
        "avg_put_theta": puts["theta"].mean() if len(puts) else np.nan,
        "avg_vega": day_rows["vega"].mean(),
        "call_volume": float(call_vol), "put_volume": float(put_vol),
        "put_call_volume_ratio": (put_vol / call_vol) if call_vol else np.nan,
        "call_open_interest": float(call_oi), "put_open_interest": float(put_oi),
        "put_call_oi_ratio": (put_oi / call_oi) if call_oi else np.nan,
        "trading_days_to_expiration": day_rows["trading_days_to_expiration"].mean(),
    }


def build_wide_gp_features(ticker_date_rows):
    feats = {c: np.nan for c in GP_WIDE_FEATURE_COLS}
    if ticker_date_rows.empty:
        return feats
    for role in GP_WIDE_ROLES:
        role_rows = ticker_date_rows[ticker_date_rows["role"].str.contains(role, na=False)]
        if role_rows.empty:
            continue
        feats[f"{role}_dte"] = role_rows["trading_days_to_expiration"].mean()
        for offset in GP_WIDE_OFFSETS:
            offset_rows = role_rows[role_rows["strike_offset"] == offset]
            calls = offset_rows[offset_rows["option_type"] == "call"]
            puts = offset_rows[offset_rows["option_type"] == "put"]
            if len(calls):
                feats[f"{role}_strike{offset:+d}_c_delta"] = calls["delta"].mean()
                feats[f"{role}_strike{offset:+d}_c_theta"] = calls["theta"].mean()
            if len(puts):
                feats[f"{role}_strike{offset:+d}_p_delta"] = puts["delta"].mean()
                feats[f"{role}_strike{offset:+d}_p_theta"] = puts["theta"].mean()
    return feats


def chain_expiry(role_rows, snapshot_date):
    """(expiration_date, dte) of the nearest expiration among one day's
    rows for one role, or (None, None). DTE is the collector's own
    trading_days_to_expiration (NYSE-holiday aware); recomputed with the
    same calendar if it's missing."""
    if role_rows.empty:
        return None, None
    exp = sorted(role_rows["expiration_date"].dropna().astype(str).unique())
    if not exp:
        return None, None
    exp = exp[0]
    dte = role_rows.loc[role_rows["expiration_date"].astype(str) == exp, "trading_days_to_expiration"].dropna()
    dte = int(round(dte.median())) if len(dte) else trading_days_after(snapshot_date, exp)
    return exp, dte


# ---------------------------------------------------------
# 5b. VOLATILITY UNITS -- every move measured in "expected moves"
# ---------------------------------------------------------
# A +1% day is big for SPY and quiet for TSLA, so returns are divided by
# each stock's own expected move before modelling:
#     expected move = IV x sqrt(trading days / 252)
#     vol units     = return / expected move
# IV is the at-the-money implied vol of the very chain the forecast is made
# from (that pull, that expiration). A vol-units value of 1 means "one
# normal-sized move for this stock" on every ticker; predictions are
# multiplied back by the same expected move, so every ticker's range is
# sized to itself and widens automatically when IV jumps (e.g. earnings).
# Fallbacks when the chain has no usable IV (Yahoo's placeholder IVs <= 1%
# are ignored): the ticker's trailing realized vol from earlier pulls (no
# look-ahead), then VOL_DEFAULT.
TRADING_DAYS_PER_YEAR = 252
VOL_DEFAULT = 0.30
VOL_FLOOR, VOL_CAP = 0.05, 3.00
REALIZED_VOL_WINDOW = 20

def chain_atm_iv(role_rows):
    """At-the-money implied vol (annualized) of one pull's chain: the
    offset-0 strikes, else the chain's median usable IV, else NaN."""
    if role_rows is None or role_rows.empty or "implied_volatility" not in role_rows.columns:
        return np.nan
    iv = pd.to_numeric(role_rows["implied_volatility"], errors="coerce")
    iv = iv.where(iv > 0.01)
    atm = iv[role_rows["strike_offset"] == 0].dropna()
    if len(atm):
        return float(atm.mean())
    rest = iv.dropna()
    return float(rest.median()) if len(rest) else np.nan

def trailing_realized_vol(daily_t, upto_date, window=REALIZED_VOL_WINDOW):
    """Annualized std of pull-to-pull log returns from pulls on or before
    upto_date (so never peeks at the outcome). NaN with < 5 returns."""
    t = daily_t[daily_t["snapshot_date"].astype(str) <= str(upto_date)].sort_values("snapshot_date")
    r = np.log(t["price"].astype(float)).diff().dropna().tail(window)
    return float(r.std() * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(r) >= 5 else np.nan

def resolve_iv(role_rows, daily_t, upto_date):
    """(iv, source): the chain's ATM IV, else trailing realized vol, else
    VOL_DEFAULT -- clipped to [VOL_FLOOR, VOL_CAP]. A chain IV outside
    [VOL_FLOOR, VOL_CAP] is treated as bad data and REPLACED by the
    fallback, not clamped: e.g. the week of 2026-08-24, when Yahoo served
    near-zero ATM IVs on several weekly chains, clamping them up to 5%
    turned an ordinary 8% MSTR week into a "15 expected moves" outlier."""
    iv, src = chain_atm_iv(role_rows), "implied"
    if pd.notna(iv) and not (VOL_FLOOR <= iv <= VOL_CAP):
        iv = np.nan
    if pd.isna(iv) and daily_t is not None:
        iv, src = trailing_realized_vol(daily_t, upto_date), "realized"
    if pd.isna(iv):
        iv, src = VOL_DEFAULT, "default"
    return float(np.clip(iv, VOL_FLOOR, VOL_CAP)), src

def expected_move(iv, dte):
    """One-sigma move (as a return) over `dte` trading days."""
    return float(iv) * np.sqrt(max(float(dte), 1.0) / TRADING_DAYS_PER_YEAR)

def build_pooled_dataset(group):
    """One training row per (ticker, forecast pull). The target is the
    collector's pull price ON the expiration date of the chain the features
    came from -- 'aligned' chain for daily tickers (1 or 2+ trading days
    out), 'weekly' chain for weekly tickers (that week's Friday pull) -- and
    is stored in VOLATILITY UNITS: target_v = return / expected move, with
    expected move = that chain's ATM IV x sqrt(dte / 252) (see section 5b).
    That puts SPY and TSLA, 1-DTE and 2-DTE, on one scale so one pooled
    model learns from all of them; predictions are multiplied back by the
    forecast's own expected move."""
    strikes_df = read_table(STRIKE_CSV)
    group_tickers = DAILY_TICKERS if group == "daily" else (set(TICKERS) - DAILY_TICKERS)
    role_substr = "aligned" if group == "daily" else "weekly"

    if group == "daily":
        daily_df = read_table(DAILY_CSV)
        frames = []
        for ticker in group_tickers:
            t_daily = daily_df[daily_df["ticker"] == ticker].sort_values("snapshot_date").reset_index(drop=True)
            if len(t_daily) < 2:
                continue
            t_strikes = strikes_df[strikes_df["ticker"] == ticker]
            price_by_date = dict(zip(t_daily["snapshot_date"].astype(str), t_daily["price"]))
            rows = []
            for i in range(len(t_daily)):
                d0 = t_daily.loc[i, "snapshot_date"]
                sp = t_daily.loc[i, "price"]
                day_all_roles = t_strikes[t_strikes["snapshot_date"] == d0]
                day_own_role = day_all_roles[day_all_roles["role"].str.contains(role_substr, na=False)]
                exp, dte = chain_expiry(day_own_role, d0)
                if exp is None or dte < 1 or exp not in price_by_date:
                    continue   # no chain that day, or the expiry-day pull isn't collected yet
                ep = price_by_date[exp]
                iv, iv_src = resolve_iv(day_own_role[day_own_role["expiration_date"].astype(str) == exp],
                                        t_daily, d0)
                narrow_feats = aggregate_strike_features(day_own_role)
                wide_feats = build_wide_gp_features(day_all_roles)
                if all(pd.isna(v) for v in narrow_feats.values()):
                    continue
                r = ep / sp - 1
                em = expected_move(iv, dte)
                row = {"ticker": ticker, "period_key": d0, "start_price": sp, "end_price": ep,
                       "target_return": r, "target_v": r / em, "iv": iv, "iv_source": iv_src,
                       "vol_scale": em, "dte": dte, "target_date": exp, "horizon": _horizon_for_dte(dte)}
                row.update(narrow_feats)
                row.update(wide_feats)
                rows.append(row)
            if rows:
                frames.append(pd.DataFrame(rows))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    options_df = read_table(OPTIONS_CSV)
    if options_df.empty:
        return pd.DataFrame()
    starts = options_df[(options_df["snapshot_type"] == "start") & (options_df["ticker"].isin(group_tickers))]
    ends = (options_df[options_df["snapshot_type"] == "end"][["ticker", "week_start", "price", "snapshot_date"]]
            .rename(columns={"price": "end_price", "snapshot_date": "end_date"}))
    merged = starts.merge(ends, on=["ticker", "week_start"], how="inner")
    if merged.empty:
        return pd.DataFrame()
    daily_df = read_table(DAILY_CSV)
    rows = []
    for _, r in merged.iterrows():
        ticker, week_start, snap_date = r["ticker"], r["week_start"], r["snapshot_date"]
        day_all_roles = strikes_df[(strikes_df["ticker"] == ticker) & (strikes_df["snapshot_date"] == snap_date)]
        day_own_role = day_all_roles[day_all_roles["role"].str.contains(role_substr, na=False)]
        narrow_feats = aggregate_strike_features(day_own_role)
        wide_feats = build_wide_gp_features(day_all_roles)
        if all(pd.isna(v) for v in narrow_feats.values()):
            continue
        # Window = start pull -> Friday's ('end') pull, in trading days.
        dte = max(trading_days_after(snap_date, r["end_date"]), 1)
        ret = r["end_price"] / r["price"] - 1
        exp, _ = chain_expiry(day_own_role, snap_date)
        iv, iv_src = resolve_iv(day_own_role[day_own_role["expiration_date"].astype(str) == str(exp)],
                                daily_df[daily_df["ticker"] == ticker], snap_date)
        em = expected_move(iv, dte)
        row = {"ticker": ticker, "period_key": week_start, "start_price": r["price"],
               "end_price": r["end_price"], "target_return": ret, "target_v": ret / em,
               "iv": iv, "iv_source": iv_src, "vol_scale": em,
               "dte": dte, "target_date": r["end_date"], "horizon": "end_of_week"}
        row.update(narrow_feats)
        row.update(wide_feats)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------
# 6. MODELS
# ---------------------------------------------------------
MODEL_NAMES = ["Hierarchical", "GP"]

def _hier_trace_path(group):
    return os.path.join(MODEL_DIR, f"hierarchical_{group}_trace.nc")

def _hier_meta_path(group):
    return os.path.join(MODEL_DIR, f"hierarchical_{group}_meta.joblib")

def _gp_path(group):
    return os.path.join(MODEL_DIR, f"gp_{group}.joblib")

def _build_gp_model(X_full, y, n_dims):
    with pm.Model() as gp_model:
        ell = pm.Gamma("ell", alpha=2, beta=1, shape=n_dims)
        eta = pm.HalfNormal("eta", sigma=1.0)
        cov = eta ** 2 * pm.gp.cov.ExpQuad(n_dims, ls=ell)
        gp = pm.gp.Marginal(cov_func=cov)
        # Targets are in volatility units (typical |move| ~ 1), so the noise
        # prior is on that scale. (Per-ticker noise lives in the hierarchical
        # model; the GP keeps one noise level -- reasonable once every
        # ticker is measured in its own expected moves.)
        sigma_y = pm.HalfNormal("sigma_y", sigma=1.0)
        gp.marginal_likelihood("y_obs", X=X_full, y=y, sigma=sigma_y)
    return gp_model, gp

# ---------------------------------------------------------
# 6a. SAMPLER DIAGNOSTICS (hierarchical model)
# ---------------------------------------------------------
# Computed in-house from the posterior draws (no ArviZ API dependence):
# rank-normalized split-R-hat and bulk/tail effective sample size, as in
# Vehtari, Gelman, Simpson, Carpenter & Buerkner (2021), "Rank-normalization,
# folding, and localization: an improved R-hat". Rules of thumb from that
# paper: R-hat < 1.01 and bulk/tail ESS > 400 for reliable summaries; any
# divergent transitions mean the sampler missed part of the posterior.
# With only 2 chains R-hat has little power -- more chains = better check.
DIAG_RHAT_MAX = 1.01
DIAG_ESS_MIN = 400

def _hier_diag_path(group):
    return os.path.join(MODEL_DIR, f"hierarchical_{group}_diagnostics.joblib")

def _split_chains(x):
    """(chains, draws) -> (2*chains, draws//2): each chain cut in half, so
    R-hat also catches a chain that drifts within itself."""
    n = x.shape[1] // 2
    return np.concatenate([x[:, :n], x[:, n:2 * n]], axis=0)

def _rank_normalize(x):
    from scipy.stats import rankdata
    r = rankdata(x, method="average").reshape(x.shape)
    return norm.ppf((r - 0.375) / (x.size + 0.25))

def _rhat_basic(x):
    m, n = x.shape
    W = x.var(axis=1, ddof=1).mean()
    B = n * x.mean(axis=1).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * W + B / n) / W)) if W > 0 else np.nan

def _ess_basic(x):
    """Effective sample size via Geyer's initial monotone sequence."""
    m, n = x.shape
    xc = x - x.mean(axis=1, keepdims=True)
    f = np.fft.rfft(xc, n=2 * n, axis=1)
    acov = np.fft.irfft(f * np.conj(f), axis=1)[:, :n] / n
    chain_var = acov[:, 0] * n / (n - 1)
    mean_var = chain_var.mean()
    var_plus = mean_var * (n - 1) / n + (x.mean(axis=1).var(ddof=1) if m > 1 else 0)
    if var_plus <= 0:
        return np.nan
    rho = 1 - (mean_var - acov.mean(axis=0)) / var_plus
    rho[0] = 1.0
    tau, prev = -1.0, np.inf
    for t in range(0, n - 1, 2):
        p = rho[t] + rho[t + 1]
        if p <= 0:
            break
        p = min(p, prev)          # monotone
        tau += 2 * p
        prev = p
    return float(m * n / max(tau, 1e-12))

def mcmc_param_diagnostics(draws):
    """draws: (chains, draws) for one scalar. Returns rank-normalized
    split-R-hat (max of bulk and folded/tail versions), bulk ESS, tail ESS
    (min over 5%/95% quantile indicators), mean and sd."""
    x = np.asarray(draws, dtype=float)
    s = _split_chains(x)
    z = _rank_normalize(s)
    folded = _rank_normalize(np.abs(s - np.median(s)))
    rhat = max(_rhat_basic(z), _rhat_basic(folded))
    ess_bulk = _ess_basic(z)
    q05, q95 = np.quantile(s, [0.05, 0.95])
    ess_tail = min(_ess_basic((s <= q05).astype(float)), _ess_basic((s <= q95).astype(float)))
    return {"mean": float(x.mean()), "sd": float(x.std()), "r_hat": rhat,
            "ess_bulk": ess_bulk, "ess_tail": ess_tail}

def hierarchical_diagnostics(trace, tickers_sorted, feat_cols):
    """Per-parameter diagnostics + the raw draws (for trace plots) for the
    hierarchical model's parameters, with readable labels."""
    post = trace.posterior
    draws = {}
    for name in ("mu_alpha", "sigma_alpha", "sigma_y", "mu_logsig", "tau_sigma"):
        if name in post:
            draws[name] = np.asarray(post[name].values, dtype=float)
    beta = np.asarray(post["beta"].values, dtype=float)
    for i, f in enumerate(feat_cols):
        draws[f"beta · {f}"] = beta[:, :, i]
    alpha = np.asarray(post["alpha"].values, dtype=float)
    for i, t in enumerate(tickers_sorted):
        draws[f"alpha · {t}"] = alpha[:, :, i]
    if "sigma" in post:   # per-ticker noise (hierarchical), in volatility units
        sig = np.asarray(post["sigma"].values, dtype=float)
        for i, t in enumerate(tickers_sorted):
            draws[f"sigma · {t}"] = sig[:, :, i]
    rows = []
    for name, d in draws.items():
        rows.append({"parameter": name, **mcmc_param_diagnostics(d)})
    summary = pd.DataFrame(rows)
    try:
        divergences = int(np.asarray(trace.sample_stats["diverging"].values).sum())
    except Exception:
        divergences = None
    chains, n_draws = next(iter(draws.values())).shape
    return {"summary": summary, "draws": draws, "divergences": divergences,
            "chains": chains, "draws_per_chain": n_draws,
            "trained_at": datetime.datetime.now(ET).isoformat(timespec="minutes")}

def diagnostics_verdict(diag):
    s = diag["summary"]
    bad_rhat = s[s["r_hat"] > DIAG_RHAT_MAX]
    low_ess = s[(s["ess_bulk"] < DIAG_ESS_MIN) | (s["ess_tail"] < DIAG_ESS_MIN)]
    div = diag.get("divergences")
    ok = bad_rhat.empty and low_ess.empty and not div
    msg = (f"max R-hat {s['r_hat'].max():.3f} · min bulk ESS {s['ess_bulk'].min():.0f} · "
           f"min tail ESS {s['ess_tail'].min():.0f} · divergences {div if div is not None else '?'} "
           f"({diag['chains']} chains × {diag['draws_per_chain']} draws)")
    return ok, msg, bad_rhat, low_ess

def build_trace_figure(diag, param):
    from plotly.subplots import make_subplots
    d = diag["draws"].get(param)
    fig = make_subplots(rows=1, cols=2, column_widths=[0.68, 0.32], horizontal_spacing=0.06,
                        subplot_titles=("Draws by chain", "Posterior by chain"))
    if d is None:
        fig.update_layout(title="Pick a parameter.", template=PLOTLY_TEMPLATE, height=340)
        return fig
    colors = ["#C97B5A", "#6E8868", "#D9B156", "#8A6FB0", "#7A5A42", "#B57D8A"]
    for c in range(d.shape[0]):
        col = colors[c % len(colors)]
        fig.add_scatter(x=np.arange(d.shape[1]), y=d[c], mode="lines", name=f"chain {c + 1}",
                        line=dict(color=col, width=1), opacity=0.8, row=1, col=1)
        fig.add_histogram(x=d[c], histnorm="probability density", nbinsx=40, name=f"chain {c + 1}",
                          marker_color=col, opacity=0.45, showlegend=False, row=1, col=2)
    row = diag["summary"].set_index("parameter").loc[param]
    fig.update_layout(barmode="overlay", template=PLOTLY_TEMPLATE, height=360,
                      title=f"{param} — R-hat {row['r_hat']:.3f} · bulk ESS {row['ess_bulk']:.0f} · "
                            f"tail ESS {row['ess_tail']:.0f}",
                      margin=dict(l=60, r=20, t=70, b=40),
                      legend=dict(orientation="h", yanchor="bottom", y=-0.25))
    return fig

def train_bayesian_models():
    summary = {}
    log_progress("bayes", "Starting training run...")
    for group in ["daily", "weekly"]:
        label = "daily-target" if group == "daily" else "weekly-target"
        log_progress("bayes", f"[{label}] building pooled feature dataset...")
        df = build_pooled_dataset(group)
        n_rows = len(df)
        n_tickers = df["ticker"].nunique() if not df.empty else 0
        summary[group] = {"n_rows": n_rows, "n_tickers": n_tickers, "status": None}

        if n_rows < MIN_SAMPLES_FOR_BAYES or n_tickers < 2:
            log_progress("bayes", f"[{label}] only {n_rows} rows / {n_tickers} tickers -- "
                                   f"need at least {MIN_SAMPLES_FOR_BAYES}, skipping.")
            summary[group]["status"] = "insufficient data"
            continue
        log_progress("bayes", f"[{label}] {n_rows} rows across {n_tickers} tickers.")

        tickers_sorted = sorted(df["ticker"].unique())
        ticker_to_idx = {t: i for i, t in enumerate(tickers_sorted)}
        ticker_idx = df["ticker"].map(ticker_to_idx).to_numpy()
        n_tickers_grp = len(tickers_sorted)
        y = df["target_v"].to_numpy()   # return in volatility units (see build_pooled_dataset)

        X_hier = df[BAYES_FEATURE_COLS].copy()
        hier_medians = X_hier.median(numeric_only=True)
        X_hier = X_hier.fillna(hier_medians).fillna(0)
        hier_scaler = StandardScaler()
        Xs_hier = hier_scaler.fit_transform(X_hier.to_numpy())

        log_progress("bayes", f"[{label}] fitting hierarchical regression "
                               f"(NUTS: 500 draws + 500 tune, 2 chains)...")
        t0 = time.time()
        # Everything is in volatility units (1 = one expected move), so the
        # priors are on that scale. Two hierarchies, both non-centered:
        #   alpha[t] -- each ticker's baseline drift, pooled toward mu_alpha;
        #   sigma[t] -- each ticker's own noise (how its realized moves compare
        #               with what its options price in), pooled on the log
        #               scale toward exp(mu_logsig). ~0.8-0.9 is typical if
        #               options overprice movement (the variance risk premium).
        with pm.Model():
            mu_alpha = pm.Normal("mu_alpha", mu=0, sigma=0.2)
            sigma_alpha = pm.HalfNormal("sigma_alpha", sigma=0.2)
            alpha_offset = pm.Normal("alpha_offset", mu=0, sigma=1, shape=n_tickers_grp)
            alpha = pm.Deterministic("alpha", mu_alpha + alpha_offset * sigma_alpha)
            beta = pm.Normal("beta", mu=0, sigma=0.25, shape=len(BAYES_FEATURE_COLS))
            mu_logsig = pm.Normal("mu_logsig", mu=np.log(0.9), sigma=0.5)
            tau_sigma = pm.HalfNormal("tau_sigma", sigma=0.5)
            logsig_offset = pm.Normal("logsig_offset", mu=0, sigma=1, shape=n_tickers_grp)
            sigma = pm.Deterministic("sigma", pm.math.exp(mu_logsig + tau_sigma * logsig_offset))
            mu = alpha[ticker_idx] + pm.math.dot(Xs_hier, beta)
            pm.Normal("y_obs", mu=mu, sigma=sigma[ticker_idx], observed=y)
            trace = pm.sample(500, tune=500, chains=2, cores=1, target_accept=0.85,
                              progressbar=True, random_seed=42)
        log_progress("bayes", f"[{label}] hierarchical regression done in {time.time() - t0:.1f}s.")
        try:
            diag = hierarchical_diagnostics(trace, tickers_sorted, BAYES_FEATURE_COLS)
            joblib.dump(diag, _hier_diag_path(group))
            ok, msg, _, _ = diagnostics_verdict(diag)
            log_progress("bayes", f"[{label}] sampler diagnostics: {'OK' if ok else 'CHECK'} -- {msg}")
            summary[group]["diagnostics"] = ("OK -- " if ok else "CHECK -- ") + msg
        except Exception as e:
            log_progress("bayes", f"[{label}] sampler diagnostics failed: {e}")

        trace.to_netcdf(_hier_trace_path(group))
        joblib.dump({"scaler": hier_scaler, "ticker_to_idx": ticker_to_idx,
                     "feat_cols": BAYES_FEATURE_COLS, "feature_medians": hier_medians,
                     "n_samples": n_rows, "target": "vol_units",
                     "iv_fallback": float(df["iv"].median())}, _hier_meta_path(group))

        X_gp = df[GP_WIDE_FEATURE_COLS].copy()
        gp_medians = X_gp.median(numeric_only=True)
        X_gp = X_gp.fillna(gp_medians).fillna(0)
        gp_scaler = StandardScaler()
        Xs_gp = gp_scaler.fit_transform(X_gp.to_numpy())
        onehot = pd.get_dummies(df["ticker"]).reindex(columns=tickers_sorted, fill_value=0).to_numpy().astype(float)
        X_full = np.hstack([Xs_gp, onehot])
        n_dims = X_full.shape[1]
        gp_model, gp = _build_gp_model(X_full, y, n_dims)
        log_progress("bayes", f"[{label}] fitting Gaussian Process ({n_dims}-dim ARD kernel, MAP)...")
        t0 = time.time()
        with gp_model:
            mp = pm.find_MAP(progressbar=True)
        log_progress("bayes", f"[{label}] GP fit done in {time.time() - t0:.1f}s.")

        joblib.dump({"map_point": mp, "X_train": X_full, "y_train": y, "scaler": gp_scaler,
                     "tickers_sorted": tickers_sorted, "feat_cols": GP_WIDE_FEATURE_COLS,
                     "feature_medians": gp_medians, "n_samples": n_rows, "n_dims": n_dims,
                     "target": "vol_units", "iv_fallback": float(df["iv"].median())}, _gp_path(group))

        summary[group]["status"] = "trained"
        log_progress("bayes", f"[{label}] group complete.")

    log_progress("bayes", "All groups complete.")
    return summary


def _group_for_ticker(ticker):
    return "daily" if ticker in DAILY_TICKERS else "weekly"

def _target_scale(bundle, dte, iv=None):
    """Multiplier from a model's target units back to a plain return.
    vol_units (current): the forecast's expected move, IV x sqrt(dte/252),
    using the IV of the chain the forecast is made from (the model's
    training-median IV if none). Older saved models: per-sqrt-day targets
    scale by sqrt(dte); raw next-pull targets by 1 -- until retrained."""
    target = bundle.get("target")
    if target == "vol_units":
        iv = iv if iv is not None and pd.notna(iv) else bundle.get("iv_fallback", VOL_DEFAULT)
        return expected_move(iv, dte)
    if target == "z_per_sqrt_day":
        return float(np.sqrt(max(dte, 1)))
    return 1.0

def predict_hierarchical(group, ticker, feats, dte=1, iv=None):
    meta_path, trace_path = _hier_meta_path(group), _hier_trace_path(group)
    if not os.path.exists(meta_path) or not os.path.exists(trace_path):
        return None
    meta = joblib.load(meta_path)
    trace = az.from_netcdf(trace_path)
    scaler, ticker_to_idx, feat_cols = meta["scaler"], meta["ticker_to_idx"], meta["feat_cols"]
    medians = meta.get("feature_medians")

    X_new = pd.DataFrame([feats])[feat_cols]
    X_new = X_new.fillna(medians).fillna(0) if medians is not None else X_new.fillna(0)
    Xs_new = scaler.transform(X_new.to_numpy())

    post = trace.posterior
    beta_samples = post["beta"].stack(sample=("chain", "draw")).values.T
    if "sigma" in post:
        # Per-ticker noise; a ticker the model never saw draws its noise
        # from the group's hyperprior instead.
        if ticker in ticker_to_idx:
            sigma_y_samples = post["sigma"].stack(sample=("chain", "draw")).values[ticker_to_idx[ticker], :]
        else:
            mu_l = post["mu_logsig"].stack(sample=("chain", "draw")).values
            tau = post["tau_sigma"].stack(sample=("chain", "draw")).values
            sigma_y_samples = np.exp(mu_l + tau * np.random.normal(size=mu_l.shape))
    else:
        sigma_y_samples = post["sigma_y"].stack(sample=("chain", "draw")).values

    if ticker in ticker_to_idx:
        alpha_samples = trace.posterior["alpha"].stack(sample=("chain", "draw")).values[ticker_to_idx[ticker], :]
    else:
        alpha_samples = trace.posterior["mu_alpha"].stack(sample=("chain", "draw")).values

    mu_samples = alpha_samples + (Xs_new @ beta_samples.T).flatten()
    y_samples = (mu_samples + np.random.normal(0, sigma_y_samples)) * _target_scale(meta, dte, iv)

    return {
        "mean_return": float(np.mean(y_samples)), "std_return": float(np.std(y_samples)),
        "ci_low": float(np.percentile(y_samples, 5)), "ci_high": float(np.percentile(y_samples, 95)),
        "n_samples": meta["n_samples"],
    }

def predict_gp(group, ticker, feats, dte=1, iv=None):
    path = _gp_path(group)
    if not os.path.exists(path):
        return None
    bundle = joblib.load(path)
    scaler, feat_cols, tickers_sorted = bundle["scaler"], bundle["feat_cols"], bundle["tickers_sorted"]
    medians = bundle.get("feature_medians")

    X_new = pd.DataFrame([feats])[feat_cols]
    X_new = X_new.fillna(medians).fillna(0) if medians is not None else X_new.fillna(0)
    Xs_new = scaler.transform(X_new.to_numpy())
    onehot_new = np.zeros((1, len(tickers_sorted)))
    if ticker in tickers_sorted:
        onehot_new[0, tickers_sorted.index(ticker)] = 1.0
    X_full_new = np.hstack([Xs_new, onehot_new])

    gp_model, gp = _build_gp_model(bundle["X_train"], bundle["y_train"], bundle["n_dims"])
    with gp_model:
        # pred_noise=True: the spread of the ACTUAL outcome (uncertainty
        # about the mean PLUS day-to-day noise sigma_y^2), which is what a
        # price range / condor strike needs -- not just the mean's uncertainty.
        mu_pred, var_pred = gp.predict(X_full_new, point=bundle["map_point"], diag=True, pred_noise=True)

    scale = _target_scale(bundle, dte, iv)
    mean_return = float(mu_pred[0]) * scale
    std_return = float(np.sqrt(max(var_pred[0], 0))) * scale
    return {
        "mean_return": mean_return, "std_return": std_return,
        "ci_low": mean_return - 1.645 * std_return, "ci_high": mean_return + 1.645 * std_return,
        "n_samples": bundle["n_samples"],
    }

def predict_now(log=True):
    options_df = read_table(OPTIONS_CSV)
    strikes_df = read_table(STRIKE_CSV)
    daily_df = read_table(DAILY_CSV)
    run_ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
    rows = []
    # A ticker whose newest pull is older than the newest pull overall is
    # quarantined (price jump / split) or was missed by the collector --
    # forecasting it from a stale pull would mislabel the forecast window.
    latest_pull = str(daily_df["snapshot_date"].max()) if not daily_df.empty else None
    latest_week = (str(options_df.loc[options_df["snapshot_type"] == "start", "week_start"].max())
                   if not options_df.empty else None)

    for ticker in TICKERS:
        group = _group_for_ticker(ticker)
        if group == "daily":
            t_d = daily_df[daily_df["ticker"] == ticker].sort_values("snapshot_date")
            if t_d.empty or str(t_d["snapshot_date"].iloc[-1]) != latest_pull:
                continue
            latest = t_d["snapshot_date"].iloc[-1]
            sp = float(t_d["price"].iloc[-1])
            day_all_roles = strikes_df[(strikes_df["ticker"] == ticker) & (strikes_df["snapshot_date"] == latest)]
            day_own_role = day_all_roles[day_all_roles["role"].str.contains("aligned", na=False)]
            narrow_feats = aggregate_strike_features(day_own_role)
            wide_feats = build_wide_gp_features(day_all_roles)
            # Forecast to the pull on this chain's expiration date: 1 trading
            # day out for SPY/QQQ/IWM, 2 for Mon/Wed/Fri names on Mon/Wed.
            target_date, dte = chain_expiry(day_own_role, latest)
            if target_date is None:
                target_date, dte = next_trading_day(latest).isoformat(), 1
            hz, pk = _horizon_for_dte(dte), latest
        else:
            cur = options_df[(options_df["ticker"] == ticker) & (options_df["snapshot_type"] == "start")]
            if cur.empty:
                continue
            cur = cur.sort_values("snapshot_date").iloc[-1]
            if str(cur["week_start"]) != latest_week:
                continue   # this week's start pull is quarantined or missing
            sp = float(cur["price"])
            day_all_roles = strikes_df[(strikes_df["ticker"] == ticker) & (strikes_df["snapshot_date"] == cur["snapshot_date"])]
            day_own_role = day_all_roles[day_all_roles["role"].str.contains("weekly", na=False)]
            narrow_feats = aggregate_strike_features(day_own_role)
            wide_feats = build_wide_gp_features(day_all_roles)
            target_date, dte = chain_expiry(day_own_role, cur["snapshot_date"])
            if target_date is None:
                target_date = _end_of_week_str(_to_date(cur["snapshot_date"]))
                dte = max(trading_days_after(cur["snapshot_date"], target_date), 1)
            hz, pk = "end_of_week", cur["week_start"]
        dte = max(int(dte), 1)
        # The expected move this forecast is scaled by: ATM IV of the very
        # chain it's made from (see section 5b), with the same fallbacks
        # used in training.
        chain_rows = day_own_role[day_own_role["expiration_date"].astype(str) == str(target_date)]
        iv, iv_src = resolve_iv(chain_rows, daily_df[daily_df["ticker"] == ticker], pk if group == "daily"
                                else cur["snapshot_date"])

        for model_name, predict_fn, feats in [("Hierarchical", predict_hierarchical, narrow_feats),
                                              ("GP", predict_gp, wide_feats)]:
            result = predict_fn(group, ticker, feats, dte=dte, iv=iv)
            if result is None:
                continue
            pred_price = sp * (1 + result["mean_return"])
            rows.append({
                "ticker": ticker, "model_name": model_name, "horizon": hz, "period_key": pk,
                "start_price": sp, "predicted_price": pred_price, "predicted_return": result["mean_return"],
                "predicted_std": result["std_return"],
                "ci_low_price": sp * (1 + result["ci_low"]), "ci_high_price": sp * (1 + result["ci_high"]),
                "n_samples": result["n_samples"], "target_date": str(target_date), "dte": dte,
                "iv": iv, "iv_source": iv_src, "vol_scale": expected_move(iv, dte),
            })

    result = pd.DataFrame(rows)
    if log and not result.empty:
        log_df = read_table(PRED_LOG_CSV)
        new = result[["model_name", "ticker", "horizon", "period_key", "start_price", "predicted_price",
                      "predicted_return", "predicted_std", "ci_low_price", "ci_high_price",
                      "target_date", "dte", "iv", "vol_scale"]].copy()
        new.insert(0, "run_timestamp", run_ts)
        kc = ["model_name", "ticker", "horizon", "period_key"]
        if not log_df.empty:
            mk = new[kc].apply(tuple, axis=1)
            log_df = log_df[~log_df[kc].apply(tuple, axis=1).isin(mk)]
        log_df = pd.concat([log_df, new], ignore_index=True)
        write_table(PRED_LOG_CSV, log_df)
    return result

def recommended_pick(predictions_df):
    if predictions_df.empty:
        return None
    df = predictions_df.copy()
    df["confidence_score"] = df["predicted_return"] / df["predicted_std"].replace(0, np.nan)
    df["confidence_score"] = df["confidence_score"].fillna(df["predicted_return"] * 100)
    return df.sort_values("confidence_score", ascending=False)

def upside_pick(predictions_df):
    """Ranks by the model's own predicted return. (The delta-implied
    'upside' used to be blended in at 50%, but the delta=0.50 strike sits
    mechanically above spot by (r + sigma^2/2)T, so it tilted this pick
    toward the most volatile names rather than the most bullish forecast.)"""
    if predictions_df.empty:
        return None
    return predictions_df.sort_values("predicted_return", ascending=False)


# ---------------------------------------------------------
# 6b. RNN
# ---------------------------------------------------------
RNN_LOOKBACK = 10
RNN_HORIZONS = [1, 3, 5]
RNN_EMBEDDING_DIM = 4
RNN_LSTM_UNITS = 32
RNN_DROPOUT_RATE = 0.3
RNN_MC_SAMPLES = 50
MIN_SEQUENCES_FOR_RNN = 20

def _rnn_model_path():
    return os.path.join(MODEL_DIR, "rnn_model.keras")

def _rnn_meta_path():
    return os.path.join(MODEL_DIR, "rnn_meta.joblib")

def build_rnn_daily_features(strikes_df, ticker, snapshot_date):
    day_rows = strikes_df[(strikes_df["ticker"] == ticker) & (strikes_df["snapshot_date"] == snapshot_date) &
                           (strikes_df["role"].str.contains("weekly", na=False))]
    return aggregate_strike_features(day_rows)

def build_rnn_sequences_for_ticker(strikes_df, daily_df, ticker):
    t_daily = daily_df[daily_df["ticker"] == ticker].sort_values("snapshot_date").reset_index(drop=True)
    min_len = RNN_LOOKBACK + max(RNN_HORIZONS)
    if len(t_daily) < min_len:
        return None

    feat_rows = [build_rnn_daily_features(strikes_df, ticker, d) for d in t_daily["snapshot_date"]]
    feat_df = pd.DataFrame(feat_rows)[BAYES_FEATURE_COLS]
    feat_df = feat_df.fillna(feat_df.median(numeric_only=True)).fillna(0)
    prices = t_daily["price"].to_numpy()

    X_seqs, y_targets, base_prices, dates = [], [], [], []
    L = len(t_daily)
    for i in range(L - min_len + 1):
        window = feat_df.iloc[i:i + RNN_LOOKBACK].to_numpy()
        base_idx = i + RNN_LOOKBACK - 1
        base_price = prices[base_idx]
        targets = [prices[base_idx + h] / base_price - 1 for h in RNN_HORIZONS]
        X_seqs.append(window)
        y_targets.append(targets)
        base_prices.append(base_price)
        dates.append(t_daily.loc[base_idx, "snapshot_date"])

    return {"X": np.array(X_seqs), "y": np.array(y_targets), "base_price": np.array(base_prices), "dates": dates}

def build_rnn_pooled_dataset():
    strikes_df = read_table(STRIKE_CSV)
    daily_df = read_table(DAILY_CSV)
    tickers_sorted = sorted(TICKERS)
    ticker_to_idx = {t: i for i, t in enumerate(tickers_sorted)}

    all_X, all_y, all_ticker_idx, all_base_price, all_dates, all_tickers = [], [], [], [], [], []
    for ticker in TICKERS:
        result = build_rnn_sequences_for_ticker(strikes_df, daily_df, ticker)
        if result is None:
            continue
        n = len(result["X"])
        all_X.append(result["X"])
        all_y.append(result["y"])
        all_ticker_idx += [ticker_to_idx[ticker]] * n
        all_base_price.append(result["base_price"])
        all_dates += result["dates"]
        all_tickers += [ticker] * n

    if not all_X:
        return None
    return {
        "X": np.concatenate(all_X, axis=0), "y": np.concatenate(all_y, axis=0),
        "ticker_idx": np.array(all_ticker_idx), "base_price": np.concatenate(all_base_price, axis=0),
        "dates": all_dates, "tickers": all_tickers,
        "ticker_to_idx": ticker_to_idx, "tickers_sorted": tickers_sorted,
    }

def build_rnn_model(n_features, n_tickers):
    import tensorflow as tf
    seq_input = tf.keras.Input(shape=(RNN_LOOKBACK, n_features), name="seq_input")
    ticker_input = tf.keras.Input(shape=(1,), name="ticker_input")
    ticker_emb = tf.keras.layers.Embedding(n_tickers, RNN_EMBEDDING_DIM)(ticker_input)
    ticker_emb = tf.keras.layers.Flatten()(ticker_emb)
    lstm_out = tf.keras.layers.LSTM(RNN_LSTM_UNITS)(seq_input)
    lstm_out = tf.keras.layers.Dropout(RNN_DROPOUT_RATE)(lstm_out)
    combined = tf.keras.layers.Concatenate()([lstm_out, ticker_emb])
    dense = tf.keras.layers.Dense(16, activation="relu")(combined)
    dense = tf.keras.layers.Dropout(RNN_DROPOUT_RATE)(dense)
    outputs = [tf.keras.layers.Dense(1, name=f"out_{h}d")(dense) for h in RNN_HORIZONS]
    model = tf.keras.Model([seq_input, ticker_input], outputs)
    model.compile(optimizer="adam", loss="mse")
    return model

def train_rnn_model():
    data = build_rnn_pooled_dataset()
    if data is None:
        return {"status": "insufficient data", "n_sequences": 0, "n_tickers": 0}
    n_sequences = len(data["X"])
    n_tickers_seen = len(set(data["tickers"]))
    if n_sequences < MIN_SEQUENCES_FOR_RNN:
        return {"status": "insufficient data", "n_sequences": n_sequences, "n_tickers": n_tickers_seen}

    X, y, ticker_idx = data["X"], data["y"], data["ticker_idx"]
    tickers_sorted = data["tickers_sorted"]
    n_samples, lookback, n_features = X.shape

    scaler = StandardScaler()
    Xs_flat = scaler.fit_transform(X.reshape(-1, n_features))
    Xs = Xs_flat.reshape(n_samples, lookback, n_features)

    model = build_rnn_model(n_features, len(tickers_sorted))
    model.fit([Xs, ticker_idx.reshape(-1, 1)], [y[:, i] for i in range(len(RNN_HORIZONS))],
              epochs=30, batch_size=16, verbose=0)

    model.save(_rnn_model_path())
    joblib.dump({"scaler": scaler, "ticker_to_idx": data["ticker_to_idx"], "tickers_sorted": tickers_sorted,
                 "n_features": n_features, "n_samples": n_sequences}, _rnn_meta_path())

    return {"status": "trained", "n_sequences": n_sequences, "n_tickers": n_tickers_seen}

def predict_rnn(ticker, n_mc_samples=RNN_MC_SAMPLES, log=True):
    meta_path, model_path = _rnn_meta_path(), _rnn_model_path()
    if not os.path.exists(meta_path) or not os.path.exists(model_path):
        return None
    import tensorflow as tf
    meta = joblib.load(meta_path)
    model = tf.keras.models.load_model(model_path)
    scaler, ticker_to_idx = meta["scaler"], meta["ticker_to_idx"]

    strikes_df = read_table(STRIKE_CSV)
    daily_df = read_table(DAILY_CSV)
    t_daily = daily_df[daily_df["ticker"] == ticker].sort_values("snapshot_date").reset_index(drop=True)
    if len(t_daily) < RNN_LOOKBACK:
        return None

    window_dates = t_daily["snapshot_date"].iloc[-RNN_LOOKBACK:]
    feat_rows = [build_rnn_daily_features(strikes_df, ticker, d) for d in window_dates]
    feat_df = pd.DataFrame(feat_rows)[BAYES_FEATURE_COLS]
    feat_df = feat_df.fillna(feat_df.median(numeric_only=True)).fillna(0)
    X_new = feat_df.to_numpy().reshape(1, RNN_LOOKBACK, -1)
    Xs_new = scaler.transform(X_new.reshape(-1, X_new.shape[-1])).reshape(X_new.shape)

    t_idx = np.array([[ticker_to_idx.get(ticker, 0)]])
    base_price = float(t_daily["price"].iloc[-1])
    as_of = t_daily["snapshot_date"].iloc[-1]

    mc_preds = {h: [] for h in RNN_HORIZONS}
    for _ in range(n_mc_samples):
        preds = model([Xs_new, t_idx], training=True)
        for h, p in zip(RNN_HORIZONS, preds):
            mc_preds[h].append(float(p.numpy()[0, 0]))

    horizons = {}
    for h in RNN_HORIZONS:
        arr = np.array(mc_preds[h])
        mean_r = float(arr.mean())
        std_r = float(arr.std())
        horizons[h] = {
            "mean_return": mean_r, "std_return": std_r,
            "predicted_price": base_price * (1 + mean_r),
            "ci_low_price": base_price * (1 + np.percentile(arr, 5)),
            "ci_high_price": base_price * (1 + np.percentile(arr, 95)),
        }

    if log:
        log_df = read_table(RNN_LOG_CSV)
        run_ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
        new_rows = pd.DataFrame([
            {"run_timestamp": run_ts, "ticker": ticker, "as_of": as_of, "horizon": h,
             "base_price": base_price, "predicted_price": horizons[h]["predicted_price"],
             "predicted_std": horizons[h]["std_return"], "ci_low_price": horizons[h]["ci_low_price"],
             "ci_high_price": horizons[h]["ci_high_price"]}
            for h in RNN_HORIZONS
        ])
        key_cols = ["ticker", "as_of", "horizon"]
        if not log_df.empty:
            merge_keys = new_rows[key_cols].apply(tuple, axis=1)
            log_df = log_df[~log_df[key_cols].apply(tuple, axis=1).isin(merge_keys)]
        log_df = pd.concat([log_df, new_rows], ignore_index=True)
        write_table(RNN_LOG_CSV, log_df)

    return {"base_price": base_price, "as_of": as_of, "horizons": horizons, "n_samples": meta["n_samples"]}

def graded_rnn_predictions():
    log = read_table(RNN_LOG_CSV)
    if log.empty:
        return pd.DataFrame()
    daily_df = read_table(DAILY_CSV)

    graded_rows = []
    for ticker, ticker_log in log.groupby("ticker"):
        t_daily = daily_df[daily_df["ticker"] == ticker].sort_values("snapshot_date").reset_index(drop=True)
        if t_daily.empty:
            continue
        date_to_idx = {d: i for i, d in enumerate(t_daily["snapshot_date"])}
        for _, row in ticker_log.iterrows():
            as_of = row["as_of"]
            if as_of not in date_to_idx:
                continue
            target_idx = date_to_idx[as_of] + int(row["horizon"])
            if target_idx >= len(t_daily):
                continue
            graded_rows.append({**row.to_dict(), "actual_price": t_daily.loc[target_idx, "price"]})

    if not graded_rows:
        return pd.DataFrame()
    graded = pd.DataFrame(graded_rows)
    graded["error"] = graded["predicted_price"] - graded["actual_price"]
    graded["pct_error"] = graded["error"] / graded["actual_price"] * 100
    graded["predicted_up"] = graded["predicted_price"] > graded["base_price"]
    graded["actual_up"] = graded["actual_price"] > graded["base_price"]
    graded["direction_correct"] = graded["predicted_up"] == graded["actual_up"]
    return graded.sort_values(["ticker", "horizon", "as_of"])

def rnn_performance_summary(graded_df):
    if graded_df.empty:
        return pd.DataFrame()
    summary = graded_df.groupby(["ticker", "horizon"]).agg(
        predictions_graded=("as_of", "count"),
        mean_abs_pct_error=("pct_error", lambda s: s.abs().mean()),
        directional_hit_rate=("direction_correct", "mean"),
    ).reset_index()
    summary["directional_hit_rate"] = (summary["directional_hit_rate"] * 100).round(1)
    summary["mean_abs_pct_error"] = summary["mean_abs_pct_error"].round(2)
    return summary.sort_values(["ticker", "horizon"])


# ---------------------------------------------------------
# 7. HISTORIC TRACKER
# ---------------------------------------------------------
def graded_predictions():
    """Every logged prediction whose outcome pull exists, with
    actual_price and outcome_date (the pull it was graded against):
      - rows with a target_date (logged since forecasts became expiry-
        matched): the collector's pull price on that date;
      - legacy next_day rows (no target_date): the next pull after
        period_key, exactly as they were originally defined;
      - end_of_week: that week's 'end' pull."""
    log = read_table(PRED_LOG_CSV)
    if log.empty:
        return pd.DataFrame()
    for col in ("target_date", "dte"):
        if col not in log.columns:
            log[col] = np.nan
    options_df = read_table(OPTIONS_CSV)
    daily_df = read_table(DAILY_CSV)
    frames = []
    wl = log[log["horizon"] == "end_of_week"].copy()
    dl = log[log["horizon"].isin(["next_day", "multi_day"])].copy()
    if not wl.empty:
        ends = options_df[options_df["snapshot_type"] == "end"][["ticker", "week_start", "price", "snapshot_date"]].rename(
            columns={"week_start": "period_key", "price": "actual_price", "snapshot_date": "outcome_date"})
        w = wl.merge(ends, on=["ticker", "period_key"], how="inner")
        missing_dte = w["dte"].isna()
        if missing_dte.any():
            w.loc[missing_dte, "dte"] = [max(trading_days_after(a, b), 1) for a, b in
                                         zip(w.loc[missing_dte, "period_key"], w.loc[missing_dte, "outcome_date"])]
        frames.append(w)
    if not dl.empty:
        price_at = daily_df.rename(columns={"snapshot_date": "outcome_date", "price": "actual_price"})[
            ["ticker", "outcome_date", "actual_price"]]
        price_at["outcome_date"] = price_at["outcome_date"].astype(str)
        targeted = dl[dl["target_date"].notna()].copy()
        if not targeted.empty:
            targeted["outcome_date"] = targeted["target_date"].astype(str)
            frames.append(targeted.merge(price_at, on=["ticker", "outcome_date"], how="inner"))
        legacy = dl[dl["target_date"].isna()].drop(columns=["target_date"])
        if not legacy.empty:
            ar = []
            for ticker, grp in daily_df.groupby("ticker"):
                grp = grp.sort_values("snapshot_date").reset_index(drop=True)
                for i in range(len(grp) - 1):
                    ar.append({"ticker": ticker, "period_key": grp.loc[i, "snapshot_date"],
                               "actual_price": grp.loc[i + 1, "price"],
                               "outcome_date": grp.loc[i + 1, "snapshot_date"]})
            if ar:
                lg = legacy.merge(pd.DataFrame(ar), on=["ticker", "period_key"], how="inner")
                lg["target_date"] = lg["outcome_date"]
                lg["dte"] = 1
                frames.append(lg)
    if not frames:
        return pd.DataFrame()
    merged = _apply_quarantine_to_log_rows(pd.concat(frames, ignore_index=True))
    merged["dte"] = merged["dte"].fillna(1).astype(int)
    return _add_grading_columns(merged).sort_values(["ticker", "model_name", "period_key"])

LOG_PRICE_COLS = ["start_price", "predicted_price", "ci_low_price", "ci_high_price"]

def _apply_quarantine_to_log_rows(df):
    """The data tables are cleaned on Sync (jumps quarantined, pre-split
    prices rescaled), but the prediction log keeps the prices it was
    written with. Without this, every pre-split ETHA forecast graded
    against the rescaled table looked like a +200% move -- and the weekly
    blend, fitting those, blew its ranges past every listed strike. Rows
    whose forecast window overlaps a quarantine are dropped (their move
    straddles the jump); rows entirely before a split get their logged
    prices multiplied by the split ratio, onto the tables' scale."""
    report = read_table(QUARANTINE_CSV)
    if report.empty or df.empty:
        return df
    df = df.copy()
    pk, od = df["period_key"].astype(str), df["outcome_date"].astype(str)
    for j in report.itertuples():
        lo, hi = str(j.quarantine_from), str(j.quarantine_to)
        mine = df["ticker"] == j.ticker
        df = df[~(mine & (pk <= hi) & (od >= lo))]
        pk, od, mine = pk[df.index], od[df.index], mine[df.index]
        if isinstance(j.likely_split, str):
            pre = mine & (od < lo)
            for col in LOG_PRICE_COLS:
                if col in df.columns:
                    df.loc[pre, col] = df.loc[pre, col] * j.ratio
    return df

def _add_grading_columns(df):
    """Shared error/direction columns for any graded frame that has
    predicted_price, predicted_return, start_price and actual_price."""
    df["error"] = df["predicted_price"] - df["actual_price"]
    df["pct_error"] = df["error"] / df["actual_price"] * 100
    df["predicted_up"] = df["predicted_return"] > 0
    df["actual_up"] = df["actual_price"] > df["start_price"]
    df["direction_correct"] = df["predicted_up"] == df["actual_up"]
    return df

def filter_recent_periods(df, n_periods):
    """Keep only the most recent n_periods (by period_key) for each ticker. n_periods
    of None/'All' returns df unchanged. Applied per-ticker since daily- and
    weekly-target tickers have different period cadences."""
    if df.empty or n_periods in (None, "All"):
        return df
    n_periods = int(n_periods)
    frames = []
    for tk, g in df.groupby("ticker"):
        keep_periods = sorted(g["period_key"].unique())[-n_periods:]
        frames.append(g[g["period_key"].isin(keep_periods)])
    return pd.concat(frames, ignore_index=True) if frames else df

def ticker_investment_simulation(graded_df, ticker, model_name="All", horizon="end_of_week",
                                 invest_amount=1000.0, strategy="bullish_only", lookback="All"):
    """Simulate hypothetically investing `invest_amount` in `ticker` every period the
    model produced a graded prediction, either every period ('every_period') or only
    when the model predicted a gain ('bullish_only'). Returns (detail_df, stats_dict)."""
    empty_stats = {"periods": 0}
    if graded_df.empty or not ticker or ticker == "All":
        return pd.DataFrame(), empty_stats

    df = graded_df[(graded_df["ticker"] == ticker) & (graded_df["horizon"] == horizon)].copy()
    if model_name != "All":
        df = df[df["model_name"] == model_name]
    if df.empty:
        return pd.DataFrame(), empty_stats

    df = filter_recent_periods(df, lookback)
    if df.empty:
        return pd.DataFrame(), empty_stats

    # If multiple models are pooled ("All"), average their predicted return per period
    # but keep the single actual outcome for that period.
    agg = df.groupby("period_key", as_index=False).agg(
        predicted_return=("predicted_return", "mean"),
        start_price=("start_price", "first"),
        actual_price=("actual_price", "first"),
    )
    agg["actual_return"] = agg["actual_price"] / agg["start_price"] - 1
    agg = agg.sort_values("period_key").reset_index(drop=True)

    agg["invested"] = True if strategy == "every_period" else agg["predicted_return"] > 0
    agg["dollar_pl"] = np.where(agg["invested"], invest_amount * agg["actual_return"], 0.0)
    agg["period_multiplier"] = np.where(agg["invested"], 1 + agg["actual_return"], 1.0)
    agg["strategy_value"] = invest_amount * agg["period_multiplier"].cumprod()
    agg["buy_hold_value"] = invest_amount * (1 + agg["actual_return"]).cumprod()

    invested_rows = agg[agg["invested"]]
    n_periods = len(agg)
    n_invested = len(invested_rows)
    total_pl = float(invested_rows["dollar_pl"].sum())
    win_rate = float((invested_rows["actual_return"] > 0).mean() * 100) if n_invested else np.nan
    avg_return = float(invested_rows["actual_return"].mean() * 100) if n_invested else np.nan
    final_strategy_value = float(agg["strategy_value"].iloc[-1])
    final_hold_value = float(agg["buy_hold_value"].iloc[-1])

    stats = {
        "periods": n_periods,
        "periods_invested": n_invested,
        "total_dollar_pl": total_pl,
        "win_rate": win_rate,
        "avg_return_pct": avg_return,
        "final_strategy_value": final_strategy_value,
        "final_hold_value": final_hold_value,
        "strategy_total_return_pct": (final_strategy_value / invest_amount - 1) * 100,
        "hold_total_return_pct": (final_hold_value / invest_amount - 1) * 100,
        "invest_amount": invest_amount,
        "ticker": ticker,
    }
    return agg, stats

def performance_summary(graded_df):
    if graded_df.empty:
        return pd.DataFrame()
    s = graded_df.groupby(["model_name", "ticker", "horizon"]).agg(
        periods_graded=("period_key", "count"),
        mean_abs_pct_error=("pct_error", lambda s: s.abs().mean()),
        directional_hit_rate=("direction_correct", "mean"),
    ).reset_index()
    s["directional_hit_rate"] = (s["directional_hit_rate"] * 100).round(1)
    s["mean_abs_pct_error"] = s["mean_abs_pct_error"].round(2)
    return s.sort_values(["ticker", "mean_abs_pct_error"])

def prediction_detail_table(graded_df, ticker=None):
    if graded_df.empty:
        return pd.DataFrame()
    df = graded_df if ticker in (None, "All") else graded_df[graded_df["ticker"] == ticker]
    if df.empty:
        return pd.DataFrame()
    out = df.sort_values("period_key", ascending=False).head(300).copy()
    out["actual_return"] = out["actual_price"] / out["start_price"] - 1
    return pd.DataFrame({
        "Ticker": out["ticker"],
        "Model": out["model_name"],
        "Target": out["horizon"].map(HORIZON_SHORT),
        "Period": out["period_key"],
        "Start": out["start_price"].map(lambda v: f"${v:,.2f}"),
        "Predicted": out["predicted_price"].map(lambda v: f"${v:,.2f}"),
        "Actual": out["actual_price"].map(lambda v: f"${v:,.2f}"),
        "Pred %": (out["predicted_return"] * 100).map(lambda v: f"{v:+.2f}%"),
        "Actual %": (out["actual_return"] * 100).map(lambda v: f"{v:+.2f}%"),
        "Miss %": out["pct_error"].map(lambda v: f"{v:+.2f}%"),
        "Direction": out["direction_correct"].map({True: "✓", False: "✗"}),
    })

def backtest_top_picks(graded_df, top_n=5, model_name="All", horizon="end_of_week", rank_by="return"):
    if graded_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    df = graded_df[graded_df["horizon"] == horizon].copy()
    if model_name != "All":
        df = df[df["model_name"] == model_name]
    if df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    df["actual_return"] = df["actual_price"] / df["start_price"] - 1
    agg = {
        "predicted_return": ("predicted_return", "mean"),
        "actual_return": ("actual_return", "mean"),
        "start_price": ("start_price", "first"),
        "predicted_price": ("predicted_price", "mean"),
        "actual_price": ("actual_price", "first"),
    }
    if "predicted_std" in df.columns:
        agg["predicted_std"] = ("predicted_std", "mean")
    df = df.groupby(["period_key", "ticker"], as_index=False).agg(**agg)

    if "predicted_std" not in df.columns:
        df["predicted_std"] = np.nan
    df["confidence_score"] = df["predicted_return"] / df["predicted_std"].replace(0, np.nan)

    if rank_by == "confidence":
        df["score"] = df["confidence_score"].fillna(df["predicted_return"])
    else:
        df["score"] = df["predicted_return"]

    per_period, pick_rows = [], []
    for period, grp in df.groupby("period_key"):
        picks = grp.sort_values("score", ascending=False).head(top_n)
        if picks.empty:
            continue
        per_period.append({
            "period_key": period,
            "n_picks": len(picks),
            "picks": ", ".join(picks["ticker"].tolist()),
            "period_return": float(picks["actual_return"].mean()),
            "benchmark_return": float(grp["actual_return"].mean()),
        })
        for rank, r in enumerate(picks.itertuples(), start=1):
            pick_rows.append({
                "period_key": period, "rank": rank, "ticker": r.ticker,
                "start_price": r.start_price, "predicted_price": r.predicted_price,
                "actual_price": r.actual_price, "predicted_return": r.predicted_return,
                "actual_return": r.actual_return,
                "predicted_std": r.predicted_std, "confidence_score": r.confidence_score,
                "score": r.score,
            })
    if not per_period:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    series = pd.DataFrame(per_period).sort_values("period_key").reset_index(drop=True)
    series["cumulative"] = (1 + series["period_return"]).cumprod()
    series["benchmark_cumulative"] = (1 + series["benchmark_return"]).cumprod()

    picks_detail = pd.DataFrame(pick_rows).sort_values(["period_key", "rank"],
                                                       ascending=[False, True]).reset_index(drop=True)
    picks_detail["hit"] = picks_detail["actual_return"] > 0

    n = len(series)
    wins = int((series["period_return"] > series["benchmark_return"]).sum())
    stats = pd.DataFrame([{
        "Periods": n,
        "Total return": f"{(series['cumulative'].iloc[-1] - 1) * 100:+.2f}%",
        "Benchmark (all tracked)": f"{(series['benchmark_cumulative'].iloc[-1] - 1) * 100:+.2f}%",
        "Avg period return": f"{series['period_return'].mean() * 100:+.2f}%",
        "Best period": f"{series['period_return'].max() * 100:+.2f}%",
        "Worst period": f"{series['period_return'].min() * 100:+.2f}%",
        "Beat benchmark": f"{wins}/{n} ({wins / n * 100:.0f}%)",
        "Picks up": f"{int(picks_detail['hit'].sum())}/{len(picks_detail)} "
                     f"({picks_detail['hit'].mean() * 100:.0f}%)",
    }])
    return series, stats, picks_detail

def strategy_comparison(graded_df, top_n=5, model_name="All", horizon="end_of_week"):
    variants = [
        ("Predicted return", dict(rank_by="return")),
        ("Sharpe-like (return/std)", dict(rank_by="confidence")),
    ]
    rows, curves = [], {}
    for label, kw in variants:
        series, stats, picks = backtest_top_picks(graded_df, top_n=top_n, model_name=model_name,
                                                  horizon=horizon, **kw)
        if series.empty:
            continue
        curves[label] = series
        rows.append({
            "Strategy": label,
            "Periods": int(stats["Periods"].iloc[0]),
            "Total return": stats["Total return"].iloc[0],
            "Avg period": stats["Avg period return"].iloc[0],
            "Worst period": stats["Worst period"].iloc[0],
            "Beat benchmark": stats["Beat benchmark"].iloc[0],
            "Picks up": stats["Picks up"].iloc[0],
        })
    if not rows:
        return pd.DataFrame(), {}
    any_series = list(curves.values())[0]
    bench_total = any_series["benchmark_cumulative"].iloc[-1] - 1
    rows.append({
        "Strategy": "Benchmark (hold all)",
        "Periods": len(any_series),
        "Total return": f"{bench_total * 100:+.2f}%",
        "Avg period": f"{any_series['benchmark_return'].mean() * 100:+.2f}%",
        "Worst period": f"{any_series['benchmark_return'].min() * 100:+.2f}%",
        "Beat benchmark": "—",
        "Picks up": "—",
    })
    return pd.DataFrame(rows), curves

def format_top_pick_record(picks_detail, series):
    if picks_detail.empty or series.empty:
        return pd.DataFrame()
    top = picks_detail[picks_detail["rank"] == 1].copy()
    if top.empty:
        return pd.DataFrame()
    top = top.sort_values("period_key").reset_index(drop=True)
    top["cumulative"] = (1 + top["actual_return"]).cumprod()
    bench = dict(zip(series["period_key"], series["benchmark_return"]))
    top["benchmark_return"] = top["period_key"].map(bench)
    top = top.iloc[::-1]
    return pd.DataFrame({
        "Period": top["period_key"],
        "Top pick": top["ticker"],
        "Bought at": top["start_price"].map(lambda v: f"${v:,.2f}"),
        "Predicted": top["predicted_price"].map(lambda v: f"${v:,.2f}"),
        "Actual": top["actual_price"].map(lambda v: f"${v:,.2f}"),
        "Pred %": (top["predicted_return"] * 100).map(lambda v: f"{v:+.2f}%"),
        "Actual %": (top["actual_return"] * 100).map(lambda v: f"{v:+.2f}%"),
        "vs Bench": ((top["actual_return"] - top["benchmark_return"]) * 100).map(
            lambda v: "—" if pd.isna(v) else f"{v:+.2f}%"),
        "$1 grew to": top["cumulative"].map(lambda v: f"${v:,.4f}"),
        "Result": top["hit"].map({True: "▲", False: "▼"}),
    })

def format_picks_detail(picks_detail):
    if picks_detail.empty:
        return pd.DataFrame()
    d = picks_detail
    out = pd.DataFrame({
        "Period": d["period_key"],
        "#": d["rank"],
        "Ticker": d["ticker"],
        "Bought at": d["start_price"].map(lambda v: f"${v:,.2f}"),
        "Predicted": d["predicted_price"].map(lambda v: f"${v:,.2f}"),
        "Actual": d["actual_price"].map(lambda v: f"${v:,.2f}"),
        "Pred %": (d["predicted_return"] * 100).map(lambda v: f"{v:+.2f}%"),
        "Actual %": (d["actual_return"] * 100).map(lambda v: f"{v:+.2f}%"),
        "P/L per $1k": ((d["actual_return"]) * 1000).map(lambda v: f"${v:+,.2f}"),
        "Result": d["hit"].map({True: "▲", False: "▼"}),
    })
    return out


# ---------------------------------------------------------
# 7b. CALIBRATION METRICS -- dollar-weighted Brier + CRPS
# ---------------------------------------------------------
def gaussian_p_up(mean_return, std_return):
    if pd.isna(std_return) or std_return <= 1e-9:
        return 1.0 if mean_return > 0 else 0.0
    return float(norm.cdf(mean_return / std_return))

def gaussian_crps(actual_return, mean_return, std_return):
    if pd.isna(std_return) or std_return <= 1e-9:
        return float(abs(actual_return - mean_return))
    z = (actual_return - mean_return) / std_return
    return float(std_return * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi)))

def prediction_calibration_rows(graded_df, position_size=1000.0):
    if graded_df.empty:
        return pd.DataFrame()

    df = graded_df.copy()
    df["p_up"] = df.apply(lambda r: gaussian_p_up(r["predicted_return"], r["predicted_std"]), axis=1)
    df["actual_up_flag"] = df["actual_up"].astype(int)
    df["brier"] = (df["p_up"] - df["actual_up_flag"]) ** 2

    actual_return = df["actual_price"] / df["start_price"] - 1
    df["crps_return"] = [
        gaussian_crps(a, m, s) for a, m, s in zip(actual_return, df["predicted_return"], df["predicted_std"])
    ]
    df["crps_dollars"] = df["crps_return"] * position_size
    df["weight_dollars"] = position_size * actual_return.abs()

    return df

def calibration_summary(calib_df, group_cols=("model_name", "ticker", "horizon")):
    if calib_df.empty:
        return pd.DataFrame()

    rows = []
    for keys, g in calib_df.groupby(list(group_cols)):
        n = len(g)
        w = g["weight_dollars"]
        w_sum = w.sum()
        weighted_brier = float((w * g["brier"]).sum() / w_sum) if w_sum > 0 else float(g["brier"].mean())

        naive_p = g["actual_up_flag"].mean()
        naive_brier = float(((naive_p - g["actual_up_flag"]) ** 2).mean())
        brier_skill = (1 - weighted_brier / naive_brier) if naive_brier > 1e-9 else np.nan

        rows.append({
            **dict(zip(group_cols, keys)),
            "n": n,
            "weighted_brier": round(weighted_brier, 4),
            "naive_brier": round(naive_brier, 4),
            "brier_skill": round(brier_skill, 3) if pd.notna(brier_skill) else np.nan,
            "mean_crps_dollars": round(float(g["crps_dollars"].mean()), 2),
        })

    return pd.DataFrame(rows).sort_values("brier_skill", ascending=False)

def reliability_bins(calib_df, n_bins=10):
    if calib_df.empty:
        return pd.DataFrame()
    df = calib_df.copy()
    df["bin"] = pd.cut(df["p_up"], bins=np.linspace(0, 1, n_bins + 1), include_lowest=True)
    out = df.groupby("bin", observed=True).agg(
        mean_predicted_p=("p_up", "mean"),
        actual_freq=("actual_up_flag", "mean"),
        total_weight=("weight_dollars", "sum"),
        n=("p_up", "count"),
    ).reset_index()
    return out[out["n"] > 0]

def build_calibration_table(summary_df, table_fn):
    if summary_df.empty:
        return None
    disp = summary_df.rename(columns={
        "model_name": "Model", "ticker": "Ticker", "horizon": "Target", "n": "Graded",
        "weighted_brier": "$-Weighted Brier", "naive_brier": "Naive Brier",
        "brier_skill": "Skill Score", "mean_crps_dollars": "Mean CRPS ($)",
    })
    disp["Target"] = disp["Target"].map(HORIZON_SHORT).fillna(disp["Target"])
    cols = ["Model", "Ticker", "Target", "Graded", "$-Weighted Brier", "Naive Brier",
            "Skill Score", "Mean CRPS ($)"]
    return table_fn(disp[cols], header_bg="#5A4636", page=30)

def build_reliability_figure(bins_df, PLOTLY_TEMPLATE, go):
    fig = go.Figure()
    if bins_df.empty:
        fig.update_layout(title="Not enough graded predictions yet.", template=PLOTLY_TEMPLATE, height=380)
        return fig

    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfectly calibrated",
                     line=dict(color="#A0917F", dash="dot", width=1.5))
    max_w = bins_df["total_weight"].max() or 1
    fig.add_scatter(
        x=bins_df["mean_predicted_p"], y=bins_df["actual_freq"], mode="markers",
        name="Observed",
        marker=dict(
            size=(bins_df["total_weight"] / max_w * 40 + 8),
            color="#C97B5A", opacity=0.75, line=dict(color="#5A4636", width=1),
        ),
        text=[f"n={n}, ${w:,.0f} at stake" for n, w in zip(bins_df["n"], bins_df["total_weight"])],
        hovertemplate="Stated conf: %{x:.2f}<br>Observed freq: %{y:.2f}<br>%{text}<extra></extra>",
    )
    fig.update_layout(
        title="Reliability -- stated confidence vs. what actually happened (bubble = $ at stake)",
        xaxis_title="Model's stated P(up)", yaxis_title="Observed frequency of up-moves",
        xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]),
        template=PLOTLY_TEMPLATE, height=420, margin=dict(l=60, r=20, t=50, b=50),
    )
    return fig


# ---------------------------------------------------------
# 7c. MODEL BLENDING -- BAYESIAN PREDICTIVE SYNTHESIS (BPS)
# ---------------------------------------------------------
# Implements the dynamic latent-factor BPS framework of McAlinn, Aastveit,
# Nakajima & West (2018), "Multivariate Bayesian Predictive Synthesis in
# Macroeconomic Forecasting" (arXiv:1711.01667), specialized to four agents
# forecasting one outcome per ticker/horizon group:
#   - Hierarchical  -- the pooled Bayesian regression on aggregated Greeks
#   - GP            -- the Gaussian Process on per-strike Greeks (ARD kernel)
#   - DeltaImplied  -- zero-training: the options market's own delta-implied
#                      forward price (the same delta=0.50 strike crossing
#                      shown on the Options Insight tab), so the blend gets
#                      a genuinely different information source -- market
#                      consensus rather than a statistical fit on the same
#                      underlying Greek features.
#   - Momentum      -- zero-training: a trailing-average realized-return
#                      heuristic (no fitting, just rolling descriptive
#                      statistics). Its BPS weight is left free to be
#                      positive (trend continuation helps) or negative
#                      (mean reversion helps) -- the blend discovers which
#                      one holds empirically rather than the heuristic
#                      picking a side in advance.
#
# The paper's synthesis model:
#     y_t = F_t * theta_t + nu_t,      nu_t ~ N(0, V_t)
#     theta_t = theta_{t-1} + omega_t, omega_t ~ N(0, W_t)
#     F_t = (1, x_t1, ..., x_tJ),      x_tj ~ h_tj(x_tj)   (agent j's forecast density)
# Conditional on a trajectory of latent agent states x_{1:t}, this is an
# ordinary time-varying-parameter (dynamic) regression in theta_t -- closed
# form, via the standard West & Harrison discount DLM recursion. The hard
# part is that x_tj is *also* unknown, drawn from each agent's own forecast
# density rather than observed directly; theta_t and x_t are coupled
# (bilinear), which is what forces the paper to MCMC (Gibbs / FFBS): draw
# theta_{1:T} | x_{1:T}, y_{1:T} (closed-form DLM step), then draw x_{1:T} |
# theta_{1:T}, y_{1:T} (generally not closed-form), and iterate.
#
# This implementation uses sequential Monte Carlo instead of batch MCMC --
# specifically a Rao-Blackwellized particle filter (Chen & Liu, 2000), which
# is the natural online counterpart to the paper's offline Gibbs sampler for
# this exact class of conditionally-linear-Gaussian model:
#   - At each period, every particle draws its own sample of each agent's
#     latent state x_tj ~ N(predicted_return_j, predicted_std_j^2) -- a
#     genuine Monte Carlo draw from the agent's stated forecast density, not
#     a point-forecast stand-in.
#   - Conditional on that draw, theta_t's Kalman update is exact and
#     closed-form (this is the "Rao-Blackwellized" part -- theta_t is
#     integrated out analytically per particle rather than sampled).
#   - Particles are reweighted by how well their draw explains the realized
#     outcome, and resampled (systematic resampling) when the effective
#     sample size drops -- standard SMC machinery, filtering forward through
#     time rather than smoothing backward, which matches how it's used here
#     (one-step-ahead live forecasting) even though the paper also computes a
#     backward-smoothed version for retrospective diagnostics.
# The remaining, real difference from the paper: weights are pooled across
# all tickers within a horizon group (next-day vs. end-of-week) rather than
# fit per-series with cross-series structure, since per-ticker history alone
# is too short to learn from -- a pragmatic simplification, not a
# mathematical shortcut.
#
# DeltaImplied and Momentum are "optional" agents: unlike Hierarchical/GP
# (always present together, since they're trained/predicted in lockstep),
# they may genuinely be missing for some periods (e.g. thin option chains,
# or not enough price history yet for the momentum lookback window). Missing
# means the agent contributes a deterministic zero to that period's forecast
# (no Monte Carlo draw, no injected noise) rather than being imputed or
# dropped -- so training can still use every period Hierarchical/GP cover,
# even before an optional agent's data exists.
BPS_CORE_AGENTS = ["Hierarchical", "GP"]
BPS_OPTIONAL_AGENTS = ["DeltaImplied", "Momentum"]
BPS_AGENTS = BPS_CORE_AGENTS + BPS_OPTIONAL_AGENTS
BPS_HORIZONS = ["next_day", "multi_day", "end_of_week"]
# Prior variance on the synthesis intercept, per horizon -- tight for the
# 1-step blend, loosened for longer horizons as in the paper (Sec. 3.1:
# 0.001 for k=1, raised for k>1).
BPS_INTERCEPT_PRIOR_VAR = {"next_day": 0.001, "multi_day": 0.01, "end_of_week": 0.01}
BPS_BURN_IN_OPTIONS = [0, 25, 50, 100]
BPS_BURN_IN_DEFAULT = 50
BPS_BURN_IN_MIN_SCORED = 30
# The 2+ DTE blend borrows the 1-DTE blend's history until it has this many
# graded forecasts of its own. In volatility units a 1-day and a 2-day miss
# are on the same scale, so what the blend learns -- how far to trust each
# model, and their bias -- carries over. (Before forecasts were matched to
# each chain's expiry, 2-DTE names were logged as 1-day forecasts, so the
# 2+ DTE horizon starts with no history of its own.)
BPS_BORROW_UNTIL = 30   # burn-in only kicks in once this many post-burn-in forecasts exist
BPS_DISCOUNT_OPTIONS = [0.90, 0.94, 0.96, 0.98, 0.99, 1.0]
BPS_PARTICLE_OPTIONS = [100, 250, 500, 1000, 2000]
BPS_ESS_RESAMPLE_FRAC = 0.5  # resample when effective sample size < this fraction of n_particles
BPS_MOMENTUM_LOOKBACK = 3      # periods averaged for the momentum point forecast
BPS_MOMENTUM_VOL_LOOKBACK = 10  # periods used for the momentum agent's own uncertainty estimate
BPS_DELTA_TO_SIGMA = 0.674  # N(-0.674)=0.25: standard-normal distance from a 50-delta to a 25-delta strike

def _bps_state_path(horizon):
    return os.path.join(MODEL_DIR, f"bps_{horizon}.joblib")

def compute_delta_implied_forecast(strikes_df, ticker, snapshot_date, role_substr, start_price):
    """DeltaImplied agent: re-derives the delta=0.50 (implied forward price)
    and delta=0.25 call/put crossings from that day's option chain -- the
    same construction as the Options Insight tab's implied-price cards, just
    role-filtered to the strikes relevant to this horizon group (short-dated
    'aligned' strikes for next-day, 'weekly'-role strikes for end-of-week).
    The delta=0.25 crossings give a rough std estimate via the standard-
    normal delta-to-strike relationship (a 25-delta strike sits about 0.674
    standard deviations from the 50-delta/ATM strike). Returns
    (predicted_return, predicted_std), or (None, None) if the chain doesn't
    have enough strikes that day."""
    if pd.isna(start_price) or start_price <= 0:
        return None, None
    t = strikes_df[(strikes_df["ticker"] == ticker) & (strikes_df["snapshot_date"] == snapshot_date)]
    if t.empty:
        return None, None
    if role_substr:
        role_rows = t[t["role"].str.contains(role_substr, na=False)]
        if not role_rows.empty:
            t = role_rows
    calls = t[t["option_type"] == "call"].dropna(subset=["delta", "strike"])
    if calls.empty:
        return None, None
    exp = sorted(calls["expiration_date"].unique())[0]
    calls_exp = calls[calls["expiration_date"] == exp].sort_values("strike")
    if len(calls_exp) < 2:
        return None, None
    puts = t[(t["option_type"] == "put") & (t["expiration_date"] == exp)].dropna(subset=["delta", "strike"]).sort_values("strike")

    def _cross(rows, target, use_abs=False):
        for i in range(len(rows) - 1):
            d0, d1 = rows.iloc[i]["delta"], rows.iloc[i + 1]["delta"]
            if use_abs:
                d0, d1 = abs(d0), abs(d1)
            s0, s1 = rows.iloc[i]["strike"], rows.iloc[i + 1]["strike"]
            if pd.notna(d0) and pd.notna(d1) and d0 >= target >= d1:
                frac = (target - d0) / (d1 - d0) if d1 != d0 else 0.5
                return s0 + frac * (s1 - s0)
        return None

    implied_price = _cross(calls_exp, 0.50)
    if implied_price is None:
        return None, None
    upside = _cross(calls_exp, 0.25)
    downside = _cross(puts, 0.25, use_abs=True) if len(puts) >= 2 else None

    predicted_return = implied_price / start_price - 1
    spreads = []
    if upside is not None:
        spreads.append((upside - implied_price) / BPS_DELTA_TO_SIGMA)
    if downside is not None:
        spreads.append((implied_price - downside) / BPS_DELTA_TO_SIGMA)
    std_price = float(np.mean(spreads)) if spreads else abs(implied_price - start_price) * 0.5 + 1e-6
    predicted_std = max(std_price / start_price, 1e-4)
    return predicted_return, predicted_std

def _bps_role(bps_horizon):
    """Which option chain feeds a horizon: the nearest ('aligned') chain for
    both daily-ticker horizons, the 'weekly' chain for end-of-week."""
    return "weekly" if bps_horizon == "end_of_week" else "aligned"

def _bps_tickers(bps_horizon):
    return (set(TICKERS) - DAILY_TICKERS) if bps_horizon == "end_of_week" else DAILY_TICKERS

def build_delta_implied_agent_series(bps_horizon):
    """Re-derives the DeltaImplied forecast for every historically-logged
    (ticker, period) pair for this horizon group, by replaying the same
    options-chain snapshot used at prediction time. Assumes period_key
    equals the options snapshot_date used at prediction time -- true for
    daily tickers by construction (period_key IS the snapshot_date), and
    true for end-of-week tickers as long as week_start is the date of that
    week's single options-collection snapshot (how the collector logs it).
    The chain's own expiry is the forecast's target, so the delta-implied
    forward and its 25-delta spread already cover the right window."""
    if not os.path.exists(PRED_LOG_CSV):
        return pd.DataFrame(columns=["ticker", "period_key", "DeltaImplied", "DeltaImplied_std"])
    log = read_table(PRED_LOG_CSV)
    sub = log[log["horizon"] == bps_horizon][["ticker", "period_key", "start_price"]].drop_duplicates()
    if sub.empty:
        return pd.DataFrame(columns=["ticker", "period_key", "DeltaImplied", "DeltaImplied_std"])
    strikes_df = read_table(STRIKE_CSV)
    role_substr = _bps_role(bps_horizon)
    rows = []
    for r in sub.itertuples():
        pred, std = compute_delta_implied_forecast(strikes_df, r.ticker, r.period_key, role_substr, r.start_price)
        if pred is None:
            continue
        rows.append({"ticker": r.ticker, "period_key": r.period_key,
                     "DeltaImplied": pred, "DeltaImplied_std": std})
    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["ticker", "period_key", "DeltaImplied", "DeltaImplied_std"])

def get_latest_delta_implied_forecast(ticker, bps_horizon, dte=None):
    """Live version of the DeltaImplied agent for the Blended Predictions
    section -- uses the most recent options-chain snapshot on file. (dte is
    accepted for a uniform agent signature; the chain already encodes it.)"""
    strikes_df = read_table(STRIKE_CSV)
    if bps_horizon != "end_of_week":
        daily_df = read_table(DAILY_CSV)
        td = daily_df[daily_df["ticker"] == ticker].sort_values("snapshot_date")
        if td.empty:
            return None, None
        start_price, snapshot_date, role_substr = float(td["price"].iloc[-1]), td["snapshot_date"].iloc[-1], "aligned"
    else:
        options_df = read_table(OPTIONS_CSV)
        cur = options_df[(options_df["ticker"] == ticker) & (options_df["snapshot_type"] == "start")]
        if cur.empty:
            return None, None
        cur = cur.sort_values("snapshot_date").iloc[-1]
        start_price, snapshot_date, role_substr = float(cur["price"]), cur["snapshot_date"], "weekly"
    return compute_delta_implied_forecast(strikes_df, ticker, snapshot_date, role_substr, start_price)

def _momentum_price_series(ticker, bps_horizon):
    """Returns a (snapshot_date-sorted) price series to compute rolling
    momentum/volatility from -- daily pulls for daily tickers, or the
    sequence of weekly 'start' snapshot prices for end-of-week tickers."""
    if bps_horizon != "end_of_week":
        daily_df = read_table(DAILY_CSV)
        t = daily_df[daily_df["ticker"] == ticker].sort_values("snapshot_date").reset_index(drop=True)
    else:
        options_df = read_table(OPTIONS_CSV)
        starts = options_df[options_df["snapshot_type"] == "start"][["ticker", "week_start", "price"]].drop_duplicates()
        t = (starts[starts["ticker"] == ticker].rename(columns={"week_start": "snapshot_date"})
             .sort_values("snapshot_date").reset_index(drop=True))
    return t

def build_momentum_agent_series(bps_horizon, lookback=BPS_MOMENTUM_LOOKBACK,
                                vol_lookback=BPS_MOMENTUM_VOL_LOOKBACK):
    """Momentum agent: no fitting, just the ticker's own trailing average
    realized return (over `lookback` periods, using only returns already
    realized as of the forecast date -- no look-ahead) as the point
    forecast, with trailing realized volatility as its uncertainty. The BPS
    weight the blend learns for this agent is unconstrained in sign, so a
    positive weight means trend-continuation actually helped and a negative
    weight means the market tended to reverse -- the heuristic doesn't
    need to guess which regime applies. For daily tickers these are
    per-pull (1-day) numbers; build_bps_training_series scales them to each
    row's DTE for the multi_day horizon."""
    rows = []
    for ticker in _bps_tickers(bps_horizon):
        t = _momentum_price_series(ticker, bps_horizon)
        if len(t) < lookback + 1:
            continue
        rets = t["price"].pct_change()
        for i in range(lookback, len(t)):
            mom = rets.iloc[i - lookback + 1:i + 1].mean()
            if pd.isna(mom):
                continue
            vol_window = rets.iloc[max(0, i - vol_lookback + 1):i + 1]
            vol = vol_window.std()
            std = float(vol) if pd.notna(vol) and vol > 1e-6 else max(float(rets.iloc[:i + 1].std()), 1e-4)
            rows.append({"ticker": ticker, "period_key": t.loc[i, "snapshot_date"],
                        "Momentum": float(mom), "Momentum_std": std})
    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["ticker", "period_key", "Momentum", "Momentum_std"])

def get_latest_momentum_forecast(ticker, bps_horizon, dte=None, lookback=BPS_MOMENTUM_LOOKBACK,
                                 vol_lookback=BPS_MOMENTUM_VOL_LOOKBACK):
    """Live version of the Momentum agent, scaled to `dte` pulls for the
    multi_day horizon (drift x dte, volatility x sqrt(dte))."""
    t = _momentum_price_series(ticker, bps_horizon)
    if len(t) < lookback + 1:
        return None, None
    rets = t["price"].pct_change()
    mom = rets.iloc[-lookback:].mean()
    if pd.isna(mom):
        return None, None
    vol_window = rets.iloc[-vol_lookback:] if len(rets) >= vol_lookback else rets
    vol = vol_window.std()
    std = float(vol) if pd.notna(vol) and vol > 1e-6 else max(float(rets.std()), 1e-4)
    if bps_horizon == "multi_day":
        h = max(int(dte or 2), 1)
        return float(mom) * h, std * float(np.sqrt(h))
    return float(mom), std

BPS_OPTIONAL_AGENT_BUILDERS = {
    "DeltaImplied": build_delta_implied_agent_series,
    "Momentum": build_momentum_agent_series,
}
BPS_OPTIONAL_AGENT_LIVE = {
    "DeltaImplied": get_latest_delta_implied_forecast,
    "Momentum": get_latest_momentum_forecast,
}

def historic_vol_scale(strikes_df, daily_df, options_df, ticker, period_key, horizon, dte):
    """Re-derives a past forecast's expected move (for prediction-log rows
    written before vol_scale was logged) from that pull's own chain, with
    the same fallbacks as predict_now."""
    snap = str(period_key)
    if horizon == "end_of_week" and not options_df.empty:
        st_ = options_df[(options_df["ticker"] == ticker) & (options_df["snapshot_type"] == "start") &
                         (options_df["week_start"].astype(str) == snap)]
        if not st_.empty:
            snap = str(st_["snapshot_date"].iloc[0])
    rows = strikes_df[(strikes_df["ticker"] == ticker) & (strikes_df["snapshot_date"].astype(str) == snap) &
                      strikes_df["role"].str.contains(_bps_role(horizon), na=False)]
    exp, _ = chain_expiry(rows, snap)
    chain = rows[rows["expiration_date"].astype(str) == str(exp)] if exp else rows
    iv, _ = resolve_iv(chain, daily_df[daily_df["ticker"] == ticker], snap)
    return expected_move(iv, dte)

def build_bps_training_series(graded_df, horizon):
    """Wide, chronologically-sorted per-(ticker, period) series with each
    agent's predicted_return AND predicted_std as columns, aligned to the
    realized outcome -- the std is what lets the particle filter draw genuine
    samples from each agent's forecast density rather than using its mean.
    Core agents (Hierarchical, GP) must both be present each period; optional
    agents (DeltaImplied, Momentum) are left-merged and may be NaN for
    periods where they have no data. Also carries outcome_date (the pull the
    row was graded on), so the filter only learns from a row once that pull
    has actually happened."""
    df = graded_df[graded_df["horizon"] == horizon]
    if df.empty:
        return pd.DataFrame()
    wide = df.pivot_table(index=["ticker", "period_key"], columns="model_name",
                          values=["predicted_return", "predicted_std"],
                          aggfunc="first")
    wide.columns = [f"{val}__{model}" for val, model in wide.columns]
    wide = wide.reset_index()
    for agent in BPS_CORE_AGENTS:
        if f"predicted_return__{agent}" not in wide.columns:
            wide[f"predicted_return__{agent}"] = np.nan
        if f"predicted_std__{agent}" not in wide.columns:
            wide[f"predicted_std__{agent}"] = np.nan
        wide[agent] = wide[f"predicted_return__{agent}"]
        wide[f"{agent}_std"] = wide[f"predicted_std__{agent}"]
    if "vol_scale" not in df.columns:
        df = df.assign(vol_scale=np.nan)
    prices = df.groupby(["ticker", "period_key"], as_index=False).agg(
        start_price=("start_price", "first"), actual_price=("actual_price", "first"),
        outcome_date=("outcome_date", "first"), dte=("dte", "first"), vol_scale=("vol_scale", "first"))
    wide = wide.merge(prices, on=["ticker", "period_key"], how="left")
    wide = wide.dropna(subset=BPS_CORE_AGENTS + ["start_price", "actual_price"])
    if wide.empty:
        return wide
    wide["actual_return"] = wide["actual_price"] / wide["start_price"] - 1
    wide["dte"] = wide["dte"].fillna(1).astype(int)
    wide["outcome_date"] = wide["outcome_date"].astype(str)

    # Core-agent std backfill: missing/zero std would make the latent-state
    # draw degenerate, so fall back to that agent's own historical spread.
    for agent in BPS_CORE_AGENTS:
        col = f"{agent}_std"
        fallback = max(float(wide[agent].std()), 1e-4)
        wide[col] = wide[col].fillna(fallback)
        wide.loc[wide[col] <= 1e-8, col] = fallback

    # Optional agents: left-merged, genuinely allowed to be NaN (missing
    # that period) -- only backfill std where the point forecast IS present.
    for agent in BPS_OPTIONAL_AGENTS:
        agent_series = BPS_OPTIONAL_AGENT_BUILDERS[agent](horizon)
        wide = wide.merge(agent_series, on=["ticker", "period_key"], how="left")
        if agent == "Momentum" and horizon == "multi_day":
            wide["Momentum"] = wide["Momentum"] * wide["dte"]
            wide["Momentum_std"] = wide["Momentum_std"] * np.sqrt(wide["dte"])
        present = wide[agent].notna()
        if present.any():
            fallback = max(float(wide.loc[present, agent].std()), 1e-4)
            needs_fallback = present & (wide[f"{agent}_std"].isna() | (wide[f"{agent}_std"] <= 1e-8))
            wide.loc[needs_fallback, f"{agent}_std"] = fallback

    # Volatility units: divide every agent's forecast, its std and the
    # outcome by that row's expected move (IV x sqrt(dte/252)), so a 1% SPY
    # miss and a 3.5% TSLA miss count the same and the synthesis' single
    # observation variance fits every ticker. The filter converts its
    # forecasts back to returns with the same per-row expected move.
    missing = wide["vol_scale"].isna()
    if missing.any():
        strikes_df, daily_df, options_df = read_table(STRIKE_CSV), read_table(DAILY_CSV), read_table(OPTIONS_CSV)
        wide.loc[missing, "vol_scale"] = [
            historic_vol_scale(strikes_df, daily_df, options_df, t, pk, horizon, d)
            for t, pk, d in zip(wide.loc[missing, "ticker"], wide.loc[missing, "period_key"], wide.loc[missing, "dte"])]
    vs = wide["vol_scale"].astype(float)
    wide["actual_return_raw"] = wide["actual_return"]
    wide["actual_return"] = wide["actual_return"] / vs
    for a in BPS_AGENTS:
        wide[a] = wide[a] / vs
        wide[f"{a}_std"] = wide[f"{a}_std"] / vs

    keep_cols = ["ticker", "period_key", "outcome_date", "dte", "start_price", "actual_price",
                 "actual_return", "actual_return_raw", "vol_scale"] + [c for a in BPS_AGENTS for c in (a, f"{a}_std")]
    return wide[keep_cols].sort_values(["period_key", "ticker"]).reset_index(drop=True)

def _systematic_resample(weights, rng):
    M = len(weights)
    positions = (rng.random() + np.arange(M)) / M
    cumsum = np.cumsum(weights)
    cumsum[-1] = 1.0
    return np.searchsorted(cumsum, positions)

def run_bps_particle_filter(training_df, n_particles=500, beta=0.98, delta=0.98,
                            m0=None, C0=None, n0=4.0, S0=None, seed=42,
                            progress_job=None, progress_label=""):
    """Rao-Blackwellized particle filter blending BPS_AGENTS' forecast
    *densities* (not just their means) into a synthesized forecast. Returns
    (history_df, final_state). history_df's 'forecast' column is the
    particle-weighted blended prediction made *before* that period's outcome
    was known -- a genuine out-of-sample sequence.

    Event-time ordering (the paper's BPS(k), Sec. 2.5: a k-step synthesis
    is calibrated on forecasts from t-k): a row is FORECAST at its own pull
    (period_key) and only LEARNED FROM at its outcome pull (outcome_date).
    With 1-pull horizons those coincide with the next row; with 2-DTE rows
    the Monday forecast isn't folded in until Wednesday, so Tuesday's
    forecast never benefits from an outcome that hadn't happened yet. An
    outcome pull on the same date as a forecast counts as known (both come
    from the same collector run).

    Discounting is per trading day, not per row: the state evolves once
    for each trading day elapsed (C / beta^k, n * delta^k), and all of a
    day's outcomes then update that same prior. Pooling 11 tickers no
    longer means 11 days of forgetting per day."""
    if training_df.empty:
        return pd.DataFrame(), None

    rng = np.random.default_rng(seed)
    k = len(BPS_AGENTS)
    M = n_particles

    m0 = np.array(m0) if m0 is not None else np.array([0.0] + [1.0 / k] * k)
    C0 = np.array(C0) if C0 is not None else np.diag([0.001] + [1.0] * k)
    if S0 is None:
        # Seed the residual variance from the first forecast's own stated
        # uncertainty (the core agents' predicted_std) -- known before any
        # outcome. Seeding it from the variance of all actual returns would
        # leak the whole sample's volatility into every early forecast.
        first = training_df.iloc[0]
        S0 = float(np.mean([first[f"{a}_std"] ** 2 for a in BPS_CORE_AGENTS]))
    S0 = max(float(S0), 1e-6)

    st = {
        "m": np.tile(m0, (M, 1)),                 # (M, k+1)
        "C": np.tile(C0, (M, 1, 1)),              # (M, k+1, k+1)
        "S": np.full(M, S0),                      # (M,)
        "n": np.full(M, float(n0)),               # (M,)
        "w": np.full(M, 1.0 / M),
    }
    rows = list(training_df.itertuples())
    T = len(rows)
    log_every = max(T // 5, 1)

    def _draw_F(row):
        agent_draws = []
        for agent in BPS_AGENTS:
            pred = getattr(row, agent)
            if pd.isna(pred):
                # Optional agent absent this period -> deterministic zero
                # contribution (no info), not a random draw (avoids
                # injecting noise for periods it simply has no data for).
                agent_draws.append(np.zeros(M))
            else:
                std = max(float(getattr(row, f"{agent}_std")), 1e-6)
                agent_draws.append(rng.normal(pred, std, size=M))
        return np.column_stack([np.ones(M)] + agent_draws)     # (M, k+1)

    def _forecast(row):
        # The state was already evolved to this date (see _advance_to), so
        # C here is the prior for today's forecasts -- no extra discounting.
        F = _draw_F(row)
        Q = np.maximum(np.einsum('mi,mi->m', F, np.einsum('mij,mj->mi', st["C"], F)) + st["S"], 1e-10)
        f_particles = np.einsum('mi,mi->m', F, st["m"])
        w = st["w"]
        forecast_report = float(np.sum(w * f_particles))
        # Full predictive std via the same law-of-total-variance split used
        # live in bps_blend_predict: "within" is each particle's own
        # predictive variance (Q, folding in parameter uncertainty via C and
        # each agent's stated forecast std via F's random draws), "between"
        # is how much the particles' point forecasts disagree.
        var_within = float(np.sum(w * Q))
        var_between = float(np.sum(w * (f_particles - forecast_report) ** 2))
        predictive_std = float(np.sqrt(max(var_within + var_between, 0.0)))
        weighted_m = np.sum(w[:, None] * st["m"], axis=0)   # the weights this forecast used
        # The filter runs in volatility units; report everything as returns.
        vs = float(getattr(row, "vol_scale", 1.0))
        actual_raw = float(getattr(row, "actual_return_raw", row.actual_return * vs))
        f_raw, sd_raw = forecast_report * vs, predictive_std * vs
        return {
            "ticker": row.ticker, "period_key": row.period_key, "outcome_date": row.outcome_date,
            "dte": row.dte, "start_price": row.start_price, "vol_scale": vs,
            "predicted_price": row.start_price * (1 + f_raw),
            "actual_price": row.actual_price,
            "forecast": f_raw, "forecast_vol_units": forecast_report, "actual": actual_raw,
            "error": actual_raw - f_raw,
            "variance": float(np.sum(w * st["S"])), "intercept": weighted_m[0],
            "predictive_std": sd_raw,
            "ci_low_price": row.start_price * (1 + f_raw - 1.645 * sd_raw),
            "ci_high_price": row.start_price * (1 + f_raw + 1.645 * sd_raw),
            "ess": float(1.0 / np.sum(w ** 2)),
            **{f"weight_{agent.lower()}": weighted_m[i + 1] for i, agent in enumerate(BPS_AGENTS)},
            **{f"{agent.lower()}_pred": getattr(row, agent) * vs for agent in BPS_AGENTS},
        }

    def _update(row):
        # Folds in one realized outcome WITHOUT discounting: every outcome
        # that lands on the same date updates the same evolved prior, so
        # 11 tickers on one day count as one day of evidence, not 11 days,
        # and the order tickers are processed in doesn't matter.
        F = _draw_F(row)
        m, C, S, n, w = st["m"], st["C"], st["S"], st["n"], st["w"]
        CF = np.einsum('mij,mj->mi', C, F)
        Q = np.maximum(np.einsum('mi,mi->m', F, CF) + S, 1e-10)
        e = row.actual_return - np.einsum('mi,mi->m', F, m)

        A = CF / Q[:, None]
        m_new = m + A * e[:, None]
        C_raw = C - np.einsum('mi,mj->mij', A, A) * Q[:, None, None]
        n_new = n + 1
        S_new = (S * n + S * (e ** 2) / Q) / n_new
        C_new = C_raw * (S_new / S)[:, None, None]

        logw = np.log(w + 1e-300) - 0.5 * np.log(2 * np.pi * Q) - 0.5 * (e ** 2) / Q
        logw -= logw.max()
        w_new = np.exp(logw)
        st.update(m=m_new, C=C_new, S=S_new, n=n_new, w=w_new / w_new.sum())

    def _maybe_resample():
        w = st["w"]
        if 1.0 / np.sum(w ** 2) < BPS_ESS_RESAMPLE_FRAC * M:
            idx = _systematic_resample(w, rng)
            st.update(m=st["m"][idx], C=st["C"][idx], S=st["S"][idx], n=st["n"][idx], w=np.full(M, 1.0 / M))

    clock = {"last": None}

    def _advance_to(date):
        """Discount once per TRADING DAY elapsed since the last event:
        C /= beta^k (state drift) and n *= delta^k (volatility memory). So
        beta = 0.98 means evidence loses 2% of its weight per trading day in
        every blend -- the daily blends step one day at a time, the weekly
        blend k=4 from Monday's forecasts to Friday's outcomes."""
        k = 1 if clock["last"] is None else trading_days_after(clock["last"], date)
        if k > 0:
            st["C"] = st["C"] / beta ** k
            st["n"] = st["n"] * delta ** k
            clock["last"] = date

    def _settle_through(date, pending):
        """Fold in every pending outcome dated on or before `date`, one
        outcome date at a time (evolve to it, update with all of that
        day's outcomes, then resample if needed)."""
        while pending and pending[0][0] <= date:
            od = pending[0][0]
            _advance_to(od)
            while pending and pending[0][0] == od:
                _, j = heapq.heappop(pending)
                _update(rows[j])
            _maybe_resample()

    records = []
    pending = []   # heap of (outcome_date, row index) awaiting their outcome
    order = sorted(range(T), key=lambda i: (str(rows[i].period_key), str(rows[i].ticker)))
    done = 0
    for forecast_date in sorted({str(rows[i].period_key) for i in order}):
        _settle_through(forecast_date, pending)   # outcomes known by this pull
        _advance_to(forecast_date)
        for i in [i for i in order if str(rows[i].period_key) == forecast_date]:
            records.append(_forecast(rows[i]))
            heapq.heappush(pending, (str(rows[i].outcome_date), i))
            done += 1
            if progress_job and done % log_every == 0:
                log_progress(progress_job, f"{progress_label}: processed {done}/{T} periods "
                                           f"({M} particles)...")
    _settle_through("9999-12-31", pending)   # every training row is graded, so fold in the rest

    history_df = pd.DataFrame(records)
    final_state = {"m_particles": st["m"], "C_particles": st["C"],
                    "S_particles": st["S"], "n_particles_state": st["n"],
                    "weights": st["w"], "n_particles": M, "beta": beta, "delta": delta,
                    "agents": BPS_AGENTS, "n_obs": T, "last_date": clock["last"],
                    "discount_per": "trading_day",
                    "units": "vol" if "vol_scale" in training_df.columns else "return",
                    "vol_scale_median": float(training_df["vol_scale"].median())
                    if "vol_scale" in training_df.columns else 1.0}
    return history_df, final_state

def bps_burn_in_status(n_obs, burn_in):
    """Background burn-in rule (the paper runs ~100 calibration steps before
    scoring anything, Sec. 3.1): nothing is excluded until a blend has at
    least burn_in + BPS_BURN_IN_MIN_SCORED graded forecasts -- until then
    every forecast is scored as usual. Past that, its first burn_in
    forecasts (made while the weights were still near their equal-weight
    starting guess) are left out of scoring; the blend still trains on
    them. Returns (active, message)."""
    burn_in = int(burn_in or 0)
    if burn_in <= 0:
        return False, "burn-in off -- every forecast scored"
    if n_obs >= burn_in + BPS_BURN_IN_MIN_SCORED:
        return True, (f"burn-in complete -- first {burn_in} of {n_obs} forecasts left out of scoring "
                      f"(still used for training)")
    return False, (f"burn-in {min(n_obs, burn_in)}/{burn_in} -- scoring all forecasts until "
                   f"{burn_in + BPS_BURN_IN_MIN_SCORED} are graded")

def bps_scored_history(bundle):
    """A trained bundle's history minus its burn-in forecasts, once the
    background burn-in rule is active (see bps_burn_in_status)."""
    hist = bundle["history"]
    active, _ = bps_burn_in_status(len(hist), bundle.get("burn_in", 0))
    return hist.iloc[int(bundle.get("burn_in", 0)):].reset_index(drop=True) if active else hist

def train_bps_blend(beta=0.98, delta=0.98, n_particles=500, burn_in=BPS_BURN_IN_DEFAULT):
    """Fits one synthesis per horizon -- 1-DTE, 2+ DTE and end-of-week --
    as the paper's BPS(k) does for each forecast horizon (Sec. 2.5), each
    from scratch over every graded forecast to date (its expanding-window
    re-analysis, Sec. 3.1). Intercept prior variance loosens for the longer
    horizons, following the paper's k > 1 settings."""
    graded = graded_predictions()
    summary = {}
    log_progress("bps", f"Starting training run ({n_particles} particles, "
                        f"beta={beta}, delta={delta}, burn-in={burn_in})...")
    k = len(BPS_AGENTS)
    for horizon in BPS_HORIZONS:
        label = HORIZON_LABELS[horizon]
        log_progress("bps", f"[{label}] building paired agent-forecast series...")
        training_df = build_bps_training_series(graded, horizon) if not graded.empty else pd.DataFrame()
        n_own, n_borrowed = len(training_df), 0
        if horizon == "multi_day" and n_own < BPS_BORROW_UNTIL and not graded.empty:
            donor = build_bps_training_series(graded, "next_day")
            if not donor.empty:
                n_borrowed = len(donor)
                training_df = (pd.concat([donor, training_df], ignore_index=True)
                               .sort_values(["period_key", "ticker"]).reset_index(drop=True))
                log_progress("bps", f"[{label}] only {n_own} graded forecasts of its own -- borrowing "
                                    f"{n_borrowed} 1-DTE forecasts (volatility units) until it has "
                                    f"{BPS_BORROW_UNTIL}.")
        if len(training_df) < 6:
            log_progress("bps", f"[{label}] only {len(training_df)} paired observations -- "
                                f"need at least 6, skipping.")
            summary[horizon] = {"status": "insufficient data", "n_obs": len(training_df)}
            continue
        log_progress("bps", f"[{label}] {len(training_df)} paired observations -- "
                            f"running particle filter...")
        t0 = time.time()
        C0 = np.diag([BPS_INTERCEPT_PRIOR_VAR[horizon]] + [1.0] * k)
        history_df, final_state = run_bps_particle_filter(
            training_df, n_particles=n_particles, beta=beta, delta=delta, C0=C0,
            progress_job="bps", progress_label=label)
        log_progress("bps", f"[{label}] particle filter done in {time.time() - t0:.2f}s.")
        joblib.dump({"final_state": final_state, "history": history_df, "burn_in": int(burn_in)},
                    _bps_state_path(horizon))
        w = np.sum(final_state["weights"][:, None] * final_state["m_particles"], axis=0)
        _, burn_msg = bps_burn_in_status(len(training_df), burn_in)
        summary[horizon] = {"status": "trained", "n_obs": len(training_df), "n_own": n_own,
                            "n_borrowed": n_borrowed,
                            "weights": {f"w_{a}": round(float(w[i + 1]), 4)
                                        for i, a in enumerate(BPS_AGENTS)},
                            "intercept": round(float(w[0]), 5), "burn_in": burn_msg}
        log_progress("bps", f"[{label}] group complete ({burn_msg}).")
    log_progress("bps", "All groups complete.")
    return summary

def load_bps_bundle(horizon):
    path = _bps_state_path(horizon)
    if not os.path.exists(path):
        return None
    return joblib.load(path)

def bps_blend_predict(state, agent_preds, seed=42, vol_scale=None):
    """agent_preds: dict of {agent_name: (predicted_return, predicted_std)}.
    Draws one fresh latent-state sample per particle from each agent's
    stated forecast density (same mechanism as training), then combines the
    particle ensemble's predictive means and variances via the law of total
    variance -- so the reported uncertainty reflects both agent disagreement/
    uncertainty and parameter (theta) uncertainty, not just the point blend.
    Uses the agent list stored in `state` (set at training time) rather than
    the current BPS_AGENTS, so bundles trained before an agent was added or
    removed still predict correctly without needing an immediate retrain.
    Blends trained in volatility units (state['units'] == 'vol') take the
    forecast's expected move as vol_scale: agent inputs are divided by it
    and the blended mean/std multiplied back, exactly as in training."""
    agents = state.get("agents", BPS_AGENTS)
    vs = 1.0
    if state.get("units") == "vol":
        vs = float(vol_scale) if vol_scale is not None and pd.notna(vol_scale) and vol_scale > 0 \
            else float(state.get("vol_scale_median", 1.0))
    m_particles, C_particles, S_particles = (state["m_particles"], state["C_particles"],
                                              state["S_particles"])
    w = state["weights"]
    M = state["n_particles"]
    rng = np.random.default_rng(seed)

    agent_draws = []
    for agent in agents:
        entry = agent_preds.get(agent)
        if entry is None or entry[0] is None or pd.isna(entry[0]):
            agent_draws.append(np.zeros(M))
            continue
        mean, std = entry
        std = max(float(std) / vs if pd.notna(std) else 0.0, 1e-6)
        agent_draws.append(rng.normal(float(mean) / vs, std, size=M))
    F = np.column_stack([np.ones(M)] + agent_draws)

    f_i = np.einsum('mi,mi->m', F, m_particles)
    # One trading day of evolution from the last fitted date to the next
    # forecast (C / beta), matching how the filter forecast in training.
    CF = np.einsum('mij,mj->mi', C_particles / state.get("beta", 1.0), F)
    Q_i = np.einsum('mi,mi->m', F, CF) + S_particles

    mean_return = float(np.sum(w * f_i))
    var_within = float(np.sum(w * Q_i))
    var_between = float(np.sum(w * (f_i - mean_return) ** 2))
    std_return = float(np.sqrt(max(var_within + var_between, 0.0)))

    weighted_m = np.sum(w[:, None] * m_particles, axis=0)
    weights_out = {a: float(weighted_m[i + 1]) for i, a in enumerate(agents)}
    mean_return, std_return = mean_return * vs, std_return * vs   # back to returns
    return {"mean_return": mean_return, "std_return": std_return,
            "intercept": float(weighted_m[0]), "weights": weights_out}

def bps_history_comparison(history_df):
    """Mean abs error (in return-percentage-points) and directional hit rate
    for the blended forecast vs. each individual agent, on the same genuinely
    out-of-sample sequence. The blended forecast's own metrics use every row
    (it always produces a value); each agent's metrics use only the periods
    where that agent actually had a forecast, since optional agents
    (DeltaImplied, Momentum) can be legitimately absent some periods --
    scoring those as misses would understate them."""
    if history_df.empty:
        return pd.DataFrame()
    rows = []
    actual_up = history_df["actual"] > 0
    abs_err = (history_df["forecast"] - history_df["actual"]).abs() * 100
    hit = ((history_df["forecast"] > 0) == actual_up).mean() * 100
    rows.append({"Model": "Blended (BPS)", "Periods": len(history_df),
                 "Mean Abs Error (pts)": round(float(abs_err.mean()), 3),
                 "Directional Hit Rate (%)": round(float(hit), 1)})
    for agent in BPS_AGENTS:
        col = f"{agent.lower()}_pred"
        if col not in history_df.columns:
            continue
        sub = history_df.dropna(subset=[col])
        if sub.empty:
            continue
        sub_abs_err = (sub[col] - sub["actual"]).abs() * 100
        sub_hit = ((sub[col] > 0) == (sub["actual"] > 0)).mean() * 100
        rows.append({"Model": agent, "Periods": len(sub),
                     "Mean Abs Error (pts)": round(float(sub_abs_err.mean()), 3),
                     "Directional Hit Rate (%)": round(float(sub_hit), 1)})
    return pd.DataFrame(rows)

def bps_investment_simulation(history_df, ticker, invest_amount=1000.0, strategy="bullish_only",
                              lookback="All"):
    """Same hypothetical-investment simulation as ticker_investment_simulation,
    but driven off the BPS blended forecast's own out-of-sample history rather
    than a single agent's graded predictions."""
    empty_stats = {"periods": 0}
    if history_df.empty or not ticker or ticker == "All":
        return pd.DataFrame(), empty_stats

    df = history_df[history_df["ticker"] == ticker].copy()
    if df.empty:
        return pd.DataFrame(), empty_stats
    df = filter_recent_periods(df, lookback)
    if df.empty:
        return pd.DataFrame(), empty_stats
    df = df.sort_values("period_key").reset_index(drop=True)

    df["invested"] = True if strategy == "every_period" else df["forecast"] > 0
    df["dollar_pl"] = np.where(df["invested"], invest_amount * df["actual"], 0.0)
    df["period_multiplier"] = np.where(df["invested"], 1 + df["actual"], 1.0)
    df["strategy_value"] = invest_amount * df["period_multiplier"].cumprod()
    df["buy_hold_value"] = invest_amount * (1 + df["actual"]).cumprod()

    invested_rows = df[df["invested"]]
    n_periods = len(df)
    n_invested = len(invested_rows)
    total_pl = float(invested_rows["dollar_pl"].sum())
    win_rate = float((invested_rows["actual"] > 0).mean() * 100) if n_invested else np.nan
    avg_return = float(invested_rows["actual"].mean() * 100) if n_invested else np.nan
    final_strategy_value = float(df["strategy_value"].iloc[-1])
    final_hold_value = float(df["buy_hold_value"].iloc[-1])

    stats = {
        "periods": n_periods,
        "periods_invested": n_invested,
        "total_dollar_pl": total_pl,
        "win_rate": win_rate,
        "avg_return_pct": avg_return,
        "final_strategy_value": final_strategy_value,
        "final_hold_value": final_hold_value,
        "strategy_total_return_pct": (final_strategy_value / invest_amount - 1) * 100,
        "hold_total_return_pct": (final_hold_value / invest_amount - 1) * 100,
        "invest_amount": invest_amount,
        "ticker": ticker,
    }
    return df, stats

BPS_MODEL_NAME = "Blended (BPS)"
MODEL_COLORS = {"Hierarchical": "#C97B5A", "GP": "#8FA888", BPS_MODEL_NAME: "#D9B156"}

def graded_bps_predictions():
    """The BPS blend's own graded track record, reshaped to match
    graded_predictions() (model_name = 'Blended (BPS)') so the Performance
    tab can rank it right alongside Hierarchical and GP. Comes from each
    horizon's trained bundle history -- the particle filter's one-step-ahead
    forecasts, each made before that period's outcome was folded in -- so it
    refreshes whenever 'Train Blend Weights' is re-run. Bundles trained
    before predictive_std/CI logging was added still show up here, just
    with NaN std/CI (calibration then treats them as point forecasts).
    Burn-in forecasts drop out once that blend's burn-in rule is active."""
    frames = []
    for horizon in BPS_HORIZONS:
        bundle = load_bps_bundle(horizon)
        if bundle is None or bundle.get("history") is None or bundle["history"].empty:
            continue
        h = bps_scored_history(bundle)
        frames.append(pd.DataFrame({
            "model_name": BPS_MODEL_NAME, "ticker": h["ticker"], "horizon": horizon,
            "period_key": h["period_key"], "start_price": h["start_price"],
            "predicted_price": h["predicted_price"], "predicted_return": h["forecast"],
            "predicted_std": h.get("predictive_std", np.nan),
            "ci_low_price": h.get("ci_low_price", np.nan),
            "ci_high_price": h.get("ci_high_price", np.nan),
            "actual_price": h["actual_price"],
            "dte": h.get("dte", 1), "outcome_date": h.get("outcome_date", np.nan),
        }))
    if not frames:
        return pd.DataFrame()
    return _add_grading_columns(pd.concat(frames, ignore_index=True))

def graded_predictions_with_bps():
    """graded_predictions() plus the BPS blend's graded history."""
    frames = [f for f in (graded_predictions(), graded_bps_predictions()) if not f.empty]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values(["ticker", "model_name", "period_key"])


# ---------------------------------------------------------
# 7d. IRON CONDOR BACKTEST -- selling premium against the predicted 90% CI
# ---------------------------------------------------------
# Idea: a next-day prediction gives a 90% CI [ci_low_price, ci_high_price]
# for tomorrow's close, made off the ~10am "aligned" (next-trading-day
# expiration) options snapshot. This asks: what if, at that same snapshot,
# we'd sold an iron condor with the short strikes placed just outside that
# CI -- so the position keeps its full credit if the model's 90% band is
# right -- and long strikes one listed strike further out for defined risk?
# Only options that actually expire the next trading day are used (the
# "aligned" role), since that's the horizon the CI covers and matches how
# next-day predictions are made and graded elsewhere in this app.
#
# Scope/assumptions (flag if you want these changed):
#   - Model choice includes the BPS blend: run_bps_particle_filter now also
#     records each period's full one-step-ahead predictive std (same
#     law-of-total-variance split used live in bps_blend_predict --
#     within-particle variance + between-particle disagreement) and the
#     90% CI it implies, so the backtest and live condor use the exact same
#     methodology as the "90% CI" column on the Model Blending tab. Bundles
#     trained before this change won't have these columns -- retrain via
#     "Train Blend Weights" on that tab to pick up Blended (BPS) here.
#   - Long legs sit exactly IC_PROTECTION_WIDTH listed strikes beyond the
#     short legs (defined risk, not a fixed dollar width) -- widen/narrow
#     via IC_PROTECTION_WIDTH.
#   - Premiums use the bid/ask midpoint (falling back to last_price), no
#     fees/slippage/assignment risk, and one contract (100 shares) per leg.
#   - Two option lengths ("tenors"): 'daily' sells the next-trading-day
#     ('aligned') chain against the next-day CI of the daily-target tickers;
#     'weekly' sells the end-of-week ('weekly') chain against the end-of-week
#     CI of the weekly-target tickers. Same leg-selection/pricing math for
#     both -- only the chain, the CI horizon, and the grading price differ.
IC_TENORS = {
    "daily": {"label": "Daily (nearest expiry, 1-2 DTE)", "short": "Daily",
              "horizons": ["next_day", "multi_day"], "role": "aligned"},
    "weekly": {"label": "Weekly (end-of-week expiry)", "short": "Weekly",
               "horizons": ["end_of_week"], "role": "weekly"},
}
IC_TENOR_FILTER_OPTIONS = [("All", "Daily + Weekly")] + [(k, v["label"]) for k, v in IC_TENORS.items()]

def _ic_tenors(selection):
    """'All'/None -> every tenor, otherwise just the one selected."""
    return list(IC_TENORS) if selection in (None, "All") else [selection]

def _ic_tenor_tickers(selection):
    tickers = set()
    for tenor in _ic_tenors(selection):
        tickers |= DAILY_TICKERS if tenor == "daily" else (set(TICKERS) - DAILY_TICKERS)
    return sorted(tickers)

IC_PROTECTION_WIDTH = 1          # long leg = this many listed strikes past the short leg
IC_MODEL_OPTIONS = ["Hierarchical", "GP", "Blended (BPS)"]   # every model that has ever been traded / logged
# Condors are traded on the BPS blend only. Hierarchical and GP still run
# (the blend is built from their forecasts) and their past trades stay in
# the log, but the Trade picker no longer offers them.
IC_TRADE_MODEL = "Blended (BPS)"
IC_PRICE_SOURCES = [("synced", "Synced snapshot (GitHub collector)"),
                    ("yahoo_live", "Yahoo Finance (live)")]
IC_STRATEGY_OPTIONS = [("expected_value", "Best Expected Value (forecast-weighted P&L)"),
                       ("reward_risk", "Best Reward/Risk (net credit ÷ max loss)"),
                       ("net_credit", "Most Profitable (highest net credit)"),
                       ("confidence", "Most Confident (return ÷ uncertainty)")]

def _mid_premium(row):
    """Bid/ask midpoint when it's a real, uncrossed quote; else last_price."""
    bid, ask = row.get("bid"), row.get("ask")
    if pd.notna(bid) and pd.notna(ask) and ask >= bid > 0:
        return (bid + ask) / 2
    lp = row.get("last_price")
    return float(lp) if pd.notna(lp) else np.nan

def _nearest_strike_row(chain, target_price, side):
    """chain: one option_type/expiration, sorted by strike ascending. Finds
    the strike just outside target_price on the OTM side for that leg."""
    if chain.empty:
        return None
    if side == "put":   # short put strike: highest strike <= target (CI low)
        cand = chain[chain["strike"] <= target_price]
        return cand.iloc[-1] if not cand.empty else None
    else:                # short call strike: lowest strike >= target (CI high)
        cand = chain[chain["strike"] >= target_price]
        return cand.iloc[0] if not cand.empty else None

FILL_FRACTION_PRIOR = 0.5       # start: fills land halfway from mid to natural
FILL_FRACTION_PRIOR_N = 3       # the prior counts as this many of your own fills
FILL_FRACTION_BOUNDS = (0.0, 1.5)

def _leg_quote(row):
    """(bid, ask) when the leg has a real two-sided quote (ask >= bid >= 0,
    ask > 0), else (nan, nan)."""
    bid, ask = row.get("bid"), row.get("ask")
    if pd.notna(bid) and pd.notna(ask) and ask > 0 and ask >= bid >= 0:
        return float(bid), float(ask)
    return np.nan, np.nan

def _condor_from_chain(puts, calls, ci_low, ci_high, fill_fraction=FILL_FRACTION_PRIOR):
    """Shared leg-selection + pricing, given ANY source's puts/calls chain
    (each needs 'strike' plus 'bid'/'ask' and/or 'last_price', sorted
    ascending by strike) and a 90% CI. Used by both the synced-snapshot and
    Yahoo-live condor builders below so the two sources go through identical
    strike/credit/risk math. Returns None if the chain can't support a full
    condor (too few strikes, missing quotes).

    The credit you'd actually collect is less than the midpoint: you sell the
    shorts nearer the bid and buy the wings nearer the ask. So net_credit is
    an estimated fill, mid - fill_fraction x (mid - natural), where natural
    = short bids - wing asks; max loss and breakevens follow from it. When a
    leg has no two-sided quote, natural can't be known and the mid (with
    any last-price fallback) is used as is, flagged in quote_flag."""
    if pd.isna(ci_low) or pd.isna(ci_high):
        return None
    if len(puts) < IC_PROTECTION_WIDTH + 1 or len(calls) < IC_PROTECTION_WIDTH + 1:
        return None

    short_put = _nearest_strike_row(puts, ci_low, "put")
    short_call = _nearest_strike_row(calls, ci_high, "call")
    if short_put is None or short_call is None:
        return None

    put_strikes, call_strikes = puts["strike"].tolist(), calls["strike"].tolist()
    sp_idx = put_strikes.index(short_put["strike"])
    sc_idx = call_strikes.index(short_call["strike"])
    lp_idx = sp_idx - IC_PROTECTION_WIDTH
    lc_idx = sc_idx + IC_PROTECTION_WIDTH
    if lp_idx < 0 or lc_idx >= len(call_strikes):
        return None
    long_put, long_call = puts.iloc[lp_idx], calls.iloc[lc_idx]

    leg_rows = {"Short Put": (short_put, "short"), "Long Put": (long_put, "long"),
                "Short Call": (short_call, "short"), "Long Call": (long_call, "long")}
    premiums = {name: _mid_premium(row) for name, (row, _) in leg_rows.items()}
    if any(pd.isna(p) for p in premiums.values()):
        return None

    mid_credit = (premiums["Short Put"] + premiums["Short Call"]
                  - premiums["Long Put"] - premiums["Long Call"])
    quotes = {name: _leg_quote(row) for name, (row, _) in leg_rows.items()}
    stale = [name for name, (b, a) in quotes.items() if pd.isna(a)]
    if stale:
        natural, net_credit = np.nan, mid_credit
    else:
        natural = (quotes["Short Put"][0] + quotes["Short Call"][0]
                   - quotes["Long Put"][1] - quotes["Long Call"][1])
        net_credit = mid_credit - float(fill_fraction) * (mid_credit - natural)
    put_width = float(short_put["strike"] - long_put["strike"])
    call_width = float(long_call["strike"] - short_call["strike"])

    legs = {name: {"strike": float(row["strike"]), "position": pos, "premium": float(premiums[name])}
            for name, (row, pos) in leg_rows.items()}
    return {
        "ci_low": float(ci_low), "ci_high": float(ci_high), "legs": legs,
        "net_credit": float(net_credit), "put_width": put_width, "call_width": call_width,
        "mid_credit": float(mid_credit), "natural_credit": float(natural), "fill_fraction": float(fill_fraction),
        "quote_flag": ("no live quote: " + ", ".join(stale)) if stale else "",
        "max_loss": float(max(put_width, call_width) - net_credit),
        "lower_breakeven": float(short_put["strike"] - net_credit),
        "upper_breakeven": float(short_call["strike"] + net_credit),
    }

IC_EXCLUDED_TICKERS = {"VIX"}   # VIX options settle on a special Wednesday-morning quote (SOQ), not a close
IC_DTE_FILTER_OPTIONS = [("All", "All DTE"), ("1", "1 DTE"), ("2", "2 DTE"), ("3+", "3+ DTE")]

def _dte_matches(dte, selection):
    if selection in (None, "All") or pd.isna(dte):
        return True
    return int(dte) >= 3 if selection == "3+" else int(dte) == int(selection)

def _synced_chain(strikes_df, ticker, snapshot_date, tenor):
    """That pull's nearest expiration in the tenor's role ('aligned' for
    daily, 'weekly' for weekly) FROM THE SYNCED CSV SNAPSHOT -- the chain
    the forecast itself was made from. None if the pull has no such chain."""
    t = strikes_df[(strikes_df["ticker"] == ticker) & (strikes_df["snapshot_date"] == snapshot_date) &
                    (strikes_df["role"].str.contains(IC_TENORS[tenor]["role"], na=False))]
    if t.empty:
        return None
    exp = sorted(t["expiration_date"].astype(str).unique())[0]
    t = t[t["expiration_date"].astype(str) == exp]
    puts = t[t["option_type"] == "put"].dropna(subset=["strike"]).sort_values("strike").reset_index(drop=True)
    calls = t[t["option_type"] == "call"].dropna(subset=["strike"]).sort_values("strike").reset_index(drop=True)
    return {"expiration": exp, "calls": calls, "puts": puts, "spot": None, "exdiv_date": None}

def _end_of_week_str(from_date=None):
    """The last trading day of from_date's week (the following week's if
    from_date is a weekend) -- the standard weekly expiration: Friday, or
    Thursday when Friday is an NYSE holiday."""
    d = _to_date(from_date or datetime.datetime.now(ET).date())
    if d.weekday() >= 5:
        d += datetime.timedelta(days=7 - d.weekday())
    fri = d + datetime.timedelta(days=4 - d.weekday())
    while not is_trading_day(fri) and fri > d:
        fri -= datetime.timedelta(days=1)
    return fri.isoformat()

def _ic_target_expiration(tenor, from_date=None):
    return _end_of_week_str(from_date) if tenor == "weekly" else _next_trading_day_str(from_date)

def _next_trading_day_str(from_date=None):
    """Next NYSE trading day after from_date (default: today, ET)."""
    return next_trading_day(from_date or datetime.datetime.now(ET).date()).isoformat()

def _yf_calendar(tk):
    """Yahoo's upcoming-events calendar for a yfinance Ticker as a dict
    ({} on any failure)."""
    try:
        cal = tk.calendar
        return cal if isinstance(cal, dict) else {}
    except Exception:
        return {}

def _yf_upcoming_exdiv(tk, cal=None):
    """Next ex-dividend date Yahoo lists for a yfinance Ticker, or None."""
    cal = _yf_calendar(tk) if cal is None else cal
    try:
        d = cal.get("Ex-Dividend Date")
        return _to_date(d).isoformat() if d else None
    except Exception:
        return None

def _yf_upcoming_earnings(tk, cal=None):
    """Earnings dates Yahoo lists for a yfinance Ticker (ISO strings; often
    a single date, sometimes a two-date window when it isn't confirmed)."""
    cal = _yf_calendar(tk) if cal is None else cal
    d = cal.get("Earnings Date")
    if d is None:
        return []
    out = []
    for x in (d if isinstance(d, (list, tuple)) else [d]):
        try:
            out.append(_to_date(x).isoformat())
        except Exception:
            pass
    return sorted(set(out))

def _earnings_in_window(dates, trade_date, expiration):
    """The first listed earnings date with trade_date <= date <= expiration,
    or None. Yahoo doesn't say whether it's before the open or after the
    close, so the trade day and expiration day both count: a report after
    the close on trade day, or before the open on expiration day, lands
    inside the condor's life."""
    trade_date, expiration = str(trade_date)[:10], str(expiration)[:10]
    hits = [d for d in (dates or []) if trade_date <= d <= expiration]
    return hits[0] if hits else None

YF_RETRY_DELAYS = (2, 5)   # seconds to wait before each retry after a Yahoo rate limit
LIVE_CHAIN_ERRORS = {}      # ticker -> why its last live-chain fetch came back empty

def _is_rate_limit(err):
    msg = f"{type(err).__name__} {err}".lower()
    return any(k in msg for k in ("ratelimit", "rate limit", "too many requests", "429"))

def fetch_live_chain_yf(ticker, target_expiration=None, prefer_on_or_before=False):
    """Live option chain straight from Yahoo Finance via yfinance -- no
    historical capability, 'live' only. Yahoo's chain has strike/bid/ask/
    last/volume/open interest but NO greeks, which is fine here since condor
    leg selection is driven by the CI price level, not delta. Picks the
    listed expiration matching target_expiration (defaults to the next
    trading day) if one exists, else the nearest listed expiration on or
    after it. With prefer_on_or_before (weekly condors), a missing target
    first falls back to the last expiration between today and the target
    rather than jumping a week out. Also returns the live underlying price
    (spot) and Yahoo's next ex-dividend date.

    Yahoo's endpoint is unofficial and throttles bursts: one Trade click is
    ~30 tickers x 4-5 calls, and the weekly tenor is fetched after the
    daily one, so weekly is the batch that hits the limit. Rate-limit
    errors are retried after YF_RETRY_DELAYS; any other failure is final.
    Returns None on failure, with the reason in LIVE_CHAIN_ERRORS[ticker]
    for the Trade status line."""
    import yfinance as yf
    target_expiration = target_expiration or _next_trading_day_str()
    today = datetime.datetime.now(ET).date().isoformat()
    LIVE_CHAIN_ERRORS.pop(ticker, None)
    for wait in (0,) + YF_RETRY_DELAYS:
        if wait:
            time.sleep(wait)
        try:
            tk = yf.Ticker(YF_CHAIN_SYMBOL.get(ticker, ticker))
            available = list(tk.options)
            if not available:
                LIVE_CHAIN_ERRORS[ticker] = "Yahoo listed no expirations"
                return None
            earlier = [d for d in available if today <= d < target_expiration] if prefer_on_or_before else []
            if target_expiration in available:
                exp, exact = target_expiration, True
            elif earlier:
                exp, exact = earlier[-1], False
            else:
                later = [d for d in available if d >= target_expiration]
                exp, exact = (later[0], False) if later else (available[-1], False)
            chain = tk.option_chain(exp)
            cols = {"lastPrice": "last_price", "impliedVolatility": "implied_volatility"}
            calls = (chain.calls[[c for c in ["strike", "bid", "ask", "lastPrice", "impliedVolatility"]
                                  if c in chain.calls.columns]]
                     .rename(columns=cols).dropna(subset=["strike"]).sort_values("strike").reset_index(drop=True))
            puts = (chain.puts[[c for c in ["strike", "bid", "ask", "lastPrice", "impliedVolatility"]
                                if c in chain.puts.columns]]
                    .rename(columns=cols).dropna(subset=["strike"]).sort_values("strike").reset_index(drop=True))
            try:
                spot = float(tk.fast_info["last_price"])
            except Exception:
                hist = tk.history(period="1d")
                spot = float(hist["Close"].iloc[-1]) if not hist.empty else None
        except Exception as err:
            if _is_rate_limit(err):
                LIVE_CHAIN_ERRORS[ticker] = "Yahoo rate limit"
                continue
            LIVE_CHAIN_ERRORS[ticker] = f"Yahoo error ({type(err).__name__})"
            return None
        cal = _yf_calendar(tk)
        return {"expiration": exp, "exact_match": exact, "calls": calls, "puts": puts,
                "spot": spot, "exdiv_date": _yf_upcoming_exdiv(tk, cal),
                "earnings_dates": _yf_upcoming_earnings(tk, cal)}
    return None

IC_COVERAGE_LEVELS = [0.90, 0.80, 0.70]   # where the short strikes sit; the others are logged as shadows
IC_COVERAGE_DEFAULT = 0.90
Z90 = float(norm.ppf(0.95))

IC_COVERAGE_BEST_EV = "best_ev"   # per ticker, the level with the highest expected value
IC_COVERAGE_OPTIONS = ([(IC_COVERAGE_BEST_EV, "Best expected value (per ticker)")] +
                       [(c, f"{round(c * 100)}% range") for c in IC_COVERAGE_LEVELS])

# What the condor-structure table shows: what was traded, every level, or one level.
IC_COVERAGE_VIEWS = ([("traded", "Traded"), ("all", "All levels")] +
                     [(str(c), f"{round(c * 100)}%") for c in IC_COVERAGE_LEVELS])

def condor_expected_value(condor, mid, sd, df=None):
    """Expected P&L ($ per contract) of a condor over the forecast's price
    distribution at expiry -- Normal(mid, sd), the same distribution whose
    90% range is the (time-scaled) forecast range -- plus the probability
    of keeping the full credit (close between the short strikes) and of the
    maximum loss (close beyond a long strike). Unlike credit x P(win) -
    max loss x P(lose), this counts the partial losses between a short and
    its long strike and the gap between the forecast range and the
    strikes actually listed. With `df`, the distribution is a Student-t
    (location mid, scale sd) -- the range calibration's predictive, whose
    fatter tails carry the uncertainty about the width multiplier."""
    if not (np.isfinite(mid) and np.isfinite(sd)) or sd <= 0:
        return np.nan, np.nan, np.nan
    from scipy.stats import t as student_t
    z = np.linspace(-12, 12, 2401)
    w = norm.pdf(z) if df is None else student_t.pdf(z, df)
    w = w / w.sum()
    S = mid + sd * z
    legs = condor["legs"]
    sp, lp = legs["Short Put"]["strike"], legs["Long Put"]["strike"]
    sc, lc = legs["Short Call"]["strike"], legs["Long Call"]["strike"]
    pnl = (condor["net_credit"] - np.maximum(sp - S, 0) + np.maximum(lp - S, 0)
           - np.maximum(S - sc, 0) + np.maximum(S - lc, 0)) * 100
    return (float(np.sum(w * pnl)), float(np.sum(w[(S >= sp) & (S <= sc)])),
            float(np.sum(w[(S <= lp) | (S >= lc)])))

def _ev_score(c):
    v = c.get("expected_value")
    return float(v) if v is not None and pd.notna(v) and c.get("max_loss", 0) > 0 else float("-inf")

def _parse_coverage(value):
    """Dropdown value -> IC_COVERAGE_BEST_EV or a float level."""
    if value in (None, "", IC_COVERAGE_BEST_EV):
        return IC_COVERAGE_BEST_EV
    return float(value)

def coverage_z(coverage):
    """Two-sided normal multiplier for a central `coverage` range (0.9 -> 1.645)."""
    return float(norm.ppf(0.5 + float(coverage) / 2))

def coverage_label(coverage):
    return f"{round(float(coverage) * 100):.0f}%"

def scaled_condor_range(pred, spot, trade_ts, expiration, scale=True, coverage=IC_COVERAGE_DEFAULT,
                        share=None, calibration=1.0):
    """The range the short strikes are placed against.

    The forecast's 90% range covers its own window: pull to pull, `dte`
    trading days (forecast period_key -> target_date), which holds `dte`
    sessions and `dte` overnight gaps. The condor is exposed from the
    moment it's priced until the 4:00pm close on its expiration -- usually
    the same overnight gaps but more session time (a 1-DTE condor traded at
    10am: 1 overnight + 1.92 sessions, vs the forecast's 1 + 1). With
    scale=True the range is re-centred on the price at trade time and its
    half-width multiplied by sqrt(condor variance / forecast variance),
    each measured in variance_days with the ticker's own overnight share --
    so the overnight moves are fully counted in both windows and only the
    extra session time widens the range. The forecast's drift is stretched
    the same way. Finally the half-width is resized from 90% to `coverage`
    (e.g. 80% -> x 1.282 / 1.645) and multiplied by calibration_multiplier
    (`calibration`, coverage): 1.0 when off, else the Student-t predictive
    width learned from settled trades (range_calibration_table).
    Returns (ci_low, ci_high, factor) --
    factor is the time scaling alone (1.0 = scaling off or no usable
    window)."""
    lo, hi = float(pred["ci_low_price"]), float(pred["ci_high_price"])
    S = float(pred["start_price"])
    resize = coverage_z(coverage) / Z90 * calibration_multiplier(calibration, coverage)
    if pd.isna(lo) or pd.isna(hi) or S <= 0:
        return lo, hi, 1.0
    h_f = float(pred.get("dte") or 1)
    factor, P = 1.0, S
    if scale:
        share = overnight_share(pred.get("ticker")) if share is None else share
        h_c = trading_time_to_close(trade_ts, expiration)
        var_f = variance_days(h_f, h_f, share)
        var_c = variance_days(h_c, overnights_to_close(trade_ts, expiration), share)
        if h_c > 0 and var_f > 0 and var_c > 0:
            factor = float(np.sqrt(var_c / var_f))
            P = float(spot) if spot and spot > 0 else S
            drift = ((lo + hi) / 2 / S - 1) * var_c / var_f
            half = (hi - lo) / 2 / S * factor * resize
            return P * (1 + drift - half), P * (1 + drift + half), factor
    mid, half = (lo + hi) / 2, (hi - lo) / 2 * resize
    return mid - half, mid + half, factor

# ---------------------------------------------------------
# 7d-2. BASELINE CONDORS -- does the model add anything?
# ---------------------------------------------------------
# Selling iron condors earns the variance risk premium (options usually
# price in more movement than actually happens) with or without a
# forecast. So every traded condor is logged alongside two model-free
# comparison condors on the SAME chain, at the SAME moment, with the same
# one-strike-wide wings:
#   - market range: shorts just outside spot x exp(+-1.645 x IV x sqrt(T)),
#     the options market's own 90% range (ATM implied vol, T = trading time
#     from trade to the 4pm expiry close, in years of 252 trading days);
#   - 10-delta: shorts at the nearest strikes with |delta| <= 0.10
#     (Black-Scholes delta from each strike's own implied vol).
# The Track Record then compares model vs. baseline P&L trade for trade.
# Baselines never appear in today's structure, rankings or totals.
BASELINE_KINDS = {"market_range": "Baseline: market range", "delta10": "Baseline: 10-delta"}
BASELINE_DELTA = 0.10
BASELINE_RISK_FREE = 0.045

def is_baseline(model_name):
    """True for every comparison row -- the model-free baselines and the
    model's own coverage shadows. They're logged and settled like real
    trades but kept out of today's structure, rankings and totals."""
    return isinstance(model_name, str) and (model_name.startswith("Baseline:") or
                                            model_name.startswith("Coverage "))

def _coverage_model_name(coverage, model_name):
    return f"Coverage {coverage_label(coverage)} · {model_name}"

def _baseline_model_name(kind, model_name):
    return f"{BASELINE_KINDS[kind]} · {model_name}"

def _usable_iv(rows):
    """Implied vols with Yahoo's placeholder values (<= 1%) removed."""
    if "implied_volatility" not in rows.columns:
        return pd.Series(dtype=float)
    iv = pd.to_numeric(rows["implied_volatility"], errors="coerce")
    return iv.where(iv > 0.01)

def _atm_iv(chain, spot):
    rows = pd.concat([chain["calls"], chain["puts"]], ignore_index=True)
    rows = rows.assign(iv=_usable_iv(rows)).dropna(subset=["iv", "strike"])
    if rows.empty:
        return np.nan
    nearest = rows.loc[(rows["strike"] - spot).abs().idxmin(), "strike"]
    return float(rows.loc[rows["strike"] == nearest, "iv"].mean())

def _bs_delta(spot, strike, iv, T, call):
    d1 = (np.log(spot / strike) + (BASELINE_RISK_FREE + iv ** 2 / 2) * T) / (iv * np.sqrt(T))
    return norm.cdf(d1) if call else norm.cdf(d1) - 1

def build_baseline_condors(chain, spot, trade_ts, expiration, share=OVERNIGHT_DEFAULT,
                           fill_fraction=FILL_FRACTION_PRIOR):
    """{kind: condor} for the model-free comparison condors (see section
    notes). A kind is missing when the chain can't support it -- no usable
    implied vol, or (common for the synced chain, which only has ~2 strikes
    each side) no strike far enough out."""
    out = {}
    # IV is quoted per trading day of variance (overnight gap + session), so
    # T counts the window in those units -- the same clock as the range scaling.
    T = variance_days(trading_time_to_close(trade_ts, expiration),
                      overnights_to_close(trade_ts, expiration), share) / TRADING_DAYS_PER_YEAR
    iv = _atm_iv(chain, spot)
    if T <= 0 or pd.isna(iv) or not spot:
        return out
    half = 1.645 * iv * np.sqrt(T)
    lo, hi = spot * np.exp(-half), spot * np.exp(half)
    c = _condor_from_chain(chain["puts"], chain["calls"], lo, hi, fill_fraction)
    if c is not None:
        out["market_range"] = c
    calls, puts = chain["calls"].copy(), chain["puts"].copy()
    calls["d"] = [_bs_delta(spot, k, v if pd.notna(v) else iv, T, True)
                  for k, v in zip(calls["strike"], _usable_iv(calls).reindex(calls.index))]
    puts["d"] = [_bs_delta(spot, k, v if pd.notna(v) else iv, T, False)
                 for k, v in zip(puts["strike"], _usable_iv(puts).reindex(puts.index))]
    sc = calls.loc[(calls["d"] <= BASELINE_DELTA) & (calls["strike"] > spot), "strike"]
    sp = puts.loc[(puts["d"] >= -BASELINE_DELTA) & (puts["strike"] < spot), "strike"]
    if not sc.empty and not sp.empty:
        c = _condor_from_chain(chain["puts"], chain["calls"], float(sp.max()), float(sc.min()), fill_fraction)
        if c is not None:
            out["delta10"] = c
    return out

def baseline_comparison(graded, model_filter="All"):
    """Trade-for-trade comparison of each model's condors with the baseline
    condors logged at the same moment on the same chain. Returns
    (table_df, curves) where curves[label] is a (period, cumulative model
    minus baseline P&L) frame."""
    if graded.empty:
        return pd.DataFrame(), {}
    g = graded.copy()
    base_mask = g["model_name"].map(is_baseline)
    models, bases = g[~base_mask], g[base_mask]
    if model_filter not in (None, "All"):
        models = models[models["model_name"] == model_filter]
    if models.empty or bases.empty:
        return pd.DataFrame(), {}
    keys = ["ticker", "period_key", "source", "tenor"]
    rows, curves = [], {}
    for kind, label in BASELINE_KINDS.items():
        b = bases[bases["model_name"].str.startswith(label)].rename(columns={"baseline_for": "model_name_b"})
        m = models.merge(b[keys + ["model_name_b", "pnl", "net_credit", "max_loss", "kept_full_credit"]],
                         left_on=keys + ["model_name"], right_on=keys + ["model_name_b"],
                         suffixes=("", "_base"))
        if m.empty:
            continue
        m = m.sort_values(["period_key", "ticker"])
        diff = m["pnl"] - m["pnl_base"]
        rows.append({
            "Compared with": label.replace("Baseline: ", ""), "Trades": len(m),
            "Model P&L": f"${m['pnl'].sum():+,.2f}", "Baseline P&L": f"${m['pnl_base'].sum():+,.2f}",
            "Model − Baseline": f"${diff.sum():+,.2f}",
            "Model Win %": f"{(m['pnl'] > 0).mean() * 100:.0f}%",
            "Baseline Win %": f"{(m['pnl_base'] > 0).mean() * 100:.0f}%",
            "Model Avg Credit": f"${m['net_credit'].mean() * 100:,.2f}",
            "Baseline Avg Credit": f"${m['net_credit_base'].mean() * 100:,.2f}",
        })
        curves[label] = pd.DataFrame({"x": m["period_key"].astype(str) + " · " + m["ticker"],
                                      "edge": diff.cumsum().values})
    return pd.DataFrame(rows), curves

def _exdiv_in_window(ticker, trade_date, expiration, upcoming=None, closes=None):
    """An ex-dividend date with trade_date < ex-date <= expiration, from
    Yahoo's upcoming date (at trade time) or the dividend actions in the
    settlement-close history (after the fact). None if neither has one --
    short ITM calls are at early-assignment risk the day before an ex-date."""
    trade_date, expiration = str(trade_date)[:10], str(expiration)[:10]
    if upcoming and trade_date < upcoming <= expiration:
        return upcoming
    if closes is not None and not closes.empty:
        divs = closes[(closes["ticker"] == ticker) & (closes["dividend"] > 0) &
                      (closes["date"] > trade_date) & (closes["date"] <= expiration)]
        if not divs.empty:
            return str(divs["date"].iloc[0])
    return None

def iron_condor_payoff(condor, actual_price):
    """Dollar P&L for one contract (x100 shares) at expiration."""
    legs = condor["legs"]
    sp, lp = legs["Short Put"]["strike"], legs["Long Put"]["strike"]
    sc, lc = legs["Short Call"]["strike"], legs["Long Call"]["strike"]
    pnl_per_share = (condor["net_credit"]
                     - max(sp - actual_price, 0) + max(lp - actual_price, 0)
                     - max(actual_price - sc, 0) + max(actual_price - lc, 0))
    return pnl_per_share * 100

def build_condor_payoff_figure(condor):
    """Classic options payoff diagram: P&L (y) vs. underlying price at
    expiration (x), for ONE condor -- how the structure itself behaves, not
    a forecast of where price will land. Shades the profit/loss regions and
    marks each strike + both breakevens."""
    legs = condor["legs"]
    sp, lp = legs["Short Put"]["strike"], legs["Long Put"]["strike"]
    sc, lc = legs["Short Call"]["strike"], legs["Long Call"]["strike"]

    pad = max(sp - lp, lc - sc, 1.0) * 0.75
    prices = np.linspace(lp - pad, lc + pad, 300)
    pnl = np.array([iron_condor_payoff(condor, p) for p in prices])
    profit_part = np.where(pnl >= 0, pnl, 0)
    loss_part = np.where(pnl < 0, pnl, 0)

    fig = go.Figure()
    fig.add_scatter(x=prices, y=profit_part, mode="lines", line=dict(width=0), fill="tozeroy",
                    fillcolor="rgba(143,168,136,0.35)", hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=prices, y=loss_part, mode="lines", line=dict(width=0), fill="tozeroy",
                    fillcolor="rgba(197,110,94,0.30)", hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=prices, y=pnl, mode="lines", line=dict(color="#5A4636", width=2.5),
                    name="P&L at expiration", showlegend=False,
                    hovertemplate="Price: $%{x:.2f}<br>P&L: $%{y:,.2f}<extra></extra>")

    for x0, label, color in [(lp, "Long Put", "#6E8868"), (sp, "Short Put", "#C97B5A"),
                             (sc, "Short Call", "#C97B5A"), (lc, "Long Call", "#6E8868")]:
        fig.add_vline(x=x0, line_dash="dot", line_color=color, line_width=1,
                      annotation_text=label, annotation_font_size=9, annotation_position="top")
    for x0 in (condor["lower_breakeven"], condor["upper_breakeven"]):
        fig.add_vline(x=x0, line_dash="dash", line_color="#A0917F", line_width=1.3,
                      annotation_text="Breakeven", annotation_font_size=9, annotation_position="bottom")
    fig.add_hline(y=0, line_color="#3C2E26", line_width=1)

    max_profit = condor["net_credit"] * 100
    max_loss = condor["max_loss"] * 100
    fig.update_layout(
        title=f"{condor['ticker']} ({IC_TENORS[condor.get('tenor', 'daily')]['short'].lower()}) — "
              f"payoff at expiration ({condor['expiration_date']}) · "
              f"max profit ${max_profit:,.2f} · max loss ${max_loss:,.2f}",
        xaxis_title="Stock price at expiration ($)", yaxis_title="P&L ($)",
        template=PLOTLY_TEMPLATE, height=400, margin=dict(l=60, r=20, t=60, b=50),
    )
    return fig

def get_live_blended_ci(ticker, predictions_for_ticker, horizon="next_day"):
    """Live BPS-blended forecast for one ticker, computed exactly like the
    'Blended Predictions' section on the Model Blending tab (core agents'
    live predicted_return/std from the predictions store, optional agents
    re-derived fresh via BPS_OPTIONAL_AGENT_LIVE), converted to a 90% CI
    with the same 1.645*std convention used everywhere else in this app.
    Returns (start_price, ci_low_price, ci_high_price, mean_return,
    std_return) or (None, None, None, None, None) if the blend isn't
    trained yet or both core agents aren't present."""
    bundle = load_bps_bundle(horizon)
    if bundle is None:
        return None, None, None, None, None
    state = bundle["final_state"]
    agents = state.get("agents", BPS_AGENTS)

    return_by_model = dict(zip(predictions_for_ticker["model_name"], predictions_for_ticker["predicted_return"]))
    std_by_model = dict(zip(predictions_for_ticker["model_name"], predictions_for_ticker["predicted_std"]))
    if not all(a in return_by_model for a in BPS_CORE_AGENTS):
        return None, None, None, None, None
    start_price = float(predictions_for_ticker["start_price"].iloc[0])
    dte = (int(predictions_for_ticker["dte"].iloc[0])
           if "dte" in predictions_for_ticker.columns and pd.notna(predictions_for_ticker["dte"].iloc[0]) else 1)

    agent_preds = {a: (return_by_model[a], std_by_model.get(a)) for a in BPS_CORE_AGENTS}
    for agent in agents:
        if agent in BPS_CORE_AGENTS:
            continue
        live_fn = BPS_OPTIONAL_AGENT_LIVE.get(agent)
        agent_preds[agent] = live_fn(ticker, horizon, dte=dte) if live_fn else (None, None)

    vol_scale = (predictions_for_ticker["vol_scale"].iloc[0]
                 if "vol_scale" in predictions_for_ticker.columns else None)
    result = bps_blend_predict(state, agent_preds, vol_scale=vol_scale)
    ci_low = start_price * (1 + result["mean_return"] - 1.645 * result["std_return"])
    ci_high = start_price * (1 + result["mean_return"] + 1.645 * result["std_return"])
    return start_price, ci_low, ci_high, result["mean_return"], result["std_return"]

def _condor_skip_reason(chain, ci_low, ci_high):
    """Why _condor_from_chain returned None for this chain and range."""
    puts, calls = chain["puts"], chain["calls"]
    lowest = puts["strike"].iloc[IC_PROTECTION_WIDTH] if len(puts) > IC_PROTECTION_WIDTH else np.inf
    highest = calls["strike"].iloc[-1 - IC_PROTECTION_WIDTH] if len(calls) > IC_PROTECTION_WIDTH else -np.inf
    if ci_low < lowest or ci_high > highest:
        return "90% range runs past the listed strikes"
    return "missing quotes on a leg"

def build_live_iron_condors(predictions_df, model_name="Hierarchical", price_source="synced",
                            tenor="daily", scale_range=True, skipped=None, coverage=IC_COVERAGE_DEFAULT,
                            calibration=None, fill_fraction=None):
    """Builds a 'right now' condor per ticker from whatever predictions for
    the tenor's horizons (next_day + multi_day for 'daily', end_of_week for
    'weekly') are in the predictions-store. For model_name == 'Blended (BPS)'
    the forecast range comes from get_live_blended_ci (same methodology as
    the Model Blending tab's '90% CI' column); otherwise from that agent's
    own logged range.

    price_source == 'yahoo_live' prices the legs off a fresh Yahoo quote at
    the moment you click Trade, on the listed expiration matching the
    forecast's own target date; 'synced' prices them off the collector's
    pull (assumed taken at 10:00 ET). Either way scaled_condor_range then
    sizes the range to the condor's real exposure, trade time -> 4:00pm
    close on expiration, unless scale_range is off. VIX is skipped (its
    options settle on a special opening quote, not a close). Returns a list
    of condor dicts. Pass a dict as `skipped` to get {ticker: reason} for
    every forecast that didn't become a condor.

    `coverage` sets how wide a range the short strikes sit outside (0.9 =
    the forecast's 90% range), or IC_COVERAGE_BEST_EV to take, per ticker,
    the level with the highest expected value over the forecast's own
    price distribution (condor_expected_value). `calibration` is the
    range-calibration posterior (range_calibration) -- every level's width
    and that distribution become its Student-t predictive -- or None. Every level is built on
    the same chain at the same moment; the ones not picked ride along as
    c['shadows'], so the track record can compare what each would have
    earned."""
    skipped = {} if skipped is None else skipped
    fill_fraction = learned_fill_fraction()["f"] if fill_fraction is None else fill_fraction
    if predictions_df is None or predictions_df.empty:
        return []
    horizons = IC_TENORS[tenor]["horizons"]
    preds = predictions_df[predictions_df["horizon"].isin(horizons) &
                           ~predictions_df["ticker"].isin(IC_EXCLUDED_TICKERS)].copy()
    if preds.empty:
        return []
    for col in ("dte", "target_date"):
        if col not in preds.columns:
            preds[col] = np.nan

    # One forecast per ticker: the chosen agent's row, or the live blend.
    forecasts = []
    if model_name == "Blended (BPS)":
        for ticker, grp in preds.groupby("ticker"):
            hz = grp["horizon"].iloc[0]
            start_price, ci_low, ci_high, mean_return, std_return = get_live_blended_ci(ticker, grp, hz)
            if ci_low is None:
                skipped[ticker] = (f"no trained {HORIZON_LABELS[hz]} blend -- click Train Blend Weights"
                                   if load_bps_bundle(hz) is None else "blend needs both Hierarchical and GP forecasts")
                continue
            forecasts.append({"ticker": ticker, "start_price": start_price, "ci_low_price": ci_low,
                              "ci_high_price": ci_high, "predicted_return": mean_return,
                              "predicted_std": std_return, "dte": grp["dte"].iloc[0],
                              "target_date": grp["target_date"].iloc[0], "period_key": grp["period_key"].iloc[0]})
    else:
        forecasts = preds[preds["model_name"] == model_name].to_dict("records")

    strikes_df = snapshot_dates = pull_prices = None
    if price_source != "yahoo_live":
        strikes_df = read_table(STRIKE_CSV)
        # The latest pull of the kind predict_now forecasts from, and that
        # pull's own price (the 'spot' the synced condor is priced at).
        if tenor == "weekly":
            options_df = read_table(OPTIONS_CSV)
            pulls = options_df[options_df["snapshot_type"] == "start"]
        else:
            pulls = read_table(DAILY_CSV)
        latest = pulls.sort_values("snapshot_date").groupby("ticker").tail(1)
        snapshot_dates = dict(zip(latest["ticker"], latest["snapshot_date"]))
        pull_prices = dict(zip(latest["ticker"], latest["price"]))
    closes = load_settlement_closes()

    condors = []
    for f in forecasts:
        ticker = f["ticker"]
        dte_f = int(f["dte"]) if pd.notna(f.get("dte")) else 1
        f["dte"] = dte_f
        target = (str(f["target_date"]) if pd.notna(f.get("target_date"))
                  else _ic_target_expiration(tenor, datetime.datetime.now(ET).date()))
        if price_source == "yahoo_live":
            chain = fetch_live_chain_yf(ticker, target_expiration=target,
                                        prefer_on_or_before=(tenor == "weekly"))
            trade_ts = datetime.datetime.now(ET)
            snapshot_date = trade_ts.date().isoformat()
            spot = chain.get("spot") if chain else None
        else:
            snapshot_date = snapshot_dates.get(ticker)
            if snapshot_date is None:
                skipped[ticker] = "no synced pull for this ticker"
                continue
            chain = _synced_chain(strikes_df, ticker, snapshot_date, tenor)
            trade_ts = datetime.datetime.combine(_to_date(snapshot_date), SYNCED_SNAPSHOT_TIME, tzinfo=ET)
            spot = pull_prices.get(ticker)
        if chain is None:
            skipped[ticker] = (LIVE_CHAIN_ERRORS.get(ticker, "Yahoo returned no chain")
                               if price_source == "yahoo_live" else "no chain of this tenor in the synced pull")
            continue
        exp = chain["expiration"]
        spot = float(spot) if spot and spot > 0 else float(f["start_price"])
        share = overnight_share(ticker)
        # The forecast's price distribution at expiry (time-scaled), whose
        # 90% range is the range below -- what expected value is taken over.
        lo90, hi90, factor = scaled_condor_range(f, spot, trade_ts, exp, scale=scale_range,
                                                 coverage=0.90, share=share, calibration=None)
        cal_scale, cal_df = calibration_predictive(calibration)
        mid, sd = (lo90 + hi90) / 2, (hi90 - lo90) / 2 / Z90 * cal_scale
        # One condor per coverage level on the same chain at the same moment.
        variants = {}
        for lvl in IC_COVERAGE_LEVELS:
            lo_l, hi_l, _ = scaled_condor_range(f, spot, trade_ts, exp, scale=scale_range,
                                                coverage=lvl, share=share, calibration=calibration)
            v = _condor_from_chain(chain["puts"], chain["calls"], lo_l, hi_l, fill_fraction)
            if v is None:
                continue
            ev, p_full, p_max = condor_expected_value(v, mid, sd, cal_df)
            v.update({"coverage": lvl, "expected_value": ev, "p_full_credit": p_full, "p_max_loss": p_max,
                      "range_calibration": calibration_multiplier(calibration, lvl)})
            variants[lvl] = v
        if coverage == IC_COVERAGE_BEST_EV:
            ranked = sorted(variants, key=lambda l: _ev_score(variants[l]), reverse=True)
            pick = ranked[0] if ranked else None
        else:
            pick = min(variants, key=lambda l: abs(l - float(coverage)), default=None)
            pick = pick if pick is not None and abs(pick - float(coverage)) < 1e-9 else None
        if pick is None:
            want = IC_COVERAGE_DEFAULT if coverage == IC_COVERAGE_BEST_EV else float(coverage)
            lo_w, hi_w, _ = scaled_condor_range(f, spot, trade_ts, exp, scale=scale_range,
                                                coverage=want, share=share, calibration=calibration)
            skipped[ticker] = _condor_skip_reason(chain, lo_w, hi_w)
            continue
        condor = variants[pick]
        condor.update({
            "ticker": ticker, "snapshot_date": snapshot_date, "expiration_date": exp,
            "source": "yahoo_live" if price_source == "yahoo_live" else "synced_snapshot",
            # Kept under its old name for log compatibility: did the chain's
            # expiry match the forecast's own target date?
            "expiration_is_next_trading_day": exp == target,
            "tenor": tenor, "model_name": model_name,
            "predicted_return": f.get("predicted_return", np.nan),
            "predicted_std": f.get("predicted_std", np.nan),
            # Weekly condors are keyed by week_start (the prediction's own
            # period_key); daily ones by the pull/trade date.
            "period_key": str(f["period_key"]) if tenor == "weekly" else snapshot_date,
            "trade_time": trade_ts.isoformat(timespec="minutes"),
            "dte": trading_days_after(trade_ts.date(), exp),
            "ci_low_raw": float(f["ci_low_price"]), "ci_high_raw": float(f["ci_high_price"]),
            "range_scale": factor, "spot_at_trade": spot,
            "exdiv_date": _exdiv_in_window(ticker, trade_ts.date(), exp, chain.get("exdiv_date"), closes),
            "overnight_share": share,
            "earnings_date": _earnings_in_window(chain.get("earnings_dates"), trade_ts.date(), exp),
        })
        # Model-free comparison condors on the same chain at the same moment.
        shared = {k: condor[k] for k in ("ticker", "snapshot_date", "expiration_date", "source",
                                         "expiration_is_next_trading_day", "tenor", "period_key",
                                         "trade_time", "dte", "spot_at_trade", "exdiv_date",
                                         "overnight_share", "earnings_date", "predicted_return",
                                         "predicted_std", "range_scale", "ci_low_raw", "ci_high_raw")}
        # The model's own condor at the other coverage levels: logged as
        # shadows so the track record can compare the levels trade for trade.
        condor["shadows"] = []
        for lvl, sh in variants.items():
            if lvl == pick:
                continue
            sh.update(shared)
            sh.update({"model_name": _coverage_model_name(lvl, model_name), "baseline_for": model_name})
            condor["shadows"].append(sh)
        condor["baselines"] = []
        for kind, b in build_baseline_condors(chain, spot, trade_ts, exp, share=share,
                                              fill_fraction=fill_fraction).items():
            b.update(shared)
            ev, p_full, p_max = condor_expected_value(b, mid, sd, cal_df)
            b.update({"expected_value": ev, "p_full_credit": p_full, "p_max_loss": p_max})
            b.update({"model_name": _baseline_model_name(kind, model_name), "baseline_for": model_name,
                      "predicted_return": np.nan, "predicted_std": np.nan, "range_scale": np.nan,
                      "ci_low_raw": np.nan, "ci_high_raw": np.nan})
            condor["baselines"].append(b)
        condors.append(condor)
    return condors

def format_live_condors_table(condors):
    """One row per leg (4 rows per ticker) -- strike, short/long, premium --
    plus net credit, max loss, and breakevens repeated on each of that
    ticker's rows so they're visible without a separate summary table."""
    if not condors:
        return pd.DataFrame()
    rows = []
    for c in condors:
        for leg_name, leg in c["legs"].items():
            rows.append({
                "Ticker": c["ticker"], "Tenor": IC_TENORS[c.get("tenor", "daily")]["short"],
                "DTE": c.get("dte", ""),
                "Leg": leg_name,
                "Position": leg["position"].capitalize(),
                "Strike": f"${leg['strike']:.2f}",
                "Premium": f"${leg['premium']:.2f}",
                "Net Credit": f"${c['net_credit'] * 100:+.2f}",
                "Mid / Natural": (f"${c['mid_credit'] * 100:.2f} / " +
                                  ("—" if pd.isna(c.get("natural_credit", np.nan))
                                   else f"${c['natural_credit'] * 100:.2f}")) if "mid_credit" in c else "",
                "Quote": c.get("quote_flag") or "",
                "Max Loss": f"${c['max_loss'] * 100:.2f}",
                "Reward/Risk": _fmt_rr(condor_reward_risk(c["net_credit"], c["max_loss"])),
                "Break-even R": _fmt_rr(condor_breakeven_rr(c)),
                "Trade?": condor_trade_flag(c),
                "Coverage": coverage_label(c.get("coverage", IC_COVERAGE_DEFAULT))
                            + ("" if c.get("traded", True) else " (not traded)"),
                "Exp. Value": (f"${c['expected_value']:+.2f}" if pd.notna(c.get("expected_value", np.nan))
                               else "—"),
                "P(keep credit)": (f"{c['p_full_credit'] * 100:.0f}%"
                                   if pd.notna(c.get("p_full_credit", np.nan)) else "—"),
                "Breakevens": f"${c['lower_breakeven']:.2f} – ${c['upper_breakeven']:.2f}",
                "Expires": c["expiration_date"],
                "Source": "Yahoo (live)" if c.get("source") == "yahoo_live" else "Synced snapshot",
                "Target Expiry Match": "✓" if c.get("expiration_is_next_trading_day", True) else "✗ (nearest available)",
                "Range ×": f"{c.get('range_scale', 1.0):.2f}",
                "Ex-div": f"⚠ {c['exdiv_date']}" if c.get("exdiv_date") else "",
                "Earnings": f"⚠ {c['earnings_date']}" if c.get("earnings_date") else "",
            })
    return pd.DataFrame(rows)

IC_STRATEGY_LABELS = {"expected_value": "Best Expected Value",
                      "reward_risk": "Best Reward/Risk", "net_credit": "Most Profitable",
                      "confidence": "Most Confident"}
IC_STRATEGY_COLORS = {"expected_value": "#3F7C8C", "reward_risk": "#8A6FB0", "net_credit": "#C97B5A",
                      "confidence": "#6E8868"}
IC_SORT_OPTIONS = [("expected_value", "Expected value (highest first)"),
                   ("reward_risk", "Reward/Risk (highest first)"),
                   ("net_credit", "Net credit (highest first)"),
                   ("confidence", "Confidence (highest first)"),
                   ("max_loss", "Max loss (smallest first)")]

def condor_reward_risk(net_credit, max_loss):
    """Net credit ÷ max loss -- premium collected per $1 put at risk (both
    per share, so the x100 contract multiplier cancels). NaN when max loss
    isn't positive: a credit at or above the strike width means bad or
    stale quotes, not a free trade, so those never rank."""
    if net_credit is None or max_loss is None or pd.isna(net_credit) or pd.isna(max_loss) or max_loss <= 0:
        return np.nan
    return float(net_credit) / float(max_loss)

TRADE_EDGE_MARGIN = 0.02   # Reward/Risk must clear break-even by this much to be a clean "Trade"

def condor_breakeven_rr(c):
    """Reward/Risk at which this condor's expected value is exactly zero.

    The expected loss per share L (strikes vs the forecast distribution --
    partial losses included) doesn't depend on the credit, and
    EV/100 = credit - L, so the break-even credit is L and, with the widest
    wing W = max_loss + credit, the break-even Reward/Risk is L / (W - L).
    Comparing the condor's own Reward/Risk (at the estimated fill) to this
    is the same test as EV > 0, expressed in the ratio you see on the
    broker. NaN without an expected value or when L >= W."""
    ev, credit, max_loss = c.get("expected_value"), c.get("net_credit"), c.get("max_loss")
    if any(v is None or pd.isna(v) for v in (ev, credit, max_loss)) or max_loss <= 0:
        return np.nan
    width = float(max_loss) + float(credit)
    loss = float(credit) - float(ev) / 100
    if loss < 0 or loss >= width:
        return np.nan
    return loss / (width - loss)

def condor_trade_flag(c):
    """'✓ Trade' / '⚠ Thin edge' / '✗ Skip', with earnings and missing
    quotes overriding a ✓ -- one plain verdict per condor."""
    rr = condor_reward_risk(c.get("net_credit"), c.get("max_loss"))
    be = condor_breakeven_rr(c)
    if pd.isna(rr) or pd.isna(be):
        return "— No estimate"
    if rr < be:
        return "✗ Skip"
    if c.get("earnings_date"):
        return "⚠ Earnings"
    if c.get("quote_flag"):
        return "⚠ Check quotes"
    if rr < be + TRADE_EDGE_MARGIN:
        return "⚠ Thin edge"
    return "✓ Trade"

def _condor_reward_risk_score(c):
    r = condor_reward_risk(c.get("net_credit"), c.get("max_loss"))
    return float("-inf") if pd.isna(r) else r

def _condor_confidence_score(c):
    """|predicted_return| / predicted_std for one condor -- the same
    Sharpe-like ratio behind the Run Models tab's 'Highest confidence'
    pick and the Strategy Tracker's 'Most Confident' ranking. Returns
    -inf (never wins a max()) if the condor doesn't carry both numbers."""
    pr, ps = c.get("predicted_return"), c.get("predicted_std")
    if pr is None or ps is None or pd.isna(pr) or pd.isna(ps) or ps == 0:
        return float("-inf")
    return abs(pr) / ps

def pick_best_live_condors(condors):
    """From today's live condor list, picks the single highest net credit
    ('Most Profitable'), highest confidence score ('Most Confident') and
    highest net credit ÷ max loss ('Best Reward/Risk') -- the same three
    rankings the Strategy Tracker backtests, applied to today's live
    structure so it's obvious which one to act on. Returns
    (most_profitable, most_confident, best_reward_risk); the last two are
    None when no condor carries the numbers they rank by."""
    if not condors:
        return None, None, None
    # A credit at or above the strike width (max loss <= 0) is a bad quote,
    # not a free trade -- it never wins 'Most Profitable' either.
    sane = [c for c in condors if c["max_loss"] > 0] or condors
    most_profitable = max(sane, key=lambda c: c["net_credit"])
    scored = [c for c in condors if _condor_confidence_score(c) != float("-inf")]
    most_confident = max(scored, key=_condor_confidence_score) if scored else None
    rr = [c for c in condors if _condor_reward_risk_score(c) != float("-inf")]
    best_reward_risk = max(rr, key=_condor_reward_risk_score) if rr else None
    return most_profitable, most_confident, best_reward_risk

def _condor_hero_card(condor, label, sub, accent, metric_label, metric_value_str):
    legs = condor["legs"]
    sp, sc = legs["Short Put"]["strike"], legs["Short Call"]["strike"]
    lp, lc = legs["Long Put"]["strike"], legs["Long Call"]["strike"]
    return html.Div([
        html.Div(label, style={"color": accent, "fontSize": "0.7rem", "letterSpacing": "1.5px",
                               "textTransform": "uppercase", "fontWeight": "600"}),
        html.Div(sub, style={"color": "#A0917F", "fontSize": "0.72rem", "marginBottom": "4px"}),
        html.Div(condor["ticker"], className="ticker-name", style={"fontSize": "2.4rem"}),
        html.Div(f"Short ${sp:.2f}P / ${sc:.2f}C  ·  Long ${lp:.2f}P / ${lc:.2f}C",
                 className="price-target", style={"fontSize": "0.92rem"}),
        html.Span(metric_value_str, className="return-badge return-positive"),
        html.Div(metric_label, style={"color": "#A0917F", "fontSize": "0.72rem", "marginTop": "4px"}),
        html.Div(f"{condor.get('model_name', '')} · {IC_TENORS[condor.get('tenor', 'daily')]['short']} · "
                 f"{condor.get('dte', '?')} DTE · expires {condor['expiration_date']}",
                 style={"color": "#A0917F", "fontSize": "0.75rem", "marginTop": "8px"}),
        html.Div(f"Breakevens: ${condor['lower_breakeven']:.2f} – ${condor['upper_breakeven']:.2f}",
                 style={"color": "#A0917F", "fontSize": "0.75rem"}),
        html.Div(f"⚠ Earnings {condor['earnings_date']} inside this trade's window",
                 style={"color": "#B5654E", "fontSize": "0.75rem", "fontWeight": "600", "marginTop": "4px"})
        if condor.get("earnings_date") else None,
    ], className="hero-pick", style={"height": "100%"})

def render_condor_hero_picks(condors):
    """The top-of-tab callout: 'Best Reward/Risk', 'Most Profitable' and
    'Most Confident' among today's live condors."""
    most_profitable, most_confident, best_rr = pick_best_live_condors(condors)
    if most_profitable is None:
        return ""

    cards, picked, missing = [], [], []
    with_ev = [c for c in condors if _ev_score(c) != float("-inf")]
    if with_ev:
        best_ev = max(with_ev, key=_ev_score)
        cards.append(_condor_hero_card(
            best_ev, "Best Expected Value",
            "Highest average P&L over the forecast's own price distribution.",
            IC_STRATEGY_COLORS["expected_value"],
            f"P(keep full credit) {best_ev['p_full_credit'] * 100:.0f}% · "
            f"{coverage_label(best_ev.get('coverage', IC_COVERAGE_DEFAULT))} range · "
            f"{condor_trade_flag(best_ev)}",
            f"${best_ev['expected_value']:+,.2f}"))
        picked.append(best_ev)
    if best_rr is not None:
        rr = _condor_reward_risk_score(best_rr)
        cards.append(_condor_hero_card(
            best_rr, "Best Reward/Risk",
            "Most premium per $1 put at risk — net credit ÷ max loss.",
            IC_STRATEGY_COLORS["reward_risk"], f"Collect ${best_rr['net_credit'] * 100:,.2f} "
            f"risking ${best_rr['max_loss'] * 100:,.2f} · break-even "
            f"{_fmt_rr(condor_breakeven_rr(best_rr))} · {condor_trade_flag(best_rr)}",
            f"{rr:.3f} ({rr * 100:.1f}%)"))
        picked.append(best_rr)
    else:
        missing.append("no condor has a positive max loss to rank Reward/Risk by")
    cards.append(_condor_hero_card(
        most_profitable, "Most Profitable",
        "Highest net credit collected today — the richest premium on the table.",
        IC_STRATEGY_COLORS["net_credit"], "Net credit (max profit)",
        f"${most_profitable['net_credit'] * 100:+.2f}"))
    picked.append(most_profitable)
    if most_confident is not None:
        cards.append(_condor_hero_card(
            most_confident, "Most Confident",
            "Highest predicted-return ÷ uncertainty ratio — the pick the model is surest about.",
            IC_STRATEGY_COLORS["confidence"], "Confidence (|return| ÷ σ)",
            f"{_condor_confidence_score(most_confident):.2f}"))
        picked.append(most_confident)
    else:
        missing.append("no condor carries a confidence score (predicted-return ÷ uncertainty)")

    keys = {(c["ticker"], c.get("tenor"), c.get("model_name")) for c in picked}
    if len(picked) > 1 and len(keys) == 1:
        note = "All rules agree on this pick today."
    elif len(picked) > 1:
        note = ("The rules disagree today — reward/risk favours the cheapest risk per dollar of "
                "premium, profitable the biggest credit, confident the model's surest call.")
    else:
        note = ""
    flags = [condor_trade_flag(c) for c in condors]
    n_go = sum(f.startswith("✓") for f in flags)
    n_warn = sum(f.startswith("⚠") for f in flags)
    note = (f"{n_go} of {len(condors)} condors clear break-even at the estimated fill (✓ Trade)"
            + (f", {n_warn} marginal or flagged (⚠)" if n_warn else "") + ". "
            + note).strip()
    if missing:
        note = (note + " " if note else "") + "Not shown: " + "; ".join(missing) + "."
    width = 12 // len(cards)
    return html.Div([
        dbc.Row([dbc.Col(card, md=width) for card in cards], className="g-3 justify-content-center"),
        html.Div(note, style={"color": "#A0917F", "fontSize": "0.78rem", "textAlign": "center",
                              "marginTop": "12px", "fontStyle": "italic"}),
    ])

def _fmt_rr(r):
    return "—" if pd.isna(r) else f"{r:.3f}"

def format_condor_detail_table(detail):
    if detail.empty:
        return pd.DataFrame()
    d = detail.sort_values("period_key", ascending=False)
    return pd.DataFrame({
        "Ticker": d["ticker"],
        "Tenor": d["tenor"].map(lambda t: IC_TENORS.get(t, IC_TENORS["daily"])["short"])
                 if "tenor" in d.columns else "Daily",
        "DTE": d["dte"].map(lambda v: "" if pd.isna(v) else int(v)) if "dte" in d.columns else "",
        "Period": d["period_key"],
        "Short Put": d["short_put"].map(lambda v: f"${v:.2f}"),
        "Long Put": d["long_put"].map(lambda v: f"${v:.2f}"),
        "Short Call": d["short_call"].map(lambda v: f"${v:.2f}"),
        "Long Call": d["long_call"].map(lambda v: f"${v:.2f}"),
        "Net Credit": d["net_credit"].map(lambda v: f"${v:+.2f}"),
        "Max Loss": d["max_loss"].map(lambda v: f"${v:.2f}"),
        "Reward/Risk": [_fmt_rr(condor_reward_risk(c, m)) for c, m in zip(d["net_credit"], d["max_loss"])],
        "Actual Price": d["actual_price"].map(lambda v: f"${v:.2f}"),
        "P&L": d["pnl"].map(lambda v: f"${v:+.2f}"),
        "Full Credit Kept": d["kept_full_credit"].map({True: "✓", False: "✗"}),
    })

def pnl_summary_by_ticker(detail):
    """One row per ticker: total P&L, periods graded, win rate, avg credit --
    the 'P&L by Stock' view when no single ticker is selected."""
    if detail.empty:
        return pd.DataFrame()
    s = detail.groupby("ticker").agg(
        total_pnl=("pnl", "sum"), periods=("pnl", "count"),
        win_rate=("pnl", lambda s: (s > 0).mean() * 100),
        avg_net_credit=("net_credit", "mean"),
    ).reset_index().sort_values("total_pnl", ascending=False)
    return pd.DataFrame({
        "Ticker": s["ticker"], "Periods": s["periods"],
        "Total P&L": s["total_pnl"].map(lambda v: f"${v:+,.2f}"),
        "Win Rate": s["win_rate"].map(lambda v: f"{v:.0f}%"),
        "Avg Net Credit": s["avg_net_credit"].map(lambda v: f"${v:,.2f}"),
    })

def pick_one_condor_per_period(detail, rank_by="net_credit"):
    """From a multi-ticker backtest detail_df (one row per ticker per period,
    as returned by iron_condor_detail_from_log), picks ONE condor per period_key --
    the single highest-ranked by `rank_by`:
      - 'net_credit'  ("Most Profitable"): the richest premium collected
        that period -- that period's own max profit, known at trade time.
      - 'reward_risk' ("Best Reward/Risk"): highest net credit ÷ max loss,
        the premium collected per $1 at risk -- also known at trade time.
      - 'confidence'  ("Most Confident"): highest |predicted_return| /
        predicted_std, the same Sharpe-like ratio behind the Run Models
        tab's "Highest confidence" hero pick, applied here to rank which
        next-day ticker the model is surest about that period.
    Both rankings use only information available AT TRADE TIME -- never
    that period's actual outcome -- so this is a genuine one-condor-per-day
    strategy, not a look-ahead best-case selection. Returns a detail_df (one
    row per period, cum_pnl added), or empty if detail is empty."""
    if detail.empty:
        return pd.DataFrame()
    d = detail.copy()
    if rank_by == "confidence":
        score = d["predicted_return"].abs() / d["predicted_std"].replace(0, np.nan)
        d["score"] = score.fillna(d["predicted_return"].abs() * 100)
    elif rank_by == "expected_value":
        ev = d["expected_value"] if "expected_value" in d.columns else pd.Series(np.nan, index=d.index)
        d["score"] = pd.to_numeric(ev, errors="coerce").where(d["max_loss"] > 0).fillna(-np.inf)
    elif rank_by == "reward_risk":
        d["score"] = [condor_reward_risk(c, m) for c, m in zip(d["net_credit"], d["max_loss"])]
        d["score"] = d["score"].fillna(-np.inf)   # no positive max loss -> never the pick
    else:
        d["score"] = d["net_credit"]
    # Daily and weekly condors are separate books: one pick per period per
    # tenor, so a Monday's daily and that week's weekly never compete.
    keys = ["tenor", "period_key"] if "tenor" in d.columns else ["period_key"]
    picks = (d.sort_values(keys + ["score"], ascending=[True] * len(keys) + [False])
              .drop_duplicates(subset=keys, keep="first")
              .sort_values("period_key").reset_index(drop=True))
    picks["cum_pnl"] = picks["pnl"].cumsum()
    return picks

# ---------------------------------------------------------
# 7e. IRON CONDOR PERSISTENT LOG -- what you actually traded
# ---------------------------------------------------------
# Unlike the Backtest above (which recomputes condors on demand from the
# full historical option-chain snapshot), this is a running record of every
# condor actually shown to you via "Trade Iron Condors" -- persisted to
# Drive (iron_condor_log.csv, alongside predictions_log.csv/rnn_predictions_
# log.csv) so premium collected isn't lost on restart. Idempotent on
# (ticker, model_name, period_key, source, tenor): re-clicking for a day/
# model/source/tenor you've already logged updates that row rather than
# duplicating it, matching the pattern used by predict_now()/predict_rnn().
IC_LOG_KEY_COLS = ["ticker", "model_name", "period_key", "source", "tenor"]

def _read_ic_log():
    """IC_LOG_CSV with a 'tenor' column guaranteed -- rows logged before
    weekly condors existed were all daily."""
    log = read_table(IC_LOG_CSV)
    if "tenor" not in log.columns:
        log["tenor"] = "daily"
    log["tenor"] = log["tenor"].fillna("daily")
    for col in ("trade_time", "dte", "ci_low_raw", "ci_high_raw", "range_scale", "spot_at_trade", "exdiv_date",
                "baseline_for", "coverage", "overnight_share", "earnings_date", "expected_value",
                "p_full_credit", "range_calibration", "mid_credit", "natural_credit", "fill_fraction",
                "fill_credit", "quote_flag"):
        if col not in log.columns:
            log[col] = np.nan
    log["trade_time"] = log["trade_time"].astype(object)
    log["exdiv_date"] = log["exdiv_date"].astype(object)
    log["earnings_date"] = log["earnings_date"].astype(object)
    # Rows logged before the coverage selector existed were all at 90%.
    log["coverage"] = pd.to_numeric(log["coverage"], errors="coerce").fillna(IC_COVERAGE_DEFAULT)
    # Rows logged before trade-time tracking: trade date = their pull date.
    missing = log["dte"].isna()
    if missing.any():
        log.loc[missing, "dte"] = [trading_days_after(pk, exp) for pk, exp in
                                   zip(log.loc[missing, "period_key"], log.loc[missing, "expiration_date"])]
    return log

def _ic_trade_date(row):
    tt = row.get("trade_time")
    return str(tt)[:10] if isinstance(tt, str) and tt else str(row["period_key"])[:10]

def log_iron_condors(condors):
    """Appends each condor from one 'Trade Iron Condors' click to
    IC_LOG_CSV, plus its baseline comparison condors (c['baselines']).
    A daily condor re-traded on the same pull replaces the earlier entry.
    A weekly condor is logged once per week: the first trade of the week
    (normally Monday's) is kept and later clicks don't overwrite it.
    Returns the tickers whose weekly condor was already logged this week
    (empty list if none). No-op if condors is empty."""
    if not condors:
        return []
    run_ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
    rows = []
    for c in [x for c in condors for x in [c] + c.get("shadows", []) + c.get("baselines", [])]:
        legs = c["legs"]
        rows.append({
            "run_timestamp": run_ts, "model_name": c.get("model_name"), "source": c.get("source"),
            "ticker": c["ticker"], "period_key": c.get("period_key", c["snapshot_date"]),
            "expiration_date": c["expiration_date"],
            "expiration_is_next_trading_day": c.get("expiration_is_next_trading_day", True),
            "short_put_strike": legs["Short Put"]["strike"], "short_put_premium": legs["Short Put"]["premium"],
            "long_put_strike": legs["Long Put"]["strike"], "long_put_premium": legs["Long Put"]["premium"],
            "short_call_strike": legs["Short Call"]["strike"], "short_call_premium": legs["Short Call"]["premium"],
            "long_call_strike": legs["Long Call"]["strike"], "long_call_premium": legs["Long Call"]["premium"],
            "net_credit": c["net_credit"], "max_loss": c["max_loss"],
            "lower_breakeven": c["lower_breakeven"], "upper_breakeven": c["upper_breakeven"],
            "ci_low": c["ci_low"], "ci_high": c["ci_high"],
            "predicted_return": c.get("predicted_return"), "predicted_std": c.get("predicted_std"),
            "tenor": c.get("tenor", "daily"),
            **{k: c.get(k) for k in ("trade_time", "dte", "ci_low_raw", "ci_high_raw", "range_scale",
                                     "spot_at_trade", "exdiv_date", "baseline_for", "coverage",
                                     "overnight_share", "earnings_date", "expected_value",
                                     "p_full_credit", "range_calibration", "mid_credit",
                                     "natural_credit", "fill_fraction", "quote_flag")},
        })
    new = pd.DataFrame(rows)
    log_df = _read_ic_log()
    key_cols = IC_LOG_KEY_COLS
    kept_weekly = []
    if not log_df.empty:
        logged = set(log_df[key_cols].astype(str).apply(tuple, axis=1))
        already = new[key_cols].astype(str).apply(tuple, axis=1).isin(logged) & (new["tenor"] == "weekly")
        kept_weekly = sorted(new.loc[already & new["baseline_for"].isna(), "ticker"].unique())
        new = new[~already]
        merge_keys = new[key_cols].astype(str).apply(tuple, axis=1)
        if "fill_credit" in log_df.columns:
            prev = log_df.assign(_k=log_df[key_cols].astype(str).apply(tuple, axis=1)).set_index("_k")["fill_credit"]
            prev = prev[~prev.index.duplicated(keep="last")]
            new = new.assign(fill_credit=merge_keys.map(prev.dropna()).values)
        log_df = log_df[~log_df[key_cols].astype(str).apply(tuple, axis=1).isin(merge_keys)]
    log_df = pd.concat([log_df, new], ignore_index=True)
    write_table(IC_LOG_CSV, log_df)
    return kept_weekly

def graded_iron_condor_log():
    """Settles each logged condor against Yahoo's official 4:00pm close on
    its own recorded expiration_date (settlement_closes.csv, refreshed on
    Sync) and computes realized P&L via iron_condor_payoff. The close is the
    raw, unadjusted print -- the same number exercise/assignment uses, since
    listed options aren't adjusted for ordinary cash dividends. Rows whose
    expiration close isn't on file yet are omitted here and stay 'pending'
    (see iron_condor_track_record). Every row is re-settled on each call, so
    condors logged before this change get re-graded on the close too.

    Flags (P&L still assumes everything is held to expiration):
      - exdiv_date: an ex-dividend date inside (trade date, expiration] --
        an in-the-money short call can be assigned early the day before.
      - split_flag: a stock split on/after the trade date -- strikes get
        adjusted (or Yahoo rescales the old close), so that row's
        settlement can't be trusted as-is."""
    log = _read_ic_log()
    if log.empty:
        return pd.DataFrame()
    closes = load_settlement_closes()
    if closes.empty:
        return pd.DataFrame()
    closes["date"] = closes["date"].astype(str)
    close_at = {(t, d): c for t, d, c in zip(closes["ticker"], closes["date"], closes["close"])}
    splits = closes[closes["split"] > 0]
    rows = []
    for _, row in log.iterrows():
        ticker, exp = row["ticker"], str(row["expiration_date"])[:10]
        price = close_at.get((ticker, exp))
        if price is None or pd.isna(price):
            continue   # expiration close not collected yet -- still pending
        actual_price = float(price)
        trade_date = _ic_trade_date(row)
        fill = pd.to_numeric(row.get("fill_credit"), errors="coerce")
        if pd.notna(fill):
            # Your actual credit replaces the estimate; max loss moves with it.
            credit = float(fill) / 100
            row = row.copy()
            row["max_loss"] = float(row["max_loss"]) + float(row["net_credit"]) - credit
            row["net_credit"] = credit
        condor = {"net_credit": row["net_credit"], "legs": {
            "Short Put": {"strike": row["short_put_strike"]}, "Long Put": {"strike": row["long_put_strike"]},
            "Short Call": {"strike": row["short_call_strike"]}, "Long Call": {"strike": row["long_call_strike"]},
        }}
        exdiv = row.get("exdiv_date")
        if not isinstance(exdiv, str) or not exdiv:
            exdiv = _exdiv_in_window(ticker, trade_date, exp, closes=closes)
        split_flag = bool(((splits["ticker"] == ticker) & (splits["date"] >= trade_date)).any())
        rows.append({**row.to_dict(), "actual_price": actual_price,
                     "pnl": iron_condor_payoff(condor, actual_price),
                     "kept_full_credit": row["short_put_strike"] <= actual_price <= row["short_call_strike"],
                     "exdiv_date": exdiv, "split_flag": split_flag})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["period_key", "ticker"])

def learned_fill_fraction(log=None):
    """Your typical fill as a fraction of the way from mid to natural,
    learned from the fills you entered: each gives f = (mid - fill) /
    (mid - natural); the estimate shrinks their average toward
    FILL_FRACTION_PRIOR, which counts as FILL_FRACTION_PRIOR_N fills.
    Returns {'f', 'n'}."""
    log = _read_ic_log() if log is None else log
    f_i = pd.Series(dtype=float)
    if not log.empty:
        fill = pd.to_numeric(log["fill_credit"], errors="coerce") / 100
        mid = pd.to_numeric(log["mid_credit"], errors="coerce")
        nat = pd.to_numeric(log["natural_credit"], errors="coerce")
        ok = fill.notna() & mid.notna() & nat.notna() & ((mid - nat) > 0.005)
        f_i = ((mid - fill) / (mid - nat))[ok].clip(*FILL_FRACTION_BOUNDS)
    n = len(f_i)
    f = (FILL_FRACTION_PRIOR * FILL_FRACTION_PRIOR_N + f_i.sum()) / (FILL_FRACTION_PRIOR_N + n)
    return {"f": float(np.clip(f, *FILL_FRACTION_BOUNDS)), "n": n}

def save_entered_fills(rows):
    """rows: [{'_key': 'ticker|model|period|source|tenor', 'Your Fill': '10.00'}, ...]
    from the Track Record tables. Writes fill_credit ($ per contract) to the
    log; a blank clears it. Returns how many rows changed."""
    log = _read_ic_log()
    if log.empty or not rows:
        return 0
    keys = log[IC_LOG_KEY_COLS].astype(str).agg("|".join, axis=1)
    changed = 0
    for r in rows:
        k = r.get("_key")
        raw = str(r.get("Your Fill", "") or "").replace("$", "").replace(",", "").strip()
        val = pd.to_numeric(raw, errors="coerce") if raw else np.nan
        hit = keys == k
        if not hit.any():
            continue
        old = pd.to_numeric(log.loc[hit, "fill_credit"], errors="coerce")
        if (old.isna().all() and pd.isna(val)) or (old == val).all():
            continue
        log.loc[hit, "fill_credit"] = val
        changed += 1
    if changed:
        write_table(IC_LOG_CSV, log)
    return changed

def iron_condor_detail_from_log(model_name="All", lookback="All", tenor="All", dte="All"):
    """Feeds 'P&L by Stock' and 'Strategy Tracker' from the PERSISTENT log
    (iron_condor_log.csv): every condor here was built once (via 'Trade
    Iron Condors') with its strikes/premiums locked in, so all that's left
    is settling it against its expiration close (graded_iron_condor_log).
    Rescales credit/max loss to dollars per contract for
    pnl_summary_by_ticker / format_condor_detail_table /
    pick_one_condor_per_period.
    Trade-off: only covers periods you've actually clicked 'Trade Iron
    Condors' for (thinner than a full historical replay), and 'Most
    Confident' ranking needs predicted_return/predicted_std, which only
    condors logged after that field was added actually carry -- older log
    rows show as NaN there (net-credit ranking is unaffected)."""
    graded = graded_iron_condor_log()
    if graded.empty:
        return pd.DataFrame()
    df = (graded[~graded["model_name"].map(is_baseline)] if model_name in (None, "All")
          else graded[graded["model_name"] == model_name])
    df = df[df["tenor"].isin(_ic_tenors(tenor)) & df["dte"].map(lambda v: _dte_matches(v, dte))]
    if df.empty:
        return pd.DataFrame()
    df = filter_recent_periods(df, lookback)
    if df.empty:
        return pd.DataFrame()

    detail = pd.DataFrame({
        "ticker": df["ticker"], "period_key": df["period_key"], "tenor": df["tenor"],
        "dte": df["dte"], "range_scale": df["range_scale"],
        "short_put": df["short_put_strike"], "long_put": df["long_put_strike"],
        "short_call": df["short_call_strike"], "long_call": df["long_call_strike"],
        "net_credit": df["net_credit"] * 100, "max_loss": df["max_loss"] * 100,
        "lower_breakeven": df["lower_breakeven"], "upper_breakeven": df["upper_breakeven"],
        "actual_price": df["actual_price"], "pnl": df["pnl"],
        "kept_full_credit": df["kept_full_credit"],
        "predicted_return": df["predicted_return"] if "predicted_return" in df.columns else np.nan,
        "predicted_std": df["predicted_std"] if "predicted_std" in df.columns else np.nan,
        "expected_value": df["expected_value"] if "expected_value" in df.columns else np.nan,
    }).sort_values("period_key").reset_index(drop=True)
    detail["cum_pnl"] = detail["pnl"].cumsum()
    return detail

def iron_condor_track_record():
    """Splits the full log into graded (realized P&L known) vs. pending
    (next-day price not collected yet) and returns summary stats. Returns
    (graded_df, pending_df, stats_dict)."""
    log_df = _read_ic_log()
    if log_df.empty:
        return pd.DataFrame(), pd.DataFrame(), {"total_logged": 0}

    graded = graded_iron_condor_log()
    key_cols = IC_LOG_KEY_COLS
    if not graded.empty:
        graded_keys = set(graded[key_cols].apply(tuple, axis=1))
        pending = log_df[~log_df[key_cols].apply(tuple, axis=1).isin(graded_keys)].copy()
    else:
        pending = log_df.copy()

    stats = {
        "total_logged": len(log_df), "total_graded": len(graded), "total_pending": len(pending),
        "realized_pnl": float(graded["pnl"].sum()) if not graded.empty else 0.0,
        "realized_win_rate": float((graded["pnl"] > 0).mean() * 100) if not graded.empty else np.nan,
        "pending_credit_at_stake": float(pending["net_credit"].sum() * 100) if not pending.empty else 0.0,
    }
    return graded, pending, stats

def format_track_record_table(df, realized):
    if df.empty:
        return pd.DataFrame()
    out = pd.DataFrame({
        "Logged": pd.to_datetime(df["run_timestamp"]).dt.strftime("%Y-%m-%d %H:%M UTC"),
        "Ticker": df["ticker"], "Model": df["model_name"],
        "Tenor": df["tenor"].map(lambda t: IC_TENORS.get(t, IC_TENORS["daily"])["short"]),
        "DTE": df["dte"].map(lambda v: "" if pd.isna(v) else int(v)),
        "Traded": df["trade_time"].map(lambda v: str(v)[:16].replace("T", " ") if isinstance(v, str) else "—"),
        "Range ×": df["range_scale"].map(lambda v: "off (legacy)" if pd.isna(v) else f"{v:.2f}"),
        "Source": df["source"].map({"synced_snapshot": "Synced", "yahoo_live": "Yahoo (live)"}).fillna(df["source"]),
        "Period": df["period_key"], "Expires": df["expiration_date"],
        "Short Put": df["short_put_strike"].map(lambda v: f"${v:.2f}"),
        "Long Put": df["long_put_strike"].map(lambda v: f"${v:.2f}"),
        "Short Call": df["short_call_strike"].map(lambda v: f"${v:.2f}"),
        "Long Call": df["long_call_strike"].map(lambda v: f"${v:.2f}"),
        "Net Credit": df["net_credit"].map(lambda v: f"${v * 100:+.2f}"),
        "Mid / Natural": [("—" if pd.isna(m) else f"${m * 100:.2f}") + " / " +
                          ("—" if pd.isna(n) else f"${n * 100:.2f}")
                          for m, n in zip(pd.to_numeric(df["mid_credit"], errors="coerce"),
                                          pd.to_numeric(df["natural_credit"], errors="coerce"))],
        "Your Fill": pd.to_numeric(df["fill_credit"], errors="coerce").map(
            lambda v: "" if pd.isna(v) else f"{v:.2f}"),
        "Reward/Risk": [_fmt_rr(condor_reward_risk(c, m)) for c, m in zip(df["net_credit"], df["max_loss"])],
        "_key": df[IC_LOG_KEY_COLS].astype(str).agg("|".join, axis=1),
    })
    out["Ex-div"] = df["exdiv_date"].map(lambda v: f"⚠ {v}" if isinstance(v, str) and v else "")
    out["Earnings"] = df["earnings_date"].map(lambda v: f"⚠ {v}" if isinstance(v, str) and v else "")
    out["Coverage"] = df["coverage"].map(lambda v: coverage_label(v) if pd.notna(v) else "90%")
    if realized:
        out["4pm Close"] = df["actual_price"].map(lambda v: f"${v:.2f}")
        out["P&L"] = df["pnl"].map(lambda v: f"${v:+.2f}")
        out["Full Credit Kept"] = df["kept_full_credit"].map({True: "✓", False: "✗"})
        out["Split"] = df["split_flag"].map({True: "⚠ check", False: ""})
    return out

# ---------------------------------------------------------
# 7d-3. BAYESIAN RANGE CALIBRATION -- learn the width multiplier
# ---------------------------------------------------------
# The range a condor's strikes are placed against stacks several modelling
# choices: the forecast's own spread, sqrt-time scaling to the hold
# period, the overnight share. Rather than trust them, every settled
# condor tests them at the one point that matters -- the 4:00pm close:
#     u = (close - range centre) / (range half-width / z(coverage))
# is a standard normal draw if the range is right. One multiplier kappa
# per model and tenor scales the width:  u ~ Normal(0, kappa^2).
# Conjugate update on kappa^2 (inverse-gamma):
#     prior    IG(a0, b0), a0 = n0/2, b0 = a0 - 1  -> prior mean kappa^2 = 1,
#              worth n0 settled trades;
#     posterior IG(a0 + sum(w)/2, b0 + sum(w * u^2)/2),
# The range uses the FULL posterior, not a point estimate: integrating
# kappa out gives the next close a Student-t predictive -- location the
# range centre, scale sd * sqrt(b/a), 2a degrees of freedom. Its coverage
# interval IS the condor range: one distribution, its fatter tails the
# uncertainty about kappa, turning into Normal(0, kappa^2) as trades settle.
# with each trade weighted w = delta^(trading days since it was traded)
# so kappa tracks regime changes (half-life ~ ln 0.5 / ln delta).
# |u| is capped at RANGE_CAL_U_CAP so one earnings gap can't dominate.
# u is measured against the range BEFORE the kappa used at trade time, so
# the estimate is of the full multiplier, never of a correction to itself.
RANGE_CAL_PRIOR_N = 10
RANGE_CAL_DELTA = 0.99          # per trading day: half-life ~69 trading days (~3 months)
RANGE_CAL_U_CAP = 4.0

def _range_cal_draws(graded, today=None):
    """One standardized miss u per settled, traded condor (no baselines or
    coverage shadows -- they share the trade's distribution), with its
    discount weight."""
    if graded is None or graded.empty:
        return pd.DataFrame(columns=["model_name", "tenor", "u", "w"])
    g = graded[~graded["model_name"].map(is_baseline)].copy()
    g = g.dropna(subset=["ci_low", "ci_high", "actual_price"])
    if g.empty:
        return pd.DataFrame(columns=["model_name", "tenor", "u", "w"])
    cov = pd.to_numeric(g.get("coverage"), errors="coerce").fillna(IC_COVERAGE_DEFAULT)
    kap = pd.to_numeric(g.get("range_calibration"), errors="coerce").fillna(1.0)
    kap = kap.where(kap > 0, 1.0)
    half = (g["ci_high"].astype(float) - g["ci_low"].astype(float)) / 2
    sd = half / (cov.map(coverage_z) * kap)
    mid = (g["ci_high"].astype(float) + g["ci_low"].astype(float)) / 2
    u = ((g["actual_price"].astype(float) - mid) / sd).clip(-RANGE_CAL_U_CAP, RANGE_CAL_U_CAP)
    today = today or datetime.datetime.now(ET).date()
    age = [trading_days_after(_ic_trade_date(r), today) for _, r in g.iterrows()]
    out = pd.DataFrame({"model_name": g["model_name"].values, "tenor": g["tenor"].values,
                        "u": u.values, "w": RANGE_CAL_DELTA ** np.array(age, dtype=float)})
    return out[np.isfinite(out["u"]) & (sd.values > 0)]

def calibration_multiplier(calibration, coverage):
    """Width at `coverage` relative to the uncalibrated normal range:
    1.0 for None/off, the number itself for a fixed multiplier, or for a
    posterior {'a', 'b'} the Student-t predictive's quantile ratio
    t_{2a}(c) * sqrt(b/a) / z(c)."""
    if calibration is None:
        return 1.0
    if isinstance(calibration, dict):
        from scipy.stats import t as student_t
        a, b = float(calibration["a"]), float(calibration["b"])
        q = 0.5 + float(coverage) / 2
        return float(student_t.ppf(q, 2 * a) * np.sqrt(b / a) / norm.ppf(q))
    c = float(calibration)
    return c if c > 0 else 1.0

def calibration_predictive(calibration):
    """(scale factor, degrees of freedom) of the close's predictive
    distribution relative to the uncalibrated normal: (1, None) when off."""
    if isinstance(calibration, dict):
        return float(np.sqrt(calibration["b"] / calibration["a"])), 2 * float(calibration["a"])
    return calibration_multiplier(calibration, 0.9), None

def range_calibration_table(graded=None, today=None):
    """Posterior of the width multiplier kappa per (model, tenor): trades
    used, effective (discounted) count, posterior kappa with its 90%
    credible interval, and how often the close landed inside the
    uncalibrated 90% range."""
    from scipy.stats import invgamma
    graded = graded_iron_condor_log() if graded is None else graded
    draws = _range_cal_draws(graded, today)
    a0 = RANGE_CAL_PRIOR_N / 2
    b0 = a0 - 1
    rows = []
    for (model, tenor), d in draws.groupby(["model_name", "tenor"]):
        a = a0 + d["w"].sum() / 2
        b = b0 + (d["w"] * d["u"] ** 2).sum() / 2
        lo, hi = invgamma.ppf([0.05, 0.95], a, scale=b)
        post = {"a": a, "b": b}
        rows.append({"model_name": model, "tenor": tenor, "n": len(d), "n_eff": float(d["w"].sum()),
                     "a": a, "b": b, "df": 2 * a,
                     "kappa": float(np.sqrt(b / (a - 1))), "kappa_lo": float(np.sqrt(lo)),
                     "kappa_hi": float(np.sqrt(hi)),
                     "mult_90": calibration_multiplier(post, 0.9), "mult_70": calibration_multiplier(post, 0.7),
                     "inside_90": float((d["u"].abs() <= Z90).mean())})
    return pd.DataFrame(rows, columns=["model_name", "tenor", "n", "n_eff", "a", "b", "df", "kappa", "kappa_lo",
                                       "kappa_hi", "mult_90", "mult_70", "inside_90"])

def range_calibration_prior():
    a0 = RANGE_CAL_PRIOR_N / 2
    return {"a": a0, "b": a0 - 1, "n": 0}

def range_calibration(model_name, tenor, table=None):
    """Posterior {'a', 'b', 'n'} of kappa^2 for this model and tenor (the
    prior when nothing has settled yet) -- what scaled_condor_range and the
    expected-value calculation take as `calibration`."""
    table = range_calibration_table() if table is None else table
    hit = table[(table["model_name"] == model_name) & (table["tenor"] == tenor)]
    if hit.empty:
        return range_calibration_prior()
    return {"a": float(hit["a"].iloc[0]), "b": float(hit["b"].iloc[0]), "n": int(hit["n"].iloc[0])}

def wilson_interval(hits, n, conf=0.90):
    """Wilson score interval for a hit rate -- honest at small n and near
    0% / 100%, unlike rate +/- z x standard error."""
    if n == 0:
        return np.nan, np.nan
    z = float(norm.ppf(0.5 + conf / 2))
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(max(centre - half, 0.0)), float(min(centre + half, 1.0))

def _coverage_rows(graded, model_filter="All"):
    """Every settled model condor and coverage shadow, with its level, the
    model it belongs to, and whether the 4pm close landed inside that
    level's own range (ci_low..ci_high -- the range the shorts were placed
    just outside of)."""
    if graded is None or graded.empty:
        return pd.DataFrame()
    g = graded.copy()
    is_cov = g["model_name"].astype(str).str.startswith("Coverage ")
    primary = g[~g["model_name"].map(is_baseline)].assign(model=lambda d: d["model_name"])
    shadows = g[is_cov].assign(model=lambda d: d["baseline_for"])
    both = pd.concat([primary, shadows], ignore_index=True)
    if model_filter not in (None, "All"):
        both = both[both["model"] == model_filter]
    if both.empty:
        return both
    both["level"] = pd.to_numeric(both["coverage"], errors="coerce").fillna(IC_COVERAGE_DEFAULT).round(2)
    lo, hi = pd.to_numeric(both["ci_low"], errors="coerce"), pd.to_numeric(both["ci_high"], errors="coerce")
    both["in_range"] = (both["actual_price"] >= lo) & (both["actual_price"] <= hi)
    return both[lo.notna() & hi.notna()]

CALIBRATION_CHECK_LEVELS = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]

def coverage_calibration(graded, model_filter="All"):
    """Did the X% range hold the close X% of the time? One row per level in
    CALIBRATION_CHECK_LEVELS over EVERY settled trade. A trade logs one
    range, but that range fixes the forecast's centre and spread, so the
    range at any other level follows: the close is inside the X% range
    when |close - centre| <= half-width x z(X) / z(logged level). Where a
    coverage shadow actually logged that level, its own range is used
    instead. Plus the options market's own 90% range (the 'market range'
    baseline) as a benchmark. Rates carry a 90% Wilson interval: a level is
    well calibrated when its target falls inside it."""
    rows = []
    both = _coverage_rows(graded, model_filter)
    if not both.empty:
        keys = ["ticker", "period_key", "source", "tenor", "model"]
        prim = both[~both["model_name"].astype(str).str.startswith("Coverage ")].drop_duplicates(keys)
        lo_, hi_ = prim["ci_low"].astype(float), prim["ci_high"].astype(float)
        half, mid = (hi_ - lo_) / 2, (hi_ + lo_) / 2
        dev = (prim["actual_price"].astype(float) - mid).abs() / (half / prim["level"].map(coverage_z))
        pk = prim[keys].astype(str).agg("|".join, axis=1)
        logged = {(k, round(float(l), 2)): bool(v) for k, l, v in
                  zip(both[keys].astype(str).agg("|".join, axis=1), both["level"], both["in_range"])}
        for lvl in CALIBRATION_CHECK_LEVELS:
            inside = [logged.get((k, round(lvl, 2)), d <= coverage_z(lvl)) for k, d in zip(pk, dev)]
            hits, n = int(np.sum(inside)), len(inside)
            if n == 0:
                continue
            lo, hi = wilson_interval(hits, n)
            rows.append({"label": f"Model {coverage_label(lvl)}", "target": float(lvl), "n": n, "hits": hits,
                         "rate": hits / n, "lo": lo, "hi": hi, "market": False})
    if graded is not None and not graded.empty:
        m = graded[graded["model_name"].astype(str).str.startswith(BASELINE_KINDS["market_range"])]
        if model_filter not in (None, "All"):
            m = m[m["baseline_for"] == model_filter]
        lo_, hi_ = pd.to_numeric(m["ci_low"], errors="coerce"), pd.to_numeric(m["ci_high"], errors="coerce")
        m = m[lo_.notna() & hi_.notna()]
        if not m.empty:
            inside = (m["actual_price"] >= lo_[m.index]) & (m["actual_price"] <= hi_[m.index])
            hits, n = int(inside.sum()), len(m)
            lo, hi = wilson_interval(hits, n)
            rows.append({"label": "Market 90%", "target": 0.90, "n": n, "hits": hits, "rate": hits / n,
                         "lo": lo, "hi": hi, "market": True})
    return pd.DataFrame(rows, columns=["label", "target", "n", "hits", "rate", "lo", "hi", "market"])

def coverage_comparison(graded, model_filter="All"):
    """What each coverage level earned on the SAME trades: every traded
    condor plus its coverage shadows, kept only where all levels settled
    (a level the chain couldn't support that day drops that trade from
    the comparison). Returns (table_df, curves) with curves[label] a
    (trade label, cumulative P&L) frame per level."""
    both = _coverage_rows(graded, model_filter)
    if both.empty:
        return pd.DataFrame(), {}
    keys = ["ticker", "period_key", "source", "tenor", "model"]
    n_levels = both.groupby(keys)["level"].nunique()
    complete = n_levels[n_levels == len(IC_COVERAGE_LEVELS)].index
    both = both.set_index(keys).loc[lambda d: d.index.isin(complete)].reset_index()
    if both.empty:
        return pd.DataFrame(), {}
    rows, curves = [], {}
    groups = [(coverage_label(lvl), both[both["level"] == lvl]) for lvl in sorted(both["level"].unique(), reverse=True)]
    ev = pd.to_numeric(both.get("expected_value"), errors="coerce") if "expected_value" in both.columns else None
    if ev is not None and ev.notna().any():
        b2 = both.assign(_ev=ev.where(both["max_loss"] > 0)).dropna(subset=["_ev"])
        best = b2.loc[b2.groupby(keys)["_ev"].idxmax()]
        if not best.empty:
            groups.append(("Best EV", best))
    for label, d in groups:
        d = d.sort_values(["period_key", "ticker"])
        rows.append({"Shorts outside": f"{label} range" if label != "Best EV" else "Best EV level per trade",
                     "Trades": len(d),
                     "Close Inside Range": f"{d['in_range'].mean() * 100:.0f}%"
                                           + (f" (target {label})" if label != "Best EV" else ""),
                     "Total P&L": f"${d['pnl'].sum():+,.2f}",
                     "Return on Risk": _fmt_pct(return_on_risk(d["pnl"], d["max_loss"].astype(float) * 100)),
                     "Avg P&L / trade": f"${d['pnl'].mean():+,.2f}",
                     "Win Rate": f"{(d['pnl'] > 0).mean() * 100:.0f}%",
                     "Stayed Inside Shorts": f"{d['kept_full_credit'].mean() * 100:.0f}%",
                     "Avg Net Credit": f"${d['net_credit'].mean() * 100:,.2f}",
                     "Worst Trade": f"${d['pnl'].min():+,.2f}"})
        curves[label] = pd.DataFrame({"x": d["period_key"].astype(str) + " · " + d["ticker"],
                                      "cum": d["pnl"].cumsum().values})
    return pd.DataFrame(rows), curves

# ---------------------------------------------------------
# 7f. STRATEGY PERFORMANCE -- strategies, tickers, range levels, combos
# ---------------------------------------------------------
# One frame of every settled condor -- traded ones and their coverage
# shadows -- feeds the whole 'Strategy Performance' area. A strategy is a
# rule that picks ONE condor per model, tenor and period using only what
# was known at trade time; 'All trades' takes every condor. Rules that need
# a number a trade didn't log (expected value before it existed, a
# confidence score) skip that period instead of picking arbitrarily.
PERF_STRATEGIES = [("expected_value", "Best Expected Value"), ("reward_risk", "Best Reward/Risk"),
                   ("net_credit", "Most Profitable"), ("confidence", "Most Confident"), ("all", "All trades")]
PERF_LEVEL_VIEWS = [("traded", "As traded"), ("0.9", "90% range"), ("0.8", "80% range"), ("0.7", "70% range")]
PERF_LOOKBACKS = [("All", "All time"), (5, "Last 5 periods"), (10, "Last 10 periods"), (20, "Last 20 periods"),
                  (40, "Last 40 periods")]
PERF_MEASURES = [("avg", "$ per trade"), ("ror", "% return on risk")]   # what the heatmaps colour by
PERF_MIN_TRADES = 10    # below this a cell / row is flagged as too few to judge

def performance_graded(tenor="All", dte="All", lookback="All"):
    """Settled condors (graded_iron_condor_log) narrowed to the page's
    option-length, days-to-expiry and lookback filters."""
    g = graded_iron_condor_log()
    if g.empty:
        return g
    g = g[g["tenor"].isin(_ic_tenors(tenor)) & g["dte"].map(lambda v: _dte_matches(v, dte))]
    return filter_recent_periods(g, lookback) if not g.empty else g

def performance_trades(graded, model="All"):
    """Every settled model condor and coverage shadow as one row: model,
    range level, whether it was the traded one, its P&L and the numbers the
    strategies rank by (all in $ per contract)."""
    d = _coverage_rows(graded, model)
    if d is None or d.empty:
        return pd.DataFrame()
    d = d.copy()
    d["traded"] = ~d["model_name"].astype(str).str.startswith("Coverage ")
    d["credit"] = d["net_credit"].astype(float) * 100
    d["risk"] = d["max_loss"].astype(float) * 100
    d["rr"] = (d["credit"] / d["risk"]).where(d["risk"] > 0)
    d["conf"] = (pd.to_numeric(d["predicted_return"], errors="coerce").abs()
                 / pd.to_numeric(d["predicted_std"], errors="coerce").replace(0, np.nan))
    d["ev"] = pd.to_numeric(d.get("expected_value"), errors="coerce").where(d["risk"] > 0)
    d["period_key"] = d["period_key"].astype(str)
    return d.sort_values(["period_key", "ticker"]).reset_index(drop=True)

def performance_level(trades, level_view="traded"):
    """The condors one range-level view looks at: the traded ones, or every
    trade at one level (its traded condor or its shadow at that level)."""
    if trades.empty:
        return trades
    if level_view in (None, "traded"):
        return trades[trades["traded"]]
    return trades[trades["level"].round(2) == round(float(level_view), 2)]

def strategy_picks(trades, rule):
    """One condor per (model, tenor, period) by `rule` -- or every condor
    for 'all'. Returns (picks, periods_skipped_for_no_score)."""
    if trades.empty or rule == "all":
        return trades, 0
    col = {"expected_value": "ev", "reward_risk": "rr", "net_credit": "credit", "confidence": "conf"}[rule]
    keys = ["model", "tenor", "period_key"]
    scored = trades.dropna(subset=[col])
    skipped = trades[keys].drop_duplicates().shape[0] - scored[keys].drop_duplicates().shape[0]
    if scored.empty:
        return scored, skipped
    picks = scored.loc[scored.groupby(keys)[col].idxmax()].sort_values(["period_key", "ticker"])
    return picks, skipped

def return_on_risk(pnl, risk):
    """Total P&L / total money put at risk (each condor's max loss, $ per
    contract) -- the capital-weighted return, so strategies that trade
    bigger or smaller condors compare fairly. Condors with no positive max
    loss (bad quotes) are left out. NaN when nothing is at risk."""
    pnl, risk = np.asarray(pnl, dtype=float), np.asarray(risk, dtype=float)
    ok = np.isfinite(pnl) & np.isfinite(risk) & (risk > 0)
    return float(pnl[ok].sum() / risk[ok].sum()) if ok.any() else np.nan

def _fmt_pct(v):
    return "—" if v is None or not np.isfinite(v) else f"{v * 100:+.1f}%"

def performance_stats(d):
    """Headline numbers for a set of settled condors."""
    if d.empty:
        return {"n": 0}
    return {"n": len(d), "total": float(d["pnl"].sum()), "avg": float(d["pnl"].mean()),
            "ror": return_on_risk(d["pnl"], d["risk"]),
            "max_ror": return_on_risk(d["credit"], d["risk"]),
            "win": float((d["pnl"] > 0).mean()), "inside": float(d["in_range"].mean()),
            "kept": float(d["kept_full_credit"].mean()), "credit": float(d["credit"].mean()),
            "worst": float(d["pnl"].min())}

def perf_strategy_comparison(trades):
    """Table + cumulative-P&L curves (by period) for every strategy."""
    rows, curves = [], {}
    for rule, label in PERF_STRATEGIES:
        picks, skipped = strategy_picks(trades, rule)
        st = performance_stats(picks)
        if st["n"] == 0:
            rows.append({"Strategy": label, "Trades": 0, "Total P&L": "—", "Return on Risk": "—",
                         "Max Possible": "—", "Avg / trade": "—", "Win Rate": "—",
                         "Close Inside Range": "—", "Worst": "—",
                         "Note": "nothing to rank by yet" if skipped else "no settled trades"})
            continue
        rows.append({"Strategy": label, "Trades": st["n"], "Total P&L": f"${st['total']:+,.2f}",
                     "Return on Risk": _fmt_pct(st["ror"]), "Max Possible": _fmt_pct(st["max_ror"]),
                     "Avg / trade": f"${st['avg']:+,.2f}", "Win Rate": f"{st['win'] * 100:.0f}%",
                     "Close Inside Range": f"{st['inside'] * 100:.0f}%", "Worst": f"${st['worst']:+,.2f}",
                     "Note": "; ".join(x for x in (
                         f"{skipped} period(s) had no score to rank by" if skipped else "",
                         f"fewer than {PERF_MIN_TRADES} trades" if st["n"] < PERF_MIN_TRADES else "") if x)})
        by_period = picks.groupby("period_key")["pnl"].sum().sort_index()
        curves[label] = by_period.cumsum()
    return pd.DataFrame(rows), curves

def ticker_comparison(trades):
    if trades.empty:
        return pd.DataFrame()
    g = trades.groupby("ticker")
    out = pd.DataFrame({
        "trades": g["pnl"].count(), "total": g["pnl"].sum(), "avg": g["pnl"].mean(),
        "ror": g.apply(lambda x: return_on_risk(x["pnl"], x["risk"]), include_groups=False),
        "win": g["pnl"].apply(lambda x: (x > 0).mean()), "inside": g["in_range"].mean(),
        "kept": g["kept_full_credit"].mean(), "credit": g["credit"].mean(), "worst": g["pnl"].min(),
    }).reset_index().sort_values("total", ascending=False)
    return out

def combo_matrix(trades):
    """Average P&L per trade for every model x strategy (rows) and range
    level (columns: as traded, 90%, 80%, 70%). Returns long-form rows:
    model, strategy, level label, avg, n, total."""
    rows = []
    if trades.empty:
        return pd.DataFrame(columns=["model", "strategy", "level", "avg", "n", "total", "ror"])
    for model in sorted(trades["model"].unique()):
        tm = trades[trades["model"] == model]
        for lv, lv_label in PERF_LEVEL_VIEWS:
            d = performance_level(tm, lv)
            for rule, label in PERF_STRATEGIES:
                picks, _ = strategy_picks(d, rule)
                if picks.empty:
                    continue
                rows.append({"model": model, "strategy": label, "level": lv_label,
                             "avg": float(picks["pnl"].mean()), "n": len(picks), "total": float(picks["pnl"].sum()),
                             "ror": return_on_risk(picks["pnl"], picks["risk"])})
    return pd.DataFrame(rows, columns=["model", "strategy", "level", "avg", "n", "total", "ror"])

def _dte_label(v):
    if pd.isna(v):
        return "?"
    v = int(v)
    return "5+ DTE" if v >= 5 else f"{v} DTE"

def dte_matrix(trades):
    """Every condor by model, days to expiry (rows) and range-level view
    (columns: as traded, 90%, 80%, 70%): trades, average and total P&L,
    win rate and how often the close landed inside the range."""
    cols = ["model", "dte", "level", "n", "avg", "total", "win", "inside", "ror"]
    if trades.empty:
        return pd.DataFrame(columns=cols)
    t = trades.assign(dte_label=trades["dte"].map(_dte_label))
    rows = []
    for model in sorted(t["model"].unique()):
        tm = t[t["model"] == model]
        for lv, lv_label in PERF_LEVEL_VIEWS:
            d = performance_level(tm, lv)
            for dl, g in d.groupby("dte_label"):
                rows.append({"model": model, "dte": dl, "level": lv_label, "n": len(g),
                             "avg": float(g["pnl"].mean()), "total": float(g["pnl"].sum()),
                             "win": float((g["pnl"] > 0).mean()), "inside": float(g["in_range"].mean()),
                             "ror": return_on_risk(g["pnl"], g["risk"])})
    return pd.DataFrame(rows, columns=cols)

# ---------------------------------------------------------
# 7g. RANGE CENTRE -- the forecast's mean, or the price at trade time?
# ---------------------------------------------------------
# Each condor's range is centred on the forecast's predicted move. If that
# predicted move carries no directional skill, shifting the range toward it
# only adds noise and tilts one side closer to a breach. This re-scores
# every settled, traded condor with the SAME width centred on the price at
# trade time instead, so the two centres are compared trade for trade.
CENTRE_LEVELS = [0.70, 0.80, 0.90]

def range_centre_comparison(graded, model="All"):
    """Per centre (forecast / price at trade): trades, closes inside the
    70/80/90% ranges, the average miss (signed, in the range's own σ --
    0 means unbiased) and the typical miss size (RMS, in σ). Plus the
    trade-for-trade split at each trade's own level: how many closes only
    one of the two centres caught. Rows need spot_at_trade (logged since
    trade-time pricing), so older trades are left out."""
    d = _coverage_rows(graded, model)
    if d is None or d.empty:
        return pd.DataFrame(), {}
    d = d[~d["model_name"].astype(str).str.startswith("Coverage ")].copy()
    spot = pd.to_numeric(d.get("spot_at_trade"), errors="coerce")
    d = d[spot.notna() & (spot > 0)]
    if d.empty:
        return pd.DataFrame(), {}
    spot = spot[d.index].astype(float)
    lo, hi = d["ci_low"].astype(float), d["ci_high"].astype(float)
    close = d["actual_price"].astype(float)
    s = (hi - lo) / 2 / d["level"].map(coverage_z)              # the range's own σ, in $
    ok = s > 0
    d, spot, lo, hi, close, s = d[ok], spot[ok], lo[ok], hi[ok], close[ok], s[ok]
    centres = {"Forecast (as traded)": (lo + hi) / 2, "Price at trade time": spot}
    rows, inside_own = [], {}
    for label, c in centres.items():
        u = (close - c) / s
        row = {"Range centred on": label, "Trades": len(d)}
        for lvl in CENTRE_LEVELS:
            row[f"Inside {coverage_label(lvl)}"] = f"{(u.abs() <= coverage_z(lvl)).mean() * 100:.0f}%"
        row["Average miss"] = f"{u.mean():+.2f} σ"
        row["Typical miss (RMS)"] = f"{np.sqrt((u ** 2).mean()):.2f} σ"
        rows.append(row)
        inside_own[label] = (u.abs() <= d["level"].map(coverage_z)).values
    f_in, p_in = inside_own["Forecast (as traded)"], inside_own["Price at trade time"]
    split = {"n": len(d), "only_forecast": int((f_in & ~p_in).sum()), "only_price": int((p_in & ~f_in).sum()),
             "skipped": int((~ok).sum())}
    return pd.DataFrame(rows), split

def range_scaling_comparison(graded):
    """Realized results split by whether the range was scaled to
    time-to-expiry -- the 'Scale range' toggle's own A/B test."""
    if graded.empty:
        return pd.DataFrame()
    g = graded.copy()
    g["Range"] = np.where(g["range_scale"].isna(), "Not scaled (legacy)",
                          np.where((g["range_scale"] - 1.0).abs() > 1e-9, "Scaled to time-to-expiry",
                                   "Not scaled"))
    s = g.groupby("Range").agg(n=("pnl", "count"), total=("pnl", "sum"),
                               win=("pnl", lambda x: (x > 0).mean() * 100),
                               kept=("kept_full_credit", "mean"),
                               credit=("net_credit", "mean")).reset_index()
    return pd.DataFrame({
        "Range": s["Range"], "Graded": s["n"],
        "Total P&L": s["total"].map(lambda v: f"${v:+,.2f}"),
        "Win Rate": s["win"].map(lambda v: f"{v:.0f}%"),
        "Stayed Inside Shorts": (s["kept"] * 100).map(lambda v: f"{v:.0f}%"),
        "Avg Net Credit": (s["credit"] * 100).map(lambda v: f"${v:,.2f}"),
    })
