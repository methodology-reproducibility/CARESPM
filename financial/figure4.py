"""Financial illustration. Run in this directory. Requires internet access to retrieve market prices."""


# ── Imports and environment ──────────────────────────────────────────────────
import os
import io
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from PIL import Image
except ImportError:
    raise ImportError("Missing dependency 'Pillow'. Install with: pip install Pillow")

try:
    import yfinance as yf
except ImportError:
    raise ImportError("Missing dependency 'yfinance'. Install with: pip install yfinance")

np.random.seed(42)
pd.set_option("display.float_format", lambda x: f"{x:,.6f}")

# ── Load ReGENTAD_C.py ───────────────────────────────────────────────────────
def _find_regentad_c() -> Path:
    candidates = [
        Path.cwd() / "ReGENTAD_C.py",
        Path(__file__).parent / "ReGENTAD_C.py" if "__file__" in dir() else None,
    ]
    for c in candidates:
        if c is not None and c.exists():
            return c.resolve()
    raise FileNotFoundError(
        "Could not locate ReGENTAD_C.py. "
        "Run this notebook from the same directory as ReGENTAD_C.py, "
        "or place ReGENTAD_C.py next to the notebook."
    )


REGENTAD_C_PATH = _find_regentad_c()
spec = importlib.util.spec_from_file_location("regentad_c_module", REGENTAD_C_PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

ReGENTAD_C = getattr(module, "ReGENTAD_C", None) or getattr(module, "ReGENTAD")
print(f"Loaded: {REGENTAD_C_PATH}")
print(f"Detector class: {ReGENTAD_C.__name__}")

# ── Shared helper functions ──────────────────────────────────────────────────

def make_windows(values, dates, past_len=50, horizon=1):
    """Build rolling (X_past, Y_future) windows and return their target dates."""
    X_list, Y_list, target_dates = [], [], []
    for t in range(past_len, len(values) - horizon + 1):
        X_list.append(values[t - past_len : t])
        Y_list.append(values[t : t + horizon])
        target_dates.append(dates[t])
    return (
        np.asarray(X_list, dtype=np.float32),
        np.asarray(Y_list, dtype=np.float32),
        pd.DatetimeIndex(target_dates),
    )


def download_prices(tickers, start, end):
    """Download adjusted-close prices one ticker at a time; return cleaned panel."""
    series_map = {}
    for ticker in tickers:
        try:
            raw = yf.download(
                ticker,
                start=str(pd.Timestamp(start).date()),
                end=str((pd.Timestamp(end) + pd.Timedelta(days=1)).date()),
                progress=False,
                auto_adjust=False,
                threads=False,
            )
            if raw is None or raw.empty:
                continue
            col = "Adj Close" if "Adj Close" in raw.columns else "Close"
            s = raw[col].copy()
            s.name = ticker
            series_map[ticker] = s
        except Exception:
            pass
    if not series_map:
        raise RuntimeError("No data downloaded.")
    prices = pd.concat(series_map.values(), axis=1).sort_index()
    prices = prices.loc[
        (prices.index >= pd.Timestamp(start))
        & (prices.index <= pd.Timestamp(end))
    ]
    # drop tickers with > 10 % missing
    keep = prices.columns[prices.isna().mean() <= 0.10]
    prices = prices[keep].ffill().dropna()
    return prices


def _shade_anomalies(ax, dates):
    """Shade runs of trading dates marked by the detector's red dots."""
    import matplotlib.dates as mdates

    days = mdates.date2num(pd.DatetimeIndex(dates).to_pydatetime())
    for dots in ax.collections:
        if dots.get_label() != "Predicted anomaly":
            continue
        marked = np.ma.asarray(dots.get_offsets()[:, 0]).compressed()
        flagged = np.isin(days, marked)
        edges = np.flatnonzero(np.diff(np.r_[False, flagged, False]))
        limits = ax.get_xlim()
        for first, stop in edges.reshape(-1, 2):
            # Half-day margins give isolated detections a visible band.
            ax.axvspan(days[first] - 0.5, days[stop - 1] + 0.5,
                       facecolor="red", edgecolor="red", linewidth=0.6,
                       alpha=0.14, zorder=0)
        ax.set_xlim(limits)
        break


def capture_factor_plot(model, Xp, scores, dates, y_pred, start, end, feature_names):
    """
    Capture the factor-attribution figure for the first detected anomaly
    inside [start, end].  Falls back to the highest-scoring window if no
    anomaly is flagged in that window.

    scores / dates / y_pred may span a longer period than [start, end];
    the full series is passed to factor_contribution so the score panel
    shows the complete history.

    Returns a PIL Image.
    """
    mask = (np.asarray(dates) >= np.datetime64(start)) & (
        np.asarray(dates) <= np.datetime64(end)
    )
    idx_candidates = np.where((y_pred == 1) & mask)[0]

    if len(idx_candidates) == 0:
        print(f"No detections in [{start}, {end}]. Using highest-scoring window in that range.")
        candidates_all = np.where(mask)[0]
        if len(candidates_all) == 0:
            raise ValueError(f"No windows at all in [{start}, {end}].")
        idx = int(candidates_all[np.argmax(scores[candidates_all])])
    else:
        idx = int(idx_candidates[0])

    print(f"  Attribution window date: {pd.Timestamp(dates[idx]).date()}, score={scores[idx]:.4f}")

    _orig_show = plt.show
    try:
        plt.show = lambda *a, **kw: None          # suppress inline display
        model.factor_contribution(
            Xp[idx],
            scores=scores,
            indices=dates,
            t_idx=idx,
            top_k=10,
            plot=True,
            feature_names=feature_names,
        )
        fig = plt.gcf()
        _shade_anomalies(fig.axes[0], dates)
        # Use the manuscript name in both Figure 4 legends.
        for text in fig.axes[0].get_legend().get_texts():
            if text.get_text() == "ReGEN-TAD score (scaled)":
                text.set_text("CARESPM score (scaled)")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
        plt.close(fig)
        buf.seek(0)
        panel = Image.open(buf).copy()
        panel.info["figure4_shaded"] = True
        return panel
    finally:
        plt.show = _orig_show

DOW30 = [
    "AAPL", "AMGN", "AMZN", "AXP", "BA",  "CAT", "CRM", "CSCO", "CVX", "DIS",
    "GE",   "GS",   "HD",   "HON", "IBM", "JNJ", "JPM", "KO",  "MCD", "MRK",
    "MSFT", "NKE",  "NVDA", "PG",  "SHW", "TRV", "UNH", "V",   "VZ",  "WMT",
]

COVID_PAST_LEN = 36
COVID_HORIZON  = 1
COVID_WINDOW_START = "2020-02-20"
COVID_WINDOW_END   = "2020-04-30"

print("Downloading DOW-30 prices (2016–2022) …")
prices_covid = download_prices(DOW30, "2016-01-01", "2022-12-31")
print(f"  Price panel: {prices_covid.shape}  ({prices_covid.index.min().date()} – {prices_covid.index.max().date()})")

returns_covid = prices_covid.pct_change().replace([np.inf, -np.inf], np.nan).dropna().astype(np.float32)
features_covid = list(returns_covid.columns)
print(f"  Return panel: {returns_covid.shape},  tickers retained: {len(features_covid)}")

Xp_covid, Yf_covid, dates_covid = make_windows(
    returns_covid.values, returns_covid.index,
    past_len=COVID_PAST_LEN, horizon=COVID_HORIZON,
)
print(f"  Windows: X={Xp_covid.shape}, Y={Yf_covid.shape}")

print("Training ReGENTAD-C on COVID panel …")
model_covid = ReGENTAD_C(
    past_len=COVID_PAST_LEN,
    horizon=COVID_HORIZON,
    n_features=Xp_covid.shape[2],
    decision_rule="rank",
    rank_top_frac=0.052,
    rank_dilate=1,
    smooth_span=3,
    random_state=42,
)
model_covid.fit(Xp_covid, Yf_covid, epochs=40, batch_size=64, verbose=0)
print("  Fit complete.")

pred_covid, scores_covid = model_covid.predict(
    Xp_covid, Yf_covid, return_scores=True
)
pred_covid  = np.asarray(pred_covid,  dtype=int)
scores_covid = np.asarray(scores_covid, dtype=float)

mask_event = (
    (dates_covid >= COVID_WINDOW_START) &
    (dates_covid <= COVID_WINDOW_END)
)
n_det = int((pred_covid[mask_event] == 1).sum())
print(f"  Detections inside COVID window: {n_det} / {mask_event.sum()}")

print("  Capturing COVID attribution plot …")
img_covid = capture_factor_plot(
    model_covid, Xp_covid, scores_covid, dates_covid, pred_covid,
    COVID_WINDOW_START, COVID_WINDOW_END, features_covid,
)
print("  Done.")

NDQ_TICKERS = [
    # Mega-cap tech / consumer
    "AAPL", "MSFT", "NVDA", "AMZN", "META",  "GOOGL", "GOOG",  "TSLA",  "AVGO",  "COST",
    # Semiconductors / hardware
    "NFLX", "ASML", "AMD",  "TMUS", "ISRG",  "TXN",   "QCOM",  "INTU",  "AMGN",  "CMCSA",
    # Software / services
    "PEP",  "AMAT", "BKNG", "HON",  "VRTX",  "ADI",   "REGN",  "GILD",  "SBUX",  "PANW",
    # More semis + enterprise SW
    "MDLZ", "MU",   "LRCX", "SNPS", "CDNS",  "KLAC",  "MELI",  "ADP",   "CRWD",  "ORLY",
    # Industrials / transport / retail
    "CSX",  "CTAS", "FTNT", "MNST", "WDAY",  "PCAR",  "ADSK",  "CPRT",  "ROST",  "IDXX",
    # Mid-cap tech / biotech
    "MRVL", "FAST", "ODFL", "KDP",  "PAYX",  "DXCM",  "VRSK",  "GEHC",  "CEG",   "TTD",
    # Cloud / security / analytics
    "ON",   "ZS",   "TEAM", "NXPI", "FANG",  "EXC",   "XEL",   "BIIB",  "DDOG",  "ILMN",
    # Diversified
    "CDW",  "CCEP", "WBD",  "ULTA", "ROP",   "ANSS",  "ALGN",  "CHTR",  "MRNA",  "DLTR",
    # Consumer / fintech / newer additions
    "LULU", "ZM",   "EBAY", "INTC", "TTWO",  "ABNB",  "APP",   "MDB",   "PYPL",  "MCHP",
    # Remaining / tail
    "SMCI", "SIRI", "NTAP", "OKTA", "FOXA",  "RIVN",  "GFS",   "ENPH",  "DOCU",  "HOOD",
]




NDQ_PAST_LEN = 50
NDQ_HORIZON  = 1

DOWNLOAD_START = pd.Timestamp("2021-01-01")
TRAIN_START    = pd.Timestamp("2022-01-01")
TRAIN_END      = pd.Timestamp("2025-12-31")
TEST_START     = pd.Timestamp("2026-01-01")
TEST_END       = min(pd.Timestamp.today().normalize(), pd.Timestamp("2026-12-31"))

if TEST_END < TEST_START:
    raise RuntimeError("No 2026 dates available yet.")

print(f"Downloading Nasdaq-100 prices ({DOWNLOAD_START.date()} – {TEST_END.date()}) …")
print(f"  Attempting {len(NDQ_TICKERS)} tickers (failures are dropped automatically)")
prices_ndq = download_prices(NDQ_TICKERS, DOWNLOAD_START, TEST_END)
print(f"  Price panel: {prices_ndq.shape}  ({prices_ndq.index.min().date()} – {prices_ndq.index.max().date()})")
print(f"  Tickers retained: {list(prices_ndq.columns)}")

returns_ndq = prices_ndq.pct_change().replace([np.inf, -np.inf], np.nan).dropna().astype(np.float32)
features_ndq = list(returns_ndq.columns)
print(f"\n  Return panel: {returns_ndq.shape}")

X_all, Y_all, target_dates = make_windows(
    returns_ndq.values, returns_ndq.index,
    past_len=NDQ_PAST_LEN, horizon=NDQ_HORIZON,
)
print(f"  All windows: X={X_all.shape}, target range: {target_dates.min().date()} – {target_dates.max().date()}")

train_mask = (target_dates >= TRAIN_START) & (target_dates <= TRAIN_END)
test_mask  = (target_dates >= TEST_START)  & (target_dates <= TEST_END)

X_train, Y_train = X_all[train_mask], Y_all[train_mask]
X_test,  Y_test  = X_all[test_mask],  Y_all[test_mask]
train_dates      = target_dates[train_mask]
test_dates       = target_dates[test_mask]

print(f"\n  Train: {len(X_train)} windows ({train_dates.min().date()} – {train_dates.max().date()})")
print(f"  Test:  {len(X_test)}  windows ({test_dates.min().date()}  – {test_dates.max().date()})")

print("\nTraining ReGENTAD-C on 2022-2025 windows …")
model_2026 = ReGENTAD_C(
    past_len=NDQ_PAST_LEN,
    horizon=NDQ_HORIZON,
    n_features=X_train.shape[2],
    decision_rule="rank",
    rank_top_frac=0.052,
    rank_dilate=1,
    smooth_span=3,
    random_state=42,
    llm_provider="groq",
    llm_model="llama-3.3-70b-versatile",
    llm_enabled=False,
    llm_only_flagged_default=True,
    default_context_text="",
)
model_2026.fit(
    X_train, Y_train,
    epochs=40,
    batch_size=min(64, len(X_train)),
    verbose=0,
    purify=True,
)
print("  Fit complete.")

# Score the full 2025+2026 window so the attribution plot shows the complete
# history. Return parts and metadata too for semantic interpretation.
X_full     = np.concatenate([X_train, X_test], axis=0)
Y_full     = np.concatenate([Y_train, Y_test], axis=0)
dates_full = train_dates.append(test_dates)

pred_full, scores_full, parts_full, metadata_full = model_2026.predict(
    X_full, Y_full,
    return_scores=True,
    return_parts=True,
    return_metadata=True,
)
pred_full  = np.asarray(pred_full,  dtype=int)
scores_full = np.asarray(scores_full, dtype=float)
parts_full  = {k: np.asarray(v, dtype=float) for k, v in parts_full.items()}

# Slice the 2026 test portion for semantic interpretation
n_train     = len(X_train)
pred_test   = pred_full[n_train:]
scores_test = scores_full[n_train:]
parts_test  = {k: v[n_train:] for k, v in parts_full.items()}

n_flagged = int(pred_test.sum())
print(f"\n  Flagged anomalies in 2026: {n_flagged} / {len(pred_test)}")
print(f"  Max score in 2026: {scores_test.max():.4f}  |  Overall max: {scores_full.max():.4f}")

print("\n  Capturing 2026 attribution plot …")
img_2026 = capture_factor_plot(
    model_2026, X_full, scores_full, dates_full, pred_full,
    str(TEST_START.date()), str(TEST_END.date()), features_ndq,
)
print("  Done.")

# Recover missing panels from existing predictions without retraining.
def _figure4_panel(image_name, inputs, section):
    state = globals()
    # Rebuild older, unshaded panels from the existing predictions.
    if getattr(state.get(image_name), "info", {}).get("figure4_shaded"):
        return state[image_name]
    if "capture_factor_plot" not in state:
        raise RuntimeError("Run the setup cells through Shared helper functions first.")
    missing = [name for name in inputs if state.get(name) is None]
    if missing:
        raise RuntimeError(
            f"Run the data and training cells under {section}, then retry this cell. "
            f"Missing variables: {', '.join(missing)}"
        )
    return capture_factor_plot(*(state[name] for name in inputs))

img_covid = _figure4_panel(
    "img_covid",
    ("model_covid", "Xp_covid", "scores_covid", "dates_covid", "pred_covid",
     "COVID_WINDOW_START", "COVID_WINDOW_END", "features_covid"),
    "Panel A — COVID-19 Crash",
)
img_2026 = _figure4_panel(
    "img_2026",
    ("model_2026", "X_full", "scores_full", "dates_full", "pred_full",
     "TEST_START", "TEST_END", "features_ndq"),
    "Panel B — 2026 Market Stress",
)

OUT_PATH = Path.cwd() / "covid_2026.png"

fig, axes = plt.subplots(1, 2, figsize=(20, 8))

axes[0].imshow(img_covid)
axes[0].set_title("COVID-19 Crash (DOW-30)", fontsize=14, fontweight="bold")
axes[0].axis("off")

axes[1].imshow(img_2026)
axes[1].set_title("2026 Market Stress (Nasdaq-100)", fontsize=14, fontweight="bold")
axes[1].axis("off")

plt.tight_layout()
fig.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
plt.show()

print(f"\nSaved: {OUT_PATH}")
