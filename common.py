"""common.py - shared data loading, modelling and forecasting code.

Used by app.py (the Streamlit dashboard) and generate_data.py (synthetic data).
Design rules taken from the proposal:
  * load the CSV with keep_default_na=False so "None" and "Not applicable" stay categories
  * eight predictors, all known at the start of the pay-out cycle
  * chronological split (train on earlier cycles, hold out a later cycle)
  * recall of the positive class is the primary metric
  * Random Forest is dropped when there are too few events (people), ARIMA when the series is short
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

import rules

SEED = 42
DATA_FILE = Path(__file__).parent / "synthetic_socpen_1050x25.csv"

COLUMNS = [
    "record_id", "pseudo_id", "period", "cycle_index", "barangay", "purok",
    "age", "age_group", "sex", "tenure_months", "living_arrangement",
    "mobility_limited", "authorized_rep_on_file", "travel_time_cat",
    "payouts_missed_prior4", "months_since_last_validation", "validation_overdue",
    "payout_status", "discontinuation_type", "discontinuation_reason",
    "discontinuation_date", "replacement_date", "admin_discont_next2",
    "predicted_risk", "priority_score",
]
NUMERIC_COLS = [
    "cycle_index", "age", "tenure_months", "mobility_limited", "authorized_rep_on_file",
    "payouts_missed_prior4", "months_since_last_validation", "validation_overdue",
    "admin_discont_next2", "predicted_risk", "priority_score",
]
# Roles used by the data dictionary in module 1.
ROLES = {
    "record_id": "ID", "pseudo_id": "ID", "period": "Group", "cycle_index": "Group",
    "barangay": "Group", "purok": "Group (authorized staff only)",
    "age": "Predictor", "age_group": "Display / fairness audit", "sex": "Display / fairness audit",
    "tenure_months": "Predictor", "living_arrangement": "Predictor",
    "mobility_limited": "Predictor", "authorized_rep_on_file": "Predictor",
    "travel_time_cat": "Predictor", "payouts_missed_prior4": "Predictor",
    "months_since_last_validation": "Predictor", "validation_overdue": "Derived flag (priority score)",
    "payout_status": "Outcome (never a predictor)", "discontinuation_type": "Outcome (never a predictor)",
    "discontinuation_reason": "Outcome (never a predictor)", "discontinuation_date": "Outcome (never a predictor)",
    "replacement_date": "Outcome (time series only)", "admin_discont_next2": "Target",
    "predicted_risk": "Model output (illustrative)", "priority_score": "Model output (illustrative)",
}
# Columns that are blank by design.
BLANK_BY_DESIGN = ["discontinuation_date", "replacement_date", "discontinuation_reason"]

PREDICTORS = [
    "age", "tenure_months", "living_arrangement", "mobility_limited",
    "authorized_rep_on_file", "travel_time_cat", "payouts_missed_prior4",
    "months_since_last_validation",
]
TRAVEL_ORDER = {"Near": 0, "Mid": 1, "Far": 2}
FEATURE_LABELS = {
    "age": "Older age",
    "tenure_months": "Months on the SocPen list",
    "living_spouse_only": "Living with spouse only (vs alone)",
    "living_children_relatives": "Living with children or relatives (vs alone)",
    "mobility_limited": "Limited mobility",
    "authorized_rep_on_file": "Authorized representative on file",
    "travel_time_ord": "Longer travel time to pay-out venue",
    "payouts_missed_prior4": "Missed pay-outs in the previous four cycles",
    "months_since_last_validation": "Longer time since last validation",
}
TARGET_OPTIONS = {
    "Administrative discontinuation (provisional target)": "admin",
    "Any discontinuation, all types (sensitivity run)": "any",
}


# ----------------------------------------------------------------------------
# Loading and preparation
# ----------------------------------------------------------------------------
def load_data(source=None) -> pd.DataFrame:
    """Read the CSV (path or uploaded file) with keep_default_na=False."""
    df = pd.read_csv(source or DATA_FILE, keep_default_na=False, dtype=str)
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def missing_columns(df: pd.DataFrame) -> list[str]:
    """Columns the dashboard needs that are not in the file."""
    needed = [c for c in COLUMNS if c not in ("predicted_risk", "priority_score")]
    return [c for c in needed if c not in df.columns]


def period_order(df: pd.DataFrame) -> list[str]:
    return list(df.drop_duplicates("cycle_index").sort_values("cycle_index")["period"])


def design_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Eight predictors -> numeric design matrix (ordinal travel time, dummy living arrangement)."""
    X = pd.DataFrame(index=df.index)
    X["age"] = df["age"].astype(float)
    X["tenure_months"] = df["tenure_months"].astype(float)
    X["living_spouse_only"] = (df["living_arrangement"] == "With spouse only").astype(float)
    X["living_children_relatives"] = (df["living_arrangement"] == "With children or relatives").astype(float)
    X["mobility_limited"] = df["mobility_limited"].astype(float)
    X["authorized_rep_on_file"] = df["authorized_rep_on_file"].astype(float)
    X["travel_time_ord"] = df["travel_time_cat"].map(TRAVEL_ORDER).fillna(0).astype(float)
    X["payouts_missed_prior4"] = df["payouts_missed_prior4"].astype(float)
    X["months_since_last_validation"] = df["months_since_last_validation"].astype(float)
    return X


def build_target(df: pd.DataFrame, kind: str = "admin") -> pd.Series:
    """Target for each row.

    admin: the file's admin_discont_next2 (1 = administrative discontinuation in the
           next two cycles, i.e. cycle t+1 or t+2).
    any:   1 if ANY discontinuation (death, eligibility-related or administrative)
           happens in cycle t+1 or t+2 (sensitivity run).
    """
    if kind == "admin":
        return df["admin_discont_next2"].fillna(0).astype(int)
    gone = df.loc[df["discontinuation_type"] != "None", ["pseudo_id", "cycle_index"]]
    keys = set(zip(gone["pseudo_id"], gone["cycle_index"].astype(int)))
    return pd.Series(
        [int((p, int(c) + 1) in keys or (p, int(c) + 2) in keys)
         for p, c in zip(df["pseudo_id"], df["cycle_index"])],
        index=df.index,
    )


def split_masks(df: pd.DataFrame) -> dict:
    """Chronological split. The last two cycles have an incomplete outcome window and are
    excluded; the last complete cycle is the hold-out; rows with a discontinuation in the
    current cycle are not at risk for the next two cycles and are left out."""
    n = int(df["cycle_index"].max())
    last_complete = n - 2
    at_risk = df["discontinuation_type"] == "None"
    train = at_risk & (df["cycle_index"] < last_complete)
    hold = at_risk & (df["cycle_index"] == last_complete)
    return {"train": train, "hold": hold, "last_complete": last_complete, "n_cycles": n}


def events_by_person(df: pd.DataFrame, y: pd.Series, mask: pd.Series) -> int:
    """Number of distinct people with at least one positive row (events are counted by person)."""
    return int(df.loc[mask & (y == 1), "pseudo_id"].nunique())


# ----------------------------------------------------------------------------
# Classification
# ----------------------------------------------------------------------------
def _new_models(include_rf: bool) -> dict:
    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000),
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=3, min_samples_leaf=15, class_weight="balanced", random_state=SEED
        ),
    }
    if include_rf:
        models["Random Forest"] = RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
            random_state=SEED, n_jobs=1,
        )
    return models


def fit_models(df: pd.DataFrame, target_kind: str = "admin") -> dict:
    """Fit Logistic Regression (baseline), Decision Tree and, if allowed, Random Forest."""
    y = build_target(df, target_kind)
    sp = split_masks(df)
    X = design_matrix(df)
    res = {
        "ok": False, "message": "", "models": {}, "skipped": {}, "y": y,
        "train": sp["train"], "hold": sp["hold"], "last_complete": sp["last_complete"],
        "n_train_events": events_by_person(df, y, sp["train"]),
        "n_train_pos_rows": int(y[sp["train"]].sum()),
        "n_hold_pos_rows": int(y[sp["hold"]].sum()),
        "features": list(X.columns),
    }
    if sp["train"].sum() == 0 or sp["hold"].sum() == 0:
        res["message"] = "Not enough periods for a chronological split (need at least 4 cycles)."
        return res
    if y[sp["train"]].nunique() < 2:
        res["message"] = "The training periods contain only one class, so no model can be fitted."
        return res
    include_rf = res["n_train_events"] >= rules.MIN_EVENTS_FOR_RF
    if not include_rf:
        res["skipped"]["Random Forest"] = (
            f"Not fitted: {res['n_train_events']} training events (people), "
            f"minimum is {rules.MIN_EVENTS_FOR_RF}."
        )
    for name, model in _new_models(include_rf).items():
        model.fit(X[sp["train"]], y[sp["train"]])
        res["models"][name] = model
    res["ok"] = True
    return res


def evaluate(model, X: pd.DataFrame, y: pd.Series, threshold: float = 0.5) -> dict:
    """Metrics on a set of rows. Recall of the positive class is the primary metric."""
    p = model.predict_proba(X)[:, 1]
    pred = (p >= threshold).astype(int)
    two = y.nunique() == 2
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "Recall": recall_score(y, pred, zero_division=0),
        "Precision": precision_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "PR-AUC": average_precision_score(y, p) if two else np.nan,
        "ROC-AUC": roc_auc_score(y, p) if two else np.nan,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "proba": p, "pred": pred,
    }


def bootstrap_recall_ci(y, pred, groups, n_boot: int = 300, seed: int = SEED):
    """95% bootstrap interval for recall; resamples PEOPLE, not rows."""
    y, pred, groups = np.asarray(y), np.asarray(pred), np.asarray(groups)
    if y.sum() == 0:
        return None
    ids = pd.unique(groups)
    index = {g: np.where(groups == g)[0] for g in ids}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        rows = np.concatenate([index[g] for g in rng.choice(ids, size=len(ids), replace=True)])
        pos = y[rows] == 1
        if pos.sum() > 0:
            vals.append(pred[rows][pos].mean())
    if not vals:
        return None
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def fairness_table(df_hold: pd.DataFrame, y_hold: pd.Series, pred: np.ndarray) -> pd.DataFrame:
    """Recall by sex, age group, barangay and mobility. Groups with < 5 positives are masked."""
    rows = []
    for col in ["sex", "age_group", "barangay", "mobility_limited"]:
        for val in sorted(df_hold[col].unique(), key=str):
            m = (df_hold[col] == val).to_numpy()
            pos = int(((y_hold.to_numpy() == 1) & m).sum())
            if pos >= rules.MIN_CELL:
                rec = f"{pred[m & (y_hold.to_numpy() == 1)].mean():.2f}"
            else:
                rec = "masked"
            rows.append({"Group": col, "Value": str(val), "Positives": str(rules.mask_count(pos)), "Recall": rec})
    return pd.DataFrame(rows)


def importance_table(model, X: pd.DataFrame, y: pd.Series, n_repeats: int = 20) -> pd.DataFrame:
    """Permutation importance on the hold-out (outcome fields are never in X)."""
    if y.sum() == 0:
        return pd.DataFrame(columns=["feature", "importance", "direction"])
    r = permutation_importance(
        model, X, y, scoring="average_precision", n_repeats=n_repeats, random_state=SEED
    )
    out = pd.DataFrame({"feature": X.columns, "importance": r.importances_mean})
    coefs = linear_directions(model, list(X.columns))
    out["direction"] = out["feature"].map(coefs)
    return out.sort_values("importance", ascending=False).reset_index(drop=True)


def linear_directions(model, feature_names: list[str]) -> dict:
    """Sign of each standardized logistic coefficient: +1 = higher risk, -1 = lower, 0 = unknown."""
    try:
        lr = model.steps[-1][1] if hasattr(model, "steps") else model
        coef = lr.coef_[0]
        return {f: (1 if c > 0 else -1) for f, c in zip(feature_names, coef)}
    except Exception:
        return {f: 0 for f in feature_names}


def tree_rules(tree: DecisionTreeClassifier, feature_names: list[str]) -> str:
    return export_text(tree, feature_names=list(feature_names))


def score_all(df: pd.DataFrame, target_kind: str = "admin", model_name: str = "Logistic Regression"):
    """Predicted probability for every row from the chosen fitted model (None if not fitted)."""
    fit = fit_models(df, target_kind)
    if not fit["ok"]:
        return fit, pd.Series(np.nan, index=df.index)
    name = model_name if model_name in fit["models"] else "Logistic Regression"
    p = fit["models"][name].predict_proba(design_matrix(df))[:, 1]
    return fit, pd.Series(p, index=df.index)


# ----------------------------------------------------------------------------
# Quarterly series and forecasting
# ----------------------------------------------------------------------------
SERIES_NAMES = [
    "Administrative discontinuations", "Death discontinuations",
    "Eligibility-related discontinuations", "Unclaimed pay-outs", "Replacements filled",
]


def quarterly_series(df: pd.DataFrame) -> pd.DataFrame:
    """Counts per quarter built from the same records as the classifier."""
    periods = period_order(df)
    s = pd.DataFrame(index=periods)
    for label, typ in [("Administrative discontinuations", "Administrative"),
                       ("Death discontinuations", "Death"),
                       ("Eligibility-related discontinuations", "Eligibility-related")]:
        s[label] = df[df["discontinuation_type"] == typ].groupby("period").size().reindex(periods).fillna(0)
    s["Unclaimed pay-outs"] = df[df["payout_status"] == "Unclaimed"].groupby("period").size().reindex(periods).fillna(0)
    dates = pd.to_datetime(df["replacement_date"], errors="coerce").dropna()
    lab = dates.dt.year.astype(str) + "-Q" + dates.dt.quarter.astype(str)
    s["Replacements filled"] = lab.value_counts().reindex(periods).fillna(0)
    return s.astype(int)


def next_periods(last_period: str, h: int) -> list[str]:
    year, q = int(last_period[:4]), int(last_period[-1])
    out = []
    for _ in range(h):
        q += 1
        if q == 5:
            year, q = year + 1, 1
        out.append(f"{year}-Q{q}")
    return out


def _ses_fit(y: np.ndarray):
    """Simple exponential smoothing (non-seasonal ETS): grid search alpha, return alpha, level, sigma."""
    best_sse, best_a = np.inf, 0.5
    for a in np.linspace(0.05, 1.0, 20):
        lvl, sse = y[0], 0.0
        for v in y[1:]:
            sse += (v - lvl) ** 2
            lvl = a * v + (1 - a) * lvl
        if sse < best_sse:
            best_sse, best_a = sse, a
    lvl, res = y[0], []
    for v in y[1:]:
        res.append(v - lvl)
        lvl = best_a * v + (1 - best_a) * lvl
    sigma = float(np.std(res, ddof=1)) if len(res) > 2 else 0.0
    return best_a, float(lvl), sigma


def _forecast_one(name: str, y: np.ndarray, h: int):
    """Point forecast and approximate standard errors for horizons 1..h. None if the model cannot run."""
    n = len(y)
    steps = np.arange(1, h + 1)
    if name == "Naive":
        sigma = float(np.std(np.diff(y), ddof=1)) if n > 3 else 0.0
        return np.repeat(y[-1], h).astype(float), sigma * np.sqrt(steps)
    if name == "Seasonal naive":
        if n < 4:
            return None
        sigma = float(np.std(y[4:] - y[:-4], ddof=1)) if n > 6 else float(np.std(y, ddof=1))
        mean = np.array([y[n - 4 + ((k - 1) % 4)] for k in steps], dtype=float)
        return mean, sigma * np.sqrt(((steps - 1) // 4) + 1)
    if name == "ETS (simple exponential smoothing)":
        if n < 4:
            return None
        a, lvl, sigma = _ses_fit(y.astype(float))
        return np.repeat(lvl, h).astype(float), sigma * np.sqrt(1 + (steps - 1) * a ** 2)
    if name == "ARIMA(0,1,1)":
        if n < rules.MIN_QUARTERS_FOR_ARIMA:
            return None
        try:
            from statsmodels.tsa.arima.model import ARIMA
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = ARIMA(y.astype(float), order=(0, 1, 1)).fit()
                fc = fit.get_forecast(h)
            return np.asarray(fc.predicted_mean, dtype=float), np.asarray(fc.se_mean, dtype=float)
        except Exception:
            return None
    return None


FORECAST_MODELS = ["Naive", "Seasonal naive", "ETS (simple exponential smoothing)", "ARIMA(0,1,1)"]


def evaluate_forecasts(y: np.ndarray) -> pd.DataFrame:
    """Rolling-origin one-step-ahead evaluation. MASE here = MAE of the model / MAE of the naive
    forecast on the same targets, so a value below 1 means the model beats the naive baseline."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    targets = list(range(4, n))
    rows = []
    errs = {m: [] for m in FORECAST_MODELS}
    for t in targets:
        for m in FORECAST_MODELS:
            fc = _forecast_one(m, y[:t], 1)
            if fc is not None:
                errs[m].append(abs(y[t] - fc[0][0]))
    naive_mae = np.mean(errs["Naive"]) if errs["Naive"] else np.nan
    for m in FORECAST_MODELS:
        e = errs[m]
        full = len(e) == len(targets) and len(e) > 0
        if full:
            mae = float(np.mean(e))
            mase = mae / naive_mae if naive_mae and naive_mae > 0 else np.nan
            rows.append({"Model": m, "MAE": round(mae, 2), "MASE": round(mase, 2) if mase == mase else np.nan,
                         "Fitted": "yes"})
        else:
            rows.append({"Model": m, "MAE": np.nan, "MASE": np.nan, "Fitted": "no (too few quarters)"})
    return pd.DataFrame(rows)


def forecast_series(y: np.ndarray, last_period: str, h: int = 4) -> dict:
    """Pick the model by rolling-origin MASE (accepted only if MASE < 1, else naive) and forecast h quarters."""
    y = np.asarray(y, dtype=float)
    table = evaluate_forecasts(y)
    chosen = "Naive"
    cand = table[(table["Fitted"] == "yes") & (table["Model"] != "Naive") & (table["MASE"] < 1)]
    if not cand.empty:
        chosen = cand.sort_values("MASE").iloc[0]["Model"]
    mean, se = _forecast_one(chosen, y, h)
    z80, z95 = 1.2816, 1.96
    fc = pd.DataFrame({
        "period": next_periods(last_period, h),
        "forecast": mean,
        "lo80": np.clip(mean - z80 * se, 0, None), "hi80": mean + z80 * se,
        "lo95": np.clip(mean - z95 * se, 0, None), "hi95": mean + z95 * se,
    })
    return {
        "table": table, "chosen": chosen, "forecast": fc,
        "indicative": len(y) < rules.INDICATIVE_BELOW_QUARTERS,
    }
