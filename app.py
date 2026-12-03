"""app.py - Streamlit dashboard: Senior Citizen Benefit Discontinuation Risk Profiling and
Forecasting, Rosario, Agusan del Sur (Capstone Project 1, Title 1).

Run locally:   streamlit run app.py
Six modules (tabs): 1 Data Exploration, 2 Data Mining Analysis, 3 Interactive Visualization,
4 Interpretation and Insights, 5 Decision Support, 6 Reporting.

The dashboard is a SCREENING AID. It never delists, suspends or removes anyone.
"""
import io
import math
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import common
import rules

st.set_page_config(page_title="SocPen Risk Dashboard - Rosario", layout="wide")

AGE_ORDER = ["60-64", "65-69", "70-74", "75-79", "80+"]
TIER_ORDER = ["High", "Medium", "Low"]
TIER_COLORS = {"High": "#c0392b", "Medium": "#e6a23c", "Low": "#5b9bd5"}


# ----------------------------------------------------------------------------
# Cached helpers
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_cached(file_bytes):
    return common.load_data(io.BytesIO(file_bytes) if file_bytes else None)


@st.cache_data(show_spinner="Fitting models...")
def fit_cached(df, kind):
    return common.fit_models(df, kind)


@st.cache_data(show_spinner=False)
def importance_cached(df, kind, model_name):
    fit = common.fit_models(df, kind)
    X = common.design_matrix(df)
    h = fit["hold"]
    return common.importance_table(fit["models"][model_name], X[h], fit["y"][h])


def staff_ok():
    """Authorized-staff view. If a STAFF_PIN secret exists the viewer must type it.
    Replace with a real login before any real data is used."""
    try:
        pin = st.secrets.get("STAFF_PIN")
    except Exception:
        pin = None
    if not pin:
        return True
    return st.sidebar.text_input("Staff PIN (authorized view)", type="password") == str(pin)


def log_export(name):
    log = st.session_state.setdefault("export_log", [])
    log.append({"user": "authorized staff (login not implemented)", "file": name,
                "time": datetime.now().strftime("%Y-%m-%d %H:%M")})


def build_pdf(title, lines):
    """Very small PDF summary (needs fpdf2). Returns bytes, or None if fpdf2 is missing."""
    try:
        from fpdf import FPDF
    except Exception:
        return None
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.multi_cell(0, 8, title.encode("latin-1", "replace").decode("latin-1"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=10)
    for line in lines:
        pdf.multi_cell(0, 6, line.encode("latin-1", "replace").decode("latin-1"), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.sidebar.header("Data source")
upload = st.sidebar.file_uploader("Upload a CSV with the same 25 columns (optional)", type="csv")
df = load_cached(upload.getvalue() if upload else None)
st.sidebar.caption("Default: synthetic_socpen_1050x25.csv (synthetic demonstration data).")

missing = common.missing_columns(df)
if missing:
    st.error("The file is missing required columns: " + ", ".join(missing))
    st.stop()

authorized = staff_ok()

st.sidebar.header("Target and model")
target_label = st.sidebar.selectbox("Target", list(common.TARGET_OPTIONS))
target_kind = common.TARGET_OPTIONS[target_label]
fit = fit_cached(df, target_kind)
model_names = list(fit["models"]) if fit["ok"] else []
score_model = st.sidebar.selectbox("Scoring model", model_names or ["(none fitted)"])

st.sidebar.header("Filters")
periods = common.period_order(df)
p_from, p_to = st.sidebar.select_slider("Period range", options=periods, value=(periods[0], periods[-1]))
barangays = sorted(df["barangay"].unique())
sel_brgy = st.sidebar.multiselect("Barangay", barangays, default=barangays)
age_groups = [a for a in AGE_ORDER if a in set(df["age_group"])]
sel_age = st.sidebar.multiselect("Age group", age_groups, default=age_groups)
sexes = sorted(df["sex"].unique())
sel_sex = st.sidebar.multiselect("Sex", sexes, default=sexes)

st.sidebar.header("Priority score")
w_p = st.sidebar.slider("Weight: predicted probability", 0.0, 1.0, rules.DEFAULT_WEIGHTS[0], 0.05)
w_m = st.sidebar.slider("Weight: limited mobility", 0.0, 1.0, rules.DEFAULT_WEIGHTS[1], 0.05)
w_o = st.sidebar.slider("Weight: validation overdue", 0.0, 1.0, rules.DEFAULT_WEIGHTS[2], 0.05)
if abs(w_p + w_m + w_o - 1.0) > 1e-6:
    st.sidebar.warning(f"Weights add up to {w_p + w_m + w_o:.2f}, not 1.00. Tier cut-offs assume 1.00.")
t_high = st.sidebar.slider("High tier from", 0.30, 1.00, rules.TIER_HIGH, 0.01)
t_med = st.sidebar.slider("Medium tier from", 0.05, 0.95, min(rules.TIER_MEDIUM, t_high - 0.01), 0.01)
if t_med >= t_high:
    st.sidebar.error("The Medium cut-off must be below the High cut-off.")
overdue_months = st.sidebar.slider("Validation overdue after (months)", 6, 36, rules.OVERDUE_MONTHS)
visits_per_week = st.sidebar.number_input("Validation visits per week (MSWDO to set)", 1, 200, rules.VISITS_PER_WEEK)
waitlist = st.sidebar.number_input("Validated waitlist size (MSWDO to enter)", 0, 5000, 0)

# ----------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------
df = df.copy()
if fit["ok"]:
    name = score_model if score_model in fit["models"] else "Logistic Regression"
    df["risk"] = fit["models"][name].predict_proba(common.design_matrix(df))[:, 1]
else:
    df["risk"] = np.nan
df["overdue"] = rules.overdue_flag(df["months_since_last_validation"], overdue_months)
df["priority"] = rules.priority_score(df["risk"], df["mobility_limited"], df["overdue"], (w_p, w_m, w_o))
df["tier"] = np.select([df["priority"] >= t_high, df["priority"] >= t_med], ["High", "Medium"], "Low")
df["validation_overdue"] = df["overdue"]   # the app's threshold overrides the file's flag

i0, i1 = periods.index(p_from), periods.index(p_to)
in_range = df["period"].isin(periods[i0:i1 + 1])
fdf = df[in_range & df["barangay"].isin(sel_brgy) & df["age_group"].isin(sel_age) & df["sex"].isin(sel_sex)]
cur_period = periods[i1]
active = fdf[(fdf["period"] == cur_period) & (fdf["discontinuation_type"] == "None")]

series = common.quarterly_series(df)          # municipality level, ignores the filters
fc_admin = common.forecast_series(series["Administrative discontinuations"].values, series.index[-1])
fc_repl = common.forecast_series(series["Replacements filled"].values, series.index[-1])

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title(rules.APP_TITLE)
st.info(rules.SCREENING_BANNER)
if upload is None:
    st.warning(rules.SYNTHETIC_NOTICE)

tabs = st.tabs(["1 Data Exploration", "2 Data Mining Analysis", "3 Interactive Visualization",
                "4 Interpretation and Insights", "5 Decision Support", "6 Reporting"])

# ============================================================================
# 1 DATA EXPLORATION
# ============================================================================
with tabs[0]:
    st.subheader("Dataset overview")
    due = fdf[fdf["payout_status"] != "Not applicable"]
    unclaimed_pct = 100 * (due["payout_status"] == "Unclaimed").mean() if len(due) else 0
    c = st.columns(6)
    c[0].metric("Rows", f"{len(fdf):,}")
    c[1].metric("Columns", len(common.COLUMNS))
    c[2].metric("Beneficiaries", f"{fdf['pseudo_id'].nunique():,}")
    c[3].metric("Quarterly periods", fdf["period"].nunique())
    c[4].metric("Barangays", fdf["barangay"].nunique())
    c[5].metric("Unclaimed pay-outs", f"{unclaimed_pct:.1f}%")

    a, b = st.columns(2)
    rows_pp = fdf.groupby("period").size().reset_index(name="rows")
    a.plotly_chart(px.bar(rows_pp, x="period", y="rows", title="Rows per quarter"))
    disc = (fdf[fdf["discontinuation_type"] != "None"]
            .groupby(["period", "discontinuation_type"]).size().reset_index(name="count"))
    if len(disc):
        b.plotly_chart(px.bar(disc, x="period", y="count", color="discontinuation_type",
                              title="Discontinuations per quarter by type"))
    else:
        b.info("No discontinuations in the selected filters.")

    latest = fdf[fdf["period"] == cur_period]
    ag = latest["age_group"].value_counts().reindex(age_groups).fillna(0).reset_index()
    ag.columns = ["age_group", "beneficiaries"]
    st.plotly_chart(px.bar(ag, x="age_group", y="beneficiaries", title=f"Age groups in {cur_period}"))

    st.subheader("Summary statistics")
    st.dataframe(fdf[["age", "tenure_months", "payouts_missed_prior4", "months_since_last_validation"]].describe().round(2))

    st.subheader("Missing-value analysis")
    blanks = []
    for col in common.COLUMNS:
        n_blank = int((fdf[col].astype(str).str.strip().isin(["", "nan"])).sum())
        blanks.append({"column": col, "blank cells": n_blank,
                       "note": "blank by design" if col in common.BLANK_BY_DESIGN and n_blank else ""})
    st.dataframe(pd.DataFrame(blanks))
    st.caption('"None" and "Not applicable" are valid categories, not missing values (file loaded with keep_default_na=False).')

    st.subheader("Data dictionary")
    st.dataframe(pd.DataFrame({
        "column": common.COLUMNS,
        "role": [common.ROLES[c] for c in common.COLUMNS],
        "example": [str(df[c].iloc[0]) for c in common.COLUMNS],
    }))

    st.subheader("Target audit")
    if fit["ok"]:
        ev = fit["n_train_events"]
        k = st.columns(4)
        k[0].metric("Training rows", int(fit["train"].sum()))
        k[1].metric("Hold-out rows", int(fit["hold"].sum()))
        k[2].metric("Positive rows (train / hold-out)", f"{fit['n_train_pos_rows']} / {fit['n_hold_pos_rows']}")
        k[3].metric("Training events (people)", f"{ev} of ~{rules.GUIDELINE_EVENTS}")
        st.caption(f"Cycles 1-{fit['last_complete'] - 1} train, cycle {fit['last_complete']} is the hold-out; "
                   f"the last two cycles are excluded because their outcome window is incomplete.")
        if ev < rules.GUIDELINE_EVENTS:
            st.warning(f"Only {ev} training events against the guideline of about {rules.GUIDELINE_EVENTS}. "
                       "Models are modest and every result is illustrative.")
        for nm, why in fit["skipped"].items():
            st.warning(f"{nm}: {why}")
    else:
        st.error(fit["message"])

# ============================================================================
# 2 DATA MINING ANALYSIS
# ============================================================================
with tabs[1]:
    if not fit["ok"]:
        st.error(fit["message"])
    else:
        X_all = common.design_matrix(df)
        y_all, hold = fit["y"], fit["hold"]
        thr = st.slider("Decision threshold", 0.10, 0.90, 0.50, 0.05)
        st.subheader("Model comparison on the temporal hold-out")
        rows, results = [], {}
        for nm, mdl in fit["models"].items():
            r = common.evaluate(mdl, X_all[hold], y_all[hold], thr)
            results[nm] = r
            ci = common.bootstrap_recall_ci(y_all[hold], r["pred"], df.loc[hold, "pseudo_id"])
            rows.append({
                "Model": nm, "Recall": round(r["Recall"], 2), "Precision": round(r["Precision"], 2),
                "F1": round(r["F1"], 2), "PR-AUC": round(r["PR-AUC"], 2), "ROC-AUC": round(r["ROC-AUC"], 2),
                "Recall 95% CI (bootstrap by person)": f"{ci[0]:.2f} - {ci[1]:.2f}" if ci else "n/a",
                f"Recall >= {rules.RECALL_TARGET:.2f}": "yes" if r["Recall"] >= rules.RECALL_TARGET else "no",
            })
        st.dataframe(pd.DataFrame(rows))
        st.caption(f"Hold-out: cycle {fit['last_complete']}, {int(hold.sum())} rows, "
                   f"{int(y_all[hold].sum())} positives. Recall of the positive class is the primary metric.")
        for nm, why in fit["skipped"].items():
            st.warning(f"{nm}: {why}")

        pick = st.selectbox("Model to inspect", list(fit["models"]), key="inspect_model")
        a, b = st.columns(2)
        r = results[pick]
        cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        a.plotly_chart(px.imshow(cm, text_auto=True, x=["Predicted 0", "Predicted 1"], y=["Actual 0", "Actual 1"],
                                 color_continuous_scale="Blues", title=f"Confusion matrix - {pick}"))
        imp = importance_cached(df, target_kind, pick)
        if len(imp):
            imp = imp.copy()
            imp["label"] = imp["feature"].map(common.FEATURE_LABELS)
            b.plotly_chart(px.bar(imp.head(9).iloc[::-1], x="importance", y="label", orientation="h",
                                  title="Permutation importance (hold-out, PR-AUC)"))
        st.caption("Outcome fields are excluded from the predictors as a leakage guard.")

        st.subheader("Fairness audit (recall by group)")
        st.dataframe(common.fairness_table(df[hold], y_all[hold], r["pred"]))
        st.caption(f"Groups with fewer than {rules.MIN_CELL} positives are masked. "
                   "A gap between groups is a reason to review the model with LGU staff, not a conclusion.")

        st.subheader("Forecast model comparison (rolling-origin)")
        fr = []
        for sname in common.SERIES_NAMES:
            f = common.forecast_series(series[sname].values, series.index[-1])
            t = f["table"].copy()
            t.insert(0, "Series", sname)
            t["Chosen"] = np.where(t["Model"] == f["chosen"], "yes", "")
            fr.append(t)
        st.dataframe(pd.concat(fr, ignore_index=True))
        st.caption("MASE here is the model's MAE divided by the naive forecast's MAE on the same quarters. "
                   f"A model is accepted only if MASE < 1; otherwise the naive forecast is kept. "
                   f"ARIMA needs at least {rules.MIN_QUARTERS_FOR_ARIMA} quarters.")

# ============================================================================
# 3 INTERACTIVE VISUALIZATION
# ============================================================================
with tabs[2]:
    st.caption(f"Charts follow the sidebar filters. Current period: {cur_period}. Counts under {rules.MIN_CELL} are masked.")
    if not fit["ok"] or active.empty:
        st.info("No active beneficiaries to show for the current filters, or no model is fitted.")
    else:
        a, b = st.columns(2)
        tb = active.groupby(["barangay", "tier"]).size().reset_index(name="count")
        a.plotly_chart(px.bar(tb, x="barangay", y="count", color="tier", barmode="stack",
                              category_orders={"tier": TIER_ORDER}, color_discrete_map=TIER_COLORS,
                              title="Risk tiers by barangay"))
        # heat grid: share Medium or High by barangay and age group, small cells masked
        g = active.assign(flag=active["tier"].isin(["High", "Medium"]).astype(int)).groupby(["barangay", "age_group"])
        grid = g["flag"].agg(["mean", "size"]).reset_index()
        z = grid.pivot(index="barangay", columns="age_group", values="mean").reindex(columns=age_groups)
        n = grid.pivot(index="barangay", columns="age_group", values="size").reindex(columns=age_groups)
        text = n.copy().astype(object)
        for r_ in n.index:
            for c_ in n.columns:
                v, cnt = z.loc[r_, c_], n.loc[r_, c_]
                text.loc[r_, c_] = "" if pd.isna(cnt) else ("<5" if cnt < rules.MIN_CELL else f"{100 * v:.0f}%")
                if not pd.isna(cnt) and cnt < rules.MIN_CELL:
                    z.loc[r_, c_] = np.nan
        heat = go.Figure(go.Heatmap(z=z.values, x=list(z.columns), y=list(z.index), text=text.values,
                                    texttemplate="%{text}", colorscale="Reds", zmin=0, zmax=1))
        heat.update_layout(title="Share Medium or High by barangay and age group")
        b.plotly_chart(heat)

        st.subheader("History and forecast")
        sname = st.selectbox("Series", common.SERIES_NAMES)
        f = common.forecast_series(series[sname].values, series.index[-1])
        fc = f["forecast"]
        hist_x, hist_y = list(series.index), list(series[sname])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist_x, y=hist_y, mode="lines+markers", name="Observed"))
        fx = [hist_x[-1]] + list(fc["period"])
        fig.add_trace(go.Scatter(x=fx, y=[hist_y[-1]] + list(fc["forecast"]), mode="lines+markers",
                                 name=f"Forecast ({f['chosen']})", line=dict(dash="dash")))
        for lo, hi, nm, op in [("lo95", "hi95", "95% interval", 0.12), ("lo80", "hi80", "80% interval", 0.25)]:
            fig.add_trace(go.Scatter(x=list(fc["period"]) + list(fc["period"])[::-1],
                                     y=list(fc[hi]) + list(fc[lo])[::-1], fill="toself",
                                     fillcolor=f"rgba(31,119,180,{op})", line=dict(width=0), name=nm))
        fig.update_layout(title=f"{sname} per quarter", yaxis_title="count")
        st.plotly_chart(fig)
        if f["indicative"]:
            st.caption(f"Indicative only: {len(series)} quarters are available (fewer than {rules.INDICATIVE_BELOW_QUARTERS}).")

        c1, c2 = st.columns(2)
        types = fdf[(fdf["period"] == cur_period) & (fdf["discontinuation_type"] != "None")]
        if len(types):
            tcount = types["discontinuation_type"].value_counts().reset_index()
            tcount.columns = ["type", "count"]
            c1.plotly_chart(px.pie(tcount, names="type", values="count", hole=0.5,
                                   title=f"Discontinuations by type, {cur_period}"))
        else:
            c1.info(f"No discontinuations in {cur_period} for these filters.")
        top = (active[active["tier"] == "High"].groupby("barangay").size()
               .reindex(sel_brgy).fillna(0).astype(int).sort_values(ascending=False).reset_index())
        top.columns = ["barangay", "High-tier beneficiaries"]
        top["High-tier beneficiaries"] = top["High-tier beneficiaries"].map(rules.mask_count).astype(str)
        c2.write("Barangays with the most High-tier beneficiaries")
        c2.dataframe(top)

        st.subheader("Drill-down: municipality to barangay to pseudonymous list")
        pick_b = st.selectbox("Barangay", ["(choose)"] + sorted(active["barangay"].unique()))
        if pick_b != "(choose)":
            sub = active[active["barangay"] == pick_b]
            st.write({t: rules.mask_count(int((sub["tier"] == t).sum())) for t in TIER_ORDER})
            if authorized:
                st.dataframe(sub.sort_values("priority", ascending=False)[
                    ["pseudo_id", "age_group", "risk", "tier", "priority"]].round(2))
            else:
                st.info("The pseudonymous list is shown to authorized staff only.")

# ============================================================================
# 4 INTERPRETATION AND INSIGHTS
# ============================================================================
with tabs[3]:
    st.info(rules.SCREENING_BANNER)
    if not fit["ok"]:
        st.error(fit["message"])
    else:
        lr_name = "Logistic Regression"
        imp = importance_cached(df, target_kind, lr_name)
        st.subheader("Leading factors (associations, not causes)")
        shown = 0
        for _, row in imp.iterrows():
            if row["importance"] <= 0 or shown == 5:
                continue
            direction = {1: "higher", -1: "lower", 0: "a different"}[row["direction"]]
            with st.container(border=True):
                st.markdown(f"**{common.FEATURE_LABELS[row['feature']]}** - when higher or present, estimated risk is "
                            f"{direction}. Permutation importance {row['importance']:.3f}.")
                st.selectbox("Staff review", ["Pending", "Accepted", "Revised", "Rejected"], key=f"rev_{row['feature']}")
            shown += 1
        if shown == 0:
            st.write("No factor has a positive importance on the hold-out.")

        st.subheader("Model limits")
        r = common.evaluate(fit["models"][lr_name], common.design_matrix(df)[fit["hold"]],
                            fit["y"][fit["hold"]], 0.5)
        st.markdown(
            f"- Recall {r['Recall']:.2f} on {int(fit['y'][fit['hold']].sum())} hold-out positives, "
            f"precision {r['Precision']:.2f}, ROC-AUC {r['ROC-AUC']:.2f} (modest).\n"
            f"- {fit['n_train_events']} training events against the guideline of about {rules.GUIDELINE_EVENTS}.\n"
            + "".join(f"- {nm}: {why}\n" for nm, why in fit["skipped"].items())
            + "- Forecasts are labelled indicative while fewer than "
              f"{rules.INDICATIVE_BELOW_QUARTERS} quarters are available."
        )

        if "Decision Tree" in fit["models"]:
            st.subheader("Decision Tree rules (format example)")
            st.code(common.tree_rules(fit["models"]["Decision Tree"], fit["features"]))

        st.subheader("Forecast cards")
        k = st.columns(2)
        nxt = fc_admin["forecast"].iloc[0]
        k[0].metric(f"Administrative discontinuations, {nxt['period']}", f"about {nxt['forecast']:.0f}",
                    f"80% interval {nxt['lo80']:.0f} to {nxt['hi80']:.0f}", delta_color="off")
        nr = fc_repl["forecast"].iloc[0]
        k[1].metric(f"Replacement slots, {nr['period']}", f"about {nr['forecast']:.0f}",
                    f"80% interval {nr['lo80']:.0f} to {nr['hi80']:.0f}", delta_color="off")
        if waitlist > 0:
            st.write(f"Vacancy gap = forecast slots - validated waitlist = {nr['forecast'] - waitlist:.0f}")
        else:
            st.caption("Vacancy gap: enter the validated waitlist size in the sidebar (MSWDO).")

        st.subheader("Staff review panel")
        r1, r2 = st.columns(2)
        r1.text_input("Reviewer", key="reviewer")
        r2.date_input("Date", key="review_date")
        st.selectbox("Forecast review", ["Pending", "Accepted", "Revised", "Rejected"], key="rev_forecast")
        st.caption("Review entries stay in this browser session only; nothing is saved to the repository.")

# ============================================================================
# 5 DECISION SUPPORT
# ============================================================================
with tabs[4]:
    st.info(rules.SCREENING_BANNER)
    if not fit["ok"] or active.empty:
        st.info("No active beneficiaries for the current filters, or no model is fitted.")
    else:
        counts = active["tier"].value_counts()
        k = st.columns(4)
        k[0].metric("Active beneficiaries", len(active))
        for col, t in zip(k[1:], TIER_ORDER):
            col.metric(f"{t} tier", int(counts.get(t, 0)))
        st.caption(f"Tiers: High >= {t_high:.2f}, Medium {t_med:.2f} to {t_high - 0.01:.2f}, Low < {t_med:.2f}. "
                   "Priority = w1 x probability + w2 x limited mobility + w3 x validation overdue.")

        st.subheader("Prioritized outreach list")
        n_top = st.slider("Rows to show", 5, 50, 8)
        top = active.sort_values("priority", ascending=False).head(n_top).copy()
        top["suggested_action"] = [rules.suggest_action(r, t) for r, t in zip(top.to_dict("records"), top["tier"])]
        top["priority_score"] = top["priority"]   # overwrites the file's own priority_score column
        out = top[["pseudo_id", "barangay", "age_group", "risk", "tier", "priority_score",
                   "suggested_action"]].round(2)
        if authorized:
            st.dataframe(out)
        else:
            st.info("The outreach list shows pseudonymous IDs to authorized staff only.")

        st.subheader("Action key")
        st.table(pd.DataFrame({"Action": list(rules.ACTION_KEY), "When": list(rules.ACTION_KEY.values())}))

        a, b = st.columns(2)
        with a:
            st.subheader("Capacity planner")
            n_high = int(counts.get("High", 0))
            weeks = math.ceil(n_high / visits_per_week) if visits_per_week else 0
            st.write(f"{n_high} High-tier beneficiaries at {visits_per_week} visits per week would take about {weeks} week(s).")
        with b:
            st.subheader("Vacancy planner")
            nr = fc_repl["forecast"].iloc[0]
            st.write(f"About {nr['forecast']:.0f} replacement slots are forecast for {nr['period']} (indicative).")
            if waitlist > 0:
                st.write(f"Validated waitlist: {waitlist}. Gap: {nr['forecast'] - waitlist:.0f}.")
            else:
                st.caption("Enter the validated waitlist size in the sidebar.")
        st.caption("Nothing on this screen delists, suspends or removes anyone. Staff review each flagged person.")

# ============================================================================
# 6 REPORTING
# ============================================================================
with tabs[5]:
    st.caption("All exports follow the sidebar filters, contain no names, no exact ages and no purok, "
               f"and show counts under {rules.MIN_CELL} as '<5'.")
    if not fit["ok"] or active.empty:
        st.info("Nothing to export for the current filters, or no model is fitted.")
    else:
        ex = active.sort_values("priority", ascending=False).copy()
        ex["suggested_action"] = [rules.suggest_action(r, t) for r, t in zip(ex.to_dict("records"), ex["tier"])]
        ex["priority_score"] = ex["priority"].round(2)   # overwrites the file's own priority_score column
        ex["risk"] = ex["risk"].round(2)
        outreach = ex[rules.OUTREACH_EXPORT_COLUMNS]

        area = (active.groupby(["barangay", "tier"]).size().unstack(fill_value=0)
                .reindex(columns=TIER_ORDER, fill_value=0).reset_index())
        for t in TIER_ORDER:
            area[t] = area[t].map(rules.mask_count).astype(str)

        lines = [
            f"Period: {cur_period}. Screening aid only; not a determination of eligibility.",
            "Data: SYNTHETIC demonstration records (illustrative, not findings)." if upload is None else "Data: uploaded file.",
            f"Active beneficiaries: {len(active)}. High / Medium / Low: "
            f"{(active['tier'] == 'High').sum()} / {(active['tier'] == 'Medium').sum()} / {(active['tier'] == 'Low').sum()}.",
            f"Forecast, administrative discontinuations in {fc_admin['forecast'].iloc[0]['period']}: "
            f"about {fc_admin['forecast'].iloc[0]['forecast']:.0f} (indicative: {fc_admin['indicative']}).",
            f"Forecast, replacement slots in {fc_repl['forecast'].iloc[0]['period']}: "
            f"about {fc_repl['forecast'].iloc[0]['forecast']:.0f}.",
            f"Model limits: {fit['n_train_events']} training events (guideline about {rules.GUIDELINE_EVENTS}); "
            + ("; ".join(f"{k}: {v}" for k, v in fit["skipped"].items()) or "all models fitted") + ".",
            "Delisting decisions stay with the DSWD. LGU staff review every flagged person.",
        ]

        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("PDF summary")
            pdf = build_pdf("SocPen Risk Summary - Rosario, Agusan del Sur", lines)
            if pdf:
                st.download_button("Download PDF summary", pdf, "socpen_summary.pdf", "application/pdf",
                                   on_click=log_export, args=("socpen_summary.pdf",))
            else:
                st.caption("Install fpdf2 (see requirements.txt) to enable PDF export.")
                st.download_button("Download summary (TXT)", "\n".join(lines), "socpen_summary.txt",
                                   on_click=log_export, args=("socpen_summary.txt",))
        with c2:
            st.subheader("Outreach list (CSV)")
            if authorized:
                st.download_button("Download outreach list", outreach.to_csv(index=False), "outreach_list.csv",
                                   "text/csv", on_click=log_export, args=("outreach_list.csv",))
            else:
                st.caption("Authorized staff only.")
        with c3:
            st.subheader("Area summary (CSV)")
            st.download_button("Download area summary", area.to_csv(index=False), "area_summary.csv",
                               "text/csv", on_click=log_export, args=("area_summary.csv",))

        st.subheader("Preview of the outreach list")
        if authorized:
            st.dataframe(outreach.head(10))
        st.subheader("Printable barangay follow-up list")
        st.caption("Prepared by LGU staff after they match pseudonymous IDs to people inside the LGU. "
                   "The dashboard shows IDs only.")
        st.subheader("Export log")
        log = st.session_state.get("export_log", [])
        st.dataframe(pd.DataFrame(log) if log else pd.DataFrame(columns=["user", "file", "time"]))
