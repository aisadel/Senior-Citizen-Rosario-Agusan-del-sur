"""generate_data.py - builds the SYNTHETIC demonstration file synthetic_socpen_1050x25.csv.

Run:  python generate_data.py

The file follows the schema in Section 6.2 of the proposal: one row per beneficiary per
quarterly pay-out cycle, 25 columns, 8 quarters (2024-Q4 to 2026-Q3), 11 barangays
(Brgy A to K). It contains NO real person. Values are artificial, chosen only to exercise
every module of the dashboard, so no pattern in it is a finding about Rosario.
"""
import calendar
from datetime import date

import numpy as np
import pandas as pd

import common
import rules

SEED = 2026
PERIODS = ["2024-Q4", "2025-Q1", "2025-Q2", "2025-Q3", "2025-Q4", "2026-Q1", "2026-Q2", "2026-Q3"]
ROWS_PER_PERIOD = [55, 92, 127, 136, 148, 159, 165, 168]   # 1,050 rows in total
BARANGAYS = [f"Brgy {c}" for c in "ABCDEFGHIJK"]
AGE_GROUPS = [(60, 64, "60-64"), (65, 69, "65-69"), (70, 74, "70-74"), (75, 79, "75-79")]

ADMIN_REASONS = [
    ("Unclaimed for two consecutive pay-outs", 0.55),
    ("Cannot be located at last known address", 0.30),
    ("Transfer of residence", 0.15),
]
ELIG_REASONS = ["Receiving SSS, GSIS, PVAO or other pension", "Regular income or family support"]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def age_group(age):
    for lo, hi, label in AGE_GROUPS:
        if lo <= age <= hi:
            return label
    return "80+"


def quarter_bounds(period):
    year, q = int(period[:4]), int(period[-1])
    start = date(year, 3 * q - 2, 1)
    end_month = 3 * q
    end = date(year, end_month, calendar.monthrange(year, end_month)[1])
    return start, end


def random_date(rng, period):
    start, end = quarter_bounds(period)
    return (start.toordinal() + int(rng.integers(0, (end - start).days + 1)))


def new_person(rng, pid, initial, brgy_p):
    base_age = int(np.clip(round(rng.normal(76, 7)), 60, 91))
    mobility_p = np.clip(0.10 + 0.014 * (base_age - 60), 0.05, 0.55)
    mobility = int(rng.random() < mobility_p)
    return {
        "pid": pid,
        "barangay": rng.choice(BARANGAYS, p=brgy_p),
        "purok": f"P{int(rng.integers(1, 7))}",
        "base_age": base_age,
        "age_offset": int(rng.integers(0, 4)),
        "sex": "Female" if rng.random() < 0.55 else "Male",
        "living": rng.choice(["Alone", "With spouse only", "With children or relatives"], p=[0.25, 0.30, 0.45]),
        "mobility": mobility,
        "rep": int(rng.random() < (0.55 if mobility else 0.36)),
        "travel": rng.choice(["Near", "Mid", "Far"], p=[0.44, 0.37, 0.19]),
        "tenure": int(rng.integers(6, 91)) if initial else int(rng.integers(0, 3)),
        "msv": int(rng.integers(0, 31)) if initial else int(rng.integers(0, 10)),
        "history": [int(rng.random() < 0.04) for _ in range(4)] if initial else [0, 0, 0, 0],
        "gone": None,       # (cycle, type, reason)
    }


def simulate(seed=SEED):
    rng = np.random.default_rng(seed)
    brgy_p = rng.dirichlet(np.full(len(BARANGAYS), 6.0))
    people, active, rows = [], [], []

    def add_people(k, initial):
        for _ in range(k):
            p = new_person(rng, f"S-{len(people) + 1:04d}", initial, brgy_p)
            people.append(p)
            active.append(p)

    add_people(ROWS_PER_PERIOD[0], initial=True)

    for t, period in enumerate(PERIODS):
        if t > 0:
            # people discontinued in the previous cycle leave; the waitlist fills the vacancies
            active[:] = [p for p in active if p["gone"] is None]
            add_people(ROWS_PER_PERIOD[t] - len(active), initial=False)
        dropped = []
        for p in active:
            age = p["base_age"] + (t + p["age_offset"]) // 4
            missed = int(sum(p["history"][-4:]))
            far = int(p["travel"] == "Far")
            alone = int(p["living"] == "Alone")
            logit_admin = (-5.6 + 0.95 * missed + 0.062 * p["msv"] + 0.55 * p["mobility"]
                           + 0.55 * (1 - p["rep"]) + 0.50 * far + 0.35 * alone
                           - 0.010 * p["tenure"] + 0.22 * t)
            p_admin = 0.0 if t == 0 else sigmoid(logit_admin)
            p_death = sigmoid(-4.6 + 0.075 * (age - 75))
            p_elig = 0.004
            u = rng.random()
            dtype, reason = "None", ""
            if u < p_admin:
                dtype = "Administrative"
                reason = rng.choice([r for r, _ in ADMIN_REASONS], p=[w for _, w in ADMIN_REASONS])
            elif u < p_admin + p_death:
                dtype, reason = "Death", "Death"
            elif u < p_admin + p_death + p_elig:
                dtype, reason = "Eligibility-related", str(rng.choice(ELIG_REASONS))

            if dtype != "None":
                status = "Not applicable"
                p["gone"] = (t, dtype, reason)
                dropped.append(p)
            else:
                z = -3.4 + 0.8 * p["mobility"] + 0.7 * far + 0.03 * p["msv"] + 0.5 * missed
                if rng.random() < sigmoid(z):
                    status = "Claimed by representative" if (p["rep"] and rng.random() < 0.6) else "Unclaimed"
                elif p["rep"] and p["mobility"] and rng.random() < 0.35:
                    status = "Claimed by representative"
                else:
                    status = "Claimed"
            rows.append({
                "pseudo_id": p["pid"], "period": period, "cycle_index": t + 1,
                "barangay": p["barangay"], "purok": p["purok"], "age": age,
                "age_group": age_group(age), "sex": p["sex"], "tenure_months": p["tenure"],
                "living_arrangement": p["living"], "mobility_limited": p["mobility"],
                "authorized_rep_on_file": p["rep"], "travel_time_cat": p["travel"],
                "payouts_missed_prior4": missed, "months_since_last_validation": p["msv"],
                "validation_overdue": int(p["msv"] >= rules.OVERDUE_MONTHS),
                "payout_status": status, "discontinuation_type": dtype,
                "discontinuation_reason": reason,
                "discontinuation_date": (date.fromordinal(random_date(rng, period)).isoformat()
                                         if dtype != "None" else ""),
                "replacement_date": "",
            })
            # roll the person forward to the next cycle
            p["history"].append(int(status == "Unclaimed"))
            p["tenure"] += 3
            p["msv"] = 0 if rng.random() < 0.06 else min(p["msv"] + 3, 36)

        # about half of the vacancies are filled from the waitlist in the next quarter
        if t + 1 < len(PERIODS):
            for p in dropped:
                if rng.random() < 0.5:
                    p["replace_period"] = PERIODS[t + 1]

    df = pd.DataFrame(rows)

    # replacement dates (only for people who were discontinued and replaced)
    rep_by_pid = {p["pid"]: p.get("replace_period") for p in people if p.get("replace_period")}
    for i, r in df[df["discontinuation_type"] != "None"].iterrows():
        per = rep_by_pid.get(r["pseudo_id"])
        if per:
            df.at[i, "replacement_date"] = date.fromordinal(random_date(rng, per)).isoformat()

    # target: administrative discontinuation in cycle t+1 or t+2
    admin_cycle = {p["pid"]: p["gone"][0] + 1 for p in people if p["gone"] and p["gone"][1] == "Administrative"}
    def target(r):
        c = admin_cycle.get(r["pseudo_id"])
        return int(c is not None and r["cycle_index"] + 1 <= c <= r["cycle_index"] + 2)
    df["admin_discont_next2"] = df.apply(target, axis=1)

    df.insert(0, "record_id", [f"R-{i + 1:04d}" for i in range(len(df))])
    df["predicted_risk"] = 0.0
    df["priority_score"] = 0.0
    return df[common.COLUMNS]


def main():
    df = simulate()
    # illustrative model outputs: logistic regression trained on the training periods
    fit, risk = common.score_all(df, "admin", "Logistic Regression")
    df["predicted_risk"] = risk.round(3).fillna(0.0)
    df["priority_score"] = rules.priority_score(
        df["predicted_risk"], df["mobility_limited"], df["validation_overdue"]
    ).round(3)
    df.to_csv(common.DATA_FILE, index=False)

    print(f"Saved {common.DATA_FILE.name}: {df.shape[0]} rows x {df.shape[1]} columns")
    print("Beneficiaries:", df["pseudo_id"].nunique(), "| periods:", df["period"].nunique())
    print("Rows per period:", df.groupby("cycle_index").size().tolist())
    print("Discontinuations:", df["discontinuation_type"].value_counts().to_dict())
    print("Pay-out status:", df["payout_status"].value_counts().to_dict())
    print("Target positives:", int(df["admin_discont_next2"].sum()),
          "| training events (people):", fit.get("n_train_events"))


if __name__ == "__main__":
    main()
