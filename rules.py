"""rules.py - business rules for the Senior Citizen Benefit Discontinuation dashboard.

Everything the LGU may want to review or change lives here, away from the model
code: discontinuation types, the priority-score formula, risk tiers, suggested
actions and the small-count (privacy) mask. The dashboard is a SCREENING AID.
Nothing in this project delists, suspends or removes a beneficiary.
"""

# ----------------------------------------------------------------------------
# Texts shown on every screen
# ----------------------------------------------------------------------------
APP_TITLE = "Senior Citizen Benefit Discontinuation Risk Dashboard - Rosario, Agusan del Sur"
SCREENING_BANNER = (
    "Screening aid only. A risk estimate is not a determination of eligibility. "
    "Delisting decisions stay with the DSWD and authorized LGU staff; "
    "LGU staff review every flagged person."
)
SYNTHETIC_NOTICE = (
    "All records shown are SYNTHETIC demonstration data (1,050 rows x 25 columns). "
    "Values are illustrative and are not findings of the study."
)

# ----------------------------------------------------------------------------
# Defaults (editable in the sidebar)
# ----------------------------------------------------------------------------
DEFAULT_WEIGHTS = (0.6, 0.2, 0.2)   # probability, mobility_limited, validation_overdue
TIER_HIGH = 0.60                    # High   >= 0.60
TIER_MEDIUM = 0.35                  # Medium 0.35 - 0.59, Low < 0.35
OVERDUE_MONTHS = 18                 # months since last validation counted as overdue (LGU to agree)
VISITS_PER_WEEK = 10                # staff capacity for validation visits (MSWDO to set)
MIN_CELL = 5                        # counts under this are shown as "<5"
RECALL_TARGET = 0.70                # specific objective 2
GUIDELINE_EVENTS = 80               # about 10 events per predictor (8 predictors)
MIN_EVENTS_FOR_RF = 50              # below this Random Forest is dropped
MIN_QUARTERS_FOR_ARIMA = 10         # below this ARIMA is not fitted
INDICATIVE_BELOW_QUARTERS = 12      # shorter series are labelled "indicative"

# ----------------------------------------------------------------------------
# Discontinuation types (DSWD rules grouped into three types)
# ----------------------------------------------------------------------------
DISCONTINUATION_TYPES = ["None", "Death", "Eligibility-related", "Administrative"]

REASON_TO_TYPE = {
    "Death": "Death",
    "Receiving SSS, GSIS, PVAO or other pension": "Eligibility-related",
    "Regular income or family support": "Eligibility-related",
    "Unclaimed for two consecutive pay-outs": "Administrative",
    "Cannot be located at last known address": "Administrative",
    "Transfer of residence": "Administrative",
}


def type_from_reason(reason: str) -> str:
    """Map a DSWD discontinuation reason to Death / Eligibility-related / Administrative.

    Unknown or blank reasons return "None". The LGU keeps a reconciliation table
    (Section 6.6, gap 7) for reasons that are coded differently in its records.
    """
    return REASON_TO_TYPE.get(str(reason).strip(), "None")


# ----------------------------------------------------------------------------
# Priority score and tiers (Section 7.4)
# ----------------------------------------------------------------------------
def overdue_flag(months_since_last_validation, threshold: int = OVERDUE_MONTHS):
    """1 if the last door-to-door validation was `threshold` months ago or more."""
    return (months_since_last_validation >= threshold).astype(int)


def priority_score(prob, mobility_limited, overdue, weights=DEFAULT_WEIGHTS):
    """Outreach priority = w1*P(admin discontinuation) + w2*mobility + w3*overdue.

    Default 0.6 / 0.2 / 0.2. Works on numbers or pandas Series.
    """
    w_p, w_m, w_o = weights
    return w_p * prob + w_m * mobility_limited + w_o * overdue


def assign_tier(score, high: float = TIER_HIGH, medium: float = TIER_MEDIUM):
    """Return "High", "Medium" or "Low" for a single score."""
    if score >= high:
        return "High"
    if score >= medium:
        return "Medium"
    return "Low"


# ----------------------------------------------------------------------------
# Suggested actions (action key shown in the Decision Support module)
# ----------------------------------------------------------------------------
ACTION_KEY = {
    "Pay-out reminder": "Remind the beneficiary of the date and venue before the next pay-out (missed pay-outs in the last four cycles).",
    "Update authorized representative": "Register or update an authorized representative so the stipend can still be claimed.",
    "Validation visit": "Schedule a door-to-door validation (last validation is overdue); confirm address and status.",
    "RHU referral": "Ask the Rural Health Unit / barangay health worker to include the beneficiary in home visits (limited mobility).",
    "Home pay-out / transport support": "Plan a home pay-out or transport support (far from the pay-out venue).",
    "Routine monitoring": "No special action; keep in the normal pay-out and validation schedule.",
}


def suggest_action(row, tier: str) -> str:
    """Pick up to two suggested actions from a beneficiary row. Staff always review."""
    if tier == "Low":
        return "Routine monitoring"
    actions = []
    if int(row["mobility_limited"]) == 1:
        actions.append("RHU referral")
    if int(row["validation_overdue"]) == 1:
        actions.append("Validation visit")
    if int(row["payouts_missed_prior4"]) >= 1:
        actions.append("Pay-out reminder")
    if int(row["authorized_rep_on_file"]) == 0 and (
        int(row["mobility_limited"]) == 1 or int(row["payouts_missed_prior4"]) >= 1
    ):
        actions.append("Update authorized representative")
    if row["travel_time_cat"] == "Far":
        actions.append("Home pay-out / transport support")
    if not actions:
        actions.append("Pay-out reminder")
    return " + ".join(actions[:2])


# ----------------------------------------------------------------------------
# Privacy: small-count mask and export columns (Section 6.6, gap 8)
# ----------------------------------------------------------------------------
def mask_count(n, k: int = MIN_CELL):
    """Show a count as "<5" when it is between 1 and k-1; keep 0 and larger counts."""
    try:
        n = int(n)
    except (TypeError, ValueError):
        return n
    return f"<{k}" if 0 < n < k else n


# 8 of the 25 columns: no names, no exact age, no purok.
OUTREACH_EXPORT_COLUMNS = [
    "period", "pseudo_id", "barangay", "age_group",
    "risk", "tier", "priority_score", "suggested_action",
]
