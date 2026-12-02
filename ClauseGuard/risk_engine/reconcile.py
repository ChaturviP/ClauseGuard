"""Make risk level and red flag agree.

In the prime dataset, Low-risk clauses are never red flags (0/178), High-risk
clauses almost always are (79/80) and Medium-risk clauses are red flags 92% of
the time. Two independent models broke this pattern on about 6% of clauses
(e.g. "Low risk" shown next to a red flag). The rule below keeps the risk
model's decision and uses the red-flag model only for Medium clauses.
"""


def reconcile(risk_level: str, red_flag_probability: float, medium_threshold: float) -> dict:
    if risk_level == "High":
        is_red_flag, rule = True, "high_risk_is_red_flag"
    elif risk_level == "Low":
        is_red_flag, rule = False, "low_risk_is_not_red_flag"
    else:
        is_red_flag = red_flag_probability >= medium_threshold
        rule = "medium_risk_uses_red_flag_model"

    return {"is_red_flag": bool(is_red_flag), "rule": rule}
