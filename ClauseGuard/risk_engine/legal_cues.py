"""Hand-written legal cue patterns used as extra classifier features (V7)
and as human-readable reasons shown next to a prediction.

Risk cues mark consumer-adverse language; safe cues mark consumer-friendly
language. They are features, not hard rules: in cross-validation, using them
to override the classifier did not improve accuracy, so they only inform it.
"""

import re

RISK_CUES = {
    "arbitration": (r"\bbinding arbitration|\barbitrat", "Requires arbitration instead of court"),
    "class_waiver": (r"class[- ]action|class arbitration|representative action|jury trial",
                     "Limits class actions or jury trials"),
    "waive": (r"\bwaive|\bwaiver", "Asks you to waive a right"),
    "indemnify": (r"\bindemnif|hold (us )?harmless", "You may have to cover the company's legal costs"),
    "liability_cap": (r"not be liable|no liability|limitation of liability|liability .{0,40}(limited|exceed)"
                      r"|consequential|incidental", "Limits the company's liability"),
    "as_is": (r"\bas is\b|as available|without warrant|disclaim", "Service provided 'as is' without guarantees"),
    "sole_discretion": (r"sole discretion|at any time|for any reason|without (prior )?notice|without liability",
                        "Company can act at its sole discretion or without notice"),
    "unilateral_change": (r"(may|can) (change|modify|update|amend)|we may revise|reserve the right",
                          "Company can change terms or the service"),
    "terminate": (r"\b(terminate|suspend|disable)\w*", "Account can be suspended or terminated"),
    "license_grant": (r"worldwide|royalty[- ]free|perpetual|irrevocable|sublicens|transferable",
                      "Broad license to your content"),
    "auto_renew": (r"automatic(ally)? renew|recurring|auto-renew", "Automatic renewal or recurring charges"),
    "no_refund": (r"non-refundable|no refund|not (be )?refund", "Payments are non-refundable"),
    "time_limit": (r"within one \(?1\)? year|time limit|statute of limitation", "Shortened time limit to bring claims"),
    "release": (r"\brelease\b", "You release the company from claims"),
    "data_share": (r"share .{0,30}(information|data)|third part(y|ies)", "Data or content may involve third parties"),
}

SAFE_CUES = {
    "opt_out": (r"opt[- ]out", "You can opt out"),
    "small_claims": (r"small claims", "Small claims court remains available"),
    "notice_given": (r"(we will|will) (give|provide|notify) you|(?<!without )(advance|prior) notice",
                     "Company commits to giving notice"),
    "you_retain": (r"you (retain|own)|does not claim ownership", "You keep ownership of your content"),
    "refund_allowed": (r"refund(s)? (will|may) be|entitled to a refund", "Refunds are possible"),
    "statutory_rights": (r"statutory rights|consumer rights|mandatory (law|consumer)"
                         r"|nothing in these terms (will )?(limit|affect)", "Your legal consumer rights are preserved"),
}

_ALL = {**{"r_" + k: v for k, v in RISK_CUES.items()}, **{"s_" + k: v for k, v in SAFE_CUES.items()}}
CUE_NAMES = list(_ALL)
_COMPILED = {k: re.compile(p, re.I) for k, (p, _) in _ALL.items()}
_LABELS = {k: label for k, (_, label) in _ALL.items()}


def cue_vector(text: str) -> list[float]:
    return [1.0 if pattern.search(text) else 0.0 for pattern in _COMPILED.values()]


def cue_hits(text: str) -> list[str]:
    return [name for name, pattern in _COMPILED.items() if pattern.search(text)]


def describe_cues(text: str) -> dict:
    hits = cue_hits(text)
    return {
        "risk_signals": [_LABELS[h] for h in hits if h.startswith("r_")],
        "protective_signals": [_LABELS[h] for h in hits if h.startswith("s_")],
    }
