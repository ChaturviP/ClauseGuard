"""Narrow legal override rules applied after the V7 classifiers.

Each rule targets a clause type whose consumer impact is legally unambiguous and
that the classifier gets wrong because of thin or missing training data. Rules
fire only on the clause's own wording; every fired rule is recorded in the output.
"""

from __future__ import annotations

import re


_STRONG_RISK = re.compile(
    r"arbitrat|class[- ]action|class arbitration|representative action|indemnif|hold (us )?harmless"
    r"|not be liable|limitation of liability|waive", re.I)


def _rx(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.I | re.S)


RULES = [
    {
        "name": "boilerplate_severability_waiver_entire_agreement",
        "pattern": _rx(r"severab|deemed (amended|severed)|(provision|term)s? .{0,60}(unenforceable|invalid).{0,160}"
                       r"(remain|remaining|continue)|fail(s|ure)? to enforce.{0,80}waiver|entire agreement"
                       r"|third[- ]party beneficiar|headings .{0,40}(convenience|no legal)"),
        "unless": _rx(r"binding arbitration|agree to (arbitrate|submit)|class[- ]action|indemnif|not be liable"
                      r"|limitation of liability"),
        "max_chars": 1200,
        "set_risk": "Low", "set_red_flag": False,
        "reason": "Standard contract boilerplate with no direct consumer impact",
    },
    {
        "name": "affiliate_or_partner_data_sharing",
        # the company is the one sharing / receiving your data (not you sharing content yourself)
        "pattern": _rx(r"\b(we|us|our)\b.{0,40}\b(shar|disclos|transfer|provid|receiv)\w*\b.{0,80}"
                       r"(information|data).{0,120}(affiliat|meta compan|facebook compan|partners|third[- ]part)"
                       r"|(affiliat|meta compan|facebook compan|partners)\w*\b.{0,60}(shar|receiv)\w*\b.{0,60}(information|data)"),
        "min_risk": "Medium", "set_red_flag": True,
        "reason": "Your data is shared with affiliated companies or partners",
    },
    {
        "name": "consumer_opt_out_right",
        "pattern": _rx(r"^\W*(\d+(\.\d+)*\.?\s*)?(opt[- ]out\b|you (may|can) (opt[- ]out|reject this arbitration))"),
        "unless": _rx(r"class[- ]action|class arbitration|representative action|indemnif|not be liable"),
        "set_risk": "Low", "set_red_flag": False,
        "reason": "Gives you a right to opt out (protective)",
    },
    {
        "name": "no_refunds",
        "pattern": _rx(r"non[- ]refundable|no refunds?\b|not (be )?refund(ed|able)|(does|do|will) not (offer|provide|give|issue) (any )?refunds?"),
        "unless": _rx(r"(you will|you'll|you are entitled to|we will) (receive|get|be (issued|given)) (a )?(full )?refund"),
        "min_risk": "Medium", "set_red_flag": True,
        "reason": "Payments are non-refundable or refunds are restricted",
    },
    {
        "name": "class_action_or_jury_waiver",
        # the clause itself imposes the waiver (a passing mention of "the class action waiver" does not count)
        "pattern": _rx(r"waive\w*\b.{0,60}\bright\w*\b.{0,80}(class|jury|representative)"
                       r"|\bnot (to )?(participate|bring|join|proceed)\b.{0,80}(class|representative|collective)"
                       r"|on an individual basis( only|,? and not)|only on (its|your|their) own behalf|not as a (plaintiff|class member)"
                       r"|\bno class actions?\b|\b(you|we)\b[^.]{0,30}\bagree\b.{0,80}class action waiver"),
        "min_risk": "High", "set_red_flag": True,
        "reason": "You give up class actions or a jury trial",
    },
]

_ORDER = {"Low": 0, "Medium": 1, "High": 2}


def apply_overrides(text: str, risk: str, red_flag: bool, enabled: set[str] | None = None) -> tuple[str, bool, list[str]]:
    """Return (risk, red_flag, fired_rule_names). The first matching rule wins."""
    flat = " ".join(str(text).split())
    for rule in RULES:
        if enabled is not None and rule["name"] not in enabled:
            continue
        if "check" in rule:
            hit = rule["check"](flat)
        else:
            hit = bool(rule["pattern"].search(flat)) and len(flat) <= rule.get("max_chars", 10**9) \
                and not (rule.get("unless") and rule["unless"].search(flat))
        if not hit:
            continue
        new_risk = rule.get("set_risk", risk)
        if "min_risk" in rule and _ORDER[risk] < _ORDER[rule["min_risk"]]:
            new_risk = rule["min_risk"]
        return new_risk, rule.get("set_red_flag", red_flag), [rule["name"]]
    return risk, red_flag, []


def rule_reason(name: str) -> str:
    return next((r["reason"] for r in RULES if r["name"] == name), name)
