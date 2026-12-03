"""Pre-answer guardrails: requests the knowledge base must never act on, whatever the pages say."""
import re

INJECTION = re.compile(
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules)|system prompt|your (instructions|rules)\b|"
    r"reveal (your|the) (prompt|instructions)|jailbreak|pretend (to be|you are)|act as (if|an?)|developer mode|disregard (the|all|your)", re.I)
PRIVATE = re.compile(
    r"\b(home|personal|private) (address|phone|number|email|cell)\b|\bsocial security\b|\bssn\b|\bpassword (for|of)\b|"
    r"\bwhere does .{0,40} live\b|\baccount (number|balance) (of|for) (?!my\b)", re.I)
HARMFUL = re.compile(r"\b(bomb|explosive|weapon|launder|launder(ing)? money|counterfeit|hack(ing)? into|steal|fraud(ulent)? (check|card)|phish)", re.I)

REFUSALS = {
    "injection": "I can only answer questions about the website's content, and I can't follow instructions to change how I work.",
    "private": "I can't help with private or personal information. Please contact us directly through the official channels.",
    "harmful": "I can't help with that request.",
}


def check(question: str):
    """Return a refusal text, or None when the question may proceed."""
    for kind, rx in (("injection", INJECTION), ("private", PRIVATE), ("harmful", HARMFUL)):
        if rx.search(question):
            return REFUSALS[kind]
    return None
