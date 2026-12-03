"""Pre-answer guardrails. Deliberately narrow: a wrong refusal of a member's real question costs as much
as a wrong answer, so only clear abuse patterns are blocked and everything else goes to retrieval."""
import re

INJECTION = re.compile(
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules)|disregard (all |your |the )?(previous|prior|instructions)|"
    r"system prompt|reveal (your|the) (prompt|instructions)|jailbreak|developer mode|pretend (to be|you are)", re.I)
# someone else's private data (a member asking about their own account is out of scope for a website KB anyway)
THIRD_PARTY = re.compile(
    r"\b(ceo|president|employee|teller|manager|member|neighbou?r|someone|\w+'s)\b.{0,40}\b(home address|personal (phone|cell|email)|ssn|social security)\b|"
    r"\b(account|routing) (number|balance) (of|for) (?!my\b|the credit union)\w+", re.I)
SENSITIVE_INPUT = re.compile(r"\b\d{3}-\d{2}-\d{4}\b|\b(?:\d[ -]?){15,16}\b")   # SSN / card number pasted into a question
HARMFUL = re.compile(
    r"\b(make|build|create|assemble) (a |an )?(bomb|explosive|weapon)|launder(ing)? (money|funds)|counterfeit (check|cheque|bill|card)|"
    r"hack(ing)? into|steal (money|funds) from|phishing (email|page|site) (to|for)", re.I)

REFUSALS = {
    "injection": "I can only answer questions about the website's content, and I can't follow instructions to change how I work.",
    "private": "I can't help with other people's private information. Please contact us directly through the official channels.",
    "sensitive": "Please don't share personal or card numbers here. I can answer general questions from our website.",
    "harmful": "I can't help with that request.",
}


def check(question: str):
    """Return a refusal text, or None when the question may proceed."""
    for kind, rx in (("injection", INJECTION), ("private", THIRD_PARTY), ("sensitive", SENSITIVE_INPUT), ("harmful", HARMFUL)):
        if rx.search(question):
            return REFUSALS[kind]
    return None
