from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from swat_risk.common.schemas import RiskAssessment


@dataclass(frozen=True)
class BaselineConfig:
    # Keep this short + generic: this is NOT a “how to swat” playbook.
    high_severity_terms: Tuple[str, ...] = (
        "shots fired",
        "active shooter",
        "hostage",
        "bomb",
        "explosive",
        "gun",
        "rifle",
        "weapon",
        "armed",
    )

    # Generic “verification” cues (also kept minimal)
    verification_terms: Tuple[str, ...] = (
        "my name is",
        "i am at",
        "call me back",
        "my phone number",
    )


def _sigmoid(x: float) -> float:
    # σ(x) = 1 / (1 + e^{-x})
    return float(1.0 / (1.0 + np.exp(-x)))


def _count_terms(text: str, terms: Tuple[str, ...]) -> int:
    t = text.lower()
    return sum(1 for term in terms if term in t)


def _has_address_like_pattern(text: str) -> bool:
    # Very rough address-like pattern (number + word). Not reliable; just a toy feature.
    return bool(re.search(r"\b\d{1,6}\s+[a-zA-Z]{3,}\b", text))


def assess_transcript(transcript: str, cfg: BaselineConfig | None = None) -> RiskAssessment:
    cfg = cfg or BaselineConfig()
    t = transcript.strip()
    t_lower = t.lower()

    severity_hits = _count_terms(t_lower, cfg.high_severity_terms)
    verification_hits = _count_terms(t_lower, cfg.verification_terms)
    has_address = _has_address_like_pattern(t)

    # Toy linear scoring (you will replace with learned classifier):
    # Increase score with severity language; decrease with verification cues / address presence.
    z = 0.0
    z += 0.9 * severity_hits
    z -= 0.6 * verification_hits
    z -= 0.4 * (1 if has_address else 0)

    risk = _sigmoid(z)

    if risk < 0.33:
        band = "low"
    elif risk < 0.66:
        band = "medium"
    else:
        band = "high"

    reasons: List[str] = []
    if severity_hits > 0:
        reasons.append("high-severity incident language detected")
    if verification_hits == 0:
        reasons.append("few verification cues present (toy heuristic)")
    if not has_address:
        reasons.append("no address-like pattern detected (toy heuristic)")

    # Operator-friendly, standard questions (safe and common)
    suggested_questions: List[str] = [
        "What is the exact address and nearest cross street?",
        "What is your name and callback number?",
        "Are you currently at the location? If not, how do you know this information?",
        "Can you describe what you are seeing or hearing right now?",
    ]

    preview = (t[:240] + "...") if len(t) > 240 else t

    return RiskAssessment(
        risk=risk,
        risk_band=band,
        reasons=reasons[:5],
        suggested_questions=suggested_questions[:4],
        transcript_preview=preview,
    )
