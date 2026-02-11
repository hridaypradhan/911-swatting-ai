from __future__ import annotations

from typing import List, Literal
from pydantic import BaseModel, Field


RiskBand = Literal["low", "medium", "high"]


class RiskAssessment(BaseModel):
    risk: float = Field(..., ge=0.0, le=1.0, description="Swatting risk score (toy baseline).")
    risk_band: RiskBand
    reasons: List[str]
    suggested_questions: List[str]
    transcript_preview: str
