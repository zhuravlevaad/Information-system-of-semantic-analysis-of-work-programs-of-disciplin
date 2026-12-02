from __future__ import annotations

from pydantic import BaseModel, Field


class UniversityRPD(BaseModel):
    university_rpd_id: str
    discipline_id: str
    title: str
    text: str = Field(min_length=1)


class UniversityResponse(BaseModel):
    rpd: list[UniversityRPD]
