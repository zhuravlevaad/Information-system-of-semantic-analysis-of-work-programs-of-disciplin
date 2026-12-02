from __future__ import annotations

import httpx

from ..config import UNIVERSITY_API_TOKEN, UNIVERSITY_API_URL
from ..schemas import UniversityResponse


class UniversityClient:
    def __init__(self, url: str | None = None, token: str | None = None) -> None:
        self.url = (url or UNIVERSITY_API_URL).strip()
        self.token = token if token is not None else UNIVERSITY_API_TOKEN

    def fetch_rpd(self) -> UniversityResponse:
        if not self.url:
            raise ValueError("UNIVERSITY_API_URL не указан в .env")
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        with httpx.Client(timeout=30) as client:
            response = client.get(self.url, headers=headers)
            response.raise_for_status()
            return UniversityResponse.model_validate(response.json())
