from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from ..models import CompanyProfile, SourceDocument, SourceFailure


@dataclass
class SourceResult:
    documents: list[SourceDocument] = field(default_factory=list)
    failures: list[SourceFailure] = field(default_factory=list)


class SourceAdapter(Protocol):
    platform: str

    async def collect(
        self, company: CompanyProfile, query: str | None = None
    ) -> SourceResult: ...
