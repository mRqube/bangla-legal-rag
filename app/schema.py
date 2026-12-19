from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .normalize import to_bn_digits


@dataclass
class Page:
    """One page of a source document (or one whole document when it has no pages)."""

    source: str
    page: int | None
    text: str
    section: str | None = None


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str
    pages: list[int] = field(default_factory=list)
    section: str | None = None
    title: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**d)

    def cite_label(self) -> str:
        """Human-readable citation, e.g. 'labour_act.pdf, পৃষ্ঠা ৪৫, ধারা ১০০'."""
        parts = [self.source]
        if self.pages:
            pg = "–".join(to_bn_digits(str(p)) for p in sorted({self.pages[0], self.pages[-1]}))
            parts.append(f"পৃষ্ঠা {pg}")
        if self.section:
            parts.append(f"ধারা {self.section}")
        return ", ".join(parts)
