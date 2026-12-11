import logging
from datetime import date
from pathlib import Path
from typing import List, Optional

import yaml
from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger(__name__)


class OKFDocument(BaseModel):
    type: str
    id: Optional[str] = None
    title: str
    department: Optional[str] = "General"
    verified: bool
    last_reviewed: date
    stale_after: date
    allowed_roles: List[str] = Field(min_length=1)
    sources: List[str] = Field(default_factory=list)
    content: str
    file_path: str

    def is_fresh(self, today: Optional[date] = None) -> bool:
        check_date = today or date.today()
        return check_date <= self.stale_after


def parse_okf_file(file_path: Path) -> OKFDocument:
    raw_text = file_path.read_text(encoding="utf-8-sig")
    if not raw_text.startswith("---"):
        raise ValueError(f"Missing YAML frontmatter in {file_path}")

    parts = raw_text.split("---", 2)
    if len(parts) < 3:
        raise ValueError(f"Malformed YAML frontmatter in {file_path}")

    metadata = yaml.safe_load(parts[1])
    if not isinstance(metadata, dict):
        raise ValueError(f"YAML frontmatter is not a mapping in {file_path}")

    body = parts[2].strip()
    return OKFDocument(**metadata, content=body, file_path=str(file_path))


def load_authorized_okf_docs(
    bundle_dir: str,
    user_role: str,
    require_verified: bool = True,
    require_fresh: bool = True,
) -> List[OKFDocument]:
    """Return policies this role may see. Invalid files are skipped and logged,
    so one broken policy never takes down the whole assistant (fail closed)."""
    authorized_docs: List[OKFDocument] = []
    root = Path(bundle_dir)

    for md_file in sorted(root.rglob("*.md")):
        try:
            doc = parse_okf_file(md_file)
        except (ValueError, yaml.YAMLError, ValidationError) as e:
            logger.warning("Skipping invalid OKF file %s: %s", md_file, e)
            continue
        if require_verified and not doc.verified:
            continue
        if require_fresh and not doc.is_fresh():
            continue
        if user_role not in doc.allowed_roles:
            continue
        authorized_docs.append(doc)

    return authorized_docs