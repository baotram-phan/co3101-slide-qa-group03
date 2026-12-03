import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Hit:
    page_id: str
    score: float


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path, value):
    """Commit one complete JSON file atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rank(page_ids, scores, k=5):
    if k < 1:
        raise ValueError("k phải lớn hơn 0.")
    hits = [Hit(pid, float(score)) for pid, score in zip(page_ids, scores, strict=True)]
    # Stable ties preserve the corpus order, matching W5.
    return sorted(hits, key=lambda hit: -hit.score)[:k]
