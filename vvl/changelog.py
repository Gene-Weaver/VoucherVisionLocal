"""Read and parse CHANGELOG.md for GET /v1/changelog and deploy.sh release notes."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import vvl
from vvl import paths

_HEADING_RE = re.compile(r"^##\s+\[([^\]]+)\](?:\s*-\s*(\S+))?\s*$")
_BULLET_RE = re.compile(r"^\s*[-*]\s+(.*)$")
_LEAD_BOLD_RE = re.compile(r"^\*\*([^*]+)\*\*:\s*(.*)$")


def changelog_path() -> Path:
    return paths.app_root() / "CHANGELOG.md"


def _parse_item(text: str) -> dict:
    clean = text.strip()
    match = _LEAD_BOLD_RE.match(clean)
    if match:
        return {"lead": match.group(1).strip(), "text": match.group(2).strip(), "raw": clean}
    return {"lead": "", "text": clean, "raw": clean}


def parse(markdown: str) -> list[dict]:
    """Parse `## [version] - date` sections and their bullet items from Markdown."""
    releases: list[dict] = []
    current: dict | None = None
    for line in markdown.splitlines():
        heading = _HEADING_RE.match(line.strip())
        if heading:
            version = heading.group(1).strip()
            date = (heading.group(2) or "").strip() or None
            current = {
                "version": version,
                "date": date,
                "unreleased": version.lower() == "unreleased",
                "items": [],
            }
            releases.append(current)
            continue
        if current is None:
            continue
        bullet = _BULLET_RE.match(line)
        if bullet:
            text = bullet.group(1).strip()
            if text:
                current["items"].append(_parse_item(text))
    return [r for r in releases if r["items"]]


def load(path: Path | None = None) -> dict:
    """Return `{"current_version": str, "releases": [...]}` for GET /v1/changelog."""
    target = path or changelog_path()
    try:
        markdown = target.read_text(encoding="utf-8")
    except OSError:
        markdown = ""
    return {
        "current_version": vvl.__version__,
        "releases": parse(markdown),
    }


def section_markdown(version: str, path: Path | None = None) -> str | None:
    """Return the Markdown bullet list for `version` (exact match, ignoring a leading `v`), or None."""
    wanted = version.strip().lstrip("vV")
    data = load(path)
    for release in data["releases"]:
        if release["version"].lstrip("vV").lower() == wanted.lower():
            return "\n".join(f"- {item['raw']}" for item in release["items"])
    return None


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("Usage: python -m vvl.changelog <version>", file=sys.stderr)
        return 2
    notes = section_markdown(args[0])
    if not notes:
        return 1
    print(notes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
