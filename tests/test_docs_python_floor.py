"""Keep README Python floor documentation aligned with pyproject.toml."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REQUIRES_FLOOR_RE = re.compile(r">=\s*(?P<major>\d+)\.(?P<minor>\d+)")
PYTHON_VERSION_RE = re.compile(r"\bPython\s+(?P<major>\d+)\.(?P<minor>\d+)\b", re.IGNORECASE)
VERSION_TOKEN_RE = re.compile(r"(?<![\d.])(?P<major>3)\.(?P<minor>\d+)(?![\d.])")
PACKAGING_HEADING = "### Python version requirement and packaging"


def _requires_python_floor(pyproject_path: Path = ROOT / "pyproject.toml") -> tuple[int, int]:
    config = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    spec = str(config.get("project", {}).get("requires-python", ""))
    match = REQUIRES_FLOOR_RE.search(spec)
    assert match, f"Could not parse minimum Python version from requires-python={spec!r}"
    return (int(match.group("major")), int(match.group("minor")))


def _extract_subsection(markdown: str, heading: str) -> str:
    pattern = re.compile(
        rf"^{re.escape(heading)}\s*$\n(?P<body>.*?)(?=^#{{1,3}}\s|\Z)",
        re.MULTILINE | re.DOTALL,
    )
    match = pattern.search(markdown)
    assert match, f"Missing heading {heading!r} in README.md"
    return match.group("body").strip()


def _assert_packaging_section_matches_floor(readme_text: str, floor: tuple[int, int]) -> None:
    floor_str = f"{floor[0]}.{floor[1]}"
    section = _extract_subsection(readme_text, PACKAGING_HEADING)
    mentioned_python = [
        (int(m.group("major")), int(m.group("minor"))) for m in PYTHON_VERSION_RE.finditer(section)
    ]
    assert floor in mentioned_python, (
        f"Packaging subsection must state Python {floor_str} as the floor; "
        f"found {[f'{maj}.{min_}' for maj, min_ in mentioned_python]} in:\n{section}"
    )
    stale_versions = [
        f"{m.group('major')}.{m.group('minor')}"
        for m in VERSION_TOKEN_RE.finditer(section)
        if (int(m.group("major")), int(m.group("minor"))) < floor
    ]
    assert not stale_versions, (
        f"Packaging subsection must not claim an older Python floor ({stale_versions}) "
        f"below requires-python >= {floor_str} in:\n{section}"
    )


def _assert_readme_has_no_stale_floor_claims(readme_text: str, floor: tuple[int, int]) -> None:
    floor_str = f"{floor[0]}.{floor[1]}"
    stale_mentions = [
        f"{m.group('major')}.{m.group('minor')}"
        for m in PYTHON_VERSION_RE.finditer(readme_text)
        if (int(m.group("major")), int(m.group("minor"))) < floor
    ]
    assert not stale_mentions, (
        f"README.md mentions Python version(s) below requires-python >= {floor_str}: "
        f"{stale_mentions}"
    )


def test_readme_packaging_section_matches_requires_python() -> None:
    floor = _requires_python_floor()
    assert floor == (3, 13), f"Expected requires-python floor (3, 13), got {floor}"
    readme_text = (ROOT / "README.md").read_text(encoding="utf-8")
    _assert_packaging_section_matches_floor(readme_text, floor)
    _assert_readme_has_no_stale_floor_claims(readme_text, floor)


@pytest.mark.parametrize(
    "body,accepted",
    [
        ("This project requires Python 3.13 or newer, as declared in `pyproject.toml`.", True),
        ("This project requires Python 3.13+.", True),
        ("This project requires Python 3.12 or newer, as declared in `pyproject.toml`.", False),
        ("This project requires Python 3.13 or newer (formerly 3.12).", False),
        ("Packaging is unified in `pyproject.toml`.", False),
    ],
)
def test_packaging_section_floor_validation(body: str, accepted: bool) -> None:
    markdown = f"{PACKAGING_HEADING}\n\n{body}\n"
    if accepted:
        _assert_packaging_section_matches_floor(markdown, (3, 13))
    else:
        with pytest.raises(AssertionError):
            _assert_packaging_section_matches_floor(markdown, (3, 13))
