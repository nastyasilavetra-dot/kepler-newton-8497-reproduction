from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJ = ROOT / ".trackio"
PAGES = PROJ / "logbook" / "pages"
CELL_MARKER = re.compile(r"<!-- trackio-cell\n(\{.*?\})\n-->", re.DOTALL)
EXPECTED = {
    "k3-context-length-newton-vs-kepler": "K3 final verdict — consistent non-support",
    "negative-results": "Final negative-results synthesis",
    "conclusion": "Final four-claim synthesis",
}
EXPECTED_ARTIFACTS = {
    "k3-public-evidence/k3-final-report:v0",
    "k3-public-evidence/k3-seed-sensitivity:v0",
    "k3-public-evidence/k3-crossover-figure:v0",
    "k3-public-evidence/k3-public-evidence-bundle:v0",
}
ARTIFACTS_BUCKET = "chupilka/repro-from-kepler-to-newton-artifacts"
SECRET_PATTERNS = (
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._-]{20,}", re.IGNORECASE),
)


def _manifest_nodes(node: dict) -> list[dict]:
    return [
        node,
        *(
            child
            for child_node in node.get("children", [])
            for child in _manifest_nodes(child_node)
        ),
    ]


def _page_path(slug: str) -> Path:
    if slug == "index":
        return PAGES / "index.md"
    return PAGES / slug / "page.md"


def _cells(path: Path) -> list[dict]:
    return [
        json.loads(match)
        for match in CELL_MARKER.findall(path.read_text(encoding="utf-8"))
    ]


def test_final_logbook_cells_parse_and_are_unique() -> None:
    manifest = json.loads((PROJ / "logbook/logbook.json").read_text(encoding="utf-8"))
    ids: list[str] = []
    cells_by_page: dict[str, list[dict]] = {}

    for node in _manifest_nodes(manifest["root"]):
        slug = node["slug"]
        path = _page_path(slug)
        assert path.is_file(), f"missing registered page: {slug}"
        cells = _cells(path)
        cells_by_page[slug] = cells
        ids.extend(cell["id"] for cell in cells)

    assert len(ids) == len(set(ids)), "duplicate Trackio cell IDs"
    for slug, title in EXPECTED.items():
        assert sum(cell["title"] == title for cell in cells_by_page[slug]) == 1

    k3_final = next(
        cell
        for cell in cells_by_page["k3-context-length-newton-vs-kepler"]
        if cell["title"] == EXPECTED["k3-context-length-newton-vs-kepler"]
    )
    conclusion_final = next(
        cell
        for cell in cells_by_page["conclusion"]
        if cell["title"] == EXPECTED["conclusion"]
    )
    obsolete = next(
        cell
        for cell in cells_by_page["conclusion"]
        if cell["title"] == "Current summary — K1 Figure 3b complete"
    )
    assert k3_final.get("pinned") is True
    assert conclusion_final.get("pinned") is True
    assert obsolete.get("pinned") is not True


def test_final_artifact_references_are_registered() -> None:
    metadata = json.loads((PROJ / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["autosync"] is True
    assert EXPECTED_ARTIFACTS <= set(metadata["local_artifacts"])

    k3_text = _page_path("k3-context-length-newton-vs-kepler").read_text(
        encoding="utf-8"
    )
    for artifact in EXPECTED_ARTIFACTS:
        public_url = f"https://huggingface.co/buckets/{ARTIFACTS_BUCKET}#{artifact}"
        assert k3_text.count(public_url) == 1
        assert f"trackio-artifact://{artifact}" not in k3_text


def test_changed_logbook_surfaces_contain_no_obvious_credentials() -> None:
    paths = [
        _page_path("k3-context-length-newton-vs-kepler"),
        _page_path("negative-results"),
        _page_path("conclusion"),
        PROJ / "metadata.json",
    ]
    for path in paths:
        text = path.read_text(encoding="utf-8")
        for pattern in SECRET_PATTERNS:
            assert pattern.search(text) is None, f"credential-like text in {path}"
