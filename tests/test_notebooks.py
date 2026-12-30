"""Execute every lesson from a clean kernel and keep the source tree untouched."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LESSONS = sorted((ROOT / "notebooks").glob("*.ipynb"))


def test_reading_order_and_local_links() -> None:
    assert len(LESSONS) == 12
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)]+)\)", readme)
    local = [ROOT / link for link in links if not link.startswith("https://")]
    assert all(path.is_file() for path in local)
    assert [p for p in local if p.suffix == ".ipynb"] == LESSONS


@pytest.mark.parametrize("path", LESSONS, ids=[p.stem for p in LESSONS])
def test_lesson(path: Path, tmp_path: Path) -> None:
    import nbformat
    from nbclient import NotebookClient

    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    client = NotebookClient(
        notebook, timeout=180, kernel_name="python3", record_timing=False
    )
    client.execute(cwd=str(path.parent))
    for cell in notebook.cells:
        for output in cell.get("outputs", []):
            assert output.output_type != "error"
    nbformat.write(notebook, tmp_path / path.name)
