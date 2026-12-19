"""Exercise public examples and check links across guides and design contracts."""

import json
import re
import runpy
import socket
from pathlib import Path

import jax
import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = (
    ROOT / "README.md",
    *sorted(
        p
        for p in (ROOT / "docs").rglob("*.md")
        if p.parts[-2] not in {"dev", "designs"}
    ),
)
PYTHON = re.compile(r"^```python\n(.*?)^```$", re.MULTILINE | re.DOTALL)


@pytest.mark.parametrize(
    "page",
    [page for page in PAGES if PYTHON.search(page.read_text())],
    ids=lambda page: page.name,
)
def test_guide_runs_in_order(
    page: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if page.name == "low-precision-compute.md" and jax.device_count() < 4:
        pytest.skip("The compute guide builds a 2 × 2 mesh")

    monkeypatch.chdir(tmp_path)
    namespace: dict[str, object] = {"__name__": "__main__"}
    text = page.read_text()
    for block in PYTHON.finditer(text):
        # Preserve Markdown line numbers in tracebacks and definitions across blocks.
        padding = "\n" * text.count("\n", 0, block.start(1))
        exec(compile(padding + block[1], str(page), "exec"), namespace)  # noqa: S102


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def reject(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            pytest.fail(f"Network access in offline guide: {address}")
        return connect(sock, address)

    connect = socket.socket.connect
    monkeypatch.setattr(socket.socket, "connect", reject)


@pytest.mark.parametrize(
    "script", sorted((ROOT / "examples").rglob("*.py")), ids=lambda p: p.name
)
def test_cpu_examples(script, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(script), run_name="__main__")


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_public_python_fences_are_collected(page):
    text = page.read_text()
    assert len(PYTHON.findall(text)) == len(
        re.findall(r"^ *(?:`{3,}|~{3,})(?:python|py)\b", text, re.MULTILINE)
    ), page


def test_redirects_point_to_public_pages():
    docs = ROOT / "docs"
    for old, new in json.loads((docs / "redirects.json").read_text()).items():
        assert not (docs / old).exists(), old
        assert docs / new in PAGES, new


@pytest.mark.parametrize(
    "page",
    [
        *PAGES,
        *sorted((ROOT / "docs/designs").rglob("*.md")),
        *sorted((ROOT / "docs/dev").rglob("*.md")),
        *sorted((ROOT / "src").rglob("EGM.md")),
    ],
    ids=lambda page: str(page.relative_to(ROOT)),
)
def test_documentation_links(page):
    for target in re.findall(r"\]\(([^ )]+)\)", page.read_text()):
        path, _, frag = target.partition("#")
        if ":" in path:
            continue
        dest = page.parent / path if path else page
        assert dest.exists(), target
        if frag and dest.suffix == ".md":
            headings = re.findall(r"^#+ (.*)$", dest.read_text(), re.MULTILINE)
            assert frag in {
                re.sub(r"[^\w -]", "", re.sub(r"\]\([^)]*\)", "]", h.lower())).replace(
                    " ", "-"
                )
                for h in headings
            }, target
