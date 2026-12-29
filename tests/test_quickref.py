"""Check quickref examples and navigation in the Markdown sources."""

import json
import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
QUICKREF = DOCS / "quickref"
PAGES = sorted(QUICKREF.rglob("*.md"))
INDEXES = {QUICKREF / "index.md"}
for page in PAGES:
    for directory in page.parents:
        if directory == QUICKREF:
            break
        INDEXES.add(directory / "index.md")

FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")
LINK = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
BULLET = re.compile(r"^- \[[^\]]+\]\(([^)]+)\):[ \t]+(\S.*)$", re.MULTILINE)


def read(path):
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".ipynb":
        text = "\n\n".join(
            "".join(cell["source"])
            for cell in json.loads(text)["cells"]
            if cell["cell_type"] == "markdown"
        )
    return text


def parse_page(path):
    """Separate prose from fenced blocks, keeping source line numbers."""
    prose = []
    blocks = []
    fence = None
    for number, line in enumerate(read(path).splitlines(), 1):
        match = FENCE.fullmatch(line)
        if fence is None:
            if match:
                fence, tag = match.groups()
                start = number + 1
                body = []
            else:
                prose.append(line)
        elif match and match[1].startswith(fence) and not match[2].strip():
            blocks.append((tag.strip(), start, "\n".join(body)))
            fence = None
        else:
            body.append(line)
    assert fence is None, f"{path}:{start - 1}: unclosed fence"
    return "\n".join(prose), blocks


def is_redirect(path):
    return re.match(r"^---\n(?:[^\n]+\n)*?orphan: true\n", read(path))


def page_id(path):
    return path.relative_to(QUICKREF).as_posix()


@pytest.mark.parametrize("path", PAGES, ids=page_id)
def test_quickref_page(path, tmp_path, monkeypatch):
    prose, blocks = parse_page(path)
    targets = []
    for link in LINK.findall(prose):
        if link.startswith(("#", "https://", "http://")):
            continue
        name, _, anchor = link.partition("#")
        target = (path.parent / name).resolve()
        assert target.is_file(), link
        targets.append(target)
        if anchor:
            text, _ = parse_page(target)
            headings = re.findall(r"^#+ (.+)$", text, re.MULTILINE)
            anchors = {
                re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")
                for h in headings
            }
            # explicit myst labels, e.g. (my-label)=
            anchors.update(re.findall(r"^\((\S+)\)=$", text, re.MULTILINE))
            assert anchor in anchors, link

    if is_redirect(path):
        assert any(p in PAGES and not is_redirect(p) for p in targets)
        return

    assert len(re.findall(r"^#\s+\S", prose, re.MULTILINE)) == 1
    monkeypatch.chdir(tmp_path)
    namespace = {"__name__": "__main__"}
    for tag, start, body in blocks:
        if tag.startswith("python"):
            assert tag in {"python", "python quickref-skip"}
        if tag == "python":
            source = "\n" * (start - 1) + body
            exec(compile(source, str(path), "exec"), namespace)  # noqa: S102


@pytest.mark.parametrize("index", sorted(INDEXES), ids=page_id)
def test_quickref_index(index):
    directory = index.parent
    children = [
        p.name
        for p in directory.glob("*.md")
        if p != index and not is_redirect(p)
    ]
    children.extend(
        f"{p.parent.name}/index.md"
        for p in INDEXES
        if p.parent.parent == directory
    )
    prose, blocks = parse_page(index)
    assert sorted(name for name, _ in BULLET.findall(prose)) == sorted(
        children
    )

    entries = []
    for tag, _, body in blocks:
        if tag == "{toctree}":
            assert ":hidden:" in body.splitlines()
            for line in body.splitlines():
                if line.strip() and not line.startswith(":"):
                    entries.append(line.strip() + ".md")
    assert sorted(entries) == sorted(children)


def test_quickref_llms_txt():
    topics = BULLET.findall(read(QUICKREF / "index.md"))
    prefix = "_sources/quickref/"
    links = [
        (name.removeprefix(prefix), summary)
        for name, summary in BULLET.findall(read(DOCS / "llms.txt"))
        if name.startswith(prefix)
    ]
    assert [name for name, _ in links].count("index.md") == 1
    assert sorted(item for item in links if item[0] != "index.md") == sorted(
        topics
    )
