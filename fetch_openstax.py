"""Pure-Python OpenStax CC-BY 4.0 fetcher and noise-filtered CNXML-to-Markdown converter.

Uses sparse Git clones (skipping media images) from official `github.com/openstax/osbooks-*`
repositories and parses CNXML XML directly into clean concept-focused Markdown under
`data/curriculum/openstax/` for `ingest.py`.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class OpenStaxBookSpec:
    slug: str
    repo: str
    collection_rel: str
    source_title: str
    subject: str
    grade: str


OPENSTAX_BOOKS: tuple[OpenStaxBookSpec, ...] = (
    OpenStaxBookSpec(
        slug="elementary-algebra-2e",
        repo="osbooks-prealgebra-bundle",
        collection_rel="collections/elementary-algebra-2e.collection.xml",
        source_title="OpenStax Elementary Algebra 2e (CC-BY 4.0)",
        subject="math",
        grade="9",
    ),
    OpenStaxBookSpec(
        slug="intermediate-algebra-2e",
        repo="osbooks-prealgebra-bundle",
        collection_rel="collections/intermediate-algebra-2e.collection.xml",
        source_title="OpenStax Intermediate Algebra 2e (CC-BY 4.0)",
        subject="math",
        grade="10",
    ),
    OpenStaxBookSpec(
        slug="precalculus-2e",
        repo="osbooks-college-algebra-bundle",
        collection_rel="collections/precalculus-2e.collection.xml",
        source_title="OpenStax Precalculus 2e (CC-BY 4.0)",
        subject="math",
        grade="11",
    ),
    OpenStaxBookSpec(
        slug="statistics",
        repo="osbooks-statistics",
        collection_rel="collections/statistics.collection.xml",
        source_title="OpenStax High School Statistics (CC-BY 4.0)",
        subject="math",
        grade="11",
    ),
    OpenStaxBookSpec(
        slug="calculus-volume-1",
        repo="osbooks-calculus-bundle",
        collection_rel="collections/calculus-volume-1.collection.xml",
        source_title="OpenStax Calculus Volume 1 (CC-BY 4.0)",
        subject="math",
        grade="12",
    ),
    OpenStaxBookSpec(
        slug="physics",
        repo="osbooks-physics",
        collection_rel="collections/physics.collection.xml",
        source_title="OpenStax High School Physics (CC-BY 4.0)",
        subject="physics",
        grade="10",
    ),
    OpenStaxBookSpec(
        slug="college-physics-ap-courses-2e",
        repo="osbooks-college-physics-bundle",
        collection_rel="collections/college-physics-ap-courses-2e.collection.xml",
        source_title="OpenStax College Physics for AP Courses 2e (CC-BY 4.0)",
        subject="physics",
        grade="12",
    ),
    OpenStaxBookSpec(
        slug="chemistry-2e",
        repo="osbooks-chemistry-bundle",
        collection_rel="collections/chemistry-2e.collection.xml",
        source_title="OpenStax Chemistry 2e (CC-BY 4.0)",
        subject="chemistry",
        grade="10",
    ),
    OpenStaxBookSpec(
        slug="biology-ap-courses-2e",
        repo="osbooks-biology-bundle",
        collection_rel="collections/biology-ap-courses-2e.collection.xml",
        source_title="OpenStax Biology for AP Courses 2e (CC-BY 4.0)",
        subject="biology",
        grade="11",
    ),
)

_SKIP_CHAPTER_RE = re.compile(
    r"\b(?:preface|appendix|index|answer key|review exercises|chapter review|"
    r"practice test|periodic table|solutions|about the authors)\b",
    re.IGNORECASE,
)

_SKIP_TAGS = {
    "glossary",
    "exercise",
    "problem",
    "solution",
    "media",
    "image",
    "metadata",
    "cite",
    "footnote",
    "figure",
}

_SKIP_NOTE_CLASSES = {
    "os-teacher",
    "teacher",
    "watch-physics",
    "virtual-physics",
    "snap-lab",
    "interactive",
    "links-to-learning",
    "link-to-learning",
    "everyday-life",
    "career-connection",
    "media-2",
    "try",
    "try-it",
    "howto",
    "calculator",
}

_SKIP_SECTION_CLASSES = {
    "check-understanding",
    "concept",
    "conceptual-questions",
    "critical-thinking",
    "multiple-choice",
    "short-answer",
    "extended-response",
    "section-exercises",
    "practice",
    "review-exercises",
    "problems-exercises",
    "ap-test-prep",
    "key-terms",
    "references",
    "homework",
    "exercises",
    "free-response",
    "true-false",
    "fill-in-the-blank",
    "performance",
    "technology",
    "visual-connection",
    "art-connection",
    "review",
    "glossary",
    "try-it",
    "self-check",
    "practice-perfect",
    "everyday-math",
    "writing-exercises",
}

_SKIP_SECTION_TITLE_RE = re.compile(
    r"^(?:section key terms|check your understanding|concept items|critical thinking|"
    r"test prep|review exercises|practice test|chapter review|exercises|homework|"
    r"problems|key terms|glossary|references|visual connection|art connection|"
    r"try it|self-check|solutions|answer key|be prepared|writing exercises)\b",
    re.IGNORECASE,
)


def _local_tag(tag: str) -> str:
    return tag.split("}", 1)[-1].lower() if "}" in tag else tag.lower()


def _class_tokens(el: ET.Element) -> set[str]:
    raw = el.attrib.get("class", "")
    return {tok.strip().lower() for tok in raw.split() if tok.strip()}


def _clean_ws(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    cleaned = re.sub(r"\s+([.,;:!?)\]}])", r"\1", cleaned)
    cleaned = re.sub(r"([(\[{])\s+", r"\1", cleaned)
    return cleaned


def _clean_multiline_math(text: str) -> str:
    lines = [_clean_ws(line) for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def _mathml_to_text(el: ET.Element) -> str:
    """Convert a MathML subtree into readable Unicode/plain-text math notation."""
    tag = _local_tag(el.tag)
    children = list(el)

    if tag in ("mi", "mn", "mo", "mtext", "ms"):
        txt = re.sub(r"\s+", " ", "".join(el.itertext())).strip()
        if tag == "mo" and txt in ("=", "+", "−", "-", "*", "/", "<", ">", "≤", "≥", "≈", "→", "±"):
            return f" {txt} "
        return txt

    if tag == "mtable":
        rows: list[str] = []
        for row_el in children:
            if _local_tag(row_el.tag) == "mtr":
                cells = [
                    _mathml_to_text(cell).strip()
                    for cell in row_el
                    if _local_tag(cell.tag) in ("mtd", "mlabeledtr") or True
                ]
                joined = " ".join(c for c in cells if c)
                if joined:
                    rows.append(joined)
        return "\n".join(rows)

    if tag == "mfrac" and len(children) >= 2:
        num = _mathml_to_text(children[0]).strip()
        den = _mathml_to_text(children[1]).strip()
        return f"({num})/({den})"

    if tag == "msup" and len(children) >= 2:
        base = _mathml_to_text(children[0]).strip()
        exp = _mathml_to_text(children[1]).strip()
        return f"{base}^({exp})" if len(exp) > 1 else f"{base}^{exp}"

    if tag == "msub" and len(children) >= 2:
        base = _mathml_to_text(children[0]).strip()
        sub = _mathml_to_text(children[1]).strip()
        return f"{base}_{sub}"

    if tag == "msubsup" and len(children) >= 3:
        base = _mathml_to_text(children[0]).strip()
        sub = _mathml_to_text(children[1]).strip()
        sup = _mathml_to_text(children[2]).strip()
        return f"{base}_{sub}^{sup}"

    if tag == "msqrt":
        inner = "".join(_mathml_to_text(c) for c in children).strip()
        return f"√({inner})"

    if tag == "mroot" and len(children) >= 2:
        rad = _mathml_to_text(children[0]).strip()
        idx = _mathml_to_text(children[1]).strip()
        return f"root({idx}, {rad})"

    if tag == "mfenced":
        open_ch = el.attrib.get("open", "(")
        close_ch = el.attrib.get("close", ")")
        inner = ", ".join(_mathml_to_text(c).strip() for c in children)
        return f"{open_ch}{inner}{close_ch}"

    parts = [el.text or ""]
    for c in children:
        parts.append(_mathml_to_text(c))
        if c.tail:
            parts.append(c.tail)
    raw = "".join(parts)
    if "\n" in raw:
        return _clean_multiline_math(raw)
    return _clean_ws(raw)


def _build_id_map(root: ET.Element) -> dict[str, str]:
    id_map: dict[str, str] = {}
    for node in root.iter():
        nid = node.attrib.get("id", "").strip()
        if not nid:
            continue
        tag = _local_tag(node.tag)
        label = tag.capitalize()
        for child in node:
            if _local_tag(child.tag) == "title":
                title_txt = re.sub(r"\s+", " ", "".join(child.itertext())).strip()
                if title_txt:
                    label = f"{tag.capitalize()} ({title_txt})"
                break
        if tag in ("figure", "table", "equation", "example", "section", "note", "exercise"):
            id_map[nid] = label
    return id_map


def _resolve_link_text(el: ET.Element, id_map: dict[str, str]) -> str:
    explicit = re.sub(r"\s+", " ", "".join(el.itertext())).strip()
    if explicit:
        return explicit
    target = el.attrib.get("target-id", "").strip()
    if target and target in id_map:
        return id_map[target]
    t_low = target.lower()
    if "fig" in t_low:
        return "the figure"
    if "tab" in t_low:
        return "the table"
    if "eq" in t_low:
        return "the equation"
    if "ex" in t_low:
        return "the example"
    return "this section"


def _inline_text(el: ET.Element, id_map: dict[str, str] | None = None) -> str:
    """Extract inline text from a CNXML paragraph/item/title while skipping noise tags."""
    tag = _local_tag(el.tag)
    if tag in _SKIP_TAGS:
        return ""
    if tag == "math":
        return _mathml_to_text(el)
    if tag == "link":
        return _resolve_link_text(el, id_map or {})
    if tag in ("sup",):
        inner = _clean_ws("".join(_inline_text(c, id_map) for c in el) or (el.text or ""))
        return f"^{inner}" if inner else ""
    if tag in ("sub",):
        inner = _clean_ws("".join(_inline_text(c, id_map) for c in el) or (el.text or ""))
        return f"_{inner}" if inner else ""

    parts: list[str] = []
    if el.text:
        parts.append(el.text)
    for child in el:
        ctag = _local_tag(child.tag)
        if ctag in _SKIP_TAGS:
            pass
        elif ctag == "math":
            parts.append(" " + _mathml_to_text(child) + " ")
        elif ctag == "link":
            parts.append(" " + _resolve_link_text(child, id_map or {}) + " ")
        elif ctag in ("newline",):
            parts.append(" ")
        else:
            parts.append(_inline_text(child, id_map))
        if child.tail:
            parts.append(child.tail)
    raw = "".join(parts)
    if "\n" in raw:
        return _clean_multiline_math(raw)
    return _clean_ws(raw)


def _format_table_block(table_el: ET.Element, id_map: dict[str, str]) -> list[str]:
    blocks: list[str] = []
    for child in table_el:
        if _local_tag(child.tag) == "title":
            title_txt = _inline_text(child, id_map)
            if title_txt:
                blocks.append(f"Table: {title_txt}")
            break

    for node in table_el.iter():
        if _local_tag(node.tag) == "row":
            cells = [
                _inline_text(cell, id_map)
                for cell in node
                if _local_tag(cell.tag) == "entry"
            ]
            clean_cells = [c for c in cells if c]
            if clean_cells:
                blocks.append("| " + " | ".join(clean_cells) + " |")
    return blocks


def _should_skip_element(el: ET.Element) -> bool:
    tag = _local_tag(el.tag)
    if tag in _SKIP_TAGS:
        return True
    classes = _class_tokens(el)
    if tag == "note" and (classes & _SKIP_NOTE_CLASSES):
        return True
    if tag == "section":
        if classes & _SKIP_SECTION_CLASSES:
            return True
        for child in el:
            if _local_tag(child.tag) == "title":
                title_txt = _clean_ws("".join(child.itertext()))
                if _SKIP_SECTION_TITLE_RE.match(title_txt):
                    return True
                break
    return False


def _collect_blocks(
    el: ET.Element,
    out: list[str],
    depth: int = 0,
    id_map: dict[str, str] | None = None,
) -> None:
    if _should_skip_element(el):
        return

    tag = _local_tag(el.tag)
    if tag in ("para",):
        txt = _inline_text(el, id_map)
        if txt:
            out.append(txt)
        return

    if tag == "list":
        for item in el:
            if _local_tag(item.tag) == "item":
                txt = _inline_text(item, id_map)
                if txt:
                    out.append(f"- {txt}")
        return

    if tag == "equation":
        txt = _inline_text(el, id_map)
        if txt:
            out.append(f"Equation: {txt}")
        return

    if tag == "table":
        table_blocks = _format_table_block(el, id_map or {})
        out.extend(table_blocks)
        return

    if tag == "example":
        ex_blocks: list[str] = []
        for child in el:
            _collect_blocks(child, ex_blocks, depth + 1, id_map)
        if ex_blocks:
            ex_blocks[0] = f"Example: {ex_blocks[0]}"
            out.extend(ex_blocks)
        return

    if tag in ("section", "note"):
        sub_blocks: list[str] = []
        sec_title = ""
        for child in el:
            if _local_tag(child.tag) == "title" and not sec_title:
                sec_title = _inline_text(child, id_map)
            else:
                _collect_blocks(child, sub_blocks, depth + 1, id_map)
        if sub_blocks:
            if sec_title and tag == "section":
                out.append(f"### {sec_title}")
            elif sec_title and tag == "note":
                out.append(f"**{sec_title}:**")
            out.extend(sub_blocks)
        return

    for child in el:
        if _local_tag(child.tag) == "title" and depth == 0:
            continue
        _collect_blocks(child, out, depth, id_map)


def parse_cnxml_module(cnxml_path: Path) -> tuple[str, str] | None:
    """Parse a single OpenStax CNXML module into (module_title, clean_markdown_body)."""
    xml_text = cnxml_path.read_text(encoding="utf-8")
    root = ET.fromstring(xml_text)
    id_map = _build_id_map(root)

    title = ""
    content_el: ET.Element | None = None
    for child in root:
        ctag = _local_tag(child.tag)
        if ctag == "title" and not title:
            title = _inline_text(child, id_map)
        elif ctag == "content":
            content_el = child

    if content_el is None:
        return None
    if _SKIP_CHAPTER_RE.search(title):
        return None

    blocks: list[str] = []
    _collect_blocks(content_el, blocks, depth=0, id_map=id_map)
    body = "\n\n".join(b for b in blocks if b.strip()).strip()
    if len(body) < 120:
        return None
    return title or cnxml_path.parent.name, body


def parse_collection_modules(collection_xml_path: Path) -> list[tuple[str, str]]:
    """Extract ordered (chapter_title, module_id) pairs from an OpenStax collection XML."""
    root = ET.fromstring(collection_xml_path.read_text(encoding="utf-8"))
    pairs: list[tuple[str, str]] = []

    def _walk(node: ET.Element, current_chapter: str) -> None:
        chapter = current_chapter
        if _local_tag(node.tag) == "subcollection":
            for child in node:
                if _local_tag(child.tag) == "title":
                    chapter = _clean_ws("".join(child.itertext()))
                    break
            if _SKIP_CHAPTER_RE.search(chapter):
                return

        if _local_tag(node.tag) == "module":
            doc_id = node.attrib.get("document", "").strip()
            if doc_id and chapter and not _SKIP_CHAPTER_RE.search(chapter):
                pairs.append((chapter, doc_id))
            return

        for child in node:
            _walk(child, chapter)

    for child in root:
        if _local_tag(child.tag) == "content":
            _walk(child, "")
    return pairs


def sync_openstax_repo(repo_name: str, raw_dir: Path) -> Path:
    """Sparse-clone an OpenStax repo (collections + modules only, skipping heavy media)."""
    dest = raw_dir / repo_name
    if (dest / "collections").exists() and (dest / "modules").exists():
        return dest
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/openstax/{repo_name}.git"
    subprocess.run(
        ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", url, str(dest)],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(dest), "sparse-checkout", "set", "collections", "modules"],
        check=True,
    )
    return dest


def convert_openstax_book(
    spec: OpenStaxBookSpec,
    repo_dir: Path,
    out_dir: Path,
) -> tuple[Path, int, int]:
    """Convert one OpenStax collection into a clean Markdown chapter bundle."""
    collection_xml = repo_dir / spec.collection_rel
    if not collection_xml.exists():
        raise FileNotFoundError(f"Missing collection XML: {collection_xml}")

    module_pairs = parse_collection_modules(collection_xml)
    sections: list[str] = []
    seen_headings: dict[str, int] = {}

    for chapter_title, mod_id in module_pairs:
        cnxml_path = repo_dir / "modules" / mod_id / "index.cnxml"
        if not cnxml_path.exists():
            continue
        parsed = parse_cnxml_module(cnxml_path)
        if parsed is None:
            continue
        mod_title, body = parsed
        raw_heading = f"{chapter_title} — {mod_title}"
        if raw_heading in seen_headings:
            seen_headings[raw_heading] += 1
            heading = f"{raw_heading} ({seen_headings[raw_heading]})"
        else:
            seen_headings[raw_heading] = 1
            heading = raw_heading
        sections.append(f"## {heading}\n\n{body}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{spec.slug}.md"
    header = (
        f"source_title: {spec.source_title}\n"
        f"subject: {spec.subject}\n"
        f"grade: {spec.grade}\n"
    )
    content = header + "\n" + "\n\n".join(sections) + "\n"
    out_path.write_text(content, encoding="utf-8")
    return out_path, len(sections), len(content)


def fetch_and_convert_books(
    book_slugs: list[str] | None = None,
    raw_dir: Path = Path("data/openstax_raw"),
    out_dir: Path = Path("data/curriculum/openstax"),
    cleanup_raw: bool = False,
) -> list[dict[str, object]]:
    """Fetch selected OpenStax repos and convert them to clean Markdown."""
    by_slug = {b.slug: b for b in OPENSTAX_BOOKS}
    if not book_slugs or book_slugs == ["all"]:
        selected = list(OPENSTAX_BOOKS)
    else:
        unknown = [s for s in book_slugs if s not in by_slug]
        if unknown:
            raise ValueError(f"Unknown OpenStax book slugs: {unknown}. Available: {list(by_slug)}")
        selected = [by_slug[s] for s in book_slugs]

    repo_cache: dict[str, Path] = {}
    summary: list[dict[str, object]] = []

    for spec in selected:
        if spec.repo not in repo_cache:
            print(f"[fetch] Syncing {spec.repo} (sparse checkout)...")
            repo_cache[spec.repo] = sync_openstax_repo(spec.repo, raw_dir)
        out_path, mod_count, char_count = convert_openstax_book(
            spec, repo_cache[spec.repo], out_dir
        )
        print(
            f"[convert] {spec.slug} (subject={spec.subject}, grade={spec.grade}): "
            f"{mod_count} modules, {char_count // 1024} KB -> {out_path}"
        )
        summary.append(
            {
                "slug": spec.slug,
                "subject": spec.subject,
                "grade": spec.grade,
                "modules": mod_count,
                "chars": char_count,
                "out_path": str(out_path),
            }
        )

    if cleanup_raw and raw_dir.exists():
        shutil.rmtree(raw_dir)
        print(f"[cleanup] Removed raw clone directory {raw_dir}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch and convert Grade 9-12 OpenStax books to clean Markdown."
    )
    parser.add_argument(
        "--books",
        default="all",
        help="Comma-separated book slugs from OPENSTAX_BOOKS, or 'all'.",
    )
    parser.add_argument("--raw-dir", default="data/openstax_raw")
    parser.add_argument("--out-dir", default="data/curriculum/openstax")
    parser.add_argument("--cleanup-raw", action="store_true")
    args = parser.parse_args()

    slugs = [s.strip() for s in args.books.split(",") if s.strip()]
    results = fetch_and_convert_books(
        book_slugs=slugs,
        raw_dir=Path(args.raw_dir),
        out_dir=Path(args.out_dir),
        cleanup_raw=args.cleanup_raw,
    )
    total_mods = sum(int(r["modules"]) for r in results)
    total_kb = sum(int(r["chars"]) for r in results) // 1024
    print(f"Done: converted {len(results)} OpenStax books ({total_mods} modules, {total_kb} KB).")


if __name__ == "__main__":
    main()
