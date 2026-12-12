"""Convert the VAK article markdown files to .docx.

Reads every vak_article_*.md in the same directory, embeds the linked
figures from ../../experiments/figures/, renders headings, paragraphs,
tables, inline emphasis, code blocks, blockquotes and lists, and saves
vak_article_N.docx next to the sources.

Usage (from any directory):
    python convert_to_docx.py [path-to-articles-dir]
"""

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.shared import Cm, Inches, Pt

BODY_FONT = "Times New Roman"
CODE_FONT = "Consolas"
BODY_SIZE = Pt(12)
TABLE_SIZE = Pt(10.5)
CODE_SIZE = Pt(10)
HEADING_SIZES = {1: Pt(14), 2: Pt(13), 3: Pt(12), 4: Pt(12), 5: Pt(12)}
MAX_FIGURE_WIDTH = Inches(6.0)

TOKEN_RE = re.compile(
    r"(`[^`]+`|\*\*.+?\*\*|\*[^*]+?\*|!\[[^\]]*\]\([^)]*\)|\[[^\]]*\]\([^)]*\))"
)


def set_margins(doc: Document):
    for section in doc.sections:
        section.top_margin = Cm(2.0)
        section.bottom_margin = Cm(2.0)
        section.left_margin = Cm(3.0)
        section.right_margin = Cm(1.5)


def base_runs(paragraph, text: str):
    """Render inline markdown (bold/italic/code/links) into paragraph runs."""
    pos = 0
    for match in TOKEN_RE.finditer(text):
        if match.start() > pos:
            _plain(paragraph, text[pos:match.start()])
        tok = match.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            _plain(paragraph, tok[2:-2], bold=True)
        elif tok.startswith("`") and tok.endswith("`"):
            _code(paragraph, tok[1:-1])
        elif tok.startswith("![") :
            pass  # images are handled at block level
        elif tok.startswith("[") and tok.endswith(")"):
            link_text = tok[tok.index("[") + 1:tok.index("]")]
            _plain(paragraph, link_text)
        elif tok.startswith("*") and not tok.endswith("*"):
            _plain(paragraph, tok.strip("*"), italic=True)
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            _plain(paragraph, tok.strip("*"), italic=True)
        pos = match.end()
    if pos < len(text):
        _plain(paragraph, text[pos:])


def _plain(paragraph, text: str, bold=False, italic=False):
    if not text:
        return
    run = paragraph.add_run(text)
    run.font.name = BODY_FONT
    run.font.size = BODY_SIZE
    run.bold = bold
    run.italic = italic


def _code(paragraph, text: str):
    run = paragraph.add_run(text)
    run.font.name = CODE_FONT
    run.font.size = BODY_SIZE
    run.font.name = "Consolas"
    return run


def new_paragraph(doc, style=None):
    p = doc.add_paragraph()
    if style:
        try:
            p.style = doc.styles[style]
        except KeyError:
            pass
    return p


def add_image(doc, path: Path, alt: str):
    if not path.is_file():
        p = new_paragraph(doc)
        _plain(p, f"[image missing: {path}]", italic=True)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=MAX_FIGURE_WIDTH)


def add_table(doc, rows, aligns):
    n_cols = len(rows[0])
    table = doc.add_table(rows=len(rows), cols=n_cols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for r_idx, row in enumerate(rows):
        for c_idx in range(n_cols):
            cell = table.cell(r_idx, c_idx)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
            align = aligns[c_idx] if c_idx < len(aligns) else None
            if align == "right":
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            elif align == "center":
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            text = row[c_idx].strip()
            if r_idx == 0:
                base_runs_bold(p, text)
            else:
                base_runs(p, text)
            for run in p.runs:
                run.font.size = TABLE_SIZE


def base_runs_bold(paragraph, text: str):
    for match in TOKEN_RE.finditer(text):
        pass
    _plain(paragraph, text, bold=True)


def parse_table(block_lines, doc):
    cells = []
    for raw in block_lines:
        line = raw.strip()
        if line.startswith("|"):
            line = line[1:]
        if line.endswith("|"):
            line = line[:-1]
        cells.append([c.strip() for c in line.split("|")])
    if len(cells) < 2:
        return
    aligns = []
    sep = cells[1]
    for cell in sep:
        if cell.startswith(":") and cell.endswith(":"):
            aligns.append("center")
        elif cell.endswith(":"):
            aligns.append("right")
        elif cell.startswith(":"):
            aligns.append("left")
        else:
            aligns.append("left")
    rows = cells[:1] + cells[2:] if all(set(c) <= {"-", ":", " "} for c in sep) else cells
    add_table(doc, rows, aligns)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


RE_RULE = re.compile(r"^\s*-{3,}\s*$")
RE_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
RE_CODE_FENCE = re.compile(r"^```+")
RE_BLOCKQUOTE = re.compile(r"^>\s?(.*)$")
RE_BULLET = re.compile(r"^\s*[-*+]\s+(.*)$")
RE_NUMBERED = re.compile(r"^\s*(\d{1,3})[.)]\s+(.*)$")
RE_TABLE_ROW = re.compile(r"^\s*\|.*\|")
RE_IMAGE_LINE = re.compile(r"^!\[[^\]]*\]\((.*)\)\s*$")


def convert(md_path: Path):
    doc = Document()
    set_margins(doc)
    style = doc.styles["Normal"]
    style.font.name = BODY_FONT
    style.font.size = BODY_SIZE

    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    last_was_image = False
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if RE_RULE.match(line):
            i += 1
            continue

        m = RE_CODE_FENCE.match(stripped)
        if m:
            i += 1
            code_lines = []
            while i < len(lines) and not RE_CODE_FENCE.match(lines[i].strip()):
                code_lines.append(lines[i])
                i += 1
            i += 1  # closing fence
            p = new_paragraph(doc)
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
            run = p.add_run("\n".join(code_lines))
            run.font.name = CODE_FONT
            run.font.size = CODE_SIZE
            continue

        m = RE_HEADING.match(stripped)
        if m:
            level = len(m.group(1))
            text = m.group(2).strip()
            p = new_paragraph(doc)
            base_runs(p, text)
            for run in p.runs:
                run.bold = True
                run.font.size = HEADING_SIZES.get(level, Pt(12))
                if run.font.name == "Consolas":
                    run.font.size = HEADING_SIZES.get(level, Pt(12))
            p.paragraph_format.space_before = Pt(12 if level <= 2 else 8)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.keep_with_next = True
            i += 1
            continue

        img = RE_IMAGE_LINE.match(stripped)
        if img:
            rel = img.group(1).strip()
            path = (md_path.parent / rel).resolve()
            add_image(doc, path, stripped)
            last_was_image = True
            i += 1
            continue

        quote_lines = []
        while i < len(lines) and RE_BLOCKQUOTE.match(lines[i]):
            quote_lines.append(RE_BLOCKQUOTE.match(lines[i]).group(1))
            i += 1
        if quote_lines:
            p = new_paragraph(doc)
            base_runs(p, " ".join(quote_lines))
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            pos = p._p.addnext(p._p)
            p.runs and None
            for run in p.runs:
                run.italic = True
            i = i
            continue

        table_lines = []
        if RE_TABLE_ROW.match(stripped) and i + 1 < len(lines) \
                and RE_TABLE_ROW.match(lines[i + 1].strip()):
            while i < len(lines) and RE_TABLE_ROW.match(lines[i].strip()):
                table_lines.append(lines[i])
                i += 1
            parse_table(table_lines, doc)
            continue

        bullet_lines = []
        if RE_BULLET.match(stripped):
            while i < len(lines) and RE_BULLET.match(lines[i].strip()):
                bullet_lines.append(RE_BULLET.match(lines[i].strip()).group(1))
                i += 1
            for text in bullet_lines:
                p = new_paragraph(doc, style="List Bullet")
                base_runs(p, text)
                p.paragraph_format.space_after = Pt(2)
            continue

        numbered_lines = []
        if RE_NUMBERED.match(stripped):
            while i < len(lines) and RE_NUMBERED.match(lines[i].strip()):
                numbered_lines.append(RE_NUMBERED.match(lines[i].strip()).group(2))
                i += 1
            for text in numbered_lines:
                p = new_paragraph(doc, style="List Number")
                base_runs(p, text)
            continue

        para_lines = [stripped]
        i += 1
        while (i < len(lines) and lines[i].strip()
               and not RE_HEADING.match(lines[i].strip())
               and not RE_CODE_FENCE.match(lines[i].strip())
               and not RE_RULE.match(lines[i].strip())
               and not RE_BULLET.match(lines[i].strip())
               and not RE_NUMBERED.match(lines[i].strip())
               and not RE_TABLE_ROW.match(lines[i].strip())
               and not RE_BLOCKQUOTE.match(lines[i].strip())
               and not RE_IMAGE_LINE.match(lines[i].strip())):
            para_lines.append(lines[i].strip())
            i += 1
        p = new_paragraph(doc)
        base_runs(p, " ".join(para_lines))
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(6)
        if not last_was_image:
            p.paragraph_format.line_spacing = 1.5
        else:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.0
        last_was_image = False

    out = md_path.with_suffix(".docx")
    doc.save(str(out))
    return out


def main():
    articles_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
    md_files = sorted(articles_dir.glob("vak_article_*.md"))
    for md in md_files:
        out = convert(md)
        print(f"[OK] {out.name}")


if __name__ == "__main__":
    main()
