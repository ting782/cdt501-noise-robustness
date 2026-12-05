"""Small DOCX toolkit: build a report from the CDT501 individual template.

The document is created from the template file so that page size, margins and
the Title / Heading 1 / Heading 2 / Normal styles are inherited exactly.
"""

from __future__ import annotations

import copy

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Emu, Inches, Pt, RGBColor

ACCENT = RGBColor(0x1F, 0x4E, 0x79)
GREY = RGBColor(0x59, 0x59, 0x59)


def open_template(path):
    doc = Document(path)
    body = doc.element.body
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)
    return doc


def set_east_asia(style, font_name):
    """Give a style an explicit East Asian font so Chinese glyphs render correctly."""
    r_pr = style.element.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    r_fonts.set(qn("w:eastAsia"), font_name)


def set_cjk_fonts(doc, body="SimSun", heading="SimHei", title=None):
    """Apply East Asian fonts to the template's four styles (Latin font unchanged)."""
    set_east_asia(doc.styles["Normal"], body)
    set_east_asia(doc.styles["Heading 1"], heading)
    set_east_asia(doc.styles["Heading 2"], heading)
    set_east_asia(doc.styles["Title"], title or heading)
    # table cell text inherits Normal, but Table Grid does not exist as a style ref
    return doc


def set_header_text(doc, text):
    """Replace the running header text, keeping the template's formatting."""
    for section in doc.sections:
        for para in section.header.paragraphs:
            if not para.runs:
                continue
            first = para.runs[0]
            first.text = text
            for extra in para.runs[1:]:
                extra.text = ""
            for run in para.runs:
                rpr = run._r.get_or_add_rPr()
                rfonts = rpr.find(qn("w:rFonts"))
                if rfonts is None:
                    rfonts = OxmlElement("w:rFonts")
                    rpr.append(rfonts)
                rfonts.set(qn("w:eastAsia"), "SimHei")
    return doc


def _set_cell_bg(cell, hex_colour):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_colour)
    tc_pr.append(shd)


def _cell_margins(table, top=20, bottom=20, left=70, right=70):
    tbl_pr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for tag, val in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        el = OxmlElement(f"w:{tag}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tbl_pr.append(mar)


def _no_split(row):
    tr_pr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:cantSplit")
    tr_pr.append(el)


def para(doc, text="", style="Normal", size=None, bold=False, italic=False,
         space_after=None, space_before=None, align=None, colour=None):
    p = doc.add_paragraph(style=style)
    run = p.add_run(text)
    if size:
        run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    if colour is not None:
        run.font.color.rgb = colour
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    if space_before is not None:
        p.paragraph_format.space_before = Pt(space_before)
    if align is not None:
        p.alignment = align
    return p


def rich(doc, parts, style="Normal", size=None, align=None, space_after=None,
         space_before=None):
    """parts: list of (text, {'b':bool,'i':bool}) tuples."""
    p = doc.add_paragraph(style=style)
    for text, fmt in parts:
        r = p.add_run(text)
        r.font.bold = bool(fmt.get("b"))
        r.font.italic = bool(fmt.get("i"))
        if size:
            r.font.size = Pt(size)
    if align is not None:
        p.alignment = align
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    if space_before is not None:
        p.paragraph_format.space_before = Pt(space_before)
    return p


def caption(doc, label, text, size=9.5):
    p = doc.add_paragraph(style="Normal")
    r = p.add_run(label + " ")
    r.font.bold = True
    r.font.size = Pt(size)
    r2 = p.add_run(text)
    r2.font.size = Pt(size)
    r2.font.italic = False
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    return p


def table(doc, header, rows, widths, size=9.0, header_bg="DCE6F1",
          first_col_bold=False, total_width_in=6.70, header_size=None):
    """Build a Table Grid with a shaded, bold header row and fixed widths."""
    n = len(header)
    t = doc.add_table(rows=1, cols=n)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False

    # fixed layout so the widths are honoured
    tbl_pr = t._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tbl_pr.append(layout)

    tot = sum(widths)
    inches = [total_width_in * w / tot for w in widths]

    hdr = t.rows[0]
    _no_split(hdr)
    tr_pr = hdr._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:tblHeader"))
    for i, txt in enumerate(header):
        cell = hdr.cells[i]
        cell.width = Inches(inches[i])
        cell.text = ""
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.space_before = Pt(1)
        r = p.add_run(txt)
        r.font.bold = True
        r.font.size = Pt(header_size or size)
        _set_cell_bg(cell, header_bg)

    for row in rows:
        tr = t.add_row()
        _no_split(tr)
        for i, txt in enumerate(row):
            cell = tr.cells[i]
            cell.width = Inches(inches[i])
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.space_before = Pt(1)
            r = p.add_run(str(txt))
            r.font.size = Pt(size)
            if first_col_bold and i == 0:
                r.font.bold = True

    for i, col in enumerate(t.columns):
        col.width = Inches(inches[i])
    _cell_margins(t)
    return t


def page_break(doc):
    p = doc.add_paragraph()
    p.add_run().add_break(WD_BREAK.PAGE)
    p.paragraph_format.space_after = Pt(0)
    return p


def filled_table(doc, header, rows, widths, **kw):
    """A table whose first column names the row (used for the template's 2-col forms)."""
    return table(doc, header, rows, widths, **kw)


def add_picture_centred(doc, path, width_in):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(path, width=Inches(width_in))
    return p


def small_note(doc, text, size=8.5):
    p = doc.add_paragraph(style="Normal")
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.font.color.rgb = GREY
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(8)
    return p
