"""Small helpers that write WordprocessingML in the strict dialect used by the
ICISAS IEEE conference template (A4). The template package is kept as is; only
word/document.xml, the image files and two small package files are replaced.
"""
from __future__ import annotations

import re
import struct
from xml.sax.saxutils import escape

PAGE_W, PAGE_H = "595.30pt", "841.90pt"
MARGIN_LR = 45.35
COL_GAP = 18
FULL_W = 595.30 - 2 * MARGIN_LR          # 504.6 pt
COL_W = (FULL_W - COL_GAP) / 2           # 243.3 pt

_TAG = re.compile(r"(</?(?:i|b|sub|sup|tt|sc)>)")


def runs(markup: str, size: int | None = None, base_bold=False, base_italic=False, font: str | None = None) -> str:
    """Inline markup: <i> <b> <sub> <sup> <tt>. Everything else is escaped text."""
    out, st = [], {"i": base_italic, "b": base_bold, "sub": False, "sup": False, "tt": False, "sc": False}
    for tok in _TAG.split(markup):
        if not tok:
            continue
        m = re.fullmatch(r"<(/?)(i|b|sub|sup|tt|sc)>", tok)
        if m:
            st[m.group(2)] = m.group(1) == ""
            continue
        rpr = ""
        if font and not st["tt"]:
            rpr += f'<w:rFonts w:ascii="{font}" w:hAnsi="{font}" w:cs="{font}"/>'
        if st["tt"]:
            rpr += '<w:rFonts w:ascii="Courier New" w:hAnsi="Courier New" w:cs="Courier New"/>'
        if st["b"]:
            rpr += "<w:b/><w:bCs/>"
        if st["i"]:
            rpr += "<w:i/><w:iCs/>"
        if st["sc"]:
            rpr += "<w:smallCaps/>"
        sz = size
        if st["tt"] and sz is None:
            sz = 17
        if sz:
            rpr += f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'
        if st["sub"]:
            rpr += '<w:vertAlign w:val="subscript"/>'
        if st["sup"]:
            rpr += '<w:vertAlign w:val="superscript"/>'
        rpr = f"<w:rPr>{rpr}</w:rPr>" if rpr else ""
        parts = tok.split("\t")
        for k, part in enumerate(parts):
            if k:
                out.append(f"<w:r>{rpr}<w:tab/></w:r>")
            if part:
                out.append(f'<w:r>{rpr}<w:t xml:space="preserve">{escape(part)}</w:t></w:r>')
    return "".join(out)


def para(style: str | None, markup: str = "", ppr: str = "", size: int | None = None, **kw) -> str:
    st = f'<w:pStyle w:val="{style}"/>' if style else ""
    pp = f"<w:pPr>{st}{ppr}</w:pPr>" if (st or ppr) else ""
    return f"<w:p>{pp}{runs(markup, size, **kw)}</w:p>"


def sect_props(cols: int, first=False, top=54.0) -> str:
    foot = '<w:footerReference w:type="first" r:id="rId8"/>' if first else ""
    typ = "" if first else '<w:type w:val="continuous"/>'
    tp = "<w:titlePg/>" if first else ""
    space = 36 if cols == 1 else COL_GAP
    colx = f'<w:cols w:space="{space}pt"/>' if cols == 1 else f'<w:cols w:num="{cols}" w:space="{COL_GAP}pt"/>'
    return (f'<w:sectPr>{foot}{typ}<w:pgSz w:w="{PAGE_W}" w:h="{PAGE_H}" w:code="9"/>'
            f'<w:pgMar w:top="{top}pt" w:right="{MARGIN_LR}pt" w:bottom="72pt" w:left="{MARGIN_LR}pt" '
            f'w:header="36pt" w:footer="36pt" w:gutter="0pt"/>{colx}{tp}<w:docGrid w:linePitch="360"/></w:sectPr>')


def sect_para(cols: int, first=False, top=54.0) -> str:
    return ('<w:p><w:pPr><w:spacing w:before="0pt" w:after="0pt" w:line="2pt" w:lineRule="exact"/>'
            f'<w:rPr><w:sz w:val="2"/><w:szCs w:val="2"/></w:rPr>{sect_props(cols, first, top)}</w:pPr></w:p>')


def png_size(path: str):
    with open(path, "rb") as f:
        head = f.read(24)
    return struct.unpack(">II", head[16:24])


def image_para(rid: str, path: str, width_pt: float, idx: int, name: str) -> str:
    w, h = png_size(path)
    cx = int(width_pt * 12700)
    cy = int(width_pt * 12700 * h / w)
    return (
        '<w:p><w:pPr><w:keepNext/><w:spacing w:before="4pt" w:after="0pt"/><w:jc w:val="center"/></w:pPr><w:r><w:drawing>'
        f'<wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
        f'<wp:docPr id="{idx}" name="{escape(name)}" descr="{escape(name)}"/>'
        '<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://purl.oclc.org/ooxml/drawingml/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
        '<a:graphic xmlns:a="http://purl.oclc.org/ooxml/drawingml/main"><a:graphicData uri="http://purl.oclc.org/ooxml/drawingml/picture">'
        f'<pic:pic xmlns:pic="http://purl.oclc.org/ooxml/drawingml/picture"><pic:nvPicPr><pic:cNvPr id="{idx}" name="{escape(name)}"/><pic:cNvPicPr/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
        '</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>')


def table(widths, header_rows, rows, aligns=None, bold_rows=(), hsize=None):
    """widths in pt. Header cells are text or (text, span). Cell paragraphs keep with the
    next row, so a table is not split across pages."""
    n = len(widths)
    aligns = aligns or ["start"] + ["end"] * (n - 1)
    grid = "".join(f'<w:gridCol w:w="{int(w * 20)}"/>' for w in widths)
    tblpr = ('<w:tblPr><w:tblW w:w="0pt" w:type="dxa"/><w:jc w:val="center"/><w:tblBorders>'
             '<w:top w:val="single" w:sz="2" w:space="0" w:color="auto"/><w:start w:val="single" w:sz="2" w:space="0" w:color="auto"/>'
             '<w:bottom w:val="single" w:sz="2" w:space="0" w:color="auto"/><w:end w:val="single" w:sz="2" w:space="0" w:color="auto"/>'
             '<w:insideH w:val="single" w:sz="2" w:space="0" w:color="auto"/><w:insideV w:val="single" w:sz="2" w:space="0" w:color="auto"/>'
             '</w:tblBorders><w:tblLayout w:type="fixed"/>'
             '<w:tblCellMar><w:start w:w="2pt" w:type="dxa"/><w:end w:w="2pt" w:type="dxa"/></w:tblCellMar>'
             '<w:tblLook w:firstRow="0" w:lastRow="0" w:firstColumn="0" w:lastColumn="0" w:noHBand="0" w:noVBand="0"/></w:tblPr>')

    def cell(w, text, style, al, bold=False, span=1, keep=True, size=None):
        gs = f'<w:gridSpan w:val="{span}"/>' if span > 1 else ""
        kn = "<w:keepNext/>" if keep else ""
        return (f'<w:tc><w:tcPr><w:tcW w:w="{w}pt" w:type="dxa"/>{gs}<w:vAlign w:val="center"/></w:tcPr>'
                f'<w:p><w:pPr><w:pStyle w:val="{style}"/>{kn}<w:spacing w:before="0pt" w:after="0pt"/><w:jc w:val="{al}"/></w:pPr>'
                f'{runs(text, size=size, base_bold=bold)}</w:p></w:tc>')

    out = f"<w:tbl>{tblpr}<w:tblGrid>{grid}</w:tblGrid>"
    for hr in header_rows:
        out += '<w:tr><w:trPr><w:cantSplit/><w:tblHeader/><w:jc w:val="center"/></w:trPr>'
        col = 0
        for item in hr:
            text, span = item if isinstance(item, tuple) else (item, 1)
            out += cell(sum(widths[col:col + span]), text, "tablecolhead", "center", span=span, size=hsize)
            col += span
        out += "</w:tr>"
    for k, r in enumerate(rows):
        last = k == len(rows) - 1
        out += '<w:tr><w:trPr><w:cantSplit/><w:jc w:val="center"/></w:trPr>'
        out += "".join(cell(w, t, "tablecopy", a, bold=(k in bold_rows), keep=not last) for w, t, a in zip(widths, r, aligns))
        out += "</w:tr>"
    return out + "</w:tbl>"


def author_block(name: str, lines: list[str], col_break: bool = False) -> str:
    """Name (11 pt) then italic affiliation lines (9 pt), as in the template."""
    cb = '<w:br w:type="column"/>' if col_break else ""
    p = (f'<w:p><w:pPr><w:pStyle w:val="Author"/><w:spacing w:before="5pt" w:after="2pt"/></w:pPr>'
         f'<w:r>{cb}<w:t xml:space="preserve">{escape(name)}</w:t></w:r>')
    for k, ln in enumerate(lines):
        italic = k < len(lines) - 1
        rpr = '<w:rPr>' + ('<w:i/><w:iCs/>' if italic else '') + '<w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr>'
        p += f'<w:r>{rpr}<w:br/><w:t xml:space="preserve">{escape(ln)}</w:t></w:r>'
    return p + "</w:p>"
