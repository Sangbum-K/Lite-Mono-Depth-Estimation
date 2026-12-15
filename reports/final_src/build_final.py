"""Build the final report (.docx) in a polished 2-column CVPR-style layout on top of the proposal template.

Keeps the proposal's cover page, fonts, and page-numbered footer; uses 2-column body text with
minimal full-width blocks (only 3 full-width tables + panoramic figures) and 1-column compact tables.
"""
import os
import re
import shutil
import struct
import zipfile
from xml.sax.saxutils import escape

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(REPO, "reports/HW2_Proposal_Report.docx")
OUT = os.path.join(REPO, "reports/HW2_Final_Report.docx")
FIG = os.path.join(REPO, "reports/figures/final")
WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "final_docx")
MANUSCRIPT = os.path.join(REPO, "reports/final_draft.md")

FONT = '<w:rFonts w:ascii="맑은 고딕" w:eastAsia="맑은 고딕" w:hAnsi="맑은 고딕"/>'
MATH_FONT = '<w:rFonts w:ascii="Cambria Math" w:eastAsia="맑은 고딕" w:hAnsi="Cambria Math"/>'
FULL_W = 9638   # twips, full printable width
COL_W = 4606    # twips, one column width
EMU_PER_TWIP = 635


def runs(text, size=18, bold=False, italic=False, color=None, font=FONT):
    out = []
    for part in re.split(r"(\*\*.+?\*\*|==.+?==)", text):
        if not part:
            continue
        b, hl = bold, False
        if part.startswith("**") and part.endswith("**"):
            part, b = part[2:-2], True
        elif part.startswith("==") and part.endswith("=="):
            part, hl = part[2:-2], True
        rpr = font + ("<w:b/>" if b else "") + ("<w:i/>" if italic else "")
        if color:
            rpr += '<w:color w:val="{}"/>'.format(color)
        if hl:
            rpr += '<w:highlight w:val="yellow"/>'
        if size:
            rpr += '<w:sz w:val="{0}"/><w:szCs w:val="{0}"/>'.format(size)
        rpr += '<w:lang w:eastAsia="ko-KR"/>'
        for tok in re.split(r"(d\u0303|t\u0303)", part):
            if not tok:
                continue
            if tok in ("d\u0303", "t\u0303"):
                out.append('<m:oMath>{}</m:oMath>'.format(macc(mr(tok[0]))))
            else:
                out.append('<w:r><w:rPr>{}</w:rPr><w:t xml:space="preserve">{}</w:t></w:r>'.format(rpr, escape(tok)))
    return "".join(out)


def para(ppr, body, font=FONT):
    return '<w:p><w:pPr>{}<w:rPr>{}<w:lang w:eastAsia="ko-KR"/></w:rPr></w:pPr>{}</w:p>'.format(ppr, font, body)


AUTO = '<w:autoSpaceDE w:val="0"/><w:autoSpaceDN w:val="0"/>'


def H1(t):
    border = '<w:pBdr><w:bottom w:val="single" w:sz="4" w:space="3" w:color="CBD5E1"/></w:pBdr>'
    return para(AUTO + border +
                '<w:spacing w:before="200" w:after="80" w:line="240" w:lineRule="auto"/><w:outlineLvl w:val="0"/>',
                runs(t, size=22, bold=True, color="111827"))


def H2(t):
    return para(AUTO +
                '<w:spacing w:before="130" w:after="45" w:line="240" w:lineRule="auto"/><w:outlineLvl w:val="1"/>',
                runs(t, size=20, bold=True, color="1F2937"))


def P(t, indent=True):
    ind = '<w:ind w:firstLine="180"/>' if indent else ""
    return para(AUTO + '<w:spacing w:after="65" w:line="245" w:lineRule="auto"/>' + ind + '<w:jc w:val="both"/>',
                runs(t, size=18))


def BULLET(t):
    return para(AUTO + '<w:spacing w:after="50" w:line="245" w:lineRule="auto"/><w:ind w:left="240" w:hanging="150"/><w:jc w:val="both"/>',
                runs("• " + t, size=18))


def NOTE(t):
    return para(AUTO + '<w:spacing w:before="0" w:after="80" w:line="230" w:lineRule="auto"/><w:jc w:val="both"/>',
                runs(t, size=15, color="4B5563"))


EQ_COUNT = 0


def mr(text, upright=False):
    mpr = '<m:rPr><m:nor/></m:rPr>' if upright else ''
    rpr = '<w:rPr>{}<w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr>'.format(MATH_FONT)
    return '<m:r>{}{}<m:t xml:space="preserve">{}</m:t></m:r>'.format(mpr, rpr, escape(text))


def msub(base, sub):
    return '<m:sSub><m:e>{}</m:e><m:sub>{}</m:sub></m:sSub>'.format(base, sub)


def mfrac(num, den):
    return '<m:f><m:num>{}</m:num><m:den>{}</m:den></m:f>'.format(num, den)


def mdelim(inner, beg="(", end=")"):
    dpr = '<m:dPr><m:begChr m:val="{}"/><m:endChr m:val="{}"/></m:dPr>'.format(escape(beg), escape(end))
    return '<m:d>{}<m:e>{}</m:e></m:d>'.format(dpr, inner)


def macc(base, ch="\u0303"):
    return '<m:acc><m:accPr><m:chr m:val="{}"/></m:accPr><m:e>{}</m:e></m:acc>'.format(ch, base)


def omml_for(raw):
    if "L_photo" in raw and "L_smooth" in raw:
        inner = msub(mr("L"), mr("ssi", True)) + mr(" + α") + msub(mr("L"), mr("grad", True))
        return (mr("L = ") + msub(mr("L"), mr("photo", True)) + mr(" + ") +
                msub(mr("L"), mr("smooth", True)) + mr(" + λ") + mdelim(inner))
    if "median(d)" in raw:
        num = mr("d − ") + mr("median", True) + mdelim(mr("d"))
        den = mr("mean", True) + mdelim(mr("d − ") + mr("median", True) + mdelim(mr("d")), "|", "|")
        return macc(mr("d")) + mr(" = ") + mfrac(num, den)
    if "L_distill" in raw:
        num = mdelim(mr("∇") + msub(mr("L"), mr("photo", True)), "|", "|")
        den = mdelim(mr("∇") + msub(mr("L"), mr("distill", True)), "|", "|")
        return mr("λ = 0.5 × ") + mr("median", True) + mdelim(mfrac(num, den))
    return mr(raw)


def EQ(t):
    global EQ_COUNT
    EQ_COUNT += 1
    omath = '<m:oMathPara><m:oMath>{}</m:oMath></m:oMathPara>'.format(omml_for(t))
    eq_p = '<w:p><w:pPr><w:spacing w:before="45" w:after="45" w:line="240" w:lineRule="auto"/><w:jc w:val="center"/></w:pPr>{}</w:p>'.format(omath)
    num_p = para(AUTO + '<w:spacing w:before="45" w:after="45" w:line="240" w:lineRule="auto"/><w:jc w:val="right"/>',
                 runs("({})".format(EQ_COUNT), size=17, font=MATH_FONT), font=MATH_FONT)
    tbl = ('<w:tbl><w:tblPr><w:tblW w:w="{}" w:type="dxa"/><w:jc w:val="center"/>'
           '<w:tblBorders><w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
           '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/></w:tblBorders>'
           '<w:tblLayout w:type="fixed"/>'
           '<w:tblCellMar><w:left w:w="0" w:type="dxa"/><w:right w:w="0" w:type="dxa"/></w:tblCellMar></w:tblPr>'
           '<w:tblGrid><w:gridCol w:w="4056"/><w:gridCol w:w="550"/></w:tblGrid>'
           '<w:tr><w:trPr><w:cantSplit/></w:trPr>'
           '<w:tc><w:tcPr><w:tcW w:w="4056" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>{}</w:tc>'
           '<w:tc><w:tcPr><w:tcW w:w="550" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>{}</w:tc>'
           '</w:tr></w:tbl>').format(COL_W, eq_p, num_p)
    return tbl


def CAP(t, before=80):
    return para(AUTO + '<w:spacing w:before="{}" w:after="40" w:line="240" w:lineRule="auto"/><w:jc w:val="center"/>'.format(before),
                runs(t, size=16, bold=True, color="1F2937"))


def FIGCAP(t):
    return para(AUTO + '<w:spacing w:before="45" w:after="130" w:line="240" w:lineRule="auto"/><w:jc w:val="both"/>',
                runs(t, size=16, color="374151"))


def REF(t):
    return para(AUTO + '<w:spacing w:after="30" w:line="240" w:lineRule="auto"/><w:ind w:left="320" w:hanging="320"/>',
                runs(t, size=15))


def SPACER(h=90):
    return para('<w:spacing w:line="{}" w:lineRule="exact"/>'.format(h), "")


def SECT(cols, break_type="continuous"):
    """Paragraph that ENDS a section. cols=1 or 2. break_type='continuous' or 'nextPage'."""
    s = '<w:sectPr><w:type w:val="{}"/>'.format(break_type)
    s += '<w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134" w:header="720" w:footer="567" w:gutter="0"/>'
    s += '<w:cols w:num="2" w:space="425"/>' if cols == 2 else '<w:cols w:space="720"/>'
    s += '<w:docGrid w:linePitch="360"/></w:sectPr>'
    return '<w:p><w:pPr><w:spacing w:line="20" w:lineRule="exact"/>{}<w:rPr>{}</w:rPr></w:pPr></w:p>'.format(s, FONT)


def cell(text, w, header=False, align="center", bold=False, font_size=16, keep_next=False):
    shd = '<w:shd w:val="clear" w:color="auto" w:fill="F3F4F6"/>' if header else ""
    border = '<w:tcBorders><w:bottom w:val="single" w:sz="6" w:space="0" w:color="374151"/></w:tcBorders>' if header else ""
    jc = '<w:jc w:val="center"/>' if align == "center" else ""
    kn = '<w:keepNext/>' if keep_next else ""
    p = para(AUTO + kn + '<w:spacing w:before="28" w:after="28" w:line="230" w:lineRule="auto"/>' + jc,
             runs(text, size=font_size, bold=header or bold))
    return '<w:tc><w:tcPr><w:tcW w:w="{}" w:type="dxa"/>{}{}<w:vAlign w:val="center"/></w:tcPr>{}</w:tc>'.format(w, shd, border, p)


def TABLE(widths, rows, bold_rows=(), first_left=True):
    total = sum(widths)
    compact = total <= COL_W
    fs = 15 if compact else 16
    pad = 45 if compact else 70
    t = ('<w:tbl><w:tblPr><w:tblW w:w="{}" w:type="dxa"/><w:jc w:val="center"/>'
         '<w:tblBorders><w:top w:val="single" w:sz="10" w:space="0" w:color="111827"/>'
         '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="111827"/>'
         '<w:insideH w:val="single" w:sz="2" w:space="0" w:color="E5E7EB"/></w:tblBorders>'
         '<w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="{pad}" w:type="dxa"/><w:right w:w="{pad}" w:type="dxa"/></w:tblCellMar>'
         '<w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" w:firstColumn="1" w:lastColumn="0" w:noHBand="0" w:noVBand="1"/>'
         '</w:tblPr><w:tblGrid>').format(total, pad=pad)
    t += "".join('<w:gridCol w:w="{}"/>'.format(w) for w in widths) + "</w:tblGrid>"
    last_idx = len(rows) - 1
    for i, row in enumerate(rows):
        hdr = i == 0
        trpr = '<w:trPr><w:cantSplit/>{}<w:jc w:val="center"/></w:trPr>'.format("<w:tblHeader/>" if hdr else "")
        cells = "".join(cell(c, w, header=hdr, bold=(i in bold_rows),
                             align=("left" if (j == 0 and first_left and not hdr) else "center"),
                             font_size=fs, keep_next=False)
                        for j, (c, w) in enumerate(zip(row, widths)))
        t += "<w:tr>" + trpr + cells + "</w:tr>"
    return t + "</w:tbl>"


IMAGES = []


def IMG(path, width_twips):
    width, height = struct.unpack(">II", open(path, "rb").read(24)[16:24])
    n = len(IMAGES) + 1
    rid, name = "rIdFig{}".format(n), "fig{}.png".format(n)
    IMAGES.append((rid, name, path))
    cx = int(width_twips * EMU_PER_TWIP)
    cy = int(cx * height / width)
    drawing = (
        '<w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
        '<wp:extent cx="{cx}" cy="{cy}"/><wp:effectExtent l="0" t="0" r="0" b="0"/>'
        '<wp:docPr id="{id}" name="Figure {n}"/>'
        '<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
        '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr><pic:cNvPr id="0" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr>'
        '<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        '<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
        '</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing>'
    ).format(cx=cx, cy=cy, id=100 + n, n=n, name=name, rid=rid)
    return para('<w:spacing w:before="100" w:after="0"/><w:jc w:val="center"/>',
                '<w:r><w:rPr>{}<w:noProof/></w:rPr>{}</w:r>'.format(FONT, drawing))


def parse_manuscript(path):
    src = open(path, encoding="utf8").read()
    title2 = re.search(r"<!-- title2: (.+?) -->", src).group(1).strip()
    src = re.sub(r"<!-- title2: .+? -->\n?", "", src)
    m = re.search(r"<!-- abstract -->\s*(.+?)\s*<!-- /abstract -->", src, re.S)
    abstract = m.group(1).strip() if m else None
    if m:
        src = src[m.end():]
    lines = src.split("\n")
    parts, i, n = [], 0, len(lines)
    while i < n:
        ln = lines[i].rstrip()
        if not ln.strip():
            i += 1
            continue
        if ln.startswith("## "):
            parts.append(H2(ln[3:]))
        elif ln.startswith("# "):
            parts.append(H1(ln[2:]))
        elif ln.strip() == "<!-- full -->":
            parts.append(SECT(2))
        elif ln.strip() == "<!-- /full -->":
            parts.append(SECT(1))
        elif ln.strip() == "<!-- top -->":
            parts.append(SECT(2))
        elif ln.strip() == "<!-- /top -->":
            parts.append(SECT(1, break_type="nextPage"))
        elif ln.strip() == "<!-- eq -->":
            i += 1
            eq_lines = []
            while i < n and lines[i].strip() != "<!-- /eq -->":
                if lines[i].strip():
                    eq_lines.append(lines[i].strip())
                i += 1
            parts.append(EQ(" ".join(eq_lines)))
        elif ln.startswith("<!-- table"):
            widths = [int(w) for w in re.search(r"widths=([\d,]+)", ln).group(1).split(",")]
            mb = re.search(r"bold=([\d,]+)", ln)
            bold = tuple(int(b) for b in mb.group(1).split(",")) if mb else ()
            cap = re.search(r'caption="(.+?)"', ln).group(1)
            rows = []
            i += 1
            while i < n and lines[i].startswith("|"):
                if not re.match(r"^\|[-| ]+\|$", lines[i].strip()):
                    rows.append([(c[1:] if c.startswith(" ") else c).rstrip()
                                 for c in lines[i].strip()[1:-1].split("|")])
                i += 1
            parts.append(CAP(cap, before=100 if sum(widths) > COL_W else 70))
            parts.append(TABLE(widths, rows, bold_rows=bold))
            parts.append(SPACER())
            continue
        elif ln.startswith("<!-- figure"):
            mf = re.match(r"<!-- figure (\S+) width=(\S+) -->", ln)
            w = FULL_W if mf.group(2) == "full" else int(mf.group(2))
            parts.append(IMG(os.path.join(FIG, mf.group(1)), w))
            i += 1
            parts.append(FIGCAP(lines[i].strip()))
        elif ln.strip() == "<!-- refs -->":
            i += 1
            while i < n and lines[i].strip() != "<!-- /refs -->":
                if lines[i].strip():
                    parts.append(REF(lines[i].strip()))
                i += 1
        elif ln.startswith("- "):
            parts.append(BULLET(ln[2:].strip()))
        elif ln.startswith("\\* "):
            parts.append(NOTE("* " + ln[3:].strip()))
        else:
            parts.append(P(ln.strip()))
        i += 1
    return title2, abstract, parts


def main():
    if os.path.exists(WORK):
        shutil.rmtree(WORK)
    with zipfile.ZipFile(SRC) as z:
        z.extractall(WORK)
    docp = os.path.join(WORK, "word/document.xml")
    x = open(docp, encoding="utf8").read()

    TITLE_LINE2, ABSTRACT, parts = parse_manuscript(MANUSCRIPT)
    head, rest = x.split("<w:body>", 1)
    elems = re.findall(r"(<w:p[ >].*?</w:p>|<w:tbl>.*?</w:tbl>)", rest, re.S)
    cover = elems[:12]

    cover[4] = cover[4].replace("PROPOSAL REPORT", "FINAL REPORT")
    assert "재현 및 개선 계획" in cover[6]
    cover[6] = cover[6].replace("재현 및 개선 계획", TITLE_LINE2)
    cover[6] = cover[6].replace("<w:lastRenderedPageBreak/>", "")
    if ABSTRACT:
        old_abs = re.search(r"<w:t>(본 프로젝트는.*?)</w:t>", cover[10]).group(1)
        cover[10] = cover[10].replace(old_abs, escape(ABSTRACT))
    else:
        del cover[9:11]

    final_sect = ('<w:sectPr><w:type w:val="continuous"/><w:pgSz w:w="11906" w:h="16838"/>'
                  '<w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134" w:header="720" w:footer="567" w:gutter="0"/>'
                  '<w:cols w:num="2" w:space="425"/><w:docGrid w:linePitch="360"/></w:sectPr>')
    new = head + "<w:body>" + "".join(cover) + "".join(parts) + final_sect + "</w:body></w:document>"
    open(docp, "w", encoding="utf8").write(new)

    os.makedirs(os.path.join(WORK, "word/media"), exist_ok=True)
    relp = os.path.join(WORK, "word/_rels/document.xml.rels")
    rels = open(relp, encoding="utf8").read()
    add = ""
    for rid, name, path in IMAGES:
        shutil.copy(path, os.path.join(WORK, "word/media", name))
        add += ('<Relationship Id="{}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
                'Target="media/{}"/>').format(rid, name)
    open(relp, "w", encoding="utf8").write(rels.replace("</Relationships>", add + "</Relationships>"))

    for f in ["docProps/core.xml", "docProps/app.xml"]:
        p = os.path.join(WORK, f)
        s = (open(p, encoding="utf8").read()
             .replace("Proposal Report", "Final Report")
             .replace("HW2 proposal report", "HW2 final report"))
        open(p, "w", encoding="utf8").write(s)

    if os.path.exists(OUT):
        os.remove(OUT)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(WORK, "[Content_Types].xml"), "[Content_Types].xml")
        for root, _, files in os.walk(WORK):
            for f in files:
                full = os.path.join(root, f)
                arc = os.path.relpath(full, WORK)
                if arc != "[Content_Types].xml":
                    z.write(full, arc)
    print("wrote", OUT, "({} figures, {} equations, 2-column CVPR style)".format(len(IMAGES), EQ_COUNT))


if __name__ == "__main__":
    main()
