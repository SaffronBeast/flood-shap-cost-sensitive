import os
import re
from docx import Document
from docx.shared import Inches, Pt


def load_macros(path: str) -> dict:
    macros = {}
    with open(path, "r", encoding="utf-8") as f:
        for m in re.finditer(r"\\newcommand\{\\([A-Za-z0-9]+)\}\{([^}]*)\}", f.read()):
            macros[m.group(1)] = m.group(2)
    return macros


def clean_tex(s: str) -> str:
    s = re.sub(r"\\cite\{([^}]*)\}", r"[\1]", s)
    s = re.sub(r"\\ref\{([^}]*)\}", "[ref]", s)
    s = re.sub(r"\\texttt\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\textit\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\$([^$]+)\$", r"\1", s)
    s = s.replace("---", "—").replace("--", "–")
    s = s.replace(r"\%", "%").replace(r"\&", "&").replace(r"\_", "_")
    s = s.replace(r"\toprule", "").replace(r"\midrule", "").replace(r"\bottomrule", "")
    return re.sub(r"\s+", " ", s).strip()


def expand_inputs(tex: str, base_dir: str, macros: dict) -> str:
    def _repl(m):
        rel = m.group(1)
        p = os.path.normpath(os.path.join(base_dir, rel))
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                content = f.read()
            for k, v in macros.items():
                content = content.replace(f"\\{k}{{}}", v).replace(f"\\{k}", v)
            return content
        return ""

    return re.sub(r"\\input\{([^}]+)\}", _repl, tex)


def add_latex_table(doc: Document, tabular_block: str):
    m = re.search(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", tabular_block, re.S)
    if not m:
        return
    body = m.group(1)
    body = re.sub(r"\\(top|mid|bottom)rule", "", body)
    raw_rows = [r.strip() for r in body.split(r"\\") if r.strip()]
    parsed_rows = []
    for r in raw_rows:
        cells = [clean_tex(c) for c in r.split("&")]
        if any(cells):
            parsed_rows.append(cells)
    if not parsed_rows:
        return
    ncols = max(len(r) for r in parsed_rows)
    table = doc.add_table(rows=len(parsed_rows), cols=ncols)
    table.style = "Table Grid"
    for i, row in enumerate(parsed_rows):
        for j, val in enumerate(row):
            cell = table.cell(i, j)
            cell.text = val
            if i == 0:
                for p in cell.paragraphs:
                    for run in p.runs:
                        run.bold = True


def main():
    macros = load_macros(r"d:\KIIT\outputs\macros.tex")
    paper_dir = r"d:\KIIT\paper"
    with open(os.path.join(paper_dir, "paper.tex"), "r", encoding="utf-8") as f:
        tex = f.read()

    for k, v in macros.items():
        tex = tex.replace(f"\\{k}{{}}", v).replace(f"\\{k}", v)
    tex = expand_inputs(tex, paper_dir, macros)

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)

    m_title = re.search(r"\\title\{(.*?)\}", tex, re.S)
    if m_title:
        doc.add_heading(clean_tex(m_title.group(1)), level=0)

    # Authors
    p_auth = doc.add_paragraph()
    p_auth.add_run("Harsh Saudarshan").bold = True
    p_auth.add_run(" — Dept. of Computer Science and Engineering, Indian Institute of Technology Patna (h.saudarshan@gmail.com)\n")
    p_auth.add_run("Jasna Bharti").bold = True
    p_auth.add_run(" — Dept. of Information Technology, Guru Ghasidas Vishwavidyalaya, Bilaspur (bharti.jasna07@gmail.com)")

    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    if m_abs:
        doc.add_heading("Abstract", level=1)
        doc.add_paragraph(clean_tex(m_abs.group(1)))

    m_kw = re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", tex, re.S)
    if m_kw:
        p_kw = doc.add_paragraph()
        p_kw.add_run("Index Terms— ").bold = True
        p_kw.add_run(clean_tex(m_kw.group(1)))

    body = tex.split(r"\end{IEEEkeywords}", 1)[1].split(r"\end{document}", 1)[0]
    pattern = (
        r"(\\section\*?\{[^}]+\}|"
        r"\\subsection\{[^}]+\}|"
        r"\\begin\{tabular\}\{[^}]*\}.*?\\end\{tabular\}|"
        r"\\includegraphics(?:\[[^\]]*\])?\{[^}]+\}|"
        r"\\caption\{[^}]+\})"
    )
    tokens = re.split(pattern, body, flags=re.S)

    for tok in tokens:
        tok = tok.strip()
        if not tok:
            continue
        if tok.startswith(r"\section"):
            title = re.sub(r"\\section\*?\{([^}]+)\}", r"\1", tok)
            doc.add_heading(clean_tex(title), level=1)
        elif tok.startswith(r"\subsection"):
            title = re.sub(r"\\subsection\{([^}]+)\}", r"\1", tok)
            doc.add_heading(clean_tex(title), level=2)
        elif tok.startswith(r"\begin{tabular}"):
            add_latex_table(doc, tok)
        elif tok.startswith(r"\includegraphics"):
            m_img = re.search(r"\{([^}]+)\}", tok)
            if m_img:
                rel = m_img.group(1).replace("../", "").replace(".pdf", ".png")
                img_path = os.path.join(r"d:\KIIT", rel.replace("/", os.sep))
                if os.path.exists(img_path):
                    doc.add_picture(img_path, width=Inches(5.8))
        elif tok.startswith(r"\caption"):
            cap = re.sub(r"\\caption\{([^}]+)\}", r"\1", tok)
            p = doc.add_paragraph(clean_tex(cap))
            p.italic = True
        else:
            if any(x in tok for x in [r"\bibliographystyle", r"\bibliography", r"\clearpage", r"\appendices"]):
                continue
            cleaned = clean_tex(
                re.sub(r"\\begin\{[^}]+\}|\\end\{[^}]+\}|\\centering|\\label\{[^}]+\}|\\resizebox\{[^}]+\}\{[^}]+\}\{|\}", "", tok)
            )
            if len(cleaned) > 25:
                doc.add_paragraph(cleaned)

    # References from paper.bbl if available
    bbl_path = os.path.join(paper_dir, "paper.bbl")
    if os.path.exists(bbl_path):
        doc.add_heading("References", level=1)
        with open(bbl_path, "r", encoding="utf-8") as f:
            bbl = f.read()
        items = re.split(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", bbl)
        for idx in range(1, len(items), 2):
            key = items[idx]
            ref_txt = clean_tex(items[idx + 1].split(r"\end{thebibliography}")[0])
            doc.add_paragraph(f"[{key}] {ref_txt}")

    out_path = os.path.join(paper_dir, "paper.docx")
    doc.save(out_path)
    print(f"Saved: {out_path} ({os.path.getsize(out_path)} bytes)")


if __name__ == "__main__":
    main()
