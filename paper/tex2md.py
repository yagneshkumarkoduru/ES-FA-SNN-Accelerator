"""Render paper/main.tex (with \\input files) as paper/PAPER.md.

A small converter written for this paper's LaTeX subset: sections, paragraphs,
itemize/enumerate, equation/align (kept as LaTeX math blocks), tables
(booktabs tabular -> markdown), figures (caption + file link), natbib citations
(numbered from main.bbl, so run after a full LaTeX + BibTeX build).
usage: python paper/tex2md.py
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))


def bib_numbers():
    nums, names, n = {}, {}, 0
    bbl = open(os.path.join(HERE, "main.bbl"), encoding="utf-8").read()
    for m in re.finditer(r"\\bibitem\[(.*?)\]\{(.*?)\}", bbl, re.S):
        n += 1
        nums[m.group(2)] = n
        lab = re.sub(r"\s+", " ", m.group(1))
        auth = re.sub(r"\(.*", "", lab).replace("~", " ").replace("{", "").replace("}", "")
        names[m.group(2)] = auth.strip()
    refs = []
    for m in re.finditer(r"\\bibitem\[.*?\]\{(.*?)\}(.*?)(?=\\bibitem|\\end\{thebibliography\})", bbl, re.S):
        body = re.sub(r"\\newblock\s*", "", m.group(2))
        body = re.sub(r"\\url\{(.*?)\}", r"\1", body)
        body = re.sub(r"\\(emph|textit|textbf)\{(.*?)\}", r"\2", body)
        refs.append(clean(re.sub(r"\s+", " ", body)).strip())
    return nums, names, refs


def clean(t):
    rep = [(r"\\pmsd\{(.*?)\}\{(.*?)\}", r"\1 ± \2"), (r"\\%", "%"), (r"\\&", "&"), (r"\\,", " "),
           (r"~", " "), (r"---", "-"), (r"--", "-"), (r"``", '"'), (r"''", '"'),
           (r"\\textbf\{(.*?)\}", r"**\1**"), (r"\\emph\{(.*?)\}", r"*\1*"), (r"\\texttt\{(.*?)\}", r"`\1`"),
           (r"\\path\{(.*?)\}", r"`\1`"), (r"\\url\{(.*?)\}", r"\1"), (r"\\ldots", "..."), (r"\\_", "_"),
           (r"\\'\{?e\}?", "é"), (r"\\\"\{?o\}?", "ö"), (r"\\hfill", ""), (r"\\\\", " "), (r"\\ ", " "),
           (r"\\allowbreak", ""), (r"\{\}", "")]
    for a, b in rep:
        t = re.sub(a, b, t)
    return t


def cites(t, nums, names):
    def cp(m):
        return "[" + ", ".join(str(nums.get(k.strip(), "?")) for k in m.group(1).split(",")) + "]"

    def ct(m):
        ks = [k.strip() for k in m.group(1).split(",")]
        return "; ".join(f"{names.get(k, k)} [{nums.get(k, '?')}]" for k in ks)
    t = re.sub(r"\\citealp\{(.*?)\}", lambda m: ", ".join(f"{names.get(k.strip(), k)} [{nums.get(k.strip(), '?')}]" for k in m.group(1).split(",")), t)
    t = re.sub(r"\\citep\{(.*?)\}", cp, t)
    t = re.sub(r"\\citet\{(.*?)\}", ct, t)
    return t


def table_md(block):
    cap = re.search(r"\\caption\{(.*?)\}\s*\\label", block, re.S)
    body = re.search(r"\\begin\{tabular\}\{[^\n]*\}\s*\n(.*?)\\end\{tabular\}", block, re.S).group(1)
    body = re.sub(r"\\(toprule|midrule|bottomrule)", "", body)
    rows = [r.strip() for r in body.split("\\\\") if r.strip()]
    out = []
    for i, r in enumerate(rows):
        cells = [c.strip() for c in r.split("&")]
        out.append("| " + " | ".join(cells) + " |")
        if i == 0:
            out.append("|" + "---|" * len(cells))
    return (cap.group(1) if cap else ""), "\n".join(out)


def main():
    src = open(os.path.join(HERE, "main.tex"), encoding="utf-8").read()
    src = re.sub(r"\\input\{(.*?)\}", lambda m: open(os.path.join(HERE, m.group(1) + ".tex"), encoding="utf-8").read(), src)
    src = re.sub(r"(?m)(?<!\\)%.*$", "", src)
    nums, names, refs = bib_numbers()
    title = re.search(r"\\title\{(.*?)\}\s*\\author", src, re.S).group(1)
    doc = src[src.index("\\begin{abstract}"):src.index("\\bibliographystyle")]
    app = src[src.index("\\appendix"):src.index("\\end{document}")]
    labels, counters = {}, {"sec": 0, "sub": 0, "tab": 0, "fig": 0, "eq": 0, "app": 0}
    # number labels in order
    in_app = False
    for m in re.finditer(r"\\(section|subsection|appendix|caption)\*?(\{.*?\})?|\\label\{(.*?)\}|\\begin\{(equation|align)\}|\\\\\s*\n|\\end\{(align)\}", doc + "\n\\appendix\n" + app):
        kind = m.group(1)
        if kind == "appendix":
            in_app = True
            counters["sec"] = 0
        elif kind == "section" and m.group(0).startswith("\\section{"):
            counters["sec"] += 1
            counters["sub"] = 0
            cur = (chr(64 + counters["sec"]) if in_app else str(counters["sec"]))
        elif kind == "subsection":
            counters["sub"] += 1
            cur = f"{chr(64 + counters['sec']) if in_app else counters['sec']}.{counters['sub']}"
        elif m.group(3):
            lab = m.group(3)
            if lab.startswith("tab"):
                labels[lab] = str(counters["tab"])
            elif lab.startswith("fig"):
                labels[lab] = str(counters["fig"])
            elif lab.startswith("eq"):
                labels[lab] = str(counters["eq"])
            else:
                labels[lab] = cur
        if kind == "caption":
            pass
    # recount tables/figures/equations properly
    counters = {"tab": 0, "fig": 0, "eq": 0}
    for m in re.finditer(r"\\begin\{(table|figure)\}.*?\\label\{(.*?)\}|\\label\{(eq:.*?)\}", doc + app, re.S):
        if m.group(1) == "table":
            counters["tab"] += 1
            labels[m.group(2)] = str(counters["tab"])
        elif m.group(1) == "figure":
            counters["fig"] += 1
            labels[m.group(2)] = str(counters["fig"])
        elif m.group(3):
            counters["eq"] += 1
            labels[m.group(3)] = str(counters["eq"])

    def conv(t, appendix=False):
        t = re.sub(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", r"## Abstract\n\n\1", t, flags=re.S)
        t = re.sub(r"\\begin\{table\}.*?\\end\{table\}",
                   lambda m: "\n**Table {}.** {}\n\n{}\n".format(labels.get(re.search(r"\\label\{(.*?)\}", m.group(0)).group(1), "?"), *table_md(m.group(0))), t, flags=re.S)
        t = re.sub(r"\\begin\{figure\}.*?\\end\{figure\}",
                   lambda m: "\n**Figure {}.** {} ({})\n".format(labels.get(re.search(r"\\label\{(.*?)\}", m.group(0)).group(1), "?"),
                                                              re.search(r"\\caption\{(.*?)\}\s*\\label", m.group(0), re.S).group(1),
                                                              ", ".join(re.findall(r"\\includegraphics\[.*?\]\{(.*?)\}", m.group(0)))), t, flags=re.S)
        t = re.sub(r"\\begin\{(equation|align)\}(.*?)\\end\{\1\}",
                   lambda m: "\n```math\n" + re.sub(r"\\label\{.*?\}", "", m.group(2)).strip() + "\n```\n", t, flags=re.S)
        t = re.sub(r"\\section\*?\{(.*?)\}\s*(\\label\{(.*?)\})?",
                   lambda m: f"\n## {labels.get(m.group(3), '') + ' ' if (m.group(3) and not m.group(0).startswith(chr(92) + 'section*')) else ''}{m.group(1)}\n", t)
        t = re.sub(r"\\subsection\{(.*?)\}\s*(\\label\{(.*?)\})?",
                   lambda m: f"\n### {labels.get(m.group(3), '') + ' ' if m.group(3) else ''}{m.group(1)}\n", t)
        t = re.sub(r"\\paragraph\{(.*?)\}\s*(\\label\{.*?\})?", r"**\1**", t)
        t = re.sub(r"\\begin\{enumerate\}(.*?)\\end\{enumerate\}",
                   lambda m: "\n" + "\n".join(f"{i}. {x.strip()}" for i, x in enumerate(m.group(1).split("\\item")[1:], 1)) + "\n", t, flags=re.S)
        t = re.sub(r"\\begin\{itemize\}(.*?)\\end\{itemize\}",
                   lambda m: "\n" + "\n".join(f"- {x.strip()}" for x in m.group(1).split("\\item")[1:]) + "\n", t, flags=re.S)
        t = re.sub(r"\\eqref\{(.*?)\}", lambda m: f"({labels.get(m.group(1), '?')})", t)
        t = re.sub(r"(Section|Sections|Table|Tables|Fig\.|Figure|Appendix)~?\\ref\{(.*?)\}", lambda m: f"{m.group(1)} {labels.get(m.group(2), '?')}", t)
        t = re.sub(r"\\ref\{(.*?)\}", lambda m: labels.get(m.group(1), "?"), t)
        t = re.sub(r"\\label\{.*?\}", "", t)
        t = cites(t, nums, names)
        t = re.sub(r"\\appendix", "", t)
        t = clean(t)
        t = re.sub(r"[ \t]+\n", "\n", t)
        t = re.sub(r"\n{3,}", "\n\n", t)
        return t
    out = ["# " + clean(re.sub(r"\\\\\s*", " ", title)).strip(), "",
           "Yagnesh Kumar Koduru, Independent Researcher. December 2026.", "",
           "Markdown rendering of `paper/main.tex` generated by `paper/tex2md.py` (same text, tables and numbers; the typeset PDF is `paper/main.pdf`). Display math is kept as LaTeX.", ""]
    out.append(conv(doc))
    out.append("\n## References\n")
    out += [f"{i}. {r}" for i, r in enumerate(refs, 1)]
    out.append("\n# Appendices\n")
    out.append(conv(app, True))
    open(os.path.join(HERE, "PAPER.md"), "w", encoding="utf-8", newline="\n").write("\n".join(out))
    print("wrote PAPER.md", sum(len(x) for x in out), "chars")


if __name__ == "__main__":
    main()
