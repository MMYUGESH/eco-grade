#!/usr/bin/env python3
"""Update TOC / List of Tables / List of Figures page numbers in Case_Study_Report_Final.docx."""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph
from docx.table import Table

ROOT = Path(__file__).resolve().parent
DOC_PATH = ROOT / "review2" / "Case_Study_Report_Final.docx"

# Footer page numbers verified in Word (PAGE field at bottom of page).
FOOTER_ANCHORS: list[tuple[str, int]] = [
    ("Chapter 1: Introduction", 7),
    ("Appendices", 46),
]


def iter_block_items(doc: Document):
    for child in doc.element.body:
        if child.tag == qn("w:p"):
            yield Paragraph(child, doc)
        elif child.tag == qn("w:tbl"):
            yield Table(child, doc)


def has_page_break(p: Paragraph) -> bool:
    for br in p._p.findall(".//" + qn("w:br")):
        if br.get(qn("w:type")) == "page":
            return True
    return False


def has_drawing(p: Paragraph) -> bool:
    return bool(p._p.findall(".//" + qn("w:drawing")))


def estimate_page_locations(doc: Document) -> dict[str, int]:
    sec = doc.sections[0]
    page_pt = (sec.page_height - sec.top_margin - sec.bottom_margin) / 914400 * 72
    chars_per_line = 75
    line_pt = 18

    page = 1
    y_pt = 0.0
    loc: dict[str, int] = {}

    for block in iter_block_items(doc):
        if isinstance(block, Paragraph):
            if has_page_break(block):
                page += 1
                y_pt = 0.0

            text = block.text.strip()
            style = block.style.name

            # Use absolute footer page numbers (same as Word PAGE field), not body-relative.
            if style.startswith("Heading"):
                loc[text] = page
            m = re.match(r"^Table (\d+):\s*(.+)$", text, re.I)
            if m:
                loc[f"__table_{m.group(1)}__"] = page
            m = re.match(r"^Figure (\d+):\s*(.+)$", text, re.I)
            if m:
                loc[f"__fig_{m.group(1)}__"] = page

            lines = max(1, (len(text) + chars_per_line - 1) // chars_per_line) if text else 0
            if has_drawing(block):
                y_pt += 300
            elif lines:
                y_pt += lines * line_pt
            while y_pt > page_pt:
                page += 1
                y_pt -= page_pt
        else:
            y_pt += len(block.rows) * 24
            while y_pt > page_pt:
                page += 1
                y_pt -= page_pt

    return calibrate_to_footer_pages(loc, FOOTER_ANCHORS)


def calibrate_to_footer_pages(loc: dict[str, int], anchors: list[tuple[str, int]]) -> dict[str, int]:
    """Map estimated pages to Word footer pages using one or two anchor points."""
    points = [(loc[key], footer) for key, footer in anchors if key in loc]
    if not points:
        return loc
    if len(points) == 1:
        est, footer = points[0]
        delta = footer - est
        return {k: max(1, v + delta) for k, v in loc.items()}

    (e1, f1), (e2, f2) = points[0], points[1]
    if e2 == e1:
        a, b = 1.0, float(f1 - e1)
    else:
        a = (f2 - f1) / (e2 - e1)
        b = f1 - a * e1
    return {k: max(1, round(a * v + b)) for k, v in loc.items()}


def set_page_on_para(p: Paragraph, page: int) -> bool:
    text = p.text
    if "\t" not in text:
        return False
    head = text.rsplit("\t", 1)[0]
    p.text = f"{head}\t{page}"
    return True


def main() -> None:
    doc = Document(str(DOC_PATH))
    loc = estimate_page_locations(doc)

    def page_for(key: str, fallback: int = 1) -> int:
        return loc.get(key, fallback)

    toc_rows = [
        ("Chapter 1:", "Introduction", "Chapter 1: Introduction"),
        ("1.1", "Objectives of the Project", "1.1  Objectives of the Project"),
        ("1.2", "Problem Statement", "1.2  Problem Statement"),
        ("1.3", "Sustainable Development Goal Alignment", "1.3  Sustainable Development Goal Alignment"),
        ("1.4", "Scope of the Project", "1.4  Scope of the Project"),
        ("1.5", "Significance of the Project", "1.5  Significance of the Project"),
        ("Chapter 2:", "Literature Review / Background Study", "Chapter 2: Literature Review / Background Study"),
        ("2.1", "Eco-Score and Life-Cycle Assessment Methods", "2.1  Eco-Score and Life-Cycle Assessment Methods"),
        ("2.2", "Machine Learning for Environmental Impact Prediction", "2.2  Machine Learning for Environmental Impact Prediction"),
        ("2.3", "Natural Language Processing for Food Data", "2.3  Natural Language Processing for Food Data"),
        ("2.4", "Ordinal Classification Techniques", "2.4  Ordinal Classification Techniques"),
        ("2.5", "Explainability and Interpretability in ML", "2.5  Explainability and Interpretability in ML"),
        ("2.6", "Research Gap and Novelty", "2.6  Research Gap and Novelty"),
        ("Chapter 3:", "Methodology / Framework Design", "Chapter 3: Methodology / Framework Design"),
        ("3.1", "Architectural Overview", "3.1  Architectural Overview"),
        ("3.2", "Stage 1", "3.2  Stage 1 – Food-Type Clustering"),
        ("3.3", "Stage 2 – Multi-Modal Feature Engineering", "3.3  Stage 2 – Multi-Modal Feature Engineering"),
        ("3.4", "Stage 2 – Model Variants and Ensemble", "3.4  Stage 2 – Model Variants and Ensemble"),
        ("3.5", "Explainability Layer", "3.5  Explainability Layer"),
        ("3.6", "Operational Workflow", "3.6  Operational Workflow"),
        ("Chapter 4:", "Case Study Implementation / Analysis", "Chapter 4: Case Study Implementation / Analysis"),
        ("4.1", "Dataset and Preprocessing", "4.1  Dataset and Preprocessing"),
        ("Chapter 5:", "Results and Discussion", "Chapter 5: Results and Discussion"),
        ("5.1", "Findings and Output", "5.1  Findings and Output"),
        ("5.2", "Discussion", "5.2  Discussion"),
        ("5.3", "Per-Class Performance Analysis", "5.3  Per-Class Performance Analysis"),
        ("5.4", "Practical Implications", "5.4  Practical Implications"),
        ("5.5", "Dashboard Responsiveness and Technical Optimizations", "5.5  Dashboard Responsiveness and Technical Optimizations"),
        ("5.6", "Conclusion of Analytical Findings", "5.6  Conclusion of Analytical Findings"),
        ("Chapter 6:", "Conclusion and Future Scope", "Chapter 6: Conclusion and Future Scope"),
        ("6.1", "Conclusion", "6.1  Conclusion"),
        ("6.2", "Impact and Applicability", "6.2  Impact and Applicability"),
        ("6.3", "Limitations", "6.3  Limitations"),
        ("6.4", "Future Scope", "6.4  Future Scope"),
        ("", "References / Bibliography", "References / Bibliography"),
        ("", "Appendices", "Appendices"),
    ]

    table_titles = [
        "SDG Alignment Matrix for Eco-Score Project",
        "Literature Survey Summary and Research Gap",
        "Structured Feature Engineering Block (228 dimensions)",
        "Final v3 Model Comparison on Test Set (5,000 products)",
        "Per-Class Performance – LaBSE + CORAL v3 (Best Model)",
        "Version Evolution – Accuracy Progression v1 → v3",
        "Dashboard Tab Descriptions",
    ]

    figure_titles = [
        "Two-stage Eco-Score prediction pipeline (generic architecture)",
        "Stage 2 Model Comparison",
        "Per-Class F1",
        "Confusion Matrix — LaBSE + CORAL v3",
        "Eco-Score Studio — Overview",
        "Live prediction demo",
        "Model Battleground",
        "Confusion Matrix — XGBoost Enhanced v3",
    ]

    mode: str | None = None
    updated = 0

    for p in doc.paragraphs:
        t = p.text.strip()
        if t == "Table of Contents":
            mode = "toc"
            continue
        if t == "List of Tables":
            mode = "tables"
            continue
        if t == "List of Figures":
            mode = "figures"
            continue
        if mode == "toc" and t == "List of Tables":
            mode = "tables"
            continue

        if mode == "toc" and "\t" in p.text:
            for _num, desc, hkey in toc_rows:
                if desc in p.text:
                    pg = page_for(hkey)
                    if set_page_on_para(p, pg):
                        updated += 1
                    break
        elif mode == "tables" and "\t" in p.text:
            m = re.match(r"Table\s+(\d+):", p.text, re.I)
            if m:
                i = int(m.group(1))
                pg = loc.get(f"__table_{i}__", page_for("Chapter 1: Introduction"))
                if set_page_on_para(p, pg):
                    updated += 1
        elif mode == "figures" and "\t" in p.text:
            m = re.match(r"Figure\s+(\d+):", p.text, re.I)
            if m:
                i = int(m.group(1))
                pg = loc.get(f"__fig_{i}__", 1)
                if set_page_on_para(p, pg):
                    updated += 1

    doc.save(str(DOC_PATH))
    print(f"Updated {updated} TOC/table/figure page entries in {DOC_PATH}")
    print("\nSample pages (footer / PAGE field):")
    for k in [
        "Chapter 1: Introduction",
        "Chapter 5: Results and Discussion",
        "References / Bibliography",
        "Appendices",
        "__table_4__",
        "__fig_4__",
        "__fig_8__",
    ]:
        if k in loc:
            print(f"  {k}: {loc[k]}")


if __name__ == "__main__":
    main()
