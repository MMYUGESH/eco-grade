#!/usr/bin/env python3
"""
Fill M.Tech Case Study Review Template with Eco-Score project content.

Input:  review2/M.Tech_Case_Study_Review_Template.pptx
Output: review2/M.Tech_Case_Study_Eco_Score.pptx
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from pptx import Presentation
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
REVIEW2 = ROOT / "review2"
TEMPLATE = REVIEW2 / "M.Tech_Case_Study_Review_Template.pptx"
OUT = REVIEW2 / "M.Tech_Case_Study_Eco_Score.pptx"

JMLR_IMG = REVIEW2 / "jmlr_submission_screenshot.png"
ARCH_IMG = REVIEW2 / "pipeline_architecture.png"
COMPARISON_PLOT = ROOT / "plots" / "v3" / "model_comparison.png"

TITLE = "Eco-Score Prediction and Explainability: A Multi-Modal Decision-Support Framework"
V3_JSON = ROOT / "results" / "v3" / "comparison_summary.json"
STAGE1_JSON = ROOT / "results" / "stage1_results.json"

# Match template: one title size, one body size across slides
FONT_NAME = "Calibri"
TITLE_PT = 32
BODY_PT = 18
TABLE_PT = 10
ABSTRACT_PT = 18


def load_json(p: Path) -> dict:
    return json.loads(p.read_text())


def pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def _text_shapes(slide):
    return [s for s in slide.shapes if s.has_text_frame]


def title_shape(slide):
    shapes = _text_shapes(slide)
    if not shapes:
        return None
    return min(shapes, key=lambda s: s.top)


def body_shape(slide):
    shapes = [s for s in _text_shapes(slide) if s.top > Inches(1.15)]
    if not shapes:
        return None
    return max(shapes, key=lambda s: s.width * s.height)


def fmt_para(p, size: int = BODY_PT, bold: bool = False) -> None:
    p.font.name = FONT_NAME
    p.font.size = Pt(size)
    p.font.bold = bold


def set_title(slide, text: str) -> None:
    sh = title_shape(slide)
    if sh is None:
        return
    tf = sh.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    p = tf.paragraphs[0]
    p.text = text.strip()
    fmt_para(p, TITLE_PT, bold=True)
    p.alignment = PP_ALIGN.LEFT


def set_body(slide, lines: list[str], width: float | None = None) -> None:
    sh = body_shape(slide)
    if sh is None:
        add_body_box(slide, lines)
        return
    if width is not None:
        sh.width = Inches(width)
    tf = sh.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line.strip()
        p.level = 0
        fmt_para(p, BODY_PT)
        p.space_before = Pt(4)
        p.space_after = Pt(2)


def add_body_box(
    slide,
    lines: list[str],
    left: float = 0.5,
    top: float = 1.75,
    width: float = 9.0,
    height: float = 5.0,
) -> None:
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line.strip()
        fmt_para(p, BODY_PT)
        p.space_before = Pt(4)


def set_subtitle_block(slide, lines: list[str]) -> None:
    shapes = sorted(_text_shapes(slide), key=lambda s: s.top)
    if len(shapes) < 2:
        add_body_box(slide, lines, top=3.4, height=2.5)
        return
    sh = shapes[1]
    tf = sh.text_frame
    tf.clear()
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line.strip()
        fmt_para(p, BODY_PT)
        p.alignment = PP_ALIGN.CENTER


def table_shape(slide):
    for sh in slide.shapes:
        if sh.has_table:
            return sh
    return None


def fill_literature_table(slide, rows: list[list[str]]) -> None:
    sh = table_shape(slide)
    if sh is None:
        return
    # Keep title visible: table sits below title band, inside slide
    sh.left = Inches(0.45)
    sh.top = Inches(1.62)
    sh.width = Inches(9.1)
    sh.height = Inches(5.55)

    table = sh.table
    for r, row_data in enumerate(rows, start=1):
        if r >= len(table.rows):
            break
        for c, val in enumerate(row_data):
            if c >= len(table.columns):
                break
            cell = table.cell(r, c)
            cell.text = val
            tf = cell.text_frame
            tf.word_wrap = True
            tf.margin_left = Inches(0.04)
            tf.margin_right = Inches(0.04)
            tf.margin_top = Inches(0.02)
            tf.margin_bottom = Inches(0.02)
            for p in tf.paragraphs:
                fmt_para(p, TABLE_PT)

    # Header row slightly bolder
    for c in range(len(table.columns)):
        p = table.cell(0, c).text_frame.paragraphs[0]
        fmt_para(p, TABLE_PT, bold=True)


def add_image_right(slide, image_path: Path, left: float = 5.05, top: float = 1.85, width: float = 4.35) -> None:
    if not image_path.exists():
        return
    slide.shapes.add_picture(str(image_path), Inches(left), Inches(top), width=Inches(width))


def main() -> None:
    if not TEMPLATE.exists():
        raise SystemExit(f"Template not found: {TEMPLATE}")

    v3 = load_json(V3_JSON)
    stage1 = load_json(STAGE1_JSON)
    labse = v3["comparison"]["LaBSE + CORAL v3"]
    xgb_e = v3["comparison"]["XGBoost enhanced v3"]
    xgb_b = v3["comparison"]["XGBoost baseline v3"]
    tfidf = v3["comparison"]["TF-IDF + LogReg v3"]

    shutil.copy2(TEMPLATE, OUT)
    prs = Presentation(str(OUT))
    slides = prs.slides

    # Slide 1 — Title
    s = slides[0]
    set_title(s, TITLE)
    set_subtitle_block(
        s,
        [
            "Yugesh MM  |  Reg. No. RA2512049015064",
            "Under the guidance of Dr. S. Saravanan",
            "M.Tech — Department of Artificial Intelligence | 21CSC601T Case Study",
        ],
    )

    # Slide 2 — Abstract (title box is small — body in standard content area)
    s = slides[1]
    set_title(s, "Abstract")
    abstract = (
        "Environmental grades (Eco-Score A–E) summarize lifecycle impact; full LCA is costly at scale. "
        f"We build a multi-modal pipeline on Open Food Facts: Stage 1 food-type clustering "
        f"({pct(stage1['test_metrics']['top1_accuracy'])} top-1), Stage 2 LaBSE hybrid text + 228 structured features "
        "and CORAL ordinal learning. Production LaBSE + CORAL v3 reaches "
        f"{pct(labse['accuracy'])} exact, {pct(labse['adjacent_accuracy'])} adjacent, "
        f"{pct(labse['tier3_accuracy'])} three-tier accuracy. Four-model ablation validates design choices. "
        "FastAPI backend provides inference and explainability."
    )
    add_body_box(s, [abstract], top=1.45, height=5.35)

    # Slide 3 — Problem (title only in header band)
    s = slides[2]
    set_title(s, "Problem Statement")
    set_body(
        s,
        [
            "Many products lack verified Eco-Score despite rich ingredient and packaging metadata.",
            "LCA is slow, expensive, and not scalable for millions of retail SKUs.",
            "Grades are ordinal (A→E); unrelated-class models ignore grade structure.",
            "Identical recipes can differ by packaging (glass vs plastic).",
            "EU labels are multilingual; lexicon-only NLP is insufficient.",
            "Aim: predict Eco-Score A–E from ingredients, packaging, category, labels, and nutrition.",
        ],
    )

    # Slide 4 — Gaps
    s = slides[3]
    set_title(s, "Existing Problems / Gaps")
    set_body(
        s,
        [
            "Text-only models miss packaging and nutrition (~6 pp vs structured stack).",
            "Long ingredient lists dilute sentence embeddings (palm oil buried).",
            "Single-stage models ignore food-type environmental baselines.",
            "Standard softmax treats A-vs-E like B-vs-C.",
            "Few fair comparisons of TF-IDF, trees, and dense encoders on one dataset.",
            "Limited integration of prediction with explainability for users.",
        ],
    )

    # Slide 5 — Literature (short cell text + repositioned table)
    s = slides[4]
    set_title(s, "Literature Review")
    fill_literature_table(
        s,
        [
            [
                "EcoGradeML",
                "Preprint",
                "Open Food Facts",
                "Eco-grade from ingredients",
                "Motivates our packaging extension",
            ],
            [
                "Arora et al. (2025)",
                "Food ML",
                "Open Food Facts",
                "NOVA via transformers + metadata",
                "OFF as ML corpus; ordinal Eco-Score",
            ],
            [
                "Cao et al. — CORAL",
                "Ordinal ML",
                "Benchmarks",
                "Rank logits for ordered labels",
                "Dual-head with softmax",
            ],
            [
                "LaBSE",
                "NLP",
                "100+ languages",
                "Multilingual sentence embeddings",
                "Hybrid encoding in production",
            ],
        ],
    )

    # Slide 6 — Objectives
    s = slides[5]
    set_title(s, "Objectives")
    set_body(
        s,
        [
            "Design two-stage food-type clustering + Eco-Score prediction.",
            "Engineer structured features: packaging, category, labels, nutrition, ingredient count.",
            "Implement hybrid LaBSE (salient-first + per-ingredient max-pool).",
            "Compare four Stage 2 models on the same v3 dataset.",
            "Apply CORAL ordinal learning for grades A–E.",
            "Deploy FastAPI inference with metrics and ingredient explanations.",
            "Submit case study report and journal manuscript.",
        ],
    )

    # Slide 7 — Description
    s = slides[6]
    set_title(s, "Case Study Description")
    set_body(
        s,
        [
            "Domain: sustainable food informatics (Open Food Facts–style records).",
            "Inputs: ingredients, packaging, category, labels, seven nutrition fields.",
            "Output: Eco-Score A–E with confidence and explanations.",
            "Pipeline: preprocess → train/val/test splits → v3 feature engineering.",
            "Stage 1: MPNet + MLP → 30 food clusters.",
            "Stage 2: XGBoost baseline/enhanced, TF-IDF+LogReg, LaBSE+CORAL (production).",
            "Metrics: exact, adjacent, 3-tier accuracy, macro F1, confusion matrices.",
        ],
    )

    # Slide 8 — Methodology + diagram
    s = slides[7]
    set_title(s, "Proposed Methodology")
    set_body(
        s,
        [
            "Preprocess OFF data; keep rows with valid A–E grades.",
            "Stage 1: 30-d soft cluster probabilities.",
            "Text: TF-IDF (baselines) or LaBSE hybrid 1536-d.",
            "Structured fusion: 228-d block.",
            "XGBoost enhanced: 3-way ensemble + tier heads.",
            "LaBSE + CORAL: MLP + dual ordinal/multiclass heads.",
        ],
        width=4.35,
    )
    add_image_right(s, ARCH_IMG, top=1.85, width=4.35)

    # Slide 9 — Results
    s = slides[8]
    set_title(s, "Results and Discussion")
    set_body(
        s,
        [
            f"LaBSE + CORAL v3: {pct(labse['accuracy'])} exact, {pct(labse['adjacent_accuracy'])} adj., F1 {labse['macro_f1']:.3f}",
            f"XGBoost enh. {pct(xgb_e['accuracy'])} | LogReg {pct(tfidf['accuracy'])} | Baseline {pct(xgb_b['accuracy'])}",
            f"Structured features: +{(xgb_e['accuracy'] - xgb_b['accuracy']) * 100:.1f} pp over text-only.",
            "Errors mostly adjacent grades; A↔E rare.",
            "Hybrid LaBSE + CORAL improves long-list and ordinal behaviour.",
            f"Stage 1 top-1: {pct(stage1['test_metrics']['top1_accuracy'])}.",
        ],
        width=4.35,
    )
    add_image_right(s, COMPARISON_PLOT, top=1.85, width=4.35)

    # Slide 10 — Paper submission
    s = slides[9]
    set_title(s, "Paper Submission Details / Report")
    set_body(
        s,
        [
            "Journal: Journal of Machine Learning Research (JMLR)",
            "Manuscript ID: 26-3140(1)",
            "Author: Yugesh MM",
            "Submitted: 02 October 2026",
            "Status: Under review",
            "Title: " + TITLE,
            "Also: SRM case study report & backend code bundle",
        ],
        width=4.35,
    )
    if JMLR_IMG.exists():
        add_image_right(s, JMLR_IMG, top=1.85, width=4.35)

    # Slide 11 — Conclusion
    s = slides[10]
    set_title(s, "Conclusion")
    set_body(
        s,
        [
            "Multi-modal fusion is essential for Eco-Score prediction.",
            f"Best: LaBSE + CORAL hybrid ({pct(labse['accuracy'])} exact, {pct(labse['adjacent_accuracy'])} ±1 grade).",
            "Ablation quantifies structured, non-linear, and embedding gains.",
            "CORAL matches ordinal A–E semantics.",
            "FastAPI + explainability enable practical use.",
            "Future: richer LCA proxies and fine-tuned encoders.",
        ],
    )

    # Slide 12 — References
    s = slides[11]
    set_title(s, "References")
    set_body(
        s,
        [
            "Chantal et al. (2017). Nutri-Score / front-of-pack labeling.",
            "Arora et al. (2025). ML on Open Food Facts (NOVA).",
            "Cao et al. CORAL ordinal regression.",
            "Feng et al. LaBSE multilingual embeddings.",
            "Open Food Facts database.",
            "Agribalyse LCA reference data.",
            "Molnar. Interpretable Machine Learning (SHAP).",
        ],
    )

    # Slide 13 — Thank you
    s = slides[12]
    sh = title_shape(s)
    if sh:
        tf = sh.text_frame
        tf.clear()
        p0 = tf.paragraphs[0]
        p0.text = "Thank You"
        fmt_para(p0, 40, bold=True)
        p0.alignment = PP_ALIGN.CENTER
        p1 = tf.add_paragraph()
        p1.text = "Questions & Discussion"
        fmt_para(p1, BODY_PT)
        p1.alignment = PP_ALIGN.CENTER
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE

    prs.save(str(OUT))
    print(f"Saved: {OUT}")


if __name__ == "__main__":
    main()
