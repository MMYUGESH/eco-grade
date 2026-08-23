#!/usr/bin/env python3
"""Generate project PowerPoint covering Literature Survey, Novelty, Architecture, and Outcomes."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "Eco_Score_Project_Presentation.pptx"


def install_deps():
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "python-pptx", "--quiet"]
    )


try:
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.util import Inches, Pt
except ImportError:
    install_deps()
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.util import Inches, Pt

# Theme colors
DARK_GREEN = RGBColor(0x0F, 0x4C, 0x3A)
EMERALD = RGBColor(0x10, 0xB9, 0x81)
SLATE = RGBColor(0x33, 0x41, 0x55)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_BG = RGBColor(0xF0, 0xFD, 0xF4)


def set_slide_bg(slide, color=WHITE):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_title_bar(slide, title_text, subtitle_text=None):
    bar = slide.shapes.add_shape(
        1, Inches(0), Inches(0), Inches(10), Inches(1.05)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = DARK_GREEN
    bar.line.fill.background()
    tf = bar.text_frame
    tf.text = title_text
    tf.paragraphs[0].font.size = Pt(28)
    tf.paragraphs[0].font.bold = True
    tf.paragraphs[0].font.color.rgb = WHITE
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.35)

    if subtitle_text:
        sub = slide.shapes.add_textbox(Inches(0.35), Inches(1.15), Inches(9.2), Inches(0.45))
        stf = sub.text_frame
        stf.text = subtitle_text
        stf.paragraphs[0].font.size = Pt(14)
        stf.paragraphs[0].font.color.rgb = SLATE


def add_bullets(slide, items, left=0.45, top=1.65, width=9.0, height=5.2, font_size=18):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = item
        p.level = 0
        p.font.size = Pt(font_size)
        p.font.color.rgb = SLATE
        p.space_after = Pt(8)


def add_section_slide(prs, section_no, section_title):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, DARK_GREEN)
    box = slide.shapes.add_textbox(Inches(0.8), Inches(2.2), Inches(8.4), Inches(2.0))
    tf = box.text_frame
    p1 = tf.paragraphs[0]
    p1.text = f"{section_no}"
    p1.font.size = Pt(22)
    p1.font.color.rgb = EMERALD
    p2 = tf.add_paragraph()
    p2.text = section_title
    p2.font.size = Pt(40)
    p2.font.bold = True
    p2.font.color.rgb = WHITE


def add_title_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, DARK_GREEN)
    title = slide.shapes.add_textbox(Inches(0.7), Inches(1.8), Inches(8.6), Inches(1.5))
    tf = title.text_frame
    tf.text = "Eco-Score Prediction & Explainability"
    tf.paragraphs[0].font.size = Pt(36)
    tf.paragraphs[0].font.bold = True
    tf.paragraphs[0].font.color.rgb = WHITE

    sub = slide.shapes.add_textbox(Inches(0.7), Inches(3.2), Inches(8.6), Inches(1.2))
    stf = sub.text_frame
    stf.text = (
        "A Multi-Modal, Explainable Decision-Support System\n"
        "for Food Environmental Sustainability Assessment"
    )
    stf.paragraphs[0].font.size = Pt(20)
    stf.paragraphs[0].font.color.rgb = EMERALD

    meta = slide.shapes.add_textbox(Inches(0.7), Inches(5.8), Inches(8.6), Inches(0.8))
    mtf = meta.text_frame
    mtf.text = "M.Tech / B.E. Project Presentation"
    mtf.paragraphs[0].font.size = Pt(14)
    mtf.paragraphs[0].font.color.rgb = WHITE


def add_agenda_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_title_bar(slide, "Agenda")
    add_bullets(
        slide,
        [
            "1. Literature Survey",
            "2. Novelty Justification",
            "3. Architectural Design for Proposed System",
            "4. Expected Outcomes",
        ],
        font_size=24,
        top=2.0,
    )


def build_presentation():
    prs = Presentation()
    prs.slide_width = Inches(10)
    prs.slide_height = Inches(7.5)

    add_title_slide(prs)
    add_agenda_slide(prs)

    # ── 1. Literature Survey ─────────────────────────────────────────────
    add_section_slide(prs, "01", "Literature Survey")

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_title_bar(slide, "Literature Survey", "Research landscape and related work")
    add_bullets(
        slide,
        [
            "Environmental labels (Eco-Score, Nutri-Score) rely on LCA — accurate but costly to scale",
            "Open Food Facts (OFF): large open corpus with ingredients, packaging, nutrition, and grades",
            "Prior NLP work predicts food attributes (NOVA, carbon footprint) from product text",
            "EcoGradeML: closest prior work — predicts Eco-Score from ingredient lists",
            "Gap: limited packaging integration, explainability, and controlled input comparisons",
        ],
    )

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_title_bar(slide, "Key Prior Works")
    add_bullets(
        slide,
        [
            "Chantal et al. (2017): Nutri-Score — ordinal front-of-pack labeling framework",
            "Arora et al. (2025): ML on OFF for NOVA food processing prediction",
            "Balaji et al. (2023): CaML — zero-shot carbon footprint via text similarity",
            "Cao et al. (2020): CORAL — ordinal regression respecting rank order",
            "Chen et al. (2024): BGE-M3 — multilingual dense text embeddings",
            "EcoGradeML: ingredient-based Eco-Score prediction baseline",
        ],
        font_size=17,
    )

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_title_bar(slide, "EcoGradeML vs. Proposed System")
    add_bullets(
        slide,
        [
            "EcoGradeML proves ingredient text can approximate official Eco-Score grades",
            "Limitations: text-focused design, limited structured packaging features",
            "Limited explainability and reformulation support",
            "No controlled comparison: ingredients vs. product names",
            "Our extension: multi-modal fusion + XAI + deployment + rigorous ablations",
        ],
    )

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_title_bar(slide, "Research Gaps Addressed")
    add_bullets(
        slide,
        [
            "Holistic modeling: food matrix + containment vessel + metadata",
            "Resolving lexical ambiguity when ingredient text alone is insufficient",
            "Quantifying information gain from formulations vs. product names",
            "Comparing sparse TF-IDF + trees vs. dense transformer embeddings",
            "Turning prediction into actionable decision support",
        ],
    )

    # ── 2. Novelty Justification ─────────────────────────────────────────
    add_section_slide(prs, "02", "Novelty Justification")

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_title_bar(slide, "Novelty Focus", "System design and evaluation — not new ML algorithms")
    add_bullets(
        slide,
        [
            "Novelty lies in integrated system design and rigorous experimental evaluation",
            "Transforms basic text prediction into a multi-modal sustainability mining system",
            "Builds an algorithmic shortcut for sustainability tracking at scale",
            "Combines prediction, confidence, SHAP, ablation, and comparison in one pipeline",
        ],
    )

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_title_bar(slide, "Contribution 1: Context-Aware Text Mining")
    add_bullets(
        slide,
        [
            "Do not frame as 'adding packaging' — frame as holistic footprint assessment",
            "Inputs: ingredients + packaging + category + labels + nutrition",
            "Stage 1: semantic commodity clustering from ingredient-packaging text",
            "Stage 2: ordinal Eco-Grade prediction with structured metadata fusion",
            "Evaluates product + containment vessel together",
        ],
    )

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_title_bar(slide, "Contribution 2: Mitigating Lexical Ambiguity")
    add_bullets(
        slide,
        [
            "~16% of products share identical ingredient text but differ in Eco-Score",
            "Packaging is the main differentiator in these conflict rows",
            "Explicit multi-hot packaging tokens resolve ambiguity text-only models miss",
            "Proves the model resolves semantic conflicts — not just memorizing words",
        ],
    )

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_title_bar(slide, "Contribution 3: Controlled Input Study")
    add_bullets(
        slide,
        [
            "Same Stage 1 → Stage 2 architecture in both arms",
            "Arm A: ingredients + packaging",
            "Arm B: product name + packaging",
            "Only the text source changes — fair methodological comparison",
            "Quantifies information gain from detailed formulations",
        ],
    )

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_title_bar(slide, "Contributions 4–6")
    add_bullets(
        slide,
        [
            "Ingredient sensitivity: leave-one-out ablation for reformulation guidance",
            "Integrated XAI: SHAP + confidence + natural-language summaries",
            "Empirical insight: XGBoost retains explicit packaging tokens better than LaBSE",
            "Dense embeddings compress decisive sparse signals needed for conflict resolution",
            "End-to-end decision-support system: API + dashboard + CLI",
        ],
        font_size=17,
    )

    # ── 3. Architecture ──────────────────────────────────────────────────
    add_section_slide(prs, "03", "Architectural Design")

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_title_bar(slide, "System Overview", "Two-stage multi-modal pipeline")
    add_bullets(
        slide,
        [
            "Stage 1: Semantic clustering — map text to 30 commodity families",
            "Stage 2: Ordinal Eco-Grade prediction — fuse text + clusters + structured data",
            "Explainability layer: SHAP + LOO ablation + narrative generation",
            "Deployment: FastAPI backend + React dashboard + CLI tools",
            "Design principle: separate semantic understanding from ordinal grading",
        ],
    )

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_title_bar(slide, "Architecture Flow")
    flow_box = slide.shapes.add_textbox(Inches(0.35), Inches(1.55), Inches(9.3), Inches(5.5))
    tf = flow_box.text_frame
    tf.word_wrap = True
    flow_lines = [
        "INPUT  →  Ingredients | Packaging | Category | Labels | Nutrition",
        "         ↓",
        "STAGE 1  →  MPNet encode → MLP → 30 cluster soft probabilities",
        "         ↓",
        "STAGE 2  →  TF-IDF (word+char) + soft_probs + 224 structured features",
        "         →  CORAL XGBoost ensemble → Grade A–E + Confidence + Tier",
        "         ↓",
        "XAI      →  SHAP top features + LOO ingredient ablation + narrative",
        "         ↓",
        "OUTPUT   →  API / Dashboard / CLI decision support",
    ]
    for i, line in enumerate(flow_lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.font.name = "Courier New"
        p.font.size = Pt(13)
        p.font.color.rgb = SLATE
        p.space_after = Pt(2)

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_title_bar(slide, "Stage 1: How Data Is Handled")
    add_bullets(
        slide,
        [
            "Combine cleaned ingredients + packaging into stage1_text",
            "MPNet (all-mpnet-base-v2) → 768-d semantic embedding",
            "MLP [1024 → 512 → 256 → 30] → soft cluster probabilities",
            "Clusters represent commodity families (chocolates, oils, dairy, etc.)",
            "Output soft_probs passed to Stage 2 as contextual prior",
        ],
        font_size=17,
    )

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_title_bar(slide, "Stage 2: Feature Engineering")
    add_bullets(
        slide,
        [
            "Text: TF-IDF word n-grams + character n-grams (sparse, interpretable)",
            "Context: 30-d Stage 1 soft cluster probabilities",
            "Structured (224-d): packaging tokens (~80), category (~120), labels (~20), nutrition (4)",
            "Concatenate all blocks → single feature matrix for XGBoost",
            "Why: captures ingredient × packaging interactions trees handle well",
        ],
        font_size=17,
    )

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_title_bar(slide, "Stage 2: Prediction & Explainability")
    add_bullets(
        slide,
        [
            "CORAL ordinal loss: respects A < B < C < D < E ordering",
            "Outputs: grade, confidence, tier (Good/Mid/Bad), class probabilities",
            "SHAP: ranks top drivers (e.g., palm oil, plastic, organic label)",
            "LOO ablation: remove each ingredient → measure grade/confidence change",
            "Narrative: plain-English summary for consumers and manufacturers",
        ],
        font_size=17,
    )

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_title_bar(slide, "Key Design Decisions")
    add_bullets(
        slide,
        [
            "Two stages: decouple semantic clustering from ordinal grading",
            "MPNet: strong semantic similarity for multilingual ingredient text",
            "TF-IDF over dense embeddings: preserves decisive packaging tokens",
            "XGBoost: best for tabular-text hybrid sustainability data",
            "CORAL: reduces severe ordinal misclassifications",
        ],
        font_size=17,
    )

    # ── 4. Expected Outcomes ─────────────────────────────────────────────
    add_section_slide(prs, "04", "Expected Outcomes")

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_title_bar(slide, "Quantitative Outcomes", "Multi-metric evaluation for real decisions")
    add_bullets(
        slide,
        [
            "Exact 5-class accuracy: precise A–E grade matching",
            "Adjacent accuracy: predictions within ±1 grade (operational near-miss safety)",
            "3-tier accuracy: Good (A–B) / Mid (C) / Bad (D–E) consumer decisions",
            "Macro F1: balanced performance across all grade classes",
            "Stage 1 cluster accuracy: validates semantic preprocessing quality",
        ],
        font_size=17,
    )

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_title_bar(slide, "Why Multiple Metrics Matter")
    add_bullets(
        slide,
        [
            "Eco-Score is ordinal — confusing A with B is a near-miss, A with E is a failure",
            "Adjacent accuracy shows the model ranks products along the environmental axis",
            "3-tier accuracy matches buy / maybe / avoid consumer behavior",
            "Single-metric reporting understates real-world utility of the system",
        ],
    )

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_title_bar(slide, "Ablation & Comparative Outcomes")
    add_bullets(
        slide,
        [
            "Structured features add ~5 pp over text-only baseline",
            "Packaging tokens resolve ingredient-text conflicts empirically",
            "Ingredients arm: stronger Stage 1 clustering than product-name arm",
            "XGBoost enhanced > XGBoost baseline > TF-IDF LogReg > LaBSE + CORAL",
            "Sparse boosting retains packaging signals dense embeddings lose",
        ],
        font_size=17,
    )

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_title_bar(slide, "Qualitative & System Outcomes")
    add_bullets(
        slide,
        [
            "Interactive decision support with confidence and tier classification",
            "SHAP explanations with human-readable feature labels",
            "Ingredient sensitivity for reformulation simulation",
            "Natural-language summaries for non-technical users",
            "Production deployment: FastAPI + React dashboard + CLI (<100ms inference)",
        ],
        font_size=17,
    )

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_title_bar(slide, "Scientific Insights")
    add_bullets(
        slide,
        [
            "Packaging is not optional — ~16% lexical conflicts require structured features",
            "Ingredient formulations outperform product names under controlled design",
            "Ordinal framing improves decision quality vs. nominal classification",
            "Algorithmic proxy can support screening where full LCA is impractical",
            "System enables reformulation guidance — not just classification",
        ],
        font_size=17,
    )

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide)
    add_title_bar(slide, "Practical Impact & Limitations")
    add_bullets(
        slide,
        [
            "Consumers: transparent scoring with plain-English explanations",
            "Manufacturers: simulate recipe and packaging changes before R&D",
            "Retailers: bulk catalog screening via REST API integration",
            "Limitations: France-focused data, proxy not certified LCA, ~60% exact ceiling",
            "Future: broader locales, more categories, regulatory validation",
        ],
        font_size=17,
    )

    # Closing
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, DARK_GREEN)
    box = slide.shapes.add_textbox(Inches(0.8), Inches(2.5), Inches(8.4), Inches(2.0))
    tf = box.text_frame
    tf.text = "Thank You"
    tf.paragraphs[0].font.size = Pt(44)
    tf.paragraphs[0].font.bold = True
    tf.paragraphs[0].font.color.rgb = WHITE
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER

    p2 = tf.add_paragraph()
    p2.text = "Questions & Discussion"
    p2.font.size = Pt(22)
    p2.font.color.rgb = EMERALD
    p2.alignment = PP_ALIGN.CENTER

    prs.save(OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    path = build_presentation()
    print(f"✓ Generated: {path}")
