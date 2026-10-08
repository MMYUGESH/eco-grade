#!/usr/bin/env python3
"""
Generate a Word document and PowerPoint covering:
  1. Overall Design
  2. Justification for the Proposed System
  3. Results and Discussion

Output:
  review2/Overall_Design_and_Results.docx
  review2/Overall_Design_and_Results.pptx

Uses only final v3 results and v3 plots/images.
"""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

from pptx import Presentation
from pptx.util import Inches as PptInches, Pt as PptPt, Emu
from pptx.dml.color import RGBColor as PptRGB
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

ROOT = Path(__file__).resolve().parent
REVIEW2 = ROOT / "review2"
REVIEW2.mkdir(exist_ok=True)

DOC_OUT = REVIEW2 / "Overall_Design_and_Results.docx"
PPT_OUT = REVIEW2 / "Overall_Design_and_Results.pptx"

TITLE = "Eco-Score Prediction: Overall Design, Justification & Results"
SUBTITLE = "Multi-Modal Decision-Support Framework Using LaBSE + CORAL"

ARCH_IMG = REVIEW2 / "pipeline_architecture.png"
PLOTS = {
    "model_comparison": ROOT / "plots" / "v3" / "model_comparison.png",
    "per_class_f1": ROOT / "plots" / "v3" / "per_class_f1_comparison.png",
    "cm_labse": ROOT / "plots" / "v3" / "confusion_matrix_labse_coral_v3.png",
    "cm_xgb_enhanced": ROOT / "plots" / "v3" / "confusion_matrix_xgboost_enhanced_v3.png",
}

V3_JSON = ROOT / "results" / "v3" / "comparison_summary.json"
LABSE_JSON = ROOT / "results" / "v3" / "labse_coral_v3_hybrid_results.json"
STAGE1_JSON = ROOT / "results" / "stage1_results.json"


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def pct(v: float) -> str:
    return f"{v * 100:.2f}%"


# ═══════════════════════════════════════════════════════════════════════════════
#  WORD DOCUMENT
# ═══════════════════════════════════════════════════════════════════════════════

def build_doc():
    v3 = load(V3_JSON)
    labse = load(LABSE_JSON)
    stage1 = load(STAGE1_JSON)

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)
    style.paragraph_format.space_after = Pt(6)

    # ── Heading helpers ──

    def title_page():
        for _ in range(4):
            doc.add_paragraph()
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(TITLE)
        r.bold = True
        r.font.size = Pt(22)
        r.font.color.rgb = RGBColor(0x0D, 0x6E, 0x6E)
        p2 = doc.add_paragraph()
        p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r2 = p2.add_run(SUBTITLE)
        r2.font.size = Pt(14)
        r2.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
        doc.add_page_break()

    def h1(text):
        h = doc.add_heading(text, level=1)
        for run in h.runs:
            run.font.color.rgb = RGBColor(0x0D, 0x6E, 0x6E)

    def h2(text):
        h = doc.add_heading(text, level=2)
        for run in h.runs:
            run.font.color.rgb = RGBColor(0x16, 0x8A, 0x8A)

    def h3(text):
        h = doc.add_heading(text, level=3)
        for run in h.runs:
            run.font.color.rgb = RGBColor(0x33, 0x33, 0x33)

    def para(text, bold=False):
        p = doc.add_paragraph()
        r = p.add_run(text)
        r.bold = bold
        return p

    def bullet(text):
        doc.add_paragraph(text, style="List Bullet")

    def add_img(path, width=Inches(5.5), caption=None):
        if path.exists():
            doc.add_picture(str(path), width=width)
            last = doc.paragraphs[-1]
            last.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if caption:
                cp = doc.add_paragraph()
                cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                r = cp.add_run(caption)
                r.italic = True
                r.font.size = Pt(9)
                r.font.color.rgb = RGBColor(0x88, 0x88, 0x88)

    def add_table(headers, rows):
        tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
        tbl.style = "Light Shading Accent 1"
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, h in enumerate(headers):
            cell = tbl.rows[0].cells[i]
            cell.text = h
            for p in cell.paragraphs:
                for r in p.runs:
                    r.bold = True
                    r.font.size = Pt(10)
        for ri, row in enumerate(rows):
            for ci, val in enumerate(row):
                cell = tbl.rows[ri + 1].cells[ci]
                cell.text = str(val)
                for p in cell.paragraphs:
                    for r in p.runs:
                        r.font.size = Pt(10)

    # ── Build document ──

    title_page()

    # ═══ Section 1: Overall Design ═══
    h1("1. Overall Design")

    h2("1.1 Problem Statement")
    para(
        "Computing the environmental impact of food products traditionally requires full Life Cycle Assessment (LCA) — "
        "an expensive, slow, expert-driven process. The Eco-Score (A–E) summarises this impact into a single grade, "
        "but millions of products on Open Food Facts lack a score. This project designs an AI system that predicts "
        "Eco-Score grades from readily available product metadata: ingredients, packaging, category, labels, and "
        "basic nutrition facts."
    )

    h2("1.2 Two-Stage Pipeline Architecture")
    para(
        "The system follows a two-stage, multi-modal pipeline. Stage 1 identifies the food type; Stage 2 predicts "
        "the environmental grade using text semantics, structured metadata, and ordinal-aware classification."
    )
    add_img(ARCH_IMG, caption="Figure 1: Two-stage multi-modal Eco-Score prediction pipeline.")

    h3("Stage 1 — Food-Type Clustering")
    bullet("Input: ingredients + packaging text → encoded with MPNet sentence encoder (768-d).")
    bullet("Classifier: MLP (1024 → 512 → 256) → 30 Agribalyse-aligned food clusters.")
    bullet(f"Output: 30-dimensional soft probability vector (test top-1 accuracy: {pct(stage1['test_metrics']['top1_accuracy'])}).")
    bullet("Purpose: gives Stage 2 food-type context (e.g. 'chocolate spread' vs 'juice').")

    h3("Stage 2 — Eco-Score Grade Prediction (LaBSE + CORAL v3 Hybrid)")
    para("The production model uses a hybrid dual-path LaBSE encoding with structured feature fusion:")
    bullet("Path A — Sentence LaBSE: salient-first compacted ingredient list read as one sentence → 768-d vector.")
    bullet("Path B — Per-ingredient max-pool: each ingredient encoded individually by LaBSE, then max-pooled → 768-d vector.")
    bullet("Concatenation: 768 + 768 = 1,536-d hybrid embedding.")
    bullet("Structured block (228-d): packaging multi-hot (80), category buckets (120), label tags (20), 7 nutrition z-scores, ingredient count.")
    bullet("Stage 1 soft probabilities: 30-d food-cluster context vector.")
    bullet("Total fused input: 1,536 + 30 + 228 = 1,794 features.")
    bullet("Classifier: MLP trunk (512 → 256) → dual heads: CORAL ordinal (45%) + softmax multiclass (55%), blended.")

    h2("1.3 LaBSE + CORAL Model Architecture Diagram")
    para("Below is the detailed data flow of the production model:")
    para(
        "PRODUCT → [TEXT → LaBSE → 768] + [INGREDIENTS → LaBSE → 768] → 1536 "
        "→ fuse with [30 soft_probs] + [228 structured] = ~1794 "
        "→ MLP (512→256) → CORAL head (45%) + Softmax head (55%) → Final Grade A–E",
        bold=True,
    )

    h2("1.4 Four-Model Comparison Design")
    para(
        "To validate design choices, four models were trained on the same v3 dataset and compared. "
        "This ablation-style design isolates the contribution of structured features, non-linear models, and dense embeddings."
    )
    add_table(
        ["Model", "Text Input", "Structured Features", "Classifier", "Role"],
        [
            ["XGBoost Baseline", "TF-IDF trigrams", "No (text only)", "CORAL + multiclass XGBoost", "Isolate text-only performance"],
            ["XGBoost Enhanced", "TF-IDF trigrams", "Yes (228-d)", "3-way XGBoost ensemble", "Best tree-based model"],
            ["TF-IDF + LogReg", "TF-IDF trigrams", "Yes (228-d)", "Logistic Regression", "Linear baseline on same features"],
            ["LaBSE + CORAL (Prod.)", "LaBSE hybrid", "Yes (228-d)", "MLP + CORAL/softmax", "Production neural model"],
        ],
    )

    doc.add_page_break()

    # ═══ Section 2: Justification for the Proposed System ═══
    h1("2. Justification for the Proposed System")

    h2("2.1 Why Multi-Modal Fusion?")
    para(
        "Single-modality approaches (text-only or tabular-only) cannot capture all factors that determine "
        "Eco-Score. The same recipe in glass vs plastic packaging earns different grades. Nutrition values, "
        "organic labels, and ingredient count add signals invisible to text encoders. Our structured block "
        "provides these as explicit 228-dimensional features."
    )
    bullet(f"XGBoost baseline (text only): {pct(v3['comparison']['XGBoost baseline v3']['accuracy'])} accuracy.")
    bullet(f"XGBoost enhanced (text + structured): {pct(v3['comparison']['XGBoost enhanced v3']['accuracy'])} accuracy — +{(v3['comparison']['XGBoost enhanced v3']['accuracy'] - v3['comparison']['XGBoost baseline v3']['accuracy'])*100:.1f} pp gain from structured features.")

    h2("2.2 Why Two Stages?")
    para(
        "Environmental databases (Agribalyse) group products by food type. A chocolate spread and a fruit juice "
        "have fundamentally different environmental baselines. Stage 1 (94.28% cluster accuracy) provides this "
        "food-type prior as 30 soft probabilities, giving Stage 2 essential domain context that raw text alone cannot provide."
    )

    h2("2.3 Why LaBSE?")
    bullet("Open Food Facts contains multilingual ingredient lists (French, German, English, etc.).")
    bullet("LaBSE is pre-trained on 100+ languages — handles all EU labels without separate dictionaries.")
    bullet("Dense 768-d embeddings capture semantic similarity ('huile de palme' ≈ 'palm oil').")

    h2("2.4 Why Hybrid Encoding (Salient-First + Max-Pool)?")
    para(
        "EU labels can list 30+ ingredients. A single sentence embedding averages all ingredients together, "
        "diluting high-impact items like palm oil or beef. Our hybrid approach:"
    )
    bullet("Salient-first reordering: eco-relevant ingredients (palm, beef, cocoa) are moved to the front before sentence encoding.")
    bullet("Per-ingredient max-pool: each ingredient is encoded separately; the strongest signal per dimension is kept.")
    bullet("Result: hybrid LaBSE lifts adjacent accuracy from 90.74% (sentence-only) to 91.82% (+1.08 pp).")

    h2("2.5 Why CORAL Ordinal Learning?")
    para(
        "Eco-Score grades are ordered: A > B > C > D > E. Standard multiclass classification treats all misclassifications equally, "
        "but predicting B when truth is C is far less severe than predicting A when truth is E."
    )
    bullet("CORAL (Consistent Rank Logits) learns thresholds between adjacent grades, penalising large-gap errors more.")
    bullet(f"Result: {pct(v3['best_adjacent_accuracy'])} of predictions fall within one grade of truth.")
    bullet("Dual-head blend: CORAL (45%) provides ordinal structure; softmax (55%) provides sharp class discrimination.")

    h2("2.6 Why Structured Features?")
    add_table(
        ["Feature Block", "Dimensions", "Purpose"],
        [
            ["Packaging multi-hot", "80", "Glass vs plastic vs cardboard — direct eco impact"],
            ["Category buckets", "120", "Product type context for same-ingredient disambiguation"],
            ["Label tags", "20", "Organic, fair trade, etc. — certification signals"],
            ["Nutrition z-scores", "7", "Energy, protein, fat, carbs, sugars, fiber, fruits/veg per 100g"],
            ["Ingredient count", "1", "Proxy for processing complexity — more ingredients ≈ more processed"],
            ["Total", "228", "Explicit non-text signals fused with embeddings"],
        ],
    )

    doc.add_page_break()

    # ═══ Section 3: Results and Discussion ═══
    h1("3. Results and Discussion")

    h2("3.1 Final Model Comparison (v3 Test Set)")
    para("All four models trained on the same v3 dataset (word trigrams + ingredient count + extended nutrition):")

    labse_res = v3["comparison"]["LaBSE + CORAL v3"]
    xgb_enh = v3["comparison"]["XGBoost enhanced v3"]
    tfidf_lr = v3["comparison"]["TF-IDF + LogReg v3"]
    xgb_base = v3["comparison"]["XGBoost baseline v3"]

    add_table(
        ["Model", "Exact Accuracy", "Adjacent Accuracy", "3-Tier Accuracy", "Macro F1"],
        [
            ["LaBSE + CORAL v3 (Prod.)", pct(labse_res["accuracy"]), pct(labse_res["adjacent_accuracy"]), pct(labse_res["tier3_accuracy"]), f"{labse_res['macro_f1']:.4f}"],
            ["XGBoost Enhanced v3", pct(xgb_enh["accuracy"]), pct(xgb_enh["adjacent_accuracy"]), pct(xgb_enh["tier3_accuracy"]), f"{xgb_enh['macro_f1']:.4f}"],
            ["TF-IDF + LogReg v3", pct(tfidf_lr["accuracy"]), pct(tfidf_lr["adjacent_accuracy"]), pct(tfidf_lr["tier3_accuracy"]), f"{tfidf_lr['macro_f1']:.4f}"],
            ["XGBoost Baseline v3", pct(xgb_base["accuracy"]), pct(xgb_base["adjacent_accuracy"]), pct(xgb_base["tier3_accuracy"]), f"{xgb_base['macro_f1']:.4f}"],
        ],
    )
    para("")
    add_img(PLOTS["model_comparison"], caption="Figure 2: Model comparison — accuracy and macro F1 across all four architectures.")

    h2("3.2 Production Model Per-Class Performance")
    per = labse["test_metrics_5class"]["per_class"]
    add_table(
        ["Grade", "Precision", "Recall", "F1-Score", "Support"],
        [
            [g.upper(), f"{per[g]['precision']:.4f}", f"{per[g]['recall']:.4f}", f"{per[g]['f1']:.4f}", str(per[g]["support"])]
            for g in ["a", "b", "c", "d", "e"]
        ],
    )
    para("")
    add_img(PLOTS["per_class_f1"], caption="Figure 3: Per-class F1 comparison across all models.")

    h2("3.3 Confusion Matrix — LaBSE + CORAL v3 (Production)")
    add_img(PLOTS["cm_labse"], width=Inches(4.5), caption="Figure 4: Confusion matrix of production LaBSE + CORAL v3 model.")
    para(
        "The confusion matrix shows that most misclassifications occur between adjacent grades (B↔C, C↔D), "
        f"consistent with the high adjacent accuracy of {pct(labse_res['adjacent_accuracy'])}. "
        "Extreme errors (A↔E) are extremely rare."
    )

    h2("3.4 Ablation Insights")

    h3("Structured Features Impact")
    gain_struct = (xgb_enh["accuracy"] - xgb_base["accuracy"]) * 100
    para(f"Adding 228 structured features to the XGBoost stack yields +{gain_struct:.1f} pp accuracy gain:")
    bullet(f"XGBoost baseline (text only): {pct(xgb_base['accuracy'])}")
    bullet(f"XGBoost enhanced (text + structured): {pct(xgb_enh['accuracy'])}")
    bullet("Packaging multi-hot resolves ~16% of rows where same recipe differs only by packaging material.")

    h3("Non-Linearity Impact")
    gain_nonlin = (xgb_enh["accuracy"] - tfidf_lr["accuracy"]) * 100
    para(f"Tree ensembles vs linear classifier on the same full feature set: +{gain_nonlin:.1f} pp from non-linear interactions:")
    bullet(f"TF-IDF + LogReg (linear): {pct(tfidf_lr['accuracy'])}")
    bullet(f"XGBoost enhanced (trees): {pct(xgb_enh['accuracy'])}")
    bullet("Trees capture packaging × ingredient interaction terms that linear models cannot model.")

    h3("Dense Embeddings vs Sparse TF-IDF")
    gain_labse = (labse_res["accuracy"] - xgb_enh["accuracy"]) * 100
    para(f"LaBSE hybrid vs XGBoost enhanced: +{gain_labse:.1f} pp from dense multilingual embeddings + CORAL MLP:")
    bullet(f"XGBoost enhanced: {pct(xgb_enh['accuracy'])}")
    bullet(f"LaBSE + CORAL hybrid: {pct(labse_res['accuracy'])}")
    bullet("Hybrid encoding (sentence + max-pool) solves long-ingredient dilution not captured by TF-IDF n-grams.")

    h2("3.5 Key Findings")
    bullet(f"Best exact accuracy: {pct(labse_res['accuracy'])} (LaBSE + CORAL v3 hybrid).")
    bullet(f"Best adjacent accuracy: {pct(labse_res['adjacent_accuracy'])} — 92% of predictions within one grade of truth.")
    bullet(f"Best 3-tier accuracy: {pct(labse_res['tier3_accuracy'])} — reliable Good/Mid/Bad screening.")
    bullet(f"Stage 1 cluster accuracy: {pct(stage1['test_metrics']['top1_accuracy'])} — strong food-type preprocessing.")
    bullet("Structured features contribute the largest single accuracy gain (+6.5 pp).")
    bullet("CORAL ordinal learning ensures smooth, grade-consistent predictions.")
    bullet("Hybrid LaBSE encoding fixes long-ingredient-list dilution (the novel contribution).")

    h2("3.6 Limitations")
    bullet("62.54% exact 5-class accuracy — the problem is inherently noisy (label disagreements in ground truth).")
    bullet("Model is a proxy for LCA, not a replacement — some factors (transport, farm practices) are not in the input.")
    bullet("Neural model (LaBSE) is slower to train and less interpretable than tree-based alternatives.")
    bullet("Dependent on Open Food Facts data quality — missing fields reduce accuracy on edge cases.")

    doc.save(str(DOC_OUT))
    print(f"✓ Word document saved: {DOC_OUT}")


# ═══════════════════════════════════════════════════════════════════════════════
#  POWERPOINT
# ═══════════════════════════════════════════════════════════════════════════════

def build_ppt():
    v3 = load(V3_JSON)
    labse_full = load(LABSE_JSON)
    stage1 = load(STAGE1_JSON)

    prs = Presentation()
    prs.slide_width = PptInches(13.333)
    prs.slide_height = PptInches(7.5)
    SLIDE_W = prs.slide_width
    SLIDE_H = prs.slide_height

    BG_DARK = PptRGB(0x0B, 0x0F, 0x17)
    TEAL = PptRGB(0x06, 0xB6, 0xD4)
    EMERALD = PptRGB(0x10, 0xB9, 0x81)
    WHITE = PptRGB(0xFF, 0xFF, 0xFF)
    LIGHT_GRAY = PptRGB(0x94, 0xA3, 0xB8)
    DARK_TEXT = PptRGB(0xE2, 0xE8, 0xF0)
    AMBER = PptRGB(0xF5, 0x9E, 0x0B)

    def set_bg(slide, color=BG_DARK):
        bg = slide.background
        fill = bg.fill
        fill.solid()
        fill.fore_color.rgb = color

    def add_slide():
        layout = prs.slide_layouts[6]  # blank
        slide = prs.slides.add_slide(layout)
        set_bg(slide)
        return slide

    def add_text(slide, left, top, width, height, text, size=18, color=WHITE, bold=False, align=PP_ALIGN.LEFT):
        txBox = slide.shapes.add_textbox(PptInches(left), PptInches(top), PptInches(width), PptInches(height))
        tf = txBox.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = text
        p.font.size = PptPt(size)
        p.font.color.rgb = color
        p.font.bold = bold
        p.alignment = align
        return tf

    def add_bullet_text(slide, left, top, width, height, items, size=16, color=DARK_TEXT):
        txBox = slide.shapes.add_textbox(PptInches(left), PptInches(top), PptInches(width), PptInches(height))
        tf = txBox.text_frame
        tf.word_wrap = True
        for i, item in enumerate(items):
            if i == 0:
                p = tf.paragraphs[0]
            else:
                p = tf.add_paragraph()
            p.text = f"• {item}"
            p.font.size = PptPt(size)
            p.font.color.rgb = color
            p.space_after = PptPt(8)
        return tf

    def add_image(slide, path, left, top, width=None, height=None):
        if not path.exists():
            return
        kwargs = {}
        if width:
            kwargs["width"] = PptInches(width)
        if height:
            kwargs["height"] = PptInches(height)
        slide.shapes.add_picture(str(path), PptInches(left), PptInches(top), **kwargs)

    def slide_number_footer(slide, num, total):
        add_text(slide, 12.0, 7.0, 1.2, 0.4, f"{num}/{total}", size=10, color=LIGHT_GRAY, align=PP_ALIGN.RIGHT)

    TOTAL_SLIDES = 8

    # ── Slide 1: Title ──
    s = add_slide()
    add_text(s, 1.0, 1.5, 11.3, 1.2, TITLE, size=36, color=TEAL, bold=True)
    add_text(s, 1.0, 3.0, 11.3, 0.8, SUBTITLE, size=22, color=LIGHT_GRAY)
    add_text(s, 1.0, 4.5, 11.3, 0.6, "Multi-Modal AI Pipeline  |  v3 Final Results  |  LaBSE + CORAL Production Model", size=16, color=DARK_TEXT)
    slide_number_footer(s, 1, TOTAL_SLIDES)

    # ── Slide 2: Overall Design — Pipeline ──
    s = add_slide()
    add_text(s, 0.5, 0.3, 12.3, 0.7, "1. Overall Design — Two-Stage Pipeline", size=30, color=TEAL, bold=True)
    add_bullet_text(s, 0.5, 1.2, 5.5, 5.5, [
        "Stage 1: MPNet encodes text → 30 food-cluster soft probabilities (94.28% top-1)",
        "Stage 2: LaBSE hybrid encoding (sentence + max-pool) → 1,536-d",
        "Structured block: packaging (80) + category (120) + labels (20) + nutrition (7) + ingredient count = 228-d",
        "Fusion: 1,536 + 30 + 228 = 1,794 features",
        "MLP trunk (512→256) → CORAL ordinal (45%) + softmax (55%) blend → Grade A–E",
    ], size=15, color=DARK_TEXT)
    add_image(s, ARCH_IMG, 6.5, 1.2, width=6.3)
    slide_number_footer(s, 2, TOTAL_SLIDES)

    # ── Slide 3: LaBSE + CORAL Model Flow ──
    s = add_slide()
    add_text(s, 0.5, 0.3, 12.3, 0.7, "LaBSE + CORAL v3 — Production Model Architecture", size=28, color=TEAL, bold=True)
    flow_lines = [
        "PRODUCT",
        "   ├── TEXT → Sentence LaBSE → 768 values",
        "   └── INGREDIENTS → Per-ingredient LaBSE → Max-pool → 768 values",
        "           ↓",
        "   Concatenate → 1,536 embeddings",
        "           ↓",
        "   + 30 soft probabilities (Stage 1 food clusters)",
        "   + 228 structured features (packaging, nutrition, labels)",
        "           ↓",
        "   ~1,794 fused features",
        "           ↓",
        "   MLP (512 → 256 trunk)",
        "       ├── CORAL ordinal head (45%)",
        "       └── Softmax multiclass head (55%)",
        "           ↓",
        "   Final Eco-Score Grade (A – E)",
    ]
    tf = add_text(s, 0.8, 1.2, 5.5, 5.5, "\n".join(flow_lines), size=14, color=DARK_TEXT)
    tf.paragraphs[0].font.name = "Consolas"

    add_bullet_text(s, 7.0, 1.2, 5.8, 5.5, [
        "Salient-first reordering: high-impact ingredients (palm oil, beef) placed first",
        "Hybrid encoding: sentence overview + per-ingredient max-pool keeps worst-offender signal",
        "CORAL ordinal learning: respects A > B > C > D > E ordering",
        "Dual-head blend: ordinal structure (CORAL) + sharp discrimination (softmax)",
        "Same 228-d structured block as XGBoost for fair comparison",
        f"Input dim: 1,794 → final predictions across 5 grades",
    ], size=14, color=DARK_TEXT)
    slide_number_footer(s, 3, TOTAL_SLIDES)

    # ── Slide 4: Four Model Comparison Design ──
    s = add_slide()
    add_text(s, 0.5, 0.3, 12.3, 0.7, "Four-Model Ablation Design", size=30, color=TEAL, bold=True)
    add_text(s, 0.5, 1.0, 12.3, 0.5, "Same v3 dataset → isolate what each component contributes", size=16, color=LIGHT_GRAY)

    models_info = [
        ("XGBoost Baseline", "Text only (TF-IDF)", "No structured", "55.02%", "Isolate text-only"),
        ("XGBoost Enhanced", "TF-IDF + structured", "228-d block", "61.54%", "Best tree model"),
        ("TF-IDF + LogReg", "TF-IDF + structured", "228-d block", "59.22%", "Linear baseline"),
        ("LaBSE + CORAL ★", "LaBSE hybrid", "228-d block", "62.54%", "Production (best)"),
    ]

    y_start = 1.8
    col_w = 3.0
    for i, (name, text_in, struct, acc, role) in enumerate(models_info):
        x = 0.5 + i * (col_w + 0.25)
        box_color = EMERALD if "★" in name else PptRGB(0x1E, 0x29, 0x3B)
        shape = s.shapes.add_shape(1, PptInches(x), PptInches(y_start), PptInches(col_w), PptInches(4.2))  # 1 = rectangle
        shape.fill.solid()
        shape.fill.fore_color.rgb = box_color if "★" not in name else PptRGB(0x06, 0x4E, 0x3B)
        shape.line.color.rgb = TEAL if "★" in name else PptRGB(0x33, 0x44, 0x55)
        shape.line.width = PptPt(2) if "★" in name else PptPt(1)

        tf = shape.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = name
        p.font.size = PptPt(18)
        p.font.color.rgb = TEAL if "★" in name else WHITE
        p.font.bold = True
        p.space_after = PptPt(12)

        for label, val in [("Text:", text_in), ("Structured:", struct), ("Accuracy:", acc), ("Role:", role)]:
            pp = tf.add_paragraph()
            pp.text = f"{label} {val}"
            pp.font.size = PptPt(12)
            pp.font.color.rgb = DARK_TEXT
            pp.space_after = PptPt(6)

    add_text(s, 0.5, 6.3, 12.3, 0.6, "★ = Production model  |  All models share same Stage 1 food-cluster preprocessing", size=12, color=LIGHT_GRAY)
    slide_number_footer(s, 4, TOTAL_SLIDES)

    # ── Slide 5: Justification ──
    s = add_slide()
    add_text(s, 0.5, 0.3, 12.3, 0.7, "2. Justification for the Proposed System", size=30, color=AMBER, bold=True)
    add_bullet_text(s, 0.5, 1.2, 6.0, 6.0, [
        "Multi-modal fusion: text + structured signals together — same recipe in glass vs plastic gets different grades",
        f"Structured features add +{(v3['comparison']['XGBoost enhanced v3']['accuracy'] - v3['comparison']['XGBoost baseline v3']['accuracy'])*100:.1f} pp accuracy over text-only XGBoost",
        f"Two-stage design: Stage 1 food-type context ({pct(stage1['test_metrics']['top1_accuracy'])} accuracy) conditions Stage 2 predictions",
        "LaBSE: multilingual embeddings handle EU labels in French, German, English without separate dictionaries",
        "Hybrid encoding: salient-first + per-ingredient max-pool fixes long-ingredient dilution (+1.08 pp adj. accuracy)",
        f"CORAL ordinal learning: {pct(v3['best_adjacent_accuracy'])} predictions within one grade — respects A–E ordering",
        "Dual-head blend: CORAL (45%) for ordinal structure + softmax (55%) for sharp class confidence",
        "Ablation-backed: 4-model comparison proves each component's contribution",
    ], size=15, color=DARK_TEXT)
    slide_number_footer(s, 5, TOTAL_SLIDES)

    # ── Slide 6: Results Table + Chart ──
    s = add_slide()
    add_text(s, 0.5, 0.3, 12.3, 0.7, "3. Results — Final Model Comparison (v3 Test Set)", size=30, color=EMERALD, bold=True)

    labse_r = v3["comparison"]["LaBSE + CORAL v3"]
    xgb_e = v3["comparison"]["XGBoost enhanced v3"]
    tfidf_r = v3["comparison"]["TF-IDF + LogReg v3"]
    xgb_b = v3["comparison"]["XGBoost baseline v3"]

    table_data = [
        ["Model", "Exact Acc.", "Adjacent Acc.", "3-Tier Acc.", "Macro F1"],
        ["LaBSE + CORAL v3 ★", pct(labse_r["accuracy"]), pct(labse_r["adjacent_accuracy"]), pct(labse_r["tier3_accuracy"]), f"{labse_r['macro_f1']:.4f}"],
        ["XGBoost Enhanced v3", pct(xgb_e["accuracy"]), pct(xgb_e["adjacent_accuracy"]), pct(xgb_e["tier3_accuracy"]), f"{xgb_e['macro_f1']:.4f}"],
        ["TF-IDF + LogReg v3", pct(tfidf_r["accuracy"]), pct(tfidf_r["adjacent_accuracy"]), pct(tfidf_r["tier3_accuracy"]), f"{tfidf_r['macro_f1']:.4f}"],
        ["XGBoost Baseline v3", pct(xgb_b["accuracy"]), pct(xgb_b["adjacent_accuracy"]), pct(xgb_b["tier3_accuracy"]), f"{xgb_b['macro_f1']:.4f}"],
    ]

    tbl_shape = s.shapes.add_table(len(table_data), len(table_data[0]), PptInches(0.4), PptInches(1.2), PptInches(6.5), PptInches(2.8))
    tbl = tbl_shape.table
    for ri, row in enumerate(table_data):
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.text = val
            for p in cell.text_frame.paragraphs:
                p.font.size = PptPt(12)
                p.font.color.rgb = WHITE if ri == 0 else DARK_TEXT
                p.font.bold = ri == 0 or (ri == 1)
            if ri == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = PptRGB(0x0D, 0x6E, 0x6E)
            elif ri == 1:
                cell.fill.solid()
                cell.fill.fore_color.rgb = PptRGB(0x06, 0x4E, 0x3B)
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = PptRGB(0x1E, 0x29, 0x3B)

    add_image(s, PLOTS["model_comparison"], 7.2, 1.0, width=5.8)
    slide_number_footer(s, 6, TOTAL_SLIDES)

    # ── Slide 7: Per-Class + Confusion Matrix ──
    s = add_slide()
    add_text(s, 0.5, 0.3, 12.3, 0.7, "Production Model — Per-Class & Confusion Matrix", size=28, color=EMERALD, bold=True)
    add_image(s, PLOTS["per_class_f1"], 0.3, 1.2, width=6.2)
    add_image(s, PLOTS["cm_labse"], 6.8, 1.2, width=6.0)
    add_text(s, 0.3, 6.4, 6.2, 0.6, "Per-class F1 comparison across all 4 models", size=11, color=LIGHT_GRAY, align=PP_ALIGN.CENTER)
    add_text(s, 6.8, 6.4, 6.0, 0.6, f"Confusion matrix — {pct(labse_r['adjacent_accuracy'])} within ±1 grade", size=11, color=LIGHT_GRAY, align=PP_ALIGN.CENTER)
    slide_number_footer(s, 7, TOTAL_SLIDES)

    # ── Slide 8: Key Findings & Conclusion ──
    s = add_slide()
    add_text(s, 0.5, 0.3, 12.3, 0.7, "Key Findings & Conclusion", size=30, color=TEAL, bold=True)
    add_bullet_text(s, 0.5, 1.2, 6.0, 5.5, [
        f"✓ Best exact accuracy: {pct(labse_r['accuracy'])} (LaBSE + CORAL v3 hybrid)",
        f"✓ Best adjacent accuracy: {pct(labse_r['adjacent_accuracy'])} — near-perfect ±1 grade screening",
        f"✓ Stage 1 cluster accuracy: {pct(stage1['test_metrics']['top1_accuracy'])}",
        f"✓ Structured features: +{(xgb_e['accuracy'] - xgb_b['accuracy'])*100:.1f} pp gain (the single biggest improvement)",
        "✓ Hybrid LaBSE encoding: fixes long-ingredient dilution — novel contribution",
        "✓ CORAL ordinal learning: smooth, grade-consistent predictions",
    ], size=16, color=DARK_TEXT)
    add_bullet_text(s, 7.0, 1.2, 5.8, 3.5, [
        "Limitation: ~62.5% exact accuracy — inherent label noise in Eco-Score ground truth",
        "Limitation: proxy model, not full LCA replacement",
        "Future: cross-lingual expansion, richer packaging ontology, transformer fine-tuning",
    ], size=14, color=LIGHT_GRAY)

    add_text(s, 0.5, 6.2, 12.3, 0.8,
             "Conclusion: The multi-modal fusion of multilingual embeddings, structured metadata, food-type context, and ordinal-aware "
             "classification produces a practical, explainable Eco-Score prediction system — validated through rigorous 4-model ablation.",
             size=14, color=EMERALD, bold=True)
    slide_number_footer(s, 8, TOTAL_SLIDES)

    prs.save(str(PPT_OUT))
    print(f"✓ PowerPoint saved: {PPT_OUT}")


if __name__ == "__main__":
    build_doc()
    build_ppt()
    print("\n✅ Both files generated in review2/")
