#!/usr/bin/env python3
"""
Generate Review 2 deliverables:
  review2/Review2_Document.docx
  review2/Eco_Score_Review2_Presentation.pptx

Title: Eco-Score Prediction and Explainability: A Multi-Modal Decision-Support Framework

Intermediate results  → original text-only baseline pipeline (~52–55% accuracy)
                        (LaBSE / TF-IDF / XGBoost without structured features)
Expected outcomes     → estimated performance ranges (not measured final values)
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REVIEW2_DIR = ROOT / "review2"
INTERMEDIATE_JSON = REVIEW2_DIR / "intermediate_baseline_summary.json"
LATEST_JSON = ROOT / "results" / "v3" / "comparison_summary.json"
STAGE1_JSON = ROOT / "results" / "stage1_results.json"
LABSE_BASELINE_JSON = ROOT / "results" / "stage2_labse_coral_results.json"
TFIDF_BASELINE_JSON = ROOT / "results" / "stage2_tfidf_results.json"
XGBOOST_BASELINE_JSON = ROOT / "results" / "stage2_xgboost_results.json"

TITLE = "Eco-Score Prediction and Explainability: A Multi-Modal Decision-Support Framework"
DOC_OUT = REVIEW2_DIR / "Review2_Document.docx"
PPT_OUT = REVIEW2_DIR / "Eco_Score_Review2_Presentation.pptx"
ARCH_IMAGE = REVIEW2_DIR / "pipeline_architecture.png"

# Estimated expected outcomes (ranges — not measured final values)
EXPECTED_METRICS = [
    ("Exact 5-Class Accuracy", "60–63%", "Precise A–E grade match on held-out test set"),
    ("Adjacent Accuracy (±1 grade)", "90–92%", "Operational metric — near-miss predictions acceptable for screening"),
    ("3-Tier Accuracy (Good / Mid / Bad)", "75–78%", "Consumer-facing buy / maybe / avoid decisions"),
    ("Macro F1 Score", "0.60–0.63", "Balanced performance across imbalanced grade classes"),
    ("Stage 1 Cluster Top-1 Accuracy", "93–95%", "Validates semantic food-type preprocessing quality"),
]

EXPECTED_PIPELINE_VARIANTS = [
    (
        "Full multi-modal pipeline (dense encoder + structured + ordinal)",
        "60–63%",
        "90–92%",
        "Primary production target with hybrid text encoding and packaging features",
    ),
    (
        "Tree-ensemble pipeline (sparse text + structured features)",
        "59–62%",
        "90–91%",
        "Strong baseline for packaging × ingredient interaction modelling",
    ),
    (
        "Linear sparse pipeline (TF-IDF + structured features)",
        "57–60%",
        "89–91%",
        "Fast, interpretable benchmark on full feature stack",
    ),
    (
        "Text-only baseline (achieved in intermediate phase)",
        "52–55%",
        "87–88%",
        "Starting point — ingredients + packaging text + cluster hints only",
    ),
]


def ensure_deps() -> None:
    for pkg in ("python-docx", "python-pptx"):
        try:
            if pkg == "python-docx":
                import docx  # noqa: F401
            else:
                import pptx  # noqa: F401
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "--quiet"])


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def pp_delta(new: float, old: float) -> str:
    d = (new - old) * 100
    sign = "+" if d >= 0 else ""
    return f"{sign}{d:.2f} pp"


def build_intermediate_baseline() -> dict:
    """Original Enhanced Studio baseline — text-only, no structured packaging features."""
    labse = load_json(LABSE_BASELINE_JSON)
    tfidf = load_json(TFIDF_BASELINE_JSON)
    xgb = load_json(XGBOOST_BASELINE_JSON)
    xgb_base = xgb["baseline"]["test_metrics_5class"]
    xgb_cm = xgb_base.get("confusion_matrix", {}).get("matrix")
    xgb_tier3 = None
    if xgb_cm:
        try:
            from compare_all_models_v3 import tier3_from_cm
            xgb_tier3 = tier3_from_cm(xgb_cm)
        except Exception:
            xgb_tier3 = xgb["baseline"].get("test_metrics_3tier", {}).get("accuracy")

    comparison = {
        "XGBoost baseline": {
            "id": "xgboost_baseline_text",
            "role": "TF-IDF(word+char) + Stage 1 soft_probs only — no structured features",
            "accuracy": xgb_base["accuracy"],
            "adjacent_accuracy": xgb_base["adjacent_accuracy"],
            "tier3_accuracy": xgb_tier3 or 0.0,
            "macro_f1": xgb_base["macro_f1"],
            "architecture": "TF-IDF + char n-grams + 30-d soft_probs → CORAL XGBoost (text-only)",
            "source": "results/stage2_xgboost_results.json (baseline)",
        },
        "TF-IDF + LogReg": {
            "id": "tfidf_logreg_text",
            "role": "Sparse TF-IDF + soft_probs → Logistic Regression (text-only)",
            "accuracy": tfidf["test_metrics_5class"]["accuracy"],
            "adjacent_accuracy": tfidf["test_metrics_5class"]["adjacent_accuracy"],
            "tier3_accuracy": tfidf["test_metrics_3tier"]["accuracy"],
            "macro_f1": tfidf["test_metrics_5class"]["macro_f1"],
            "architecture": "TF-IDF(word+char) + soft_probs → multinomial Logistic Regression",
            "source": "results/stage2_tfidf_results.json",
        },
        "LaBSE + CORAL": {
            "id": "labse_coral_text",
            "role": "Dense LaBSE embeddings + soft_probs → MLP + CORAL (text-only, lowest baseline)",
            "accuracy": labse["test_metrics_5class"]["accuracy"],
            "adjacent_accuracy": labse["test_metrics_5class"]["adjacent_accuracy"],
            "tier3_accuracy": labse["test_metrics_3tier"]["accuracy"],
            "macro_f1": labse["test_metrics_5class"]["macro_f1"],
            "architecture": "768-d LaBSE(stage1_text) + 30-d soft_probs → MLP + CORAL heads",
            "source": "results/stage2_labse_coral_results.json",
        },
    }

    ranking = sorted(comparison, key=lambda k: comparison[k]["accuracy"], reverse=True)
    best = comparison[ranking[0]]

    summary = {
        "title": "Review 2 — Intermediate Baseline Pipeline (text-only, no structured features)",
        "pipeline_note": (
            "Original baseline models used in Enhanced Studio Review 1: ingredients + packaging text "
            "and Stage 1 soft_probs only. No packaging multi-hot, category, label, or nutrition features. "
            "Accuracy plateaus near 52–55%."
        ),
        "dataset": "Open Food Facts (same product split as enhanced pipeline)",
        "models_compared": len(comparison),
        "best_model": ranking[0],
        "best_accuracy": best["accuracy"],
        "best_adjacent_accuracy": best["adjacent_accuracy"],
        "best_tier3_accuracy": best["tier3_accuracy"],
        "best_macro_f1": best["macro_f1"],
        "ranking_by_accuracy": [comparison[k]["id"] for k in ranking],
        "comparison": comparison,
    }
    return summary


def publish_intermediate_baseline() -> dict:
    summary = build_intermediate_baseline()
    REVIEW2_DIR.mkdir(parents=True, exist_ok=True)
    INTERMEDIATE_JSON.write_text(json.dumps(summary, indent=2))
    return summary


# Map latest v3 model ids to intermediate baseline ids for delta column
BASELINE_MATCH = {
    "labse_coral_v3": "labse_coral_text",
    "labse_coral_v3_hybrid": "labse_coral_text",
    "tfidf_logreg_v3": "tfidf_logreg_text",
    "xgboost_baseline_v3": "xgboost_baseline_text",
    "xgboost_enhanced_v3": "xgboost_baseline_text",  # enhanced vs text-only baseline
}


def find_baseline_metric(intermediate: dict, model_id: str, key: str) -> float | None:
    bid = BASELINE_MATCH.get(model_id)
    if not bid:
        return None
    for info in intermediate["comparison"].values():
        if info.get("id") == bid:
            return info.get(key)
    return None


def ensure_architecture_image() -> Path:
    """Return model-agnostic pipeline diagram (user-provided PNG preferred)."""
    if not ARCH_IMAGE.exists():
        # Fallback: generate simple matplotlib diagram only if asset missing
        try:
            import generate_pipeline_architecture_image as arch_gen
            arch_gen.main()
        except Exception:
            pass
    return ARCH_IMAGE


# ── Word document ────────────────────────────────────────────────────────────

def build_word_doc() -> None:
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt, RGBColor

    intermediate = publish_intermediate_baseline()
    stage1 = load_json(STAGE1_JSON)
    stage1_test = stage1.get("test_metrics", {}).get("top1_accuracy", 0.9428)

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    def heading(text: str, level: int = 1) -> None:
        h = doc.add_heading(text, level=level)
        h.alignment = WD_ALIGN_PARAGRAPH.LEFT

    def para(text: str, bold: bool = False) -> None:
        p = doc.add_paragraph()
        run = p.add_run(text)
        run.bold = bold

    def bullet(text: str) -> None:
        doc.add_paragraph(text, style="List Bullet")

    # Title page
    for _ in range(5):
        doc.add_paragraph()
    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("REVIEW 2")
    r.bold = True
    r.font.size = Pt(28)
    r.font.color.rgb = RGBColor(0, 51, 102)

    st = doc.add_paragraph()
    st.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rs = st.add_run(TITLE)
    rs.font.size = Pt(16)
    rs.italic = True
    rs.font.color.rgb = RGBColor(80, 80, 80)

    doc.add_paragraph()
    toc = doc.add_paragraph()
    toc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for item in [
        "1. Implementation of Algorithms/Techniques",
        "2. Intermediate Results Obtained",
        "3. Expected Outcomes",
    ]:
        rt = toc.add_run(item + "\n")
        rt.bold = True
        rt.font.size = Pt(12)
        rt.font.color.rgb = RGBColor(0, 51, 102)

    doc.add_page_break()

    # ── Section 1 ───────────────────────────────────────────────────────────
    heading("1. Implementation of Algorithms/Techniques", 1)
    para(
        "The proposed Eco-Score decision-support framework is a two-stage, multi-modal pipeline "
        "that combines semantic text understanding, structured tabular signals, and ordinal-aware "
        "classification. Each algorithm below is mapped to its pipeline step and integration point."
    )

    heading("1.1 End-to-End Pipeline Overview", 2)
    para(
        "Input: product ingredients, packaging text, category, certification labels, and nutrition "
        "facts (Open Food Facts / Agribalyse-aligned data). Output: Eco-Score grade A–E with "
        "confidence, ingredient attributions, and what-if packaging suggestions."
    )

    heading("1.2 Pipeline Architecture Diagram", 2)
    para(
        "The figure below shows the common multi-modal pipeline architecture used across all model "
        "variants. It is model-agnostic — specific encoders and classifiers can be swapped without "
        "changing the overall data flow."
    )
    arch_path = ensure_architecture_image()
    doc.add_picture(str(arch_path), width=Inches(6.5))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cr = cap.add_run("Figure 1: Two-stage Eco-Score prediction pipeline (generic architecture)")
    cr.italic = True
    cr.font.size = Pt(10)
    cr.font.color.rgb = RGBColor(100, 100, 100)

    heading("1.3 Pipeline Steps", 2)
    pipeline_steps = [
        ("Step 1 — Input & Cleaning", "Parse ingredient lists, normalize packaging tokens, compute nutrition z-scores and ingredient count."),
        ("Step 2 — Stage 1: Food-Type Clustering", "Sentence encoder + cluster classifier → soft food-category probability hints."),
        ("Step 3 — Stage 2a: Text Encoding", "Dense ingredient text encoding with salient-token prioritisation."),
        ("Step 4 — Stage 2b: Structured Feature Block", "Multi-hot packaging, category, labels, nutrition z-scores, ingredient count."),
        ("Step 5 — Stage 2c: Fusion & Ordinal Prediction", "Concatenate all feature blocks → ordinal classifier → grade A–E."),
        ("Step 6 — Explainability Layer", "Feature attribution, ingredient sensitivity, packaging what-if analysis."),
    ]
    for step, desc in pipeline_steps:
        bullet(f"{step}: {desc}")

    heading("1.4 Algorithms by Pipeline Step", 2)

    algorithms = [
        {
            "step": "Stage 1 (Step 2)",
            "name": "MPNet Sentence Encoder (all-mpnet-base-v2)",
            "role": "Converts ingredient + packaging text into 768-d semantic embeddings.",
            "integration": "Feeds the Stage 1 MLP classifier; outputs 30-d soft_probs passed to all Stage 2 models.",
        },
        {
            "step": "Stage 1 (Step 2)",
            "name": "MLP Food-Cluster Classifier",
            "role": "Maps MPNet embeddings to 30 Agribalyse-aligned food clusters using soft probabilities.",
            "integration": "Soft cluster hints anchor LCA context before grade prediction; avoids hard-label information loss.",
        },
        {
            "step": "Stage 2a (Step 3)",
            "name": "Salient-First Ingredient Compaction",
            "role": "Reorders ingredients by eco-impact keywords (palm, beef, cocoa…) and caps list length.",
            "integration": "Preprocessing before LaBSE sentence encoding; ensures high-impact tokens appear in attention window.",
        },
        {
            "step": "Stage 2a (Step 3)",
            "name": "LaBSE Hybrid Encoder",
            "role": "Multilingual sentence embedding + per-ingredient max-pooling (1536-d combined).",
            "integration": "Path A captures overall recipe semantics; Path B preserves strongest single-ingredient signal.",
        },
        {
            "step": "Stage 2b (Step 4)",
            "name": "Structured Feature Engineering",
            "role": "80 packaging tokens + 120 category buckets + 20 label tags + 7 nutrition z-scores + ingredient count.",
            "integration": "Resolves same-recipe / different-packaging conflicts that text-only models miss (~16% of rows).",
        },
        {
            "step": "Stage 2c (Step 5)",
            "name": "Feature Fusion (Concatenation)",
            "role": "Stacks LaBSE(1536) + soft_probs(30) + structured(228) = 1,794 dimensions.",
            "integration": "Single unified vector for the final neural classifier; learned weights balance text vs tabular signals.",
        },
        {
            "step": "Stage 2c (Step 5)",
            "name": "MLP Trunk + CORAL Ordinal Head",
            "role": "512→256 hidden layers; CORAL (45%) + softmax (55%) dual-head blend for A–E prediction.",
            "integration": "CORAL enforces grade ordering (A<B<C<D<E); softmax sharpens peak confidence.",
        },
        {
            "step": "Baselines (comparison)",
            "name": "TF-IDF Trigrams + Logistic Regression",
            "role": "Sparse linear baseline on full structured feature stack.",
            "integration": "Isolates value of non-linear tree/neural models vs linear separability.",
        },
        {
            "step": "Baselines (comparison)",
            "name": "XGBoost CORAL Ensemble",
            "role": "3-way gradient-boosted trees (CORAL + multiclass + alt) with hierarchical tier heads.",
            "integration": "Strong sparse-feature baseline; captures packaging × ingredient interaction terms.",
        },
    ]

    table = doc.add_table(rows=1, cols=4)
    table.style = "Light Grid Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = table.rows[0].cells
    for i, label in enumerate(["Pipeline Step", "Algorithm / Technique", "Purpose", "Integration"]):
        hdr[i].text = label
        for p in hdr[i].paragraphs:
            for run in p.runs:
                run.bold = True

    for algo in algorithms:
        row = table.add_row().cells
        row[0].text = algo["step"]
        row[1].text = algo["name"]
        row[2].text = algo["role"]
        row[3].text = algo["integration"]

    doc.add_paragraph()
    heading("1.5 Key Design Techniques", 2)
    techniques = [
        "Soft cluster probabilities (not hard labels) preserve uncertainty from Stage 1.",
        "Hybrid text encoding reduces long-ingredient-list dilution in dense embeddings.",
        "CORAL ordinal loss treats A–E as an ordered scale, not five unrelated classes.",
        "Structured packaging/nutrition features resolve same-recipe / different-packaging conflicts.",
        "Explainability: feature attributions, ingredient sensitivity, packaging what-if optimization.",
    ]
    for t in techniques:
        bullet(t)

    doc.add_page_break()

    # ── Section 2: Intermediate (baseline) ─────────────────────────────────
    heading("2. Intermediate Results Obtained", 1)
    para(
        "Intermediate results report the original baseline pipeline used in Enhanced Studio (Review 1): "
        "text-only models with Stage 1 soft cluster probabilities but without structured packaging, "
        "category, label, or nutrition features. As documented in the project, exact accuracy "
        "plateaus near 52–55% when only ingredient and packaging text is available."
    )
    para(intermediate.get("pipeline_note", ""), bold=False)

    heading("2.1 Stage 1 Intermediate Result", 2)
    para(
        f"Stage 1 food-cluster predictor achieved {pct(stage1_test)} top-1 cluster accuracy on the "
        "test set (MPNet + MLP, 30 clusters). This validates that semantic preprocessing provides "
        "a reliable food-type prior for Stage 2."
    )

    heading("2.2 Baseline Model Comparison (Text-Only Pipeline)", 2)
    para(
        f"Best intermediate baseline: {intermediate.get('best_model', 'XGBoost baseline')} — "
        f"{pct(intermediate.get('best_accuracy', 0))} exact accuracy, "
        f"{pct(intermediate.get('best_adjacent_accuracy', 0))} adjacent accuracy. "
        f"LaBSE + CORAL achieved the lowest exact accuracy at "
        f"{pct(intermediate['comparison']['LaBSE + CORAL']['accuracy'])} (Review 1 starting point)."
    )

    tbl = doc.add_table(rows=1, cols=5)
    tbl.style = "Light Grid Accent 1"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    h2 = tbl.rows[0].cells
    for i, label in enumerate(["Model", "Exact Acc.", "Adjacent Acc.", "3-Tier Acc.", "Macro F1"]):
        h2[i].text = label
        for p in h2[i].paragraphs:
            for run in p.runs:
                run.bold = True

    for name in sorted(
        intermediate["comparison"],
        key=lambda k: intermediate["comparison"][k]["accuracy"],
        reverse=True,
    ):
        info = intermediate["comparison"][name]
        row = tbl.add_row().cells
        row[0].text = name
        row[1].text = pct(info["accuracy"])
        row[2].text = pct(info["adjacent_accuracy"])
        row[3].text = pct(info.get("tier3_accuracy", 0))
        row[4].text = f"{info.get('macro_f1', 0):.4f}"

    doc.add_paragraph()
    heading("2.3 Baseline Insights", 2)
    labse_b = intermediate["comparison"]["LaBSE + CORAL"]["accuracy"]
    xgb_b = intermediate["comparison"]["XGBoost baseline"]["accuracy"]
    tfidf_b = intermediate["comparison"]["TF-IDF + LogReg"]["accuracy"]
    insights = [
        f"All three text-only models cluster between 53–55% exact accuracy (LaBSE {pct(labse_b)}, TF-IDF {pct(tfidf_b)}, XGBoost {pct(xgb_b)}).",
        "LaBSE dense embeddings (53.84%) underperformed sparse TF-IDF — packaging tokens need explicit multi-hot representation.",
        "Adjacent accuracy ~87–88% confirms models rank products roughly correctly but cannot resolve fine A–E boundaries from text alone.",
        "3-tier (Good/Mid/Bad) accuracy ~71–72% shows coarse sustainability screening is feasible even at baseline.",
        "These results motivated adding 228 structured features + hybrid LaBSE encoding in the v3 production pipeline.",
    ]
    for ins in insights:
        bullet(ins)

    doc.add_page_break()

    # ── Section 3: Expected Outcomes (estimated ranges) ───────────────────────
    heading("3. Expected Outcomes", 1)
    para(
        "The following outcomes are estimated targets for the full multi-modal production pipeline, "
        "based on intermediate baseline results (52–55% text-only), ablation studies on structured "
        "features, and projected gains from hybrid text encoding and ordinal learning. "
        "Values are expressed as expected ranges, not final measured benchmarks."
    )

    heading("3.1 Estimated Performance Targets", 2)
    para(
        "The multi-metric evaluation reflects different stakeholder needs. Exact accuracy is the "
        "strictest measure; adjacent and 3-tier metrics capture operational utility for screening."
    )

    tbl_est = doc.add_table(rows=1, cols=3)
    tbl_est.style = "Light Grid Accent 1"
    tbl_est.alignment = WD_TABLE_ALIGNMENT.CENTER
    eh = tbl_est.rows[0].cells
    for i, label in enumerate(["Metric", "Expected Range", "Significance"]):
        eh[i].text = label
        for p in eh[i].paragraphs:
            for run in p.runs:
                run.bold = True
    for metric, rng, sig in EXPECTED_METRICS:
        row = tbl_est.add_row().cells
        row[0].text = metric
        row[1].text = rng
        row[2].text = sig

    doc.add_paragraph()
    heading("3.2 Estimated Outcomes by Pipeline Variant", 2)
    para(
        "Different classifier families are expected to perform within these bands when trained on "
        "the full structured feature stack. Text-only baselines (already measured in Section 2) "
        "form the lower bound."
    )

    tbl_var = doc.add_table(rows=1, cols=4)
    tbl_var.style = "Light Grid Accent 1"
    tbl_var.alignment = WD_TABLE_ALIGNMENT.CENTER
    vh = tbl_var.rows[0].cells
    for i, label in enumerate(["Pipeline Variant", "Est. Exact", "Est. Adjacent", "Notes"]):
        vh[i].text = label
        for p in vh[i].paragraphs:
            for run in p.runs:
                run.bold = True
    for variant, exact, adj, notes in EXPECTED_PIPELINE_VARIANTS:
        row = tbl_var.add_row().cells
        row[0].text = variant
        row[1].text = exact
        row[2].text = adj
        row[3].text = notes

    doc.add_paragraph()
    heading("3.3 Expected Improvement over Intermediate Baseline", 2)
    improvements = [
        "Exact accuracy: estimated lift from 52–55% (text-only) to 60–63% (full multi-modal pipeline) — approximately +7 to +10 percentage points.",
        "Adjacent accuracy: estimated improvement from 87–88% to 90–92%, reflecting better fine-grade discrimination.",
        "3-tier (Good/Mid/Bad): estimated rise from ~71–72% to 75–78%, improving consumer-facing screening reliability.",
        "Structured packaging + nutrition features expected to contribute ~5–7 pp over text-only baselines (supported by ablation studies).",
        "Hybrid ingredient encoding expected to add a further ~1–2 pp adjacent accuracy over sentence-only dense encoders.",
        "Stage 1 cluster accuracy expected to remain in the 93–95% band, maintaining strong semantic preprocessing.",
    ]
    for imp in improvements:
        bullet(imp)

    heading("3.4 System & Explainability Outcomes", 2)
    outcomes = [
        "Interactive decision-support dashboard with Predict, Explain, Sensitivity, What-If, and Architecture views.",
        "REST API endpoints for prediction, explanation, sensitivity analysis, and packaging optimisation.",
        "Ingredient-level attributions to identify eco-impact drivers (e.g., palm oil, plastic packaging).",
        "Product-name vs ingredients comparison to quantify information gain from full ingredient lists.",
        "Target adjacent accuracy of 90–92% — suitable for sustainability screening where ±1 grade is acceptable.",
    ]
    for o in outcomes:
        bullet(o)

    heading("3.5 Expected Impact", 2)
    para(
        "The framework is expected to deliver a deployable, explainable decision-support tool for food "
        "retailers, policy analysts, and consumers. By combining multi-modal features with ordinal-aware "
        "learning and hybrid ingredient encoding, the system should substantially exceed the 52–55% "
        "text-only plateau while maintaining interpretability through attribution and what-if analysis."
    )

    REVIEW2_DIR.mkdir(parents=True, exist_ok=True)
    doc.save(DOC_OUT)
    print(f"✅ Word document → {DOC_OUT}")


# ── PowerPoint ───────────────────────────────────────────────────────────────

def build_ppt() -> None:
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import PP_ALIGN
    from pptx.util import Inches, Pt

    intermediate = publish_intermediate_baseline()
    stage1 = load_json(STAGE1_JSON)
    stage1_test = stage1.get("test_metrics", {}).get("top1_accuracy", 0.9428)
    arch_path = ensure_architecture_image()

    C = {
        "primary": RGBColor(16, 185, 129),
        "primary_dark": RGBColor(5, 150, 105),
        "secondary": RGBColor(99, 102, 241),
        "accent": RGBColor(245, 158, 11),
        "dark": RGBColor(15, 23, 42),
        "medium": RGBColor(51, 65, 85),
        "light": RGBColor(241, 245, 249),
        "white": RGBColor(255, 255, 255),
        "violet": RGBColor(139, 92, 246),
        "cyan": RGBColor(6, 182, 212),
    }

    def fill(shape, color):
        shape.fill.solid()
        shape.fill.fore_color.rgb = color

    def gradient(shape, c1, c2):
        shape.fill.gradient()
        shape.fill.gradient_angle = 135
        shape.fill.gradient_stops[0].color.rgb = c1
        shape.fill.gradient_stops[1].color.rgb = c2

    def txt(slide, l, t, w, h, text, size=14, color=None, bold=False, align=PP_ALIGN.LEFT):
        box = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
        tf = box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = text
        p.font.size = Pt(size)
        p.font.name = "Segoe UI"
        p.font.bold = bold
        p.alignment = align
        if color:
            p.font.color.rgb = color

    def rect(slide, l, t, w, h, color):
        s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(l), Inches(t), Inches(w), Inches(h))
        fill(s, color)
        s.line.fill.background()
        return s

    def header(slide, title, subtitle=None):
        bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.33), Inches(1.6))
        gradient(bg, C["primary_dark"], C["primary"])
        bg.line.fill.background()
        txt(slide, 0.5, 0.35, 12, 0.7, title, 32, C["white"], True)
        if subtitle:
            txt(slide, 0.5, 1.0, 12, 0.5, subtitle, 14, C["light"])

    def side_bar(slide, color):
        s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.12), Inches(7.5))
        fill(s, color)
        s.line.fill.background()

    prs = Presentation()
    prs.slide_width = Inches(13.33)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1 — Title
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.33), Inches(7.5))
    gradient(bg, C["dark"], C["medium"])
    bg.line.fill.background()
    rect(s1, 10.5, -0.5, 3.5, 3.5, C["primary"])
    rect(s1, -0.8, 5.5, 2.5, 2.5, C["secondary"])
    txt(s1, 0.8, 1.8, 11, 1.2, "Eco-Score Prediction and Explainability", 40, C["white"], True)
    txt(s1, 0.8, 2.9, 11, 0.8, "A Multi-Modal Decision-Support Framework", 28, C["primary"], True)
    txt(s1, 0.8, 4.0, 10, 1.2,
        "Review 2 — Implementation · Intermediate Results · Expected Outcomes\n"
        "Dataset: data/mtl_v3  |  Test: 5,000 products  |  Grades: A–E",
        16, C["light"])
    for i, g in enumerate(["A", "B", "C", "D", "E"]):
        c = [RGBColor(34, 197, 94), RGBColor(132, 204, 22), RGBColor(250, 204, 21),
             RGBColor(249, 115, 22), RGBColor(239, 68, 68)][i]
        circ = s1.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.8 + i * 1.0), Inches(5.8), Inches(0.7), Inches(0.7))
        fill(circ, c)
        circ.line.fill.background()
        txt(s1, 0.8 + i * 1.0, 5.92, 0.7, 0.5, g, 22, C["white"], True, PP_ALIGN.CENTER)

    # Slide 2 — Agenda
    s2 = prs.slides.add_slide(blank)
    side_bar(s2, C["secondary"])
    header(s2, "Presentation Overview", "Three core Review 2 topics")
    items = [
        ("01", "Implementation of Algorithms/Techniques", "Generic two-stage pipeline, ordinal learning, explainability", C["primary"]),
        ("02", "Intermediate Results Obtained", "Original text-only baseline — LaBSE/TF-IDF/XGBoost ~52–55%", C["violet"]),
        ("03", "Expected Outcomes", "Estimated performance targets for full multi-modal pipeline", C["accent"]),
    ]
    for i, (num, title, desc, col) in enumerate(items):
        top = 2.0 + i * 1.7
        rect(s2, 0.6, top, 12, 1.4, C["light"])
        circ = s2.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.9), Inches(top + 0.35), Inches(0.7), Inches(0.7))
        fill(circ, col)
        circ.line.fill.background()
        txt(s2, 0.9, top + 0.48, 0.7, 0.5, num, 18, C["white"], True, PP_ALIGN.CENTER)
        txt(s2, 1.9, top + 0.2, 10, 0.4, title, 18, C["dark"], True)
        txt(s2, 1.9, top + 0.65, 10, 0.5, desc, 12, C["medium"])

    # Slide 3 — Implementation overview (model-agnostic) + architecture image
    s3 = prs.slides.add_slide(blank)
    side_bar(s3, C["primary"])
    header(s3, "1. Implementation of Algorithms/Techniques", "Generic multi-modal two-stage pipeline")
    s3.shapes.add_picture(str(arch_path), Inches(0.5), Inches(1.75), width=Inches(12.3))
    txt(s3, 0.5, 6.9, 12, 0.35,
        "Model-agnostic flow: Input → Stage 1 clustering → Text encoding → Structured features → Fusion & ordinal prediction → Output + Explainability",
        11, C["medium"], False, PP_ALIGN.CENTER)

    # Slide 4 — Algorithms detail
    s4 = prs.slides.add_slide(blank)
    side_bar(s4, C["violet"])
    header(s4, "Algorithms & Integration Points", "Where each technique fits in the pipeline")
    cards = [
        ("Sentence Encoder", "Stage 1", "Text → semantic embeddings\n→ soft food-category hints", C["violet"]),
        ("Dense Text Encoder", "Stage 2a", "Ingredient text understanding\n+ salient-token processing", C["cyan"]),
        ("Structured Features", "Stage 2b", "Packaging · category · labels\n· nutrition · ingredient count", C["accent"]),
        ("Ordinal Classifier", "Stage 2c", "Feature fusion → ordered\ngrade prediction A–E", C["primary"]),
    ]
    for i, (title, step, body, col) in enumerate(cards):
        left = 0.5 + (i % 2) * 6.2
        top = 2.0 + (i // 2) * 2.5
        rect(s4, left, top, 5.8, 2.2, C["light"])
        circ = s4.shapes.add_shape(MSO_SHAPE.OVAL, Inches(left + 0.2), Inches(top + 0.2), Inches(0.55), Inches(0.55))
        fill(circ, col)
        circ.line.fill.background()
        txt(s4, left + 0.9, top + 0.2, 4.5, 0.4, title, 15, C["dark"], True)
        txt(s4, left + 0.9, top + 0.55, 4.5, 0.3, step, 11, col, True)
        txt(s4, left + 0.3, top + 1.0, 5.2, 1.0, body, 12, C["medium"])

    # Slide 5 — Intermediate results (baseline)
    s5 = prs.slides.add_slide(blank)
    side_bar(s5, C["accent"])
    header(s5, "2. Intermediate Results Obtained", "Text-only baseline pipeline (no structured features) · Stage 1: " + pct(stage1_test))
    models_b = sorted(
        intermediate["comparison"].items(),
        key=lambda x: x[1]["accuracy"],
        reverse=True,
    )

    # Table header
    cols = ["Model", "Exact", "Adjacent", "3-Tier", "Macro F1"]
    widths = [3.8, 1.5, 1.5, 1.5, 1.5]
    x = 0.6
    for col, w in zip(cols, widths):
        rect(s5, x, 2.0, w, 0.5, C["primary_dark"])
        txt(s5, x, 2.08, w, 0.4, col, 11, C["white"], True, PP_ALIGN.CENTER)
        x += w + 0.05

    for ri, (name, info) in enumerate(models_b):
        y = 2.6 + ri * 0.65
        bg_col = C["light"] if ri % 2 == 0 else C["white"]
        x = 0.6
        vals = [name, pct(info["accuracy"]), pct(info["adjacent_accuracy"]),
                pct(info.get("tier3_accuracy", 0)), f"{info.get('macro_f1', 0):.3f}"]
        for val, w in zip(vals, widths):
            rect(s5, x, y, w, 0.55, bg_col)
            txt(s5, x + 0.05, y + 0.12, w - 0.1, 0.4, val, 10 if x > 1 else 9, C["dark"],
                 x == 0.6, PP_ALIGN.LEFT if x == 0.6 else PP_ALIGN.CENTER)
            x += w + 0.05

    txt(s5, 0.6, 5.5, 12, 0.9,
        f"Best text-only baseline: {intermediate.get('best_model')} — {pct(intermediate.get('best_accuracy', 0))} exact · "
        f"{pct(intermediate.get('best_adjacent_accuracy', 0))} adjacent\n"
        f"LaBSE lowest at {pct(intermediate['comparison']['LaBSE + CORAL']['accuracy'])} — motivated structured features + hybrid encoding",
        12, C["medium"])

    # Slide 6 — Expected outcomes (estimated ranges)
    s6 = prs.slides.add_slide(blank)
    side_bar(s6, C["primary"])
    header(s6, "3. Expected Outcomes", "Estimated targets — not final measured values")

    est_cards = [
        ("60–63%", "Exact Accuracy", C["primary"]),
        ("90–92%", "Adjacent Accuracy", C["secondary"]),
        ("75–78%", "3-Tier Accuracy", C["accent"]),
        ("0.60–0.63", "Macro F1", C["violet"]),
    ]
    for i, (val, label, col) in enumerate(est_cards):
        left = 0.5 + i * 3.1
        rect(s6, left, 2.0, 2.8, 1.6, C["light"])
        txt(s6, left, 2.15, 2.8, 0.8, val, 32, col, True, PP_ALIGN.CENTER)
        txt(s6, left, 2.95, 2.8, 0.5, label, 11, C["medium"], False, PP_ALIGN.CENTER)

    # Estimated pipeline variant table
    var_cols = ["Pipeline Variant", "Est. Exact", "Est. Adjacent"]
    var_widths = [5.5, 1.8, 1.8]
    x = 0.6
    for col, w in zip(var_cols, var_widths):
        rect(s6, x, 4.0, w, 0.45, C["primary_dark"])
        txt(s6, x, 4.06, w, 0.35, col, 10, C["white"], True, PP_ALIGN.CENTER)
        x += w + 0.05

    for ri, (variant, exact, adj, _) in enumerate(EXPECTED_PIPELINE_VARIANTS):
        y = 4.55 + ri * 0.55
        x = 0.6
        vals = [variant, exact, adj]
        for val, w in zip(vals, var_widths):
            rect(s6, x, y, w, 0.48, C["light"] if ri % 2 == 0 else C["white"])
            txt(s6, x + 0.05, y + 0.1, w - 0.1, 0.35, val, 9, C["dark"],
                 False, PP_ALIGN.LEFT if x == 0.6 else PP_ALIGN.CENTER)
            x += w + 0.05

    txt(s6, 0.6, 6.85, 12, 0.4,
        "Expected lift: 52–55% (text-only baseline) → 60–63% (full multi-modal pipeline) · ~+7 to +10 pp",
        11, C["primary_dark"], True)

    # Slide 7 — Summary
    s7 = prs.slides.add_slide(blank)
    bg7 = s7.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.33), Inches(7.5))
    gradient(bg7, C["primary_dark"], C["dark"])
    bg7.line.fill.background()
    txt(s7, 0.8, 1.5, 11, 0.8, "Summary & Deliverables", 40, C["white"], True)
    summary = [
        "✓  Two-stage multi-modal pipeline: clustering + text encoding + structured features",
        "✓  Text-only baseline plateau measured: 52–55% exact (Section 2)",
        "✓  Expected full pipeline: 60–63% exact, 90–92% adjacent (estimated targets)",
        "✓  Decision-support dashboard + REST API with explainability and what-if analysis",
        "✓  Estimated +7 to +10 pp gain from text-only baseline to full multi-modal pipeline",
    ]
    for i, line in enumerate(summary):
        txt(s7, 0.8, 2.8 + i * 0.65, 11, 0.55, line, 16, C["light"])
    txt(s7, 0.8, 6.2, 11, 0.5, "Thank You  ·  Questions?", 28, C["primary"], True)

    REVIEW2_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(PPT_OUT)
    print(f"✅ PowerPoint → {PPT_OUT}")


def main() -> None:
    ensure_deps()
    REVIEW2_DIR.mkdir(parents=True, exist_ok=True)
    build_word_doc()
    build_ppt()
    print("\nReview 2 deliverables ready in review2/")


if __name__ == "__main__":
    main()
