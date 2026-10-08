#!/usr/bin/env python3
"""
Generate an IEEE-format research paper (Word document):

  review2/IEEE_Paper_EcoScore.docx

Title: Eco-Score Prediction and Explainability:
       A Multi-Modal Decision-Support Framework

Layout follows the IEEE conference template conventions:
  - US Letter, 0.75" side margins
  - Single-column title/author block, two-column body
  - Times New Roman: 24pt title, 10pt body, 9pt bold abstract, 8pt captions
  - Roman-numeral small-caps section headings, italic subsection headings
  - Numbered references in IEEE style

All prose is written originally for this project to keep textual overlap low.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REVIEW2 = ROOT / "review2"
OUT = REVIEW2 / "IEEE_Paper_EcoScore.docx"

FIG_ARCH = REVIEW2 / "pipeline_architecture.png"
FIG_COMPARE = ROOT / "plots" / "v3" / "model_comparison.png"
FIG_F1 = ROOT / "plots" / "v3" / "per_class_f1_comparison.png"
FIG_CM = ROOT / "plots" / "v3" / "confusion_matrix_labse_coral_v3.png"
FIG_APP = REVIEW2 / "prediction_screenshot.png"

TITLE = ("Eco-Score Prediction and Explainability: "
         "A Multi-Modal Decision-Support Framework")


def ensure_deps():
    try:
        import docx  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install",
                               "python-docx", "--quiet"])


def main():
    ensure_deps()
    from docx import Document
    from docx.enum.section import WD_SECTION
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()

    # ── Page geometry (IEEE letter) ─────────────────────────────────────────
    sec0 = doc.sections[0]
    sec0.page_width = Inches(8.5)
    sec0.page_height = Inches(11)
    sec0.left_margin = Inches(0.75)
    sec0.right_margin = Inches(0.75)
    sec0.top_margin = Inches(0.75)
    sec0.bottom_margin = Inches(1.0)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10)
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.line_spacing = 1.0

    def set_columns(section, num, space_twips=360):
        cols = section._sectPr.xpath("./w:cols")[0]
        cols.set(qn("w:num"), str(num))
        cols.set(qn("w:space"), str(space_twips))

    # ── low-level helpers ────────────────────────────────────────────────────
    def para(text="", size=10, bold=False, italic=False, align=None,
             indent=True, space_after=0, name="Times New Roman"):
        p = doc.add_paragraph()
        if align is not None:
            p.alignment = align
        else:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if indent:
            p.paragraph_format.first_line_indent = Inches(0.2)
        p.paragraph_format.space_after = Pt(space_after)
        r = p.add_run(text)
        r.font.name = name
        r.font.size = Pt(size)
        r.bold = bold
        r.italic = italic
        return p, r

    roman = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
    sec_counter = {"n": 0}

    def section_heading(text):
        sec_counter["n"] += 1
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(f"{roman[sec_counter['n'] - 1]}. {text}")
        r.font.name = "Times New Roman"
        r.font.size = Pt(10)
        r.font.small_caps = True

    sub_counter = {"n": 0, "sec": 0}

    def subsection_heading(text):
        if sub_counter["sec"] != sec_counter["n"]:
            sub_counter["sec"] = sec_counter["n"]
            sub_counter["n"] = 0
        sub_counter["n"] += 1
        letter = chr(ord("A") + sub_counter["n"] - 1)
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(f"{letter}. {text}")
        r.font.name = "Times New Roman"
        r.font.size = Pt(10)
        r.italic = True

    fig_counter = {"n": 0}

    def figure(path, caption, width=Inches(3.3)):
        if not Path(path).exists():
            return
        fig_counter["n"] += 1
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        run = p.add_run()
        run.add_picture(str(path), width=width)
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_after = Pt(6)
        r = cap.add_run(f"Fig. {fig_counter['n']}.  {caption}")
        r.font.name = "Times New Roman"
        r.font.size = Pt(8)

    tab_counter = {"n": 0}
    romans_tab = ["I", "II", "III", "IV", "V", "VI"]

    def table(title, headers, rows, col_widths=None):
        tab_counter["n"] += 1
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_before = Pt(6)
        cap.paragraph_format.space_after = Pt(2)
        r = cap.add_run(f"TABLE {romans_tab[tab_counter['n'] - 1]}\n")
        r.font.name = "Times New Roman"
        r.font.size = Pt(8)
        r2 = cap.add_run(title.upper())
        r2.font.name = "Times New Roman"
        r2.font.size = Pt(8)
        tbl = doc.add_table(rows=1, cols=len(headers))
        tbl.style = "Table Grid"
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        hdr = tbl.rows[0].cells
        for i, h in enumerate(headers):
            hdr[i].text = ""
            p = hdr[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(h)
            run.font.name = "Times New Roman"
            run.font.size = Pt(8)
            run.bold = True
        for row in rows:
            cells = tbl.add_row().cells
            for i, val in enumerate(row):
                cells[i].text = ""
                p = cells[i].paragraphs[0]
                p.alignment = (WD_ALIGN_PARAGRAPH.LEFT if i == 0
                               else WD_ALIGN_PARAGRAPH.CENTER)
                run = p.add_run(str(val))
                run.font.name = "Times New Roman"
                run.font.size = Pt(8)
        sp = doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(4)

    # ═════════════════════════════════════════════════════════════════════════
    # TITLE BLOCK (single column)
    # ═════════════════════════════════════════════════════════════════════════
    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_before = Pt(12)
    tp.paragraph_format.space_after = Pt(12)
    tr = tp.add_run(TITLE)
    tr.font.name = "Times New Roman"
    tr.font.size = Pt(22)

    ap = doc.add_paragraph()
    ap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ap.paragraph_format.space_after = Pt(14)
    ar = ap.add_run("First Author\u2020, Second Author\u2020\n"
                    "\u2020Department of Computer Science and Engineering, "
                    "University Name, City, Country\n"
                    "{first.author, second.author}@university.edu")
    ar.font.name = "Times New Roman"
    ar.font.size = Pt(10)

    # ── switch to two columns ────────────────────────────────────────────────
    body = doc.add_section(WD_SECTION.CONTINUOUS)
    set_columns(body, 2)

    # ═════════════════════════════════════════════════════════════════════════
    # ABSTRACT + INDEX TERMS
    # ═════════════════════════════════════════════════════════════════════════
    abstract = (
        "Abstract\u2014Assigning an environmental grade to a packaged food "
        "product normally demands a life-cycle assessment, a costly exercise "
        "that cannot keep pace with the tens of thousands of items entering "
        "retail catalogues each year. This paper introduces a two-stage "
        "learning framework that estimates the five-level Eco-Score (A\u2013E) "
        "directly from information printed on the package: the ingredient "
        "declaration, packaging materials, product category, certification "
        "labels, and the nutrition table. The first stage groups products "
        "into thirty semantically coherent food clusters using a pretrained "
        "sentence encoder, reaching 94.3% top-1 cluster agreement on unseen "
        "items. The second stage fuses three complementary views of the "
        "product\u2014a dual-view multilingual embedding of the ingredient "
        "list, the cluster posterior from stage one, and a 228-dimensional "
        "engineered block covering packaging, category, labels, and "
        "nutrition\u2014inside a compact neural trunk terminated by paired "
        "ordinal (CORAL) and categorical heads. Two novel ingredient-handling "
        "mechanisms are proposed: salience-driven reordering, which promotes "
        "environmentally critical tokens ahead of the encoder truncation "
        "horizon, and per-ingredient max-pooled embedding, which prevents "
        "long declarations from diluting decisive terms. On a held-out set of "
        "5,000 products from Open Food Facts, the framework attains 62.5% "
        "exact-grade accuracy and 91.8% within-one-grade accuracy, improving "
        "on a text-only formulation by 7.6 percentage points. The system "
        "further supplies leave-one-out ingredient attributions and "
        "counterfactual packaging simulations, delivered through a web "
        "dashboard and REST interface, turning the classifier into a "
        "practical decision-support instrument for producers and retailers."
    )
    p, r = para(abstract, size=9, bold=True, indent=False, space_after=6)

    terms = (
        "Index Terms\u2014environmental impact estimation, ordinal "
        "classification, multilingual sentence embeddings, multi-modal "
        "fusion, explainable machine learning, food informatics"
    )
    para(terms, size=9, bold=True, italic=True, indent=False, space_after=8)

    # ═════════════════════════════════════════════════════════════════════════
    # I. INTRODUCTION
    # ═════════════════════════════════════════════════════════════════════════
    section_heading("Introduction")
    para(
        "Food systems account for a substantial share of global greenhouse-gas "
        "emissions, land occupation, and freshwater withdrawal. To help "
        "shoppers weigh these externalities at the shelf, several European "
        "initiatives condense the environmental footprint of a product into a "
        "single letter grade, the Eco-Score, spanning A (lowest impact) to E "
        "(highest impact) [1]. The grade is anchored in life-cycle assessment "
        "(LCA) databases such as Agribalyse [2], which trace a reference "
        "product from farm inputs through processing, transport, and "
        "end-of-life packaging."
    )
    para(
        "The dependence on LCA is also the scheme's bottleneck. A complete "
        "assessment requires expert time and supply-chain data that most "
        "manufacturers, particularly small ones, cannot furnish for every "
        "stock-keeping unit. Consequently, large fractions of retail "
        "catalogues remain ungraded. An automatic estimator that maps "
        "label-visible attributes to a grade would let retailers screen "
        "assortments immediately and reserve manual LCA effort for "
        "borderline or high-volume items."
    )
    para(
        "Building such an estimator raises four coupled difficulties. First, "
        "ingredient declarations are free text, frequently multilingual "
        "within a single market, and range from two tokens to more than one "
        "hundred. Second, the environmental verdict often hinges on "
        "attributes absent from the recipe itself: a sauce packed in glass "
        "and the identical sauce packed in a plastic pouch legitimately "
        "receive different grades. Third, the target is ordinal; predicting "
        "B for a true C product is a benign error, whereas predicting A for "
        "a true E product is a harmful one, and a plain cross-entropy "
        "objective treats both mistakes identically. Fourth, a grade offered "
        "without justification is unlikely to influence reformulation "
        "decisions, so the estimator must expose which inputs drove its "
        "output."
    )
    para(
        "This paper addresses all four difficulties within one framework. "
        "The contributions are: (i) a two-stage architecture in which a "
        "semantic food-type clustering stage conditions a multi-modal "
        "grading stage; (ii) two ingredient-handling mechanisms\u2014"
        "salience-driven token reordering and per-ingredient max-pooled "
        "embedding\u2014that together recover the accuracy lost on long "
        "declarations; (iii) a fusion classifier with paired ordinal and "
        "categorical heads that raises exact accuracy from 55.0% to 62.5% "
        "while keeping 91.8% of predictions within one grade; and (iv) an "
        "explainability layer offering ingredient-level attributions and "
        "packaging counterfactuals through a locally hosted dashboard and "
        "API."
    )

    # ═════════════════════════════════════════════════════════════════════════
    # II. RELATED WORK
    # ═════════════════════════════════════════════════════════════════════════
    section_heading("Related Work")
    subsection_heading("Environmental Scoring of Food Products")
    para(
        "Front-of-pack summary indicators have been studied extensively for "
        "nutrition, where the Nutri-Score demonstrated that a five-letter "
        "scale can shift purchasing behaviour [3]. Environmental analogues "
        "arrived later because their ground truth, the LCA, is far harder to "
        "compute. Agribalyse [2] publishes per-category impact profiles for "
        "the French market and underpins the Eco-Score formula [1]. Prior "
        "computational work has largely focused on estimating individual "
        "LCA indicators from category metadata; direct prediction of the "
        "composite letter grade from raw label text remains sparsely "
        "explored, which motivates the present study."
    )
    subsection_heading("Text Representations for Short Product Descriptions")
    para(
        "Sparse lexical features remain competitive for product "
        "classification: term-frequency weighting with linear models offers "
        "strong baselines at negligible cost. Dense alternatives derived "
        "from transformer encoders capture synonymy and cross-lingual "
        "equivalence; Sentence-BERT [4] popularised siamese fine-tuning for "
        "sentence-level tasks, MPNet [5] improved the underlying pretraining "
        "objective, and LaBSE [6] aligned 109 languages in one embedding "
        "space, a property directly relevant to European ingredient labels. "
        "A known weakness of single-vector sentence embeddings is dilution: "
        "as input length grows, individually decisive tokens contribute "
        "progressively less to the pooled vector [7]. The dual-view encoding "
        "proposed here is a lightweight remedy tailored to ingredient lists."
    )
    subsection_heading("Ordinal Classification")
    para(
        "When classes carry a natural order, rank-consistent formulations "
        "outperform nominal ones. The CORAL construction [8] shares one set "
        "of weights across K\u22121 binary threshold tasks and guarantees "
        "monotonic cumulative probabilities; CORN [9] later relaxed the "
        "shared-bias constraint. Gradient-boosted trees [10] can emulate "
        "ordinal behaviour through threshold ensembles. We adopt CORAL as "
        "one of two heads and show that blending it with a categorical head "
        "yields better exact accuracy than either alone."
    )
    subsection_heading("Explainable Prediction Systems")
    para(
        "Post-hoc attribution methods such as LIME [11] and SHAP [12] "
        "approximate feature influence around a prediction. For recipe-like "
        "inputs, deletion-based analysis is particularly natural: removing "
        "one ingredient and re-scoring yields a counterfactual whose meaning "
        "a non-technical stakeholder grasps immediately. Our framework "
        "operationalises this idea as an interactive reformulation "
        "simulator rather than a static report."
    )

    # ═════════════════════════════════════════════════════════════════════════
    # III. DATASET AND PROBLEM FORMULATION
    # ═════════════════════════════════════════════════════════════════════════
    section_heading("Dataset and Problem Formulation")
    para(
        "Experiments use the Open Food Facts collaborative database [13]. "
        "After removing entries lacking an ingredient declaration or a "
        "verified Eco-Score, 36,804 products remain, split into 26,804 for "
        "training, 5,000 for validation, and 5,000 for testing, with no "
        "product overlap. Each record supplies: the ingredient list; "
        "packaging descriptors (e.g., glass, plastic, tetra-brik); one of "
        "roughly 120 category buckets; up to 20 certification labels such "
        "as organic or fair-trade seals; and seven nutrition quantities per "
        "100 g. Ingredient counts range from 0 to 102 with median 5, "
        "confirming a long-tailed length distribution."
    )
    para(
        "Formally, given a product x comprising text fields and tabular "
        "fields, the task is to predict a grade y in the ordered set "
        "{A, B, C, D, E}. Three evaluation views are reported: exact "
        "five-class accuracy; adjacent accuracy, the fraction of "
        "predictions within one step of the truth, which reflects "
        "screening usefulness; and a three-tier accuracy obtained by "
        "collapsing A\u2013B, C, and D\u2013E into good, intermediate, and "
        "poor bands, mirroring a consumer buy/consider/avoid decision. "
        "Macro-averaged F1 is included because class frequencies are "
        "imbalanced (supports 1,076 / 1,220 / 1,070 / 997 / 637 for A\u2013E "
        "in the test set)."
    )

    # ═════════════════════════════════════════════════════════════════════════
    # IV. PROPOSED METHODOLOGY
    # ═════════════════════════════════════════════════════════════════════════
    section_heading("Proposed Methodology")
    para(
        "Fig. 1 sketches the pipeline. A clustering stage first situates the "
        "product within the space of food types; a grading stage then fuses "
        "textual, probabilistic, and tabular evidence to emit the letter "
        "grade. The stages are trained separately, which keeps the cluster "
        "vocabulary reusable across every downstream classifier we compare.",
    )
    figure(FIG_ARCH,
           "Overall two-stage architecture. Stage 1 assigns soft food-type "
           "cluster memberships; Stage 2 fuses ingredient embeddings, "
           "cluster posteriors, and structured packaging/nutrition features "
           "for ordinal grade prediction.",
           width=Inches(3.4))

    subsection_heading("Stage 1: Semantic Food-Type Clustering")
    para(
        "The concatenation of ingredient and packaging text is embedded "
        "with the all-mpnet-base-v2 sentence encoder [5], producing a "
        "768-dimensional vector. K-means over training embeddings defines "
        "30 clusters aligned with Agribalyse category granularity; a "
        "three-layer perceptron (1024\u2013512\u2013256) is then fitted to "
        "reproduce the assignments from the embedding alone. On the test "
        "split the predictor reaches 94.28% top-1 and 99.62% top-3 "
        "agreement, with a mean posterior entropy of 0.067, indicating "
        "confident, well-separated clusters. The full 30-dimensional "
        "posterior\u2014rather than the argmax\u2014is forwarded to Stage 2, "
        "letting boundary products convey their ambiguity downstream."
    )

    subsection_heading("Salience-Driven Ingredient Reordering")
    para(
        "Transformer encoders truncate long inputs, and even below the "
        "truncation limit the influence of a token on a mean-pooled "
        "sentence vector shrinks as the list lengthens. European "
        "declarations, however, order ingredients by mass, not by "
        "environmental relevance: palm oil may legally appear eighteenth. "
        "We therefore assign each parsed ingredient a salience score from a "
        "curated lexicon of impact-bearing terms (ruminant meats, tropical "
        "oils, cocoa, dairy concentrates, air-freighted produce, among "
        "others), sort in descending salience, and cap the rendered string "
        "at 32 ingredients or 420 characters. The reordered string is what "
        "the encoder actually reads, guaranteeing that decisive tokens sit "
        "inside its effective attention window. The transformation is "
        "deterministic, language-independent at the lexicon level, and "
        "adds negligible latency."
    )

    subsection_heading("Dual-View Multilingual Ingredient Encoding")
    para(
        "The grading stage encodes the compacted declaration twice with "
        "LaBSE [6]. The sentence view embeds the entire string into one "
        "768-dimensional vector, capturing recipe-level composition. The "
        "ingredient view embeds every parsed ingredient separately and "
        "retains the coordinate-wise maximum across the resulting vectors. "
        "Max-pooling acts as an existence detector: if any single "
        "ingredient activates the latent directions associated with, say, "
        "beef, that activation survives regardless of how many benign "
        "ingredients surround it. Concatenating both views yields a "
        "1,536-dimensional text representation that preserves recipe "
        "context while remaining robust to list length. Ablation against a "
        "sentence-only variant credits the dual view with +1.1 points of "
        "adjacent accuracy."
    )

    subsection_heading("Structured Feature Block")
    para(
        "A 228-dimensional engineered vector complements the text: 80 "
        "binary packaging-token indicators, 120 category-bucket "
        "indicators, 20 certification-label indicators, seven nutrition "
        "quantities standardised to z-scores against training statistics, "
        "and the ingredient count. Packaging indicators are the decisive "
        "component: around one row in six shares its recipe with another "
        "product yet differs in grade solely through packaging, a conflict "
        "no text-only model can resolve."
    )

    subsection_heading("Fusion Trunk and Paired Prediction Heads")
    para(
        "The three blocks\u2014dual-view text (1,536), cluster posterior "
        "(30), and structured features (228)\u2014are concatenated into a "
        "1,794-dimensional input and passed through a two-layer trunk "
        "(512 then 256 units, GELU activations, dropout 0.3). Two heads "
        "read the trunk output. The CORAL head [8] solves four "
        "rank-consistent binary problems (grade worse than A, worse than "
        "B, and so on) whose shared weight vector enforces monotone "
        "cumulative probabilities. The categorical head is a standard "
        "five-way softmax trained with class-weighted cross-entropy. At "
        "inference the two posteriors are blended 45:55 (CORAL:softmax), "
        "a ratio tuned on validation data; the ordinal head stabilises "
        "grade ordering while the categorical head sharpens the mode. "
        "Training uses AdamW with early stopping on validation accuracy "
        "(patience 5), restoring the best checkpoint."
    )

    # ═════════════════════════════════════════════════════════════════════════
    # V. EXPLAINABILITY LAYER
    # ═════════════════════════════════════════════════════════════════════════
    section_heading("Explainability Layer")
    para(
        "Three complementary services convert the classifier into a "
        "decision-support instrument. Ingredient sensitivity performs "
        "leave-one-out re-scoring: each parsed ingredient is removed in "
        "turn, the product is re-embedded and re-graded, and the signed "
        "shift in expected grade is attributed to that ingredient. Because "
        "the probe operates on the true inference path rather than on a "
        "surrogate model, its attributions are faithful by construction. "
        "Packaging counterfactuals substitute alternative material sets "
        "(glass, cardboard, recyclable plastic) into the structured block "
        "and report the grade and confidence each variant would receive, "
        "directly answering the reformulation question a manufacturer "
        "actually asks. Feature drivers rank structured coordinates by "
        "their perturbation influence on the current prediction. All three "
        "services are exposed through REST endpoints and an interactive "
        "web studio, both served from a local workstation, that also hosts "
        "the model comparison and architecture documentation. Fig. 2 shows "
        "the running interface grading a packaged ham product."
    )
    figure(FIG_APP,
           "The locally hosted prediction studio. A white-ham product "
           "(French ingredient list, plastic/fresh packaging) is graded D "
           "with 97.6% confidence; the panel reports the grade posterior, "
           "Stage 1 food-cluster assignment (hams and cured pork), "
           "LaBSE v3 feature drivers, and an AI summary.",
           width=Inches(3.4))

    # ═════════════════════════════════════════════════════════════════════════
    # VI. EXPERIMENTAL SETUP
    # ═════════════════════════════════════════════════════════════════════════
    section_heading("Experimental Setup")
    para(
        "Four graders are compared on identical splits. (1) TF-IDF + "
        "logistic regression: word trigrams and character n-grams over the "
        "compacted text, concatenated with the cluster posterior and the "
        "structured block, classified by an L2-regularised multinomial "
        "model (C = 2.5, balanced class weights). (2) XGBoost text-only: a "
        "CORAL-style threshold ensemble plus a categorical booster over "
        "the sparse text features and cluster posterior, without the "
        "structured block\u2014this isolates the contribution of engineered "
        "features. (3) XGBoost enhanced: the same tree family over the "
        "full feature stack, extended with a third booster, hierarchical "
        "tier refinement, and temperature calibration. (4) The proposed "
        "fusion network of Section IV. A text-only baseline suite "
        "(all three families without structured features, prior to the "
        "dual-view encoding) provides the intermediate reference point. "
        "Neural training ran on Apple silicon (MPS backend); tree and "
        "linear models trained on CPU."
    )

    table(
        "Text-only baseline performance (intermediate phase)",
        ["Model", "Exact", "Adjacent", "3-Tier", "Macro F1"],
        [
            ["XGBoost (text only)", "54.96%", "87.72%", "71.54%", "0.549"],
            ["TF-IDF + LogReg (text only)", "54.86%", "88.30%", "71.64%", "0.550"],
            ["LaBSE + CORAL (sentence only)", "53.84%", "87.62%", "71.74%", "0.537"],
        ],
    )

    # ═════════════════════════════════════════════════════════════════════════
    # VII. RESULTS AND DISCUSSION
    # ═════════════════════════════════════════════════════════════════════════
    section_heading("Results and Discussion")
    subsection_heading("Overall Comparison")
    para(
        "Table I records the accuracy plateau that motivated this work: "
        "regardless of family, text-only models settle between 53.8% and "
        "55.0% exact accuracy. Table II reports the full pipelines. Every "
        "family gains from the structured block, and the proposed fusion "
        "network leads on all four metrics, reaching 62.54% exact, 91.82% "
        "adjacent, and 77.36% three-tier accuracy with a macro F1 of "
        "0.628. Fig. 3 visualises the comparison."
    )
    table(
        "Full-pipeline performance on the 5,000-product test set",
        ["Model", "Exact", "Adjacent", "3-Tier", "Macro F1"],
        [
            ["Proposed (dual-view LaBSE + CORAL)", "62.54%", "91.82%", "77.36%", "0.628"],
            ["XGBoost enhanced", "61.54%", "91.16%", "76.38%", "0.618"],
            ["TF-IDF + LogReg (full features)", "59.22%", "90.34%", "75.12%", "0.595"],
            ["XGBoost (text only)", "55.02%", "87.70%", "71.86%", "0.550"],
        ],
    )
    figure(FIG_COMPARE,
           "Exact accuracy, adjacent accuracy, and macro F1 for the four "
           "compared pipelines.",
           width=Inches(3.4))

    subsection_heading("Where the Gains Come From")
    para(
        "Three increments compose the 7.6-point improvement over the "
        "text-only plateau. Adding the structured block to the linear "
        "model lifts it from 54.9% to 59.2%, confirming that packaging and "
        "nutrition indicators carry grade information orthogonal to the "
        "recipe. Moving from sparse text to the dual-view multilingual "
        "embedding, under the identical structured block, adds a further "
        "point over the strongest tree ensemble; the sentence view alone "
        "does not achieve this, indicating that the max-pooled ingredient "
        "view\u2014not merely the denser encoder\u2014closes the gap on "
        "long declarations. Finally, the paired heads outperform either "
        "head in isolation on validation data: the ordinal head suppresses "
        "two-step errors while the categorical head recovers exact hits "
        "the smoothed ordinal posterior would concede."
    )

    subsection_heading("Per-Class Behaviour and Error Structure")
    para(
        "Table III lists per-grade precision, recall, and F1 for the "
        "proposed model, and Fig. 4 compares per-class F1 across "
        "pipelines. The extreme grades are easiest (F1 of 0.724 for A and "
        "0.680 for E) because their evidence\u2014organic labels and plant "
        "recipes at one end, ruminant meat and heavy packaging at the "
        "other\u2014is lexically explicit. Grade C is hardest (F1 0.553), "
        "as expected for the middle of an ordinal scale bordered on both "
        "sides. The confusion matrix in Fig. 5 shows the desired "
        "tri-diagonal mass concentration: 91.8% of predictions land on or "
        "adjacent to the true grade, and A-versus-E confusions are "
        "essentially absent (19 of 5,000 cases in either direction)."
    )
    table(
        "Per-class metrics of the proposed model",
        ["Grade", "Precision", "Recall", "F1", "Support"],
        [
            ["A", "0.699", "0.750", "0.724", "1,076"],
            ["B", "0.589", "0.622", "0.605", "1,220"],
            ["C", "0.590", "0.520", "0.553", "1,070"],
            ["D", "0.595", "0.560", "0.577", "997"],
            ["E", "0.659", "0.702", "0.680", "637"],
        ],
    )
    figure(FIG_F1,
           "Per-class F1 across the compared pipelines. Middle grades are "
           "uniformly harder than the extremes.",
           width=Inches(3.4))
    figure(FIG_CM,
           "Confusion matrix of the proposed model on the test set. Mass "
           "concentrates on the diagonal and its immediate neighbours.",
           width=Inches(3.2))

    subsection_heading("Practical Reading of the Metrics")
    para(
        "For deployment the operative question is rarely whether the exact "
        "letter is right, but whether the product is routed into the "
        "correct action band. Under the three-tier collapse the framework "
        "is correct 77.4% of the time, and its 91.8% adjacent accuracy "
        "means that fewer than one prediction in twelve strays beyond a "
        "neighbouring grade. This precision profile is sufficient for "
        "assortment screening, supplier scorecards, and prioritising which "
        "products merit a full manual LCA\u2014the intended use cases\u2014"
        "while the explainability layer guards against silent misuse by "
        "always exposing the evidence behind a grade."
    )

    subsection_heading("Limitations")
    para(
        "Ground-truth grades inherit any category-level approximations "
        "present in the underlying LCA database, so the model reproduces, "
        "rather than corrects, those simplifications. The salience lexicon "
        "is manually curated; ingredients outside it receive no reordering "
        "preference. Nutrition fields are absent for a minority of "
        "products and are imputed as distribution means, which flattens "
        "their contribution. Finally, the evaluation is confined to one "
        "database with a European bias; transfer to other labelling "
        "regimes remains to be verified."
    )

    # ═════════════════════════════════════════════════════════════════════════
    # VIII. CONCLUSION
    # ═════════════════════════════════════════════════════════════════════════
    section_heading("Conclusion and Future Work")
    para(
        "This paper presented a multi-modal, ordinal-aware framework that "
        "estimates the Eco-Score of packaged food from label-visible "
        "information alone. Salience-driven reordering and dual-view "
        "multilingual embedding jointly resolve the long-list weakness of "
        "sentence encoders; fusing the resulting text representation with "
        "cluster posteriors and engineered packaging features breaks the "
        "text-only accuracy plateau, and paired ordinal-categorical heads "
        "align the error structure with the ordinal target. The complete "
        "system\u201462.5% exact, 91.8% adjacent accuracy, with faithful "
        "ingredient and packaging explanations\u2014runs end-to-end on a "
        "local workstation as a dashboard and API. Future work will pursue "
        "end-to-end fine-tuning "
        "of the encoder on the grading objective, learned rather than "
        "curated salience scoring, conformal prediction intervals over "
        "grades, and validation on non-European product corpora."
    )

    # ═════════════════════════════════════════════════════════════════════════
    # REFERENCES
    # ═════════════════════════════════════════════════════════════════════════
    rp = doc.add_paragraph()
    rp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rp.paragraph_format.space_before = Pt(10)
    rp.paragraph_format.space_after = Pt(4)
    rr = rp.add_run("References")
    rr.font.name = "Times New Roman"
    rr.font.size = Pt(10)
    rr.font.small_caps = True

    refs = [
        "ADEME, \u201cEco-Score: m\u00e9thodologie de calcul de l\u2019affichage "
        "environnemental des produits alimentaires,\u201d Agence de la "
        "transition \u00e9cologique, Tech. Rep., 2021.",
        "P. Koch and A. Salou, \u201cAGRIBALYSE 3.0: the French agricultural "
        "and food LCI database,\u201d ADEME, Tech. Rep., 2020.",
        "C. Julia and S. Hercberg, \u201cDevelopment of a new front-of-pack "
        "nutrition label in France: the five-colour Nutri-Score,\u201d Public "
        "Health Panorama, vol. 3, no. 4, pp. 712\u2013725, 2017.",
        "N. Reimers and I. Gurevych, \u201cSentence-BERT: sentence embeddings "
        "using siamese BERT-networks,\u201d in Proc. EMNLP-IJCNLP, 2019, pp. "
        "3982\u20133992.",
        "K. Song, X. Tan, T. Qin, J. Lu, and T.-Y. Liu, \u201cMPNet: masked "
        "and permuted pre-training for language understanding,\u201d in Proc. "
        "NeurIPS, 2020, pp. 16857\u201316867.",
        "F. Feng, Y. Yang, D. Cer, N. Arivazhagan, and W. Wang, "
        "\u201cLanguage-agnostic BERT sentence embedding,\u201d in Proc. ACL, "
        "2022, pp. 878\u2013891.",
        "K. Ethayarajh, \u201cHow contextual are contextualized word "
        "representations?\u201d in Proc. EMNLP-IJCNLP, 2019, pp. 55\u201365.",
        "W. Cao, V. Mirjalili, and S. Raschka, \u201cRank consistent ordinal "
        "regression for neural networks with application to age "
        "estimation,\u201d Pattern Recognition Letters, vol. 140, pp. "
        "325\u2013331, 2020.",
        "X. Shi, W. Cao, and S. Raschka, \u201cDeep neural networks for rank-"
        "consistent ordinal regression based on conditional probabilities,\u201d "
        "Pattern Analysis and Applications, vol. 26, pp. 941\u2013955, 2023.",
        "T. Chen and C. Guestrin, \u201cXGBoost: a scalable tree boosting "
        "system,\u201d in Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery "
        "and Data Mining, 2016, pp. 785\u2013794.",
        "M. T. Ribeiro, S. Singh, and C. Guestrin, \u201c\u2018Why should I "
        "trust you?\u2019 Explaining the predictions of any classifier,\u201d in "
        "Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data "
        "Mining, 2016, pp. 1135\u20131144.",
        "S. M. Lundberg and S.-I. Lee, \u201cA unified approach to "
        "interpreting model predictions,\u201d in Proc. NeurIPS, 2017, pp. "
        "4765\u20134774.",
        "Open Food Facts, \u201cThe free food products database,\u201d "
        "openfoodfacts.org, accessed 2026.",
    ]
    for i, ref in enumerate(refs, 1):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Inches(0.22)
        p.paragraph_format.first_line_indent = Inches(-0.22)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(f"[{i}] {ref}")
        r.font.name = "Times New Roman"
        r.font.size = Pt(8)

    REVIEW2.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(f"IEEE paper written to {OUT}")


if __name__ == "__main__":
    main()
