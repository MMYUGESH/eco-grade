#!/usr/bin/env python3
"""
Generate a journal-format manuscript (Word document):

  review2/Journal_Paper_EcoScore.docx

Title: Eco-Score Prediction and Explainability:
       A Multi-Modal Decision-Support Framework

Layout follows the common submission conventions shared by Springer Nature,
Elsevier, Wiley, and Taylor & Francis journals:
  - A4, single column, 1.5 line spacing
  - Title page with authors, affiliations, corresponding author, ORCID slot
  - Structured abstract paragraph + keywords
  - Arabic-numbered sections and subsections (1, 1.1, ...)
  - Figures with captions below, tables with captions above
  - Declarations block (funding, competing interests, data availability,
    author contributions) as required by Springer Nature
  - Numbered reference list

The prose is written independently of the IEEE version of this paper so the
two documents do not share sentences.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REVIEW2 = ROOT / "review2"
OUT = REVIEW2 / "Journal_Paper_EcoScore.docx"

FIG_ARCH = REVIEW2 / "pipeline_architecture.png"
FIG_APP = REVIEW2 / "prediction_screenshot.png"
FIG_COMPARE = ROOT / "plots" / "v3" / "model_comparison.png"
FIG_F1 = ROOT / "plots" / "v3" / "per_class_f1_comparison.png"
FIG_CM = ROOT / "plots" / "v3" / "confusion_matrix_labse_coral_v3.png"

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
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Cm, Inches, Pt, RGBColor

    doc = Document()
    sec = doc.sections[0]
    # A4
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.left_margin = Cm(2.5)
    sec.right_margin = Cm(2.5)
    sec.top_margin = Cm(2.5)
    sec.bottom_margin = Cm(2.5)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)

    def para(text, size=11, bold=False, italic=False, align=None,
             spacing=1.5, space_after=6):
        p = doc.add_paragraph()
        p.alignment = align if align is not None else WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = spacing
        p.paragraph_format.space_after = Pt(space_after)
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(size)
        r.bold = bold
        r.italic = italic
        return p

    def h1(num, text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.15
        label = f"{num}  {text}" if num else text
        r = p.add_run(label)
        r.font.name = "Times New Roman"
        r.font.size = Pt(13)
        r.bold = True

    def h2(num, text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.15
        r = p.add_run(f"{num}  {text}")
        r.font.name = "Times New Roman"
        r.font.size = Pt(11.5)
        r.bold = True
        r.italic = True

    fig_n = {"n": 0}

    def figure(path, caption, width=Inches(5.6)):
        if not Path(path).exists():
            return
        fig_n["n"] += 1
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(10)
        run = p.add_run()
        run.add_picture(str(path), width=width)
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.line_spacing = 1.0
        cap.paragraph_format.space_after = Pt(10)
        rb = cap.add_run(f"Figure {fig_n['n']}. ")
        rb.bold = True
        rb.font.size = Pt(9.5)
        rb.font.name = "Times New Roman"
        rc = cap.add_run(caption)
        rc.font.size = Pt(9.5)
        rc.font.name = "Times New Roman"

    tab_n = {"n": 0}

    def table(caption, headers, rows):
        tab_n["n"] += 1
        cap = doc.add_paragraph()
        cap.paragraph_format.space_before = Pt(10)
        cap.paragraph_format.space_after = Pt(3)
        cap.paragraph_format.line_spacing = 1.0
        rb = cap.add_run(f"Table {tab_n['n']}. ")
        rb.bold = True
        rb.font.size = Pt(9.5)
        rb.font.name = "Times New Roman"
        rc = cap.add_run(caption)
        rc.font.size = Pt(9.5)
        rc.font.name = "Times New Roman"
        tbl = doc.add_table(rows=1, cols=len(headers))
        tbl.style = "Table Grid"
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        hdr = tbl.rows[0].cells
        for i, h in enumerate(headers):
            hdr[i].text = ""
            p = hdr[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.0
            run = p.add_run(h)
            run.font.name = "Times New Roman"
            run.font.size = Pt(9.5)
            run.bold = True
        for row in rows:
            cells = tbl.add_row().cells
            for i, val in enumerate(row):
                cells[i].text = ""
                p = cells[i].paragraphs[0]
                p.alignment = (WD_ALIGN_PARAGRAPH.LEFT if i == 0
                               else WD_ALIGN_PARAGRAPH.CENTER)
                p.paragraph_format.line_spacing = 1.0
                run = p.add_run(str(val))
                run.font.name = "Times New Roman"
                run.font.size = Pt(9.5)
        sp = doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(4)
        sp.paragraph_format.line_spacing = 1.0

    # ═════════════════════════════════════════════════════════════════════════
    # TITLE PAGE
    # ═════════════════════════════════════════════════════════════════════════
    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_before = Pt(30)
    tp.paragraph_format.space_after = Pt(16)
    tp.paragraph_format.line_spacing = 1.2
    tr = tp.add_run(TITLE)
    tr.font.name = "Times New Roman"
    tr.font.size = Pt(17)
    tr.bold = True

    para("First Author\u00b9 \u00b7 Second Author\u00b9",
         align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2, spacing=1.15)
    para("\u00b9 Department of Computer Science and Engineering, "
         "University Name, City, Country",
         size=10, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2,
         spacing=1.15)
    para("Corresponding author: first.author@university.edu \u00b7 "
         "ORCID: 0000-0000-0000-0000",
         size=10, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=18,
         spacing=1.15)

    # ── Abstract ─────────────────────────────────────────────────────────────
    para("Abstract", bold=True, space_after=2, spacing=1.15)
    para(
        "Letter-based environmental grades such as the Eco-Score help "
        "shoppers compare the ecological footprint of packaged foods, yet "
        "the life-cycle assessments behind those grades are too slow and "
        "costly to cover full retail catalogues. We investigate whether the "
        "grade can instead be inferred from what is already printed on the "
        "package. The proposed framework operates in two stages. A "
        "clustering stage embeds the ingredient and packaging text with a "
        "pretrained sentence encoder and assigns each product a soft "
        "membership over thirty food-type groups (94.3% top-1 agreement on "
        "unseen products). A grading stage then merges three information "
        "channels\u2014a two-view multilingual embedding of the ingredient "
        "declaration, the food-type posterior, and 228 engineered "
        "indicators describing packaging, category, certification labels, "
        "and nutrition\u2014within a neural network that carries both an "
        "ordinal (CORAL) output and a conventional five-way output. To stop "
        "long ingredient declarations from drowning out decisive terms, "
        "environmentally critical tokens are promoted to the front of the "
        "text before encoding, and every ingredient is additionally "
        "embedded on its own with element-wise maximum pooling across the "
        "list. Evaluated on 5,000 withheld products from the Open Food "
        "Facts database, the framework reaches 62.5% exact agreement with "
        "the reference grade and places 91.8% of predictions within one "
        "grade, against a 55.0% ceiling for purely textual models. "
        "Leave-one-out ingredient attribution and counterfactual packaging "
        "simulation make every grade auditable; both are available through "
        "a locally hosted web interface and REST endpoints. The framework "
        "offers retailers and producers a practical screening instrument "
        "that reserves expensive manual assessment for the products that "
        "need it.",
        size=10.5, spacing=1.3)
    kp = doc.add_paragraph()
    kp.paragraph_format.space_before = Pt(6)
    kp.paragraph_format.space_after = Pt(20)
    kb = kp.add_run("Keywords: ")
    kb.bold = True
    kb.font.name = "Times New Roman"
    kb.font.size = Pt(10.5)
    kw = kp.add_run(
        "environmental labelling \u00b7 ordinal regression \u00b7 sentence "
        "embeddings \u00b7 multi-modal learning \u00b7 explainable AI \u00b7 "
        "sustainable food systems")
    kw.font.name = "Times New Roman"
    kw.font.size = Pt(10.5)

    doc.add_page_break()

    # ═════════════════════════════════════════════════════════════════════════
    # 1 INTRODUCTION
    # ═════════════════════════════════════════════════════════════════════════
    h1("1", "Introduction")
    para(
        "Producing, transporting, and packaging food generates a large "
        "portion of humanity's environmental burden, and consumers "
        "increasingly ask for that burden to be visible at the point of "
        "sale. France's Eco-Score answers this demand with a five-letter "
        "grade, A through E, computed from life-cycle assessment (LCA) "
        "profiles in the Agribalyse database together with bonuses and "
        "penalties for packaging, origin, and certification [1, 2]. The "
        "scheme's weakness is operational rather than conceptual: each "
        "grade presupposes an LCA, and LCAs demand expert effort and "
        "supply-chain disclosures that simply do not exist for the long "
        "tail of retail products. Catalogues therefore stay partially "
        "graded, and the signal loses force exactly where coverage matters."
    )
    para(
        "A natural question follows: how accurately can the grade be "
        "recovered from the information a package already carries\u2014the "
        "ingredient declaration, the packaging materials, the product "
        "category, visible certification seals, and the mandatory "
        "nutrition table? Answering it requires solving several problems "
        "at once. Ingredient text is multilingual and of wildly varying "
        "length. Two products with identical recipes may differ in grade "
        "purely through packaging, so recipe text alone cannot suffice. "
        "The five grades form an ordered scale, which standard "
        "classification objectives ignore. And any estimate that cannot "
        "justify itself will not be trusted by the producers whose "
        "reformulation decisions it is meant to inform."
    )
    para(
        "This article presents a framework that treats these four "
        "problems jointly and reports its behaviour on a large public "
        "dataset. Specifically, we contribute: (a) a two-stage design in "
        "which semantic food-type clustering conditions a downstream "
        "multi-modal grader; (b) a pair of encoding mechanisms\u2014"
        "salience-first token promotion and per-ingredient max-pooled "
        "embedding\u2014that neutralise the length sensitivity of sentence "
        "encoders on ingredient declarations; (c) a dual-objective "
        "classifier whose ordinal and categorical outputs are blended to "
        "respect grade ordering without sacrificing exact accuracy; and "
        "(d) an attribution and counterfactual layer that turns the "
        "predictor into an interactive decision aid, running entirely on "
        "local hardware."
    )

    # ═════════════════════════════════════════════════════════════════════════
    # 2 RELATED WORK
    # ═════════════════════════════════════════════════════════════════════════
    h1("2", "Related work")
    h2("2.1", "Summary indicators for food sustainability")
    para(
        "Front-of-pack indicators condense multidimensional evidence into "
        "a single symbol. The Nutri-Score demonstrated the behavioural "
        "effectiveness of a five-colour letter scale for nutrition [3]; "
        "the Eco-Score transplants the format to environmental impact [1]. "
        "Because its ground truth derives from category-level LCA profiles "
        "[2], machine-learning surrogates trained on graded products "
        "inherit a category-plus-adjustments structure that our two-stage "
        "design mirrors explicitly: the clustering stage recovers the "
        "category signal, while the structured features capture the "
        "adjustments."
    )
    h2("2.2", "Encoding short commercial text")
    para(
        "Bag-of-n-gram representations with linear or boosted classifiers "
        "remain hard to beat for product-catalogue tasks and serve as our "
        "reference family [10]. Transformer-based sentence encoders offer "
        "semantic and cross-lingual generalisation: Sentence-BERT "
        "established the siamese fine-tuning recipe [4], MPNet refined the "
        "pretraining objective [5], and LaBSE extended alignment to more "
        "than one hundred languages [6], which matters for European "
        "labels mixing French, German, Dutch, and English. Pooled "
        "single-vector embeddings, however, dilute the contribution of "
        "any one token as input length grows [7]; ingredient lists, whose "
        "decisive tokens may sit anywhere, are a worst case for this "
        "failure mode. Our dual-view construction addresses it without "
        "fine-tuning the encoder."
    )
    h2("2.3", "Learning with ordered labels")
    para(
        "Ordinal targets reward formulations that penalise distant errors "
        "more than near ones. The CORAL construction reformulates a "
        "K-level problem as K\u22121 rank-consistent binary tasks with "
        "shared weights [8]; CORN generalises it through conditional "
        "probabilities [9]. We pair a CORAL output with a plain softmax "
        "output and blend their posteriors, observing that the mixture "
        "outperforms either objective alone on exact accuracy while "
        "retaining the ordinal error profile."
    )
    h2("2.4", "Explanation methods")
    para(
        "Model-agnostic attribution methods such as LIME [11] and SHAP "
        "[12] estimate local feature influence via surrogate models or "
        "Shapley values. For list-structured inputs a simpler device is "
        "available: delete an element, re-run the genuine model, and "
        "report the change. We adopt this deletion-based scheme for "
        "ingredients precisely because its output\u2014\u201cremoving palm "
        "oil lifts the grade from D to C\u201d\u2014is stated in the "
        "vocabulary of the user's actual decision."
    )

    # ═════════════════════════════════════════════════════════════════════════
    # 3 MATERIALS AND METHODS
    # ═════════════════════════════════════════════════════════════════════════
    h1("3", "Materials and methods")
    h2("3.1", "Data")
    para(
        "All experiments draw on the collaborative Open Food Facts "
        "database [13]. Products lacking either an ingredient declaration "
        "or a validated Eco-Score were discarded, leaving 36,804 items "
        "partitioned into 26,804 training, 5,000 validation, and 5,000 "
        "test products with disjoint identifiers. Each record carries "
        "free-text ingredients, packaging descriptors, one of roughly 120 "
        "category buckets, up to 20 certification labels, and seven "
        "nutrition quantities per 100 g. The number of parsed ingredients "
        "spans 0 to 102 (median 5), and test-set grade supports are "
        "1,076, 1,220, 1,070, 997, and 637 for A through E, so both "
        "length variation and class imbalance are material."
    )
    h2("3.2", "Stage 1: food-type clustering")
    para(
        "The concatenated ingredient and packaging text is embedded with "
        "the all-mpnet-base-v2 encoder [5]. K-means over training "
        "embeddings defines thirty clusters whose granularity matches "
        "Agribalyse categories; a multilayer perceptron "
        "(1024\u2013512\u2013256 units) then learns to predict the cluster "
        "from the embedding. On test data the predictor attains 94.28% "
        "top-1 and 99.62% top-3 agreement with mean posterior entropy "
        "0.067. The full thirty-dimensional posterior is passed onward, "
        "so products near cluster boundaries transmit their ambiguity to "
        "the grader instead of a hard, possibly wrong, assignment."
    )
    h2("3.3", "Salience-first compaction of ingredient text")
    para(
        "Regulation orders ingredient lists by mass, which is uncorrelated "
        "with environmental importance; a high-impact oil can lawfully "
        "appear deep in the list, beyond the region a sentence encoder "
        "attends to most strongly. Before encoding, we therefore score "
        "each parsed ingredient against a curated lexicon of "
        "impact-bearing terms (ruminant meat, tropical oils, cocoa, "
        "concentrated dairy, and similar), sort the list by descending "
        "score, and truncate the rendered string at 32 ingredients or 420 "
        "characters. The operation is deterministic and adds microseconds "
        "of latency, yet it guarantees the encoder reads the tokens that "
        "matter."
    )
    h2("3.4", "Dual-view multilingual embedding")
    para(
        "The compacted declaration is encoded twice with LaBSE [6]. A "
        "sentence view maps the whole string to one 768-dimensional "
        "vector, preserving compositional context. An ingredient view "
        "embeds each ingredient independently and applies element-wise "
        "maximum pooling across the resulting set, acting as an existence "
        "detector: a single high-impact ingredient leaves a trace that no "
        "amount of surrounding benign text can erase. The two views are "
        "concatenated into a 1,536-dimensional representation. Removing "
        "the ingredient view costs 1.1 percentage points of "
        "within-one-grade accuracy in ablation, confirming that the "
        "pooling path, not merely the multilingual encoder, drives the "
        "robustness gain."
    )
    h2("3.5", "Structured product descriptors")
    para(
        "A 228-dimensional engineered vector encodes what the text does "
        "not: 80 packaging-token indicators, 120 category indicators, 20 "
        "label indicators, seven z-scored nutrition quantities, and the "
        "ingredient count. Packaging indicators resolve an intrinsic "
        "ambiguity\u2014about one product in six shares its recipe with a "
        "differently graded twin distinguished only by packaging\u2014and "
        "account for the single largest accuracy increment in our "
        "experiments."
    )
    h2("3.6", "Fusion network and dual-objective output")
    para(
        "Text representation, cluster posterior, and structured vector "
        "are concatenated (1,794 dimensions) and processed by a trunk of "
        "two fully connected layers (512 and 256 units, GELU, dropout "
        "0.3). Two output layers follow. The ordinal layer implements "
        "CORAL [8]: four binary judgements with shared weights whose "
        "cumulative probabilities are monotone by construction. The "
        "categorical layer is a five-way softmax trained with "
        "class-weighted cross-entropy. Their posteriors are combined at "
        "45:55 weight, tuned on validation data. Optimisation uses AdamW "
        "with early stopping on validation accuracy (patience 5) and "
        "restoration of the best checkpoint. Training runs on an Apple "
        "silicon GPU via the MPS backend; a full run completes in tens of "
        "minutes."
    )
    h2("3.7", "Explanation services")
    para(
        "Three services accompany the predictor. (i) Ingredient "
        "sensitivity: each ingredient is deleted in turn, the product is "
        "re-encoded and re-graded, and the signed grade shift is reported "
        "as that ingredient's influence\u2014an attribution computed on "
        "the true inference path rather than a surrogate. (ii) Packaging "
        "counterfactuals: alternative material sets are substituted into "
        "the structured vector, yielding the grade each packaging choice "
        "would earn. (iii) Feature drivers: structured coordinates are "
        "ranked by perturbation influence on the current prediction. The "
        "services are served locally through REST endpoints and an "
        "interactive studio (Fig. 2)."
    )
    h2("3.8", "Baselines and evaluation protocol")
    para(
        "Three alternative graders are trained on identical splits: a "
        "multinomial logistic regression over word-trigram and character "
        "n-gram features plus the cluster posterior and structured "
        "vector; a gradient-boosted tree ensemble [10] over the sparse "
        "text features without the structured vector (isolating the value "
        "of engineered descriptors); and an enhanced tree ensemble over "
        "the full stack with threshold ensembling, hierarchical tier "
        "refinement, and temperature calibration. An earlier text-only "
        "generation of all three families provides the intermediate "
        "reference. Four metrics are reported: exact five-class accuracy; "
        "within-one-grade (adjacent) accuracy; three-tier accuracy after "
        "collapsing A\u2013B, C, and D\u2013E; and macro-averaged F1."
    )

    # ═════════════════════════════════════════════════════════════════════════
    # 4 RESULTS
    # ═════════════════════════════════════════════════════════════════════════
    h1("4", "Results")
    h2("4.1", "The text-only ceiling")
    para(
        "Table 1 shows the intermediate generation of models, which use "
        "only ingredient and packaging text plus the cluster posterior. "
        "Despite spanning three model families, exact accuracy is pinned "
        "between 53.8% and 55.0%\u2014evidence that the remaining error is "
        "informational, not architectural: text does not determine the "
        "grade."
    )
    table(
        "Performance of the text-only model generation on the held-out "
        "test set.",
        ["Model", "Exact accuracy", "Adjacent accuracy", "Three-tier accuracy", "Macro F1"],
        [
            ["Gradient-boosted trees (text only)", "54.96%", "87.72%", "71.54%", "0.549"],
            ["TF\u2013IDF + logistic regression (text only)", "54.86%", "88.30%", "71.64%", "0.550"],
            ["LaBSE sentence embedding + CORAL (text only)", "53.84%", "87.62%", "71.74%", "0.537"],
        ],
    )
    h2("4.2", "Full-pipeline comparison")
    para(
        "Table 2 and Figure 3 report the full pipelines. Every family "
        "benefits from the structured descriptors, and the proposed "
        "fusion network attains the best value on all four metrics: "
        "62.54% exact, 91.82% adjacent, 77.36% three-tier accuracy, and "
        "0.628 macro F1\u2014a 7.6-point exact-accuracy improvement over "
        "the text-only ceiling."
    )
    table(
        "Performance of the full pipelines on the held-out test set.",
        ["Model", "Exact accuracy", "Adjacent accuracy", "Three-tier accuracy", "Macro F1"],
        [
            ["Proposed fusion network (dual-view LaBSE + CORAL)", "62.54%", "91.82%", "77.36%", "0.628"],
            ["Enhanced gradient-boosted ensemble", "61.54%", "91.16%", "76.38%", "0.618"],
            ["TF\u2013IDF + logistic regression (full features)", "59.22%", "90.34%", "75.12%", "0.595"],
            ["Gradient-boosted trees (text only)", "55.02%", "87.70%", "71.86%", "0.550"],
        ],
    )
    h2("4.3", "Decomposition of the improvement")
    para(
        "The gain decomposes into three parts. Attaching the structured "
        "vector to the linear model raises it from 54.9% to 59.2%, so "
        "roughly four points come from packaging, category, label, and "
        "nutrition information alone. Replacing sparse text features with "
        "the dual-view embedding, holding the structured vector fixed, "
        "contributes a further point over the strongest tree ensemble; "
        "the sentence view without max-pooling does not achieve this. The "
        "remaining margin arises from the blended ordinal\u2013categorical "
        "output, which on validation data beats either objective used "
        "alone."
    )
    h2("4.4", "Per-grade behaviour")
    para(
        "Table 3 and Figure 4 detail per-grade metrics for the proposed "
        "model. The extremes are most reliably identified (F1 of 0.724 "
        "for A, 0.680 for E) because their evidence is lexically "
        "explicit; the interior grade C is hardest (F1 0.553), as "
        "expected for the middle of an ordered scale with neighbours on "
        "both sides. The confusion matrix (Figure 5) concentrates 91.8% "
        "of its mass on the diagonal and its immediate neighbours, and "
        "opposite-extreme confusions between A and E amount to 19 cases "
        "in 5,000 (0.4%)."
    )
    table(
        "Per-grade precision, recall, and F1 of the proposed model.",
        ["Grade", "Precision", "Recall", "F1", "Support"],
        [
            ["A", "0.699", "0.750", "0.724", "1,076"],
            ["B", "0.589", "0.622", "0.605", "1,220"],
            ["C", "0.590", "0.520", "0.553", "1,070"],
            ["D", "0.595", "0.560", "0.577", "997"],
            ["E", "0.659", "0.702", "0.680", "637"],
        ],
    )

    # figures for results
    figure(FIG_ARCH,
           "Architecture of the two-stage framework. Stage 1 produces "
           "soft food-type memberships; Stage 2 fuses dual-view text "
           "embeddings, the cluster posterior, and structured product "
           "descriptors in a neural network with paired ordinal and "
           "categorical outputs.")
    figure(FIG_APP,
           "The locally hosted prediction studio grading a white-ham "
           "product (grade D, 97.6% confidence). The interface reports "
           "ingredient and packaging inputs, the grade posterior, Stage 1 "
           "cluster assignment (hams and cured pork), directional feature "
           "drivers, and a natural-language summary.")
    figure(FIG_COMPARE,
           "Exact accuracy, adjacent accuracy, and macro F1 of the four "
           "full pipelines on the test set.")
    figure(FIG_F1,
           "Per-grade F1 of the compared pipelines. Interior grades are "
           "consistently harder than the extremes.")
    figure(FIG_CM,
           "Confusion matrix of the proposed model on the 5,000-product "
           "test set.", width=Inches(4.6))

    # ═════════════════════════════════════════════════════════════════════════
    # 5 DISCUSSION
    # ═════════════════════════════════════════════════════════════════════════
    h1("5", "Discussion")
    para(
        "Read operationally, the numbers support a screening deployment. "
        "Fewer than one prediction in twelve strays beyond a neighbouring "
        "grade, and the three-tier view\u2014the granularity at which "
        "assortment and procurement decisions are actually taken\u2014is "
        "correct 77.4% of the time. The framework is thus suited to "
        "ranking catalogues, flagging outliers, and deciding which "
        "products justify the cost of a full manual LCA, rather than to "
        "certifying individual grades. The explanation layer reinforces "
        "this role: because every grade arrives with ingredient "
        "attributions and packaging counterfactuals, users can inspect, "
        "and if necessary discount, any single prediction."
    )
    para(
        "Several limitations bound the claims. The reference grades "
        "inherit the category-level approximations of the underlying LCA "
        "database, so the model reproduces those approximations rather "
        "than transcending them. The salience lexicon is hand-curated; "
        "an ingredient absent from it receives no promotion, and learned "
        "salience scoring is an obvious next step. Missing nutrition "
        "values are mean-imputed, flattening their influence for the "
        "affected products. Finally, Open Food Facts is European-centred; "
        "generalisation to other labelling regimes and ingredient "
        "vocabularies is untested."
    )

    # ═════════════════════════════════════════════════════════════════════════
    # 6 CONCLUSION
    # ═════════════════════════════════════════════════════════════════════════
    h1("6", "Conclusion")
    para(
        "We asked whether a food product's Eco-Score can be recovered "
        "from package-visible information and answered affirmatively "
        "within screening tolerances: 62.5% exact and 91.8% "
        "within-one-grade agreement on five thousand unseen products. "
        "The decisive ingredients were multi-modality\u2014text alone "
        "plateaus five points lower\u2014, an encoding of ingredient lists "
        "that is robust to their length, and an output construction that "
        "respects the ordinal structure of the target. Because the full "
        "system, including its attribution and counterfactual services, "
        "runs on a single local workstation, adoption requires no "
        "infrastructure beyond the machine on which this study was "
        "performed. Future work will address learned salience scoring, "
        "encoder fine-tuning on the grading objective, calibrated "
        "prediction sets via conformal methods, and cross-regional "
        "validation."
    )

    # ═════════════════════════════════════════════════════════════════════════
    # DECLARATIONS
    # ═════════════════════════════════════════════════════════════════════════
    h1("", "Declarations")
    para("Funding  This research received no external funding.",
         size=10.5, spacing=1.3, space_after=4)
    para("Competing interests  The authors declare no competing interests.",
         size=10.5, spacing=1.3, space_after=4)
    para("Data availability  All product data derive from the public Open "
         "Food Facts database (openfoodfacts.org). Trained models and "
         "evaluation scripts are available from the corresponding author "
         "on reasonable request.",
         size=10.5, spacing=1.3, space_after=4)
    para("Author contributions  All authors contributed to the study "
         "conception, implementation, evaluation, and manuscript "
         "preparation, and approved the final version.",
         size=10.5, spacing=1.3, space_after=12)

    # ═════════════════════════════════════════════════════════════════════════
    # REFERENCES
    # ═════════════════════════════════════════════════════════════════════════
    h1("", "References")
    refs = [
        "ADEME: Eco-Score \u2013 m\u00e9thodologie de calcul de l\u2019affichage "
        "environnemental des produits alimentaires. Technical report, Agence "
        "de la transition \u00e9cologique (2021)",
        "Koch, P., Salou, A.: AGRIBALYSE 3.0: the French agricultural and "
        "food LCI database. Technical report, ADEME (2020)",
        "Julia, C., Hercberg, S.: Development of a new front-of-pack "
        "nutrition label in France: the five-colour Nutri-Score. Public "
        "Health Panorama 3(4), 712\u2013725 (2017)",
        "Reimers, N., Gurevych, I.: Sentence-BERT: sentence embeddings "
        "using siamese BERT-networks. In: Proc. EMNLP-IJCNLP, pp. "
        "3982\u20133992 (2019)",
        "Song, K., Tan, X., Qin, T., Lu, J., Liu, T.-Y.: MPNet: masked and "
        "permuted pre-training for language understanding. In: Proc. "
        "NeurIPS, pp. 16857\u201316867 (2020)",
        "Feng, F., Yang, Y., Cer, D., Arivazhagan, N., Wang, W.: "
        "Language-agnostic BERT sentence embedding. In: Proc. ACL, pp. "
        "878\u2013891 (2022)",
        "Ethayarajh, K.: How contextual are contextualized word "
        "representations? In: Proc. EMNLP-IJCNLP, pp. 55\u201365 (2019)",
        "Cao, W., Mirjalili, V., Raschka, S.: Rank consistent ordinal "
        "regression for neural networks with application to age estimation. "
        "Pattern Recognition Letters 140, 325\u2013331 (2020)",
        "Shi, X., Cao, W., Raschka, S.: Deep neural networks for "
        "rank-consistent ordinal regression based on conditional "
        "probabilities. Pattern Analysis and Applications 26, 941\u2013955 "
        "(2023)",
        "Chen, T., Guestrin, C.: XGBoost: a scalable tree boosting system. "
        "In: Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data "
        "Mining, pp. 785\u2013794 (2016)",
        "Ribeiro, M.T., Singh, S., Guestrin, C.: \u201cWhy should I trust "
        "you?\u201d Explaining the predictions of any classifier. In: Proc. "
        "22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining, "
        "pp. 1135\u20131144 (2016)",
        "Lundberg, S.M., Lee, S.-I.: A unified approach to interpreting "
        "model predictions. In: Proc. NeurIPS, pp. 4765\u20134774 (2017)",
        "Open Food Facts: the free food products database. "
        "https://openfoodfacts.org (accessed 2026)",
    ]
    for i, ref in enumerate(refs, 1):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Cm(0.7)
        p.paragraph_format.first_line_indent = Cm(-0.7)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.15
        r = p.add_run(f"{i}. {ref}")
        r.font.name = "Times New Roman"
        r.font.size = Pt(10)

    REVIEW2.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(f"Journal paper written to {OUT}")


if __name__ == "__main__":
    main()
