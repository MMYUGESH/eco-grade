#!/usr/bin/env python3
"""Generate Novelty Justification Word document."""

import subprocess
import sys

def install_docx():
    subprocess.check_call([sys.executable, "-m", "pip", "install", "python-docx", "--quiet"])

try:
    from docx import Document
    from docx.shared import Pt, RGBColor
    from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
except ImportError:
    install_docx()
    from docx import Document
    from docx.shared import Pt, RGBColor
    from docx.enum.text import WD_PARAGRAPH_ALIGNMENT

def set_font(doc):
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Arial'
    font.size = Pt(11)

def add_heading_custom(doc, text, level=1):
    heading = doc.add_heading(text, level=level)
    heading.alignment = WD_PARAGRAPH_ALIGNMENT.LEFT
    return heading

# Create document
doc = Document()
set_font(doc)

# Title
title = doc.add_heading('Novelty Justification', level=1)
title.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER

# Introduction
doc.add_paragraph(
    "The novelty of this research lies in its system design, rigorous experimental evaluation, "
    "and the integration of multiple components into a comprehensive decision-support framework "
    "for environmental sustainability assessment. While the individual machine learning techniques "
    "employed (XGBoost, CORAL ordinal loss, TF-IDF, sentence transformers, SHAP) are established "
    "methods, the contribution emerges from how these components are architecturally combined, "
    "rigorously evaluated, and deployed to address real-world sustainability challenges."
)

doc.add_paragraph()

# Contribution 1
add_heading_custom(doc, '1. Context-Aware Multi-Modal Text Mining', level=2)
doc.add_paragraph(
    "Traditional food product classification systems treat products as monolithic entities defined "
    "by their names or ingredient lists alone. This research introduces a context-aware approach "
    "that evaluates environmental footprint holistically by analyzing:"
)
doc.add_paragraph(
    "• The food matrix (detailed ingredient formulations)",
    style='List Bullet'
)
doc.add_paragraph(
    "• Containment vessel (packaging materials and formats)",
    style='List Bullet'
)
doc.add_paragraph(
    "• Product category context",
    style='List Bullet'
)
doc.add_paragraph(
    "• Certification labels (organic, fair trade, etc.)",
    style='List Bullet'
)
doc.add_paragraph(
    "• Nutritional composition",
    style='List Bullet'
)

doc.add_paragraph(
    "This transforms the task from basic text classification into a multi-modal text-mining system "
    "that captures the complex interplay between recipe composition, packaging choices, and "
    "sustainability outcomes. The two-stage architecture explicitly encodes this holistic view:"
)

doc.add_paragraph(
    "• Stage 1: Semantic clustering of ingredient-packaging combinations into 30 commodity families",
    style='List Bullet'
)
doc.add_paragraph(
    "• Stage 2: Ordinal environmental grading using text features, cluster probabilities, and "
    "224 structured metadata features",
    style='List Bullet'
)

doc.add_paragraph()

# Contribution 2
add_heading_custom(doc, '2. Resolving Lexical Ambiguity Through Structured Features', level=2)
doc.add_paragraph(
    "A key scientific insight from this work is the empirical demonstration that ingredient text alone "
    "is systematically ambiguous for environmental grading. Through careful analysis of the dataset, "
    "we identified that approximately 16% of products share identical ingredient lists but receive "
    "different Eco-Score grades, with packaging materials being the primary differentiating factor."
)

doc.add_paragraph(
    "This finding proves that the model is not merely memorizing ingredient n-grams; instead, it "
    "actively resolves semantic conflicts by integrating structured packaging tokens, category information, "
    "and nutritional features. The system uses explicit multi-hot encoding of 80 top packaging materials, "
    "enabling fine-grained differentiation that would be lost in pure dense-embedding approaches."
)

doc.add_paragraph(
    "This contribution addresses a fundamental challenge in sustainability text mining: how to handle "
    "cases where lexically identical products have different environmental footprints due to external "
    "factors not captured in the ingredient text."
)

doc.add_paragraph()

# Contribution 3
add_heading_custom(doc, '3. Controlled Experimental Design: Ingredient Formulations vs. Product Names', level=2)
doc.add_paragraph(
    "To rigorously quantify the information gain from detailed ingredient text, this research implements "
    "a controlled comparative study with methodological rigor:"
)

doc.add_paragraph(
    "• Two experimental arms use identical Stage 1 → Stage 2 architecture",
    style='List Bullet'
)
doc.add_paragraph(
    "• The only variable is the text source: full ingredient formulations vs. product names",
    style='List Bullet'
)
doc.add_paragraph(
    "• All other components (MPNet encoder, MLP classifier, XGBoost ensemble, CORAL ordinal loss, "
    "structured features) remain constant",
    style='List Bullet'
)

doc.add_paragraph(
    "This experimental design isolates the effect of text input modality while controlling for "
    "architectural differences, providing definitive evidence about the value of constituent-based "
    "analysis over proxy-based estimation. The results demonstrate that:"
)

doc.add_paragraph(
    "• Product names achieve far lower semantic clustering accuracy, indicating they cannot reliably "
    "recover commodity family information that ingredient lists provide",
    style='List Bullet'
)
doc.add_paragraph(
    "• Names are marketing proxies that omit recipe details, sourcing information, and packaging "
    "specifics that drive environmental impact",
    style='List Bullet'
)
doc.add_paragraph(
    "• The same architectural stack applied to names vs. ingredients provides a fair baseline for "
    "quantifying the necessity of detailed formulation data",
    style='List Bullet'
)

doc.add_paragraph(
    "This methodological contribution establishes a replicable framework for evaluating text modality "
    "choices in sustainability prediction tasks."
)

doc.add_paragraph()

# Contribution 4
add_heading_custom(doc, '4. Ingredient Sensitivity Analysis Through Systematic Ablation', level=2)
doc.add_paragraph(
    "Beyond static prediction and explanation, this system introduces interactive ingredient sensitivity "
    "analysis using leave-one-ingredient-out (LOO) ablation. This capability goes beyond traditional "
    "SHAP feature attribution by answering counterfactual product reformulation questions:"
)

doc.add_paragraph(
    "• What happens to the environmental grade if palm oil is removed?",
    style='List Bullet'
)
doc.add_paragraph(
    "• Which ingredient contributes most to the current low score?",
    style='List Bullet'
)
doc.add_paragraph(
    "• How does removing plastic packaging affect confidence and predicted tier?",
    style='List Bullet'
)

doc.add_paragraph(
    "The system implements this at two levels:"
)

doc.add_paragraph(
    "1. Single-product analysis: Real-time ablation during prediction to show per-ingredient confidence deltas",
    style='List Number'
)
doc.add_paragraph(
    "2. Aggregate analysis: Stratified sampling across test set to identify per-grade high-impact ingredients",
    style='List Number'
)

doc.add_paragraph(
    "This transforms the system from a passive classifier into an active reformulation advisor, "
    "enabling manufacturers to simulate recipe changes and consumers to understand which specific "
    "components drive environmental impact. The ablation methodology is computationally efficient "
    "and integrated directly into the inference pipeline rather than being a post-hoc analysis tool."
)

doc.add_paragraph()

# Contribution 5
add_heading_custom(doc, '5. Integrated Explainable Decision-Support Framework', level=2)
doc.add_paragraph(
    "The primary system-level contribution is the integration of multiple capabilities into a unified, "
    "deployable decision-support platform:"
)

doc.add_paragraph(
    "a) Ordinal Prediction: CORAL-based XGBoost ensemble that respects A–E ordering, with three "
    "evaluation metrics (exact 5-class accuracy, adjacent-grade accuracy, and 3-tier collapse) "
    "that reflect different stakeholder decision needs",
    style='List Bullet'
)
doc.add_paragraph(
    "b) Confidence Estimation: Multi-level confidence signals including maximum class probability, "
    "CORAL rank probabilities, and Stage 1 cluster assignment certainty",
    style='List Bullet'
)
doc.add_paragraph(
    "c) SHAP-Based Local Explanations: Top feature drivers with human-readable labels that map "
    "model feature names (e.g., 'word:palm', 'pkg:plastic', 'nutri:fat_100g') to natural language",
    style='List Bullet'
)
doc.add_paragraph(
    "d) Natural Language Narrative Summaries: Template-based generation that produces consumer-friendly "
    "explanations like 'The grade is moderately driven by the presence of palm oil and plastic tray packaging'",
    style='List Bullet'
)
doc.add_paragraph(
    "e) Interactive Reformulation Analysis: LOO ingredient ablation integrated into prediction workflow",
    style='List Bullet'
)
doc.add_paragraph(
    "f) Comparative Model Benchmarking: Systematic comparison of four architectural variants to "
    "isolate the contribution of structured features, dense embeddings, and ordinal learning",
    style='List Bullet'
)

doc.add_paragraph(
    "The system is deployed as:"
)

doc.add_paragraph(
    "• FastAPI REST endpoints for programmatic integration",
    style='List Bullet'
)
doc.add_paragraph(
    "• Interactive React dashboard with real-time prediction, SHAP visualization, and preset test fixtures",
    style='List Bullet'
)
doc.add_paragraph(
    "• Command-line tools for batch processing and research workflows",
    style='List Bullet'
)

doc.add_paragraph(
    "This end-to-end integration distinguishes the work from typical ML projects that report "
    "accuracy on a held-out test set without deploying explainability, confidence estimation, "
    "or decision support capabilities."
)

doc.add_paragraph()

# Contribution 6
add_heading_custom(doc, '6. Empirical Insight: Model Architecture–Data Fit for Sustainability Tasks', level=2)
doc.add_paragraph(
    "The comparative evaluation reveals an important empirical finding for hybrid tabular-text tasks "
    "in sustainability domains: sparse feature representations with gradient-boosted trees outperform "
    "dense multilingual embeddings when explicit structured tokens carry decisive signal."
)

doc.add_paragraph(
    "Specifically, the LaBSE-based approach (768-dimensional dense sentence embeddings) underperforms "
    "the TF-IDF + XGBoost approach despite LaBSE's stronger semantic generalization capacity. The reason "
    "is architectural: dense embeddings compress ingredient and packaging text into fixed-length vectors, "
    "losing the explicit multi-hot packaging tokens (e.g., 'plastic', 'glass', 'recyclable') that are "
    "critical for resolving the ~16% of products with identical ingredient text but different grades."
)

doc.add_paragraph(
    "Gradient-boosted trees operating on sparse TF-IDF + structured features retain these explicit "
    "tokens and can model non-linear interactions (e.g., same ingredient × different packaging → "
    "different grade) through tree splits. This finding has practical implications for sustainability "
    "ML system design: when structured metadata is available and decisive, sparse boosting assemblies "
    "may be preferable to heavy transformer-based approaches."
)

doc.add_paragraph()

# Summary
add_heading_custom(doc, 'Summary: What This System Enables', level=2)
doc.add_paragraph(
    "The novelty of this work lies not in inventing new machine learning algorithms, but in demonstrating "
    "what becomes possible when established techniques are rigorously integrated and evaluated:"
)

doc.add_paragraph(
    "1. A highly accurate algorithmic proxy for complex official sustainability scoring formulas, "
    "enabling scalable environmental tracking where full life-cycle assessment is impractical",
    style='List Number'
)
doc.add_paragraph(
    "2. Empirical quantification of the information gain from detailed formulation text vs. product "
    "name proxies under controlled experimental conditions",
    style='List Number'
)
doc.add_paragraph(
    "3. Resolution of systematic lexical ambiguities in ingredient text through structured packaging "
    "and category features",
    style='List Number'
)
doc.add_paragraph(
    "4. Interactive reformulation guidance for manufacturers and actionable explanations for consumers, "
    "not just static classification",
    style='List Number'
)
doc.add_paragraph(
    "5. A deployable, production-ready system with REST API, web dashboard, and command-line tools",
    style='List Number'
)

doc.add_paragraph()
doc.add_paragraph(
    "These contributions collectively transform environmental impact prediction from a classification "
    "exercise into a comprehensive decision-support framework that addresses real stakeholder needs "
    "in the food sustainability domain."
)

# Save
doc.save('/Users/yugesh/Documents/AI/case study/Novelty_Justification.docx')
print("✓ Generated: Novelty_Justification.docx")
