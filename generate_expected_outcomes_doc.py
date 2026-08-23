#!/usr/bin/env python3
"""Generate Expected Outcomes Word document (max 2 pages)."""

import subprocess
import sys

def install_docx():
    subprocess.check_call([sys.executable, "-m", "pip", "install", "python-docx", "--quiet"])

try:
    from docx import Document
    from docx.shared import Pt, RGBColor, Inches
    from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
except ImportError:
    install_docx()
    from docx import Document
    from docx.shared import Pt, RGBColor, Inches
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
title = doc.add_heading('Expected Outcomes', level=1)
title.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER

# Introduction
doc.add_paragraph(
    "This research is expected to deliver quantitative performance outcomes, qualitative system "
    "capabilities, and actionable scientific insights that advance the field of AI-driven "
    "sustainability assessment. The outcomes demonstrate both technical excellence and practical "
    "applicability for real-world decision-making."
)

doc.add_paragraph()

# Section 1: Quantitative Performance Outcomes
add_heading_custom(doc, '1. Quantitative Performance Outcomes', level=2)

doc.add_paragraph(
    "The proposed system achieves multi-metric evaluation that reflects different stakeholder needs:"
)

# Metrics table
table = doc.add_table(rows=6, cols=3)
table.style = 'Light Grid Accent 1'

header_cells = table.rows[0].cells
header_cells[0].text = 'Metric'
header_cells[1].text = 'Expected Range'
header_cells[2].text = 'Importance'

metrics = [
    (
        'Exact 5-Class Accuracy',
        '58-61%',
        'Measures precise A-E grade matching. Reflects complexity of ordinal environmental scoring.'
    ),
    (
        'Adjacent Accuracy',
        '88-92%',
        'Critical operational metric: predictions within ±1 grade. Shows model ranks products correctly along environmental axis, minimizing severe errors.'
    ),
    (
        '3-Tier Accuracy (Good/Mid/Bad)',
        '74-77%',
        'Consumer decision metric. Matches real-world buy/maybe/avoid choices. Higher than exact accuracy due to tier collapse.'
    ),
    (
        'Macro F1 Score',
        '0.58-0.62',
        'Balanced performance across imbalanced grade classes. Ensures no single grade is neglected.'
    ),
    (
        'Stage 1 Cluster Accuracy',
        '93-95%',
        'Validates semantic preprocessing quality. High accuracy ensures Stage 2 receives strong commodity family signals.'
    )
]

for i, (metric, expected, importance) in enumerate(metrics, 1):
    row_cells = table.rows[i].cells
    row_cells[0].text = metric
    row_cells[1].text = expected
    row_cells[2].text = importance

doc.add_paragraph()

add_heading_custom(doc, 'Why Multiple Metrics Matter', level=3)
doc.add_paragraph(
    "Single-metric evaluation (e.g., only exact accuracy) understates system utility. A 60% exact "
    "accuracy might seem modest, but 90% adjacent accuracy reveals the model rarely makes two-grade "
    "errors. For a sustainability screening tool, near-misses are acceptable; catastrophic "
    "misclassifications (predicting A when true grade is E) are not. The adjacent and tier metrics "
    "capture this operational reality."
)

doc.add_paragraph()

# Section 2: Ablation and Comparative Insights
add_heading_custom(doc, '2. Ablation and Comparative Study Outcomes', level=2)

add_heading_custom(doc, 'Structured Feature Contribution', level=3)
doc.add_paragraph(
    "Controlled ablation isolates the value of adding 224 structured features (packaging tokens, "
    "category, labels, nutrition) beyond text-only prediction:"
)
doc.add_paragraph(
    "• Text-Only Baseline (TF-IDF + soft_probs): ~55% accuracy"
)
doc.add_paragraph(
    "• Enhanced Model (+ structured features): ~60% accuracy"
)
doc.add_paragraph(
    "• Net Gain: +5 percentage points"
)
doc.add_paragraph(
    "This empirically validates that packaging and structured metadata resolve lexical ambiguities "
    "where ingredient text alone is insufficient."
)

add_heading_custom(doc, 'Product Names vs. Ingredients (Controlled Study)', level=3)
doc.add_paragraph(
    "Parallel pipelines with identical architecture but different text inputs quantify information "
    "gain from detailed formulations:"
)
doc.add_paragraph(
    "• Ingredients + Packaging: Stage 1 accuracy ~94%, Stage 2 accuracy ~60%, adjacent ~91%"
)
doc.add_paragraph(
    "• Product Names + Packaging: Stage 1 accuracy ~56%, Stage 2 accuracy ~58%, adjacent ~89%"
)
doc.add_paragraph(
    "Outcome: Names achieve similar coarse accuracy but fail at semantic clustering. Ingredient "
    "formulations provide information names cannot recover, confirming the necessity of constituent-based "
    "analysis for precise environmental assessment."
)

add_heading_custom(doc, 'Model Architecture Comparison', level=3)
doc.add_paragraph(
    "Benchmarking four architectures reveals design insights:"
)
doc.add_paragraph(
    "1. XGBoost Enhanced (TF-IDF + structured): Best overall (~60% exact, ~91% adjacent)"
)
doc.add_paragraph(
    "2. XGBoost Baseline (TF-IDF only): Strong baseline (~55%)"
)
doc.add_paragraph(
    "3. TF-IDF + Logistic Regression: Linear model ceiling (~55%)"
)
doc.add_paragraph(
    "4. LaBSE + CORAL (dense embeddings): Underperforms (~54%) despite semantic strength"
)
doc.add_paragraph(
    "Key Insight: For tabular-text sustainability hybrids, sparse boosting trees outperform dense "
    "transformer embeddings because explicit packaging tokens (preserved in TF-IDF, lost in LaBSE) "
    "resolve critical conflicts."
)

doc.add_paragraph()

# Section 3: Qualitative System Capabilities
add_heading_custom(doc, '3. Qualitative System Capabilities', level=2)

doc.add_paragraph(
    "Beyond accuracy metrics, the system delivers operational capabilities:"
)

doc.add_paragraph(
    "a) Interactive Decision Support: Real-time prediction with confidence estimates and tier "
    "classification for quick consumer/retailer decisions"
)

doc.add_paragraph(
    "b) Explainable Predictions: SHAP-based feature attribution identifies top drivers "
    "(e.g., 'palm oil', 'plastic tray') with human-readable labels"
)

doc.add_paragraph(
    "c) Ingredient Sensitivity Analysis: Leave-one-out ablation answers reformulation questions: "
    "'What if we remove palm oil?' or 'How does switching to glass packaging affect the score?'"
)

doc.add_paragraph(
    "d) Natural Language Summaries: Consumer-friendly narratives like 'This product received "
    "Eco-Score C (mid-tier) mainly due to plastic packaging and high fat content.'"
)

doc.add_paragraph(
    "e) Production-Ready Deployment: FastAPI REST endpoints, React dashboard, and CLI tools with "
    "<100ms prediction latency"
)

doc.add_paragraph(
    "f) Reproducible Benchmarks: JSON result files, confusion matrices, per-class F1 plots for "
    "scientific transparency"
)

doc.add_paragraph()

# Section 4: Scientific Contributions
add_heading_custom(doc, '4. Scientific Insights and Contributions', level=2)

add_heading_custom(doc, '4.1 Packaging is Not Optional', level=3)
doc.add_paragraph(
    "Approximately 16% of products share identical ingredient text but receive different Eco-Scores "
    "due to packaging differences. This empirical finding proves that ingredient-only models are "
    "systematically incomplete for environmental grading. The structured packaging token encoding "
    "(80-dimensional multi-hot features) is the mechanism that resolves these conflicts."
)

add_heading_custom(doc, '4.2 Ordinal Framing Improves Decision Quality', level=3)
doc.add_paragraph(
    "Adjacent accuracy (90%+) and 3-tier collapse (75%+) metrics better reflect real-world utility "
    "than exact 5-class accuracy alone. Environmental grades are inherently ordinal; respecting "
    "this structure via CORAL loss reduces severe misclassifications that would undermine user trust."
)

add_heading_custom(doc, '4.3 Sparse Features vs. Dense Embeddings', level=3)
doc.add_paragraph(
    "LaBSE's 768-d dense embeddings underperform TF-IDF + XGBoost despite stronger semantic capacity. "
    "Reason: Dense vectors compress explicit packaging tokens (plastic, glass, recyclable) that are "
    "decisive for environmental scoring. This architecture-data fit insight has practical implications "
    "for sustainability ML system design."
)

add_heading_custom(doc, '4.4 Algorithmic Proxy for Complex Official Formulas', level=3)
doc.add_paragraph(
    "The system demonstrates that a carefully designed ML proxy can achieve 90%+ adjacent accuracy "
    "on official Eco-Score labels—accurate enough for screening, ranking, and consumer guidance where "
    "full life-cycle assessment is impractical. This validates the feasibility of scalable algorithmic "
    "sustainability tracking."
)

add_heading_custom(doc, '4.5 From Classification to Reformulation Advisor', level=3)
doc.add_paragraph(
    "LOO ingredient ablation transforms the system from a passive classifier into an active "
    "reformulation advisor. Manufacturers can simulate recipe changes; consumers understand which "
    "components drive impact. This operationalizes explainability beyond static feature attribution."
)

doc.add_paragraph()

# Section 5: Practical Impact
add_heading_custom(doc, '5. Expected Practical Impact', level=2)

doc.add_paragraph(
    "For Consumers: Transparent environmental scoring with plain-English explanations. Ability to "
    "compare products and understand why one scores better than another."
)

doc.add_paragraph(
    "For Manufacturers: Reformulation guidance identifying high-impact ingredients and packaging "
    "choices. Simulate changes before costly R&D investment."
)

doc.add_paragraph(
    "For Retailers: Bulk screening tool to identify low-scoring products in catalog. Integration via "
    "REST API into existing inventory systems."
)

doc.add_paragraph(
    "For Researchers: Reproducible benchmark, open methodology, and ablation studies for future work "
    "on sustainability ML."
)

doc.add_paragraph()

# Limitations
add_heading_custom(doc, '6. Known Limitations (Transparent Reporting)', level=2)

doc.add_paragraph(
    "• Geographic Scope: Trained on France-sourced products with English text; generalization to "
    "other regions requires retraining"
)

doc.add_paragraph(
    "• Proxy vs. Official Score: System is an algorithmic approximation, not a replacement for "
    "certified life-cycle assessment"
)

doc.add_paragraph(
    "• Accuracy Ceiling: ~60% exact accuracy reflects inherent complexity; not all products can be "
    "precisely graded from text alone"
)

doc.add_paragraph(
    "• Category Granularity: Works best for common product categories with sufficient training examples"
)

doc.add_paragraph()

# Summary
add_heading_custom(doc, '7. Summary: Why These Outcomes Matter', level=2)

doc.add_paragraph(
    "The expected outcomes demonstrate that rigorous system design, multi-metric evaluation, and "
    "integrated explainability can transform sustainability prediction from an academic exercise into "
    "a practical decision-support tool. The combination of 90%+ adjacent accuracy, ingredient sensitivity "
    "analysis, controlled comparative studies, and production deployment distinguishes this work from "
    "typical ML projects that report single-metric test accuracy without actionable insights."
)

doc.add_paragraph()

doc.add_paragraph(
    "These outcomes collectively validate that AI-driven sustainability assessment can be both "
    "scientifically rigorous and operationally useful, bridging the gap between complex environmental "
    "science and consumer-facing applications."
)

# Save
output_path = '/Users/yugesh/Documents/AI/case study/Expected_Outcomes.docx'
doc.save(output_path)
print(f"✓ Generated: {output_path}")
