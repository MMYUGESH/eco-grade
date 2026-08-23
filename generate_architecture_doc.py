#!/usr/bin/env python3
"""Generate Architectural Design Word document with flow diagrams and clear explanations."""

import subprocess
import sys

def install_docx():
    subprocess.check_call([sys.executable, "-m", "pip", "install", "python-docx", "--quiet"])

try:
    from docx import Document
    from docx.shared import Pt, RGBColor, Inches
    from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
    from docx.oxml.ns import qn
except ImportError:
    install_docx()
    from docx import Document
    from docx.shared import Pt, RGBColor, Inches
    from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
    from docx.oxml.ns import qn

def set_font(doc):
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Arial'
    font.size = Pt(11)

def add_heading_custom(doc, text, level=1):
    heading = doc.add_heading(text, level=level)
    heading.alignment = WD_PARAGRAPH_ALIGNMENT.LEFT
    return heading

def add_box_text(doc, text, bg_color='E8F4F8'):
    """Add a text box with background color for highlighting key concepts."""
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.5)
    p.paragraph_format.right_indent = Inches(0.5)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(text)
    run.font.size = Pt(10)
    run.font.italic = True
    # Note: Background shading would require more complex XML manipulation
    return p

# Create document
doc = Document()
set_font(doc)

# Title
title = doc.add_heading('Architectural Design for Proposed System', level=1)
title.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER

# Overview
add_heading_custom(doc, 'System Overview', level=2)
doc.add_paragraph(
    "The proposed system is a two-stage machine learning pipeline designed to predict environmental "
    "sustainability grades (Eco-Score: A to E) for food products using multi-modal inputs. The "
    "architecture separates semantic understanding from ordinal prediction, combining deep text "
    "embeddings with structured feature engineering for robust and explainable environmental assessment."
)

doc.add_paragraph()

# High-Level Architecture
add_heading_custom(doc, '1. High-Level Architecture Flow', level=2)

doc.add_paragraph(
    "The system follows a modular, two-stage design:"
)

# ASCII-style flow diagram
flow_diagram = """
┌─────────────────────────────────────────────────────────────────────┐
│                         INPUT LAYER                                  │
├─────────────────────────────────────────────────────────────────────┤
│  • Ingredient Text (e.g., "wheat flour, palm oil, sugar...")        │
│  • Packaging String (e.g., "plastic, bag, recyclable")              │
│  • Product Category (e.g., "Biscuits", "Olive oils")                │
│  • Certification Labels (e.g., "organic, fair trade")               │
│  • Nutrition per 100g (calories, protein, fat, carbs)               │
└─────────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────────┐
│                    STAGE 1: SEMANTIC CLUSTERING                      │
├─────────────────────────────────────────────────────────────────────┤
│  1. Combine ingredients + packaging → stage1_text                   │
│  2. Encode with MPNet (768-d sentence embedding)                    │
│  3. Feed to MLP classifier (1024→512→256→30)                        │
│  4. Output: 30-dimensional soft cluster probabilities               │
│                                                                       │
│  Purpose: Map diverse ingredient lists to semantic commodity         │
│           families (e.g., "Dark chocolates", "Virgin olive oils")   │
└─────────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────────┐
│                STAGE 2: ORDINAL ECO-GRADE PREDICTION                │
├─────────────────────────────────────────────────────────────────────┤
│  Feature Engineering:                                                │
│    • TF-IDF vectors (word + character n-grams)                      │
│    • Stage 1 soft probabilities (30-d)                              │
│    • Structured features (224-d):                                    │
│       - Multi-hot packaging tokens (80)                              │
│       - Category buckets (120)                                       │
│       - Label tags (20)                                              │
│       - Nutrition z-scores (4)                                       │
│                                                                       │
│  Model: XGBoost ensemble with CORAL ordinal loss                    │
│  Output: Grade (A-E), Confidence, Tier (Good/Mid/Bad)               │
└─────────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────────┐
│                    EXPLAINABILITY LAYER                              │
├─────────────────────────────────────────────────────────────────────┤
│  • SHAP feature attribution (top 12 drivers)                         │
│  • Leave-one-out ingredient ablation                                 │
│  • Natural language narrative generation                             │
│  • Confidence breakdown by grade tier                                │
└─────────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────────┐
│                      DEPLOYMENT LAYER                                │
├─────────────────────────────────────────────────────────────────────┤
│  • FastAPI REST endpoints (/predict, /explain, /compare)            │
│  • React dashboard (interactive UI)                                  │
│  • Command-line tools (batch processing)                             │
└─────────────────────────────────────────────────────────────────────┘
"""

para = doc.add_paragraph(flow_diagram)
para.style = 'Normal'
para_format = para.paragraph_format
para_format.left_indent = Inches(0.3)
run = para.runs[0]
run.font.name = 'Courier New'
run.font.size = Pt(8)

doc.add_paragraph()

# Detailed Component Breakdown
add_heading_custom(doc, '2. Stage 1 - Semantic Clustering Engine', level=2)

add_heading_custom(doc, '2.1 What It Does', level=3)
doc.add_paragraph(
    "Stage 1 acts as a semantic preprocessor that maps long, variable-length ingredient lists "
    "into a compact 30-dimensional cluster probability vector. Think of it as grouping thousands "
    "of unique products into 30 'commodity families' like chocolate products, olive oils, dairy, etc."
)

add_heading_custom(doc, '2.2 How Data Flows Through Stage 1', level=3)

doc.add_paragraph("Step 1: Text Preparation", style='Heading 4')
doc.add_paragraph(
    "• Input: Raw ingredient text (e.g., 'Pâte de cacao 66%, sucre de canne, beurre de cacao') "
    "+ packaging (e.g., 'metal, recyclable, cardboard')"
)
doc.add_paragraph(
    "• Cleaning: Remove special characters, normalize whitespace, lowercase"
)
doc.add_paragraph(
    "• Combine: stage1_text = cleaned_ingredients + ' ' + cleaned_packaging"
)

doc.add_paragraph("Step 2: Semantic Encoding", style='Heading 4')
doc.add_paragraph(
    "• Encoder: MPNet (Microsoft's all-mpnet-base-v2 sentence transformer)"
)
doc.add_paragraph(
    "• Process: Each stage1_text → 768-dimensional dense embedding"
)
doc.add_paragraph(
    "• Why MPNet: Excellent at capturing semantic similarity across paraphrases and multilingual text"
)

doc.add_paragraph("Step 3: Cluster Classification", style='Heading 4')
doc.add_paragraph(
    "• Neural Network: Multi-layer perceptron with hidden layers [1024, 512, 256]"
)
doc.add_paragraph(
    "• Output: 30-way softmax probabilities (soft_probs)"
)
doc.add_paragraph(
    "• Example output: [0.02, 0.85, 0.03, ..., 0.01] where 0.85 means 85% confidence in cluster 1 "
    "(e.g., 'Chocolate spreads & biscuits')"
)

add_heading_custom(doc, '2.3 Technical Core - Why Clustering Matters', level=3)
p = doc.add_paragraph()
p.add_run("Key Insight: ").bold = True
p.add_run(
    "Ingredient lists are highly variable but semantically similar products cluster naturally. "
    "A 'dark chocolate bar' and 'chocolate spread' use different recipes but share commodity context. "
    "Stage 1 captures this latent structure, reducing thousands of unique ingredient combinations "
    "into 30 interpretable groups that Stage 2 uses as features."
)

doc.add_paragraph(
    "Performance: Stage 1 achieves 94.28% top-1 accuracy on the test set, meaning it almost always "
    "assigns products to the correct commodity family. This strong semantic preprocessing is crucial "
    "for Stage 2's success."
)

doc.add_paragraph()

# Stage 2
add_heading_custom(doc, '3. Stage 2 - Ordinal Eco-Grade Prediction', level=2)

add_heading_custom(doc, '3.1 What It Does', level=3)
doc.add_paragraph(
    "Stage 2 takes multiple feature representations (text, cluster probabilities, structured metadata) "
    "and predicts environmental grades A–E using ordinal classification. Unlike standard multi-class "
    "classification, ordinal methods respect grade ordering (A < B < C < D < E), making predictions "
    "smoother and reducing severe misclassifications."
)

add_heading_custom(doc, '3.2 How Data Flows Through Stage 2', level=3)

doc.add_paragraph("Step 1: Feature Engineering - Text Features", style='Heading 4')
doc.add_paragraph(
    "• TF-IDF Vectorization: Convert ingredient + packaging text into sparse numeric vectors"
)
doc.add_paragraph(
    "  - Word n-grams: Capture phrases like 'palm oil', 'organic wheat'"
)
doc.add_paragraph(
    "  - Character n-grams: Handle typos, multilingual variations (e.g., 'huile', 'öl', 'oil')"
)
doc.add_paragraph(
    "• Why TF-IDF: Preserves explicit token presence (e.g., 'plastic', 'palm') that matters for "
    "environmental scoring. Dense embeddings would compress these away."
)

doc.add_paragraph("Step 2: Feature Engineering - Structured Features (224 dimensions)", style='Heading 4')

# Structured features table
table = doc.add_table(rows=5, cols=3)
table.style = 'Light Grid Accent 1'
table.autofit = False
table.allow_autofit = False

# Header
header_cells = table.rows[0].cells
header_cells[0].text = 'Feature Block'
header_cells[1].text = 'Dimensions'
header_cells[2].text = 'What It Captures'

# Data rows
data = [
    ('Packaging Tokens', '~80', 'Multi-hot encoding of materials: plastic, glass, metal, recyclable, etc.'),
    ('Category Buckets', '~120', 'Product category groups (e.g., chocolates, oils, meats)'),
    ('Label Tags', '~20', 'Certifications: organic, fair trade, palm-free, vegan, etc.'),
    ('Nutrition Z-scores', '4', 'Standardized calories, protein, fat, carbohydrates per 100g')
]

for i, (feat, dim, desc) in enumerate(data, 1):
    row_cells = table.rows[i].cells
    row_cells[0].text = feat
    row_cells[1].text = dim
    row_cells[2].text = desc

doc.add_paragraph()

doc.add_paragraph("Step 3: Feature Concatenation", style='Heading 4')
doc.add_paragraph(
    "All feature blocks are combined into a single feature matrix:"
)
doc.add_paragraph(
    "  Final Features = TF-IDF (sparse) + Soft Probs (30-d) + Structured (224-d)"
)

doc.add_paragraph("Step 4: Model Training with CORAL Ordinal Loss", style='Heading 4')
doc.add_paragraph(
    "• Base Learner: XGBoost (gradient-boosted decision trees)"
)
doc.add_paragraph(
    "• Ordinal Framework: CORAL (Consistent Rank Logits)"
)
doc.add_paragraph(
    "  - Instead of predicting 5 classes independently, CORAL learns 4 thresholds: "
    "P(grade > A), P(grade > B), P(grade > C), P(grade > D)"
)
doc.add_paragraph(
    "  - Final grade = threshold crossing pattern"
)
doc.add_paragraph(
    "• Ensemble: Multiple XGBoost models trained with different ordinal cutoffs, averaged for robustness"
)

doc.add_paragraph("Step 5: Prediction Output", style='Heading 4')
doc.add_paragraph(
    "For a given product, Stage 2 outputs:"
)
doc.add_paragraph(
    "• Predicted Grade: A, B, C, D, or E"
)
doc.add_paragraph(
    "• Confidence: Maximum class probability (0–100%)"
)
doc.add_paragraph(
    "• Tier: Good (A–B), Mid (C), or Bad (D–E) for consumer-friendly decisions"
)
doc.add_paragraph(
    "• Class Probabilities: Full distribution over all 5 grades"
)
doc.add_paragraph(
    "• CORAL Rank Probabilities: Threshold crossing probabilities for ordinal interpretation"
)

add_heading_custom(doc, '3.3 Technical Core - Why This Architecture Works', level=3)

p = doc.add_paragraph()
p.add_run("Multi-Modal Fusion: ").bold = True
p.add_run(
    "Environmental impact is not determined by ingredients alone. The same recipe in plastic vs. "
    "glass packaging can receive different grades. By fusing text (TF-IDF), semantic context "
    "(Stage 1 clusters), and explicit structured features (packaging tokens, labels, nutrition), "
    "the model captures the full product context."
)

doc.add_paragraph()

p = doc.add_paragraph()
p.add_run("Ordinal Awareness: ").bold = True
p.add_run(
    "CORAL ordinal loss ensures the model understands grade ordering. Predicting B when the true "
    "grade is A is a 'near-miss', but predicting E would be a catastrophic error. Ordinal methods "
    "penalize violations of this ranking structure."
)

doc.add_paragraph()

p = doc.add_paragraph()
p.add_run("Handling Ambiguity: ").bold = True
p.add_run(
    "Approximately 16% of products in the dataset share identical ingredient text but receive "
    "different Eco-Scores due to packaging differences. The structured feature block (especially "
    "the 80-dimensional packaging token encoding) explicitly resolves these conflicts that text-only "
    "models cannot handle."
)

doc.add_paragraph()

# Explainability
add_heading_custom(doc, '4. Explainability Layer', level=2)

add_heading_custom(doc, '4.1 What It Does', level=3)
doc.add_paragraph(
    "The explainability layer transforms opaque model predictions into actionable insights by "
    "identifying which features drove the predicted grade and how changing ingredients would "
    "affect the outcome."
)

add_heading_custom(doc, '4.2 How Explanations Are Generated', level=3)

doc.add_paragraph("SHAP Feature Attribution", style='Heading 4')
doc.add_paragraph(
    "• Method: SHAP (SHapley Additive exPlanations) computes each feature's contribution to the prediction"
)
doc.add_paragraph(
    "• Process:"
)
doc.add_paragraph(
    "  1. For each feature, calculate how much it pushes the prediction toward higher or lower grades"
)
doc.add_paragraph(
    "  2. Rank features by absolute SHAP value (impact magnitude)"
)
doc.add_paragraph(
    "  3. Select top 12 most influential features"
)
doc.add_paragraph(
    "  4. Map technical feature names (e.g., 'word:palm', 'pkg:plastic') to human-readable labels"
)
doc.add_paragraph(
    "• Output Example: 'Presence of palm oil moderately pushes toward grade D' or "
    "'Glass packaging slightly improves toward grade B'"
)

doc.add_paragraph("Leave-One-Out Ingredient Ablation", style='Heading 4')
doc.add_paragraph(
    "• Method: Remove each ingredient token one at a time and re-predict"
)
doc.add_paragraph(
    "• Process:"
)
doc.add_paragraph(
    "  1. Baseline: Predict grade for full ingredient list → grade D, 62% confidence"
)
doc.add_paragraph(
    "  2. Ablation: Remove 'palm oil' → re-predict → grade C, 71% confidence"
)
doc.add_paragraph(
    "  3. Delta: Removing palm oil improved grade by 1 level and confidence by +9 pp"
)
doc.add_paragraph(
    "• Output: Per-ingredient sensitivity table showing which components hurt or help the score"
)

doc.add_paragraph("Natural Language Narrative", style='Heading 4')
doc.add_paragraph(
    "• Combines SHAP insights into consumer-friendly sentences:"
)
doc.add_paragraph(
    "  'This product received Eco-Score C (mid-tier) with 62% confidence. The grade is "
    "moderately driven by the presence of palm oil and plastic tray packaging. Removing "
    "palm oil could improve the score to B.'"
)

add_heading_custom(doc, '4.3 Technical Core - Why Explainability Matters', level=3)
doc.add_paragraph(
    "Sustainability predictions require trust and actionability. Consumers need to understand "
    "why a product scored poorly. Manufacturers need reformulation guidance (e.g., 'switch from "
    "palm oil to sunflower oil'). SHAP provides feature-level attribution, while LOO ablation "
    "answers counterfactual 'what-if' questions about recipe changes. Together, they transform "
    "the system from a black-box classifier into a decision-support tool."
)

doc.add_paragraph()

# Data Pipeline
add_heading_custom(doc, '5. Data Pipeline & Model Training Flow', level=2)

add_heading_custom(doc, '5.1 Offline Training Pipeline', level=3)

doc.add_paragraph("Step 1: Data Collection", style='Heading 4')
doc.add_paragraph(
    "• Source: Open Food Facts database (~4.5 million products)"
)
doc.add_paragraph(
    "• Filters: France region, English ingredient text, verified Nutri-Score A–E, verified Eco-Score A–E"
)
doc.add_paragraph(
    "• Requirement: Packaging information mandatory (products without packaging dropped)"
)
doc.add_paragraph(
    "• Result: 36,804 products after cleaning and deduplication"
)

doc.add_paragraph("Step 2: Dataset Splitting", style='Heading 4')
doc.add_paragraph(
    "• Training: 26,804 products (73%)"
)
doc.add_paragraph(
    "• Validation: 5,000 products (13.5%)"
)
doc.add_paragraph(
    "• Test: 5,000 products (13.5%)"
)
doc.add_paragraph(
    "• Stratification: Each split maintains balanced distribution across A–E grades"
)

doc.add_paragraph("Step 3: Unsupervised Clustering (Pre-Stage 1)", style='Heading 4')
doc.add_paragraph(
    "• Tool: K-Means clustering on MPNet embeddings of ingredient+packaging text"
)
doc.add_paragraph(
    "• Output: 30 semantic clusters with interpretable names (e.g., 'Dark & milk chocolates', "
    "'Smoked salmon', 'Rice & dry groceries')"
)
doc.add_paragraph(
    "• Purpose: Create supervised targets for Stage 1 classifier"
)

doc.add_paragraph("Step 4: Stage 1 Training", style='Heading 4')
doc.add_paragraph(
    "• Input: stage1_text (ingredients + packaging)"
)
doc.add_paragraph(
    "• Target: Cluster assignments from Step 3"
)
doc.add_paragraph(
    "• Model: MPNet encoder + MLP classifier"
)
doc.add_paragraph(
    "• Training Time: ~2 minutes on modern GPU"
)
doc.add_paragraph(
    "• Output: Trained Stage 1 model saved as .pkl file + soft_probs added to dataset CSVs"
)

doc.add_paragraph("Step 5: Feature Engineering for Stage 2", style='Heading 4')
doc.add_paragraph(
    "• TF-IDF: Fit on training text, transform train/val/test"
)
doc.add_paragraph(
    "• Structured Features: Extract packaging tokens, category IDs, label flags, nutrition z-scores"
)
doc.add_paragraph(
    "• Soft Probs: Already computed by Stage 1"
)
doc.add_paragraph(
    "• Concatenation: Combine all feature blocks into single sparse matrix"
)

doc.add_paragraph("Step 6: Stage 2 Training", style='Heading 4')
doc.add_paragraph(
    "• Input: Combined features + soft_probs"
)
doc.add_paragraph(
    "• Target: Eco-Score grades A–E"
)
doc.add_paragraph(
    "• Model: XGBoost with CORAL ordinal loss"
)
doc.add_paragraph(
    "• Hyperparameters: Tuned on validation set (learning rate, max depth, number of estimators)"
)
doc.add_paragraph(
    "• Training Time: ~15 minutes on CPU"
)
doc.add_paragraph(
    "• Output: Trained Stage 2 model saved as .pkl file"
)

doc.add_paragraph("Step 7: Evaluation & Benchmarking", style='Heading 4')
doc.add_paragraph(
    "• Metrics: Exact accuracy, adjacent accuracy, 3-tier accuracy, macro F1, per-class F1"
)
doc.add_paragraph(
    "• Comparisons: Test against TF-IDF baseline, LaBSE embeddings, product-name pipeline"
)
doc.add_paragraph(
    "• Outputs: JSON results files, confusion matrices, F1 comparison plots"
)

add_heading_custom(doc, '5.2 Inference Pipeline (Production Use)', level=3)

doc.add_paragraph("Runtime Flow for Single Product Prediction", style='Heading 4')

inference_flow = """
User Input (via API/CLI/Dashboard)
    ↓
1. Load trained models (Stage 1 .pkl + Stage 2 .pkl)
    ↓
2. Clean & preprocess input text
    ↓
3. Stage 1: Encode stage1_text with MPNet → predict cluster probabilities (30-d)
    ↓
4. Stage 2 Feature Engineering:
   - TF-IDF transform of input text
   - Extract structured features from packaging/category/labels/nutrition
   - Concatenate TF-IDF + soft_probs + structured
    ↓
5. Stage 2: XGBoost ensemble prediction → grade, confidence, probabilities
    ↓
6. [Optional] Explainability:
   - Compute SHAP values for top features
   - Run LOO ablation for ingredient sensitivity
   - Generate natural language narrative
    ↓
7. Return JSON response or display in dashboard
"""

para = doc.add_paragraph(inference_flow)
para_format = para.paragraph_format
para_format.left_indent = Inches(0.5)
run = para.runs[0]
run.font.name = 'Courier New'
run.font.size = Pt(9)

doc.add_paragraph(
    "Performance: Single prediction completes in <100ms (without SHAP) or ~500ms (with full explanation)."
)

doc.add_paragraph()

# Deployment
add_heading_custom(doc, '6. Deployment Architecture', level=2)

add_heading_custom(doc, '6.1 FastAPI Backend', level=3)
doc.add_paragraph(
    "• Framework: FastAPI (Python asynchronous web framework)"
)
doc.add_paragraph(
    "• Endpoints:"
)
doc.add_paragraph(
    "  - /predict: Core prediction (grade, confidence, probabilities)"
)
doc.add_paragraph(
    "  - /explain: Full prediction + SHAP + ingredient ablation"
)
doc.add_paragraph(
    "  - /compare: Run multiple models on same input"
)
doc.add_paragraph(
    "  - /product-name/predict: Baseline arm (name-based prediction)"
)
doc.add_paragraph(
    "  - /fixtures: Load pre-computed test examples"
)
doc.add_paragraph(
    "• Response Format: JSON with nested structure for grade, confidence, explanations"
)

add_heading_custom(doc, '6.2 React Dashboard', level=3)
doc.add_paragraph(
    "• Technology: React + TypeScript + Vite"
)
doc.add_paragraph(
    "• Features:"
)
doc.add_paragraph(
    "  - Interactive prediction panel with text inputs"
)
doc.add_paragraph(
    "  - SHAP feature attribution visualization"
)
doc.add_paragraph(
    "  - Model comparison view (4 architectures side-by-side)"
)
doc.add_paragraph(
    "  - Product name study panel (controlled experiment results)"
)
doc.add_paragraph(
    "  - Preset test fixtures for quick demos"
)

add_heading_custom(doc, '6.3 Command-Line Tools', level=3)
doc.add_paragraph(
    "• eco_predict.py: Core inference module (importable or standalone CLI)"
)
doc.add_paragraph(
    "• explain_confidence.py: Detailed explanation CLI with JSON output"
)
doc.add_paragraph(
    "• ingredient_sensitivity.py: Per-ingredient ablation analysis"
)
doc.add_paragraph(
    "• compare_models.py: Batch benchmark all models on test set"
)

doc.add_paragraph()

# Key Design Decisions
add_heading_custom(doc, '7. Key Architectural Design Decisions', level=2)

# Create table for design decisions
table = doc.add_table(rows=6, cols=3)
table.style = 'Light Grid Accent 1'

header_cells = table.rows[0].cells
header_cells[0].text = 'Decision Point'
header_cells[1].text = 'Choice Made'
header_cells[2].text = 'Rationale'

decisions = [
    (
        'Why two stages?',
        'Separate semantic clustering (Stage 1) from ordinal prediction (Stage 2)',
        'Decouples text understanding from environmental grading. Stage 1 creates interpretable '
        'commodity groups; Stage 2 focuses on grade prediction with structured features.'
    ),
    (
        'Why MPNet over BERT/RoBERTa?',
        'all-mpnet-base-v2 sentence transformer',
        'Trained specifically for semantic similarity tasks. Better at capturing paraphrase '
        'equivalence across multilingual food ingredient text.'
    ),
    (
        'Why TF-IDF instead of dense embeddings?',
        'Sparse TF-IDF + structured features',
        'Preserves explicit token presence (palm, plastic, organic) critical for environmental '
        'scoring. Dense embeddings compress these decisive signals. Empirically outperforms '
        'LaBSE by ~6 percentage points.'
    ),
    (
        'Why XGBoost over neural networks?',
        'Gradient-boosted decision trees',
        'Superior on tabular-text hybrid tasks. Handles sparse features efficiently, models '
        'non-linear interactions (ingredient × packaging), requires less tuning than deep nets.'
    ),
    (
        'Why CORAL ordinal loss?',
        'Ordinal classification framework',
        'Eco-Score is inherently ordered (A < B < C < D < E). Ordinal methods reduce severe '
        'misclassifications (e.g., predicting E when true is A) and improve adjacent accuracy.'
    )
]

for i, (decision, choice, rationale) in enumerate(decisions, 1):
    row_cells = table.rows[i].cells
    row_cells[0].text = decision
    row_cells[1].text = choice
    row_cells[2].text = rationale

doc.add_paragraph()

# Summary
add_heading_custom(doc, '8. System Summary', level=2)

doc.add_paragraph(
    "The proposed architecture is a carefully designed, two-stage pipeline that combines the "
    "strengths of deep semantic understanding (Stage 1 MPNet clustering) with sparse feature "
    "engineering and gradient boosting (Stage 2 XGBoost) for ordinal environmental prediction."
)

doc.add_paragraph()

doc.add_paragraph(
    "Key strengths:"
)
doc.add_paragraph(
    "• Multi-modal fusion: Text + semantic clusters + structured metadata"
)
doc.add_paragraph(
    "• Ordinal awareness: Respects grade ordering, minimizes severe errors"
)
doc.add_paragraph(
    "• Resolves ambiguity: Structured packaging features handle lexically identical products "
    "with different grades"
)
doc.add_paragraph(
    "• Explainable by design: SHAP + LOO ablation integrated into inference pipeline"
)
doc.add_paragraph(
    "• Production-ready: FastAPI + React dashboard + CLI tools with <100ms latency"
)

doc.add_paragraph()

doc.add_paragraph(
    "The architecture is modular, allowing easy experimentation with alternative encoders "
    "(Stage 1), feature sets (Stage 2), or deployment targets, while maintaining clean "
    "separation between data preprocessing, semantic understanding, ordinal prediction, "
    "and explainability layers."
)

# Save
output_path = '/Users/yugesh/Documents/AI/case study/Architectural_Design_Proposed_System.docx'
doc.save(output_path)
print(f"✓ Generated: {output_path}")
