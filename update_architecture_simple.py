#!/usr/bin/env python3
"""Create updated architecture document with detailed diagram at the beginning."""

import subprocess
import sys
import shutil

def install_docx():
    subprocess.check_call([sys.executable, "-m", "pip", "install", "python-docx", "--quiet"])

try:
    from docx import Document
    from docx.shared import Pt, Inches
    from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
except ImportError:
    install_docx()
    from docx import Document
    from docx.shared import Pt, Inches
    from docx.enum.text import WD_PARAGRAPH_ALIGNMENT

# First, create backup
original = '/Users/yugesh/Documents/AI/case study/Architectural_Design_Proposed_System.docx'
backup = '/Users/yugesh/Documents/AI/case study/Architectural_Design_Proposed_System_backup.docx'
shutil.copy2(original, backup)
print(f"✓ Backup created: {backup}")

# Load original document
doc = Document(original)

# Add page break and new section at the end
doc.add_page_break()

# Add diagram section
heading = doc.add_heading('Appendix A: Detailed System Architecture Diagram', level=2)
heading.alignment = WD_PARAGRAPH_ALIGNMENT.LEFT

doc.add_paragraph(
    "The following diagram provides a comprehensive visual representation of how data flows "
    "through the entire system, from user input to final prediction and explanation. Each box "
    "represents a distinct processing stage with specific transformations and outputs."
)

diagram_text = """
══════════════════════════════════════════════════════════════════════════════
                    DETAILED SYSTEM ARCHITECTURE DIAGRAM
══════════════════════════════════════════════════════════════════════════════

┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃                              INPUT INTERFACE                                ┃
┃                                                                              ┃
┃  User Inputs (API / Dashboard / CLI)                                        ┃
┃  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┃
┃  │ Ingredients  │  │  Packaging   │  │   Category   │  │   Nutrition  │  ┃
┃  │     Text     │  │    String    │  │   & Labels   │  │   per 100g   │  ┃
┃  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘  ┃
┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
                                      │
                                      │ Text Preprocessing
                                      │ (cleaning, normalization)
                                      ▼
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃                        STAGE 1: SEMANTIC CLUSTERING                         ┃
┃                                                                              ┃
┃  ┌────────────────────────────────────────────────────────────────┐        ┃
┃  │  Step 1: Build stage1_text                                     │        ┃
┃  │  stage1_text = ingredients + " " + packaging                   │        ┃
┃  └────────────────────────────────────────────────────────────────┘        ┃
┃                              │                                               ┃
┃                              ▼                                               ┃
┃  ┌────────────────────────────────────────────────────────────────┐        ┃
┃  │  Step 2: Text Encoding                                         │        ┃
┃  │  Encoder: MPNet (all-mpnet-base-v2)                            │        ┃
┃  │  Output: 768-dimensional dense embedding                       │        ┃
┃  └────────────────────────────────────────────────────────────────┘        ┃
┃                              │                                               ┃
┃                              ▼                                               ┃
┃  ┌────────────────────────────────────────────────────────────────┐        ┃
┃  │  Step 3: Neural Classification                                 │        ┃
┃  │  Architecture: MLP [768 → 1024 → 512 → 256 → 30]              │        ┃
┃  │  Activation: ReLU + Dropout(0.2)                               │        ┃
┃  │  Final Layer: Softmax                                          │        ┃
┃  └────────────────────────────────────────────────────────────────┘        ┃
┃                              │                                               ┃
┃                              ▼                                               ┃
┃  ┌────────────────────────────────────────────────────────────────┐        ┃
┃  │  Output: 30-dimensional soft cluster probabilities             │        ┃
┃  │  Example: [0.02, 0.85, 0.03, ..., 0.01]                        │        ┃
┃  │  Interpretation: 85% confident → Cluster 1 ("Chocolates")      │        ┃
┃  └────────────────────────────────────────────────────────────────┘        ┃
┃                                                                              ┃
┃  Performance: 94.28% test accuracy (ingredient text)                        ┃
┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
                                      │
                                      │ soft_probs (30-d vector)
                                      ▼
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃                   STAGE 2: FEATURE ENGINEERING & PREDICTION                 ┃
┃                                                                              ┃
┃  ╔══════════════════════════════════════════════════════════════╗          ┃
┃  ║              PARALLEL FEATURE EXTRACTION                      ║          ┃
┃  ╚══════════════════════════════════════════════════════════════╝          ┃
┃                                                                              ┃
┃  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐            ┃
┃  │  Text Features  │  │  Cluster Probs  │  │   Structured    │            ┃
┃  ├─────────────────┤  ├─────────────────┤  ├─────────────────┤            ┃
┃  │ TF-IDF (word)   │  │ soft_probs      │  │ • Packaging (80)│            ┃
┃  │ - Max 5000 feat │  │ from Stage 1    │  │ • Category(120) │            ┃
┃  │ - 1-3 grams     │  │ (30 dimensions) │  │ • Labels (20)   │            ┃
┃  │                 │  │                 │  │ • Nutrition (4) │            ┃
┃  │ TF-IDF (char)   │  │ [0.02, 0.85,... │  │                 │            ┃
┃  │ - Max 5000 feat │  │  ..., 0.01]     │  │ Total: 224-d    │            ┃
┃  │ - 2-5 grams     │  │                 │  │ dense vector    │            ┃
┃  │ (Sparse CSR)    │  │                 │  │                 │            ┃
┃  └─────────────────┘  └─────────────────┘  └─────────────────┘            ┃
┃           │                    │                      │                     ┃
┃           └────────────────────┴──────────────────────┘                     ┃
┃                                │                                            ┃
┃                                ▼                                            ┃
┃  ┌────────────────────────────────────────────────────────────────┐        ┃
┃  │  Feature Concatenation                                         │        ┃
┃  │  Combined = [TF-IDF | soft_probs | structured]                 │        ┃
┃  │  Shape: (n_samples, ~10,254 features)                          │        ┃
┃  └────────────────────────────────────────────────────────────────┘        ┃
┃                                │                                            ┃
┃                                ▼                                            ┃
┃  ┌────────────────────────────────────────────────────────────────┐        ┃
┃  │  XGBoost Ensemble with CORAL Ordinal Loss                      │        ┃
┃  │                                                                 │        ┃
┃  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐        │        ┃
┃  │  │  XGBoost 1   │  │  XGBoost 2   │  │  XGBoost 3   │        │        ┃
┃  │  │ (threshold 1)│  │ (threshold 2)│  │ (threshold 3)│  ...   │        ┃
┃  │  └──────────────┘  └──────────────┘  └──────────────┘        │        ┃
┃  │                                                                 │        ┃
┃  │  CORAL: 4 ordinal thresholds                                   │        ┃
┃  │  P(grade > A), P(grade > B), P(grade > C), P(grade > D)        │        ┃
┃  │  Ensemble → Class Probabilities → Predicted Grade              │        ┃
┃  └────────────────────────────────────────────────────────────────┘        ┃
┃                                │                                            ┃
┃                                ▼                                            ┃
┃  ┌────────────────────────────────────────────────────────────────┐        ┃
┃  │  Primary Outputs                                                │        ┃
┃  │  • Grade: A, B, C, D, or E                                      │        ┃
┃  │  • Confidence: max(class_probabilities) in [0, 1]              │        ┃
┃  │  • Tier: Good (A-B), Mid (C), Bad (D-E)                         │        ┃
┃  │  • Probabilities: [P(A), P(B), P(C), P(D), P(E)]               │        ┃
┃  │  • CORAL rank probs: [P(>A), P(>B), P(>C), P(>D)]              │        ┃
┃  └────────────────────────────────────────────────────────────────┘        ┃
┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
                                      │
                                      ▼
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃                          EXPLAINABILITY ENGINE                              ┃
┃                                                                              ┃
┃  ┌────────────────────────┐  ┌────────────────────────┐                    ┃
┃  │  SHAP Attribution      │  │  LOO Ingredient        │                    ┃
┃  │                        │  │  Ablation              │                    ┃
┃  ├────────────────────────┤  ├────────────────────────┤                    ┃
┃  │ For each feature:      │  │ For each ingredient:   │                    ┃
┃  │ 1. Compute SHAP value  │  │ 1. Remove from text    │                    ┃
┃  │ 2. Rank by |SHAP|      │  │ 2. Re-predict grade    │                    ┃
┃  │ 3. Select top 12       │  │ 3. Compute Δconfidence │                    ┃
┃  │ 4. Map to human labels │  │ 4. Rank by |Δ|         │                    ┃
┃  │                        │  │                        │                    ┃
┃  │ Output:                │  │ Output:                │                    ┃
┃  │ • "palm oil" → +0.25   │  │ • Remove "palm oil"    │                    ┃
┃  │   (pushes toward D)    │  │   → grade C, +12% conf │                    ┃
┃  │ • "glass" → -0.18      │  │ • Remove "plastic"     │                    ┃
┃  │   (pulls toward B)     │  │   → grade B, +8% conf  │                    ┃
┃  └────────────────────────┘  └────────────────────────┘                    ┃
┃                 │                         │                                 ┃
┃                 └─────────────┬───────────┘                                 ┃
┃                               ▼                                             ┃
┃  ┌────────────────────────────────────────────────────────────────┐        ┃
┃  │  Natural Language Narrative Generator                          │        ┃
┃  │  Template: "This product received Eco-Score {grade} ({tier})   │        ┃
┃  │  with {confidence}% confidence. The grade is {strength}         │        ┃
┃  │  driven by {top_features}."                                     │        ┃
┃  └────────────────────────────────────────────────────────────────┘        ┃
┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
                                      │
                                      ▼
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃                            DEPLOYMENT LAYER                                 ┃
┃                                                                              ┃
┃  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐         ┃
┃  │  FastAPI Server  │  │  React Dashboard │  │   CLI Tools      │         ┃
┃  ├──────────────────┤  ├──────────────────┤  ├──────────────────┤         ┃
┃  │ Endpoints:       │  │ Features:        │  │ Scripts:         │         ┃
┃  │ • /predict       │  │ • Live predict   │  │ • eco_predict.py │         ┃
┃  │ • /explain       │  │ • SHAP charts    │  │ • explain_*.py   │         ┃
┃  │ • /compare       │  │ • Model compare  │  │ • compare_*.py   │         ┃
┃  │ • /product-name  │  │ • Presets        │  │ • ingredient_*.py│         ┃
┃  │ • /fixtures      │  │ • Dark mode      │  │                  │         ┃
┃  │ Latency: <100ms  │  │ Interactive UI   │  │ Batch processing │         ┃
┃  └──────────────────┘  └──────────────────┘  └──────────────────┘         ┃
┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛

══════════════════════════════════════════════════════════════════════════════
Key Design Principles:
✓ Modular two-stage separation (semantic vs. ordinal)
✓ Multi-modal fusion (text + cluster + structured)
✓ Ordinal-aware learning (CORAL respects A < B < C < D < E)
✓ Explainability by design (SHAP + LOO integrated, not post-hoc)
✓ Production-ready (<100ms latency, REST API, dashboard)
══════════════════════════════════════════════════════════════════════════════
"""

para = doc.add_paragraph(diagram_text)
para_format = para.paragraph_format
para_format.left_indent = Inches(0.2)
run = para.runs[0]
run.font.name = 'Courier New'
run.font.size = Pt(7)

# Save
doc.save(original)
print(f"✓ Updated: {original}")
print("  Added Appendix A with detailed architecture diagram")
