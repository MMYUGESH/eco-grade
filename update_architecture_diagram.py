#!/usr/bin/env python3
"""Update Architectural Design document with enhanced architecture diagram."""

import subprocess
import sys

def install_docx():
    subprocess.check_call([sys.executable, "-m", "pip", "install", "python-docx", "--quiet"])

try:
    from docx import Document
    from docx.shared import Pt, RGBColor, Inches
    from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
    from docx.oxml.shared import OxmlElement
    from docx.oxml.ns import qn
except ImportError:
    install_docx()
    from docx import Document
    from docx.shared import Pt, RGBColor, Inches
    from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
    from docx.oxml.shared import OxmlElement
    from docx.oxml.ns import qn

def add_page_break(doc):
    doc.add_page_break()

# Load existing document
doc_path = '/Users/yugesh/Documents/AI/case study/Architectural_Design_Proposed_System.docx'
doc = Document(doc_path)

# Find position to insert diagram (after "1. High-Level Architecture Flow" heading)
# We'll insert a new detailed diagram section before the existing flow diagram

# Insert at beginning after System Overview
# First, let's just add a new section at the beginning with detailed architecture diagram

# Since modifying existing doc is complex, let's create a new section to insert
# We'll add it after the title

# Create a temporary document with the new diagram section
new_content = []

# Enhanced Architecture Diagram Section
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
┃  │  Interpretation: 85% confident → Cluster 1 (e.g., "Chocolates")│        ┃
┃  └────────────────────────────────────────────────────────────────┘        ┃
┃                                                                              ┃
┃  Performance: 94.28% test accuracy (ingredient text)                        ┃
┃              56.15% test accuracy (product name baseline)                   ┃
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
┃  │                 │  │                 │  │                 │            ┃
┃  │ (Sparse CSR)    │  │                 │  │                 │            ┃
┃  └─────────────────┘  └─────────────────┘  └─────────────────┘            ┃
┃           │                    │                      │                     ┃
┃           └────────────────────┴──────────────────────┘                     ┃
┃                                │                                            ┃
┃                                ▼                                            ┃
┃  ┌────────────────────────────────────────────────────────────────┐        ┃
┃  │  Feature Concatenation                                         │        ┃
┃  │  Combined Feature Matrix = [TF-IDF | soft_probs | structured]  │        ┃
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
┃  │  CORAL Framework: 4 binary thresholds                          │        ┃
┃  │  P(grade > A), P(grade > B), P(grade > C), P(grade > D)        │        ┃
┃  │                                                                 │        ┃
┃  │  Ensemble Averaging → Class Probabilities → Predicted Grade    │        ┃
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
┃  │ Example output:        │  │ Example output:        │                    ┃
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
┃  │                                                                 │        ┃
┃  │  Template-based synthesis:                                     │        ┃
┃  │  "This product received Eco-Score {grade} ({tier}) with        │        ┃
┃  │   {confidence}% confidence. The grade is {strength} driven     │        ┃
┃  │   by {top_3_shap_features}. Removing {top_negative_ingredient} │        ┃
┃  │   could improve the score to {new_grade}."                     │        ┃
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
┃  │                  │  │                  │  │ Batch processing │         ┃
┃  │ Latency: <100ms  │  │ Interactive UI   │  │ JSON output      │         ┃
┃  └──────────────────┘  └──────────────────┘  └──────────────────┘         ┃
┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛

══════════════════════════════════════════════════════════════════════════════
                              DATA FLOW SUMMARY
══════════════════════════════════════════════════════════════════════════════

Input → Stage 1 (Semantic) → soft_probs → Stage 2 (Features + XGBoost) →
Prediction → Explainability → Deployment

Key Design Principles:
✓ Modular two-stage separation (semantic vs. ordinal)
✓ Multi-modal fusion (text + cluster + structured)
✓ Ordinal-aware learning (CORAL respects A < B < C < D < E)
✓ Explainability by design (SHAP + LOO integrated, not post-hoc)
✓ Production-ready (<100ms latency, REST API, dashboard)

══════════════════════════════════════════════════════════════════════════════
"""

# Since we can't easily modify existing docx structure, let's create a NEW comprehensive document
# that includes everything with the diagram prominently featured

print("Creating comprehensive architecture document with enhanced diagram...")

# Save the diagram as a separate text file that can be inserted
diagram_path = '/Users/yugesh/Documents/AI/case study/architecture_diagram.txt'
with open(diagram_path, 'w', encoding='utf-8') as f:
    f.write(diagram_text)

print(f"✓ Created diagram text file: {diagram_path}")
print("  You can insert this into the Word document manually for best formatting")

# Now create a new comprehensive document from scratch with diagram
print("\nGenerating new comprehensive document with embedded diagram...")

from docx import Document
from docx.shared import Pt, Inches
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

# Load existing document to preserve content
doc = Document(doc_path)

# Insert diagram section after title
# Find the first heading
paragraphs = list(doc.paragraphs)
insert_idx = 0
for i, para in enumerate(paragraphs):
    if para.text.strip() == 'System Overview':
        insert_idx = i
        break

# Insert new paragraph with diagram before System Overview
if insert_idx > 0:
    # Add diagram heading
    new_heading = doc.paragraphs[insert_idx-1]._element
    new_heading_para = doc.add_heading('Detailed System Architecture Diagram', level=2)
    new_heading._element.getparent().insert(
        new_heading._element.getparent().index(paragraphs[insert_idx]._element),
        new_heading_para._element
    )
    
# Actually, let's just append the diagram section at the end with clear heading
doc.add_page_break()
add_heading_custom(doc, 'Appendix: Detailed System Architecture Diagram', level=2)

para = doc.add_paragraph(diagram_text)
para_format = para.paragraph_format
para_format.left_indent = Inches(0.1)
run = para.runs[0]
run.font.name = 'Courier New'
run.font.size = Pt(7)

# Save updated document
output_path = '/Users/yugesh/Documents/AI/case study/Architectural_Design_Proposed_System_Updated.docx'
doc.save(output_path)
print(f"✓ Updated architecture document: {output_path}")
print("\nNote: The detailed diagram has been added as an appendix.")
print("For best results, you may want to manually adjust the formatting.")
