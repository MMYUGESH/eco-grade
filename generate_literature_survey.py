#!/usr/bin/env python3
"""Generate Literature Survey Word document for Eco-Score prediction project."""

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

def add_reference(doc, text):
    """Add a hanging indent reference."""
    para = doc.add_paragraph(text)
    para_format = para.paragraph_format
    para_format.left_indent = Inches(0.5)
    para_format.first_line_indent = Inches(-0.5)
    para_format.space_after = Pt(6)
    return para

# Create document
doc = Document()
set_font(doc)

# Title
title = doc.add_heading('Literature Survey', level=1)
title.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER

# Introduction
doc.add_paragraph(
    "This literature survey examines the research landscape relevant to predicting environmental "
    "sustainability grades for food products using machine learning and natural language processing. "
    "The review is organized into seven thematic areas that collectively inform the design, "
    "implementation, and evaluation of AI-driven environmental assessment systems."
)

doc.add_paragraph()

# Section 1: Environmental Impact Scoring
add_heading_custom(doc, '1. Environmental Impact Scoring and Food Sustainability Labels', level=2)

doc.add_paragraph(
    "Environmental impact assessment of food products has gained increasing attention as consumers "
    "and policymakers seek transparency in the sustainability credentials of retail products. The "
    "Eco-Score framework, developed in France and increasingly adopted across Europe, assigns grades "
    "from A (lowest environmental impact) to E (highest impact) based on life-cycle assessment "
    "(LCA) indicators including greenhouse gas emissions, water usage, biodiversity impact, and "
    "packaging materials (Chantal et al., 2017)."
)

doc.add_paragraph(
    "Chantal et al. (2017) describe the development of the Nutri-Score, a related front-of-pack "
    "nutrition label that uses a five-color grading system. While Nutri-Score focuses on nutritional "
    "quality, its methodological framework—particularly the use of ordinal grades and color-coded "
    "communication—parallels the Eco-Score system. Both systems aim to distill complex scientific "
    "assessments into consumer-accessible metrics, but full LCA-based scoring remains expensive and "
    "impractical at scale, motivating algorithmic proxy approaches."
)

doc.add_paragraph(
    "The official Eco-Score methodology relies on category-specific reference products and detailed "
    "agricultural practice data that are often unavailable for the millions of products in modern "
    "retail databases. This creates a critical gap: how can environmental impact be estimated when "
    "only ingredient lists, packaging descriptions, and basic product metadata are available?"
)

doc.add_paragraph()

# Section 2: Open Food Facts
add_heading_custom(doc, '2. Open Food Facts as a Research Corpus', level=2)

doc.add_paragraph(
    "Open Food Facts (OFF) is the most comprehensive open-access database of food product information, "
    "containing millions of crowd-sourced product entries with ingredient lists, packaging data, "
    "nutrition facts, certification labels, and—for a subset of products—verified Eco-Score and "
    "Nutri-Score grades. Arora et al. (2025) demonstrate the research utility of OFF by applying "
    "machine learning to predict food processing levels (NOVA classification) directly from product "
    "metadata, achieving significant accuracy without requiring full formulation disclosure."
)

doc.add_paragraph(
    "Arora et al. (2025) use transformer-based text encoders (BERT, RoBERTa) combined with structured "
    "features to classify products into four NOVA processing categories. Their work establishes that "
    "OFF data quality is sufficient for training robust ML models and that ingredient text contains "
    "predictive signal for complex food-science outcomes. However, their focus on NOVA classification "
    "(a categorical, non-ordinal task) differs from environmental grading, which requires respecting "
    "ordinal relationships between grades A through E."
)

doc.add_paragraph(
    "The present work extends this line of research by targeting Eco-Score prediction from OFF data, "
    "requiring integration of ingredient text, packaging tokens, and nutritional features—a more "
    "complex multi-modal task than NOVA classification alone."
)

doc.add_paragraph()

# Section 3: EcoGradeML
add_heading_custom(doc, '3. EcoGradeML: Predicting Food Eco-Grades from Ingredient Lists', level=2)

doc.add_paragraph(
    "The most directly relevant prior work is the EcoGradeML system, which predicts Eco-Score grades "
    "(A–E) from ingredient lists using deep learning text encoders and ordinal regression techniques. "
    "EcoGradeML establishes the feasibility of ingredient-based environmental prediction and serves "
    "as the conceptual foundation for this research."
)

add_heading_custom(doc, '3.1 Key Contributions of EcoGradeML', level=3)

doc.add_paragraph(
    "• Demonstrates that ingredient text alone contains sufficient signal to approximate official "
    "Eco-Score grades at better-than-random accuracy"
)
doc.add_paragraph(
    "• Applies transformer-based encoders (e.g., multilingual BERT, sentence transformers) to capture "
    "semantic relationships in ingredient lists across multiple languages"
)
doc.add_paragraph(
    "• Uses ordinal regression frameworks to respect grade ordering (A < B < C < D < E), reducing "
    "severe misclassifications"
)
doc.add_paragraph(
    "• Reports performance using multiple metrics (exact accuracy, adjacent accuracy) that reflect "
    "the ordinal nature of the prediction task"
)

add_heading_custom(doc, '3.2 Limitations and Gaps', level=3)

doc.add_paragraph(
    "While EcoGradeML validates the core feasibility of text-based environmental prediction, several "
    "limitations motivate extensions:"
)

doc.add_paragraph(
    "1. Text-Only Approach: EcoGradeML relies primarily on ingredient text without systematically "
    "integrating structured packaging features, category context, or certification labels. This "
    "limits the model's ability to resolve cases where identical ingredient lists receive different "
    "Eco-Scores due to packaging differences."
)

doc.add_paragraph(
    "2. Limited Explainability: The system does not provide feature-level attribution (e.g., SHAP) "
    "or ingredient sensitivity analysis, making it a black-box predictor rather than a decision-support "
    "tool for reformulation."
)

doc.add_paragraph(
    "3. Single-Model Evaluation: No systematic comparison of different architectural choices "
    "(sparse vs. dense embeddings, tree-based vs. neural models) or ablation studies isolating the "
    "contribution of structured features."
)

doc.add_paragraph(
    "4. No Name-Based Baseline: Lacks a controlled study comparing ingredient formulations against "
    "product names, leaving open the question of whether detailed text is necessary or if proxies suffice."
)

add_heading_custom(doc, '3.3 How This Work Extends EcoGradeML', level=3)

doc.add_paragraph(
    "The present research builds on EcoGradeML's foundation by:"
)

doc.add_paragraph(
    "• Introducing a two-stage architecture that separates semantic clustering (Stage 1) from "
    "ordinal prediction (Stage 2), enabling interpretable commodity family grouping"
)
doc.add_paragraph(
    "• Systematically integrating 224 structured features (packaging tokens, category, labels, nutrition) "
    "beyond text-only prediction"
)
doc.add_paragraph(
    "• Implementing end-to-end explainability via SHAP feature attribution and leave-one-ingredient-out "
    "ablation for reformulation guidance"
)
doc.add_paragraph(
    "• Conducting controlled comparative studies: ingredient formulations vs. product names, and "
    "sparse TF-IDF + XGBoost vs. dense LaBSE embeddings"
)
doc.add_paragraph(
    "• Deploying the system as a production-ready decision-support platform (FastAPI, React dashboard) "
    "rather than a research prototype"
)

doc.add_paragraph()

# Section 4: Carbon Footprinting with NLP
add_heading_custom(doc, '4. Carbon Footprinting and Environmental NLP', level=2)

doc.add_paragraph(
    "Balaji et al. (2023) introduce CaML, a system for estimating the carbon footprint of household "
    "products using zero-shot semantic text similarity. Their approach leverages pre-trained language "
    "models (sentence transformers) to match product descriptions to a database of known carbon "
    "intensities without requiring task-specific training data."
)

doc.add_paragraph(
    "CaML demonstrates that semantic similarity alone—without supervised learning on labeled environmental "
    "data—can provide coarse carbon footprint estimates. This is valuable for rapid screening of novel "
    "products but sacrifices accuracy compared to supervised models trained on verified Eco-Score labels. "
    "The trade-off is clear: zero-shot methods offer generalization to unseen product categories but "
    "cannot learn the complex non-linear interactions (e.g., ingredient × packaging) that supervised "
    "models capture."
)

doc.add_paragraph(
    "The present work adopts supervised learning on verified Eco-Score grades from Open Food Facts, "
    "enabling higher accuracy at the cost of requiring labeled training data. However, the Stage 1 "
    "semantic clustering module shares conceptual similarities with CaML's similarity-based approach, "
    "grouping products into commodity families before fine-grained prediction."
)

doc.add_paragraph()

# Section 5: Ordinal Classification
add_heading_custom(doc, '5. Ordinal Classification Methods', level=2)

doc.add_paragraph(
    "Environmental grades (A, B, C, D, E) are inherently ordinal: A is better than B, B better than C, "
    "and so on. Treating this as standard multi-class classification ignores this structure and allows "
    "the model to treat all misclassifications equally (predicting E when true grade is A receives the "
    "same loss as predicting B when true grade is A)."
)

doc.add_paragraph(
    "Cao et al. (2020) propose CORAL (Consistent Rank Logits for Ordinal Regression), a neural network "
    "framework that encodes ordinal constraints by learning threshold functions rather than independent "
    "class logits. For a K-class ordinal problem, CORAL learns K−1 binary classifiers that predict "
    "whether the true rank exceeds each threshold. The final prediction is determined by the pattern "
    "of threshold crossings, ensuring monotonicity."
)

doc.add_paragraph(
    "CORAL has been successfully applied to age estimation from images (Cao et al., 2020) and medical "
    "severity grading. Its extension to Eco-Score prediction is natural: the framework respects grade "
    "ordering, reduces severe misclassifications, and improves adjacent accuracy (predictions within ±1 "
    "grade of the true label). The present work integrates CORAL ordinal loss with XGBoost gradient-boosted "
    "trees, combining ordinal awareness with the strong performance of tree-based models on tabular-text "
    "hybrid features."
)

doc.add_paragraph()

# Section 6: Text Embeddings
add_heading_custom(doc, '6. Multilingual Text Embeddings for Food Data', level=2)

doc.add_paragraph(
    "Food ingredient lists present unique NLP challenges: they are multilingual (French, English, Spanish, "
    "German), domain-specific (technical ingredient names, E-numbers, allergen markers), and variable in "
    "length and structure. Pre-trained sentence transformers offer a solution by mapping diverse text "
    "into fixed-length semantic embeddings."
)

doc.add_paragraph(
    "Chen et al. (2024) introduce BGE-M3, a state-of-the-art multilingual embedding model that supports "
    "multi-functionality (dense retrieval, sparse retrieval, multi-vector representation) and "
    "multi-granularity (sentence-level, passage-level). BGE-M3 achieves top performance on multilingual "
    "semantic similarity benchmarks and is particularly strong at handling domain-specific vocabulary."
)

doc.add_paragraph(
    "While BGE-M3 and similar models (LaBSE, MPNet) excel at capturing semantic meaning, the present work "
    "empirically finds that dense embeddings underperform sparse TF-IDF representations when explicit token "
    "presence (e.g., 'palm oil', 'plastic', 'organic') is decisive for prediction. Dense models compress "
    "ingredient and packaging text into fixed-length vectors, losing the multi-hot signals that tree-based "
    "models exploit. This architecture-data fit insight suggests that for sustainability prediction tasks "
    "with critical structured features, sparse + boosting may outperform dense + neural approaches."
)

doc.add_paragraph()

# Section 7: Explainable AI
add_heading_custom(doc, '7. Explainable AI in Sustainability Applications', level=2)

doc.add_paragraph(
    "Black-box environmental predictions are insufficient for consumer trust and manufacturer action. "
    "Stakeholders need to understand why a product received a low score and what changes would improve it. "
    "SHAP (SHapley Additive exPlanations) has emerged as a leading framework for feature attribution, "
    "computing each feature's marginal contribution to a prediction by averaging over all possible feature "
    "subsets."
)

doc.add_paragraph(
    "SHAP has been applied to diverse sustainability domains including energy consumption prediction, "
    "supply chain optimization, and environmental risk assessment. For food products, SHAP can identify "
    "which ingredients, packaging materials, or nutritional characteristics most strongly influence "
    "environmental grades. However, static feature attribution alone does not answer counterfactual "
    "reformulation questions ('what if we remove palm oil?')."
)

doc.add_paragraph(
    "This work extends SHAP with leave-one-ingredient-out (LOO) ablation, systematically removing each "
    "ingredient token, re-predicting, and measuring the change in grade and confidence. This provides "
    "actionable reformulation guidance that goes beyond explaining past predictions to simulating future "
    "product changes."
)

doc.add_paragraph()

# Section 8: Multi-Modal ML
add_heading_custom(doc, '8. Multi-Modal Machine Learning for Tabular-Text Hybrid Data', level=2)

doc.add_paragraph(
    "Food products are inherently multi-modal: free text (ingredients), structured categorical features "
    "(packaging materials, product categories), continuous features (nutrition per 100g), and binary "
    "flags (certification labels). Effective prediction requires fusing these heterogeneous modalities."
)

doc.add_paragraph(
    "Two architectural families dominate this space:"
)

doc.add_paragraph(
    "1. Deep Learning Approaches: Encode text with transformers, concatenate with tabular features, "
    "and train end-to-end neural networks. Strengths: seamless gradient flow, strong semantic "
    "generalization. Weaknesses: data-hungry, prone to overfitting on tabular features, difficult to "
    "interpret tree-split-style rules."
)

doc.add_paragraph(
    "2. Gradient-Boosted Trees with Engineered Features: Use TF-IDF or count vectors for text, explicitly "
    "encode tabular features, concatenate, and train XGBoost/LightGBM. Strengths: excellent on "
    "medium-sized datasets, handles sparse features efficiently, naturally interpretable via SHAP. "
    "Weaknesses: manual feature engineering required, weaker on pure semantic tasks."
)

doc.add_paragraph(
    "Recent work in tabular ML (e.g., Kaggle competitions, AutoML systems) increasingly shows that "
    "gradient-boosted trees with careful feature engineering often outperform deep learning on "
    "tabular-dominant tasks. The present work empirically validates this for Eco-Score prediction: "
    "XGBoost + TF-IDF + structured features outperforms LaBSE embeddings + neural networks by ~6 "
    "percentage points in exact accuracy, confirming that explicit token preservation matters when "
    "structured features (packaging tokens) carry decisive signal."
)

doc.add_paragraph()

# Research Gap Summary
add_heading_custom(doc, '9. Research Gaps and Positioning', level=2)

doc.add_paragraph(
    "The reviewed literature establishes several key findings:"
)

doc.add_paragraph(
    "• Environmental scoring frameworks (Eco-Score, Nutri-Score) exist but require expensive LCA "
    "data (Chantal et al., 2017)"
)
doc.add_paragraph(
    "• Open Food Facts provides sufficient data quality for ML-based food science prediction "
    "(Arora et al., 2025)"
)
doc.add_paragraph(
    "• Ingredient-based Eco-Score prediction is feasible (EcoGradeML) but lacks structured feature "
    "integration and explainability"
)
doc.add_paragraph(
    "• Ordinal classification methods (CORAL) respect grade ordering (Cao et al., 2020)"
)
doc.add_paragraph(
    "• Dense multilingual embeddings (BGE-M3, LaBSE) offer strong semantic capacity (Chen et al., 2024)"
)
doc.add_paragraph(
    "• SHAP enables feature-level explainability in sustainability contexts"
)

doc.add_paragraph()

doc.add_paragraph(
    "However, critical gaps remain:"
)

doc.add_paragraph(
    "1. No system systematically integrates packaging, category, labels, and nutrition with ingredient "
    "text for Eco-Score prediction"
)
doc.add_paragraph(
    "2. No controlled study quantifies information gain from ingredient formulations vs. product names"
)
doc.add_paragraph(
    "3. No ingredient sensitivity analysis tool supports interactive reformulation guidance"
)
doc.add_paragraph(
    "4. No empirical comparison of sparse (TF-IDF + trees) vs. dense (embeddings + neural) approaches "
    "specifically for sustainability hybrid data"
)

doc.add_paragraph()

doc.add_paragraph(
    "The present research addresses these gaps by contributing:"
)

doc.add_paragraph(
    "• A two-stage multi-modal architecture fusing text, semantic clusters, and 224 structured features"
)
doc.add_paragraph(
    "• Controlled experiments isolating the effects of structured features, text modality (ingredients "
    "vs. names), and model architecture (XGBoost vs. LaBSE)"
)
doc.add_paragraph(
    "• End-to-end explainability via SHAP + LOO ablation integrated into a production deployment"
)
doc.add_paragraph(
    "• Empirical evidence that for sustainability tasks with critical packaging tokens, sparse boosting "
    "outperforms dense embeddings"
)

doc.add_paragraph()
doc.add_page_break()

# References
add_heading_custom(doc, 'References', level=2)

add_reference(
    doc,
    "Arora, N., Bagler, G., et al. (2025). Application of machine learning to predict food processing "
    "level using Open Food Facts. arXiv:2512.17169."
)

add_reference(
    doc,
    "Balaji, B., Vunnava, V. S. G., Guest, G., & Kramer, J. (2023). CaML: Carbon footprinting of "
    "household products with zero-shot semantic text similarity. In Proceedings of the ACM Web "
    "Conference 2023 (WWW '23), 4004–4014. https://doi.org/10.1145/3543507.3583855"
)

add_reference(
    doc,
    "Cao, W., Mirjalili, V., & Raschka, S. (2020). Rank consistent ordinal regression for neural "
    "networks with application to age estimation. Pattern Recognition Letters, 140, 325–331. "
    "https://doi.org/10.1016/j.patrec.2020.11.008"
)

add_reference(
    doc,
    "Chantal, J., Hercberg, S., et al. (2017). Development of a new front-of-pack nutrition label in "
    "France: the five-colour Nutri-Score. Public Health Panorama, 3(04), 712–725."
)

add_reference(
    doc,
    "Chen, J., Xiao, S., Zhang, P., Luo, K., Lian, D., & Liu, Z. (2024). BGE M3-Embedding: "
    "Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge "
    "Distillation. arXiv:2402.03216."
)

add_reference(
    doc,
    "EcoGradeML: Predicting Food Eco-Grades from Ingredient Lists. [Note: Add full citation details "
    "including authors, year, venue/journal when available]"
)

add_reference(
    doc,
    "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. "
    "In Advances in Neural Information Processing Systems 30 (NIPS 2017), 4765–4774."
)

add_reference(
    doc,
    "Open Food Facts. (2024). Open Food Facts: The free food products database. "
    "https://world.openfoodfacts.org"
)

add_reference(
    doc,
    "Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. "
    "In Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing (EMNLP), "
    "3982–3992. https://doi.org/10.18653/v1/D19-1410"
)

# Save
output_path = '/Users/yugesh/Documents/AI/case study/Literature_Survey.docx'
doc.save(output_path)
print(f"✓ Generated: {output_path}")
