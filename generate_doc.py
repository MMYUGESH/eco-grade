import subprocess
import sys

def install_docx():
    subprocess.check_call([sys.executable, "-m", "pip", "install", "python-docx", "--quiet"])

try:
    import docx
except ImportError:
    install_docx()
    import docx

from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_BREAK

doc = Document()

# Set default font
style = doc.styles['Normal']
font = style.font
font.name = 'Arial'
font.size = Pt(11)

# 1. Title Identification
doc.add_heading('1. Title Identification', level=1)
doc.add_paragraph("Proposed Title 1: Eco-Score Prediction and Explainability: A Comparative Analysis of Ingredient-Based vs. Name-Based Models")
doc.add_paragraph("Proposed Title 2: Beyond Product Names: Enhancing Eco-Score Prediction and Interpretability Using Ingredients and Packaging Data")
doc.add_paragraph("Proposed Title 3: Decoding Sustainability: Predicting and Explaining Food Eco-Scores through Ingredient and Packaging Text")
doc.add_page_break()

# 2. One-Page Abstract
doc.add_heading('2. One-Page Abstract', level=1)
doc.add_paragraph(
    "With the growing consumer awareness regarding sustainability, predicting the environmental impact (Eco-score) of food products has become critical. "
    "Current state-of-the-art approaches, such as the LEAF model, have demonstrated that the environmental impact of food products can be estimated based primarily on their names. "
    "However, product names often serve as broad proxies and fail to capture the nuanced environmental footprints driven by specific recipe variations, sourcing, and packaging materials. "
    "To address this gap, this project proposes a novel, explainable Artificial Intelligence (AI) framework designed to predict the Eco-score of food products utilizing detailed text data from ingredients and packaging. "
    "By analyzing the actual constituents of a product, the model aims to not only predict the score but also provide granular explainability, highlighting exactly which ingredients or packaging elements positively or negatively impact the environment.\n\n"
    "To rigorously validate the efficacy of this detailed approach, the project will concurrently develop a baseline model that predicts the Eco-score using only the product name. "
    "A comprehensive comparative analysis will be conducted between the name-only model and the ingredients-plus-packaging model. "
    "The primary objective is to evaluate whether the inclusion of ingredient and packaging data yields a statistically significant improvement in prediction accuracy. "
    "Furthermore, the project will assess the value of the explainability module in offering actionable insights for consumers and manufacturers, ultimately contributing to a more transparent and sustainable food ecosystem."
)
doc.add_page_break()

# 3. Literature Review on Relevant Topics
doc.add_heading('3. Literature Review on Relevant Topics', level=1)
doc.add_heading('3.1 Environmental Impact Prediction of Food Products', level=2)
doc.add_paragraph(
    "Recent advancements in Natural Language Processing (NLP) have opened new avenues for estimating the environmental footprint of consumer goods. "
    "A prominent study in this domain is the LEAF project, which demonstrated that transformer-based models can predict the environmental impact of food products based primarily on their names. "
    "While this approach is highly scalable and requires minimal data, it fundamentally relies on proxies. For example, a generic 'Chocolate Chip Cookie' might have vastly different environmental footprints depending on whether it uses sustainably sourced palm oil or standard palm oil, or whether it is packaged in recycled cardboard versus single-use plastic. "
    "Relying solely on product names limits the model's ability to account for these crucial variations."
)
doc.add_heading('3.2 NLP for Ingredient Parsing and Nutritional Analysis', level=2)
doc.add_paragraph(
    "In the broader food technology sector, NLP has been extensively utilized for parsing ingredient lists, mapping nutritional profiles, and identifying allergens. "
    "Models like RoBERTa and DeBERTa have shown exceptional performance in understanding complex, domain-specific terminologies within ingredient texts. "
    "Despite these successes in nutritional and health-focused applications, the application of deep semantic parsing of ingredient lists specifically for environmental impact assessment remains relatively underexplored. "
    "Bridging this gap requires models capable of understanding the cumulative environmental cost associated with a specific sequence of ingredients."
)
doc.add_heading('3.3 Explainable AI (XAI) in Sustainability', level=2)
doc.add_paragraph(
    "As AI systems are increasingly deployed in decision-making processes, the need for Explainable AI (XAI) has become paramount. "
    "In the context of sustainability, a black-box model that merely outputs an 'Eco-score' of 'D' is insufficient for driving actionable change. "
    "Stakeholders—both consumers seeking to make better choices and manufacturers looking to reformulate products—require transparency. "
    "Techniques such as SHAP (SHapley Additive exPlanations), LIME, or attention-mechanism visualizations can attribute the final prediction to specific input features. "
    "In our proposed context, XAI will identify precisely which ingredients (e.g., beef, palm oil) or packaging materials (e.g., non-recyclable plastic) are responsible for lowering the Eco-score."
)
doc.add_page_break()

# 4. Novelty Proposal
doc.add_heading('4. Novelty Proposal', level=1)
doc.add_paragraph(
    "The primary novelty of this research lies in its transition from proxy-based environmental impact prediction (using product names) to constituent-based prediction and explanation (using actual ingredients and packaging). "
    "Specifically, the novel contributions are threefold:\n\n"
    "1. Granular Multi-Input Analysis: While previous works treat food products as monolithic entities defined by their names, this system parses the distinct components that actually dictate the environmental footprint: the ingredients list and packaging materials.\n\n"
    "2. Explainable Eco-Scores: The system does not just act as a classifier or regressor; it incorporates XAI to explicitly explain its predictions. It will output insights such as, 'This product received a low Eco-score primarily due to the presence of [Ingredient X] and [Packaging Material Y].' This level of interpretability is currently lacking in name-based estimators.\n\n"
    "3. Direct Benchmarking for Validation: By intentionally building a parallel name-only prediction model, this research will quantify the exact accuracy delta gained by incorporating ingredient and packaging data. This comparative validation will definitively answer whether the added complexity of parsing ingredient texts is justified by the resulting improvement in predictive accuracy and utility."
)
doc.add_page_break()

# 5. Proposed System with Time Frame
doc.add_heading('5. Proposed System with Time Frame', level=1)
doc.add_heading('5.1 Proposed System Architecture', level=2)
doc.add_paragraph(
    "The proposed system consists of the following key modules:\n\n"
    "Data Collection & Preprocessing: Harvesting datasets containing food product names, ingredient lists, packaging descriptions, and ground-truth Eco-scores (e.g., from Open Food Facts). Text will be cleaned, standardized, and tokenized.\n\n"
    "Baseline Model (Name-Only): A text classification/regression model (e.g., fine-tuned BERT/DeBERTa) trained solely on the 'Product Name' field to predict the Eco-score. This serves as the comparative baseline.\n\n"
    "Main Model (Ingredients + Packaging): A dual-input or concatenated NLP architecture that takes the ingredient list and packaging text as input. Advanced transformer models will be employed to capture the nuanced relationships between different components and their environmental impact.\n\n"
    "Explainability (XAI) Module: Integration of techniques like SHAP, Integrated Gradients, or Attention Weights analysis to extract the top features contributing to the model's decision, generating human-readable explanations.\n\n"
    "Evaluation & Comparison Module: Statistical comparison of the Baseline and Main models using metrics such as Accuracy, F1-Score, RMSE, and qualitative evaluation of the explainability outputs."
)

doc.add_heading('5.2 Time Frame (6-Month Schedule)', level=2)
doc.add_paragraph(
    "Month 1: Requirement Analysis & Data Preparation\n"
    "- Identify data sources (e.g., Open Food Facts dataset).\n"
    "- Perform data extraction, cleaning, and exploratory data analysis (EDA).\n"
    "- Define evaluation metrics for both accuracy and explainability.\n\n"
    "Month 2: Baseline Model Development\n"
    "- Design and train the name-only predictive model.\n"
    "- Fine-tune hyperparameters and record baseline performance metrics.\n\n"
    "Month 3: Main Model (Ingredients & Packaging) Development\n"
    "- Design the architecture for processing ingredient and packaging text.\n"
    "- Train the model and perform initial evaluations.\n\n"
    "Month 4: Explainability Module Integration\n"
    "- Implement XAI techniques on the main model.\n"
    "- Develop the logic to translate feature importance scores into human-readable explanations.\n\n"
    "Month 5: Comparative Analysis & Validation\n"
    "- Run comprehensive tests comparing the Baseline Model and the Main Model.\n"
    "- Analyze the results to determine the accuracy improvements and the quality of explanations.\n\n"
    "Month 6: Documentation and Final Review\n"
    "- Compile the findings into a final project report.\n"
    "- Prepare visualizations, charts, and a presentation of the comparative study.\n"
    "- Final code cleanup and repository structuring."
)

doc.save('/Users/yugesh/Documents/AI/case study/Review0_Eco_Score_Project.docx')
print("Word doc generated at /Users/yugesh/Documents/AI/case study/Review0_Eco_Score_Project.docx")
