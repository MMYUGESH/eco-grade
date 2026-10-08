"""
Create an eye-catching, modern PowerPoint presentation for Eco-Score Project
"""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import nsmap
from pptx.oxml import parse_xml
from pptx.enum.dml import MSO_THEME_COLOR
import json

# Color Palette - Modern Green/Eco Theme
COLORS = {
    'primary': RGBColor(16, 185, 129),      # Emerald green #10B981
    'primary_dark': RGBColor(5, 150, 105),   # Darker green #059669
    'secondary': RGBColor(99, 102, 241),     # Indigo #6366F1
    'accent': RGBColor(245, 158, 11),        # Amber #F59E0B
    'dark': RGBColor(15, 23, 42),            # Slate 900 #0F172A
    'medium': RGBColor(51, 65, 85),          # Slate 700 #334155
    'light': RGBColor(241, 245, 249),        # Slate 100 #F1F5F9
    'white': RGBColor(255, 255, 255),
    'grade_a': RGBColor(34, 197, 94),        # Green
    'grade_b': RGBColor(132, 204, 22),       # Lime
    'grade_c': RGBColor(250, 204, 21),       # Yellow
    'grade_d': RGBColor(249, 115, 22),       # Orange
    'grade_e': RGBColor(239, 68, 68),        # Red
}

def set_shape_fill(shape, color):
    """Set solid fill color for a shape"""
    shape.fill.solid()
    shape.fill.fore_color.rgb = color

def set_shape_gradient(shape, color1, color2, angle=90):
    """Set gradient fill for a shape"""
    shape.fill.gradient()
    shape.fill.gradient_angle = angle
    shape.fill.gradient_stops[0].color.rgb = color1
    shape.fill.gradient_stops[1].color.rgb = color2

def add_text_box(slide, left, top, width, height, text, font_size=14, 
                 font_color=None, bold=False, align=PP_ALIGN.LEFT, font_name="Segoe UI"):
    """Add a styled text box"""
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.name = font_name
    p.font.bold = bold
    p.alignment = align
    if font_color:
        p.font.color.rgb = font_color
    return txBox

def add_rounded_rect(slide, left, top, width, height, color, radius=0.2):
    """Add a rounded rectangle"""
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    set_shape_fill(shape, color)
    shape.line.fill.background()
    return shape

def add_circle(slide, left, top, size, color):
    """Add a circle"""
    shape = slide.shapes.add_shape(
        MSO_SHAPE.OVAL,
        Inches(left), Inches(top), Inches(size), Inches(size)
    )
    set_shape_fill(shape, color)
    shape.line.fill.background()
    return shape

def add_side_accent(slide, color):
    """Add a colored accent bar on the left side"""
    shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(0), Inches(0), Inches(0.15), Inches(7.5)
    )
    set_shape_fill(shape, color)
    shape.line.fill.background()

def add_bottom_bar(slide, color):
    """Add a colored bar at the bottom"""
    shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(0), Inches(7.2), Inches(13.33), Inches(0.3)
    )
    set_shape_fill(shape, color)
    shape.line.fill.background()

def add_header_shape(slide, title_text, subtitle_text=None):
    """Add a styled header with gradient background"""
    # Header background
    header_bg = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(0), Inches(0), Inches(13.33), Inches(1.8)
    )
    set_shape_gradient(header_bg, COLORS['primary_dark'], COLORS['primary'], 0)
    header_bg.line.fill.background()
    
    # Title
    title_box = add_text_box(slide, 0.5, 0.4, 12, 0.8, title_text, 
                             font_size=36, font_color=COLORS['white'], bold=True)
    
    # Subtitle
    if subtitle_text:
        add_text_box(slide, 0.5, 1.1, 12, 0.5, subtitle_text, 
                     font_size=16, font_color=COLORS['light'])

def add_section_slide(slide, number, title):
    """Create a section divider slide"""
    # Full gradient background
    bg = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(0), Inches(0), Inches(13.33), Inches(7.5)
    )
    set_shape_gradient(bg, COLORS['dark'], COLORS['medium'], 135)
    bg.line.fill.background()
    
    # Large section number
    num_box = add_text_box(slide, 1, 2, 3, 2, f"0{number}", 
                           font_size=120, font_color=COLORS['primary'], bold=True)
    
    # Section title
    add_text_box(slide, 4.5, 2.8, 8, 1.5, title, 
                 font_size=48, font_color=COLORS['white'], bold=True)
    
    # Decorative line
    line = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(4.5), Inches(4.3), Inches(3), Inches(0.05)
    )
    set_shape_fill(line, COLORS['primary'])
    line.line.fill.background()

def add_bullet_card(slide, left, top, width, height, title, bullets, icon_color):
    """Add a card with title and bullet points"""
    # Card background
    card = add_rounded_rect(slide, left, top, width, height, COLORS['light'])
    
    # Icon circle
    add_circle(slide, left + 0.2, top + 0.2, 0.5, icon_color)
    
    # Title
    add_text_box(slide, left + 0.9, top + 0.25, width - 1.2, 0.4, title,
                 font_size=16, font_color=COLORS['dark'], bold=True)
    
    # Bullets
    y_offset = top + 0.8
    for bullet in bullets:
        add_text_box(slide, left + 0.3, y_offset, width - 0.6, 0.4, f"• {bullet}",
                     font_size=12, font_color=COLORS['medium'])
        y_offset += 0.35

def add_metric_card(slide, left, top, value, label, color):
    """Add a metric display card"""
    # Card background
    card = add_rounded_rect(slide, left, top, 2.8, 1.5, COLORS['light'])
    
    # Value
    add_text_box(slide, left, top + 0.2, 2.8, 0.7, value,
                 font_size=36, font_color=color, bold=True, align=PP_ALIGN.CENTER)
    
    # Label
    add_text_box(slide, left, top + 0.9, 2.8, 0.5, label,
                 font_size=11, font_color=COLORS['medium'], align=PP_ALIGN.CENTER)

def add_grade_badge(slide, left, top, grade, color):
    """Add a grade badge"""
    circle = add_circle(slide, left, top, 0.8, color)
    add_text_box(slide, left, top + 0.15, 0.8, 0.6, grade,
                 font_size=32, font_color=COLORS['white'], bold=True, align=PP_ALIGN.CENTER)

def create_presentation():
    """Create the complete presentation"""
    prs = Presentation()
    prs.slide_width = Inches(13.33)
    prs.slide_height = Inches(7.5)
    
    # Use blank layout
    blank_layout = prs.slide_layouts[6]
    
    # ========== SLIDE 1: Title Slide ==========
    slide = prs.slides.add_slide(blank_layout)
    
    # Gradient background
    bg = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(0), Inches(0), Inches(13.33), Inches(7.5)
    )
    set_shape_gradient(bg, COLORS['dark'], COLORS['medium'], 135)
    bg.line.fill.background()
    
    # Decorative circles
    add_circle(slide, 10, -1, 4, COLORS['primary'])
    add_circle(slide, 11, 5, 3, COLORS['secondary'])
    add_circle(slide, -1, 5, 2.5, COLORS['primary_dark'])
    
    # Main title
    add_text_box(slide, 1, 2, 10, 1.5, "Eco-Score Prediction", 
                 font_size=56, font_color=COLORS['white'], bold=True)
    add_text_box(slide, 1, 3.2, 10, 1, "& Explainability System", 
                 font_size=48, font_color=COLORS['primary'], bold=True)
    
    # Subtitle
    add_text_box(slide, 1, 4.5, 10, 0.8, 
                 "A Multi-Modal, Explainable Decision-Support System\nfor Food Environmental Sustainability Assessment",
                 font_size=20, font_color=COLORS['light'])
    
    # Grade badges showcase
    grades = [('A', COLORS['grade_a']), ('B', COLORS['grade_b']), ('C', COLORS['grade_c']),
              ('D', COLORS['grade_d']), ('E', COLORS['grade_e'])]
    for i, (grade, color) in enumerate(grades):
        add_grade_badge(slide, 1 + i * 1.1, 6, grade, color)
    
    # Project info
    add_text_box(slide, 1, 6.8, 5, 0.4, "M.Tech / B.E. Project Presentation",
                 font_size=14, font_color=COLORS['light'])
    
    # ========== SLIDE 2: Agenda ==========
    slide = prs.slides.add_slide(blank_layout)
    add_side_accent(slide, COLORS['primary'])
    add_header_shape(slide, "Agenda", "Presentation Overview")
    
    agenda_items = [
        ("1", "Literature Survey", "Research landscape and related work", COLORS['primary']),
        ("2", "Novelty Justification", "Contributions and innovations", COLORS['secondary']),
        ("3", "Architectural Design", "System design and components", COLORS['accent']),
        ("4", "Expected Outcomes", "Results and impact", COLORS['grade_a']),
    ]
    
    for i, (num, title, desc, color) in enumerate(agenda_items):
        left = 0.8 + (i % 2) * 6
        top = 2.2 + (i // 2) * 2.3
        
        # Card
        card = add_rounded_rect(slide, left, top, 5.5, 2, COLORS['light'])
        
        # Number circle
        add_circle(slide, left + 0.3, top + 0.3, 1, color)
        add_text_box(slide, left + 0.3, top + 0.45, 1, 0.6, num,
                     font_size=36, font_color=COLORS['white'], bold=True, align=PP_ALIGN.CENTER)
        
        # Title and description
        add_text_box(slide, left + 1.6, top + 0.4, 3.5, 0.5, title,
                     font_size=20, font_color=COLORS['dark'], bold=True)
        add_text_box(slide, left + 1.6, top + 1, 3.5, 0.8, desc,
                     font_size=14, font_color=COLORS['medium'])
    
    # ========== SLIDE 3: Section 1 - Literature Survey ==========
    slide = prs.slides.add_slide(blank_layout)
    add_section_slide(slide, 1, "Literature Survey")
    
    # ========== SLIDE 4: Literature Survey Overview ==========
    slide = prs.slides.add_slide(blank_layout)
    add_side_accent(slide, COLORS['primary'])
    add_header_shape(slide, "Literature Survey", "Research Landscape & Related Work")
    
    points = [
        ("Environmental Labels", "Eco-Score, Nutri-Score rely on LCA — accurate but costly to scale"),
        ("Open Food Facts", "Large open corpus with ingredients, packaging, nutrition, and grades"),
        ("Prior NLP Work", "Predicts food attributes (NOVA, carbon footprint) from product text"),
        ("EcoGradeML", "Closest prior work — predicts Eco-Score from ingredient lists"),
        ("Research Gap", "Limited packaging integration, explainability, and controlled comparisons"),
    ]
    
    for i, (title, desc) in enumerate(points):
        top = 2.1 + i * 1
        # Bullet point
        circle = add_circle(slide, 0.8, top + 0.15, 0.3, COLORS['primary'])
        add_text_box(slide, 1.3, top, 5, 0.4, title,
                     font_size=16, font_color=COLORS['dark'], bold=True)
        add_text_box(slide, 1.3, top + 0.4, 11, 0.5, desc,
                     font_size=13, font_color=COLORS['medium'])
    
    # ========== SLIDE 5: Key Prior Works ==========
    slide = prs.slides.add_slide(blank_layout)
    add_side_accent(slide, COLORS['primary'])
    add_header_shape(slide, "Key Prior Works", "Foundation Research")
    
    works = [
        ("Chantal et al. (2017)", "Nutri-Score — ordinal front-of-pack labeling framework"),
        ("Arora et al. (2025)", "ML on OFF for NOVA food processing prediction"),
        ("Balaji et al. (2023)", "CaML — zero-shot carbon footprint via text similarity"),
        ("Cao et al. (2020)", "CORAL — ordinal regression respecting rank order"),
        ("Chen et al. (2024)", "BGE-M3 — multilingual dense text embeddings"),
        ("EcoGradeML", "Ingredient-based Eco-Score prediction baseline"),
    ]
    
    for i, (author, desc) in enumerate(works):
        col = i % 2
        row = i // 2
        left = 0.6 + col * 6.2
        top = 2.1 + row * 1.6
        
        card = add_rounded_rect(slide, left, top, 5.8, 1.4, COLORS['light'])
        add_text_box(slide, left + 0.3, top + 0.25, 5.2, 0.4, author,
                     font_size=14, font_color=COLORS['secondary'], bold=True)
        add_text_box(slide, left + 0.3, top + 0.7, 5.2, 0.6, desc,
                     font_size=12, font_color=COLORS['medium'])
    
    # ========== SLIDE 6: EcoGradeML Comparison ==========
    slide = prs.slides.add_slide(blank_layout)
    add_side_accent(slide, COLORS['primary'])
    add_header_shape(slide, "EcoGradeML vs. Proposed System", "Gap Analysis")
    
    # EcoGradeML box
    card1 = add_rounded_rect(slide, 0.6, 2.1, 5.8, 3, COLORS['light'])
    add_text_box(slide, 0.9, 2.3, 5.2, 0.5, "EcoGradeML Limitations",
                 font_size=18, font_color=COLORS['grade_e'], bold=True)
    
    limitations = ["Text-focused design only", "Limited structured packaging features", 
                   "Limited explainability", "No controlled comparison"]
    for i, lim in enumerate(limitations):
        add_text_box(slide, 1.1, 2.9 + i * 0.5, 5, 0.4, f"✗ {lim}",
                     font_size=13, font_color=COLORS['medium'])
    
    # Arrow
    arrow = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(6.6), Inches(3.3), Inches(0.8), Inches(0.4))
    set_shape_fill(arrow, COLORS['primary'])
    arrow.line.fill.background()
    
    # Our approach box
    card2 = add_rounded_rect(slide, 7.6, 2.1, 5.2, 3, COLORS['light'])
    add_text_box(slide, 7.9, 2.3, 4.6, 0.5, "Our Extensions",
                 font_size=18, font_color=COLORS['grade_a'], bold=True)
    
    extensions = ["Multi-modal fusion", "XAI with SHAP", "Production deployment", "Rigorous ablations"]
    for i, ext in enumerate(extensions):
        add_text_box(slide, 8.1, 2.9 + i * 0.5, 4.4, 0.4, f"✓ {ext}",
                     font_size=13, font_color=COLORS['medium'])
    
    # Key insight box
    insight = add_rounded_rect(slide, 0.6, 5.4, 12.1, 1.3, COLORS['primary'])
    add_text_box(slide, 0.9, 5.6, 11.5, 1, 
                 "Key Insight: Our extension adds multi-modal fusion + XAI + deployment + rigorous ablations",
                 font_size=16, font_color=COLORS['white'], bold=True, align=PP_ALIGN.CENTER)
    
    # ========== SLIDE 7: Research Gaps ==========
    slide = prs.slides.add_slide(blank_layout)
    add_side_accent(slide, COLORS['primary'])
    add_header_shape(slide, "Research Gaps Addressed", "What We Solve")
    
    gaps = [
        ("Holistic Modeling", "Food matrix + containment vessel + metadata"),
        ("Lexical Ambiguity", "When ingredient text alone is insufficient"),
        ("Information Gain", "Formulations vs. product names quantified"),
        ("Model Comparison", "TF-IDF + trees vs. dense transformer embeddings"),
        ("Actionable Insights", "Turn prediction into decision support"),
    ]
    
    for i, (title, desc) in enumerate(gaps):
        top = 2.1 + i * 1
        # Number badge
        num_circle = add_circle(slide, 0.8, top + 0.1, 0.5, COLORS['secondary'])
        add_text_box(slide, 0.8, top + 0.2, 0.5, 0.4, str(i+1),
                     font_size=16, font_color=COLORS['white'], bold=True, align=PP_ALIGN.CENTER)
        add_text_box(slide, 1.5, top, 4, 0.4, title,
                     font_size=16, font_color=COLORS['dark'], bold=True)
        add_text_box(slide, 1.5, top + 0.45, 11, 0.5, desc,
                     font_size=13, font_color=COLORS['medium'])
    
    # ========== SLIDE 8: Section 2 - Novelty ==========
    slide = prs.slides.add_slide(blank_layout)
    add_section_slide(slide, 2, "Novelty Justification")
    
    # ========== SLIDE 9: Novelty Focus ==========
    slide = prs.slides.add_slide(blank_layout)
    add_side_accent(slide, COLORS['secondary'])
    add_header_shape(slide, "Novelty Focus", "System Design & Evaluation")
    
    # Central message
    center_card = add_rounded_rect(slide, 1, 2.2, 11.3, 1.5, COLORS['secondary'])
    add_text_box(slide, 1.3, 2.5, 10.7, 1.2, 
                 "Novelty lies in integrated system design and rigorous experimental evaluation\n— not new ML algorithms",
                 font_size=18, font_color=COLORS['white'], bold=True, align=PP_ALIGN.CENTER)
    
    focus_points = [
        "Transforms basic text prediction into a multi-modal sustainability mining system",
        "Builds an algorithmic shortcut for sustainability tracking at scale",
        "Combines prediction, confidence, SHAP, ablation, and comparison in one pipeline",
    ]
    
    for i, point in enumerate(focus_points):
        add_text_box(slide, 1.2, 4.1 + i * 0.8, 11, 0.7, f"→ {point}",
                     font_size=15, font_color=COLORS['dark'])
    
    # ========== SLIDE 10: Contribution 1 ==========
    slide = prs.slides.add_slide(blank_layout)
    add_side_accent(slide, COLORS['secondary'])
    add_header_shape(slide, "Contribution 1", "Context-Aware Text Mining")
    
    # Input features
    inputs = ["Ingredients", "Packaging", "Category", "Labels", "Nutrition"]
    for i, inp in enumerate(inputs):
        card = add_rounded_rect(slide, 0.6 + i * 2.5, 2.2, 2.3, 0.8, COLORS['light'])
        add_text_box(slide, 0.6 + i * 2.5, 2.4, 2.3, 0.5, inp,
                     font_size=13, font_color=COLORS['dark'], bold=True, align=PP_ALIGN.CENTER)
    
    # Arrow down
    arrow = slide.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(6.2), Inches(3.1), Inches(0.5), Inches(0.6))
    set_shape_fill(arrow, COLORS['secondary'])
    arrow.line.fill.background()
    
    # Stage 1
    stage1 = add_rounded_rect(slide, 2, 3.9, 4.5, 1.2, COLORS['primary'])
    add_text_box(slide, 2.2, 4.1, 4.1, 0.4, "Stage 1: Semantic Clustering",
                 font_size=14, font_color=COLORS['white'], bold=True)
    add_text_box(slide, 2.2, 4.5, 4.1, 0.5, "30 commodity families",
                 font_size=12, font_color=COLORS['light'])
    
    # Stage 2
    stage2 = add_rounded_rect(slide, 7, 3.9, 4.5, 1.2, COLORS['secondary'])
    add_text_box(slide, 7.2, 4.1, 4.1, 0.4, "Stage 2: Ordinal Prediction",
                 font_size=14, font_color=COLORS['white'], bold=True)
    add_text_box(slide, 7.2, 4.5, 4.1, 0.5, "Grade A–E with confidence",
                 font_size=12, font_color=COLORS['light'])
    
    # Key insight
    add_text_box(slide, 0.8, 5.5, 12, 1, 
                 "Frame as holistic footprint assessment: evaluates product + containment vessel together",
                 font_size=15, font_color=COLORS['dark'], bold=True)
    
    # ========== SLIDE 11: Contribution 2 ==========
    slide = prs.slides.add_slide(blank_layout)
    add_side_accent(slide, COLORS['secondary'])
    add_header_shape(slide, "Contribution 2", "Mitigating Lexical Ambiguity")
    
    # Key stat
    stat_card = add_rounded_rect(slide, 1, 2.2, 3.5, 2, COLORS['accent'])
    add_text_box(slide, 1, 2.5, 3.5, 0.8, "~16%",
                 font_size=56, font_color=COLORS['white'], bold=True, align=PP_ALIGN.CENTER)
    add_text_box(slide, 1, 3.4, 3.5, 0.6, "of products share\nidentical ingredients",
                 font_size=13, font_color=COLORS['white'], align=PP_ALIGN.CENTER)
    
    # Explanation
    points = [
        "Same ingredient text but different Eco-Score",
        "Packaging is the main differentiator in these conflict rows",
        "Multi-hot packaging tokens resolve ambiguity text-only models miss",
        "Proves model resolves semantic conflicts — not just memorizing words",
    ]
    
    for i, point in enumerate(points):
        add_text_box(slide, 5, 2.3 + i * 0.7, 7.5, 0.6, f"• {point}",
                     font_size=14, font_color=COLORS['dark'])
    
    # Visual example
    example_card = add_rounded_rect(slide, 1, 4.6, 11.5, 2, COLORS['light'])
    add_text_box(slide, 1.3, 4.8, 11, 0.4, "Example: Same ingredients, different packaging",
                 font_size=14, font_color=COLORS['secondary'], bold=True)
    add_text_box(slide, 1.5, 5.3, 5, 0.4, "🥛 Sugar, cocoa, milk + Plastic bottle → Grade D",
                 font_size=13, font_color=COLORS['medium'])
    add_text_box(slide, 6.5, 5.3, 5.5, 0.4, "🥛 Sugar, cocoa, milk + Glass jar → Grade B",
                 font_size=13, font_color=COLORS['medium'])
    add_text_box(slide, 1.5, 5.9, 10, 0.4, "Packaging difference drives 2-grade improvement!",
                 font_size=13, font_color=COLORS['primary'], bold=True)
    
    # ========== SLIDE 12: Contribution 3 ==========
    slide = prs.slides.add_slide(blank_layout)
    add_side_accent(slide, COLORS['secondary'])
    add_header_shape(slide, "Contribution 3", "Controlled Input Study")
    
    # Arm A
    arm_a = add_rounded_rect(slide, 0.8, 2.2, 5.5, 2.5, COLORS['primary'])
    add_text_box(slide, 1, 2.4, 5.1, 0.5, "Arm A: Ingredients",
                 font_size=20, font_color=COLORS['white'], bold=True)
    add_text_box(slide, 1.2, 3, 4.9, 1.5, 
                 "• Detailed formulation text\n• Ingredients + packaging\n• Full compositional info",
                 font_size=14, font_color=COLORS['light'])
    
    # VS
    vs_circle = add_circle(slide, 6.1, 2.9, 1.2, COLORS['dark'])
    add_text_box(slide, 6.1, 3.2, 1.2, 0.5, "VS",
                 font_size=24, font_color=COLORS['white'], bold=True, align=PP_ALIGN.CENTER)
    
    # Arm B
    arm_b = add_rounded_rect(slide, 7.3, 2.2, 5.5, 2.5, COLORS['secondary'])
    add_text_box(slide, 7.5, 2.4, 5.1, 0.5, "Arm B: Product Name",
                 font_size=20, font_color=COLORS['white'], bold=True)
    add_text_box(slide, 7.7, 3, 4.9, 1.5, 
                 "• Product name only\n• Product name + packaging\n• Limited compositional info",
                 font_size=14, font_color=COLORS['light'])
    
    # Key insight
    insight_card = add_rounded_rect(slide, 0.8, 5, 12, 1.7, COLORS['light'])
    add_text_box(slide, 1.1, 5.2, 11.4, 0.5, "Same Stage 1 → Stage 2 architecture in both arms",
                 font_size=16, font_color=COLORS['dark'], bold=True)
    add_text_box(slide, 1.1, 5.7, 11.4, 1, 
                 "Only the text source changes — enabling fair methodological comparison\nQuantifies information gain from detailed formulations",
                 font_size=14, font_color=COLORS['medium'])
    
    # ========== SLIDE 13: Contributions 4-6 ==========
    slide = prs.slides.add_slide(blank_layout)
    add_side_accent(slide, COLORS['secondary'])
    add_header_shape(slide, "Contributions 4–6", "Additional Innovations")
    
    contribs = [
        ("4", "Ingredient Sensitivity", "Leave-one-out ablation for reformulation guidance", COLORS['accent']),
        ("5", "Integrated XAI", "SHAP + confidence + natural-language summaries", COLORS['primary']),
        ("6", "Empirical Insight", "XGBoost retains packaging tokens better than LaBSE", COLORS['secondary']),
    ]
    
    for i, (num, title, desc, color) in enumerate(contribs):
        top = 2.2 + i * 1.6
        # Number badge
        num_circle = add_circle(slide, 0.8, top + 0.1, 0.7, color)
        add_text_box(slide, 0.8, top + 0.25, 0.7, 0.5, num,
                     font_size=24, font_color=COLORS['white'], bold=True, align=PP_ALIGN.CENTER)
        add_text_box(slide, 1.8, top + 0.1, 10, 0.5, title,
                     font_size=18, font_color=COLORS['dark'], bold=True)
        add_text_box(slide, 1.8, top + 0.6, 10, 0.6, desc,
                     font_size=14, font_color=COLORS['medium'])
    
    # System deployment
    deploy_card = add_rounded_rect(slide, 0.8, 5.6, 12, 1.2, COLORS['dark'])
    add_text_box(slide, 1.1, 5.8, 11.4, 0.9, 
                 "End-to-end decision-support system: FastAPI + React Dashboard + CLI Tools",
                 font_size=16, font_color=COLORS['white'], bold=True, align=PP_ALIGN.CENTER)
    
    # ========== SLIDE 14: Section 3 - Architecture ==========
    slide = prs.slides.add_slide(blank_layout)
    add_section_slide(slide, 3, "Architectural Design")
    
    # ========== SLIDE 15: System Overview ==========
    slide = prs.slides.add_slide(blank_layout)
    add_side_accent(slide, COLORS['accent'])
    add_header_shape(slide, "System Overview", "Two-Stage Multi-Modal Pipeline")
    
    # Pipeline stages
    stages = [
        ("INPUT", "Ingredients | Packaging\nCategory | Labels | Nutrition", COLORS['light'], COLORS['dark']),
        ("STAGE 1", "Semantic Clustering\n30 commodity families", COLORS['primary'], COLORS['white']),
        ("STAGE 2", "Ordinal Prediction\nGrade A–E + Confidence", COLORS['secondary'], COLORS['white']),
        ("XAI", "SHAP + LOO Ablation\nNarrative Generation", COLORS['accent'], COLORS['white']),
        ("OUTPUT", "API / Dashboard / CLI\nDecision Support", COLORS['dark'], COLORS['white']),
    ]
    
    for i, (title, desc, bg_color, text_color) in enumerate(stages):
        left = 0.5 + i * 2.6
        card = add_rounded_rect(slide, left, 2.3, 2.4, 2.2, bg_color)
        add_text_box(slide, left, 2.5, 2.4, 0.5, title,
                     font_size=14, font_color=text_color, bold=True, align=PP_ALIGN.CENTER)
        add_text_box(slide, left + 0.1, 3.1, 2.2, 1.2, desc,
                     font_size=11, font_color=text_color if bg_color != COLORS['light'] else COLORS['medium'], 
                     align=PP_ALIGN.CENTER)
        
        # Arrows between stages
        if i < len(stages) - 1:
            arrow = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(left + 2.4), Inches(3.2), Inches(0.25), Inches(0.3))
            set_shape_fill(arrow, COLORS['medium'])
            arrow.line.fill.background()
    
    # Design principle
    principle_card = add_rounded_rect(slide, 0.8, 4.9, 11.7, 1.8, COLORS['light'])
    add_text_box(slide, 1.1, 5.1, 11.1, 0.5, "Design Principle",
                 font_size=16, font_color=COLORS['dark'], bold=True)
    add_text_box(slide, 1.1, 5.6, 11.1, 1, 
                 "Separate semantic understanding (Stage 1) from ordinal grading (Stage 2)\n→ Enables modular improvements and better interpretability",
                 font_size=14, font_color=COLORS['medium'])
    
    # ========== SLIDE 16: Architecture Flow ==========
    slide = prs.slides.add_slide(blank_layout)
    add_side_accent(slide, COLORS['accent'])
    add_header_shape(slide, "Architecture Flow", "Detailed Data Pipeline")
    
    # Stage 1 box
    s1_card = add_rounded_rect(slide, 0.5, 2.1, 6, 2.2, COLORS['light'])
    add_text_box(slide, 0.7, 2.3, 5.6, 0.4, "Stage 1: Semantic Clustering",
                 font_size=16, font_color=COLORS['primary'], bold=True)
    s1_text = "• Combine ingredients + packaging → stage1_text\n• MPNet (all-mpnet-base-v2) → 768-d embedding\n• MLP [1024 → 512 → 256 → 30] → soft probs"
    add_text_box(slide, 0.8, 2.8, 5.5, 1.4, s1_text,
                 font_size=12, font_color=COLORS['medium'])
    
    # Stage 2 box
    s2_card = add_rounded_rect(slide, 6.8, 2.1, 6, 2.2, COLORS['light'])
    add_text_box(slide, 7, 2.3, 5.6, 0.4, "Stage 2: Feature Engineering",
                 font_size=16, font_color=COLORS['secondary'], bold=True)
    s2_text = "• TF-IDF word + char n-grams (sparse)\n• 30-d Stage 1 soft cluster probabilities\n• 224-d structured: packaging, category, labels"
    add_text_box(slide, 7.1, 2.8, 5.5, 1.4, s2_text,
                 font_size=12, font_color=COLORS['medium'])
    
    # XAI box
    xai_card = add_rounded_rect(slide, 0.5, 4.6, 6, 2.2, COLORS['light'])
    add_text_box(slide, 0.7, 4.8, 5.6, 0.4, "Prediction & Explainability",
                 font_size=16, font_color=COLORS['accent'], bold=True)
    xai_text = "• CORAL ordinal loss: A < B < C < D < E\n• SHAP: ranks top drivers\n• LOO ablation: ingredient sensitivity"
    add_text_box(slide, 0.8, 5.3, 5.5, 1.4, xai_text,
                 font_size=12, font_color=COLORS['medium'])
    
    # Output box
    out_card = add_rounded_rect(slide, 6.8, 4.6, 6, 2.2, COLORS['light'])
    add_text_box(slide, 7, 4.8, 5.6, 0.4, "Outputs",
                 font_size=16, font_color=COLORS['dark'], bold=True)
    out_text = "• Grade (A–E) + Confidence %\n• Tier: Good / Mid / Bad\n• SHAP feature attributions\n• Natural-language narrative"
    add_text_box(slide, 7.1, 5.3, 5.5, 1.4, out_text,
                 font_size=12, font_color=COLORS['medium'])
    
    # ========== SLIDE 17: Key Design Decisions ==========
    slide = prs.slides.add_slide(blank_layout)
    add_side_accent(slide, COLORS['accent'])
    add_header_shape(slide, "Key Design Decisions", "Technology Choices")
    
    decisions = [
        ("Two Stages", "Decouple semantic clustering from ordinal grading", COLORS['primary']),
        ("MPNet", "Strong semantic similarity for multilingual ingredient text", COLORS['secondary']),
        ("TF-IDF", "Preserves decisive sparse packaging tokens", COLORS['accent']),
        ("XGBoost", "Best for tabular-text hybrid sustainability data", COLORS['grade_a']),
        ("CORAL", "Reduces severe ordinal misclassifications", COLORS['grade_c']),
    ]
    
    for i, (tech, reason, color) in enumerate(decisions):
        col = i % 2
        row = i // 2
        left = 0.6 + col * 6.3
        top = 2.1 + row * 1.6
        
        card = add_rounded_rect(slide, left, top, 6, 1.4, COLORS['light'])
        
        # Tech badge
        badge = add_rounded_rect(slide, left + 0.2, top + 0.2, 1.8, 0.5, color)
        add_text_box(slide, left + 0.2, top + 0.25, 1.8, 0.4, tech,
                     font_size=11, font_color=COLORS['white'], bold=True, align=PP_ALIGN.CENTER)
        
        add_text_box(slide, left + 0.3, top + 0.8, 5.4, 0.5, reason,
                     font_size=12, font_color=COLORS['medium'])
    
    # ========== SLIDE 18: Section 4 - Expected Outcomes ==========
    slide = prs.slides.add_slide(blank_layout)
    add_section_slide(slide, 4, "Expected Outcomes")
    
    # ========== SLIDE 19: Quantitative Outcomes ==========
    slide = prs.slides.add_slide(blank_layout)
    add_side_accent(slide, COLORS['grade_a'])
    add_header_shape(slide, "Quantitative Outcomes", "Multi-Metric Evaluation")
    
    # Metrics cards
    metrics = [
        ("61.0%", "5-Class\nAccuracy", COLORS['secondary']),
        ("91.2%", "Adjacent\nAccuracy", COLORS['primary']),
        ("75.4%", "3-Tier\nAccuracy", COLORS['accent']),
        ("0.613", "Macro\nF1 Score", COLORS['grade_a']),
    ]
    
    for i, (value, label, color) in enumerate(metrics):
        left = 0.8 + i * 3.1
        add_metric_card(slide, left, 2.2, value, label, color)
    
    # Explanations
    explanations = [
        ("Exact 5-class", "Precise A–E grade matching"),
        ("Adjacent accuracy", "Predictions within ±1 grade (operational near-miss safety)"),
        ("3-tier accuracy", "Good (A–B) / Mid (C) / Bad (D–E) consumer decisions"),
        ("Macro F1", "Balanced performance across all grade classes"),
    ]
    
    for i, (metric, desc) in enumerate(explanations):
        add_text_box(slide, 0.8, 4.1 + i * 0.6, 2.5, 0.5, metric,
                     font_size=13, font_color=COLORS['dark'], bold=True)
        add_text_box(slide, 3.5, 4.1 + i * 0.6, 9, 0.5, desc,
                     font_size=13, font_color=COLORS['medium'])
    
    # ========== SLIDE 20: Why Multiple Metrics ==========
    slide = prs.slides.add_slide(blank_layout)
    add_side_accent(slide, COLORS['grade_a'])
    add_header_shape(slide, "Why Multiple Metrics Matter", "Ordinal Evaluation")
    
    # Visual example
    example_card = add_rounded_rect(slide, 0.8, 2.2, 12, 2.5, COLORS['light'])
    add_text_box(slide, 1.1, 2.4, 11.4, 0.5, "Eco-Score is Ordinal — Error Magnitude Matters",
                 font_size=18, font_color=COLORS['dark'], bold=True)
    
    # Grade badges row
    for i, (grade, color) in enumerate([('A', COLORS['grade_a']), ('B', COLORS['grade_b']), 
                                         ('C', COLORS['grade_c']), ('D', COLORS['grade_d']), 
                                         ('E', COLORS['grade_e'])]):
        add_grade_badge(slide, 2 + i * 2, 3, grade, color)
    
    add_text_box(slide, 1.1, 4, 5, 0.4, "A → B = Near miss ✓",
                 font_size=14, font_color=COLORS['grade_a'], bold=True)
    add_text_box(slide, 7, 4, 5, 0.4, "A → E = Critical failure ✗",
                 font_size=14, font_color=COLORS['grade_e'], bold=True)
    
    # Points
    points = [
        "Adjacent accuracy shows the model ranks products along the environmental axis",
        "3-tier accuracy matches buy / maybe / avoid consumer behavior",
        "Single-metric reporting understates real-world utility",
    ]
    
    for i, point in enumerate(points):
        add_text_box(slide, 0.8, 5 + i * 0.6, 12, 0.5, f"→ {point}",
                     font_size=14, font_color=COLORS['dark'])
    
    # ========== SLIDE 21: Model Comparison ==========
    slide = prs.slides.add_slide(blank_layout)
    add_side_accent(slide, COLORS['grade_a'])
    add_header_shape(slide, "Model Comparison", "Ablation & Comparative Results")
    
    models = [
        ("XGBoost Enhanced", "59.8%", "90.7%", "Best", COLORS['primary']),
        ("XGBoost Baseline", "55.0%", "87.7%", "+4.9pp gain", COLORS['secondary']),
        ("TF-IDF + LogReg", "54.9%", "88.3%", "Linear baseline", COLORS['accent']),
        ("LaBSE + CORAL", "53.8%", "87.6%", "Dense embeddings", COLORS['medium']),
    ]
    
    # Header row
    add_text_box(slide, 1, 2.2, 3, 0.4, "Model",
                 font_size=14, font_color=COLORS['dark'], bold=True)
    add_text_box(slide, 4.5, 2.2, 2, 0.4, "Accuracy",
                 font_size=14, font_color=COLORS['dark'], bold=True, align=PP_ALIGN.CENTER)
    add_text_box(slide, 7, 2.2, 2, 0.4, "Adjacent",
                 font_size=14, font_color=COLORS['dark'], bold=True, align=PP_ALIGN.CENTER)
    add_text_box(slide, 9.5, 2.2, 3, 0.4, "Notes",
                 font_size=14, font_color=COLORS['dark'], bold=True)
    
    for i, (name, acc, adj, notes, color) in enumerate(models):
        top = 2.7 + i * 0.9
        row_bg = add_rounded_rect(slide, 0.8, top, 11.7, 0.75, COLORS['light'] if i % 2 == 0 else COLORS['white'])
        
        # Color indicator
        indicator = add_rounded_rect(slide, 0.9, top + 0.15, 0.15, 0.45, color)
        
        add_text_box(slide, 1.2, top + 0.15, 3, 0.5, name,
                     font_size=13, font_color=COLORS['dark'], bold=True)
        add_text_box(slide, 4.5, top + 0.15, 2, 0.5, acc,
                     font_size=13, font_color=COLORS['medium'], align=PP_ALIGN.CENTER)
        add_text_box(slide, 7, top + 0.15, 2, 0.5, adj,
                     font_size=13, font_color=COLORS['medium'], align=PP_ALIGN.CENTER)
        add_text_box(slide, 9.5, top + 0.15, 3, 0.5, notes,
                     font_size=12, font_color=color, bold=True)
    
    # Key findings
    findings_card = add_rounded_rect(slide, 0.8, 5.5, 12, 1.2, COLORS['dark'])
    add_text_box(slide, 1.1, 5.7, 11.4, 0.9, 
                 "Key Finding: Structured features add ~5pp over text-only • XGBoost retains packaging signals dense embeddings lose",
                 font_size=14, font_color=COLORS['white'], align=PP_ALIGN.CENTER)
    
    # ========== SLIDE 22: System Outcomes ==========
    slide = prs.slides.add_slide(blank_layout)
    add_side_accent(slide, COLORS['grade_a'])
    add_header_shape(slide, "System Outcomes", "Qualitative & Interactive Features")
    
    features = [
        ("Interactive Dashboard", "Confidence and tier classification display", "⚡"),
        ("SHAP Explanations", "Human-readable feature attributions", "🔍"),
        ("Ingredient Sensitivity", "Reformulation simulation", "🧪"),
        ("Natural Language", "Plain-English summaries for users", "💬"),
        ("Fast Inference", "FastAPI + React (<100ms)", "🚀"),
    ]
    
    for i, (title, desc, icon) in enumerate(features):
        col = i % 2
        row = i // 2
        left = 0.6 + col * 6.3
        top = 2.1 + row * 1.5
        
        card = add_rounded_rect(slide, left, top, 6, 1.3, COLORS['light'])
        add_text_box(slide, left + 0.3, top + 0.2, 0.5, 0.5, icon,
                     font_size=20, font_color=COLORS['dark'])
        add_text_box(slide, left + 0.9, top + 0.2, 4.8, 0.4, title,
                     font_size=14, font_color=COLORS['dark'], bold=True)
        add_text_box(slide, left + 0.9, top + 0.65, 4.8, 0.5, desc,
                     font_size=12, font_color=COLORS['medium'])
    
    # Deployment stack
    stack_card = add_rounded_rect(slide, 0.8, 5.5, 12, 1.2, COLORS['secondary'])
    add_text_box(slide, 1.1, 5.7, 11.4, 0.9, 
                 "Production Stack: FastAPI Backend + React Dashboard + CLI Tools",
                 font_size=16, font_color=COLORS['white'], bold=True, align=PP_ALIGN.CENTER)
    
    # ========== SLIDE 23: Practical Impact ==========
    slide = prs.slides.add_slide(blank_layout)
    add_side_accent(slide, COLORS['grade_a'])
    add_header_shape(slide, "Practical Impact", "Stakeholder Benefits")
    
    stakeholders = [
        ("Consumers", "Transparent scoring with plain-English explanations", COLORS['primary']),
        ("Manufacturers", "Simulate recipe and packaging changes before R&D", COLORS['secondary']),
        ("Retailers", "Bulk catalog screening via REST API integration", COLORS['accent']),
    ]
    
    for i, (who, benefit, color) in enumerate(stakeholders):
        left = 0.6 + i * 4.2
        card = add_rounded_rect(slide, left, 2.2, 4, 2.5, color)
        add_text_box(slide, left, 2.5, 4, 0.5, who,
                     font_size=18, font_color=COLORS['white'], bold=True, align=PP_ALIGN.CENTER)
        add_text_box(slide, left + 0.2, 3.1, 3.6, 1.4, benefit,
                     font_size=13, font_color=COLORS['light'], align=PP_ALIGN.CENTER)
    
    # Limitations
    lim_card = add_rounded_rect(slide, 0.8, 5, 12, 1.8, COLORS['light'])
    add_text_box(slide, 1.1, 5.2, 11.4, 0.4, "Current Limitations",
                 font_size=16, font_color=COLORS['dark'], bold=True)
    limitations = "• France-focused training data • Proxy for LCA, not certified • ~60% exact accuracy ceiling"
    add_text_box(slide, 1.1, 5.7, 11.4, 0.5, limitations,
                 font_size=13, font_color=COLORS['medium'])
    future = "Future: Broader locales, more categories, regulatory validation"
    add_text_box(slide, 1.1, 6.2, 11.4, 0.4, future,
                 font_size=13, font_color=COLORS['secondary'], bold=True)
    
    # ========== SLIDE 24: Thank You ==========
    slide = prs.slides.add_slide(blank_layout)
    
    # Gradient background
    bg = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(0), Inches(0), Inches(13.33), Inches(7.5)
    )
    set_shape_gradient(bg, COLORS['dark'], COLORS['medium'], 135)
    bg.line.fill.background()
    
    # Decorative elements
    add_circle(slide, -1, -1, 4, COLORS['primary'])
    add_circle(slide, 11, 5, 3, COLORS['secondary'])
    
    # Thank you text
    add_text_box(slide, 0, 2.5, 13.33, 1.2, "Thank You",
                 font_size=72, font_color=COLORS['white'], bold=True, align=PP_ALIGN.CENTER)
    
    add_text_box(slide, 0, 4, 13.33, 0.8, "Questions & Discussion",
                 font_size=28, font_color=COLORS['primary'], align=PP_ALIGN.CENTER)
    
    # Grade badges
    grades = [('A', COLORS['grade_a']), ('B', COLORS['grade_b']), ('C', COLORS['grade_c']),
              ('D', COLORS['grade_d']), ('E', COLORS['grade_e'])]
    for i, (grade, color) in enumerate(grades):
        add_grade_badge(slide, 4.5 + i * 1.1, 5.5, grade, color)
    
    # Contact/info
    add_text_box(slide, 0, 6.5, 13.33, 0.5, "Eco-Score Prediction & Explainability System",
                 font_size=14, font_color=COLORS['light'], align=PP_ALIGN.CENTER)
    
    # Save presentation
    prs.save('Eco_Score_Project_Presentation_Enhanced.pptx')
    print("✅ Enhanced presentation saved as 'Eco_Score_Project_Presentation_Enhanced.pptx'")

if __name__ == "__main__":
    create_presentation()
