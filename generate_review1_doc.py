"""
Generate Review 1 consolidated document with four main headings:
  1. Literature Survey
  2. Novelty Justification
  3. Architectural Design for Proposed System
  4. Expected Outcomes

Sources: review1/ folder documents
Output:  review1/Review1_Document.docx
"""

import os
import copy
from docx import Document
from docx.shared import Pt, Inches, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn, nsdecls
from docx.oxml import parse_xml
from io import BytesIO

# ── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REVIEW1_DIR = os.path.join(BASE_DIR, "review1")
OUTPUT_PATH = os.path.join(REVIEW1_DIR, "Review1_Document.docx")

SOURCE_MAP = {
    "Literature Survey": os.path.join(REVIEW1_DIR, "Literature_Survey.docx"),
    "Novelty Justification": os.path.join(REVIEW1_DIR, "Novelty_Justification.docx"),
    "Architectural Design for Proposed System": os.path.join(
        REVIEW1_DIR, "Architectural_Flow_Design_Proposed_System.docx"
    ),
    "Expected Outcomes": os.path.join(REVIEW1_DIR, "Expected_Outcomes.docx"),
}


# ── Styling helpers ─────────────────────────────────────────────────────────
def set_run_font(run, name="Calibri", size=11, bold=False, italic=False, color=None):
    """Apply font properties to a run."""
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    if color:
        run.font.color.rgb = RGBColor(*color)


def add_main_heading(doc, text, number):
    """Add a styled top-level heading (e.g. '1. Literature Survey')."""
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.LEFT
    para.space_before = Pt(24)
    para.space_after = Pt(12)
    run = para.add_run(f"{number}. {text}")
    set_run_font(run, name="Calibri", size=16, bold=True, color=(0, 51, 102))
    # Add a bottom border line
    pPr = para._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        '  <w:bottom w:val="single" w:sz="6" w:space="1" w:color="003366"/>'
        "</w:pBdr>"
    )
    pPr.append(pBdr)
    return para


def add_title_page(doc):
    """Add a professional title page."""
    # Add some spacing
    for _ in range(4):
        doc.add_paragraph()

    # Title
    title_para = doc.add_paragraph()
    title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_para.space_after = Pt(6)
    run = title_para.add_run("REVIEW 1")
    set_run_font(run, name="Calibri", size=28, bold=True, color=(0, 51, 102))

    # Subtitle
    subtitle_para = doc.add_paragraph()
    subtitle_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle_para.space_after = Pt(24)
    run = subtitle_para.add_run(
        "AI-Driven Eco-Score Prediction and Explainability\n"
        "for Food Product Sustainability Assessment"
    )
    set_run_font(run, name="Calibri", size=14, italic=True, color=(80, 80, 80))

    # Decorative line
    line_para = doc.add_paragraph()
    line_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = line_para.add_run("━" * 50)
    set_run_font(run, name="Calibri", size=12, color=(0, 102, 153))

    # Headings list
    headings_para = doc.add_paragraph()
    headings_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    headings_para.space_before = Pt(24)
    headings = [
        "1. Literature Survey",
        "2. Novelty Justification",
        "3. Architectural Design for Proposed System",
        "4. Expected Outcomes",
    ]
    for i, h in enumerate(headings):
        run = headings_para.add_run(h)
        set_run_font(run, name="Calibri", size=12, bold=True, color=(0, 51, 102))
        if i < len(headings) - 1:
            run = headings_para.add_run("\n")
            set_run_font(run, name="Calibri", size=12)

    doc.add_page_break()


def copy_paragraph(source_para, target_doc):
    """Copy a paragraph preserving formatting (runs, styles, alignment)."""
    new_para = target_doc.add_paragraph()

    # Copy paragraph formatting
    if source_para.alignment is not None:
        new_para.alignment = source_para.alignment

    # Copy paragraph-level XML properties (spacing, indentation, etc.)
    source_pPr = source_para._p.find(qn("w:pPr"))
    if source_pPr is not None:
        new_pPr = copy.deepcopy(source_pPr)
        if new_para._p.find(qn("w:pPr")) is not None:
            new_para._p.remove(new_para._p.find(qn("w:pPr")))
        new_para._p.insert(0, new_pPr)

    # Copy each child element (runs, hyperlinks, images, etc.)
    for child in source_para._p:
        tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag
        if tag == "pPr":
            continue  # Already handled
        new_child = copy.deepcopy(child)
        new_para._p.append(new_child)

    return new_para


def copy_table(source_table, target_doc):
    """Copy a table to the target document preserving structure and formatting."""
    # Create a new table with the same dimensions
    rows = len(source_table.rows)
    cols = len(source_table.columns)
    new_table = target_doc.add_table(rows=rows, cols=cols)
    new_table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Apply a clean style
    new_table.style = "Table Grid"

    # Copy cell contents and formatting
    for i, row in enumerate(source_table.rows):
        for j, cell in enumerate(row.cells):
            target_cell = new_table.cell(i, j)
            # Clear default paragraph
            target_cell.text = ""
            if target_cell.paragraphs:
                target_cell.paragraphs[0]._p.getparent().remove(
                    target_cell.paragraphs[0]._p
                )

            # Copy paragraphs from source cell
            for para in cell.paragraphs:
                new_para = copy.deepcopy(para._p)
                target_cell._tc.append(new_para)

            # Style header row
            if i == 0:
                shading = parse_xml(
                    f'<w:shd {nsdecls("w")} w:fill="003366" w:val="clear"/>'
                )
                target_cell._tc.get_or_add_tcPr().append(shading)
                # Make header text white and bold
                for para in target_cell.paragraphs:
                    for run in para.runs:
                        run.font.color.rgb = RGBColor(255, 255, 255)
                        run.font.bold = True
                        run.font.size = Pt(10)
            else:
                # Alternate row shading
                if i % 2 == 0:
                    shading = parse_xml(
                        f'<w:shd {nsdecls("w")} w:fill="F0F4F8" w:val="clear"/>'
                    )
                    target_cell._tc.get_or_add_tcPr().append(shading)

    return new_table


def copy_images_from_doc(source_doc, target_doc, target_paragraph=None):
    """Extract images from source document and add them to target."""
    images_added = 0
    for rel in source_doc.part.rels.values():
        if "image" in rel.reltype:
            try:
                image_blob = rel.target_part.blob
                image_stream = BytesIO(image_blob)

                if target_paragraph:
                    run = target_paragraph.add_run()
                    run.add_picture(image_stream, width=Inches(5.5))
                else:
                    para = target_doc.add_paragraph()
                    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    run = para.add_run()
                    run.add_picture(image_stream, width=Inches(5.5))

                images_added += 1
            except Exception as e:
                print(f"  Warning: Could not copy image: {e}")
    return images_added


def process_source_document(source_path, target_doc, heading_number, heading_text):
    """Read a source .docx and append its content under a main heading."""
    print(f"Processing: {heading_text} ← {os.path.basename(source_path)}")

    if not os.path.exists(source_path):
        print(f"  WARNING: File not found: {source_path}")
        para = target_doc.add_paragraph()
        run = para.add_run(f"[Content not available - source file missing]")
        set_run_font(run, italic=True, color=(200, 0, 0))
        return

    source_doc = Document(source_path)

    # Add main heading
    add_main_heading(target_doc, heading_text, heading_number)

    # Track if we need to insert images (for the architecture doc)
    image_inserted = False

    # Skip the first paragraph if it's just the document title
    skip_first = True

    for para in source_doc.paragraphs:
        text = para.text.strip()

        # Skip the title paragraph (first non-empty paragraph matching heading)
        if skip_first and text:
            # Check if it's the document title (matches heading or is very similar)
            title_variants = [
                heading_text.lower(),
                heading_text.replace(" for ", " ").lower(),
                heading_text.split(" - ")[0].lower() if " - " in heading_text else "",
            ]
            if any(
                text.lower().startswith(v) for v in title_variants if v
            ) or text.lower() in [
                "literature survey",
                "novelty justification",
                "architectural design for proposed system",
                "expected outcomes",
            ]:
                skip_first = False
                continue
            skip_first = False

        # Skip empty paragraphs at the beginning
        if not text and not para.runs:
            continue

        # Check for inline images in this paragraph
        has_image = False
        for run in para.runs:
            if run._r.findall(qn("w:drawing")) or run._r.findall(
                qn("w:pict")
            ):
                has_image = True
                break

        if has_image and not image_inserted:
            # This paragraph contains an image - copy it with image
            # First, extract and insert the image from the source document
            img_count = copy_images_from_doc(source_doc, target_doc)
            if img_count > 0:
                # Add caption
                cap_para = target_doc.add_paragraph()
                cap_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                run = cap_para.add_run("Figure: System Architecture Overview")
                set_run_font(run, size=9, italic=True, color=(100, 100, 100))
                image_inserted = True
            continue

        # Copy the paragraph with formatting
        copied = copy_paragraph(para, target_doc)

        # Apply heading style adjustments for sub-headings
        style_name = para.style.name if para.style else ""
        if style_name and "Heading" in style_name:
            # Preserve sub-heading styling
            for run in copied.runs:
                if run.font.size is None or run.font.size < Pt(12):
                    run.font.size = Pt(12)
                run.font.bold = True

    # Copy tables
    for table in source_doc.tables:
        target_doc.add_paragraph()  # spacing
        copy_table(table, target_doc)
        target_doc.add_paragraph()  # spacing

    # Add page break after each section (except the last)
    if heading_number < 4:
        target_doc.add_page_break()


def setup_document_defaults(doc):
    """Set up default document styles and margins."""
    # Set margins
    for section in doc.sections:
        section.top_margin = Cm(2.54)
        section.bottom_margin = Cm(2.54)
        section.left_margin = Cm(2.54)
        section.right_margin = Cm(2.54)

    # Modify Normal style
    style = doc.styles["Normal"]
    font = style.font
    font.name = "Calibri"
    font.size = Pt(11)
    font.color.rgb = RGBColor(33, 33, 33)

    # Set paragraph spacing
    para_format = style.paragraph_format
    para_format.space_after = Pt(6)
    para_format.line_spacing = 1.15


# ── Main ────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("Generating Review 1 Document")
    print("=" * 60)

    doc = Document()
    setup_document_defaults(doc)

    # Title page
    add_title_page(doc)

    # Process each section
    for idx, (heading, source_path) in enumerate(SOURCE_MAP.items(), start=1):
        process_source_document(source_path, doc, idx, heading)
        print(f"  ✓ Section {idx} added successfully")

    # Save
    doc.save(OUTPUT_PATH)
    print(f"\n{'=' * 60}")
    print(f"✓ Document saved: {OUTPUT_PATH}")
    print(f"  File size: {os.path.getsize(OUTPUT_PATH) / 1024:.1f} KB")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
