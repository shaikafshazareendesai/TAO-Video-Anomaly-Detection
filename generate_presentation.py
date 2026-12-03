
#!/usr/bin/env python3
"""
generate_presentation.py
Generates the 10-slide academic UROP PowerPoint presentation:
  TAO_UROP_Final_Presentation.pptx
Uses native python-pptx shapes, tables, connectors, typography, and charts
with a dark navy/charcoal computer vision research aesthetic.
"""

import os
import pickle
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.chart.data import CategoryChartData
from pptx.oxml.xmlchemy import OxmlElement

# ==============================================================================
# Paths & Constants
# ==============================================================================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(ROOT_DIR, "presentation_assets")
OUTPUT_PPTX = os.path.join(ROOT_DIR, "TAO_UROP_Final_Presentation.pptx")

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.500)

# Color Palette (NVIDIA / CVPR Dark Research Aesthetic)
C_BG         = RGBColor(10, 15, 30)      # #0A0F1E Deep Midnight Navy
C_CARD       = RGBColor(17, 24, 39)      # #111827 Dark Charcoal Slate
C_CARD_ALT   = RGBColor(22, 32, 51)      # #162033 Elevated Blue-Slate
C_BORDER     = RGBColor(38, 52, 77)      # #26344D Subtle Slate Border
C_CYAN       = RGBColor(34, 211, 238)    # #22D3EE Electric Cyan
C_BLUE       = RGBColor(59, 130, 246)    # #3B82F6 Electric Blue
C_PURPLE     = RGBColor(168, 85, 247)    # #A855F7 Research Purple
C_GREEN      = RGBColor(16, 185, 129)    # #10B981 Emerald Green
C_CORAL      = RGBColor(244, 63, 94)     # #F43F5E Alert Coral
C_AMBER      = RGBColor(245, 158, 11)    # #F59E0B Warning Amber
C_WHITE      = RGBColor(248, 250, 252)   # #F8FAFC Primary White
C_SILVER     = RGBColor(203, 213, 225)   # #CBD5E1 Cool Silver Body
C_MUTED      = RGBColor(148, 163, 184)   # #94A3B8 Muted Slate Metadata
C_DARK_TEXT  = RGBColor(10, 15, 30)

FONT_MAIN = "Segoe UI"
FONT_MONO = "Consolas"


# ==============================================================================
# Reusable Drawing & Styling Helpers
# ==============================================================================
def set_slide_bg(slide, color=C_BG):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def set_shape_alpha(shape, alpha_pct):
    """Apply fill transparency (alpha_pct: 0=transparent, 100=opaque) via XML."""
    spPr = shape._element.spPr
    solidFill = spPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}solidFill")
    if solidFill is not None:
        srgb = solidFill.find("{http://schemas.openxmlformats.org/drawingml/2006/main}srgbClr")
        if srgb is not None:
            for existing in srgb.findall("{http://schemas.openxmlformats.org/drawingml/2006/main}alpha"):
                srgb.remove(existing)
            alpha = OxmlElement("a:alpha")
            alpha.set("val", str(int(alpha_pct * 1000)))
            srgb.append(alpha)


def add_rect(slide, left, top, width, height, fill_color=C_CARD,
             border_color=C_BORDER, border_width=Pt(1.0), rounded=True, alpha_pct=None):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, left, top, width, height)
    if rounded:
        try:
            shp.adjustments[0] = 0.04
        except Exception:
            pass
    if fill_color is not None:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill_color
        if alpha_pct is not None:
            set_shape_alpha(shp, alpha_pct)
    else:
        shp.fill.background()
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = border_width
    else:
        shp.line.fill.background()
    return shp


def add_textbox(slide, left, top, width, height, text="", font_size=14,
                color=C_WHITE, bold=False, italic=False, align=PP_ALIGN.LEFT,
                font_name=FONT_MAIN, anchor=MSO_ANCHOR.TOP, line_spacing=1.15):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return tb


def add_bullets(slide, left, top, width, height, items, font_size=12.5,
                color=C_SILVER, bullet_color=C_CYAN, space_after=Pt(5), line_spacing=1.15):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = space_after
        p.line_spacing = line_spacing
        r_bul = p.add_run()
        r_bul.text = "▸ "
        r_bul.font.name = FONT_MAIN
        r_bul.font.size = Pt(font_size)
        r_bul.font.bold = True
        r_bul.font.color.rgb = bullet_color

        if isinstance(item, tuple):
            lead, body = item
            r_lead = p.add_run()
            r_lead.text = lead
            r_lead.font.name = FONT_MAIN
            r_lead.font.size = Pt(font_size)
            r_lead.font.bold = True
            r_lead.font.color.rgb = C_WHITE

            r_body = p.add_run()
            r_body.text = body
            r_body.font.name = FONT_MAIN
            r_body.font.size = Pt(font_size)
            r_body.font.color.rgb = color
        else:
            r_txt = p.add_run()
            r_txt.text = item
            r_txt.font.name = FONT_MAIN
            r_txt.font.size = Pt(font_size)
            r_txt.font.color.rgb = color
    return tb


def add_header_footer(slide, slide_num, eyebrow, title, subtitle):
    """Consistent conference-grade slide header and subtle footer."""
    set_slide_bg(slide, C_BG)

    # Top thin gradient-style accent strip (2 segments)
    add_rect(slide, Inches(0), Inches(0), Inches(9.0), Inches(0.05),
             fill_color=C_CYAN, border_color=None, rounded=False)
    add_rect(slide, Inches(9.0), Inches(0), Inches(4.333), Inches(0.05),
             fill_color=C_PURPLE, border_color=None, rounded=False)

    # Eyebrow tag
    add_textbox(slide, Inches(0.55), Inches(0.18), Inches(7.0), Inches(0.24),
                eyebrow.upper(), font_size=9.5, color=C_CYAN, bold=True, font_name=FONT_MONO)

    # Slide Heading
    add_textbox(slide, Inches(0.55), Inches(0.40), Inches(11.8), Inches(0.46),
                title, font_size=24, color=C_WHITE, bold=True)

    # Subtitle
    add_textbox(slide, Inches(0.55), Inches(0.86), Inches(12.2), Inches(0.30),
                subtitle, font_size=11.5, color=C_MUTED)

    # Divider line under header
    add_rect(slide, Inches(0.55), Inches(1.18), Inches(12.233), Inches(0.015),
             fill_color=C_BORDER, border_color=None, rounded=False)

    # Bottom footer divider & text
    add_rect(slide, Inches(0.55), Inches(7.12), Inches(12.233), Inches(0.012),
             fill_color=C_BORDER, border_color=None, rounded=False)
    add_textbox(slide, Inches(0.55), Inches(7.17), Inches(8.5), Inches(0.25),
                "SRM University-AP  |  UROP Review: Intelligent Video Analytics & TAO Framework",
                font_size=9, color=C_MUTED)
    add_textbox(slide, Inches(11.2), Inches(7.17), Inches(1.58), Inches(0.25),
                f"Slide {slide_num} / 10", font_size=9, color=C_CYAN,
                bold=True, align=PP_ALIGN.RIGHT, font_name=FONT_MONO)


def add_picture_fit(slide, img_path, box_left, box_top, box_w, box_h, center=True):
    """Insert image preserving exact aspect ratio within bounding box."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect_img = iw / ih
    aspect_box = box_w / box_h
    if aspect_img >= aspect_box:
        draw_w = box_w
        draw_h = box_w / aspect_img
    else:
        draw_h = box_h
        draw_w = box_h * aspect_img
    if center:
        x = box_left + (box_w - draw_w) / 2
        y = box_top + (box_h - draw_h) / 2
    else:
        x, y = box_left, box_top
    return slide.shapes.add_picture(img_path, x, y, width=draw_w, height=draw_h)


def add_pill(slide, left, top, width, height, text, fill_color=C_CARD_ALT,
             text_color=C_CYAN, border_color=C_CYAN, font_size=10, bold=True):
    shp = add_rect(slide, left, top, width, height, fill_color=fill_color,
                   border_color=border_color, border_width=Pt(1.0), rounded=True)
    try:
        shp.adjustments[0] = 0.45
    except Exception:
        pass
    tf = shp.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name = FONT_MAIN
    r.font.size = Pt(font_size)
    r.font.bold = bold
    r.font.color.rgb = text_color
    return shp


# ==============================================================================
# Build All 10 Slides
# ==============================================================================
def build_presentation():
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank_layout = prs.slide_layouts[6]

    # --------------------------------------------------------------------------
    # SLIDE 1 — TITLE
    # --------------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s1, C_BG)

    # Full-bleed dark-graded real surveillance background
    bg1_path = os.path.join(ASSETS_DIR, "slide1_bg.png")
    s1.shapes.add_picture(bg1_path, Inches(0), Inches(0), width=SLIDE_W, height=SLIDE_H)

    # Subtle editable native detection boxes & tracking IDs over right-side pedestrians
    det_overlays = [
        (Inches(8.68), Inches(2.86), Inches(0.82), Inches(2.05), "ID #01  0.94", C_CYAN),
        (Inches(9.65), Inches(2.58), Inches(1.10), Inches(2.60), "ID #02  0.91", C_BLUE),
        (Inches(11.18), Inches(1.85), Inches(1.30), Inches(3.85), "ID #03  0.96", C_PURPLE),
    ]
    for bx, by, bw, bh, lbl, col in det_overlays:
        box = add_rect(s1, bx, by, bw, bh, fill_color=None, border_color=col,
                       border_width=Pt(1.5), rounded=False)
        tag = add_rect(s1, bx, by - Inches(0.24), Inches(1.05), Inches(0.22),
                       fill_color=col, border_color=None, rounded=False, alpha_pct=85)
        tf = tag.text_frame
        tf.margin_left = Inches(0.04)
        tf.margin_top = Inches(0.01)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = lbl
        r.font.name = FONT_MONO
        r.font.size = Pt(8.5)
        r.font.bold = True
        r.font.color.rgb = C_DARK_TEXT

    # Left vertical cyan glow bar
    add_rect(s1, Inches(0.55), Inches(0.85), Inches(0.07), Inches(5.65),
             fill_color=C_CYAN, border_color=None, rounded=False)

    # Institution Pill
    add_pill(s1, Inches(0.85), Inches(0.85), Inches(4.55), Inches(0.36),
             "SRM UNIVERSITY-AP  •  B.TECH UROP PROJECT",
             fill_color=C_CARD_ALT, text_color=C_CYAN, border_color=C_CYAN, font_size=10)

    # Main Title
    add_textbox(s1, Inches(0.85), Inches(1.42), Inches(8.10), Inches(1.45),
                "Intelligent Video Analytics\nfor Surveillance",
                font_size=40, color=C_WHITE, bold=True, line_spacing=1.08)

    # Subtitle
    add_textbox(s1, Inches(0.85), Inches(2.96), Inches(7.70), Inches(0.55),
                "A Critical Review of Methods, Evaluation, and Challenges",
                font_size=18, color=C_CYAN, bold=False)

    # Proposed Framework Highlight Card
    fw_card = add_rect(s1, Inches(0.85), Inches(3.68), Inches(7.45), Inches(1.18),
                       fill_color=C_CARD, border_color=C_BLUE, border_width=Pt(1.5),
                       rounded=True, alpha_pct=92)
    add_rect(s1, Inches(0.85), Inches(3.68), Inches(0.10), Inches(1.18),
             fill_color=C_BLUE, border_color=None, rounded=False)
    add_textbox(s1, Inches(1.12), Inches(3.78), Inches(6.9), Inches(0.24),
                "PROPOSED TECHNICAL FRAMEWORK", font_size=9.5, color=C_BLUE,
                bold=True, font_name=FONT_MONO)
    add_textbox(s1, Inches(1.12), Inches(4.02), Inches(6.9), Inches(0.38),
                "TAO – Track Any Anomalous Object", font_size=20, color=C_WHITE, bold=True)
    add_textbox(s1, Inches(1.12), Inches(4.42), Inches(6.9), Inches(0.34),
                "Multimodal Zero-Shot Anomaly Detection, Spatio-Temporal Filtering & SAM 2 Tracking",
                font_size=11.5, color=C_SILVER)

    # Authors & Faculty Guide Metadata Card
    meta_card = add_rect(s1, Inches(0.85), Inches(5.15), Inches(7.45), Inches(1.38),
                         fill_color=C_CARD, border_color=C_BORDER, border_width=Pt(1.0),
                         rounded=True, alpha_pct=92)
    add_textbox(s1, Inches(1.08), Inches(5.26), Inches(4.4), Inches(0.24),
                "PROJECT AUTHORS", font_size=9, color=C_CYAN, bold=True, font_name=FONT_MONO)
    add_textbox(s1, Inches(1.08), Inches(5.52), Inches(4.4), Inches(0.90),
                "Shaik Mahaboob Basha  (AP23110011216)\nShaik Afsha Zareen Desai  (AP23110011653)\nJangam Deepthi  (AP23110011670)",
                font_size=11, color=C_WHITE, line_spacing=1.28)

    add_rect(s1, Inches(5.60), Inches(5.32), Inches(0.015), Inches(1.04),
             fill_color=C_BORDER, border_color=None, rounded=False)
    add_textbox(s1, Inches(5.82), Inches(5.26), Inches(2.35), Inches(0.24),
                "FACULTY GUIDE", font_size=9, color=C_PURPLE, bold=True, font_name=FONT_MONO)
    add_textbox(s1, Inches(5.82), Inches(5.52), Inches(2.35), Inches(0.88),
                "Dr. Tabiya Manzoor\nDept. of CSE\nSRM University-AP",
                font_size=11.5, color=C_WHITE, bold=False, line_spacing=1.28)

    # Bottom right conference/report reference pill
    add_textbox(s1, Inches(0.85), Inches(6.85), Inches(11.9), Inches(0.32),
                "Department of Computer Science & Engineering  |  School of Engineering & Sciences  |  SRM University-AP",
                font_size=10, color=C_MUTED)

    # --------------------------------------------------------------------------
    # SLIDE 2 — THE PROBLEM
    # --------------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank_layout)
    add_header_footer(
        s2, 2,
        "01 // Problem Statement",
        "Why Traditional Surveillance Is Not Enough",
        "Key structural gaps limiting interpretability, localization, and temporal reasoning in conventional video analytics"
    )

    # Left Column: Three Major Challenges
    challenges = [
        ("01", "Detection Limitations", C_CYAN,
         "Traditional systems may struggle to distinguish unusual activities from normal routine activities across varying lighting, viewpoints, and crowd densities."),
        ("02", "Localization Limitations", C_BLUE,
         "Frame-level anomaly scores indicate when a frame appears unusual, but do not necessarily identify the exact object responsible for anomalous behaviour."),
        ("03", "Temporal Limitations", C_PURPLE,
         "A suspicious event may unfold across multiple frames, requiring consistent object tracking, identity preservation, and temporal reasoning over isolated alerts."),
    ]
    for idx, (num, heading, col, desc) in enumerate(challenges):
        cy = Inches(1.42) + idx * Inches(1.85)
        add_rect(s2, Inches(0.55), cy, Inches(5.85), Inches(1.66),
                 fill_color=C_CARD, border_color=C_BORDER, border_width=Pt(1.0))
        add_rect(s2, Inches(0.55), cy, Inches(0.08), Inches(1.66),
                 fill_color=col, border_color=None, rounded=False)
        add_pill(s2, Inches(0.82), cy + Inches(0.20), Inches(0.52), Inches(0.32),
                 num, fill_color=C_CARD_ALT, text_color=col, border_color=col, font_size=11)
        add_textbox(s2, Inches(1.46), cy + Inches(0.18), Inches(4.70), Inches(0.36),
                    heading, font_size=15.5, color=C_WHITE, bold=True)
        add_textbox(s2, Inches(0.82), cy + Inches(0.64), Inches(5.35), Inches(0.90),
                    desc, font_size=12, color=C_SILVER, line_spacing=1.22)

    # Right Column: Frame-Level vs Object-Level Comparison Diagram
    add_rect(s2, Inches(6.68), Inches(1.42), Inches(6.10), Inches(5.36),
             fill_color=C_CARD_ALT, border_color=C_BORDER, border_width=Pt(1.0))
    add_textbox(s2, Inches(6.92), Inches(1.56), Inches(5.60), Inches(0.34),
                "FRAME-LEVEL VS. OBJECT-LEVEL PARADIGM", font_size=11,
                color=C_CYAN, bold=True, font_name=FONT_MONO)

    # Panel A: Conventional Frame-Level
    add_rect(s2, Inches(6.92), Inches(2.00), Inches(5.62), Inches(2.05),
             fill_color=C_CARD, border_color=C_CORAL, border_width=Pt(1.2))
    add_pill(s2, Inches(7.10), Inches(2.14), Inches(2.65), Inches(0.28),
             "CONVENTIONAL FRAME-LEVEL", fill_color=C_CARD_ALT,
             text_color=C_CORAL, border_color=C_CORAL, font_size=9)
    add_textbox(s2, Inches(9.90), Inches(2.14), Inches(2.45), Inches(0.28),
                "Limited Interpretability", font_size=10, color=C_CORAL,
                bold=True, align=PP_ALIGN.RIGHT)
    # Visual pipeline blocks inside Panel A
    add_rect(s2, Inches(7.12), Inches(2.58), Inches(1.50), Inches(0.68),
             fill_color=C_CARD_ALT, border_color=C_BORDER)
    add_textbox(s2, Inches(7.16), Inches(2.64), Inches(1.42), Inches(0.56),
                "Input Frame\n(t)", font_size=10.5, color=C_SILVER,
                align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    arr_a1 = s2.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(8.68), Inches(2.82), Inches(0.32), Inches(0.20))
    arr_a1.fill.solid(); arr_a1.fill.fore_color.rgb = C_CORAL; arr_a1.line.fill.background()

    add_rect(s2, Inches(9.06), Inches(2.58), Inches(1.55), Inches(0.68),
             fill_color=C_CARD_ALT, border_color=C_BORDER)
    add_textbox(s2, Inches(9.10), Inches(2.64), Inches(1.47), Inches(0.56),
                "Single Scalar\nScore = 0.82", font_size=10.5, color=C_WHITE,
                bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    arr_a2 = s2.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(10.67), Inches(2.82), Inches(0.32), Inches(0.20))
    arr_a2.fill.solid(); arr_a2.fill.fore_color.rgb = C_CORAL; arr_a2.line.fill.background()

    add_rect(s2, Inches(11.05), Inches(2.58), Inches(1.30), Inches(0.68),
             fill_color=C_CARD_ALT, border_color=C_CORAL)
    add_textbox(s2, Inches(11.09), Inches(2.64), Inches(1.22), Inches(0.56),
                "Binary Alert\n(Who? Where?)", font_size=9.5, color=C_CORAL,
                bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_textbox(s2, Inches(7.12), Inches(3.42), Inches(5.25), Inches(0.50),
                "✗ No spatial coordinates  •  ✗ No persistent ID  •  ✗ Vulnerable to transient false alarms",
                font_size=10.5, color=C_SILVER, anchor=MSO_ANCHOR.MIDDLE)

    # Panel B: Object-Level Anomaly Detection (TAO)
    add_rect(s2, Inches(6.92), Inches(4.24), Inches(5.62), Inches(2.35),
             fill_color=C_CARD, border_color=C_GREEN, border_width=Pt(1.2))
    add_pill(s2, Inches(7.10), Inches(4.38), Inches(2.65), Inches(0.28),
             "TAO OBJECT-LEVEL APPROACH", fill_color=C_CARD_ALT,
             text_color=C_GREEN, border_color=C_GREEN, font_size=9)
    add_textbox(s2, Inches(9.85), Inches(4.38), Inches(2.50), Inches(0.28),
                "High Interpretability", font_size=10, color=C_GREEN,
                bold=True, align=PP_ALIGN.RIGHT)

    # Visual pipeline blocks inside Panel B
    b_boxes = [
        (Inches(7.10), "Multimodal\nCandidates", C_CYAN),
        (Inches(8.46), "Per-Object\nScoring", C_BLUE),
        (Inches(9.82), "Temporal\nID Filter", C_PURPLE),
        (Inches(11.18), "SAM 2 Track\n& Mask", C_GREEN),
    ]
    for bi, (bx, btxt, bcol) in enumerate(b_boxes):
        add_rect(s2, bx, Inches(4.82), Inches(1.16), Inches(0.76),
                 fill_color=C_CARD_ALT, border_color=bcol)
        add_textbox(s2, bx + Inches(0.04), Inches(4.86), Inches(1.08), Inches(0.68),
                    btxt, font_size=9.5, color=C_WHITE, bold=True,
                    align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        if bi < 3:
            ar = s2.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, bx + Inches(1.18), Inches(5.12), Inches(0.16), Inches(0.16))
            ar.fill.solid(); ar.fill.fore_color.rgb = C_CYAN; ar.line.fill.background()

    add_textbox(s2, Inches(7.10), Inches(5.76), Inches(5.28), Inches(0.70),
                "✓ Exact bounding boxes & object masks  •  ✓ Tracked IDs across frames\n✓ Per-object anomaly evidence for human-in-the-loop verification",
                font_size=10.5, color=C_SILVER, line_spacing=1.25)

    # --------------------------------------------------------------------------
    # SLIDE 3 — OUR PROPOSED SOLUTION
    # --------------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank_layout)
    add_header_footer(
        s3, 3,
        "02 // Proposed Solution",
        "Introducing TAO – Track Any Anomalous Object",
        "A multimodal, zero-shot anomaly detection and object-level tracking framework"
    )

    # Left Column: Framework Definition & 6 Main Objectives
    add_rect(s3, Inches(0.55), Inches(1.42), Inches(4.75), Inches(1.32),
             fill_color=C_CARD_ALT, border_color=C_CYAN, border_width=Pt(1.2))
    add_textbox(s3, Inches(0.76), Inches(1.54), Inches(4.35), Inches(0.26),
                "FRAMEWORK OVERVIEW", font_size=9.5, color=C_CYAN, bold=True, font_name=FONT_MONO)
    add_textbox(s3, Inches(0.76), Inches(1.82), Inches(4.35), Inches(0.82),
                "TAO integrates multimodal anomaly scoring, spatio-temporal filtering, and SAM 2 propagation to detect and track unusual objects without target-dataset training.",
                font_size=11.5, color=C_WHITE, line_spacing=1.22)

    add_rect(s3, Inches(0.55), Inches(2.90), Inches(4.75), Inches(3.92),
             fill_color=C_CARD, border_color=C_BORDER, border_width=Pt(1.0))
    add_textbox(s3, Inches(0.76), Inches(3.04), Inches(4.35), Inches(0.28),
                "MAIN OBJECTIVES", font_size=10, color=C_BLUE, bold=True, font_name=FONT_MONO)
    add_bullets(s3, Inches(0.76), Inches(3.40), Inches(4.35), Inches(3.28), [
        ("Object Identification: ", "Locate potentially anomalous objects in each frame."),
        ("Multimodal Analysis: ", "Analyse visual appearance, motion speed, and body pose."),
        ("Signal Fusion: ", "Combine appearance, motion, and pose anomaly signals."),
        ("Noise Filtering: ", "Filter out temporary, single-frame false detections."),
        ("Identity Tracking: ", "Maintain consistent object IDs over time."),
        ("Segmentation Output: ", "Generate object-level masks and tracking trajectories."),
    ], font_size=11.5, space_after=Pt(8), line_spacing=1.18)

    # Right Visual Panel: Large Central Visual of Surveillance Frame with Objects, Scores, IDs & Masks
    vis_card_x, vis_card_y, vis_card_w, vis_card_h = Inches(5.55), Inches(1.42), Inches(7.23), Inches(5.40)
    add_rect(s3, vis_card_x, vis_card_y, vis_card_w, vis_card_h,
             fill_color=C_CARD, border_color=C_BLUE, border_width=Pt(1.2))
    add_textbox(s3, vis_card_x + Inches(0.20), vis_card_y + Inches(0.12), Inches(6.80), Inches(0.28),
                "ILLUSTRATIVE OBJECT-LEVEL DETECTION, SCORING & MASK OVERLAY (UCSD PED2 SCENE)",
                font_size=9.5, color=C_CYAN, bold=True, font_name=FONT_MONO)

    # Place exact 3:2 surveillance frame (6.75" x 4.50") inside card
    img_x = vis_card_x + Inches(0.24)
    img_y = vis_card_y + Inches(0.46)
    img_w = Inches(6.75)
    img_h = Inches(4.50)
    s3.shapes.add_picture(os.path.join(ASSETS_DIR, "slide3_base_frame.png"),
                          img_x, img_y, width=img_w, height=img_h)

    # Overlay editable native PowerPoint bounding boxes, translucent masks, center dots & scores
    # Exact pixel coordinates from video_segment_7_data.pkl (frame 45 / Frame #46) mapped onto 360x240 frame
    s3_objects = [
        (116.3, 122.4, 127.6, 151.3, "Obj #1 (87.25)", C_GREEN, (-0.36, 0.62)),
        (131.6, 107.3, 149.0, 138.1, "Obj #4 (82.34)", C_PURPLE, (0.04, -0.26)),
        (284.6, 129.0, 298.4, 162.9, "Obj #3 (84.70)", C_AMBER, (-0.32, 0.66)),
        (299.8, 95.2, 314.1, 124.7, "Obj #2 (80.99)", C_CYAN, (-0.30, -0.26)),
        (166.3, 215.0, 178.9, 239.0, "Obj #0 (81.59)", C_CORAL, (-0.15, -0.26)),
    ]
    for x1, y1, x2, y2, lbl, col, (dx_lbl, dy_lbl) in s3_objects:
        bx = img_x + img_w * (x1 / 360.0)
        by = img_y + img_h * (y1 / 240.0)
        bw = img_w * ((x2 - x1) / 360.0)
        bh = img_h * ((y2 - y1) / 240.0)

        # Translucent mask highlight inside box
        mask_shp = add_rect(s3, bx + Inches(0.02), by + Inches(0.02),
                            bw - Inches(0.04), bh - Inches(0.04),
                            fill_color=col, border_color=None, rounded=True, alpha_pct=38)
        # Bounding box border
        add_rect(s3, bx, by, bw, bh, fill_color=None, border_color=col,
                 border_width=Pt(2.0), rounded=False)
        # Center tracking prompt dot
        dot = s3.shapes.add_shape(MSO_SHAPE.OVAL,
                                  bx + bw / 2 - Inches(0.055),
                                  by + bh / 2 - Inches(0.055),
                                  Inches(0.11), Inches(0.11))
        dot.fill.solid(); dot.fill.fore_color.rgb = C_WHITE
        dot.line.color.rgb = col; dot.line.width = Pt(1.5)

        # Score & ID tag
        tag_w = Inches(1.08)
        tag = add_rect(s3, bx + Inches(dx_lbl), by + Inches(dy_lbl), tag_w, Inches(0.22),
                       fill_color=C_BG, border_color=col, border_width=Pt(1.0),
                       rounded=True, alpha_pct=88)
        tf = tag.text_frame
        tf.margin_left = Inches(0.03); tf.margin_right = Inches(0.03)
        tf.margin_top = Inches(0.01); tf.margin_bottom = Inches(0.01)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = lbl
        r.font.name = FONT_MONO; r.font.size = Pt(8.5)
        r.font.bold = True; r.font.color.rgb = col

    # Legend strip below image inside card
    add_textbox(s3, vis_card_x + Inches(0.24), vis_card_y + Inches(5.04), Inches(6.75), Inches(0.26),
                "■ Candidate Boxes    ● Center Prompts (SAM 2)    ▓ Tracking Mask Highlight    # Object ID & Anomaly Score",
                font_size=9.5, color=C_SILVER, align=PP_ALIGN.CENTER)

    # --------------------------------------------------------------------------
    # SLIDE 4 — FIVE-STAGE SYSTEM ARCHITECTURE
    # --------------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank_layout)
    add_header_footer(
        s4, 4,
        "03 // System Architecture",
        "Inside the TAO Framework",
        "Five-stage multimodal architecture linking frame-level perception to persistent SAM 2 object tracking"
    )

    stages = [
        ("STAGE 1", "Frame Ingestion", C_CYAN, [
            ("Video Stream Input", "Raw surveillance clip or frame sequence"),
            ("Frame Extraction", "Ordered frame decomposition (%03d.jpg)"),
            ("Dense Farneback Flow", "Instantaneous motion field (u, v) per pixel"),
        ]),
        ("STAGE 2", "Multimodal Feature Extraction", C_BLUE, [
            ("CLIP ViT-B/16", "Appearance & semantic representations"),
            ("AlphaPose", "Human skeletal pose keypoint features"),
            ("Detectron2 Mask R-CNN", "Candidate object bounding-box proposals"),
            ("Optical Flow Vectors", "Object-level velocity & motion features"),
        ]),
        ("STAGE 3", "Zero-Shot Anomaly Scoring", C_PURPLE, [
            ("Gaussian Mixture Models", "Density estimation on normal reference"),
            ("k-NN Reference Bank", "Non-parametric nearest-neighbor scoring"),
            ("Multimodal Scores", "Appearance, motion & pose anomaly scores"),
        ]),
        ("STAGE 4", "Spatio-Temporal Filtering", C_AMBER, [
            ("Temporal Persistence", "Active across ≥ 3 consecutive frames"),
            ("Spatial Proximity", "Filters isolated transient false detections"),
            ("IoU Matching", "Cross-frame candidate box association"),
            ("Persistent Object IDs", "Consistent identity assignment over time"),
        ]),
        ("STAGE 5", "SAM 2 Tracking & Segmentation", C_GREEN, [
            ("Box & Centre Prompts", "Coordinates passed to SAM 2 memory"),
            ("Object Masks", "Pixel-level binary object delineation"),
            ("Temporal Propagation", "Bidirectional mask tracking across frames"),
        ]),
    ]

    card_w = Inches(2.18)
    card_h = Inches(4.52)
    gap_w = Inches(0.33)
    start_x = Inches(0.55)
    top_y = Inches(1.42)

    for idx, (stg_num, stg_title, col, modules) in enumerate(stages):
        cx = start_x + idx * (card_w + gap_w)
        # Main Stage Card (sharp corners so top accent bar aligns seamlessly)
        add_rect(s4, cx, top_y, card_w, card_h,
                 fill_color=C_CARD, border_color=col, border_width=Pt(1.4), rounded=False)
        # Colored header banner inside card
        add_rect(s4, cx, top_y, card_w, Inches(0.78),
                 fill_color=C_CARD_ALT, border_color=None, rounded=False)
        add_rect(s4, cx, top_y, card_w, Inches(0.06),
                 fill_color=col, border_color=None, rounded=False)
        add_textbox(s4, cx + Inches(0.10), top_y + Inches(0.10), card_w - Inches(0.20), Inches(0.22),
                    stg_num, font_size=9.5, color=col, bold=True, font_name=FONT_MONO)
        add_textbox(s4, cx + Inches(0.10), top_y + Inches(0.32), card_w - Inches(0.20), Inches(0.44),
                    stg_title, font_size=12.5, color=C_WHITE, bold=True, line_spacing=1.08)

        # Sub-module blocks inside each stage card
        n_mod = len(modules)
        avail_h = card_h - Inches(0.92)
        mod_gap = Inches(0.10)
        mod_h = (avail_h - (n_mod + 1) * mod_gap) / n_mod
        for m_idx, (m_title, m_desc) in enumerate(modules):
            my = top_y + Inches(0.84) + mod_gap + m_idx * (mod_h + mod_gap)
            add_rect(s4, cx + Inches(0.11), my, card_w - Inches(0.22), mod_h,
                     fill_color=C_CARD_ALT, border_color=C_BORDER, border_width=Pt(0.8))
            add_textbox(s4, cx + Inches(0.18), my + Inches(0.06), card_w - Inches(0.36), Inches(0.24),
                        m_title, font_size=10.5, color=col, bold=True)
            add_textbox(s4, cx + Inches(0.18), my + Inches(0.30), card_w - Inches(0.36), mod_h - Inches(0.34),
                        m_desc, font_size=9.2, color=C_SILVER, line_spacing=1.12)

        # Directional connector arrow to next stage
        if idx < len(stages) - 1:
            arr = s4.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW,
                                      cx + card_w + Inches(0.045),
                                      top_y + card_h / 2 - Inches(0.14),
                                      Inches(0.24), Inches(0.28))
            arr.fill.solid()
            arr.fill.fore_color.rgb = col
            arr.line.fill.background()

    # Bottom Pipeline Integration Ribbon
    add_rect(s4, Inches(0.55), Inches(6.10), Inches(12.233), Inches(0.82),
             fill_color=C_CARD_ALT, border_color=C_CYAN, border_width=Pt(1.0))
    add_pill(s4, Inches(0.75), Inches(6.24), Inches(2.55), Inches(0.52),
             "ZERO-SHOT PIPELINE\nDESIGN PRINCIPLE",
             fill_color=C_CARD, text_color=C_CYAN, border_color=C_CYAN, font_size=9.5)
    add_textbox(s4, Inches(3.48), Inches(6.18), Inches(9.10), Inches(0.66),
                "Each stage filters and refines upstream signals to limit error propagation: multimodal density scoring isolates candidate objects before temporal IoU confirmation suppresses transient noise, supplying clean prompts to SAM 2.",
                font_size=11, color=C_SILVER, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.18)

    # --------------------------------------------------------------------------
    # SLIDE 5 — HOW TAO WORKS
    # --------------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank_layout)
    add_header_footer(
        s5, 5,
        "04 // Inference Workflow",
        "From Video Frames to Anomalous Object Tracking",
        "Step-by-step zero-shot processing workflow without target-test training or fine-tuning"
    )

    # Top Section: 6 Numbered Step Cards (3x2 grid on top-left or 6 horizontal flow cards)
    steps_data = [
        ("01", "Video Input", "A surveillance video enters the system and is decomposed into ordered frames.", C_CYAN),
        ("02", "Feature Extraction", "Candidate objects and multimodal appearance, motion, and pose features are extracted.", C_BLUE),
        ("03", "Anomaly Scoring", "Each candidate receives anomaly scores based on appearance, motion, and pose.", C_PURPLE),
        ("04", "Temporal Filtering", "Temporal filtering confirms persistent suspicious detections across frames.", C_AMBER),
        ("05", "ID Assignment", "Persistent object IDs are assigned via spatial proximity and IoU matching.", C_CORAL),
        ("06", "SAM 2 Tracking", "SAM 2 tracks and segments the confirmed anomalous objects over time.", C_GREEN),
    ]

    step_w = Inches(1.90)
    step_gap = Inches(0.165)
    for i, (snum, stitle, sdesc, scol) in enumerate(steps_data):
        sx = Inches(0.55) + i * (step_w + step_gap)
        sy = Inches(1.38)
        add_rect(s5, sx, sy, step_w, Inches(2.12),
                 fill_color=C_CARD, border_color=C_BORDER, border_width=Pt(1.0))
        add_rect(s5, sx, sy, step_w, Inches(0.06), fill_color=scol, border_color=None, rounded=False)
        add_pill(s5, sx + Inches(0.12), sy + Inches(0.16), Inches(0.46), Inches(0.28),
                 snum, fill_color=C_CARD_ALT, text_color=scol, border_color=scol, font_size=9.5)
        add_textbox(s5, sx + Inches(0.12), sy + Inches(0.52), step_w - Inches(0.24), Inches(0.30),
                    stitle, font_size=12, color=C_WHITE, bold=True)
        add_textbox(s5, sx + Inches(0.12), sy + Inches(0.86), step_w - Inches(0.24), Inches(1.16),
                    sdesc, font_size=10, color=C_SILVER, line_spacing=1.18)
        if i < 5:
            ar = s5.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW,
                                     sx + step_w + Inches(0.025), sy + Inches(0.95),
                                     Inches(0.115), Inches(0.18))
            ar.fill.solid(); ar.fill.fore_color.rgb = scol; ar.line.fill.background()

    # Middle Visual Strip: Step-by-step progression on real UCSD Ped2 frames
    add_rect(s5, Inches(0.55), Inches(3.66), Inches(12.233), Inches(2.50),
             fill_color=C_CARD_ALT, border_color=C_BORDER, border_width=Pt(1.0))
    add_textbox(s5, Inches(0.75), Inches(3.74), Inches(11.80), Inches(0.24),
                "VISUAL PROGRESSION ON SURVEILLANCE FRAME (UCSD PED2 SEQUENCE 01)",
                font_size=9.5, color=C_CYAN, bold=True, font_name=FONT_MONO)

    # 4 visual snapshots side by side: Raw -> Candidates -> Temporal Confirmation -> Final Segmentation
    # All using clean 3:2 frame assets!
    prog_panels = [
        ("1. Raw Frame Input", os.path.join(ASSETS_DIR, "step_raw.png"), C_CYAN, False),
        ("2. Candidate Proposals", os.path.join(ASSETS_DIR, "step_boxes.png"), C_BLUE, False),
        ("3. Temporal Confirmation", os.path.join(ASSETS_DIR, "slide3_base_frame.png"), C_AMBER, True),
        ("4. SAM 2 Mask Output", os.path.join(ASSETS_DIR, "step_sam2.png"), C_GREEN, False),
    ]
    pw_box = Inches(2.74)
    ph_img = Inches(1.75)
    pw_img = ph_img * 1.5  # exact 3:2 aspect ratio = 2.625"
    p_gap = Inches(0.32)
    for pi, (plbl, ppath, pcol, add_confirm_overlay) in enumerate(prog_panels):
        px = Inches(0.75) + pi * (pw_box + p_gap)
        py = Inches(4.04)
        add_textbox(s5, px, py, pw_box, Inches(0.22), plbl, font_size=10,
                    color=pcol, bold=True, align=PP_ALIGN.CENTER)
        pic = add_picture_fit(s5, ppath, px + Inches(0.05), py + Inches(0.24),
                              pw_box - Inches(0.10), ph_img)
        if add_confirm_overlay:
            # Draw clean persistent ID boxes over panel 3 (temporal confirmation of Video 07 Frame 46)
            img_l = pic.left
            img_t = pic.top
            cur_w = pic.width
            cur_h = pic.height
            for bx1, by1, bx2, by2, bcol in [
                (116.3, 122.4, 127.6, 151.3, C_GREEN),
                (284.6, 129.0, 298.4, 162.9, C_AMBER),
                (299.8, 95.2, 314.1, 124.7, C_CYAN),
            ]:
                add_rect(s5, img_l + cur_w * (bx1 / 360.0), img_t + cur_h * (by1 / 240.0),
                         cur_w * ((bx2 - bx1) / 360.0), cur_h * ((by2 - by1) / 240.0),
                         fill_color=None, border_color=bcol, border_width=Pt(1.5), rounded=False)
        if pi < 3:
            ar = s5.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW,
                                     px + pw_box + Inches(0.06), py + Inches(1.02),
                                     Inches(0.20), Inches(0.22))
            ar.fill.solid(); ar.fill.fore_color.rgb = pcol; ar.line.fill.background()

    # Bottom Zero-Shot Principle Banner
    add_rect(s5, Inches(0.55), Inches(6.28), Inches(12.233), Inches(0.70),
             fill_color=C_CARD, border_color=C_PURPLE, border_width=Pt(1.2))
    add_pill(s5, Inches(0.75), Inches(6.42), Inches(2.20), Inches(0.40),
             "ZERO-SHOT OPERATION", fill_color=C_CARD_ALT, text_color=C_PURPLE,
             border_color=C_PURPLE, font_size=9.5)
    add_textbox(s5, Inches(3.12), Inches(6.34), Inches(9.45), Inches(0.58),
                "The system does not use target-test labels to train or fine-tune its anomaly detection models during inference. Scoring relies on pretrained backbones and statistical reference distributions from normal data.",
                font_size=11, color=C_WHITE, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.15)

    # --------------------------------------------------------------------------
    # SLIDE 6 — DATASET AND EVALUATION
    # --------------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank_layout)
    add_header_footer(
        s6, 6,
        "05 // Dataset & Evaluation Protocol",
        "Benchmarking on UCSD Ped2",
        "Evaluating zero-shot generalization on pedestrian walkway surveillance scenes"
    )

    # Left: 6 Structured Dataset KPI Cards (3 cols x 2 rows)
    kpis = [
        ("16", "Training Sequences", "Normal reference clips", C_CYAN),
        ("2,550", "Normal Training Frames", "Unlabelled background bank", C_BLUE),
        ("12", "Testing Sequences", "Unseen evaluation clips", C_PURPLE),
        ("2,010", "Test Frames", "Full temporal coverage", C_GREEN),
        ("2,010", "Pixel GT Masks", "Post-inference evaluation only", C_AMBER),
        ("240 × 360", "Native Resolution", "Preserved aspect ratio (RGB)", C_CYAN),
    ]
    kw = Inches(2.38)
    kh = Inches(1.42)
    kgap_x = Inches(0.18)
    kgap_y = Inches(0.18)
    for ki, (kval, klbl, ksub, kcol) in enumerate(kpis):
        col_i = ki % 3
        row_i = ki // 3
        kx = Inches(0.55) + col_i * (kw + kgap_x)
        ky = Inches(1.42) + row_i * (kh + kgap_y)
        add_rect(s6, kx, ky, kw, kh, fill_color=C_CARD, border_color=C_BORDER, border_width=Pt(1.0))
        add_rect(s6, kx, ky, Inches(0.07), kh, fill_color=kcol, border_color=None, rounded=False)
        add_textbox(s6, kx + Inches(0.18), ky + Inches(0.16), kw - Inches(0.28), Inches(0.52),
                    kval, font_size=26, color=kcol, bold=True, font_name=FONT_MONO)
        add_textbox(s6, kx + Inches(0.18), ky + Inches(0.74), kw - Inches(0.28), Inches(0.30),
                    klbl, font_size=12, color=C_WHITE, bold=True)
        add_textbox(s6, kx + Inches(0.18), ky + Inches(1.04), kw - Inches(0.28), Inches(0.28),
                    ksub, font_size=9.5, color=C_MUTED)

    # Bottom-Left Native Editable Chart: Train vs Test Frame & Sequence Split
    add_rect(s6, Inches(0.55), Inches(4.56), Inches(7.50), Inches(2.38),
             fill_color=C_CARD, border_color=C_BORDER, border_width=Pt(1.0))
    add_textbox(s6, Inches(0.75), Inches(4.66), Inches(7.10), Inches(0.26),
                "DATASET SPLIT DISTRIBUTION (FRAMES)", font_size=10,
                color=C_CYAN, bold=True, font_name=FONT_MONO)
    chart_data_s6 = CategoryChartData()
    chart_data_s6.categories = ["Training Split (Normal)", "Testing Split (Eval)", "Pixel GT Masks"]
    chart_data_s6.add_series("Frames", (2550, 2010, 2010))
    cframe_s6 = s6.shapes.add_chart(
        XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.70), Inches(4.92), Inches(7.15), Inches(1.92), chart_data_s6
    )
    ch6 = cframe_s6.chart
    ch6.has_title = False
    ch6.has_legend = False
    plot6 = ch6.plots[0]
    plot6.has_data_labels = True
    plot6.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    plot6.data_labels.font.name = FONT_MONO
    plot6.data_labels.font.size = Pt(10)
    plot6.data_labels.font.color.rgb = C_WHITE
    s6_colors = [C_CYAN, C_BLUE, C_PURPLE]
    for pt_i, col in enumerate(s6_colors):
        pt = plot6.series[0].points[pt_i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = col
    ch6.category_axis.tick_labels.font.name = FONT_MAIN
    ch6.category_axis.tick_labels.font.size = Pt(10.5)
    ch6.category_axis.tick_labels.font.color.rgb = C_SILVER
    ch6.value_axis.minimum_scale = 0
    ch6.value_axis.maximum_scale = 3000
    ch6.value_axis.tick_labels.font.size = Pt(9)
    ch6.value_axis.tick_labels.font.color.rgb = C_MUTED
    ch6.value_axis.major_gridlines.format.line.color.rgb = C_BORDER

    # Right Column: Context Card & Illustrative UCSD Ped2 Surveillance Scene Visual
    add_rect(s6, Inches(8.28), Inches(1.42), Inches(4.50), Inches(5.52),
             fill_color=C_CARD_ALT, border_color=C_BORDER, border_width=Pt(1.0))
    add_textbox(s6, Inches(8.48), Inches(1.56), Inches(4.10), Inches(0.26),
                "BENCHMARK SCENE CONTEXT", font_size=10, color=C_BLUE, bold=True, font_name=FONT_MONO)
    add_bullets(s6, Inches(8.48), Inches(1.88), Inches(4.10), Inches(1.85), [
        ("Domain: ", "Elevated walkway camera overlooking campus pedestrian traffic."),
        ("Normal Activity: ", "Pedestrians walking along the paved pathway."),
        ("Anomalous Entities: ", "Bicycles, skateboards, small vehicles/carts, and off-path motion."),
        ("Evaluation Protocol: ", "Zero-shot inference; GT masks quarantined strictly for post-hoc scoring."),
    ], font_size=11, space_after=Pt(6), line_spacing=1.15)

    # Illustrative raw surveillance frame (3:2 exact aspect ratio)
    add_textbox(s6, Inches(8.48), Inches(3.92), Inches(4.10), Inches(0.24),
                "ILLUSTRATIVE INPUT SAMPLE (TEST007)", font_size=9.5,
                color=C_CYAN, bold=True, font_name=FONT_MONO)
    add_picture_fit(s6, os.path.join(ASSETS_DIR, "slide6_ped2_sample.png"),
                    Inches(8.48), Inches(4.20), Inches(4.10), Inches(2.45))
    add_textbox(s6, Inches(8.48), Inches(6.68), Inches(4.10), Inches(0.22),
                "Raw 240 × 360 UCSD Ped2 frame (illustrative input only)",
                font_size=9, color=C_MUTED, align=PP_ALIGN.CENTER, italic=True)

    # --------------------------------------------------------------------------
    # SLIDE 7 — EXPERIMENTAL RESULTS
    # --------------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank_layout)
    add_header_footer(
        s7, 7,
        "06 // Quantitative Evaluation",
        "Quantitative Evaluation of TAO",
        "Zero-shot UCSD Ped2 results across independent Frame-Level, Object-Level, and Pixel-Level benchmarks"
    )

    sec_w = Inches(3.92)
    sec_h = Inches(5.52)
    sec_gap = Inches(0.235)
    sec_y = Inches(1.42)

    # --- SECTION 1: FRAME-LEVEL ---
    x1 = Inches(0.55)
    add_rect(s7, x1, sec_y, sec_w, sec_h, fill_color=C_CARD, border_color=C_CYAN, border_width=Pt(1.2), rounded=False)
    add_rect(s7, x1, sec_y, sec_w, Inches(0.46), fill_color=C_CARD_ALT, border_color=None, rounded=False)
    add_rect(s7, x1, sec_y, sec_w, Inches(0.05), fill_color=C_CYAN, border_color=None, rounded=False)
    add_textbox(s7, x1 + Inches(0.14), sec_y + Inches(0.10), sec_w - Inches(0.28), Inches(0.30),
                "1. FRAME-LEVEL EVALUATION", font_size=11.5, color=C_CYAN, bold=True, font_name=FONT_MONO)

    f_cards = [
        ("65.56%", "Macro AUROC", C_CYAN),
        ("58.89%", "Micro AUROC", C_BLUE),
        ("0.9010", "Peak F1 Score", C_WHITE),
        ("81.99%", "Accuracy", C_CYAN),
    ]
    for fi, (fv, fl, fc) in enumerate(f_cards):
        fx = x1 + Inches(0.16) + (fi % 2) * Inches(1.84)
        fy = sec_y + Inches(0.58) + (fi // 2) * Inches(0.86)
        add_rect(s7, fx, fy, Inches(1.74), Inches(0.76), fill_color=C_CARD_ALT, border_color=C_BORDER)
        add_textbox(s7, fx + Inches(0.10), fy + Inches(0.06), Inches(1.54), Inches(0.38),
                    fv, font_size=19, color=fc, bold=True, font_name=FONT_MONO)
        add_textbox(s7, fx + Inches(0.10), fy + Inches(0.46), Inches(1.54), Inches(0.24),
                    fl, font_size=9.5, color=C_SILVER)

    # Separate Frame-Level Native Chart (% metrics only: 0-100%)
    cd1 = CategoryChartData()
    cd1.categories = ["Micro AUROC", "Macro AUROC", "Accuracy"]
    cd1.add_series("Percent (%)", (58.89, 65.56, 81.99))
    cf1 = s7.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, x1 + Inches(0.12), sec_y + Inches(2.38),
                              sec_w - Inches(0.24), Inches(2.05), cd1)
    c1 = cf1.chart; c1.has_title = False; c1.has_legend = False
    c1.plots[0].has_data_labels = True
    c1.plots[0].data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    c1.plots[0].data_labels.number_format = '0.00"%"'
    c1.plots[0].data_labels.font.name = FONT_MONO; c1.plots[0].data_labels.font.size = Pt(9)
    c1.plots[0].data_labels.font.color.rgb = C_WHITE
    for pt_i, col in enumerate([C_BLUE, C_CYAN, C_CYAN]):
        c1.plots[0].series[0].points[pt_i].format.fill.solid()
        c1.plots[0].series[0].points[pt_i].format.fill.fore_color.rgb = col
    c1.category_axis.tick_labels.font.size = Pt(9.5); c1.category_axis.tick_labels.font.color.rgb = C_SILVER
    c1.value_axis.minimum_scale = 0; c1.value_axis.maximum_scale = 105; c1.value_axis.tick_labels.font.size = Pt(8); c1.value_axis.tick_labels.font.color.rgb = C_MUTED
    c1.value_axis.major_gridlines.format.line.color.rgb = C_BORDER

    add_rect(s7, x1 + Inches(0.16), sec_y + Inches(4.56), sec_w - Inches(0.32), Inches(0.80),
             fill_color=C_CARD_ALT, border_color=C_BORDER)
    add_textbox(s7, x1 + Inches(0.24), sec_y + Inches(4.62), sec_w - Inches(0.48), Inches(0.68),
                "Interpretation: Frame-level results provide a quantitative measure of overall video anomaly classification without test adaptation.",
                font_size=10, color=C_SILVER, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.15)

    # --- SECTION 2: OBJECT-LEVEL ---
    x2 = x1 + sec_w + sec_gap
    add_rect(s7, x2, sec_y, sec_w, sec_h, fill_color=C_CARD, border_color=C_GREEN, border_width=Pt(1.2), rounded=False)
    add_rect(s7, x2, sec_y, sec_w, Inches(0.46), fill_color=C_CARD_ALT, border_color=None, rounded=False)
    add_rect(s7, x2, sec_y, sec_w, Inches(0.05), fill_color=C_GREEN, border_color=None, rounded=False)
    add_textbox(s7, x2 + Inches(0.14), sec_y + Inches(0.10), sec_w - Inches(0.28), Inches(0.30),
                "2. OBJECT-LEVEL EVALUATION", font_size=11.5, color=C_GREEN, bold=True, font_name=FONT_MONO)

    o_cards = [
        ("0.983", "TBDC (Track-Based)", C_GREEN),
        ("0.983", "RBDC (Region-Based)", C_GREEN),
    ]
    for oi, (ov, ol, oc) in enumerate(o_cards):
        ox = x2 + Inches(0.16) + oi * Inches(1.84)
        oy = sec_y + Inches(0.58)
        add_rect(s7, ox, oy, Inches(1.74), Inches(1.62), fill_color=C_CARD_ALT, border_color=C_GREEN)
        add_textbox(s7, ox + Inches(0.10), oy + Inches(0.24), Inches(1.54), Inches(0.58),
                    ov, font_size=28, color=oc, bold=True, font_name=FONT_MONO, align=PP_ALIGN.CENTER)
        add_textbox(s7, ox + Inches(0.10), oy + Inches(0.96), Inches(1.54), Inches(0.48),
                    ol, font_size=10.5, color=C_WHITE, bold=True, align=PP_ALIGN.CENTER)

    cd2 = CategoryChartData()
    cd2.categories = ["TBDC", "RBDC"]
    cd2.add_series("Criterion (0-1)", (0.983, 0.983))
    cf2 = s7.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, x2 + Inches(0.16), sec_y + Inches(2.38),
                              sec_w - Inches(0.32), Inches(2.05), cd2)
    c2 = cf2.chart; c2.has_title = False; c2.has_legend = False
    c2.plots[0].has_data_labels = True
    c2.plots[0].data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    c2.plots[0].data_labels.number_format = "0.000"
    c2.plots[0].data_labels.font.name = FONT_MONO; c2.plots[0].data_labels.font.size = Pt(10)
    c2.plots[0].data_labels.font.color.rgb = C_WHITE
    for pt_i in range(2):
        c2.plots[0].series[0].points[pt_i].format.fill.solid()
        c2.plots[0].series[0].points[pt_i].format.fill.fore_color.rgb = C_GREEN
    c2.category_axis.tick_labels.font.size = Pt(10.5); c2.category_axis.tick_labels.font.color.rgb = C_WHITE
    c2.value_axis.minimum_scale = 0.0; c2.value_axis.maximum_scale = 1.15; c2.value_axis.tick_labels.font.size = Pt(8); c2.value_axis.tick_labels.font.color.rgb = C_MUTED
    c2.value_axis.major_gridlines.format.line.color.rgb = C_BORDER

    add_rect(s7, x2 + Inches(0.16), sec_y + Inches(4.56), sec_w - Inches(0.32), Inches(0.80),
             fill_color=C_CARD_ALT, border_color=C_GREEN)
    add_textbox(s7, x2 + Inches(0.24), sec_y + Inches(4.62), sec_w - Inches(0.48), Inches(0.68),
                "Interpretation: Object-level metrics show strong performance under the reported evaluation criteria.",
                font_size=10, color=C_WHITE, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.15)

    # --- SECTION 3: PIXEL-LEVEL ---
    x3 = x2 + sec_w + sec_gap
    add_rect(s7, x3, sec_y, sec_w, sec_h, fill_color=C_CARD, border_color=C_AMBER, border_width=Pt(1.2), rounded=False)
    add_rect(s7, x3, sec_y, sec_w, Inches(0.46), fill_color=C_CARD_ALT, border_color=None, rounded=False)
    add_rect(s7, x3, sec_y, sec_w, Inches(0.05), fill_color=C_AMBER, border_color=None, rounded=False)
    add_textbox(s7, x3 + Inches(0.14), sec_y + Inches(0.10), sec_w - Inches(0.28), Inches(0.30),
                "3. PIXEL-LEVEL EVALUATION", font_size=11.5, color=C_AMBER, bold=True, font_name=FONT_MONO)

    p_cards = [
        ("49.96%", "Pixel AUROC", C_AMBER),
        ("1.14%", "Average Precision", C_CORAL),
        ("0.94%", "AUPRO", C_CORAL),
    ]
    for pi, (pv, pl, pc) in enumerate(p_cards):
        if pi < 2:
            px = x3 + Inches(0.16) + pi * Inches(1.84)
            py = sec_y + Inches(0.58)
            pw = Inches(1.74)
        else:
            px = x3 + Inches(0.16)
            py = sec_y + Inches(1.44)
            pw = Inches(3.58)
        add_rect(s7, px, py, pw, Inches(0.76), fill_color=C_CARD_ALT, border_color=C_BORDER)
        add_textbox(s7, px + Inches(0.12), py + Inches(0.06), pw - Inches(0.24), Inches(0.38),
                    pv, font_size=19, color=pc, bold=True, font_name=FONT_MONO)
        add_textbox(s7, px + Inches(0.12), py + Inches(0.46), pw - Inches(0.24), Inches(0.24),
                    pl, font_size=9.5, color=C_SILVER)

    cd3 = CategoryChartData()
    cd3.categories = ["AUPRO", "Avg Precision", "Pixel AUROC"]
    cd3.add_series("Percent (%)", (0.94, 1.14, 49.96))
    cf3 = s7.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, x3 + Inches(0.12), sec_y + Inches(2.38),
                              sec_w - Inches(0.24), Inches(2.05), cd3)
    c3 = cf3.chart; c3.has_title = False; c3.has_legend = False
    c3.plots[0].has_data_labels = True
    c3.plots[0].data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    c3.plots[0].data_labels.number_format = '0.00"%"'
    c3.plots[0].data_labels.font.name = FONT_MONO; c3.plots[0].data_labels.font.size = Pt(9)
    c3.plots[0].data_labels.font.color.rgb = C_WHITE
    for pt_i, col in enumerate([C_CORAL, C_CORAL, C_AMBER]):
        c3.plots[0].series[0].points[pt_i].format.fill.solid()
        c3.plots[0].series[0].points[pt_i].format.fill.fore_color.rgb = col
    c3.category_axis.tick_labels.font.size = Pt(9.5); c3.category_axis.tick_labels.font.color.rgb = C_SILVER
    c3.value_axis.minimum_scale = 0; c3.value_axis.maximum_scale = 70; c3.value_axis.tick_labels.font.size = Pt(8); c3.value_axis.tick_labels.font.color.rgb = C_MUTED
    c3.value_axis.major_gridlines.format.line.color.rgb = C_BORDER

    add_rect(s7, x3 + Inches(0.16), sec_y + Inches(4.56), sec_w - Inches(0.32), Inches(0.80),
             fill_color=C_CARD_ALT, border_color=C_CORAL)
    add_textbox(s7, x3 + Inches(0.24), sec_y + Inches(4.62), sec_w - Inches(0.48), Inches(0.68),
                "Limitation: Pixel-level segmentation remains a major limitation and requires further improvement.",
                font_size=10, color=C_WHITE, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.15)

    # --------------------------------------------------------------------------
    # SLIDE 8 — UCSD PED2 VISUALIZER DEMONSTRATION
    # --------------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank_layout)
    add_header_footer(
        s8, 8,
        "07 // Benchmark Demonstration",
        "TAO in Action — UCSD Ped2",
        "Interactive frame-level inspection of Video 07 (Frame #46) with localized bounding boxes & object scores"
    )

    # Large Screenshot Frame on Left (exact 1836:916 aspect ratio preserved!)
    s8_card_x, s8_card_y, s8_card_w, s8_card_h = Inches(0.55), Inches(1.42), Inches(8.65), Inches(5.38)
    add_rect(s8, s8_card_x, s8_card_y, s8_card_w, s8_card_h,
             fill_color=C_CARD, border_color=C_CYAN, border_width=Pt(1.2))
    add_textbox(s8, s8_card_x + Inches(0.18), s8_card_y + Inches(0.12), Inches(8.25), Inches(0.26),
                "ACTUAL SYSTEM SCREENSHOT — UCSD PED2 BENCHMARK VISUALIZER (VIDEO 07, FRAME #46)",
                font_size=9.5, color=C_CYAN, bold=True, font_name=FONT_MONO)
    add_picture_fit(s8, os.path.join(ASSETS_DIR, "slide8_visualizer.png"),
                    s8_card_x + Inches(0.16), s8_card_y + Inches(0.44),
                    s8_card_w - Inches(0.32), s8_card_h - Inches(0.62))

    # Right Compact Technical Inspection Panel
    rp_x, rp_y, rp_w = Inches(9.42), Inches(1.42), Inches(3.36)
    # Metadata Card
    add_rect(s8, rp_x, rp_y, rp_w, Inches(2.00), fill_color=C_CARD, border_color=C_BORDER, rounded=False)
    add_rect(s8, rp_x, rp_y, rp_w, Inches(0.05), fill_color=C_BLUE, border_color=None, rounded=False)
    add_textbox(s8, rp_x + Inches(0.16), rp_y + Inches(0.14), rp_w - Inches(0.32), Inches(0.24),
                "SEQUENCE METADATA", font_size=9.5, color=C_BLUE, bold=True, font_name=FONT_MONO)
    meta_rows = [
        ("Video Sequence:", "07"),
        ("Total Frames:", "180"),
        ("Current Frame:", "46"),
        ("First Anomaly Frame:", "46"),
    ]
    for ri, (rk, rv) in enumerate(meta_rows):
        ry = rp_y + Inches(0.48) + ri * Inches(0.35)
        add_textbox(s8, rp_x + Inches(0.16), ry, Inches(1.95), Inches(0.28),
                    rk, font_size=11, color=C_SILVER)
        add_textbox(s8, rp_x + Inches(2.15), ry, Inches(1.05), Inches(0.28),
                    rv, font_size=12, color=C_WHITE, bold=True, font_name=FONT_MONO, align=PP_ALIGN.RIGHT)

    # Individual Object Anomaly Scores Card
    sc_y = Inches(3.60)
    add_rect(s8, rp_x, sc_y, rp_w, Inches(3.20), fill_color=C_CARD_ALT, border_color=C_PURPLE, border_width=Pt(1.2), rounded=False)
    add_rect(s8, rp_x, sc_y, rp_w, Inches(0.05), fill_color=C_PURPLE, border_color=None, rounded=False)
    add_textbox(s8, rp_x + Inches(0.16), sc_y + Inches(0.14), rp_w - Inches(0.32), Inches(0.26),
                "INDIVIDUAL OBJECT ANOMALY SCORES", font_size=9.5, color=C_PURPLE, bold=True, font_name=FONT_MONO)
    add_textbox(s8, rp_x + Inches(0.16), sc_y + Inches(0.38), rp_w - Inches(0.32), Inches(0.36),
                "Per-object scores at Frame #46 (not aggregate benchmark metrics)",
                font_size=9, color=C_MUTED, italic=True)

    obj_scores = [
        ("Object ID #0", "81.5900", C_CORAL),
        ("Object ID #1", "87.2468", C_GREEN),
        ("Object ID #2", "80.9936", C_BLUE),
    ]
    for oi, (oname, oval, ocol) in enumerate(obj_scores):
        oy = sc_y + Inches(0.84) + oi * Inches(0.60)
        add_rect(s8, rp_x + Inches(0.16), oy, rp_w - Inches(0.32), Inches(0.48),
                 fill_color=C_CARD, border_color=ocol, border_width=Pt(1.0))
        add_textbox(s8, rp_x + Inches(0.28), oy + Inches(0.08), Inches(1.45), Inches(0.30),
                    oname, font_size=11.5, color=C_WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        add_textbox(s8, rp_x + Inches(1.75), oy + Inches(0.08), Inches(1.25), Inches(0.30),
                    oval, font_size=13, color=ocol, bold=True, font_name=FONT_MONO,
                    align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)

    add_textbox(s8, rp_x + Inches(0.16), sc_y + Inches(2.70), rp_w - Inches(0.32), Inches(0.42),
                "Provides localized visual bounding boxes, center prompts & per-object evidence.",
                font_size=9.5, color=C_SILVER, line_spacing=1.15)

    # --------------------------------------------------------------------------
    # SLIDE 9 — UNIVERSAL VIDEO ANOMALY DETECTOR & SAM 2 TRACKER
    # --------------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank_layout)
    add_header_footer(
        s9, 9,
        "08 // Live System Demonstration",
        "Live System Demonstration",
        "Universal Video Anomaly Detector & SAM 2 Tracker operating on unseen surveillance footage"
    )

    # Three-Panel Layout preserving exact screenshot aspect ratios:
    # Panel 1 (Top-Left): Video Input & Detection Configuration (1563x912)
    p1_x, p1_y, p1_w, p1_h = Inches(0.55), Inches(1.38), Inches(5.98), Inches(3.48)
    add_rect(s9, p1_x, p1_y, p1_w, p1_h, fill_color=C_CARD, border_color=C_CYAN, border_width=Pt(1.1))
    add_picture_fit(s9, os.path.join(ASSETS_DIR, "slide9_panel1.png"),
                    p1_x + Inches(0.14), p1_y + Inches(0.12),
                    p1_w - Inches(0.28), p1_h - Inches(0.54))
    add_rect(s9, p1_x, p1_y + p1_h - Inches(0.36), p1_w, Inches(0.36),
             fill_color=C_CARD_ALT, border_color=None, rounded=False)
    add_textbox(s9, p1_x + Inches(0.14), p1_y + p1_h - Inches(0.34), p1_w - Inches(0.28), Inches(0.30),
                "1. Video Input and Detection Configuration", font_size=11,
                color=C_CYAN, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    # Panel 2 (Top-Right): Anomaly Detection and Object Tracking (1487x745)
    p2_x, p2_y, p2_w, p2_h = Inches(6.80), Inches(1.38), Inches(5.98), Inches(3.48)
    add_rect(s9, p2_x, p2_y, p2_w, p2_h, fill_color=C_CARD, border_color=C_BLUE, border_width=Pt(1.1))
    add_picture_fit(s9, os.path.join(ASSETS_DIR, "slide9_panel2.png"),
                    p2_x + Inches(0.14), p2_y + Inches(0.12),
                    p2_w - Inches(0.28), p2_h - Inches(0.54))
    add_rect(s9, p2_x, p2_y + p2_h - Inches(0.36), p2_w, Inches(0.36),
             fill_color=C_CARD_ALT, border_color=None, rounded=False)
    add_textbox(s9, p2_x + Inches(0.14), p2_y + p2_h - Inches(0.34), p2_w - Inches(0.28), Inches(0.30),
                "2. Anomaly Detection and Object Tracking", font_size=11,
                color=C_BLUE, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    # Panel 3 (Bottom Full-Width): Temporal Anomaly Score Visualization (1482x377, aspect 3.93:1)
    p3_x, p3_y, p3_w, p3_h = Inches(0.55), Inches(5.02), Inches(12.23), Inches(1.96)
    add_rect(s9, p3_x, p3_y, p3_w, p3_h, fill_color=C_CARD, border_color=C_PURPLE, border_width=Pt(1.1))
    # Left caption sidebar inside Panel 3 + wide timeline image on right (zero aspect distortion!)
    add_rect(s9, p3_x, p3_y, Inches(3.35), p3_h, fill_color=C_CARD_ALT, border_color=None, rounded=False)
    add_rect(s9, p3_x, p3_y, Inches(0.07), p3_h, fill_color=C_PURPLE, border_color=None, rounded=False)
    add_pill(s9, p3_x + Inches(0.22), p3_y + Inches(0.22), Inches(1.15), Inches(0.28),
             "PANEL 3", fill_color=C_CARD, text_color=C_PURPLE, border_color=C_PURPLE, font_size=9)
    add_textbox(s9, p3_x + Inches(0.22), p3_y + Inches(0.58), Inches(2.95), Inches(0.54),
                "3. Temporal Anomaly Score Visualization", font_size=13,
                color=C_WHITE, bold=True, line_spacing=1.15)
    add_textbox(s9, p3_x + Inches(0.22), p3_y + Inches(1.18), Inches(2.95), Inches(0.68),
                "Plots frame-by-frame anomaly scores, highlights flagged anomalous intervals (red), and tracks the active frame cursor.",
                font_size=10, color=C_SILVER, line_spacing=1.15)
    add_picture_fit(s9, os.path.join(ASSETS_DIR, "slide9_panel3.png"),
                    p3_x + Inches(3.52), p3_y + Inches(0.10),
                    p3_w - Inches(3.70), p3_h - Inches(0.20))

    # --------------------------------------------------------------------------
    # SLIDE 10 — CONCLUSION AND FUTURE SCOPE
    # --------------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank_layout)
    add_header_footer(
        s10, 10,
        "09 // Conclusion & Outlook",
        "Conclusion and Future Directions",
        "Summary of key contributions and open research avenues for real-world surveillance deployment"
    )

    # Top Conclusion Synthesis Banner
    add_rect(s10, Inches(0.55), Inches(1.40), Inches(12.233), Inches(0.92),
             fill_color=C_CARD_ALT, border_color=C_CYAN, border_width=Pt(1.2))
    add_rect(s10, Inches(0.55), Inches(1.40), Inches(0.08), Inches(0.92),
             fill_color=C_CYAN, border_color=None, rounded=False)
    add_textbox(s10, Inches(0.80), Inches(1.48), Inches(11.80), Inches(0.24),
                "CONCLUSION", font_size=9.5, color=C_CYAN, bold=True, font_name=FONT_MONO)
    add_textbox(s10, Inches(0.80), Inches(1.74), Inches(11.80), Inches(0.50),
                "TAO integrates multimodal feature extraction, zero-shot anomaly scoring, temporal filtering, and SAM 2-based tracking into an object-oriented video anomaly analysis framework.",
                font_size=13, color=C_WHITE, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.18)

    # Two Columns: Key Contributions (Left) & Future Scope (Right)
    col_w = Inches(5.96)
    col_h = Inches(3.45)
    add_rect(s10, Inches(0.55), Inches(2.50), col_w, col_h,
             fill_color=C_CARD, border_color=C_BLUE, border_width=Pt(1.1), rounded=False)
    add_rect(s10, Inches(0.55), Inches(2.50), col_w, Inches(0.05),
             fill_color=C_BLUE, border_color=None, rounded=False)
    add_textbox(s10, Inches(0.78), Inches(2.64), col_w - Inches(0.45), Inches(0.32),
                "KEY CONTRIBUTIONS", font_size=12, color=C_BLUE, bold=True, font_name=FONT_MONO)
    add_bullets(s10, Inches(0.78), Inches(3.06), col_w - Inches(0.45), Inches(2.75), [
        ("Multimodal Anomaly Analysis: ", "Combines appearance (CLIP), motion (flow), and pose (AlphaPose) signals."),
        ("Object-Level Identification: ", "Pinpoints specific candidate objects rather than coarse frame labels."),
        ("Temporal Consistency: ", "Suppresses isolated false alarms through multi-frame persistence filtering."),
        ("Persistent Object Tracking: ", "Maintains consistent object IDs via proximity and IoU matching."),
        ("Segmentation & Tracking Integration: ", "Couples anomaly localization directly with SAM 2 mask propagation."),
    ], font_size=11.5, bullet_color=C_CYAN, space_after=Pt(9), line_spacing=1.15)

    rx = Inches(6.82)
    add_rect(s10, rx, Inches(2.50), col_w, col_h,
             fill_color=C_CARD, border_color=C_PURPLE, border_width=Pt(1.1), rounded=False)
    add_rect(s10, rx, Inches(2.50), col_w, Inches(0.05),
             fill_color=C_PURPLE, border_color=None, rounded=False)
    add_textbox(s10, rx + Inches(0.23), Inches(2.64), col_w - Inches(0.45), Inches(0.32),
                "FUTURE SCOPE", font_size=12, color=C_PURPLE, bold=True, font_name=FONT_MONO)
    add_bullets(s10, rx + Inches(0.23), Inches(3.06), col_w - Inches(0.45), Inches(2.75), [
        ("Pixel-Level Segmentation: ", "Improve pixel-level segmentation accuracy and mask boundary refinement."),
        ("False Positive Reduction: ", "Mitigate perspective and foreground motion false alarms."),
        ("Localization Precision: ", "Improve fine-grained spatial anomaly localization across crowded scenes."),
        ("Cross-Dataset Generalization: ", "Evaluate robustness across diverse cameras and additional datasets."),
        ("Real-Time Deployment: ", "Optimize computational efficiency for low-latency multi-stream inference."),
    ], font_size=11.5, bullet_color=C_PURPLE, space_after=Pt(9), line_spacing=1.15)

    # Bottom Closing Banner: Thank You / Questions and Discussion
    add_rect(s10, Inches(0.55), Inches(6.10), Inches(12.233), Inches(0.88),
             fill_color=C_CARD_ALT, border_color=C_BLUE, border_width=Pt(1.2))
    add_textbox(s10, Inches(0.85), Inches(6.18), Inches(5.5), Inches(0.44),
                "Thank You", font_size=24, color=C_WHITE, bold=True)
    add_textbox(s10, Inches(0.85), Inches(6.62), Inches(5.5), Inches(0.28),
                "Questions and Discussion", font_size=12.5, color=C_CYAN, bold=True)
    add_textbox(s10, Inches(6.40), Inches(6.20), Inches(6.15), Inches(0.68),
                "Shaik Mahaboob Basha  •  Shaik Afsha Zareen Desai  •  Jangam Deepthi\nGuided by Dr. Tabiya Manzoor  |  Dept. of CSE, SRM University-AP",
                font_size=10.5, color=C_SILVER, align=PP_ALIGN.RIGHT,
                anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.22)

    prs.save(OUTPUT_PPTX)
    print(f"Successfully saved presentation ({len(prs.slides)} slides) to: {OUTPUT_PPTX}")


if __name__ == "__main__":
    build_presentation()
