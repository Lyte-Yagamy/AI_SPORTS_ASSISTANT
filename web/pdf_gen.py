from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

WEB_DIR = Path(__file__).parent

def generate_report_pdf(report, username, output_path):
    """
    Generate a high-quality PDF report for a batting/bowling analysis.
    
    Args:
        report (dict): The report dict retrieved from the database.
        username (str): The username of the user.
        output_path (str): File path where the PDF should be saved.
    """
    # Create the document template
    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )
    
    styles = getSampleStyleSheet()
    
    # Custom styles matching a sleek corporate/sports report theme
    primary_color = colors.HexColor("#0f172a") # Navy/Slate
    accent_color = colors.HexColor("#0284c7")  # Cyan/Teal
    green_color = colors.HexColor("#059669")   # Emerald
    text_color = colors.HexColor("#334155")    # Charcoal
    border_color = colors.HexColor("#cbd5e1")  # Light gray
    
    # Modify/Add Paragraph Styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=24,
        textColor=primary_color,
        leading=28,
        spaceAfter=6
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10,
        textColor=accent_color,
        leading=14,
        spaceAfter=15
    )
    
    section_title_style = ParagraphStyle(
        'SectionTitle',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=14,
        textColor=primary_color,
        leading=18,
        spaceBefore=14,
        spaceAfter=8,
        keepWithNext=True
    )
    
    body_style = ParagraphStyle(
        'BodyTextCustom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10,
        textColor=text_color,
        leading=14
    )
    
    meta_label_style = ParagraphStyle(
        'MetaLabel',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9,
        textColor=primary_color,
        leading=12
    )
    
    meta_val_style = ParagraphStyle(
        'MetaVal',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        textColor=text_color,
        leading=12
    )

    score_val_style = ParagraphStyle(
        'ScoreVal',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=24,
        textColor=accent_color,
        alignment=TA_CENTER,
        leading=28
    )
    
    score_label_style = ParagraphStyle(
        'ScoreLabel',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10,
        textColor=primary_color,
        alignment=TA_CENTER,
        leading=14
    )

    grade_style = ParagraphStyle(
        'GradeVal',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=32,
        textColor=green_color,
        alignment=TA_CENTER,
        leading=36
    )
    
    bullet_style = ParagraphStyle(
        'BulletCustom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10,
        textColor=text_color,
        leading=15,
        leftIndent=15,
        firstLineIndent=-10,
        spaceAfter=8
    )

    story = []
    
    # 1. Branding Header
    story.append(Paragraph("🏏 AI SPORTS ASSISTANT", subtitle_style))
    story.append(Paragraph("PERFORMANCE ANALYSIS REPORT", title_style))
    
    # Horizontal line
    divider = Table([[""]], colWidths=[532], rowHeights=[2])
    divider.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), accent_color),
        ('PADDING', (0,0), (-1,-1), 0),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ('TOPPADDING', (0,0), (-1,-1), 0),
    ]))
    story.append(divider)
    story.append(Spacer(1, 15))
    
    # 2. Metadata Table (User Info, Date, Activity)
    analysis_type = report['analysis_type'].upper()
    sub_type_formatted = report['sub_type'].replace('_', ' ').title()
    date_str = report['created_at'].split('.')[0] # Remove fractional seconds if any
    
    meta_data = [
        [
            Paragraph("Athlete:", meta_label_style), Paragraph(username, meta_val_style),
            Paragraph("Date / Time:", meta_label_style), Paragraph(date_str, meta_val_style)
        ],
        [
            Paragraph("Category:", meta_label_style), Paragraph(f"{analysis_type} ANALYSIS", meta_val_style),
            Paragraph("Technique:", meta_label_style), Paragraph(sub_type_formatted, meta_val_style)
        ]
    ]
    meta_table = Table(meta_data, colWidths=[70, 180, 80, 202])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#f8fafc")),
        ('PADDING', (0,0), (-1,-1), 8),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('BOX', (0,0), (-1,-1), 0.5, border_color),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor("#f1f5f9")),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 15))
    
    # 3. Score Overview Row (Overall Score, Accuracy, and Grade)
    total_score = report['total_score']
    max_score = report['max_score']
    pct = (total_score / max_score) * 100
    
    # Helper letter grade
    def get_letter_grade(pct_val):
        if pct_val >= 88: return 'A+'
        if pct_val >= 75: return 'A'
        if pct_val >= 63: return 'B+'
        if pct_val >= 50: return 'B'
        if pct_val >= 38: return 'C'
        return 'D'
    
    grade = get_letter_grade(pct)
    
    score_card_data = [
        [
            Paragraph(f"{total_score:.1f} / {max_score:.1f}", score_val_style),
            Paragraph(f"{pct:.1f}%", score_val_style),
            Paragraph(grade, grade_style)
        ],
        [
            Paragraph("OVERALL SCORE", score_label_style),
            Paragraph("ACCURACY", score_label_style),
            Paragraph("PERFORMANCE GRADE", score_label_style)
        ]
    ]
    score_table = Table(score_card_data, colWidths=[177, 177, 178])
    score_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#f0fdf4") if pct >= 75 else colors.HexColor("#f0f9ff")),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#bbf7d0") if pct >= 75 else colors.HexColor("#bae6fd")),
        ('PADDING', (0,0), (-1,-1), 12),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.transparent), # Clean separator
    ]))
    story.append(score_table)
    story.append(Spacer(1, 20))
    
    # 4. Detailed Metrics Scorecard Table
    story.append(Paragraph("📊 Detailed Metrics Breakdown", section_title_style))
    
    table_headers = [
        Paragraph("<b>Dimension / Parameter</b>", meta_label_style),
        Paragraph("<b>Score</b>", meta_label_style),
        Paragraph("<b>Max</b>", meta_label_style),
        Paragraph("<b>Accuracy</b>", meta_label_style)
    ]
    
    table_rows = [table_headers]
    
    # Handle batting scores
    if report['analysis_type'] == 'batting':
        for key, s in report['scores'].items():
            val = s['value']
            mx = s['max']
            item_pct = (val / mx) * 100
            table_rows.append([
                Paragraph(s['label'], body_style),
                Paragraph(f"{val:.2f}", body_style),
                Paragraph(f"{mx:.1f}", body_style),
                Paragraph(f"{item_pct:.1f}%", body_style)
            ])
            
    # Handle bowling scores
    elif report['analysis_type'] == 'bowling':
        delivery_scores = report['scores'].get('delivery', {})
        action_scores = report['scores'].get('action', {})
        
        # Add delivery metrics
        for key, d in delivery_scores.items():
            val = d['value']
            mx = d['max']
            desc = d.get('desc', '')
            label = f"{d['label']} ({desc})" if desc else d['label']
            item_pct = (val / mx) * 100
            table_rows.append([
                Paragraph(label, body_style),
                Paragraph(f"{val:.2f}", body_style),
                Paragraph(f"{mx:.1f}", body_style),
                Paragraph(f"{item_pct:.1f}%", body_style)
            ])
            
        # Add action/posture scores (which are out of 10)
        for key, val in action_scores.items():
            label = f"Mechanics: {key.replace('_', ' ').title()}"
            item_pct = (val / 10) * 100
            table_rows.append([
                Paragraph(label, body_style),
                Paragraph(f"{val:.2f}", body_style),
                Paragraph("10.0", body_style),
                Paragraph(f"{item_pct:.1f}%", body_style)
            ])

    metrics_table = Table(table_rows, colWidths=[272, 80, 80, 100])
    metrics_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#e2e8f0")),
        ('BOTTOMPADDING', (0,0), (-1,0), 6),
        ('TOPPADDING', (0,0), (-1,0), 6),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('GRID', (0,0), (-1,-1), 0.5, border_color),
        # Alternating row background
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#f8fafc")]),
        ('PADDING', (0,1), (-1,-1), 6),
    ]))
    story.append(metrics_table)
    story.append(Spacer(1, 20))
    
    # 5. Coaching / Biomechanical Feedback
    story.append(Paragraph("💡 AI Performance & Biomechanical Feedback", section_title_style))
    feedback_items = report['feedback']
    
    feedback_story = []
    if feedback_items:
        for tip in feedback_items:
            feedback_story.append(Paragraph(f"• &nbsp; {tip}", bullet_style))
    else:
        feedback_story.append(Paragraph("No specific posture adjustments needed. Keep up the excellent form!", body_style))
    
    story.append(KeepTogether(feedback_story))
    story.append(Spacer(1, 20))
    
    # 6. Bowling Trajectory Image (if applicable)
    if report['analysis_type'] == 'bowling' and report.get('trajectory_image'):
        img_name = report['trajectory_image']
        # Load the image
        img_path = WEB_DIR / 'uploads' / img_name
        if img_path.exists():
            img_story = []
            img_story.append(Paragraph("🎯 Ball Trajectory Visualization", section_title_style))
            # Fit the image to page width (532 points available)
            # Standard bowling visualization is 640x480. We can display it at 400x300.
            img = Image(str(img_path), width=400, height=300)
            img.hAlign = 'CENTER'
            img_story.append(img)
            story.append(KeepTogether(img_story))

    # Build the document
    doc.build(story)
