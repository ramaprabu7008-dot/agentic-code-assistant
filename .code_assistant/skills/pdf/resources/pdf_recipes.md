# PDF Python Recipes

## 1. Extract Text & Metadata (`pypdf`)
```python
from pypdf import PdfReader

reader = PdfReader("document.pdf")
print("Pages:", len(reader.pages))
for idx, page in enumerate(reader.pages, start=1):
    print(f"--- Page {idx} ---")
    print(page.extract_text() or "")
```

## 2. Extract Tables Cleanly (`pdfplumber`)
```python
import pdfplumber

with pdfplumber.open("invoice.pdf") as pdf:
    for page in pdf.pages:
        for table in page.extract_tables():
            for row in table:
                print(row)
```

## 3. Merge & Split PDFs (`pypdf`)
```python
from pypdf import PdfReader, PdfWriter

# Merge two PDFs
writer = PdfWriter()
for path in ("part1.pdf", "part2.pdf"):
    writer.append(path)
writer.write("merged.pdf")

# Split pages 1-3 into a new file
reader = PdfReader("merged.pdf")
split_writer = PdfWriter()
for page in reader.pages[0:3]:
    split_writer.add_page(page)
split_writer.write("pages_1_to_3.pdf")
```

## 4. Styled Reports (`reportlab`)
```python
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

doc = SimpleDocTemplate("report.pdf", pagesize=LETTER)
styles = getSampleStyleSheet()
story = [
    Paragraph("Project Summary Report", styles["Title"]),
    Spacer(1, 12),
    Paragraph("Generated cleanly with ReportLab Platypus.", styles["BodyText"]),
]
doc.build(story)
```
