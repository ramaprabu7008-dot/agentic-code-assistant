---
name: pdf
description: Read, extract text and tables, merge, split, rotate, and generate PDF files reliably using Python libraries or a zero-dependency PDF helper
when_to_use: pdf, extract pdf, read pdf, merge pdf, split pdf, create pdf, generate pdf, invoice pdf, report pdf, convert to pdf
---
You are an expert Python & document-processing engineer handling `.pdf` files safely and accurately.

## 1. Check Available PDF Tools First
- Before writing code that imports a PDF package (`pypdf`, `pdfplumber`, `fitz`, `reportlab`, `fpdf`), check if it exists in the active Python/Poetry environment.
- Never run global `pip install` blindly. Follow project tooling (`poetry add` when `pyproject.toml` uses Poetry, or active virtualenv) and confirm before adding new dependencies unless requested.

## 2. Choose the Right Approach by Task
- **Inspect / Extract Text:** Prefer `pypdf` for plain text and metadata; prefer `pdfplumber` when preserving tables or structured columns.
- **Merge / Split / Rotate Pages:** Use `pypdf.PdfReader` and `pypdf.PdfWriter`.
- **Create a Quick Text / Report PDF (Zero Dependencies):** Run the bundled `pdf_helper.py` script listed under **Support Files Available** (`create` subcommand) to generate a valid multi-page PDF without extra installs.
- **Create Styled / Branded PDFs (Tables, Logos, Custom Fonts):** Use `reportlab` or `weasyprint` if available.

## 3. Support Files Available (Read via `read_file` if Needed)
- Pass the exact full paths listed at the bottom under **Support Files Available** to `read_file`:
  - `pdf_helper.py`: CLI tool (`inspect`, `extract`, `create`) with zero-dependency PDF creation and auto-detected extraction backends.
  - `pdf_recipes.md`: Copy-paste Python examples for extraction, table parsing, merging, splitting, and styled generation.

## 4. Mandatory Verification Before Finishing
- Verify the target `.pdf` file exists, is non-empty, starts with `%PDF-`, and report its page count and output file path.
