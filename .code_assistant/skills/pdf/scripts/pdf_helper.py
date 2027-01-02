"""Lightweight CLI helper for inspecting, extracting, and creating PDF files.

Subcommands:
    inspect <file.pdf>
    extract <file.pdf> [--start 1] [--end 5]
    create <input.txt> <output.pdf> [--title "Document Title"]
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import textwrap
from pathlib import Path


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _escape_pdf_text(text: str) -> str:
    ascii_safe = text.encode("latin-1", errors="replace").decode("latin-1")
    return ascii_safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_pdf_bytes(lines: list[str], title: str | None = None) -> bytes:
    """Build a valid multi-page PDF 1.4 document using only the Python standard library."""
    wrapped: list[str] = []
    if title:
        wrapped.append(title.strip())
        wrapped.append("=" * min(len(title.strip()), 72))
        wrapped.append("")

    for raw_line in lines:
        cleaned = raw_line.rstrip("\r\n")
        if not cleaned:
            wrapped.append("")
        else:
            wrapped.extend(textwrap.wrap(cleaned, width=88, replace_whitespace=False) or [""])

    lines_per_page = 46
    pages = [wrapped[i : i + lines_per_page] or [""] for i in range(0, max(len(wrapped), 1), lines_per_page)]

    objects: list[bytes] = []
    # 1: Catalog, 2: Pages, 3: Helvetica Font
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kid_refs = " ".join(f"{4 + idx * 2} 0 R" for idx in range(len(pages)))
    objects.append(f"<< /Type /Pages /Kids [{kid_refs}] /Count {len(pages)} >>".encode("ascii"))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for idx, page_lines in enumerate(pages):
        page_obj_id = 4 + idx * 2
        content_obj_id = page_obj_id + 1

        stream_cmds = ["BT", "/F1 11 Tf", "54 750 Td", "14 TL"]
        for line_idx, line in enumerate(page_lines):
            escaped = _escape_pdf_text(line)
            if line_idx == 0:
                stream_cmds.append(f"({escaped}) Tj")
            else:
                stream_cmds.append(f"T* ({escaped}) Tj")
        stream_cmds.append("ET")
        stream_bytes = "\n".join(stream_cmds).encode("latin-1")

        page_dict = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_obj_id} 0 R >>"
        ).encode("ascii")
        content_obj = (
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream"
        )
        objects.append(page_dict)
        objects.append(content_obj)

    chunks = [b"%PDF-1.4\n"]
    offsets = [0]
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(sum(len(c) for c in chunks))
        chunks.append(f"{obj_num} 0 obj\n".encode("ascii") + body + b"\nendobj\n")

    xref_offset = sum(len(c) for c in chunks)
    xref_lines = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")]
    for off in offsets[1:]:
        xref_lines.append(f"{off:010d} 00000 n \n".encode("ascii"))

    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode("ascii")
    return b"".join([*chunks, *xref_lines, trailer])


def cmd_inspect(pdf_path: Path) -> int:
    if not pdf_path.is_file():
        print(f"Error: file not found: {pdf_path}", file=sys.stderr)
        return 1

    raw = pdf_path.read_bytes()
    valid_header = raw.startswith(b"%PDF-")
    print(f"File       : {pdf_path}")
    print(f"Size       : {len(raw)} bytes")
    print(f"Valid PDF  : {valid_header}")

    if _has_module("pypdf"):
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        print(f"Pages      : {len(reader.pages)}")
        if reader.metadata:
            print(f"Metadata   : {dict(reader.metadata)}")
    elif _has_module("fitz"):
        import fitz

        with fitz.open(str(pdf_path)) as doc:
            print(f"Pages      : {len(doc)}")
    else:
        print("Pages      : unknown (install 'pypdf' or 'pdfplumber' for deep PDF inspection)")
    return 0 if valid_header else 1


def cmd_extract(pdf_path: Path, start: int | None, end: int | None) -> int:
    if not pdf_path.is_file():
        print(f"Error: file not found: {pdf_path}", file=sys.stderr)
        return 1

    if _has_module("pypdf"):
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        total = len(reader.pages)
        first = max(1, start or 1)
        last = min(total, end or total)
        for idx in range(first, last + 1):
            print(f"--- Page {idx} of {total} ---")
            print(reader.pages[idx - 1].extract_text() or "")
        return 0

    if _has_module("pdfplumber"):
        import pdfplumber

        with pdfplumber.open(str(pdf_path)) as pdf:
            total = len(pdf.pages)
            first = max(1, start or 1)
            last = min(total, end or total)
            for idx in range(first, last + 1):
                print(f"--- Page {idx} of {total} ---")
                print(pdf.pages[idx - 1].extract_text() or "")
        return 0

    if _has_module("fitz"):
        import fitz

        with fitz.open(str(pdf_path)) as doc:
            total = len(doc)
            first = max(1, start or 1)
            last = min(total, end or total)
            for idx in range(first, last + 1):
                print(f"--- Page {idx} of {total} ---")
                print(doc[idx - 1].get_text())
        return 0

    print(
        "No PDF reader library installed (pypdf, pdfplumber, or pymupdf). "
        "Install one via Poetry (e.g. `poetry add pypdf`) before extracting text.",
        file=sys.stderr,
    )
    return 1


def cmd_create(input_path: Path, output_path: Path, title: str | None) -> int:
    if not input_path.is_file():
        print(f"Error: input file not found: {input_path}", file=sys.stderr)
        return 1

    lines = input_path.read_text(encoding="utf-8", errors="replace").splitlines()
    pdf_bytes = _build_pdf_bytes(lines, title=title)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(pdf_bytes)
    print(f"Created PDF: {output_path} ({len(pdf_bytes)} bytes)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PDF inspect, extract, and create helper")
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Check PDF header, size, and page count")
    p_inspect.add_argument("pdf_path", type=Path)

    p_extract = sub.add_parser("extract", help="Extract text per page from a PDF")
    p_extract.add_argument("pdf_path", type=Path)
    p_extract.add_argument("--start", type=int, default=None)
    p_extract.add_argument("--end", type=int, default=None)

    p_create = sub.add_parser("create", help="Create a valid PDF from a plain text or markdown file")
    p_create.add_argument("input_path", type=Path)
    p_create.add_argument("output_path", type=Path)
    p_create.add_argument("--title", type=str, default=None)

    args = parser.parse_args(argv)
    if args.command == "inspect":
        return cmd_inspect(args.pdf_path)
    if args.command == "extract":
        return cmd_extract(args.pdf_path, args.start, args.end)
    return cmd_create(args.input_path, args.output_path, args.title)


if __name__ == "__main__":
    raise SystemExit(main())
