from pathlib import Path

import pytest

from educosys_claude.context.indexers.code_parser import (
    EXTENSION_TO_LANGUAGE,
    _parse_ast,
    get_source_files,
    parse_file,
)


def test_parse_python_preserves_utf8_and_ast_lines(tmp_path: Path):
    src = tmp_path / "sample.py"
    src.write_text(
        'def greet(name):\n    return "வணக்கம் 🚀 " + name\n\nclass Helper:\n    def run(self):\n        pass\n',
        encoding="utf-8",
    )
    chunks = parse_file(str(src))
    assert [(c.type, c.name, c.start_line, c.end_line) for c in chunks] == [
        ("function", "greet", 1, 2),
        ("class", "Helper", 4, 6),
    ]
    assert "வணக்கம் 🚀" in chunks[0].content


def test_parse_multilanguage_ast_blocks():
    samples = {
        ".js": ("a.js", "function add(a, b) { return a + b; }\nclass Cart { total() { return 0; } }\n"),
        ".ts": ("a.ts", "interface User { id: number; }\nfunction load(): void {}\n"),
        ".go": ("a.go", "package main\ntype Config struct { Port int }\nfunc Start() {}\n"),
        ".rs": ("a.rs", "fn compute(x: i32) -> i32 { x + 1 }\n"),
        ".cs": ("a.cs", "class Service { public void Ping() {} }\n"),
        ".java": ("a.java", "class App { public static void main(String[] args) {} }\n"),
    }
    for ext, (fname, code) in samples.items():
        chunks = _parse_ast(code.encode("utf-8"), fname, EXTENSION_TO_LANGUAGE[ext])
        assert chunks, f"Expected AST blocks for {ext}"


def test_parse_text_and_empty_files(tmp_path: Path):
    md = tmp_path / "README.md"
    md.write_text("\n".join(f"line {i}" for i in range(60)), encoding="utf-8")
    md_chunks = parse_file(str(md))
    assert len(md_chunks) == 2
    assert md_chunks[0].type == "block"
    assert md_chunks[0].start_line == 1
    assert md_chunks[0].end_line == 50
    assert md_chunks[1].start_line == 41

    empty_py = tmp_path / "__init__.py"
    empty_py.write_text("", encoding="utf-8")
    assert parse_file(str(empty_py)) == []


def test_parse_unsupported_extension_raises(tmp_path: Path):
    weird = tmp_path / "data.xyz"
    weird.write_text("abc", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file type"):
        parse_file(str(weird))


def test_get_source_files_skips_ignored_dirs(tmp_path: Path):
    (tmp_path / "app.py").write_text("def ok(): pass\n", encoding="utf-8")
    ignored = tmp_path / ".venv" / "lib"
    ignored.mkdir(parents=True)
    (ignored / "skip.py").write_text("def nope(): pass\n", encoding="utf-8")

    files = get_source_files(str(tmp_path))
    assert [Path(f).name for f in files] == ["app.py"]
