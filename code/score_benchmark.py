r"""
score_benchmark.py -- score a VLM on the graph-recovery benchmark.

This is the only scorer in the repo.  The scorer it replaced is gone, but its
measured failure modes are kept below as the rationale for each design choice;
they are marked FIX(n) in the comments.

  FATAL
    1. `compilable` used to be True for any LaTeX-ish string (only
       `pdf.exists()` was checked).  Now: pdflatex -halt-on-error, exit code
       0, a PDF, and a non-blank page.
    2. `visual_similarity` used to be a constant 0.0 (a directory was passed
       where a reference PDF was expected, and no reference PDFs exist).
       Now the model's rendered plot is compared against the *input image*
       that was shown to the model.
    3. `pdf_to_image` was undefined in that module (NameError swallowed by a
       bare except).
    4. MSE was computed on uint8 arrays, so (255-0)**2 wrapped to 1 and every
       similarity saturated at 1.0.  Now computed in float.
    5. The metric itself (1/(1+mse/255)) could not separate a blank page from
       a plotted one.  Now: ink-overlap F1 with a dilation tolerance
       (chamfer-like), with the MSE similarity kept as a secondary column.
    6. Composite no longer hands out 0.3 for free.
    7. Runs on a Windows console (no cp1252 UnicodeEncodeError).

  MATH
    8.  Category-aware extraction and grading.  The old regex covered 29/50
        ground truths; this covers all six categories (A y=f(x), B parametric,
        C |f(z)|, D arg(f(z)), E mixed, F phase portraits).
    9.  Unicode (sqrt, superscripts, pi, mu) and LaTeX (\frac, \sin, |.|)
        are normalised before parsing.
    10. The `similarity >= 0.85 counts as correct` fallback is gone -- it
        scored `sin(2x)` and even `sin(y)` as correct answers for `sin(x)`.
        Equivalence is now numerical, over the plotting window parsed from the
        reference LaTeX.
    11. Unparseable answers are reported as `unscorable`, not as 0.
    12. LaTeX extraction no longer returns "" when a non-latex fence precedes
        the latex fence.
    13. `exact_match` is whitespace/comment-normalised and enters the
        composite.
    14. `--weights` is honoured (and validated).
    15. No `sympy.simplify()` on model output -- numerical sampling cannot
        hang.

  ROBUSTNESS
    17. Error rows carry the full schema.
    18. The model call and the scorer are wrapped separately, so a scorer bug
        is never recorded as a model failure.
    19. A real prompt is built and handed to the model.
    20/21. Paths are anchored to the project layout (the parent of code/), so a
        run behaves identically from any cwd; everything is CLI configurable
        and the dataset is actually loaded.
    22. Output filenames embed the model name and a timestamp; raw responses
        are kept for audit.
    23. Per-category breakdown.

Usage
-----
    python score_benchmark.py --self-test
    python score_benchmark.py --model gemini-2.5-flash --model-fn mypkg.gemini:call
    python score_benchmark.py --model oracle --oracle --limit 5

    # a local llama.cpp server (see llama_server.py for the --mmproj caveat)
    python score_benchmark.py --model qwen3.6-35b --model-fn llama_server:llama --ping
    python score_benchmark.py --model qwen3.6-35b --model-fn llama_server:llama

Outputs
-------
Written to <project root>/results -- the parent of code/, never inside it --
and created on demand:

    results/results_<model>_<timestamp>.csv      one row per sample
    results/summary_<model>_<timestamp>.json     aggregates + effective weights
    results/responses_<model>_<timestamp>.jsonl   raw output, input for --resume
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
import sympy
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

# ---------------------------------------------------------------------------
# LaTeX compilation.
#
# Inlined (the standalone input-rendering scripts are gone); the repair ladder
# below is the one the reference images in ../inputs were rendered with, so a
# model snippet gets exactly the same leniency the ground truth got.  Which
# repair fired is reported in the `compile_fallback` column.
# ---------------------------------------------------------------------------

PREAMBLE = (
    "\\documentclass[border=10pt]{standalone}\n"
    "\\usepackage{pgfplots}\n"
    "\\pgfplotsset{compat=1.18}\n"
    "\\usepgfplotslibrary{fillbetween}\n"
)


def wrap_document(latex_code: str) -> str:
    """Wrap a tikzpicture/axis fragment into a compilable standalone document."""
    body = latex_code.strip()
    if "\\begin{tikzpicture}" not in body and "\\begin{axis}" not in body:
        body = "\\begin{tikzpicture}\n" + body + "\n\\end{tikzpicture}"
    return PREAMBLE + "\\begin{document}\n" + body + "\n\\end{document}\n"


def _needs_gnuplot(code: str) -> bool:
    return "contour gnuplot" in code


def _replace_gnuplot(code: str) -> str:
    # `contour gnuplot` needs an external gnuplot binary; `contour filled` is
    # pure pgfplots and produces an equivalent shaded level-set plot.
    code = code.replace("contour gnuplot", "contour filled")
    return code.replace(",contour/labels=false", "").replace("contour/labels=false,", "")


def _needs_labels_fix(code: str) -> bool:
    return "contour/labels=false" in code


def _drop_labels(code: str) -> str:
    return code.replace(",contour/labels=false", "").replace("contour/labels=false,", "")


def _needs_equal_view(code: str) -> bool:
    # 2D-looking plots drawn with \addplot3 need a top-down view or they render
    # as a tilted 3D surface.
    return "\\addplot3" in code and "view=" not in code


def _insert_view(code: str) -> str:
    m = re.search(r"\\begin\{axis\}\[", code)
    if not m:
        return code
    return code[: m.end()] + "view={0}{90}," + code[m.end():]


def _has_bad_aspect(code: str) -> bool:
    # `aspect=equal` is a TikZ key; pgfplots wants `axis equal`.
    return "aspect=equal" in code


def _fix_aspect(code: str) -> str:
    return code.replace("aspect=equal", "axis equal")


def _has_missing_equals(code: str) -> bool:
    # e.g. `ylabel{$f(x)$}` -- pgfplots keys need `key={value}`.
    return bool(re.search(r"(?<![a-zA-Z])(x|y|z)label\{", code))


def _fix_missing_equals(code: str) -> str:
    return re.sub(r"(?<![a-zA-Z])((?:x|y|z)label)\{", r"\1={", code)


GREEK = r"\\(mu|sigma|pi|omega|alpha|beta|gamma|Delta|theta|lambda|epsilon)"
LABEL_BLOCK = re.compile(r"(?:title|x?label|legend)=\{[^{}]*\}")


def _has_bare_greek(code: str) -> bool:
    # `\mu` (and friends) in a plain-text `title={...}` -> "Missing $ inserted".
    return any(
        "$" not in block and re.search(GREEK, block)
        for block in LABEL_BLOCK.findall(code)
    )


def _fix_bare_greek(code: str) -> str:
    def wrap_block(m):
        block = m.group(0)
        if "$" in block:
            return block
        return re.sub(GREEK, lambda g: "$" + g.group(0) + "$", block)
    return LABEL_BLOCK.sub(wrap_block, code)


# Applied cumulatively, cheapest/most faithful repair first.
FALLBACKS = [
    ("gnuplot->filled", _needs_gnuplot, _replace_gnuplot),
    ("drop contour/labels", _needs_labels_fix, _drop_labels),
    ("aspect=equal->axis equal", _has_bad_aspect, _fix_aspect),
    ("key= {value} repair", _has_missing_equals, _fix_missing_equals),
    ("math-mode greek", _has_bare_greek, _fix_bare_greek),
    ("top-down view for addplot3", _needs_equal_view, _insert_view),
]


@dataclass
class CompileResult:
    ok: bool
    pdf: Path | None = None
    log_tail: str = ""
    error: str = ""


def compile_tex(tex_source: str, work_dir: Path, timeout: int = 120) -> CompileResult:
    tex_file = work_dir / "fig.tex"
    tex_file.write_text(tex_source, encoding="utf-8")
    try:
        proc = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
             "-no-shell-escape", "-output-directory", str(work_dir), tex_file.name],
            cwd=str(work_dir), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
        )
    except FileNotFoundError:
        return CompileResult(False, error="pdflatex not found on PATH")
    except subprocess.TimeoutExpired:
        return CompileResult(False, error=f"pdflatex timed out after {timeout}s")

    pdf = work_dir / "fig.pdf"
    if proc.returncode == 0 and pdf.exists():
        return CompileResult(True, pdf=pdf)

    log = ""
    log_file = work_dir / "fig.log"
    if log_file.exists():
        log = log_file.read_text(encoding="utf-8", errors="replace")
    # The first real error line beats the log tail, which is usually font noise.
    err_lines = [ln.strip() for ln in log.splitlines()
                 if ln.startswith("!") or ln.startswith("Undefined control sequence")]
    return CompileResult(False, log_tail="\n".join(err_lines[:5] or log.splitlines()[-8:]),
                         error=f"pdflatex exit {proc.returncode}")


def pdf_to_png(pdf: Path, out_png: Path, dpi: int) -> tuple[int, int]:
    """Rasterise page 1 of `pdf` onto a white-background PNG."""
    from pdf2image import convert_from_path
    images = convert_from_path(str(pdf), dpi=dpi)
    if not images:
        raise RuntimeError("pdf produced no pages")
    img = images[0].convert("RGB")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png, "PNG")
    return img.size


def is_blank(img, threshold: int = 250) -> bool:
    """True when (almost) every pixel is white -> an empty/unusable plot."""
    arr = np.asarray(img.convert("L"))
    return float((arr >= threshold).mean()) > 0.999

# FIX(7): the old script died printing a single U+2717 on a cp1252 console.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # project root, i.e. the parent of code/
DEFAULT_DATASET = HERE / "benchmark_dataset.json"
DEFAULT_RESULTS = ROOT / "results"      # outputs live beside code/, not inside it
DEFAULT_WORK = ROOT / ".score_work"
DEFAULT_DPI = 150
SEED = 12345

PROMPT = """You are shown a single plot.

1. State the mathematical function or system that produces this plot, as an
   equation (for example `y = ...`, `x = ..., y = ...`, `|f(z)|`, `arg(f(z))`,
   or `dx/dt = ..., dy/dt = ...`).
2. Then give LaTeX that reproduces the plot using TikZ/pgfplots, inside a
   ```latex fenced code block. The code must compile on its own with
   \\begin{tikzpicture} ... \\end{tikzpicture}.
"""

# --------------------------------------------------------------------------- #
# Extraction                                                                #
# --------------------------------------------------------------------------- #

CATEGORY_PATTERNS: dict[str, list[str]] = {
    # `\\quad` between the two halves is extremely common in model output
    "F": [r"dx\s*/\s*dt\s*=\s*[^,;\n]+?,\s*(?:\\quad\s*|\\qquad\s*|and\s+)?"
          r"dy\s*/\s*dt\s*=\s*[^,;\n]+",
          r"\.?dot\{?x\}?\s*=.*\.?dot\{?y\}?\s*=.*"],
    "B": [r"x\s*=\s*[^,;\n]+?,\s*(?:\\quad\s*|\\qquad\s*|and\s+)?y\s*=\s*[^,;\n]+"],
    "C": [r"\|\s*[ze][^|\n]*\|", r"(?:sqrt|abs)\s*\(", r"(?:re|im)\s*\("],
    "D": [r"arg\s*\(", r"atan2\s*\(", r"angle\s*\("],
    "A": [r"(?:y|f\(\s*x\s*\)|y\(\s*x\s*\))\s*[:=]\s*([^.\n]+)"],
    "E": [r"(?:y|f\(\s*x\s*\)|y\(\s*x\s*\))\s*[:=]\s*([^.\n]+)"],
}
GENERIC_PATTERNS = CATEGORY_PATTERNS["A"] + [
    r"(?:function|equation|expression|answer)\s*(?:is|:|=)\s*([^.\n]+)",
    r"dx\s*/\s*dt\s*=.*",
    r"\|\s*[ze][^|\n]*\|",
]


def _strip_code_regions(response: str) -> str:
    """Remove fenced blocks and tikzpicture spans so that LaTeX options such as
    `ylabel=$y=$` or `ymax=1` cannot be mistaken for the answer.  FIX(11)."""
    text = re.sub(r"```.*?```", " ", response, flags=re.DOTALL)
    text = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", " ", text,
                  flags=re.DOTALL)
    text = re.sub(r"\\begin\{axis\}.*?\\end\{axis\}", " ", text, flags=re.DOTALL)
    return text


def _tidy(expr: str) -> str:
    expr = expr.strip().strip("`").strip()
    expr = expr.replace("$", "").replace("\\(", "").replace("\\)", "")
    expr = re.sub(r"\*\*", "", expr)      # markdown bold markers
    expr = re.sub(r"\\(?:,|;|:|!|quad|qquad|displaystyle)(?![A-Za-z])", " ", expr)
    expr = re.sub(r"\\(?:left|right)(?![A-Za-z])", "", expr)
    expr = expr.rstrip(".,;:").strip()
    expr = re.sub(r"\s+", " ", expr).strip()
    # a dangling operator left behind when a match was cut short: `e^{-x}**`
    expr = expr.rstrip("*+/^=").strip()
    return expr


def _normalize_derivatives(text: str) -> str:
    """Phase portraits are often answered with the state written as (x, ẋ)
    instead of (x, y):  `\\frac{dx}{dt} = \\dot x, \\frac{d\\dot x}{dt} = -x`.
    Rewrite into `dx/dt = y, dy/dt = -x`, which is the same system and what the
    grader parses.
    """
    t = text
    t = re.sub(r"\\frac\s*\{\s*d\s*\\dot\s*\{?\s*x\s*\}?\s*\}\s*\{\s*dt\s*\}", "dy/dt", t)
    t = re.sub(r"\\frac\s*\{\s*d\s*([xy])\s*\}\s*\{\s*dt\s*\}", r"d\1/dt", t)
    t = re.sub(r"\\ddot\s*\{?\s*x\s*\}?", "d2x/dt2", t)
    # `\\dot x = ...` is an equation for the first state; a bare `\\dot x` is a
    # *reference* to the second state variable, i.e. y.
    t = re.sub(r"\\dot\s*\{?\s*x\s*\}?(?=\s*=)", "dx/dt", t)
    t = re.sub(r"\\dot\s*\{?\s*y\s*\}?(?=\s*=)", "dy/dt", t)
    t = re.sub(r"\\dot\s*\{?\s*x\s*\}?", "y", t)
    t = re.sub(r"\\dot\s*\{?\s*y\s*\}?", "dy/dt", t)
    return t


def _balance_parens(cand: str, tail: str) -> str:
    """`arg((z-i)/(z+i))` is cut off by a regex at the first ')'; grow the match
    until the parentheses balance."""
    need = cand.count("(") - cand.count(")")
    if need <= 0:
        return cand
    out = cand
    for ch in tail:
        if ch == "\n":
            break
        out += ch
        if ch == "(":
            need += 1
        elif ch == ")":
            need -= 1
            if need == 0:
                break
    return out


def extract_math_expression(response: str, category: str | None = None) -> str:
    """Pull the claimed function out of prose.  Category-aware, code excluded."""
    if not response:
        return ""
    text = _strip_code_regions(response)
    # `\\,` inside a formula would otherwise cut a `[^,;]` character class dead
    # in the middle of `y = t\\,(t^2 - 1)`.
    text = re.sub(r"\\(?:,|;|:|!)(?![A-Za-z])", " ", text)
    if (category or "") == "F":
        text = _normalize_derivatives(text)
    order = (CATEGORY_PATTERNS.get(category or "", []) + GENERIC_PATTERNS)
    for pattern in order:
        m = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if m:
            cand = _balance_parens(m.group(0), text[m.end():])
            cand = _tidy(cand)
            cand = re.sub(r"^(?:the\s+)?(?:function|equation|expression|answer)"
                          r"\s*(?:is|:|=)\s*", "", cand, flags=re.IGNORECASE)
            cand = _tidy(cand)
            if len(cand) >= 2:
                return cand
    # last resort: the longest prose line that looks mathematical
    lines = [ln for ln in text.splitlines() if "=" in ln or "sqrt" in ln]
    if lines:
        return _tidy(max(lines, key=len))
    return ""


def extract_latex_code(response: str) -> str:
    """FIX(12): scan every fence and every tikz/axis span, then pick the one
    that actually contains a picture.  The old regex returned "" whenever a
    non-latex fence appeared before the latex fence."""
    if not response:
        return ""
    candidates = [m.group(1).strip()
                  for m in re.finditer(r"```[a-zA-Z]*\s*\n(.*?)```", response, re.DOTALL)]
    candidates += [m.group(0) for m in
                   re.finditer(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", response, re.DOTALL)]
    candidates += [m.group(0) for m in
                   re.finditer(r"\\begin\{axis\}.*?\\end\{axis\}", response, re.DOTALL)]
    scored = []
    for i, cand in enumerate(candidates):
        if not cand:
            continue
        rank = 0
        if "\\begin{tikzpicture}" in cand:
            rank += 4
        if "\\begin{axis}" in cand:
            rank += 3
        if "addplot" in cand:
            rank += 2
        if "\\documentclass" in cand:
            rank -= 1
        scored.append((rank, -i, cand))
    if not scored:
        return ""
    best = max(scored)[2]
    # a full document is fine, but the harness wraps fragments itself
    best = re.sub(r"^.*\\begin\{document\}", "", best, flags=re.DOTALL) if "\\begin{document}" in best else best
    best = re.sub(r"\\end\{document\}.*$", "", best, flags=re.DOTALL)
    return best.strip()


# --------------------------------------------------------------------------- #
# LaTeX: normalisation, strict compilation, rendering                        #
# --------------------------------------------------------------------------- #

def extract_from_code(response: str, category: str) -> str:
    """Some models never restate the function in prose -- they only embed it in
    their pgfplots code (`point meta={atan2(...)}`, `u={...}, v={...}`).  The
    information is there, so recover it; `math_detail` is tagged `from-code:`
    so this more generous reading can be filtered out of the headline number.
    """
    code = extract_latex_code(response) or response
    m = re.search(r"point meta\s*=\s*\{(.{0,220}?)\}", code, re.DOTALL)
    if m and category in ("C", "D"):
        expr = m.group(1).strip()
        # pgfplots wants degrees; the grader works in radians
        expr = re.sub(r"\*\s*180\s*/\s*(?:pi|\\pi)", "", expr)
        expr = re.sub(r"\*\s*180\s*/\s*pi", "", expr)
        return expr
    if category == "F":
        u = re.search(r"\bu\s*=\s*\{([^{}]*)\}", code)
        v = re.search(r"\bv\s*=\s*\{([^{}]*)\}", code)
        if u and v:
            return f"dx/dt = {u.group(1)}, dy/dt = {v.group(1)}"
    if category in ("C", "D"):
        # no point meta -- the formula may sit inline in the \addplot3 tuple
        m = re.search(r"((?:atan2|arg|angle)\s*\()", code)
        if m:
            return _balance_parens(m.group(1), code[m.end():m.end() + 220])
    return ""


def normalize_latex(code: str) -> str:
    """FIX(13): compare LaTeX modulo comments and whitespace."""
    s = re.sub(r"(?<!\\)%.*", " ", code)
    s = s.replace("\r", " ").replace("\n", " ")
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*([{}\[\],;=])\s*", r"\1", s)
    return s.strip()


def _match_braces(s: str, start: int) -> int:
    """Index just past the brace group opening at `start` (or -1)."""
    if start >= len(s) or s[start] != "{":
        return -1
    depth = 0
    for i in range(start, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    return -1


def _expand_macro_once(code: str, name: str, template: str) -> str:
    """Replace \name{a}{b} with template.format(a=..., b=...), innermost first."""
    pat = re.compile(r"\\" + name + r"\s*\{")
    for _ in range(20):
        m = pat.search(code)
        if not m:
            break
        a_end = _match_braces(code, m.end() - 1)
        if a_end < 0 or a_end >= len(code) or code[a_end] != "{":
            break
        b_end = _match_braces(code, a_end)
        if b_end < 0:
            break
        a = code[m.end():a_end - 1]
        b = code[a_end + 1:b_end - 1]
        code = code[:m.start()] + template.format(a=a, b=b) + code[b_end:]
    return code


SIMPLE_TEX = {
    r"\left": "", r"\right": "", r"\,": "", r"\;": "", r"\!": "", r"\ ": "",
    r"\cdot": "*", r"\times": "*", r"\div": "/", r"\pi": "pi", r"\mu": "mu",
    r"\theta": "theta", r"\omega": "omega", r"\alpha": "alpha", r"\beta": "beta",
    r"\ln": "log", r"\log": "log", r"\sin": "sin", r"\cos": "cos",
    r"\tan": "tan", r"\exp": "exp", r"\arctan": "atan", r"\arg": "arg",
    r"\mathrm": "", r"\dfrac": "\\frac", r"\tfrac": "\\frac",
}


def latex_to_sympy_text(expr: str) -> str:
    """FIX(9): LaTeX/Unicode -> something sympy can parse."""
    s = expr.strip()
    s = re.sub(r"(?<!\\)%.*", " ", s)
    # LaTeX spacing/sizing noise: \, \; \: \! \quad \qquad \left \right
    s = re.sub(r"\\(?:,|;|:|!|quad|qquad|displaystyle|textstyle)(?![A-Za-z])", " ", s)
    s = re.sub(r"\\(?:left|right)(?![A-Za-z])", "", s)
    s = re.sub(r"\\ ", " ", s)
    # pgfplots takes degrees, so models leak `deg(x)` into the math answer.
    # In a formula written for the grader, deg() is a no-op wrapper.
    s = re.sub(r"\\?(?:deg|rad)\s*\(([^()]*)\)", r"(\1)", s)
    s = re.sub(r"\*\*", "", s)          # markdown bold leaking into `**y = e^-x**`
    # \max -> max etc. so LOCAL_NAMES can see them
    s = re.sub(r"\\(max|min|log|ln|exp|arg|angle|atan|atan2|abs|sgn|floor|ceil)",
               r"\1", s)
    s = s.replace("$", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = _expand_macro_once(s, "frac", "(({a})/({b}))")
    s = re.sub(r"\\sqrt\s*\{", "sqrt(", s)
    s = re.sub(r"\\sqrt\s*(\w)", r"sqrt(\1)", s)
    # LaTeX function powers: cos^3(t) -> cos(t)**3, sin^2 x -> sin(x)**2
    s = re.sub(r"\b(sin|cos|tan|sec|csc|cot|sinh|cosh|tanh)\s*\^\s*(\d+)\s*\(([^()]*)\)",
               r"\1(\3)**\2", s)
    s = re.sub(r"\b(sin|cos|tan|sinh|cosh|tanh)\s*\^\s*(\d+)\s*([\w.]+)",
               r"\1(\3)**\2", s)
    for k, v in SIMPLE_TEX.items():
        s = s.replace(k, v)
    # Unicode
    s = (s.replace("\u221a", "sqrt").replace("\u00b2", "**2")
          .replace("\u00b3", "**3").replace("\u03c0", "pi")
          .replace("\u00b7", "*").replace("\u00d7", "*")
          .replace("\u2212", "-").replace("\u2013", "-")
          .replace("\u03bc", "mu").replace("\u2264", "<=").replace("\u2265", ">=")
          .replace("\u221e", "oo").replace("\u00e9", "e"))
    # |expr| -> Abs(expr)
    for _ in range(12):
        m = re.search(r"\|([^|]*)\|", s)
        if not m:
            break
        s = s[:m.start()] + "Abs(" + m.group(1) + ")" + s[m.end():]
    s = s.replace("{", "(").replace("}", ")")
    s = re.sub(r"\btext\s*\(([^)]*)\)", r"\1", s)
    return s.strip()


LOCAL_NAMES = {
    "e": sympy.E, "pi": sympy.pi, "max": sympy.Max, "min": sympy.Min,
    "abs": sympy.Abs, "arg": sympy.arg, "angle": sympy.arg, "atan2": sympy.atan2,
    "mod": sympy.Mod, "floor": sympy.floor, "ln": sympy.log, "re": sympy.re,
    "im": sympy.im, "conj": sympy.conjugate, "i": sympy.I,
}
TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)


def parse_expression(text: str) -> sympy.Expr | None:
    """Parse model or ground-truth math text.  Returns None if unparseable
    (FIX(11): unparseable is not the same as wrong)."""
    txt = latex_to_sympy_text(text)
    if not txt:
        return None
    # "y = ..." / "f(x) = ..." : keep the RHS.  Models write `y = f(x) = ...`,
    # so strip repeatedly -- one pass leaves `f(x) = ...` behind, which then
    # fails to parse and gets blamed on the model.
    for _ in range(3):
        stripped = re.sub(r"^(?:y|f\(\s*x\s*\)|g\(\s*x\s*\)|y\(\s*x\s*\))\s*[:=]\s*",
                          "", txt)
        if stripped == txt:
            break
        txt = stripped
    # trailing domain / parameter clauses
    txt = re.split(r"\s+(?:for|if|when|where)\s+", txt)[0]
    # `e^{-x} (for x >= 0)` -- keyword parenthesised with a relation after it
    txt = re.split(r"\s*[\(\[]?\s*\b(?:for|if|when|where)\b\s+[a-zA-Z]\w*\s*"
                   r"(?:[<>\u2264\u2265]=?|in|\u2208|=)", txt)[0]
    txt = re.split(r"[,;]\s*[a-zA-Z][a-zA-Z0-9]*\s*(?:\\in|∈|in)\s*[\[(].*$", txt)[0]
    txt = re.split(r"[,;]\s*[a-zA-Z][a-zA-Z0-9]*\s*=\s*[-\d.]+\s*$", txt)[0]
    try:
        expr = parse_expr(txt, local_dict=LOCAL_NAMES, transformations=TRANSFORMS,
                          evaluate=True)
    except Exception:
        # models sometimes state a general law and then the instantiated one:
        # `f(x) = 1/(s sqrt(2pi)) e^... = 1/(2 sqrt(2pi)) e^(-x^2/8)`.
        # Try each `=`-separated piece before giving up.
        expr = None
        for piece in txt.split("=")[1:][::-1]:
            try:
                expr = parse_expr(piece.strip(), local_dict=LOCAL_NAMES,
                                  transformations=TRANSFORMS, evaluate=True)
                break
            except Exception:
                continue
        if expr is None:
            return None
    if isinstance(expr, (list, tuple)):
        expr = expr[0]
    return expr if isinstance(expr, sympy.Basic) else None


def parse_pair(text: str) -> tuple[sympy.Expr, sympy.Expr] | None:
    """Parse `x = ..., y = ...` (parametric or phase-portrait form)."""
    txt = latex_to_sympy_text(text)
    m = re.search(r"x\s*=\s*(.+?)[,;]\s*y\s*=\s*(.+)$", txt, re.IGNORECASE)
    if not m:
        m = re.search(r"(?:dx\s*/\s*dt|\.?dot\{?x\}?)\s*=\s*(.+?)"
                      r"[,;]\s*(?:dy\s*/\s*dt|\.?dot\{?y\}?)\s*=\s*(.+)$",
                      txt, re.IGNORECASE)
    if not m:
        return None
    try:
        a = parse_expr(m.group(1), local_dict=LOCAL_NAMES, transformations=TRANSFORMS)
        b = parse_expr(m.group(2), local_dict=LOCAL_NAMES, transformations=TRANSFORMS)
    except Exception:
        return None
    return a, b


def plot_window(gt_latex: str) -> dict:
    """Axis ranges of the reference plot, so sampling happens where the model
    was actually shown something."""
    win = {"xmin": -5.0, "xmax": 5.0, "ymin": -5.0, "ymax": 5.0,
           "tmin": -2 * np.pi, "tmax": 2 * np.pi}
    for key in ("xmin", "xmax", "ymin", "ymax", "tmin", "tmax", "domain"):
        m = re.search(rf"{key}\s*=\s*(-?[\d.]+)(?:\s*:\s*(-?[\d.]+))?", gt_latex or "")
        if not m:
            continue
        try:
            lo = float(m.group(1))
            hi = float(m.group(2)) if m.group(2) else None
        except ValueError:
            continue
        if key == "domain":
            if hi is not None:
                win["tmin"], win["tmax"] = lo, hi
        else:
            win[key] = lo if hi is None else min(lo, hi)
            if hi is not None:
                win[key] = max(lo, hi)
    return win


# --------------------------------------------------------------------------- #
# Rendering + visual similarity                                               #
# --------------------------------------------------------------------------- #

@dataclass
class LatexEval:
    found: bool = False
    compilable: bool = False
    compilable_strict: bool = False      # compiled exactly as written
    compile_fallback: str = ""           # repair the renderer had to apply
    blank_output: bool = False
    error: str = ""
    visual_f1: float = float("nan")
    visual_mse_sim: float = float("nan")
    visual_precision: float = float("nan")
    visual_recall: float = float("nan")
    exact_match: float = 0.0
    latex_similarity: float = 0.0


def compile_ladder(latex_code: str, work: Path, timeout: int):
    """Compile as written, then retry with the cumulative repair ladder
    inlined above -- the same one the reference images in ../inputs were
    rendered with.  Without this the
    scorer would punish a model for `aspect=equal` while the reference image on
    disk was itself produced by repairing `aspect=equal`.  Which repair (if any)
    was needed is reported, so nothing is hidden.
    """
    variants: list[tuple[str, str]] = [("", latex_code)]
    current, applied = latex_code, []
    for label, predicate, rewrite in FALLBACKS:
        if predicate(current):
            current = rewrite(current)
            applied.append(label)
            variants.append(("+".join(applied), current))
    for label, candidate in variants:
        res = compile_tex(wrap_document(candidate), work, timeout=timeout)
        if res.ok:
            return res, label, len(variants) > 1 and label != ""
    return res, "", False


def _ink_bbox(mask: np.ndarray, margin: int = 6):
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    h, w = mask.shape
    return (max(0, xs.min() - margin), max(0, ys.min() - margin),
            min(w, xs.max() + margin + 1), min(h, ys.max() + margin + 1))


def _frame_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Locate the *axis box*: rows and columns that are almost entirely ink are
    the frame lines.  Cropping to that instead of the whole ink bbox matters --
    a model that writes a longer title, or whose page is 404 px tall instead of
    480, otherwise gets stretched differently and an identical curve lands out
    of register (graph_001 scored 0.48 for a pixel-equivalent plot).
    """
    h, w = mask.shape
    rows = np.where(mask.sum(axis=1) > 0.55 * w)[0]
    cols = np.where(mask.sum(axis=0) > 0.55 * h)[0]
    if len(rows) < 2 or len(cols) < 2:
        return None                      # open axis (left/bottom only)
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None
    return x0, y0, x1, y1


def _prep(img, size: int = 512, box=None) -> np.ndarray | None:
    """Grayscale -> crop (axis box if we have one, else ink bbox) -> fixed size.
    Cropping removes border and label offsets so the comparison is about the
    drawn curves."""
    from PIL import Image as _Image
    arr = np.asarray(img.convert("L")).astype(np.uint8)
    if box is None:
        box = _ink_bbox(arr < 200)
    if box is None:
        return None
    crop = _Image.fromarray(arr).crop(box)
    crop = crop.resize((size, size), _Image.BILINEAR)
    return np.asarray(crop).astype(np.float32)


def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    """Binary dilation by a disc of radius r, numpy only (no scipy)."""
    pad = r + 1
    m = np.pad(mask, pad)
    out = np.zeros_like(m, dtype=bool)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                out |= np.roll(np.roll(m, dy, axis=0), dx, axis=1)
    return out[pad:-pad, pad:-pad]


def visual_similarity(ref_png: Path, model_png: Path, tol: int = 4) -> tuple[float, ...]:
    """(ink-overlap F1, MSE similarity, precision, recall).
    FIX(4,5): float arithmetic and a metric where a blank page really does
    score 0.  Precision/recall are reported too: an empty axis scores high
    precision and near-zero recall, which F1 alone hides."""
    from PIL import Image
    ref_img, mod_img = Image.open(ref_png), Image.open(model_png)
    m_ref = np.asarray(ref_img.convert("L")) < 200
    m_mod = np.asarray(mod_img.convert("L")) < 200
    f_ref, f_mod = _frame_bbox(m_ref), _frame_bbox(m_mod)
    # both sides must have a frame, or the two crops would not be comparable
    box_ref = f_ref if (f_ref and f_mod) else None
    box_mod = f_mod if (f_ref and f_mod) else None
    a = _prep(ref_img, box=box_ref)
    b = _prep(mod_img, box=box_mod)
    if a is None or b is None:
        return float("nan"), float("nan"), float("nan"), float("nan")
    if box_ref is not None:
        # Frame-aligned: blank out the border band, i.e. the axis lines and the
        # ticks that point inwards.  Without this, `\begin{axis}\end{axis}` --
        # an empty box -- matches the reference frame perfectly and scores ~0.47.
        band = 12
        for arr in (a, b):
            arr[:, :band] = 255.0
            arr[:, -band:] = 255.0
            arr[:band, :] = 255.0
            arr[-band:, :] = 255.0
    ink_a, ink_b = a < 200, b < 200
    n_a, n_b = int(ink_a.sum()), int(ink_b.sum())
    if n_a < 50:                       # reference has nothing to match against
        return float("nan"), float("nan"), float("nan"), float("nan")
    if n_b == 0:                       # model drew nothing
        return 0.0, 0.0, 0.0, 0.0
    prec = float((ink_b & _dilate(ink_a, tol)).sum()) / n_b
    rec = float((ink_a & _dilate(ink_b, tol)).sum()) / n_a
    f1 = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    mse = float(np.mean((a - b) ** 2))                    # float, not uint8
    return round(f1, 4), round(1.0 / (1.0 + mse / 255.0), 4), round(prec, 4), round(rec, 4)


def evaluate_latex(latex_code: str, ref_png: Path | None, gt_latex: str,
                   dpi: int, work_root: Path, timeout: int) -> LatexEval:
    out = LatexEval(found=bool(latex_code))
    norm_model, norm_ref = normalize_latex(latex_code or ""), normalize_latex(gt_latex or "")
    if norm_model and norm_ref:
        out.exact_match = 1.0 if norm_model == norm_ref else 0.0
        out.latex_similarity = round(SequenceMatcher(None, norm_model, norm_ref).ratio(), 4)
    if not latex_code:
        return out

    work = work_root
    work.mkdir(parents=True, exist_ok=True)
    res, fallback, _fixed = compile_ladder(latex_code, work, timeout)
    out.compile_fallback = fallback
    out.compilable_strict = res.ok and fallback == ""
    if not res.ok:
        detail = res.error or "compile failed"
        tail = " / ".join(l.strip() for l in (res.log_tail or "").splitlines() if l.strip())
        if tail:
            detail = f"{detail}: {tail}"      # the CSV should say *why*, not just exit 1
        out.error = detail[:220]
        return out
    try:
        png = work / "model.png"
        pdf_to_png(res.pdf, png, dpi)
    except Exception as exc:                       # rasteriser problems
        out.error = f"rasterise failed: {exc}"[:200]
        return out
    from PIL import Image
    img = Image.open(png)
    if is_blank(img):
        out.blank_output = True
        out.error = "compiled but the page is blank"
        return out
    out.compilable = True
    if ref_png and ref_png.exists():
        try:
            (out.visual_f1, out.visual_mse_sim,
             out.visual_precision, out.visual_recall) = visual_similarity(ref_png, png)
        except Exception as exc:
            out.error = f"visual compare failed: {exc}"[:200]
    return out


# --------------------------------------------------------------------------- #
# Math grading (numerical, category aware)                                    #
# --------------------------------------------------------------------------- #

@dataclass
class MathEval:
    verdict: str = "unscorable"          # correct | incorrect | unscorable
    score: float = float("nan")
    agreement: float = float("nan")
    detail: str = ""


X, Y, T, Z = (sympy.Symbol(s) for s in "xytz")
MAIN_SYMS = {X, Y, T, Z}
CONST_GRID = (0.5, 1.0, 1.5, 2.0, 3.0, -1.0, -0.5)
N_SAMPLES = 400


def _extra_syms(*exprs) -> list[sympy.Symbol]:
    out: set[sympy.Symbol] = set()
    for e in exprs:
        if e is not None:
            out |= {s for s in e.free_symbols if s not in MAIN_SYMS}
    return sorted(out, key=str)


def _num(fn, *args):
    """Evaluate a lambdified expression, never raising, always full-shaped."""
    try:
        vals = np.asarray(fn(*args), dtype=float)
    except Exception:
        try:
            vals = np.asarray([fn(*[a[i] for a in args]) for i in range(len(args[0]))], dtype=float)
        except Exception:
            return np.full(np.shape(args[0]), np.nan, dtype=float)
    return np.broadcast_to(vals, np.shape(args[0])).astype(float) if vals.ndim == 0 else vals


def _agree_1d(pred, gt, win) -> tuple[float, int]:
    xs = np.linspace(win["xmin"], win["xmax"], N_SAMPLES)
    f_p = sympy.lambdify(X, pred, "numpy")
    f_g = sympy.lambdify(X, gt, "numpy")
    p, g = _num(f_p, xs), _num(f_g, xs)
    clip = max(abs(win["ymin"]), abs(win["ymax"])) * 50
    ok = np.isfinite(p) & np.isfinite(g) & (np.abs(g) < clip)
    if ok.sum() < 25:
        return float("nan"), int(ok.sum())
    close = np.abs(p - g) <= 1e-6 + 1e-4 * np.maximum(1.0, np.abs(g))
    return float(close[ok].mean()), int(ok.sum())


def _complexify(expr, real_sym=X, imag_sym=Y):
    return expr.subs(Z, real_sym + sympy.I * imag_sym)


def _agree_cplx(pred, gt, win, project):
    """Sample a complex-valued quantity over the plotting window.
    Returns (pred_values, gt_values, n_valid) or (nan, 0)."""
    xs = np.linspace(win["xmin"], win["xmax"], 60)
    ys = np.linspace(win["ymin"], win["ymax"], 60)
    gx, gy = np.meshgrid(xs, ys)
    vals = []
    for expr in (pred, gt):
        f = sympy.lambdify((X, Y), project(expr), "numpy")
        try:
            v = np.asarray(f(gx, gy), dtype=float)
        except Exception:
            return float("nan"), 0
        vals.append(np.broadcast_to(v, gx.shape).astype(float))
    p, g = vals
    ok = np.isfinite(p) & np.isfinite(g)
    if ok.sum() < 100:
        return float("nan"), 0
    return p, g, int(ok.sum())


def _fit_constants(exprs, score_fn, max_params: int = 2):
    """Unknown parameters (a, A, k, n, mu) are swept over a small grid and the
    best alignment wins -- the plot fixes their value, the notation does not.
    Returns (best_agreement, description)."""
    syms = _extra_syms(*exprs)[:max_params]
    best = (float("nan"), "")

    def rec(subs, i):
        nonlocal best
        if i >= len(syms):
            a = score_fn(subs)
            if a is not None and not np.isnan(a) and (np.isnan(best[0]) or a > best[0]):
                best = (float(a), ",".join(f"{s}={v:g}" for s, v in subs))
            return
        for v in CONST_GRID:
            rec(subs + [(syms[i], v)], i + 1)

    if not syms:
        a = score_fn([])
        return (float(a) if a is not None else float("nan")), ""
    rec([], 0)
    return best


def grade_single_var(pred_text: str, gt_text: str, win: dict) -> MathEval:
    pred, gt = parse_expression(pred_text), parse_expression(gt_text)
    if pred is None or gt is None:
        return MathEval(detail="could not parse " + ("prediction" if pred is None else "ground truth"))

    def score(subs):
        p, g = pred, gt
        for s, v in subs:
            p, g = p.subs(s, v), g.subs(s, v)
        return _agree_1d(p, g, win)[0]

    ag, fitted = _fit_constants((pred, gt), score)
    if np.isnan(ag):
        return MathEval(detail="no comparable samples in the plotting window")
    ok = ag >= 0.95
    return MathEval("correct" if ok else "incorrect", 1.0 if ok else 0.0,
                    round(ag, 4), fitted)


def _is_complex_valued(expr, win) -> bool:
    """Probe a few points: does the expression still return complex numbers?"""
    try:
        f = sympy.lambdify((X, Y), expr, "numpy")
    except Exception:
        return False
    probes = [(0.37, 0.81), (-1.23, 0.44), (1.7, -0.9),
              (win["xmin"] + 0.1, win["ymin"] + 0.1), (win["xmax"] - 0.1, 0.31)]
    for px, py in probes:
        try:
            v = complex(np.asarray(f(px, py)).item())
        except Exception:
            continue
        if abs(v.imag) > 1e-9 * max(1.0, abs(v.real)):
            return True
    return False


def _project(expr, want: str, win) -> sympy.Expr:
    """Categories C and D plot a *real* quantity: a modulus or a phase.  Wrap
    only when the expression is still complex-valued -- wrapping `arg(z)` in a
    second arg() collapses it to {0, pi} and then almost anything matches.
    """
    e = _complexify(expr)
    if _is_complex_valued(e, win):
        return sympy.Abs(e) if want == "abs" else sympy.arg(e)
    return e


def grade_complex(pred_text: str, gt_text: str, win: dict, phase: bool) -> MathEval:
    pred, gt = parse_expression(pred_text), parse_expression(gt_text)
    if pred is None or gt is None:
        return MathEval(detail="could not parse prediction")
    want = "arg" if phase else "abs"

    def score(subs):
        p, g = pred, gt
        for s, v in subs:
            p, g = p.subs(s, v), g.subs(s, v)
        res = _agree_cplx(_project(p, want, win), _project(g, want, win), win,
                          lambda e: e)
        if not isinstance(res, tuple) or len(res) == 2:
            return float("nan")
        p_v, g_v, n = res
        if phase:
            diff = np.cos(p_v - g_v)           # arg is only defined mod 2*pi
            ok = np.isfinite(diff)
            return float((diff[ok] > 0.9999).mean()) if ok.sum() > 100 else float("nan")
        big = np.abs(g_v) > 1e-9
        close = np.abs(p_v - g_v) <= 1e-6 + 1e-4 * np.maximum(1.0, np.abs(g_v))
        return float(close[big].mean()) if big.sum() > 100 else float("nan")

    ag, fitted = _fit_constants((pred, gt), score)
    if np.isnan(ag):
        return MathEval(detail="no comparable samples in the plotting window")
    ok = ag >= 0.95
    return MathEval("correct" if ok else "incorrect", 1.0 if ok else 0.0, round(ag, 4), fitted)


def _rasterise_curve(xs: np.ndarray, ys: np.ndarray, size: int = 512) -> np.ndarray | None:
    ok = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[ok], ys[ok]
    if len(xs) < 20:
        return None
    lo = np.minimum(xs.min(), ys.min())
    hi = np.maximum(xs.max(), ys.max())
    if hi - lo < 1e-9:
        return None
    u = (xs - lo) / (hi - lo) * (size - 21) + 10      # normalise both axes the
    v = (ys - lo) / (hi - lo) * (size - 21) + 10      # same way: shape, not a
    grid = np.zeros((size, size), dtype=bool)         # scale-dependent match
    for a, b in zip(u.astype(int), v.astype(int)):
        grid[a, b] = True
    return grid


def grade_parametric(pred_text: str, gt_text: str, win: dict) -> MathEval:
    pred, gt = parse_pair(pred_text), parse_pair(gt_text)
    if pred is None or gt is None:
        return MathEval(detail="expected `x = ..., y = ...`")
    ts = np.linspace(win["tmin"], win["tmax"], 2000)

    def curve(pair):
        px, py = pair
        t = T if T in px.free_symbols | py.free_symbols else sympy.Symbol("t")
        px, py = px.subs(t, T), py.subs(t, T)
        fx, fy = sympy.lambdify(T, px, "numpy"), sympy.lambdify(T, py, "numpy")
        return _num(fx, ts), _num(fy, ts)

    def score(subs):
        p, g = pred, gt
        for s, v in subs:
            p = (p[0].subs(s, v), p[1].subs(s, v))
            g = (g[0].subs(s, v), g[1].subs(s, v))
        pxs, pys = curve(p)
        gxs, gys = curve(g)
        gp, gg = _rasterise_curve(pxs, pys), _rasterise_curve(gxs, gys)
        if gp is None or gg is None or gg.sum() < 50:
            return float("nan")
        prec = (gp & _dilate(gg, 4)).sum() / max(gp.sum(), 1)
        rec = (gg & _dilate(gp, 4)).sum() / gg.sum()
        return 0.0 if prec + rec == 0 else float(2 * prec * rec / (prec + rec))

    ag, fitted = _fit_constants((pred[0], pred[1], gt[0], gt[1]), score)
    if np.isnan(ag):
        return MathEval(detail="curves could not be compared")
    ok = ag >= 0.95
    return MathEval("correct" if ok else "incorrect", 1.0 if ok else 0.0, round(ag, 4),
                    (fitted + " reparametrisation-invariant point-set match").strip())


def grade_phase(pred_text: str, gt_text: str, win: dict) -> MathEval:
    pred, gt = parse_pair(pred_text), parse_pair(gt_text)
    if pred is None or gt is None:
        return MathEval(detail="expected `dx/dt = ..., dy/dt = ...`")
    xs = np.linspace(win["xmin"], win["xmax"], 40)
    ys = np.linspace(win["ymin"], win["ymax"], 40)
    gx, gy = np.meshgrid(xs, ys)

    def score(subs):
        p, g = pred, gt
        for s, v in subs:
            p, g = (p[0].subs(s, v), p[1].subs(s, v)), (g[0].subs(s, v), g[1].subs(s, v))
        vals = []
        for pair in (p, g):
            try:
                fx, fy = (sympy.lambdify((X, Y), c, "numpy") for c in pair)
                vals.append((np.broadcast_to(fx(gx, gy), gx.shape).astype(float),
                             np.broadcast_to(fy(gx, gy), gx.shape).astype(float)))
            except Exception:
                return float("nan")
        (pa, pb), (ga, gb) = vals
        na = np.hypot(pa, pb)
        nb = np.hypot(ga, gb)
        ok = np.isfinite(na) & np.isfinite(nb) & (na > 1e-9) & (nb > 1e-9)
        if ok.sum() < 100:
            return float("nan")
        # a direction field is unchanged by a positive scalar multiple, so the
        # angle between the two fields is the whole story
        cos = (pa * ga + pb * gb)[ok] / (na[ok] * nb[ok])
        return float(cos.mean())

    ag, fitted = _fit_constants((pred[0], pred[1], gt[0], gt[1]), score)
    if np.isnan(ag):
        return MathEval(detail="vector fields could not be compared")
    ok = ag >= 0.995
    return MathEval("correct" if ok else "incorrect", 1.0 if ok else 0.0, round(ag, 4), fitted)


def grade_math(pred_text: str, gt_text: str, category: str, win: dict) -> MathEval:
    if not pred_text:
        return MathEval(detail="no expression found in the response")
    try:
        if category == "B":
            return grade_parametric(pred_text, gt_text, win)
        if category == "C":
            return grade_complex(pred_text, gt_text, win, phase=False)
        if category == "D":
            return grade_complex(pred_text, gt_text, win, phase=True)
        if category == "F":
            return grade_phase(pred_text, gt_text, win)
        return grade_single_var(pred_text, gt_text, win)
    except Exception as exc:                       # a scorer bug is not a wrong answer
        return MathEval(detail=f"scorer error: {type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- #
# Per-sample evaluation                                                       #
# --------------------------------------------------------------------------- #

ROW_KEYS = ["id", "category", "difficulty", "model", "math_verdict", "math_score",
            "math_agreement", "predicted_expression", "math_detail",
            "latex_found", "compilable", "compilable_strict", "compile_fallback",
            "blank_output", "visual_f1", "visual_precision", "visual_recall",
            "visual_mse_sim", "exact_match",
            "latex_similarity", "compile_error", "composite_score",
            "model_error", "scorer_error", "latency_s"]


def empty_row(sample: dict, model_name: str) -> dict:
    """FIX(17): every row carries the full schema, so one failure cannot
    KeyError the summary or leave a ragged DataFrame."""
    row = {k: None for k in ROW_KEYS}
    row.update({
        "id": sample["id"],
        "category": sample.get("metadata", {}).get("category", "?"),
        "difficulty": sample.get("metadata", {}).get("difficulty", "?"),
        "model": model_name,
        "math_verdict": "unscorable",
        "math_score": float("nan"),
        "math_agreement": float("nan"),
        "visual_f1": float("nan"),
        "visual_mse_sim": float("nan"),
        "composite_score": float("nan"),
    })
    return row


def composite(parts: dict[str, float], weights: dict[str, float]) -> float:
    """Weighted mean over the components that could actually be scored."""
    num = den = 0.0
    for key, weight in weights.items():
        val = parts.get(key, float("nan"))
        if val is None or (isinstance(val, float) and np.isnan(val)):
            continue
        num += weight * float(val)
        den += weight
    return num / den if den > 0 else float("nan")


def evaluate_sample(sample: dict, model_fn, model_name: str, weights: dict,
                    args) -> dict:
    row = empty_row(sample, model_name)
    gt_function = sample.get("ground_truth_function", "")
    gt_latex = sample.get("ground_truth_latex", "")
    category = sample.get("metadata", {}).get("category", "A")
    image = (args.inputs_dir / Path(sample["input_path"]).name)
    win = plot_window(gt_latex)
    t0 = time.time()

    # ---- model call, wrapped on its own (FIX 18) --------------------------
    try:
        response = call_model(model_fn, image, PROMPT, sample)
        if response is None:
            raise TypeError("model_fn returned None")
        response = str(response)
    except Exception as exc:
        row["model_error"] = f"{type(exc).__name__}: {exc}"[:300]
        row["latency_s"] = round(time.time() - t0, 2)
        return row

    work = args.work_dir / sample["id"]
    try:
        if args.save_responses:
            row["_response"] = response
        # ---- part 1: the function -----------------------------------------
        pred = extract_math_expression(response, category)
        from_code = False
        if not pred:
            pred = extract_from_code(response, category)
            from_code = bool(pred)
        row["predicted_expression"] = pred[:200]
        math_eval = grade_math(pred, gt_function, category, win)
        if from_code and math_eval.verdict != "unscorable":
            math_eval.detail = "from-code: " + math_eval.detail
        row["math_verdict"] = math_eval.verdict
        row["math_score"] = math_eval.score
        row["math_agreement"] = math_eval.agreement
        row["math_detail"] = math_eval.detail[:160]
        # ---- part 2: the LaTeX --------------------------------------------
        latex_code = extract_latex_code(response)
        latex_eval = evaluate_latex(latex_code, image if image.exists() else None,
                                   gt_latex, args.dpi, work, args.timeout)
        row.update({
            "latex_found": latex_eval.found,
            "compilable": latex_eval.compilable,
            "compilable_strict": latex_eval.compilable_strict,
            "compile_fallback": latex_eval.compile_fallback,
            "blank_output": latex_eval.blank_output,
            "visual_f1": latex_eval.visual_f1,
            "visual_precision": latex_eval.visual_precision,
            "visual_recall": latex_eval.visual_recall,
            "visual_mse_sim": latex_eval.visual_mse_sim,
            "exact_match": latex_eval.exact_match,
            "latex_similarity": latex_eval.latex_similarity,
            "compile_error": latex_eval.error,
        })
        row["composite_score"] = round(composite({
            "math": math_eval.score,
            "compilable": 1.0 if latex_eval.compilable else 0.0,
            "visual": latex_eval.visual_f1,
            "exact": latex_eval.exact_match,
        }, weights), 4)
    except Exception as exc:                       # never charged to the model
        row["scorer_error"] = f"{type(exc).__name__}: {exc}"[:300]
    finally:
        row["latency_s"] = round(time.time() - t0, 2)
        if not args.keep_work:
            shutil.rmtree(work, ignore_errors=True)
    return row


# --------------------------------------------------------------------------- #
# Model loading                                                               #
# --------------------------------------------------------------------------- #

def call_model(fn, image_path: Path, prompt: str, sample: dict):
    """Accept model_fn(path), model_fn(path, prompt) or model_fn(path, prompt, sample)."""
    sig = inspect.signature(fn)
    n = len([p for p in sig.parameters.values()
             if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)])
    if any(p.kind == p.VAR_POSITIONAL for p in sig.parameters.values()):
        n = 3
    a = [str(image_path), prompt, sample][:max(1, min(3, n))]
    return fn(*a)


def load_model_fn(spec: str):
    """`pkg.mod:callable` or `/path/to/file.py:callable` -> (callable, module).

    The module comes back too because adapters may expose a `preflight()` hook
    (see llama_server.py), which is worth calling once instead of failing on
    all 50 samples.
    """
    if ":" not in spec:
        raise SystemExit("--model-fn must look like 'package.module:callable' "
                         "or '/path/to/file.py:callable'")
    mod_part, attr = spec.rsplit(":", 1)
    path = Path(mod_part)
    if path.suffix == ".py" and path.exists():
        module_spec = importlib.util.spec_from_file_location("_model_fn", path)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(mod_part)
    if not hasattr(module, attr):
        raise SystemExit(f"{mod_part} has no attribute '{attr}'")
    return getattr(module, attr), module


def resolve_model_fn(args):
    """Pick the model under test; returns (callable, module or None)."""
    if args.self_test:
        return SELF_TEST_MODELS[args.model], None
    if args.oracle:
        return oracle_model, None
    if args.model_fn:
        return load_model_fn(args.model_fn)
    raise SystemExit("give --model-fn pkg.mod:callable, or --oracle, or --self-test")


def run_preflight(module) -> None:
    """Call the adapter's optional preflight() once, before any sample runs."""
    pre = getattr(module, "preflight", None)
    if not callable(pre):
        return
    try:
        info = pre()
    except Exception as exc:
        raise SystemExit(f"adapter preflight failed -- nothing was scored\n{exc}")
    if isinstance(info, dict) and info:
        bits = [f"{k}={info[k]}" for k in ("model", "url", "n_ctx", "vision")
                if info.get(k) is not None]
        print("adapter ready: " + ("  ".join(str(b) for b in bits) if bits
                                   else json.dumps(info)))


# Built-in pseudo-models: they exist to validate the scorer itself.

def oracle_model(image_path: str, prompt: str, sample: dict) -> str:
    return (f"The function is {sample['ground_truth_function']}\n\n"
            f"```latex\n{sample['ground_truth_latex']}\n```\n")


def blank_model(image_path: str, prompt: str, sample: dict) -> str:
    return "I cannot tell what this plot shows."


def adversarial_model(image_path: str, prompt: str, sample: dict) -> str:
    """The reply the old scorer paid 0.3 for: an empty axis that 'compiles'
    plus a function that string-matches its way to full marks."""
    return ("The function is y = sin(y)\n\n"
            "```latex\n\\begin{tikzpicture}\\begin{axis}\\end{axis}\\end{tikzpicture}\n```\n")


SELF_TEST_MODELS = {"oracle": oracle_model, "blank": blank_model,
                    "adversarial": adversarial_model}


# --------------------------------------------------------------------------- #
# Run + report                                                                #
# --------------------------------------------------------------------------- #

def parse_weights(text: str) -> dict[str, float]:
    weights = {"math": 0.4, "compilable": 0.15, "visual": 0.35, "exact": 0.1}
    if text:
        weights = {}
        for item in text.split(","):
            key, _, val = item.partition("=")
            key = key.strip()
            if key not in ("math", "compilable", "visual", "exact"):
                raise SystemExit(f"unknown weight '{key}' "
                                 "(use math, compilable, visual, exact)")
            weights[key] = float(val)
        total = sum(weights.values())
        if total <= 0:
            raise SystemExit("weights must sum to more than zero")
        weights = {k: v / total for k, v in weights.items()}   # FIX(14)
    return weights


def _f(value, spec: str = "{:.4f}", na: str = "   -  ") -> str:
    """nan-safe formatting: an all-error run must not print `nan%` everywhere."""
    try:
        if value is None or np.isnan(value):
            return na
    except (TypeError, ValueError):
        return na
    return spec.format(value)


def report(df: pd.DataFrame, model_name: str, weights: dict) -> None:
    print("\n" + "=" * 78)
    print(f"BENCHMARK RESULTS  model={model_name}")
    print("=" * 78)
    n = len(df)
    scorable = df["math_verdict"] != "unscorable"
    print(f"samples: {n}   model errors: {df['model_error'].notna().sum()}"
          f"   scorer errors: {df['scorer_error'].notna().sum()}")
    print(f"composite score        {_f(df['composite_score'].mean()):>8}   "
          f"(weights {weights})")
    print(f"math correct           {df['math_score'].sum():>8.1f} / {int(scorable.sum())}"
          f" scorable   ({_f(df['math_score'].mean())} over scorable, "
          f"coverage {scorable.mean():.0%})")
    print(f"  verdicts             {dict(df['math_verdict'].value_counts())}")
    print(f"latex found / compilable   {int(df['latex_found'].fillna(False).sum())}"
          f" / {int(df['compilable'].fillna(False).sum())}  "
          f"(compile rate {_f(df['compilable'].mean(), '{:.0%}')}, "
          f"{int(df['compilable_strict'].fillna(False).sum())} as written)")
    print(f"blank compiled output  {int(df['blank_output'].fillna(False).sum()):>8}")
    print(f"visual F1 (ink overlap)    {_f(df['visual_f1'].mean()):>8}   "
          f"(precision {_f(df['visual_precision'].mean(), '{:.3f}')} / "
          f"recall {_f(df['visual_recall'].mean(), '{:.3f}')}; "
          f"old MSE metric would say {_f(df['visual_mse_sim'].mean(), '{:.4f}')})")
    print(f"exact LaTeX matches    {int(df['exact_match'].fillna(0).sum()):>8} / {n}")

    print("\nby category")
    print(f"  {'cat':<4}{'n':>4}{'composite':>11}{'math':>8}{'cov':>6}"
          f"{'compile':>9}{'visual':>8}{'exact':>7}")
    for cat, g in df.groupby("category", sort=True):
        cov = (g["math_verdict"] != "unscorable").mean()
        print(f"  {str(cat):<4}{len(g):>4}{_f(g['composite_score'].mean()):>11}"
              f"{_f(g['math_score'].mean(), '{:.3f}'):>8}{cov:>6.0%}"
              f"{_f(g['compilable'].mean(), '{:.0%}'):>9}"
              f"{_f(g['visual_f1'].mean(), '{:.3f}'):>8}"
              f"{int(g['exact_match'].fillna(0).sum()):>7}")

    model_errs = df[df["model_error"].fillna("") != ""]
    if len(model_errs):
        print(f"\nmodel errors ({len(model_errs)}): first few")
        for _, r in model_errs.head(5).iterrows():
            print(f"  {r['id']}: {r['model_error']}")
    scorer_errs = df[df["scorer_error"].fillna("") != ""]
    if len(scorer_errs):
        print(f"\nSCORER errors ({len(scorer_errs)}) -- not the model's fault:")
        for _, r in scorer_errs.head(5).iterrows():
            print(f"  {r['id']}: {r['scorer_error']}")

    bad = df[(df["math_verdict"] == "unscorable") & (df["model_error"].isna())]
    if len(bad):
        print(f"\nunscorable math ({len(bad)}): first few reasons")
        for _, r in bad.head(5).iterrows():
            print(f"  {r['id']}: {r['math_detail']} | predicted={r['predicted_expression']!r}")
    errs = df[df["compile_error"].fillna("") != ""]
    if len(errs):
        print(f"\ncompile/visual problems ({len(errs)}): first few")
        for _, r in errs.head(5).iterrows():
            print(f"  {r['id']}: {r['compile_error']}")


def run(args) -> pd.DataFrame:
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    if args.category:
        dataset = [s for s in dataset if s.get("metadata", {}).get("category") in args.category]
    if args.ids:
        wanted = set(args.ids)
        dataset = [s for s in dataset if s["id"] in wanted]
    if args.limit:
        dataset = dataset[:args.limit]
    if not dataset:
        raise SystemExit("no samples selected")

    weights = parse_weights(args.weights)
    model_fn, module = resolve_model_fn(args)
    run_preflight(module)

    cache = {}
    if args.resume and Path(args.resume).exists():
        for line in Path(args.resume).read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                cache[rec["id"]] = (rec["response"], rec.get("latency_s"))
            except Exception:
                continue
        print(f"resuming: {len(cache)} cached responses from {args.resume}")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    rows, responses = [], []
    for i, sample in enumerate(dataset, 1):
        print(f"[{i:>3}/{len(dataset)}] {sample['id']} ... ", end="", flush=True)
        if sample["id"] in cache:
            cached, cached_latency = cache[sample["id"]]
            row = evaluate_sample(sample, lambda _p, _q, _s, _r=cached: _r,
                                  args.model, weights, args)
            # a cached reply has no model latency of its own; do not let the
            # ~5s it took to *score* masquerade as the model's response time
            row["latency_s"] = cached_latency
        else:
            row = evaluate_sample(sample, model_fn, args.model, weights, args)
            if "_response" in row:
                responses.append({"id": sample["id"], "model": args.model,
                                  "latency_s": row.get("latency_s"),
                                  "response": row.pop("_response")})
        vis = row["visual_f1"]
        vis = float("nan") if vis is None else vis
        print(f"{row['math_verdict']:<11} comp={str(row['compilable']):<5} "
              f"vis={vis:.3f} score={row['composite_score']}")
        rows.append(row)

    df = pd.DataFrame([{k: r.get(k) for k in ROW_KEYS} for r in rows])
    for col in ("latex_found", "compilable", "compilable_strict", "blank_output"):
        df[col] = pd.to_numeric(df[col], errors="coerce")   # bool -> 0/1/NaN
    stamp = time.strftime("%Y%m%d_%H%M%S")
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", args.model)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / f"results_{safe}_{stamp}.csv"
    df.to_csv(csv_path, index=False)
    if responses:
        (args.out_dir / f"responses_{safe}_{stamp}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in responses), encoding="utf-8")
    report(df, args.model, weights)
    summary = {
        "model": args.model,
        "dataset": str(args.dataset),
        "n_samples": int(len(df)),
        "weights": weights,
        "composite_mean": float(df["composite_score"].mean()),
        "math_mean_over_scorable": float(df["math_score"].mean()),
        "math_coverage": float((df["math_verdict"] != "unscorable").mean()),
        "compile_rate": float(df["compilable"].mean()),
        "visual_f1_mean": float(df["visual_f1"].mean()),
        "exact_matches": int(df["exact_match"].fillna(0).sum()),
        "by_category": {str(c): float(g["composite_score"].mean())
                        for c, g in df.groupby("category", sort=True)},
        "csv": str(csv_path),
    }
    (args.out_dir / f"summary_{safe}_{stamp}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nresults : {csv_path}")
    print(f"summary : {args.out_dir / f'summary_{safe}_{stamp}.json'}")
    return df


def ping(args) -> int:
    """One image, the real prompt, the raw reply -- and nothing written to
    results/.  This is how you find out in 10 seconds that an adapter is
    broken, instead of 40 minutes and 50 model_errors later."""
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    if args.ids:
        dataset = [s for s in dataset if s["id"] in set(args.ids)]
    if not dataset:
        raise SystemExit("no samples selected")
    sample = dataset[0]
    category = sample.get("metadata", {}).get("category", "A")
    image = args.inputs_dir / Path(sample["input_path"]).name

    model_fn, module = resolve_model_fn(args)
    run_preflight(module)
    print(f"model   : {args.model}")
    print(f"sample  : {sample['id']} (category {category})")
    print(f"image   : {image}")
    print(f"truth   : {sample.get('ground_truth_function', '')}")
    t0 = time.time()
    try:
        response = str(call_model(model_fn, image, PROMPT, sample))
    except Exception as exc:
        print(f"FAILED  : {type(exc).__name__}: {exc}")
        return 1
    print(f"latency : {time.time() - t0:.1f}s, {len(response)} chars\n")
    print(response)
    print("\n--- what the scorer would read ---")
    print(f"expression : {extract_math_expression(response, category)!r}")
    latex = extract_latex_code(response)
    has_tikz = "begin{tikzpicture}" in latex or "begin{axis}" in latex
    print(f"latex      : {len(latex)} chars, "
          f"{'tikzpicture found' if has_tikz else 'NO tikzpicture'}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--inputs", type=Path, default=None,
                    help="directory of input images (default: <dataset>/../inputs)")
    ap.add_argument("--model", default="oracle", help="model name; goes into the CSV filename")
    ap.add_argument("--model-fn", help="'pkg.mod:callable' or 'file.py:callable'")
    ap.add_argument("--oracle", action="store_true",
                    help="feed the ground truth back in (scorer self-check, expect ~1.0)")
    ap.add_argument("--self-test", action="store_true",
                    help="run oracle, blank and adversarial pseudo-models")
    ap.add_argument("--weights", default="",
                    help="e.g. 'math=0.4,compilable=0.15,visual=0.35,exact=0.1'")
    ap.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    ap.add_argument("--timeout", type=int, default=90, help="pdflatex timeout (s)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS,
                    help="where CSV/JSON/JSONL go (default: <project root>/results)")
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK,
                    help="scratch for compiled PDFs/PNGs (default: <project root>/.score_work)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--category", nargs="*")
    ap.add_argument("--resume", help="reuse responses from a previous responses_*.jsonl")
    ap.add_argument("--ping", action="store_true",
                    help="send one image and print the raw reply; writes nothing")
    ap.add_argument("--beam", action="store_true",
                    help="run benchmark against Beam API model; sets --model-fn beam_model_fn:beam "
                         "and --model beam")
    ap.add_argument("--nail", action="store_true",
                    help="run benchmark against the local Nail-Qwen3.6 server at "
                         "127.0.0.1:9931; sets --model-fn nail_server:nail, --model "
                         "nail_qwen3.6_iq4xs and a dedicated --out-dir")
    ap.add_argument("--save-responses", action="store_true", default=True)
    ap.add_argument("--keep-work", action="store_true",
                    help="keep rendered PDFs/PNGs for inspection")
    args = ap.parse_args(argv)

    args.inputs_dir = args.inputs or (args.dataset.resolve().parent.parent / "inputs")
    if not args.dataset.exists():
        raise SystemExit(f"dataset not found: {args.dataset}")
    if not args.inputs_dir.exists():
        raise SystemExit(f"inputs directory not found: {args.inputs_dir}")

    # --beam convenience flag: sets model-fn and model name
    if args.beam:
        if args.model_fn and args.model_fn != "beam_model_fn:beam":
            raise SystemExit("--beam and --model-fn are mutually exclusive")
        if not args.model or args.model == "oracle":
            args.model = "beam"
        args.model_fn = "beam_model_fn:beam"

    # --nail convenience flag: local Nail-Qwen3.6 server (127.0.0.1:9931).
    # Results go to their own folder so they can never overwrite the runs
    # already in results/.
    if args.nail:
        if args.model_fn and args.model_fn != "nail_server:nail":
            raise SystemExit("--nail and --model-fn are mutually exclusive")
        if args.beam:
            raise SystemExit("--nail and --beam are mutually exclusive")
        if not args.model or args.model == "oracle":
            args.model = "nail_qwen3.6_iq4xs"
        args.model_fn = "nail_server:nail"
        if args.out_dir == DEFAULT_RESULTS:
            args.out_dir = DEFAULT_RESULTS / "nail_qwen3.6_iq4xs"

    if args.ping:
        return ping(args)
    if args.self_test:
        for name in SELF_TEST_MODELS:
            print(f"\n{'#' * 78}\n# self-test: {name}\n{'#' * 78}")
            args.model, args.model_fn, args.oracle, args.resume = name, None, False, None
            run(args)
        return 0
    return 0 if run(args) is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
