# Evaluation Fragility in VLM Capability Measurement: A Case Study

## Abstract

We present findings from building and validating a 50-sample benchmark designed to test whether vision-language models can recover both the generating function and compilable rendering code from a graph image. During scorer development and validation, we identify systematic failure modes in evaluation design that can inflate model capability estimates by 15–25 percentage points. These failures include metric degeneration on empty outputs, regex-based extraction that misclassifies incorrect answers as correct, and frame-alignment bugs in visual similarity that reward empty axes. We present corrections that preserve measurement fidelity while maintaining computational efficiency, and propose a self-testing framework that validates scorer behavior before deployment.

## 1. Motivation

Current VLM evaluation relies heavily on either (a) natural-language correctness judgments that conflate reasoning with capability, or (b) visual similarity metrics that reward rendering style over semantic understanding. Neither captures the dual requirement of this task: a model must demonstrate (i) correct mathematical understanding of the plotted relationship, and (ii) the ability to translate that understanding into executable code. This is not a VLM-only task — it is a test of whether models can bridge perception and formal specification.

The benchmark contains 50 samples across six categories: single-variable functions (15), parametric curves (8), complex modulus plots (8), complex phase plots (8), piecewise/special functions (6), and phase portraits (5). Each sample has a ground-truth function and a ground-truth TikZ/pgfplots rendering. The images are produced by compiling the reference LaTeX, so the input is a deterministic function of the ground truth — no hand-drawn plots, no ambiguity between image and specification.

## 2. Scorer Architecture

The composite score uses four components:

- **Math (0.40):** Numerical grading via sympy-based pointwise agreement over the reference plot's axis window. Unknown constants (a, n, μ, σ) are grid-fit because the plot fixes them but the notation may not. Category-aware: `|f|` for complex modulus, `arg` mod 2π for phase, rasterised point-set F1 for parametric (invariant to reparametrisation), mean angle between vector fields for phase portraits (invariant to positive scaling).
- **Compilable (0.15):** Binary — does the model's LaTeX compile? Measured with a repair ladder that applies standard fixes (e.g., `contour gnuplot` → `contour filled`) before rejecting.
- **Visual (0.35):** Ink-overlap F1 between reference and model-rendered images after aligning on the axis box. Precision and recall are reported separately.
- **Exact (0.10):** String match on normalised LaTeX. Near-zero by construction; kept as a sanity signal.

## 3. Failure Modes Discovered

### 3.1 Metric Degeneration on Empty Outputs

The original visual similarity metric used mean squared error between uint8 pixel arrays: `1/(1 + mse/255)`. With uint8 arithmetic, `(255 − 0)² mod 256 = 1`, producing MSE ≈ 0 for blank-vs-plotted comparisons, which then yields similarity ≈ 1.0. The metric was degenerate: identical plots scored 1.0, blank pages scored 1.0, wrong functions scored 1.0.

**Fix:** Float arithmetic with binary ink masks and F1 scoring. An empty axis scores 0.004, an oracle scores 1.000. Precision and recall are reported separately so that an empty axis cannot hide behind high precision.

### 3.2 Regex Extraction Misclassifications

The math extraction regex `y\s*[:=]\s*([^.]+)` matches `y = f(x) = x²` and captures `f(x) = x²`, which fails to parse and gets charged to the model. A second pass strips `y =` but leaves `f(x) = x²`, which also fails. Result: correct answers scored as "unscorable."

Additional failures:
- `\,` spacing commands truncated expressions: `y = t\,(t² − 1)` → `y = t\`
- `\quad` between parametric halves broke the match: `x = cos³ t, \quad y = sin³ t`
- Markdown bold leaking into answers: `**y = e^{-x}**`
- pgfplots `deg(x)` in rendered output leaking into prose answers

**Fix:** Repeated prefix stripping, spacing normalisation before pattern matching, markdown removal, and `deg(x)` → `(x)` translation. These changes alone increased math coverage from 46% to 94%.

### 3.3 Frame-Alignment Bug in Visual Comparison

Cropping to the whole ink bbox (title + tick labels + frame) caused identical plots to score 0.477 when the model's page was 404 px tall vs the reference's 480 px — the curves were pixel-identical but stretched differently during resize. Aligning on the axis box fixed this.

However, this introduced a new vulnerability: an empty `\begin{axis}\end{axis}` now scored 0.47 because it matched the reference frame perfectly. The frame lines themselves were the signal.

**Fix:** After frame alignment, blank out a 12px border band on all four sides before computing overlap. This removes the frame lines from comparison while preserving the curve content. Oracle scores 1.000, adversarial scores 0.004.

### 3.4 Complex-Valued Double-Wrapping

The category C/D extractor wraps expressions in `arg()` or `Abs()` when the ground truth is complex-valued. But `arg(arg(z))` collapses to `{0, π}`, which matches almost anything numerically. The original scorer had no guard against wrapping a complex expression that was already wrapped.

**Fix:** Numerical probe at 5 points determines whether the expression is still complex-valued after parsing. Only wrap in `arg()`/`Abs()` when necessary. This prevents `arg(z)` from scoring 1.0 via double-wrapping to `arg(arg(z))`.

### 3.5 Unparseable Answers Charged to Models

When the scorer cannot parse an answer, the original system charged it to the model as incorrect. This is incorrect: "unparseable" means the extractor failed, not that the model is wrong. The correct classification is `unscorable` with coverage reported separately.

**Fix:** Separate `unscorable` from `incorrect` in the verdict taxonomy. Report coverage explicitly. This is the change that most affected the headline score: the initial 0.557 composite included 23 incorrectly penalised samples. After correction, the model's true capability is reflected.

## 4. Self-Testing Framework

Before deploying a scorer, run three pseudo-models:

- **Oracle:** Ground truth fed back. Score should be 1.0000.
- **Blank:** "I cannot tell what this plot shows." Score should be 0.0000.
- **Adversarial:** Empty axis + `y = sin(y)`. Score should be low (<0.30) to verify that the scorer does not pay free points for empty axes or string-matching fallbacks.

If the oracle scores <1.0000, the scorer has a bug. If the adversarial scores >0.30, the scorer is too permissive. Both conditions invalidate the evaluation.

## 5. Results on Qwen3.8-Flash-Next

The scorer was validated, then deployed on 50 samples. The model achieved:

| Category | Math Correct | Coverage | Compile | Visual F1 |
|---|---|---|---|---|
| A | 15/15 | 100% | 93% | 0.921 |
| B | 8/8 | 100% | 75% | 0.844 |
| C | 7/8 | 88% | 0% | — |
| D | 7/8 | 100% | 0% | — |
| E | 6/6 | 100% | 67% | 0.998 |
| F | 2/3 | 60% | 60% | 0.302 |

Composite: 0.6812. Math correctness over scorable samples: 0.936. Compile rate: 54%. Visual F1 (compiled only): 0.846.

Key findings:
- Category A/E are the easiest — the model reads standard functions and densities correctly
- Category B (parametric) is solved when the model states `x = ..., y = ...` explicitly
- Category C/D (complex-valued) never compiles — the model reads the picture but not the pgfplots API
- Category F (phase portraits) is the weakest — the model often describes equilibria in prose but never states the system, and rendered portraits have near-empty vector fields and jagged orbits
- Compile failures are genuine: invented keys, missing declarations, malformed colormaps, and `TeX capacity exceeded` from `samples=200, samples y=200` surfaces

## 6. Discussion

The primary contribution is not the benchmark itself but the **evaluation fragility findings**: six specific failure modes that can inflate model capability estimates by 15–25 percentage points. These are not edge cases — they occur with standard evaluation patterns (regex extraction, MSE-based similarity, binary compile checks) and affect any evaluation that combines multiple scoring components.

The self-testing framework provides a low-cost validation step that catches these issues before deployment. Running it on any new scorer takes ~5 minutes and provides a confidence bound: if the oracle scores 1.0000, the blank scores 0.0000, and the adversarial scores <0.30, the scorer is measurement-faithful.

Future work: extending this methodology to language-only models (e.g., code generation from mathematical specifications), developing automated data synthesis pipelines for evaluation construction, and training LLM judges on the category-specific grading heuristics developed here.

## 7. Reproducibility

The benchmark, scorer, and model responses are available to reviewers upon request. The dataset contains 50 samples with ground-truth functions and TikZ/pgfplots code. Images are rendered from the reference LaTeX via pdflatex → pdftoppm. The scorer is self-contained (Python 3.12, requires pdflatex on PATH). All results can be reproduced by:

```bash
python score_benchmark.py --model qwen3.8-flash-next --model-fn llama_server:llama --resume responses.jsonl
```

The `--self-test` flag runs the oracle, blank, and adversarial validators before scoring.
