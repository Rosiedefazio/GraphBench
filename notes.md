
 Purpose

 Test whether a VLM can look at a graph image and recover two things: (1) the mathematical object that produced it, stated as a
 function/system, and (2) TikZ/pgfplots code that actually re-renders that figure. Part 1 measures semantic understanding of a plot; part 2
 measures whether that understanding survives into executable code. 50 samples across 6 categories — A single-variable, B parametric, C
 complex modulus, D complex phase, E piecewise/special/density, F phase portraits. C/D/F are chosen deliberately: they can't be guessed
 from a title, and no memorised LaTeX snippet reproduces them.

 Data creation & quality

 - Authored as JSON (id, input_path, ground_truth_function, ground_truth_latex, metadata.category/difficulty).
 - Images are rendered from the reference LaTeX (pdflatex → pdftoppm → PNG), so the input is literally the ground-truth code's output — no
   hand-drawn plots, and image and LaTeX cannot drift apart.
 - Gates: every replacement LaTeX is compile-tested before being written to the dataset; blank-page detection; a fallback rewrite ladder
   with the outcome of all 50 renders recorded in inputs/render_report.json; originals preserved in metadata.original_ground_truth_latex.
 - Every rendered sheet was inspected by eye and against the math. Real defects fixed: pgfplots trig takes degrees (deg(x)), semi-thick →
   semithick, invalid aspect=equal, Re/Im contour layers that plotted neither quantity (replaced with a correct sqrt(Re²+Im²) modulus),
   arrow/domain direction reversed on outward manifolds, trajectories drawn through equilibria (impossible), and graph_047's orbit which
   had the wrong angular rate and wrong handedness — verified analytically, min cos(tangent, field) went from −0.707 to +1.000. graph_050's
   bogus segments were replaced with 12 exact closed-form trajectories.
 - No ODE/system in plot titles — that would print the answer key inside the input image.
 - Known residual: graph_019 is pixel-identical to graph_016 (ambiguous duplicate).

 Evaluation

 score_benchmark.py, composite of four weighted components: math 0.40, compilable 0.15, visual 0.35, exact 0.10.

 - Math is graded numerically, never by string match. LaTeX → sympy, sample over the reference plot's own axis window, score = fraction of
   points agreeing within tolerance. Category-aware: |f| for C, arg mod 2π for D, rasterised point-set F1 for B (invariant to
   reparametrisation), mean angle between vector fields for F (invariant to positive scaling). Unknown constants (a, n, μ, σ) are fitted
   over a grid, since the plot fixes them but the notation doesn't.
 - Verdicts are correct / incorrect / unscorable, and coverage is reported separately — a scorer that can't parse an answer must never be
   charged to the model. This is what caught the extractor bugs that initially depressed the score from 0.68 to 0.56.
 - LaTeX: extracted, normalised, compiled in a temp dir with a repair ladder, blank output rejected, then visual similarity = ink-overlap
   F1 after aligning on the axis box, with precision and recall reported so an empty axis can't hide behind high precision (it scores
   0.004).
 - The scorer is validated, not assumed: --self-test runs oracle (must be 1.0000), blank (0.0000) and an adversarial reply that a naive
   scorer pays 0.30 for (now 0.2200). Model failures and scorer failures get separate columns; output is per-sample CSV + summary JSON +
   raw-response JSONL with --resume for re-scoring without new model calls.
