# Graph → Function → TikZ: a VLM benchmark

50 plots, each with two ground truths. A model is shown only the image and must
answer with (1) the mathematical object that produced it and (2) TikZ/pgfplots
code that re-renders it.

## Purpose

Test whether a vision-language model can look at a graph image and recover
**two** things:

1. the mathematical object that produced it, stated as a function or system;
2. TikZ/pgfplots code that actually re-renders that figure.

Part 1 measures semantic understanding of a plot. Part 2 measures whether that
understanding survives into executable code — a model can name `arg(z²−1)` and
still emit pgfplots that does not compile.

Six categories, `metadata.category`:

| | content | n |
|---|---|---|
| A | single-variable functions | 15 |
| B | parametric curves | 8 |
| C | complex modulus \|f(z)\| | 8 |
| D | complex phase arg f(z) | 8 |
| E | piecewise / special / densities | 6 |
| F | phase portraits | 5 |

C/D/F are chosen deliberately: they cannot be guessed from a title, and no
memorised LaTeX snippet reproduces them.

## Data creation & quality

- Authored as JSON (`code/benchmark_dataset.json`): `id`, `input_path`,
  `ground_truth_function`, `ground_truth_latex`, `metadata`.
- **Images are rendered from the reference LaTeX** (pdflatex → pdftoppm → PNG),
  so each input is literally the ground-truth code's output. No hand-drawn
  plots, and the image and the LaTeX cannot drift apart.
- Gates: every replacement LaTeX is compile-tested *before* being written to
  the dataset; blank-page detection; a fallback rewrite ladder whose outcome
  for all 50 renders is recorded in `inputs/render_report.json`; originals
  preserved in `metadata.original_ground_truth_latex`.
- Every rendered sheet was inspected by eye and against the math. Real defects
  found and fixed: pgfplots trig takes degrees (`deg(x)`), `semi-thick` →
  `semithick`, invalid `aspect=equal`, Re/Im contour layers that plotted
  neither quantity (replaced with a correct `sqrt(Re^2+Im^2)` modulus),
  arrow/domain direction reversed on outward-flowing manifolds, trajectories
  drawn *through* equilibria (impossible), and graph_047's orbit which had both
  the wrong angular rate and the wrong handedness — verified analytically,
  min cos(tangent, field) went from −0.707 to **+1.000**. graph_050's bogus
  segments were replaced with 12 exact closed-form trajectories plus stable and
  unstable manifolds.
- No ODE/system in plot titles — that would print the answer key inside the
  input image and make the sample free.

## Evaluation

`code/score_benchmark.py`. Composite of four weighted components:
**math 0.40, compilable 0.15, visual 0.35, exact 0.10** (`--weights` overrides).

- **Math is graded numerically, never by string match.** LaTeX → sympy, sampled
  over the reference plot's own axis window; score = fraction of points
  agreeing within tolerance. Category-aware: `|f|` for C, `arg` mod 2π for D,
  rasterised point-set F1 for B (invariant to reparametrisation), mean angle
  between vector fields for F (invariant to any positive scaling of the field).
  Unknown constants (a, n, μ, σ) are fitted over a grid, since the plot fixes
  them but the notation does not.
- **Verdicts are `correct / incorrect / unscorable`, and coverage is reported
  separately** — a scorer that cannot parse an answer must never be charged to
  the model. This is what caught extractor bugs that initially depressed the
  score from 0.68 to 0.56.
- **LaTeX**: extracted, normalised, compiled in a temp directory with a repair
  ladder, blank output rejected; then visual similarity = ink-overlap F1 after
  aligning on the axis box, with precision and recall reported so an empty axis
  cannot hide behind high precision (it scores 0.004).
- **The scorer is validated, not assumed.** `--self-test` runs oracle (must be
  1.0000), blank (0.0000) and an adversarial reply that a naive scorer pays
  0.30 for (now 0.2200). Model failures and scorer failures get separate
  columns; output is per-sample CSV + summary JSON + raw-response JSONL, with
  `--resume` to re-score cached replies without new model calls.

## Layout & usage

```
code/benchmark_dataset.json   50 samples (ground truth function + LaTeX)
code/score_benchmark.py       scorer; self-contained, needs pdflatex on PATH
code/llama_server.py          llama.cpp adapter (stdlib only) + info/ping CLI
code/example_model_fn.py      adapters for Gemini / OpenAI-compatible endpoints
inputs/graph_0NN.png          the 50 input images
results/                      CSV / summary JSON / raw responses per run
```

```bash
.venv/Scripts/python.exe code/score_benchmark.py --self-test       # validate the scorer
.venv/Scripts/python.exe code/score_benchmark.py --oracle          # upper bound, expect 1.0
.venv/Scripts/python.exe code/llama_server.py info                 # is the server up? can it see?
.venv/Scripts/python.exe code/score_benchmark.py --model m --model-fn llama_server:llama --ping
.venv/Scripts/python.exe code/score_benchmark.py --model m --model-fn llama_server:llama
```

`llama_server.py` refuses to run against a server whose `/props` reports
`vision=false` — a llama.cpp instance started without `--mmproj` silently drops
the image and answers from text alone, which otherwise looks like a bad model
rather than a missing flag.

## Known limitations

- graph_019 is pixel-identical to graph_016 (ambiguous duplicate).
- `inputs/*.png` are the only copy; the renderer that produced them is not in
  the repo, but `inputs/render_report.json` records how each was made.
- gnuplot is not installed here, so model answers using `contour gnuplot`
  cannot compile. In the recorded run only 1/50 responses needed it.
- `exact_match` is near-zero by construction and kept at 0.10 weight only as a
  sanity signal; the substance is in math + compilable + visual.
