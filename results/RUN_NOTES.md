# Run notes — qwen3.8-flash-next, 2026-11-24

## Target
`qwen3.8-flash-next-unsloth-ud-q4_k_xl` served by llama.cpp at `http://192.168.2.44:8080`
(`/props`: n_ctx 131072, 2 slots, `modalities.vision = true`).
Adapter: `code/llama_server.py` → `--model-fn llama_server:llama`.
Note: this is the same endpoint the coding agent runs on, so the benchmark
traffic shared the server with the agent's own inference. Wall clock ~40 min
for 50 samples (~48 s/sample); the `latency_s` column is empty because the
final scoring pass reused cached responses (latency is recorded for live runs).

## Headline
| metric | value |
|---|---|
| composite | **0.6812** |
| math correct | 44 / 47 scorable (0.936), coverage 94% |
| LaTeX compiles | 27 / 50 (54%) |
| visual F1 (ink overlap, compiled only) | 0.846 |
| exact LaTeX match | 0 / 50 |

By category (composite): A 0.855 · B 0.788 · C 0.462 · D 0.538 · E 0.805 · F 0.421

## Files
- `results_qwen3.8-flash-next_20261124_192357.csv` — per-sample scores
- `summary_qwen3.8-flash-next_20261124_192357.json` — aggregate
- `responses_qwen3.8-flash-next_20261124_184247.jsonl` — raw model replies;
  re-score any time with
  `python score_benchmark.py --model qwen3.8-flash-next --model-fn llama_server:llama --resume <this file>`
- `run_qwen38.log` — live run output

## Scorer fixes found *through* this run
The first pass scored 0.5571 with 46% math coverage. Auditing every
"unscorable" row showed the majority were extractor bugs, not model failures.
All fixes were validated by `--self-test` (oracle 1.0000 / blank 0.0000 /
adversarial 0.2200) and re-scored from the cached responses — no extra model
calls.

1. `y = f(x) = ...` — the label prefix was stripped once, leaving `f(x) = ...`,
   which failed to parse. Now stripped repeatedly. (graph_002/013/015)
2. `\,` inside a formula cut the `[^,;]` character classes dead mid-expression,
   truncating `y = t\,(t^2-1)` to `y = t\`. Spacing noise is now removed before
   pattern matching.
3. `x = ..., \quad y = ...` (category B) did not match, so correct parametric
   answers were scored as "expected x=..., y=...". B coverage 12% → 100%.
4. `\max`, `\left/\right`, `\quad`, `x \in [0,5]`, `, n = 5`, markdown `**` and
   pgfplots `deg(x)` leaking into prose answers are now normalised.
5. Phase portraits answered as `\frac{dx}{dt}=\dot x,\ \frac{d\dot x}{dt}=-x`
   (state written as (x, ẋ)) are rewritten to `dx/dt = y, dy/dt = -x`, which is
   the same system.
6. When the model never restates the function in prose but embeds it in its
   code (`point meta={atan2(...)}`, `u={...}, v={...}`), it is recovered and the
   row is tagged `from-code:` in `math_detail` so it can be excluded.
7. `compile_error` now carries the first real `!` line from the .log instead of
   a bare "pdflatex exit 1".
8. **Visual metric alignment bug.** Cropping to the whole ink bbox (title +
   tick labels + frame) meant a 404 px page and a 480 px page were stretched
   differently, so identical plots scored 0.48. Now aligned on the axis box.
   Because that let an empty `\begin{axis}\end{axis}` score 0.47 by matching the
   frame lines, a 12 px border band is blanked on both sides: adversarial
   visual F1 0.140 → 0.004, oracle still 1.0000.

## What the model actually got wrong
- **Compiling pgfplots is the weak spot (54%).** 23 failures, all genuine:
  invented keys (`contour/levels from 0`, `tick direction`, `Choice 'inner'
  unknown`), `Unknown function 't'` (used `t` without `variable=t`), malformed
  `rgb(...)` colormap entries, and 5× `TeX capacity exceeded` from
  `samples=200, samples y=200` surfaces. Only 1/50 responses needed gnuplot, so
  the missing gnuplot binary is *not* the explanation.
- **Complex plots (C/D) never compile**, though the recovered function is right
  15/17 times — it reads the picture but not the pgfplots API.
- **Phase portraits (F)**: correct system 2/3 stated; graph_046 got the
  orientation backwards (`dx/dt=y, dy/dt=-x` vs truth `dx/dt=-y, dy/dt=x`);
  rendered portraits have a near-empty vector field and jagged polyline orbits
  (visual recall 0.16–0.31).
- graph_028 read `|z|` for `|1/z|`; graph_035 read `arg(z-i)` for
  `arg((z-i)/(z+i))`.
- 3 rows remain unscorable: graph_027 (`y = 0 (i.e. 0, \pm\pi)` — not a
  function), graph_047 and graph_050 (described equilibria and eigenvalues in
  prose but never stated the system).
