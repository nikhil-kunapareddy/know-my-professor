# Experiments

Seven evaluation runs, 2026-09-17 to 2026-09-22, behind the current retrieval
and model choices. Each folder holds the run's write-up, its raw results and,
where it had one, its question set.

| Run | Question | Finding | Outcome |
| --- | --- | --- | --- |
| [2026-09-22-rerank](2026-09-22-rerank/) | Does a reranker help, and should a score cutoff follow it? | MRR 0.852 → 0.900 over 60 questions; even a 0.05 cutoff dropped 36% of relevant passages | Reranking on, cutoff at 0.0 |
| [2026-09-21-topk](2026-09-21-topk/) | How many passages should each namespace return? | No relevance optimum: broad questions still gain useful passages at k=25 | k is a cost choice; 11 per namespace |
| [2026-09-21-selectllm](2026-09-21-selectllm/) | Which model should write answers? 400 answers, ranked blind | Opus 5 ranked above Haiku 4.5 and Sonnet 5; medium effort added nothing. Every model's answers were acceptable only 77–81% of the time | Opus 5 at low effort kept |
| [2026-09-17-llm-selection](2026-09-17-llm-selection/) | Same question, 4 models × 10 questions | Quality gaps too small to resolve; answer time 1.8–5.7 s | Too small to decide; re-run at scale on 09-21 |
| [2026-09-17-judge-call-cost](2026-09-17-judge-call-cost/) | What does one judged question cost? | 50 judge calls and 6 embedding calls at top_k=8; noise sensitivity alone is 19 of them | Skipping end-to-end metrics roughly halves a run |
| [2026-09-17-score-floor](2026-09-17-score-floor/) | Can a similarity cutoff spot unanswerable questions? | No: right answers score 0.705–0.866, out-of-scope questions 0.726–0.780 | Refusals rely on the prompt |
| [2026-09-17-sample10](2026-09-17-sample10/) | Does the judged pipeline work end to end? | Yes: recall@8 100%, MRR 0.950, faithfulness 0.929 on 10 questions | Two metrics found unreliable for this product |

## Reading these results

- **They describe the system as it was then.** Since these runs the index
  gained courses (09-21), research (09-24) and degree programs (09-29), top_k
  went from 8 to 11 per namespace, and reranking was switched on. Compare
  findings, not raw numbers, with a run today.
- **The harness code is not on `main`.** Commands in the write-ups refer to
  modules that were removed or never merged. To read or re-run one, check out
  its source:

  | Runs | Source | Code |
  | --- | --- | --- |
  | 2026-09-17-* | commit `11d20bc` (in `main`'s history) | `evaluation/run_ragas.py`, `evaluation/ragas_eval/` |
  | 2026-09-21-selectllm | branch `exp-select-llm` | `evaluation/selectllm/` |
  | 2026-09-21-topk | branch `exp-topk` | `evaluation/topk/` |
  | 2026-09-22-rerank | branch `exp-reranker` | `evaluation/rerank/` |

  ```bash
  git switch --detach origin/exp-reranker    # or 11d20bc, origin/exp-topk, ...
  ```

  The three `exp-*` branches were never merged, so deleting one deletes its code.
- **Files moved, data did not change.** Each run's results came from
  `evaluation/results/<run>/` on its source, and the harness write-up
  (`README.md`, `PLAN.md`) and question set from `evaluation/<harness>/`. Paths
  inside the write-ups are the original ones. Two edits: absolute local paths
  in five `report.json` files were made repo-relative, and the figures were
  redrawn (next section).

## Figures

Every run has a `plots/` folder, drawn by [`plots.py`](plots.py) from the
recorded results beside it, in one paper style: pastel bars with black
outlines, value labels, a dashed red line for a threshold, and a hatch or
marker shape per series, so colour is never the only cue. Redraw them all with
`python experiments/plots.py` (needs matplotlib).

- **2026-09-17 runs:** redrawn from the same data. The original figures are in
  commit `26b7e74^`, under `evaluation/results/<run>/plots/`.
- **selectllm, topk, rerank:** these runs recorded no figures; theirs were
  drawn for the first time on 2026-12-02. Every value matches the run's own
  write-up, including the bootstrap intervals in selectllm.

## What has not been measured

None of these runs used the current 70-question `evaluation/golden.jsonl` or the
current `run_deepeval` harness, so the course, research and program questions
have no recorded baseline. See `evaluation/README.md` to run one.
