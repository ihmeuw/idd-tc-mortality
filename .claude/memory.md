# Session memory
Updated: 2026-12-22 13:09

## Current task
CLOSED (wrap 2026-12-22). Nothing is running and nothing is in flight. The next work is Bobby's
pick from `.claude/QUEUE.md`.

## Context / why
Bobby says a full redo of the pipeline is coming (2026-12-22); its scope and inputs are his. This
session established which results are the latest delivered and which inputs back them, and added
a resolver so the rake's observed deaths can follow the newest IBTrACS deaths CSV. `${ROOT}` = the
idd_tc_mortality node, `${TS}` = the rapidresponse tropical-storms share (the repo is PUBLIC).

## Where we are
- Latest delivered results: `2026_10_26_v2000_*` in
  `${ROOT}/04-predict/20261026_shipped_v3/direct_risk_staging/` (gpd_cens e7a78b19, CLIMADA
  stage4b_v3 admin0/admin1 frames). `${TS}/direct_risk/` holds only `2026_08_20_v2000_*`.
  "Delivered" is Bobby's loose sense (DECISIONS 2026-12-22).
- `predict.paths.latest_ibtracs_deaths_csv()` exists (d974c12) and no ship script calls it: the
  rake runs from scripts on the node that name the PSH_20260603 file. Nothing was rerun.
- Which CSV fed the fit, and how the rake's observed deaths differ across CSV vintages: STATUS
  Orientation "Observed-deaths inputs" and `.claude/log/2026-12-22.md`.

## Next steps
1. Take Bobby's answers to `.claude/QUEUE.md` "Waiting on Bobby"; the first three set how the
   redo's ship reads observed deaths.

## Commit groups
- **Parked (first listed 2026-09-23; question in QUEUE.md, Waiting on Bobby)** — Intent: none
  yet; Bobby to say commit, drop or ignore per file. Files:
  src/idd_tc_mortality/select/model_selection.py,
  notebooks/20260714_v2000_sensitivity/decompose.ipynb,
  notebooks/20260722/heavy_tail_simple_and_real.ipynb (modified); notebooks/20260804/,
  notebooks/temp/, test.md, .claude/selection_{tie_diagnosis,protocol_proposal}.md, inbox/
  (untracked). Status: parked. How close: no recent session has touched them; provenance
  unknown. Evidence: unverified.
- The tracking files of this wrap are committed right after this write (see `git log`).

## Resume prompt
idd-tc-mortality: closed by /wrap on 2026-12-22 with nothing in flight. The latest delivered
results and the state of the observed-deaths resolver are in Where we are; open questions are in
`.claude/QUEUE.md`. Start by asking Bobby which queue item to take.
