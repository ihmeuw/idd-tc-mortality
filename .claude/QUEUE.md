# Queue
Updated: 2026-12-22

## Waiting on Bobby
- 2026-12-22 | How does the next ship use `predict.paths.latest_ibtracs_deaths_csv()`: replace the `OBS_CSV` literal in the next ship-script copy and write the resolved path into model.json, or move the ship script into the repo? | ends when: his answer
- 2026-12-22 | Do `viz/shipped_figures.OBS_CSV` (the observed points in the shipped-model figures) and the ingest `DEFAULT_SOURCE_CSV` follow the resolver? Both still name `PSH_20260603`. | ends when: his answer
- 2026-12-22 | `super_region_ratios` takes the observed mean over the years that have rows in the deaths file, not over all 24 years of 2000–2023 (North Africa and Middle East 7 years, Sub-Saharan Africa 22, Central Europe/Eastern Europe/Central Asia 2); the predicted side was not checked. Is this the intended definition? | ends when: his ruling
- 2026-10-27 | "copy the staged `2026_10_26_v2000_*` deliverable to rapidresponse `direct_risk/` (and confirm SDI s160v7/s161v7 vs the newer v8 pair)" | ends when: his answer, or the redo replaces the run
- 2026-10-27 | "raise the six upstream items in the notes with rapidresponse" (`.claude/cmip6_ibtracs_comparison_notes.md` §"Upstream issues") | ends when: raised or dropped
- 2026-09-23 | "delete / notify downstream about the superseded `direct_risk/2026_08_26_v2000_*` files" | ends when: done or dropped
- 2026-09-23 | "Decide whether `04-predict/20260804_meanfwd/_*.py` and `20260806_shipped/_*.py` (the only record of the shipped code path, on the node) should be copied into the repo"; since 2026-10-26 also `20261026_shipped_v3/_*.py` | ends when: his answer
- 2026-09-23 | Uncommitted files of unknown provenance: commit, drop or ignore? Modified: `select/model_selection.py`, `notebooks/20260714_v2000_sensitivity/decompose.ipynb`, `notebooks/20260722/heavy_tail_simple_and_real.ipynb`. Untracked: `notebooks/20260804/`, `notebooks/temp/`, `test.md`, `.claude/selection_{tie_diagnosis,protocol_proposal}.md`, `inbox/` | ends when: his answer per file

## Next
- 2026-12-09 | idd-figures notice (`inbox/2026-12-09_idd-figures_rework-figures-after-updating-idd-figures.md`): after this repo updates its pinned idd-figures, the figure code needs rework; what changed is listed in idd-figures `CHANGES.md` | ends when: the figures are reworked after the pin update, or the item is dropped
- 2026-07-14 | "Pre-existing failing test `tests/viz/test_stage_plots.py::test_vet_stage_3x3_layout` (expects 9 axes; DEFAULT_VET_CONFIG defines 8 panels) — fix the test or the config" | ends when: the test passes

## Parked
- 2026-09-23 | "upstream scenario-SDI question; v1985 clone of the selection protocol; push the idd-tools inbox note once that repo's tree is settled" | ends when: each is done or dropped
- 2026-09-23 | "Optional figure polish: SR grid with the historical band; stage-2 vet against people-storm-hours (the final S2's only covariate; its by-basin panels are flat by construction)" | ends when: done or dropped
- 2026-10-27 | "Optional: palette validator (needs node); v8 SDI evaluation" | ends when: done or dropped
- 2026-09-23 | "cens per-fold k-stability diagnostic; 16-cell diagnostic table + per-stage Hessian conditioning" | ends when: done or dropped
- 2026-09-23 | "decompose.ipynb prerequisite: sensitivity runs do not exist for the final models" | ends when: the runs exist, or the notebook is dropped
- 2026-09-23 | "Old figure sets in `20260804_meanfwd/figures` (picks_*, pick_*, global_*) — Bobby may clear" | ends when: cleared, or kept on his word
- 2026-09-23 | "Feed fleet-measured per-tier costs into packing; consolidate `SUPER_REGIONS`"; "delete dead fit stage; fix stale `test_run_component.py`; basin random effects; draw-count sufficiency; tighten `fit/orchestrate.py` `_SLURM_RESOURCES`" | ends when: each is done or dropped
- 2026-10-27 | "absolute-path tech debt: the repo is already PUBLIC (gh, 2026-10-27) and `predict/paths.py`, `predict/blend_historical.py`, DECISIONS.md and settings.json carry cluster paths — the two-tier paths.yaml migration is overdue" | ends when: the migration lands
- 2026-09-23 | "stage_plots.py carries 24 pre-existing ruff hits (all `Optional[...]`/import-order style)" | ends when: cleaned or dropped
