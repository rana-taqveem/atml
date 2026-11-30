# PA4 Runbook (Kaggle first, Colab fallback)

## 0. One-time setup

1. Push this folder to the GitHub repo used by the notebooks (`REPO`/`BRANCH` in the config cell).
2. Kaggle → *Add-ons → Secrets*: `HF_TOKEN` (write) and `GITHUB_TOKEN` (repo read). Tick both for each notebook.
3. Import the three notebooks from `notebooks/` into Kaggle. Settings: **GPU T4 ×2**, Internet **on**.
4. Write `docs/b3_prediction.md` (your own prediction for the B3 hybrid) and commit it **before** running
   the full Task 2 notebook if you want B3 tested in the same session. Otherwise the gated job waits.

## 1. Order and budget

| Step | Notebook | MODE | GPU-h (est.) | Notes |
|---|---|---|---|---|
| 1 | Task 1 | smoke | ~0.5 | Also materializes the course data (`t1_data`, C4 streaming is slow); later sessions pull it from the store |
| 2 | Task 2 | smoke | ~0.3 | |
| 3 | Task 3 | smoke | ~0.5 | |
| 4 | Task 1 | full | ~2.5 wall | |
| 5 | Task 2 | full | ~2 wall | |
| 6 | Task 3 | full | ~6 wall (+ resume) | Timing jobs are exclusive |
| | **Total** | | **≈ 12–13 h of the 30 h weekly quota** | |

Run each notebook with **Save Version → Save & Run All (Commit)** so it runs headless. If `REMAINING JOBS`
is not `none`, run it again; finished jobs are skipped.

Colab Pro fallback: use `notebooks/atml-pa4-taskN-colab.ipynb` (one GPU, `GPUS = "0"` / Task 2 `"0,0"`,
L4 runtime preset, live job output, *Run all* stops with the failing job's log if a job fails, results zip
offered as a download). Add both secrets with *Notebook access* on, then *Runtime → Run all*. Finish each
task's full run on one GPU type so its timings are comparable.

## 2. After each full run

* Download `taskN_results.zip` (+ `_figures`, `_logs`) from the notebook output, or pull from the HF store.
* Unzip into this folder (`results/taskN/`, `report/figures/taskN/`).
* Check `results/taskN/summary/` and especially:
  * Task 1: `budget_checks.csv` (all `ok`), `quality_table.csv`, `bootstrap.csv`.
  * Task 2: `c_validation.json` (split-vs-full, full retention, RoPE check), `a_status.csv` (OOM/unsupported).
  * Task 3: `sampler_checks.json` (`pass: true`), `spec_vs_teacher_consistency.csv` (CIs include 0).

## 3. What stays with the author

The report text, all interpretation, the B3 prediction, and the choice of which tables and figures go into the
8 pages. The summary files contain numbers only.
