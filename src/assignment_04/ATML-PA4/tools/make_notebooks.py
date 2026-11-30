"""Generate the three Kaggle/Colab runner notebooks from one shared setup cell (adapted from PA3).

    python tools/make_notebooks.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SETUP = r'''# --- Setup: secrets, clone code + course data, install pinned packages (identical in every notebook) ---
import os, subprocess, sys

def secret(name):
    try:
        from kaggle_secrets import UserSecretsClient          # Kaggle
        return UserSecretsClient().get_secret(name)
    except Exception:
        pass
    try:
        from google.colab import userdata                       # Colab
        return userdata.get(name)
    except Exception:
        return os.environ.get(name)

hf = secret("HF_TOKEN")
if not hf:
    raise RuntimeError("HF_TOKEN secret not found: Add-ons > Secrets, add HF_TOKEN and tick it for this notebook")
os.environ["HF_TOKEN"] = hf
os.environ["GIT_TERMINAL_PROMPT"] = "0"
os.environ["PA4_POLL"] = "10"
if STORE_REPO:
    os.environ["PA4_STORE_REPO"] = STORE_REPO
gh = secret("GITHUB_TOKEN")
url = REPO.replace("https://", f"https://x-access-token:{gh}@") if gh else REPO   # PAT as password (classic or fine-grained)
KAGGLE = os.path.exists("/kaggle/working")
WORK = "/kaggle/working" if KAGGLE else "/content"
CLONE = "/tmp/pa4" if KAGGLE else "/content/pa4"   # /kaggle/working is capped at 20 GB: code + caches in /tmp
cmd = (["git", "clone", "--depth", "1", "-b", BRANCH, url, CLONE] if not os.path.exists(CLONE)
       else ["git", "-C", CLONE, "pull", "--ff-only"])
r = subprocess.run(cmd, capture_output=True, text=True)
if r.returncode != 0:  # never print the URL (it contains the token)
    raise RuntimeError("git clone/pull failed - check GITHUB_TOKEN:\n" + r.stderr.replace(gh or "<none>", "***"))
os.chdir(f"{CLONE}/assignment_04/ATML-PA4")
sys.path.insert(0, os.getcwd())
if not os.path.exists("external/atml-pa4-datasets"):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/AbDu11aHHH/atml-pa4-datasets.git",
                    "external/atml-pa4-datasets"], check=True)
import torch  # keep the platform's CUDA build of torch
open("/tmp/pa4_constraints.txt", "w").write(f"torch=={torch.__version__}\n")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt",
                "-c", "/tmp/pa4_constraints.txt"], check=True)
print(subprocess.run(["git", "log", "-1", "--oneline"], capture_output=True, text=True).stdout)
!nvidia-smi --query-gpu=name,memory.total --format=csv
'''

PREFLIGHT = r'''# --- Preflight: stop within a minute if anything is misconfigured ---
import importlib, shutil, time, torch
from common.store import Store
problems = []
n = torch.cuda.device_count()
print("GPUs:", n, [torch.cuda.get_device_name(i) for i in range(n)])
if n < NEED_GPUS:
    problems.append(f"need {NEED_GPUS} GPU(s), found {n}: Settings > Accelerator must be '{GPU_LABEL}'")
for m, v in [("transformers", "4.57.1"), ("huggingface_hub", "0.36.2")]:
    got = importlib.import_module(m).__version__
    if got != v:
        problems.append(f"{m}=={got}, expected {v} (restart the session after the pip install)")
for m in ["peft", "scipy", "pandas", "matplotlib", "yaml"]:
    try:
        importlib.import_module(m)
    except Exception as e:
        problems.append(f"import {m} failed: {e}")
try:
    st = Store(); print(st)
    probe = f"results/_preflight/{int(time.time())}.txt"
    os.makedirs(os.path.dirname(probe), exist_ok=True)
    open(probe, "w").write("ok")
    st.push(probe); assert st.exists(probe); st.delete("results/_preflight")
    print("HF store: write/read/delete OK")
except Exception as e:
    problems.append(f"HF store not usable (token needs WRITE access): {e}")
if problems:
    raise RuntimeError("PREFLIGHT FAILED:\n - " + "\n - ".join(problems))
print("PREFLIGHT OK")
'''

COLLECT = r'''# --- Collect: small results + figures into a zip next to the notebook output (also in the HF store) ---
import shutil
from common.store import Store
root = "results_smoke" if MODE == "smoke" else "results"
for d in (f"{root}/{TASK_DIR}", f"report/figures/{TASK_DIR}"):   # jobs finished in an earlier session
    Store().pull(d)                                                # live only in the HF store
if not os.path.exists(f"{root}/{TASK_DIR}"):
    raise SystemExit(f"nothing to collect: {root}/{TASK_DIR} does not exist (see the run cell / logs above)")
shutil.make_archive(f"{WORK}/{ZIP_NAME}", "zip", ".", f"{root}/{TASK_DIR}")
if os.path.exists(f"report/figures/{TASK_DIR}"):
    shutil.make_archive(f"{WORK}/{ZIP_NAME}_figures", "zip", ".", f"report/figures/{TASK_DIR}")
if os.path.exists("logs"):
    shutil.make_archive(f"{WORK}/{ZIP_NAME}_logs", "zip", ".", "logs")
print("wrote", f"{WORK}/{ZIP_NAME}.zip")
'''

SECRETS = """
**Secrets** (Kaggle: *Add-ons → Secrets*; Colab: key icon): `HF_TOKEN` (WRITE access: private run store
`<hf-user>/atml-pa4-store` + model downloads) and `GITHUB_TOKEN` (read access while the repo is private).
Settings: *Accelerator* **GPU T4 ×2**, *Internet* on. Use **Save Version → Save & Run All (Commit)** to run
headless (12 h limit). Every run resumes: finished jobs are skipped. Re-run until it prints
`REMAINING JOBS: none`. Run `MODE = "smoke"` first (separate `results_smoke/` tree), then `MODE = "full"`.
"""

COLAB_SECRETS = """
**Colab setup (once per notebook)**
1. *Runtime → Change runtime type →* **L4 GPU** (A100 also works; T4 is slower but fine). Keep the same GPU
   type for the whole full run of a task so the timing numbers are comparable.
2. Key icon (left sidebar): add `HF_TOKEN` (WRITE access; private run store `<hf-user>/atml-pa4-store`) and
   `GITHUB_TOKEN` (read access to the private code repo), and switch **Notebook access** on for both.
   If a "Grant access" dialog pops up during *Run all*, accept it.
3. *Runtime → Run all*. Keep the tab open (Colab Pro stops idle/closed tabs; Pro+ has background execution).

Every run resumes from the HF store: finished jobs are skipped. If the session dies or the run prints
`REMAINING JOBS: ...` with names, just *Run all* again. Run `MODE = "smoke"` first (separate `results_smoke/`
tree), then `MODE = "full"`. The run cell stops *Run all* with the failing job's log tail if a job fails.
"""

COLAB_STATUS = r'''# --- Status / debugging: list job logs and show the tail of any failed one ---
import glob
for f in sorted(glob.glob("logs/*.log")):
    txt = open(f, encoding="utf-8", errors="ignore").read().splitlines()
    bad = any("Traceback" in l or "Error" in l for l in txt)
    print(("FAIL? " if bad else "      ") + f, len(txt), "lines")
    if bad:
        for l in txt[-25:]:
            print("    " + l[-200:])
'''


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": t.strip("\n").splitlines(True)}


def notebook(cells, colab=False):
    meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}}
    if colab:  # opens on an L4 GPU runtime by default
        meta.update({"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []}})
    else:
        meta["kaggle"] = {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}
    return {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}


def config(extra):
    return code(f'''# --- Run configuration ---
REPO = "https://github.com/rana-taqveem/atml_internal.git"
BRANCH = "main"
STORE_REPO = ""          # "" -> <your-hf-username>/atml-pa4-store (private, created automatically)
MODE = "smoke"           # "smoke" first, then "full"
HOURS = 11.3             # session budget; jobs that do not fit are left for the next session
ONLY = ""                # optional comma-separated job names
REDO = ""                # optional: re-run these FINISHED jobs (+ everything depending on them), e.g. "t1_select_q3"
REDO_TAG = ""            # required with REDO: a short label, e.g. "q3-exact-bytes"; old outputs go to results/_archive/<tag>/,
                         # and each tag is applied only once (safe to leave set when resuming)
{extra.strip()}''')


def run_cell(module, colab=False):
    if not colab:
        return code(f'''# --- Run all pending jobs ---
args = ["--gpus", GPUS, "--hours", str(HOURS)] + (["--smoke"] if MODE == "smoke" else []) + (["--only", ONLY] if ONLY else []) + (["--redo", REDO, "--redo-tag", REDO_TAG] if REDO else [])
!python -m {module} {{" ".join(args)}}
''')
    # Colab: same interpreter as the kernel, live output, and stop "Run all" when jobs are left/failed
    return code(f'''# --- Run all pending jobs ---
import subprocess, sys
args = ["--gpus", GPUS, "--hours", str(HOURS)] + (["--smoke"] if MODE == "smoke" else []) + (["--only", ONLY] if ONLY else []) + (["--redo", REDO, "--redo-tag", REDO_TAG] if REDO else [])
p = subprocess.Popen([sys.executable, "-u", "-m", "{module}"] + args, stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True, bufsize=1)
last = ""
for line in p.stdout:
    print(line, end="")
    if line.startswith("REMAINING JOBS:"):
        last = line.strip()
p.wait()
if p.returncode != 0 or last != "REMAINING JOBS: none":
    raise RuntimeError(f"run not finished (exit {{p.returncode}}; {{last or 'no REMAINING line'}}). "
                       "Failed jobs print their log tail above; re-run to resume.")
''')


def secrets(colab):
    return COLAB_SECRETS if colab else SECRETS


def gpus(colab, kaggle_val, colab_val):
    return f"GPUS = {colab_val if colab else kaggle_val}"


def need(colab):
    return ("NEED_GPUS, GPU_LABEL = 1, 'a GPU runtime (Runtime > Change runtime type > L4 GPU)'\n" if colab
            else "NEED_GPUS, GPU_LABEL = 2, 'GPU T4 x2'\n")


def status(colab):
    return [code(COLAB_STATUS)] if colab else []


def collect(colab):
    if not colab:
        return COLLECT
    return COLLECT + '''try:   # also offer the zips as browser downloads (they are in the HF store as well)
    from google.colab import files
    for z in (f"{ZIP_NAME}.zip", f"{ZIP_NAME}_figures.zip"):
        if os.path.exists(f"{WORK}/{z}"):
            files.download(f"{WORK}/{z}")
except Exception as e:
    print("download skipped:", e)
'''


def T1(colab=False):
  return [md("""
# ATML PA4 · Task 1 — Pruning and weight quantization (Qwen2.5-1.5B base)

Jobs (two GPUs, one job each): `t1_data` (course `setup_data.py --public`, C4 streaming, ~30–60 min CPU,
shared with Task 3) → FP16 baseline, dense calibration pass (Wanda norms, OWL ratios, AWQ scales for
2/3/4/8 bits) → P1/P2 at 25/50/75 %, 2:4 diagnostic, P3 probes → dev selection → P3, Q1/Q2 at 8/4/3 bits,
Q3 probes → dev selection → Q3 at the INT4/INT3 byte budgets, exclusive resource timing → summary.
Expected: ~4.5 GPU-h (~2.5 h wall on T4 ×2).
""" + secrets(colab)), config(gpus(colab, '"0,1"', '"0"')), code(SETUP), code(need(colab) + PREFLIGHT),
      run_cell("task1_compress.run_all", colab), *status(colab),
      code('''# --- Peek ---
import pandas as pd
from common.store import Store
root = "results_smoke" if MODE == "smoke" else "results"
Store().pull(f"{root}/task1/summary")   # summary may come from an earlier session (HF store)
p = f"{root}/task1/summary/quality_table.csv"
if os.path.exists(p):
    display(pd.read_csv(p)[["condition", "wikitext2_test_ppl", "c4_validation_ppl", "hs_acc_norm", "hs_subset",
                            "storage_total_bytes"]].round(4))
'''), code("ZIP_NAME, TASK_DIR = 'task1_results', 'task1'\n" + collect(colab))]


def T2(colab=False):
  return [md("""
# ATML PA4 · Task 2 — Exact attention, MQAR, pretrained KV memory

Jobs: `t2a_ops` (exclusive: dense / tiled / SDPA grid), 14 MQAR configurations × 3 seeds (tiny models, two
jobs per GPU), `t2b_sweep` (exclusive inference sweep), `t2c_validate` (C1 cache checks) → `t2c_eval`
(180 prompts × 6 cache policies) and `t2c_bench` (exclusive packed encode/decode) → summary.
Expected: ~3.6 GPU-h (~2 h wall).

**B3 prediction gate.** The B3 hybrid trains with everything else, but its final-test evaluation
(`t2b_hybrid_K16_mixed_test`) only runs once `docs/b3_prediction.md` exists in the repository. Write the
prediction, commit it, then re-run this notebook. Until then that job is reported as failed, by design.
Once the prediction is in, the run executes the B3 test and then rebuilds the summary automatically (a
summary made before the B3 test is detected and replaced), so no manual re-summarize step is needed.
""" + secrets(colab)),
      config(gpus(colab, '"0,1,0,1"', '"0,0"') + "     # two slots per GPU (tiny MQAR jobs); exclusive jobs still run alone"),
      code(SETUP), code(need(colab) + PREFLIGHT), run_cell("task2_attention.run_all", colab), *status(colab),
      code('''# --- Manual re-summarize (normally not needed: the run rebuilds the summary after the B3 test) ---
# !rm -rf results/task2/summary && python -m task2_attention.summarize --config configs/task2.yaml
'''), code("ZIP_NAME, TASK_DIR = 'task2_results', 'task2'\n" + collect(colab))]


def T3(colab=False):
  return [md("""
# ATML PA4 · Task 3 — Policy distillation and exact speculative decoding

Jobs: sampler validation (χ², negative control, cache checks) → prefix banks (teacher, original draft,
exact-speculative γ=4; generated by our own seeded sampler because the course `--prefix-banks` script
fails under transformers 4.57.1) and the original-draft speculative benchmark → teacher pool → four
LoRA distillations (off/on × seeds 6304/6305) → merge check, own-student banks, alignment, timed speculative
decoding for every draft (exclusive), answer quality → summary.
Expected: ~8 GPU-h; timing jobs run alone, so plan for one full session plus a resume.
""" + secrets(colab)), config(gpus(colab, '"0,1"', '"0"')), code(SETUP), code(need(colab) + PREFLIGHT),
      run_cell("task3_specdec.run_all", colab), *status(colab),
      code('''# --- Peek ---
import pandas as pd
from common.store import Store
root = "results_smoke" if MODE == "smoke" else "results"
Store().pull(f"{root}/task3/summary")   # summary may come from an earlier session (HF store)
for f in ("spec_summary.csv", "align_bank_draft.csv", "quality.csv"):
    p = f"{root}/task3/summary/{f}"
    if os.path.exists(p):
        display(pd.read_csv(p).round(4))
'''), code("ZIP_NAME, TASK_DIR = 'task3_results', 'task3'\n" + collect(colab))]


def main():
    out = ROOT / "notebooks"
    out.mkdir(exist_ok=True)
    for n, build in ((1, T1), (2, T2), (3, T3)):
        for colab in (False, True):
            name = f"atml-pa4-task{n}{'-colab' if colab else ''}.ipynb"
            (out / name).write_text(json.dumps(notebook(build(colab), colab), indent=1), encoding="utf-8")
            print("wrote", out / name)


if __name__ == "__main__":
    main()
