"""Run the whole Part A pipeline on a toy problem: python run_smoke.py [--skip-bonus]

Smoke B of the plan (section 8.4). Every stage of the real pipeline runs, in
order, with the toy configs written by make_configs.py --smoke (10 classes,
2 or 3 epochs, everything under smoke_outputs/): tuning -> selection and
final pretraining -> random init, fine-tuning, k-NN, probes, layer check,
retrieval -> robustness (unless --skip-bonus) -> tables and figures -> a copy
of the report compiled in smoke_outputs/report/. It stops at the first stage
that fails, then prints a table of expected and found results per group, the
files the table and figure scripts wrote, the wall time, and "SMOKE OK" or the
list of problems. The exit code is 0 only for "SMOKE OK".
"""

# =============================================================================
# SECTION 1: Imports, arguments, the stages
# What: reads --skip-bonus and lists the stages, each a list of commands run
#       with this same Python interpreter.
# Why:  the smoke path calls exactly the scripts a real run calls, so it
#       tests the real code, names and order. --force reruns toy runs even
#       when an older toy result exists.
# =============================================================================
import argparse
import glob
import os
import shutil
import subprocess
import sys
import time

parser = argparse.ArgumentParser(description="Run the whole pipeline on a toy problem.")
parser.add_argument("--skip-bonus", action="store_true", help="leave out the robustness stage (the bonus)")
args = parser.parse_args()

started_at = time.time()
python = sys.executable
SMOKE_RESULTS = os.path.join("smoke_outputs", "results")
SMOKE_REPORT = os.path.join("smoke_outputs", "report")
SMOKE_ASSETS = os.path.join(SMOKE_REPORT, "assets")
evaluation_groups = ["random_init", "finetune", "knn", "linear_probe", "layer_check", "retrieval"]
stages = [
    ("toy tuning", [[python, "make_configs.py", "tuning", "--smoke"],
                    [python, "run_queue.py", "configs/smoke/tuning", "--force"]]),
    ("selection and final pretraining", [[python, "make_configs.py", "final", "--smoke"],
                                         [python, "run_queue.py", "configs/smoke/final", "--force"]]),
    ("evaluation", [[python, "make_configs.py", "evaluation", "--smoke"],
                    [python, "run_queue.py"] + [f"configs/smoke/{group}" for group in evaluation_groups] + ["--force"]]),
]
if not args.skip_bonus:
    stages.append(("robustness", [[python, "make_configs.py", "bonus", "--smoke"],
                                  [python, "run_queue.py", "configs/smoke/robustness", "--force"]]))
stages.append(("tables and figures", [[python, "make_tables.py", "--results", SMOKE_RESULTS, "--out", SMOKE_ASSETS],
                                      [python, "make_figures.py", "--results", SMOKE_RESULTS, "--out", SMOKE_ASSETS]]))
problems = []

# =============================================================================
# SECTION 2: Run the stages, stopping at the first failure
# What: runs each command; its output goes straight to the terminal. A
#       command that exits with a non-zero code ends the smoke run.
# Why:  a later stage needs the files of the earlier ones, so going on after
#       a failure would only add confusing follow-up errors.
# =============================================================================
for stage_name, commands in stages:
    print(f"===== smoke stage: {stage_name}", flush=True)
    for command in commands:
        exit_code = subprocess.run(command).returncode
        if exit_code != 0:
            problems.append(f"stage '{stage_name}' failed: {' '.join(command[1:])} (exit code {exit_code})")
            break
    if problems:
        break

# =============================================================================
# SECTION 3: Compile a copy of the report against the toy assets
# What: copies report/part_a_report.tex and report/references.bib into
#       smoke_outputs/report/ (next to assets/) and runs latexmk there; its
#       output goes to smoke_outputs/report/latexmk.out. Skipped with a notice
#       when latexmk is not installed (the code itself does not need LaTeX).
# Why:  proves that the report source compiles with every generated table
#       and figure in place, without touching the real report/assets/.
# =============================================================================
if not problems:
    print("===== smoke stage: report", flush=True)
    if shutil.which("latexmk") is None:
        print("NOTICE: latexmk is not installed; the report was not compiled")
    else:
        for name in ("part_a_report.tex", "references.bib"):
            shutil.copy(os.path.join("report", name), os.path.join(SMOKE_REPORT, name))
        with open(os.path.join(SMOKE_REPORT, "latexmk.out"), "w") as log:
            exit_code = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "part_a_report.tex"],
                                       cwd=SMOKE_REPORT, stdout=log, stderr=subprocess.STDOUT).returncode
        pdf_path = os.path.join(SMOKE_REPORT, "part_a_report.pdf")
        if exit_code != 0 or not os.path.exists(pdf_path) or os.path.getmtime(pdf_path) < started_at:
            problems.append(f"the report did not compile (exit code {exit_code}), see {SMOKE_REPORT}/latexmk.out")
        else:
            print(f"report compiled: {pdf_path}")

# =============================================================================
# SECTION 4: What exists now
# What: per group, the runs expected (one per toy config file) and the
#       results files written during this smoke run; the table and figure
#       files written during this run; the wall time; the verdict.
# Why:  a results file left over from an earlier smoke run must not count,
#       so only files newer than this run's start are counted as found.
# =============================================================================
groups = ["tuning", "final"] + evaluation_groups + ([] if args.skip_bonus else ["robustness"])
print("\ngroup          expected  found")
for group in groups:
    names = [os.path.basename(p)[:-5] for p in sorted(glob.glob(os.path.join("configs", "smoke", group, "*.yaml")))]
    found = [n for n in names if os.path.exists(os.path.join(SMOKE_RESULTS, group, f"{n}.json"))
             and os.path.getmtime(os.path.join(SMOKE_RESULTS, group, f"{n}.json")) >= started_at]
    print(f"{group:<14} {len(names):>8}  {len(found):>5}")
    if not names or len(found) != len(names):
        problems.append(f"group {group}: {len(found)} of {len(names)} results written")

expected_assets = ["numbers.tex"] + [f"tab_{name}.tex" for name in (
    "hyperparameters", "main_tiny", "main_cifar", "ranks", "bootstrap", "trials", "layers", "finetune_lr", "knn_weighting", "per_class")]
expected_assets += ["fig_recon_vs_knn.pdf", "fig_label_efficiency.pdf", "fig_retrieval.pdf"]
if not args.skip_bonus:
    expected_assets += ["tab_robustness.tex", "fig_robustness.pdf"]
fresh_assets = sorted(os.path.basename(p) for p in glob.glob(os.path.join(SMOKE_ASSETS, "*")) if os.path.getmtime(p) >= started_at)
print(f"\ntables and figures written ({len(fresh_assets)}): " + ", ".join(fresh_assets))
for name in expected_assets:
    if name not in fresh_assets:
        problems.append(f"asset {name} was not written")

minutes, seconds = divmod(int(time.time() - started_at), 60)
print(f"wall time {minutes:02d}:{seconds:02d}")
if problems:
    print("SMOKE FAILED:")
    for problem in problems:
        print("  " + problem)
    sys.exit(1)
print("SMOKE OK")
