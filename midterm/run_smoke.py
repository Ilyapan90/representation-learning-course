"""Run the whole Part A pipeline on a toy problem: python run_smoke.py

The quick check. It runs, in order, the six chains of run_chain.py on a toy
problem (10 classes, short runs, everything under smoke_outputs/): the
pilots chain, the tuning chain, the interruption and resume of the toy run
r18_dae_full, the finals chain, the chain second_seed (it writes nothing when
V2_SECOND_SEED is empty), the toy configs of the evidence runs, the test lock
of the set sm, the freeze, the test chain and the chain evidence (nothing when
V2_EVIDENCE is empty); the settings V2_HALF_LENGTH_LR, V2_SECOND_SEED and
V2_EVIDENCE keep their real values. Then it writes the tables and figures and
a compiled copy of the report in smoke_outputs/report_v2/, and prints a table
of expected and found results per result group, the resume line, the line
"TOY ENCODER <encoder> (<source>)", the assets written, "TEST DISCIPLINE: OK",
the wall time and "SMOKE OK" or the list of problems. The exit code is 0 only
for "SMOKE OK". It takes no argument.
"""

# =============================================================================
# SECTION 1: Imports and arguments
# What: the imports, and a parser without arguments, so that -h prints what
#       the script does and an unknown argument is refused. The steps of
#       sections 2 to 4 run with this same Python interpreter.
# Why:  the quick check calls exactly the scripts a real run calls, so it
#       tests the real code, names and order.
# =============================================================================
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import yaml

import config

parser = argparse.ArgumentParser(description="Run the whole pipeline on a toy problem.")
parser.parse_args()

started_at = time.time()
python = sys.executable

# =========================================================================
# SECTION 2: The steps of the toy path
# What: the steps in order, each a command with the exit codes it may end
#       with: 1 the pilots chain; 2 the tuning chain; 3 the toy run
#       r18_dae_full started on its own, which interrupts itself after
#       epoch 1 (exit code 75); 4 the finals chain, whose queue continues
#       that run from its resume file (with V2_HALF_LENGTH_LR ["sup"] it
#       includes the toy run of ft_half_lr_tiny with its two rates, the
#       learning-rate check at half length); 4b the chain second_seed (with
#       V2_SECOND_SEED empty it writes no config and skips its queues); 4c
#       the toy configs of the evidence runs (none when V2_EVIDENCE is
#       empty); 5 the test configs of the set sm, which must be refused (no
#       freeze file exists for sm); 6 the freeze of r18, then the test
#       chain; 6c the chain evidence, so that the toy evidence runs train
#       after the toy freeze and the toy test read, as the real ones did.
#       Step 7 (tables, figures, the report) follows in section 3b.
# Why:  the toy path runs the same chains a real set runs, so it tests
#       their names, order and hand-overs; steps 3 and 5 show that the
#       resume path and the test lock work before a long run relies on
#       them.
# =========================================================================
v2_results = os.path.join("smoke_outputs", "results")
dae_full_config = os.path.join("configs", "smoke", "v2", "r18", "pretrain", "r18_dae_full.yaml")
dae_full_result = os.path.join(v2_results, "v2_pretrain", "r18_dae_full.json")
v2_steps = [  # (step name, command, "zero", "interrupt" or "refused")
    ("1 pilots chain", [python, "run_chain.py", "pilots", "--smoke"], "zero"),
    ("2 tuning chain", [python, "run_chain.py", "tuning", "--set", "r18", "--smoke"], "zero"),
    ("3 interrupted run r18_dae_full", [python, "train.py", "--config", dae_full_config], "interrupt"),
    ("4 finals chain", [python, "run_chain.py", "finals", "--set", "r18", "--smoke"], "zero"),
    ("4b second seed chain", [python, "run_chain.py", "second_seed", "--set", "r18", "--smoke"], "zero"),
    ("4c evidence configs", [python, "make_configs_v2.py", "evidence", "--set", "r18", "--smoke"], "zero"),
    ("5 test lock of the set sm", [python, "make_configs_v2.py", "test", "--set", "sm", "--smoke"], "refused"),
    ("6a freeze", [python, "decide_v2.py", "freeze", "--set", "r18", "--smoke"], "zero"),
    ("6b test chain", [python, "run_chain.py", "test", "--set", "r18", "--smoke"], "zero"),
    ("6c evidence chain", [python, "run_chain.py", "evidence", "--set", "r18", "--smoke"], "zero"),
]
problems = []

# =========================================================================
# SECTION 3: Run the steps, stopping at the first failure
# What: runs each step; its output goes straight to the terminal. A
#       "zero" step must exit with 0. Step 3 must exit with 75; exit code
#       0 is accepted only when its results file, written during this
#       quick check, says the run was resumed (a resume file left by an
#       aborted quick check before it). Step 5 must exit with a non-zero code.
# Why:  a later step needs the files of the earlier ones, so going on
#       after a failure would only add confusing follow-up errors.
# =========================================================================
for step_name, command, expected in v2_steps:
    print(f"===== smoke step {step_name}: {' '.join(command[1:])}", flush=True)
    exit_code = subprocess.run(command).returncode
    if expected == "zero":
        passed = exit_code == 0
    elif expected == "refused":
        passed = exit_code != 0
        print(f"step {step_name}: exit code {exit_code} (a non-zero code is expected)", flush=True)
    else:
        passed = exit_code == 75
        if exit_code == 0 and os.path.exists(dae_full_result) and os.path.getmtime(dae_full_result) >= started_at:
            with open(dae_full_result) as f:
                passed = json.load(f)["summary"].get("resumed_from_epoch") is not None
        print(f"step {step_name}: exit code {exit_code} (75 is expected)", flush=True)
    if not passed:
        problems.append(f"step '{step_name}' ended with exit code {exit_code}: {' '.join(command[1:])}")
        break

# =========================================================================
# SECTION 3b: Step 7, the tables, the figures and the report
# What: after steps 1 to 6 passed: make_tables_v2.py and make_figures_v2.py
#       write the 27 assets of the set r18 (one more, tab_seeds.tex, when
#       V2_SECOND_SEED lists "ae_dae", one more, tab_evidence.tex, when
#       V2_EVIDENCE lists "sup_strong") into
#       smoke_outputs/report_v2/assets_v2/ (the table script's output is
#       shown and kept to find its test discipline line); then
#       report/part_a_report_v2.tex and report/references.bib are copied
#       into smoke_outputs/report_v2/ and compiled there with latexmk -g,
#       its output in smoke_outputs/report_v2/latexmk.out. The compile
#       counts as failed when the PDF is older than the start of the quick
#       check. Skipped with a notice when latexmk is missing.
# Why:  the report's source must compile with every generated asset in
#       place, without touching report/assets_v2/. -g forces the compile,
#       so a repeat in the same folder with identical toy assets rebuilds
#       the PDF all the same.
# =========================================================================
v2_report = os.path.join("smoke_outputs", "report_v2")
v2_assets = os.path.join(v2_report, "assets_v2")
discipline_line = None
if not problems:
    print("===== smoke step 7 tables, figures and report", flush=True)
    tables = subprocess.run([python, "make_tables_v2.py", "--set", "r18", "--results", v2_results, "--out", v2_assets],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(tables.stdout, end="", flush=True)
    discipline_line = next((line for line in tables.stdout.splitlines() if line.startswith("TEST DISCIPLINE")), None)
    if tables.returncode != 0:
        problems.append(f"step '7 tables' ended with exit code {tables.returncode}: make_tables_v2.py")
    exit_code = subprocess.run([python, "make_figures_v2.py", "--set", "r18", "--results", v2_results, "--out", v2_assets]).returncode
    if exit_code != 0:
        problems.append(f"step '7 figures' ended with exit code {exit_code}: make_figures_v2.py")
if not problems:
    if shutil.which("latexmk") is None:
        print("NOTICE: latexmk is not installed; the report was not compiled")
    else:
        for name in ("part_a_report_v2.tex", "references.bib"):
            shutil.copy(os.path.join("report", name), os.path.join(v2_report, name))
        with open(os.path.join(v2_report, "latexmk.out"), "w") as log:
            exit_code = subprocess.run(["latexmk", "-g", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "part_a_report_v2.tex"],
                                       cwd=v2_report, stdout=log, stderr=subprocess.STDOUT).returncode
        pdf_path = os.path.join(v2_report, "part_a_report_v2.pdf")
        if exit_code != 0 or not os.path.exists(pdf_path) or os.path.getmtime(pdf_path) < started_at:
            problems.append(f"the report did not compile (exit code {exit_code}), see {v2_report}/latexmk.out")
        else:
            print(f"report compiled: {pdf_path}")

# =========================================================================
# SECTION 4: What exists after the run, and the verdict
# What: per result group, the runs expected (one per toy config file under
#       configs/smoke/v2/pilot and configs/smoke/v2/r18, grouped by the
#       GROUP the file names) and the results files written during this
#       quick check; then that r18_dae_full was resumed after epoch 1 and
#       has a history of epochs 1 to 4; then the toy encoder and its
#       source from smoke_outputs/v2_decisions/pilots.json ("variant");
#       the assets of step 7 written during this run (all 27 must be
#       there, tab_seeds.tex as well when V2_SECOND_SEED lists "ae_dae",
#       and tab_evidence.tex as well when V2_EVIDENCE lists "sup_strong":
#       29 with the settings of config.py) and the test discipline line of
#       make_tables_v2.py, which must read "TEST DISCIPLINE: OK"; the wall
#       time; the verdict.
# Why:  only files newer than the start count, so a result left by another
#       quick check can never hide a failure. The toy encoder is
#       printed so that it can be compared with the encoder that the variant
#       rule chose for the reported runs. Toy configs of the set sm are not
#       counted: only a separate check writes them. The groups of the
#       learning-rate check at half length (v2_ft_half_lr_tiny), of the
#       second seed (v2_second_seed_a, v2_second_seed_b), of the rule for
#       a shorter run (v2_ft_short_tiny, v2_ft_short_cifar) and of the
#       evidence runs (v2_evidence) are counted like every other group,
#       from their toy configs.
# =========================================================================
expected_runs = {}  # group -> list of run names
for root in (os.path.join("configs", "smoke", "v2", "pilot"), os.path.join("configs", "smoke", "v2", "r18")):
    for path in sorted(glob.glob(os.path.join(root, "**", "*.yaml"), recursive=True)):
        with open(path) as f:
            settings = yaml.safe_load(f)
        expected_runs.setdefault(settings["GROUP"], []).append(settings["RUN_NAME"])
print("\ngroup                       expected  found")
for group in sorted(expected_runs):
    names = expected_runs[group]
    found = [n for n in names if os.path.exists(os.path.join(v2_results, group, f"{n}.json"))
             and os.path.getmtime(os.path.join(v2_results, group, f"{n}.json")) >= started_at]
    print(f"{group:<27} {len(names):>8}  {len(found):>5}")
    if len(found) != len(names):
        problems.append(f"group {group}: {len(found)} of {len(names)} results written")
if not expected_runs:
    problems.append("no toy config was found")

if os.path.exists(dae_full_result):
    with open(dae_full_result) as f:
        dae_full = json.load(f)
    resumed_from = dae_full["summary"].get("resumed_from_epoch")
    epochs = [row["epoch"] for row in dae_full["history"]]
    print(f"\nresume: r18_dae_full resumed_from_epoch {resumed_from}, history epochs {epochs}")
    if resumed_from != 1 or epochs != [1, 2, 3, 4]:
        problems.append(f"r18_dae_full: resumed_from_epoch {resumed_from} and epochs {epochs}, "
                        "expected 1 and [1, 2, 3, 4]")
else:
    problems.append(f"r18_dae_full has no results file ({dae_full_result})")

pilots_file = os.path.join("smoke_outputs", "v2_decisions", "pilots.json")
variant = {}
if os.path.exists(pilots_file):
    with open(pilots_file) as f:
        variant = json.load(f).get("variant", {})
if variant:
    print(f"TOY ENCODER {variant['encoder']} ({variant['source']})")
else:
    problems.append(f"no 'variant' in {pilots_file}")

# The assets written during this run (20 tables, numbers.tex, 6 figures) and the test discipline.
expected_v2_assets = ["numbers.tex"] + [f"tab_{name}.tex" for name in (
    "hyperparameters", "main_tiny", "main_cifar", "gaps", "standard_short", "standard", "gaps_cifar", "overfit", "bn",
    "bn_checks", "variant", "trials", "lr", "alternatives", "layers", "knn_weighting", "bootstrap", "ranks", "per_class",
    "robustness")]
expected_v2_assets += [f"fig_{name}.pdf" for name in ("recon_vs_knn", "label_efficiency", "bn_curves", "retrieval", "robustness", "curves")]
if "ae_dae" in config.V2_SECOND_SEED:
    expected_v2_assets.append("tab_seeds.tex")  # the second seed
if "sup_strong" in config.V2_EVIDENCE:
    expected_v2_assets.append("tab_evidence.tex")  # the evidence runs
fresh_v2_assets = sorted(os.path.basename(p) for p in glob.glob(os.path.join(v2_assets, "*")) if os.path.getmtime(p) >= started_at)
print(f"\nassets written ({len(fresh_v2_assets)} of {len(expected_v2_assets)}): " + ", ".join(fresh_v2_assets))
for name in expected_v2_assets:
    if name not in fresh_v2_assets:
        problems.append(f"asset {name} was not written")
if discipline_line == "TEST DISCIPLINE: OK":
    print(discipline_line)
else:
    problems.append(f"the test discipline was not confirmed ({discipline_line or 'no line from make_tables_v2.py'})")

minutes, seconds = divmod(int(time.time() - started_at), 60)
print(f"wall time {minutes:02d}:{seconds:02d}")
if problems:
    print("SMOKE FAILED:")
    for problem in problems:
        print("  " + problem)
    sys.exit(1)
print("SMOKE OK")
sys.exit(0)
