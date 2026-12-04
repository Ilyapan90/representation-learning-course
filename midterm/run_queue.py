"""Run many configs one after another: python run_queue.py <folders or files...> [--status] [--force]

Each config runs as its own train.py process, with everything it prints
appended to <OUTPUT_ROOT>/logs/<RUN_NAME>.log. A run whose results file exists
is skipped, so a stopped queue is restarted by running the same command again.
--status only reports DONE, STARTED or PENDING for each config.
"""

# =============================================================================
# SECTION 1: Imports and arguments
# What: the standard library, load_config, and the command-line arguments.
# Why:  the queue reads each config only to find its results and log files;
#       the run itself happens in a separate process.
# =============================================================================
import argparse
import glob
import json
import os
import subprocess
import sys
import time

from helpers.load_config import load_config

parser = argparse.ArgumentParser(description="Run configs one after another, or report their status.")
parser.add_argument("paths", nargs="+", help="config folders (every *.yaml inside, by name) or single config files")
parser.add_argument("--status", action="store_true", help="only report DONE / STARTED / PENDING; start nothing")
parser.add_argument("--force", action="store_true", help="run a config even if its results file exists")
args = parser.parse_args()

# =============================================================================
# SECTION 2: The list of config files
# What: folders become their *.yaml files sorted by name; files stay as they
#       are; everything in the order given.
# Why:  sorted names run the search trials round by round (r18_search_r0_*
#       first), so a queue stopped early leaves complete, balanced rounds.
# =============================================================================
config_files = []
for path in args.paths:
    if os.path.isdir(path):
        config_files += sorted(glob.glob(os.path.join(path, "*.yaml")))
    else:
        config_files.append(path)

# =============================================================================
# SECTION 3: Report or run each config
# What: for each file: load it (a file that cannot be loaded counts as a
#       failed run); with --status print DONE (duration and headline number),
#       STARTED (a log but no results: running, failed or interrupted; with
#       the last log line) or PENDING. Otherwise skip a finished run, or start
#       train.py with the same Python, append its output to the run's log
#       after a header line, wait, and print DONE or FAILED.
# Why:  one process per run gives every run a clean start, returns its memory
#       when it ends, and a crash cannot take the queue down: a failed run is
#       reported and the queue goes on.
# =============================================================================
done, skipped, failed = 0, 0, []
for config_file in config_files:
    try:
        cfg = load_config(config_file)
    except Exception as error:  # a broken file is reported like a failed run
        print(f"FAILED {config_file}: cannot load it ({type(error).__name__}: {error})", flush=True)
        failed.append(config_file)
        continue
    run_name = cfg["RUN_NAME"]
    results_file = os.path.normpath(os.path.join(cfg["OUTPUT_ROOT"], "results", cfg["GROUP"], f"{run_name}.json"))
    log_file = os.path.normpath(os.path.join(cfg["OUTPUT_ROOT"], "logs", f"{run_name}.log"))

    # --- Status only -----------------------------------------------------------
    if args.status:
        if os.path.exists(results_file):
            record = json.load(open(results_file))
            minutes, seconds = divmod(int(record["duration_seconds"]), 60)
            summary = record["summary"]
            headline = ""
            for key in ("val_knn_top1", "test_top1", "val_top1", "val_cosine_top1", "clean_top1"):
                if summary.get(key) is not None:
                    headline = f" | {key} {summary[key]:.2f}"
                    break
            print(f"DONE     {run_name} in {minutes:02d}:{seconds:02d}{headline}", flush=True)
        elif os.path.exists(log_file):
            lines = [line.strip() for line in open(log_file, errors="replace") if line.strip()]
            print(f"STARTED  {run_name} | last log line: {lines[-1] if lines else '(empty)'}", flush=True)
        else:
            print(f"PENDING  {run_name}", flush=True)
        continue

    # --- Skip a finished run -------------------------------------------------------
    if os.path.exists(results_file) and not args.force:
        print(f"SKIP {run_name} (done)", flush=True)
        skipped += 1
        continue

    # --- Run it as a separate process ------------------------------------------------
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    started = time.time()
    with open(log_file, "a") as log:
        log.write(f"===== {time.strftime('%Y-%m-%d %H:%M:%S')} start: train.py --config {config_file}\n")
        log.flush()
        exit_code = subprocess.run([sys.executable, "train.py", "--config", config_file],
                                   stdout=log, stderr=subprocess.STDOUT).returncode
    minutes, seconds = divmod(int(time.time() - started), 60)
    if exit_code == 0:
        print(f"DONE {run_name} in {minutes:02d}:{seconds:02d}", flush=True)
        done += 1
    else:
        print(f"FAILED {run_name} (exit code {exit_code}), see {log_file}", flush=True)
        failed.append(run_name)

# =============================================================================
# SECTION 4: Summary and exit code
# What: prints "N done, M skipped, K failed" (with the failed names) and exits
#       with code 0 only if nothing failed.
# Why:  whoever launched the queue in the background learns from the exit
#       code alone whether every run succeeded.
# =============================================================================
if not args.status:
    line = f"{done} done, {skipped} skipped, {len(failed)} failed"
    print(line + (": " + ", ".join(failed) if failed else ""), flush=True)
sys.exit(1 if failed else 0)
