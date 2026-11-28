"""save_results: write the results file of one run, results/<GROUP>/<RUN_NAME>.json."""

# =============================================================================
# SECTION 1: Imports
# What: the standard library and the packages whose versions are recorded.
# Why:  the versions go into every results file, so a number can be traced
#       to the software that produced it.
# =============================================================================
import json
import os
import platform
import time

import numpy
import pytorch_lightning
import torch
import torchmetrics
import torchvision


# =============================================================================
# SECTION 2: Assemble and write the results file
# What: puts the run's identity, its complete settings, seed, times, device,
#       package versions, TensorBoard folder, per-epoch history and summary
#       into one JSON file under <OUTPUT_ROOT>/results/<GROUP>/, and returns
#       its path.
# Why:  the file's existence means the run finished: the queue skips runs
#       that have one, and the tables and figures read only these files. It
#       is written under a temporary name and renamed, so a crash never
#       leaves half a file. A diverged trial has not-a-number losses; JSON has
#       no such value, so they are written as null and the file stays valid.
# =============================================================================
def save_results(cfg, summary, history, started_at, config_file, tb_log_dir) -> str:
    # --- Step 1: the record ---------------------------------------------------
    finished_at = time.time()
    record = {
        "run_name": cfg["RUN_NAME"],
        "group": cfg["GROUP"],
        "mode": cfg["MODE"],
        "config_file": config_file,
        "config": cfg,
        "seed": cfg["SEED"],
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(started_at)),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(finished_at)),
        "duration_seconds": finished_at - started_at,
        "device": cfg["EVAL_DEVICE"],
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "pytorch_lightning": pytorch_lightning.__version__,
            "torchmetrics": torchmetrics.__version__,
            "numpy": numpy.__version__,
        },
        "tb_log_dir": tb_log_dir,
        "history": history,
        "summary": summary,
    }

    # --- Step 2: not-a-number becomes null ---------------------------------------
    # What: write the record to text (where Python spells NaN and infinity as
    #       NaN and Infinity), read it back with those words turned into None,
    #       and write it again.
    # Why:  the standard json module's parse_constant hook is called for exactly
    #       those words, so no value elsewhere in the record can be affected.
    text = json.dumps(record, indent=1, default=str)
    record = json.loads(text, parse_constant=lambda word: None)

    # --- Step 3: write atomically ----------------------------------------------
    path = os.path.normpath(os.path.join(cfg["OUTPUT_ROOT"], "results", cfg["GROUP"], f"{cfg['RUN_NAME']}.json"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(record, f, indent=1, allow_nan=False)
    os.replace(path + ".tmp", path)
    return path
