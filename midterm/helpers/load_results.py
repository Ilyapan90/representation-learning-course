"""load_results: read the results files of one group, or of all groups."""

# =============================================================================
# SECTION 1: Imports
# What: glob, json and os from the standard library.
# Why:  a results file is plain JSON; nothing else is needed to read it.
# =============================================================================
import glob
import json
import os


# =============================================================================
# SECTION 2: Read <results_dir>/<group>/*.json
# What: returns the records (dictionaries) of every results file in the
#       group's folder, sorted by file name; with group=None, those of every
#       group folder. Files beside them that are not results files
#       (selection.json at the top, *_test_top5.npy predictions, half-written
#       *.json.tmp files) are not read. A missing folder gives an empty list.
# Why:  make_configs.py, make_tables.py and make_figures.py all read results
#       the same way, and a missing group must not stop them: the tables
#       print a dash for what is missing.
# =============================================================================
def load_results(results_dir, group=None) -> list:
    pattern = os.path.join(results_dir, group if group is not None else "*", "*.json")
    records = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            records.append(json.load(f))
    return records
