"""update_decisions: store one decision under its key in a decision file, never silently changing an earlier one."""

# =============================================================================
# SECTION 1: Imports
# What: json and os.
# Why:  a decision file is plain JSON, written through a temporary file.
# =============================================================================
import json
import os


# =============================================================================
# SECTION 2: Read, compare, write
# What: reads the JSON file (an empty one when it does not exist); if the key
#       already holds a different value it refuses with a ValueError, unless
#       replace is true; otherwise it stores the value and writes the whole
#       file to a temporary name and renames it over the old one.
# Why:  a decision that later stages build on must not change behind their
#       back, so changing a stored key is an error. Storing the same value
#       again is accepted, so a chain that stopped can simply be started
#       again. The value is compared after a trip through JSON, so a tuple and
#       a list, or a whole-number float and its JSON text, count as the same.
#       The rename means a crash never leaves half a file. replace=True is
#       used only by toy runs, whose decisions may be redone.
# =============================================================================
def update_decisions(path: str, key: str, value, replace: bool = False) -> None:
    decisions = {}
    if os.path.exists(path):
        with open(path) as f:
            decisions = json.load(f)
    stored_form = json.loads(json.dumps(value))
    if key in decisions and decisions[key] != stored_form and not replace:
        raise ValueError(f"{path}: the key {key!r} already holds a different value; it is not replaced")
    decisions[key] = stored_form
    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(decisions, f, indent=1, allow_nan=False)
    os.replace(path + ".tmp", path)
