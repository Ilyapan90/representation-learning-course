"""write_config_files: write a list of planned config files, with the second version's header and v1's safety rules."""

# =============================================================================
# SECTION 1: Imports and the header line
# What: os, the YAML writer, and the first line of every file it writes.
# Why:  the header tells a reader that the file is generated and names the
#       script that writes it, so nobody edits it by hand.
# =============================================================================
import os

import yaml

HEADER = "# Written by make_configs_v2.py; regenerate instead of editing by hand.\n"


# =============================================================================
# SECTION 2: Check every planned file, then write the new or changed ones
# What: turns each (path, settings) pair into YAML text; a file whose text is
#       already on disk counts as unchanged. If a real run's file (output
#       root ".") would change while that run's results file exists, it stops
#       before anything is written. Then it writes the new and changed files
#       and prints "<label>: N written, M unchanged".
# Why:  this is v1's check-then-write step of make_configs.py, moved into a
#       helper so that every stage of make_configs_v2.py uses the same rules:
#       a results file must always describe the config that is on disk, so a
#       finished real run's config is never silently rewritten. Toy and pilot
#       configs may be rewritten, because their results are never reported.
#       No file is ever removed. PyYAML writes a config without any list or
#       map on one line in braces, so such a config is written again in block
#       style, one setting per line, as v1 does.
# =============================================================================
def write_config_files(planned: list, label: str) -> None:
    # --- Step 1: the text of every planned file ---------------------------------
    texts = []
    for path, settings in planned:
        body = yaml.safe_dump(settings, sort_keys=False, default_flow_style=None)
        if body.startswith("{"):
            body = yaml.safe_dump(settings, sort_keys=False, default_flow_style=False)
        texts.append((path, settings, HEADER + body))

    # --- Step 2: refuse to change the config of a finished real run ---------------
    for path, settings, text in texts:
        unchanged = os.path.exists(path) and open(path).read() == text
        output_root = settings.get("OUTPUT_ROOT", ".")
        results_file = os.path.join(output_root, "results", settings["GROUP"], f"{settings['RUN_NAME']}.json")
        if not unchanged and output_root == "." and os.path.exists(results_file):
            raise SystemExit(f"Stopped: {path} would change, but its run has finished ({results_file}). Nothing was written.")

    # --- Step 3: write what is new or changed --------------------------------------
    written, unchanged_count = 0, 0
    for path, settings, text in texts:
        if os.path.exists(path) and open(path).read() == text:
            unchanged_count += 1
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)
        written += 1
    print(f"{label}: {written} written, {unchanged_count} unchanged")
