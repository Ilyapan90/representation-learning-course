"""load_config: the settings of one run, from config.py and the run's YAML file."""

# =============================================================================
# SECTION 1: Imports
# What: the standard deep copy, the YAML reader and the defaults module.
# Why:  config.py holds every default; the YAML file holds what this run
#       changes. Commands run from inside midterm/, so "import config" finds it.
# =============================================================================
import copy

import yaml

import config

# The three settings every config file must state.
REQUIRED_KEYS = ("RUN_NAME", "GROUP", "MODE")


# =============================================================================
# SECTION 2: Merge the defaults and the run's file, and check the result
# What: starts from every upper-case name in config.py, overlays the YAML
#       file, and rejects unknown keys, a missing identity key, and learning
#       rates that are not numbers.
# Why:  an unknown key is almost always a typing mistake; rejecting it stops a
#       run from silently falling back to a default. PyYAML reads "1e-3"
#       (no decimal point) as text, so text in LEARNING_RATES is an error too.
# =============================================================================
def load_config(config_path: str) -> dict:
    # --- Step 1: the defaults ---------------------------------------------
    # What: every upper-case name of config.py, copied.
    # Why:  a deep copy, so a run that changes a list or a dict in its cfg
    #       cannot change the defaults that another part of the code reads.
    cfg = {name: copy.deepcopy(getattr(config, name)) for name in dir(config) if name.isupper()}

    # --- Step 2: read the run's file ----------------------------------------
    # What: the YAML file as a dictionary. An empty file means no overrides.
    # Why:  safe_load returns None for an empty file, which is not an error
    #       by itself; the identity check below reports what is missing.
    with open(config_path) as f:
        overrides = yaml.safe_load(f)
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, dict):
        raise ValueError(f"{config_path}: the file must hold 'NAME: value' lines")

    # --- Step 3: reject unknown keys and overlay the rest -------------------
    # What: every key must exist in config.py.
    # Why:  so "LEARNING_RATE" (a typo for LEARNING_RATES) is an error, not a
    #       setting that nothing reads.
    for key, value in overrides.items():
        if key not in cfg:
            raise KeyError(f"{config_path}: unknown setting {key!r} (not defined in config.py)")
        cfg[key] = value

    # --- Step 4: the identity keys ---------------------------------------
    # What: RUN_NAME, GROUP and MODE must be set by the file.
    # Why:  they name every output of the run, so they have no default.
    for key in REQUIRED_KEYS:
        if cfg[key] is None:
            raise KeyError(f"{config_path}: missing required setting {key!r}")

    # --- Step 5: the learning rates ---------------------------------------
    # What: LEARNING_RATES must be a non-empty list of numbers; they are
    #       stored as floats.
    # Why:  text such as "1e-3" would only fail deep inside the optimiser.
    #       True and False are numbers to Python, so they are rejected by name.
    rates = cfg["LEARNING_RATES"]
    if not isinstance(rates, list) or len(rates) == 0:
        raise ValueError(f"{config_path}: LEARNING_RATES must be a non-empty list, got {rates!r}")
    for rate in rates:
        if isinstance(rate, bool) or not isinstance(rate, (int, float)):
            raise ValueError(f"{config_path}: LEARNING_RATES must hold numbers such as 0.001, got {rate!r}")
    cfg["LEARNING_RATES"] = [float(rate) for rate in rates]
    return cfg
