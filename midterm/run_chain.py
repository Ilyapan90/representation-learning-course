"""Run a fixed list of steps from one stop to the next: python run_chain.py <chain> [--set S] [--smoke]

A chain is a list of steps, each a call of make_configs_v2.py, run_queue.py or
decide_v2.py with this same Python interpreter. At the end of a chain the
decisions are read by hand before the next chain is started. There are six
chains:
- "pilots": the pilot configs, the four pilot folders, the batch-norm
  decision, the variant runs and the variant rule (no --set);
- "tuning" (--set S): the final variant, the search, the learning-rate
  bracket and the one-setting alternatives of the two autoencoders, up to the
  configs of their final runs;
- "finals" (--set S): the final pretraining runs and their doubles, the
  fine-tuning cells of Tiny-ImageNet and of CIFAR-100 (with the reruns of
  the rule for a shorter run after the doubles of each dataset), the linear
  probes, the shorter-encoder evaluations, the frozen-encoder evaluations,
  the severity pilot and the decision "standard" (after it, decide_v2.py
  freeze is called by hand);
- "test" (--set S): the test configs and the four test folders (after the
  freeze);
- "second_seed" (--set S): the second seed of the AE and the DAE and their
  evaluations (after the finals chain; it feeds no decision);
- "evidence" (--set S): the three hold-out-only evidence runs (after the
  test chain; it feeds no decision).
With V2_HALF_LENGTH_LR ["sup"] (the learning-rate check at half length) the
finals chain also runs the half-length rates of the scratch 100%
Tiny-ImageNet cell, and with V2_PRETRAIN_SECOND_DOUBLE ["dae"] the second
doubling of the DAE.
It prints one line per step with the clock time, stops at the first step
that fails, and ends with "CHAIN <name> OK".
"""

# =============================================================================
# SECTION 1: Imports, arguments and the settings that shape the chains
# What: reads the chain's name, --set and --smoke; refuses a set chain
#       without --set; reads V2_TRANSFER_PROCEDURE and V2_HALF_LENGTH_LR from
#       config.py (with the toy overrides for --smoke) and names the folder
#       the configs are in. The chains finals, second_seed and evidence first
#       check that V2_HALF_LENGTH_LR, V2_SECOND_SEED,
#       V2_PRETRAIN_SECOND_DOUBLE and V2_EVIDENCE hold values whose code
#       exists (extended_lists_message: the learning-rate check at half
#       length, the second seed, the second doubling of the DAE and the
#       evidence runs only) and stop with exit code 1 before any step
#       otherwise.
# Why:  the CIFAR-100 cells run their middle steps (alternatives, half runs,
#       augmentation choice) only in the "full" procedure, and the scratch
#       100% Tiny-ImageNet cell its half-length rates only with
#       V2_HALF_LENGTH_LR ["sup"]; the chain must ask for exactly the
#       configs make_configs_v2.py writes.
# =============================================================================
import argparse
import glob
import os
import subprocess
import sys
import time

import config
from helpers.extended_lists_message import extended_lists_message

parser = argparse.ArgumentParser(description="Run a fixed list of steps from one stop to the next.")
parser.add_argument("chain", choices=["pilots", "tuning", "finals", "test", "second_seed", "evidence"],
                    help="which chain to run")
parser.add_argument("--set", dest="set_name", choices=["r18", "sm"], default=None, help="the set of a set chain")
parser.add_argument("--smoke", action="store_true", help="the toy chain: toy configs, toy results, --force on every queue")
args = parser.parse_args()
S = args.set_name
if args.chain != "pilots" and S is None:
    print(f"Stopped: the chain {args.chain} needs --set. Nothing was run.")
    sys.exit(1)
recipe = {name: getattr(config, name) for name in dir(config) if name.isupper()}
if args.smoke:
    recipe.update(config.SMOKE_OVERRIDES)
    recipe.update(config.SMOKE_OVERRIDES_V2)
procedure = recipe["V2_TRANSFER_PROCEDURE"]
half_lr_sup = "sup" in recipe["V2_HALF_LENGTH_LR"]
if args.chain in ("finals", "second_seed", "evidence") and extended_lists_message(recipe) is not None:
    print(extended_lists_message(recipe))
    sys.exit(1)
config_root = os.path.join("configs", "smoke", "v2") if args.smoke else os.path.join("configs", "v2")

# =============================================================================
# SECTION 2: The steps of every chain
# What: lists the steps in order as (kind, argument, extra arguments):
#       "make" a stage, "queue" a folder (relative to the config root, so
#       <S>/<folder> for a set), "decide" a decision. Set steps carry --set S,
#       cell steps also --dataset D. The cell part is the same for both
#       datasets, except that CIFAR-100 in the "reduced" procedure skips the
#       alternatives, the half runs and the augmentation choice. With
#       V2_HALF_LENGTH_LR ["sup"] three steps follow decide ft_aug of tiny:
#       make ft_half_lr, queue ft_half_lr_tiny, decide ft_half_lr.
#       With V2_PRETRAIN_SECOND_DOUBLE listing a model two steps follow
#       queue pretrain_double: make pretrain_double2, queue pretrain_double2.
#       In the cell part of each dataset, between queue ft_double_<D> and
#       decide ft_models, two steps: make ft_short, queue ft_short_<D> (the
#       reruns of the rule for a shorter run). With the settings of
#       config.py the finals chain has 59 steps (57 with
#       V2_PRETRAIN_SECOND_DOUBLE []).
#       The chain second_seed writes its configs and runs its two folders in
#       order. The chain evidence writes the configs of the evidence runs and
#       runs their folder.
# Why:  the steps are fixed here, so the order cannot be changed by hand at
#       run time. One list in one place is also what docs/run_chain.txt
#       describes step by step.
# =============================================================================
set_flag = ["--set", S] if S is not None else []
if args.chain == "pilots":
    steps = [
        ("make", "pilots", []),
        ("queue", "pilot/init", []),
        ("queue", "pilot/untrained", []),
        ("queue", "pilot/timing", []),
        ("queue", "pilot/bn", []),
        ("decide", "bn", []),
        ("make", "variant", []),
        ("queue", "pilot/variant", []),
        ("decide", "variant", []),
    ]
elif args.chain == "tuning":
    steps = [
        ("decide", "variant_final", set_flag),
        ("make", "search", set_flag),
        ("queue", f"{S}/search", []),
        ("decide", "search", set_flag),
        ("make", "bracket", set_flag),
        ("queue", f"{S}/bracket", []),
        ("decide", "pretrain_lr", set_flag),
        ("make", "pretrain_alt", set_flag),
        ("queue", f"{S}/pretrain_alt", []),
        ("decide", "pretrain_recipe", set_flag),
        ("make", "pretrain", set_flag),
    ]
elif args.chain == "finals":
    steps = [
        ("make", "pretrain", set_flag),
        ("queue", f"{S}/random_init", []),
        ("queue", f"{S}/pretrain", []),
        ("decide", "pretrain_t3", set_flag),
        ("make", "pretrain_double", set_flag),
        ("queue", f"{S}/pretrain_double", []),
    ]
    if recipe["V2_PRETRAIN_SECOND_DOUBLE"]:
        steps += [
            ("make", "pretrain_double2", set_flag),
            ("queue", f"{S}/pretrain_double2", []),
        ]
    steps += [("decide", "pretrain_models", set_flag)]
    for D in ("tiny", "cifar"):
        cell_flag = set_flag + ["--dataset", D]
        steps += [
            ("make", "ft_tune", cell_flag),
            ("queue", f"{S}/ft_tune_{D}", []),
            ("decide", "ft_lr", cell_flag),
        ]
        if D == "tiny" or procedure == "full":
            steps += [
                ("make", "ft_alt", cell_flag),
                ("queue", f"{S}/ft_alt_{D}", []),
                ("decide", "ft_recipe", cell_flag),
                ("make", "ft_half", cell_flag),
                ("queue", f"{S}/ft_half_{D}", []),
                ("decide", "ft_aug", cell_flag),
            ]
        if D == "tiny" and half_lr_sup:
            steps += [
                ("make", "ft_half_lr", cell_flag),
                ("queue", f"{S}/ft_half_lr_{D}", []),
                ("decide", "ft_half_lr", cell_flag),
            ]
        steps += [
            ("make", "ft_full", cell_flag),
            ("queue", f"{S}/ft_{D}", []),
            ("decide", "ft_t3", cell_flag),
            ("make", "ft_double", cell_flag),
            ("queue", f"{S}/ft_double_{D}", []),
            ("make", "ft_short", cell_flag),
            ("queue", f"{S}/ft_short_{D}", []),
            ("decide", "ft_models", cell_flag),
        ]
    steps += [
        ("make", "probe_tune", set_flag),
        ("queue", f"{S}/probe_tune", []),
        ("decide", "probe_lr", set_flag),
        ("make", "probe_alt", set_flag),
        ("queue", f"{S}/probe_alt", []),
        ("decide", "probe_recipe", set_flag),
        ("make", "probe_full", set_flag),
        ("queue", f"{S}/probe", []),
        ("decide", "probe_t3", set_flag),
        ("make", "probe_double", set_flag),
        ("queue", f"{S}/probe_double", []),
        ("decide", "probe_models", set_flag),
        ("make", "pretrain_gain", set_flag),
        ("queue", f"{S}/pretrain_gain", []),
        ("make", "frozen", set_flag),
        ("queue", f"{S}/knn", []),
        ("queue", f"{S}/layer_check", []),
        ("queue", f"{S}/severity_pilot", []),
        ("decide", "standard", set_flag),
    ]
elif args.chain == "second_seed":
    steps = [
        ("make", "second_seed", set_flag),
        ("queue", f"{S}/second_seed_a", []),
        ("queue", f"{S}/second_seed_b", []),
    ]
elif args.chain == "evidence":
    steps = [
        ("make", "evidence", set_flag),
        ("queue", f"{S}/evidence", []),
    ]
else:
    steps = [
        ("make", "test", set_flag),
        ("queue", f"{S}/test_classifier", []),
        ("queue", f"{S}/test_knn", []),
        ("queue", f"{S}/test_retrieval", []),
        ("queue", f"{S}/test_robustness", []),
    ]
python = sys.executable
smoke_flag = ["--smoke"] if args.smoke else []

# =============================================================================
# SECTION 3: Run the steps, stopping at the first failure
# What: for each step builds the command: make_configs_v2.py <stage> and
#       decide_v2.py <decision> with their extra arguments (and --smoke for
#       the toy chain), or run_queue.py <config root>/<folder> (with --force
#       for the toy chain). A queue step whose folder does not exist or holds
#       no config file is skipped with a notice (for example a doubles folder
#       when nothing is doubled). Each step prints a line with the clock time
#       before it starts; its own output goes straight to the terminal. The
#       first step with a non-zero exit code ends the chain with
#       "CHAIN <name> STOPPED at step <k>: <command>" and exit code 1.
# Why:  a later step needs the files of the earlier ones, so going on after a
#       failure would only add confusing follow-up errors. --force is passed
#       only to toy queues, so that a toy chain reruns its toy runs; a real
#       queue never reruns a finished run. A chain that stopped is started again with the same command:
#       config stages rewrite nothing unchanged, the queue skips finished
#       runs, and a decision stored with the same value is accepted.
# =============================================================================
for number, (kind, argument, extra) in enumerate(steps, start=1):
    if kind == "make":
        command = [python, "make_configs_v2.py", argument] + extra + smoke_flag
    elif kind == "decide":
        command = [python, "decide_v2.py", argument] + extra + smoke_flag
    else:
        folder = os.path.join(config_root, argument)
        if not os.path.isdir(folder) or not glob.glob(os.path.join(folder, "*.yaml")):
            print(f"[{time.strftime('%H:%M:%S')}] step {number}/{len(steps)}: skipped, no config file in {folder}",
                  flush=True)
            continue
        command = [python, "run_queue.py", folder] + (["--force"] if args.smoke else [])
    shown = " ".join(command[1:])
    print(f"[{time.strftime('%H:%M:%S')}] step {number}/{len(steps)}: {shown}", flush=True)
    if subprocess.run(command).returncode != 0:
        print(f"CHAIN {args.chain} STOPPED at step {number}: {shown}", flush=True)
        sys.exit(1)

# =============================================================================
# SECTION 4: The end
# What: prints "CHAIN <name> OK" (exit code 0).
# Why:  whoever launched the chain in the background reads the last line or
#       the exit code to learn that every step succeeded.
# =============================================================================
print(f"CHAIN {args.chain} OK", flush=True)
