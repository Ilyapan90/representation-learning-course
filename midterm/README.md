# Midterm Part A: denoising autoencoder representations

This folder trains small convolutional autoencoders on Tiny-ImageNet, some of
them as denoising autoencoders (the input is damaged, the target is the clean
image), and measures how useful their 64-number representation is: k-NN,
linear probe, fine-tuning with 1%, 10% and 100% of the labels, transfer to
CIFAR-100, and a robustness test (the bonus). The report is in `report/`.

`OVERVIEW.txt` explains the whole pipeline in plain language. Every code file
has its own explanation in `docs/` (for example `docs/train.txt`,
`docs/helpers/knn_evaluate.txt`).

All commands below are run from inside this `midterm/` folder.

## 1. Requirements

- Python 3.12 (the project was run with 3.12.15).
- Disk: the image caches take 2.3 GB once built; with the downloads, the
  Hugging Face cache and the saved weights, plan for about 4 GB (estimate).
- A GPU is optional. The code picks CUDA or Apple MPS automatically and
  falls back to the CPU, which works but is slow. The durations below were
  measured on an Apple M1 Pro (16 GB) with MPS.
- For the report only: a LaTeX installation with `latexmk`.

## 2. Install

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

`requirements.txt` pins every package the code imports (torch, torchvision,
pytorch-lightning, torchmetrics, tensorboard, matplotlib, datasets, pyyaml,
numpy, pandas) to the versions the results were produced with.

## 3. Data

Nothing to do by hand. The first run that needs a dataset builds its cache in
`dataset/` (not committed):

- Tiny-ImageNet is fetched by the `datasets` package from Hugging Face
  (`zh-plus/tiny-imagenet`, at the revision pinned in `config.py`);
- CIFAR-100 is downloaded by torchvision (169 MB, its checksum is checked).

Both are stored as 64x64 uint8 arrays. The split files in `splits/` (hold-out,
1% and 10% label subsets, channel statistics, class names) are committed, so
every machine uses the same splits.

## 4. Quick check (about 6 minutes)

```bash
python run_smoke.py
```

This runs the complete pipeline on a toy problem: the first 10 classes, 2 or
3 epochs per run, every stage from the search to the robustness test, then
the tables, the figures and the report, all written under `smoke_outputs/`
(not committed, never used by the report). On the M1 Pro it takes about 6
minutes when the GPU is free (06:14 in the run below) and 8 to 9 minutes when
another training queue shares the GPU. A successful end looks like this:

```
group          expected  found
tuning                6      6
final                 2      2
...
robustness            4      4

tables and figures written (16): fig_label_efficiency.pdf, ...
wall time 06:14
SMOKE OK
```

`python run_smoke.py --skip-bonus` leaves out the robustness stage.

## 5. One run

Every run is one config file, started with `train.py`:

```bash
python train.py --config configs/smoke/tuning/tune_r0_gaussian.yaml
```

(a toy run, a few seconds). The real runs work the same way, for example
`configs/tuning/tune_r0_gaussian.yaml` (one search trial, about 3.5 minutes).
A run writes:

- `results/<group>/<run name>.json`: its settings, its history per epoch and
  its summary numbers (the toy runs write under `smoke_outputs/` instead);
- `logs/<run name>.log` when it is started through `run_queue.py`;
- `tb_logs/<group>/<run name>/`: TensorBoard curves and reconstruction images;
- weights, when the config asks for them: `encoders/`, `classifiers/`,
  `checkpoints/` (not committed).

The last line it prints is `Results written to <path>`.

## 6. Everything, in order

```bash
python make_configs.py tuning      && python run_queue.py configs/tuning configs/repro
python make_configs.py final       && python run_queue.py configs/final configs/random_init configs/pilot
python make_configs.py evaluation  && python run_queue.py configs/finetune configs/knn configs/linear_probe configs/layer_check configs/retrieval
python make_configs.py bonus       && python run_queue.py configs/pilot configs/robustness_pilot configs/robustness
python make_tables.py && python make_figures.py
cd report && latexmk -pdf part_a_report.tex
```

| Line | What it does | Duration on the M1 Pro |
|---|---|---|
| tuning | 30 search trials, 10 epochs each, then the reproduction check (one trial repeated under another name) | measured: 3 min 20 s to 4 min per trial, about 2 hours in all; the reproduction run 3 min 51 s |
| final | selects the DAE, trains it and the plain AE for 50 epochs, saves a random-init encoder, runs the pilots | measured: 16 to 18 minutes per final run, about 37 minutes in all |
| evaluation | fine-tuning (18 runs), k-NN (8), linear probes (8), layer check (4), retrieval (1) | measured: about 1 hour 56 minutes (fine-tuning 1 hour 43 minutes of it) |
| bonus | two severity pilots on the hold-out (`configs/pilot/pilot5_robust_random.yaml` with the random-init probe, `configs/robustness_pilot/` with the supervised probe), then the robustness test of four encoders | measured: under 1 minute per pilot; the four test runs about 3 minutes |
| tables, figures, report | | seconds |

The two robustness pilots check on the hold-out that the damage levels are
neither too mild nor too harsh before any test image is used. There are two
because the random-init probe (about 5% accuracy) proved too weak a gauge;
the supervised probe is the reference model, not one of the two models the
bonus compares. The second pilot has its own folder, `configs/robustness_pilot/`,
because it needs the supervised probe of the evaluation stage, and its result
is kept with the other results in `results/robustness_pilot/`.

`configs/timing/` holds a one-epoch timing trial that was run once, with
`python train.py --config configs/timing/timing_pretrain_one_epoch.yaml`, to
estimate how long the search would take; no result depends on it.

`make_configs.py` writes the config files of a stage; `run_queue.py` runs
them one after another, each as its own `train.py` process, and skips every
run whose results file already exists. `make_configs.py final` reads the
tuning results, so it must run after the tuning queue; `bonus` reads
`results/selection.json`, written by `final`. To see how far a queue is:

```bash
python run_queue.py configs/tuning --status
```

The config files and the results are committed. Running these lines in this
folder therefore only regenerates the same config files (reported as
"unchanged") and skips the finished runs. The pilots under `pilot_outputs/`
are not committed, so on a fresh clone they run again (a few minutes); they
need no saved weights. The weights are not committed, so an evaluation run
needs its pretraining run to be repeated first.

**Reproducing everything from nothing.** Work in a copy that has no
`results/` folder (moving the folder aside is enough) and run the same lines.
Numbers from another machine differ slightly from the committed ones (GPU
arithmetic is not exactly repeatable), so the search may pick a different
trial there. Do not use `run_queue.py --force` on real runs: a re-run tuning
trial next to committed final results is exactly the mismatch that
`make_configs.py final` refuses.

## 7. Looking at the results

- `results/`: one JSON file per run, `selection.json`, and the test
  predictions (`*_test_top5.npy`) used by the bootstrap.
- `logs/`: one text log per run.
- TensorBoard curves and reconstruction images:

  ```bash
  tensorboard --logdir tb_logs
  ```

  then open the address it prints (http://localhost:6006 by default).

## 8. Folder map

```
midterm/
  README.md              this file
  OVERVIEW.txt           plain-language explanation of the whole pipeline
  requirements.txt       pinned packages
  train.py               the launcher: python train.py --config <file>
  config.py              every setting and its default
  model.py               DenoisingAutoEncoder and EncoderClassifier
  datamodule.py          ImageDataModule: caches, splits, batches
  callbacks.py           printing, per-epoch metrics, k-NN monitor
  make_configs.py        writes the config files of each stage
  run_queue.py           runs many configs one after another; --status
  run_smoke.py           the whole pipeline on a toy problem
  colab_launcher_shadow.ipynb   thin Colab launcher: toy run and quick check of the second version
  make_tables.py         results -> LaTeX tables and numbers
  make_figures.py        results -> figures
  helpers/               one function per file, named after the function (19 files)
  docs/                  one .txt per code file, same relative path
  configs/               one YAML file per run, one folder per group
                         (configs/robustness_pilot/: the supervised-probe severity pilot);
                         configs/dev/ (hand-written toy configs) and
                         configs/smoke/ (generated toy copies of every stage)
  splits/                split files, channel statistics, class names
  report/                part_a_report.tex, references.bib, assets/ (generated)
  --- created by runs ---
  dataset/               image caches and the CIFAR-100 download (not committed)
  results/               one JSON per run (robustness_pilot/ included), selection.json, test predictions
  logs/                  one text log per run
  tb_logs/               TensorBoard
  encoders/ classifiers/ checkpoints/     weights (not committed)
  smoke_outputs/ pilot_outputs/           toy, pilot and timing runs (not committed)
```

## 9. Reproducibility notes

- Seeds: every run seeds everything with `SEED` (42) at its start and before
  each learning rate; the splits, the search, the validation corruption, the
  retrieval queries, the robustness test and the bootstrap each have their
  own fixed seed in `config.py`.
- The split files are saved once and committed, so the splits never depend on
  the machine.
- Package versions are pinned in `requirements.txt`; every results file also
  records the versions and the device it ran with.
- On a GPU, two runs with the same seed can differ slightly, because some GPU
  operations are not bit-for-bit repeatable. The reproduction check
  (`configs/repro/`) repeats one search trial to measure that difference.
- The test split is read only by the final evaluation configs
  (`USE_TEST_SPLIT: true`). All choices (search, learning rates, epochs, the
  probe's layer) are made on the validation hold-out.

## 10. Optional on macOS: long queues in the background

A long queue can run in its own terminal window, with its output in a file,
while `caffeinate -i` keeps the Mac from sleeping:

```bash
mkdir -p logs && caffeinate -i python run_queue.py configs/tuning > logs/queue_tuning.out 2>&1
```

`python run_queue.py configs/tuning --status` in another window shows the
progress.

If a queue is interrupted (sleep, crash), run the same command again: the
finished runs are skipped and the interrupted run starts again from its
first epoch.

## 11. Optional: Google Colab

`colab_launcher_shadow.ipynb` is a thin launcher for a Colab GPU runtime. It
clones this repository, installs `requirements.txt` and runs `train.py` with
one toy config of the second version (a denoising autoencoder with the
ResNet-18 encoder, 10 classes, 2 epochs); two more cells run the quick check
of section 13 and open TensorBoard on `tb_logs/`. It holds no experiment
code. Choose a GPU runtime before running the first cell.

https://colab.research.google.com/github/Ilyapan90/representation-learning-course/blob/master/midterm/colab_launcher_shadow.ipynb

Notes:

- The second version's code was run on Apple's MPS back end and, for one toy
  run, on the CPU; it was not run on a CUDA GPU, and this notebook was not
  run on Colab in its present form.
- No time was measured on Colab: the quick check's 41 minutes 18 seconds and
  its 5 to 6 GB of toy weights (section 13) are the M1 Pro's.
- The pinned packages need Python 3.12 or newer.
- If pip ends the install with a block that starts with "ERROR: pip's
  dependency resolver" and lists packages already on the machine, the pinned
  packages are installed all the same; the project uses none of those listed.
- Where `latexmk` is not installed, the quick check prints a notice instead
  of compiling the report.
- Nothing is written back to the repository: what a run writes stays on the
  Colab machine.
- The results in this repository were produced on the M1 Pro, not on Colab.

## 12. The second version: what it is

The second version (v2) asks the same questions as the first, with a larger
encoder and a fixed standard of training. The encoder of each model (a plain
autoencoder, a denoising autoencoder, a supervised encoder and an untrained
one) is the torchvision ResNet-18, built without pre-trained weights. The aim
is that each trained model is trained close to its best hold-out accuracy
before it is compared, so that differences come from the design of the model
and not from a lack of training. A written standard, the checks T1 to T4,
tests this for every trained model; the report says which models met it and
marks those that did not. Every choice is made on the hold-out, and the test
split is read once, after every choice is fixed (section 15); the points at
which a person decided are named in section 14. The first version's results
and report are not changed: its results stay in the `results/` groups without
the `v2_` prefix and its report is `report/part_a_report.tex`. The second
version's results are in the `results/v2_*` groups, its decisions in
`v2_decisions/`, and its report is `report/part_a_report_v2.tex`. Sections 1
to 10 still apply to the first version; section 11 (Colab) and sections 12
to 17 are about the second.

## 13. Quick check of the second version

```bash
python run_smoke.py --v2
```

This runs every v2 chain on the toy problem, including the freeze, the test
chain and the evidence chain, then the v2 tables, the figures and the report.
The toy configs are written to `configs/smoke/v2/`; the toy results, weights
and logs, the tables, the figures and the compiled copy of the report are
all under `smoke_outputs/` (toy decisions in `smoke_outputs/v2_decisions/`).
Measured on the M1 Pro: 41 minutes 18 seconds (`wall time 41:18`), and 5 to
6 GB of toy weights on disk. A successful end prints the toy encoder, the
assets, the test-discipline line, the wall time and `SMOKE OK`:

```
TOY ENCODER resnet18_a (rule)

assets written (31 of 31): fig_bn_curves.pdf, fig_curves.pdf, ...
TEST DISCIPLINE: OK
wall time 41:18
SMOKE OK
```

Both quick checks, `python run_smoke.py` (section 4) and
`python run_smoke.py --v2`, can be run again in the same folder: each
compiles its copy of the report afresh (`latexmk -g`), so a repeat with the
same toy outputs passes as well.

## 14. Running the second version from nothing

The install and the data are those of sections 2 and 3. Section 1's disk
estimate is the first version's: the second version's weight files and
checkpoints take about 7 GB more (measured: 6.6 GiB, which is 7.1 GB in units
of 10^9 bytes; no file of its runs was removed on the way).

**Before the first chain: an empty start.** The commands below do not repeat
what is already there: a queue skips a run whose results file exists, no
script replaces a stored decision (a chain stops when a rule comes out
differently from the stored value), no script removes a config file, and the
freeze refuses a second run. So in a folder that holds the files of the run
reported here (this repository, or the folder they were produced in), move
them aside first. Nothing needs to be deleted:

```bash
mkdir -p reported_v2/results reported_v2/configs reported_v2/tb_logs
mv results/v2_* reported_v2/results/
mv v2_decisions logs reported_v2/
mv configs/v2 reported_v2/configs/
mv tb_logs/v2_* reported_v2/tb_logs/
```

`results/v2_*` and `v2_decisions` are what the queues, the decisions and the
freeze look at. `configs/v2` goes too, because a queue runs every config in
its folder, also one that the new decisions would no longer write. `logs`
goes because the lines below write the chains' logs under the same names,
every run's own log is appended to, and `run_queue.py --status` takes a log
without a results file for a started run; the first version's logs go with
it, and nothing of the first version needs them. The last line is for
TensorBoard only: a new run writes its event files beside the old ones, and
no script reads them. The weight files (`encoders/`, `classifiers/`,
`checkpoints/`) are not in the repository; every run writes its own, over a
file of the same name if one is there. `report/assets_v2/` is written again
by section 16. To return to the reported run, move the folders back.

Six chains, run in this order, with five single lines between them: the
batch measurement (two lines), the configs of the second seed and of the
evidence runs, and the freeze (section 15). A chain is one command that
calls `make_configs_v2.py` and `run_queue.py` step by step, and in the first
three chains `decide_v2.py` as well; it prints one line per step with the
clock time, stops at the first step that fails and ends with
`CHAIN <name> OK`. Run the lines one at a time, each after the previous one
has ended: the user gate (below) falls between the pilots chain and the
tuning chain.

```bash
mkdir -p logs
python run_chain.py pilots > logs/chain_pilots.out 2>&1
python make_configs_v2.py batch_check --variant a
python run_queue.py configs/v2/pilot/batch > logs/batch_check_a.out 2>&1
python run_chain.py tuning --set r18 > logs/chain_tuning_r18.out 2>&1
python run_chain.py finals --set r18 > logs/chain_finals_r18.out 2>&1
python make_configs_v2.py second_seed --set r18
python make_configs_v2.py evidence --set r18
python decide_v2.py freeze --set r18
python run_chain.py test --set r18 > logs/chain_test_r18.out 2>&1
python run_chain.py evidence --set r18 > logs/chain_evidence_r18.out 2>&1
python run_chain.py second_seed --set r18 > logs/chain_second_seed_r18.out 2>&1
```

The two lines after the pilots chain are the batch measurement: one run of
the DAE for 3 epochs at the larger pretraining batch size (256), outside the
chains, to see whether that batch fits in memory (`a` is the encoder variant
that the pilot rule chose). A person reads its result against limits set
before the run. It was within them (4,245 MiB of memory; an epoch no slower
than at batch 128), so the batch sizes in `config.py` stayed as they were.
The two `make_configs_v2.py` lines before the freeze write the configs of
the second seed and of the evidence runs; their chains, which run after the
test read, then find them written (section 15).

On macOS, put `caffeinate -i` in front of `python` in the line of each chain,
as section 10 does for a queue: it keeps the Mac from sleeping during the
hours a chain runs.

If a chain stops or is interrupted (sleep, crash), run its line again: its
config steps rewrite nothing that is unchanged, its queues skip every
finished run, and a decision that comes out as it is stored is accepted. A
run that was cut short starts again from its first epoch, unless its config
sets `RESUME: true`, as the configs of the long runs do
(`grep -rl "RESUME: true" configs/v2` lists them): such a run goes on from
the last epoch it saved. The line writes the chain's log anew, so move the
old log aside first if its `DONE` lines are to count in the hours. A test run
that was cut short has stored no result and is made again, which reads the
test split a second time for that run: it belongs in the record of the run
(section 15).

Measured hours are the sum of the `DONE <run> in <time>` lines of each
chain's log in `logs/`, on the M1 Pro:

| Chain | What it produces | Measured hours |
|---|---|---|
| `pilots` | the pilot runs (groups `v2_pilot_*`), the batch-norm decision and the variant rule, in `v2_decisions/pilots.json` | 3.56 (27 runs) |
| (the batch measurement) | one run in `results/v2_pilot_batch`, read by a person (above) | 0.13 (1 run, `logs/batch_check_a.out`) |
| `tuning` | the final encoder variant, the search and the learning-rate bracket of the two autoencoders and their one-setting alternatives, up to the configs of their final runs | 4.54 (18 runs) |
| `finals` | the final pretraining runs and their doubles, the fine-tuning cells of Tiny-ImageNet and CIFAR-100 with the reruns of rule R3 and the doubles of the CIFAR-100 cells, the linear probes, the frozen-encoder evaluations, the severity pilot and the decision `standard` | 27.70 in four parts (below) |
| `test` | the test configs (only after the freeze) and the four test folders: classifier, k-NN, retrieval, robustness | 0.23 (44 runs) |
| `evidence` | three runs in `results/v2_evidence`, evaluated on the hold-out only | 2.54 (3 runs) |
| `second_seed` | the second seed of the plain AE and the DAE and their evaluations; it feeds no decision | 6.18 (8 runs) |

The finals chain ran in four parts, and its hours are their sum: the first
launch, ended by hand when the author decided to train the DAE for 120
epochs (7.75 h, `logs/chain_finals_r18_first_launch.out`); the 120-epoch DAE
run, started by hand (4.95 h, `logs/queue_dae_double2.out`); the relaunch
(14.48 h, `logs/chain_finals_r18.out`); and the run after the author's
decision of 2 December (0.52 h, `logs/chain_finals_r18_amendment19.out`):
7.75 + 4.95 + 14.48 + 0.52 = 27.70 h. The code's notes and `OVERVIEW.txt`
call the decision of 1 December amendment 18 and that of 2 December
amendment 19. The first launch's runs include the DAE's 60-epoch run. It
stays a run of the set: the standard compares the 120-epoch run with it.
What the longer training replaced are three fine-tuning runs that had
started from the 60-epoch encoder: they were set aside
(`superseded/dae_60_epochs/`, with a manifest; its checksums are those of the files as they were set aside, and its three logs are committed with the home-folder path replaced, so theirs differ) and made again in the relaunch
from the encoder of the 120-epoch run. The relaunch found the configs of the
finished runs unchanged and skipped those runs; the freeze, by contrast,
refuses to run a second time (section 15). With the settings as they are in
`config.py`, one pass of the finals chain does all of this in order and
makes no run twice.

These hours come from the queues' logs. The report's Compute paragraph adds
up the duration stored in each results file that the tables read, and comes
out lower by less than one hour, for three reasons. The three runs that were
set aside (31 minutes together) are in the first launch's log and not among
the results. A queue times a run's whole process, about 6 seconds more per run
(the start of Python) than the time its results file stores. And one run of
4 minutes has a results file but no `DONE` line: the first launch's log ends
while that run was training, and the run went on to its end. The report's
hours for the pilots also hold the batch measurement.

Since amendment 19 the finals chain also makes and runs, per dataset, the
reruns of rule R3 (`make_configs_v2.py ft_short`, groups
`v2_ft_short_tiny` and `v2_ft_short_cifar`) and the doubles of the CIFAR-100
few-label cells that failed check T3.

The evidence chain runs the three configs that `make_configs_v2.py evidence`
wrote before the freeze; its own first step finds them unchanged. They are
trained from scratch with the strong augmentation and evaluated on the
hold-out only: they read no test data and store no decision. The next table
run (section 16) turns them into `report/assets_v2/tab_evidence.tex` and six
number macros.

**What to look at between the chains.** Every `decide_v2.py` step prints its
decision table into the chain's log, and stores the outcome in
`v2_decisions/pilots.json` or `v2_decisions/r18.json`. Read the end of the
log, and the hours projected for what follows:

```bash
tail -40 logs/chain_tuning_r18.out
python decide_v2.py budget --set r18
python run_queue.py configs/v2/r18/pretrain --status
```

(the last line shows how far one folder of a running chain is).

**The one point where a person decides: the user gate.** It comes after the
pilots chain and before the tuning chain. There the author kept the encoder
that the pilot rule had chosen and chose the extended items. `config.py`
holds the answers, so a rerun asks nothing. The values the reported results
used:

| Setting | Value |
|---|---|
| `V2_ENCODER_CHOICE` | `"rule"` (the pilot rule chose `resnet18_a`, the stock ResNet-18) |
| `V2_EPOCH_SCALING` | `"equal_time"` |
| `V2_PRETRAIN_EXTRA_DOUBLINGS` | `1` |
| `V2_FT_EXTRA_DOUBLINGS` | `1` |
| `V2_X1_CEILING_HOURS` | `6` |
| `V2_TRANSFER_PROCEDURE` | `"reduced"` |
| `V2_SECOND_SEED` | `["ae_dae"]` |
| `V2_HALF_LENGTH_LR` | `["sup"]` |
| `V2_UNTRAINED_HEADLINE` | `"both"` |
| `ALTERNATIVE_MARGIN` | `0.3` (asked at the gate and left as it was: what counts as a tie between a setting and its alternatives) |

The first nine stand in one block of `config.py`, beside
`V2_PROBE_EXTRA_DOUBLINGS` (`1`: a linear probe that fails T3 is doubled
once), which was not a question of the gate.

Three later decisions of the author, all before the freeze and the test
read. Two were taken on hold-out results and set five more settings:
`V2_PRETRAIN_SECOND_DOUBLE` `["dae"]` (1 December: the DAE's second doubling,
to 120 epochs; amendment 18) and the four settings of amendment 19
(2 December):

| Setting | Value |
|---|---|
| `V2_FT_TRANSFER_EXTRA_DOUBLINGS` | `1` (a CIFAR-100 few-label cell that fails T3 is doubled once) |
| `SHORTER_RUN_MARGIN` | `ALTERNATIVE_MARGIN`, that is `0.3` (rule R3: a shorter run is reported when it is higher by at least this) |
| `V2_EVIDENCE` | `["sup_strong"]` (the three evidence runs) |
| `V2_FAILED_RUNS` | `[]` at the freeze |

To apply these two decisions, the stored decisions they touched were removed
by hand and made again by the rules; the decision file as it was before each
is kept in `superseded/`, with a manifest. The third decision (1 December)
set no setting: it placed the second seed's chain after the test read. By
design the gates after the tuning chain and after the finals chain are
checks made by whoever runs the chains, not choices; these three decisions
are what the reported run added.

## 15. The freeze and the single test read

```bash
python decide_v2.py freeze --set r18
```

The freeze checks that the set is complete: every decision of the set is
stored, every weight file that the decisions name exists, with the files of
the untrained encoder (42 in the run reported here), and every hold-out
evaluation of the frozen encoders (k-NN, the layer check, the severity
pilot) has its result. Then it writes `v2_decisions/r18_freeze.json`: the
time, and the SHA-256 sums of the decision file, of `config.py` and of those
weight files. It refuses to run if the file already exists or if a test
result of the set exists, so a set is frozen once.

The test configs cannot be written without this file, so that no test run
can exist before the choices it rests on are recorded. What the code
enforces:

- among the second version's configs, only those of the test stage unlock
  the test split (`USE_TEST_SPLIT`; every other run is refused the split);
- `make_configs_v2.py test` stops without the freeze file, and every test
  config carries its path, so a test run stops too if the file is missing;
- a queue does not run a test config again once its result exists (a real
  chain never passes `--force`);
- `make_tables_v2.py` checks, every time it runs, that the freeze file
  exists, that the decision file still has the checksum stored in it, that a
  test result exists and that every test result of the set was started after
  the freeze; only then does it print `TEST DISCIPLINE: OK`.

That the test split was read once is not something the code can show: no
script counts the reads, and a test run made again after the freeze would
pass the check above. It is the record of the run: the test chain was
started once (02:55:19 on 3 December, `logs/chain_test_r18.out`) and ended
with `CHAIN test OK`; no test run was made again, and nothing was tuned, run
again or selected again after it. What ran afterwards, the evidence runs and
the second seed, reads the hold-out only and feeds no decision.

The configs of the evidence runs and of the second seed are written before
the freeze, and their chains are started only after the test read. In the
run reported here both were written at 02:53 on 3 December (the two commands
printed `3 written, 0 unchanged` and `8 written, 0 unchanged`; these two
lines were kept with the run's notes and are in no log of this repository),
the freeze was made at 02:55:05 (`frozen_at` in the freeze file), and the
test chain started at 02:55:19 and printed `CHAIN test OK` before the
evidence chain started at 03:10:16, whose first step printed
`0 written, 3 unchanged`. The second seed's chain started at 05:42:51, and
its first step printed `0 written, 8 unchanged`.

## 16. Tables, figures and the report

```bash
python make_tables_v2.py --set r18 && python make_figures_v2.py --set r18
cd report && latexmk -pdf part_a_report_v2.tex
```

The two scripts read `results/v2_*` and `v2_decisions/` and write the LaTeX
tables, the number macros and the figures into `report/assets_v2/`; the
report reads them from there.

## 17. Where things are (second version)

```
midterm/
  run_chain.py           runs one chain: pilots, tuning, finals, test, evidence, second_seed
  make_configs_v2.py     writes the config files of each v2 stage
  decide_v2.py           applies one decision rule, prints its table, stores the outcome; freeze; budget
  make_tables_v2.py      v2 results -> LaTeX tables and number macros
  make_figures_v2.py     v2 results -> figures
  configs/v2/            pilot/ and r18/, one folder per group; regression/
                         holds copies of first-version configs that check the
                         changed code (no chain runs them; their results go
                         to pilot_outputs/, which is not committed)
  configs/v2/r18/evidence/      the three evidence configs (amendment 19)
  configs/v2/r18/ft_short_tiny/, ft_short_cifar/   the reruns of rule R3
  report/part_a_report_v2.tex   the second report
  report/assets_v2/      its tables, macros and figures (generated)
  --- created by runs ---
  results/v2_*/          one JSON per run, one folder per group
  results/v2_evidence/   the three evidence runs (hold-out only)
  results/v2_ft_short_tiny/, v2_ft_short_cifar/    the reruns of rule R3
                         (groups v2_ft_short_<dataset>)
  v2_decisions/          pilots.json, r18.json, r18_freeze.json
  logs/chain_*.out       one log per chain (three for the finals chain)
  logs/batch_check_a.out, logs/queue_dae_double2.out
                         the two runs started outside the chains
  superseded/            what a later decision replaced, set aside with a
                         manifest; no script reads it
```

The decision files are in `v2_decisions/`, beside `results/` and not inside
it: the first version's table script reads every JSON file in a folder under
`results/` as a run and indexes it by its `group` key, which a decision file
does not have.
