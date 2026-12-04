# Midterm Part A: denoising autoencoder representations

## 1. What this project is

This folder trains encoders on Tiny-ImageNet and measures how useful their
representation is. Four models are compared: a plain autoencoder, a
denoising autoencoder (DAE: the input is damaged, the target is the clean
image), a supervised encoder and an untrained one. The encoder of each is
the torchvision ResNet-18, built without pre-trained weights. A
representation is judged by k-NN, a linear probe, fine-tuning with 1%, 10%
and 100% of the labels, transfer to CIFAR-100, and a robustness test (the
bonus). A pilot study of batch normalisation uses the course's small
encoder, with and without batch-norm layers, on the hold-out only.

The aim is that each trained model is trained close to its best hold-out
accuracy before it is compared, so that differences come from the design of
the model and not from a lack of training. A written standard, the checks
T1 to T4, tests this for every trained model; the report says which models
met it and marks those that did not. Every choice is made on the hold-out,
and the test split is read once, after every choice is fixed (section 8);
the points at which a person decided are named in section 7.

The results are in the `results/v2_*` groups, the decisions in
`v2_decisions/`, and the report is `report/part_a_report_v2.tex` with its
PDF, `report/part_a_report_v2.pdf`.

`OVERVIEW.txt` explains the whole pipeline in plain language. Every code file
has its own explanation in `docs/` (for example `docs/train.txt`,
`docs/helpers/knn_evaluate.txt`).

All commands below are run from inside this `midterm/` folder.

## 2. Requirements

- Python 3.12 (the project was run with 3.12.15).
- Disk: the image caches take 2.1 GB once built; with the CIFAR-100 download
  kept beside them and the Hugging Face cache, about 3 GB (measured: 2.8 GB).
  The weight files and checkpoints of a run from nothing (section 7) take
  about 7 GB more (measured: 6.6 GiB, which is 7.1 GB in units of 10^9
  bytes), and the quick check (section 5) writes 5 to 6 GB of toy weights.
- A GPU is optional. The code picks CUDA or Apple MPS automatically and
  falls back to the CPU, which works but is slow. The durations below were
  measured on an Apple M1 Pro (16 GB) with MPS.
- For the report only: a LaTeX installation with `latexmk`.

## 3. Install

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

`requirements.txt` pins every package the code imports (torch, torchvision,
pytorch-lightning, torchmetrics, tensorboard, matplotlib, datasets, pyyaml,
numpy, pandas) to the versions the results were produced with.

## 4. Data

Nothing to do by hand. The first run that needs a dataset builds its cache in
`dataset/` (not in the repository):

- Tiny-ImageNet is fetched by the `datasets` package from Hugging Face
  (`zh-plus/tiny-imagenet`, at the revision pinned in `config.py`);
- CIFAR-100 is downloaded by torchvision (169 MB, its checksum is checked).

Both are stored as 64x64 uint8 arrays. Every run builds the Tiny-ImageNet
cache if it is missing, and a run on CIFAR-100 builds the CIFAR-100 cache as
well. The split files in `splits/` (hold-out, 1% and 10% label subsets,
channel statistics, class names) are committed, so every machine uses the
same splits.

The table and figure scripts read these caches too (section 9).

## 5. Quick check (about 41 minutes)

```bash
python run_smoke.py
```

This runs every chain of the pipeline on a toy problem (the first 10
classes, short runs): the pilots, the tuning, the finals with the
interruption and resume of one run, the second seed, a check that the test
configs of the set `sm` are refused, the freeze, the test chain and the
evidence runs; then the tables, the figures and a compiled copy of the
report. The toy configs are in `configs/smoke/v2/`; the toy results, weights
and logs, the tables, the figures and the compiled copy of the report are
all written under `smoke_outputs/` (not in the repository, never used by the
report; toy decisions in `smoke_outputs/v2_decisions/`). Measured on the M1
Pro: about 41 minutes, and 5 to 6 GB of toy weights on disk. A successful
end prints a table of expected and found results per group, the toy
encoder, the assets, the test-discipline line, the wall time and
`SMOKE OK`:

```
TOY ENCODER resnet18_a (rule)

assets written (29 of 29): fig_bn_curves.pdf, fig_curves.pdf, ...
TEST DISCIPLINE: OK
wall time mm:ss
SMOKE OK
```

The quick check can be run again in the same folder: it compiles its copy
of the report afresh (`latexmk -g`), so a repeat with the same toy outputs
passes as well. Where `latexmk` is not installed, it prints a notice
instead of compiling the report.

## 6. One run

Every run is one config file, started with `train.py`:

```bash
python train.py --config configs/smoke/v2/pilot/variant/ab_a_dae.yaml
```

(a toy run: a denoising autoencoder with the ResNet-18 encoder, on 10
classes, for 2 epochs; its last line reads `Results written to
smoke_outputs/results/v2_pilot_variant/ab_a_dae.json`). The real runs work
the same way, for example
`configs/v2/r18/search/r18_search_r0_gaussian.yaml` (one search trial of 5
epochs, 13 minutes 5 seconds on the M1 Pro). A run writes:

- `results/<group>/<run name>.json`: its settings, its history per epoch and
  its summary numbers (the toy runs write under `smoke_outputs/` instead);
- `logs/<run name>.log` when it is started through `run_queue.py`;
- `tb_logs/<group>/<run name>/`: TensorBoard curves and reconstruction images;
- weights, when the config asks for them: `encoders/`, `classifiers/`,
  `checkpoints/` (not in the repository).

The last line it prints is `Results written to <path>`.

## 7. Running everything from nothing

The install and the data are those of sections 3 and 4.

**Before the first chain: an empty start.** The commands below do not repeat
what is already there: a queue skips a run whose results file exists, no
script replaces a stored decision (a chain stops when a rule comes out
differently from the stored value), no script removes a config file, and the
freeze refuses a second run. So in a folder that holds the files of the run
reported here (this repository, or the folder they were produced in), move
them aside first. Nothing needs to be deleted:

```bash
mkdir -p reported/results reported/configs reported/tb_logs
mv results/v2_* reported/results/
mv v2_decisions logs reported/
mv configs/v2 reported/configs/
mv tb_logs/v2_* reported/tb_logs/
```

`results/v2_*` and `v2_decisions` are what the queues, the decisions and the
freeze look at. `configs/v2` goes too, because a queue runs every config in
its folder, also one that the decisions made afresh would not write. `logs`
goes because the lines below write the chains' logs under the same names,
every run's own log is appended to, and `run_queue.py --status` takes a log
without a results file for a started run. The last line is for TensorBoard
only: a run writes its event files beside those already there, and no
script reads them. The weight files (`encoders/`, `classifiers/`,
`checkpoints/`) are not in the repository; every run writes its own, over a
file of the same name if one is there. `report/assets_v2/` is written again
by section 9. To return to the reported run, move the folders back.

Six chains, run in this order, with five single lines between them: the
batch measurement (two lines), the configs of the second seed and of the
evidence runs, and the freeze (section 8). A chain is one command that
calls `make_configs_v2.py` and `run_queue.py` step by step, and in the first
three chains `decide_v2.py` as well; it prints one line per step with the
clock time, stops at the first step that fails and ends with
`CHAIN <name> OK`. Run the lines one at a time, each after the previous one
has ended. The place between two chains is called a stop here: the
decisions are read there before the next chain is started. The one stop
where a person decides (below) falls between the pilots chain and the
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
that the variant rule chose). A person reads its result against limits set
before the run. It was within them (4,245 MiB of memory; an epoch no slower
than at batch 128), so the batch sizes in `config.py` were not changed.
The two `make_configs_v2.py` lines before the freeze write the configs of
the second seed and of the evidence runs; their chains, which run after the
test read, then find them written (section 8).

On macOS, put `caffeinate -i` in front of `python` in the line of each chain
(section 14): it keeps the Mac from sleeping during the hours a chain runs.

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
(section 8).

Measured hours are the sum of the `DONE <run> in <time>` lines of each
chain's log in `logs/`, on the M1 Pro:

| Chain | What it produces | Measured hours |
|---|---|---|
| `pilots` | the pilot runs (groups `v2_pilot_*`), the batch-norm decision and the variant rule, in `v2_decisions/pilots.json` | 3.56 (27 runs) |
| (the batch measurement) | one run in `results/v2_pilot_batch`, read by a person (above) | 0.13 (1 run, `logs/batch_check_a.out`) |
| `tuning` | the final encoder variant, the search and the learning-rate bracket of the two autoencoders and their one-setting alternatives, up to the configs of their final runs | 4.54 (18 runs) |
| `finals` | the final pretraining runs and their doubles, the fine-tuning cells of Tiny-ImageNet and CIFAR-100 with the reruns of the rule for a shorter run and the doubles of the CIFAR-100 cells, the linear probes, the frozen-encoder evaluations, the severity pilot and the decision `standard` | 27.70 in four parts (below) |
| `test` | the test configs (only after the freeze) and the four test folders: classifier, k-NN, retrieval, robustness | 0.23 (44 runs) |
| `evidence` | three runs in `results/v2_evidence`, evaluated on the hold-out only | 2.54 (3 runs) |
| `second_seed` | the second seed of the plain AE and the DAE and their evaluations; it feeds no decision | 6.18 (8 runs) |

The finals chain ran in four parts, and its hours are their sum: the first
launch, ended by hand when the author decided to train the DAE for 120
epochs (7.75 h, `logs/chain_finals_r18_first_launch.out`); the 120-epoch DAE
run, started by hand (4.95 h, `logs/queue_dae_double2.out`); the relaunch
(14.48 h, `logs/chain_finals_r18.out`); and the run after the author's
decision of 2 December (0.52 h, `logs/chain_finals_r18_amendment19.out`):
7.75 + 4.95 + 14.48 + 0.52 = 27.70 h. The first launch's runs include the
DAE's 60-epoch run. It stays a run of the set: the standard compares the
120-epoch run with it. What the longer training replaced are three
fine-tuning runs that had started from the 60-epoch encoder: they were set
aside (`superseded/dae_60_epochs/`, with a manifest; its checksums are those
of the files as they were set aside, and its three logs are committed with
the home-folder path replaced, so theirs differ) and made again in the
relaunch from the encoder of the 120-epoch run. The relaunch found the
configs of the finished runs unchanged and skipped those runs; the freeze,
by contrast, refuses to run a second time (section 8). With the settings as
they are in `config.py`, one pass of the finals chain does all of this in
order and makes no run twice.

These hours come from the queues' logs. The report's Compute paragraph adds
up the duration stored in each results file that the tables read, and comes
out lower by less than one hour, for three reasons. The three runs that were
set aside (31 minutes together) are in the first launch's log and not among
the results. A queue times a run's whole process, about 6 seconds more per run
(the start of Python) than the time its results file stores. And one run of
4 minutes has a results file but no `DONE` line: the first launch's log ends
while that run was training, and the run went on to its end. The report's
hours for the pilots also hold the batch measurement.

In each dataset's part, the finals chain also makes and runs the reruns of
the rule for a shorter run (`make_configs_v2.py ft_short`, groups
`v2_ft_short_tiny` and `v2_ft_short_cifar`) and the doubles of the CIFAR-100
few-label cells that failed check T3.

The evidence chain runs the three configs that `make_configs_v2.py evidence`
wrote before the freeze; its own first step finds them unchanged. They are
trained from scratch with the strong augmentation and evaluated on the
hold-out only: they read no test data and store no decision. The next table
run (section 9) turns them into `report/assets_v2/tab_evidence.tex` and six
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

**The one stop where a person decides.** It comes after the pilots chain
and before the tuning chain. There the author kept the encoder that the
variant rule had chosen and chose which optional runs to add. `config.py`
holds these choices, so a rerun asks nothing. The values the reported results
used:

| Setting | Value |
|---|---|
| `V2_ENCODER_CHOICE` | `"rule"` (the variant rule chose `resnet18_a`, the stock ResNet-18) |
| `V2_EPOCH_SCALING` | `"equal_time"` |
| `V2_PRETRAIN_EXTRA_DOUBLINGS` | `1` |
| `V2_FT_EXTRA_DOUBLINGS` | `1` |
| `V2_X1_CEILING_HOURS` | `6` |
| `V2_TRANSFER_PROCEDURE` | `"reduced"` |
| `V2_SECOND_SEED` | `["ae_dae"]` |
| `V2_HALF_LENGTH_LR` | `["sup"]` |
| `V2_UNTRAINED_HEADLINE` | `"both"` |
| `ALTERNATIVE_MARGIN` | `0.3` (decided at this stop and kept at that value: what counts as a tie between a setting and its alternatives) |

The first nine stand in one block of `config.py`, beside
`V2_PROBE_EXTRA_DOUBLINGS` (`1`: a linear probe that fails T3 is doubled
once), which was not one of these choices.

Three later decisions of the author, all before the freeze and the test
read. Two were taken on hold-out results and set five more settings:
`V2_PRETRAIN_SECOND_DOUBLE` `["dae"]` (1 December: the second doubling of
the DAE, to 120 epochs) and four settings on 2 December:

| Setting | Value |
|---|---|
| `V2_FT_TRANSFER_EXTRA_DOUBLINGS` | `1` (a CIFAR-100 few-label cell that fails T3 is doubled once) |
| `SHORTER_RUN_MARGIN` | `ALTERNATIVE_MARGIN`, that is `0.3` (the rule for a shorter run: a shorter run is reported when it is higher by at least this) |
| `V2_EVIDENCE` | `["sup_strong"]` (the three evidence runs) |
| `V2_FAILED_RUNS` | `[]` at the freeze |

To apply these two decisions, the stored decisions they touched were removed
by hand and made again by the rules; the state of the decision file before
each is kept in `superseded/`, with a manifest. The third decision (1 December)
set no setting: it placed the second seed's chain after the test read. The
stops after the tuning chain and after the finals chain are checks made by
the person running the pipeline, not choices.

## 8. The freeze and the single test read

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

The freeze file v2_decisions/r18_freeze.json records under config_sha256 the SHA-256 of config.py as it was at the freeze. That is the file of commit a4046a9: in a full clone, "git show a4046a9:midterm/config.py | shasum -a 256" prints the recorded value. Since then only notes of config.py were reworded and every setting has the same value; "git diff a4046a9 -- config.py", run in this folder, shows it line by line.

The test configs cannot be written without the freeze file, so that no test
run can exist before the choices it rests on are recorded. What the code
enforces:

- only the configs of the test stage unlock the test split
  (`USE_TEST_SPLIT`; every other run is refused the split);
- `make_configs_v2.py test` stops without the freeze file, and every test
  config carries its path, so a test run stops too if the file is missing;
- a queue does not run a test config again once its result exists (a real
  chain never passes `--force`);
- `make_tables_v2.py` checks, every time it runs, that the freeze file
  exists, that the decision file's SHA-256 equals the one stored in it, that a
  test result exists and that every test result of the set was started after
  the freeze; only then does it print `TEST DISCIPLINE: OK`.

The test split was read once for the reported design, after the freeze. One earlier read exists and is declared in the report (Methods, Declaration): an earlier design of this work, on the course's small encoder, was evaluated on the test split on 25 and 26 November, and the design reported here was decided after those numbers were seen.

That the test split was read once for the reported design is not something
the code can show: no script counts the reads, and a test run made again
after the freeze would pass the check above. It is the record of the run:
the test chain was started once (02:55:19 on 3 December,
`logs/chain_test_r18.out`) and ended with `CHAIN test OK`; no test run was
made again, and nothing was tuned, run again or selected again after it.
What ran afterwards, the evidence runs and the second seed, reads the
hold-out only and feeds no decision.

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

## 9. Tables, figures and the report

```bash
python make_tables_v2.py --set r18 && python make_figures_v2.py --set r18
cd report && latexmk -pdf part_a_report_v2.tex
```

What the two scripts need in order to run:

- the results files in `results/v2_*` (with the test predictions
  `*_test_top5.npy`), the decision files in `v2_decisions/` and the split
  files in `splits/`, all in the repository;
- the image caches of section 4, which are not in the repository.
  `make_tables_v2.py` reads the test labels of both datasets
  (`dataset/tiny_imagenet/test_labels.npy` and
  `dataset/cifar100/test_labels.npy`) for the bootstrap and robustness
  tables; `make_figures_v2.py` reads the Tiny-ImageNet images
  (`dataset/tiny_imagenet/train_images.npy` and `test_images.npy`) for the
  retrieval grid. Without them both scripts stop with an error. In a fresh
  clone, build the caches first: any run on CIFAR-100 builds both, and the
  quick check (section 5) is one such run.

`make_tables_v2.py` writes the LaTeX tables and the number macros into
`report/assets_v2/`: 21 files (20 tables and `numbers.tex`), and 23 with the
tables of the second seed and of the evidence runs, which it writes when
`V2_SECOND_SEED` and `V2_EVIDENCE` list them, as they do in `config.py`. It
ends with the line `TEST DISCIPLINE: OK` (section 8). `make_figures_v2.py`
writes the six figures into the same folder. The report reads them from
there; it has 20 pages.

## 10. Looking at the results

- `results/`: one JSON file per run, in one folder per group, and the test
  predictions (`*_test_top5.npy`) used by the bootstrap.
- `v2_decisions/`: the outcome of every decision rule and the freeze file.
- `logs/`: one text log per run and one log per chain.
- TensorBoard curves and reconstruction images:

  ```bash
  tensorboard --logdir tb_logs
  ```

  then open the address it prints (http://localhost:6006 by default).

## 11. Folder map

```
midterm/
  README.md              this file
  OVERVIEW.txt           plain-language explanation of the whole pipeline
  requirements.txt       pinned packages
  .gitignore             keeps the quick check's outputs and LaTeX by-products out
  train.py               the launcher: python train.py --config <file>
  config.py              every setting and its default
  model.py               DenoisingAutoEncoder and EncoderClassifier
  datamodule.py          ImageDataModule: caches, splits, batches
  callbacks.py           printing, per-epoch metrics, k-NN monitor
  run_queue.py           runs many configs one after another; --status
  run_chain.py           runs one chain: pilots, tuning, finals, test, evidence, second_seed
  make_configs_v2.py     writes the config files of one stage
  decide_v2.py           applies one decision rule, prints its table, stores the outcome; freeze; budget
  make_tables_v2.py      results -> LaTeX tables and number macros
  make_figures_v2.py     results -> figures
  run_smoke.py           the quick check: every chain on a toy problem
  colab_launcher_shadow.ipynb   thin Colab launcher: toy run and quick check
  helpers/               one function per file, named after the function (41 files)
  docs/                  one .txt per code file, same relative path, and one for
                         the notebook (54 files)
  configs/               one YAML file per run (441 files)
  configs/v2/            pilot/ and r18/, one folder per group
  configs/v2/r18/evidence/      the three evidence configs
  configs/v2/r18/ft_short_tiny/, ft_short_cifar/   the reruns of the rule for a shorter run
  configs/smoke/v2/      the toy copies that the quick check runs
  splits/                split files, channel statistics, class names
  report/                part_a_report_v2.tex and its PDF, references.bib
  report/assets_v2/      its tables, macros and figures (generated)
  --- written by runs ---
  results/v2_*/          one JSON per run, one folder per group, test predictions
  results/v2_evidence/   the three evidence runs (hold-out only)
  results/v2_ft_short_tiny/, v2_ft_short_cifar/    the reruns of the rule for a shorter run
  v2_decisions/          pilots.json, r18.json, r18_freeze.json
  logs/                  one text log per run
  logs/chain_*.out       one log per chain (three for the finals chain)
  logs/batch_check_a.out, logs/queue_dae_double2.out
                         the two runs started outside the chains
  tb_logs/               TensorBoard
  superseded/            runs that a dated decision replaced (below)
  --- written by runs, not in the repository ---
  dataset/               image caches and the CIFAR-100 download
  encoders/ classifiers/ checkpoints/     weights
  smoke_outputs/         everything the quick check and the toy runs write
```

Several names carry the label v2, for example make_tables_v2.py, configs/v2/, the result groups v2_* and v2_decisions/. It is a fixed label of this project's run records, which name these paths, and it means nothing more.

superseded/ holds runs of this project that a dated decision replaced, set aside with a manifest: three learning-rate runs of the DAE's fine-tuning cells and two earlier states of the decision file. No script reads it and no number of it is in a table; the report's Compute section accounts for it.

The decision files are in `v2_decisions/`, beside `results/` and not inside
it: the table and figure scripts read every JSON file in a folder under
`results/` as a run and index it by its `group` key, which a decision file
does not have.

## 12. Reproducibility notes

- Seeds: every run seeds everything with `SEED` (42) at its start and before
  each learning rate; the splits, the search, the validation corruption, the
  retrieval queries, the robustness test and the bootstrap each have their
  own fixed seed in `config.py`.
- The split files are saved once and committed, so the splits never depend on
  the machine.
- Package versions are pinned in `requirements.txt`; every results file also
  records the versions and the device it ran with.
- On a GPU, two runs with the same seed can differ slightly, because some GPU
  operations are not bit-for-bit repeatable. Numbers from another machine
  therefore differ slightly from the committed ones, and a rule may then
  choose differently there.
- The test split is read only by the configs of the test stage
  (`USE_TEST_SPLIT: true`). All choices (search, learning rates, lengths,
  alternatives, the probe's layer) are made on the validation hold-out.

## 13. Optional: Google Colab

`colab_launcher_shadow.ipynb` is a thin launcher for a Colab GPU runtime. It
clones this repository, installs `requirements.txt` and runs `train.py` with
one toy config (a denoising autoencoder with the ResNet-18 encoder, 10
classes, 2 epochs); two more cells run the quick check of section 5
(`!python run_smoke.py`) and open TensorBoard on `tb_logs/`. It holds no
experiment code. Choose a GPU runtime before running the first cell.

https://colab.research.google.com/github/Ilyapan90/representation-learning-course/blob/master/midterm/colab_launcher_shadow.ipynb

Notes:

- The code was run on Apple's MPS back end and, for one toy run, on the CPU;
  it was not run on a CUDA GPU, and this notebook, as it stands in this
  folder, was not run on Colab.
- No time was measured on Colab: the quick check's time (about 41 minutes)
  and its 5 to 6 GB of toy weights (section 5) are the M1 Pro's.
- The pinned packages need Python 3.12 or newer.
- If pip ends the install with a block that starts with "ERROR: pip's
  dependency resolver" and lists packages already on the machine, the pinned
  packages are installed all the same; the project uses none of those listed.
- Where `latexmk` is not installed, the quick check prints a notice instead
  of compiling the report.
- Nothing is written back to the repository: what a run writes stays on the
  Colab machine.
- The results in this repository were produced on the M1 Pro, not on Colab.

## 14. Optional on macOS: long runs in the background

A chain can run in its own terminal window, with its output in a file,
while `caffeinate -i` keeps the Mac from sleeping:

```bash
mkdir -p logs && caffeinate -i python run_chain.py tuning --set r18 > logs/chain_tuning_r18.out 2>&1
```

In another window, `tail -f logs/chain_tuning_r18.out` follows the chain
step by step, and `python run_queue.py configs/v2/r18/search --status`
shows how far one of its folders is.

If a chain is interrupted (sleep, crash), run the same command again: the
finished runs are skipped and the interrupted run starts again from its
first epoch, or from the last epoch it saved when its config sets
`RESUME: true` (section 7).
