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
  colab_launcher.ipynb   thin Colab launcher: the full run from nothing (hours)
  colab_launcher_shadow.ipynb   thin Colab launcher: toy run and quick check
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

Two thin launchers for a Colab GPU runtime. Both clone this repository and
install `requirements.txt`; neither holds experiment code. Choose a GPU
runtime before running the first cell.

- `colab_launcher_shadow.ipynb` takes minutes. It runs `train.py` with one
  toy config; two more cells run the quick check and open TensorBoard on
  `tb_logs/`.
  https://colab.research.google.com/github/Ilyapan90/representation-learning-course/blob/master/midterm/colab_launcher_shadow.ipynb
- `colab_launcher.ipynb` takes hours. It is section 6 from nothing: it moves
  `results/`, `logs/` and `tb_logs/` aside, then runs the four queue lines
  and the tables and figures again, stage by stage.
  https://colab.research.google.com/github/Ilyapan90/representation-learning-course/blob/master/midterm/colab_launcher.ipynb

Notes:

- The pinned packages need Python 3.12 or newer.
- After the install, pip prints a red block that starts with "ERROR: pip's
  dependency resolver" and lists packages that Colab preinstalls. It is
  expected: this project does not use those packages.
- Colab has no LaTeX, so the quick check prints a notice instead of compiling
  the report, and the full run ends with the tables and figures.
- Colab's disk is temporary: files written by a run are gone when the session
  ends.
- The results in this repository were produced on the M1 Pro, not on Colab.
