"""Every setting of the Part A pipeline and its default value.

This is a plain module of upper-case constants, as in the course (lec6/config.py).
A run never edits this file. Each run has its own YAML file under configs/ that
names only the settings that differ from these defaults; helpers/load_config.py
merges the two. Run settings are read by train.py and its helpers for the run
at hand. Recipes, thresholds and toy values are read by make_configs_v2.py when
it writes the config files and by decide_v2.py when it applies a decision rule;
run_chain.py, run_smoke.py, make_tables_v2.py and make_figures_v2.py read some
of them too. Sixteen settings of sections 7 and 8 are read by no script; their
notes say why they are kept.
"""

# =============================================================================
# SECTION 1: Identity of a run
# What: the name, group and mode of a run. They have no default.
# Why:  every config file must state them, so load_config rejects a file that
#       leaves one out. The name labels the results file, the log, the
#       TensorBoard folder and any saved weights.
# =============================================================================
RUN_NAME = None  # unique name, for example "r18_dae_full"
GROUP = None  # sub-folder for results and TensorBoard logs: "v2_search", "v2_pretrain", "v2_ft_tiny", ...
# One of: "pretrain", "random_init", "linear_probe", "finetune", "knn",
# "layer_check", "retrieval", "robustness", "test_classifier"
MODE = None

# =============================================================================
# SECTION 2: Seeds
# What: one fixed seed for each source of randomness.
# Why:  a run repeated with the same config gives the same result, and each
#       random choice (splits, search, validation noise, ...) can be traced to
#       one number.
# =============================================================================
SEED = 42  # pl.seed_everything at the start of a run and before each learning rate (the course's value)
SPLIT_SEED = 42  # hold-out and label subsets
TUNING_SEED = 42  # sampling of the search configs
VAL_CORRUPTION_SEED = 1234  # corruption applied at validation time
RETRIEVAL_SEED = 7  # choice of the retrieval query images
ROBUSTNESS_SEED = 99  # random corruption of the seen control in the robustness test
BOOTSTRAP_SEED = 0  # paired bootstrap of the tables
BOOTSTRAP_RESAMPLES = 2000

# =============================================================================
# SECTION 3: Paths and hardware
# What: where data and outputs live, and which device and precision to use.
# Why:  DATA_DIR and SPLITS_DIR are relative to midterm/. Everything a run
#       writes, and every weight file it reads, is relative to OUTPUT_ROOT, so a
#       toy run (OUTPUT_ROOT "smoke_outputs") cannot touch a real result.
# =============================================================================
DATA_DIR = "dataset"  # image caches and the CIFAR-100 download (not committed)
SPLITS_DIR = "splits"  # split files and channel statistics (committed)
OUTPUT_ROOT = "."  # "." for real runs
ACCELERATOR = "auto"  # course value: MPS on this Mac, CUDA or CPU elsewhere
DEVICES = 1  # course value
# The course uses "16-mixed" for Colab. On MPS it was no faster and its numerics are untested.
PRECISION = "32-true"
EVAL_DEVICE = "auto"  # feature extraction and k-NN outside the Trainer: cuda, else mps, else cpu
NUM_WORKERS = 0  # the images are already in RAM, so worker processes would only copy them
LOG_EVERY_N_STEPS = 50  # TensorBoard step scalars

# =============================================================================
# SECTION 4: Data
# What: which dataset a run uses, the split rule, and the test lock.
# Why:  the hold-out and the label subsets are fixed per class, so every model
#       sees exactly the same images. The test split stays locked unless a
#       config unlocks it, so tuning cannot touch it by accident.
# =============================================================================
DATASET = "tiny_imagenet"  # or "cifar100"
TINY_IMAGENET_REVISION = "5a77092c28e51558c5586e9c5eb71a7e17a5e43f"  # pinned Hugging Face revision
IMAGE_SIZE = 64  # side length; CIFAR-100 is resized from 32 to this
HOLDOUT_PER_CLASS = 50  # validation hold-out per class (the assignment's 10k for Tiny-ImageNet)
LABELED_PER_CLASS = {1: 5, 10: 45, 100: 450}  # images per class in the 1%, 10% and 100% subsets
LABEL_FRACTION = 100  # which subset a classifier run trains on: 1, 10 or 100
CLASS_LIMIT = None  # keep only classes 0 to N-1 (toy runs); None keeps all classes
USE_TEST_SPLIT = False  # unlocks the test split (final evaluation configs only)

# =============================================================================
# SECTION 5: Model and training (run settings)
# What: the settings of one training run.
# Why:  a config file overrides only what differs from these, so each file
#       stays short and the exact values end up in the run's results file.
# =============================================================================
LATENT_DIM = 64  # width of h of the small encoders, the course's value; the set r18 uses 512 (V2_SETS)
BATCH_SIZE = 256  # batch size of this run (also of validation and test unless EVAL_BATCH_SIZE is set)
LEARNING_RATES = [0.001]  # each is trained and the best kept; several in pretrain need SAVE_ENCODER and RESUME off
NUM_EPOCHS = 10  # maximum number of epochs
VAL_EVERY_N_EPOCHS = 1  # validation interval
EARLY_STOPPING_PATIENCE = 5  # classifier modes: validation checks without improvement before stopping
AUGMENT = False  # augment the training batches with AUGMENT_KIND (section 11)
AUGMENT_PADDING = 4  # pixels of padding for the padded random crop ("crop_flip")
CORRUPTION = "none"  # "none", "gaussian", "mask" or "salt_pepper"
CORRUPTION_STRENGTH = 0.0  # sigma (gaussian) or fraction (mask, salt_pepper), in pixel units
MASK_PATCH_SIZE = 1  # 1, 4 or 8
SAVE_ENCODER = False  # pretrain: save the best-validation-k-NN encoder as encoders/<RUN_NAME>.pt
IMAGE_LOG_EVERY_N_EPOCHS = 10  # reconstruction image grids in TensorBoard
ENCODER_PATH = None  # encoder file a classifier or evaluation run loads
SAVE_ENCODER_AS = None  # finetune: also save the encoder alone under this path; random_init: its file
ENCODER_PATHS = {}  # retrieval: display name -> encoder file
CLASSIFIER_PATH = None  # robustness and test_classifier: the saved classifier file

# =============================================================================
# SECTION 6: k-NN evaluation
# What: the settings of the k-NN classifier on the representation h.
# Why:  the assignment fixes k = 20 and cosine similarity. Each neighbour
#       votes with its cosine similarity (the headline); the exp(s / 0.07)
#       vote is computed from the same neighbours and reported beside it.
# =============================================================================
KNN_K = 20  # neighbours
KNN_TEMPERATURE = 0.07  # for the "exp" vote
KNN_HEADLINE_WEIGHTING = "cosine"  # "cosine" or "exp": used for selection and the main tables
KNN_EVERY_N_EPOCHS = 1  # k-NN monitor interval during pretraining
KNN_CHUNK_SIZE = 1000  # queries per similarity chunk (1000 x 90,000 floats = 360 MB)

# =============================================================================
# SECTION 7: Recipes for the hyperparameter search and pretraining
# What: PROXY_EPOCHS, the length of the autoencoder runs of the batch-norm
#       pilot, which make_configs_v2.py reads; then FULL_EPOCHS,
#       PRETRAIN_BATCH_SIZE, TUNING_ROUNDS, TUNING_FAMILIES, TUNING_LR_RANGE
#       and TUNING_STRENGTH_RANGES, which no script of this folder reads. The
#       search and pretraining use the V2_ recipes of section 12.
# Why:  the six unread values are kept as they were at the freeze, so
#       every setting keeps its value of the freeze; every results file
#       records them with the run's other settings, and SMOKE_OVERRIDES
#       names two of them.
# =============================================================================
PROXY_EPOCHS = 10  # epochs of the autoencoder runs of the batch-norm pilot
FULL_EPOCHS = 50  # read by no script
PRETRAIN_BATCH_SIZE = 256
TUNING_ROUNDS = 5  # read by no script
# Family -> [corruption, mask patch size]
TUNING_FAMILIES = {
    "none": ["none", 1],
    "gaussian": ["gaussian", 1],
    "mask1": ["mask", 1],
    "mask4": ["mask", 4],
    "mask8": ["mask", 8],
    "saltpepper": ["salt_pepper", 1],
}
TUNING_LR_RANGE = [0.0001, 0.003]  # sampled log-uniformly
TUNING_STRENGTH_RANGES = {  # sampled uniformly
    "gaussian": [0.05, 0.50],
    "mask": [0.10, 0.75],
    "salt_pepper": [0.10, 0.40],
}

# =============================================================================
# SECTION 8: Recipes for the linear probe and fine-tuning
# What: ten settings of the probes and the fine-tuning cells that no script
#       of this folder reads. The probes and the cells use V2_PROBE, V2_FT
#       and V2_EPOCHS of section 12.
# Why:  they are kept as they were at the freeze, so every setting keeps
#       its value of the freeze; every results file records them with the
#       run's other settings, and SMOKE_OVERRIDES names four of them.
# =============================================================================
PROBE_BATCH_SIZE = 256
PROBE_LEARNING_RATES = [0.001]
PROBE_MAX_EPOCHS = 30
PROBE_PATIENCE = 5
FINETUNE_BATCH_SIZE = 128
FINETUNE_LEARNING_RATES = [0.0001, 0.0003, 0.001]  # 1e-4 and 1e-3 are the course's own values
FINETUNE_PATIENCE = 5
FINETUNE_AUGMENT = True
FINETUNE_MAX_EPOCHS = {1: 150, 10: 60, 100: 30}  # per label fraction
FINETUNE_VAL_EVERY = {1: 5, 10: 2, 100: 1}  # per label fraction

# =============================================================================
# SECTION 9: Recipes for the layer check, retrieval and the robustness test
# What: the candidate layers for h, the size of the retrieval grid, and the
#       corruptions of the bonus robustness test.
# Why:  these are fixed in advance and not tuned. SEEN_CORRUPTION and
#       SEEN_STRENGTH stay None here: make_configs_v2.py writes the DAE's
#       values into the robustness configs it writes.
# =============================================================================
LAYER_CANDIDATES = ["conv1_pool4", "conv2_pool4", "conv2_gap", "latent"]
RETRIEVAL_NUM_QUERIES = 8
RETRIEVAL_NUM_NEIGHBORS = 5
SEEN_CORRUPTION = None  # the final DAE's training corruption
SEEN_STRENGTH = None  # its trained strength
SEEN_PATCH_SIZE = 1  # its mask patch size
SEEN_STRENGTH_FACTORS = [0.5, 1.0, 1.5]  # severities of the seen control
ROBUSTNESS_SEVERITIES = {  # the four corruption families no model was trained on
    "gaussian_blur": [0.5, 1.0, 2.0],  # sigma in pixels
    "contrast": [0.6, 0.4, 0.2],  # contrast factor
    "jpeg": [50, 25, 10],  # JPEG quality
    "pixelate": [48, 32, 16],  # side length before resizing back to 64
}

# =============================================================================
# SECTION 10: Smoke overrides
# What: the settings that shrink every stage to a toy problem.
# Why:  make_configs_v2.py, decide_v2.py and run_chain.py apply these with
#       --smoke on top of the defaults (and SMOKE_OVERRIDES_V2 of section 13
#       on top of them), so the toy path runs the real run list with the real
#       code, only smaller, and writes everything under smoke_outputs/. Six
#       entries (TUNING_ROUNDS, FULL_EPOCHS, PROBE_MAX_EPOCHS,
#       FINETUNE_MAX_EPOCHS, FINETUNE_VAL_EVERY, FINETUNE_LEARNING_RATES)
#       shrink settings that no script reads; they are kept as at the freeze.
# =============================================================================
SMOKE_OVERRIDES = {
    "OUTPUT_ROOT": "smoke_outputs",
    "CLASS_LIMIT": 10,
    "TUNING_ROUNDS": 1,
    "PROXY_EPOCHS": 2,
    "FULL_EPOCHS": 3,
    "PROBE_MAX_EPOCHS": 2,
    "FINETUNE_MAX_EPOCHS": {1: 2, 10: 2, 100: 2},
    "FINETUNE_VAL_EVERY": {1: 1, 10: 1, 100: 1},
    "FINETUNE_LEARNING_RATES": [0.001, 0.0003],
    "IMAGE_LOG_EVERY_N_EPOCHS": 1,
    "LOG_EVERY_N_STEPS": 10,  # a toy epoch has fewer than 50 steps; without this no step point is logged
}

# =============================================================================
# SECTION 11: Run settings of the encoder, the optimiser and the safeguards
# What: more settings of one run: which encoder, the optimiser and its
#       schedule, the choice of augmentation, batch-norm re-estimation, the
#       clean training pass, and switches for cached probe features, kept
#       weights, the learning-rate extension, resume and the freeze file.
# Why:  the defaults are the plain choices (the course's small encoder, Adam
#       at a constant rate, padded random crop and flip, no re-estimation,
#       no clean training pass), so a config names only what it changes.
#       load_config rejects a key that this file does not define, and this
#       file must not change while a chain runs.
# =============================================================================
ENCODER = "small"  # "small" (the course's small encoder), "small_bn", "resnet18_a" or "resnet18_b"
FEATURE_BATCH_SIZE = 1024  # batch size of every feature extraction outside a training step
EVAL_BATCH_SIZE = None  # batch size of the validation and test loaders; None means BATCH_SIZE
OPTIMIZER = "adam"  # "adam" or "sgd"
MOMENTUM = 0.9  # SGD only
WEIGHT_DECAY = 0.0  # passed to the optimiser; applies to all trainable parameters
LR_SCHEDULE = "constant"  # "constant" or "cosine", stepped every optimisation step
WARMUP_FRACTION = 0.0  # share of all optimisation steps spent on linear warm-up
AUGMENT_KIND = "crop_flip"  # what AUGMENT applies: "crop_flip" (padded random crop and flip) or "rrc_flip" (random resized crop and flip)
RRC_SCALE_MIN = 0.25  # smallest area share of the random resized crop
RRC_SCALE_MAX = 1.0  # largest area share of the random resized crop
BN_RECALIBRATE = False  # evaluate and save frozen encoders with re-estimated batch-norm statistics
BN_RECAL_IMAGES = 10000  # size of the re-estimation subset of the pool
TRAIN_EVAL_IMAGES = 0  # size of the clean training subset; 0 means no clean training pass
CACHE_FEATURES = False  # linear probe: compute h once per run and train on the cached features
KEEP_WEIGHTS = True  # classifier modes: keep the classifier file and the best checkpoint
LR_AUTO_EXTEND = False  # classifier modes and several-rate pretraining: add rates beyond a grid edge while the best is there
LR_MAX_EXTENSIONS = 2  # per side of the grid
RESUME = False  # write a resume checkpoint every epoch and continue from it
INTERRUPT_AFTER_EPOCH = None  # testing only: stop the process once, with exit code 75
REQUIRE_FREEZE_FILE = None  # path of a freeze file; the run refuses to start without it
# EARLY_STOPPING_PATIENCE (section 5) may also be None: no early stopping.

# =============================================================================
# SECTION 12: Recipes, decision thresholds and lists of the sets r18 and sm
# What: the values that make_configs_v2.py writes into the config files of
#       the sets and that decide_v2.py applies; run_chain.py, run_smoke.py,
#       make_tables_v2.py and make_figures_v2.py read some of them. Every
#       value is the one in force at the freeze (v2_decisions/r18_freeze.json).
# Why:  a recipe or a threshold is changed here and the configs are written
#       again, so each run's own file states the exact values that run used,
#       and each decision rule reads its threshold from one place.
#       The four settings after ALTERNATIVE_MARGIN come from the decision of
#       2 December that the report's Compute section states: one doubling of
#       the CIFAR-100 few-label cells that fail T3, the rule for a shorter
#       run (a shorter run that is higher by SHORTER_RUN_MARGIN is the
#       reported one), the three hold-out-only evidence runs, and the list of
#       reruns or doubles that failed.
# =============================================================================
# The block of settings every config of a set carries. For "r18" the encoder
# is replaced by the final choice of the pilots (pilots.json: variant).
V2_SETS = {
    "r18": {"ENCODER": "resnet18_a", "LATENT_DIM": 512, "FEATURE_BATCH_SIZE": 512, "EVAL_BATCH_SIZE": 512,
            "BN_RECALIBRATE": True},
    "sm": {"ENCODER": "small", "LATENT_DIM": 64, "FEATURE_BATCH_SIZE": 1024, "EVAL_BATCH_SIZE": None,
           "BN_RECALIBRATE": False},
}
# Epochs, as [tune, half, full, validate every]. Keys of "ft" are label fractions.
V2_EPOCHS = {
    "r18": {
        "pretrain": [5, 15, 30, 1],
        "ft": {1: [100, 100, 200, 10], 10: [30, 30, 60, 3], 100: [4, 24, 48, 1]},
        "ft_transfer": {1: [100, 100, 200, 10], 10: [30, 30, 60, 3], 100: [4, 15, 30, 1]},
        "probe": [50, 50, 100, 1],
    },
    "sm": {
        "pretrain": [10, 25, 50, 1],
        "ft": {1: [100, 100, 200, 10], 10: [30, 30, 60, 3], 100: [4, 24, 48, 1]},
        "ft_transfer": {1: [100, 100, 200, 10], 10: [30, 30, 60, 3], 100: [4, 15, 30, 1]},
        "probe": [50, 50, 100, 1],
    },
}
# The search of the autoencoders. Family -> [corruption, mask patch size].
V2_SEARCH_ROUNDS = 3
V2_SEARCH_FAMILIES = {
    "none": ["none", 1],
    "gaussian": ["gaussian", 1],
    "mask4": ["mask", 4],
    "mask8": ["mask", 8],
}
V2_SEARCH_LR_RANGE = [0.0002, 0.005]  # sampled log-uniformly
V2_SEARCH_STRENGTH_RANGES = {"gaussian": [0.1, 0.8], "mask": [0.25, 0.75]}  # sampled uniformly
# Recipe of pretraining. Batch sizes are [base, alternative] per set.
V2_PRETRAIN = {
    "OPTIMIZER": "adam",
    "WEIGHT_DECAY": 0.0,
    "LR_SCHEDULE": "cosine",
    "WARMUP_FRACTION": 0.05,
    "batch_sizes": {"r18": [128, 256], "sm": [256, 128]},
    "bracket_ratio": 3.0,
}
# Recipe of the cells. Keys of the inner maps are label fractions.
# Weight decays are [base, low, high]; batch sizes are [base, alternative].
V2_FT = {
    "OPTIMIZER": "sgd",
    "MOMENTUM": 0.9,
    "LR_SCHEDULE": "cosine",
    "WARMUP_FRACTION": 0.05,
    "learning_rates": [0.0125, 0.05, 0.2],
    "batch_sizes": {1: [64, 32], 10: [64, 32], 100: [128, 256]},
    "weight_decays": {1: [0.005, 0.0005, 0.05], 10: [0.005, 0.0005, 0.05], 100: [0.0005, 0.00005, 0.005]},
    "alternatives": {1: ["wdlow", "wdhigh", "aug", "batch"], 10: ["wdlow", "wdhigh", "aug", "batch"],
                     100: ["wdlow", "wdhigh", "batch"]},
    "half_augmentations": ["light", "strong"],
}
# Used for the "sm" cells only if the batch-norm pilot decides on Adam.
V2_FT_ADAM = {
    "learning_rates": [0.0003, 0.001, 0.003],
    "weight_decays": {1: [0.0, 0.00005, 0.0005], 10: [0.0, 0.00005, 0.0005], 100: [0.0, 0.00005, 0.0005]},
}
# Recipe of the linear probes.
V2_PROBE = {
    "OPTIMIZER": "sgd",
    "MOMENTUM": 0.9,
    "LR_SCHEDULE": "cosine",
    "WARMUP_FRACTION": 0.05,
    "learning_rates": [0.01, 0.1, 1.0],
    "batch_sizes": [1024, 256],
    "weight_decays": [0.0, 0.0001, 0.001],
    "alternatives": ["wdlow", "wdhigh", "batch"],
}
# Which cells (starting encoder -> label fractions) and rows exist per dataset.
V2_CELLS = {
    "tiny": {"dae": [1, 10, 100], "ae": [1, 10, 100], "scratch": [1, 10, 100]},
    "cifar": {"dae": [1, 10, 100], "ae": [1, 10, 100], "scratch": [1, 10, 100]},
}
V2_ROWS = {"tiny": ["random", "ae", "dae", "sup"], "cifar": ["random", "ae", "dae", "sup"]}
# Choices of scope and procedure.
V2_ENCODER_CHOICE = "rule"  # "rule" (the variant rule's outcome), "resnet18_a" or "resnet18_b"
V2_EPOCH_SCALING = "equal_time"  # "equal_time" or "equal_epochs"; matters only for resnet18_b
V2_PRETRAIN_EXTRA_DOUBLINGS = 1  # 1: an autoencoder that fails T3 is doubled once, within V2_X1_CEILING_HOURS
V2_FT_EXTRA_DOUBLINGS = 1  # 1: a fine-tuning cell that fails T3 is doubled once, within V2_X1_CEILING_HOURS
V2_PROBE_EXTRA_DOUBLINGS = 1  # 1: a probe that fails T3 is doubled once, outside the ceiling
# The second doubling of the DAE: one more doubling of a listed autoencoder after its double failed T3
# (4 x the full length, reported whatever its value). Allowed values [] and ["dae"]; outside the ceiling of the doubles.
V2_PRETRAIN_SECOND_DOUBLE = ["dae"]
V2_X1_CEILING_HOURS = 6  # the ceiling of the doubles: the hours allowed for the doubles of autoencoders and cells; None means no ceiling
V2_TRANSFER_PROCEDURE = "reduced"  # CIFAR-100 cells: "reduced" (learning rate only) or "full" (every tuning step)
V2_SECOND_SEED = ["ae_dae"]  # the second seed: [] or ["ae_dae"]; any other value (such as "sup") has no code and stops the scripts
V2_HALF_LENGTH_LR = ["sup"]  # the learning-rate check at half length: [] or ["sup"]; any other value has no code and stops the scripts
V2_UNTRAINED_HEADLINE = "both"  # untrained row of the tables: "both", "re_estimated" or "default"; read only by make_tables_v2.py
# The variant pilot: minutes per run kind, and the two supervised learning rates.
V2_VARIANT_MINUTES = {"sup": 20, "dae": 30}
V2_VARIANT_LEARNING_RATES = [0.05, 0.2]
# The batch-norm experiment, and the accuracies whose first epoch it reports.
V2_BN_EXPERIMENT = {
    "epochs": 15,
    "learning_rates": {"sgd": [0.0125, 0.05, 0.2, 0.8], "adam": [0.0001, 0.0004, 0.0016, 0.0064]},
}
BN_TARGETS = [15.0, 25.0]
# A copy of ROBUSTNESS_SEVERITIES, written by make_configs_v2.py into every robustness config of a set.
V2_ROBUSTNESS_SEVERITIES = {name: list(values) for name, values in ROBUSTNESS_SEVERITIES.items()}
# The training standard: T2 flat end and T3 small gain from doubling.
STANDARD_FLAT_WINDOW = 0.10
STANDARD_FLAT_MAX_RISE = 0.5
STANDARD_DOUBLING_MAX_GAIN_ABS = 0.5
STANDARD_DOUBLING_MAX_GAIN_REL = 0.04
# What counts as a tie when a setting is chosen among a base and its alternatives.
ALTERNATIVE_MARGIN = 0.3
V2_FT_TRANSFER_EXTRA_DOUBLINGS = 1  # reduced CIFAR-100 procedure: 1 = a few-label cell that fails T3 is doubled once; 0 = never
SHORTER_RUN_MARGIN = ALTERNATIVE_MARGIN  # the rule for a shorter run: it is reported when higher by at least this (the same 0.3)
V2_EVIDENCE = ["sup_strong"]  # [] or ["sup_strong"]: three hold-out-only runs from scratch with the strong augmentation
V2_FAILED_RUNS = []  # reruns and cells' doubles whose every learning rate diverged; set by hand only
# The variant rule and the stop rules of the recipe pilot.
VARIANT_MIN_GAIN = 1.0
VARIANT_MAX_LOSS = 0.5
PILOT_MIN_SUPERVISED_TOP1 = 30.0
PILOT_MIN_KNN_MARGIN = 1.0

# =============================================================================
# SECTION 13: Smoke overrides of the recipes and thresholds of section 12
# What: the values that shrink the sets' recipes to a toy problem, applied
#       on top of SMOKE_OVERRIDES (10 classes, smoke_outputs/) by
#       make_configs_v2.py, decide_v2.py and run_chain.py with --smoke.
# Why:  the toy path runs the real run list through the real code, only
#       smaller. Thresholds that would let toy numbers stop the chain or
#       change the list of toy runs are set far out of reach.
#       V2_ENCODER_CHOICE, V2_PRETRAIN_EXTRA_DOUBLINGS, V2_TRANSFER_PROCEDURE,
#       V2_HALF_LENGTH_LR, V2_SECOND_SEED and V2_PRETRAIN_SECOND_DOUBLE are
#       deliberately not overridden: the toy run uses the real values, so it
#       takes the paths of the learning-rate check at half length, the
#       second seed and the second doubling of the DAE exactly when the real
#       chains do. No toy Tiny-ImageNet cell is doubled
#       (V2_FT_EXTRA_DOUBLINGS 0) and SHORTER_RUN_MARGIN is -1000: every toy
#       cell takes the path of a rerun under the rule for a shorter run, the
#       toy CIFAR-100 cell takes the path of a double (through
#       V2_FT_TRANSFER_EXTRA_DOUBLINGS, which is not overridden), and the
#       toy doubles are reported at their full runs, whatever toy numbers say.
# =============================================================================
SMOKE_OVERRIDES_V2 = {
    "V2_EPOCHS": {
        "r18": {
            "pretrain": [2, 2, 4, 1],
            "ft": {1: [4, 4, 8, 2], 10: [2, 2, 4, 1], 100: [2, 2, 4, 1]},
            "ft_transfer": {1: [4, 4, 8, 2], 10: [2, 2, 4, 1], 100: [2, 2, 4, 1]},
            "probe": [2, 2, 4, 1],
        },
        "sm": {
            "pretrain": [2, 2, 4, 1],
            "ft": {1: [4, 4, 8, 2], 10: [2, 2, 4, 1], 100: [2, 2, 4, 1]},
            "ft_transfer": {1: [4, 4, 8, 2], 10: [2, 2, 4, 1], 100: [2, 2, 4, 1]},
            "probe": [2, 2, 4, 1],
        },
    },
    "V2_SEARCH_ROUNDS": 1,
    "V2_FT": {**V2_FT, "learning_rates": [0.05, 0.2],
              "alternatives": {1: ["wdlow", "aug"], 10: ["wdhigh", "aug"], 100: ["wdhigh", "batch"]}},
    "V2_PROBE": {**V2_PROBE, "learning_rates": [0.1, 1.0], "alternatives": ["wdlow", "wdhigh", "batch"]},
    "LR_MAX_EXTENSIONS": 1,
    "V2_BN_EXPERIMENT": {"epochs": 2, "learning_rates": {"sgd": [0.05, 0.2], "adam": [0.0004, 0.0016]}},
    "V2_VARIANT_MINUTES": {"sup": 0.2, "dae": 0.3},
    "V2_CELLS": {"tiny": {"dae": [1, 100], "ae": [10], "scratch": [100]}, "cifar": {"dae": [1], "scratch": [100]}},
    "V2_ROWS": {"tiny": ["random", "ae", "dae", "sup"], "cifar": ["dae", "sup"]},
    "STANDARD_DOUBLING_MAX_GAIN_ABS": -1000.0,
    "STANDARD_DOUBLING_MAX_GAIN_REL": -1000.0,
    "V2_FT_EXTRA_DOUBLINGS": 0,  # no toy Tiny-ImageNet cell is doubled, so each takes the path of a rerun
    "V2_PROBE_EXTRA_DOUBLINGS": 1,
    "SHORTER_RUN_MARGIN": -1000.0,  # every comparison of the rule for a shorter run goes to the shorter run, whatever toy numbers say
    "V2_X1_CEILING_HOURS": None,
    "V2_EPOCH_SCALING": "equal_epochs",
    "PILOT_MIN_SUPERVISED_TOP1": -1000.0,
    "PILOT_MIN_KNN_MARGIN": -1000.0,
    "BN_RECAL_IMAGES": 500,  # written into every toy config
    "TRAIN_EVAL_IMAGES": 500,  # written into every toy config whose real counterpart sets 10000, and no other
    # Run name -> epoch after which that toy run interrupts itself (the resume path).
    "INTERRUPT_AFTER_EPOCH": {"r18_dae_full": 1},
}
