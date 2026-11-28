"""Every setting of the Part A pipeline and its default value.

This is a plain module of upper-case constants, as in the course (lec6/config.py).
A run never edits this file. Each run has its own YAML file under configs/ that
names only the settings that differ from these defaults; helpers/load_config.py
merges the two. Run settings are read by train.py for the run at hand. Recipe
settings are read by make_configs.py when it writes the config files.
"""

# =============================================================================
# SECTION 1: Identity of a run
# What: the name, group and mode of a run. They have no default.
# Why:  every config file must state them, so load_config rejects a file that
#       leaves one out. The name labels the results file, the log, the
#       TensorBoard folder and any saved weights.
# =============================================================================
RUN_NAME = None  # unique name, for example "tune_r0_mask4"
GROUP = None  # sub-folder for results and logs: "tuning", "final", "finetune", ...
# One of: "pretrain", "random_init", "linear_probe", "finetune", "knn",
# "layer_check", "retrieval", "robustness"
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
#       smoke or pilot run (OUTPUT_ROOT "smoke_outputs" or "pilot_outputs")
#       cannot touch a real result.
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
LATENT_DIM = 64  # width of h, the course's value. Every encoder must use the same value.
BATCH_SIZE = 256  # training and validation batch size of this run
LEARNING_RATES = [0.001]  # pretrain needs exactly one; classifier modes try each and keep the best
NUM_EPOCHS = 10  # maximum number of epochs
VAL_EVERY_N_EPOCHS = 1  # validation interval
EARLY_STOPPING_PATIENCE = 5  # classifier modes: validation checks without improvement before stopping
AUGMENT = False  # random crop and flip (fine-tuning only)
AUGMENT_PADDING = 4  # pixels of padding for the random crop
CORRUPTION = "none"  # "none", "gaussian", "mask" or "salt_pepper"
CORRUPTION_STRENGTH = 0.0  # sigma (gaussian) or fraction (mask, salt_pepper), in pixel units
MASK_PATCH_SIZE = 1  # 1, 4 or 8
SAVE_ENCODER = False  # pretrain: save the best-validation-k-NN encoder as encoders/<RUN_NAME>.pt
IMAGE_LOG_EVERY_N_EPOCHS = 10  # reconstruction image grids in TensorBoard
ENCODER_PATH = None  # encoder file a classifier or evaluation run loads
SAVE_ENCODER_AS = None  # finetune: also save the fine-tuned encoder alone under this path
ENCODER_PATHS = {}  # retrieval: display name -> encoder file
CLASSIFIER_PATH = None  # robustness: the saved linear-probe classifier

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
# What: the values make_configs.py uses when it writes the pretraining configs.
# Why:  a recipe is changed here and the configs are regenerated, so each
#       run's own file always states the exact values that run used.
#       Proxy (10 epochs) is the tuning setting, full (50 epochs) the setting
#       of the final models.
# =============================================================================
PROXY_EPOCHS = 10  # epochs of a tuning trial
FULL_EPOCHS = 50  # epochs of a final pretraining run
PRETRAIN_BATCH_SIZE = 256
TUNING_ROUNDS = 5  # trials per family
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
# What: the values make_configs.py uses when it writes the classifier configs.
# Why:  every model, the from-scratch baseline included, gets the same grid
#       and the same epoch limits, so no model is favoured by its tuning.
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
# Why:  these are fixed in advance and not tuned. The seen-corruption values
#       are filled in by make_configs.py bonus from results/selection.json.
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
# Why:  make_configs.py --smoke applies these on top of the defaults, so the
#       smoke path runs the real run list with the real code, only smaller,
#       and writes everything under smoke_outputs/.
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
