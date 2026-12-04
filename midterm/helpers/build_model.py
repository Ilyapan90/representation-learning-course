"""build_model: the LightningModule of a run's mode, like the course's utils.build_model."""

# =============================================================================
# SECTION 1: Imports
# What: os, the model classes of model.py and the feature-extraction helper.
# Why:  this is the one place that maps a mode to its model, as in the course.
# =============================================================================
import os

from helpers.extract_features import extract_features
from model import DenoisingAutoEncoder, EncoderClassifier


# =============================================================================
# SECTION 2: Mode -> model
# What: "pretrain": a DenoisingAutoEncoder with the run's corruption, the
#       datamodule's channel statistics and the validation seed.
#       "linear_probe" and "finetune": an EncoderClassifier that loads
#       ENCODER_PATH (relative to OUTPUT_ROOT); frozen for the probe. For the
#       probe, the fixed mean and standard deviation of h over the training
#       images are set on the model: taken from the datamodule's feature
#       cache when it has one (CACHE_FEATURES), otherwise computed here (on
#       EVAL_DEVICE, in batches of FEATURE_BATCH_SIZE). Both kinds of model get the
#       run's ENCODER and its optimiser settings (OPTIMIZER, WEIGHT_DECAY,
#       MOMENTUM, LR_SCHEDULE, WARMUP_FRACTION); the defaults in config.py
#       are the course's small encoder and Adam at a constant learning rate
#       without weight decay or warm-up.
# Why:  train.py and the checks build models the same way. Each model builds
#       its encoder first and nothing here draws random numbers before that,
#       so under the run's seed the starting weights are always the same. The
#       statistics are handed over as plain lists so they can be stored with
#       the model's hyperparameters. The cache holds the same statistics,
#       computed by cache_probe_features from the same features, so a cached
#       probe is scaled exactly as an uncached one.
# =============================================================================
def build_model(cfg, learning_rate, datamodule):
    mode = cfg["MODE"]
    v2_settings = {
        "encoder_name": cfg["ENCODER"],
        "optimizer": cfg["OPTIMIZER"],
        "weight_decay": cfg["WEIGHT_DECAY"],
        "momentum": cfg["MOMENTUM"],
        "lr_schedule": cfg["LR_SCHEDULE"],
        "warmup_fraction": cfg["WARMUP_FRACTION"],
    }
    if mode == "pretrain":
        return DenoisingAutoEncoder(
            learning_rate=learning_rate,
            latent_dim=cfg["LATENT_DIM"],
            corruption=cfg["CORRUPTION"],
            corruption_strength=cfg["CORRUPTION_STRENGTH"],
            mask_patch_size=cfg["MASK_PATCH_SIZE"],
            channel_mean=datamodule.mean.tolist(),
            channel_std=datamodule.std.tolist(),
            val_corruption_seed=cfg["VAL_CORRUPTION_SEED"],
            image_log_every_n_epochs=cfg["IMAGE_LOG_EVERY_N_EPOCHS"],
            **v2_settings,
        )

    if mode in ("linear_probe", "finetune"):
        encoder_path = os.path.normpath(os.path.join(cfg["OUTPUT_ROOT"], cfg["ENCODER_PATH"]))
        model = EncoderClassifier(
            learning_rate=learning_rate,
            num_classes=datamodule.num_classes,
            latent_dim=cfg["LATENT_DIM"],
            encoder_path=encoder_path,
            freeze_encoder=(mode == "linear_probe"),
            **v2_settings,
        )
        if mode == "linear_probe" and datamodule.feature_cache is not None:
            model.set_feature_scaling(datamodule.feature_cache["mean"], datamodule.feature_cache["std"])
        elif mode == "linear_probe":
            features = extract_features(model.encoder, datamodule.train_images, datamodule.mean,
                                        datamodule.std, cfg["EVAL_DEVICE"], batch_size=cfg["FEATURE_BATCH_SIZE"])
            # A dimension that never changes would divide by zero; 1e-6 keeps it finite.
            model.set_feature_scaling(features.mean(dim=0), features.std(dim=0).clamp_min(1e-6))
        return model

    raise ValueError(f"build_model has no model for mode {mode!r}")
