"""The LightningModules of Part A.

DenoisingAutoEncoder: the course's convolutional autoencoder (lec6/model.py,
AutoEncoder) at 3x64x64, whose encoder sees a corrupted image and whose decoder
must reconstruct the clean one. EncoderClassifier: a saved encoder plus a
linear head (the course's class), for the linear probe and fine-tuning.
"""

# =============================================================================
# SECTION 1: Imports
# What: torch, Lightning, torchmetrics (accuracy), torchvision (image grids)
#       and two helpers.
# Why:  the encoder comes from build_encoder, so every model shares the same
#       layers; the corruption comes from apply_corruption.
# =============================================================================
import torch
import torchmetrics
import torchvision
from torch import nn, optim
import pytorch_lightning as pl

from helpers.apply_corruption import apply_corruption
from helpers.build_encoder import build_encoder


class DenoisingAutoEncoder(pl.LightningModule):
    """Encoder and mirror decoder. The loss compares the reconstruction of a corrupted image with the clean image.

    With corruption "none" this is exactly the course's plain autoencoder.
    """

    # =========================================================================
    # SECTION 2: Build the encoder, the decoder and the loss
    # What: the encoder from build_encoder, then the course's mirror decoder:
    #       a linear layer back to 64x16x16 and two transposed convolutions
    #       (16 -> 32 -> 64 pixels). The channel statistics are kept as buffers.
    # Why:  the encoder is built first, right after the run's seed, so it starts
    #       from exactly the weights saved in encoders/random_init.pt. The last
    #       layer has no activation because the target is the normalised image,
    #       whose values are not limited to (0, 1).
    # =========================================================================
    def __init__(self, learning_rate, latent_dim, corruption, corruption_strength, mask_patch_size,
                 channel_mean, channel_std, val_corruption_seed, image_log_every_n_epochs):
        super().__init__()
        self.save_hyperparameters()  # shows the settings in TensorBoard's HPARAMS tab, as in the course
        self.lr = learning_rate
        self.corruption = corruption
        self.corruption_strength = corruption_strength
        self.mask_patch_size = mask_patch_size
        self.val_corruption_seed = val_corruption_seed
        self.image_log_every_n_epochs = image_log_every_n_epochs

        self.encoder = build_encoder(latent_dim)  # [B, 3, 64, 64] -> [B, latent_dim]
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64 * 16 * 16),  # [B, latent_dim] -> [B, 16384]
            nn.ReLU(),  # [B, 16384] -> [B, 16384]
            nn.Unflatten(1, (64, 16, 16)),  # [B, 16384] -> [B, 64, 16, 16]
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),  # -> [B, 32, 32, 32]
            nn.ReLU(),  # [B, 32, 32, 32] -> [B, 32, 32, 32]
            nn.ConvTranspose2d(32, 3, kernel_size=3, stride=2, padding=1, output_padding=1),  # -> [B, 3, 64, 64]
        )
        self.loss_fn = nn.MSELoss()
        # Buffers move to the device with the model; they are not weights, so they stay out of the state dict.
        self.register_buffer("channel_mean", torch.tensor(channel_mean, dtype=torch.float32), persistent=False)
        self.register_buffer("channel_std", torch.tensor(channel_std, dtype=torch.float32), persistent=False)

    def forward(self, x):
        z = self.encoder(x)  # [B, 3, 64, 64] -> [B, latent_dim]
        return self.decoder(z)  # [B, latent_dim] -> [B, 3, 64, 64]

    # =========================================================================
    # SECTION 3: Training step: corrupt, reconstruct, compare with the clean image
    # What: corrupts the clean batch on the device, reconstructs it, and takes
    #       the mean squared error against the clean batch. Logs train_loss per
    #       step, and its epoch mean under train_loss_epoch for the callbacks.
    # Why:  a denoising autoencoder learns by repairing damage, so the damage is
    #       added before the encoder while the loss still compares with the
    #       clean image. The batch holds images only: no label can reach here.
    #       The epoch mean has its own name and stays out of TensorBoard, so the
    #       step curve keeps the plain name train_loss.
    # =========================================================================
    def training_step(self, batch, batch_idx):
        x = batch  # [B, 3, 64, 64], clean and normalised
        x_tilde = apply_corruption(x, self.corruption, self.corruption_strength, self.mask_patch_size,
                                   self.channel_mean, self.channel_std)
        loss = self.loss_fn(self(x_tilde), x)
        self.log("train_loss", loss, on_step=True, on_epoch=False)
        self.log("train_loss_epoch", loss, on_step=False, on_epoch=True, logger=False)
        return loss

    # =========================================================================
    # SECTION 4: Validation step: the model's own loss and the clean error
    # What: val_loss is the denoising loss with a seeded corruption (a CPU
    #       generator seeded with VAL_CORRUPTION_SEED + batch_idx); val_clean_mse
    #       is the reconstruction error of the clean image fed in as it is.
    # Why:  seeding makes val_loss the same number every time it is computed,
    #       so trials can be compared. val_clean_mse measures every trial on the
    #       same task (no corruption), which the required plot of reconstruction
    #       error against k-NN accuracy needs. For the plain autoencoder the two
    #       are equal.
    # =========================================================================
    def validation_step(self, batch, batch_idx):
        x = batch
        generator = torch.Generator().manual_seed(self.val_corruption_seed + batch_idx)
        x_tilde = apply_corruption(x, self.corruption, self.corruption_strength, self.mask_patch_size,
                                   self.channel_mean, self.channel_std, generator=generator)
        recon_tilde = self(x_tilde)
        val_loss = self.loss_fn(recon_tilde, x)
        val_clean_mse = val_loss if self.corruption == "none" else self.loss_fn(self(x), x)
        self.log("val_loss", val_loss, on_step=False, on_epoch=True)
        self.log("val_clean_mse", val_clean_mse, on_step=False, on_epoch=True)
        epoch_number = self.current_epoch + 1
        is_image_epoch = epoch_number % self.image_log_every_n_epochs == 0 or epoch_number == self.trainer.max_epochs
        if batch_idx == 0 and is_image_epoch:
            self._log_reconstructions(x, x_tilde, recon_tilde, "val_reconstructions")
        return val_loss

    # =========================================================================
    # SECTION 5: Image grid for TensorBoard
    # What: 8 images in three rows: clean, corrupted, reconstruction, converted
    #       back to pixel colours.
    # Why:  a picture shows at once what the corruption does and what the
    #       decoder recovers. It is logged only now and then to keep logs small.
    # =========================================================================
    def _log_reconstructions(self, x, x_tilde, recon, tag):
        if self.logger is None:
            return
        n = min(8, x.size(0))
        mean = self.channel_mean.view(1, -1, 1, 1)
        std = self.channel_std.view(1, -1, 1, 1)
        rows = torch.cat([x[:n], x_tilde[:n], recon[:n]]) * std + mean
        grid = torchvision.utils.make_grid(rows.detach().float().clamp(0, 1).cpu(), nrow=n)
        self.logger.experiment.add_image(tag, grid, self.global_step)

    # =========================================================================
    # SECTION 6: Optimiser
    # What: Adam with a constant learning rate, as in the course.
    # Why:  the course uses no scheduler and no weight decay; the learning rate
    #       is one of the tuned hyperparameters.
    # =========================================================================
    def configure_optimizers(self):
        return optim.Adam(self.parameters(), lr=self.lr)


class EncoderClassifier(pl.LightningModule):
    """A saved encoder plus a new linear head. Used for the linear probe and for fine-tuning.

    The course's class (lec6/model.py), at 3x64x64. freeze_encoder=True trains
    only the head (linear probe); False trains the encoder and the head
    (fine-tuning, and the supervised baseline when the encoder is random init).
    """

    # =========================================================================
    # SECTION 7: Build the classifier
    # What: the encoder from build_encoder, its weights from encoder_path (none
    #       are loaded when it is None), a linear head on h, the feature-scaling
    #       buffers (mean 0 and std 1 unless set_feature_scaling changes them),
    #       and top-1 / top-5 accuracy objects for validation and test.
    # Why:  the same layers as every other encoder, so any saved encoder loads.
    #       A frozen encoder is put in eval mode with gradients off, as in the
    #       course. The scaling buffers are saved with the classifier, so a
    #       saved probe always applies the scaling it was trained with.
    # =========================================================================
    def __init__(self, learning_rate, num_classes, latent_dim, encoder_path, freeze_encoder=False):
        super().__init__()
        self.save_hyperparameters()
        self.lr = learning_rate
        self.freeze_encoder = freeze_encoder

        self.encoder = build_encoder(latent_dim)  # [B, 3, 64, 64] -> [B, latent_dim]
        if encoder_path is not None:
            state_dict = torch.load(encoder_path, map_location="cpu", weights_only=True)
            self.encoder.load_state_dict(state_dict)
        self.head = nn.Linear(latent_dim, num_classes)  # [B, latent_dim] -> [B, num_classes]
        self.register_buffer("feature_mean", torch.zeros(latent_dim))
        self.register_buffer("feature_std", torch.ones(latent_dim))

        # eval() before freezing: a frozen encoder must stay exactly as it is.
        # train() below keeps it so, because Lightning calls train() every epoch.
        if self.freeze_encoder:
            self.encoder.eval()
            for p in self.encoder.parameters():
                p.requires_grad = False

        self.loss_fn = nn.CrossEntropyLoss()
        self.num_classes = num_classes
        self.val_accuracy_top1 = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes, top_k=1)
        self.val_accuracy_top5 = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes, top_k=5)
        self.test_accuracy_top1 = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes, top_k=1)
        self.test_accuracy_top5 = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes, top_k=5)
        self.test_top5 = None  # filled by the test run: the five best classes of every test image

    # =========================================================================
    # SECTION 8: Feature scaling, train mode and the forward pass
    # What: set_feature_scaling stores a fixed per-dimension mean and standard
    #       deviation of h (linear probe only); train() keeps a frozen encoder
    #       in eval mode; forward is head((encoder(x) - mean) / std).
    # Why:  the four encoders give h on very different scales (a random-init
    #       encoder gives tiny values); with one learning rate an unscaled probe
    #       would be under-trained for some of them. The classifier is still
    #       exactly W h + b, only re-parameterised. Fine-tuning keeps 0 and 1.
    # =========================================================================
    def set_feature_scaling(self, mean, std):
        self.feature_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.feature_std.copy_(torch.as_tensor(std, dtype=torch.float32))

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(self, x):
        h = self.encoder(x)  # [B, 3, 64, 64] -> [B, latent_dim]
        return self.head((h - self.feature_mean) / self.feature_std)  # -> [B, num_classes]

    # =========================================================================
    # SECTION 9: Training step
    # What: cross-entropy on the labels; logs train_loss and train_top1 per
    #       step, and their epoch means as train_loss_epoch / train_top1_epoch
    #       (for the callbacks only). Accuracies are in percent.
    # Why:  Lightning calls the callbacks' end-of-epoch hook before the
    #       model's, so the epoch means must be logged here, in the step, to be
    #       ready in time. The plain names keep the step curves in TensorBoard.
    # =========================================================================
    def training_step(self, batch, batch_idx):
        x, y = batch
        scores = self(x)
        loss = self.loss_fn(scores, y)
        top1 = torchmetrics.functional.accuracy(scores, y, task="multiclass", num_classes=self.num_classes) * 100
        self.log("train_loss", loss, on_step=True, on_epoch=False)
        self.log("train_top1", top1, on_step=True, on_epoch=False)
        self.log("train_loss_epoch", loss, on_step=False, on_epoch=True, logger=False)
        self.log("train_top1_epoch", top1, on_step=False, on_epoch=True, logger=False)
        return loss

    # =========================================================================
    # SECTION 10: Validation and test
    # What: the loss per batch, and top-1 / top-5 accuracy accumulated over the
    #       whole split and logged in percent at its end (val_top1, val_top5,
    #       test_top1, test_top5). The test run also keeps the five best classes
    #       of every test image in self.test_top5, in the test split's order.
    # Why:  the hold-out top-1 picks the learning rate and the epoch; the test
    #       numbers are the final results; the per-image predictions feed the
    #       paired bootstrap and the per-class analysis.
    # =========================================================================
    def validation_step(self, batch, batch_idx):
        x, y = batch
        scores = self(x)
        self.log("val_loss", self.loss_fn(scores, y), on_step=False, on_epoch=True)
        self.val_accuracy_top1.update(scores, y)
        self.val_accuracy_top5.update(scores, y)

    def on_validation_epoch_end(self):
        self.log("val_top1", self.val_accuracy_top1.compute() * 100)
        self.log("val_top5", self.val_accuracy_top5.compute() * 100)
        self.val_accuracy_top1.reset()
        self.val_accuracy_top5.reset()

    def on_test_epoch_start(self):
        self.test_batches_top5 = []

    def test_step(self, batch, batch_idx):
        x, y = batch
        scores = self(x)
        self.log("test_loss", self.loss_fn(scores, y), on_step=False, on_epoch=True)
        self.test_accuracy_top1.update(scores, y)
        self.test_accuracy_top5.update(scores, y)
        self.test_batches_top5.append(scores.topk(5, dim=1).indices.cpu())

    def on_test_epoch_end(self):
        self.log("test_top1", self.test_accuracy_top1.compute() * 100)
        self.log("test_top5", self.test_accuracy_top5.compute() * 100)
        self.test_accuracy_top1.reset()
        self.test_accuracy_top5.reset()
        self.test_top5 = torch.cat(self.test_batches_top5)

    # =========================================================================
    # SECTION 11: Optimiser
    # What: Adam over the trainable parameters only.
    # Why:  in the linear probe only the head is trainable, so only the head is
    #       optimised (the course's rule).
    # =========================================================================
    def configure_optimizers(self):
        params = [p for p in self.parameters() if p.requires_grad]
        return optim.Adam(params, lr=self.lr)
