"""Generic MammaPrint LightningModule.

Wires three independently swappable pieces — an :class:`~ml.models.encoders.base.Encoder`,
an :class:`~ml.models.aggregators.base.Aggregator`, and a :class:`~ml.models.heads.base.Head` —
into a multiple-instance-learning pipeline::

    bag -> encoder (per tile) -> aggregator (bag -> vector) -> head -> prediction

The module depends only on the abstract contracts, so encoders (identity for
precomputed embeddings, VGG16/Virchow2 for raw tiles), aggregators (mean, max,
gated attention, transformer) and heads are selected purely via Hydra config.
Loss, optimizer, LR scheduler and metrics are likewise config-instantiated,
following the ``feature/mil`` reference module.
"""

import functools
import logging
from collections.abc import Sequence
from typing import Any

import lightning.pytorch as pl
import torch
import torchmetrics
from torch import Tensor, nn

from ml.models.aggregators.base import Aggregator
from ml.models.encoders.base import Encoder
from ml.models.heads.base import Head
from ml.typing import Bag, MILSample, SlideMetadata


logger = logging.getLogger(__name__)


class MammaprintModule(pl.LightningModule):
    """MIL module composing encoder -> aggregator -> head.

    Args:
        encoder: Per-tile feature extractor. ``IdentityEncoder`` on the
            precomputed-embeddings path; an image backbone on the end-to-end path.
        aggregator: Bag pooling reducing per-tile features to a slide vector.
        head: Prediction head mapping the slide vector to logits / a scalar.
        output_activation: Applied to the head output (e.g. ``Sigmoid`` for
            binary classification, ``Identity`` for regression / when the loss
            expects logits). Defaults to identity.
        loss: Loss module. ``None`` disables training (e.g. predict-only).
        optimizer: A ``functools.partial`` of an optimizer, bound to the model
            parameters in :meth:`configure_optimizers`.
        lr_scheduler: Optional dict with a ``scheduler`` partial and an optional
            ``monitor`` key, mirroring the ``feature/mil`` convention.
        metrics: Torchmetrics keyed by name; cloned per ``train``/``valid``/``test``.
    """

    def __init__(
        self,
        encoder: Encoder,
        aggregator: Aggregator[Any],
        head: Head,
        output_activation: nn.Module | None = None,
        loss: nn.Module | None = None,
        optimizer: functools.partial[torch.optim.Optimizer] | None = None,
        lr_scheduler: dict[str, Any] | None = None,
        metrics: dict[str, torchmetrics.Metric] | None = None,
        aggregator_weight_decay: float | None = None,
        aggregator_lr_scale: float = 1.0,
        log_grokking_diagnostics: bool = False,
    ) -> None:
        super().__init__()
        if aggregator_lr_scale <= 0:
            raise ValueError("aggregator_lr_scale must be positive.")
        if aggregator_weight_decay is not None and aggregator_weight_decay < 0:
            raise ValueError("aggregator_weight_decay must be non-negative.")
        self.encoder = encoder
        self.aggregator = aggregator
        self.head = head
        self.output_activation = output_activation or nn.Identity()
        self.loss = loss
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.aggregator_weight_decay = aggregator_weight_decay
        self.aggregator_lr_scale = float(aggregator_lr_scale)
        self.log_grokking_diagnostics = bool(log_grokking_diagnostics)

        base = torchmetrics.MetricCollection(dict(metrics) if metrics else {})
        self.train_metrics = base.clone(prefix="train/")
        self.valid_metrics = base.clone(prefix="valid/")
        self.test_metrics = base.clone(prefix="test/")

    def forward(self, bag: Bag) -> tuple[Tensor, Tensor | None]:
        """Run one slide through encoder -> aggregator -> head.

        Args:
            bag: One slide's flat tile tensor ``(N, D)`` / ``(N, C, H, W)``. The
                encoder is applied per tile (identity for precomputed embeddings,
                an image backbone for raw tiles).

        Returns:
            ``(prediction, attention)`` where ``prediction`` has shape ``(out_dim,)``
            and ``attention`` is the aggregator's weights or ``None``.

        Note: multi-scale handling (a list of aligned regions) lives entirely in
        :class:`~ml.models.aggregators.multiscale.MultiScaleMIL`, which holds its own
        encoder — so the module stays flat and never imports multilevel code.
        """
        encoded = self.encoder(bag)  # (N, ...) -> (N, encoder.out_dim)
        pooled, attention = self.aggregator(encoded)  # (aggregator.out_dim,), attn|None
        prediction = self.output_activation(self.head(pooled))  # (out_dim,)
        return prediction, attention

    def _forward_batch(self, bags: Sequence[Bag]) -> tuple[Tensor, list[Tensor | None]]:
        """Run a batch of variable-length bags, stacking per-slide predictions."""
        predictions: list[Tensor] = []
        attentions: list[Tensor | None] = []
        for bag in bags:
            prediction, attention = self(bag)
            predictions.append(prediction)
            attentions.append(attention)
        return torch.stack(predictions), attentions

    def _step(
        self,
        batch: list[MILSample],
        stage: str,
        metrics: torchmetrics.MetricCollection,
    ) -> Tensor:
        bags, labels, _ = _unpack_batch(batch)
        y = torch.stack(labels).to(self.device)
        y_pred, _ = self._forward_batch(bags)

        if self.loss is None:
            raise RuntimeError("A loss is required for training/validation steps.")

        loss = self.loss(y_pred, y)
        self.log(
            f"{stage}/loss",
            loss,
            on_step=stage == "train",
            on_epoch=True,
            batch_size=len(batch),
        )

        metrics.update(y_pred, y)
        self.log_dict(metrics, on_step=False, on_epoch=True)
        return loss

    def training_step(self, batch: list[MILSample], batch_idx: int) -> Tensor:
        return self._step(batch, "train", self.train_metrics)

    def validation_step(self, batch: list[MILSample], batch_idx: int) -> Tensor:
        return self._step(batch, "valid", self.valid_metrics)

    def test_step(self, batch: list[MILSample], batch_idx: int) -> Tensor:
        return self._step(batch, "test", self.test_metrics)

    @staticmethod
    def _module_l2_norm(module: nn.Module) -> float:
        sq_sum = 0.0
        for param in module.parameters():
            if param.requires_grad:
                sq_sum += float(param.detach().float().square().sum().item())
        return sq_sum**0.5

    def on_before_optimizer_step(self, optimizer: Any) -> None:
        if not self.log_grokking_diagnostics:
            return
        sq_sum = 0.0
        for param in self.parameters():
            if param.grad is not None:
                sq_sum += float(param.grad.detach().float().square().sum().item())
        self.log(
            "train/grad_norm_total",
            sq_sum**0.5,
            on_step=False,
            on_epoch=True,
        )

    def on_train_epoch_end(self) -> None:
        if not self.log_grokking_diagnostics:
            return
        enc_norm = self._module_l2_norm(self.encoder)
        agg_norm = self._module_l2_norm(self.aggregator)
        head_norm = self._module_l2_norm(self.head)
        total_norm = (enc_norm**2 + agg_norm**2 + head_norm**2) ** 0.5
        metrics: dict[str, float] = {
            "norm/encoder": enc_norm,
            "norm/aggregator": agg_norm,
            "norm/head": head_norm,
            "norm/total": total_norm,
        }
        train_loss = self.trainer.callback_metrics.get("train/loss_epoch")
        valid_loss = self.trainer.callback_metrics.get("valid/loss")
        if train_loss is not None and valid_loss is not None:
            metrics["diag/val_minus_train_loss"] = float(valid_loss) - float(train_loss)
        self.log_dict(metrics, on_step=False, on_epoch=True)

    def predict_step(self, batch: list[MILSample], batch_idx: int) -> dict[str, Any]:
        bags, _, metadata = _unpack_batch(batch)
        predictions, attentions = self._forward_batch(bags)
        return {
            "predictions": predictions,
            "attentions": attentions,
            "metadata": metadata,
        }

    def configure_optimizers(self) -> Any:
        if self.optimizer is None:
            return None

        if self.aggregator_weight_decay is None and self.aggregator_lr_scale == 1.0:
            optimizer = self.optimizer(self.parameters())
        else:
            agg_ids = {id(p) for p in self.aggregator.parameters()}
            agg_params = [p for p in self.aggregator.parameters() if p.requires_grad]
            other_params = [
                p
                for p in self.parameters()
                if p.requires_grad and id(p) not in agg_ids
            ]
            groups: list[dict[str, Any]] = []
            if other_params:
                groups.append({"params": other_params})
            if agg_params:
                agg_group: dict[str, Any] = {"params": agg_params}
                if self.aggregator_weight_decay is not None:
                    agg_group["weight_decay"] = self.aggregator_weight_decay
                groups.append(agg_group)
            optimizer = self.optimizer(groups)
            if agg_params and self.aggregator_lr_scale != 1.0:
                optimizer.param_groups[-1]["lr"] *= self.aggregator_lr_scale
        config: dict[str, Any] = {"optimizer": optimizer}

        if self.lr_scheduler:
            scheduler = {"scheduler": self.lr_scheduler["scheduler"](optimizer)}
            if monitor := self.lr_scheduler.get("monitor"):
                scheduler["monitor"] = monitor
            config["lr_scheduler"] = scheduler

        return config


def _unpack_batch(
    batch: list[MILSample],
) -> tuple[list[Bag], list[Tensor], list[SlideMetadata]]:
    """Split a list-of-samples batch into parallel lists of bags/labels/metadata."""
    bags = [sample[0] for sample in batch]
    labels = [sample[1] for sample in batch]
    metadata = [sample[2] for sample in batch]
    return bags, labels, metadata


__all__ = ["MammaprintModule"]
