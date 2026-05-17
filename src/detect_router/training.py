"""Two-stage DetectRouter training."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Dict, Optional

from .config import TrainConfig, resolve_model_name
from .data import filter_stage1, filter_stage2, load_class_mapping, load_json, make_dataloader
from .model import PrototypeRouter, build_tokenizer


def _select_device(requested: str):
    import torch

    if requested.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def _save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if is_dataclass(payload):
        payload = asdict(payload)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)


class RouterTrainer:
    def __init__(self, cfg: TrainConfig) -> None:
        self.cfg = cfg
        self.run_dir = cfg.experiment.output_dir / cfg.experiment.name
        self.model_dir = self.run_dir / "checkpoints"
        self.log_dir = self.run_dir / "logs"
        self.device = _select_device(cfg.device)

    def prepare(self) -> None:
        import torch

        torch.manual_seed(self.cfg.experiment.seed)
        self.class_to_id, self.id_to_class = load_class_mapping(self.cfg.dataset.class_mapping)
        cache_dir = str(self.cfg.experiment.cache_dir) if self.cfg.experiment.cache_dir else None
        padding_side = "left" if "llm2vec" in self.cfg.encoder.name.lower() else "right"
        tokenizer_name = resolve_model_name(self.cfg.encoder.base_model) if self.cfg.encoder.base_model else self.cfg.encoder.pretrained_name
        self.tokenizer = build_tokenizer(
            tokenizer_name,
            cache_dir=cache_dir,
            padding_side=padding_side,
            trust_remote_code=self.cfg.encoder.trust_remote_code,
            local_files_only=self.cfg.encoder.local_files_only,
        )
        self.model = PrototypeRouter.build(
            model_name=self.cfg.encoder.pretrained_name,
            num_classes=len(self.class_to_id),
            prototypes_per_class=self.cfg.prototype.prototypes_per_class,
            similarity=self.cfg.prototype.similarity,
            temperature=self.cfg.prototype.temperature,
            freeze_base=self.cfg.encoder.freeze_base,
            feature_norm=self.cfg.prototype.feature_norm,
            init=self.cfg.prototype.init,
            cache_dir=cache_dir,
            trust_remote_code=self.cfg.encoder.trust_remote_code,
            local_files_only=self.cfg.encoder.local_files_only,
            base_model_name=resolve_model_name(self.cfg.encoder.base_model) if self.cfg.encoder.base_model else None,
            supervised_adapter_name=resolve_model_name(self.cfg.encoder.supervised_adapter) if self.cfg.encoder.supervised_adapter else None,
        ).to(self.device)

        train_samples = load_json(self.cfg.dataset.train_file)
        val_samples = load_json(self.cfg.dataset.val_file)
        stage1_train = filter_stage1(train_samples)
        stage2_train = filter_stage2(train_samples)
        stage1_val = filter_stage1(val_samples) or val_samples
        stage2_val = filter_stage2(val_samples)
        if not stage1_train and self.cfg.stage1.epochs > 0:
            raise ValueError("Stage 1 requires generated samples with source='generated' and class_id.")

        self.stage1_loader = make_dataloader(
            stage1_train,
            self.tokenizer,
            self.class_to_id,
            self.cfg.dataset.max_length,
            self.cfg.stage1.batch_size,
            self.cfg.dataset.num_workers,
            shuffle=True,
        )
        self.stage1_val_loader = make_dataloader(
            stage1_val,
            self.tokenizer,
            self.class_to_id,
            self.cfg.dataset.max_length,
            self.cfg.stage1.batch_size,
            self.cfg.dataset.num_workers,
            shuffle=False,
        )
        self.stage2_loader = None
        self.stage2_val_loader = None
        if stage2_train:
            self.stage2_loader = make_dataloader(
                stage2_train,
                self.tokenizer,
                self.class_to_id,
                self.cfg.dataset.max_length,
                self.cfg.stage2.batch_size,
                self.cfg.dataset.num_workers,
                shuffle=True,
                require_scores=True,
            )
            self.stage2_val_loader = make_dataloader(
                stage2_val or stage2_train,
                self.tokenizer,
                self.class_to_id,
                self.cfg.dataset.max_length,
                self.cfg.stage2.batch_size,
                self.cfg.dataset.num_workers,
                shuffle=False,
                require_scores=True,
            )
        _save_json(self.run_dir / "resolved_config.json", self.cfg)

    def _optimizer(self, lr: float, weight_decay: float):
        import torch

        return torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)

    def _run_stage1_epoch(self, loader, optimizer) -> Dict[str, float]:
        import torch
        import torch.nn.functional as F
        from torch.nn.utils import clip_grad_norm_

        self.model.train()
        total_loss = total_ce = total_sep = total_norm = 0.0
        correct = total = 0
        for step, batch in enumerate(loader, start=1):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["label"].to(self.device)
            logits, _ = self.model(input_ids, attention_mask)
            ce_loss = F.cross_entropy(logits, labels) * self.cfg.stage1.ce_weight
            sep_loss, norm_loss = self.model.prototype_regularization(
                self.cfg.prototype.separation_margin,
                self.cfg.prototype.norm_weight,
            )
            loss = ce_loss + self.cfg.prototype.separation_weight * sep_loss + norm_loss
            optimizer.zero_grad()
            loss.backward()
            clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
            optimizer.step()
            total_loss += loss.item()
            total_ce += ce_loss.item()
            total_sep += sep_loss.item()
            total_norm += norm_loss.item()
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            total += labels.numel()
            if step % max(self.cfg.logging_steps, 1) == 0:
                print(f"stage1 step={step} loss={total_loss / step:.4f} acc={correct / max(total, 1):.4f}")
        steps = max(len(loader), 1)
        return {
            "loss": total_loss / steps,
            "ce_loss": total_ce / steps,
            "sep_loss": total_sep / steps,
            "norm_loss": total_norm / steps,
            "accuracy": correct / max(total, 1),
        }

    def _run_stage2_epoch(self, loader, optimizer, anchor) -> Dict[str, float]:
        import torch.nn.functional as F
        from torch.nn.utils import clip_grad_norm_

        self.model.train()
        totals = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "sep": 0.0, "norm": 0.0, "anchor": 0.0}
        correct = total = 0
        score_temperature = max(float(self.cfg.stage2.score_temperature), 1e-8)
        for step, batch in enumerate(loader, start=1):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["label"].to(self.device)
            has_label = batch["has_label"].to(self.device)
            score_targets = batch["score_targets"].to(self.device)
            logits, _ = self.model(input_ids, attention_mask)
            target_distribution = F.softmax(score_targets / score_temperature, dim=-1)
            predicted_log_distribution = F.log_softmax(logits, dim=-1)
            if self.cfg.stage2.ce_weight > 0 and has_label.any():
                ce_loss = F.cross_entropy(logits[has_label], labels[has_label]) * self.cfg.stage2.ce_weight
            else:
                ce_loss = logits.new_zeros(())
            kl_loss = F.kl_div(predicted_log_distribution, target_distribution, reduction="batchmean")
            sep_loss, norm_loss = self.model.prototype_regularization(
                self.cfg.prototype.separation_margin,
                self.cfg.prototype.norm_weight,
            )
            if anchor is not None and self.cfg.stage2.anchor_weight > 0:
                anchor_loss = F.mse_loss(self.model.prototypes, anchor) * self.cfg.stage2.anchor_weight
            else:
                anchor_loss = logits.new_zeros(())
            loss = (
                ce_loss
                + self.cfg.stage2.kl_weight * kl_loss
                + self.cfg.prototype.separation_weight * sep_loss
                + norm_loss
                + anchor_loss
            )
            optimizer.zero_grad()
            loss.backward()
            clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
            optimizer.step()
            totals["loss"] += loss.item()
            totals["ce"] += ce_loss.item()
            totals["kl"] += kl_loss.item()
            totals["sep"] += sep_loss.item()
            totals["norm"] += norm_loss.item()
            totals["anchor"] += anchor_loss.item()
            if has_label.any():
                correct += (logits[has_label].argmax(dim=-1) == labels[has_label]).sum().item()
                total += int(has_label.sum().item())
            if step % max(self.cfg.logging_steps, 1) == 0:
                print(f"stage2 step={step} loss={totals['loss'] / step:.4f} acc={correct / max(total, 1):.4f}")
        steps = max(len(loader), 1)
        return {**{key: value / steps for key, value in totals.items()}, "accuracy": correct / max(total, 1)}

    def _evaluate_accuracy(self, loader) -> Dict[str, float]:
        import torch
        import torch.nn.functional as F

        self.model.eval()
        total_loss = 0.0
        correct = total = 0
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["label"].to(self.device)
                logits, _ = self.model(input_ids, attention_mask)
                total_loss += F.cross_entropy(logits, labels).item()
                correct += (logits.argmax(dim=-1) == labels).sum().item()
                total += labels.numel()
        return {"loss": total_loss / max(len(loader), 1), "accuracy": correct / max(total, 1)}

    def _evaluate_stage2_alignment(self, loader) -> Dict[str, float]:
        import torch
        import torch.nn.functional as F

        self.model.eval()
        score_temperature = max(float(self.cfg.stage2.score_temperature), 1e-8)
        total_kl = 0.0
        total_ce = 0.0
        correct = total = 0
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["label"].to(self.device)
                has_label = batch["has_label"].to(self.device)
                score_targets = batch["score_targets"].to(self.device)
                logits, _ = self.model(input_ids, attention_mask)
                target_distribution = F.softmax(score_targets / score_temperature, dim=-1)
                predicted_log_distribution = F.log_softmax(logits, dim=-1)
                total_kl += F.kl_div(predicted_log_distribution, target_distribution, reduction="batchmean").item()
                if has_label.any():
                    if self.cfg.stage2.ce_weight > 0:
                        total_ce += F.cross_entropy(logits[has_label], labels[has_label]).item()
                    correct += (logits[has_label].argmax(dim=-1) == labels[has_label]).sum().item()
                    total += int(has_label.sum().item())
        steps = max(len(loader), 1)
        metrics = {"ce": total_ce / steps, "kl": total_kl / steps}
        metrics["loss"] = self.cfg.stage2.ce_weight * metrics["ce"] + self.cfg.stage2.kl_weight * metrics["kl"]
        if total:
            metrics["accuracy"] = correct / total
        return metrics

    def _save_checkpoint(self, name: str, epoch: int, metrics: Dict[str, float]) -> Path:
        import torch

        self.model_dir.mkdir(parents=True, exist_ok=True)
        path = self.model_dir / name
        torch.save(
            {
                "epoch": epoch,
                "metrics": metrics,
                "model_state_dict": self.model.state_dict(),
                "class_to_id": self.class_to_id,
                "encoder": self.cfg.encoder.pretrained_name,
                "prototype": self.cfg.prototype.__dict__,
            },
            path,
        )
        return path

    def _load_checkpoint(self, path: Optional[Path]) -> None:
        if path is None:
            return
        import torch

        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))

    def train(self) -> Dict[str, Dict[str, float]]:
        self.prepare()
        history: Dict[str, list] = {"stage1": [], "stage2": []}
        results: Dict[str, Dict[str, float]] = {}

        self._load_checkpoint(self.cfg.resume_stage1)
        best_stage1 = {"accuracy": -1.0}
        best_stage1_path: Optional[Path] = None
        if self.cfg.stage1.epochs > 0:
            optimizer = self._optimizer(self.cfg.stage1.learning_rate, self.cfg.stage1.weight_decay)
            for epoch in range(1, self.cfg.stage1.epochs + 1):
                train_metrics = self._run_stage1_epoch(self.stage1_loader, optimizer)
                val_metrics = self._evaluate_accuracy(self.stage1_val_loader)
                history["stage1"].append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
                if val_metrics["accuracy"] >= best_stage1["accuracy"]:
                    best_stage1 = val_metrics
                    best_stage1_path = self._save_checkpoint("stage1_best.pt", epoch, val_metrics)
            results["stage1"] = best_stage1

        if self.cfg.resume_stage2 is not None:
            self._load_checkpoint(self.cfg.resume_stage2)
        elif best_stage1_path is not None:
            self._load_checkpoint(best_stage1_path)
        if self.stage2_loader is not None and self.cfg.stage2.epochs > 0:
            anchor = self.model.prototypes.detach().clone()
            optimizer = self._optimizer(self.cfg.stage2.learning_rate, self.cfg.stage2.weight_decay)
            best_stage2 = {"loss": float("inf")}
            for epoch in range(1, self.cfg.stage2.epochs + 1):
                train_metrics = self._run_stage2_epoch(self.stage2_loader, optimizer, anchor)
                val_metrics = self._evaluate_stage2_alignment(self.stage2_val_loader)
                history["stage2"].append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
                if val_metrics["loss"] <= best_stage2["loss"]:
                    best_stage2 = val_metrics
                    self._save_checkpoint("stage2_best.pt", epoch, val_metrics)
            results["stage2"] = best_stage2

        final_path = self._save_checkpoint("last.pt", -1, {"status": "final"})
        _save_json(self.log_dir / "training_history.json", history)
        print(f"saved final checkpoint: {final_path}")
        return results
