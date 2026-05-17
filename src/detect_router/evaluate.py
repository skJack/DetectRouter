"""DetectRouter routed evaluation."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Dict, List

from .config import EvalConfig
from .config import resolve_model_name
from .data import dataset_id, load_class_mapping, load_pair_dataset
from .detectors import resolve_device, score_routed_texts
from .metrics import precision_recall_auc, roc_curve_auc
from .model import PrototypeRouter, build_tokenizer


def _select_device(requested: str):
    return resolve_device(requested)


def route_texts(model, tokenizer, id_to_class: Dict[int, str], texts: List[str], device, max_length: int, batch_size: int) -> List[str]:
    import torch

    assignments: List[str] = []
    model.eval()
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        encoded = tokenizer(
            chunk,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        with torch.no_grad():
            logits, _ = model(input_ids, attention_mask)
        assignments.extend(id_to_class[int(idx)] for idx in logits.argmax(dim=-1).tolist())
    return assignments


def load_router(cfg: EvalConfig, num_classes: int, device):
    import torch

    cache_dir = str(cfg.experiment.cache_dir) if cfg.experiment.cache_dir else None
    model = PrototypeRouter.build(
        model_name=cfg.encoder.pretrained_name,
        num_classes=num_classes,
        prototypes_per_class=cfg.prototype.prototypes_per_class,
        similarity=cfg.prototype.similarity,
        temperature=cfg.prototype.temperature,
        freeze_base=cfg.encoder.freeze_base,
        feature_norm=cfg.prototype.feature_norm,
        init=cfg.prototype.init,
        cache_dir=cache_dir,
        trust_remote_code=cfg.encoder.trust_remote_code,
        local_files_only=cfg.encoder.local_files_only,
        base_model_name=resolve_model_name(cfg.encoder.base_model) if cfg.encoder.base_model else None,
        supervised_adapter_name=resolve_model_name(cfg.encoder.supervised_adapter) if cfg.encoder.supervised_adapter else None,
    )
    checkpoint = torch.load(cfg.router_checkpoint, map_location=device)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    model.to(device)
    tokenizer = build_tokenizer(
        resolve_model_name(cfg.encoder.base_model) if cfg.encoder.base_model else cfg.encoder.pretrained_name,
        cache_dir=cache_dir,
        padding_side="left" if "llm2vec" in cfg.encoder.name.lower() else "right",
        trust_remote_code=cfg.encoder.trust_remote_code,
        local_files_only=cfg.encoder.local_files_only,
    )
    return model, tokenizer


def run_evaluation(cfg: EvalConfig) -> Path:
    _, id_to_class = load_class_mapping(cfg.class_mapping)
    ds_id = dataset_id(cfg.dataset_file, cfg.dataset_root)
    run_dir = cfg.experiment.output_dir / cfg.experiment.name
    output_path = run_dir / "outputs" / f"{ds_id}__detect_router__{cfg.detector_pool.method}.json"
    if cfg.skip_if_exists and output_path.exists():
        return output_path

    originals, samples = load_pair_dataset(cfg.dataset_file, cfg.max_samples)
    router_device = _select_device(cfg.router_device)
    detector_device = _select_device(cfg.detector_device)
    model, tokenizer = load_router(cfg, len(id_to_class), router_device)
    original_assignments = route_texts(
        model, tokenizer, id_to_class, originals, router_device, cfg.router_max_length, cfg.router_batch_size
    )
    sample_assignments = route_texts(
        model, tokenizer, id_to_class, samples, router_device, cfg.router_max_length, cfg.router_batch_size
    )
    cache_dir = str(cfg.experiment.cache_dir) if cfg.experiment.cache_dir else None
    real_scores = score_routed_texts(
        originals,
        original_assignments,
        cfg.detector_pool.models,
        cache_dir,
        detector_device,
        cfg.detector_pool.method,
        cfg.detector_pool.analytic_sampling_discrepancy,
        cfg.detector_pool.local_files_only,
    )
    sample_scores = score_routed_texts(
        samples,
        sample_assignments,
        cfg.detector_pool.models,
        cache_dir,
        detector_device,
        cfg.detector_pool.method,
        cfg.detector_pool.analytic_sampling_discrepancy,
        cfg.detector_pool.local_files_only,
    )
    fpr, tpr, roc_auc = roc_curve_auc(real_scores, sample_scores)
    precision, recall, pr_auc = precision_recall_auc(real_scores, sample_scores)
    output = {
        "name": "DetectRouter",
        "dataset": {"id": ds_id, "file": str(cfg.dataset_file), "n_pairs": len(originals)},
        "router": {"checkpoint": str(cfg.router_checkpoint), "encoder": cfg.encoder.pretrained_name},
        "detector_pool": {"method": cfg.detector_pool.method, "models": cfg.detector_pool.models},
        "assignments": {"real": original_assignments, "samples": sample_assignments},
        "predictions": {"real": real_scores, "samples": sample_scores},
        "metrics": {
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "real_mean": statistics.mean(real_scores) if real_scores else 0.0,
            "sample_mean": statistics.mean(sample_scores) if sample_scores else 0.0,
            "fpr": fpr,
            "tpr": tpr,
            "precision": precision,
            "recall": recall,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, ensure_ascii=False)
    return output_path
