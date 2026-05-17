"""Configuration loading for DetectRouter."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_ALIASES: Dict[str, str] = {
    "bert": "bert-base-uncased",
    "roberta": "roberta-base",
    "roberta-large": "roberta-large",
    "llm2vec": "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp",
    "deepseek-7b": "deepseek-ai/deepseek-llm-7b-base",
    "falcon-7b": "tiiuae/falcon-7b",
    "gpt-oss-20b": "openai/gpt-oss-20b",
    "gpt-0ss-20b": "openai/gpt-oss-20b",
    "gpt-j-6b": "EleutherAI/gpt-j-6B",
    "gpt-neo-2.7b": "EleutherAI/gpt-neo-2.7B",
    "gpt-neox-20b": "EleutherAI/gpt-neox-20b",
    "gpt2-xl": "gpt2-xl",
    "llama3-8b": "meta-llama/Llama-3-8B-Instruct",
    "opt-2.7b": "facebook/opt-2.7b",
    "qwen-3b": "Qwen/Qwen2.5-3B",
    "qianwen-3b": "Qwen/Qwen2.5-3B",
}


def resolve_path(value: Optional[str | Path], base: Path = PROJECT_ROOT) -> Optional[Path]:
    if value is None:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (base / path).resolve()
    return path


def resolve_model_name(name: str) -> str:
    return MODEL_ALIASES.get(name.lower(), name)


def read_yaml(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a YAML mapping.")
    return payload


@dataclass
class ExperimentConfig:
    name: str = "detect_router"
    output_dir: Path = PROJECT_ROOT / "artifacts"
    cache_dir: Optional[Path] = None
    seed: int = 42

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ExperimentConfig":
        return cls(
            name=str(payload.get("name", "detect_router")),
            output_dir=resolve_path(payload.get("output_dir", "artifacts")) or PROJECT_ROOT / "artifacts",
            cache_dir=resolve_path(payload.get("cache_dir")),
            seed=int(payload.get("seed", 42)),
        )


@dataclass
class DataConfig:
    train_file: Path
    val_file: Path
    class_mapping: Path
    max_length: int = 512
    num_workers: int = 0

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "DataConfig":
        train_file = resolve_path(payload.get("train_file"))
        val_file = resolve_path(payload.get("val_file"))
        class_mapping = resolve_path(payload.get("class_mapping"))
        if train_file is None or val_file is None or class_mapping is None:
            raise ValueError("dataset.train_file, dataset.val_file, and dataset.class_mapping are required.")
        return cls(
            train_file=train_file,
            val_file=val_file,
            class_mapping=class_mapping,
            max_length=int(payload.get("max_length", 512)),
            num_workers=int(payload.get("num_workers", 0)),
        )


@dataclass
class EncoderConfig:
    name: str = "roberta"
    pretrained: Optional[str] = None
    base_model: Optional[str] = None
    supervised_adapter: Optional[str] = None
    freeze_base: bool = False
    trust_remote_code: bool = True
    local_files_only: bool = False

    @property
    def pretrained_name(self) -> str:
        return resolve_model_name(self.pretrained or self.name)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "EncoderConfig":
        return cls(
            name=str(payload.get("name", payload.get("type", "roberta"))),
            pretrained=payload.get("pretrained"),
            base_model=payload.get("base_model"),
            supervised_adapter=payload.get("supervised_adapter"),
            freeze_base=bool(payload.get("freeze_base", False)),
            trust_remote_code=bool(payload.get("trust_remote_code", True)),
            local_files_only=bool(payload.get("local_files_only", False)),
        )


@dataclass
class PrototypeConfig:
    prototypes_per_class: int = 10
    similarity: str = "cosine"
    temperature: float = 0.1
    feature_norm: bool = True
    init: str = "xavier"
    separation_margin: float = 0.5
    separation_weight: float = 1e-3
    norm_weight: float = 1e-4

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "PrototypeConfig":
        return cls(
            prototypes_per_class=int(payload.get("prototypes_per_class", 10)),
            similarity=str(payload.get("similarity", payload.get("similarity_metric", "cosine"))),
            temperature=float(payload.get("temperature", 0.1)),
            feature_norm=bool(payload.get("feature_norm", True)),
            init=str(payload.get("init", payload.get("init_strategy", "xavier"))),
            separation_margin=float(payload.get("separation_margin", 0.5)),
            separation_weight=float(payload.get("separation_weight", 1e-3)),
            norm_weight=float(payload.get("norm_weight", payload.get("prototype_norm_weight", 1e-4))),
        )


@dataclass
class StageConfig:
    epochs: int = 8
    batch_size: int = 32
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_steps: int = 200
    ce_weight: float = 1.0
    kl_weight: float = 1.0
    anchor_weight: float = 1.0
    score_temperature: float = 1.0

    @classmethod
    def from_dict(cls, payload: Dict[str, Any], *, stage2: bool = False) -> "StageConfig":
        return cls(
            epochs=int(payload.get("epochs", payload.get("num_epochs", 8))),
            batch_size=int(payload.get("batch_size", 32)),
            learning_rate=float(payload.get("learning_rate", 1e-5 if stage2 else 2e-5)),
            weight_decay=float(payload.get("weight_decay", 0.01)),
            warmup_steps=int(payload.get("warmup_steps", 200)),
            ce_weight=float(payload.get("ce_weight", payload.get("ce_loss_weight", 1.0))),
            kl_weight=float(payload.get("kl_weight", payload.get("distance_loss_weight", 1.0))),
            anchor_weight=float(payload.get("anchor_weight", payload.get("prototype_anchor_weight", 1.0))),
            score_temperature=float(payload.get("score_temperature", payload.get("target_temperature", 1.0))),
        )


@dataclass
class TrainConfig:
    experiment: ExperimentConfig
    dataset: DataConfig
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    prototype: PrototypeConfig = field(default_factory=PrototypeConfig)
    stage1: StageConfig = field(default_factory=StageConfig)
    stage2: StageConfig = field(default_factory=lambda: StageConfig(learning_rate=1e-5))
    device: str = "cuda"
    max_grad_norm: float = 1.0
    logging_steps: int = 100
    resume_stage1: Optional[Path] = None
    resume_stage2: Optional[Path] = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainConfig":
        payload = read_yaml(path)
        runtime = payload.get("runtime", {})
        return cls(
            experiment=ExperimentConfig.from_dict(payload.get("experiment", {})),
            dataset=DataConfig.from_dict(payload.get("dataset", {})),
            encoder=EncoderConfig.from_dict(payload.get("encoder", payload.get("model", {}))),
            prototype=PrototypeConfig.from_dict(payload.get("prototype", {})),
            stage1=StageConfig.from_dict(payload.get("stage1", {}), stage2=False),
            stage2=StageConfig.from_dict(payload.get("stage2", {}), stage2=True),
            device=str(runtime.get("device", payload.get("device", "cuda"))),
            max_grad_norm=float(runtime.get("max_grad_norm", 1.0)),
            logging_steps=int(runtime.get("logging_steps", 100)),
            resume_stage1=resolve_path(runtime.get("resume_stage1")),
            resume_stage2=resolve_path(runtime.get("resume_stage2")),
        )


@dataclass
class DetectorPoolConfig:
    models: Dict[str, str]
    method: str = "sampling_discrepancy"
    analytic_sampling_discrepancy: bool = True
    local_files_only: bool = False

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "DetectorPoolConfig":
        raw_models = payload.get("models", {})
        if isinstance(raw_models, list):
            models = {str(name): resolve_model_name(str(name)) for name in raw_models}
        elif isinstance(raw_models, dict):
            models = {str(key): resolve_model_name(str(value)) for key, value in raw_models.items()}
        else:
            raise ValueError("detector_pool.models must be a mapping or list.")
        if not models:
            raise ValueError("detector_pool.models cannot be empty.")
        return cls(
            models=models,
            method=str(payload.get("method", "sampling_discrepancy")),
            analytic_sampling_discrepancy=bool(payload.get("analytic_sampling_discrepancy", True)),
            local_files_only=bool(payload.get("local_files_only", False)),
        )


@dataclass
class EvalConfig:
    experiment: ExperimentConfig
    dataset_file: Path
    dataset_root: Optional[Path]
    class_mapping: Path
    router_checkpoint: Path
    encoder: EncoderConfig
    prototype: PrototypeConfig
    detector_pool: DetectorPoolConfig
    router_max_length: int = 512
    router_batch_size: int = 32
    router_device: str = "cuda"
    detector_device: str = "cuda"
    max_samples: Optional[int] = None
    skip_if_exists: bool = False

    @classmethod
    def from_yaml(cls, path: str | Path) -> "EvalConfig":
        payload = read_yaml(path)
        dataset_file = resolve_path(payload.get("dataset_file"))
        class_mapping = resolve_path(payload.get("class_mapping"))
        checkpoint = resolve_path(payload.get("router_checkpoint"))
        if dataset_file is None or class_mapping is None or checkpoint is None:
            raise ValueError("dataset_file, class_mapping, and router_checkpoint are required.")
        return cls(
            experiment=ExperimentConfig.from_dict(payload.get("experiment", {})),
            dataset_file=dataset_file,
            dataset_root=resolve_path(payload.get("dataset_root")),
            class_mapping=class_mapping,
            router_checkpoint=checkpoint,
            encoder=EncoderConfig.from_dict(payload.get("encoder", payload.get("model", {}))),
            prototype=PrototypeConfig.from_dict(payload.get("prototype", {})),
            detector_pool=DetectorPoolConfig.from_dict(payload.get("detector_pool", {})),
            router_max_length=int(payload.get("router_max_length", 512)),
            router_batch_size=int(payload.get("router_batch_size", 32)),
            router_device=str(payload.get("router_device", "cuda")),
            detector_device=str(payload.get("detector_device", "cuda")),
            max_samples=payload.get("max_samples"),
            skip_if_exists=bool(payload.get("skip_if_exists", False)),
        )
