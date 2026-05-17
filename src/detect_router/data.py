"""Dataset helpers for router training and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_class_mapping(path: Path) -> Tuple[Dict[str, int], Dict[int, str]]:
    payload = load_json(path)
    class_to_id = payload.get("class_to_id")
    id_to_class = payload.get("id_to_class")
    if class_to_id is None and id_to_class is not None:
        class_to_id = {str(name): int(idx) for idx, name in id_to_class.items()}
    if id_to_class is None and class_to_id is not None:
        id_to_class = {int(idx): str(name) for name, idx in class_to_id.items()}
    if class_to_id is None or id_to_class is None:
        raise ValueError(f"{path} must contain class_to_id and/or id_to_class.")
    return {str(k): int(v) for k, v in class_to_id.items()}, {int(k): str(v) for k, v in id_to_class.items()}


def canonicalize_detector(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    raw_key = str(name).strip().lower()
    key = raw_key.replace("_", "-")
    aliases = {
        "deepseek-ai/deepseek-llm-7b-base": "deepseek-7b",
        "deepseek-llm-7b-base": "deepseek-7b",
        "tiiuae/falcon-7b": "falcon-7b",
        "openai/gpt-oss-20b": "gpt-oss-20b",
        "gpt-0ss-20b": "gpt-oss-20b",
        "eleutherai/gpt-j-6b": "gpt-j-6b",
        "eleutherai/gpt-neo-2.7b": "gpt-neo-2.7b",
        "eleutherai/gpt-neox-20b": "gpt-neox-20b",
        "meta-llama/llama-3-8b-instruct": "llama3-8b",
        "llama-3-8b-instruct": "llama3-8b",
        "facebook/opt-2.7b": "opt-2.7b",
        "qwen/qwen2.5-3b": "qwen-3b",
        "qianwen-3b": "qwen-3b",
    }
    return aliases.get(key, raw_key)


def normalize_score_vector(scores_source: Any, class_to_id: Dict[str, int]) -> List[Optional[float]]:
    values: List[Optional[float]] = [None] * len(class_to_id)
    if not scores_source:
        return values

    if isinstance(scores_source, dict):
        items = scores_source.items()
    elif isinstance(scores_source, list):
        parsed = []
        for entry in scores_source:
            if isinstance(entry, dict):
                name = entry.get("model") or entry.get("detector") or entry.get("name")
                score = entry.get("score")
                if name is None and len(entry) == 1:
                    name, score = next(iter(entry.items()))
                if name is not None and score is not None:
                    parsed.append((name, score))
            elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                parsed.append((entry[0], entry[1]))
        items = parsed
    else:
        return values

    for raw_name, raw_score in items:
        name = canonicalize_detector(str(raw_name))
        if name not in class_to_id and name is not None:
            name = name.replace("_", "-")
        if name not in class_to_id:
            continue
        try:
            score = float(raw_score)
        except (TypeError, ValueError):
            continue
        idx = class_to_id[name]
        values[idx] = score if values[idx] is None else max(values[idx], score)
    return values


def filter_stage1(samples: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [sample for sample in samples if sample.get("source") == "generated" and "class_id" in sample]


def filter_stage2(samples: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [sample for sample in samples if sample.get("all_detector_scores") and "class_id" in sample]


def load_pair_dataset(path: Path, max_samples: Optional[int] = None) -> Tuple[List[str], List[str]]:
    payload = load_json(path)
    if isinstance(payload, list):
        originals = [row["original"] for row in payload]
        samples = [row["sampled"] for row in payload]
    else:
        originals = list(payload.get("original", []))
        samples = list(payload.get("sampled", []))
    if len(originals) != len(samples):
        raise ValueError(f"Mismatched original ({len(originals)}) and sampled ({len(samples)}) counts in {path}.")
    if max_samples is not None:
        originals = originals[: int(max_samples)]
        samples = samples[: int(max_samples)]
    return originals, samples


def dataset_id(dataset_file: Path, dataset_root: Optional[Path] = None) -> str:
    try:
        parts = list(dataset_file.resolve().relative_to(dataset_root.resolve()).parts) if dataset_root else [dataset_file.name]
    except ValueError:
        parts = [dataset_file.name]
    parts[-1] = parts[-1].removesuffix(".raw_data.json").removesuffix(".json")
    return "__".join(part.replace("/", "-") for part in parts)


class RouterTextDataset:
    """Torch dataset wrapper imported lazily by the trainer."""

    def __init__(
        self,
        samples: List[Dict[str, Any]],
        tokenizer: Any,
        class_to_id: Dict[str, int],
        max_length: int,
        require_scores: bool = False,
    ) -> None:
        self.samples = samples
        self.tokenizer = tokenizer
        self.class_to_id = class_to_id
        self.max_length = max_length
        self.require_scores = require_scores

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        import torch

        sample = self.samples[index]
        encoded = self.tokenizer(
            sample["text"],
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        item: Dict[str, Any] = {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
        }
        has_label = "class_id" in sample and sample.get("class_id") is not None
        if not has_label and not self.require_scores:
            raise ValueError("Stage 1 samples require class_id labels.")
        item["label"] = torch.tensor(int(sample["class_id"]) if has_label else -100, dtype=torch.long)
        item["has_label"] = torch.tensor(has_label, dtype=torch.bool)
        if self.require_scores:
            scores = normalize_score_vector(sample.get("all_detector_scores"), self.class_to_id)
            known = [score for score in scores if score is not None]
            if not known:
                raise ValueError("Stage 2 sample has no usable detector scores.")
            fallback = min(known) - max(5.0, max(known) - min(known))
            item["score_targets"] = torch.tensor(
                [float(score) if score is not None else fallback for score in scores],
                dtype=torch.float,
            )
        return item


def make_dataloader(
    samples: List[Dict[str, Any]],
    tokenizer: Any,
    class_to_id: Dict[str, int],
    max_length: int,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    require_scores: bool = False,
) -> Any:
    from torch.utils.data import DataLoader

    dataset = RouterTextDataset(samples, tokenizer, class_to_id, max_length, require_scores=require_scores)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
