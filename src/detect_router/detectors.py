"""Zero-shot detector scoring utilities used after routing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple


MAX_SEQ_LEN = 1024


@dataclass
class DetectorResources:
    tokenizer: object
    model: object


def resolve_device(requested: str):
    import torch

    if requested.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def load_causal_lm(model_name: str, cache_dir: str | None, device, local_files_only: bool = False):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=cache_dir,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        cache_dir=cache_dir,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    model.to(device)
    model.eval()
    return DetectorResources(tokenizer=tokenizer, model=model)


def _mean_log_likelihood(logits, labels) -> float:
    import torch

    log_probs = torch.log_softmax(logits.reshape(-1, logits.size(-1)), dim=-1)
    flat_labels = labels.reshape(-1)
    return log_probs.gather(dim=-1, index=flat_labels[:, None]).squeeze(-1).mean().item()


def _mean_entropy(logits) -> float:
    import torch

    probs = torch.softmax(logits, dim=-1)
    log_probs = torch.log_softmax(logits, dim=-1)
    return (-(probs * log_probs).sum(dim=-1)).mean().item()


def _mean_rank(logits, labels, log_rank: bool) -> float:
    import torch

    sorted_indices = logits.argsort(dim=-1, descending=True)
    matches = sorted_indices.eq(labels.unsqueeze(-1))
    ranks = matches.float().argmax(dim=-1).to(logits.dtype) + 1.0
    if log_rank:
        ranks = torch.log(ranks)
    return -ranks.mean().item()


def _sampling_discrepancy_analytic(logits, labels) -> float:
    import torch

    labels = labels.unsqueeze(-1) if labels.ndim == logits.ndim - 1 else labels
    log_probs = torch.log_softmax(logits, dim=-1)
    probs = torch.softmax(logits, dim=-1)
    log_likelihood = log_probs.gather(dim=-1, index=labels).squeeze(-1)
    mean = (probs * log_probs).sum(dim=-1)
    var = (probs * log_probs.square()).sum(dim=-1) - mean.square()
    return ((log_likelihood.sum(dim=-1) - mean.sum(dim=-1)) / var.sum(dim=-1).clamp_min(1e-12).sqrt()).mean().item()


def compute_score(text: str, resources: DetectorResources, device, method: str, analytic: bool = True) -> float:
    import torch

    tokenized = resources.tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        return_token_type_ids=False,
        truncation=True,
        max_length=MAX_SEQ_LEN,
    )
    tokenized = {key: value.to(device) for key, value in tokenized.items()}
    labels = tokenized["input_ids"][:, 1:]
    with torch.no_grad():
        logits = resources.model(**tokenized).logits[:, :-1]

    method = method.lower()
    if method == "sampling_discrepancy":
        if not analytic:
            raise NotImplementedError("Only analytic sampling discrepancy is included in the clean release.")
        return _sampling_discrepancy_analytic(logits, labels)
    if method == "likelihood":
        return _mean_log_likelihood(logits, labels)
    if method == "entropy":
        return _mean_entropy(logits)
    if method == "rank":
        return _mean_rank(logits, labels, log_rank=False)
    if method == "logrank":
        return _mean_rank(logits, labels, log_rank=True)
    if method == "lrr":
        ll = _mean_log_likelihood(logits, labels)
        lr = -_mean_rank(logits, labels, log_rank=True)
        return 0.0 if lr == 0 else -ll / lr
    raise ValueError(f"Unsupported detection method: {method}")


def score_routed_texts(
    texts: List[str],
    assignments: List[str],
    detector_models: Dict[str, str],
    cache_dir: str | None,
    device,
    method: str,
    analytic: bool,
    local_files_only: bool = False,
) -> List[float]:
    scores = [0.0] * len(texts)
    resources_cache: Dict[str, DetectorResources] = {}
    try:
        for detector_name in sorted(set(assignments)):
            model_name = detector_models[detector_name]
            resources = resources_cache.get(detector_name)
            if resources is None:
                resources = load_causal_lm(model_name, cache_dir, device, local_files_only=local_files_only)
                resources_cache[detector_name] = resources
            for index, assignment in enumerate(assignments):
                if assignment == detector_name:
                    scores[index] = compute_score(texts[index], resources, device, method, analytic)
    finally:
        import torch

        resources_cache.clear()
        if getattr(device, "type", "") == "cuda":
            torch.cuda.empty_cache()
    return scores
