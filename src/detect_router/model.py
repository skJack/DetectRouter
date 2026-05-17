"""Prototype router model."""

from __future__ import annotations

from typing import Optional, Tuple


def build_tokenizer(model_name: str, cache_dir: Optional[str] = None, padding_side: str = "right", **kwargs):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=cache_dir,
        padding_side=padding_side,
        trust_remote_code=kwargs.get("trust_remote_code", True),
        local_files_only=kwargs.get("local_files_only", False),
    )
    if tokenizer.pad_token is None:
        fallback = tokenizer.eos_token or tokenizer.sep_token or tokenizer.unk_token or "[PAD]"
        tokenizer.add_special_tokens({"pad_token": fallback})
    return tokenizer


class PrototypeRouter:
    """Transformer encoder with detector-specific prototypes.

    This class is defined without importing torch at module import time so
    configuration tooling remains usable before heavy ML dependencies are
    installed.
    """

    @staticmethod
    def build(
        model_name: str,
        num_classes: int,
        prototypes_per_class: int = 10,
        similarity: str = "cosine",
        temperature: float = 0.1,
        freeze_base: bool = False,
        feature_norm: bool = True,
        init: str = "xavier",
        cache_dir: Optional[str] = None,
        trust_remote_code: bool = True,
        local_files_only: bool = False,
        base_model_name: Optional[str] = None,
        supervised_adapter_name: Optional[str] = None,
    ):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from transformers import AutoConfig, AutoModel

        class _PrototypeRouter(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.num_classes = num_classes
                self.prototypes_per_class = prototypes_per_class
                self.similarity = similarity
                self.temperature = max(float(temperature), 1e-8)
                self.feature_norm = feature_norm

                load_name = base_model_name or model_name
                config = AutoConfig.from_pretrained(
                    load_name,
                    cache_dir=cache_dir,
                    trust_remote_code=trust_remote_code,
                    local_files_only=local_files_only,
                )
                self.encoder = AutoModel.from_pretrained(
                    load_name,
                    config=config,
                    cache_dir=cache_dir,
                    trust_remote_code=trust_remote_code,
                    local_files_only=local_files_only,
                )
                if base_model_name is not None:
                    try:
                        from peft import PeftModel
                    except ImportError as exc:
                        raise ImportError("LLM2Vec adapter loading requires `pip install peft`.") from exc
                    self.encoder = PeftModel.from_pretrained(
                        self.encoder,
                        model_name,
                        cache_dir=cache_dir,
                        is_trainable=not freeze_base,
                        local_files_only=local_files_only,
                    )
                    if hasattr(self.encoder, "merge_and_unload") and supervised_adapter_name:
                        self.encoder = self.encoder.merge_and_unload()
                    if supervised_adapter_name:
                        self.encoder = PeftModel.from_pretrained(
                            self.encoder,
                            supervised_adapter_name,
                            cache_dir=cache_dir,
                            is_trainable=not freeze_base,
                            local_files_only=local_files_only,
                        )
                self.hidden_size = getattr(config, "hidden_size", getattr(config, "d_model", None))
                if self.hidden_size is None:
                    raise ValueError(f"Cannot infer hidden size for encoder {model_name}.")
                if freeze_base:
                    for parameter in self.encoder.parameters():
                        parameter.requires_grad = False

                self.prototypes = nn.Parameter(torch.empty(num_classes, prototypes_per_class, self.hidden_size))
                if init == "xavier":
                    nn.init.xavier_uniform_(self.prototypes)
                elif init == "normal":
                    nn.init.normal_(self.prototypes, mean=0.0, std=0.02)
                else:
                    raise ValueError(f"Unsupported prototype init: {init}")

            def encode(self, input_ids, attention_mask):
                outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
                if getattr(outputs, "pooler_output", None) is not None:
                    features = outputs.pooler_output
                else:
                    features = outputs.last_hidden_state[:, 0, :]
                if self.feature_norm:
                    features = F.normalize(features, p=2, dim=-1)
                return features

            def _normalized_prototypes(self):
                proto = self.prototypes
                if self.feature_norm:
                    proto = F.normalize(proto, p=2, dim=-1)
                return proto

            def distances_from_features(self, features):
                proto = self._normalized_prototypes()
                if self.similarity == "cosine":
                    flat = proto.view(self.num_classes * self.prototypes_per_class, self.hidden_size)
                    sims = features @ flat.transpose(0, 1)
                    sims = sims.view(features.size(0), self.num_classes, self.prototypes_per_class)
                    best_sim = sims.max(dim=-1).values
                    return 1.0 - best_sim
                if self.similarity == "euclidean":
                    diff = features[:, None, None, :] - proto[None, :, :, :]
                    return diff.norm(dim=-1).min(dim=-1).values
                raise ValueError(f"Unsupported similarity: {self.similarity}")

            def forward(self, input_ids, attention_mask, return_features: bool = False):
                features = self.encode(input_ids, attention_mask)
                distances = self.distances_from_features(features)
                logits = -distances / self.temperature
                if return_features:
                    return logits, distances, features
                return logits, distances

            def prototype_regularization(self, margin: float, norm_weight: float):
                proto = self.prototypes
                flat_proto = proto.view(-1, self.hidden_size)
                if self.num_classes <= 1:
                    separation = flat_proto.new_zeros(())
                else:
                    diff = proto[:, None, :, None, :] - proto[None, :, None, :, :]
                    distances = diff.norm(dim=-1)
                    class_mask = ~torch.eye(self.num_classes, dtype=torch.bool, device=proto.device)
                    inter_class_distances = distances[class_mask]
                    separation = torch.relu(margin - inter_class_distances).pow(2).mean()
                norm = flat_proto.pow(2).mean() * norm_weight
                return separation, norm

        return _PrototypeRouter()
