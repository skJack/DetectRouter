# DetectRouter

Code for the ICML 2026 paper **[DetectRouter](https://arxiv.org/pdf/2602.01240)**.

DetectRouter is a prototype-based routing framework for zero-shot LLM-generated text detection. Given an input text, the router selects a detector from a configurable detector pool and uses that detector's score for final prediction.

<p align="center">
  <img src="assets/image.png" alt="DetectRouter overview" width="900">
</p>

This repository contains the clean public implementation of the final method. It does not include datasets, model weights, checkpoints, cached outputs, or private experiment artifacts.

## Method

DetectRouter has three main steps:

1. **Stage 1: prototype construction**
   Train an encoder and detector-specific prototypes from labeled training examples.

2. **Stage 2: distributional alignment**
   Align router decisions with detector score distributions while preserving the prototype geometry learned in Stage 1.

3. **Inference**
   Route each input to the nearest detector prototype, run the selected zero-shot detector, and write evaluation metrics and predictions.

## Environment

Create a Python environment and install the package in editable mode:

```bash
conda create -n detect-router python=3.10
conda activate detect-router
python -m pip install --upgrade pip
python -m pip install -e .
```

For LLM2Vec-style encoders, install the optional dependencies:

```bash
python -m pip install -e ".[llm2vec]"
```

For GPU runs, install a PyTorch build that matches your CUDA version before running training or evaluation. See the official PyTorch installation instructions for the correct command for your machine.

## Data

No data is included. Configure the paths in `configs/*.yaml` to point to your own files.

`class_mapping.json` maps detector names to prototype class ids:

```json
{
  "class_to_id": {
    "detector-a": 0,
    "detector-b": 1
  },
  "id_to_class": {
    "0": "detector-a",
    "1": "detector-b"
  }
}
```

Training files are JSON lists. Each row should contain `text`, `source`, `class_id`, and Stage 2 detector scores in `all_detector_scores`:

```json
[
  {
    "text": "generated passage",
    "source": "generated",
    "class_id": 0,
    "all_detector_scores": {
      "detector-a": 3.4,
      "detector-b": 0.8
    }
  }
]
```

Evaluation files use paired human/generated text:

```json
{
  "original": ["human text"],
  "sampled": ["machine text"]
}
```

## Configuration

Start from one of the provided config files:

- `configs/train_router.yaml`: LLM2Vec-style training template
- `configs/evaluate_router.yaml`: LLM2Vec-style evaluation template
- `configs/train_router_roberta.yaml`: RoBERTa-base training template
- `configs/evaluate_router_roberta.yaml`: RoBERTa-base evaluation template
- `configs/train_router_roberta_large.yaml`: RoBERTa-large training template
- `configs/evaluate_router_roberta_large.yaml`: RoBERTa-large evaluation template


## Training

Edit a training config so that all dataset paths, encoder settings, and output locations are valid:

```bash
PYTHONPATH=src python -m detect_router.cli validate-config \
  --kind train \
  --config configs/train_router.yaml
```

Run training:

```bash
PYTHONPATH=src python -m detect_router.cli train-router \
  --config configs/train_router.yaml
```

The trainer writes checkpoints under the configured `experiment.output_dir` and `experiment.name`.

## Evaluation

Edit an evaluation config so that `dataset_file`, `class_mapping`, `router_checkpoint`, and `detector_pool.models` are valid for your setup.

Validate the config:

```bash
PYTHONPATH=src python -m detect_router.cli validate-config \
  --kind eval \
  --config configs/evaluate_router.yaml
```

Run routed inference and evaluation:

```bash
PYTHONPATH=src python -m detect_router.cli evaluate-router \
  --config configs/evaluate_router.yaml
```

Outputs are written under the configured `experiment.output_dir` and `experiment.name`.

## Tests

The included tests use small fixtures and do not download models:

```bash
PYTHONPATH=src python -m unittest discover -s tests -p "test_*.py"
PYTHONPATH=src python -m detect_router.cli validate-config \
  --kind train \
  --config tests/fixtures/train_config.yaml
PYTHONPATH=src python -m detect_router.cli validate-config \
  --kind eval \
  --config tests/fixtures/eval_config.yaml
```

## Repository Scope

This public release is intentionally limited to the final DetectRouter method and minimal tests. It excludes baseline comparison code, paper-table reproduction artifacts, private data paths, cached model files, and trained checkpoints.
