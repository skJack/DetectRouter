from pathlib import Path
import unittest

from detect_router.config import EvalConfig, StageConfig, TrainConfig, resolve_model_name
from detect_router.data import RouterTextDataset, filter_stage2
from detect_router.metrics import precision_recall_auc, roc_curve_auc


ROOT = Path(__file__).resolve().parents[1]


class ConfigMetricsTest(unittest.TestCase):
    def test_train_config_parses(self):
        cfg = TrainConfig.from_yaml(ROOT / "tests/fixtures/train_config.yaml")
        self.assertEqual(cfg.experiment.name, "smoke")
        self.assertEqual(cfg.prototype.prototypes_per_class, 2)
        self.assertTrue(str(cfg.dataset.class_mapping).endswith("class_mapping.json"))

    def test_eval_config_parses(self):
        cfg = EvalConfig.from_yaml(ROOT / "tests/fixtures/eval_config.yaml")
        self.assertEqual(cfg.detector_pool.method, "likelihood")
        self.assertTrue(cfg.detector_pool.local_files_only)
        self.assertEqual(set(cfg.detector_pool.models), {"deepseek-7b", "falcon-7b"})

    def test_model_alias(self):
        self.assertEqual(resolve_model_name("roberta"), "roberta-base")

    def test_stage2_defaults_include_auxiliary_ce(self):
        stage2 = StageConfig.from_dict({}, stage2=True)
        self.assertEqual(stage2.ce_weight, 1.0)
        self.assertEqual(stage2.kl_weight, 1.0)

    def test_stage2_samples_require_class_id_for_auxiliary_ce(self):
        import torch

        class DummyTokenizer:
            def __call__(self, text, padding, truncation, max_length, return_tensors):
                return {
                    "input_ids": torch.ones((1, max_length), dtype=torch.long),
                    "attention_mask": torch.ones((1, max_length), dtype=torch.long),
                }

        samples = [
            {
                "text": "black-box sample",
                "class_id": 0,
                "all_detector_scores": {"deepseek-7b": 2.0, "falcon-7b": 0.1},
            }
        ]
        self.assertEqual(len(filter_stage2(samples)), 1)
        dataset = RouterTextDataset(samples, DummyTokenizer(), {"deepseek-7b": 0, "falcon-7b": 1}, 8, require_scores=True)
        item = dataset[0]
        self.assertEqual(int(item["label"]), 0)
        self.assertTrue(bool(item["has_label"]))
        self.assertEqual(tuple(item["score_targets"].shape), (2,))

    def test_auc_metrics(self):
        _, _, roc_auc = roc_curve_auc([0.1, 0.2], [0.8, 0.9])
        _, _, pr_auc = precision_recall_auc([0.1, 0.2], [0.8, 0.9])
        self.assertAlmostEqual(roc_auc, 1.0)
        self.assertGreater(pr_auc, 0.9)


if __name__ == "__main__":
    unittest.main()
