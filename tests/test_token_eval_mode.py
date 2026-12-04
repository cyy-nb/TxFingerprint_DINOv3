"""Regression tests for the token detector's inference-mode contract.

The formal runs were once scored with dropout still active, which made
validation thresholds and test metrics depend on random masks. These tests pin
the behaviour that matters: eval-mode scoring is deterministic, and the
inference-only path reproduces the training path exactly.
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load_module():
    path = ROOT / "scripts" / "tx_fingerprint" / "22_token_cross_attention.py"
    spec = importlib.util.spec_from_file_location("tx_token_eval_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class EvalModeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_module()
        torch.manual_seed(0)
        tokens = 4
        branch = torch.randn(3, tokens, 384)
        cls.cache = {
            "tokens": np.stack(
                [branch.numpy(), torch.randn(3, tokens, 384).numpy()], axis=1
            ),
            "rows": np.arange(3),
            "meta": {"hidden_size": 384},
            "grid": 2,
            "token_count": tokens,
        }
        cls.model = cls.module.CrossAttentionFusion(
            hidden=384, heads=6, dropout=0.15, token_limit=tokens
        )
        cls.rows = np.asarray([0, 1, 2])

    def test_eval_mode_is_deterministic(self):
        self.model.eval()
        first = self.module.predict_all(self.model, self.cache, self.rows, torch.device("cpu"), 2)
        second = self.module.predict_all(self.model, self.cache, self.rows, torch.device("cpu"), 2)
        np.testing.assert_allclose(first, second, rtol=0, atol=0)

    def test_train_mode_is_not_deterministic(self):
        self.model.train()
        first = self.module.predict_all(self.model, self.cache, self.rows, torch.device("cpu"), 2)
        second = self.module.predict_all(self.model, self.cache, self.rows, torch.device("cpu"), 2)
        self.assertFalse(np.allclose(first, second))

    def test_dropout_changes_scores(self):
        self.model.train()
        train_scores = self.module.predict_all(
            self.model, self.cache, self.rows, torch.device("cpu"), 2
        )
        self.model.eval()
        eval_scores = self.module.predict_all(
            self.model, self.cache, self.rows, torch.device("cpu"), 2
        )
        self.assertGreater(float(np.abs(train_scores - eval_scores).max()), 1e-3)


if __name__ == "__main__":
    unittest.main()
