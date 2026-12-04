"""Benchmark the token cross-attention head before committing a full run."""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import torch
from torch import nn


def load_module():
    path = Path(__file__).with_name("22_token_cross_attention.py")
    spec = importlib.util.spec_from_file_location("tx_token_model", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main() -> None:
    module = load_module()
    torch.manual_seed(0)
    device = torch.device("cuda")
    model = module.CrossAttentionFusion(
        hidden=384, heads=6, dropout=0.15, token_limit=784
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for tokens in (784, 196):
        for scenes in (1, 2, 4):
            c = torch.randn(scenes * 7, tokens, 384, device=device)
            q = torch.randn(scenes * 7, tokens, 384, device=device)
            target = torch.zeros(scenes * 7, 6, device=device)
            torch.cuda.reset_peak_memory_stats()
            model.train()
            started = time.perf_counter()
            for _ in range(2):
                logits = model(c, q)
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits, target
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - started) / 2
            print(
                f"tokens={tokens} scenes={scenes} step_s={elapsed:.3f} "
                f"peak_gb={torch.cuda.max_memory_allocated()/1e9:.2f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
