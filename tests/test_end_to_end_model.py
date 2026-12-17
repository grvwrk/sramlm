import copy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train.train_llama import MiniLlama, ModelConfig

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_end_to_end_llama_loss_and_grad_parity():
    torch.manual_seed(123)
    cfg = ModelConfig(
        vocab_size=257,
        hidden_size=64,
        intermediate_size=128,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        max_seq_len=32,
    )
    eager = MiniLlama(cfg, use_fused=False).to(device="cuda", dtype=torch.bfloat16)
    fused = MiniLlama(cfg, use_fused=True).to(device="cuda", dtype=torch.bfloat16)
    fused.load_state_dict(copy.deepcopy(eager.state_dict()))

    inp = torch.randint(0, cfg.vocab_size, (2, 16), device="cuda")
    tgt = torch.randint(0, cfg.vocab_size, (2, 16), device="cuda")

    loss_e = eager(inp, tgt)
    loss_f = fused(inp, tgt)
    torch.testing.assert_close(loss_f.float(), loss_e.float(), atol=2e-2, rtol=2e-2)

    loss_e.backward()
    loss_f.backward()

    for (name, p_e), (_, p_f) in zip(eager.named_parameters(), fused.named_parameters()):
        torch.testing.assert_close(p_f.grad, p_e.grad, atol=5e-2, rtol=5e-2, msg=lambda m: f"{name}: {m}")
