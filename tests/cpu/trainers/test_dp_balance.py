"""CPU unit tests for cross-rank DP LPT token balancing on offline GRPO."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.trainers.grpo.objective.offline_loss import (
    clamp_negative_advantage_logps,
    offline_loss,
    offline_loss_normalizer,
    offline_token_objective,
)
from halo.trainers.grpo.offline.dp_balance import lpt_assign_buckets


def test_lpt_assign_buckets_balances_and_covers_all_items() -> None:
    lengths = [100, 100, 100, 100, 900, 900, 900, 900]
    buckets = lpt_assign_buckets(lengths, num_ranks=4)
    assert sorted(idx for bucket in buckets for idx in bucket) == list(range(len(lengths)))
    loads = [sum(lengths[i] for i in bucket) for bucket in buckets]
    assert loads == [1000, 1000, 1000, 1000]


@pytest.mark.parametrize("loss_type", ["dapo", "grpo", "dr_grpo"])
def test_lpt_repartition_preserves_offline_loss_and_gradients(loss_type: str) -> None:
    torch.manual_seed(0)
    world, batch_size, vocab, hidden = 4, 4, 32, 8
    total = world * batch_size
    model = nn.Sequential(nn.Embedding(vocab, hidden), nn.Linear(hidden, vocab))
    p_lens = [8 + (i % 5) * 4 for i in range(total)]
    c_lens = [6 + (i % 7) * 5 for i in range(total)]
    seqs = [torch.randint(1, vocab, (p + c,)) for p, c in zip(p_lens, c_lens, strict=True)]
    advs = torch.randn(total)
    gsizes = torch.full((total,), 4.0)
    rank_norm = (
        offline_loss_normalizer(
            torch.tensor(c_lens, dtype=torch.float32), gsizes, loss_type=loss_type, max_completion_length=64
        )
        / world
    )

    def run(buckets: list[list[int]]):
        total_loss = 0.0
        grads = [torch.zeros_like(p) for p in model.parameters()]
        for rows in buckets:
            model.zero_grad()
            max_c = max(c_lens[i] for i in rows)
            lps, mask = [], torch.zeros((len(rows), max_c))
            for r_i, idx in enumerate(rows):
                logits = model(seqs[idx][:-1])[-c_lens[idx] :]
                tgt = seqs[idx][-c_lens[idx] :]
                lp = F.log_softmax(logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                lps.append(F.pad(lp, (0, max_c - c_lens[idx])))
                mask[r_i, : c_lens[idx]] = 1.0
            logps = torch.stack(lps)
            pt_loss, _ = offline_token_objective(
                clamp_negative_advantage_logps(logps, advs[rows], -0.5),
                logps,
                advs[rows],
                policy_gradient_formulation="reinforce",
                beta=0.0,
            )
            loss_r = offline_loss(
                pt_loss, mask, gsizes[rows], loss_type=loss_type, max_completion_length=64, normalizer=rank_norm
            )
            loss_r.backward()
            total_loss += loss_r.item() / world
            for k, p in enumerate(model.parameters()):
                grads[k] += p.grad / world
        return total_loss, grads

    unbal = [list(range(r * batch_size, (r + 1) * batch_size)) for r in range(world)]
    bal = lpt_assign_buckets([p + c for p, c in zip(p_lens, c_lens, strict=True)], world)
    l1, g1 = run(unbal)
    l2, g2 = run(bal)
    assert abs(l1 - l2) < 1e-6
    assert max((a - b).abs().max().item() for a, b in zip(g1, g2, strict=True)) < 1e-6


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
