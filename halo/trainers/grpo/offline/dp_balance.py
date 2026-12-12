"""Cross-rank data-parallel LPT sequence-length load balancing for variable-length packed offline GRPO."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.distributed as dist

from halo.models.attention.selection import effective_attn_implementation, is_flash_attn_implementation
from halo.models.segment_markers import SegmentMarkers, packed_row_segment_kwargs, segment_markers_for
from halo.trainers.grpo.packed_forward import PackedRows


class BalancedPackedBatch(NamedTuple):
    """Rank-local balanced packed sequences and aligned targets/masks/metadata for one DP step."""

    rows: PackedRows
    targets: torch.Tensor
    widths: list[int]
    max_width: int
    completion_mask: torch.Tensor
    advantages: torch.Tensor
    group_sizes: torch.Tensor


def lpt_assign_buckets(lengths: list[int], num_ranks: int) -> list[list[int]]:
    """Deterministic greedy LPT assignment of items to ``num_ranks`` buckets minimizing ``max_r sum(lengths[r])``."""
    buckets: list[list[int]] = [[] for _ in range(num_ranks)]
    loads = [0] * num_ranks
    for idx in sorted(range(len(lengths)), key=lambda i: (-lengths[i], i)):
        dst = min(range(num_ranks), key=lambda k: (loads[k], len(buckets[k]), k))
        buckets[dst].append(idx)
        loads[dst] += lengths[idx]
    return buckets


def dp_balance_packed_batch(
    input_ids: torch.Tensor,
    spans: list[tuple[int, int]],
    n_comps: list[int],
    advantages: torch.Tensor,
    group_sizes: torch.Tensor,
    completion_mask_dtype: torch.dtype,
    model_config,
    dp_group: dist.ProcessGroup | None = None,
) -> BalancedPackedBatch:
    """COLLECTIVE over ``dp_group``. Gather stripped rows across DP ranks, LPT-balance by token length, and pack."""
    device = input_ids.device
    world_size = dist.get_world_size(dp_group)
    rank = dist.get_rank(dp_group)

    local_b = len(spans)
    row_width = input_ids.size(1)
    local_lengths = [hi - lo for lo, hi in spans]
    local_src = torch.cat(
        [torch.arange(i * row_width + lo, i * row_width + hi, dtype=torch.int64) for i, (lo, hi) in enumerate(spans)]
    ).to(device, non_blocking=True)
    local_flat_ids = input_ids.reshape(-1)[local_src].to(torch.int32)
    local_s = int(local_flat_ids.numel())

    # 1. Exchange per-rank (row_count, flat_token_count)
    local_hdr = torch.tensor([local_b, local_s], dtype=torch.int64, device=device)
    all_hdr = torch.empty((world_size, 2), dtype=torch.int64, device=device)
    dist.all_gather_into_tensor(all_hdr, local_hdr, group=dp_group)
    hdr_cpu = all_hdr.cpu().tolist()
    max_b = max(h[0] for h in hdr_cpu)
    max_s = max(h[1] for h in hdr_cpu)

    # 2. Exchange padded per-row metadata and flat token IDs (~200 KB total over NVLink)
    local_meta_i = torch.zeros((max_b, 2), dtype=torch.int32, device=device)
    if local_b > 0:
        local_meta_i[:local_b, 0] = torch.tensor(local_lengths, dtype=torch.int32, device=device)
        local_meta_i[:local_b, 1] = torch.tensor(n_comps, dtype=torch.int32, device=device)
    all_meta_i = torch.empty((world_size, max_b, 2), dtype=torch.int32, device=device)
    dist.all_gather_into_tensor(all_meta_i, local_meta_i, group=dp_group)

    local_meta_f = torch.zeros((max_b, 2), dtype=torch.float32, device=device)
    if local_b > 0:
        local_meta_f[:local_b, 0] = advantages.to(device=device, dtype=torch.float32)
        local_meta_f[:local_b, 1] = group_sizes.to(device=device, dtype=torch.float32)
    all_meta_f = torch.empty((world_size, max_b, 2), dtype=torch.float32, device=device)
    dist.all_gather_into_tensor(all_meta_f, local_meta_f, group=dp_group)

    local_ids_pad = torch.zeros((max_s,), dtype=torch.int32, device=device)
    if local_s > 0:
        local_ids_pad[:local_s] = local_flat_ids
    all_ids = torch.empty((world_size, max_s), dtype=torch.int32, device=device)
    dist.all_gather_into_tensor(all_ids, local_ids_pad, group=dp_group)

    # 3. Deterministic LPT bin packing over all W * B rows
    meta_i_cpu = all_meta_i.cpu().tolist()
    global_rows: list[tuple[int, int, int, int, int]] = []  # (src_r, local_i, flat_off, L, c)
    for src_r in range(world_size):
        r_b = hdr_cpu[src_r][0]
        off = 0
        for li in range(r_b):
            length, n_comp = meta_i_cpu[src_r][li]
            global_rows.append((src_r, li, off, length, n_comp))
            off += length

    buckets = lpt_assign_buckets([row[3] for row in global_rows], world_size)
    my_indices = buckets[rank]
    my_rows = [global_rows[idx] for idx in my_indices]

    # 4. Gather rank-local balanced rows directly into PackedRows (zero padding)
    gather_slices = []
    pos_slices = []
    hidden_slices = []
    target_slices = []
    lengths_bal: list[int] = []
    n_comps_bal: list[int] = []
    widths_bal: list[int] = []
    meta_flat_indices: list[int] = []

    cursor = 0
    for src_r, li, off, length, n_comp in my_rows:
        base_id_off = src_r * max_s + off
        gather_slices.append(torch.arange(base_id_off, base_id_off + length, dtype=torch.int64))
        pos_slices.append(torch.arange(length, dtype=torch.int64))
        w = max(n_comp, 1)
        end = cursor + length
        # Predict last w tokens from their preceding positions; when n_comp==0, mask is 0 so dummy pos is safe.
        h_start = max(cursor, end - 1 - w)
        t_start = max(cursor, end - w)
        hidden_slices.append(torch.arange(h_start, h_start + w, dtype=torch.int64))
        target_slices.append(torch.arange(t_start, t_start + w, dtype=torch.int64))
        lengths_bal.append(length)
        n_comps_bal.append(n_comp)
        widths_bal.append(w)
        meta_flat_indices.append(src_r * max_b + li)
        cursor = end

    src_idx = torch.cat(gather_slices).to(device, non_blocking=True)
    packed_ids_1d = all_ids.reshape(-1)[src_idx].to(input_ids.dtype)
    pad_len = (-cursor) % 8
    if pad_len > 0:
        # Pad total packed length to a multiple of 8 (16-byte TMA alignment) as an isolated trailing document;
        # hidden_index never selects it, so loss and gradients are bit-identical while avoiding odd-M cuBLAS stalls.
        packed_ids_1d = torch.cat((packed_ids_1d, torch.zeros(pad_len, dtype=input_ids.dtype, device=device)))
        pos_slices.append(torch.arange(pad_len, dtype=torch.int64))
    packed_ids = packed_ids_1d.unsqueeze(0)
    positions_cpu = torch.cat(pos_slices).unsqueeze(0)
    hidden_index = torch.cat(hidden_slices).to(device, non_blocking=True)
    target_index = torch.cat(target_slices).to(device, non_blocking=True)
    targets = packed_ids[0, target_index]

    markers = segment_markers_for(model_config)
    if not markers.cu_seq_lens and is_flash_attn_implementation(effective_attn_implementation(model_config)):
        markers = SegmentMarkers(seq_idx=markers.seq_idx, cu_seq_lens=True)
    raw_kwargs = packed_row_segment_kwargs(positions_cpu, markers)
    moved = {id(v): v.to(device, non_blocking=True) for v in raw_kwargs.values() if torch.is_tensor(v)}
    kwargs = {k: moved.get(id(v), v) for k, v in raw_kwargs.items()}

    rows = PackedRows(
        packed_ids,
        positions_cpu.to(device, non_blocking=True),
        kwargs,
        hidden_index,
    )

    meta_idx_t = torch.tensor(meta_flat_indices, dtype=torch.int64, device=device)
    flat_meta_f = all_meta_f.reshape(-1, 2)
    adv_bal = flat_meta_f[meta_idx_t, 0].to(advantages.dtype)
    gs_bal = flat_meta_f[meta_idx_t, 1].to(group_sizes.dtype)

    max_w = max(widths_bal)
    comp_mask_cpu = torch.zeros((len(my_rows), max_w), dtype=completion_mask_dtype)
    for row_i, c_i in enumerate(n_comps_bal):
        if c_i > 0:
            comp_mask_cpu[row_i, :c_i] = 1
    comp_mask = comp_mask_cpu.to(device, non_blocking=True)

    return BalancedPackedBatch(
        rows=rows,
        targets=targets,
        widths=widths_bal,
        max_width=max_w,
        completion_mask=comp_mask,
        advantages=adv_bal,
        group_sizes=gs_bal,
    )
