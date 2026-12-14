"""Local patch (Windows / RTX 50): drop-in for the small part of xformers.ops used here, built on torch's
scaled_dot_product_attention. xformers 0.0.35 has no attention kernel for this GPU and flash-attn has no Windows wheel.
"""
from collections import defaultdict

import torch
import torch.nn.functional as F


class _BlockDiagonalMask:
    def __init__(self, q_seqlen, kv_seqlen=None):
        self.q_seqlen = [int(x) for x in q_seqlen]
        self.kv_seqlen = self.q_seqlen if kv_seqlen is None else [int(x) for x in kv_seqlen]

    @classmethod
    def from_seqlens(cls, q_seqlen, kv_seqlen=None):
        return cls(q_seqlen, kv_seqlen)


class fmha:
    BlockDiagonalMask = _BlockDiagonalMask


def _sdpa(q, k, v):
    # [B, N, H, C] -> [B, H, N, C] -> attention -> [B, N, H, C]
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return out.transpose(1, 2)


def memory_efficient_attention(q, k, v, attn_bias=None):
    if attn_bias is None:
        return _sdpa(q, k, v)
    assert q.shape[0] == 1, "block-diagonal attention expects a batch of 1"
    ql, kl = attn_bias.q_seqlen, attn_bias.kv_seqlen
    if len(ql) == 1:
        return _sdpa(q, k, v)
    groups = defaultdict(list)
    qs = ks = 0
    for a, b in zip(ql, kl):
        groups[(a, b)].append((qs, ks))
        qs += a
        ks += b
    out = q.new_empty((1, q.shape[1], q.shape[2], v.shape[-1]))
    for (a, b), starts in groups.items():
        if a == 0:
            continue
        qi = torch.tensor([s for s, _ in starts], device=q.device)[:, None] + torch.arange(a, device=q.device)[None]
        ki = torch.tensor([s for _, s in starts], device=q.device)[:, None] + torch.arange(b, device=q.device)[None]
        o = _sdpa(q[0][qi], k[0][ki], v[0][ki])  # [G, a, H, C]
        out[0][qi.reshape(-1)] = o.reshape(-1, o.shape[2], o.shape[3])
    return out
