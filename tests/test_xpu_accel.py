"""Tests for Intel XPU Triton decode kernels and Arc Pro B70 / Xe2 acceleration."""

from __future__ import annotations

import types

import pytest

from yue2_comfy import attention, runtime, xpu_accel


def test_num_splits_matches_compute_units_and_stays_power_of_two(monkeypatch):
    """Arc Pro B70 (256 CUs) gets 16/32 splits, B50 (128 CUs) gets 8/16, clamped to [8, 32]."""
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "xpu"):
        pytest.skip("torch build has no xpu namespace")

    for cu, branches, kv_heads, expected in (
        (256, 2, 8, 16),
        (256, 1, 8, 32),
        (128, 2, 8, 8),
        (128, 1, 8, 16),
        (64, 2, 8, 8),
        (512, 1, 4, 32),
    ):
        monkeypatch.setattr(
            torch.xpu, "get_device_properties",
            lambda _dev, cu=cu: types.SimpleNamespace(max_compute_units=cu, gpu_eu_count=cu),
        )
        assert xpu_accel.num_splits_for("xpu:0", branches, kv_heads) == expected


def test_supports_model_checks_dtype_and_head_geometry():
    torch = pytest.importorskip("torch")

    good = types.SimpleNamespace(config=types.SimpleNamespace(
        num_attention_heads=16, num_key_value_heads=8, head_dim=128))
    assert xpu_accel.supports_model(good, torch.bfloat16) is True
    assert xpu_accel.supports_model(good, torch.float16) is True
    assert xpu_accel.supports_model(good, torch.float32) is False

    bad_dim = types.SimpleNamespace(config=types.SimpleNamespace(
        num_attention_heads=16, num_key_value_heads=8, head_dim=96))
    assert xpu_accel.supports_model(bad_dim, torch.bfloat16) is False

    bad_group = types.SimpleNamespace(config=types.SimpleNamespace(
        num_attention_heads=15, num_key_value_heads=8, head_dim=128))
    assert xpu_accel.supports_model(bad_group, torch.bfloat16) is False


def test_attention_engine_for_xpu(monkeypatch):
    monkeypatch.setattr(xpu_accel, "available", lambda _dev: True)
    engine = attention.engine_for("fast", "xpu:0")
    assert isinstance(engine, xpu_accel.XPUFlashDecode)
    assert engine.name == "fast"

    with pytest.raises(ValueError, match="flash"):
        attention.engine_for("flash", "xpu:0")

    monkeypatch.setattr(xpu_accel, "available", lambda _dev: False)
    with pytest.raises(ValueError, match="triton"):
        attention.engine_for("fast", "xpu:0")


def _xpu_device():
    """Return the largest-memory XPU device (e.g. Arc Pro B70) or skip if unavailable."""
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "xpu") or not torch.xpu.is_available() or not xpu_accel.available("xpu"):
        pytest.skip("needs an Intel XPU device with triton")
    best = max(range(torch.xpu.device_count()),
               key=lambda i: torch.xpu.get_device_properties(i).total_memory)
    device = torch.device("xpu", best)
    torch.xpu.set_device(device)
    return device


@pytest.mark.parametrize("heads,kv_heads", [(16, 8), (8, 8)])
def test_xpu_flash_decode_matches_float32_sdpa(heads, kv_heads):
    import torch
    import torch.nn.functional as F

    device = _xpu_device()
    torch.manual_seed(7)
    branches, dim, capacity = 2, 128, 1024
    config = types.SimpleNamespace(num_attention_heads=heads, num_key_value_heads=kv_heads, head_dim=dim)
    graph = types.SimpleNamespace(
        capacity=capacity, branches=branches, device=device, dtype=torch.bfloat16,
        model=types.SimpleNamespace(config=config),
        positions=torch.tensor([700, 11], device=device, dtype=torch.long),
    )
    engine = xpu_accel.XPUFlashDecode()
    engine.prepare(graph)
    keys = torch.randn(branches, capacity, kv_heads, dim, device=device, dtype=torch.bfloat16)
    values = torch.randn_like(keys)
    query = torch.randn(branches, 1, heads, dim, device=device, dtype=torch.bfloat16)

    engine.begin(graph)
    got = engine.attend(graph, query.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2))
    got2 = engine.attend(graph, query.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2))
    assert torch.equal(got, got2)
    assert got.shape == (branches, heads, 1, dim)
    assert torch.isfinite(got).all()

    for b, pos in enumerate(graph.positions.tolist()):
        seen_k = keys[b, :pos + 1].float().transpose(0, 1).repeat_interleave(heads // kv_heads, 0)
        seen_v = values[b, :pos + 1].float().transpose(0, 1).repeat_interleave(heads // kv_heads, 0)
        want = F.scaled_dot_product_attention(query[b].float().transpose(0, 1), seen_k, seen_v)
        rel_err = (got[b].float() - want).norm() / want.norm()
        assert rel_err < 1e-2


def test_xpu_decode_matches_upstream_and_is_deterministic():
    import torch
    from yue2_comfy.vendor.yue2 import cuda_graph
    from yue2_comfy.vendor.yue2.modeling_yue2 import YuE2Config, YuE2ForCausalLM

    device = _xpu_device()
    torch.manual_seed(11)
    cfg = YuE2Config(
        hidden_size=2048, num_hidden_layers=2, num_attention_heads=16,
        num_key_value_heads=8, head_dim=128, intermediate_size=1024,
        vocab_size=256, max_position_embeddings=512,
    )
    lm = YuE2ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).eval()
    prefixes = [[1, 2, 3, 4, 5, 6, 7, 8], [1, 9, 10, 11, 12]]

    g_ref = cuda_graph.GraphAR(lm, prefixes, 32, capture=True, attention_backend="sdpa")
    g_ref.prefill()
    ref_step1 = g_ref.step(13).clone()
    ref_step2 = g_ref.step(14).clone()
    g_ref.close()

    with runtime.pinned_attention("sdpa"):
        g_acc = cuda_graph.GraphAR(lm, prefixes, 32, capture=True)
        assert g_acc.attention_backend == "xpu-triton"
        g_acc.prefill()
        acc_step1 = g_acc.step(13).clone()
        acc_step2 = g_acc.step(14).clone()
        g_acc.close()

        g_acc2 = cuda_graph.GraphAR(lm, prefixes, 32, capture=True)
        g_acc2.prefill()
        acc2_step1 = g_acc2.step(13).clone()
        acc2_step2 = g_acc2.step(14).clone()
        g_acc2.close()

    assert torch.equal(acc_step1, acc2_step1)
    assert torch.equal(acc_step2, acc2_step2)
    for ref, got in ((ref_step1, acc_step1), (ref_step2, acc_step2)):
        a, b = ref.float().flatten(), got.float().flatten()
        cos = float((a * b).sum() / (a.norm() * b.norm()))
        assert cos > 0.9995


def test_fused_attention_sets_full_query_chunk_on_xpu(monkeypatch):
    from yue2_comfy.vendor.yue2 import nar

    seen = []

    def fake_attention(q, k, v, **kwargs):
        seen.append(kwargs.get("query_chunk_size"))
        return q

    monkeypatch.setattr(nar, "attention", fake_attention)

    class FakeXPUTensor:
        device = types.SimpleNamespace(type="xpu", index=0)
        ndim = 3
        shape = (512, 16, 128)
        dtype = "torch.bfloat16"

        def __len__(self):
            return 512

    q = FakeXPUTensor()
    with runtime.fused_attention(q.device):
        nar.attention(q, q, q, causal=True)
        nar.attention(q, q, q, causal=False, query_chunk_size=128)
    assert seen == [512, 128]
