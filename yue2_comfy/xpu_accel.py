"""Intel XPU (Arc Pro B70 / Xe2) Triton decode kernels and fused AR step.

On Intel XPU, upstream's ``GraphAR._decode`` runs public SDPA with a boolean
visibility mask over the entire preallocated KV capacity (up to 24,576 slots)
on every decode step, and executes unfused PyTorch ops for RMSNorm, QK-Norm,
RoPE, KV cache scatter, and SwiGLU (~1,100+ tiny kernels per token).

This module provides XPUGraph-capturable Triton kernels tuned for Intel Xe2
(Arc Pro B70: 256 Xe-cores / 32 Xe-slices, 32 GB GDDR6 at 608 GB/s, and
Arc Pro B50: 128 Xe-cores / 16 Xe-slices):

* Split-KV FlashDecoding (``XPUFlashDecode``): reads only the filled slots
  ``0..pos[b]`` per branch, handles grouped-query attention (GQA) natively
  without repeating K/V, partitions splits to match the card's compute units
  (256 workgroups on Arc Pro B70), and combines splits in a fixed FP32 order
  so every seed repeats to the bit.
* Fused QK-Norm + RoPE + KV cache write: replaces 34 kernels per layer with 1.
* Fused Residual-Add + RMSNorm: replaces residual add + 6-kernel RMSNorm with 1.
* Fused SiLU * up: replaces chunk + silu + mul with 1 kernel on fused gate_up.
* VRAM-aware projection fusion: enables ``GraphAR(fuse_projections=True)`` when
  the card has comfortable headroom (always on the 32 GB Arc Pro B70), cutting
  7 GEMMs per layer down to 4.

Everything here is lazy-imported and falls back cleanly when Triton is absent
or on non-XPU devices.
"""

from __future__ import annotations

import functools
import logging

log = logging.getLogger(__name__)

_FUSE_HEADROOM_BYTES = int(1.5 * 1024 ** 3)
"""Free VRAM required above the fused projection matrices to enable QKV/MLP fusion."""

_KERNELS = None


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


@functools.lru_cache(maxsize=None)
def _has_triton() -> bool:
    try:
        import triton  # noqa: F401
        import triton.language  # noqa: F401
        return True
    except Exception:
        log.debug("[yue2_comfy.xpu_accel] triton unavailable", exc_info=True)
        return False


def available(device) -> bool:
    """Whether XPU Triton acceleration can run on ``device``."""
    kind = device.split(":", 1)[0] if isinstance(device, str) else getattr(device, "type", None)
    return kind == "xpu" and _has_triton()


def num_splits_for(device, branches: int, kv_heads: int) -> int:
    """Choose a power-of-two split count that saturates the XPU's compute units.

    Arc Pro B70 has 256 compute units (Xe-cores): with 8 KV heads, 16 splits
    at B=2 (CFG) and 32 splits at B=1 produce 256 workgroups -- an exact 1:1
    match. Arc Pro B50 (128 CUs) gets 8 splits at B=2 and 16 at B=1.
    """
    target_cu = 256
    try:
        import torch

        props = torch.xpu.get_device_properties(device)
        cu = int(getattr(props, "max_compute_units", 0) or getattr(props, "gpu_eu_count", 0))
        if cu > 0:
            target_cu = cu
    except Exception:
        log.debug("[yue2_comfy.xpu_accel] could not query XPU compute units", exc_info=True)

    base = max(1, int(branches) * int(kv_heads))
    ideal = max(1, target_cu // base)
    splits = 8
    while splits < 32 and splits * 2 <= ideal:
        splits *= 2
    return splits


def can_fuse_projections(model, device) -> bool:
    """Whether ``model`` has plain bias-free AR linears and ``device`` has VRAM to fuse them.

    Also rejects ``quantized._plain`` stand-in modules (1x1 Linears) so INT8
    ``low_vram`` models never attempt to concatenate dummy weights.
    """
    try:
        import torch

        config = model.config
        layers = getattr(getattr(model, "model", None), "layers", None)
        if not layers:
            return False
        q_out = config.num_attention_heads * config.head_dim
        kv_out = config.num_key_value_heads * config.head_dim
        hidden = config.hidden_size
        inter = config.intermediate_size
        dtype = model.model.embed_tokens.weight.dtype

        fused_bytes = 0
        for layer in layers:
            attn, mlp = layer.self_attn, layer.mlp
            checks = (
                (attn.q_proj, q_out, hidden),
                (attn.k_proj, kv_out, hidden),
                (attn.v_proj, kv_out, hidden),
                (attn.o_proj, hidden, q_out),
                (mlp.gate_proj, inter, hidden),
                (mlp.up_proj, inter, hidden),
                (mlp.down_proj, hidden, inter),
            )
            for mod, out_f, in_f in checks:
                if not isinstance(mod, torch.nn.Linear):
                    return False
                if mod.bias is not None or mod.weight.dtype != dtype:
                    return False
                if tuple(mod.weight.shape) != (out_f, in_f):
                    return False
            fused_bytes += ((q_out + 2 * kv_out) * hidden + 2 * inter * hidden) * dtype.itemsize

        free_bytes, _total = torch.xpu.mem_get_info(device)
        return int(free_bytes) >= fused_bytes + _FUSE_HEADROOM_BYTES
    except Exception:
        log.debug("[yue2_comfy.xpu_accel] can_fuse_projections check failed", exc_info=True)
        return False


def supports_model(model, dtype) -> bool:
    """Whether the Triton decode kernels support this model's geometry and dtype."""
    import torch

    if dtype not in (torch.bfloat16, torch.float16):
        return False
    config = getattr(model, "config", None)
    if config is None:
        return False
    heads = int(getattr(config, "num_attention_heads", 0))
    kv_heads = int(getattr(config, "num_key_value_heads", 0))
    head_dim = int(getattr(config, "head_dim", 0))
    if kv_heads <= 0 or heads <= 0 or heads % kv_heads != 0:
        return False
    if not _is_power_of_two(head_dim) or head_dim < 16 or head_dim > 256:
        return False
    return True


def _load_kernels():
    """Compile/register Triton JIT kernels on first use."""
    global _KERNELS
    if _KERNELS is not None:
        return _KERNELS

    import triton
    import triton.language as tl

    @triton.jit
    def _rms_norm_kernel(
        X_ptr, W_ptr, Out_ptr,
        stride_x, stride_o,
        eps,
        N: tl.constexpr,
    ):
        b = tl.program_id(0)
        offs = tl.arange(0, N)
        x = tl.load(X_ptr + b * stride_x + offs).to(tl.float32)
        w = tl.load(W_ptr + offs).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)
        y = x * inv_rms * w
        tl.store(Out_ptr + b * stride_o + offs, y.to(Out_ptr.dtype.element_ty))

    @triton.jit
    def _add_rms_norm_kernel(
        X_ptr, R_ptr, W_ptr, Out_ptr,
        stride_x, stride_r, stride_o,
        eps,
        N: tl.constexpr,
    ):
        b = tl.program_id(0)
        offs = tl.arange(0, N)
        x = tl.load(X_ptr + b * stride_x + offs).to(tl.float32)
        r = tl.load(R_ptr + b * stride_r + offs).to(tl.float32)
        s = x + r
        tl.store(X_ptr + b * stride_x + offs, s.to(X_ptr.dtype.element_ty))
        w = tl.load(W_ptr + offs).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(s * s, axis=0) / N + eps)
        y = s * inv_rms * w
        tl.store(Out_ptr + b * stride_o + offs, y.to(Out_ptr.dtype.element_ty))

    @triton.jit
    def _qk_norm_rope_kv_write_kernel(
        QKV_ptr, Qw_ptr, Kw_ptr, Cos_ptr, Sin_ptr, Pos_ptr,
        Q_out_ptr, K_cache_ptr, V_cache_ptr,
        stride_qkv_b,
        stride_cos_b,
        stride_qo_b, stride_qo_h,
        stride_kc_b, stride_kc_s, stride_kc_h,
        stride_vc_b, stride_vc_s, stride_vc_h,
        eps,
        H: tl.constexpr,
        Hk: tl.constexpr,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        total_heads = H + Hk
        b = pid // total_heads
        head = pid % total_heads

        offs_half = tl.arange(0, HALF_D)
        cos = tl.load(Cos_ptr + b * stride_cos_b + offs_half).to(tl.float32)
        sin = tl.load(Sin_ptr + b * stride_cos_b + offs_half).to(tl.float32)

        if head < H:
            q_base = QKV_ptr + b * stride_qkv_b + head * D
            x1 = tl.load(q_base + offs_half).to(tl.float32)
            x2 = tl.load(q_base + HALF_D + offs_half).to(tl.float32)
            w1 = tl.load(Qw_ptr + offs_half).to(tl.float32)
            w2 = tl.load(Qw_ptr + HALF_D + offs_half).to(tl.float32)

            ms = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / D
            inv_rms = tl.rsqrt(ms + eps)
            n1 = x1 * inv_rms * w1
            n2 = x2 * inv_rms * w2

            r1 = n1 * cos - n2 * sin
            r2 = n2 * cos + n1 * sin

            qo_base = Q_out_ptr + b * stride_qo_b + head * stride_qo_h
            tl.store(qo_base + offs_half, r1.to(Q_out_ptr.dtype.element_ty))
            tl.store(qo_base + HALF_D + offs_half, r2.to(Q_out_ptr.dtype.element_ty))
        else:
            hk = head - H
            pos = tl.load(Pos_ptr + b)
            k_base = QKV_ptr + b * stride_qkv_b + (H + hk) * D
            v_base = QKV_ptr + b * stride_qkv_b + (H + Hk + hk) * D

            x1 = tl.load(k_base + offs_half).to(tl.float32)
            x2 = tl.load(k_base + HALF_D + offs_half).to(tl.float32)
            w1 = tl.load(Kw_ptr + offs_half).to(tl.float32)
            w2 = tl.load(Kw_ptr + HALF_D + offs_half).to(tl.float32)

            ms = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / D
            inv_rms = tl.rsqrt(ms + eps)
            n1 = x1 * inv_rms * w1
            n2 = x2 * inv_rms * w2

            r1 = n1 * cos - n2 * sin
            r2 = n2 * cos + n1 * sin

            kc_base = K_cache_ptr + b * stride_kc_b + pos * stride_kc_s + hk * stride_kc_h
            tl.store(kc_base + offs_half, r1.to(K_cache_ptr.dtype.element_ty))
            tl.store(kc_base + HALF_D + offs_half, r2.to(K_cache_ptr.dtype.element_ty))

            v1 = tl.load(v_base + offs_half)
            v2 = tl.load(v_base + HALF_D + offs_half)
            vc_base = V_cache_ptr + b * stride_vc_b + pos * stride_vc_s + hk * stride_vc_h
            tl.store(vc_base + offs_half, v1)
            tl.store(vc_base + HALF_D + offs_half, v2)

    @triton.jit
    def _silu_mul_kernel(
        GU_ptr, Out_ptr,
        stride_gu_b, stride_out_b,
        I,
        BLOCK: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_i = tl.program_id(1)
        offs = pid_i * BLOCK + tl.arange(0, BLOCK)
        mask = offs < I
        g = tl.load(GU_ptr + pid_b * stride_gu_b + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(GU_ptr + pid_b * stride_gu_b + I + offs, mask=mask, other=0.0).to(tl.float32)
        y = (g * tl.sigmoid(g)) * u
        tl.store(Out_ptr + pid_b * stride_out_b + offs, y.to(Out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _flash_decode_gqa2_stage1(
        Q_ptr, K_ptr, V_ptr, Pos_ptr,
        Mid_O_ptr, Mid_LSE_ptr,
        stride_qb, stride_qh, stride_qd,
        stride_kb, stride_ks, stride_kh, stride_kd,
        stride_vb, stride_vs, stride_vh, stride_vd,
        stride_mob, stride_moh, stride_mos, stride_mod,
        stride_mlb, stride_mlh, stride_mls,
        sm_scale,
        Hk: tl.constexpr,
        D: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_s = tl.program_id(1)
        b = pid_bh // Hk
        hk = pid_bh % Hk
        h0 = hk * 2
        h1 = h0 + 1

        seqlen = tl.load(Pos_ptr + b) + 1
        blocks_total = (seqlen + BLOCK_N - 1) // BLOCK_N
        blocks_per_split = (blocks_total + NUM_SPLITS - 1) // NUM_SPLITS
        start_block = pid_s * blocks_per_split
        end_block = tl.minimum(start_block + blocks_per_split, blocks_total)

        if start_block >= end_block:
            tl.store(Mid_LSE_ptr + b * stride_mlb + h0 * stride_mlh + pid_s * stride_mls, float("-inf"))
            tl.store(Mid_LSE_ptr + b * stride_mlb + h1 * stride_mlh + pid_s * stride_mls, float("-inf"))
            return

        offs_d = tl.arange(0, D)
        q0 = tl.load(Q_ptr + b * stride_qb + h0 * stride_qh + offs_d * stride_qd).to(tl.float32) * sm_scale
        q1 = tl.load(Q_ptr + b * stride_qb + h1 * stride_qh + offs_d * stride_qd).to(tl.float32) * sm_scale

        m0 = float("-inf")
        l0 = 0.0
        acc0 = tl.zeros([D], dtype=tl.float32)

        m1 = float("-inf")
        l1 = 0.0
        acc1 = tl.zeros([D], dtype=tl.float32)

        offs_n = tl.arange(0, BLOCK_N)
        k_base = K_ptr + b * stride_kb + hk * stride_kh
        v_base = V_ptr + b * stride_vb + hk * stride_vh

        for blk in range(start_block, end_block):
            n_idx = blk * BLOCK_N + offs_n
            n_mask = n_idx < seqlen
            k = tl.load(k_base + n_idx[:, None] * stride_ks + offs_d[None, :] * stride_kd,
                        mask=n_mask[:, None], other=0.0).to(tl.float32)
            v = tl.load(v_base + n_idx[:, None] * stride_vs + offs_d[None, :] * stride_vd,
                        mask=n_mask[:, None], other=0.0).to(tl.float32)

            qk0 = tl.sum(k * q0[None, :], axis=1)
            qk0 = tl.where(n_mask, qk0, float("-inf"))
            m0_new = tl.maximum(m0, tl.max(qk0, axis=0))
            a0 = tl.exp(m0 - m0_new)
            p0 = tl.exp(qk0 - m0_new)
            l0 = l0 * a0 + tl.sum(p0, axis=0)
            acc0 = acc0 * a0 + tl.sum(p0[:, None] * v, axis=0)
            m0 = m0_new

            qk1 = tl.sum(k * q1[None, :], axis=1)
            qk1 = tl.where(n_mask, qk1, float("-inf"))
            m1_new = tl.maximum(m1, tl.max(qk1, axis=0))
            a1 = tl.exp(m1 - m1_new)
            p1 = tl.exp(qk1 - m1_new)
            l1 = l1 * a1 + tl.sum(p1, axis=0)
            acc1 = acc1 * a1 + tl.sum(p1[:, None] * v, axis=0)
            m1 = m1_new

        tl.store(Mid_O_ptr + b * stride_mob + h0 * stride_moh + pid_s * stride_mos + offs_d * stride_mod, acc0 / l0)
        tl.store(Mid_LSE_ptr + b * stride_mlb + h0 * stride_mlh + pid_s * stride_mls, m0 + tl.log(l0))
        tl.store(Mid_O_ptr + b * stride_mob + h1 * stride_moh + pid_s * stride_mos + offs_d * stride_mod, acc1 / l1)
        tl.store(Mid_LSE_ptr + b * stride_mlb + h1 * stride_mlh + pid_s * stride_mls, m1 + tl.log(l1))

    @triton.jit
    def _flash_decode_general_stage1(
        Q_ptr, K_ptr, V_ptr, Pos_ptr,
        Mid_O_ptr, Mid_LSE_ptr,
        stride_qb, stride_qh, stride_qd,
        stride_kb, stride_ks, stride_kh, stride_kd,
        stride_vb, stride_vs, stride_vh, stride_vd,
        stride_mob, stride_moh, stride_mos, stride_mod,
        stride_mlb, stride_mlh, stride_mls,
        sm_scale,
        H: tl.constexpr,
        GROUP: tl.constexpr,
        D: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_s = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        hk = h // GROUP

        seqlen = tl.load(Pos_ptr + b) + 1
        blocks_total = (seqlen + BLOCK_N - 1) // BLOCK_N
        blocks_per_split = (blocks_total + NUM_SPLITS - 1) // NUM_SPLITS
        start_block = pid_s * blocks_per_split
        end_block = tl.minimum(start_block + blocks_per_split, blocks_total)

        if start_block >= end_block:
            tl.store(Mid_LSE_ptr + b * stride_mlb + h * stride_mlh + pid_s * stride_mls, float("-inf"))
            return

        offs_d = tl.arange(0, D)
        q = tl.load(Q_ptr + b * stride_qb + h * stride_qh + offs_d * stride_qd).to(tl.float32) * sm_scale

        m_i = float("-inf")
        l_i = 0.0
        acc = tl.zeros([D], dtype=tl.float32)

        offs_n = tl.arange(0, BLOCK_N)
        k_base = K_ptr + b * stride_kb + hk * stride_kh
        v_base = V_ptr + b * stride_vb + hk * stride_vh

        for blk in range(start_block, end_block):
            n_idx = blk * BLOCK_N + offs_n
            n_mask = n_idx < seqlen
            k = tl.load(k_base + n_idx[:, None] * stride_ks + offs_d[None, :] * stride_kd,
                        mask=n_mask[:, None], other=0.0).to(tl.float32)
            v = tl.load(v_base + n_idx[:, None] * stride_vs + offs_d[None, :] * stride_vd,
                        mask=n_mask[:, None], other=0.0).to(tl.float32)

            qk = tl.sum(k * q[None, :], axis=1)
            qk = tl.where(n_mask, qk, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(qk, axis=0))
            a = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new)
            l_i = l_i * a + tl.sum(p, axis=0)
            acc = acc * a + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new

        tl.store(Mid_O_ptr + b * stride_mob + h * stride_moh + pid_s * stride_mos + offs_d * stride_mod, acc / l_i)
        tl.store(Mid_LSE_ptr + b * stride_mlb + h * stride_mlh + pid_s * stride_mls, m_i + tl.log(l_i))

    @triton.jit
    def _flash_decode_stage2(
        Mid_O_ptr, Mid_LSE_ptr, Out_ptr,
        stride_mob, stride_moh, stride_mos, stride_mod,
        stride_mlb, stride_mlh, stride_mls,
        stride_ob, stride_oh, stride_od,
        H: tl.constexpr,
        D: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        b = pid_bh // H
        h = pid_bh % H

        offs_s = tl.arange(0, NUM_SPLITS)
        offs_d = tl.arange(0, D)

        lse = tl.load(Mid_LSE_ptr + b * stride_mlb + h * stride_mlh + offs_s * stride_mls)
        m_max = tl.max(lse, axis=0)
        w = tl.exp(lse - m_max)
        w = w / tl.sum(w, axis=0)

        mid_o = tl.load(Mid_O_ptr + b * stride_mob + h * stride_moh + offs_s[:, None] * stride_mos + offs_d[None, :] * stride_mod)
        weighted = tl.where(w[:, None] > 0.0, mid_o * w[:, None], 0.0)
        out = tl.sum(weighted, axis=0)
        tl.store(Out_ptr + b * stride_ob + h * stride_oh + offs_d * stride_od, out.to(Out_ptr.dtype.element_ty))

    _KERNELS = (
        _rms_norm_kernel,
        _add_rms_norm_kernel,
        _qk_norm_rope_kv_write_kernel,
        _silu_mul_kernel,
        _flash_decode_gqa2_stage1,
        _flash_decode_general_stage1,
        _flash_decode_stage2,
    )
    return _KERNELS


def _launch_flash_decode(q3, keys, values, positions, mid_o, mid_lse, out3, num_splits, block_n=16):
    """Run split-KV FlashDecoding on q3 [B, H, D], keys/values [B, CAP, Hk, D] -> out3 [B, H, D]."""
    import torch

    _, _, _, _, gqa2_s1, gen_s1, s2 = _load_kernels()
    branches, heads, dim = q3.shape
    kv_heads = keys.shape[2]
    group = heads // kv_heads
    sm_scale = dim ** -0.5

    with torch.xpu.device(q3.device):
        if group == 2:
            gqa2_s1[(branches * kv_heads, num_splits)](
                q3, keys, values, positions, mid_o, mid_lse,
                q3.stride(0), q3.stride(1), q3.stride(2),
                keys.stride(0), keys.stride(1), keys.stride(2), keys.stride(3),
                values.stride(0), values.stride(1), values.stride(2), values.stride(3),
                mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
                mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
                sm_scale, Hk=kv_heads, D=dim, NUM_SPLITS=num_splits, BLOCK_N=block_n,
                num_warps=4,
            )
        else:
            gen_s1[(branches * heads, num_splits)](
                q3, keys, values, positions, mid_o, mid_lse,
                q3.stride(0), q3.stride(1), q3.stride(2),
                keys.stride(0), keys.stride(1), keys.stride(2), keys.stride(3),
                values.stride(0), values.stride(1), values.stride(2), values.stride(3),
                mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
                mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
                sm_scale, H=heads, GROUP=group, D=dim, NUM_SPLITS=num_splits, BLOCK_N=block_n,
                num_warps=4,
            )
        s2[(branches * heads,)](
            mid_o, mid_lse, out3,
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
            mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
            out3.stride(0), out3.stride(1), out3.stride(2),
            H=heads, D=dim, NUM_SPLITS=num_splits,
            num_warps=4,
        )


class XPUFlashDecode:
    """``attention.py`` engine interface backed by Triton split-KV FlashDecoding on XPU."""

    name = "fast"

    def prepare(self, graph) -> None:
        import torch

        cfg = graph.model.config
        branches = graph.branches
        heads = cfg.num_attention_heads
        kv_heads = cfg.num_key_value_heads
        dim = cfg.head_dim
        device = graph.device
        dtype = getattr(graph, "dtype", torch.bfloat16)

        splits = num_splits_for(device, branches, kv_heads)
        graph.xpu_num_splits = splits
        graph.xpu_mid_o = torch.zeros(branches, heads, splits, dim, device=device, dtype=torch.float32)
        graph.xpu_mid_lse = torch.empty(branches, heads, splits, device=device, dtype=torch.float32)
        graph.xpu_attn_out = torch.empty(branches, heads, 1, dim, device=device, dtype=dtype)

    def begin(self, graph) -> None:
        """No-op: FlashDecoding reads ``graph.positions`` directly inside the Triton kernel."""
        pass

    def attend(self, graph, query, keys, values):
        """Attend ``query`` [B, H, 1, D] over transposed KV cache views [B, Hk, CAP, D]."""
        q3 = query[:, :, 0, :]
        k_sm = keys.transpose(1, 2)
        v_sm = values.transpose(1, 2)
        out3 = graph.xpu_attn_out[:, :, 0, :]
        _launch_flash_decode(
            q3, k_sm, v_sm, graph.positions,
            graph.xpu_mid_o, graph.xpu_mid_lse, out3,
            graph.xpu_num_splits,
        )
        return graph.xpu_attn_out


class XPUDecode:
    """Fused XPU decode step for ``GraphAR`` (all scratch buffers preallocated before capture)."""

    def __init__(self, graph):
        import torch

        cfg = graph.model.config
        self.branches = graph.branches
        self.heads = int(cfg.num_attention_heads)
        self.kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(cfg.head_dim)
        self.hidden_size = int(cfg.hidden_size)
        self.intermediate_size = int(cfg.intermediate_size)
        self.eps = float(cfg.rms_norm_eps)
        self.num_splits = num_splits_for(graph.device, self.branches, self.kv_heads)
        self.use_triton_rmsnorm = _is_power_of_two(self.hidden_size) and 512 <= self.hidden_size <= 8192

        device, dtype = graph.device, graph.dtype
        self._q_buf = torch.empty(self.branches, self.heads, self.head_dim, device=device, dtype=dtype)
        self._attn_out = torch.empty(self.branches, self.heads, self.head_dim, device=device, dtype=dtype)
        self._mid_o = torch.zeros(self.branches, self.heads, self.num_splits, self.head_dim,
                                  device=device, dtype=torch.float32)
        self._mid_lse = torch.empty(self.branches, self.heads, self.num_splits,
                                    device=device, dtype=torch.float32)
        self._norm_buf = torch.empty(self.branches, 1, self.hidden_size, device=device, dtype=dtype)
        self._mlp_mid = torch.empty(self.branches, 1, self.intermediate_size, device=device, dtype=dtype)

    def close(self) -> None:
        self._q_buf = self._attn_out = self._mid_o = self._mid_lse = None
        self._norm_buf = self._mlp_mid = None

    def decode(self, graph):
        import torch
        import torch.nn.functional as F

        with torch.xpu.device(graph.device):
            return self._decode_on_device(graph, torch, F)

    def _decode_on_device(self, graph, torch, F):
        """Run one fused 28-layer decode step on the active XPU device."""
        rms_norm_k, add_rms_norm_k, qk_rope_kv_k, silu_mul_k, _, _, _ = _load_kernels()
        backbone = graph.model.model
        B, H, Hk, D = self.branches, self.heads, self.kv_heads, self.head_dim
        hid, inter, eps = self.hidden_size, self.intermediate_size, self.eps

        cos, sin = backbone.rotary_emb(graph.positions[:, None])
        x = backbone.embed_tokens(graph.tokens)

        q_buf = self._q_buf
        attn_out = self._attn_out
        mid_o = self._mid_o
        mid_lse = self._mid_lse
        norm_buf = self._norm_buf
        mlp_mid = self._mlp_mid
        fused = bool(graph.fused_weights)
        silu_grid = (B, (inter + 255) // 256)
        slots = None if fused else graph.positions[:, None, None, None].expand(B, 1, Hk, D)

        first_ln_w = backbone.layers[0].input_layernorm.weight
        if self.use_triton_rmsnorm:
            rms_norm_k[(B,)](x, first_ln_w, norm_buf, x.stride(0), norm_buf.stride(0),
                             eps, N=hid, num_warps=4)
            normalized = norm_buf
        else:
            normalized = F.rms_norm(x, (hid,), first_ln_w, eps)

        num_layers = len(backbone.layers)
        for index, (layer, keys, values) in enumerate(zip(backbone.layers, graph.keys, graph.values)):
            if fused:
                qkv = F.linear(normalized, graph.fused_weights[index][0])
                qk_rope_kv_k[(B * (H + Hk),)](
                    qkv, layer.self_attn.q_norm.weight, layer.self_attn.k_norm.weight,
                    cos, sin, graph.positions,
                    q_buf, keys, values,
                    qkv.stride(0), cos.stride(0),
                    q_buf.stride(0), q_buf.stride(1),
                    keys.stride(0), keys.stride(1), keys.stride(2),
                    values.stride(0), values.stride(1), values.stride(2),
                    eps, H=H, Hk=Hk, D=D, HALF_D=D // 2,
                    num_warps=4,
                )
                q_for_attn = q_buf
            else:
                q, k, v = layer.self_attn.project_qkv(normalized, cos, sin)
                keys.scatter_(1, slots, k)
                values.scatter_(1, slots, v)
                q_for_attn = q[:, 0]

            _launch_flash_decode(
                q_for_attn, keys, values, graph.positions,
                mid_o, mid_lse, attn_out,
                self.num_splits,
            )
            attn_proj = layer.self_attn.o_proj(attn_out.view(B, 1, -1))

            post_ln_w = layer.post_attention_layernorm.weight
            if self.use_triton_rmsnorm:
                add_rms_norm_k[(B,)](x, attn_proj, post_ln_w, norm_buf,
                                     x.stride(0), attn_proj.stride(0), norm_buf.stride(0),
                                     eps, N=hid, num_warps=4)
                normalized = norm_buf
            else:
                x = x + attn_proj
                normalized = F.rms_norm(x, (hid,), post_ln_w, eps)

            if fused:
                gu = F.linear(normalized, graph.fused_weights[index][1])
                silu_mul_k[silu_grid](
                    gu, mlp_mid, gu.stride(0), mlp_mid.stride(0),
                    inter, BLOCK=256, num_warps=4,
                )
                mlp_out = layer.mlp.down_proj(mlp_mid)
            else:
                mlp_out = layer.mlp(normalized)

            next_ln_w = (backbone.layers[index + 1].input_layernorm.weight
                         if index + 1 < num_layers else backbone.norm.weight)
            if self.use_triton_rmsnorm:
                add_rms_norm_k[(B,)](x, mlp_out, next_ln_w, norm_buf,
                                     x.stride(0), mlp_out.stride(0), norm_buf.stride(0),
                                     eps, N=hid, num_warps=4)
                normalized = norm_buf
            else:
                x = x + mlp_out
                normalized = F.rms_norm(x, (hid,), next_ln_w, eps)

        output = graph.model.lm_head(normalized)[:, 0]
        graph.positions.add_(1)
        return output
