# Agent Notes — YuE2-ComfyUI (Intel XPU / Arc Pro B70)

This repository is a local Intel XPU–accelerated fork of `YuE2-ComfyUI` tuned for Intel Xe2 discrete GPUs (specifically **Arc Pro B70**, 256 Xe-cores / 32 GB GDDR6 @ 608 GB/s, and **Arc Pro B50**, 128 Xe-cores / 16 GB).

## Intel XPU / Arc Pro B70 Acceleration Architecture

All XPU decode optimizations live in **`yue2_comfy/xpu_accel.py`** and are wired through **`yue2_comfy/runtime.py`** and **`yue2_comfy/attention.py`** without modifying `yue2_comfy/vendor/yue2/`.

### 1. AR Decode (`Writing the score` and `Composing`)
Hooked automatically inside `runtime.pinned_attention` whenever `device.type == "xpu"` and `triton` is available (applies to both `attention_backend="sdpa"` and `"fast"`, with no workflow changes needed):

- **Split-KV FlashDecoding (`XPUFlashDecode` / `_launch_flash_decode`)**:
  - Upstream `GraphAR._decode` runs masked `F.scaled_dot_product_attention` over the entire preallocated KV capacity (up to 24,576 slots) on every token.
  - `XPUFlashDecode` reads only the filled slots `0..pos[b]` per branch directly from `GraphAR`'s sequence-major `[B, CAP, Hk, D]` KV cache inside `XPUGraph` (zero extra copies, zero allocations during capture).
  - **CU-matched split sizing (`num_splits_for`)**: Queries `torch.xpu.get_device_properties(device).max_compute_units` and picks a power-of-two split count in `[8, 32]` so `branches * kv_heads * num_splits` matches the GPU's Xe-core count:
    - Arc Pro B70 (256 CUs, 8 KV heads): `16` splits for CFG (`B=2`), `32` splits for no-CFG (`B=1`) → 256 workgroups (1:1 Xe-core saturation).
    - Arc Pro B50 (128 CUs, 8 KV heads): `8` splits for `B=2`, `16` splits for `B=1` → 128 workgroups.
  - **Specialized GQA=2 kernel (`_flash_decode_gqa2_stage1`)**: Loads K and V once per KV head and computes both sharing query heads in registers (`BLOCK_N=16`, `num_warps=4`). General `_flash_decode_general_stage1` handles any other `H // Hk` ratio.
  - **Bit-exact determinism & NaN safety**: Empty splits write `-inf` to `Mid_LSE`, `_mid_o` is zero-initialized, and `_flash_decode_stage2` masks with `tl.where(w[:, None] > 0.0, mid_o * w[:, None], 0.0)` and reduces in a fixed FP32 order across `NUM_SPLITS`. Every seed repeats to the bit.

- **Fused Triton Decode Kernels (`XPUDecode`)**:
  - `_qk_norm_rope_kv_write_kernel`: Fuses `q_norm` + `k_norm` + RoPE on Q/K + direct K/V writes into `keys[b, pos[b]]` and `values[b, pos[b]]` from the fused `qkv` GEMM output (replaces 34 kernels/layer with 1; ~0.040 ms across all 28 layers).
  - `_rms_norm_kernel` & `_add_rms_norm_kernel`: Fuses residual addition + RMSNorm (replaces residual add + 6-kernel manual RMSNorm; ~0.073 ms across 56 calls).
  - `_silu_mul_kernel`: Fuses `F.silu(gate) * up` directly on fused `gate_up` output (~0.023 ms across 28 layers).
  - All scratch buffers (`_q_buf`, `_attn_out`, `_mid_o`, `_mid_lse`, `_norm_buf`, `_mlp_mid`) are preallocated in `XPUDecode.__init__` before `XPUGraph` capture and freed in `close()`.

- **VRAM-Aware Projection Fusion (`can_fuse_projections`)**:
  - Automatically passes `fuse_projections=True` to `GraphAR` (reducing 7 GEMMs/layer to 4: fused `qkv`, `o_proj`, fused `gate_up`, `down_proj`) when:
    1. All AR projections are real, bias-free `nn.Linear` layers of the expected shapes.
    2. Free XPU VRAM exceeds `fused_bytes + 1.5 GiB` (always true on 32 GB Arc Pro B70).
  - Safely skips fusion when `low_vram` INT8 `quantized.Packed` is active (specifically checking `weight.shape` so `quantized._plain`'s temporary `1x1` stand-in `nn.Linear` is rejected). In `low_vram` mode, `XPUDecode` still runs Triton FlashDecoding and fused residual+RMSNorm around the `Packed` linear layers.

### 2. Acoustic Stage (`Synthesizing audio` / NAR)
- In `yue2_comfy/runtime.py` (`fused_attention`): on XPU, when the caller does not specify `query_chunk_size`, `query_chunk_size=len(q)` is passed to `nar.attention`.
- Upstream `nar.attention` otherwise falls back to 256-token query chunks on non-CUDA devices, building explicit boolean masks for every block after block 0. Full-sequence streaming uses oneDNN's fused `SDPBackend.OVERRIDEABLE` kernel directly (~5.0× faster causal prefill, ~50% lower peak VRAM).

### 3. Measured Benchmarks on Arc Pro B70 (`xpu:1`, torch 2.14.0+xpu, triton 3.8.0)
Theoretical weight-read floor for 28 BF16 AR layers + narrowed `lm_head` (~2.89 GB @ 608 GB/s) is **~5.44 ms/token**.

| Fill Level (`CAP=9500`) | Mode | Upstream `sdpa` | `xpu-triton` | Speedup |
|---|---|---|---|---|
| 500 | CFG(2) | 12.60 ms (79.4 tok/s) | 6.22 ms (160.7 tok/s) | 2.02× |
| 1500 | CFG(2) | 12.85 ms (77.8 tok/s) | 6.70 ms (149.3 tok/s) | 1.92× |
| 3000 | CFG(2) | 13.18 ms (75.9 tok/s) | 7.31 ms (136.7 tok/s) | 1.80× |
| 6000 | CFG(2) | 13.70 ms (73.0 tok/s) | 8.55 ms (117.0 tok/s) | 1.60× |
| 1500 | `low_vram` INT8 CFG(2) | 26.73 ms (37.4 tok/s) | 22.49 ms (44.5 tok/s) | 1.19× |

## Critical Invariants & Gotchas (Do Not Regress)

1. **Multi-XPU Device Context (`torch.xpu.device`)**:
   - On multi-XPU systems (e.g. `xpu:0` = B50, `xpu:1` = B70), launching Triton kernels or oneDNN SDPA on `xpu:1` while `torch.xpu.current_device() == 0` aborts Level-Zero (`SIGABRT`).
   - Always keep `with torch.xpu.device(device):` around `PinnedGraphAR.prefill()`, `_launch_flash_decode()`, and `XPUDecode.decode()`.
2. **Intel Triton SPIR-V Compiler Quirks**:
   - Do **not** pass `I` as `tl.constexpr` in `_silu_mul_kernel`, and do **not** run `_rms_norm_kernel` / `_add_rms_norm_kernel` for `hidden_size < 512` (`512 <= hidden_size <= 8192` guard in `XPUDecode`). Violating either triggers `ZE_RESULT_ERROR_MODULE_BUILD_FAILURE` (`SPV_INTEL_fpga_cluster_attributes`) in Intel's Level-Zero SPIR-V loader.
3. **Keep `yue2_comfy/vendor/yue2/` Clean**:
   - Hook runtime/acceleration behavior through `yue2_comfy/runtime.py` rather than editing vendored upstream files, so future upstream merges stay clean.
4. **Source Style Enforcement**:
   - `tests/test_source_style.py` forbids inline prose `#` comments in `yue2_comfy/` and `tests/` — put explanations in docstrings instead.
5. **ComfyUI Deployment Symlink**:
   - `/home/codex/ComfyUI/custom_nodes/YuE2-ComfyUI` is a symlink to `/home/codex/projects/YuE2-ComfyUI`, so edits here are immediately visible to ComfyUI (restart ComfyUI to reload Python modules).
6. **Running Tests**:
   - Use `/home/codex/ComfyUI/venv/bin/pytest -q tests/` (3012 tests including `tests/test_xpu_accel.py`).
