//! OCP E4M3FN FP8 block-scaled quantization, dynamic 1x128 activation
//! quantization, MTP checkpoint inspection contract, and sm_80+/sm_89-compatible
//! cuTile projection kernels.

use anyhow::{ensure, Result};
use safetensors::Dtype;

use super::config::Qwen3_5Config;
use crate::runner::loader::WeightLoader;

pub const FP8_BLOCK_SIZE: usize = 128;
pub const FP8_E4M3_MAX: f32 = 448.0;
pub const FP8_ACT_EPS: f32 = 1e-10;
/// Output columns per block in the narrow-M FP8 GEMV kernels; must divide 128
/// so each block's columns share one weight-scale row.
pub const FP8_VECTOR_COLUMNS: usize = 4;

/// Decode an OCP FP8 E4M3FN byte (`s:1, e:4, m:3, bias=7`, no infinity,
/// `0x7F`/`0xFF` = NaN) into exact `f32`.
pub fn decode_e4m3fn_f32(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let abs = bits & 0x7F;
    if abs == 0x7F {
        return f32::NAN;
    }
    let exp = (abs >> 3) & 0x0F;
    let mant = abs & 0x07;
    if exp == 0 {
        sign * (mant as f32) * (1.0f32 / 512.0f32)
    } else {
        let scale = 2.0f32.powi(exp as i32 - 7);
        sign * scale * (1.0f32 + (mant as f32) / 8.0f32)
    }
}

/// Encode an `f32` value to OCP FP8 E4M3FN with IEEE round-to-nearest-even and
/// saturation at `±448.0` (matching SGLang / PyTorch `float8_e4m3fn` clamping).
pub fn encode_e4m3fn_f32(value: f32) -> u8 {
    if value.is_nan() {
        return 0x7F;
    }
    let clamped = value.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX);
    let bits = clamped.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_bits = bits & 0x7FFF_FFFF;
    let abs_val = f32::from_bits(abs_bits);
    // Normal threshold: 2^-6 = 0.015625 (0x3C80_0000).
    let payload = if abs_bits < 0x3C80_0000 {
        // Subnormals are integer multiples of 2^-9 = 1/512; adding 2^23 uses
        // hardware IEEE round-to-nearest-even and places 0..=8 in the low bits.
        let rounded_int = (abs_val * 512.0f32 + 8_388_608.0f32).to_bits() - 0x4B00_0000;
        rounded_int as u8
    } else {
        let lsb = (abs_bits >> 20) & 1;
        let rounded = abs_bits + 0x0007_FFFF + lsb;
        let shifted = (rounded >> 20).min(0x43E);
        (shifted - 0x3C0) as u8
    };
    sign | payload
}

/// Quantize a row-major `[rows, cols]` weight matrix into `[rows, cols]` OCP
/// E4M3FN bytes + `[ceil(rows/128), ceil(cols/128)]` FP32 `weight_scale_inv`.
#[cfg(test)]
pub(crate) fn quantize_block_weights_128x128(
    weights: &[f32],
    rows: usize,
    cols: usize,
) -> (Vec<u8>, Vec<f32>) {
    assert_eq!(weights.len(), rows * cols);
    let nb = rows.div_ceil(FP8_BLOCK_SIZE);
    let kb = cols.div_ceil(FP8_BLOCK_SIZE);
    let mut q = vec![0u8; rows * cols];
    let mut scales = vec![0.0f32; nb * kb];
    for r_blk in 0..nb {
        let r0 = r_blk * FP8_BLOCK_SIZE;
        let r1 = (r0 + FP8_BLOCK_SIZE).min(rows);
        for c_blk in 0..kb {
            let c0 = c_blk * FP8_BLOCK_SIZE;
            let c1 = (c0 + FP8_BLOCK_SIZE).min(cols);
            let mut amax = 0.0f32;
            for r in r0..r1 {
                for c in c0..c1 {
                    amax = amax.max(weights[r * cols + c].abs());
                }
            }
            let scale = amax.max(FP8_ACT_EPS) / FP8_E4M3_MAX;
            scales[r_blk * kb + c_blk] = scale;
            for r in r0..r1 {
                for c in c0..c1 {
                    let scaled = (weights[r * cols + c] / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX);
                    q[r * cols + c] = encode_e4m3fn_f32(scaled);
                }
            }
        }
    }
    (q, scales)
}

/// CPU reference for per-token-group `1x128` dynamic FP8 activation quantization.
#[cfg(test)]
pub(crate) fn quantize_activations_1x128_cpu(
    x: &[f32],
    rows: usize,
    cols: usize,
) -> (Vec<u8>, Vec<f32>) {
    assert_eq!(x.len(), rows * cols);
    let kb = cols.div_ceil(FP8_BLOCK_SIZE);
    let mut q = vec![0u8; rows * cols];
    let mut scales = vec![0.0f32; rows * kb];
    for r in 0..rows {
        for c_blk in 0..kb {
            let c0 = c_blk * FP8_BLOCK_SIZE;
            let c1 = (c0 + FP8_BLOCK_SIZE).min(cols);
            let mut amax = 0.0f32;
            for c in c0..c1 {
                amax = amax.max(x[r * cols + c].abs());
            }
            let scale = amax.max(FP8_ACT_EPS) / FP8_E4M3_MAX;
            scales[r * kb + c_blk] = scale;
            for c in c0..c1 {
                let scaled = (x[r * cols + c] / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX);
                q[r * cols + c] = encode_e4m3fn_f32(scaled);
            }
        }
    }
    (q, scales)
}

/// Independent FP64 CPU reference for block-scaled W8A8 FP8 matmul:
/// `out[m, n] = sum_{kb} (sum_{k in kb} decode(x_q[m,k]) * decode(w_q[n,k])) * x_s[m,kb] * w_s[n/128,kb]`.
#[cfg(test)]
pub(crate) fn block_fp8_matmul_cpu_ref(
    x_q: &[u8],
    x_scale: &[f32],
    w_q: &[u8],
    w_scale: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let kb = k.div_ceil(FP8_BLOCK_SIZE);
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let n_blk = c / FP8_BLOCK_SIZE;
            let mut acc = 0.0f64;
            for k_blk in 0..kb {
                let k0 = k_blk * FP8_BLOCK_SIZE;
                let k1 = (k0 + FP8_BLOCK_SIZE).min(k);
                let mut partial = 0.0f64;
                for kk in k0..k1 {
                    partial += decode_e4m3fn_f32(x_q[r * k + kk]) as f64
                        * decode_e4m3fn_f32(w_q[c * k + kk]) as f64;
                }
                acc += partial
                    * (x_scale[r * kb + k_blk] as f64)
                    * (w_scale[n_blk * kb + k_blk] as f64);
            }
            out[r * n + c] = acc as f32;
        }
    }
    out
}

/// Verified MTP checkpoint metadata contract (establishes W14's loading
/// interface without executing speculative decoding in W13).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen3_5MtpContract {
    pub num_hidden_layers: usize,
    pub total_tensors: usize,
    pub fp8_projections: usize,
    pub unquantized_projections: usize,
    pub scale_tensors: usize,
    pub per_expert_layout: bool,
}

/// Validate MTP tensor presence, dtypes, and block-scale shapes against
/// `config` (including `quantization_config.modules_to_not_convert`).
/// Returns `Ok(None)` when the checkpoint declares no MTP layers and contains
/// no `mtp.*` tensors.
pub fn inspect_mtp_contract(
    loader: &WeightLoader,
    config: &Qwen3_5Config,
) -> Result<Option<Qwen3_5MtpContract>> {
    let mtp_names: Vec<&str> = loader
        .tensor_names()
        .filter(|name| name.starts_with("mtp."))
        .collect();
    let expected_layers = config.text_config.mtp_num_hidden_layers.unwrap_or(0);
    if expected_layers == 0 && mtp_names.is_empty() {
        return Ok(None);
    }
    ensure!(
        expected_layers > 0 && !mtp_names.is_empty(),
        "MTP metadata mismatch: config declares {expected_layers} MTP layers, found {} mtp.* tensors",
        mtp_names.len()
    );

    let c = &config.text_config;
    let h = c.hidden_size;
    let quant = config.quantization_config.as_ref();
    let mut fp8_projections = 0usize;
    let mut unquantized_projections = 0usize;
    let mut scale_tensors = 0usize;

    // Validate shared MTP top-level tensors (`mtp.fc`, pre-FC norms, final norm).
    let check_unquantized = |name: &str, expected_shape: &[usize]| -> Result<()> {
        let (dtype, shape) = loader.tensor_metadata(name)?;
        ensure!(
            matches!(dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32),
            "MTP tensor {name:?}: expected unquantized float dtype, got {dtype:?}"
        );
        ensure!(
            shape == expected_shape,
            "MTP tensor {name:?}: expected shape {expected_shape:?}, got {shape:?}"
        );
        ensure!(
            !loader.contains(&format!("{name}_scale_inv")),
            "MTP unquantized tensor {name:?} unexpectedly has a scale_inv tensor"
        );
        Ok(())
    };

    check_unquantized("mtp.pre_fc_norm_embedding.weight", &[h])?;
    check_unquantized("mtp.pre_fc_norm_hidden.weight", &[h])?;
    check_unquantized("mtp.norm.weight", &[h])?;
    if let Some(q) = quant {
        ensure!(
            q.is_excluded("mtp.fc.weight"),
            "FP8 config must exclude mtp.fc"
        );
    }
    check_unquantized("mtp.fc.weight", &[h, 2 * h])?;
    unquantized_projections += 1;

    let mut per_expert_layout = false;
    for layer in 0..expected_layers {
        let p = format!("mtp.layers.{layer}");
        check_unquantized(&format!("{p}.input_layernorm.weight"), &[h])?;
        check_unquantized(&format!("{p}.post_attention_layernorm.weight"), &[h])?;
        check_unquantized(&format!("{p}.self_attn.q_norm.weight"), &[c.head_dim])?;
        check_unquantized(&format!("{p}.self_attn.k_norm.weight"), &[c.head_dim])?;
        check_unquantized(&format!("{p}.mlp.gate.weight"), &[c.num_experts, h])?;
        check_unquantized(&format!("{p}.mlp.shared_expert_gate.weight"), &[1, h])?;
        unquantized_projections += 2;

        let mut check_proj = |name: &str, expected_shape: [usize; 2]| -> Result<()> {
            let (dtype, shape) = loader.tensor_metadata(name)?;
            ensure!(
                shape == expected_shape,
                "MTP tensor {name:?}: expected shape {expected_shape:?}, got {shape:?}"
            );
            let expect_fp8 = quant.is_some_and(|q| !q.is_excluded(name));
            let scale_name = format!("{name}_scale_inv");
            if expect_fp8 {
                ensure!(
                    dtype == Dtype::F8_E4M3,
                    "MTP quantized tensor {name:?}: expected F8_E4M3, got {dtype:?}"
                );
                let (s_dtype, s_shape) = loader.tensor_metadata(&scale_name)?;
                ensure!(
                    matches!(s_dtype, Dtype::F32 | Dtype::BF16),
                    "MTP scale {scale_name:?}: expected F32/BF16, got {s_dtype:?}"
                );
                let want_scale = [
                    expected_shape[0].div_ceil(FP8_BLOCK_SIZE),
                    expected_shape[1].div_ceil(FP8_BLOCK_SIZE),
                ];
                ensure!(
                    s_shape == want_scale,
                    "MTP scale {scale_name:?}: expected shape {want_scale:?}, got {s_shape:?}"
                );
                fp8_projections += 1;
                scale_tensors += 1;
            } else {
                ensure!(
                    matches!(dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32),
                    "MTP unquantized tensor {name:?}: expected float dtype, got {dtype:?}"
                );
                ensure!(
                    !loader.contains(&scale_name),
                    "MTP unquantized tensor {name:?} unexpectedly has {scale_name:?}"
                );
                unquantized_projections += 1;
            }
            Ok(())
        };

        check_proj(
            &format!("{p}.self_attn.q_proj.weight"),
            [c.num_attention_heads * 2 * c.head_dim, h],
        )?;
        check_proj(
            &format!("{p}.self_attn.k_proj.weight"),
            [c.num_key_value_heads * c.head_dim, h],
        )?;
        check_proj(
            &format!("{p}.self_attn.v_proj.weight"),
            [c.num_key_value_heads * c.head_dim, h],
        )?;
        check_proj(
            &format!("{p}.self_attn.o_proj.weight"),
            [h, c.num_attention_heads * c.head_dim],
        )?;
        check_proj(
            &format!("{p}.mlp.shared_expert.gate_proj.weight"),
            [c.shared_expert_intermediate_size, h],
        )?;
        check_proj(
            &format!("{p}.mlp.shared_expert.up_proj.weight"),
            [c.shared_expert_intermediate_size, h],
        )?;
        check_proj(
            &format!("{p}.mlp.shared_expert.down_proj.weight"),
            [h, c.shared_expert_intermediate_size],
        )?;

        let per_expert_probe = format!("{p}.mlp.experts.0.gate_proj.weight");
        if loader.contains(&per_expert_probe) {
            per_expert_layout = true;
            for e in 0..c.num_experts {
                check_proj(
                    &format!("{p}.mlp.experts.{e}.gate_proj.weight"),
                    [c.moe_intermediate_size, h],
                )?;
                check_proj(
                    &format!("{p}.mlp.experts.{e}.up_proj.weight"),
                    [c.moe_intermediate_size, h],
                )?;
                check_proj(
                    &format!("{p}.mlp.experts.{e}.down_proj.weight"),
                    [h, c.moe_intermediate_size],
                )?;
            }
        } else {
            // Fused 3D expert layout fallback (e.g. BF16 checkpoints).
            let gu_name = format!("{p}.mlp.experts.gate_up_proj");
            let down_name = format!("{p}.mlp.experts.down_proj");
            let (gu_dtype, gu_shape) = loader.tensor_metadata(&gu_name)?;
            let (dn_dtype, dn_shape) = loader.tensor_metadata(&down_name)?;
            ensure!(
                gu_shape == [c.num_experts, 2 * c.moe_intermediate_size, h]
                    && dn_shape == [c.num_experts, h, c.moe_intermediate_size],
                "unexpected fused MTP expert shapes: {gu_shape:?}, {dn_shape:?}"
            );
            if quant.is_some() {
                ensure!(
                    gu_dtype == Dtype::F8_E4M3 && dn_dtype == Dtype::F8_E4M3,
                    "expected FP8 fused MTP experts, got {gu_dtype:?}, {dn_dtype:?}"
                );
                fp8_projections += 2;
                scale_tensors += 2;
            } else {
                unquantized_projections += 2;
            }
        }
    }

    Ok(Some(Qwen3_5MtpContract {
        num_hidden_layers: expected_layers,
        total_tensors: mtp_names.len(),
        fp8_projections,
        unquantized_projections,
        scale_tensors,
        per_expert_layout,
    }))
}

pub(super) use ops::*;

#[cutile::module]
mod ops {
    use cutile::core::*;

    const BLOCK_SIZE: i32 = 128;
    const EXPERT_OUTPUT_COLUMNS: i32 = 32;
    const EXPERT_REDUCTION_COLUMNS: i32 = 64;
    const VECTOR_COLUMNS: i32 = 4;

    /// Bit-exact OCP E4M3FN (`u8`) -> `bf16` decode using only `Feature::Baseline`
    /// (`sm_80+`, including RTX 4090 `sm_89`) integer/float/bitcast ops.
    /// Every finite E4M3FN value is representable with zero rounding loss in `bf16`.
    fn decode_e4m3fn_to_bf16<const M: i32, const N: i32>(
        raw: Tile<u8, { [M, N] }>,
    ) -> Tile<bf16, { [M, N] }> {
        let wide: Tile<u32, { [M, N] }> = exti(raw);
        let sign_mask: Tile<u32, { [M, N] }> = constant(0x0080u32, shape![M, N]);
        let abs_mask: Tile<u32, { [M, N] }> = constant(0x007Fu32, shape![M, N]);
        let exp_mask: Tile<u32, { [M, N] }> = constant(0x0078u32, shape![M, N]);
        let mant_mask: Tile<u32, { [M, N] }> = constant(0x0007u32, shape![M, N]);
        let shift8: Tile<u32, { [M, N] }> = constant(8u32, shape![M, N]);
        let shift4: Tile<u32, { [M, N] }> = constant(4u32, shape![M, N]);
        let bias_add: Tile<u32, { [M, N] }> = constant(0x3C00u32, shape![M, N]); // 120 << 7
        let zero32: Tile<u32, { [M, N] }> = constant(0u32, shape![M, N]);
        let nan_abs: Tile<u32, { [M, N] }> = constant(0x007Fu32, shape![M, N]);
        let bf16_nan: Tile<u32, { [M, N] }> = constant(0x7FC0u32, shape![M, N]);

        let sign_bf16 = shli(andi(wide, sign_mask), shift8, overflow::NoUnsignedWrap);
        let abs = andi(wide, abs_mask);
        let normal_bits = ori(
            shli(abs, shift4, overflow::NoUnsignedWrap) + bias_add,
            sign_bf16,
        );

        let mant_u32 = andi(abs, mant_mask);
        let sub_scale: Tile<f32, { [M, N] }> = constant(0.001953125f32, shape![M, N]); // 2^-9 = 1/512
        let sub_f32: Tile<f32, { [M, N] }> = itof(mant_u32, rounding::NearestEven) * sub_scale;
        let sub_bf16: Tile<bf16, { [M, N] }> = ftof(sub_f32, rounding::NearestEven);
        let sub_u16: Tile<u16, { [M, N] }> = bitcast(sub_bf16);
        let sub_u32: Tile<u32, { [M, N] }> = exti(sub_u16);
        let sub_bits = ori(sub_u32, sign_bf16);

        let nan_bits = ori(bf16_nan, sign_bf16);
        let is_sub = eq_tile(andi(abs, exp_mask), zero32);
        let is_nan = eq_tile(abs, nan_abs);
        let bits_u32 = select(is_nan, nan_bits, select(is_sub, sub_bits, normal_bits));
        let bits_u16: Tile<u16, { [M, N] }> = trunci(bits_u32, overflow::NoUnsignedWrap);
        bitcast(bits_u16)
    }

    /// Encode `f32` values (finite, clamped to `[-448, 448]`) to OCP E4M3FN (`u8`)
    /// with IEEE round-to-nearest-even using only `Feature::Baseline` ops.
    fn encode_f32_to_e4m3fn<const M: i32, const N: i32>(
        value: Tile<f32, { [M, N] }>,
    ) -> Tile<u8, { [M, N] }> {
        let max_v: Tile<f32, { [M, N] }> = constant(448.0f32, shape![M, N]);
        let min_v: Tile<f32, { [M, N] }> = constant(-448.0f32, shape![M, N]);
        let clamped = min_tile(max_tile(value, min_v), max_v);

        let bits: Tile<u32, { [M, N] }> = bitcast(clamped);
        let shift24: Tile<u32, { [M, N] }> = constant(24u32, shape![M, N]);
        let sign_mask8: Tile<u32, { [M, N] }> = constant(0x80u32, shape![M, N]);
        let abs_mask32: Tile<u32, { [M, N] }> = constant(0x7FFF_FFFFu32, shape![M, N]);
        let normal_thresh: Tile<u32, { [M, N] }> = constant(0x3C80_0000u32, shape![M, N]);

        let sign_u32 = andi(shri(bits, shift24), sign_mask8);
        let abs_bits = andi(bits, abs_mask32);
        let abs_val: Tile<f32, { [M, N] }> = bitcast(abs_bits);

        // Subnormal / zero path: exact IEEE RNE via magic 2^23 addition.
        let sub_scale: Tile<f32, { [M, N] }> = constant(512.0f32, shape![M, N]);
        let magic_f32: Tile<f32, { [M, N] }> = constant(8_388_608.0f32, shape![M, N]);
        let magic_bits: Tile<u32, { [M, N] }> = constant(0x4B00_0000u32, shape![M, N]);
        let sub_rounded: Tile<u32, { [M, N] }> = bitcast(abs_val * sub_scale + magic_f32);
        let sub_payload = sub_rounded - magic_bits;

        // Normal path: exact IEEE RNE into bit 20, clamped to max finite 0x43E (448.0).
        let shift20: Tile<u32, { [M, N] }> = constant(20u32, shape![M, N]);
        let one32: Tile<u32, { [M, N] }> = constant(1u32, shape![M, N]);
        let half_minus_1: Tile<u32, { [M, N] }> = constant(0x0007_FFFFu32, shape![M, N]);
        let max_shifted: Tile<u32, { [M, N] }> = constant(0x43Eu32, shape![M, N]);
        let bias_shifted: Tile<u32, { [M, N] }> = constant(0x3C0u32, shape![M, N]);

        let lsb = andi(shri(abs_bits, shift20), one32);
        let rounded = abs_bits + half_minus_1 + lsb;
        let shifted = min_tile(shri(rounded, shift20), max_shifted);
        let normal_payload = shifted - bias_shifted;

        let is_sub = lt_tile(abs_bits, normal_thresh);
        let payload = select(is_sub, sub_payload, normal_payload);
        let packed = ori(sign_u32, payload);
        trunci(packed, overflow::NoUnsignedWrap)
    }

    #[cutile::entry()]
    pub(super) fn decode_e4m3fn_table(
        out: &mut Tensor<bf16, { [1, 256] }>,
        input: &Tensor<u8, { [1, 256] }>,
    ) {
        let raw = input.partition(shape![1, 256]).load([0, 0]);
        out.store(decode_e4m3fn_to_bf16::<1, 256>(raw));
    }

    #[cutile::entry()]
    pub(super) fn encode_e4m3fn_batch(
        out: &mut Tensor<u8, { [1, 256] }>,
        input: &Tensor<f32, { [-1, 256] }>,
    ) {
        let p = get_tile_block_id();
        let vals = input.partition(shape![1, 256]).load([p.0, 0]);
        out.store(encode_f32_to_e4m3fn::<1, 256>(vals));
    }

    /// Dynamic per-token-group `1x128` FP8 activation quantization.
    /// Out-of-bounds K tail lanes are zero-padded by `partition().load()` and
    /// masked out on `out_q.store(...)`.
    #[cutile::entry()]
    pub(super) fn quantize_act_fp8_1x128<T: ElementType>(
        out_q: &mut Tensor<u8, { [1, BLOCK_SIZE] }>,
        out_scale: &mut Tensor<f32, { [1, 1] }>,
        x: &Tensor<T, { [-1, -1] }>,
    ) {
        let p = get_tile_block_id();
        let vals: Tile<f32, { [1, BLOCK_SIZE] }> =
            convert_tile(x.partition(shape![1, BLOCK_SIZE]).load([p.0, p.1]));
        let amax: Tile<f32, { [1] }> = reduce_max(absf(vals), 1);
        let eps: Tile<f32, { [1, 1] }> = constant(1e-10f32, shape![1, 1]);
        let fp8_max: Tile<f32, { [1, 1] }> = constant(448.0f32, shape![1, 1]);
        let scale: Tile<f32, { [1, 1] }> = max_tile(amax.reshape(shape![1, 1]), eps) / fp8_max;
        let scaled = vals / scale.broadcast(shape![1, BLOCK_SIZE]);
        let q = encode_f32_to_e4m3fn::<1, BLOCK_SIZE>(scaled);
        out_q.store(q);
        out_scale.store(scale);
    }

    /// Scale-aware `128x128` block-FP8 GEMM with per-token-group `1x128` dynamic
    /// activation scales. Supports arbitrary `M`, `N`, `K` including non-128 tails.
    ///
    /// `BN` must divide `128` (e.g. `64`) and `BK = 64` (2 sub-tiles per 128-K block).
    #[cutile::entry(optimization_hints = (sm_120 = (occupancy = 2,),))]
    pub(super) fn linear_fp8_block<
        O: ElementType,
        const K: i32,
        const BM: i32,
        const BN: i32,
        const BK: i32,
    >(
        out: &mut Tensor<O, { [BM, BN] }>,
        x_q: &Tensor<u8, { [-1, K] }>,
        x_scale: &Tensor<f32, { [-1, -1] }>,
        w_q: &Tensor<u8, { [-1, K] }>,
        w_scale: &Tensor<f32, { [-1, -1] }>,
    ) {
        let pid = get_tile_block_id();
        let k_blocks: i32 = (K + BLOCK_SIZE - 1) / BLOCK_SIZE;
        let total_k_tiles: i32 = (K + BK - 1) / BK;
        let sub_tiles: i32 = BLOCK_SIZE / BK;
        let n_scale_idx: i32 = (pid.1 * BN) / BLOCK_SIZE;
        let mut acc: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);

        for kb in 0..k_blocks {
            let mut partial: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
            let tile_start: i32 = kb * sub_tiles;
            let tile_end: i32 = if tile_start + sub_tiles < total_k_tiles {
                tile_start + sub_tiles
            } else {
                total_k_tiles
            };
            for k_tile in tile_start..tile_end {
                let x_raw = x_q.partition(shape![BM, BK]).load([pid.0, k_tile]);
                let w_raw = w_q.partition(shape![BN, BK]).load([pid.1, k_tile]);
                let x_bf = decode_e4m3fn_to_bf16::<BM, BK>(x_raw);
                let w_bf = decode_e4m3fn_to_bf16::<BN, BK>(w_raw);
                partial = mma(x_bf, w_bf.transpose(), partial);
            }
            let xs: Tile<f32, { [BM, 1] }> = x_scale.partition(shape![BM, 1]).load([pid.0, kb]);
            let ws: Tile<f32, { [1, 1] }> = w_scale.partition(shape![1, 1]).load([n_scale_idx, kb]);
            acc = acc + partial * xs.broadcast(shape![BM, BN]) * ws.broadcast(shape![BM, BN]);
        }

        let result: Tile<O, { [BM, BN] }> = convert_tile(acc);
        out.store(result);
    }

    /// Block-scaled FP8 routed MoE expert GEMM (whole-expert local rank).
    #[cutile::entry(optimization_hints = (sm_120 = (occupancy = 2,),))]
    pub(super) unsafe fn expert_mma_fp8_block<
        T: ElementType,
        const K: i32,
        const N: i32,
        const TOP: i32,
    >(
        out: &mut Tensor<T, { [1, EXPERT_OUTPUT_COLUMNS] }>,
        x_q: &Tensor<u8, { [-1, K] }>,
        x_scale: &Tensor<f32, { [-1, -1] }>,
        w_q: &Tensor<u8, { [-1, K] }>,
        w_scale: &Tensor<f32, { [-1, -1] }>,
        ids: &Tensor<i32, { [-1, TOP] }>,
        input_repeat: i32,
    ) {
        expert_mma_fp8_block_impl::<T, K, N, TOP, false>(
            out,
            x_q,
            x_scale,
            w_q,
            w_scale,
            ids,
            input_repeat,
            0,
        );
    }

    #[cutile::entry(optimization_hints = (sm_120 = (occupancy = 2,),))]
    pub(super) unsafe fn expert_mma_fp8_block_partition<
        T: ElementType,
        const K: i32,
        const N: i32,
        const TOP: i32,
    >(
        out: &mut Tensor<T, { [1, EXPERT_OUTPUT_COLUMNS] }>,
        x_q: &Tensor<u8, { [-1, K] }>,
        x_scale: &Tensor<f32, { [-1, -1] }>,
        w_q: &Tensor<u8, { [-1, K] }>,
        w_scale: &Tensor<f32, { [-1, -1] }>,
        ids: &Tensor<i32, { [-1, TOP] }>,
        input_repeat: i32,
        first_expert: i32,
    ) {
        expert_mma_fp8_block_impl::<T, K, N, TOP, true>(
            out,
            x_q,
            x_scale,
            w_q,
            w_scale,
            ids,
            input_repeat,
            first_expert,
        );
    }

    unsafe fn expert_mma_fp8_block_impl<
        T: ElementType,
        const K: i32,
        const N: i32,
        const TOP: i32,
        const PARTITIONED: bool,
    >(
        out: &mut Tensor<T, { [1, EXPERT_OUTPUT_COLUMNS] }>,
        x_q: &Tensor<u8, { [-1, K] }>,
        x_scale: &Tensor<f32, { [-1, -1] }>,
        w_q: &Tensor<u8, { [-1, K] }>,
        w_scale: &Tensor<f32, { [-1, -1] }>,
        ids: &Tensor<i32, { [-1, TOP] }>,
        input_repeat: i32,
        first_expert: i32,
    ) {
        let pid = get_tile_block_id();
        let source = pointer_to_tile(ids.as_ptr()).offset(pid.0);
        let (id, _token): (Tile<i32, { [] }>, Token) = load_ptr_tko(
            source,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            None,
            Latency::<1>,
        );
        let id: i32 = tile_to_scalar(id);
        let id = id - first_expert;
        if PARTITIONED == false || (id >= 0 && id < w_q.shape()[0] / N) {
            let row = pid.0 / input_repeat;
            let columns_per_expert: i32 = N / EXPERT_OUTPUT_COLUMNS;
            let column = id * columns_per_expert + pid.1;
            let n_blocks_per_expert: i32 = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
            let scale_row = id * n_blocks_per_expert + (pid.1 * EXPERT_OUTPUT_COLUMNS) / BLOCK_SIZE;
            let k_blocks: i32 = (K + BLOCK_SIZE - 1) / BLOCK_SIZE;
            let total_k_tiles: i32 = (K + EXPERT_REDUCTION_COLUMNS - 1) / EXPERT_REDUCTION_COLUMNS;
            let sub_tiles: i32 = BLOCK_SIZE / EXPERT_REDUCTION_COLUMNS;

            let mut acc: Tile<f32, { [16, EXPERT_OUTPUT_COLUMNS] }> =
                constant(0.0f32, shape![16, EXPERT_OUTPUT_COLUMNS]);
            for kb in 0..k_blocks {
                let mut partial: Tile<f32, { [16, EXPERT_OUTPUT_COLUMNS] }> =
                    constant(0.0f32, shape![16, EXPERT_OUTPUT_COLUMNS]);
                let tile_start: i32 = kb * sub_tiles;
                let tile_end: i32 = if tile_start + sub_tiles < total_k_tiles {
                    tile_start + sub_tiles
                } else {
                    total_k_tiles
                };
                for k_tile in tile_start..tile_end {
                    let x_raw = x_q
                        .partition(shape![1, EXPERT_REDUCTION_COLUMNS])
                        .load([row, k_tile]);
                    let w_raw = w_q
                        .partition(shape![EXPERT_OUTPUT_COLUMNS, EXPERT_REDUCTION_COLUMNS])
                        .load([column, k_tile]);
                    let x_bf = decode_e4m3fn_to_bf16::<1, EXPERT_REDUCTION_COLUMNS>(x_raw)
                        .broadcast(shape![16, EXPERT_REDUCTION_COLUMNS]);
                    let w_bf = decode_e4m3fn_to_bf16::<
                        EXPERT_OUTPUT_COLUMNS,
                        EXPERT_REDUCTION_COLUMNS,
                    >(w_raw);
                    partial = mma(x_bf, w_bf.transpose(), partial);
                }
                let xs: Tile<f32, { [1, 1] }> = x_scale.partition(shape![1, 1]).load([row, kb]);
                let ws: Tile<f32, { [1, 1] }> =
                    w_scale.partition(shape![1, 1]).load([scale_row, kb]);
                acc = acc
                    + partial
                        * xs.broadcast(shape![16, EXPERT_OUTPUT_COLUMNS])
                        * ws.broadcast(shape![16, EXPERT_OUTPUT_COLUMNS]);
            }
            let zero: Tile<i32, { [] }> = constant(0i32, shape![]);
            let result: Tile<f32, { [1, EXPERT_OUTPUT_COLUMNS] }> = extract(acc, [zero, zero]);
            let result: Tile<T, { [1, EXPERT_OUTPUT_COLUMNS] }> = convert_tile(result);
            out.store(result);
        } else {
            let zero: Tile<f32, { [1, EXPERT_OUTPUT_COLUMNS] }> =
                constant(0.0f32, shape![1, EXPERT_OUTPUT_COLUMNS]);
            let zero: Tile<T, { [1, EXPERT_OUTPUT_COLUMNS] }> = convert_tile(zero);
            out.store(zero);
        }
    }

    /// Narrow-M (single token row) block-scaled FP8 GEMV. Each block owns
    /// `VN` output columns and walks the K blocks with independent FMA
    /// reductions instead of a dependent MMA chain, launching `N/VN` blocks
    /// so small-N projections still fill the GPU at decode batch size 1.
    /// Block-scale semantics match `linear_fp8_block`: FP32 partial sums per
    /// 128-K block, scaled, then accumulated in FP32.
    #[cutile::entry(optimization_hints = (sm_120 = (occupancy = 2,),))]
    pub(super) fn linear_fp8_vector<O: ElementType, const K: i32, const VN: i32>(
        out: &mut Tensor<O, { [1, VN] }>,
        x_q: &Tensor<u8, { [-1, K] }>,
        x_scale: &Tensor<f32, { [-1, -1] }>,
        w_q: &Tensor<u8, { [-1, K] }>,
        w_scale: &Tensor<f32, { [-1, -1] }>,
    ) {
        let p = get_tile_block_id();
        let k_blocks: i32 = (K + BLOCK_SIZE - 1) / BLOCK_SIZE;
        let n_scale_idx: i32 = (p.1 * VN) / BLOCK_SIZE;
        let mut acc: Tile<f32, { [1, VN] }> = constant(0.0f32, shape![1, VN]);
        for kb in 0..k_blocks {
            let x_raw = x_q.partition(shape![1, BLOCK_SIZE]).load([0, kb]);
            let w_raw = w_q.partition(shape![VN, BLOCK_SIZE]).load([p.1, kb]);
            let x_f: Tile<f32, { [1, BLOCK_SIZE] }> =
                convert_tile(decode_e4m3fn_to_bf16::<1, BLOCK_SIZE>(x_raw));
            let w_f: Tile<f32, { [VN, BLOCK_SIZE] }> =
                convert_tile(decode_e4m3fn_to_bf16::<VN, BLOCK_SIZE>(w_raw));
            let product = w_f * x_f.broadcast(shape![VN, BLOCK_SIZE]);
            let partial: Tile<f32, { [VN] }> = reduce_sum(product, 1);
            let partial: Tile<f32, { [1, VN] }> = partial.reshape(shape![1, VN]);
            let xs: Tile<f32, { [1, 1] }> = x_scale.partition(shape![1, 1]).load([0, kb]);
            let ws: Tile<f32, { [1, 1] }> = w_scale.partition(shape![1, 1]).load([n_scale_idx, kb]);
            acc = acc + partial * xs.broadcast(shape![1, VN]) * ws.broadcast(shape![1, VN]);
        }
        let result: Tile<O, { [1, VN] }> = convert_tile(acc);
        out.store(result);
    }

    /// Narrow-M routed-expert FP8 GEMV: one block per (slot, VN columns).
    /// Slot-to-(token row, expert) mapping matches `expert_mma_fp8_block`.
    #[cutile::entry(optimization_hints = (sm_120 = (occupancy = 2,),))]
    pub(super) unsafe fn expert_fp8_vector<
        T: ElementType,
        const K: i32,
        const N: i32,
        const TOP: i32,
        const VN: i32,
    >(
        out: &mut Tensor<T, { [1, VN] }>,
        x_q: &Tensor<u8, { [-1, K] }>,
        x_scale: &Tensor<f32, { [-1, -1] }>,
        w_q: &Tensor<u8, { [-1, K] }>,
        w_scale: &Tensor<f32, { [-1, -1] }>,
        ids: &Tensor<i32, { [-1, TOP] }>,
        input_repeat: i32,
    ) {
        expert_fp8_vector_impl::<T, K, N, TOP, VN, false>(
            out,
            x_q,
            x_scale,
            w_q,
            w_scale,
            ids,
            input_repeat,
            0,
        );
    }

    #[cutile::entry(optimization_hints = (sm_120 = (occupancy = 2,),))]
    pub(super) unsafe fn expert_fp8_vector_partition<
        T: ElementType,
        const K: i32,
        const N: i32,
        const TOP: i32,
        const VN: i32,
    >(
        out: &mut Tensor<T, { [1, VN] }>,
        x_q: &Tensor<u8, { [-1, K] }>,
        x_scale: &Tensor<f32, { [-1, -1] }>,
        w_q: &Tensor<u8, { [-1, K] }>,
        w_scale: &Tensor<f32, { [-1, -1] }>,
        ids: &Tensor<i32, { [-1, TOP] }>,
        input_repeat: i32,
        first_expert: i32,
    ) {
        expert_fp8_vector_impl::<T, K, N, TOP, VN, true>(
            out,
            x_q,
            x_scale,
            w_q,
            w_scale,
            ids,
            input_repeat,
            first_expert,
        );
    }

    unsafe fn expert_fp8_vector_impl<
        T: ElementType,
        const K: i32,
        const N: i32,
        const TOP: i32,
        const VN: i32,
        const PARTITIONED: bool,
    >(
        out: &mut Tensor<T, { [1, VN] }>,
        x_q: &Tensor<u8, { [-1, K] }>,
        x_scale: &Tensor<f32, { [-1, -1] }>,
        w_q: &Tensor<u8, { [-1, K] }>,
        w_scale: &Tensor<f32, { [-1, -1] }>,
        ids: &Tensor<i32, { [-1, TOP] }>,
        input_repeat: i32,
        first_expert: i32,
    ) {
        let pid = get_tile_block_id();
        let source = pointer_to_tile(ids.as_ptr()).offset(pid.0);
        let (id, _token): (Tile<i32, { [] }>, Token) = load_ptr_tko(
            source,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            None,
            Latency::<1>,
        );
        let id: i32 = tile_to_scalar(id);
        let id = id - first_expert;
        if PARTITIONED == false || (id >= 0 && id < w_q.shape()[0] / N) {
            let row = pid.0 / input_repeat;
            let column = id * (N / VN) + pid.1;
            let n_blocks_per_expert: i32 = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
            let scale_row = id * n_blocks_per_expert + (pid.1 * VN) / BLOCK_SIZE;
            let k_blocks: i32 = (K + BLOCK_SIZE - 1) / BLOCK_SIZE;
            let mut acc: Tile<f32, { [1, VN] }> = constant(0.0f32, shape![1, VN]);
            for kb in 0..k_blocks {
                let x_raw = x_q.partition(shape![1, BLOCK_SIZE]).load([row, kb]);
                let w_raw = w_q.partition(shape![VN, BLOCK_SIZE]).load([column, kb]);
                let x_f: Tile<f32, { [1, BLOCK_SIZE] }> =
                    convert_tile(decode_e4m3fn_to_bf16::<1, BLOCK_SIZE>(x_raw));
                let w_f: Tile<f32, { [VN, BLOCK_SIZE] }> =
                    convert_tile(decode_e4m3fn_to_bf16::<VN, BLOCK_SIZE>(w_raw));
                let product = w_f * x_f.broadcast(shape![VN, BLOCK_SIZE]);
                let partial: Tile<f32, { [VN] }> = reduce_sum(product, 1);
                let partial: Tile<f32, { [1, VN] }> = partial.reshape(shape![1, VN]);
                let xs: Tile<f32, { [1, 1] }> = x_scale.partition(shape![1, 1]).load([row, kb]);
                let ws: Tile<f32, { [1, 1] }> =
                    w_scale.partition(shape![1, 1]).load([scale_row, kb]);
                acc = acc + partial * xs.broadcast(shape![1, VN]) * ws.broadcast(shape![1, VN]);
            }
            let result: Tile<T, { [1, VN] }> = convert_tile(acc);
            out.store(result);
        } else {
            let zero: Tile<f32, { [1, VN] }> = constant(0.0f32, shape![1, VN]);
            let zero: Tile<T, { [1, VN] }> = convert_tile(zero);
            out.store(zero);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use anyhow::Result;
    use cuda_async::device_operation::DeviceOp;
    use cutile::{
        api,
        core::bf16,
        tensor::{PartitionMut, Reshape, ToHostVec},
        tile_kernel::TileKernel,
    };

    use super::*;

    #[tokio::test]
    async fn gpu_e4m3fn_decode_and_encode_match_cpu_reference_exhaustively() -> Result<()> {
        let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
        let policy = cuda_async::device_context::global_policy(0)?;

        // 1. Exhaustive 256-entry GPU decode check against OCP E4M3FN reference.
        let all_bytes: Vec<u8> = (0u8..=255u8).collect();
        let in_u8 = api::copy_host_vec_to_device(&Arc::new(all_bytes.clone()))
            .schedule(&policy)?
            .await?
            .reshape(&[1, 256])?;
        let mut out_bf = api::zeros::<bf16>(&[1, 256]).schedule(&policy)?.await?;
        ops::decode_e4m3fn_table((&mut out_bf).partition([1, 256]), &in_u8)
            .schedule(&policy)?
            .await?;
        let got_bf = out_bf.to_host_vec().schedule(&policy)?.await?;
        for b in 0u8..=255u8 {
            let expected = decode_e4m3fn_f32(b);
            let actual = got_bf[b as usize].to_f32();
            if expected.is_nan() {
                assert!(
                    actual.is_nan(),
                    "byte 0x{b:02X}: expected NaN, got {actual}"
                );
            } else {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "byte 0x{b:02X}: expected {expected} (0x{:08X}), got {actual} (0x{:08X})",
                    expected.to_bits(),
                    actual.to_bits()
                );
            }
        }

        // 2. Comprehensive GPU encode check (normals, subnormals, halfway RNE ties,
        //    clamping above +-448, zeros, negatives).
        let mut samples = Vec::with_capacity(512);
        // All 256 exact E4M3FN values (replacing NaN with 0.0) should round-trip identically.
        for b in 0u8..=255u8 {
            let v = decode_e4m3fn_f32(b);
            samples.push(if v.is_nan() { 0.0f32 } else { v });
        }
        // Edge cases: subnormal ties (0.5/512, 1.5/512, ..., 7.5/512), normal ties, clamping.
        let edges = [
            0.0,
            -0.0,
            0.5 / 512.0,
            1.5 / 512.0,
            2.5 / 512.0,
            3.5 / 512.0,
            7.5 / 512.0,
            -0.5 / 512.0,
            -1.5 / 512.0,
            -7.5 / 512.0,
            1.0 + 1.0 / 16.0,
            1.0 + 3.0 / 16.0,
            1.0 + 5.0 / 16.0,
            447.99,
            448.0,
            448.1,
            1000.0,
            -447.99,
            -448.0,
            -1000.0,
            1e-9,
            -1e-9,
        ];
        samples.extend_from_slice(&edges);
        while samples.len() < 512 {
            let idx = samples.len() as f32;
            samples.push(((idx * 0.37).sin()) * 500.0);
        }
        let in_f32 = api::copy_host_vec_to_device(&Arc::new(samples.clone()))
            .schedule(&policy)?
            .await?
            .reshape(&[2, 256])?;
        let mut out_q = api::zeros::<u8>(&[2, 256]).schedule(&policy)?.await?;
        ops::encode_e4m3fn_batch((&mut out_q).partition([1, 256]), &in_f32)
            .schedule(&policy)?
            .await?;
        let got_q = out_q.to_host_vec().schedule(&policy)?.await?;
        for (idx, &v) in samples.iter().enumerate() {
            let expected = encode_e4m3fn_f32(v);
            assert_eq!(
                got_q[idx], expected,
                "encode mismatch at idx={idx}, val={v}: expected 0x{expected:02X}, got 0x{:02X}",
                got_q[idx]
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn gpu_quantize_and_block_fp8_gemm_handle_aligned_and_tail_shapes() -> Result<()> {
        let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
        let policy = cuda_async::device_context::global_policy(0)?;

        // Cover both 128-aligned and non-128-multiple tail K/N shapes, plus BF16 input/output with M=23!
        for &(m, n, k) in &[
            (1usize, 128usize, 256usize),
            (5, 192, 130),
            (23, 256, 128),
            (17, 256, 384),
        ] {
            let x_f32: Vec<f32> = (0..m * k)
                .map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.05)
                .collect();
            let w_f32: Vec<f32> = (0..n * k)
                .map(|i| (((i * 31 + 7) % 89) as f32 - 44.0) * 0.04)
                .collect();

            // 1. Dynamic 1x128 activation quantization GPU vs CPU reference (both f32 and bf16 inputs!).
            let (exp_xq, exp_xs) = quantize_activations_1x128_cpu(&x_f32, m, k);
            let x_dev = api::copy_host_vec_to_device(&Arc::new(x_f32.clone()))
                .schedule(&policy)?
                .await?
                .reshape(&[m, k])?;
            let kb = k.div_ceil(FP8_BLOCK_SIZE);
            let mut xq_dev = api::zeros::<u8>(&[m, k]).schedule(&policy)?.await?;
            let mut xs_dev = api::zeros::<f32>(&[m, kb]).schedule(&policy)?.await?;
            ops::quantize_act_fp8_1x128(
                (&mut xq_dev).partition([1, FP8_BLOCK_SIZE]),
                (&mut xs_dev).partition([1, 1]),
                &x_dev,
            )
            .generics(vec!["f32".into()])
            .schedule(&policy)?
            .await?;
            let xq_dev = Arc::new(xq_dev);
            let xs_dev = Arc::new(xs_dev);
            let got_xq = api::copy_device_to_host_vec(&xq_dev)
                .schedule(&policy)?
                .await?;
            let got_xs = api::copy_device_to_host_vec(&xs_dev)
                .schedule(&policy)?
                .await?;
            assert_eq!(got_xq, exp_xq, "act quant bytes mismatch for ({m},{n},{k})");
            for (i, (&g, &e)) in got_xs.iter().zip(&exp_xs).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-6 * e.abs().max(1.0),
                    "act scale mismatch at {i} for ({m},{n},{k}): got {g}, exp {e}"
                );
            }

            // Also verify bf16 input -> quantize_act_fp8_1x128<bf16> -> linear_fp8_block<bf16>!
            let x_bf16: Vec<bf16> = x_f32.iter().map(|&v| bf16::from_f32(v)).collect();
            let x_bf16_f32: Vec<f32> = x_bf16.iter().map(|v| v.to_f32()).collect();
            let (exp_xq_bf, exp_xs_bf) = quantize_activations_1x128_cpu(&x_bf16_f32, m, k);
            let x_bf_dev = api::copy_host_vec_to_device(&Arc::new(x_bf16))
                .schedule(&policy)?
                .await?
                .reshape(&[m, k])?;
            let mut xq_bf_dev = api::zeros::<u8>(&[m, k]).schedule(&policy)?.await?;
            let mut xs_bf_dev = api::zeros::<f32>(&[m, kb]).schedule(&policy)?.await?;
            ops::quantize_act_fp8_1x128(
                (&mut xq_bf_dev).partition([1, FP8_BLOCK_SIZE]),
                (&mut xs_bf_dev).partition([1, 1]),
                &x_bf_dev,
            )
            .generics(vec!["bf16".into()])
            .schedule(&policy)?
            .await?;
            let xq_bf_dev = Arc::new(xq_bf_dev);
            let xs_bf_dev = Arc::new(xs_bf_dev);
            let got_xq_bf = api::copy_device_to_host_vec(&xq_bf_dev)
                .schedule(&policy)?
                .await?;
            let got_xs_bf = api::copy_device_to_host_vec(&xs_bf_dev)
                .schedule(&policy)?
                .await?;
            assert_eq!(
                got_xq_bf, exp_xq_bf,
                "bf16 act quant bytes mismatch for ({m},{n},{k})"
            );
            for (i, (&g, &e)) in got_xs_bf.iter().zip(&exp_xs_bf).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-6 * e.abs().max(1.0),
                    "bf16 act scale mismatch at {i} for ({m},{n},{k}): got {g}, exp {e}"
                );
            }

            // 2. Block-scaled 128x128 W8A8 GEMM GPU vs independent FP64 CPU oracle.
            let (w_q, w_s) = quantize_block_weights_128x128(&w_f32, n, k);
            let nb = n.div_ceil(FP8_BLOCK_SIZE);
            let wq_dev = api::copy_host_vec_to_device(&Arc::new(w_q.clone()))
                .schedule(&policy)?
                .await?
                .reshape(&[n, k])?;
            let ws_dev = api::copy_host_vec_to_device(&Arc::new(w_s.clone()))
                .schedule(&policy)?
                .await?
                .reshape(&[nb, kb])?;
            let mut out_dev = api::zeros::<f32>(&[m, n]).schedule(&policy)?.await?;
            ops::linear_fp8_block(
                (&mut out_dev).partition([16, 64]),
                &xq_dev,
                &xs_dev,
                &wq_dev,
                &ws_dev,
            )
            .generics(vec![
                "f32".into(),
                k.to_string(),
                "16".into(),
                "64".into(),
                "64".into(),
            ])
            .schedule(&policy)?
            .await?;
            let got = out_dev.to_host_vec().schedule(&policy)?.await?;
            let expected = block_fp8_matmul_cpu_ref(&exp_xq, &exp_xs, &w_q, &w_s, m, n, k);
            let max_err = got
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-4,
                "block FP8 GEMM ({m},{n},{k}) max_err={max_err}"
            );

            // Also verify bf16 output path (`O = bf16`) used inside decoder blocks.
            let mut out_bf_dev = api::zeros::<bf16>(&[m, n]).schedule(&policy)?.await?;
            ops::linear_fp8_block(
                (&mut out_bf_dev).partition([16, 64]),
                &xq_bf_dev,
                &xs_bf_dev,
                &wq_dev,
                &ws_dev,
            )
            .generics(vec![
                "bf16".into(),
                k.to_string(),
                "16".into(),
                "64".into(),
                "64".into(),
            ])
            .schedule(&policy)?
            .await?;
            let got_bf = out_bf_dev.to_host_vec().schedule(&policy)?.await?;
            let exp_bf = block_fp8_matmul_cpu_ref(&exp_xq_bf, &exp_xs_bf, &w_q, &w_s, m, n, k);
            let max_bf_err = got_bf
                .iter()
                .zip(&exp_bf)
                .map(|(a, b)| (a.to_f32() - bf16::from_f32(*b).to_f32()).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_bf_err <= 1e-2,
                "block FP8 GEMM bf16 ({m},{n},{k}) max_err={max_bf_err}"
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn gpu_expert_mma_fp8_block_matches_cpu_reference_including_ep_partition() -> Result<()> {
        let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
        let policy = cuda_async::device_context::global_policy(0)?;
        let (rows, top, num_experts, n, k) = (3usize, 2usize, 4usize, 128usize, 256usize);
        let x_f32: Vec<f32> = (0..rows * k)
            .map(|i| (((i * 13 + 5) % 73) as f32 - 36.0) * 0.05)
            .collect();
        let (xq, xs) = quantize_activations_1x128_cpu(&x_f32, rows, k);
        let kb = k / FP8_BLOCK_SIZE;
        let nb = n / FP8_BLOCK_SIZE;

        let mut all_wq = Vec::with_capacity(num_experts * n * k);
        let mut all_ws = Vec::with_capacity(num_experts * nb * kb);
        let mut per_expert_wq = Vec::new();
        let mut per_expert_ws = Vec::new();
        for e in 0..num_experts {
            let wf: Vec<f32> = (0..n * k)
                .map(|i| (((i * 23 + e * 11 + 1) % 83) as f32 - 41.0) * 0.03)
                .collect();
            let (wq, ws) = quantize_block_weights_128x128(&wf, n, k);
            all_wq.extend_from_slice(&wq);
            all_ws.extend_from_slice(&ws);
            per_expert_wq.push(wq);
            per_expert_ws.push(ws);
        }
        let ids_host: Vec<i32> = vec![0, 3, 2, 1, 3, 0];

        let xq_dev = api::copy_host_vec_to_device(&Arc::new(xq.clone()))
            .schedule(&policy)?
            .await?
            .reshape(&[rows, k])?;
        let xs_dev = api::copy_host_vec_to_device(&Arc::new(xs.clone()))
            .schedule(&policy)?
            .await?
            .reshape(&[rows, kb])?;
        let ids_dev = api::copy_host_vec_to_device(&Arc::new(ids_host.clone()))
            .schedule(&policy)?
            .await?
            .reshape(&[rows, top])?;

        // Unpartitioned full experts.
        let wq_dev = api::copy_host_vec_to_device(&Arc::new(all_wq))
            .schedule(&policy)?
            .await?
            .reshape(&[num_experts * n, k])?;
        let ws_dev = api::copy_host_vec_to_device(&Arc::new(all_ws))
            .schedule(&policy)?
            .await?
            .reshape(&[num_experts * nb, kb])?;
        let mut out_dev = api::zeros::<f32>(&[rows * top, n])
            .schedule(&policy)?
            .await?;
        unsafe {
            ops::expert_mma_fp8_block(
                (&mut out_dev).partition([1, 32]),
                &xq_dev,
                &xs_dev,
                &wq_dev,
                &ws_dev,
                &ids_dev,
                top as i32,
            )
            .generics(vec![
                "f32".into(),
                k.to_string(),
                n.to_string(),
                top.to_string(),
            ])
            .schedule(&policy)?
            .await?;
        }
        let got = out_dev.to_host_vec().schedule(&policy)?.await?;

        // Partitioned EP=2 (rank 0 owns experts 0..2, rank 1 owns experts 2..4) must sum to full!
        let mut ep_sum = vec![0.0f32; rows * top * n];
        for ep_rank in 0..2usize {
            let first = ep_rank * 2;
            let mut local_wq = Vec::new();
            let mut local_ws = Vec::new();
            for e in first..first + 2 {
                local_wq.extend_from_slice(&per_expert_wq[e]);
                local_ws.extend_from_slice(&per_expert_ws[e]);
            }
            let lwq = api::copy_host_vec_to_device(&Arc::new(local_wq))
                .schedule(&policy)?
                .await?
                .reshape(&[2 * n, k])?;
            let lws = api::copy_host_vec_to_device(&Arc::new(local_ws))
                .schedule(&policy)?
                .await?
                .reshape(&[2 * nb, kb])?;
            let mut lout = api::zeros::<f32>(&[rows * top, n])
                .schedule(&policy)?
                .await?;
            unsafe {
                ops::expert_mma_fp8_block_partition(
                    (&mut lout).partition([1, 32]),
                    &xq_dev,
                    &xs_dev,
                    &lwq,
                    &lws,
                    &ids_dev,
                    top as i32,
                    first as i32,
                )
                .generics(vec![
                    "f32".into(),
                    k.to_string(),
                    n.to_string(),
                    top.to_string(),
                ])
                .schedule(&policy)?
                .await?;
            }
            let partial = lout.to_host_vec().schedule(&policy)?.await?;
            for (acc, v) in ep_sum.iter_mut().zip(partial) {
                *acc += v;
            }
        }

        // Compare both full and EP=2 sum against CPU reference.
        for slot in 0..rows * top {
            let r = slot / top;
            let e = ids_host[slot] as usize;
            let ref_row = block_fp8_matmul_cpu_ref(
                &xq[r * k..(r + 1) * k],
                &xs[r * kb..(r + 1) * kb],
                &per_expert_wq[e],
                &per_expert_ws[e],
                1,
                n,
                k,
            );
            for c in 0..n {
                let g = got[slot * n + c];
                let s = ep_sum[slot * n + c];
                let expected = ref_row[c];
                assert!(
                    (g - expected).abs() < 1e-4,
                    "full expert slot={slot} col={c}: got {g}, exp {expected}"
                );
                assert!(
                    (s - expected).abs() < 1e-4,
                    "EP=2 sum slot={slot} col={c}: got {s}, exp {expected}"
                );
            }
        }
        Ok(())
    }

    // Narrow-M GEMV kernels must match the FP64 oracle and the MMA kernels,
    // including non-128 K tails and both expert input_repeat mappings.
    #[tokio::test]
    async fn gpu_fp8_vector_kernels_match_cpu_reference_and_mma() -> Result<()> {
        let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
        let policy = cuda_async::device_context::global_policy(0)?;

        for (n, k) in [(512usize, 2048usize), (2048, 512), (128, 130), (64, 384)] {
            let kb = k.div_ceil(FP8_BLOCK_SIZE);
            let x_f32: Vec<f32> = (0..k)
                .map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.04)
                .collect();
            let (xq, xs) = quantize_activations_1x128_cpu(&x_f32, 1, k);
            let w_f32: Vec<f32> = (0..n * k)
                .map(|i| (((i * 29 + 7) % 89) as f32 - 44.0) * 0.02)
                .collect();
            let (wq, ws) = quantize_block_weights_128x128(&w_f32, n, k);
            let nb = n.div_ceil(FP8_BLOCK_SIZE);
            let expected = block_fp8_matmul_cpu_ref(&xq, &xs, &wq, &ws, 1, n, k);

            let xq_dev = api::copy_host_vec_to_device(&Arc::new(xq))
                .schedule(&policy)?
                .await?
                .reshape(&[1, k])?;
            let xs_dev = api::copy_host_vec_to_device(&Arc::new(xs))
                .schedule(&policy)?
                .await?
                .reshape(&[1, kb])?;
            let wq_dev = api::copy_host_vec_to_device(&Arc::new(wq))
                .schedule(&policy)?
                .await?
                .reshape(&[n, k])?;
            let ws_dev = api::copy_host_vec_to_device(&Arc::new(ws))
                .schedule(&policy)?
                .await?
                .reshape(&[nb, kb])?;

            let mut vec_out = api::zeros::<f32>(&[1, n]).schedule(&policy)?.await?;
            ops::linear_fp8_vector(
                (&mut vec_out).partition([1, 4]),
                &xq_dev,
                &xs_dev,
                &wq_dev,
                &ws_dev,
            )
            .generics(vec!["f32".into(), k.to_string(), "4".into()])
            .schedule(&policy)?
            .await?;
            let got = vec_out.to_host_vec().schedule(&policy)?.await?;
            let max_err = got
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "fp8 GEMV ({n},{k}) max_err={max_err}");

            let mut mma_out = api::zeros::<f32>(&[1, n]).schedule(&policy)?.await?;
            ops::linear_fp8_block(
                (&mut mma_out).partition([16, 64]),
                &xq_dev,
                &xs_dev,
                &wq_dev,
                &ws_dev,
            )
            .generics(vec![
                "f32".into(),
                k.to_string(),
                "16".into(),
                "64".into(),
                "64".into(),
            ])
            .schedule(&policy)?
            .await?;
            let mma = mma_out.to_host_vec().schedule(&policy)?.await?;
            let max_diff = got
                .iter()
                .zip(&mma)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 2e-4,
                "fp8 GEMV vs MMA ({n},{k}) max_diff={max_diff}"
            );

            let mut bf_out = api::zeros::<bf16>(&[1, n]).schedule(&policy)?.await?;
            ops::linear_fp8_vector(
                (&mut bf_out).partition([1, 4]),
                &xq_dev,
                &xs_dev,
                &wq_dev,
                &ws_dev,
            )
            .generics(vec!["bf16".into(), k.to_string(), "4".into()])
            .schedule(&policy)?
            .await?;
            let got_bf = bf_out.to_host_vec().schedule(&policy)?.await?;
            let max_bf_err = got_bf
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a.to_f32() - bf16::from_f32(*b).to_f32()).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_bf_err <= 1e-2,
                "fp8 GEMV bf16 ({n},{k}) max_err={max_bf_err}"
            );
        }

        // Expert GEMV: rows=1 decode with gate_up (input_repeat=top) and
        // down (input_repeat=1) mappings, full and EP=2 partitioned sums.
        let (rows, top, num_experts, n, k) = (1usize, 2usize, 4usize, 128usize, 256usize);
        let kb = k / FP8_BLOCK_SIZE;
        let nb = n / FP8_BLOCK_SIZE;
        let ids_host: Vec<i32> = vec![0, 3];
        let mut per_expert_wq = Vec::new();
        let mut per_expert_ws = Vec::new();
        let mut all_wq = Vec::new();
        let mut all_ws = Vec::new();
        for e in 0..num_experts {
            let wf: Vec<f32> = (0..n * k)
                .map(|i| (((i * 23 + e * 11 + 1) % 83) as f32 - 41.0) * 0.03)
                .collect();
            let (wq, ws) = quantize_block_weights_128x128(&wf, n, k);
            all_wq.extend_from_slice(&wq);
            all_ws.extend_from_slice(&ws);
            per_expert_wq.push(wq);
            per_expert_ws.push(ws);
        }
        let ids_dev = api::copy_host_vec_to_device(&Arc::new(ids_host.clone()))
            .schedule(&policy)?
            .await?
            .reshape(&[rows, top])?;
        let wq_dev = api::copy_host_vec_to_device(&Arc::new(all_wq))
            .schedule(&policy)?
            .await?
            .reshape(&[num_experts * n, k])?;
        let ws_dev = api::copy_host_vec_to_device(&Arc::new(all_ws))
            .schedule(&policy)?
            .await?
            .reshape(&[num_experts * nb, kb])?;

        for input_repeat in [top, 1usize] {
            let x_rows = rows * top / input_repeat;
            let x_f32: Vec<f32> = (0..x_rows * k)
                .map(|i| (((i * 13 + 5) % 73) as f32 - 36.0) * 0.05)
                .collect();
            let (xq, xs) = quantize_activations_1x128_cpu(&x_f32, x_rows, k);
            let xq_dev = api::copy_host_vec_to_device(&Arc::new(xq.clone()))
                .schedule(&policy)?
                .await?
                .reshape(&[x_rows, k])?;
            let xs_dev = api::copy_host_vec_to_device(&Arc::new(xs.clone()))
                .schedule(&policy)?
                .await?
                .reshape(&[x_rows, kb])?;

            let mut out_dev = api::zeros::<f32>(&[rows * top, n])
                .schedule(&policy)?
                .await?;
            unsafe {
                ops::expert_fp8_vector(
                    (&mut out_dev).partition([1, 4]),
                    &xq_dev,
                    &xs_dev,
                    &wq_dev,
                    &ws_dev,
                    &ids_dev,
                    input_repeat as i32,
                )
                .generics(vec![
                    "f32".into(),
                    k.to_string(),
                    n.to_string(),
                    top.to_string(),
                    "4".into(),
                ])
                .schedule(&policy)?
                .await?;
            }
            let got = out_dev.to_host_vec().schedule(&policy)?.await?;

            let mut ep_sum = vec![0.0f32; rows * top * n];
            for ep_rank in 0..2usize {
                let first = ep_rank * 2;
                let mut local_wq = Vec::new();
                let mut local_ws = Vec::new();
                for e in first..first + 2 {
                    local_wq.extend_from_slice(&per_expert_wq[e]);
                    local_ws.extend_from_slice(&per_expert_ws[e]);
                }
                let lwq = api::copy_host_vec_to_device(&Arc::new(local_wq))
                    .schedule(&policy)?
                    .await?
                    .reshape(&[2 * n, k])?;
                let lws = api::copy_host_vec_to_device(&Arc::new(local_ws))
                    .schedule(&policy)?
                    .await?
                    .reshape(&[2 * nb, kb])?;
                let mut lout = api::zeros::<f32>(&[rows * top, n])
                    .schedule(&policy)?
                    .await?;
                unsafe {
                    ops::expert_fp8_vector_partition(
                        (&mut lout).partition([1, 4]),
                        &xq_dev,
                        &xs_dev,
                        &lwq,
                        &lws,
                        &ids_dev,
                        input_repeat as i32,
                        first as i32,
                    )
                    .generics(vec![
                        "f32".into(),
                        k.to_string(),
                        n.to_string(),
                        top.to_string(),
                        "4".into(),
                    ])
                    .schedule(&policy)?
                    .await?;
                }
                let partial = lout.to_host_vec().schedule(&policy)?.await?;
                for (acc, v) in ep_sum.iter_mut().zip(partial) {
                    *acc += v;
                }
            }

            for slot in 0..rows * top {
                let r = slot / input_repeat;
                let e = ids_host[slot % top] as usize;
                let ref_row = block_fp8_matmul_cpu_ref(
                    &xq[r * k..(r + 1) * k],
                    &xs[r * kb..(r + 1) * kb],
                    &per_expert_wq[e],
                    &per_expert_ws[e],
                    1,
                    n,
                    k,
                );
                for c in 0..n {
                    let expected = ref_row[c];
                    assert!(
                        (got[slot * n + c] - expected).abs() < 1e-4,
                        "expert GEMV repeat={input_repeat} slot={slot} col={c}"
                    );
                    assert!(
                        (ep_sum[slot * n + c] - expected).abs() < 1e-4,
                        "expert GEMV EP=2 repeat={input_repeat} slot={slot} col={c}"
                    );
                }
            }
        }
        Ok(())
    }

    fn write_synthetic_qwen3_5_fixture(
        dir: &std::path::Path,
        quantized: bool,
        per_expert_layout: bool,
        include_mtp: bool,
    ) -> Result<()> {
        use safetensors::tensor::{serialize_to_file, TensorView};
        use std::collections::BTreeMap;
        use tokenizers::{
            models::wordlevel::WordLevel, pre_tokenizers::whitespace::Whitespace, Tokenizer,
        };

        // Dimensions chosen so all quantized projections and TP=2/EP=2 slices are
        // multiples of 128 while staying tiny (< 4 MiB) for fast GPU unit tests.
        let (h, vocab, layers, qh, kvh, hd, lkh, lvh, lhd, experts, top_k, moe_i, sh_i) = (
            256usize, 512usize, 2usize, 2usize, 2usize, 256usize, 2usize, 2usize, 128usize, 4usize,
            2usize, 256usize, 256usize,
        );
        let qkv_dim = lkh * 2 * lhd + lvh * lhd; // 2*256 + 2*128 = 768
        let v_dim = lvh * lhd; // 256

        let mut excluded = vec![
            "lm_head".to_string(),
            "model.language_model.embed_tokens".to_string(),
            "model.language_model.layers.0.linear_attn.conv1d".to_string(),
            "model.language_model.layers.0.linear_attn.in_proj_a".to_string(),
            "model.language_model.layers.0.linear_attn.in_proj_b".to_string(),
            "model.language_model.layers.0.mlp.gate".to_string(),
            "model.language_model.layers.0.mlp.shared_expert_gate".to_string(),
            "model.language_model.layers.1.mlp.gate".to_string(),
            "model.language_model.layers.1.mlp.shared_expert_gate".to_string(),
        ];
        if include_mtp {
            excluded.extend([
                "mtp.fc".to_string(),
                "mtp.layers.0.mlp.gate".to_string(),
                "mtp.layers.0.mlp.shared_expert_gate".to_string(),
            ]);
        }

        let mut cfg = serde_json::json!({
            "model_type": "qwen3_5_moe",
            "tie_word_embeddings": false,
            "text_config": {
                "model_type": "qwen3_5_moe_text",
                "vocab_size": vocab,
                "hidden_size": h,
                "num_hidden_layers": layers,
                "num_attention_heads": qh,
                "num_key_value_heads": kvh,
                "head_dim": hd,
                "linear_num_key_heads": lkh,
                "linear_num_value_heads": lvh,
                "linear_key_head_dim": lhd,
                "linear_value_head_dim": lhd,
                "linear_conv_kernel_dim": 4,
                "num_experts": experts,
                "num_experts_per_tok": top_k,
                "moe_intermediate_size": moe_i,
                "shared_expert_intermediate_size": sh_i,
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 1024,
                "eos_token_id": 511,
                "layer_types": ["linear_attention", "full_attention"],
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.25
                },
                "attention_bias": false,
                "attn_output_gate": true,
                "hidden_act": "silu",
                "mlp_only_layers": [],
                "dtype": "bfloat16",
                "mtp_num_hidden_layers": if include_mtp { 1 } else { 0 },
                "mtp_use_dedicated_embeddings": false
            }
        });
        if quantized {
            cfg["quantization_config"] = serde_json::json!({
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_per_tensor": false,
                "act_per_tensor": false,
                "weight_block_size": [128, 128],
                "modules_to_not_convert": excluded
            });
        }
        std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg)?)?;

        let mut vocab_map = std::collections::HashMap::new();
        for id in 0..vocab as u32 {
            vocab_map.insert(format!("t{id}"), id);
        }
        let wl = WordLevel::builder()
            .vocab(vocab_map.into_iter().collect())
            .unk_token("t0".into())
            .build()
            .unwrap();
        let mut tok = Tokenizer::new(wl);
        tok.with_pre_tokenizer(Some(Whitespace {}));
        tok.save(dir.join("tokenizer.json"), false)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;

        // Deterministic weight generator keyed by tensor name.
        let gen_f32 = |seed_name: &str, len: usize, scale: f32| -> Vec<f32> {
            let mut hash: u64 = 0xcbf29ce484222325;
            for b in seed_name.as_bytes() {
                hash ^= *b as u64;
                hash = hash.wrapping_mul(0x100000001b3);
            }
            (0..len)
                .map(|idx| {
                    let x = hash
                        .wrapping_add((idx as u64).wrapping_mul(0x9e3779b97f4a7c15))
                        .rotate_left(17);
                    let u = ((x & 0xFFFF) as f32 / 32768.0) - 1.0;
                    u * scale
                })
                .collect()
        };

        let raw_tensors: std::cell::RefCell<BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>> =
            std::cell::RefCell::new(BTreeMap::new());
        let add_bf16 = |name: String, shape: Vec<usize>, vals: &[f32]| {
            let bytes: Vec<u8> = vals
                .iter()
                .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
                .collect();
            raw_tensors
                .borrow_mut()
                .insert(name, (Dtype::BF16, shape, bytes));
        };
        let add_f32 = |name: String, shape: Vec<usize>, vals: &[f32]| {
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            raw_tensors
                .borrow_mut()
                .insert(name, (Dtype::F32, shape, bytes));
        };
        let add_proj = |name: String, rows: usize, cols: usize, vals: &[f32], quant: bool| {
            if quant {
                let (q, s) = quantize_block_weights_128x128(vals, rows, cols);
                let s_bytes: Vec<u8> = s.iter().flat_map(|v| v.to_le_bytes()).collect();
                raw_tensors.borrow_mut().insert(
                    format!("{name}_scale_inv"),
                    (Dtype::F32, vec![rows / 128, cols / 128], s_bytes),
                );
                raw_tensors
                    .borrow_mut()
                    .insert(name, (Dtype::F8_E4M3, vec![rows, cols], q));
            } else {
                let bytes: Vec<u8> = vals
                    .iter()
                    .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
                    .collect();
                raw_tensors
                    .borrow_mut()
                    .insert(name, (Dtype::BF16, vec![rows, cols], bytes));
            }
        };

        let emb = gen_f32("embed", vocab * h, 0.2);
        add_bf16(
            "model.language_model.embed_tokens.weight".into(),
            vec![vocab, h],
            &emb,
        );
        let lm = gen_f32("lm_head", vocab * h, 0.15);
        add_bf16("lm_head.weight".into(), vec![vocab, h], &lm);
        add_bf16(
            "model.language_model.norm.weight".into(),
            vec![h],
            &vec![0.05; h],
        );

        // Layer 0: linear_attention + MoE
        let p0 = "model.language_model.layers.0";
        add_bf16(
            format!("{p0}.input_layernorm.weight"),
            vec![h],
            &vec![0.02; h],
        );
        add_bf16(
            format!("{p0}.post_attention_layernorm.weight"),
            vec![h],
            &vec![0.02; h],
        );
        add_bf16(
            format!("{p0}.linear_attn.conv1d.weight"),
            vec![qkv_dim, 1, 4],
            &gen_f32("l0.conv", qkv_dim * 4, 0.1),
        );
        add_bf16(
            format!("{p0}.linear_attn.in_proj_a.weight"),
            vec![lvh, h],
            &gen_f32("l0.a", lvh * h, 0.1),
        );
        add_bf16(
            format!("{p0}.linear_attn.in_proj_b.weight"),
            vec![lvh, h],
            &gen_f32("l0.b", lvh * h, 0.1),
        );
        add_f32(
            format!("{p0}.linear_attn.A_log"),
            vec![lvh],
            &vec![-1.0; lvh],
        );
        add_f32(
            format!("{p0}.linear_attn.dt_bias"),
            vec![lvh],
            &vec![0.1; lvh],
        );
        add_bf16(
            format!("{p0}.linear_attn.norm.weight"),
            vec![lhd],
            &vec![1.0; lhd],
        );
        add_proj(
            format!("{p0}.linear_attn.in_proj_qkv.weight"),
            qkv_dim,
            h,
            &gen_f32("l0.qkv", qkv_dim * h, 0.1),
            quantized,
        );
        add_proj(
            format!("{p0}.linear_attn.in_proj_z.weight"),
            v_dim,
            h,
            &gen_f32("l0.z", v_dim * h, 0.1),
            quantized,
        );
        add_proj(
            format!("{p0}.linear_attn.out_proj.weight"),
            h,
            v_dim,
            &gen_f32("l0.out", h * v_dim, 0.1),
            quantized,
        );

        // Layer 1: full_attention + MoE
        let p1 = "model.language_model.layers.1";
        add_bf16(
            format!("{p1}.input_layernorm.weight"),
            vec![h],
            &vec![0.02; h],
        );
        add_bf16(
            format!("{p1}.post_attention_layernorm.weight"),
            vec![h],
            &vec![0.02; h],
        );
        add_bf16(
            format!("{p1}.self_attn.q_norm.weight"),
            vec![hd],
            &vec![0.05; hd],
        );
        add_bf16(
            format!("{p1}.self_attn.k_norm.weight"),
            vec![hd],
            &vec![0.05; hd],
        );
        add_proj(
            format!("{p1}.self_attn.q_proj.weight"),
            qh * 2 * hd,
            h,
            &gen_f32("l1.q", qh * 2 * hd * h, 0.1),
            quantized,
        );
        add_proj(
            format!("{p1}.self_attn.k_proj.weight"),
            kvh * hd,
            h,
            &gen_f32("l1.k", kvh * hd * h, 0.1),
            quantized,
        );
        add_proj(
            format!("{p1}.self_attn.v_proj.weight"),
            kvh * hd,
            h,
            &gen_f32("l1.v", kvh * hd * h, 0.1),
            quantized,
        );
        add_proj(
            format!("{p1}.self_attn.o_proj.weight"),
            h,
            qh * hd,
            &gen_f32("l1.o", h * qh * hd, 0.1),
            quantized,
        );

        // MoE weights for layers 0 & 1 (supporting both fused 3D and per-expert 2D!)
        for l in 0..layers {
            let pl = format!("model.language_model.layers.{l}");
            add_bf16(
                format!("{pl}.mlp.gate.weight"),
                vec![experts, h],
                &gen_f32(&format!("l{l}.router"), experts * h, 0.1),
            );
            add_bf16(
                format!("{pl}.mlp.shared_expert_gate.weight"),
                vec![1, h],
                &gen_f32(&format!("l{l}.srouter"), h, 0.1),
            );
            add_proj(
                format!("{pl}.mlp.shared_expert.gate_proj.weight"),
                sh_i,
                h,
                &gen_f32(&format!("l{l}.sg"), sh_i * h, 0.1),
                quantized,
            );
            add_proj(
                format!("{pl}.mlp.shared_expert.up_proj.weight"),
                sh_i,
                h,
                &gen_f32(&format!("l{l}.su"), sh_i * h, 0.1),
                quantized,
            );
            add_proj(
                format!("{pl}.mlp.shared_expert.down_proj.weight"),
                h,
                sh_i,
                &gen_f32(&format!("l{l}.sd"), h * sh_i, 0.1),
                quantized,
            );

            if per_expert_layout {
                for e in 0..experts {
                    let g = gen_f32(&format!("l{l}.e{e}.g"), moe_i * h, 0.1);
                    let u = gen_f32(&format!("l{l}.e{e}.u"), moe_i * h, 0.1);
                    let d = gen_f32(&format!("l{l}.e{e}.d"), h * moe_i, 0.1);
                    add_proj(
                        format!("{pl}.mlp.experts.{e}.gate_proj.weight"),
                        moe_i,
                        h,
                        &g,
                        quantized,
                    );
                    add_proj(
                        format!("{pl}.mlp.experts.{e}.up_proj.weight"),
                        moe_i,
                        h,
                        &u,
                        quantized,
                    );
                    add_proj(
                        format!("{pl}.mlp.experts.{e}.down_proj.weight"),
                        h,
                        moe_i,
                        &d,
                        quantized,
                    );
                }
            } else if quantized {
                let mut gu_q = Vec::new();
                let mut gu_s = Vec::new();
                let mut dn_q = Vec::new();
                let mut dn_s = Vec::new();
                for e in 0..experts {
                    let g = gen_f32(&format!("l{l}.e{e}.g"), moe_i * h, 0.1);
                    let u = gen_f32(&format!("l{l}.e{e}.u"), moe_i * h, 0.1);
                    let d = gen_f32(&format!("l{l}.e{e}.d"), h * moe_i, 0.1);
                    let (gq, gs) = quantize_block_weights_128x128(&g, moe_i, h);
                    let (uq, us) = quantize_block_weights_128x128(&u, moe_i, h);
                    let (dq, ds) = quantize_block_weights_128x128(&d, h, moe_i);
                    gu_q.extend_from_slice(&gq);
                    gu_q.extend_from_slice(&uq);
                    gu_s.extend_from_slice(&gs);
                    gu_s.extend_from_slice(&us);
                    dn_q.extend_from_slice(&dq);
                    dn_s.extend_from_slice(&ds);
                }
                raw_tensors.borrow_mut().insert(
                    format!("{pl}.mlp.experts.gate_up_proj"),
                    (Dtype::F8_E4M3, vec![experts, 2 * moe_i, h], gu_q),
                );
                raw_tensors.borrow_mut().insert(
                    format!("{pl}.mlp.experts.gate_up_proj_scale_inv"),
                    (
                        Dtype::F32,
                        vec![experts, 2 * moe_i / 128, h / 128],
                        gu_s.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    ),
                );
                raw_tensors.borrow_mut().insert(
                    format!("{pl}.mlp.experts.down_proj"),
                    (Dtype::F8_E4M3, vec![experts, h, moe_i], dn_q),
                );
                raw_tensors.borrow_mut().insert(
                    format!("{pl}.mlp.experts.down_proj_scale_inv"),
                    (
                        Dtype::F32,
                        vec![experts, h / 128, moe_i / 128],
                        dn_s.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    ),
                );
            } else {
                let mut gu = Vec::new();
                let mut dn = Vec::new();
                for e in 0..experts {
                    gu.extend_from_slice(&gen_f32(&format!("l{l}.e{e}.g"), moe_i * h, 0.1));
                    gu.extend_from_slice(&gen_f32(&format!("l{l}.e{e}.u"), moe_i * h, 0.1));
                    dn.extend_from_slice(&gen_f32(&format!("l{l}.e{e}.d"), h * moe_i, 0.1));
                }
                add_bf16(
                    format!("{pl}.mlp.experts.gate_up_proj"),
                    vec![experts, 2 * moe_i, h],
                    &gu,
                );
                add_bf16(
                    format!("{pl}.mlp.experts.down_proj"),
                    vec![experts, h, moe_i],
                    &dn,
                );
            }
        }

        // Optional MTP layer matching official Qwen3.5-35B-A3B-FP8 contract.
        if include_mtp {
            add_bf16(
                "mtp.pre_fc_norm_embedding.weight".into(),
                vec![h],
                &vec![0.02; h],
            );
            add_bf16(
                "mtp.pre_fc_norm_hidden.weight".into(),
                vec![h],
                &vec![0.02; h],
            );
            add_bf16("mtp.norm.weight".into(), vec![h], &vec![0.02; h]);
            add_bf16(
                "mtp.fc.weight".into(),
                vec![h, 2 * h],
                &gen_f32("mtp.fc", h * 2 * h, 0.1),
            );
            let pm = "mtp.layers.0";
            add_bf16(
                format!("{pm}.input_layernorm.weight"),
                vec![h],
                &vec![0.02; h],
            );
            add_bf16(
                format!("{pm}.post_attention_layernorm.weight"),
                vec![h],
                &vec![0.02; h],
            );
            add_bf16(
                format!("{pm}.self_attn.q_norm.weight"),
                vec![hd],
                &vec![0.05; hd],
            );
            add_bf16(
                format!("{pm}.self_attn.k_norm.weight"),
                vec![hd],
                &vec![0.05; hd],
            );
            add_proj(
                format!("{pm}.self_attn.q_proj.weight"),
                qh * 2 * hd,
                h,
                &gen_f32("mtp.q", qh * 2 * hd * h, 0.1),
                quantized,
            );
            add_proj(
                format!("{pm}.self_attn.k_proj.weight"),
                kvh * hd,
                h,
                &gen_f32("mtp.k", kvh * hd * h, 0.1),
                quantized,
            );
            add_proj(
                format!("{pm}.self_attn.v_proj.weight"),
                kvh * hd,
                h,
                &gen_f32("mtp.v", kvh * hd * h, 0.1),
                quantized,
            );
            add_proj(
                format!("{pm}.self_attn.o_proj.weight"),
                h,
                qh * hd,
                &gen_f32("mtp.o", h * qh * hd, 0.1),
                quantized,
            );
            add_bf16(
                format!("{pm}.mlp.gate.weight"),
                vec![experts, h],
                &gen_f32("mtp.router", experts * h, 0.1),
            );
            add_bf16(
                format!("{pm}.mlp.shared_expert_gate.weight"),
                vec![1, h],
                &gen_f32("mtp.srouter", h, 0.1),
            );
            add_proj(
                format!("{pm}.mlp.shared_expert.gate_proj.weight"),
                sh_i,
                h,
                &gen_f32("mtp.sg", sh_i * h, 0.1),
                quantized,
            );
            add_proj(
                format!("{pm}.mlp.shared_expert.up_proj.weight"),
                sh_i,
                h,
                &gen_f32("mtp.su", sh_i * h, 0.1),
                quantized,
            );
            add_proj(
                format!("{pm}.mlp.shared_expert.down_proj.weight"),
                h,
                sh_i,
                &gen_f32("mtp.sd", h * sh_i, 0.1),
                quantized,
            );
            for e in 0..experts {
                add_proj(
                    format!("{pm}.mlp.experts.{e}.gate_proj.weight"),
                    moe_i,
                    h,
                    &gen_f32(&format!("mtp.e{e}.g"), moe_i * h, 0.1),
                    quantized,
                );
                add_proj(
                    format!("{pm}.mlp.experts.{e}.up_proj.weight"),
                    moe_i,
                    h,
                    &gen_f32(&format!("mtp.e{e}.u"), moe_i * h, 0.1),
                    quantized,
                );
                add_proj(
                    format!("{pm}.mlp.experts.{e}.down_proj.weight"),
                    h,
                    moe_i,
                    &gen_f32(&format!("mtp.e{e}.d"), h * moe_i, 0.1),
                    quantized,
                );
            }
        }

        let raw_tensors = raw_tensors.into_inner();
        let views: Vec<(&str, TensorView<'_>)> = raw_tensors
            .iter()
            .map(|(k, (dt, sh, bytes))| {
                (k.as_str(), TensorView::new(*dt, sh.clone(), bytes).unwrap())
            })
            .collect();
        serialize_to_file(views, None, &dir.join("model.safetensors"))?;
        Ok(())
    }

    #[tokio::test]
    async fn qwen3_5_fp8_e2e_per_expert_fused_cuda_graph_tp_ep_and_mtp_contract() -> Result<()> {
        use crate::runner::{
            kv_pool::KVPool,
            model::{
                Qwen3_5Engine, Qwen3_5ParallelConfig, Qwen3_5ParallelEngine, Qwen3_5StatePool,
            },
            model_runner::RunnerBuilder,
        };
        use crate::scheduler::Scheduler;
        use crate::types::{SamplingConfig, SessionRequest};
        use tempfile::TempDir;
        use tokio::sync::mpsc;
        use tokio_util::sync::CancellationToken;

        let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
        let policy = cuda_async::device_context::global_policy(0)?;

        let bf16_dir = TempDir::new()?;
        let fp8_per_expert_dir = TempDir::new()?;
        let fp8_fused_dir = TempDir::new()?;
        write_synthetic_qwen3_5_fixture(bf16_dir.path(), false, false, false)?;
        write_synthetic_qwen3_5_fixture(fp8_per_expert_dir.path(), true, true, true)?;
        write_synthetic_qwen3_5_fixture(fp8_fused_dir.path(), true, false, false)?;

        // 1. Validate MTP contract on per-expert FP8 checkpoint.
        let fp8_loader = WeightLoader::new(fp8_per_expert_dir.path())?;
        let fp8_cfg: Qwen3_5Config = fp8_loader.config()?;
        fp8_cfg.validate()?;
        let mtp = inspect_mtp_contract(&fp8_loader, &fp8_cfg)?
            .expect("expected MTP contract on checkpoint with mtp.*");
        assert_eq!(mtp.num_hidden_layers, 1);
        assert!(mtp.per_expert_layout);
        assert_eq!(mtp.unquantized_projections, 3); // mtp.fc, gate, shared_expert_gate
        assert_eq!(mtp.fp8_projections, 7 + 4 * 3); // 4 attn + 3 shared + 4 experts * 3
        assert_eq!(mtp.scale_tensors, mtp.fp8_projections);

        // 2. Load BF16, per-expert FP8, and fused FP8 engines; prove FP8 stores ~half the
        //    quantized weight bytes (zero BF16 expansion).
        let bf16_engine = Qwen3_5Engine::<bf16>::load(bf16_dir.path(), &policy).await?;
        let fp8_engine = Qwen3_5Engine::<bf16>::load(fp8_per_expert_dir.path(), &policy).await?;
        let fp8_fused_engine = Qwen3_5Engine::<bf16>::load(fp8_fused_dir.path(), &policy).await?;
        assert!(fp8_engine.config().is_fp8());
        assert_eq!(
            fp8_engine.weight_bytes(),
            fp8_fused_engine.weight_bytes(),
            "per-expert and fused FP8 must occupy identical resident device weight bytes"
        );
        assert!(
            fp8_engine.weight_bytes() < bf16_engine.weight_bytes(),
            "FP8 weight bytes ({}) must be strictly smaller than BF16 ({})",
            fp8_engine.weight_bytes(),
            bf16_engine.weight_bytes()
        );

        // 3. Compare standalone prefill + continuation decode logits across BF16,
        //    per-expert FP8, and fused FP8.
        let prompt = vec![1u32, 7, 19, 42];
        let mut bf16_ctx = bf16_engine.new_context(16).await?;
        let mut fp8_ctx = fp8_engine.new_context(16).await?;
        let mut fused_ctx = fp8_fused_engine.new_context(16).await?;
        let (tok_bf16, logits_bf16) = bf16_engine.step_with_logits(&prompt, &mut bf16_ctx).await?;
        let (tok_fp8, logits_fp8) = fp8_engine.step_with_logits(&prompt, &mut fp8_ctx).await?;
        let (tok_fused, logits_fused) = fp8_fused_engine
            .step_with_logits(&prompt, &mut fused_ctx)
            .await?;
        assert_eq!(tok_fp8, tok_fused, "per-expert vs fused FP8 token mismatch");
        assert_eq!(
            logits_fp8, logits_fused,
            "per-expert vs fused FP8 logits must be bitwise equal"
        );

        // Relative RMS between FP8 and BF16 logits must stay small on random weights.
        let rms_ref = (logits_bf16.iter().map(|v| (*v as f64).powi(2)).sum::<f64>()
            / logits_bf16.len() as f64)
            .sqrt();
        let rms_diff = (logits_fp8
            .iter()
            .zip(&logits_bf16)
            .map(|(a, b)| ((*a - *b) as f64).powi(2))
            .sum::<f64>()
            / logits_bf16.len() as f64)
            .sqrt();
        let rel_rms = rms_diff / rms_ref.max(1e-6);
        assert_eq!(tok_fp8, tok_bf16, "FP8 vs BF16 top-1 token mismatch");
        assert!(
            rel_rms < 0.10,
            "FP8 vs BF16 logit rel_rms too large: {rel_rms} (tok_bf16={tok_bf16}, tok_fp8={tok_fp8})"
        );
        // Workspace must account for temporary FP8 byte/scale scratch buffers.
        let ws = fp8_engine.workspace_metrics();
        assert!(ws.allocated_buffers > 0 && ws.resident_bytes > 0);

        // 4. TP=2 / EP=2 parallel FP8 matches single-GPU FP8 closely.
        let parallel_fp8 = Qwen3_5ParallelEngine::<bf16>::simulated(
            fp8_per_expert_dir.path(),
            0,
            Qwen3_5ParallelConfig {
                tp_size: 2,
                attention_tp_size: 2,
                ep_size: 2,
            },
        )
        .await?;
        let mut p_ctx = parallel_fp8.new_context(16).await?;
        let (tok_tp2, logits_tp2) = parallel_fp8.step_with_logits(&prompt, &mut p_ctx).await?;
        let max_tp_diff = logits_tp2
            .iter()
            .zip(&logits_fp8)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_tp_diff < 5e-2,
            "TP=2/EP=2 FP8 max logit diff vs TP=1 too large: {max_tp_diff} (tok_tp2={tok_tp2}, tok_fp8={tok_fp8})"
        );

        // 5. Runner + StatePool: Eager vs CUDA Graph decode on FP8 must match identically
        //    and release 100% of KV pool resources!
        async fn run_fp8_runner(
            path: &std::path::Path,
            policy: &Arc<dyn cuda_async::scheduling_policies::SchedulingPolicy>,
            cuda_graph: bool,
        ) -> Result<(String, usize)> {
            let model = Qwen3_5Engine::<bf16>::load(path, policy).await?;
            let model = if cuda_graph {
                model.with_cuda_graphs()
            } else {
                model
            };
            let mut cfg = model.kv_pool_config(16)?;
            cfg.max_rows = 2;
            cfg.num_slots = 32;
            let pool = Qwen3_5StatePool::new(&model, cfg, policy).await?;
            let initial = pool.metrics();
            let cancel = CancellationToken::new();
            let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
            let (reply_tx, reply_rx) = mpsc::unbounded_channel();
            let scheduler = Scheduler::new(cancel.child_token(), cmd_tx, reply_rx);
            let pool_clone = pool.clone();
            let pol_clone = policy.clone();
            let runner = RunnerBuilder::default()
                .with_overlap(false)
                .with_model_factory(move || async move { Ok(model) })
                .with_pool_factory(move |_| async move { Ok(pool_clone) })
                .with_policy_factory(move || Ok(pol_clone))
                .build(cmd_rx, reply_tx)
                .await?;
            let task = tokio::spawn(runner.run(cancel.child_token()));
            let mut req = SessionRequest::new(None, "t1 t7 t19 t42".into());
            req.sampling = Some(SamplingConfig {
                max_new_tokens: Some(4),
                ..Default::default()
            });
            let resp = scheduler.execute(req).await?;
            cancel.cancel();
            scheduler.wait_stopped().await;
            task.await?;
            assert_eq!(pool.metrics(), initial, "FP8 KV pool leaked");
            let count = resp.output.split_whitespace().count();
            Ok((resp.output, count))
        }

        let (eager_out, eager_n) =
            run_fp8_runner(fp8_per_expert_dir.path(), &policy, false).await?;
        let (graph_out, graph_n) = run_fp8_runner(fp8_per_expert_dir.path(), &policy, true).await?;
        assert_eq!(eager_n, 4);
        assert_eq!(graph_n, 4);
        assert_eq!(
            eager_out, graph_out,
            "FP8 CUDA Graph decode output must match eager decode"
        );

        // 6. Prefix cache must be cleanly rejected on FP8 (hybrid recurrent state is not sliceable),
        //    and multi-turn session continuation + state snapshot handoff must work identically!
        {
            let prefix_model =
                Qwen3_5Engine::<bf16>::load(fp8_per_expert_dir.path(), &policy).await?;
            let mut pcfg = prefix_model.kv_pool_config(16)?;
            pcfg.max_rows = 2;
            pcfg.num_slots = 32;
            let prefix_pool = Qwen3_5StatePool::new(&prefix_model, pcfg, &policy).await?;
            let (_tx, rx) = mpsc::unbounded_channel();
            let (rtx, _rrx) = mpsc::unbounded_channel();
            let pol = policy.clone();
            let res = RunnerBuilder::default()
                .with_prefix_cache(crate::runner::prefix_cache::PrefixCacheConfig::default())
                .with_model_factory(move || async move { Ok(prefix_model) })
                .with_pool_factory(move |_| async move { Ok(prefix_pool) })
                .with_policy_factory(move || Ok(pol))
                .build(rx, rtx)
                .await;
            assert!(
                matches!(res, Err(crate::error::EngineError::InvalidInput(_))),
                "FP8 hybrid Qwen3.5 must reject unsupported prefix cache"
            );

            // Multi-turn session continuation (eager vs graph) + zero KV leak.
            async fn run_fp8_session(
                path: &std::path::Path,
                policy: &Arc<dyn cuda_async::scheduling_policies::SchedulingPolicy>,
                cuda_graph: bool,
            ) -> Result<(String, String)> {
                let model = Qwen3_5Engine::<bf16>::load(path, policy).await?;
                let model = if cuda_graph {
                    model.with_cuda_graphs()
                } else {
                    model
                };
                let mut cfg = model.kv_pool_config(24)?;
                cfg.max_rows = 2;
                cfg.num_slots = 48;
                let pool = Qwen3_5StatePool::new(&model, cfg, policy).await?;
                let initial = pool.metrics();
                let cancel = CancellationToken::new();
                let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
                let (reply_tx, reply_rx) = mpsc::unbounded_channel();
                let scheduler = Scheduler::new(cancel.child_token(), cmd_tx, reply_rx);
                let pool_c = pool.clone();
                let pol_c = policy.clone();
                let runner = RunnerBuilder::default()
                    .with_overlap(false)
                    .with_model_factory(move || async move { Ok(model) })
                    .with_pool_factory(move |_| async move { Ok(pool_c) })
                    .with_policy_factory(move || Ok(pol_c))
                    .build(cmd_rx, reply_tx)
                    .await?;
                let task = tokio::spawn(runner.run(cancel.child_token()));
                let sid = scheduler.open_session().await?;
                let mut r1 = SessionRequest::new(Some(sid), "t1 t7".into());
                r1.sampling = Some(SamplingConfig {
                    max_new_tokens: Some(3),
                    ..Default::default()
                });
                let o1 = scheduler.execute(r1).await?.output;
                let mut r2 = SessionRequest::new(Some(sid), "t19 t42".into());
                r2.sampling = Some(SamplingConfig {
                    max_new_tokens: Some(3),
                    ..Default::default()
                });
                let o2 = scheduler.execute(r2).await?.output;
                scheduler.close_session(sid).await?;
                cancel.cancel();
                scheduler.wait_stopped().await;
                task.await?;
                assert_eq!(pool.metrics(), initial);
                Ok((o1, o2))
            }
            let s_eager = run_fp8_session(fp8_per_expert_dir.path(), &policy, false).await?;
            let s_graph = run_fp8_session(fp8_per_expert_dir.path(), &policy, true).await?;
            assert_eq!(s_eager, s_graph, "FP8 session continuation eager != graph");

            // Snapshot export -> import round-trip on FP8 must yield bitwise-equal continuation logits.
            let ns = crate::scheduler::CacheNamespace(99);
            let snap = fp8_engine.export_state(&mut fp8_ctx, ns).await?;
            let mut imported_ctx = fp8_engine.import_state(&snap, ns, 16).await?;
            let mut next_hist = prompt.clone();
            next_hist.push(tok_fp8);
            let (t_orig, l_orig) = fp8_engine
                .step_with_logits(&next_hist, &mut fp8_ctx)
                .await?;
            let (t_imp, l_imp) = fp8_engine
                .step_with_logits(&next_hist, &mut imported_ctx)
                .await?;
            assert_eq!(t_orig, t_imp);
            assert_eq!(
                l_orig, l_imp,
                "FP8 snapshot import continuation logits must be bitwise equal"
            );
        }
        Ok(())
    }

    #[tokio::test]
    #[ignore = "requires QWEN35_FP8_MODEL pointing to official Qwen3.5-35B-A3B-FP8 checkpoint"]
    async fn real_qwen3_5_35b_fp8_mtp_contract_load_and_graph_decode() -> Result<()> {
        use crate::runner::{
            kv_pool::KVPool,
            model::{Qwen3_5Engine, Qwen3_5StatePool},
            model_runner::RunnerBuilder,
        };
        use crate::scheduler::Scheduler;
        use crate::types::{SamplingConfig, SessionRequest};
        use std::path::PathBuf;
        use tokio::sync::mpsc;
        use tokio_util::sync::CancellationToken;

        let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
        let path = PathBuf::from(std::env::var("QWEN35_FP8_MODEL").expect("QWEN35_FP8_MODEL"));
        let policy = cuda_async::device_context::global_policy(0)?;

        // 1. Validate official MTP loading contract against checkpoint metadata.
        let loader = WeightLoader::new(&path)?;
        let config: Qwen3_5Config = loader.config()?;
        config.validate()?;
        assert!(config.is_fp8());
        let mtp = inspect_mtp_contract(&loader, &config)?.expect("official 35B FP8 has MTP");
        assert_eq!(mtp.num_hidden_layers, 1);
        assert!(mtp.per_expert_layout);
        assert_eq!(mtp.unquantized_projections, 3);
        eprintln!("[35B FP8] MTP contract: {mtp:?}");

        // 2. Load on a SINGLE 48 GiB GPU and verify resident weight_bytes (< 40 GiB).
        let t0 = std::time::Instant::now();
        let model = Qwen3_5Engine::<bf16>::load(&path, &policy).await?;
        let weight_bytes = model.weight_bytes();
        let state_128 = model.config().text_config.state_bytes::<bf16>(128).unwrap();
        eprintln!(
            "[35B FP8] Loaded in {:.2}s: weight_bytes={} ({:.2} GiB), state_bytes(128)={} ({:.2} MiB)",
            t0.elapsed().as_secs_f64(),
            weight_bytes,
            weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            state_128,
            state_128 as f64 / (1024.0 * 1024.0),
        );
        assert!(
            weight_bytes < 40 * 1024 * 1024 * 1024,
            "FP8 35B weight_bytes unexpectedly large: {weight_bytes}"
        );

        let prompt_main = "<|im_start|>user\nExplain what a language model is in one sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        let ids: Vec<u32> = model
            .tokenizer()
            .encode(prompt_main, false)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?
            .get_ids()
            .to_vec();

        // 3. Standalone prefill + optional logits export (for Rust FP8 vs PyTorch FP8 vs BF16 check).
        let mut ctx = model.new_context(128).await?;
        let (tok0, logits) = model.step_with_logits(&ids, &mut ctx).await?;
        let mut ctx_warm = model.new_context(128).await?;
        let t_prefill = std::time::Instant::now();
        let (tok0_w, _) = model.step_with_logits(&ids, &mut ctx_warm).await?;
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(tok0, tok0_w);
        eprintln!(
            "[35B FP8] Warm prefill ({} tokens): {:.2} ms, first_token={}, workspace={:?}",
            ids.len(),
            prefill_ms,
            tok0,
            model.workspace_metrics()
        );
        if let Ok(out_path) = std::env::var("QWEN35_FP8_LOGITS_OUT") {
            let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(&out_path, bytes)?;
            eprintln!("[35B FP8] Wrote {} logits to {out_path}", logits.len());
        }
        drop((ctx, ctx_warm));

        // 4. CUDA Graph Runner decode + held-out prompts + multi-turn session continuation.
        let mut cfg = model.kv_pool_config(128)?;
        cfg.max_rows = 2;
        cfg.num_slots = 128;
        let pool = Qwen3_5StatePool::new(&model, cfg, &policy).await?;
        let initial = pool.metrics();

        let model = model.with_cuda_graphs();
        let cancel = CancellationToken::new();
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
        let (reply_tx, reply_rx) = mpsc::unbounded_channel();
        let scheduler = Scheduler::new(cancel.child_token(), cmd_tx, reply_rx);
        let pool_c = pool.clone();
        let pol_c = policy.clone();
        let runner = RunnerBuilder::default()
            .with_overlap(false)
            .with_model_factory(move || async move { Ok(model) })
            .with_pool_factory(move |_| async move { Ok(pool_c) })
            .with_policy_factory(move || Ok(pol_c))
            .build(cmd_rx, reply_tx)
            .await?;
        let task = tokio::spawn(runner.run(cancel.child_token()));

        let mut req = SessionRequest::new(None, prompt_main.to_owned());
        req.sampling = Some(SamplingConfig {
            max_new_tokens: Some(16),
            ..Default::default()
        });
        let r1 = scheduler.execute(req.clone()).await?;
        let t_warm = std::time::Instant::now();
        let r2 = scheduler.execute(req.clone()).await?;
        let warm1_ms = t_warm.elapsed().as_secs_f64() * 1000.0;
        let t_warm2 = std::time::Instant::now();
        let r3 = scheduler.execute(req).await?;
        let warm2_ms = t_warm2.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(r1.output, r2.output);
        assert_eq!(r2.output, r3.output);
        eprintln!(
            "[35B FP8 Graph] Prompt 1 (16 tok): warm1={warm1_ms:.1}ms warm2={warm2_ms:.1}ms output={:?}",
            r2.output
        );

        for (label, raw) in [
            ("math", "What is 17 * 23? Answer with the number."),
            (
                "code",
                "Write a one-line Rust function add(a: i32, b: i32) -> i32.",
            ),
        ] {
            let formatted = format!(
                "<|im_start|>user\n{raw}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            );
            let mut hreq = SessionRequest::new(None, formatted);
            hreq.sampling = Some(SamplingConfig {
                max_new_tokens: Some(24),
                ..Default::default()
            });
            let resp = scheduler.execute(hreq).await?;
            eprintln!("[35B FP8 Graph] Held-out ({label}): {:?}", resp.output);
        }

        let sid = scheduler.open_session().await?;
        let mut s1 = SessionRequest::new(Some(sid), prompt_main.to_owned());
        s1.sampling = Some(SamplingConfig {
            max_new_tokens: Some(8),
            ..Default::default()
        });
        let sr1 = scheduler.execute(s1).await?;
        let mut s2 = SessionRequest::new(Some(sid), " Continue.".to_owned());
        s2.sampling = Some(SamplingConfig {
            max_new_tokens: Some(8),
            ..Default::default()
        });
        let sr2 = scheduler.execute(s2).await?;
        scheduler.close_session(sid).await?;
        eprintln!(
            "[35B FP8 Graph] Session continuation: turn1={:?} turn2={:?}",
            sr1.output, sr2.output
        );

        cancel.cancel();
        scheduler.wait_stopped().await;
        task.await?;
        assert_eq!(pool.metrics(), initial);
        Ok(())
    }

    #[tokio::test]
    async fn qwen3_5_fp8_mtp_speculative_matches_greedy_baseline() -> Result<()> {
        use crate::runner::{
            kv_pool::{KVContext, KVPool},
            model::{
                CausalModel, ModelInput, Qwen3_5Engine, Qwen3_5StatePool, SpeculativeConfig,
            },
        };
        use tempfile::TempDir;

        let _gpu = crate::runner::GPU_TEST_LOCK.lock().await;
        let policy = cuda_async::device_context::global_policy(0)?;
        let fp8_dir = TempDir::new()?;
        write_synthetic_qwen3_5_fixture(fp8_dir.path(), true, true, true)?;

        let engine = Qwen3_5Engine::<bf16>::load_with_mtp(fp8_dir.path(), &policy).await?;
        assert!(engine.config().is_fp8());
        assert!(engine.has_mtp());
        assert!(engine.mtp_weight_bytes() > 0);
        let pool = Qwen3_5StatePool::new(&engine, engine.kv_pool_config(32)?, &policy).await?;
        let initial = pool.metrics();

        let prompt = vec![1u32, 7, 19, 42];
        let mut baseline = Vec::with_capacity(8);
        {
            let mut kv = KVContext::new(pool.clone())?;
            let mut history = prompt.clone();
            for _ in 0..8 {
                let mut out = engine
                    .forward(
                        &mut [ModelInput {
                            token_ids: history.as_slice().into(),
                            kv: &mut kv,
                        }],
                        policy.clone(),
                    )
                    .await;
                let tok = out.pop().unwrap()?.read().await?;
                baseline.push(tok);
                history.push(tok);
            }
            kv.release();
        }
        assert_eq!(pool.metrics(), initial);

        let cfg = SpeculativeConfig::default(); // K = 3
        let mut kv = KVContext::new(pool.clone())?;
        let mut session = engine.new_speculative_session(32, cfg).await?;
        let mut history = prompt.clone();
        let spec = engine
            .generate_speculative_pooled(&mut kv, &mut session, &mut history, 8, cfg, None)
            .await?;
        assert_eq!(
            spec.tokens, baseline,
            "FP8 MTP speculative decoding diverged from FP8 greedy baseline"
        );
        kv.release();
        assert_eq!(pool.metrics(), initial);
        Ok(())
    }
}
