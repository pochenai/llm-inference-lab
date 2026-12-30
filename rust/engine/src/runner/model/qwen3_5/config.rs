use anyhow::{ensure, Result};
use cutile::DType;
use serde::Deserialize;

use super::constants::*;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
pub enum Qwen3_5ModelType {
    #[serde(rename = "qwen3_5_moe")]
    Moe,
    #[serde(rename = "qwen3_5_moe_text")]
    MoeText,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Qwen3_5LayerType {
    LinearAttention,
    FullAttention,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Qwen3_5HiddenAct {
    Silu,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Qwen3_5Dtype {
    Bfloat16,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Qwen3_5RopeType {
    Default,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub struct Qwen3_5QuantizationConfig {
    pub quant_method: String,
    pub activation_scheme: String,
    #[serde(default)]
    pub weight_per_tensor: bool,
    #[serde(default)]
    pub act_per_tensor: bool,
    pub weight_block_size: [usize; 2],
    #[serde(default)]
    pub modules_to_not_convert: Vec<String>,
}

impl Qwen3_5QuantizationConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.quant_method == "fp8",
            "unsupported quantization method {:?}",
            self.quant_method
        );
        ensure!(
            self.activation_scheme == "dynamic",
            "unsupported FP8 activation scheme {:?}",
            self.activation_scheme
        );
        ensure!(
            !self.weight_per_tensor && !self.act_per_tensor,
            "only block-wise FP8 weights and per-token-group dynamic activations are supported"
        );
        ensure!(
            self.weight_block_size == [128, 128],
            "only [128, 128] FP8 weight_block_size is supported, got {:?}",
            self.weight_block_size
        );
        Ok(())
    }

    /// Returns true if a module or tensor name (e.g. `...mlp.gate.weight` or `lm_head.weight`)
    /// is declared unquantized in `modules_to_not_convert`.
    pub fn is_excluded(&self, tensor_or_module_name: &str) -> bool {
        let module_name = tensor_or_module_name
            .strip_suffix(".weight")
            .unwrap_or(tensor_or_module_name);
        self.modules_to_not_convert
            .iter()
            .any(|entry| entry == module_name || entry == tensor_or_module_name)
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Qwen3_5Config {
    pub model_type: Qwen3_5ModelType,
    pub tie_word_embeddings: bool,
    pub text_config: Qwen3_5TextConfig,
    #[serde(default)]
    pub quantization_config: Option<Qwen3_5QuantizationConfig>,
}

impl Qwen3_5Config {
    pub fn is_fp8(&self) -> bool {
        self.quantization_config.is_some()
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Qwen3_5TextConfig {
    pub model_type: Qwen3_5ModelType,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub eos_token_id: u32,
    pub layer_types: Vec<Qwen3_5LayerType>,
    pub rope_parameters: RopeParameters,
    pub attention_bias: bool,
    pub attn_output_gate: bool,
    pub hidden_act: Qwen3_5HiddenAct,
    pub mlp_only_layers: Vec<usize>,
    pub dtype: Qwen3_5Dtype,
    #[serde(default)]
    pub mtp_num_hidden_layers: Option<usize>,
    #[serde(default)]
    pub mtp_use_dedicated_embeddings: Option<bool>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct RopeParameters {
    pub rope_type: Qwen3_5RopeType,
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
}

impl Qwen3_5Config {
    pub fn validate(&self) -> Result<()> {
        let c = &self.text_config;
        ensure!(
            [
                c.hidden_size,
                c.vocab_size,
                c.num_hidden_layers,
                c.num_attention_heads,
                c.num_key_value_heads,
                c.linear_num_key_heads,
                c.linear_num_value_heads,
                c.num_experts,
                c.num_experts_per_tok,
                c.moe_intermediate_size,
                c.shared_expert_intermediate_size
            ]
            .into_iter()
            .all(|n| n > 0 && n <= i32::MAX as usize),
            "dimensions must be positive i32 values"
        );
        ensure!(
            self.model_type == Qwen3_5ModelType::Moe && c.model_type == Qwen3_5ModelType::MoeText,
            "expected Qwen3.5 MoE configuration"
        );
        if let Some(quant) = &self.quantization_config {
            quant.validate()?;
        }
        ensure!(
            !self.tie_word_embeddings
                && !c.attention_bias
                && c.attn_output_gate
                && c.mlp_only_layers.is_empty(),
            "unsupported decoder configuration"
        );
        ensure!(
            c.num_hidden_layers > 0 && c.layer_types.len() == c.num_hidden_layers,
            "invalid layer schedule"
        );
        ensure!(
            c.hidden_size > 0
                && c.hidden_size % POINTWISE_COLUMNS == 0
                && c.hidden_size.is_power_of_two()
                && c.vocab_size > 0
                && c.vocab_size <= MAX_VOCAB_SIZE
                && c.eos_token_id < c.vocab_size as u32,
            "invalid hidden/vocabulary dimensions"
        );
        ensure!(
            c.head_dim == ATTENTION_HEAD_DIM
                && c.linear_key_head_dim == GDN_KEY_HEAD_DIM
                && c.linear_value_head_dim == GDN_VALUE_HEAD_DIM
                && c.linear_conv_kernel_dim == CONV_KERNEL_SIZE,
            "unsupported attention/convolution dimensions"
        );
        ensure!(
            c.num_key_value_heads > 0
                && c.num_attention_heads > 0
                && c.num_attention_heads % c.num_key_value_heads == 0
                && c.linear_num_key_heads > 0
                && c.linear_num_value_heads > 0
                && c.linear_num_value_heads % c.linear_num_key_heads == 0,
            "invalid grouped head counts"
        );
        ensure!(
            c.num_experts_per_tok.is_power_of_two()
                && c.num_experts.is_power_of_two()
                && c.num_experts <= MAX_ROUTED_EXPERTS
                && (1..=c.num_experts).contains(&c.num_experts_per_tok)
                && c.moe_intermediate_size > 0
                && c.moe_intermediate_size % POINTWISE_COLUMNS == 0
                && c.shared_expert_intermediate_size > 0
                && c.shared_expert_intermediate_size % SHARED_POINTWISE_COLUMNS == 0,
            "unsupported expert dimensions"
        );
        ensure!(
            c.rms_norm_eps.is_finite()
                && c.rms_norm_eps > 0.0
                && c.max_position_embeddings > 0
                && c.max_position_embeddings <= i32::MAX as usize,
            "invalid norm/position configuration"
        );
        ensure!(
            c.rope_parameters.partial_rotary_factor
                == ROTARY_DIM as f32 / ATTENTION_HEAD_DIM as f32
                && c.rope_parameters.rope_theta.is_finite()
                && c.rope_parameters.rope_theta > 0.0,
            "unsupported RoPE configuration"
        );
        for dimensions in [
            vec![c.num_experts, 2 * c.moe_intermediate_size, c.hidden_size],
            vec![c.num_experts, c.hidden_size, c.moe_intermediate_size],
            vec![c.num_attention_heads, 2, c.head_dim],
            vec![
                c.linear_num_value_heads,
                GDN_KEY_HEAD_DIM,
                GDN_VALUE_HEAD_DIM,
            ],
            vec![c.vocab_size, c.hidden_size],
            vec![
                c.linear_num_key_heads * GDN_QK_CHANNELS_PER_HEAD
                    + c.linear_num_value_heads * GDN_VALUE_HEAD_DIM,
                c.hidden_size,
            ],
            vec![c.num_key_value_heads, ATTENTION_HEAD_DIM, c.hidden_size],
        ] {
            ensure!(
                dimensions
                    .iter()
                    .try_fold(1usize, |n, d| n.checked_mul(*d))
                    .is_some_and(|n| n <= i32::MAX as usize),
                "tensor exceeds i32 indexing"
            );
        }
        Ok(())
    }
}

impl Qwen3_5TextConfig {
    /// Session-state bytes for max_seq_len total tokens (prompt plus generation).
    /// Includes T-typed K/V and convolution history, with FP32 recurrence.
    pub fn state_bytes<T: DType>(&self, max_seq_len: usize) -> Option<usize> {
        let full = self
            .layer_types
            .iter()
            .filter(|&&kind| kind == Qwen3_5LayerType::FullAttention)
            .count();
        let linear = self.num_hidden_layers.checked_sub(full)?;
        let kv = max_seq_len
            .checked_mul(self.num_key_value_heads)?
            .checked_mul(self.head_dim)?
            .checked_mul(2)?
            .checked_mul(size_of::<T>())?
            .checked_mul(full)?;
        let recurrent = self
            .linear_num_value_heads
            .checked_mul(self.linear_key_head_dim)?
            .checked_mul(self.linear_value_head_dim)?
            .checked_mul(size_of::<f32>())?;
        let channels = self
            .linear_num_key_heads
            .checked_mul(self.linear_key_head_dim)?
            .checked_mul(2)?
            .checked_add(
                self.linear_num_value_heads
                    .checked_mul(self.linear_value_head_dim)?,
            )?;
        kv.checked_add(
            linear.checked_mul(
                recurrent.checked_add(
                    channels
                        .checked_mul(CONV_HISTORY_LEN)?
                        .checked_mul(size_of::<T>())?,
                )?,
            )?,
        )
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    fn config_json() -> serde_json::Value {
        serde_json::json!({
            "model_type": "qwen3_5_moe",
            "tie_word_embeddings": false,
            "text_config": {
                "model_type": "qwen3_5_moe_text",
                "vocab_size": 248320,
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "rms_norm_eps": 1e-06,
                "max_position_embeddings": 262144,
                "eos_token_id": 248044,
                "layer_types": (["linear_attention", "linear_attention", "linear_attention", "full_attention"].repeat(10)),
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000000,
                    "partial_rotary_factor": 0.25
                },
                "attention_bias": false,
                "attn_output_gate": true,
                "hidden_act": "silu",
                "mlp_only_layers": [],
                "dtype": "bfloat16"
            }
        })
    }

    pub(in crate::runner::model::qwen3_5) fn config() -> Qwen3_5Config {
        serde_json::from_value(config_json()).unwrap()
    }

    #[test]
    fn checkpoint_and_state_budget() {
        let c = config();
        c.validate().unwrap();
        assert_eq!(
            c.text_config
                .layer_types
                .iter()
                .filter(|&&kind| kind == Qwen3_5LayerType::FullAttention)
                .count(),
            10
        );
        assert_eq!(
            c.text_config.state_bytes::<cutile::core::bf16>(4096),
            Some(148275200)
        );
        assert_eq!(c.text_config.state_bytes::<f32>(4096), Some(233635840));
        assert_eq!(c.text_config.state_bytes::<f32>(usize::MAX), None);
    }

    #[test]
    fn rejects_unsupported_configs() {
        let mut c = config();
        c.model_type = Qwen3_5ModelType::MoeText;
        assert!(c.validate().is_err());
        let mut c = config();
        c.text_config.model_type = Qwen3_5ModelType::Moe;
        assert!(c.validate().is_err());
        let mut c = config();
        c.text_config.linear_num_key_heads = 0;
        assert!(c.validate().is_err());
        let mut c = config();
        c.quantization_config = Some(Qwen3_5QuantizationConfig {
            quant_method: "awq".into(),
            activation_scheme: "dynamic".into(),
            weight_per_tensor: false,
            act_per_tensor: false,
            weight_block_size: [128, 128],
            modules_to_not_convert: vec![],
        });
        assert!(c.validate().is_err());
        let mut c = config();
        c.quantization_config = Some(Qwen3_5QuantizationConfig {
            quant_method: "fp8".into(),
            activation_scheme: "dynamic".into(),
            weight_per_tensor: false,
            act_per_tensor: false,
            weight_block_size: [64, 64],
            modules_to_not_convert: vec![],
        });
        assert!(c.validate().is_err());
        let mut c = config();
        c.quantization_config = Some(Qwen3_5QuantizationConfig {
            quant_method: "fp8".into(),
            activation_scheme: "dynamic".into(),
            weight_per_tensor: false,
            act_per_tensor: false,
            weight_block_size: [128, 128],
            modules_to_not_convert: vec![
                "lm_head".into(),
                "model.language_model.layers.0.mlp.gate".into(),
            ],
        });
        c.validate().unwrap();
        assert!(c.is_fp8());
        assert!(c
            .quantization_config
            .as_ref()
            .unwrap()
            .is_excluded("lm_head.weight"));
        assert!(c
            .quantization_config
            .as_ref()
            .unwrap()
            .is_excluded("model.language_model.layers.0.mlp.gate.weight"));
        assert!(!c
            .quantization_config
            .as_ref()
            .unwrap()
            .is_excluded("model.language_model.layers.0.linear_attn.in_proj_qkv.weight"));
        let mut c = config();
        c.text_config.layer_types.pop();
        assert!(c.validate().is_err());
        let mut c = config();
        c.text_config.num_experts_per_tok = 257;
        assert!(c.validate().is_err());
    }

    #[test]
    fn rejects_unknown_config_tags_during_deserialization() {
        for (path, value) in [
            ("/model_type", "qwen2"),
            ("/text_config/model_type", "unknown_model"),
            ("/text_config/layer_types/0", "unknown_attention"),
            ("/text_config/hidden_act", "gelu"),
            ("/text_config/dtype", "float32"),
            ("/text_config/rope_parameters/rope_type", "linear"),
        ] {
            let mut json = config_json();
            *json.pointer_mut(path).unwrap() = serde_json::json!(value);
            let error = serde_json::from_value::<Qwen3_5Config>(json).unwrap_err();
            assert!(error.to_string().contains(value), "{path}: {error}");
        }
    }
}
