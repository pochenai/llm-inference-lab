//! Global head-coordinate layouts shared by CPU snapshots and direct copy plans.

use super::{constants::*, parallel::Partition, Qwen3_5Config, Qwen3_5LayerType};
use anyhow::Result;
use cutile::DType;
use std::ops::Range;

pub(super) struct TensorMap {
    pub shape: Vec<usize>,
    pub outer: usize,
    /// Ordered global element ranges forming one local outer row.
    pub ranges: Vec<Range<usize>>,
}

pub(super) fn maps(
    config: &Qwen3_5Config,
    p: Partition,
    kind: Qwen3_5LayerType,
    tokens: usize,
) -> Result<[TensorMap; 2]> {
    let local = p.local_config(config)?;
    let c = &config.text_config;
    let l = &local.text_config;
    Ok(match kind {
        Qwen3_5LayerType::FullAttention => std::array::from_fn(|_| TensorMap {
            shape: vec![tokens, l.num_key_value_heads * ATTENTION_HEAD_DIM],
            outer: tokens,
            ranges: vec![p.key_range(c.num_key_value_heads, ATTENTION_HEAD_DIM)],
        }),
        Qwen3_5LayerType::LinearAttention => {
            let kh = c.linear_num_key_heads * GDN_KEY_HEAD_DIM;
            let q = p.key_range(c.linear_num_key_heads, GDN_KEY_HEAD_DIM);
            let k = q.start + kh..q.end + kh;
            let v = p.range(c.linear_num_value_heads * GDN_VALUE_HEAD_DIM);
            let v = v.start + 2 * kh..v.end + 2 * kh;
            [
                TensorMap {
                    shape: vec![
                        CONV_HISTORY_LEN,
                        l.linear_num_key_heads * GDN_QK_CHANNELS_PER_HEAD
                            + l.linear_num_value_heads * GDN_VALUE_HEAD_DIM,
                    ],
                    outer: CONV_HISTORY_LEN,
                    ranges: vec![q, k, v],
                },
                TensorMap {
                    shape: vec![
                        l.linear_num_value_heads * GDN_KEY_HEAD_DIM,
                        GDN_VALUE_HEAD_DIM,
                    ],
                    outer: 1,
                    ranges: vec![
                        p.range(c.linear_num_value_heads * GDN_KEY_HEAD_DIM * GDN_VALUE_HEAD_DIM)
                    ],
                },
            ]
        }
    })
}

pub(super) fn element_bytes<T: DType>(kind: Qwen3_5LayerType, component: usize) -> usize {
    if kind == Qwen3_5LayerType::LinearAttention && component == 1 {
        size_of::<f32>()
    } else {
        size_of::<T>()
    }
}
