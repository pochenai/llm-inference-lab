//! Metadata-only, source-to-destination head intersections. No tensor payloads.

use anyhow::{ensure, Context, Result};
use cutile::DType;

use super::{
    state_layout::{element_bytes, maps},
    Qwen3_5Config, Qwen3_5LayerType, Qwen3_5ParallelConfig,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen3_5StateComponent {
    Key,
    Value,
    Convolution,
    Recurrent,
}

impl Qwen3_5StateComponent {
    pub(super) fn index(self) -> usize {
        match self {
            Self::Key | Self::Convolution => 0,
            Self::Value | Self::Recurrent => 1,
        }
    }
    fn from_layer(kind: Qwen3_5LayerType, component: usize) -> Self {
        match (kind, component) {
            (Qwen3_5LayerType::FullAttention, 0) => Self::Key,
            (Qwen3_5LayerType::FullAttention, _) => Self::Value,
            (Qwen3_5LayerType::LinearAttention, 0) => Self::Convolution,
            (Qwen3_5LayerType::LinearAttention, _) => Self::Recurrent,
        }
    }
}

/// Byte offsets refer to compact logical rank-local tensors. KV binding resolves
/// each row through that rank's own physical slots. Strides avoid O(tokens) metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen3_5StateCopyBlock {
    pub layer: usize,
    pub component: Qwen3_5StateComponent,
    pub source_rank: usize,
    pub destination_rank: usize,
    pub source_offset: usize,
    pub destination_offset: usize,
    pub byte_len: usize,
    pub rows: usize,
    pub source_stride: usize,
    pub destination_stride: usize,
}

#[derive(Debug)]
pub struct Qwen3_5StateCopyPlan {
    blocks: Vec<Qwen3_5StateCopyBlock>,
    byte_len: usize,
}

impl Qwen3_5StateCopyPlan {
    pub fn blocks(&self) -> &[Qwen3_5StateCopyBlock] {
        &self.blocks
    }
    /// Includes destination replicas, not only unique global state.
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    pub fn new<T: DType>(
        config: &Qwen3_5Config,
        source: Qwen3_5ParallelConfig,
        destination: Qwen3_5ParallelConfig,
        tokens: usize,
    ) -> Result<Self> {
        config.validate()?;
        ensure!(
            tokens > 0 && tokens <= config.text_config.max_position_embeddings,
            "invalid copy history length"
        );
        source.partition(0).local_config(config)?;
        destination.partition(0).local_config(config)?;
        let mut plan = Self {
            blocks: Vec::new(),
            byte_len: 0,
        };
        for (layer, &kind) in config.text_config.layer_types.iter().enumerate() {
            let sources = (0..source.tp_size)
                .map(|rank| maps(config, source.partition(rank), kind, tokens))
                .collect::<Result<Vec<_>>>()?;
            for dst_rank in 0..destination.tp_size {
                let targets = maps(config, destination.partition(dst_rank), kind, tokens)?;
                for (component, dst) in targets.into_iter().enumerate() {
                    let width = element_bytes::<T>(kind, component);
                    let destination_stride = row_bytes(&dst.shape, dst.outer, width)?;
                    let mut dst_local = 0;
                    for range in dst.ranges {
                        let mut cursor = range.start;
                        while cursor < range.end {
                            // Lowest covering rank wins. Replicated source state is
                            // a producer invariant; the planner never sums payloads.
                            let mut selected = None;
                            for (src_rank, source) in sources.iter().enumerate() {
                                let src = &source[component];
                                let mut src_local = 0;
                                for span in &src.ranges {
                                    if span.start <= cursor && cursor < span.end {
                                        selected = Some((
                                            src_rank,
                                            src_local + cursor - span.start,
                                            span.end.min(range.end),
                                            row_bytes(&src.shape, src.outer, width)?,
                                        ));
                                        break;
                                    }
                                    src_local += span.len();
                                }
                                if selected.is_some() {
                                    break;
                                }
                            }
                            let (src_rank, src_offset, end, source_stride) =
                                selected.context("missing source head coverage")?;
                            let byte_len = (end - cursor)
                                .checked_mul(width)
                                .context("copy byte count overflow")?;
                            plan.byte_len = plan
                                .byte_len
                                .checked_add(
                                    byte_len
                                        .checked_mul(dst.outer)
                                        .context("copy row count overflow")?,
                                )
                                .context("copy total overflow")?;
                            plan.blocks.push(Qwen3_5StateCopyBlock {
                                layer,
                                component: Qwen3_5StateComponent::from_layer(kind, component),
                                source_rank: src_rank,
                                destination_rank: dst_rank,
                                source_offset: src_offset * width,
                                destination_offset: (dst_local + cursor - range.start) * width,
                                byte_len,
                                rows: dst.outer,
                                source_stride,
                                destination_stride,
                            });
                            cursor = end;
                        }
                        dst_local += range.len();
                    }
                    ensure!(
                        dst_local * width == destination_stride,
                        "incomplete destination head coverage"
                    );
                }
            }
        }
        Ok(plan)
    }
}

fn row_bytes(shape: &[usize], outer: usize, width: usize) -> Result<usize> {
    let len = shape
        .iter()
        .try_fold(width, |n, d| n.checked_mul(*d))
        .context("state byte count overflow")?;
    ensure!(outer > 0 && len % outer == 0, "invalid state row geometry");
    Ok(len / outer)
}
