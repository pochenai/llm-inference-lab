//! CPU state conversion by global head identity, following SGLang's GQA/GDN
//! slice rules. Whole snapshots trade extra host copies for transport independence.

use super::super::state_layout::{element_bytes, maps};
use super::*;

impl StateLayer {
    fn tensors(&self) -> [&StateTensor; 2] {
        match self {
            Self::Delta { conv, recurrent } => [conv, recurrent],
            Self::Attention { k, v } => [k, v],
        }
    }

    fn from_tensors(kind: Qwen3_5LayerType, [a, b]: [StateTensor; 2]) -> Self {
        match kind {
            Qwen3_5LayerType::LinearAttention => Self::Delta {
                conv: a,
                recurrent: b,
            },
            Qwen3_5LayerType::FullAttention => Self::Attention { k: a, v: b },
        }
    }
}

impl StateTensor {
    fn zeros(dtype: String, shape: Vec<usize>, width: usize) -> Result<Self> {
        let len = shape
            .iter()
            .try_fold(width, |bytes, dim| bytes.checked_mul(*dim))
            .context("state size overflow")?;
        Ok(Self {
            dtype,
            shape,
            bytes: vec![0; len],
        })
    }
}

impl Qwen3_5Snapshot {
    pub(super) const WHOLE: Partition = Partition {
        size: 1,
        attention_size: 1,
        rank: 0,
        ep_size: 1,
    };

    fn with_layers(&self, partition: Partition, layers: Vec<StateLayer>) -> Arc<Self> {
        Arc::new(Self {
            version: VERSION,
            namespace: self.namespace,
            config: self.config.clone(),
            partition,
            dtype: self.dtype.clone(),
            tokens: self.tokens.clone(),
            layers,
        })
    }

    pub(super) fn split<T: WeightElement + cutile::core::ElementType>(
        &self,
        target: Partition,
    ) -> Result<Arc<Self>> {
        self.validate_layout::<T>(
            &self.config,
            Self::WHOLE,
            self.namespace,
            self.config.text_config.max_position_embeddings,
        )?;
        let mut layers = Vec::with_capacity(self.layers.len());
        for (source, &kind) in self.layers.iter().zip(&self.config.text_config.layer_types) {
            let mappings = maps(&self.config, target, kind, self.ready_len())?;
            let mut output = Vec::with_capacity(2);
            for (index, (src, map)) in source.tensors().into_iter().zip(mappings).enumerate() {
                let width = element_bytes::<T>(kind, index);
                let mut dst = StateTensor::zeros(src.dtype.clone(), map.shape, width)?;
                let global_stride = src.bytes.len() / map.outer;
                let local_stride = dst.bytes.len() / map.outer;
                let mut local_offset = 0;
                for range in map.ranges {
                    let start = range.start * width;
                    let end = range.end * width;
                    for row in 0..map.outer {
                        let source = src
                            .bytes
                            .get(row * global_stride + start..row * global_stride + end)
                            .context("source state slice out of bounds")?;
                        let target = dst
                            .bytes
                            .get_mut(
                                row * local_stride + local_offset
                                    ..row * local_stride + local_offset + source.len(),
                            )
                            .context("destination state slice out of bounds")?;
                        target.copy_from_slice(source);
                    }
                    local_offset += end - start;
                }
                ensure!(
                    local_offset == local_stride,
                    "state slice does not cover local tensor"
                );
                output.push(dst);
            }
            layers.push(StateLayer::from_tensors(kind, output.try_into().unwrap()));
        }
        let result = self.with_layers(target, layers);
        result.validate_layout::<T>(
            &self.config,
            target,
            self.namespace,
            self.config.text_config.max_position_embeddings,
        )?;
        Ok(result)
    }

    pub(in super::super) fn assemble<T: WeightElement + cutile::core::ElementType>(
        ranks: &[Arc<Self>],
    ) -> Result<Arc<Self>> {
        let first = ranks.first().context("no source state shards")?;
        ensure!(
            first.partition.size == ranks.len(),
            "incomplete source rank set"
        );
        for (rank, shard) in ranks.iter().enumerate() {
            let expected = Partition {
                rank,
                ..first.partition
            };
            shard.validate_layout::<T>(
                &first.config,
                expected,
                first.namespace,
                first.config.text_config.max_position_embeddings,
            )?;
            ensure!(
                shard.tokens == first.tokens,
                "source shards disagree on committed history"
            );
        }
        let mut layers = Vec::with_capacity(first.layers.len());
        for (layer_index, &kind) in first.config.text_config.layer_types.iter().enumerate() {
            let whole = maps(&first.config, Self::WHOLE, kind, first.ready_len())?;
            let mut output = Vec::with_capacity(2);
            for (component, full) in whole.into_iter().enumerate() {
                let width = element_bytes::<T>(kind, component);
                let dtype = first.layers[layer_index].tensors()[component].dtype.clone();
                let mut dst = StateTensor::zeros(dtype, full.shape, width)?;
                let global_stride = dst.bytes.len() / full.outer;
                let mut covered = vec![false; global_stride];
                for shard in ranks {
                    let src = shard.layers[layer_index].tensors()[component];
                    let [a, b] = maps(&first.config, shard.partition, kind, first.ready_len())?;
                    let map = if component == 0 { a } else { b };
                    let local_stride = src.bytes.len() / map.outer;
                    let mut local_offset = 0;
                    for range in map.ranges {
                        let start = range.start * width;
                        let end = range.end * width;
                        let seen = covered
                            .get(start..end)
                            .context("state coverage out of bounds")?;
                        let duplicate = seen.iter().all(|seen| *seen);
                        ensure!(
                            duplicate || seen.iter().all(|seen| !seen),
                            "inconsistent overlapping state shards"
                        );
                        for row in 0..map.outer {
                            let source = src
                                .bytes
                                .get(
                                    row * local_stride + local_offset
                                        ..row * local_stride + local_offset + end - start,
                                )
                                .context("source shard bytes out of bounds")?;
                            let target = dst
                                .bytes
                                .get_mut(row * global_stride + start..row * global_stride + end)
                                .context("canonical state bytes out of bounds")?;
                            if duplicate {
                                ensure!(source == target, "conflicting replicated state shards");
                            } else {
                                target.copy_from_slice(source);
                            }
                        }
                        covered[start..end].fill(true);
                        local_offset += end - start;
                    }
                    ensure!(
                        local_offset == local_stride,
                        "source state slice incomplete"
                    );
                }
                ensure!(
                    covered.iter().all(|covered| *covered),
                    "missing global state heads"
                );
                output.push(dst);
            }
            layers.push(StateLayer::from_tensors(kind, output.try_into().unwrap()));
        }
        Ok(first.with_layers(Self::WHOLE, layers))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canonical<T: WeightElement + cutile::core::ElementType>(
        replicated_keys: bool,
    ) -> Result<Arc<Qwen3_5Snapshot>> {
        let mut config = crate::runner::model::qwen3_5::config::tests::config();
        config.text_config.num_hidden_layers = 2;
        config.text_config.layer_types = vec![
            Qwen3_5LayerType::LinearAttention,
            Qwen3_5LayerType::FullAttention,
        ];
        if replicated_keys {
            config.text_config.linear_num_key_heads = 1;
            config.text_config.linear_num_value_heads = 4;
        }
        config.validate()?;
        let mut layers = Vec::new();
        for &kind in &config.text_config.layer_types {
            let mut parts = Vec::new();
            for (component, map) in maps(&config, Qwen3_5Snapshot::WHOLE, kind, 5)?
                .into_iter()
                .enumerate()
            {
                let dtype = if kind == Qwen3_5LayerType::LinearAttention && component == 1 {
                    f32::DTYPE.to_string()
                } else {
                    T::DTYPE.to_string()
                };
                let mut tensor =
                    StateTensor::zeros(dtype, map.shape, element_bytes::<T>(kind, component))?;
                for (index, byte) in tensor.bytes.iter_mut().enumerate() {
                    *byte = (index.wrapping_mul(73) ^ (index / 17)) as u8;
                }
                parts.push(tensor);
            }
            layers.push(StateLayer::from_tensors(kind, parts.try_into().unwrap()));
        }
        Ok(Arc::new(Qwen3_5Snapshot {
            version: VERSION,
            namespace: CacheNamespace(42),
            config,
            partition: Qwen3_5Snapshot::WHOLE,
            dtype: T::DTYPE.to_string(),
            tokens: vec![1, 7, 9, 3, 12],
            layers,
        }))
    }

    fn shards<T: WeightElement + cutile::core::ElementType>(
        whole: &Qwen3_5Snapshot,
        size: usize,
        attention_size: usize,
        ep_size: usize,
    ) -> Result<Vec<Arc<Qwen3_5Snapshot>>> {
        (0..size)
            .map(|rank| {
                whole.split::<T>(Partition {
                    size,
                    attention_size,
                    ep_size,
                    rank,
                })
            })
            .collect()
    }

    #[test]
    fn heterogeneous_head_layouts_round_trip_exact_bytes() -> Result<()> {
        for repeated in [false, true] {
            let whole = canonical::<cutile::core::bf16>(repeated)?;
            let layouts = [(1, 1, 1), (2, 2, 2), (4, 4, 4), (4, 2, 4), (4, 2, 2)];
            for (sw, sa, se) in layouts {
                let source =
                    Qwen3_5Snapshot::assemble::<cutile::core::bf16>(
                        &shards::<cutile::core::bf16>(&whole, sw, sa, se)?,
                    )?;
                assert_eq!(source, whole);
                for (dw, da, de) in layouts {
                    let target = shards::<cutile::core::bf16>(&source, dw, da, de)?;
                    assert_eq!(
                        Qwen3_5Snapshot::assemble::<cutile::core::bf16>(&target)?,
                        whole,
                        "source {sw}/{sa}/{se} -> destination {dw}/{da}/{de}"
                    );
                }
            }
        }
        let full = canonical::<f32>(true)?;
        assert_eq!(
            Qwen3_5Snapshot::assemble::<f32>(&shards::<f32>(&full, 4, 4, 2)?)?,
            full
        );
        Ok(())
    }

    #[test]
    fn real_geometry_matches_independent_head_offsets() -> Result<()> {
        let whole = canonical::<cutile::core::bf16>(false)?;
        let [conv, recurrent] = whole.layers[0].tensors();
        let [k, v] = whole.layers[1].tensors();
        assert_eq!(conv.shape, [3, 8192]);
        assert_eq!(recurrent.shape, [4096, 128]);
        for rank in 0..4 {
            let shard = whole.split::<cutile::core::bf16>(Partition {
                size: 4,
                attention_size: 4,
                ep_size: 4,
                rank,
            })?;
            let [local_conv, local_recurrent] = shard.layers[0].tensors();
            for row in 0..3 {
                // Real K=16,V=32: each rank holds four Q/K heads and eight V
                // heads. Q/K/V keep separate global blocks on every history row.
                let mut expected = Vec::new();
                for range in [
                    rank * 512..rank * 512 + 512,
                    2048 + rank * 512..2048 + rank * 512 + 512,
                    4096 + rank * 1024..4096 + rank * 1024 + 1024,
                ] {
                    expected.extend_from_slice(
                        &conv.bytes[(row * 8192 + range.start) * 2..(row * 8192 + range.end) * 2],
                    );
                }
                assert_eq!(&local_conv.bytes[row * 4096..(row + 1) * 4096], &expected);
            }
            // Eight FP32 [128,128] matrices per rank, contiguous in value heads.
            let recurrent_stride = 8 * 128 * 128 * 4;
            assert_eq!(
                local_recurrent.bytes,
                recurrent.bytes[rank * recurrent_stride..(rank + 1) * recurrent_stride]
            );
            for (local, global) in shard.layers[1].tensors().into_iter().zip([k, v]) {
                for token in 0..5 {
                    // Two global KV heads across four ranks: 0/1 share head 0,
                    // 2/3 share head 1 (consecutive groups, not rank modulo 2).
                    let start = token * 1024 + (rank / 2) * 512;
                    assert_eq!(
                        local.bytes[token * 512..(token + 1) * 512],
                        global.bytes[start..start + 512]
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn missing_or_conflicting_replicas_are_rejected() -> Result<()> {
        let whole = canonical::<f32>(true)?;
        let mut parts = shards::<f32>(&whole, 4, 4, 4)?;
        assert!(Qwen3_5Snapshot::assemble::<f32>(&parts[..3]).is_err());
        let StateLayer::Delta { conv, .. } = &mut Arc::get_mut(&mut parts[1]).unwrap().layers[0]
        else {
            unreachable!()
        };
        conv.bytes[0] ^= 1;
        assert!(Qwen3_5Snapshot::assemble::<f32>(&parts)
            .unwrap_err()
            .to_string()
            .contains("conflicting replicated"));
        let mut parts = shards::<f32>(&whole, 2, 2, 2)?;
        Arc::get_mut(&mut parts[0])
            .unwrap()
            .config
            .text_config
            .num_key_value_heads = 0;
        assert!(
            Qwen3_5Snapshot::assemble::<f32>(&parts).is_err(),
            "invalid head metadata must fail before slice arithmetic"
        );
        Ok(())
    }

    fn execute_plan<T: WeightElement + cutile::core::ElementType>(
        whole: &Qwen3_5Snapshot,
        // tp_size, attention_tp_size, ep_size
        src: (usize, usize, usize),
        // tp_size, attention_tp_size, ep_size
        dst: (usize, usize, usize),
    ) -> Result<()> {
        use crate::runner::model::{Qwen3_5ParallelConfig, Qwen3_5StateCopyPlan};
        let layout = |(tp_size, attention_tp_size, ep_size)| Qwen3_5ParallelConfig {
            tp_size,
            attention_tp_size,
            ep_size,
        };
        let source = shards::<T>(whole, src.0, src.1, src.2)?;
        let expected = shards::<T>(whole, dst.0, dst.1, dst.2)?;
        let mut actual = shards::<T>(whole, dst.0, dst.1, dst.2)?;
        let mut seen = actual
            .iter()
            .map(|rank| {
                rank.layers
                    .iter()
                    .map(|layer| {
                        let [a, b] = layer.tensors();
                        [vec![false; a.bytes.len()], vec![false; b.bytes.len()]]
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        for rank in &mut actual {
            for layer in &mut Arc::get_mut(rank).unwrap().layers {
                match layer {
                    StateLayer::Delta { conv, recurrent } => {
                        conv.bytes.fill(0);
                        recurrent.bytes.fill(0);
                    }
                    StateLayer::Attention { k, v } => {
                        k.bytes.fill(0);
                        v.bytes.fill(0);
                    }
                }
            }
        }
        let plan = Qwen3_5StateCopyPlan::new::<T>(
            &whole.config,
            layout(src),
            layout(dst),
            whole.ready_len(),
        )?;
        for b in plan.blocks() {
            let index = b.component.index();
            let data = source[b.source_rank].layers[b.layer].tensors()[index];
            let layer = &mut Arc::get_mut(&mut actual[b.destination_rank])
                .unwrap()
                .layers[b.layer];
            let parts = match layer {
                StateLayer::Delta { conv, recurrent } => [conv, recurrent],
                StateLayer::Attention { k, v } => [k, v],
            };
            let target = &mut parts.into_iter().nth(index).unwrap().bytes;
            for row in 0..b.rows {
                let s = b.source_offset + row * b.source_stride;
                let d = b.destination_offset + row * b.destination_stride;
                let coverage = &mut seen[b.destination_rank][b.layer][index][d..d + b.byte_len];
                assert!(
                    coverage.iter().all(|done| !done),
                    "multiple writers for a destination byte"
                );
                coverage.fill(true);
                target[d..d + b.byte_len].copy_from_slice(&data.bytes[s..s + b.byte_len]);
            }
        }
        assert!(seen.iter().flatten().flatten().flatten().all(|done| *done));
        assert_eq!(actual, expected, "direct plan {:?}->{:?}", src, dst);
        let expected_bytes: usize = expected.iter().map(|rank| rank.byte_len()).sum();
        assert_eq!(plan.byte_len(), expected_bytes);
        // Token count expands strides, not the number of metadata blocks.
        let other = Qwen3_5StateCopyPlan::new::<T>(
            &whole.config,
            layout(src),
            layout(dst),
            whole.ready_len() + 1,
        )?;
        assert_eq!(plan.blocks().len(), other.blocks().len());
        Ok(())
    }

    #[test]
    fn direct_block_plans_match_canonical_without_global_payload() -> Result<()> {
        let layouts = [
            (1, 1, 1),
            (2, 2, 2),
            (4, 4, 4),
            (4, 2, 4),
            (4, 2, 2),
            (3, 1, 1),
        ];
        for repeated in [false, true] {
            let whole = canonical::<cutile::core::bf16>(repeated)?;
            for source in layouts {
                for target in layouts {
                    execute_plan::<cutile::core::bf16>(&whole, source, target)?;
                }
            }
        }
        let fp32 = canonical::<f32>(true)?;
        execute_plan::<f32>(&fp32, (4, 4, 4), (2, 2, 1))?;
        // A valid synthetic model with 12 heads permits non-nested attention TP3
        // and TP2. This is not a supported layout claim for the real checkpoint.
        let mut whole = canonical::<f32>(false)?;
        let config = &mut Arc::get_mut(&mut whole).unwrap().config;
        config.text_config.num_attention_heads = 12;
        config.text_config.num_key_value_heads = 12;
        config.text_config.linear_num_key_heads = 12;
        config.text_config.linear_num_value_heads = 12;
        let mut parts = Vec::new();
        for &kind in &config.text_config.layer_types {
            let mut t = Vec::new();
            for (i, map) in maps(config, Qwen3_5Snapshot::WHOLE, kind, 5)?
                .into_iter()
                .enumerate()
            {
                let mut a = StateTensor::zeros(
                    f32::DTYPE.to_string(),
                    map.shape,
                    element_bytes::<f32>(kind, i),
                )?;
                for (i, byte) in a.bytes.iter_mut().enumerate() {
                    *byte = (i ^ (i / 31)) as u8;
                }
                t.push(a);
            }
            parts.push(StateLayer::from_tensors(kind, t.try_into().unwrap()));
        }
        Arc::get_mut(&mut whole).unwrap().layers = parts;
        execute_plan::<f32>(&whole, (3, 3, 1), (2, 2, 2))?;
        execute_plan::<f32>(&whole, (2, 2, 2), (3, 3, 1))?;
        Ok(())
    }

    #[test]
    fn direct_block_plan_elects_writers_and_rejects_invalid_inputs() -> Result<()> {
        use crate::runner::model::{
            Qwen3_5ParallelConfig, Qwen3_5StateComponent, Qwen3_5StateCopyPlan,
        };
        let config = crate::runner::model::qwen3_5::config::tests::config();
        let stage_replicated = Qwen3_5ParallelConfig {
            tp_size: 4,
            attention_tp_size: 2,
            ep_size: 4,
        };
        let single = Qwen3_5ParallelConfig {
            tp_size: 1,
            attention_tp_size: 1,
            ep_size: 1,
        };
        let plan =
            Qwen3_5StateCopyPlan::new::<cutile::core::bf16>(&config, stage_replicated, single, 1)?;
        assert!(
            plan.blocks().iter().all(|b| b.source_rank < 2),
            "replicated stage ranks 2..4 must not be elected when 0..2 cover all heads"
        );
        // Real geometry has 2 KV heads across attention TP4: ranks 0/1 share head 0
        // and ranks 2/3 share head 1, so only ranks 0 and 2 should send KV.
        let tp4 = Qwen3_5ParallelConfig {
            tp_size: 4,
            attention_tp_size: 4,
            ep_size: 4,
        };
        let tp2 = Qwen3_5ParallelConfig {
            tp_size: 2,
            attention_tp_size: 2,
            ep_size: 2,
        };
        let plan = Qwen3_5StateCopyPlan::new::<cutile::core::bf16>(&config, tp4, tp2, 7)?;
        let kv_senders: std::collections::BTreeSet<_> = plan
            .blocks()
            .iter()
            .filter(|b| {
                matches!(
                    b.component,
                    Qwen3_5StateComponent::Key | Qwen3_5StateComponent::Value
                )
            })
            .map(|b| b.source_rank)
            .collect();
        assert_eq!(kv_senders, [0, 2].into_iter().collect());
        let recurrent_senders: std::collections::BTreeSet<_> = plan
            .blocks()
            .iter()
            .filter(|b| b.component == Qwen3_5StateComponent::Recurrent)
            .map(|b| b.source_rank)
            .collect();
        assert_eq!(recurrent_senders, [0, 1, 2, 3].into_iter().collect());

        // Invalid token lengths and unsupported layouts fail before planning.
        assert!(Qwen3_5StateCopyPlan::new::<cutile::core::bf16>(&config, tp2, tp2, 0).is_err());
        assert!(Qwen3_5StateCopyPlan::new::<cutile::core::bf16>(
            &config,
            tp2,
            tp2,
            config.text_config.max_position_embeddings + 1,
        )
        .is_err());
        let unsupported_tp3 = Qwen3_5ParallelConfig {
            tp_size: 3,
            attention_tp_size: 3,
            ep_size: 1,
        };
        assert!(
            Qwen3_5StateCopyPlan::new::<cutile::core::bf16>(&config, unsupported_tp3, tp2, 5,)
                .is_err()
        );
        assert!(
            Qwen3_5StateCopyPlan::new::<cutile::core::bf16>(&config, tp2, unsupported_tp3, 5,)
                .is_err()
        );
        Ok(())
    }
}
