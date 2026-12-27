//! CPU state conversion by global head identity, following SGLang's GQA/GDN
//! slice rules. Whole snapshots trade extra host copies for transport independence.

use std::ops::Range;

use super::*;

pub(super) const WHOLE: Partition = Partition {
    size: 1,
    attention_size: 1,
    rank: 0,
    ep_size: 1,
};

struct TensorMap {
    shape: Vec<usize>,
    outer: usize,
    /// Ordered global element ranges forming one local outer row.
    ranges: Vec<Range<usize>>,
}

fn maps(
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

fn tensors(layer: &StateLayer) -> [&StateTensor; 2] {
    match layer {
        StateLayer::Delta { conv, recurrent } => [conv, recurrent],
        StateLayer::Attention { k, v } => [k, v],
    }
}
fn layer(kind: Qwen3_5LayerType, [a, b]: [StateTensor; 2]) -> StateLayer {
    match kind {
        Qwen3_5LayerType::LinearAttention => StateLayer::Delta {
            conv: a,
            recurrent: b,
        },
        Qwen3_5LayerType::FullAttention => StateLayer::Attention { k: a, v: b },
    }
}
fn element_bytes<T: DType>(kind: Qwen3_5LayerType, component: usize) -> usize {
    if kind == Qwen3_5LayerType::LinearAttention && component == 1 {
        size_of::<f32>()
    } else {
        size_of::<T>()
    }
}
fn empty_tensor(dtype: String, shape: Vec<usize>, width: usize) -> Result<StateTensor> {
    let len = shape
        .iter()
        .try_fold(width, |bytes, dim| bytes.checked_mul(*dim))
        .context("state size overflow")?;
    Ok(StateTensor {
        dtype,
        shape,
        bytes: vec![0; len],
    })
}
fn snapshot(
    template: &Qwen3_5Snapshot,
    partition: Partition,
    layers: Vec<StateLayer>,
) -> Arc<Qwen3_5Snapshot> {
    Arc::new(Qwen3_5Snapshot {
        version: VERSION,
        namespace: template.namespace,
        config: template.config.clone(),
        partition,
        dtype: template.dtype.clone(),
        tokens: template.tokens.clone(),
        layers,
    })
}

pub(super) fn split<T: WeightElement + cutile::core::ElementType>(
    canonical: &Qwen3_5Snapshot,
    target: Partition,
) -> Result<Arc<Qwen3_5Snapshot>> {
    canonical.validate_layout::<T>(
        &canonical.config,
        WHOLE,
        canonical.namespace,
        canonical.config.text_config.max_position_embeddings,
    )?;
    let mut layers = Vec::with_capacity(canonical.layers.len());
    for (source, &kind) in canonical
        .layers
        .iter()
        .zip(&canonical.config.text_config.layer_types)
    {
        let mappings = maps(&canonical.config, target, kind, canonical.ready_len())?;
        let mut output = Vec::with_capacity(2);
        for (index, (src, map)) in tensors(source).into_iter().zip(mappings).enumerate() {
            let width = element_bytes::<T>(kind, index);
            let mut dst = empty_tensor(src.dtype.clone(), map.shape, width)?;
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
        layers.push(layer(kind, output.try_into().unwrap()));
    }
    let result = snapshot(canonical, target, layers);
    result.validate_layout::<T>(
        &canonical.config,
        target,
        canonical.namespace,
        canonical.config.text_config.max_position_embeddings,
    )?;
    Ok(result)
}

pub(super) fn assemble<T: WeightElement + cutile::core::ElementType>(
    ranks: &[Arc<Qwen3_5Snapshot>],
) -> Result<Arc<Qwen3_5Snapshot>> {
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
        let whole = maps(&first.config, WHOLE, kind, first.ready_len())?;
        let mut output = Vec::with_capacity(2);
        for (component, full) in whole.into_iter().enumerate() {
            let width = element_bytes::<T>(kind, component);
            let dtype = tensors(&first.layers[layer_index])[component].dtype.clone();
            let mut dst = empty_tensor(dtype, full.shape, width)?;
            let global_stride = dst.bytes.len() / full.outer;
            let mut covered = vec![false; global_stride];
            for shard in ranks {
                let src = tensors(&shard.layers[layer_index])[component];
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
        layers.push(layer(kind, output.try_into().unwrap()));
    }
    Ok(snapshot(first, WHOLE, layers))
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
            for (component, map) in maps(&config, WHOLE, kind, 5)?.into_iter().enumerate() {
                let dtype = if kind == Qwen3_5LayerType::LinearAttention && component == 1 {
                    f32::DTYPE.to_string()
                } else {
                    T::DTYPE.to_string()
                };
                let mut tensor =
                    empty_tensor(dtype, map.shape, element_bytes::<T>(kind, component))?;
                for (index, byte) in tensor.bytes.iter_mut().enumerate() {
                    *byte = (index.wrapping_mul(73) ^ (index / 17)) as u8;
                }
                parts.push(tensor);
            }
            layers.push(layer(kind, parts.try_into().unwrap()));
        }
        Ok(Arc::new(Qwen3_5Snapshot {
            version: VERSION,
            namespace: CacheNamespace(42),
            config,
            partition: WHOLE,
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
                split::<T>(
                    whole,
                    Partition {
                        size,
                        attention_size,
                        ep_size,
                        rank,
                    },
                )
            })
            .collect()
    }

    #[test]
    fn heterogeneous_head_layouts_round_trip_exact_bytes() -> Result<()> {
        for repeated in [false, true] {
            let whole = canonical::<cutile::core::bf16>(repeated)?;
            let layouts = [(1, 1, 1), (2, 2, 2), (4, 4, 4), (4, 2, 4), (4, 2, 2)];
            for (sw, sa, se) in layouts {
                let source = assemble::<cutile::core::bf16>(&shards::<cutile::core::bf16>(
                    &whole, sw, sa, se,
                )?)?;
                assert_eq!(source, whole);
                for (dw, da, de) in layouts {
                    let target = shards::<cutile::core::bf16>(&source, dw, da, de)?;
                    assert_eq!(
                        assemble::<cutile::core::bf16>(&target)?,
                        whole,
                        "source {sw}/{sa}/{se} -> destination {dw}/{da}/{de}"
                    );
                }
            }
        }
        let full = canonical::<f32>(true)?;
        assert_eq!(assemble::<f32>(&shards::<f32>(&full, 4, 4, 2)?)?, full);
        Ok(())
    }

    #[test]
    fn real_geometry_matches_independent_head_offsets() -> Result<()> {
        let whole = canonical::<cutile::core::bf16>(false)?;
        let [conv, recurrent] = tensors(&whole.layers[0]);
        let [k, v] = tensors(&whole.layers[1]);
        assert_eq!(conv.shape, [3, 8192]);
        assert_eq!(recurrent.shape, [4096, 128]);
        for rank in 0..4 {
            let shard = split::<cutile::core::bf16>(
                &whole,
                Partition {
                    size: 4,
                    attention_size: 4,
                    ep_size: 4,
                    rank,
                },
            )?;
            let [local_conv, local_recurrent] = tensors(&shard.layers[0]);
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
            for (local, global) in tensors(&shard.layers[1]).into_iter().zip([k, v]) {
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
        assert!(assemble::<f32>(&parts[..3]).is_err());
        let StateLayer::Delta { conv, .. } = &mut Arc::get_mut(&mut parts[1]).unwrap().layers[0]
        else {
            unreachable!()
        };
        conv.bytes[0] ^= 1;
        assert!(assemble::<f32>(&parts)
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
            assemble::<f32>(&parts).is_err(),
            "invalid head metadata must fail before slice arithmetic"
        );
        Ok(())
    }
}
