pub(super) use ops::*;

#[cutile::module]
mod ops {
    use cutile::core::*;

    pub(in crate::runner::model::qwen3_5) const CONV_KERNEL_SIZE: i32 = 4;
    pub(in crate::runner::model::qwen3_5) const CONV_HISTORY_LEN: i32 = CONV_KERNEL_SIZE - 1;
    const CONV_STATE_TILE_ROWS: i32 = 4;
    pub(in crate::runner::model::qwen3_5) const POINTWISE_COLUMNS: i32 = 128;
    pub(in crate::runner::model::qwen3_5) const DELTA_VALUE_COLUMNS: i32 = 32;
    pub(in crate::runner::model::qwen3_5) const EXPERT_OUTPUT_COLUMNS: i32 = 32;
    const EXPERT_REDUCTION_COLUMNS: i32 = 64;

    unsafe fn store_values<T: ElementType, const M: i32, const N: i32>(
        out: *mut T,
        value: Tile<T, { [M, N] }>,
        row: i32,
        column: i32,
        width: i32,
    ) {
        let rows: Tile<i32, { [M] }> = iota(shape![M]);
        let columns: Tile<i32, { [N] }> = iota(shape![N]);
        let offsets = ((rows + row.broadcast(shape![M])) * width.broadcast(shape![M]))
            .reshape(shape![M, 1])
            .broadcast(shape![M, N])
            + (columns + column.broadcast(shape![N]))
                .reshape(shape![1, N])
                .broadcast(shape![M, N]);
        let base = pointer_to_tile(out);
        let base = base.reshape(shape![1, 1]);
        let base = base.broadcast(shape![M, N]);
        let destination = base.offset_tile(offsets);
        store_ptr_tko(
            destination,
            value,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            Latency::<1>,
        );
    }

    unsafe fn store_f32<const M: i32, const N: i32>(
        out: PointerTile<*mut f32, { [] }>,
        value: Tile<f32, { [M, N] }>,
        row: i32,
        column: i32,
        width: i32,
    ) {
        let rows: Tile<i32, { [M] }> = iota(shape![M]);
        let columns: Tile<i32, { [N] }> = iota(shape![N]);
        let offsets = ((rows + row.broadcast(shape![M])) * width.broadcast(shape![M]))
            .reshape(shape![M, 1])
            .broadcast(shape![M, N])
            + (columns + column.broadcast(shape![N]))
                .reshape(shape![1, N])
                .broadcast(shape![M, N]);
        let base = out;
        let base = base.reshape(shape![1, 1]);
        let base = base.broadcast(shape![M, N]);
        let destination = base.offset_tile(offsets);
        store_ptr_tko(
            destination,
            value,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            Latency::<1>,
        );
    }

    #[cutile::entry()]
    pub(super) fn cast_from_f32<T: ElementType>(
        out: &mut Tensor<T, { [1, POINTWISE_COLUMNS] }>,
        input: &Tensor<f32, { [-1, -1] }>,
    ) {
        let p = get_tile_block_id();
        let value: Tile<T, { [1, POINTWISE_COLUMNS] }> = convert_tile(
            input
                .partition(shape![1, POINTWISE_COLUMNS])
                .load([p.0, p.1]),
        );
        out.store(value);
    }

    #[cutile::entry()]
    pub(super) fn last_row<T: ElementType>(
        out: &mut Tensor<T, { [1, POINTWISE_COLUMNS] }>,
        x: &Tensor<T, { [-1, -1] }>,
    ) {
        out.store(
            x.partition(shape![1, POINTWISE_COLUMNS])
                .load([x.shape()[0] - 1, program_id(1)]),
        );
    }

    #[cutile::entry()]
    pub(super) unsafe fn concat_2h<T: ElementType, const H: i32>(
        out: *mut T,
        left: &Tensor<T, { [-1, H] }>,
        right: &Tensor<T, { [-1, H] }>,
    ) {
        let p = get_tile_block_id();
        let a = left.partition(shape![1, POINTWISE_COLUMNS]).load([p.0, p.1]);
        let b = right
            .partition(shape![1, POINTWISE_COLUMNS])
            .load([p.0, p.1]);
        store_values::<T, 1, POINTWISE_COLUMNS>(out, a, p.0, p.1 * POINTWISE_COLUMNS, 2 * H);
        store_values::<T, 1, POINTWISE_COLUMNS>(out, b, p.0, H + p.1 * POINTWISE_COLUMNS, 2 * H);
    }

    #[cutile::entry()]
    pub(super) fn norm<T: ElementType, const D: i32, const ZERO_CENTERED: bool>(
        out: &mut Tensor<T, { [1, D] }>,
        x: &Tensor<T, { [-1, D] }>,
        w: &Tensor<f32, { [D] }>,
        eps: f32,
    ) {
        let one: Tile<f32, { [1, D] }> = constant(1.0f32, shape![1, D]);
        let width: f32 = convert_scalar(D);
        let x: Tile<f32, { [1, D] }> =
            convert_tile(x.partition(shape![1, D]).load([program_id(0), 0]));
        let sum: Tile<f32, { [1] }> = reduce_sum(x * x, 1);
        let mean = sum.reshape(shape![1, 1]) / width.broadcast(shape![1, 1]);
        let mut weight = w.partition(shape![D]).load([0]).reshape(shape![1, D]);

        if ZERO_CENTERED {
            weight = weight + one;
        }
        let result: Tile<T, { [1, D] }> = convert_tile(
            x * rsqrt(mean + eps.broadcast(shape![1, 1]), ftz::Disabled).broadcast(shape![1, D])
                * weight,
        );
        out.store(result);
    }

    fn graph_word(metadata: &Tensor<u64, { [-1] }>, index: i32) -> i32 {
        let value: Tile<i32, { [1] }> = trunci(
            metadata.partition(shape![1]).load([index]),
            overflow::NoUnsignedWrap,
        );
        tile_to_scalar(value.reshape(shape![]))
    }

    #[cutile::entry()]
    pub(super) unsafe fn conv<T: ElementType, const C: i32>(
        out: *mut T,
        state: *mut T,
        x: &Tensor<T, { [-1, C] }>,
        weight: &Tensor<T, { [CONV_KERNEL_SIZE, C] }>,
    ) {
        conv_impl::<T, C>(out, pointer_to_tile(state), x, weight);
    }

    /// Non-destructive speculative verify conv1d: reads initial history from
    /// `live_state` without mutating it, writing each step's post-token history
    /// into `snapshots[row, 0..CONV_HISTORY_LEN, 0..C]`.
    #[cutile::entry()]
    pub(super) unsafe fn conv_verify<T: ElementType, const C: i32>(
        out: *mut T,
        live_state: *const T,
        snapshots: *mut T,
        x: &Tensor<T, { [-1, C] }>,
        weight: &Tensor<T, { [CONV_KERNEL_SIZE, C] }>,
    ) {
        let one: Tile<f32, { [1, POINTWISE_COLUMNS] }> =
            constant(1.0f32, shape![1, POINTWISE_COLUMNS]);
        let zero: Tile<f32, { [1, POINTWISE_COLUMNS] }> =
            constant(0.0f32, shape![1, POINTWISE_COLUMNS]);
        let block = program_id(1);
        let channels: Tile<i32, { [POINTWISE_COLUMNS] }> = iota(shape![POINTWISE_COLUMNS]);
        let base = pointer_to_tile(live_state);
        let base = base.reshape(shape![1]);
        let base = base.broadcast(shape![POINTWISE_COLUMNS]);
        let offsets = channels + (block * POINTWISE_COLUMNS).broadcast(shape![POINTWISE_COLUMNS]);
        let source = base.offset_tile(offsets);
        let (s0, _t): (Tile<T, { [POINTWISE_COLUMNS] }>, Token) = load_ptr_tko(
            source,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            None,
            Latency::<1>,
        );
        let source = base.offset_tile(offsets + C.broadcast(shape![POINTWISE_COLUMNS]));
        let (s1, _t): (Tile<T, { [POINTWISE_COLUMNS] }>, Token) = load_ptr_tko(
            source,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            None,
            Latency::<1>,
        );
        let source = base.offset_tile(offsets + (2 * C).broadcast(shape![POINTWISE_COLUMNS]));
        let (s2, _t): (Tile<T, { [POINTWISE_COLUMNS] }>, Token) = load_ptr_tko(
            source,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            None,
            Latency::<1>,
        );
        let mut s0 = s0.reshape(shape![1, POINTWISE_COLUMNS]);
        let mut s1 = s1.reshape(shape![1, POINTWISE_COLUMNS]);
        let mut s2 = s2.reshape(shape![1, POINTWISE_COLUMNS]);
        let w0: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(
            weight
                .partition(shape![1, POINTWISE_COLUMNS])
                .load([0, block]),
        );
        let w1: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(
            weight
                .partition(shape![1, POINTWISE_COLUMNS])
                .load([1, block]),
        );
        let w2: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(
            weight
                .partition(shape![1, POINTWISE_COLUMNS])
                .load([2, block]),
        );
        let w3: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(
            weight
                .partition(shape![1, POINTWISE_COLUMNS])
                .load([CONV_HISTORY_LEN, block]),
        );
        for row in 0..x.shape()[0] {
            let current = x.partition(shape![1, POINTWISE_COLUMNS]).load([row, block]);
            let a: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(s0);
            let b: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(s1);
            let c: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(s2);
            let d: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(current);
            let y = a * w0 + b * w1 + c * w2 + d * w3;
            let result: Tile<T, { [1, POINTWISE_COLUMNS] }> =
                convert_tile(y / (one + exp(zero - y)));
            store_values::<T, 1, POINTWISE_COLUMNS>(out, result, row, block * POINTWISE_COLUMNS, C);
            s0 = s1;
            s1 = s2;
            s2 = current;
            let snap_row = row * CONV_HISTORY_LEN;
            store_values::<T, 1, POINTWISE_COLUMNS>(
                snapshots,
                s0,
                snap_row,
                block * POINTWISE_COLUMNS,
                C,
            );
            store_values::<T, 1, POINTWISE_COLUMNS>(
                snapshots,
                s1,
                snap_row + 1,
                block * POINTWISE_COLUMNS,
                C,
            );
            store_values::<T, 1, POINTWISE_COLUMNS>(
                snapshots,
                s2,
                snap_row + 2,
                block * POINTWISE_COLUMNS,
                C,
            );
        }
    }

    #[cutile::entry()]
    pub(super) unsafe fn conv_graph<T: ElementType, const C: i32>(
        out: *mut T,
        metadata: &Tensor<u64, { [-1] }>,
        index: i32,
        x: &Tensor<T, { [-1, C] }>,
        weight: &Tensor<T, { [CONV_KERNEL_SIZE, C] }>,
    ) {
        let address = metadata
            .partition(shape![1])
            .load([2 + index * 2])
            .reshape(shape![]);
        // Match eager pointer specialization; the host validates allocated state alignment.
        let address = assume_div_by::<_, 16>(address);
        let state: PointerTile<*mut T, { [] }> = int_to_ptr(address);
        conv_impl::<T, C>(out, state, x, weight);
    }

    #[cutile::entry()]
    pub(super) unsafe fn delta<
        T: ElementType,
        const KH: i32,
        const VH: i32,
        const K: i32,
        const V: i32,
    >(
        out: *mut T,
        state: *mut f32,
        qkv: &Tensor<T, { [-1, -1] }>,
        a: &Tensor<T, { [-1, VH] }>,
        b: &Tensor<T, { [-1, VH] }>,
        a_log: &Tensor<f32, { [VH] }>,
        dt: &Tensor<f32, { [VH] }>,
    ) {
        delta_impl::<T, KH, VH, K, V>(out, pointer_to_tile(state), qkv, a, b, a_log, dt);
    }

    /// Non-destructive speculative verify GDN recurrence: reads initial state from
    /// `live_state` without mutating it, writing each step's post-token recurrent
    /// matrix into `snapshots[row, 0..VH*K, 0..V]`.
    #[cutile::entry()]
    pub(super) unsafe fn delta_verify<
        T: ElementType,
        const KH: i32,
        const VH: i32,
        const K: i32,
        const V: i32,
    >(
        out: *mut T,
        live_state: *const f32,
        snapshots: *mut f32,
        qkv: &Tensor<T, { [-1, -1] }>,
        a: &Tensor<T, { [-1, VH] }>,
        b: &Tensor<T, { [-1, VH] }>,
        a_log: &Tensor<f32, { [VH] }>,
        dt: &Tensor<f32, { [VH] }>,
    ) {
        let epsilon: Tile<f32, { [1] }> = constant(1e-6f32, shape![1]);
        let zero: Tile<f32, { [1] }> = constant(0.0f32, shape![1]);
        let one: Tile<f32, { [1] }> = constant(1.0f32, shape![1]);
        let width: f32 = convert_scalar(K);
        let head = program_id(0);
        let column = program_id(1);
        let key_head = head / (VH / KH);
        let keys: Tile<i32, { [K] }> = iota(shape![K]);
        let values: Tile<i32, { [DELTA_VALUE_COLUMNS] }> = iota(shape![DELTA_VALUE_COLUMNS]);
        let offsets = (keys * V.broadcast(shape![K]) + (head * K * V).broadcast(shape![K]))
            .reshape(shape![K, 1])
            .broadcast(shape![K, DELTA_VALUE_COLUMNS])
            + (values + (column * DELTA_VALUE_COLUMNS).broadcast(shape![DELTA_VALUE_COLUMNS]))
                .reshape(shape![1, DELTA_VALUE_COLUMNS])
                .broadcast(shape![K, DELTA_VALUE_COLUMNS]);
        let live_base = pointer_to_tile(live_state);
        let live_base = live_base.reshape(shape![1, 1]);
        let live_base = live_base.broadcast(shape![K, DELTA_VALUE_COLUMNS]);
        let source = live_base.offset_tile(offsets);
        let (mut s, _t): (Tile<f32, { [K, DELTA_VALUE_COLUMNS] }>, Token) = load_ptr_tko(
            source,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            None,
            Latency::<1>,
        );
        let snap_base = pointer_to_tile(snapshots);
        let snap_base = snap_base.reshape(shape![1, 1]);
        let snap_base = snap_base.broadcast(shape![K, DELTA_VALUE_COLUMNS]);
        let step_stride = VH * K * V;
        let al = a_log.partition(shape![1]).load([head]).reshape(shape![1]);
        let bias = dt.partition(shape![1]).load([head]).reshape(shape![1]);
        for row in 0..qkv.shape()[0] {
            let q: Tile<f32, { [K] }> = convert_tile(
                qkv.partition(shape![1, K])
                    .load([row, key_head])
                    .reshape(shape![K]),
            );
            let k: Tile<f32, { [K] }> = convert_tile(
                qkv.partition(shape![1, K])
                    .load([row, KH + key_head])
                    .reshape(shape![K]),
            );
            let qsum: Tile<f32, { [1] }> = reduce_sum(q * q, 0);
            let qsum = qsum.reshape(shape![1]);
            let ksum: Tile<f32, { [1] }> = reduce_sum(k * k, 0);
            let ksum = ksum.reshape(shape![1]);

            let q = q * rsqrt(qsum + epsilon, ftz::Disabled).broadcast(shape![K])
                / sqrt(
                    width.broadcast(shape![K]),
                    rounding::NearestEven,
                    ftz::Disabled,
                );
            let k = k * rsqrt(ksum + epsilon, ftz::Disabled).broadcast(shape![K]);
            let av: Tile<f32, { [1] }> = convert_tile(
                a.partition(shape![1, 1])
                    .load([row, head])
                    .reshape(shape![1]),
            );
            let bv: Tile<f32, { [1] }> = convert_tile(
                b.partition(shape![1, 1])
                    .load([row, head])
                    .reshape(shape![1]),
            );
            let av = av + bias;
            let softplus = max_tile(av, zero) + log(one + exp(zero - absf(av)));
            let decay = exp(zero - exp(al) * softplus);
            let beta_bf: Tile<T, { [1] }> = convert_tile(one / (one + exp(zero - bv)));
            let beta: Tile<f32, { [1] }> = convert_tile(beta_bf);
            s = s * decay
                .reshape(shape![1, 1])
                .broadcast(shape![K, DELTA_VALUE_COLUMNS]);
            let memory: Tile<f32, { [DELTA_VALUE_COLUMNS] }> = reduce_sum(
                s * k
                    .reshape(shape![K, 1])
                    .broadcast(shape![K, DELTA_VALUE_COLUMNS]),
                0,
            );
            let v: Tile<f32, { [DELTA_VALUE_COLUMNS] }> = convert_tile(
                qkv.partition(shape![1, DELTA_VALUE_COLUMNS])
                    .load([
                        row,
                        2 * KH * K / DELTA_VALUE_COLUMNS + head * V / DELTA_VALUE_COLUMNS + column,
                    ])
                    .reshape(shape![DELTA_VALUE_COLUMNS]),
            );
            let update = (v - memory) * beta.broadcast(shape![DELTA_VALUE_COLUMNS]);
            s = s + k
                .reshape(shape![K, 1])
                .broadcast(shape![K, DELTA_VALUE_COLUMNS])
                * update
                    .reshape(shape![1, DELTA_VALUE_COLUMNS])
                    .broadcast(shape![K, DELTA_VALUE_COLUMNS]);
            let y: Tile<f32, { [DELTA_VALUE_COLUMNS] }> = reduce_sum(
                s * q
                    .reshape(shape![K, 1])
                    .broadcast(shape![K, DELTA_VALUE_COLUMNS]),
                0,
            );
            let result: Tile<T, { [1, DELTA_VALUE_COLUMNS] }> =
                convert_tile(y.reshape(shape![1, DELTA_VALUE_COLUMNS]));
            store_values::<T, 1, DELTA_VALUE_COLUMNS>(
                out,
                result,
                row,
                head * V + column * DELTA_VALUE_COLUMNS,
                VH * V,
            );
            let snap_dst = snap_base.offset_tile(
                offsets + (row * step_stride).broadcast(shape![K, DELTA_VALUE_COLUMNS]),
            );
            store_ptr_tko(
                snap_dst,
                s,
                ordering::Weak,
                None::<scope::TileBlock>,
                None,
                None,
                Latency::<1>,
            );
        }
    }

    #[cutile::entry()]
    pub(super) unsafe fn delta_graph<
        T: ElementType,
        const KH: i32,
        const VH: i32,
        const K: i32,
        const V: i32,
    >(
        out: *mut T,
        metadata: &Tensor<u64, { [-1] }>,
        index: i32,
        qkv: &Tensor<T, { [-1, -1] }>,
        a: &Tensor<T, { [-1, VH] }>,
        b: &Tensor<T, { [-1, VH] }>,
        a_log: &Tensor<f32, { [VH] }>,
        dt: &Tensor<f32, { [VH] }>,
    ) {
        let address = metadata
            .partition(shape![1])
            .load([3 + index * 2])
            .reshape(shape![]);
        // Match eager pointer specialization; the host validates allocated state alignment.
        let address = assume_div_by::<_, 16>(address);
        let state: PointerTile<*mut f32, { [] }> = int_to_ptr(address);
        delta_impl::<T, KH, VH, K, V>(out, state, qkv, a, b, a_log, dt);
    }

    #[cutile::entry()]
    pub(super) unsafe fn qk<T: ElementType, const D: i32, const R: i32, const GATED: bool>(
        out: *mut T,
        x: &Tensor<T, { [-1, -1] }>,
        w: &Tensor<f32, { [D] }>,
        frequencies: &Tensor<f32, { [R] }>,
        eps: f32,
        position: i32,
        heads: i32,
        destination: i32,
    ) {
        qk_impl::<T, D, R, GATED>(out, x, w, frequencies, eps, position, heads, destination);
    }

    #[cutile::entry()]
    pub(super) unsafe fn qk_graph<T: ElementType, const D: i32, const R: i32, const GATED: bool>(
        out: *mut T,
        x: &Tensor<T, { [-1, -1] }>,
        w: &Tensor<f32, { [D] }>,
        frequencies: &Tensor<f32, { [R] }>,
        eps: f32,
        metadata: &Tensor<u64, { [-1] }>,
        heads: i32,
    ) {
        qk_impl::<T, D, R, GATED>(
            out,
            x,
            w,
            frequencies,
            eps,
            graph_word(metadata, 0),
            heads,
            0,
        );
    }

    #[cutile::entry(optimization_hints = (sm_120 = (occupancy = 2,),))]
    pub(super) unsafe fn gqa_attention<
        T: ElementType,
        const D: i32,
        const QH: i32,
        const KVH: i32,
        const POOLED: bool,
    >(
        out: &mut Tensor<T, { [1, D] }>,
        q: &Tensor<T, { [-1, -1] }>,
        k: &Tensor<T, { [-1, -1] }>,
        v: &Tensor<T, { [-1, -1] }>,
        gate: &Tensor<T, { [-1, -1] }>,
        start: i32,
        table: *const i32,
        offset: i32,
    ) {
        gqa_attention_impl::<T, D, QH, KVH, POOLED, 32>(out, q, k, v, gate, start, table, offset);
    }

    #[cutile::entry(optimization_hints = (sm_120 = (occupancy = 2,),))]
    pub(super) unsafe fn gqa_graph<T: ElementType, const D: i32, const QH: i32, const KVH: i32>(
        out: &mut Tensor<T, { [1, D] }>,
        q: &Tensor<T, { [-1, -1] }>,
        k: &Tensor<T, { [-1, -1] }>,
        v: &Tensor<T, { [-1, -1] }>,
        gate: &Tensor<T, { [-1, -1] }>,
        metadata: &Tensor<u64, { [-1] }>,
        table: *const i32,
    ) {
        gqa_attention_impl::<T, D, QH, KVH, true, 32>(
            out,
            q,
            k,
            v,
            gate,
            graph_word(metadata, 0),
            table,
            graph_word(metadata, 1),
        );
    }

    #[cutile::entry()]
    pub(super) unsafe fn cache_decode<T: ElementType, const D: i32>(
        out_k: *mut T,
        out_v: *mut T,
        k: &Tensor<T, { [-1, -1] }>,
        v: &Tensor<T, { [-1, -1] }>,
        table: &Tensor<i32, { [-1, -1] }>,
        metadata: &Tensor<u64, { [-1] }>,
    ) {
        let offset = graph_word(metadata, 1) + graph_word(metadata, 0);
        let base = pointer_to_tile(table.as_ptr());
        let base = base.offset(offset);
        let (slot, _token): (Tile<i32, { [] }>, Token) = load_ptr_tko(
            base,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            None,
            Latency::<1>,
        );
        let slot: i32 = tile_to_scalar(slot);
        let head = program_id(1);
        store_values::<T, 1, D>(
            out_k,
            k.partition(shape![1, D]).load([0, head]),
            slot,
            head * D,
            k.shape()[1],
        );
        store_values::<T, 1, D>(
            out_v,
            v.partition(shape![1, D]).load([0, head]),
            slot,
            head * D,
            v.shape()[1],
        );
    }

    /// Keep the previous three raw projections; convolution precedes SiLU.
    unsafe fn conv_impl<T: ElementType, const C: i32>(
        out: *mut T,
        state: PointerTile<*mut T, { [] }>,
        x: &Tensor<T, { [-1, C] }>,
        weight: &Tensor<T, { [CONV_KERNEL_SIZE, C] }>,
    ) {
        let one: Tile<f32, { [1, POINTWISE_COLUMNS] }> =
            constant(1.0f32, shape![1, POINTWISE_COLUMNS]);
        let zero: Tile<f32, { [1, POINTWISE_COLUMNS] }> =
            constant(0.0f32, shape![1, POINTWISE_COLUMNS]);
        let block = program_id(1);
        let channels: Tile<i32, { [POINTWISE_COLUMNS] }> = iota(shape![POINTWISE_COLUMNS]);
        let base = state;
        let base = base.reshape(shape![1]);
        let base = base.broadcast(shape![POINTWISE_COLUMNS]);
        let offsets = channels + (block * POINTWISE_COLUMNS).broadcast(shape![POINTWISE_COLUMNS]);
        let source = base.offset_tile(offsets);
        let (s0, _t): (Tile<T, { [POINTWISE_COLUMNS] }>, Token) = load_ptr_tko(
            source,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            None,
            Latency::<1>,
        );
        let source = base.offset_tile(offsets + C.broadcast(shape![POINTWISE_COLUMNS]));
        let (s1, _t): (Tile<T, { [POINTWISE_COLUMNS] }>, Token) = load_ptr_tko(
            source,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            None,
            Latency::<1>,
        );
        let source = base.offset_tile(offsets + (2 * C).broadcast(shape![POINTWISE_COLUMNS]));
        let (s2, _t): (Tile<T, { [POINTWISE_COLUMNS] }>, Token) = load_ptr_tko(
            source,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            None,
            Latency::<1>,
        );
        let previous1 = s1.reshape(shape![1, POINTWISE_COLUMNS]);
        let previous2 = s2.reshape(shape![1, POINTWISE_COLUMNS]);
        let mut s0 = s0.reshape(shape![1, POINTWISE_COLUMNS]);
        let mut s1 = previous1;
        let mut s2 = previous2;
        let w0: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(
            weight
                .partition(shape![1, POINTWISE_COLUMNS])
                .load([0, block]),
        );
        let w1: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(
            weight
                .partition(shape![1, POINTWISE_COLUMNS])
                .load([1, block]),
        );
        let w2: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(
            weight
                .partition(shape![1, POINTWISE_COLUMNS])
                .load([2, block]),
        );
        let w3: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(
            weight
                .partition(shape![1, POINTWISE_COLUMNS])
                .load([CONV_HISTORY_LEN, block]),
        );
        // Build the raw suffix before shifting loop carries: cuTile 0.4 otherwise
        // saves the final carry into all three history planes.
        let count = x.shape()[0];
        let next0 = if count >= CONV_HISTORY_LEN {
            x.partition(shape![1, POINTWISE_COLUMNS])
                .load([count - CONV_HISTORY_LEN, block])
        } else if count == 2 {
            previous2
        } else {
            previous1
        };
        let next1 = if count >= 2 {
            x.partition(shape![1, POINTWISE_COLUMNS])
                .load([count - 2, block])
        } else {
            previous2
        };
        let next2 = x
            .partition(shape![1, POINTWISE_COLUMNS])
            .load([count - 1, block]);
        let planes: Tile<i32, { [CONV_STATE_TILE_ROWS] }> = iota(shape![CONV_STATE_TILE_ROWS]);
        let first = eq_tile(planes, 0i32.broadcast(shape![CONV_STATE_TILE_ROWS]))
            .reshape(shape![CONV_STATE_TILE_ROWS, 1])
            .broadcast(shape![CONV_STATE_TILE_ROWS, POINTWISE_COLUMNS]);
        let second = eq_tile(planes, 1i32.broadcast(shape![CONV_STATE_TILE_ROWS]))
            .reshape(shape![CONV_STATE_TILE_ROWS, 1])
            .broadcast(shape![CONV_STATE_TILE_ROWS, POINTWISE_COLUMNS]);
        let values = select(
            first,
            next0.broadcast(shape![CONV_STATE_TILE_ROWS, POINTWISE_COLUMNS]),
            select(
                second,
                next1.broadcast(shape![CONV_STATE_TILE_ROWS, POINTWISE_COLUMNS]),
                next2.broadcast(shape![CONV_STATE_TILE_ROWS, POINTWISE_COLUMNS]),
            ),
        );
        let offsets = (planes * C.broadcast(shape![CONV_STATE_TILE_ROWS]))
            .reshape(shape![CONV_STATE_TILE_ROWS, 1])
            .broadcast(shape![CONV_STATE_TILE_ROWS, POINTWISE_COLUMNS])
            + (channels + (block * POINTWISE_COLUMNS).broadcast(shape![POINTWISE_COLUMNS]))
                .reshape(shape![1, POINTWISE_COLUMNS])
                .broadcast(shape![CONV_STATE_TILE_ROWS, POINTWISE_COLUMNS]);
        let valid = lt_tile(
            planes,
            CONV_HISTORY_LEN.broadcast(shape![CONV_STATE_TILE_ROWS]),
        )
        .reshape(shape![CONV_STATE_TILE_ROWS, 1])
        .broadcast(shape![CONV_STATE_TILE_ROWS, POINTWISE_COLUMNS]);
        let destination = state;
        let destination = destination.reshape(shape![1, 1]);
        let destination = destination.broadcast(shape![CONV_STATE_TILE_ROWS, POINTWISE_COLUMNS]);
        let destination = destination.offset_tile(offsets);
        for row in 0..x.shape()[0] {
            let current = x.partition(shape![1, POINTWISE_COLUMNS]).load([row, block]);
            let a: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(s0);
            let b: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(s1);
            let c: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(s2);
            let d: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(current);
            let y = a * w0 + b * w1 + c * w2 + d * w3;

            let result: Tile<T, { [1, POINTWISE_COLUMNS] }> =
                convert_tile(y / (one + exp(zero - y)));
            store_values::<T, 1, POINTWISE_COLUMNS>(out, result, row, block * POINTWISE_COLUMNS, C);
            s0 = s1;
            s1 = s2;
            s2 = current;
        }
        store_ptr_tko(
            destination,
            values,
            ordering::Weak,
            None::<scope::TileBlock>,
            Some(valid),
            None,
            Latency::<1>,
        );
    }

    /// One head/value tile owns its FP32 recurrent state across the token loop.
    /// shortcut: sequential recurrence for prefill, add chunk GDN after the correctness baseline.
    unsafe fn delta_impl<
        T: ElementType,
        const KH: i32,
        const VH: i32,
        const K: i32,
        const V: i32,
    >(
        out: *mut T,
        state: PointerTile<*mut f32, { [] }>,
        qkv: &Tensor<T, { [-1, -1] }>,
        a: &Tensor<T, { [-1, VH] }>,
        b: &Tensor<T, { [-1, VH] }>,
        a_log: &Tensor<f32, { [VH] }>,
        dt: &Tensor<f32, { [VH] }>,
    ) {
        let epsilon: Tile<f32, { [1] }> = constant(1e-6f32, shape![1]);
        let zero: Tile<f32, { [1] }> = constant(0.0f32, shape![1]);
        let one: Tile<f32, { [1] }> = constant(1.0f32, shape![1]);
        let width: f32 = convert_scalar(K);
        let head = program_id(0);
        let column = program_id(1);
        let key_head = head / (VH / KH);
        let keys: Tile<i32, { [K] }> = iota(shape![K]);
        let values: Tile<i32, { [DELTA_VALUE_COLUMNS] }> = iota(shape![DELTA_VALUE_COLUMNS]);
        let offsets = (keys * V.broadcast(shape![K]) + (head * K * V).broadcast(shape![K]))
            .reshape(shape![K, 1])
            .broadcast(shape![K, DELTA_VALUE_COLUMNS])
            + (values + (column * DELTA_VALUE_COLUMNS).broadcast(shape![DELTA_VALUE_COLUMNS]))
                .reshape(shape![1, DELTA_VALUE_COLUMNS])
                .broadcast(shape![K, DELTA_VALUE_COLUMNS]);
        let base = state;
        let base = base.reshape(shape![1, 1]);
        let base = base.broadcast(shape![K, DELTA_VALUE_COLUMNS]);
        let source = base.offset_tile(offsets);
        let (mut s, _t): (Tile<f32, { [K, DELTA_VALUE_COLUMNS] }>, Token) = load_ptr_tko(
            source,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            None,
            Latency::<1>,
        );
        let al = a_log.partition(shape![1]).load([head]).reshape(shape![1]);
        let bias = dt.partition(shape![1]).load([head]).reshape(shape![1]);
        for row in 0..qkv.shape()[0] {
            let q: Tile<f32, { [K] }> = convert_tile(
                qkv.partition(shape![1, K])
                    .load([row, key_head])
                    .reshape(shape![K]),
            );
            let k: Tile<f32, { [K] }> = convert_tile(
                qkv.partition(shape![1, K])
                    .load([row, KH + key_head])
                    .reshape(shape![K]),
            );
            let qsum: Tile<f32, { [1] }> = reduce_sum(q * q, 0);
            let qsum = qsum.reshape(shape![1]);
            let ksum: Tile<f32, { [1] }> = reduce_sum(k * k, 0);
            let ksum = ksum.reshape(shape![1]);

            let q = q * rsqrt(qsum + epsilon, ftz::Disabled).broadcast(shape![K])
                / sqrt(
                    width.broadcast(shape![K]),
                    rounding::NearestEven,
                    ftz::Disabled,
                );

            let k = k * rsqrt(ksum + epsilon, ftz::Disabled).broadcast(shape![K]);
            let av: Tile<f32, { [1] }> = convert_tile(
                a.partition(shape![1, 1])
                    .load([row, head])
                    .reshape(shape![1]),
            );
            let bv: Tile<f32, { [1] }> = convert_tile(
                b.partition(shape![1, 1])
                    .load([row, head])
                    .reshape(shape![1]),
            );
            let av = av + bias;

            let softplus = max_tile(av, zero) + log(one + exp(zero - absf(av)));

            let decay = exp(zero - exp(al) * softplus);

            let beta_bf: Tile<T, { [1] }> = convert_tile(one / (one + exp(zero - bv)));
            let beta: Tile<f32, { [1] }> = convert_tile(beta_bf);
            s = s * decay
                .reshape(shape![1, 1])
                .broadcast(shape![K, DELTA_VALUE_COLUMNS]);
            let memory: Tile<f32, { [DELTA_VALUE_COLUMNS] }> = reduce_sum(
                s * k
                    .reshape(shape![K, 1])
                    .broadcast(shape![K, DELTA_VALUE_COLUMNS]),
                0,
            );
            let v: Tile<f32, { [DELTA_VALUE_COLUMNS] }> = convert_tile(
                qkv.partition(shape![1, DELTA_VALUE_COLUMNS])
                    .load([
                        row,
                        2 * KH * K / DELTA_VALUE_COLUMNS + head * V / DELTA_VALUE_COLUMNS + column,
                    ])
                    .reshape(shape![DELTA_VALUE_COLUMNS]),
            );
            let update = (v - memory) * beta.broadcast(shape![DELTA_VALUE_COLUMNS]);
            s = s + k
                .reshape(shape![K, 1])
                .broadcast(shape![K, DELTA_VALUE_COLUMNS])
                * update
                    .reshape(shape![1, DELTA_VALUE_COLUMNS])
                    .broadcast(shape![K, DELTA_VALUE_COLUMNS]);
            let y: Tile<f32, { [DELTA_VALUE_COLUMNS] }> = reduce_sum(
                s * q
                    .reshape(shape![K, 1])
                    .broadcast(shape![K, DELTA_VALUE_COLUMNS]),
                0,
            );
            let result: Tile<T, { [1, DELTA_VALUE_COLUMNS] }> =
                convert_tile(y.reshape(shape![1, DELTA_VALUE_COLUMNS]));
            store_values::<T, 1, DELTA_VALUE_COLUMNS>(
                out,
                result,
                row,
                head * V + column * DELTA_VALUE_COLUMNS,
                VH * V,
            );
        }
        store_f32::<K, DELTA_VALUE_COLUMNS>(state, s, head * K, column * DELTA_VALUE_COLUMNS, V);
    }

    #[cutile::entry()]
    pub(super) fn gated_norm<T: ElementType, const D: i32>(
        out: &mut Tensor<T, { [1, D] }>,
        x: &Tensor<T, { [-1, D] }>,
        z: &Tensor<T, { [-1, D] }>,
        w: &Tensor<f32, { [D] }>,
        eps: f32,
    ) {
        let one: Tile<f32, { [1, D] }> = constant(1.0f32, shape![1, D]);
        let zero: Tile<f32, { [1, D] }> = constant(0.0f32, shape![1, D]);
        let width: f32 = convert_scalar(D);
        let row = program_id(0);
        let x: Tile<f32, { [1, D] }> = convert_tile(x.partition(shape![1, D]).load([row, 0]));
        let sum: Tile<f32, { [1] }> = reduce_sum(x * x, 1);
        let mean = sum.reshape(shape![1, 1]) / width.broadcast(shape![1, 1]);
        let n: Tile<T, { [1, D] }> = convert_tile(
            x * rsqrt(mean + eps.broadcast(shape![1, 1]), ftz::Disabled).broadcast(shape![1, D]),
        );
        let n: Tile<f32, { [1, D] }> = convert_tile(n);
        let z: Tile<f32, { [1, D] }> = convert_tile(z.partition(shape![1, D]).load([row, 0]));

        let result: Tile<T, { [1, D] }> = convert_tile(
            n * w.partition(shape![D]).load([0]).reshape(shape![1, D]) * z / (one + exp(zero - z)),
        );
        out.store(result);
    }

    /// Text positions share all three mRoPE axes, reducing to partial split-half RoPE.
    unsafe fn qk_impl<T: ElementType, const D: i32, const R: i32, const GATED: bool>(
        out: *mut T,
        x: &Tensor<T, { [-1, -1] }>,
        w: &Tensor<f32, { [D] }>,
        frequencies: &Tensor<f32, { [R] }>,
        eps: f32,
        position: i32,
        heads: i32,
        destination: i32,
    ) {
        let one: Tile<f32, { [D] }> = constant(1.0f32, shape![D]);
        let negative_one: Tile<f32, { [D] }> = constant(-1.0f32, shape![D]);
        let width: f32 = convert_scalar(D);
        let row = program_id(0);
        let head = program_id(1);
        let stride = if GATED { 2 } else { 1 };
        let raw: Tile<f32, { [D] }> = convert_tile(
            x.partition(shape![1, D])
                .load([row, head * stride])
                .reshape(shape![D]),
        );
        let sum: Tile<f32, { [1] }> = reduce_sum(raw * raw, 0);
        let sum = sum.reshape(shape![1]);
        let mean = sum / width.broadcast(shape![1]);
        let inv = rsqrt(mean + eps.broadcast(shape![1]), ftz::Disabled).broadcast(shape![D]);

        let n: Tile<T, { [D] }> =
            convert_tile(raw * inv * (w.partition(shape![D]).load([0]) + one));
        let n: Tile<f32, { [D] }> = convert_tile(n);
        let ids: Tile<i32, { [D] }> = iota(shape![D]);
        let shifted = select(
            lt_tile(ids, (R / 2).broadcast(shape![D])),
            ids + (R / 2).broadcast(shape![D]),
            ids - (R / 2).broadcast(shape![D]),
        );
        let valid = lt_tile(ids, R.broadcast(shape![D]));
        let base = pointer_to_tile(x.as_ptr());
        let base = base.reshape(shape![1]);
        let base = base.broadcast(shape![D]);
        let offsets = shifted + (row * x.shape()[1] + head * stride * D).broadcast(shape![D]);
        let source = base.offset_tile(offsets);
        let (other, _t): (Tile<T, { [D] }>, Token) = load_ptr_tko(
            source,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            None,
            Latency::<1>,
        );
        let wb = pointer_to_tile(w.as_ptr());
        let wb = wb.reshape(shape![1]);
        let wb = wb.broadcast(shape![D]);
        let source = wb.offset_tile(shifted);
        let (other_w, _t): (Tile<f32, { [D] }>, Token) = load_ptr_tko(
            source,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            None,
            Latency::<1>,
        );
        let other: Tile<f32, { [D] }> = convert_tile(other);

        let other: Tile<T, { [D] }> = convert_tile(other * inv * (other_w + one));
        let other: Tile<f32, { [D] }> = convert_tile(other);
        let freq_ids = ids % (R / 2).broadcast(shape![D]);
        let fb = pointer_to_tile(frequencies.as_ptr());
        let fb = fb.reshape(shape![1]);
        let fb = fb.broadcast(shape![D]);
        let source = fb.offset_tile(freq_ids);
        let (freq, _t): (Tile<f32, { [D] }>, Token) = load_ptr_tko(
            source,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            None,
            Latency::<1>,
        );
        let absolute_position: f32 = convert_scalar(position + row);
        let angle = freq * absolute_position.broadcast(shape![D]);
        // Match storage-dtype RoPE operands/products, including the final rounded sum.
        let c: Tile<T, { [D] }> = convert_tile(cos(angle));
        let sn: Tile<T, { [D] }> = convert_tile(sin(angle));
        let c: Tile<f32, { [D] }> = convert_tile(c);
        let sn: Tile<f32, { [D] }> = convert_tile(sn);

        let sign = select(
            lt_tile(ids, (R / 2).broadcast(shape![D])),
            negative_one,
            one,
        );
        let left: Tile<T, { [D] }> = convert_tile(n * c);
        let right: Tile<T, { [D] }> = convert_tile(other * sign * sn);
        let left: Tile<f32, { [D] }> = convert_tile(left);
        let right: Tile<f32, { [D] }> = convert_tile(right);
        let result: Tile<T, { [1, D] }> =
            convert_tile(select(valid, left + right, n).reshape(shape![1, D]));
        store_values::<T, 1, D>(out, result, destination + row, head * D, heads * D);
    }

    #[cutile::entry()]
    pub(super) unsafe fn cache_v<T: ElementType, const D: i32>(
        out: *mut T,
        x: &Tensor<T, { [-1, -1] }>,
        start: i32,
    ) {
        let p = get_tile_block_id();
        let value = x.partition(shape![1, D]).load([p.0, p.1]);
        store_values::<T, 1, D>(out, value, start + p.0, p.1 * D, x.shape()[1]);
    }

    unsafe fn gqa_attention_impl<
        T: ElementType,
        const D: i32,
        const QH: i32,
        const KVH: i32,
        const POOLED: bool,
        const BK: i32,
    >(
        out: &mut Tensor<T, { [1, D] }>,
        q: &Tensor<T, { [-1, -1] }>,
        k: &Tensor<T, { [-1, -1] }>,
        v: &Tensor<T, { [-1, -1] }>,
        q_gate: &Tensor<T, { [-1, -1] }>,
        start: i32,
        table: *const i32,
        table_offset: i32,
    ) {
        let row = program_id(0);
        let head = program_id(1);
        let kv_head = head / (QH / KVH);
        let query: Tile<f32, { [1, D] }> =
            convert_tile(q.partition(shape![1, D]).load([row, head]));
        let query: Tile<f32, { [BK, D] }> = query.broadcast(shape![BK, D]);
        let local: Tile<i32, { [BK] }> = iota(shape![BK]);
        let columns: Tile<i32, { [D] }> = iota(shape![D]);
        let columns = columns.reshape(shape![1, D]).broadcast(shape![BK, D]);
        let zero_values: Tile<f32, { [BK, D] }> = constant(0.0f32, shape![BK, D]);
        let negative_infinity: Tile<f32, { [BK] }> = constant(f32::NEG_INFINITY, shape![BK]);
        let width: f32 = convert_scalar(D);
        let divisor = sqrt(
            width.broadcast(shape![BK]),
            rounding::NearestEven,
            ftz::Disabled,
        );
        let table_base = pointer_to_tile(table);
        let table_base = table_base.offset(table_offset);
        let table_base = table_base.reshape(shape![1]);
        let table_base = table_base.broadcast(shape![BK]);
        let kp = pointer_to_tile(k.as_ptr());
        let kp = kp.reshape(shape![1, 1]);
        let kp = kp.broadcast(shape![BK, D]);
        let vp = pointer_to_tile(v.as_ptr());
        let vp = vp.reshape(shape![1, 1]);
        let vp = vp.broadcast(shape![BK, D]);
        let mut maximum: Tile<f32, { [1, 1] }> = constant(f32::NEG_INFINITY, shape![1, 1]);
        let mut denominator: Tile<f32, { [1, 1] }> = constant(0.0f32, shape![1, 1]);
        let mut acc: Tile<f32, { [1, D] }> = constant(0.0f32, shape![1, D]);
        let end = start + row + 1;
        let blocks: i32 = (end + BK - 1) / BK;
        for block in 0..blocks {
            let positions = local + (block * BK).broadcast(shape![BK]);
            let valid = lt_tile(positions, (start + row + 1).broadcast(shape![BK]));
            let mut slots = positions;
            if POOLED {
                let table_ptrs = table_base.offset_tile(positions);
                let (mapped, _token): (Tile<i32, { [BK] }>, Token) = load_ptr_tko(
                    table_ptrs,
                    ordering::Weak,
                    None::<scope::TileBlock>,
                    Some(valid),
                    Some(0i32),
                    None,
                    Latency::<1>,
                );
                slots = mapped;
            }
            let offsets =
                slots * k.shape()[1].broadcast(shape![BK]) + (kv_head * D).broadcast(shape![BK]);
            let offsets = offsets.reshape(shape![BK, 1]).broadcast(shape![BK, D]) + columns;
            let mask = valid.reshape(shape![BK, 1]).broadcast(shape![BK, D]);
            let key_ptrs = kp.offset_tile(offsets);
            let (keys, _token): (Tile<T, { [BK, D] }>, Token) = load_ptr_tko(
                key_ptrs,
                ordering::Weak,
                None::<scope::TileBlock>,
                Some(mask),
                None::<T>,
                None,
                Latency::<1>,
            );
            let keys: Tile<f32, { [BK, D] }> = convert_tile(keys);
            let keys = select(mask, keys, zero_values);
            let dots: Tile<f32, { [BK] }> = reduce_sum(keys * query, 1);
            let dots = dots.reshape(shape![BK]);
            let scores = select(valid, dots / divisor, negative_infinity);
            let block_max: Tile<f32, { [1] }> = reduce_max(scores, 0);
            let next = max_tile(maximum, block_max.reshape(shape![1, 1]));
            let alpha = exp(maximum - next);
            let probabilities = exp(scores - next.reshape(shape![1]).broadcast(shape![BK]));
            let value_ptrs = vp.offset_tile(offsets);
            let (values, _token): (Tile<T, { [BK, D] }>, Token) = load_ptr_tko(
                value_ptrs,
                ordering::Weak,
                None::<scope::TileBlock>,
                Some(mask),
                None::<T>,
                None,
                Latency::<1>,
            );
            let values: Tile<f32, { [BK, D] }> = convert_tile(values);
            let values = select(mask, values, zero_values);
            let weighted = values
                * probabilities
                    .reshape(shape![BK, 1])
                    .broadcast(shape![BK, D]);
            let block_acc: Tile<f32, { [D] }> = reduce_sum(weighted, 0);
            let block_sum: Tile<f32, { [1] }> = reduce_sum(probabilities, 0);
            acc = acc * alpha.broadcast(shape![1, D]) + block_acc.reshape(shape![1, D]);
            denominator = denominator * alpha + block_sum.reshape(shape![1, 1]);
            maximum = next;
        }
        // Preserve the two BF16 boundaries before the output-gate multiplication.
        let y: Tile<T, { [1, D] }> = convert_tile(acc / denominator.broadcast(shape![1, D]));
        let y: Tile<f32, { [1, D] }> = convert_tile(y);
        let gate: Tile<f32, { [1, D] }> =
            convert_tile(q_gate.partition(shape![1, D]).load([row, head * 2 + 1]));
        let one: Tile<f32, { [1, D] }> = constant(1.0f32, shape![1, D]);
        let zero: Tile<f32, { [1, D] }> = constant(0.0f32, shape![1, D]);
        let sigmoid: Tile<T, { [1, D] }> = convert_tile(one / (one + exp(zero - gate)));
        let sigmoid: Tile<f32, { [1, D] }> = convert_tile(sigmoid);
        let result: Tile<T, { [1, D] }> = convert_tile(y * sigmoid);
        out.store(result);
    }

    #[cutile::entry()]
    pub(super) fn route<T: ElementType, const EXPERTS: i32, const TOP: i32>(
        ids: &mut Tensor<i32, { [1, TOP] }>,
        scores: &mut Tensor<T, { [1, TOP] }>,
        logits: &Tensor<T, { [-1, EXPERTS] }>,
    ) {
        let row = program_id(0);
        let original: Tile<f32, { [EXPERTS] }> = convert_tile(
            logits
                .partition(shape![1, EXPERTS])
                .load([row, 0])
                .reshape(shape![EXPERTS]),
        );
        let indices: Tile<i32, { [EXPERTS] }> = iota(shape![EXPERTS]);
        let ranks: Tile<i32, { [TOP] }> = iota(shape![TOP]);
        let negative_infinity: Tile<f32, { [EXPERTS] }> =
            constant(f32::NEG_INFINITY, shape![EXPERTS]);
        let max_index: Tile<i32, { [EXPERTS] }> = constant(2147483647i32, shape![EXPERTS]);
        let mut selected: Tile<i32, { [TOP] }> = constant(0i32, shape![TOP]);
        let mut values: Tile<f32, { [TOP] }> = constant(0.0f32, shape![TOP]);
        let maximum: Tile<f32, { [1] }> = reduce_max(original, 0);
        let maximum = maximum.reshape(shape![1]);
        let mut remaining = original;
        for rank in 0..TOP {
            let best: Tile<f32, { [1] }> = reduce_max(remaining, 0);
            let best = best.reshape(shape![1]);
            let candidates = select(
                eq_tile(remaining, best.broadcast(shape![EXPERTS])),
                indices,
                max_index,
            );
            let id: Tile<i32, { [1] }> = reduce_min(candidates, 0);
            let id = id.reshape(shape![1]);
            let lane = eq_tile(ranks, rank.broadcast(shape![TOP]));
            selected = select(lane, id.broadcast(shape![TOP]), selected);
            values = select(lane, exp(best - maximum).broadcast(shape![TOP]), values);
            remaining = select(
                eq_tile(indices, id.broadcast(shape![EXPERTS])),
                negative_infinity,
                remaining,
            );
        }
        let denominator: Tile<f32, { [1] }> = reduce_sum(values, 0);
        let denominator = denominator.reshape(shape![1]);
        let result: Tile<T, { [1, TOP] }> =
            convert_tile((values / denominator.broadcast(shape![TOP])).reshape(shape![1, TOP]));
        ids.store(selected.reshape(shape![1, TOP]));
        scores.store(result);
    }

    const VECTOR_OUTPUT_COLUMNS: i32 = 4;

    fn vector_projection<T: ElementType, const K: i32>(
        x: &Tensor<T, { [-1, K] }>,
        w: &Tensor<T, { [-1, K] }>,
        row: i32,
        column: i32,
    ) -> Tile<f32, { [1, VECTOR_OUTPUT_COLUMNS] }> {
        let input: Tile<f32, { [1, K] }> = convert_tile(x.partition(shape![1, K]).load([row, 0]));
        let weight: Tile<f32, { [VECTOR_OUTPUT_COLUMNS, K] }> = convert_tile(
            w.partition(shape![VECTOR_OUTPUT_COLUMNS, K])
                .load([column, 0]),
        );
        let product = weight * input.broadcast(shape![VECTOR_OUTPUT_COLUMNS, K]);
        let result: Tile<f32, { [VECTOR_OUTPUT_COLUMNS] }> = reduce_sum(product, 1);
        result.reshape(shape![1, VECTOR_OUTPUT_COLUMNS])
    }

    #[cutile::entry(optimization_hints = (sm_120 = (occupancy = 2,),))]
    pub(super) fn linear_vector<T: ElementType, O: ElementType, const K: i32>(
        out: &mut Tensor<O, { [1, VECTOR_OUTPUT_COLUMNS] }>,
        x: &Tensor<T, { [-1, K] }>,
        w: &Tensor<T, { [-1, K] }>,
    ) {
        let p = get_tile_block_id();
        let result: Tile<O, { [1, VECTOR_OUTPUT_COLUMNS] }> =
            convert_tile(vector_projection::<T, K>(x, w, p.0, p.1));
        out.store(result);
    }

    /// Fused multi-row shared-expert gate + up HMMA + SiLU*up epilogue.
    /// Avoids two intermediate `[rows, N]` writes/reads and increases SM parallelism via smaller `BN`.
    #[cutile::entry(optimization_hints = (sm_120 = (occupancy = 2,),))]
    pub(super) fn shared_gate_up_mma<
        T: ElementType,
        const K: i32,
        const BM: i32,
        const BN: i32,
        const BK: i32,
    >(
        out: &mut Tensor<T, { [BM, BN] }>,
        x: &Tensor<T, { [-1, K] }>,
        gate: &Tensor<T, { [-1, K] }>,
        up: &Tensor<T, { [-1, K] }>,
    ) {
        let p = get_tile_block_id();
        let px = x.partition(shape![BM, BK]);
        let pg = gate.partition(shape![BN, BK]);
        let pu = up.partition(shape![BN, BK]);
        let mut acc_g: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
        let mut acc_u: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
        let blocks = (K + BK - 1) / BK;
        for i in 0..blocks {
            let xv = px.load([p.0, i]);
            acc_g = mma(xv, pg.load([p.1, i]).transpose(), acc_g);
            acc_u = mma(xv, pu.load([p.1, i]).transpose(), acc_u);
        }
        let g: Tile<T, { [BM, BN] }> = convert_tile(acc_g);
        let u: Tile<T, { [BM, BN] }> = convert_tile(acc_u);
        let g: Tile<f32, { [BM, BN] }> = convert_tile(g);
        let u: Tile<f32, { [BM, BN] }> = convert_tile(u);
        let one: Tile<f32, { [BM, BN] }> = constant(1.0f32, shape![BM, BN]);
        let zero: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
        let activated: Tile<T, { [BM, BN] }> = convert_tile(true_div(g, one + exp(zero - g)));
        let activated: Tile<f32, { [BM, BN] }> = convert_tile(activated);
        let result: Tile<T, { [BM, BN] }> = convert_tile(activated * u);
        out.store(result);
    }

    /// Shared expert: avoid padded token rows and intermediate gate/up stores.
    #[cutile::entry(optimization_hints = (sm_120 = (occupancy = 2,),))]
    pub(super) fn shared_gate_up_vector<T: ElementType, const K: i32>(
        out: &mut Tensor<T, { [1, VECTOR_OUTPUT_COLUMNS] }>,
        x: &Tensor<T, { [-1, K] }>,
        gate: &Tensor<T, { [-1, K] }>,
        up: &Tensor<T, { [-1, K] }>,
    ) {
        let p = get_tile_block_id();
        let g: Tile<T, { [1, VECTOR_OUTPUT_COLUMNS] }> =
            convert_tile(vector_projection::<T, K>(x, gate, p.0, p.1));
        let u: Tile<T, { [1, VECTOR_OUTPUT_COLUMNS] }> =
            convert_tile(vector_projection::<T, K>(x, up, p.0, p.1));
        let g: Tile<f32, { [1, VECTOR_OUTPUT_COLUMNS] }> = convert_tile(g);
        let u: Tile<f32, { [1, VECTOR_OUTPUT_COLUMNS] }> = convert_tile(u);
        let one: Tile<f32, { [1, VECTOR_OUTPUT_COLUMNS] }> =
            constant(1.0f32, shape![1, VECTOR_OUTPUT_COLUMNS]);
        let zero: Tile<f32, { [1, VECTOR_OUTPUT_COLUMNS] }> =
            constant(0.0f32, shape![1, VECTOR_OUTPUT_COLUMNS]);
        let activated: Tile<T, { [1, VECTOR_OUTPUT_COLUMNS] }> =
            convert_tile(true_div(g, one + exp(zero - g)));
        let activated: Tile<f32, { [1, VECTOR_OUTPUT_COLUMNS] }> = convert_tile(activated);
        let result: Tile<T, { [1, VECTOR_OUTPUT_COLUMNS] }> = convert_tile(activated * u);
        out.store(result);
    }

    /// Each picked expert owns one CTA row; pad the token dimension to an MMA tile.
    #[cutile::entry(optimization_hints = (sm_120 = (occupancy = 2,),))]
    pub(super) unsafe fn expert_mma<T: ElementType, const K: i32, const N: i32, const TOP: i32>(
        out: &mut Tensor<T, { [1, EXPERT_OUTPUT_COLUMNS] }>,
        x: &Tensor<T, { [-1, K] }>,
        weight: &Tensor<T, { [-1, K] }>,
        ids: &Tensor<i32, { [-1, TOP] }>,
        input_repeat: i32,
    ) {
        expert_mma_impl::<T, K, N, TOP, false>(out, x, weight, ids, input_repeat, 0);
    }

    #[cutile::entry(optimization_hints = (sm_120 = (occupancy = 2,),))]
    pub(super) unsafe fn expert_mma_partition<
        T: ElementType,
        const K: i32,
        const N: i32,
        const TOP: i32,
    >(
        out: &mut Tensor<T, { [1, EXPERT_OUTPUT_COLUMNS] }>,
        x: &Tensor<T, { [-1, K] }>,
        weight: &Tensor<T, { [-1, K] }>,
        ids: &Tensor<i32, { [-1, TOP] }>,
        input_repeat: i32,
        first_expert: i32,
    ) {
        expert_mma_impl::<T, K, N, TOP, true>(out, x, weight, ids, input_repeat, first_expert);
    }

    unsafe fn expert_mma_impl<
        T: ElementType,
        const K: i32,
        const N: i32,
        const TOP: i32,
        const PARTITIONED: bool,
    >(
        out: &mut Tensor<T, { [1, EXPERT_OUTPUT_COLUMNS] }>,
        x: &Tensor<T, { [-1, K] }>,
        weight: &Tensor<T, { [-1, K] }>,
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
        if PARTITIONED == false || (id >= 0 && id < weight.shape()[0] / N) {
            let row = pid.0 / input_repeat;
            let columns_per_expert: i32 = N / EXPERT_OUTPUT_COLUMNS;
            let column = id * columns_per_expert + pid.1;
            let mut acc: Tile<f32, { [16, EXPERT_OUTPUT_COLUMNS] }> =
                constant(0.0f32, shape![16, EXPERT_OUTPUT_COLUMNS]);
            for block in 0..(K / EXPERT_REDUCTION_COLUMNS) {
                let input = x
                    .partition(shape![1, EXPERT_REDUCTION_COLUMNS])
                    .load([row, block])
                    .broadcast(shape![16, EXPERT_REDUCTION_COLUMNS]);
                let w = weight
                    .partition(shape![EXPERT_OUTPUT_COLUMNS, EXPERT_REDUCTION_COLUMNS])
                    .load([column, block]);
                acc = mma(input, w.transpose(), acc);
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

    /// SIMT fallback for storage types outside the BF16 performance path.
    #[cutile::entry()]
    pub(super) unsafe fn expert<T: ElementType, const K: i32, const N: i32, const TOP: i32>(
        out: &mut Tensor<T, { [1, EXPERT_OUTPUT_COLUMNS] }>,
        x: &Tensor<T, { [-1, K] }>,
        weight: &Tensor<T, { [-1, K] }>,
        ids: &Tensor<i32, { [-1, TOP] }>,
        input_repeat: i32,
    ) {
        expert_impl::<T, K, N, TOP, false>(out, x, weight, ids, input_repeat, 0);
    }

    #[cutile::entry()]
    pub(super) unsafe fn expert_partition<
        T: ElementType,
        const K: i32,
        const N: i32,
        const TOP: i32,
    >(
        out: &mut Tensor<T, { [1, EXPERT_OUTPUT_COLUMNS] }>,
        x: &Tensor<T, { [-1, K] }>,
        weight: &Tensor<T, { [-1, K] }>,
        ids: &Tensor<i32, { [-1, TOP] }>,
        input_repeat: i32,
        first_expert: i32,
    ) {
        expert_impl::<T, K, N, TOP, true>(out, x, weight, ids, input_repeat, first_expert);
    }

    unsafe fn expert_impl<
        T: ElementType,
        const K: i32,
        const N: i32,
        const TOP: i32,
        const PARTITIONED: bool,
    >(
        out: &mut Tensor<T, { [1, EXPERT_OUTPUT_COLUMNS] }>,
        x: &Tensor<T, { [-1, K] }>,
        weight: &Tensor<T, { [-1, K] }>,
        ids: &Tensor<i32, { [-1, TOP] }>,
        input_repeat: i32,
        first_expert: i32,
    ) {
        let pid = get_tile_block_id();
        let base = pointer_to_tile(ids.as_ptr());
        let source = base.offset(pid.0);
        let source = source.reshape(shape![1]);
        let (id, _t): (Tile<i32, { [1] }>, Token) = load_ptr_tko(
            source,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            None,
            Latency::<1>,
        );
        let id: i32 = tile_to_scalar(id.reshape(shape![]));
        let id = id - first_expert;
        if PARTITIONED == false || (id >= 0 && id < weight.shape()[0] / N) {
            let row = pid.0 / input_repeat;
            let columns: Tile<i32, { [EXPERT_OUTPUT_COLUMNS] }> =
                iota(shape![EXPERT_OUTPUT_COLUMNS]);
            let channels: Tile<i32, { [EXPERT_REDUCTION_COLUMNS] }> =
                iota(shape![EXPERT_REDUCTION_COLUMNS]);
            let xbase = pointer_to_tile(x.as_ptr());
            let xbase = xbase.reshape(shape![1]);
            let xbase = xbase.broadcast(shape![EXPERT_REDUCTION_COLUMNS]);
            let wbase = pointer_to_tile(weight.as_ptr());
            let wbase = wbase.reshape(shape![1, 1]);
            let wbase = wbase.broadcast(shape![EXPERT_OUTPUT_COLUMNS, EXPERT_REDUCTION_COLUMNS]);
            let mut acc: Tile<f32, { [EXPERT_OUTPUT_COLUMNS] }> =
                constant(0.0f32, shape![EXPERT_OUTPUT_COLUMNS]);
            for block in 0..(K / EXPERT_REDUCTION_COLUMNS) {
                let xoffset = channels
                    + (row * K + block * EXPERT_REDUCTION_COLUMNS)
                        .broadcast(shape![EXPERT_REDUCTION_COLUMNS]);
                let source = xbase.offset_tile(xoffset);
                let (input, _t): (Tile<T, { [EXPERT_REDUCTION_COLUMNS] }>, Token) = load_ptr_tko(
                    source,
                    ordering::Weak,
                    None::<scope::TileBlock>,
                    None,
                    None,
                    None,
                    Latency::<1>,
                );
                let input: Tile<f32, { [EXPERT_REDUCTION_COLUMNS] }> = convert_tile(input);
                let offsets = ((columns
                    + (id * N + pid.1 * EXPERT_OUTPUT_COLUMNS)
                        .broadcast(shape![EXPERT_OUTPUT_COLUMNS]))
                    * K.broadcast(shape![EXPERT_OUTPUT_COLUMNS]))
                .reshape(shape![EXPERT_OUTPUT_COLUMNS, 1])
                .broadcast(shape![EXPERT_OUTPUT_COLUMNS, EXPERT_REDUCTION_COLUMNS])
                    + (channels
                        + (block * EXPERT_REDUCTION_COLUMNS)
                            .broadcast(shape![EXPERT_REDUCTION_COLUMNS]))
                    .reshape(shape![1, EXPERT_REDUCTION_COLUMNS])
                    .broadcast(shape![EXPERT_OUTPUT_COLUMNS, EXPERT_REDUCTION_COLUMNS]);
                let source = wbase.offset_tile(offsets);
                let (w, _t): (
                    Tile<T, { [EXPERT_OUTPUT_COLUMNS, EXPERT_REDUCTION_COLUMNS] }>,
                    Token,
                ) = load_ptr_tko(
                    source,
                    ordering::Weak,
                    None::<scope::TileBlock>,
                    None,
                    None,
                    None,
                    Latency::<1>,
                );
                let w: Tile<f32, { [EXPERT_OUTPUT_COLUMNS, EXPERT_REDUCTION_COLUMNS] }> =
                    convert_tile(w);
                let product = w * input
                    .reshape(shape![1, EXPERT_REDUCTION_COLUMNS])
                    .broadcast(shape![EXPERT_OUTPUT_COLUMNS, EXPERT_REDUCTION_COLUMNS]);
                let partial: Tile<f32, { [EXPERT_OUTPUT_COLUMNS] }> = reduce_sum(product, 1);
                acc = acc + partial;
            }
            let result: Tile<T, { [1, EXPERT_OUTPUT_COLUMNS] }> =
                convert_tile(acc.reshape(shape![1, EXPERT_OUTPUT_COLUMNS]));
            out.store(result);
        } else {
            let zero: Tile<f32, { [1, EXPERT_OUTPUT_COLUMNS] }> =
                constant(0.0f32, shape![1, EXPERT_OUTPUT_COLUMNS]);
            let zero: Tile<T, { [1, EXPERT_OUTPUT_COLUMNS] }> = convert_tile(zero);
            out.store(zero);
        }
    }

    #[cutile::entry()]
    pub(super) fn expert_swiglu<T: ElementType, const I: i32>(
        out: &mut Tensor<T, { [1, POINTWISE_COLUMNS] }>,
        x: &Tensor<T, { [-1, -1] }>,
    ) {
        let one: Tile<f32, { [1, POINTWISE_COLUMNS] }> =
            constant(1.0f32, shape![1, POINTWISE_COLUMNS]);
        let zero: Tile<f32, { [1, POINTWISE_COLUMNS] }> =
            constant(0.0f32, shape![1, POINTWISE_COLUMNS]);
        let p = get_tile_block_id();
        let g: Tile<f32, { [1, POINTWISE_COLUMNS] }> =
            convert_tile(x.partition(shape![1, POINTWISE_COLUMNS]).load([p.0, p.1]));
        let u: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(
            x.partition(shape![1, POINTWISE_COLUMNS])
                .load([p.0, I / POINTWISE_COLUMNS + p.1]),
        );

        let activated: Tile<T, { [1, POINTWISE_COLUMNS] }> =
            convert_tile(g / (one + exp(zero - g)));
        let activated: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(activated);
        let result: Tile<T, { [1, POINTWISE_COLUMNS] }> = convert_tile(activated * u);
        out.store(result);
    }

    #[cutile::entry()]
    pub(super) fn moe_merge<T: ElementType, const TOP: i32>(
        out: &mut Tensor<T, { [1, POINTWISE_COLUMNS] }>,
        routed: &Tensor<T, { [-1, -1] }>,
        scores: &Tensor<T, { [-1, TOP] }>,
        shared: &Tensor<T, { [-1, -1] }>,
        gate: &Tensor<T, { [-1, 1] }>,
    ) {
        let one: Tile<f32, { [1, 1] }> = constant(1.0f32, shape![1, 1]);
        let zero_vector: Tile<f32, { [1, 1] }> = constant(0.0f32, shape![1, 1]);
        let p = get_tile_block_id();

        let mut sum: Tile<f32, { [1, POINTWISE_COLUMNS] }> =
            constant(0.0f32, shape![1, POINTWISE_COLUMNS]);
        for rank in 0..TOP {
            let v: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(
                routed
                    .partition(shape![1, POINTWISE_COLUMNS])
                    .load([p.0 * TOP + rank, p.1]),
            );
            let score: Tile<f32, { [1, 1] }> =
                convert_tile(scores.partition(shape![1, 1]).load([p.0, rank]));
            let weighted: Tile<T, { [1, POINTWISE_COLUMNS] }> =
                convert_tile(v * score.broadcast(shape![1, POINTWISE_COLUMNS]));
            let weighted: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(weighted);
            sum = sum + weighted;
        }
        let sum: Tile<T, { [1, POINTWISE_COLUMNS] }> = convert_tile(sum);
        let sum: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(sum);
        let shared: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(
            shared
                .partition(shape![1, POINTWISE_COLUMNS])
                .load([p.0, p.1]),
        );
        let gate: Tile<f32, { [1, 1] }> = convert_tile(gate.partition(shape![1, 1]).load([p.0, 0]));

        let sigmoid: Tile<T, { [1, 1] }> = convert_tile(one / (one + exp(zero_vector - gate)));
        let sigmoid: Tile<f32, { [1, 1] }> = convert_tile(sigmoid);
        let shared: Tile<T, { [1, POINTWISE_COLUMNS] }> =
            convert_tile(shared * sigmoid.broadcast(shape![1, POINTWISE_COLUMNS]));
        let shared: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(shared);
        let result: Tile<T, { [1, POINTWISE_COLUMNS] }> = convert_tile(sum + shared);
        out.store(result);
    }

    unsafe fn store_ptr_tile<T: ElementType, const M: i32, const N: i32>(
        out: PointerTile<*mut T, { [] }>,
        value: Tile<T, { [M, N] }>,
        row: i32,
        column: i32,
        width: i32,
    ) {
        let rows: Tile<i32, { [M] }> = iota(shape![M]);
        let columns: Tile<i32, { [N] }> = iota(shape![N]);
        let offsets = ((rows + row.broadcast(shape![M])) * width.broadcast(shape![M]))
            .reshape(shape![M, 1])
            .broadcast(shape![M, N])
            + (columns + column.broadcast(shape![N]))
                .reshape(shape![1, N])
                .broadcast(shape![M, N]);
        let base = out;
        let base = base.reshape(shape![1, 1]);
        let base = base.broadcast(shape![M, N]);
        let destination = base.offset_tile(offsets);
        store_ptr_tko(
            destination,
            value,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            Latency::<1>,
        );
    }

    fn load_i32(tensor: &Tensor<i32, { [-1] }>, index: i32) -> i32 {
        tile_to_scalar(tensor.partition(shape![1]).load([index]).reshape(shape![]))
    }

    /// Gather `B` arbitrary row indices from `x[total_rows, H]` into `out[B, H]`.
    #[cutile::entry()]
    pub(super) fn gather_rows<T: ElementType>(
        out: &mut Tensor<T, { [1, POINTWISE_COLUMNS] }>,
        x: &Tensor<T, { [-1, -1] }>,
        indices: &Tensor<i32, { [-1] }>,
    ) {
        let p = get_tile_block_id();
        let src_row = load_i32(indices, p.0);
        out.store(
            x.partition(shape![1, POINTWISE_COLUMNS])
                .load([src_row, p.1]),
        );
    }

    /// Packed multi-request causal conv1d over ragged rows `[req_offsets[b]..req_offsets[b+1])`.
    /// Grid: `(B, C / POINTWISE_COLUMNS, 1)`.
    /// When `VERIFY == false`: updates each request's live conv state in place.
    /// When `VERIFY == true`: reads live conv state without mutating it and writes
    /// step `local_row` state into `snap_ptrs[layer_base + 2 * b]`.
    #[cutile::entry()]
    pub(super) unsafe fn conv_packed<T: ElementType, const C: i32, const VERIFY: bool>(
        out: *mut T,
        live_ptrs: &Tensor<u64, { [-1] }>,
        snap_ptrs: &Tensor<u64, { [-1] }>,
        layer_base: i32,
        req_offsets: &Tensor<i32, { [-1] }>,
        x: &Tensor<T, { [-1, C] }>,
        weight: &Tensor<T, { [CONV_KERNEL_SIZE, C] }>,
    ) {
        let one: Tile<f32, { [1, POINTWISE_COLUMNS] }> =
            constant(1.0f32, shape![1, POINTWISE_COLUMNS]);
        let zero: Tile<f32, { [1, POINTWISE_COLUMNS] }> =
            constant(0.0f32, shape![1, POINTWISE_COLUMNS]);
        let req = program_id(0);
        let block = program_id(1);
        let start = load_i32(req_offsets, req);
        let end = load_i32(req_offsets, req + 1);

        let live_addr = live_ptrs
            .partition(shape![1])
            .load([layer_base + req * 2])
            .reshape(shape![]);
        let live_addr = assume_div_by::<_, 16>(live_addr);
        let live_ptr: PointerTile<*mut T, { [] }> = int_to_ptr(live_addr);

        let snap_addr = snap_ptrs
            .partition(shape![1])
            .load([layer_base + req * 2])
            .reshape(shape![]);
        let snap_addr = assume_div_by::<_, 16>(snap_addr);
        let snap_ptr: PointerTile<*mut T, { [] }> = int_to_ptr(snap_addr);

        let channels: Tile<i32, { [POINTWISE_COLUMNS] }> = iota(shape![POINTWISE_COLUMNS]);
        let base = live_ptr;
        let base = base.reshape(shape![1]);
        let base = base.broadcast(shape![POINTWISE_COLUMNS]);
        let offsets = channels + (block * POINTWISE_COLUMNS).broadcast(shape![POINTWISE_COLUMNS]);
        let source = base.offset_tile(offsets);
        let (s0, _t): (Tile<T, { [POINTWISE_COLUMNS] }>, Token) = load_ptr_tko(
            source,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            None,
            Latency::<1>,
        );
        let source = base.offset_tile(offsets + C.broadcast(shape![POINTWISE_COLUMNS]));
        let (s1, _t): (Tile<T, { [POINTWISE_COLUMNS] }>, Token) = load_ptr_tko(
            source,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            None,
            Latency::<1>,
        );
        let source = base.offset_tile(offsets + (2 * C).broadcast(shape![POINTWISE_COLUMNS]));
        let (s2, _t): (Tile<T, { [POINTWISE_COLUMNS] }>, Token) = load_ptr_tko(
            source,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            None,
            Latency::<1>,
        );
        let mut s0 = s0.reshape(shape![1, POINTWISE_COLUMNS]);
        let mut s1 = s1.reshape(shape![1, POINTWISE_COLUMNS]);
        let mut s2 = s2.reshape(shape![1, POINTWISE_COLUMNS]);
        let w0: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(
            weight
                .partition(shape![1, POINTWISE_COLUMNS])
                .load([0, block]),
        );
        let w1: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(
            weight
                .partition(shape![1, POINTWISE_COLUMNS])
                .load([1, block]),
        );
        let w2: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(
            weight
                .partition(shape![1, POINTWISE_COLUMNS])
                .load([2, block]),
        );
        let w3: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(
            weight
                .partition(shape![1, POINTWISE_COLUMNS])
                .load([CONV_HISTORY_LEN, block]),
        );
        for row in start..end {
            let current = x.partition(shape![1, POINTWISE_COLUMNS]).load([row, block]);
            let a: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(s0);
            let b: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(s1);
            let c: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(s2);
            let d: Tile<f32, { [1, POINTWISE_COLUMNS] }> = convert_tile(current);
            let y = a * w0 + b * w1 + c * w2 + d * w3;
            let result: Tile<T, { [1, POINTWISE_COLUMNS] }> =
                convert_tile(y / (one + exp(zero - y)));
            store_values::<T, 1, POINTWISE_COLUMNS>(out, result, row, block * POINTWISE_COLUMNS, C);
            s0 = s1;
            s1 = s2;
            s2 = current;
            if VERIFY {
                let snap_row = (row - start) * CONV_HISTORY_LEN;
                store_ptr_tile::<T, 1, POINTWISE_COLUMNS>(
                    snap_ptr,
                    s0,
                    snap_row,
                    block * POINTWISE_COLUMNS,
                    C,
                );
                store_ptr_tile::<T, 1, POINTWISE_COLUMNS>(
                    snap_ptr,
                    s1,
                    snap_row + 1,
                    block * POINTWISE_COLUMNS,
                    C,
                );
                store_ptr_tile::<T, 1, POINTWISE_COLUMNS>(
                    snap_ptr,
                    s2,
                    snap_row + 2,
                    block * POINTWISE_COLUMNS,
                    C,
                );
            } else if row == end - 1 {
                store_ptr_tile::<T, 1, POINTWISE_COLUMNS>(
                    live_ptr,
                    s0,
                    0,
                    block * POINTWISE_COLUMNS,
                    C,
                );
                store_ptr_tile::<T, 1, POINTWISE_COLUMNS>(
                    live_ptr,
                    s1,
                    1,
                    block * POINTWISE_COLUMNS,
                    C,
                );
                store_ptr_tile::<T, 1, POINTWISE_COLUMNS>(
                    live_ptr,
                    s2,
                    2,
                    block * POINTWISE_COLUMNS,
                    C,
                );
            }
        }
    }

    /// Packed multi-request GDN recurrence over ragged rows `[req_offsets[b]..req_offsets[b+1])`.
    /// Grid: `(B * VH, V / DELTA_VALUE_COLUMNS, 1)`.
    /// When `VERIFY == false`: updates each request's live recurrent matrix in place.
    /// When `VERIFY == true`: leaves live state untouched and writes step `local_row`
    /// into `snap_ptrs[layer_base + 2 * b + 1]`.
    #[cutile::entry()]
    pub(super) unsafe fn delta_packed<
        T: ElementType,
        const KH: i32,
        const VH: i32,
        const K: i32,
        const V: i32,
        const VERIFY: bool,
    >(
        out: *mut T,
        live_ptrs: &Tensor<u64, { [-1] }>,
        snap_ptrs: &Tensor<u64, { [-1] }>,
        layer_base: i32,
        req_offsets: &Tensor<i32, { [-1] }>,
        qkv: &Tensor<T, { [-1, -1] }>,
        a: &Tensor<T, { [-1, VH] }>,
        b: &Tensor<T, { [-1, VH] }>,
        a_log: &Tensor<f32, { [VH] }>,
        dt: &Tensor<f32, { [VH] }>,
    ) {
        let epsilon: Tile<f32, { [1] }> = constant(1e-6f32, shape![1]);
        let zero: Tile<f32, { [1] }> = constant(0.0f32, shape![1]);
        let one: Tile<f32, { [1] }> = constant(1.0f32, shape![1]);
        let width: f32 = convert_scalar(K);
        let pid0 = program_id(0);
        let req = pid0 / VH;
        let head = pid0 % VH;
        let column = program_id(1);
        let key_head = head / (VH / KH);
        let start = load_i32(req_offsets, req);
        let end = load_i32(req_offsets, req + 1);

        let live_addr = live_ptrs
            .partition(shape![1])
            .load([layer_base + req * 2 + 1])
            .reshape(shape![]);
        let live_addr = assume_div_by::<_, 16>(live_addr);
        let live_ptr: PointerTile<*mut f32, { [] }> = int_to_ptr(live_addr);

        let snap_addr = snap_ptrs
            .partition(shape![1])
            .load([layer_base + req * 2 + 1])
            .reshape(shape![]);
        let snap_addr = assume_div_by::<_, 16>(snap_addr);
        let snap_ptr: PointerTile<*mut f32, { [] }> = int_to_ptr(snap_addr);

        let keys: Tile<i32, { [K] }> = iota(shape![K]);
        let values: Tile<i32, { [DELTA_VALUE_COLUMNS] }> = iota(shape![DELTA_VALUE_COLUMNS]);
        let offsets = (keys * V.broadcast(shape![K]) + (head * K * V).broadcast(shape![K]))
            .reshape(shape![K, 1])
            .broadcast(shape![K, DELTA_VALUE_COLUMNS])
            + (values + (column * DELTA_VALUE_COLUMNS).broadcast(shape![DELTA_VALUE_COLUMNS]))
                .reshape(shape![1, DELTA_VALUE_COLUMNS])
                .broadcast(shape![K, DELTA_VALUE_COLUMNS]);
        let live_base = live_ptr;
        let live_base = live_base.reshape(shape![1, 1]);
        let live_base = live_base.broadcast(shape![K, DELTA_VALUE_COLUMNS]);
        let source = live_base.offset_tile(offsets);
        let (mut s, _t): (Tile<f32, { [K, DELTA_VALUE_COLUMNS] }>, Token) = load_ptr_tko(
            source,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            None,
            Latency::<1>,
        );
        let snap_base = snap_ptr;
        let snap_base = snap_base.reshape(shape![1, 1]);
        let snap_base = snap_base.broadcast(shape![K, DELTA_VALUE_COLUMNS]);
        let step_stride = VH * K * V;
        let al = a_log.partition(shape![1]).load([head]).reshape(shape![1]);
        let bias = dt.partition(shape![1]).load([head]).reshape(shape![1]);
        for row in start..end {
            let q: Tile<f32, { [K] }> = convert_tile(
                qkv.partition(shape![1, K])
                    .load([row, key_head])
                    .reshape(shape![K]),
            );
            let k: Tile<f32, { [K] }> = convert_tile(
                qkv.partition(shape![1, K])
                    .load([row, KH + key_head])
                    .reshape(shape![K]),
            );
            let qsum: Tile<f32, { [1] }> = reduce_sum(q * q, 0);
            let qsum = qsum.reshape(shape![1]);
            let ksum: Tile<f32, { [1] }> = reduce_sum(k * k, 0);
            let ksum = ksum.reshape(shape![1]);
            let q = q * rsqrt(qsum + epsilon, ftz::Disabled).broadcast(shape![K])
                / sqrt(
                    width.broadcast(shape![K]),
                    rounding::NearestEven,
                    ftz::Disabled,
                );
            let k = k * rsqrt(ksum + epsilon, ftz::Disabled).broadcast(shape![K]);
            let av: Tile<f32, { [1] }> = convert_tile(
                a.partition(shape![1, 1])
                    .load([row, head])
                    .reshape(shape![1]),
            );
            let bv: Tile<f32, { [1] }> = convert_tile(
                b.partition(shape![1, 1])
                    .load([row, head])
                    .reshape(shape![1]),
            );
            let av = av + bias;
            let softplus = max_tile(av, zero) + log(one + exp(zero - absf(av)));
            let decay = exp(zero - exp(al) * softplus);
            let beta_bf: Tile<T, { [1] }> = convert_tile(one / (one + exp(zero - bv)));
            let beta: Tile<f32, { [1] }> = convert_tile(beta_bf);
            s = s * decay
                .reshape(shape![1, 1])
                .broadcast(shape![K, DELTA_VALUE_COLUMNS]);
            let memory: Tile<f32, { [DELTA_VALUE_COLUMNS] }> = reduce_sum(
                s * k
                    .reshape(shape![K, 1])
                    .broadcast(shape![K, DELTA_VALUE_COLUMNS]),
                0,
            );
            let v: Tile<f32, { [DELTA_VALUE_COLUMNS] }> = convert_tile(
                qkv.partition(shape![1, DELTA_VALUE_COLUMNS])
                    .load([
                        row,
                        2 * KH * K / DELTA_VALUE_COLUMNS + head * V / DELTA_VALUE_COLUMNS + column,
                    ])
                    .reshape(shape![DELTA_VALUE_COLUMNS]),
            );
            let update = (v - memory) * beta.broadcast(shape![DELTA_VALUE_COLUMNS]);
            s = s + k
                .reshape(shape![K, 1])
                .broadcast(shape![K, DELTA_VALUE_COLUMNS])
                * update
                    .reshape(shape![1, DELTA_VALUE_COLUMNS])
                    .broadcast(shape![K, DELTA_VALUE_COLUMNS]);
            let y: Tile<f32, { [DELTA_VALUE_COLUMNS] }> = reduce_sum(
                s * q
                    .reshape(shape![K, 1])
                    .broadcast(shape![K, DELTA_VALUE_COLUMNS]),
                0,
            );
            let result: Tile<T, { [1, DELTA_VALUE_COLUMNS] }> =
                convert_tile(y.reshape(shape![1, DELTA_VALUE_COLUMNS]));
            store_values::<T, 1, DELTA_VALUE_COLUMNS>(
                out,
                result,
                row,
                head * V + column * DELTA_VALUE_COLUMNS,
                VH * V,
            );
            if VERIFY {
                let snap_dst = snap_base.offset_tile(
                    offsets
                        + ((row - start) * step_stride).broadcast(shape![K, DELTA_VALUE_COLUMNS]),
                );
                store_ptr_tko(
                    snap_dst,
                    s,
                    ordering::Weak,
                    None::<scope::TileBlock>,
                    None,
                    None,
                    Latency::<1>,
                );
            } else if row == end - 1 {
                store_ptr_tko(
                    source,
                    s,
                    ordering::Weak,
                    None::<scope::TileBlock>,
                    None,
                    None,
                    Latency::<1>,
                );
            }
        }
    }

    /// Packed multi-request Q/K RMSNorm + partial RoPE using per-row absolute positions.
    #[cutile::entry()]
    pub(super) unsafe fn qk_packed<T: ElementType, const D: i32, const R: i32, const GATED: bool>(
        out: *mut T,
        x: &Tensor<T, { [-1, -1] }>,
        w: &Tensor<f32, { [D] }>,
        frequencies: &Tensor<f32, { [R] }>,
        eps: f32,
        row_positions: &Tensor<i32, { [-1] }>,
        heads: i32,
    ) {
        let pos = load_i32(row_positions, program_id(0));
        qk_impl::<T, D, R, GATED>(out, x, w, frequencies, eps, pos - program_id(0), heads, 0);
    }

    /// Store packed multi-request K and V rows into the shared pooled KV buffers in one launch.
    /// Grid: `(total_rows, kvh, 1)`.
    #[cutile::entry()]
    pub(super) unsafe fn cache_store_pooled_packed<T: ElementType, const D: i32>(
        out_k: *mut T,
        out_v: *mut T,
        k: &Tensor<T, { [-1, -1] }>,
        v: &Tensor<T, { [-1, -1] }>,
        table: *const i32,
        row_table_offsets: &Tensor<i32, { [-1] }>,
        row_positions: &Tensor<i32, { [-1] }>,
    ) {
        let row = program_id(0);
        let head = program_id(1);
        let offset = load_i32(row_table_offsets, row) + load_i32(row_positions, row);
        let base = pointer_to_tile(table);
        let base = base.offset(offset);
        let (slot, _token): (Tile<i32, { [] }>, Token) = load_ptr_tko(
            base,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            None,
            Latency::<1>,
        );
        let slot: i32 = tile_to_scalar(slot);
        store_values::<T, 1, D>(
            out_k,
            k.partition(shape![1, D]).load([row, head]),
            slot,
            head * D,
            k.shape()[1],
        );
        store_values::<T, 1, D>(
            out_v,
            v.partition(shape![1, D]).load([row, head]),
            slot,
            head * D,
            v.shape()[1],
        );
    }

    /// Store packed multi-request MTP K and V rows into each request's standalone `MtpState` KV.
    /// Grid: `(total_rows, kvh, 1)`.
    #[cutile::entry()]
    pub(super) unsafe fn cache_store_mtp_packed<T: ElementType, const D: i32>(
        mtp_kv_ptrs: &Tensor<u64, { [-1] }>,
        k: &Tensor<T, { [-1, -1] }>,
        v: &Tensor<T, { [-1, -1] }>,
        row_req: &Tensor<i32, { [-1] }>,
        row_positions: &Tensor<i32, { [-1] }>,
    ) {
        let row = program_id(0);
        let head = program_id(1);
        let req = load_i32(row_req, row);
        let pos = load_i32(row_positions, row);
        let k_addr = mtp_kv_ptrs
            .partition(shape![1])
            .load([req * 2])
            .reshape(shape![]);
        let k_addr = assume_div_by::<_, 16>(k_addr);
        let k_ptr: PointerTile<*mut T, { [] }> = int_to_ptr(k_addr);
        let v_addr = mtp_kv_ptrs
            .partition(shape![1])
            .load([req * 2 + 1])
            .reshape(shape![]);
        let v_addr = assume_div_by::<_, 16>(v_addr);
        let v_ptr: PointerTile<*mut T, { [] }> = int_to_ptr(v_addr);
        store_ptr_tile::<T, 1, D>(
            k_ptr,
            k.partition(shape![1, D]).load([row, head]),
            pos,
            head * D,
            k.shape()[1],
        );
        store_ptr_tile::<T, 1, D>(
            v_ptr,
            v.partition(shape![1, D]).load([row, head]),
            pos,
            head * D,
            v.shape()[1],
        );
    }

    /// Packed multi-request pooled GQA attention (per-row position and slot-table offset).
    #[cutile::entry(optimization_hints = (sm_120 = (occupancy = 2,),))]
    pub(super) unsafe fn gqa_attention_pooled_packed<
        T: ElementType,
        const D: i32,
        const QH: i32,
        const KVH: i32,
    >(
        out: &mut Tensor<T, { [1, D] }>,
        q: &Tensor<T, { [-1, -1] }>,
        k: &Tensor<T, { [-1, -1] }>,
        v: &Tensor<T, { [-1, -1] }>,
        gate: &Tensor<T, { [-1, -1] }>,
        table: *const i32,
        row_table_offsets: &Tensor<i32, { [-1] }>,
        row_positions: &Tensor<i32, { [-1] }>,
    ) {
        let row = program_id(0);
        let pos = load_i32(row_positions, row);
        let table_offset = load_i32(row_table_offsets, row);
        gqa_attention_impl::<T, D, QH, KVH, true, 32>(
            out,
            q,
            k,
            v,
            gate,
            pos - row,
            table,
            table_offset,
        );
    }

    /// Packed multi-request standalone GQA attention for per-request `MtpState` KV buffers.
    #[cutile::entry(optimization_hints = (sm_120 = (occupancy = 2,),))]
    pub(super) unsafe fn gqa_attention_mtp_packed<
        T: ElementType,
        const D: i32,
        const QH: i32,
        const KVH: i32,
        const BK: i32,
    >(
        out: &mut Tensor<T, { [1, D] }>,
        q: &Tensor<T, { [-1, -1] }>,
        mtp_kv_ptrs: &Tensor<u64, { [-1] }>,
        kv_width: i32,
        gate: &Tensor<T, { [-1, -1] }>,
        row_req: &Tensor<i32, { [-1] }>,
        row_positions: &Tensor<i32, { [-1] }>,
    ) {
        let row = program_id(0);
        let head = program_id(1);
        let kv_head = head / (QH / KVH);
        let req = load_i32(row_req, row);
        let pos = load_i32(row_positions, row);

        let k_addr = mtp_kv_ptrs
            .partition(shape![1])
            .load([req * 2])
            .reshape(shape![]);
        let k_addr = assume_div_by::<_, 16>(k_addr);
        let k_ptr: PointerTile<*mut T, { [] }> = int_to_ptr(k_addr);
        let v_addr = mtp_kv_ptrs
            .partition(shape![1])
            .load([req * 2 + 1])
            .reshape(shape![]);
        let v_addr = assume_div_by::<_, 16>(v_addr);
        let v_ptr: PointerTile<*mut T, { [] }> = int_to_ptr(v_addr);

        let query: Tile<f32, { [1, D] }> =
            convert_tile(q.partition(shape![1, D]).load([row, head]));
        let query: Tile<f32, { [BK, D] }> = query.broadcast(shape![BK, D]);
        let local: Tile<i32, { [BK] }> = iota(shape![BK]);
        let columns: Tile<i32, { [D] }> = iota(shape![D]);
        let columns = columns.reshape(shape![1, D]).broadcast(shape![BK, D]);
        let zero_values: Tile<f32, { [BK, D] }> = constant(0.0f32, shape![BK, D]);
        let negative_infinity: Tile<f32, { [BK] }> = constant(f32::NEG_INFINITY, shape![BK]);
        let width: f32 = convert_scalar(D);
        let divisor = sqrt(
            width.broadcast(shape![BK]),
            rounding::NearestEven,
            ftz::Disabled,
        );
        let kp = k_ptr;
        let kp = kp.reshape(shape![1, 1]);
        let kp = kp.broadcast(shape![BK, D]);
        let vp = v_ptr;
        let vp = vp.reshape(shape![1, 1]);
        let vp = vp.broadcast(shape![BK, D]);
        let mut maximum: Tile<f32, { [1, 1] }> = constant(f32::NEG_INFINITY, shape![1, 1]);
        let mut denominator: Tile<f32, { [1, 1] }> = constant(0.0f32, shape![1, 1]);
        let mut acc: Tile<f32, { [1, D] }> = constant(0.0f32, shape![1, D]);
        let end = pos + 1;
        let blocks: i32 = (end + BK - 1) / BK;
        for block in 0..blocks {
            let positions = local + (block * BK).broadcast(shape![BK]);
            let valid = lt_tile(positions, end.broadcast(shape![BK]));
            let offsets =
                positions * kv_width.broadcast(shape![BK]) + (kv_head * D).broadcast(shape![BK]);
            let offsets = offsets.reshape(shape![BK, 1]).broadcast(shape![BK, D]) + columns;
            let mask = valid.reshape(shape![BK, 1]).broadcast(shape![BK, D]);
            let key_ptrs = kp.offset_tile(offsets);
            let (keys, _token): (Tile<T, { [BK, D] }>, Token) = load_ptr_tko(
                key_ptrs,
                ordering::Weak,
                None::<scope::TileBlock>,
                Some(mask),
                None::<T>,
                None,
                Latency::<1>,
            );
            let keys: Tile<f32, { [BK, D] }> = convert_tile(keys);
            let keys = select(mask, keys, zero_values);
            let dots: Tile<f32, { [BK] }> = reduce_sum(keys * query, 1);
            let dots = dots.reshape(shape![BK]);
            let scores = select(valid, dots / divisor, negative_infinity);
            let block_max: Tile<f32, { [1] }> = reduce_max(scores, 0);
            let next = max_tile(maximum, block_max.reshape(shape![1, 1]));
            let alpha = exp(maximum - next);
            let probabilities = exp(scores - next.reshape(shape![1]).broadcast(shape![BK]));
            let value_ptrs = vp.offset_tile(offsets);
            let (values, _token): (Tile<T, { [BK, D] }>, Token) = load_ptr_tko(
                value_ptrs,
                ordering::Weak,
                None::<scope::TileBlock>,
                Some(mask),
                None::<T>,
                None,
                Latency::<1>,
            );
            let values: Tile<f32, { [BK, D] }> = convert_tile(values);
            let values = select(mask, values, zero_values);
            let weighted: Tile<f32, { [D] }> = reduce_sum(
                probabilities
                    .reshape(shape![BK, 1])
                    .broadcast(shape![BK, D])
                    * values,
                0,
            );
            let prob_sum: Tile<f32, { [1] }> = reduce_sum(probabilities, 0);
            acc = acc * alpha.broadcast(shape![1, D]) + weighted.reshape(shape![1, D]);
            denominator = denominator * alpha + prob_sum.reshape(shape![1, 1]);
            maximum = next;
        }
        let attended: Tile<T, { [1, D] }> = convert_tile(acc / denominator.broadcast(shape![1, D]));
        let attended: Tile<f32, { [1, D] }> = convert_tile(attended);
        let one: Tile<f32, { [1, D] }> = constant(1.0f32, shape![1, D]);
        let zero: Tile<f32, { [1, D] }> = constant(0.0f32, shape![1, D]);
        let g: Tile<f32, { [1, D] }> =
            convert_tile(gate.partition(shape![1, D]).load([row, head * 2 + 1]));
        let g: Tile<T, { [1, D] }> = convert_tile(one / (one + exp(zero - g)));
        let g: Tile<f32, { [1, D] }> = convert_tile(g);
        let result: Tile<T, { [1, D] }> = convert_tile(attended * g);
        out.store(result);
    }

    unsafe fn load_i32_ptr(ptr: *const i32, index: i32) -> i32 {
        let p = pointer_to_tile(ptr);
        let p = p.offset(index);
        let (v, _t): (Tile<i32, { [] }>, Token) = load_ptr_tko(
            p,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            None,
            Latency::<1>,
        );
        tile_to_scalar(v)
    }

    unsafe fn store_i32(ptr: *mut i32, index: i32, value: i32) {
        let p = pointer_to_tile(ptr);
        let p = p.offset(index);
        let v: Tile<i32, { [] }> = value.broadcast(shape![]);
        store_ptr_tko(
            p,
            v,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            Latency::<1>,
        );
    }

    /// Count how many routed `(token, top_k)` slots select each expert `e in 0..E`.
    /// Grid: `(E, 1, 1)`.
    #[cutile::entry()]
    pub(super) unsafe fn moe_count_experts(
        expert_counts: *mut i32,
        selected: *const i32,
        total_slots: i32,
    ) {
        let expert = program_id(0);
        let lanes: Tile<i32, { [32] }> = iota(shape![32]);
        let ones: Tile<i32, { [32] }> = constant(1i32, shape![32]);
        let zeros: Tile<i32, { [32] }> = constant(0i32, shape![32]);
        let base = pointer_to_tile(selected);
        let base = base.reshape(shape![1]);
        let base = base.broadcast(shape![32]);
        let blocks = (total_slots + 31) / 32;
        let mut count: i32 = 0;
        for b in 0..blocks {
            let idx = lanes + (b * 32).broadcast(shape![32]);
            let valid = lt_tile(idx, total_slots.broadcast(shape![32]));
            let ptrs = base.offset_tile(idx);
            let (vals, _t): (Tile<i32, { [32] }>, Token) = load_ptr_tko(
                ptrs,
                ordering::Weak,
                None::<scope::TileBlock>,
                Some(valid),
                None::<i32>,
                None,
                Latency::<1>,
            );
            let matched = valid & eq_tile(vals, expert.broadcast(shape![32]));
            let partial: Tile<i32, { [1] }> = reduce_sum(select(matched, ones, zeros), 0);
            let part: i32 = tile_to_scalar(partial.reshape(shape![]));
            count = count + part;
        }
        store_i32(expert_counts, expert, count);
    }

    /// Compute exclusive prefix-sum of `BM`-padded expert blocks (small-E fallback when `E < 16`).
    /// Grid: `(1, 1, 1)`.
    #[cutile::entry()]
    pub(super) unsafe fn moe_prefix_blocks<const E: i32, const BM: i32>(
        expert_counts: *const i32,
        expert_block_base: *mut i32,
        total_blocks: *mut i32,
    ) {
        let mut running: i32 = 0;
        for e in 0..E {
            let cnt = load_i32_ptr(expert_counts, e);
            let nb = (cnt + BM - 1) / BM;
            store_i32(expert_block_base, e, running);
            running = running + nb;
        }
        store_i32(total_blocks, 0, running);
    }

    /// Parallel two-level tile exclusive prefix-sum of `BM`-padded expert blocks when `E = ROWS * 16`.
    /// Grid: `(ROWS, 1, 1)`.
    #[cutile::entry()]
    pub(super) unsafe fn moe_prefix_blocks_16<const ROWS: i32, const BM: i32>(
        expert_counts: &Tensor<i32, { [ROWS, 16] }>,
        expert_block_base: *mut i32,
        total_blocks: *mut i32,
    ) {
        let row = program_id(0);
        let counts: Tile<i32, { [ROWS, 16] }> =
            expert_counts.partition(shape![ROWS, 16]).load([0, 0]);
        let nbs =
            (counts + (BM - 1).broadcast(shape![ROWS, 16])) / BM.broadcast(shape![ROWS, 16]);
        let row_sums: Tile<i32, { [ROWS] }> = reduce_sum(nbs, 1);
        let r_iota: Tile<i32, { [ROWS] }> = iota(shape![ROWS]);
        let r_i: Tile<i32, { [ROWS, ROWS] }> = r_iota
            .reshape(shape![ROWS, 1])
            .broadcast(shape![ROWS, ROWS]);
        let r_j: Tile<i32, { [ROWS, ROWS] }> = r_iota
            .reshape(shape![1, ROWS])
            .broadcast(shape![ROWS, ROWS]);
        let r_lower = lt_tile(r_j, r_i);
        let r_zero: Tile<i32, { [ROWS, ROWS] }> = constant(0i32, shape![ROWS, ROWS]);
        let row_bases: Tile<i32, { [ROWS] }> = reduce_sum(
            select(
                r_lower,
                row_sums
                    .reshape(shape![1, ROWS])
                    .broadcast(shape![ROWS, ROWS]),
                r_zero,
            ),
            1,
        );
        let r_zero_1d: Tile<i32, { [ROWS] }> = constant(0i32, shape![ROWS]);
        let my_row_base_tile: Tile<i32, { [1] }> = reduce_sum(
            select(
                eq_tile(r_iota, row.broadcast(shape![ROWS])),
                row_bases,
                r_zero_1d,
            ),
            0,
        );
        let my_row_base: i32 = tile_to_scalar(my_row_base_tile.reshape(shape![]));

        let my_counts: Tile<i32, { [16] }> = expert_counts
            .partition(shape![1, 16])
            .load([row, 0])
            .reshape(shape![16]);
        let my_nbs = (my_counts + (BM - 1).broadcast(shape![16])) / BM.broadcast(shape![16]);
        let c_iota: Tile<i32, { [16] }> = iota(shape![16]);
        let c_i: Tile<i32, { [16, 16] }> = c_iota
            .reshape(shape![16, 1])
            .broadcast(shape![16, 16]);
        let c_j: Tile<i32, { [16, 16] }> = c_iota
            .reshape(shape![1, 16])
            .broadcast(shape![16, 16]);
        let c_lower = lt_tile(c_j, c_i);
        let c_zero: Tile<i32, { [16, 16] }> = constant(0i32, shape![16, 16]);
        let intra: Tile<i32, { [16] }> = reduce_sum(
            select(
                c_lower,
                my_nbs.reshape(shape![1, 16]).broadcast(shape![16, 16]),
                c_zero,
            ),
            1,
        );
        let out_row = intra + my_row_base.broadcast(shape![16]);
        let dst_base = pointer_to_tile(expert_block_base);
        let dst_base = dst_base.reshape(shape![1]);
        let dst_base = dst_base.broadcast(shape![16]);
        let dst_ptrs = dst_base.offset_tile(c_iota + (row * 16).broadcast(shape![16]));
        store_ptr_tko(
            dst_ptrs,
            out_row,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            Latency::<1>,
        );
        if row == 0 {
            let tot: Tile<i32, { [1] }> = reduce_sum(row_sums, 0);
            let tot_scalar: i32 = tile_to_scalar(tot.reshape(shape![]));
            store_i32(total_blocks, 0, tot_scalar);
        }
    }

    /// Scatter routed slot indices into `[max_blocks, BM]` padded with `-1` and record
    /// `block_expert[base_block..base_block + nb] = expert` in parallel across experts.
    /// Grid: `(E, 1, 1)`.
    #[cutile::entry()]
    pub(super) unsafe fn moe_scatter_slots<const BM: i32>(
        expert_counts: *const i32,
        expert_block_base: *const i32,
        selected: *const i32,
        block_expert: *mut i32,
        block_slots: *mut i32,
        total_slots: i32,
    ) {
        let expert = program_id(0);
        let cnt = load_i32_ptr(expert_counts, expert);
        if cnt > 0 {
            let base_block = load_i32_ptr(expert_block_base, expert);
            let nb = (cnt + BM - 1) / BM;
            for k in 0..nb {
                store_i32(block_expert, base_block + k, expert);
            }
            let base_slot = base_block * BM;
            let mut pos: i32 = 0;
            for s in 0..total_slots {
                let id = load_i32_ptr(selected, s);
                if id == expert {
                    store_i32(block_slots, base_slot + pos, s);
                    pos = pos + 1;
                }
            }
            for pad in pos..(nb * BM) {
                store_i32(block_slots, base_slot + pad, 0 - 1);
            }
        }
    }

    /// Token-grouped MoE MMA: packs up to `BM` tokens sharing one expert ID into a single
    /// Tensor Core MMA block, amortizing expert weight reads across the batch.
    #[cutile::entry(optimization_hints = (sm_120 = (occupancy = 2,),))]
    pub(super) unsafe fn expert_mma_grouped<
        T: ElementType,
        const K: i32,
        const N: i32,
        const BM: i32,
    >(
        out: *mut T,
        x: &Tensor<T, { [-1, K] }>,
        weight: &Tensor<T, { [-1, K] }>,
        block_expert: *const i32,
        block_slots: &Tensor<i32, { [-1, BM] }>,
        total_blocks: *const i32,
        input_repeat: i32,
    ) {
        expert_mma_grouped_impl::<T, K, N, BM, false>(
            out,
            x,
            weight,
            block_expert,
            block_slots,
            total_blocks,
            input_repeat,
            0,
        );
    }

    #[cutile::entry(optimization_hints = (sm_120 = (occupancy = 2,),))]
    pub(super) unsafe fn expert_mma_grouped_partition<
        T: ElementType,
        const K: i32,
        const N: i32,
        const BM: i32,
    >(
        out: *mut T,
        x: &Tensor<T, { [-1, K] }>,
        weight: &Tensor<T, { [-1, K] }>,
        block_expert: *const i32,
        block_slots: &Tensor<i32, { [-1, BM] }>,
        total_blocks: *const i32,
        input_repeat: i32,
        first_expert: i32,
    ) {
        expert_mma_grouped_impl::<T, K, N, BM, true>(
            out,
            x,
            weight,
            block_expert,
            block_slots,
            total_blocks,
            input_repeat,
            first_expert,
        );
    }

    unsafe fn expert_mma_grouped_impl<
        T: ElementType,
        const K: i32,
        const N: i32,
        const BM: i32,
        const PARTITIONED: bool,
    >(
        out: *mut T,
        x: &Tensor<T, { [-1, K] }>,
        weight: &Tensor<T, { [-1, K] }>,
        block_expert: *const i32,
        block_slots: &Tensor<i32, { [-1, BM] }>,
        total_blocks: *const i32,
        input_repeat: i32,
        first_expert: i32,
    ) {
        let pid = get_tile_block_id();
        let tb = load_i32_ptr(total_blocks, 0);
        if pid.0 < tb {
            let id = load_i32_ptr(block_expert, pid.0) - first_expert;
            let slots: Tile<i32, { [BM] }> = block_slots
                .partition(shape![1, BM])
                .load([pid.0, 0])
                .reshape(shape![BM]);
            let zero_bm: Tile<i32, { [BM] }> = constant(0i32, shape![BM]);
            let one_bm: Tile<i32, { [BM] }> = constant(1i32, shape![BM]);
            let valid_slot = lt_tile(zero_bm, slots + one_bm);
            let safe_slots = select(valid_slot, slots, zero_bm);
            let out_cols: Tile<i32, { [EXPERT_OUTPUT_COLUMNS] }> =
                iota(shape![EXPERT_OUTPUT_COLUMNS]);
            let out_offsets = (safe_slots * N.broadcast(shape![BM]))
                .reshape(shape![BM, 1])
                .broadcast(shape![BM, EXPERT_OUTPUT_COLUMNS])
                + (out_cols
                    + (pid.1 * EXPERT_OUTPUT_COLUMNS).broadcast(shape![EXPERT_OUTPUT_COLUMNS]))
                .reshape(shape![1, EXPERT_OUTPUT_COLUMNS])
                .broadcast(shape![BM, EXPERT_OUTPUT_COLUMNS]);
            let out_mask = valid_slot
                .reshape(shape![BM, 1])
                .broadcast(shape![BM, EXPERT_OUTPUT_COLUMNS]);
            let out_base = pointer_to_tile(out);
            let out_base = out_base.reshape(shape![1, 1]);
            let out_base = out_base.broadcast(shape![BM, EXPERT_OUTPUT_COLUMNS]);
            let out_ptrs = out_base.offset_tile(out_offsets);

            if PARTITIONED == false || (id >= 0 && id < weight.shape()[0] / N) {
                let in_rows = safe_slots / input_repeat.broadcast(shape![BM]);
                let k_cols: Tile<i32, { [EXPERT_REDUCTION_COLUMNS] }> =
                    iota(shape![EXPERT_REDUCTION_COLUMNS]);
                let row_offs = (in_rows * K.broadcast(shape![BM]))
                    .reshape(shape![BM, 1])
                    .broadcast(shape![BM, EXPERT_REDUCTION_COLUMNS]);
                let x_mask = valid_slot
                    .reshape(shape![BM, 1])
                    .broadcast(shape![BM, EXPERT_REDUCTION_COLUMNS]);
                let x_base = pointer_to_tile(x.as_ptr());
                let x_base = x_base.reshape(shape![1, 1]);
                let x_base = x_base.broadcast(shape![BM, EXPERT_REDUCTION_COLUMNS]);
                let columns_per_expert: i32 = N / EXPERT_OUTPUT_COLUMNS;
                let column = id * columns_per_expert + pid.1;
                let mut acc: Tile<f32, { [BM, EXPERT_OUTPUT_COLUMNS] }> =
                    constant(0.0f32, shape![BM, EXPERT_OUTPUT_COLUMNS]);
                for block in 0..(K / EXPERT_REDUCTION_COLUMNS) {
                    let x_offs = row_offs
                        + (k_cols
                            + (block * EXPERT_REDUCTION_COLUMNS)
                                .broadcast(shape![EXPERT_REDUCTION_COLUMNS]))
                        .reshape(shape![1, EXPERT_REDUCTION_COLUMNS])
                        .broadcast(shape![BM, EXPERT_REDUCTION_COLUMNS]);
                    let x_ptrs = x_base.offset_tile(x_offs);
                    let (input, _t): (Tile<T, { [BM, EXPERT_REDUCTION_COLUMNS] }>, Token) =
                        load_ptr_tko(
                            x_ptrs,
                            ordering::Weak,
                            None::<scope::TileBlock>,
                            Some(x_mask),
                            None::<T>,
                            None,
                            Latency::<1>,
                        );
                    let w = weight
                        .partition(shape![EXPERT_OUTPUT_COLUMNS, EXPERT_REDUCTION_COLUMNS])
                        .load([column, block]);
                    acc = mma(input, w.transpose(), acc);
                }
                let result: Tile<T, { [BM, EXPERT_OUTPUT_COLUMNS] }> = convert_tile(acc);
                store_ptr_tko(
                    out_ptrs,
                    result,
                    ordering::Weak,
                    None::<scope::TileBlock>,
                    Some(out_mask),
                    None,
                    Latency::<1>,
                );
            } else {
                let zero_out: Tile<f32, { [BM, EXPERT_OUTPUT_COLUMNS] }> =
                    constant(0.0f32, shape![BM, EXPERT_OUTPUT_COLUMNS]);
                let zero_out: Tile<T, { [BM, EXPERT_OUTPUT_COLUMNS] }> = convert_tile(zero_out);
                store_ptr_tko(
                    out_ptrs,
                    zero_out,
                    ordering::Weak,
                    None::<scope::TileBlock>,
                    Some(out_mask),
                    None,
                    Latency::<1>,
                );
            }
        }
    }

    /// Two-stage greedy argmax with in-register IEEE-754 finite validation (`x - x == 0.0`).
    /// Any NaN or +/-Inf in `[0..len)` propagates sentinel `-1` into `indices`.
    #[cutile::entry()]
    pub(super) fn argmax_blocks_checked<const BLOCK: i32>(
        maxima: &mut Tensor<f32, { [1, 1] }>,
        indices: &mut Tensor<i32, { [1, 1] }>,
        logits: &Tensor<f32, { [-1, -1] }>,
        len: i32,
    ) {
        let pid = get_tile_block_id();
        let offsets: Tile<i32, { [BLOCK] }> = iota(shape![BLOCK]);
        let ids = offsets + (pid.1 * BLOCK).broadcast(shape![BLOCK]);
        let valid = lt_tile(ids, len.broadcast(shape![BLOCK]));
        let zero_f: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape![BLOCK]);
        let neg: Tile<f32, { [BLOCK] }> = constant(f32::NEG_INFINITY, shape![BLOCK]);
        let raw = logits
            .partition(shape![1, BLOCK])
            .load([pid.0, pid.1])
            .reshape(shape![BLOCK]);
        let finite_val = select(valid, raw, zero_f);
        let is_finite = eq_tile(finite_val - finite_val, zero_f);
        let zero_i: Tile<i32, { [BLOCK] }> = constant(0i32, shape![BLOCK]);
        let one_i: Tile<i32, { [BLOCK] }> = constant(1i32, shape![BLOCK]);
        let bad_count: Tile<i32, { [1] }> = reduce_sum(select(is_finite, zero_i, one_i), 0);
        let has_bad: i32 = tile_to_scalar(bad_count.reshape(shape![]));
        let values = select(valid, raw, neg);
        let maximum: Tile<f32, { [1] }> = reduce_max(values, 0);
        let big: Tile<i32, { [BLOCK] }> = constant(2147483647i32, shape![BLOCK]);
        let max_value: f32 = tile_to_scalar(maximum.reshape(shape![]));
        let mask = valid & eq_tile(values, max_value.broadcast(shape![BLOCK]));
        let candidates = select(mask, ids, big);
        let index: Tile<i32, { [1] }> = reduce_min(candidates, 0);
        let idx_scalar: i32 = tile_to_scalar(index.reshape(shape![]));
        let out_scalar: i32 = if has_bad > 0 { 0i32 - 1i32 } else { idx_scalar };
        maxima.store(maximum.reshape(shape![1, 1]));
        indices.store(out_scalar.broadcast(shape![1, 1]));
    }

    /// Final greedy argmax reduction propagating `-1` if any block detected non-finite logits.
    #[cutile::entry()]
    pub(super) fn argmax_final_checked<const BLOCK: i32>(
        out: &mut Tensor<i32, { [1] }>,
        maxima: &Tensor<f32, { [-1, -1] }>,
        indices: &Tensor<i32, { [-1, -1] }>,
        count: i32,
    ) {
        let offsets: Tile<i32, { [BLOCK] }> = iota(shape![BLOCK]);
        let valid = lt_tile(offsets, count.broadcast(shape![BLOCK]));
        let neg: Tile<f32, { [BLOCK] }> = constant(f32::NEG_INFINITY, shape![BLOCK]);
        let values = select(
            valid,
            maxima
                .partition(shape![1, BLOCK])
                .load([program_id(0), 0])
                .reshape(shape![BLOCK]),
            neg,
        );
        let raw_indices = indices
            .partition(shape![1, BLOCK])
            .load([program_id(0), 0])
            .reshape(shape![BLOCK]);
        let zero_i: Tile<i32, { [BLOCK] }> = constant(0i32, shape![BLOCK]);
        let one_i: Tile<i32, { [BLOCK] }> = constant(1i32, shape![BLOCK]);
        let bad_mask = valid & lt_tile(raw_indices, zero_i);
        let bad_count: Tile<i32, { [1] }> = reduce_sum(select(bad_mask, one_i, zero_i), 0);
        let has_bad: i32 = tile_to_scalar(bad_count.reshape(shape![]));
        let maximum: Tile<f32, { [1] }> = reduce_max(values, 0);
        let big: Tile<i32, { [BLOCK] }> = constant(2147483647i32, shape![BLOCK]);
        let max_value: f32 = tile_to_scalar(maximum.reshape(shape![]));
        let mask = valid & eq_tile(values, max_value.broadcast(shape![BLOCK]));
        let candidates = select(mask, raw_indices, big);
        let index: Tile<i32, { [1] }> = reduce_min(candidates, 0);
        let idx_scalar: i32 = tile_to_scalar(index.reshape(shape![]));
        let out_scalar: i32 = if has_bad > 0 { 0i32 - 1i32 } else { idx_scalar };
        out.store(out_scalar.broadcast(shape![1]));
    }

    /// Batched GPU commit of accepted GDN conv snapshots across all `(layer, req)` pairs.
    /// Grid: `(num_delta * B, C / POINTWISE_COLUMNS, 1)`.
    #[cutile::entry()]
    pub(super) unsafe fn commit_conv_packed<T: ElementType, const C: i32>(
        live_ptrs: &Tensor<u64, { [-1] }>,
        snap_ptrs: &Tensor<u64, { [-1] }>,
        snap_indices: &Tensor<i32, { [-1] }>,
        batch_size: i32,
    ) {
        let pair = program_id(0);
        let block = program_id(1);
        let req = pair % batch_size;
        let snap_idx = load_i32(snap_indices, req);

        let live_addr = live_ptrs
            .partition(shape![1])
            .load([pair * 2])
            .reshape(shape![]);
        let live_addr = assume_div_by::<_, 16>(live_addr);
        let live_ptr: PointerTile<*mut T, { [] }> = int_to_ptr(live_addr);

        let snap_addr = snap_ptrs
            .partition(shape![1])
            .load([pair * 2])
            .reshape(shape![]);
        let snap_addr = assume_div_by::<_, 16>(snap_addr);
        let snap_ptr: PointerTile<*mut T, { [] }> = int_to_ptr(snap_addr);

        let cols: Tile<i32, { [POINTWISE_COLUMNS] }> = iota(shape![POINTWISE_COLUMNS]);
        let col_offs = cols + (block * POINTWISE_COLUMNS).broadcast(shape![POINTWISE_COLUMNS]);
        let snap_base = snap_ptr;
        let snap_base = snap_base.reshape(shape![1]);
        let snap_base = snap_base.broadcast(shape![POINTWISE_COLUMNS]);
        let live_base = live_ptr;
        let live_base = live_base.reshape(shape![1]);
        let live_base = live_base.broadcast(shape![POINTWISE_COLUMNS]);
        for h_row in 0..CONV_HISTORY_LEN {
            let src_row = snap_idx * CONV_HISTORY_LEN + h_row;
            let src_ptrs =
                snap_base.offset_tile(col_offs + (src_row * C).broadcast(shape![POINTWISE_COLUMNS]));
            let (vals, _t): (Tile<T, { [POINTWISE_COLUMNS] }>, Token) = load_ptr_tko(
                src_ptrs,
                ordering::Weak,
                None::<scope::TileBlock>,
                None,
                None,
                None,
                Latency::<1>,
            );
            let dst_ptrs =
                live_base.offset_tile(col_offs + (h_row * C).broadcast(shape![POINTWISE_COLUMNS]));
            store_ptr_tko(
                dst_ptrs,
                vals,
                ordering::Weak,
                None::<scope::TileBlock>,
                None,
                None,
                Latency::<1>,
            );
        }
    }

    /// Batched GPU commit of accepted GDN recurrent FP32 snapshots across all `(layer, req)` pairs.
    /// Grid: `(num_delta * B, (VH * K) / 16, 1)`.
    #[cutile::entry()]
    pub(super) unsafe fn commit_recurrent_packed<const VH: i32, const K: i32, const V: i32>(
        live_ptrs: &Tensor<u64, { [-1] }>,
        snap_ptrs: &Tensor<u64, { [-1] }>,
        snap_indices: &Tensor<i32, { [-1] }>,
        batch_size: i32,
    ) {
        let pair = program_id(0);
        let row_block = program_id(1);
        let req = pair % batch_size;
        let snap_idx = load_i32(snap_indices, req);

        let live_addr = live_ptrs
            .partition(shape![1])
            .load([pair * 2 + 1])
            .reshape(shape![]);
        let live_addr = assume_div_by::<_, 16>(live_addr);
        let live_ptr: PointerTile<*mut f32, { [] }> = int_to_ptr(live_addr);

        let snap_addr = snap_ptrs
            .partition(shape![1])
            .load([pair * 2 + 1])
            .reshape(shape![]);
        let snap_addr = assume_div_by::<_, 16>(snap_addr);
        let snap_ptr: PointerTile<*mut f32, { [] }> = int_to_ptr(snap_addr);

        let rows: Tile<i32, { [16] }> = iota(shape![16]);
        let cols: Tile<i32, { [V] }> = iota(shape![V]);
        let offsets = ((rows + (row_block * 16).broadcast(shape![16])) * V.broadcast(shape![16]))
            .reshape(shape![16, 1])
            .broadcast(shape![16, V])
            + cols.reshape(shape![1, V]).broadcast(shape![16, V]);
        let step_stride = VH * K * V;
        let snap_base = snap_ptr;
        let snap_base = snap_base.reshape(shape![1, 1]);
        let snap_base = snap_base.broadcast(shape![16, V]);
        let live_base = live_ptr;
        let live_base = live_base.reshape(shape![1, 1]);
        let live_base = live_base.broadcast(shape![16, V]);
        let src_ptrs =
            snap_base.offset_tile(offsets + (snap_idx * step_stride).broadcast(shape![16, V]));
        let (vals, _t): (Tile<f32, { [16, V] }>, Token) = load_ptr_tko(
            src_ptrs,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            None,
            Latency::<1>,
        );
        let dst_ptrs = live_base.offset_tile(offsets);
        store_ptr_tko(
            dst_ptrs,
            vals,
            ordering::Weak,
            None::<scope::TileBlock>,
            None,
            None,
            Latency::<1>,
        );
    }
}
