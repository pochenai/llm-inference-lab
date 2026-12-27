pub(super) use ops::*;

#[cutile::module]
mod ops {
    use cutile::core::*;

    /// Copy exact words, preserving BF16/FP32 bits. Pooled KV resolves each logical
    /// token through its own table; no dense global state or host payload is used.
    #[cutile::entry()]
    pub(super) unsafe fn copy_words<
        const B: i32,
        const SRC_MAPPED: bool,
        const DST_MAPPED: bool,
    >(
        source: *const u32,
        destination: *mut u32,
        source_table: *const i32,
        destination_table: *const i32,
        source_table_base: i32,
        destination_table_base: i32,
        source_stride: i32,
        destination_stride: i32,
        source_offset: i32,
        destination_offset: i32,
        count: i32,
    ) {
        let row = program_id(0);
        let mut sr: Tile<i32, { [] }> = row.broadcast(shape![]);
        let mut dr: Tile<i32, { [] }> = row.broadcast(shape![]);
        if SRC_MAPPED {
            let p: PointerTile<*const i32, { [] }> = pointer_to_tile(source_table);
            let p: PointerTile<*const i32, { [] }> = p.offset(source_table_base + row);
            let (slot, _token): (Tile<i32, { [] }>, Token) = load_ptr_tko(
                p,
                ordering::Weak,
                None::<scope::TileBlock>,
                None,
                None,
                None,
                Latency::<1>,
            );
            sr = slot;
        }
        if DST_MAPPED {
            let p: PointerTile<*const i32, { [] }> = pointer_to_tile(destination_table);
            let p: PointerTile<*const i32, { [] }> = p.offset(destination_table_base + row);
            let (slot, _token): (Tile<i32, { [] }>, Token) = load_ptr_tko(
                p,
                ordering::Weak,
                None::<scope::TileBlock>,
                None,
                None,
                None,
                Latency::<1>,
            );
            dr = slot;
        }
        let local: Tile<i32, { [B] }> = iota(shape![B]);
        let columns = local + (program_id(1) * B).broadcast(shape![B]);
        let mask = lt_tile(columns, count.broadcast(shape![B]));
        let src: PointerTile<*const u32, { [] }> = pointer_to_tile(source);
        let src: PointerTile<*const u32, { [1] }> = src.reshape(shape![1]);
        let src: PointerTile<*const u32, { [B] }> = src.broadcast(shape![B]);
        let source_rows: Tile<i32, { [B] }> = sr.reshape(shape![1]).broadcast(shape![B]);
        let source_offsets: Tile<i32, { [B] }> = source_rows * source_stride.broadcast(shape![B])
            + source_offset.broadcast(shape![B])
            + columns;
        let src: PointerTile<*const u32, { [B] }> = src.offset_tile(source_offsets);
        let (values, _token): (Tile<u32, { [B] }>, Token) = load_ptr_tko(
            src,
            ordering::Weak,
            None::<scope::TileBlock>,
            Some(mask),
            Some(0u32),
            None,
            Latency::<1>,
        );
        let dst: PointerTile<*mut u32, { [] }> = pointer_to_tile(destination);
        let dst: PointerTile<*mut u32, { [1] }> = dst.reshape(shape![1]);
        let dst: PointerTile<*mut u32, { [B] }> = dst.broadcast(shape![B]);
        let destination_rows: Tile<i32, { [B] }> = dr.reshape(shape![1]).broadcast(shape![B]);
        let destination_offsets: Tile<i32, { [B] }> = destination_rows
            * destination_stride.broadcast(shape![B])
            + destination_offset.broadcast(shape![B])
            + columns;
        let dst: PointerTile<*mut u32, { [B] }> = dst.offset_tile(destination_offsets);
        store_ptr_tko(
            dst,
            values,
            ordering::Weak,
            None::<scope::TileBlock>,
            Some(mask),
            None,
            Latency::<1>,
        );
    }
}
