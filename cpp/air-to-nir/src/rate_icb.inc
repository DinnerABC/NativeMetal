// Up to two layers, two axes per layer. Each axis holds tile count, physical width and
// 513 logical boundaries in physical order.
bool lower_rate_map(const std::vector<AirVal>& a, AirVal& out, bool inverse) {
    uint64_t layer=0;
    if(a.size()!=3 || !a[0].ssa || !a[1].is_ptr || !a[2].ssa ||
       (eval_const_u64(a[2].ssa,layer) && layer>1))
        return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,"unsupported raster layer");
    uint32_t f=0;
    for(unsigned i=0;i<cur_mod_->types.size();++i)
        if(cur_mod_->types[i].kind==TypeKind::Float) f=i;
    // Header contains the actual layer count. Guard the address before
    // loading either axis, even for out-of-range per-lane indices.
    AirVal count{};
    if (!lower_load(a[1].ptr,f,4,count) || !count.ssa) return false;
    auto *idxLayer=nir_u2u32(&b_,a[2].ssa);
    auto *valid=nir_iand(&b_,nir_ult_imm(&b_,idxLayer,2),
        nir_ult(&b_,idxLayer,nir_f2u32(&b_,count.ssa)));
    auto *base=nir_imul_imm(&b_,nir_bcsel(&b_,valid,idxLayer,nir_imm_int(&b_,0)),4120);
    nir_def *result[2];
    for(int axis=0;axis<2;++axis) {
        auto read=[&](int word,nir_def *index,nir_def *&v) {
            PointerRef p=a[1].ptr;
            auto *off=nir_iadd_imm(&b_,base,16+4*(axis*515+word));
            if(index) off=nir_iadd(&b_,off,nir_imul_imm(&b_,index,4));
            p.byte_offset=p.byte_offset?nir_iadd(&b_,p.byte_offset,off):off;
            AirVal val{};
            if(!lower_load(p,f,4,val)||!val.ssa) return false;
            v=val.ssa;
            return true;
        };
        nir_def *tiles,*width,*lo,*hi;
        if(!read(0,nullptr,tiles)||!read(1,nullptr,width)) return false;
        auto *x=nir_fmax(&b_,nir_channel(&b_,a[0].ssa,axis),nir_imm_float(&b_,0));
        if (inverse) {
            // Physical tiles are 32 pixels apart. The inclusive right edge
            // belongs to the final tile, which can be shorter than 32.
            x=nir_fmin(&b_,x,width);
            auto *last=nir_fmax(&b_,nir_fsub(&b_,tiles,nir_imm_float(&b_,1)),nir_imm_float(&b_,0));
            auto *tile=nir_fmin(&b_,nir_fmul_imm(&b_,x,1.f/32.f),last);
            auto *idx=nir_f2u32(&b_,nir_fmin(&b_,tile,nir_imm_float(&b_,511)));
            if(!read(2,idx,lo)||!read(3,idx,hi)) return false;
            auto *origin=nir_fmul_imm(&b_,nir_u2f32(&b_,idx),32);
            auto *len=nir_fmin(&b_,nir_fsub(&b_,width,origin),nir_imm_float(&b_,32));
            auto *frac=nir_fsat(&b_,nir_fdiv(&b_,nir_fsub(&b_,x,origin),len));
            result[axis]=nir_fadd(&b_,lo,nir_fmul(&b_,frac,nir_fsub(&b_,hi,lo)));
            continue;
        }
        auto *idx=nir_imm_int(&b_,0);
        for(int step=256;step;step/=2) {
            auto *trial=nir_iadd_imm(&b_,idx,step);
            nir_def *edge;
            if(!read(2,trial,edge)) return false;
            auto *take=nir_iand(&b_,nir_flt(&b_,nir_u2f32(&b_,trial),tiles),nir_fge(&b_,x,edge));
            idx=nir_bcsel(&b_,take,trial,idx);
        }
        if(!read(2,idx,lo)||!read(3,idx,hi)) return false;
        auto *origin=nir_fmul_imm(&b_,nir_u2f32(&b_,idx),32);
        auto *len=nir_fmin(&b_,nir_fsub(&b_,width,origin),nir_imm_float(&b_,32));
        auto *frac=nir_fsat(&b_,nir_fdiv(&b_,nir_fsub(&b_,x,lo),nir_fsub(&b_,hi,lo)));
        result[axis]=nir_fadd(&b_,origin,nir_fmul(&b_,frac,len));
    }
    out.ssa=nir_bcsel(&b_,valid,nir_vec2(&b_,result[0],result[1]),nir_imm_vec2(&b_,0,0));
    return true;
}

// Shared ICB record ABI (matches NMDrawRecords in RateAndDraw.inc):
// Header: 64 bytes, uint32_t maxCount at offset 0. Inherited types at 4,
// immutable index arena VA and byte length at 8 and 16. In inherited mode
// bytes 32..71 are two bounded indirect indexed lanes (uint16, uint32).
// Record: 192 bytes each, starting at byte 64 + index * 192:
//   [0..19]   MTLDrawPrimitivesIndirectArguments or MTLDrawIndexedPrimitivesIndirectArguments
//   [20..23]  primitiveType (3 = triangle)
//   [24..31]  indexBuffer GPU VA (uint64)
//   [32..95]  vertexBuffer GPU VAs [0..7]
//   [96..159] fragmentBuffer GPU VAs [0..7]
//   [160..163] commandKind (0 = empty, 1 = draw, 2 = drawIndexed)
//   [164..167] indexType (0 = uint16, 1 = uint32)
//   [168..191] reserved (0)
enum class RenderCmdOp {
    SetVertexBuffer,
    SetFragmentBuffer,
    Draw,
    DrawIndexedU32,
    DrawIndexedU16,
    Reset,
};

bool lower_render_command(const std::vector<AirVal>& a, RenderCmdOp op) {
    auto bad=[&](){return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,"unsupported indirect render command");};
    size_t expected = 0;
    switch (op) {
        case RenderCmdOp::SetVertexBuffer: expected = 5; break;
        case RenderCmdOp::SetFragmentBuffer: expected = 4; break;
        case RenderCmdOp::Draw: expected = 7; break;
        case RenderCmdOp::DrawIndexedU32:
        case RenderCmdOp::DrawIndexedU16: expected = 8; break;
        case RenderCmdOp::Reset: expected = 2; break;
    }
    if(a.size()!=expected||!a[0].is_ptr||!a[1].ssa) return bad();
    uint32_t word=0;
    for(unsigned i=0;i<cur_mod_->types.size();++i) {
        auto &t=cur_mod_->types[i];
        if(t.kind==TypeKind::Integer && t.bit_width==32) word=i;
    }
    auto *base=materialize_buffer_va(a[0].ptr);
    if(!base || !word) return bad();
    PointerRef p{};
    p.kind=PtrKind::GlobalAddr;
    p.global_va=base;
    AirVal capacity{};
    if(!lower_load(p,word,4,capacity)||!capacity.ssa) return false;
    uint64_t slot=0;
    nir_def *addr=nullptr;
    if(op==RenderCmdOp::Draw) {
        uint64_t prim=0;
        if(!a[2].ssa||!eval_const_u64(a[2].ssa,prim)||prim!=3) return bad();
        for(int i=3;i<=6;++i) if(!a[i].ssa) return bad();
    } else if(op==RenderCmdOp::DrawIndexedU32 || op==RenderCmdOp::DrawIndexedU16) {
        uint64_t prim=0;
        if(!a[2].ssa||!eval_const_u64(a[2].ssa,prim)||prim!=3) return bad();
        if(!a[3].ssa||!a[5].ssa||!a[6].ssa||!a[7].ssa) return bad();
        if(!a[4].is_ptr||!(addr=materialize_buffer_va(a[4].ptr))) return bad();
    } else if(op==RenderCmdOp::SetVertexBuffer) {
        if(!a[4].ssa||!eval_const_u64(a[4].ssa,slot)||slot>=8||
           !a[2].is_ptr||!(addr=materialize_buffer_va(a[2].ptr))) return bad();
    } else if(op==RenderCmdOp::SetFragmentBuffer) {
        if(!a[3].ssa||!eval_const_u64(a[3].ssa,slot)||slot>=8||
           !a[2].is_ptr||!(addr=materialize_buffer_va(a[2].ptr))) return bad();
    }
    auto *guard=nir_push_if(&b_,nir_ult(&b_,a[1].ssa,capacity.ssa));
    auto *record=nir_imul_imm(&b_,a[1].ssa,192);
    auto write=[&](int offset,nir_def *v) {
        p.byte_offset=nir_iadd_imm(&b_,record,64+offset);
        AirVal val{}; val.type_id=word; val.ssa=v;
        return lower_store(p,val,4);
    };
    bool ok = false;
    switch (op) {
        case RenderCmdOp::Draw:
            // MTLDrawPrimitivesIndirectArguments: vertexCount, instanceCount, vertexStart, baseInstance
            ok = write(0,a[4].ssa) && write(4,a[5].ssa) && write(8,a[3].ssa) && write(12,a[6].ssa) &&
                 write(16,nir_imm_int(&b_,0)) && write(20,nir_imm_int(&b_,3)) &&
                 write(160,nir_imm_int(&b_,1)) && write(164,nir_imm_int(&b_,0));
            break;
        case RenderCmdOp::DrawIndexedU32:
        case RenderCmdOp::DrawIndexedU16:
            // MTLDrawIndexedPrimitivesIndirectArguments: indexCount, instanceCount, indexStart(0), baseVertex, baseInstance
            ok = write(0,a[3].ssa) && write(4,a[5].ssa) && write(8,nir_imm_int(&b_,0)) &&
                 write(12,a[6].ssa) && write(16,a[7].ssa) && write(20,nir_imm_int(&b_,3)) &&
                 write(24,nir_unpack_64_2x32_split_x(&b_,addr)) &&
                 write(28,nir_unpack_64_2x32_split_y(&b_,addr)) &&
                 write(160,nir_imm_int(&b_,2)) &&
                 write(164,nir_imm_int(&b_,op==RenderCmdOp::DrawIndexedU32?1:0));
            break;
        case RenderCmdOp::SetVertexBuffer:
            ok = write(32+8*(int)slot,nir_unpack_64_2x32_split_x(&b_,addr)) &&
                 write(36+8*(int)slot,nir_unpack_64_2x32_split_y(&b_,addr));
            break;
        case RenderCmdOp::SetFragmentBuffer:
            ok = write(96+8*(int)slot,nir_unpack_64_2x32_split_x(&b_,addr)) &&
                 write(100+8*(int)slot,nir_unpack_64_2x32_split_y(&b_,addr));
            break;
        case RenderCmdOp::Reset: {
            ok = true;
            auto *zero = nir_imm_int(&b_,0);
            for (int off = 0; off < 192; off += 4)
                ok = ok && write(off, zero);
            break;
        }
    }
    if (ok && (op == RenderCmdOp::Draw || op == RenderCmdOp::DrawIndexedU32 ||
               op == RenderCmdOp::DrawIndexedU16)) {
        AirVal header[4]{};
        for (int i = 0; i < 4; ++i) {
            p.byte_offset = nir_imm_int(&b_, 4 + i * 4);
            if (!lower_load(p,word,4,header[i]) || !header[i].ssa) return false;
        }
        auto *inherited = nir_push_if(&b_, nir_ine_imm(&b_, header[0].ssa, 0));
        auto *zero = nir_imm_int(&b_,0);
        // Invalidate stale lanes on slot reuse. CP consumes a zero instance
        // count without running the VS. Never let a shader select a CP VA.
        if (op == RenderCmdOp::Draw) {
            ok = write(36,zero) && write(56,zero);
        } else {
            const bool wide = op == RenderCmdOp::DrawIndexedU32;
            const int lane = wide ? 52 : 32;
            const int shift = wide ? 2 : 1;
            auto *arena = nir_pack_64_2x32(&b_,nir_vec2(&b_,header[1].ssa,header[2].ssa));
            auto *delta = nir_isub(&b_,addr,arena);
            auto *lo = nir_unpack_64_2x32_split_x(&b_,delta);
            auto *hi = nir_unpack_64_2x32_split_y(&b_,delta);
            auto *valid = nir_ieq_imm(&b_,nir_ior(&b_,hi,nir_iand_imm(&b_,lo,(1 << shift)-1)),0);
            auto *len = header[3].ssa;
            auto *available = nir_ushr_imm(&b_,nir_isub(&b_,len,lo),shift);
            valid = nir_iand(&b_,valid,nir_uge(&b_,len,lo));
            valid = nir_iand(&b_,valid,nir_uge(&b_,available,a[3].ssa));
            ok = write(4,zero) && write(wide ? 36 : 56,zero) &&
                 write(lane,nir_bcsel(&b_,valid,a[3].ssa,zero)) &&
                 write(lane+4,nir_bcsel(&b_,valid,a[5].ssa,zero)) &&
                 write(lane+8,nir_bcsel(&b_,valid,nir_ushr_imm(&b_,lo,shift),zero)) &&
                 write(lane+12,a[6].ssa) && write(lane+16,a[7].ssa);
        }
        nir_pop_if(&b_,inherited);
    }
    nir_pop_if(&b_,guard);
    return ok;
}
