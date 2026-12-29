// One layer, two axes. Each axis holds tile count, physical width and
// 257 logical boundaries in physical order.
bool lower_rate_map(const std::vector<AirVal>& a, AirVal& out) {
    uint64_t layer=1;
    if(a.size()!=3 || !a[0].ssa || !a[1].is_ptr || !a[2].ssa ||
       !eval_const_u64(a[2].ssa,layer) || layer)
        return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,"unsupported raster layer");
    uint32_t f=0;
    for(unsigned i=0;i<cur_mod_->types.size();++i)
        if(cur_mod_->types[i].kind==TypeKind::Float) f=i;
    nir_def *result[2];
    for(int axis=0;axis<2;++axis) {
        auto read=[&](int word,nir_def *index,nir_def *&v) {
            PointerRef p=a[1].ptr;
            auto *off=nir_imm_int(&b_,4*(axis*259+word));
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
        auto *idx=nir_imm_int(&b_,0);
        for(int step=128;step;step/=2) {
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
    out.ssa=nir_vec2(&b_,result[0],result[1]);
    return true;
}

// Shared ICB record ABI (matches NMDrawRecords in RateAndDraw.inc):
// Header: 64 bytes, uint32_t maxCount at offset 0.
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
    nir_pop_if(&b_,guard);
    return ok;
}
