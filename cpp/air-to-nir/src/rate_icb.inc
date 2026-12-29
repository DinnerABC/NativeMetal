// One layer, two axes. Each axis holds sample density, count and
// 257 cumulative physical coordinates in screen order.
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
        nir_def *scale,*count,*lo,*hi;
        if(!read(0,nullptr,scale)||!read(1,nullptr,count)) return false;
        auto *pos=nir_fmul(&b_,nir_channel(&b_,a[0].ssa,axis),scale);
        pos=nir_fmax(&b_,nir_imm_float(&b_,0),nir_fmin(&b_,pos,count));
        auto *idx=nir_umin(&b_,nir_f2u32(&b_,pos),nir_imm_int(&b_,255));
        if(!read(2,idx,lo)||!read(3,idx,hi)) return false;
        result[axis]=nir_flrp(&b_,lo,hi,nir_fsub(&b_,pos,nir_u2f32(&b_,idx)));
    }
    out.ssa=nir_vec2(&b_,result[0],result[1]);
    return true;
}

// Draw-only GPU encoding. The first 64 bytes contain the capacity.
// Each record starts with MTLDrawPrimitivesIndirectArguments followed by
// three vertex buffer addresses. No support for indexed draws or PSO changes.
bool lower_render_command(const std::vector<AirVal>& a,bool draw) {
    auto bad=[&](){return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,"unsupported indirect render command");};
    if(a.size()!=(draw?7:5)||!a[0].is_ptr||!a[1].ssa) return bad();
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
    if(draw) {
        uint64_t prim=0;
        if(!a[2].ssa||!eval_const_u64(a[2].ssa,prim)||prim!=3) return bad();
        for(int i=3;i<=6;++i) if(!a[i].ssa) return bad();
    } else {
        if(!a[4].ssa||!eval_const_u64(a[4].ssa,slot)||slot>=3||
           !a[2].is_ptr||!(addr=materialize_buffer_va(a[2].ptr))) return bad();
    }
    auto *guard=nir_push_if(&b_,nir_ult(&b_,a[1].ssa,capacity.ssa));
    auto *record=nir_imul_imm(&b_,a[1].ssa,64);
    auto write=[&](int offset,nir_def *v) {
        p.byte_offset=nir_iadd_imm(&b_,record,64+offset);
        AirVal val{}; val.type_id=word; val.ssa=v;
        return lower_store(p,val,4);
    };
    bool ok=draw ? write(0,a[4].ssa)&&write(4,a[5].ssa)&&write(8,a[3].ssa)&&write(12,a[6].ssa)
        : write(16+8*slot,nir_unpack_64_2x32_split_x(&b_,addr))&&
          write(20+8*slot,nir_unpack_64_2x32_split_y(&b_,addr));
    nir_pop_if(&b_,guard);
    return ok;
}
