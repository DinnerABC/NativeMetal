// Rank-two inline device tensor. Keep the same 20-byte allocation as the
// shared descriptor, with a 64-bit VA, two strides and the valid row count.
if (name=="air.init_strided_private_tensor.i32.global" && a.size()==9 &&
    constant(1,2) && constant(5,1) && a[0].is_ptr && a[2].is_ptr &&
    a[3].is_ptr && a[4].is_ptr && can_materialize_buffer_va(a[2].ptr)) {
    auto *base=materialize_buffer_va(a[2].ptr);
    nir_def *sx,*sy,*rows;
    return base && read(a[4].ptr,0,sx) && read(a[4].ptr,4,sy) && read(a[3].ptr,4,rows) &&
        write(a[0].ptr,0,nir_unpack_64_2x32_split_x(&b_,base)) &&
        write(a[0].ptr,4,nir_unpack_64_2x32_split_y(&b_,base)) &&
        write(a[0].ptr,8,sx) && write(a[0].ptr,12,sy) && write(a[0].ptr,16,rows);
}
const bool qShared=name=="__tensorops_impl_matmul2d_op_run_cooperative_dv_f16_tg_f16_f32_v3";
const bool qReg=name=="__tensorops_impl_matmul2d_op_run_cooperative_dv_f16_f16_f32_v3";
const bool qLayout=starts_with(name,prefix.c_str()) && constant(3,32) && constant(4,0) &&
    constant(5,0) && constant(6,0) && constant(7,1) &&
    ((constant(1,32) && constant(2,32) && (constant(0,1)||constant(0,2))) ||
     (constant(1,64) && constant(2,64) && constant(0,2)));
if (qLayout || qShared || qReg) {
    auto lit=[&](int x){return nir_imm_int(&b_,x);};
    const bool wide=qShared || (qLayout && constant(1,64));
    const bool rhs=qLayout && constant(0,1);
    const unsigned bytes=rhs?2:4;
    auto *lane=nir_iand_imm(&b_,nir_load_local_invocation_index(&b_),wide?127:31);
    // 128 lanes x 32 values for 64x64, 32 lanes x 32 for 32x32.
    // Consecutive groups of four columns are written as float4 by MPS.
    auto column=[&](nir_def *i) {
        return wide?nir_iadd(&b_,i,nir_ishl_imm(&b_,nir_iand_imm(&b_,lane,1),5)):i;
    };
    auto *row=wide?nir_ushr_imm(&b_,lane,1):lane;
    if (qLayout) {
        const bool num=name==prefix+"num_elements_v3";
        unsigned t=num || name==prefix+"init_v3"?9:name==prefix+"data_size_v3"?8:
                   name==prefix+"get_coordinate_v3"?13:10;
        if (!constant(t,268435472) || !constant(t+1,268435472) ||
            (!num && !constant(t+2,268435488))) return unsupported();
        if (name==prefix+"data_size_v3" && a.size()==13) {
            out.ssa=nir_imm_int64(&b_,32*bytes);
            return true;
        }
        if (a.size()<13 || !a[8].is_ptr) return unsupported();
        if (num && a.size()==13) {
            out.ssa=nir_imm_intN_t(&b_,32,16);
            return true;
        }
        if (name==prefix+"init_v3" && a.size()==14) {
            for (unsigned j=0;j<32*bytes;j+=4) if (!write(a[8].ptr,j,lit(0))) return false;
            return true;
        }
        if (!a[9].ssa) return unsupported();
        auto *i=nir_u2u32(&b_,a[9].ssa);
        if (name==prefix+"get_element_pointer_v3" && a.size()==14) {
            out.is_ptr=true;
            out.ptr=field(a[8].ptr,nir_imul_imm(&b_,nir_bcsel(&b_,nir_ieq_imm(&b_,i,65535),lit(0),i),bytes));
            return true;
        }
        if (!rhs && name==prefix+"get_coordinate_v3" && a.size()==17 && a[10].is_ptr && constant(11,536870944))
            return write(a[10].ptr,0,column(i)) && write(a[10].ptr,4,row);
        return unsupported();
    }
    auto inlineView=[&](unsigned j) {
        return constant(j,2) && constant(j+1,0) && constant(j+2,0) && constant(j+3,0) &&
               constant(j+4,UINT32_MAX) && constant(j+5,UINT32_MAX);
    };
    if (!opts_.allow_fp16 || !half || a.size()!=(wide?18:12) || !a[1].is_ptr ||
        !a[8].is_ptr || !a[wide?15:9].is_ptr || !inlineView(2) ||
        (wide && !inlineView(9))) return unsupported();
    nir_def *lo,*hi,*sx,*sy,*rows,*base=nullptr,*bx=nullptr,*by=nullptr;
    auto left=a[1].ptr, right=a[8].ptr, dst=a[wide?15:9].ptr;
    if (!read(left,0,lo)||!read(left,4,hi)||!read(left,8,sx)||!read(left,12,sy)||!read(left,16,rows))
        return false;
    if (wide && (!read(right,0,base)||!read(right,12,bx)||!read(right,16,by))) return false;
    auto repeat=[&](auto body) {
        auto *counter=create_temp_var(glsl_uint_type(),"qmm_index");
        nir_store_var(&b_,counter,lit(0),1);
        auto *loop=nir_push_loop(&b_);
        auto *i=nir_load_var(&b_,counter);
        auto *end=nir_push_if(&b_,nir_uge(&b_,i,lit(32)));
        nir_jump(&b_,nir_jump_break);
        nir_pop_if(&b_,end);
        bool ok=body(i);
        nir_store_var(&b_,counter,nir_iadd_imm(&b_,i,1),1);
        nir_pop_loop(&b_,loop);
        return ok;
    };
    auto *acc=create_temp_var(glsl_float_type(),"qmm_sum");
    auto *va=nir_pack_64_2x32_split(&b_,lo,hi);
    auto *y=nir_bcsel(&b_,nir_ult(&b_,row,rows),row,lit(0));
    return repeat([&](nir_def *i) {
        auto *x=column(i);
        auto p=field(dst,nir_imul_imm(&b_,i,4));
        nir_def *initial;
        if (!read(p,0,initial)) return false;
        nir_store_var(&b_,acc,initial,1);
        if (!repeat([&](nir_def *k) {
            auto *index=nir_iadd(&b_,nir_imul(&b_,k,sx),nir_imul(&b_,y,sy));
            auto *addr=nir_iadd(&b_,va,nir_u2u64(&b_,nir_imul_imm(&b_,index,2)));
            struct _nir_load_global_indices rd{}; rd.align_mul=2;
            auto *u=_nir_build_load_global(&b_,1,16,addr,rd);
            AirVal v{};
            if (wide) {
                PointerRef b{}; b.kind=PtrKind::ThreadgroupBuffer; b.address_space=3;
                auto *offset=nir_iadd(&b_,nir_imul(&b_,x,bx),nir_imul(&b_,k,by));
                b.byte_offset=nir_iadd(&b_,base,nir_imul_imm(&b_,offset,2));
                if (!lower_load(b,half,2,v)) return false;
            } else {
                // QuantizedBlockLoaderCooperative packs [K/16][N/16][K%16/8][N%4].
                auto *slot=nir_ior(&b_,nir_iand_imm(&b_,k,16),nir_ushr_imm(&b_,nir_iand_imm(&b_,x,16),1));
                slot=nir_ior(&b_,slot,nir_ushr_imm(&b_,nir_iand_imm(&b_,k,8),1));
                slot=nir_ior(&b_,slot,nir_iand_imm(&b_,x,3));
                if (!lower_load(field(right,nir_imul_imm(&b_,slot,2)),half,2,v)) return false;
                auto *src=nir_iand_imm(&b_,nir_load_subgroup_invocation(&b_),~31);
                src=nir_ior(&b_,src,nir_ishl_imm(&b_,nir_iand_imm(&b_,k,3),1));
                src=nir_ior(&b_,src,nir_ishl_imm(&b_,nir_iand_imm(&b_,k,4),2));
                src=nir_ior(&b_,src,nir_iand_imm(&b_,x,8));
                src=nir_ior(&b_,src,nir_ushr_imm(&b_,nir_iand_imm(&b_,x,4),2));
                v.ssa=_nir_build_shuffle(&b_,v.ssa,src);
            }
            nir_store_var(&b_,acc,nir_ffma_weak(&b_,nir_f2f32(&b_,u),nir_f2f32(&b_,v.ssa),nir_load_var(&b_,acc)),1);
            return true;
        })) return false;
        return write(p,0,nir_load_var(&b_,acc));
    });
}
