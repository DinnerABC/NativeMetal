// Single logical SIMD group. Every lane owns one row, or a contiguous
// fraction of a row when M < 32. The left input and destination of a
// chained operation have identical storage whenever their widths agree.
const bool tgA=name=="__tensorops_impl_matmul2d_op_run_cooperative_tg_f16_dv_f16_f16_v3";
const bool tgB=name=="__tensorops_impl_matmul2d_op_run_cooperative_tg_f16_tg_f16_f16_v3";
const bool regA=name=="__tensorops_impl_matmul2d_op_run_cooperative_f16_dv_f16_f16_v3";
const bool tgOut=name=="__tensorops_impl_matmul2d_op_run_cooperative_f16_dv_f16_tg_f16_v3";
const bool small=starts_with(name,prefix.c_str()) && (constant(0,0)||constant(0,2)) &&
    (constant(1,32)||constant(1,16)||constant(1,8)) && (constant(2,16)||constant(2,8));
if (small || tgA || tgB || regA || tgOut) {
    if (!opts_.allow_fp16 || !half) return unsupported();
    auto *lane=nir_iand_imm(&b_,nir_load_local_invocation_index(&b_),31);
    auto local=[&](PointerRef p,nir_def *i){ return field(p,nir_imul_imm(&b_,i,2)); };
    auto lit=[&](int i){return nir_imm_int(&b_,i);};
    auto asHalf=[&](nir_def *s) {
        AirVal v{}; v.ssa=s; v.type_id=half; return v;
    };
    auto repeat=[&](nir_def *limit,auto body) {
        auto *counter=create_temp_var(glsl_uint_type(),"tensor_iter");
        nir_store_var(&b_,counter,lit(0),1);
        auto *loop=nir_push_loop(&b_);
        auto *idx=nir_load_var(&b_,counter);
        auto *end=nir_push_if(&b_,nir_uge(&b_,idx,limit));
        nir_jump(&b_,nir_jump_break);
        nir_pop_if(&b_,end);
        bool ok=body(idx);
        nir_store_var(&b_,counter,nir_iadd_imm(&b_,idx,1),1);
        nir_pop_loop(&b_,loop);
        return ok;
    };
    struct Shared {
        nir_def *base,*sx,*sy;
    };
    auto shared=[&](PointerRef p,Shared &v) {
        return read(p,0,v.base)&&read(p,12,v.sx)&&read(p,16,v.sy);
    };
    auto element=[&](Shared v,nir_def *x,nir_def *y) {
        PointerRef p{}; p.kind=PtrKind::ThreadgroupBuffer; p.address_space=3;
        p.byte_offset=v.base;
        return local(p,nir_iadd(&b_,nir_imul(&b_,x,v.sx),nir_imul(&b_,y,v.sy)));
    };
    if (small) {
        unsigned m=constant(1,32)?32:constant(1,16)?16:8;
        unsigned n=constant(0,0)?16:constant(2,16)?16:8;
        unsigned count=m*n/32;
        auto *row=nir_udiv(&b_,lane,lit(32/m));
        auto *first=nir_imul_imm(&b_,nir_iand_imm(&b_,lane,32/m-1),count);
        if (name==prefix+"init_v3" && a.size()==14 && a[8].is_ptr) {
            for(unsigned j=0;j<count;j+=2) if(!write(a[8].ptr,j*2,lit(0))) return false;
            return true;
        }
        if (name==prefix+"num_elements_v3") {
            out.ssa=nir_imm_intN_t(&b_,count,16); return true;
        }
        if (name==prefix+"get_element_pointer_v3" && a.size()==14 && a[8].is_ptr && a[9].ssa) {
            out.is_ptr=true;
            auto *index=nir_u2u32(&b_,a[9].ssa);
            out.ptr=local(a[8].ptr,nir_bcsel(&b_,nir_ieq_imm(&b_,index,65535),lit(0),index));
            return true;
        }
        if (name==prefix+"get_coordinate_v3" && a.size()==17 && a[10].is_ptr && a[9].ssa) {
            return write(a[10].ptr,0,nir_iadd(&b_,first,nir_u2u32(&b_,a[9].ssa))) &&
                   write(a[10].ptr,4,row);
        }
        if (name==prefix+"is_compatible_as_input_v3" && a.size()==24 && constant(0,0)) {
            out.ssa=nir_imm_bool(&b_,constant(8,m)&&constant(9,n)&&constant(3,n)&&constant(4,0));
            return true;
        }
        if (name==prefix+"copy_v3" && a.size()==25 && a[15].is_ptr && a[16].is_ptr &&
            constant(8,m)&&constant(9,n)&&constant(3,n)&&constant(4,0)) {
            for(unsigned j=0;j<count;j+=2) {
                nir_def *v;
                if(!read(a[16].ptr,j*2,v)||!write(a[15].ptr,j*2,v))return false;
            }
            return true;
        }
        bool load=name==prefix+"load_tg_f16_v3";
        if ((load || name==prefix+"store_tg_f16_v3") && a.size()>=16 && a[8].is_ptr && a[9].is_ptr) {
            Shared v{};
            if (!shared(a[9].ptr,v)) return false;
            return repeat(lit(count),[&](nir_def *i) {
                auto p=local(a[8].ptr,i), q=element(v,nir_iadd(&b_,first,i),row);
                AirVal value{};
                return lower_load(load?q:p,half,2,value) && lower_store(load?p:q,value,2);
            });
        }
        return unsupported();
    }
    bool reg=regA||tgOut;
    unsigned right=reg?2:8, dst=reg?9:15;
    if (a.size()!=(reg?(tgOut?15:12):18) || !a[0].is_ptr || !a[1].is_ptr ||
        !a[right].is_ptr || !a[dst].is_ptr || !constant(right+1,tgB?2:0)) return unsupported();
    Shared left{},rhs{},output{};
    if (!reg && !shared(a[1].ptr,left)) return false;
    if (tgOut && !shared(a[dst].ptr,output)) return false;
    if (tgB) {
        if (!shared(a[right].ptr,rhs)) return false;
    } else {
        AirVal desc{};
        nir_def *lo,*hi;
        if (!lower_load(a[right].ptr,device,8,desc) || !desc.is_ptr ||
            !read(desc.ptr,0,lo) || !read(desc.ptr,4,hi) ||
            !read(desc.ptr,8,rhs.sx) || !read(desc.ptr,12,rhs.sy)) return false;
        rhs.base=nir_pack_64_2x32_split(&b_,lo,hi);
    }
    // dW = transpose(dY)*A, dX = dY*W, forward = X*transpose(W).
    unsigned width=tgOut?8:16;
    unsigned depth=tgB?32:reg?16:constant(6,8)?8:16;
    unsigned rows=tgB?(constant(6,8)?8:16):32;
    if ((!reg && ((!constant(6,8)&&!constant(6,16)) || !constant(7,32))) ||
        (!constant(right+5,16)) || (!constant(right+6,8)&&!constant(right+6,16)&&!tgB))
        return unsupported();
    nir_def *flags;
    if (!read(a[0].ptr,12,flags)) return false;
    auto *transpose=nir_ine_imm(&b_,nir_iand_imm(&b_,flags,0x100),0);
    auto *row=nir_udiv(&b_,lane,lit(32/rows));
    auto *first=nir_imul_imm(&b_,nir_iand_imm(&b_,lane,32/rows-1),rows*width/32);
    auto *acc=create_temp_var(glsl_float_type(),"tensor_dot");
    return repeat(lit(rows*width/32),[&](nir_def *i) {
        auto *col=nir_iadd(&b_,first,i);
        nir_store_var(&b_,acc,nir_imm_float(&b_,0),1);
        if (!repeat(lit(depth),[&](nir_def *k) {
            auto l=reg?local(a[1].ptr,k):tgB?element(left,row,k):element(left,k,row);
            AirVal u{},v{};
            if (!lower_load(l,half,2,u) || !u.ssa) return false;
            if(tgB) {
                if (!lower_load(element(rhs,col,k),half,2,v) || !v.ssa) return false;
            } else {
                auto *x=nir_bcsel(&b_,transpose,k,col), *y=nir_bcsel(&b_,transpose,col,k);
                auto *off=nir_iadd(&b_,nir_imul(&b_,x,rhs.sx),nir_imul(&b_,y,rhs.sy));
                struct _nir_load_global_indices load{}; load.align_mul=2;
                v.ssa=_nir_build_load_global(&b_,1,16,nir_iadd(&b_,rhs.base,nir_u2u64(&b_,off)),load);
            }
            auto *prod=nir_fmul(&b_,nir_f2f32(&b_,u.ssa),nir_f2f32(&b_,v.ssa));
            nir_store_var(&b_,acc,nir_fadd(&b_,prod,nir_load_var(&b_,acc)),1);
            return true;
        })) return false;
        auto target=tgOut?element(output,col,row):local(a[dst].ptr,i);
        return lower_store(target,asHalf(tensor_half_rne(nir_load_var(&b_,acc))),2);
    });
}
