// Included in the AIR translator. Matrix views carry two element offsets
// followed by a pointer to the descriptor bound via the argument table.
bool lower_tensor_ops(const std::string &name, const std::vector<AirVal> &a, AirVal &out) {
    auto unsupported = [&]() {
        return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported tensor layout: " + name);
    };
    auto constant = [&](unsigned i, uint64_t v) {
        uint64_t value;
        return i < a.size() && a[i].ssa && eval_const_u64(a[i].ssa,value) && v == value;
    };
    auto field = [&](PointerRef p, nir_def *bytes) {
        p.byte_offset = p.byte_offset ? nir_iadd(&b_, p.byte_offset, bytes) : bytes;
        return p;
    };
    auto at = [&](PointerRef p, unsigned bytes) { return field(p,nir_imm_int(&b_,bytes)); };
    uint32_t word=0, half=0, device=0;
    for (unsigned i=0;i<cur_mod_->types.size();++i) {
        auto &t=cur_mod_->types[i];
        if (t.kind==TypeKind::Integer && t.bit_width==32) word=i;
        if (t.kind==TypeKind::Half) half=i;
        if (t.kind==TypeKind::Pointer && t.addr_space==1) device=i;
    }
    auto read = [&](PointerRef p, unsigned bytes, nir_def *&result) {
        AirVal v{};
        if (!lower_load(at(p,bytes),word,4,v) || !v.ssa) return false;
        result=v.ssa;
        return true;
    };
    auto write = [&](PointerRef p, unsigned bytes, nir_def *s) {
        AirVal v{}; v.ssa=s; v.type_id=word;
        return lower_store(at(p,bytes),v,4);
    };
    // Private rank-two, threadgroup half descriptor: shared byte offset,
    // extents and element strides. A rank-zero initializer clears the view.
    if (name=="air.get_descriptor_size_tensor" && constant(1,4)) {
        out.ssa=nir_imm_intN_t(&b_,20,16);
        return true;
    }
    if (name=="air.init_strided_private_tensor.i16.private" && a.size()==9 &&
        constant(1,0) && constant(5,3) && a[0].is_ptr) {
        for (unsigned i=0;i<20;i+=4) if (!write(a[0].ptr,i,nir_imm_int(&b_,0))) return false;
        return true;
    }
    if (name=="air.init_strided_private_tensor.i32.local" && a.size()==9 &&
        constant(1,2) && constant(5,1) && a[0].is_ptr && a[2].is_ptr &&
        a[2].ptr.kind==PtrKind::ThreadgroupBuffer && a[3].is_ptr && a[4].is_ptr) {
        auto &p=a[2].ptr;
        auto *base=nir_imm_int(&b_,p.shared_base);
        if (p.dyn_shared_base) base=nir_iadd(&b_,base,p.dyn_shared_base);
        if (p.byte_offset) base=nir_iadd(&b_,base,p.byte_offset);
        if (!write(a[0].ptr,0,base)) return false;
        for (unsigned i=0;i<4;++i) {
            nir_def *v;
            if (!read(a[3+i/2].ptr,4*(i%2),v) || !write(a[0].ptr,4+4*i,v)) return false;
        }
        return true;
    }
    if (name=="air.slice_private_tensor_private_tensor.s.i32" && a.size()==5 && constant(2,2) &&
        a[0].is_ptr && a[1].is_ptr && a[3].ptr.is_null_or_dead_const && a[4].ptr.is_null_or_dead_const) {
        for (unsigned i=0;i<20;i+=4) {
            nir_def *v;
            if (!read(a[1].ptr,i,v) || !write(a[0].ptr,i,v)) return false;
        }
        return true;
    }
    const bool get=name=="air.load_private_tensor.s.i32.local.f16";
    if (((get && a.size()==7) || ((name=="air.store_private_tensor.s.i32.local.f16" ||
        name=="air.store_private_tensor.s.i32.local.v3f16") && a.size()==8)) &&
        constant(1,2) && a[0].is_ptr && a[2].is_ptr) {
        PointerRef p{}; p.kind=PtrKind::ThreadgroupBuffer; p.address_space=3;
        if (!read(a[0].ptr,0,p.byte_offset)) return false;
        for (unsigned i=0;i<2;++i) {
            nir_def *coord,*stride;
            if (!read(a[2].ptr,4*i,coord) || !read(a[0].ptr,12+4*i,stride)) return false;
            p=field(p,nir_imul_imm(&b_,nir_imul(&b_,coord,stride),2));
        }
        return get ? lower_load(p,out.type_id,2,out) : lower_store(p,a[5],2);
    }
    struct View { nir_def *base,*x,*y,*sx,*sy,*w,*h; };
    auto view=[&](PointerRef p, View &v, bool direct=false) {
        AirVal desc{};
        nir_def *lo,*hi;
        if (direct) v.x=v.y=nir_imm_int(&b_,0);
        if ((!direct && (!read(p,0,v.x) || !read(p,4,v.y))) ||
            !lower_load(at(p,direct?0:8),device,8,desc) || !desc.is_ptr ||
            !read(desc.ptr,0,lo) || !read(desc.ptr,4,hi) ||
            !read(desc.ptr,8,v.sx) || !read(desc.ptr,12,v.sy) ||
            !read(desc.ptr,40,v.w) || !read(desc.ptr,44,v.h)) return false;
        v.base=nir_pack_64_2x32_split(&b_,lo,hi);
        return true;
    };
    auto address=[&](View &v,nir_def *x,nir_def *y) {
        auto *off=nir_iadd(&b_,nir_imul(&b_,v.sx,x),nir_imul(&b_,v.sy,y));
        return nir_iadd(&b_,v.base,nir_u2u64(&b_,off));
    };
    // Direct channels-last convolution, OIWH weights, single group,
    // centered kernel, unit dilation and stride. All resource strides are bytes.
    if (name=="__tensorops_impl_convolution2d_op_run_dv_f16_dv_f16_dv_f32") {
        if (a.size()!=9 || !constant(2,0) || !constant(4,0) || !constant(6,0) ||
            !a[0].is_ptr || !a[8].is_ptr) return unsupported();
        nir_def *param[19], *origin[2];
        for (unsigned i=0;i<19;i++) {
            if (i==17) continue; // padding around the one-byte bool
            if (!read(a[0].ptr,i*4,param[i])) return false;
        }
        for (unsigned i=0;i<2;i++) if (!read(a[8].ptr,i*4,origin[i])) return false;
        struct Tensor { nir_def *base,*stride[4],*dim[4]; } t[3];
        for (unsigned i=0;i<3;i++) {
            auto &arg=a[1+i*2];
            AirVal v{}; nir_def *lo,*hi;
            if (!arg.is_ptr || !lower_load(arg.ptr,device,8,v) || !v.is_ptr ||
                !read(v.ptr,0,lo) || !read(v.ptr,4,hi)) return false;
            t[i].base=nir_pack_64_2x32_split(&b_,lo,hi);
            for (unsigned j=0;j<4;j++)
                if (!read(v.ptr,8+4*j,t[i].stride[j]) || !read(v.ptr,40+4*j,t[i].dim[j])) return false;
        }
        auto addr=[&](Tensor &v,nir_def *c,nir_def *x,nir_def *y,nir_def *z) {
            nir_def *coords[]={c,x,y,z},*off=nir_imm_int(&b_,0);
            for (unsigned i=0;i<4;i++) off=nir_iadd(&b_,off,nir_imul(&b_,coords[i],v.stride[i]));
            return nir_iadd(&b_,v.base,nir_u2u64(&b_,off));
        };
        auto stop=[&](nir_def *cond) {
            auto *test=nir_push_if(&b_,cond); nir_jump(&b_,nir_jump_break); nir_pop_if(&b_,test);
        };
        auto *valid=nir_imm_true(&b_);
        for (unsigned i=10;i<=16;i++) valid=nir_iand(&b_,valid,nir_ieq_imm(&b_,param[i],i<12?0:1));
        for (unsigned j=0;j<4;j++) {
            valid=nir_iand(&b_,valid,nir_uge(&b_,t[0].dim[j],param[j+4]));
            valid=nir_iand(&b_,valid,nir_uge(&b_,t[1].dim[j],param[j==0?0:j==1?4:j+6]));
            valid=nir_iand(&b_,valid,nir_uge(&b_,t[2].dim[j],param[j]));
        }
        valid=nir_iand(&b_,valid,nir_uge(&b_,param[7],param[3]));
        auto *guard=nir_push_if(&b_,valid);
        auto *wg=nir_load_workgroup_size(&b_);
        auto *step=nir_umin(&b_,nir_load_subgroup_size(&b_),nir_imul(&b_,nir_channel(&b_,wg,0),
                     nir_imul(&b_,nir_channel(&b_,wg,1),nir_channel(&b_,wg,2))));
        auto *index=create_temp_var(glsl_uint_type(),"conv_index");
        auto *inner=create_temp_var(glsl_uint_type(),"conv_k");
        auto *acc=create_temp_var(glsl_float_type(),"conv_sum");
        nir_store_var(&b_,index,nir_load_subgroup_invocation(&b_),1);
        auto *outer=nir_push_loop(&b_);
        auto *i=nir_load_var(&b_,index);
        auto *q=nir_udiv(&b_,i,param[0]),*row=nir_udiv(&b_,q,param[1]);
        auto *n=nir_udiv(&b_,row,param[2]);
        stop(nir_uge(&b_,n,param[3]));
        auto *o=nir_umod(&b_,i,param[0]), *x=nir_umod(&b_,q,param[1]), *y=nir_umod(&b_,row,param[2]);
        nir_store_var(&b_,acc,nir_imm_float(&b_,0),1);
        nir_store_var(&b_,inner,nir_imm_int(&b_,0),1);
        auto *loop=nir_push_loop(&b_);
        auto *k=nir_load_var(&b_,inner);
        auto *c=nir_umod(&b_,k,param[4]), *filter=nir_udiv(&b_,k,param[4]);
        auto *kx=nir_umod(&b_,filter,param[8]), *ky=nir_udiv(&b_,filter,param[8]);
        stop(nir_uge(&b_,ky,param[9]));
        auto coord=[&](nir_def *pos,nir_def *ix,unsigned axis) {
            return nir_isub(&b_,nir_iadd(&b_,nir_iadd(&b_,pos,ix),origin[axis]),nir_ushr_imm(&b_,param[8+axis],1));
        };
        auto *sx=coord(x,kx,0), *sy=coord(y,ky,1);
        auto *inside=nir_push_if(&b_,nir_iand(&b_,nir_ult(&b_,sx,param[5]),nir_ult(&b_,sy,param[6])));
        struct _nir_load_global_indices rd{}; rd.align_mul=2;
        auto *u=_nir_build_load_global(&b_,1,16,addr(t[0],c,sx,sy,n),rd);
        auto *v=_nir_build_load_global(&b_,1,16,addr(t[1],o,c,kx,ky),rd);
        auto *val=nir_fmul(&b_,nir_f2f32(&b_,u),nir_f2f32(&b_,v));
        nir_store_var(&b_,acc,nir_fadd(&b_,val,nir_load_var(&b_,acc)),1);
        nir_pop_if(&b_,inside);
        nir_store_var(&b_,inner,nir_iadd_imm(&b_,k,1),1);
        nir_pop_loop(&b_,loop);
        struct _nir_store_global_indices wr{}; wr.align_mul=4; wr.write_mask=1;
        _nir_build_store_global(&b_,nir_load_var(&b_,acc),addr(t[2],o,x,y,n),wr);
        nir_store_var(&b_,index,nir_iadd(&b_,i,step),1);
        nir_pop_loop(&b_,outer);
        nir_pop_if(&b_,guard);
        return true;
    }
    // Device tensor ABI v3, direct rank-two half inputs and float output.
    const bool bfloat=name=="__tensorops_impl_matmul2d_op_run_dv_b16_dv_b16_dv_f32_v3";
    if (bfloat || name=="__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32_v3") {
        if (a.size()!=21 || !a[0].is_ptr || !a[1].is_ptr || !a[8].is_ptr || !a[15].is_ptr ||
            !constant(2,0) || !constant(3,0) || !constant(4,0) || !constant(5,0) ||
            !constant(9,0) || !constant(10,0) || !constant(11,0) || !constant(12,0) ||
            !constant(16,0)) return unsupported();
        View A{},B{},C{};
        nir_def *m,*n,*depth;
        if (!view(a[1].ptr,A,true) || !view(a[8].ptr,B,true) || !view(a[15].ptr,C,true) ||
            !read(a[0].ptr,0,m) || !read(a[0].ptr,4,n) || !read(a[0].ptr,8,depth)) return false;
        auto *rows=nir_umin(&b_,m,nir_umin(&b_,A.h,C.h));
        auto *cols=nir_umin(&b_,n,nir_umin(&b_,B.w,C.w));
        auto *limit=nir_umin(&b_,depth,nir_umin(&b_,A.w,B.h));
        auto *wg=nir_load_workgroup_size(&b_);
        auto *threads=nir_imul(&b_,nir_channel(&b_,wg,0),nir_imul(&b_,nir_channel(&b_,wg,1),nir_channel(&b_,wg,2)));
        auto *step=nir_umin(&b_,threads,nir_load_subgroup_size(&b_));
        auto *index=create_temp_var(glsl_uint_type(),"output_index");
        auto *inner=create_temp_var(glsl_uint_type(),"reduction_index");
        auto *acc=create_temp_var(glsl_float_type(),"dot_sum");
        nir_store_var(&b_,index,nir_load_subgroup_invocation(&b_),1);
        auto stop=[&](nir_def *cond) {
            auto *test=nir_push_if(&b_,cond);
            nir_jump(&b_,nir_jump_break);
            nir_pop_if(&b_,test);
        };
        auto *outer=nir_push_loop(&b_);
        auto *i=nir_load_var(&b_,index);
        stop(nir_uge(&b_,i,nir_imul(&b_,cols,rows)));
        auto *x=nir_umod(&b_,i,cols),*y=nir_udiv(&b_,i,cols);
        nir_store_var(&b_,inner,nir_imm_int(&b_,0),1);
        nir_store_var(&b_,acc,nir_imm_float(&b_,0),1);
        // Byte offsets use the same wrapping u32 arithmetic as address().
        // Increment the two offsets without changing reduction order or precision.
        auto *ao=create_temp_var(glsl_uint_type(),"a_offset");
        auto *bo=create_temp_var(glsl_uint_type(),"b_offset");
        nir_store_var(&b_,ao,nir_imul(&b_,A.sy,y),1);
        nir_store_var(&b_,bo,nir_imul(&b_,B.sx,x),1);
        auto *dot=nir_push_loop(&b_);
        auto *k=nir_load_var(&b_,inner);
        stop(nir_uge(&b_,k,limit));
        struct _nir_load_global_indices load{}; load.align_mul=2;
        auto advance=[&](nir_variable *offset,nir_def *base,nir_def *stride) {
            auto *pos=nir_load_var(&b_,offset);
            nir_store_var(&b_,offset,nir_iadd(&b_,pos,stride),1);
            return nir_iadd(&b_,base,nir_u2u64(&b_,pos));
        };
        auto *u=_nir_build_load_global(&b_,1,16,advance(ao,A.base,A.sx),load);
        auto *v=_nir_build_load_global(&b_,1,16,advance(bo,B.base,B.sy),load);
        auto widen=[&](nir_def *value){ return bfloat ? bf16_to_f32(value) : nir_f2f32(&b_,value); };
        nir_store_var(&b_,acc,nir_fadd(&b_,nir_fmul(&b_,widen(u),widen(v)),nir_load_var(&b_,acc)),1);
        nir_store_var(&b_,inner,nir_iadd_imm(&b_,k,1),1);
        nir_pop_loop(&b_,dot);
        struct _nir_store_global_indices wr{}; wr.align_mul=4; wr.write_mask=1;
        _nir_build_store_global(&b_,nir_load_var(&b_,acc),address(C,x,y),wr);
        nir_store_var(&b_,index,nir_iadd(&b_,i,step),1);
        nir_pop_loop(&b_,outer);
        return true;
    }
    const std::string prefix="__tensorops_impl_matmul2d_op_cooperative_tensor_";
    const bool run=name=="__tensorops_impl_matmul2d_op_run_cooperative_dv_f16_dv_f16_f16_v3";
    const bool store=name==prefix+"store_dv_f16_v3";
    if (name==prefix+"data_size_v3" && a.size()==13 && constant(8,268435472) &&
        constant(9,268435472) && constant(10,268435472) &&
        (constant(0,0) || constant(0,2)) && (constant(1,8) || constant(1,16) || constant(1,32)) &&
        (constant(2,8) || constant(2,16))) {
        out.ssa=nir_imm_int64(&b_,64);
        return true;
    }
#include "tensor_qmm.inc"
#include "tensor_simd.inc"
    if (!run && (!starts_with(name,prefix.c_str()) || !constant(0,2) || !constant(1,64) ||
        !constant(2,64) || !constant(3,2147483647) || !constant(4,0) || !constant(5,0) ||
        !constant(6,0) || !constant(7,0))) return unsupported();
    // 64x64 destination, four SIMD groups. Distribute flattened outputs
    // cyclically, with space for up to 32 half values per invocation.
    auto fp16_layout=[&](unsigned index) {
        return constant(index,268435472) && constant(index+1,268435472) &&
               constant(index+2,268435472);
    };
    if (name==prefix+"data_size_v3" && a.size()==13 && fp16_layout(8)) {
        out.ssa=nir_imm_int64(&b_,64);
        return true;
    }
    if (name==prefix+"get_element_pointer_v3" && a.size()==14 && fp16_layout(10) && a[8].is_ptr && a[9].ssa) {
        out.is_ptr=true;
        auto *i=nir_u2u32(&b_,a[9].ssa);
        out.ptr=field(a[8].ptr,nir_bcsel(&b_,nir_ieq_imm(&b_,i,65535),
            nir_imm_int(&b_,0),nir_imul_imm(&b_,i,2)));
        return true;
    }
    auto *wg=nir_load_workgroup_size(&b_);
    auto *threads=nir_imul(&b_,nir_channel(&b_,wg,0),
        nir_imul(&b_,nir_channel(&b_,wg,1),nir_channel(&b_,wg,2)));
    auto *lane=nir_load_local_invocation_index(&b_);
    threads=nir_umax(&b_,threads,nir_imm_int(&b_,128));
    auto *count=nir_udiv(&b_,nir_isub(&b_,nir_iadd_imm(&b_,threads,4095),lane),threads);
    if (name==prefix+"num_elements_v3" && a.size()==13 && a[8].is_ptr &&
        constant(9,268435472) && constant(10,268435472)) {
        out.ssa=nir_u2u16(&b_,count);
        return true;
    }
    if (name==prefix+"init_v3" && a.size()==14 && fp16_layout(9) && a[8].is_ptr) {
        for (unsigned i=0;i<64;i+=4) if (!write(a[8].ptr,i,nir_imm_int(&b_,0))) return false;
        return true;
    }
    if (!device || !half || !opts_.allow_fp16 ||
        !(run ? a.size()==18 && a[1].is_ptr && a[8].is_ptr && a[15].is_ptr &&
            constant(2,1) && constant(3,0) && constant(4,0) && constant(5,0) &&
            constant(9,1) && constant(10,0) && constant(11,0) && constant(12,0) &&
            constant(7,64) && constant(13,64) :
            store && a.size()==16 && fp16_layout(11) && a[8].is_ptr && a[9].is_ptr && constant(10,1))) return unsupported();
    View A{},B{};
    if (!view(a[run?1:9].ptr,A) || (run && !view(a[8].ptr,B))) return false;
    auto *iVar=create_temp_var(glsl_uint_type(),"coop_element");
    auto *kVar=create_temp_var(glsl_uint_type(),"coop_k");
    auto *acc=create_temp_var(glsl_float_type(),"coop_sum");
    nir_store_var(&b_,iVar,nir_imm_int(&b_,0),1);
    auto *loop=nir_push_loop(&b_);
    auto *i=nir_load_var(&b_,iVar);
    auto stop=[&](nir_def *cond) {
        auto *test=nir_push_if(&b_,cond);
        nir_jump(&b_,nir_jump_break);
        nir_pop_if(&b_,test);
    };
    stop(nir_uge(&b_,i,count));
    auto *flat=nir_iadd(&b_,lane,nir_imul(&b_,i,threads));
    auto *col=nir_iand_imm(&b_,flat,63);
    auto *row=nir_ushr_imm(&b_,flat,6);
    auto *y=nir_iadd(&b_,A.y,row);
    auto *x=nir_iadd(&b_,run?B.x:A.x,col);
    auto *valid=nir_iand(&b_,nir_ult(&b_,y,A.h),nir_ult(&b_,x,run?B.w:A.w));
    auto *guard=nir_push_if(&b_,valid);
    auto slot=field(a[run?15:8].ptr,nir_imul_imm(&b_,i,2));
    if (run) {
        nir_store_var(&b_,kVar,nir_imm_int(&b_,0),1);
        nir_store_var(&b_,acc,nir_imm_float(&b_,0),1);
        auto *dot=nir_push_loop(&b_);
        auto *k=nir_load_var(&b_,kVar);
        auto *ak=nir_iadd(&b_,A.x,k);
        auto *bk=nir_iadd(&b_,B.y,k);
        stop(nir_ior(&b_,nir_uge(&b_,ak,A.w),nir_uge(&b_,bk,B.h)));
        struct _nir_load_global_indices load{};
        load.align_mul=2;
        auto *u=_nir_build_load_global(&b_,1,16,address(A,ak,y),load);
        auto *v=_nir_build_load_global(&b_,1,16,address(B,x,bk),load);
        auto *sum=nir_fadd(&b_,nir_fmul(&b_,nir_f2f32(&b_,u),nir_f2f32(&b_,v)),nir_load_var(&b_,acc));
        nir_store_var(&b_,acc,sum,1);
        nir_store_var(&b_,kVar,nir_iadd_imm(&b_,k,1),1);
        nir_pop_loop(&b_,dot);
        AirVal result{}; result.type_id=half; result.ssa=tensor_half_rne(nir_load_var(&b_,acc));
        if (!lower_store(slot,result,2)) return false;
    } else {
        AirVal value{};
        if (!lower_load(slot,half,2,value) || !value.ssa) return false;
        struct _nir_store_global_indices wr{};
        wr.align_mul=2; wr.write_mask=1;
        _nir_build_store_global(&b_,value.ssa,address(A,x,y),wr);
    }
    nir_pop_if(&b_,guard);
    nir_store_var(&b_,iVar,nir_iadd_imm(&b_,i,1),1);
    nir_pop_loop(&b_,loop);
    return true;
}
