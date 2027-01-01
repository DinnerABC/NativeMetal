// A740 filters procedural candidates. The linked intersection shader still decides acceptance.
if (args[5].is_ptr && can_materialize_buffer_va(args[5].ptr) && !opts_.linked_functions.empty()) {
    auto *table=materialize_buffer_va(args[5].ptr);
    if (!table) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "invalid primitive IFT address");
    auto *header=load_u4(tlasVa);
    const char *mode=std::getenv("NM_A740_HW_LEAF");
    const bool hwBox=!mode || !std::strcmp(mode,"1");
    auto *boxes=nir_ieq_imm(&b_,nir_channel(&b_,header,0),hwBox?0x58423741u:0x584f4241u);
    nir_push_if(&b_,nir_iand(&b_,boxes,nir_ine_imm(&b_,table,0)));
    auto *capacity=nir_channel(&b_,load_u4(table),0);
    nir_store_var(&b_,vTriI,nir_imm_int(&b_,0),1);
    nir_push_loop(&b_);
    auto *idx=nir_load_var(&b_,vTriI);
    nir_push_if(&b_,nir_uge(&b_,idx,nir_channel(&b_,header,1)));
    nir_jump(&b_,nir_jump_break);
    nir_pop_if(&b_,nullptr);
    auto *far=nir_load_var(&b_,vBestDist);
    nir_def *candidate, *ids;
    if (hwBox) {
        auto *base=nir_iadd_imm(&b_,tlasVa,64);
        auto *ray=nir_vec8(&b_,nir_channel(&b_,rayOrig,0),nir_channel(&b_,rayOrig,1),
            nir_channel(&b_,rayOrig,2),tmin,nir_channel(&b_,rayDir,0),
            nir_channel(&b_,rayDir,1),nir_channel(&b_,rayDir,2),far);
        auto *hit=nir_ray_intersection_ir3(&b_,32,nir_unpack_64_2x32(&b_,base),idx,ray,nir_imm_int(&b_,0xff000f));
        auto *flags=nir_channel(&b_,hit,0);
        candidate=nir_iand(&b_,nir_ine_imm(&b_,nir_iand_imm(&b_,flags,0xf0),0),
            nir_ieq_imm(&b_,nir_iand_imm(&b_,flags,0xb00),0xa00));
        auto *ptr=nir_iadd(&b_,base,nir_u2u64(&b_,nir_ishl_imm(&b_,idx,6)));
        auto *meta=load_u4(nir_iadd_imm(&b_,ptr,32));
        ids=nir_vec3(&b_,nir_channel(&b_,hit,1),nir_channel(&b_,meta,2),nir_channel(&b_,meta,3));
    } else {
        auto *ptr=nir_iadd(&b_,tlasVa,nir_u2u64(&b_,nir_iadd_imm(&b_,nir_imul_imm(&b_,idx,48),32)));
        ids=load_u4(nir_iadd_imm(&b_,ptr,32));
        candidate=test_aabb(load_u4(ptr),load_u4(nir_iadd_imm(&b_,ptr,16)),rayOrig,rayInvDir,tmin,far);
    }
    auto *slot=nir_channel(&b_,ids,2);
    nir_push_if(&b_,nir_iand(&b_,candidate,nir_ult(&b_,slot,capacity)));
    auto *record=load_u4(nir_iadd(&b_,table,nir_u2u64(&b_,nir_iadd_imm(&b_,nir_ishl_imm(&b_,slot,4),512))));
    std::unordered_set<std::string> seen;
    for (const auto &pair:opts_.linked_functions) {
        const auto &target=pair.second;
        if (!target.module || !seen.insert(target.entry_name).second) continue;
        const auto &mod=*target.module;
        auto *fn=mod.find_function_by_name(target.entry_name);
        if (!fn) continue;
        for (const auto &ep:mod.entries) {
            if (ep.func_name!=target.entry_name || ep.inputs.size()!=fn->arg_value_ids.size()) continue;
            std::vector<AirVal> call(ep.inputs.size());
            bool supported=true;
            for (const auto &arg:ep.inputs) {
                if (arg.arg_index>=call.size()) { supported=false; break; }
                auto &v=call[arg.arg_index];
                const auto &sem=arg.intersection_semantic;
                if (sem=="air.origin") v.ssa=rayOrig;
                else if (sem=="air.direction") v.ssa=rayDir;
                else if (sem=="air.min_distance") v.ssa=tmin;
                else if (sem=="air.max_distance") v.ssa=far;
                else if (sem=="air.primitive_id") v.ssa=nir_channel(&b_,ids,0);
                else if (sem=="air.geometry_id") v.ssa=nir_channel(&b_,ids,1);
                else supported=false;
            }
            if (!supported) continue;
            uint64_t tag=14695981039346656037ULL;
            for (unsigned char ch:target.entry_name) tag=(tag^ch)*1099511628211ULL;
            auto *match=nir_iand(&b_,nir_ieq_imm(&b_,nir_channel(&b_,record,0),uint32_t(tag)),
                                 nir_ieq_imm(&b_,nir_channel(&b_,record,1),uint32_t(tag>>32)));
            nir_push_if(&b_,match);
            AirVal result;
            if (!inline_call_target(mod,*fn,call,UINT32_MAX,result,&target.func_constants)) return false;
            if (result.agg.size()!=2 || !result.agg[0].ssa || !result.agg[1].ssa ||
                result.agg[1].ssa->bit_size!=32)
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,"invalid box intersection result");
            auto *ok=result.agg[0].ssa;
            auto *dist=result.agg[1].ssa;
            if (ok->bit_size!=1) ok=nir_ine_imm(&b_,ok,0);
            nir_push_if(&b_,nir_iand(&b_,ok,nir_iand(&b_,nir_fge(&b_,dist,tmin),nir_flt(&b_,dist,far))));
            nir_store_var(&b_,vBestType,nir_imm_int(&b_,2),1);
            nir_store_var(&b_,vBestDist,dist,1);
            nir_store_var(&b_,vBestPrim,nir_channel(&b_,ids,0),1);
            nir_store_var(&b_,vBestGeom,nir_channel(&b_,ids,1),1);
            nir_pop_if(&b_,nullptr);
            nir_pop_if(&b_,nullptr);
        }
    }
    nir_pop_if(&b_,nullptr);
    nir_store_var(&b_,vTriI,nir_iadd_imm(&b_,idx,1),1);
    nir_pop_loop(&b_,nullptr);
    nir_pop_if(&b_,nullptr);
}
