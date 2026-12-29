// Invoked after traversal only for unconditional accept handlers. Rejection
// needs candidate-time dispatch. Never treat a rejecting handler as accepting.
auto *table = materialize_buffer_va(args[6].ptr);
if (!table) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "missing IFT address");
auto *slot = nir_load_var(&b_, hitSlot);
auto *valid = nir_iand(&b_, nir_ine_imm(&b_, out.agg[0].ssa, 0), nir_ine_imm(&b_, table, 0));
nir_push_if(&b_, valid);
auto *count = nir_channel(&b_, load_u4(table), 0);
nir_push_if(&b_, nir_ult(&b_, slot, count));
auto *slotOffset = nir_iadd_imm(&b_, nir_ishl_imm(&b_, slot, 4), 512);
auto *record = load_u4(nir_iadd(&b_, table, nir_u2u64(&b_, slotOffset)));
std::unordered_set<std::string> seenHandlers;
for (const auto &pair : opts_.linked_functions) {
    const auto &target = pair.second;
    if (!target.module || !seenHandlers.insert(target.entry_name).second) continue;
    const auto &mod = *target.module;
    const auto *fn = mod.find_function_by_name(target.entry_name);
    if (!fn) continue;
    for (const auto &ep : mod.entries) {
        if (ep.func_name != target.entry_name) continue;
        bool payload = false;
        for (const auto &arg : ep.inputs) payload |= arg.intersection_semantic == "air.payload";
        if (!payload) continue;
        for (const auto &bb : fn->blocks) for (const auto &op : bb.insts) {
            if (op.kind != InstKind::Ret) continue;
            const auto *c = op.operands.empty() ? nullptr : mod.lookup_constant(fn, op.operands[0]);
            if (!c || !(c->int_val & 1u))
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "IFT requires candidate-time rejection");
        }
        uint64_t tag = 14695981039346656037ULL;
        for (unsigned char ch : target.entry_name) tag = (tag ^ ch) * 1099511628211ULL;
        auto *match = nir_iand(&b_, nir_ieq_imm(&b_, nir_channel(&b_, record, 0), uint32_t(tag)),
                               nir_ieq_imm(&b_, nir_channel(&b_, record, 1), uint32_t(tag >> 32)));
        nir_push_if(&b_, match);
        std::vector<AirVal> call(fn->arg_value_ids.size());
        if (call.size() != ep.inputs.size())
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "incomplete IFT metadata");
        nir_def *bound = nir_imm_true(&b_);
        for (const auto &arg : ep.inputs) {
            if (arg.arg_index >= call.size())
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "invalid IFT argument index");
            auto &v = call[arg.arg_index];
            const auto &sem = arg.intersection_semantic;
            if (sem == "air.origin") v.ssa = nir_load_var(&b_, hitOrigin);
            else if (sem == "air.direction") v.ssa = nir_load_var(&b_, hitDir);
            else if (sem == "air.distance") v = out.agg[1];
            else if (sem == "air.primitive_id") v = out.agg[2];
            else if (sem == "air.barycentric_coord") v = out.agg[7];
            else if (sem == "air.curve_parameter") v = out.agg[9];
            else if (sem == "air.payload") v = args[7];
            else if (arg.kind == AirArgKind::Buffer && arg.has_location_index && arg.location_index < 31) {
                auto *resource = load_u4(nir_iadd_imm(&b_, table, 16 * (1 + arg.location_index)));
                v.is_ptr = true;
                v.ptr.kind = PtrKind::GlobalAddr;
                v.ptr.global_va = nir_pack_64_2x32_split(&b_, nir_channel(&b_, resource, 0),
                                                        nir_channel(&b_, resource, 1));
                v.ptr.byte_offset = nir_imm_int(&b_, 0);
                bound = nir_iand(&b_, bound, nir_ine_imm(&b_, v.ptr.global_va, 0));
            } else return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported intersection argument");
        }
        nir_push_if(&b_, bound);
        AirVal accepted;
        if (!inline_call_target(mod, *fn, call, UINT32_MAX, accepted, &target.func_constants)) return false;
        nir_pop_if(&b_, nullptr);
        nir_pop_if(&b_, nullptr);
    }
}
nir_pop_if(&b_, nullptr);
nir_pop_if(&b_, nullptr);
