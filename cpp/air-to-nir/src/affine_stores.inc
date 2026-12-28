// SPDX-License-Identifier: BSD-2-Clause-Patent
// Re-roll fully unrolled conditional stores only at the pre-finalize budget gate.
// An iteration consists of a block and the structured if immediately following it.
// Every internal use must be closed within that iteration. No jumps, loops, phi,
// barriers, atomics, textures, derivatives or subgroup ops can occur inside it.
struct StoreIteration {
    nir_block *head;
    nir_if *branch;
    std::vector<uint64_t> shape;
    std::vector<nir_load_const_instr *> constants;
    std::unordered_map<nir_def *, unsigned> locals;
    std::unordered_set<nir_src *> uses;
    unsigned stores = 0;

    void source(nir_src *src) {
        uses.insert(src);
        const auto pos = locals.find(src->ssa);
        shape.push_back(pos == locals.end() ? uintptr_t(src->ssa) : (2u * pos->second + 1u));
    }
    bool block(nir_block *blk) {
        shape.push_back(0x10001);
        nir_foreach_instr(ins,blk) {
            if (shape.size() > 4096) return false;
            if (ins->type != nir_instr_type_load_const && ins->type != nir_instr_type_alu &&
                ins->type != nir_instr_type_intrinsic) return false;
            nir_def *def = nir_instr_def(ins);
            shape.push_back(ins->type);
            if (def) {
                shape.push_back(def->bit_size);
                shape.push_back(def->num_components);
                locals.emplace(def,locals.size());
            }
            if (ins->type == nir_instr_type_load_const) {
                if (def->num_components != 1 || (def->bit_size != 32 && def->bit_size != 64)) return false;
                constants.push_back(nir_instr_as_load_const(ins));
            } else if (ins->type == nir_instr_type_alu) {
                auto *alu = nir_instr_as_alu(ins);
                shape.push_back(alu->op);
                shape.push_back(alu->no_unsigned_wrap | (alu->no_signed_wrap << 1) | (alu->fp_math_ctrl << 2));
                for (unsigned i=0;i<nir_op_infos[alu->op].num_inputs;i++) {
                    source(&alu->src[i].src);
                    for (unsigned j=0;j<nir_ssa_alu_instr_src_components(alu,i);j++)
                        shape.push_back(alu->src[i].swizzle[j]);
                }
            } else {
                auto *intr = nir_instr_as_intrinsic(ins);
                switch (intr->intrinsic) {
                case nir_intrinsic_store_global: stores++; break;
                case nir_intrinsic_load_ubo: case nir_intrinsic_load_global:
                case nir_intrinsic_bindless_resource_ir3: break;
                default: return false;
                }
                const auto &info=nir_intrinsic_infos[intr->intrinsic];
                shape.push_back(intr->intrinsic);
                shape.push_back(intr->num_components);
                for (unsigned i=0;i<info.num_indices;i++) shape.push_back(intr->const_index[i]);
                for (unsigned i=0;i<info.num_srcs;i++) source(&intr->src[i]);
            }
        }
        shape.push_back(0x10002);
        return true;
    }
    bool conditional(nir_if *nif,unsigned depth) {
        if (depth>8) return false;
        shape.push_back(0x10003);
        shape.push_back(nif->control);
        source(&nif->condition);
        for (auto *body : {&nif->then_list,&nif->else_list}) {
            foreach_list_typed(nir_cf_node,node,node,body) {
                if (node->type==nir_cf_node_block) {
                    if (!block(nir_cf_node_as_block(node))) return false;
                } else if (node->type!=nir_cf_node_if || !conditional(nir_cf_node_as_if(node),depth+1)) return false;
            }
            shape.push_back(0x10004);
        }
        return true;
    }
    bool read(nir_block *blk) {
        head=blk;
        branch=nir_block_get_following_if(blk);
        if (!branch || !block(blk) || !conditional(branch,0) || !stores) return false;
        // Even if all operands of a merge phi are external, changing the
        // incoming edges would change which value it selects.
        auto *merge=nir_cf_node_as_block(nir_cf_node_next(&branch->cf_node));
        if (!exec_list_is_empty(&merge->instr_list) &&
            nir_block_first_instr(merge)->type==nir_instr_type_phi) return false;
        for (const auto &item : locals) {
            nir_foreach_use_including_if(use,item.first) {
                if (!uses.count(use)) return false;
            }
        }
        return true;
    }
    uint64_t value(unsigned i) const {
        auto *c=constants[i];
        return c->def.bit_size==32 ? c->value[0].u32 : c->value[0].u64;
    }
};

static bool reroll_affine_stores(nir_shader *shader) {
    auto *impl=nir_shader_get_entrypoint(shader);
    bool changed=false;
    nir_block *blk=nir_start_block(impl);
    while (blk) {
        auto *next=nir_cf_node_next(&blk->cf_node);
        if (!next) break;
        auto *following=nir_cf_node_as_block(nir_cf_node_next(next));
        StoreIteration first;
        if (!first.read(blk)) {blk=following;continue;}
        std::vector<uint64_t> steps(first.constants.size());
        unsigned count=1;
        auto *last=first.branch;
        while (count<4096) {
            StoreIteration other;
            if (!other.read(following) || other.shape!=first.shape ||
                other.constants.size()!=steps.size()) break;
            bool match=true;
            for (size_t i=0;i<steps.size();i++) {
                uint64_t mask=first.constants[i]->def.bit_size==32 ? UINT32_MAX : UINT64_MAX;
                uint64_t diff=(other.value(i)-first.value(i))&mask;
                if (count==1) steps[i]=diff;
                else if (diff!=((steps[i]*count)&mask)) {match=false;break;}
            }
            if (!match) break;
            count++;
            last=other.branch;
            following=nir_cf_node_as_block(nir_cf_node_next(&last->cf_node));
        }
        if (count<8) {blk=following;continue;}
        nir_cf_list tail, body;
        nir_cf_extract(&tail,nir_after_cf_node(&first.branch->cf_node),nir_after_cf_node(&last->cf_node));
        nir_cf_delete(&tail);
        auto pos=nir_cf_extract(&body,nir_before_block(first.head),nir_after_cf_node(&first.branch->cf_node));
        nir_builder b=nir_builder_at(nir_before_impl(impl));
        auto *counter=nir_decl_reg(&b,1,32,0);
        b.cursor=pos;
        nir_store_reg(&b,nir_imm_int(&b,0),counter);
        auto *loop=nir_push_loop(&b);
        loop->control=nir_loop_control_dont_unroll;
        auto *idx=nir_load_reg(&b,counter);
        for (size_t i=0;i<steps.size();i++) {
            if (!steps[i]) continue;
            auto *def=&first.constants[i]->def;
            auto *index=def->bit_size==32 ? idx : nir_u2u64(&b,idx);
            auto *offset=nir_imul_imm(&b,index,steps[i]);
            nir_def_rewrite_uses(def,nir_iadd_imm(&b,offset,first.value(i)));
        }
        b.cursor=nir_cf_reinsert(&body,b.cursor);
        auto *inc=nir_iadd_imm(&b,idx,1);
        nir_store_reg(&b,inc,counter);
        auto *done=nir_push_if(&b,nir_ieq_imm(&b,inc,count));
        nir_jump(&b,nir_jump_break);
        nir_pop_if(&b,done);
        nir_pop_loop(&b,loop);
        blk=nir_cf_node_as_block(nir_cf_node_next(&loop->cf_node));
        changed=true;
    }
    if (!changed) return false;
    nir_progress(true,impl,nir_metadata_none);
    nir_lower_reg_intrinsics_to_ssa_impl(impl);
    nir_opt_dce(shader);
    nir_opt_copy_prop(shader);
    nir_opt_cse(shader);
    return true;
}
