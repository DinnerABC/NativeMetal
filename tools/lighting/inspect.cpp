// SPDX-License-Identifier: BSD-2-Clause-Patent
// Compile library functions without launching the application or executing GPU code.
#include <air_to_nir/air_to_nir_cabi.h>
#include <filesystem>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>

int main(int argc,char **argv) {
    NmAirCompiler *compiler=nullptr;
    if(argc<2 || nm_air_compiler_create(NM_AIR_CHIP_ADRENO_740,&compiler)!=NM_AIR_OK) return 2;
    bool failed=false;
    for(int i=1;i<argc;i++) {
        std::ifstream file(argv[i],std::ios::binary);
        std::vector<uint8_t> data(std::istreambuf_iterator<char>(file),{});
        NmAirFunctionDesc *fn=nullptr;
        uint32_t count=0;
        if(nm_air_metallib_list_functions(data.data(),data.size(),1,&fn,&count)!=NM_AIR_OK) {
            std::cerr<<"Invalid library: "<<argv[i]<<std::endl;
            failed=true;
            continue;
        }
        unsigned compiled=0;
        for(unsigned j=0;j<count;j++) {
            bool fragment=fn[j].stage==NM_AIR_STAGE_FRAGMENT;
            if(!fragment && fn[j].stage!=NM_AIR_STAGE_COMPUTE) continue;
            ++compiled;
            NmAirCompileRequest req{};
            req.metallib_bytes=data.data();
            req.metallib_size=data.size();
            req.function_name=fn[j].name;
            req.flags=NM_AIR_FLAG_ALLOW_FP16|NM_AIR_FLAG_BINDLESS|
                (std::getenv("NM_INSPECT_NATIVE_MSAA")?0u:unsigned(NM_AIR_FLAG_SINGLE_SAMPLE))|
                NM_AIR_FLAG_TIER2_ARGBUF|(fragment?unsigned(NM_AIR_FLAG_FS_DESC_SET_1):0u)|NM_AIR_FLAG_CAPTURE_NIR|
                NM_AIR_FLAG_CAPTURE_DISASM;
            NmAirCompiledShader shader{};
            auto st=nm_air_compile(compiler,&req,&shader);
            std::string base=std::filesystem::path(argv[i]).stem().string()+"-"+std::to_string(j);
            std::cout<<base<<'\t'<<fn[j].name<<'\t'<<st<<'\t'<<shader.ir3_byte_count<<std::endl;
            if(st!=NM_AIR_OK || !shader.nir_utf8 || !shader.disasm_utf8 || !shader.ir3_byte_count) {
                if(shader.error_detail_utf8) std::cerr<<shader.error_detail_utf8<<std::endl;
                failed=true;
            } else {
                if(!(std::ofstream(base+".nir")<<shader.nir_utf8) ||
                   !(std::ofstream(base+".asm")<<shader.disasm_utf8)) failed=true;
            }
            nm_air_shader_free(&shader);
        }
        if(!compiled) failed=true;
        nm_air_metallib_free_functions(fn);
    }
    nm_air_compiler_destroy(compiler);
    return failed?1:0;
}
