// Link like test_air_v6_unit. Run with the system MPSNDArray default.metallib
// and the output of llvm-as qmm_store.ll. No Apple binaries are embedded.
#include "air_to_nir/air_to_nir_cabi.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

static std::vector<uint8_t> bytes(const char *path) {
    std::ifstream f(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), {}};
}

// Follow each loop backedge through the actual lowered NIR. An instruction
// count alone would miss an MMA resetting its accumulator at K=8.
static unsigned dot_chains(const std::string &nir) {
    std::unordered_map<int, std::pair<int,int>> adds;
    std::unordered_map<int,int> backedges;
    std::unordered_map<int,bool> products;
    std::istringstream lines(nir);
    std::string line;
    while (std::getline(lines,line)) {
        auto pos=line.find('%');
        if (pos==std::string::npos) continue;
        const char *p=line.c_str()+pos;
        int id,a,b;
        if (sscanf(p,"%%%d = fmul %%%d, %%%d",&id,&a,&b)==3) products[id]=true;
        if (sscanf(p,"%%%d = fadd %%%d, %%%d",&id,&a,&b)==3) adds[id]={a,b};
        if (sscanf(p,"%%%d = phi b%*d: %%%d",&id,&a)==2 &&
            sscanf(line.c_str()+line.rfind('%'),"%%%d",&b)==1) backedges[id]=b;
    }
    unsigned count=0;
    for (auto [id,v]:backedges) {
        unsigned depth=0;
        while (adds.count(v) && depth<17) {
            auto [a,b]=adds.at(v);
            if (!products.count(a) && !products.count(b)) break;
            v=products.count(a)?b:a;
            ++depth;
        }
        if (v==id && depth==16) ++count;
    }
    return count;
}

int main(int argc,char **argv) {
    if (argc!=3) return 2;
    auto lib=bytes(argv[1]), store=bytes(argv[2]);
    NmAirCompiler *compiler=nullptr;
    if (lib.empty() || store.empty() || nm_air_compiler_create(NM_AIR_CHIP_ADRENO_740,&compiler)) return 2;
    NmAirLinkedFunction links[2]{};
    for (int i=0;i<2;++i) {
        links[i].symbol_name=i?"postfixPrimary_4xf":"postfixPrimary_f";
        links[i].entry_name=i?"test_store_4xf":"test_store_f";
        links[i].bitcode_bytes=store.data();
        links[i].bitcode_size=store.size();
    }
    bool ok=true;
    for (int test=0;test<4;++test) {
        NmAirCompileRequest r{};
        r.metallib_bytes=lib.data();
        r.metallib_size=lib.size();
        r.flags=NM_AIR_FLAG_ALLOW_FP16|NM_AIR_FLAG_BINDLESS|NM_AIR_FLAG_CAPTURE_NIR;
        std::vector<NmAirFuncConstValue> fc;
        auto set=[&](unsigned id,unsigned val,unsigned type=NM_AIR_FC_UINT32) {
            NmAirFuncConstValue f{};
            f.index=id; f.type=type;
            f.size=type==NM_AIR_FC_BOOL?1:(type==NM_AIR_FC_UINT16||type==NM_AIR_FC_INT16)?2:4;
            memcpy(f.data,&val,f.size);
            fc.push_back(f);
        };
        set(122,test<2?0x010102:0x010103);
        if (!test) {
            r.function_name="NDArrayMatrixMultiplyNNA14_EdgeCase";
            set(115,0);
            set(124,876|(16<<9)|(16<<14)|(16<<19)|(1<<25)|(1<<28));
        } else if (test==1) {
            r.function_name="ndArrayConvolution2DA14";
            // NHWC, FP16 inputs, 16x16x16 tile, unit stride and 3x3 filter.
            for (unsigned i=90;i<=109;++i) {
                if (i>=96 && i<=98) set(i,1,NM_AIR_FC_UINT16);
                else if (i==107 || i==108) set(i,1,NM_AIR_FC_INT16);
                else set(i,i==90||i==91||i==100||i==101||(i>=103&&i<=105),NM_AIR_FC_BOOL);
            }
            set(110,1,NM_AIR_FC_INT16); set(111,1,NM_AIR_FC_INT16);
            set(112,1,NM_AIR_FC_UINT16); set(113,65537,NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT16,2));
            set(114,3,NM_AIR_FC_INT16); set(115,3,NM_AIR_FC_INT16);
        } else {
            r.function_name="qmm_n_64_half";
            set(124,0x402008u|(test==3?0xc0000000u:0u));
            r.linked_functions=links; r.linked_function_count=2;
            r.local_size_override[0]=128;
            r.local_size_override[1]=r.local_size_override[2]=1;
        }
        r.func_constants=fc.data(); r.func_constant_count=fc.size();
        NmAirCompiledShader shader{};
        int status=nm_air_compile(compiler,&r,&shader);
        std::string nir=shader.nir_utf8?shader.nir_utf8:"";
        unsigned chains=test<2?dot_chains(nir):0;
        const unsigned flags=NM_AIR_REFL_USES_SIMDGROUP_MATRIX|NM_AIR_REFL_CS_FORCE_LINEAR;
        bool pass=!status && shader.ir3_byte_count && (shader.reflection.flags&flags)==flags &&
            nir.find("@store_ssbo")!=std::string::npos &&
            (test<2?chains==(test?8u:2u):nir.find(test==2?"@load_shared":"@shuffle (")!=std::string::npos);
        printf("%s %s case=%d status=%d bytes=%zu chains=%u %s\n",pass?"PASS":"FAIL",
               r.function_name,test,status,shader.ir3_byte_count,chains,
               shader.error_detail_utf8?shader.error_detail_utf8:"");
        ok &= pass;
        nm_air_shader_free(&shader);
    }
    nm_air_compiler_destroy(compiler);
    return ok?0:1;
}
