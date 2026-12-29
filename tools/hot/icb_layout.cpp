#include <air_to_nir/air_to_nir_cabi.h>
#include <fstream>
#include <iterator>
#include <vector>
#include <cstdio>
int main(int argc,char **argv) {
    if(argc!=2) return 2;
    std::ifstream in(argv[1],std::ios::binary);
    std::vector<uint8_t> data(std::istreambuf_iterator<char>{in},{});
    NmAirInspectedArgBuf info{};
    auto rc=nm_air_metallib_inspect_argument_buffer(data.data(),data.size(),
        "cullMeshesAndEncodeCommands",3,nullptr,0,&info);
    bool ok=rc==NM_AIR_OK && info.layout_count==1 && info.slot_count==1 &&
        info.layouts[0].encoded_length==8 && info.slots[0].kind==NM_AIR_ARGBUF_ICB &&
        !info.slots[0].byte_offset && !info.slots[0].argument_index && info.slots[0].byte_size==8;
    printf("inspect=%d layouts=%u slots=%u icb=%d\n",rc,info.layout_count,info.slot_count,ok);
    nm_air_free_inspected_argument_buffer(&info);
    return !ok;
}
