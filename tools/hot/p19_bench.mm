// Compile against the pinned paired bench tree via -I. Both lanes must load
// the requested image, even when the system publishes a default device.
#include "hot_device.h"
#include <sys/stat.h>
static id<MTLDevice> pairedDevice() {
    auto path=getenv("NM_TEST_PLUGIN");
    if (!path) return nil;
    auto device=create_device(path,nullptr);
    if (!device) return nil;
    Dl_info info{};
    struct stat expected{},actual{};
    auto imp=class_getMethodImplementation(object_getClass(device),@selector(newCommandQueue));
    if (!dladdr((void*)imp,&info) || stat(path,&expected) || stat(info.dli_fname,&actual) ||
        expected.st_dev!=actual.st_dev || expected.st_ino!=actual.st_ino) return nil;
    fprintf(stderr,"verified image %s\n",info.dli_fname);
    return device;
}
#define MTLCreateSystemDefaultDevice() pairedDevice()
#include "nm_gpubench.mm"
