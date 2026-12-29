#pragma once
#import <Metal/Metal.h>
#import <IOKit/IOKitLib.h>
#include <dlfcn.h>
#include <stdio.h>
#import <objc/runtime.h>

@interface NSObject (HotPlugin)
- (instancetype)initWithAcceleratorPort:(io_service_t)port;
@end

static id<MTLDevice> create_device(const char *execPath, void **outDl) {
    if (!execPath || !execPath[0]) {
        return MTLCreateSystemDefaultDevice();
    }
    void *dl = dlopen(execPath, RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", execPath, dlerror());
        return nil;
    }
    if (outDl) *outDl = dl;
    Class cls = objc_lookUpClass("NativeAdrenoMetalDevice");
    if (!cls) {
        fprintf(stderr, "NativeAdrenoMetalDevice class not found\n");
        return nil;
    }
    io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault,
        IOServiceMatching("NativeAdrenoGpuPublished"));
    if (!svc) {
        svc = IOServiceGetMatchingService(kIOMainPortDefault,
            IOServiceMatching("NativeAdrenoGpu"));
    }
    if (!svc) {
        fprintf(stderr, "NativeAdrenoGpu service not found\n");
        return nil;
    }
    id<MTLDevice> dev = (id<MTLDevice>)[[cls alloc] initWithAcceleratorPort:svc];
    IOObjectRelease(svc);
    if (!dev) {
        fprintf(stderr, "initWithAcceleratorPort returned nil\n");
    }
    return dev;
}
