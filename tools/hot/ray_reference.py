"""Compile local Apple 47/48 renderers for a single deterministic offscreen frame.
Run from a private workspace containing libs/, Ninja/ and the local sample source.
Never copy Apple sources, objects or meshes into the repository.
"""
from pathlib import Path
import subprocess as sp
import sys
import tempfile

def build(case, root):
    path=(root/str(case)/"Renderer").resolve()
    renderer=(path/"Renderer.mm").read_text()
    assert renderer.count("[_device newDefaultLibrary]")==1
    renderer=renderer.replace("[_device newDefaultLibrary]",
        f'[_device newLibraryWithURL:[NSURL fileURLWithPath:@"libs/{case}-0.metallib"] error:nil]')
    pos=renderer.rindex('[commandBuffer commit];')
    renderer=renderer[:pos]+r'''
    id<MTLTexture> t=_accumulationTargets[0];
    NSUInteger pitch=t.width*16;
    id<MTLBuffer> readback=[_device newBufferWithLength:pitch*t.height options:MTLResourceStorageModeShared];
    auto blit=[commandBuffer blitCommandEncoder];
    [blit copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
        sourceSize:MTLSizeMake(t.width,t.height,1) toBuffer:readback destinationOffset:0
        destinationBytesPerRow:pitch destinationBytesPerImage:pitch*t.height];
    [blit endEncoding];
    [commandBuffer commit];
    [commandBuffer waitUntilCompleted];
    if(commandBuffer.status!=MTLCommandBufferStatusCompleted) {NSLog(@"%@",commandBuffer.error);exit(5);}
    float *p=(float *)readback.contents;
    double sum=0; unsigned lit=0;
    for(NSUInteger i=0;i<t.width*t.height;i++){
        float v=p[4*i]+p[4*i+1]+p[4*i+2];
        if(!isfinite(v)) exit(6);
        sum+=v;
        lit+=v>0;
    }
    printf("size=%lux%lu lit=%u sum=%.9f\n",t.width,t.height,lit,sum);
    if(!lit || t.width!=96 || t.height!=64) exit(7);
    auto file=fopen(getenv("RAY_OUTPUT"),"wb");
    if(!file || fwrite(p,1,t.height*pitch,file)!=t.height*pitch || fclose(file))exit(8);
}
@end
#include <dlfcn.h>
static id<MTLDevice> load_ray_device(const char *plugin) {
    if (!plugin || !plugin[0]) return MTLCreateSystemDefaultDevice();
    if (!dlopen(plugin, RTLD_NOW | RTLD_GLOBAL)) {
        fprintf(stderr, "dlopen(%s) failed: %s\\n", plugin, dlerror());
        return nil;
    }
    for (id<MTLDevice> cand in MTLCopyAllDevices()) {
        if ([cand.name containsString:@"Adreno"] || [cand.name containsString:@"Native"])
            return cand;
    }
    return nil;
}
int main(int argc,char **argv){@autoreleasepool{
    if(!getenv("RAY_OUTPUT")) return 2;
    srand(17);
    bool motion=false;
    const char *plugin=getenv("RAY_PLUGIN");
    for(int i=1;i<argc;++i){
        if(!strcmp(argv[i],"--plugin") && i+1<argc) plugin=argv[++i];
        else motion=true;
    }
    auto d=load_ray_device(plugin);
    if(!d){ fprintf(stderr,"ray: failed to acquire Metal device\\n"); return 1; }
    fprintf(stderr,"ray: device=%s supportsRaytracing=%d motion=%d\\n",
            d.name.UTF8String,(int)d.supportsRaytracing,(int)motion);
    if(!d.supportsRaytracing)return 3;
''' + ('''    auto scene=[Scene newMotionBlurSceneWithDevice:d usePrimitiveMotion:motion];
    auto renderer=[[Renderer alloc] initWithDevice:d scene:scene usePrimitiveMotion:motion];
''' if case==47 else '''    auto renderer=[[Renderer alloc] initWithDevice:d];
''')+'''
    if(!renderer)return 4;
    [renderer mtkView:nil drawableSizeWillChange:CGSizeMake(96,64)];
    [renderer drawInMTKView:nil];
    return 0;
}}
'''
    with tempfile.TemporaryDirectory() as tmp:
        src=Path(tmp)/"read.mm"
        src.write_text(renderer)
        files=[src]
        for name in sorted(path.glob("*.mm")):
            if name.name=="Renderer.mm":continue
            if name.name=="Scene.mm":
                text=name.read_text()
                for i in range(2):
                    text=text.replace(f'[[NSBundle mainBundle] URLForResource:@"ninja_{i}" withExtension:@"obj"]',
                                      f'[NSURL fileURLWithPath:@"Ninja/ninja_{i}.obj"]')
                name=Path(tmp)/"data.mm"
                name.write_text(text)
            files.append(name)
        sp.run(["xcrun","clang++","-std=c++20","-O2","-fobjc-arc","-I",path,*files,
                "-framework","Metal","-framework","Foundation","-framework","MetalKit",
                "-framework","ModelIO","-framework","AppKit","-framework","QuartzCore",
                "-o",f"ray{case}"],check=True)
if __name__=="__main__":
    for case in sys.argv[2:] or [47,48]:build(int(case),Path(sys.argv[1]))
