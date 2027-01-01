"""Build a local headless Apple 44 reference up to the reflection pass.
Inputs are the local Renderer source, libs/44-0.metallib and a private
Ref44.app/Contents/Resources with Models, the HDR environment and Assets.car.
"""
from pathlib import Path
import plistlib,sys,subprocess,tempfile
root=Path(sys.argv[1]).resolve()/"44/Renderer"
app=Path("Ref44.app/Contents")
(app/"MacOS").mkdir(parents=True,exist_ok=True)
(app/"Info.plist").write_bytes(plistlib.dumps(dict(CFBundleExecutable="ref44",
    CFBundleIdentifier="local.metal.offscreen44",CFBundlePackageType="APPL")))
s=(root/"AAPLRenderer.m").read_text()
s=s.replace('[_device newDefaultLibrary]','[_device newLibraryWithURL:[NSURL fileURLWithPath:@"libs/44-0.metallib"] error:nil]')
s=s.replace('MTLRenderPassDescriptor* renderPassDescriptor = view.currentRenderPassDescriptor;', '''
    MTLRenderPassDescriptor* renderPassDescriptor = [MTLRenderPassDescriptor renderPassDescriptor];
    MTLTextureDescriptor *td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:view.depthStencilPixelFormat
        width:96 height:64 mipmapped:NO];
    td.usage=MTLTextureUsageRenderTarget;
    td.storageMode=MTLStorageModePrivate;
    id<MTLTexture> ds=[_device newTextureWithDescriptor:td];
    renderPassDescriptor.depthAttachment.texture=ds;
    renderPassDescriptor.stencilAttachment.texture=ds;
    renderPassDescriptor.depthAttachment.loadAction=MTLLoadActionClear;
    renderPassDescriptor.stencilAttachment.loadAction=MTLLoadActionClear;
    renderPassDescriptor.depthAttachment.clearDepth=1;
''')
start=s.index('[compEnc endEncoding];',s.index('- (void)drawInMTKView:'))
end=s.index('- (matrix_float4x4)projectionMatrixWithAspect:',start)
s=s[:start]+r'''[compEnc endEncoding];
            [commandBuffer popDebugGroup];
        }
    }
    id<MTLBuffer> result=[_device newBufferWithLength:512*64 options:MTLResourceStorageModeShared];
    id<MTLBlitCommandEncoder> copy=[commandBuffer blitCommandEncoder];
    [copy copyFromTexture:_rtReflectionMap sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
        sourceSize:MTLSizeMake(96,64,1) toBuffer:result destinationOffset:0
        destinationBytesPerRow:512 destinationBytesPerImage:512*64];
    [copy endEncoding]; [commandBuffer commit]; [commandBuffer waitUntilCompleted];
    if(commandBuffer.status!=MTLCommandBufferStatusCompleted) {NSLog(@"%@",commandBuffer.error);exit(5);}
    FILE *f=fopen(getenv("RAY_OUTPUT"),"wb");
    if(!f)exit(6);
    unsigned lit=0,changes=0,nonfinite=0,prev=0;
    for(int y=0;y<64;y++) {
        uint32_t *p=(uint32_t *)result.contents+y*128;
        if(fwrite(p,4,96,f)!=96)exit(7);
        for(int x=0;x<96;x++) {
            unsigned v=p[x];
            nonfinite+=((v>>6&31)==31 || (v>>17&31)==31 || (v>>27)==31);
            lit+=v!=0; changes+=v!=prev; prev=v;
        }
    }
    if(fclose(f))exit(8);
    printf("size=96x64 lit=%u changes=%u nonfinite=%u\n",lit,changes,nonfinite);
    if(!lit || !changes || nonfinite) exit(9);
}
''' + s[end:] + '''
#include "hot_device.h"
static id<MTLDevice> load_ray_device(const char *plugin) {
    return create_device(plugin, NULL);
}
int main(int argc, char **argv){ @autoreleasepool {
    if(!getenv("RAY_OUTPUT"))return 2;
    const char *plugin = argc > 1 ? argv[1] : getenv("RAY_PLUGIN");
    id<MTLDevice> dev = load_ray_device(plugin);
    if(!dev) { fprintf(stderr, "ray44: failed to acquire Metal device\\n"); return 1; }
    fprintf(stderr, "ray44: device=%s supportsRaytracing=%d\\n",
            dev.name.UTF8String, (int)dev.supportsRaytracing);
    if(!dev.supportsRaytracing) return 3;
    MTKView *view=[[MTKView alloc] initWithFrame:CGRectMake(0,0,96,64) device:dev];
    view.paused=YES; view.autoResizeDrawable=NO; view.drawableSize=CGSizeMake(96,64);
    AAPLRenderer *renderer=[[AAPLRenderer alloc] initWithMetalKitView:view size:view.drawableSize];
    if(!renderer)return 4;
    [renderer setRenderMode:RMMetalRaytracing];
    [renderer drawInMTKView:view];
    return 0;
}}
'''
if 'CAPTURE_GBUFFER' in __import__('os').environ:
    s=s.replace('// The ray-traced reflections.',r"""
            raw=[_device newBufferWithLength:96*64*16 options:MTLResourceStorageModeShared];
            
            if(input) {
                FILE *f=fopen(input,"rb");
                if(!f || fread(raw.contents,1,raw.length,f)!=raw.length) exit(20);
                fclose(f);
            }
            id<MTLBlitCommandEncoder> bl=[commandBuffer blitCommandEncoder];
            for(int i=0;i<2;++i){
                id<MTLTexture> t=i?_thinGBuffer.directionTexture:_thinGBuffer.positionTexture;
                if(input) [bl copyFromBuffer:raw sourceOffset:i*49152 sourceBytesPerRow:768 sourceBytesPerImage:49152
                  sourceSize:MTLSizeMake(96,64,1) toTexture:t destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
                else [bl copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                  sourceSize:MTLSizeMake(96,64,1) toBuffer:raw destinationOffset:i*49152 destinationBytesPerRow:768 destinationBytesPerImage:49152];
            }
            [bl endEncoding];
""").replace('    FILE *f=fopen(getenv("RAY_OUTPUT")',r"""
    if(!input && getenv("G_OUTPUT")){
        FILE *g=fopen(getenv("G_OUTPUT"),"wb");
        if(!g || fwrite(raw.contents,1,raw.length,g)!=raw.length) exit(21);
        fclose(g);
    }
    FILE *f=fopen(getenv("RAY_OUTPUT")""")
    s=s.replace('MTLRenderPassDescriptor* renderPassDescriptor = [MTLRenderPassDescriptor renderPassDescriptor];','id<MTLBuffer> raw=nil; const char *input=getenv("G_INPUT"); MTLRenderPassDescriptor* renderPassDescriptor = [MTLRenderPassDescriptor renderPassDescriptor];')
with tempfile.TemporaryDirectory() as t:
    p=Path(t)/'render.m'
    p.write_text(s)
    args=['xcrun','clang','-I',Path(__file__).resolve().parent,'-framework','IOKit','-O2','-fobjc-arc','-fmodules','-DTARGET_MACOS=1','-I',root,p]
    args.extend(f for f in root.glob('*.m') if f.name!='AAPLRenderer.m')
    for lib in 'Metal MetalKit ModelIO Foundation AppKit QuartzCore MetalPerformanceShaders CoreGraphics ImageIO'.split():
        args.extend(['-framework',lib])
    subprocess.run(args+['-o',app/'MacOS/ref44'],check=True)
