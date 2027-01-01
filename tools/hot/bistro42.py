"""Build the local Apple Modern Renderer in a private folder with Modern.app/Contents/Resources."""
from pathlib import Path
import plistlib, subprocess as sp, sys

src=Path(sys.argv[1]).resolve()
app=Path("Modern.app/Contents")
exe=app/'MacOS/bistro'
exe.parent.mkdir(exist_ok=True,parents=True)
(app/'Info.plist').write_bytes(plistlib.dumps(dict(CFBundleExecutable='bistro',CFBundleIdentifier='local.bistro.renderer',CFBundlePackageType='APPL')))
paths=[src/k for k in ['Application','Asset','Renderer','Renderer/RenderTech','Renderer/Shaders']]+[Path(__file__).resolve().parent]
inc=[a for p in paths for a in ['-I',p]]
lib=app/'Resources/default.metallib'
if not lib.exists():
    sp.run(['xcrun','metal','-fmodules-cache-path=modules','-std=metal4.0',*inc,*sorted(src.rglob('*.metal')),'-o',lib],check=True)
r=src/'Renderer/AAPLRenderer.mm'
s=r.read_text()
s=s.replace('= AAPLRenderModeIndirect;', '= AAPLRenderModeDirect;').replace('= AAPLRenderCullTypeFrustumDepth;', '= AAPLRenderCullTypeNone;')
import re
s=re.sub(r'(_config\.\w+\s*=\s*)\[_device supports[^;]+;',r'\g<1>NO;',s)
s=s.replace('_config.useASTCPixelFormat = NO;', '_config.useASTCPixelFormat = YES;')
s=s.replace('_renderUI = YES;', '_renderUI = NO;')
s=s.replace('[_device newDefaultLibrary]', '[_device newLibraryWithURL:[[NSBundle mainBundle] URLForResource:@"default" withExtension:@"metallib"] error:nullptr]')
s=s.replace('__block id <MTLCommandBuffer> commandBuffer = offscreenCommandBuffer;', '''auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:view.colorPixelFormat width:640 height:360 mipmapped:NO];
    desc.usage=MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead;
    desc.storageMode=MTLStorageModePrivate;
    auto target=[_device newTextureWithDescriptor:desc];
    auto pass=[MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture=target;
    pass.colorAttachments[0].loadAction=MTLLoadActionClear;
    pass.colorAttachments[0].storeAction=MTLStoreActionStore;
    __block id <MTLCommandBuffer> commandBuffer = offscreenCommandBuffer;''')
s=s.replace('return view.currentRenderPassDescriptor;', 'return pass;').replace('[commandBuffer presentDrawable:view.currentDrawable];','')
i=s.index('    [commandBuffer commit];\n\n    _firstFrame')
s=s[:i]+'''    auto buf=[_device newBufferWithLength:640*360*4 options:MTLResourceStorageModeShared];
    auto copy=[commandBuffer blitCommandEncoder];
    [copy copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(640,360,1) toBuffer:buf destinationOffset:0 destinationBytesPerRow:2560 destinationBytesPerImage:buf.length];
    [copy endEncoding];
    [commandBuffer commit];[commandBuffer waitUntilCompleted];
    if(offscreenCommandBuffer.error || commandBuffer.error){NSLog(@"%@ %@",offscreenCommandBuffer.error,commandBuffer.error);exit(5);}
    FILE *out=fopen("bistro.bgra","wb");
    if(!out || fwrite(buf.contents,1,buf.length,out)!=buf.length || fclose(out))exit(6);
''' +s[s.index('    _firstFrame',i):]
s+='''
#include "hot_device.h"
int main(){@autoreleasepool{
    auto d=create_device(getenv("FX_PLUGIN"),nullptr);
    if(!d)return 2;
    auto view=[[MTKView alloc]initWithFrame:CGRectMake(0,0,640,360) device:d];
    view.paused=YES;view.autoResizeDrawable=NO;view.drawableSize=CGSizeMake(640,360);
    AAPLRenderer *renderer=[[AAPLRenderer alloc]initWithMetalKitView:view];
    if(!renderer)return 3;
    [renderer resize:view.drawableSize];
    AAPLInput input{};input.initialize();
    [renderer updateFrameState:input];
    [renderer drawInMTKView:view];
    return 0;
}}
'''
Path('renderer.mm').write_text(s)
files=[p for p in src.rglob('*.mm') if p!=r and ('Application' not in p.parts or p.stem in ('AAPLInput','AAPLCommon'))]
args=['-O2','-fobjc-arc','-DTARGET_MACOS=1',*inc]
sp.run(['xcrun','clang',*args,'-c',src/'Renderer/AAPLMathUtilities.m','-o','math.o'],check=True)
libs=[x for f in 'Metal MetalKit Foundation AppKit QuartzCore IOKit GameController CoreGraphics'.split() for x in ['-framework',f]]
sp.run(['xcrun','clang++','-std=c++20',*args,'renderer.mm',*files,'math.o','-lcompression',*libs,'-o',exe],check=True)
sp.run(['codesign','-fs','-','--pagesize','16384',app.parent],check=True)
