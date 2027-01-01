"""Build Apple 22 locally. Run in a private folder with Application/Assets.xcassets and 22-0.metallib."""
from pathlib import Path
import subprocess as sp
import sys

root = Path(sys.argv[1]).resolve()
hot = Path(__file__).resolve().parent
for p in root.glob('*.swift'):
    src = p.read_text().replace('private func update()', 'func update()')
    src = src.replace('mtlDevice.makeDefaultLibrary()!', 'try! mtlDevice.makeLibrary(URL: URL(fileURLWithPath:"22-0.metallib"))')
    if 'textureLoader.newTexture(name:' in src:
        start = src.index('textureLoader.newTexture(name:')
        end = src.index('options: textureLoaderOptions)', start)
        src = src[:start] + '''textureLoader.newTexture(URL: URL(fileURLWithPath: "assets/" + textureName + ".png"),
                  ''' + src[end:]
    Path(p.name).write_text(src)
Path('assets').mkdir(exist_ok=True)
for ts in Path('Application/Assets.xcassets').glob('*.textureset'):
    png = next(ts.rglob('*.png'))
    Path('assets', ts.stem+'.png').write_bytes(png.read_bytes())
Path('bridge.h').write_text('#import "ShaderTypes.h"\n#import "hot_device.h"\n')
Path('main.swift').write_text(r'''
import MetalKit
import MetalFX
let device = create_device(getenv("FX_PLUGIN"), nil)!
let view = MTKView(frame: CGRect(x:0,y:0,width:1920,height:1080),device:device)
view.isPaused = true
view.autoResizeDrawable = false
view.drawableSize = CGSize(width:1920,height:1080)
let renderer = AAPLRenderer(metalKitView:view)!
print(device.name)
for mode in [AAPLScalingMode.spatialScaling, .temporalScaling] {
    renderer.mfxScalingMode = mode
    renderer.setupMetalFX()
    for (i,scale) in [Float(2.0/3),Float(2.0/3),0.8,0.8,Float(2.0/3)].enumerated() {
        try autoreleasepool {
            renderer.adjustRenderScale(scale)
            precondition(renderer.mfxScalingMode == mode)
            let cmd = renderer.helper.commandQueue.makeCommandBuffer()!
            renderer.update()
            renderer.drawScene(cmd)
            let tex = renderer.upscaleTexture(cmd)
            precondition(tex.width == 1920 && tex.height == 1080)
            let pitch = tex.width * 4
            let buf = device.makeBuffer(length:pitch*tex.height,options:.storageModeShared)!
            let copy = cmd.makeBlitCommandEncoder()!
            copy.copy(from:tex,sourceSlice:0,sourceLevel:0,sourceOrigin:MTLOrigin(),sourceSize:MTLSize(width:tex.width,height:tex.height,depth:1),to:buf,destinationOffset:0,destinationBytesPerRow:pitch,destinationBytesPerImage:buf.length)
            copy.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            if let err = cmd.error { throw err }
            let name = "scene-\(mode.rawValue)-\(i).bgra"
            print(name,renderer.renderTarget.renderSize,tex.width,tex.height)
            fflush(stdout)
            try Data(bytes:buf.contents(),count:buf.length).write(to:URL(fileURLWithPath:name))
        }
    }
}
''')
sp.run(['xcrun','swiftc','-O','-I',root,'-I',hot,'-import-objc-header','bridge.h','-framework','IOKit',*Path('.').glob('*.swift'),'-o','scene22'],check=True)
sp.run(['codesign','-fs','-','--pagesize','16384','scene22'],check=True)
