// Experimental parameter encoding only. Keep capability queries disabled
// until render attachments and GPU command execution are implemented.
static bool nm_partial_encoders_enabled() {
    const char *flag=getenv("NM_V2_TEST_ENCODERS");
    return flag && strcmp(flag,"1")==0;
}
@interface NMRateMap : NSObject <MTLRasterizationRateMap> {
    @public float _axes[2][259];
}
- (instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(MTLRasterizationRateMapDescriptor *)desc;
@end
@implementation NMRateMap
@synthesize label=_label, device=_device, screenSize=_screenSize;
- (instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(MTLRasterizationRateMapDescriptor *)desc {
    if(!(self=[super init]) || desc.layerCount!=1) return nil;
    _device=device; _label=[desc.label copy]; _screenSize=desc.screenSize;
    auto *layer=[desc layerAtIndex:0];
    for(int i=0;i<2;++i) {
        NSUInteger count=i?layer.sampleCount.height:layer.sampleCount.width;
        NSUInteger extent=i?_screenSize.height:_screenSize.width;
        float *rates=i?layer.verticalSampleStorage:layer.horizontalSampleStorage;
        if(!rates||!extent||extent>16384||!count||count>256) return nil;
        // Approximate the hardware's conservative 32-physical-pixel
        // grid. Samples describe the rate at screen-space control points.
        for(NSUInteger k=0;k<count;k++) if(!(rates[k]>0 && rates[k]<=1)) return nil;
        auto rate=[&](double x) {
            double f=fmin((double)count-1,fmax(0.,x*(count-1)/extent));
            NSUInteger a=(NSUInteger)f,b=a+1<count?a+1:a;
            return rates[a]+(rates[b]-rates[a])*(f-a);
        };
        float *axis=_axes[i];
        unsigned pos=0,tiles=0;
        while(pos<extent) {
            if(tiles>=256) return nil;
            unsigned step=32;
            while(step<128) {
                // Evaluate the two outermost pixel centers and any interior peak.
                double peak=fmax(rate(pos+.5),rate(pos+step+.5));
                for(NSUInteger j=1;j+1<count;j++) {
                    double knot=(double)extent*j/(count-1);
                    if(knot>=pos && knot<=pos+step+1) peak=fmax(peak,rates[j]);
                }
                if((step+1)*(peak+1./256)>32) break;
                ++step;
            }
            unsigned remaining=extent-pos;
            unsigned physical=32;
            if(remaining<=step) {
                // Preserve the exact logical edge in the last partial tile.
                // A partial tile still needs an integral logical span per
                // 32 physical pixels. Pick the least compression that fits.
                physical=std::min(remaining,32u);
                for(unsigned span=33;span<=step;span++) {
                    if((remaining*32)%span) continue;
                    unsigned width=remaining*32/span;
                    if(width>=32) continue;
                    physical=width;
                    break;
                }
                step=remaining;
            }
            axis[1]=tiles*32+physical;
            pos+=step;
            axis[3+tiles++]=(float)pos;
        }
        axis[0]=(float)tiles;
    }
    return self;
}
- (NSUInteger)layerCount { return 1; }
- (MTLSize)physicalGranularity { return MTLSizeMake(32,32,1); }
- (MTLSizeAndAlign)parameterBufferSizeAndAlign { return MTLSizeAndAlign{sizeof(_axes),16}; }
- (void)copyParameterDataToBuffer:(id<MTLBuffer>)buf offset:(NSUInteger)offset {
    if(buf.device!=_device || !buf.contents || offset%16 || offset>buf.length ||
       sizeof(_axes)>buf.length-offset) return;
    memcpy((uint8_t *)buf.contents+offset,_axes,sizeof(_axes));
}
- (MTLSize)physicalSizeForLayer:(NSUInteger)i {
    if(i) return MTLSizeMake(0,0,0);
    return MTLSizeMake((NSUInteger)_axes[0][1],(NSUInteger)_axes[1][1],1);
}
static float nm_map_axis(float *axis,float x,bool inverse) {
    unsigned count=(unsigned)axis[0];
    float *t=axis+2;
    if(!(x>0)) return 0;
    if(x>=(inverse?axis[1]:t[count])) return inverse?t[count]:axis[1];
    unsigned i=0;
    if(inverse) i=(unsigned)x/32;
    else while(i+1<count && x>=t[i+1]) ++i;
    float len=fminf(32,axis[1]-i*32);
    if(inverse) return t[i]+(x-i*32)*(t[i+1]-t[i])/len;
    return i*32+(x-t[i])*len/(t[i+1]-t[i]);
}
- (MTLCoordinate2D)mapScreenToPhysicalCoordinates:(MTLCoordinate2D)p forLayer:(NSUInteger)i {
    if(i) return {};
    return {nm_map_axis(_axes[0],p.x,false),nm_map_axis(_axes[1],p.y,false)};
}
- (MTLCoordinate2D)mapPhysicalToScreenCoordinates:(MTLCoordinate2D)p forLayer:(NSUInteger)i {
    if(i) return {};
    return {nm_map_axis(_axes[0],p.x,true),nm_map_axis(_axes[1],p.y,true)};
}
@end

static constexpr NSUInteger kNMIcbHeaderBytes = 64u;
static constexpr NSUInteger kNMIcbRecordBytes = 192u;
static constexpr NSUInteger kNMIcbMaxBufferSlots = 8u;
static constexpr NSUInteger kNMIcbOffPrimType = 20u;
static constexpr NSUInteger kNMIcbOffIndexVA = 24u;
static constexpr NSUInteger kNMIcbOffVertexVA = 32u;
static constexpr NSUInteger kNMIcbOffFragmentVA = 96u;
static constexpr NSUInteger kNMIcbOffCommandKind = 160u;
static constexpr NSUInteger kNMIcbOffIndexType = 164u;
static_assert(kNMIcbOffVertexVA + kNMIcbMaxBufferSlots * 8u == kNMIcbOffFragmentVA, "VS/FS VA layout");
static_assert(kNMIcbOffFragmentVA + kNMIcbMaxBufferSlots * 8u == kNMIcbOffCommandKind, "FS/Kind layout");
static_assert(kNMIcbOffIndexType + 4u <= kNMIcbRecordBytes, "record fits");

@interface NMDrawRecords : NSObject
@property(nonatomic,strong) id<MTLBuffer> storage;
@property(atomic) BOOL ready;
@property(atomic,weak) id<MTLCommandBuffer> producerCB;
@property(atomic) uint64_t producerGen;
@end
@implementation NMDrawRecords
- (id)forwardingTargetForSelector:(SEL)sel { return _storage; }
- (NSUInteger)size {
    return (_storage.length > kNMIcbHeaderBytes)
        ? (_storage.length - kNMIcbHeaderBytes) / kNMIcbRecordBytes
        : 0u;
}
- (void)resetWithRange:(NSRange)range {
    if(range.location<=self.size && range.length<=self.size-range.location)
        memset((uint8_t *)_storage.contents+kNMIcbHeaderBytes+kNMIcbRecordBytes*range.location,
               0, kNMIcbRecordBytes*range.length);
}
@end

// CPU-authored, inherited bindings only. Never interpret GPU memory as ObjC
// objects. Execute expands a snapshot into ordinary draws or dispatches.
struct NMCPUCommand {
    MTLIndirectCommandType kind;
    MTLSize grid, group;
    MTLPrimitiveType primitive;
    NSUInteger first, count, instances, base;
};
@interface NMCPUICB : NSObject
@property(nonatomic,strong) id<MTLBuffer> storage;
@property(nonatomic) MTLIndirectCommandType type;
- (NSUInteger)size;
- (NMCPUCommand *)commands;
- (void)resetWithRange:(NSRange)range;
@end
@interface NMCPUCommandSlot : NSObject
@property(nonatomic,strong) NMCPUICB *owner;
@property(nonatomic) NSUInteger index;
@end
@implementation NMCPUCommandSlot
- (void)reset { _owner.commands[_index] = {}; }
- (void)drawPrimitives:(MTLPrimitiveType)p vertexStart:(NSUInteger)s vertexCount:(NSUInteger)n
         instanceCount:(NSUInteger)i baseInstance:(NSUInteger)b {
    _owner.commands[_index] = {MTLIndirectCommandTypeDraw, {}, {}, p, s, n, i, b};
}
- (void)concurrentDispatchThreadgroups:(MTLSize)grid threadsPerThreadgroup:(MTLSize)group {
    _owner.commands[_index] = {MTLIndirectCommandTypeConcurrentDispatch, grid, group, {}, 0,0,0,0};
}
- (void)concurrentDispatchThreads:(MTLSize)grid threadsPerThreadgroup:(MTLSize)group {
    _owner.commands[_index] = {MTLIndirectCommandTypeConcurrentDispatchThreads, grid, group, {}, 0,0,0,0};
}
@end
@implementation NMCPUICB
- (id)forwardingTargetForSelector:(SEL)sel { return _storage; }
- (NSUInteger)size { return _storage.length / sizeof(NMCPUCommand); }
- (NMCPUCommand *)commands { return (NMCPUCommand *)_storage.contents; }
- (void)resetWithRange:(NSRange)range {
    if (range.location <= self.size && range.length <= self.size - range.location)
        memset(self.commands + range.location, 0, range.length * sizeof(NMCPUCommand));
}
- (id)slot:(NSUInteger)i render:(BOOL)render {
    if (i >= self.size || render != (_type == MTLIndirectCommandTypeDraw)) return nil;
    auto slot = [NMCPUCommandSlot new];
    slot.owner = self;
    slot.index = i;
    return slot;
}
- (id)indirectRenderCommandAtIndex:(NSUInteger)i { return [self slot:i render:YES]; }
- (id)indirectComputeCommandAtIndex:(NSUInteger)i { return [self slot:i render:NO]; }
@end
