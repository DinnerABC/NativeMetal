// Experimental parameter encoding only. Keep capability queries disabled
// until render attachments and GPU command execution are implemented.
static bool nm_partial_encoders_enabled() {
    const char *flag=getenv("NM_V2_TEST_ENCODERS");
    return flag && strcmp(flag,"1")==0;
}
@interface NMRateMap : NSObject <MTLRasterizationRateMap> {
    float _axes[2][259];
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
        auto *axis=_axes[i];
        axis[0]=(float)count/extent;
        axis[1]=(float)count;
        for(NSUInteger k=0;k<count;k++) {
            if(!(rates[k]>0 && rates[k]<=1)) return nil;
            axis[k+3]=axis[k+2]+rates[k]/axis[0];
            if(axis[k+3]<=axis[k+2]) return nil;
        }
    }
    return self;
}
- (NSUInteger)layerCount { return 1; }
- (MTLSize)physicalGranularity { return MTLSizeMake(1,1,1); }
- (MTLSizeAndAlign)parameterBufferSizeAndAlign { return MTLSizeAndAlign{sizeof(_axes),16}; }
- (void)copyParameterDataToBuffer:(id<MTLBuffer>)buf offset:(NSUInteger)offset {
    if(buf.device!=_device || !buf.contents || offset%16 || offset>buf.length ||
       sizeof(_axes)>buf.length-offset) return;
    memcpy((uint8_t *)buf.contents+offset,_axes,sizeof(_axes));
}
- (MTLSize)physicalSizeForLayer:(NSUInteger)i {
    if(i) return MTLSizeMake(0,0,0);
    return MTLSizeMake(ceilf(_axes[0][2+(int)_axes[0][1]]),ceilf(_axes[1][2+(int)_axes[1][1]]),1);
}
static float nm_map_axis(float *axis,float x,bool inverse) {
    int count=(int)axis[1];
    float *t=axis+2;
    if(!(x>0)) return 0;
    if(inverse) {
        if(x>=t[count]) return count/axis[0];
        int i=0;
        while(i<count-1 && x>=t[i+1]) ++i;
        return (i+(x-t[i])/(t[i+1]-t[i]))/axis[0];
    }
    float pos=x*axis[0];
    if(pos>=count) return t[count];
    int i=(int)pos;
    return t[i]+(pos-i)*(t[i+1]-t[i]);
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

@interface NMDrawRecords : NSObject
@property(nonatomic,strong) id<MTLBuffer> storage;
@property(atomic) BOOL ready;
@end
@implementation NMDrawRecords
- (id)forwardingTargetForSelector:(SEL)sel { return _storage; }
- (NSUInteger)size { return _storage.length/64-1; }
- (void)resetWithRange:(NSRange)range {
    if(range.location<=self.size && range.length<=self.size-range.location)
        memset((uint8_t *)_storage.contents+64*(1+range.location),0,64*range.length);
}
@end
