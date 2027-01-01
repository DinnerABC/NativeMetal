// Uncompressed local reads. Serialize submissions on a private queue, not
// Metal.framework's default I/O backend which expects an Apple GPU service.
#include <unistd.h>
#include <sys/stat.h>
@interface NMIOFile : NSObject <MTLIOFileHandle>
@property(nonatomic,strong) NSFileHandle *file;
@property(copy) NSString *label;
@end
@implementation NMIOFile
@end

@interface NMIOBuffer : NSObject <MTLIOCommandBuffer> {
@public
    dispatch_queue_t _worker;
    NMV2Lock _lock;
    dispatch_group_t _done;
    NSMutableArray *_ops, *_handlers, *_copies;
    BOOL _committed, _cancelled, _enqueued;
    dispatch_semaphore_t _ready;
}
@property(copy) NSString *label;
@property MTLIOStatus status;
@property(strong) NSError *error;
@end
@implementation NMIOBuffer
- (instancetype)init {
    if ((self=[super init])) {
        _ops=[NSMutableArray new]; _handlers=[NSMutableArray new]; _copies=[NSMutableArray new];
        _done=dispatch_group_create();
    }
    return self;
}
- (void)addCompletedHandler:(MTLIOCommandBufferHandler)block {
    NMV2_LOCK(self) {
        if (_status==MTLIOStatusPending) { [_handlers addObject:[block copy]]; return; }
    }
    block(self);
}
- (void)read:(id<MTLIOFileHandle>)src at:(NSUInteger)pos bytes:(NSUInteger)n
       buffer:(id<MTLBuffer>)buf offset:(NSUInteger)off pointer:(void *)dst {
    [_ops addObject:[^NSError *{
        void *ptr=dst;
        if (buf && buf.contents && off<=buf.length && n<=buf.length-off)
            ptr=(char *)buf.contents+off;
        if (!ptr || ![src isKindOfClass:NMIOFile.class] || pos>INT64_MAX || n>INT64_MAX-pos)
            return nm_make_error(NM_V2_ERR_INVALID_ARG,@"Invalid I/O file or destination range");
        int fd=((NMIOFile *)src).file.fileDescriptor;
        for (NSUInteger i=0;i<n;) {
            ssize_t got=pread(fd,(char *)ptr+i,MIN(n-i,1048576u),pos+i);
            if (got<0 && errno==EINTR) continue;
            if (got<=0) return [NSError errorWithDomain:NSPOSIXErrorDomain code:got?errno:EIO userInfo:nil];
            i+=got;
        }
        return nil;
    } copy]];
}
- (void)loadBuffer:(id<MTLBuffer>)buf offset:(NSUInteger)off size:(NSUInteger)n
      sourceHandle:(id<MTLIOFileHandle>)src sourceHandleOffset:(NSUInteger)pos {
    [self read:src at:pos bytes:n buffer:buf offset:off pointer:nullptr];
}
- (void)loadBytes:(void *)dst size:(NSUInteger)n sourceHandle:(id<MTLIOFileHandle>)src sourceHandleOffset:(NSUInteger)pos {
    [self read:src at:pos bytes:n buffer:nil offset:0 pointer:dst];
}
- (void)loadTexture:(id<MTLTexture>)tex slice:(NSUInteger)s level:(NSUInteger)level size:(MTLSize)size
 sourceBytesPerRow:(NSUInteger)row sourceBytesPerImage:(NSUInteger)image destinationOrigin:(MTLOrigin)o
 sourceHandle:(id<MTLIOFileHandle>)src sourceHandleOffset:(NSUInteger)pos {
    self.error=nm_make_error(NM_V2_ERR_UNSUPPORTED,@"Texture I/O requires a staging path");
}
- (void)copyStatusToBuffer:(id<MTLBuffer>)buf offset:(NSUInteger)offset {
    if (!buf.contents || offset>buf.length || buf.length-offset<sizeof(uint32_t)) {
        self.error=nm_make_error(NM_V2_ERR_INVALID_ARG,@"Invalid status buffer"); return;
    }
    [_copies addObject:[^(uint32_t value){ memcpy((char *)buf.contents+offset,&value,sizeof(value)); } copy]];
}
- (void)commit {
    [self enqueue];
    NMV2_LOCK(self) { if (_committed) return; _committed=YES; }
    dispatch_semaphore_signal(_ready);
}
- (void)enqueue {
    NMV2_LOCK(self) {
        if (_enqueued) return;
        _enqueued=YES;
        dispatch_group_enter(_done);
        _ready=dispatch_semaphore_create(0);
    }
    dispatch_async(_worker,^{
        dispatch_semaphore_wait(self->_ready,DISPATCH_TIME_FOREVER);
        @autoreleasepool {
            for (NSError *(^op)(void) in self->_ops) {
                NMV2_LOCK(self) { if (self->_cancelled || self->_error) break; }
                self.error=op();
            }
            NSArray *handlers;
            NMV2_LOCK(self) {
                self->_status=self->_error ? MTLIOStatusError :
                    (self->_cancelled ? MTLIOStatusCancelled : MTLIOStatusComplete);
                for (void (^copy)(uint32_t) in self->_copies) copy(self->_status);
                handlers=self->_handlers;
                self->_handlers=nil; self->_ops=nil; self->_copies=nil;
            }
            dispatch_group_leave(self->_done);
            for (MTLIOCommandBufferHandler handler in handlers) handler(self);
        }
    });
}
- (void)waitUntilCompleted { dispatch_group_wait(_done,DISPATCH_TIME_FOREVER); }
- (void)tryCancel {
    BOOL release=NO;
    NMV2_LOCK(self) {
        _cancelled=YES;
        if (_enqueued && !_committed) { _committed=YES; release=YES; }
    }
    if (release) dispatch_semaphore_signal(_ready);
}
- (void)waitForEvent:(id<MTLSharedEvent>)event value:(uint64_t)value {
    [_ops addObject:[^NSError *{
        if (![event waitUntilSignaledValue:value timeoutMS:30000])
            return nm_make_error(NM_V2_ERR_INVALID_ARG,@"Shared event timed out");
        return nil;
    } copy]];
}
- (void)signalEvent:(id<MTLSharedEvent>)event value:(uint64_t)value {
    [_ops addObject:[^NSError *{ event.signaledValue=value; return nil; } copy]];
}
- (void)addBarrier {} // Operations within this command buffer are serial.
- (void)pushDebugGroup:(NSString *)label {}
- (void)popDebugGroup {}
@end
@interface NMIOQueue : NSObject <MTLIOCommandQueue> {
@public dispatch_queue_t _worker;
}
@property(copy) NSString *label;
@end
@implementation NMIOQueue
- (id<MTLIOCommandBuffer>)commandBuffer {
    NMIOBuffer *b=[NMIOBuffer new]; b->_worker=_worker; return b;
}
- (id<MTLIOCommandBuffer>)commandBufferWithUnretainedReferences { return [self commandBuffer]; }
- (void)enqueueBarrier { dispatch_barrier_async(_worker,^{}); }
@end
