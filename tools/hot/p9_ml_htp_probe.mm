// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "hot_device.h"
#include "p9_case.h"
#include <sys/stat.h>
#include <time.h>
#include <cstring>

using Counts = bool (*)(uint32_t,uint64_t *);
using Legacy = void (*)(uint64_t *,uint64_t *,uint32_t *,uint32_t *);
#define REQUIRE(x) do { if (!(x)) { fprintf(stderr,"FAIL line=%d %s\n",__LINE__,#x); return 1; } } while (0)

static int run(id<MTLDevice> dev, void *dl, const char *mode) {
    auto counts = (Counts)dlsym(dl,"nm_v2_mtl4_ml_backend_counts");
    auto legacy = (Legacy)dlsym(dl,"nm_v2_mtl4_ml_get_stats");
    REQUIRE(legacy);
    auto queue = [dev newMTL4CommandQueue];
    REQUIRE(queue);
    uint64_t total[3]{};
    int errors=0;
    bool gpuUnary=!strcmp(mode,"gpu-unary");
    bool automatic=!strcmp(mode,"auto-unary"), fused=!strcmp(mode,"fused-unary");
    bool unary=automatic || fused || gpuUnary || !strcmp(mode,"unary");
    if (unary) REQUIRE(counts);
    auto ops=unary ? @{@18:@"softplus", @19:@"log_softmax", @20:@"abs",
                       @21:@"neg", @22:@"square", @23:@"exp"} : p9Ops();
    for (NSNumber *key in [ops.allKeys sortedArrayUsingSelector:@selector(compare:)]) @autoreleasepool {
        unsigned op=key.unsignedIntValue;
        if (!strcmp(mode,"gpu") && op!=1) continue;
        if (fused && op!=19 && op!=20 && op!=21 && op!=22) continue;
        NSString *program=ops[key];
        if (fused) program=op==19 ? @"log_softmax exp" : op==20 ? @"abs square neg" : op==22 ? @"square tanh softplus" : @"neg relu silu sigmoid";
        P9Case t{};
        REQUIRE(t.init(dev,op,program));
        auto ref=t.reference();
        if (fused) for (auto &v : ref) {
            if (op==19) v=exp(double((__fp16)v));
            else if (op==20) v=-v*v;
            else if (op==22) v=log1p(exp(double((__fp16)tanh(double((__fp16)v)))));
            else {
                v=std::max(0.,v);
                v=double((__fp16)(v/(1+exp(-v))));
                v=1/(1+exp(-v));
            }
        }
        double worst=0;
        std::vector<double> us;
        uint64_t hits[3]{};
        for (int trial=0;trial<11;++trial) @autoreleasepool {
            uint64_t before[3]{}, after[3]{};
            if (counts) REQUIRE(counts(op,before));
            else legacy(before+1,before+2,nullptr,nullptr);
            auto done=dispatch_semaphore_create(0);
            auto options=[MTL4CommitOptions new];
            __block NSError *failure=nil;
            [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
                failure=feedback.error;
                dispatch_semaphore_signal(done);
            }];
            // Poison every output to catch missing writes, including warmup.
            [t.tensors[t.inputs] replaceSliceOrigin:t.origin sliceDimensions:t.shape
                withBytes:t.data[t.inputs].data() strides:t.stride];
            auto start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            auto cb=t.encode(dev);
            [cb endCommandBuffer];
            [queue commit:&cb count:1 options:options];
            REQUIRE(!dispatch_semaphore_wait(done,dispatch_time(DISPATCH_TIME_NOW,15LL*NSEC_PER_SEC)));
            double elapsed=(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start)*1e-3;
            REQUIRE(!failure);
            if (trial>=2) us.push_back(elapsed);
            if (counts) REQUIRE(counts(op,after));
            else {
                legacy(after+1,after+2,nullptr,nullptr);
                // P5 exports only HTP and CPU. GPU is the remaining successful GEMM path.
                if (op==1 && after[1]==before[1] && after[2]==before[2]) after[0]=1;
            }
            auto out=t.read();
            for (size_t i=0;i<out.size();++i) {
                REQUIRE(std::isfinite((float)out[i]));
                worst=std::max(worst,fabs(ref[i]-out[i]));
            }
            unsigned delta=0;
            for (int b=0;b<3;++b) {
                REQUIRE(after[b]>=before[b] && after[b]-before[b]<=1);
                hits[b]+=after[b]-before[b];
                total[b]+=after[b]-before[b];
                delta+=after[b]-before[b];
            }
            REQUIRE(delta==1);
        }
        std::sort(us.begin(),us.end());
        const char *backend=hits[0]==11 ? "gpu" : hits[1]==11 ? "htp" : hits[2]==11 ? "cpu" : "mixed";
        bool ok=worst<=(op==1 ? 0.03125 : 0.003) && (strcmp(mode,"cpu") || hits[2]==11);
        if (unary) ok=ok && hits[(gpuUnary || fused || (automatic && op==18))?0:2]==11;
        errors+=!ok;
        printf("mode=%s op=%s backend=%s source=%s max_abs_err=%.9g p50_us=%.3f "
               "hits=%llu/%llu/%llu gpu_dispatches=%llu htp_dispatches=%llu fallback_dispatches=%llu ok=%d\n",
               mode,t.name.UTF8String,backend,counts ? "per_op" : "legacy_gpu_inferred",worst,us[4],
               hits[0],hits[1],hits[2],total[0],total[1],total[2],ok);
    }
    printf("p9 mode=%s total_errors=%d\n",mode,errors);
    return errors!=0;
}

int main(int argc,char **argv) {
    @autoreleasepool {
        setbuf(stdout,nullptr);
        REQUIRE(argc==3);
        void *dl=nullptr;
        auto dev=create_device(argv[1],&dl);
        REQUIRE(dev && dl);
        Dl_info info{};
        struct stat expected{},actual{};
        auto imp=class_getMethodImplementation(object_getClass(dev),@selector(newCommandQueue));
        REQUIRE(imp && dladdr((const void *)imp,&info) && info.dli_fname);
        REQUIRE(!stat(argv[1],&expected) && !stat(info.dli_fname,&actual));
        REQUIRE(expected.st_dev==actual.st_dev && expected.st_ino==actual.st_ino);
        return run(dev,dl,argv[2]);
    }
}
