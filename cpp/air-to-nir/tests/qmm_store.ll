; Test-only dense FP32 output for one 64x64 tile, not the MPSGraph stitch graph.
target triple = "air64_v29-apple-macosx27.3.0"
define void @test_store_f(ptr %io, ptr addrspace(2) %params, <4 x i32> %coord, i32 %index, float %value) {
 %arr = load ptr addrspace(8), ptr %io
 %slot = getelementptr ptr addrspace(1), ptr addrspace(8) %arr, i32 3
 %dst = load ptr addrspace(1), ptr addrspace(8) %slot
 %x = extractelement <4 x i32> %coord, i32 0
 %y = extractelement <4 x i32> %coord, i32 1
 %r = mul i32 %y, 64
 %offset = add i32 %r, %x
 %p = getelementptr float, ptr addrspace(1) %dst, i32 %offset
 store float %value, ptr addrspace(1) %p, align 4
 ret void
}
define void @test_store_4xf(ptr %io, ptr addrspace(2) %params, <4 x i32> %coord, i32 %index, <4 x float> %value) {
 %arr = load ptr addrspace(8), ptr %io
 %slot = getelementptr ptr addrspace(1), ptr addrspace(8) %arr, i32 3
 %dst = load ptr addrspace(1), ptr addrspace(8) %slot
 %x = extractelement <4 x i32> %coord, i32 0
 %y = extractelement <4 x i32> %coord, i32 1
 %r = mul i32 %y, 64
 %offset = add i32 %r, %x
 %p = getelementptr float, ptr addrspace(1) %dst, i32 %offset
 store <4 x float> %value, ptr addrspace(1) %p, align 4
 ret void
}
