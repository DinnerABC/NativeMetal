// Host-only mock libcdsprpc.dylib for testing Metal 4 FP16 ML prewarm,
// packed K-major HMX method 10 dispatch, and RPC error -> CPU fallback on Mac.
// Compile: xcrun clang -O2 -shared -fPIC mock_cdsprpc.c -o libmock_cdsprpc.dylib

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

typedef struct {
    uint32_t op;
    uint32_t x, w, y;
    uint32_t m, n, k;
    uint32_t ih, iw, r, s, t, p;
    float a;
} MockHtpOp;

typedef struct {
    void *pv;
    size_t nLen;
} MockRemoteBuf;

typedef union {
    MockRemoteBuf buf;
    uint64_t h;
} MockRemoteArg;

static uint64_t g_open_calls = 0;
static uint64_t g_close_calls = 0;
static uint64_t g_method10_calls = 0;
static uint64_t g_method3_calls = 0;
static uint64_t g_prewarm_calls = 0;
static uint64_t g_injected_errors = 0;

static float f16_to_f32(uint16_t bits) {
    __fp16 h;
    memcpy(&h, &bits, sizeof(h));
    return (float)h;
}

static uint16_t f32_to_f16(float f) {
    __fp16 h = (__fp16)f;
    uint16_t bits;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

int remote_session_control(uint32_t req, void *data, uint32_t datalen) {
    (void)req; (void)data; (void)datalen;
    return 0;
}

int remote_handle64_open(const char *name, uint64_t *ph) {
    (void)name;
    if (!ph) return -1;
    g_open_calls++;
    *ph = 0x1000u + g_open_calls;
    return 0;
}

int remote_handle64_close(uint64_t h) {
    (void)h;
    g_close_calls++;
    return 0;
}

void *rpcmem_alloc(int heapid, uint32_t flags, int size) {
    (void)heapid; (void)flags;
    if (size <= 0) return NULL;
    void *p = NULL;
    if (posix_memalign(&p, 4096, (size_t)size) != 0) return NULL;
    memset(p, 0, (size_t)size);
    return p;
}

void rpcmem_free(void *po) {
    free(po);
}

void rpcmem_deinit(void) {}

// Unpack interleaved row-pair 32-col HMX tile layout (matches HmxPacked.h nm_hmx_pack)
// and compute A[M,K] * B[K,N] in FP32 accumulation -> FP16.
static void run_packed_mm16(const uint16_t *A, const uint16_t *Wpacked, uint16_t *Y,
                            uint32_t M, uint32_t N, uint32_t K) {
    for (uint32_t m = 0; m < M; ++m) {
        const uint16_t *aRow = A + (size_t)m * K;
        uint16_t *yRow = Y + (size_t)m * N;
        for (uint32_t col = 0; col < N; col += 32u) {
            float acc[32] = {0};
            for (uint32_t row = 0; row < K; row += 2u) {
                const float a0 = f16_to_f32(aRow[row]);
                const float a1 = f16_to_f32(aRow[row + 1u]);
                const uint16_t *p = Wpacked + (size_t)col * K + (size_t)row * 32u;
                for (uint32_t j = 0; j < 32u; ++j) {
                    acc[j] += a0 * f16_to_f32(p[2u * j]) + a1 * f16_to_f32(p[2u * j + 1u]);
                }
            }
            for (uint32_t j = 0; j < 32u; ++j) {
                yRow[col + j] = f32_to_f16(acc[j]);
            }
        }
    }
}

int remote_handle64_invoke(uint64_t h, uint32_t sc, MockRemoteArg *pra) {
    (void)h;
    if (!pra) return -1;
    if (sc == 0x02000100u) {
        // get_caps: ABI=1, arch=73, hvx=128, workers=4, ..., max_ops=64
        uint32_t *caps = (uint32_t *)pra[0].buf.pv;
        memset(caps, 0, pra[0].buf.nLen);
        caps[0] = 1u;
        caps[1] = 73u;
        caps[2] = 128u;
        caps[3] = 4u;
        caps[7] = 64u;
        return 0;
    }
    if (sc == 0x05000100u) {
        // get_features: bit 32 (packed HMX method 10) + bit 16 (4-worker panels)
        uint32_t *feat = (uint32_t *)pra[0].buf.pv;
        *feat = 48u;
        return 0;
    }
    if (sc == 0x0a030100u) {
        // Method 10: packed HMX MM16
        const MockHtpOp *op = (const MockHtpOp *)pra[0].buf.pv;
        const char *failEnv = getenv("MOCK_CDSPRPC_FAIL_AFTER");
        if (failEnv && failEnv[0] != '\0') {
            uint64_t limit = strtoull(failEnv, NULL, 10);
            if (g_method10_calls >= limit) {
                g_injected_errors++;
                return -5;
            }
        }
        g_method10_calls++;
        if (op->m == 32u && op->n == 64u && op->k == 64u) {
            // Check if all-zero prewarm call
            const uint16_t *xp = (const uint16_t *)pra[1].buf.pv;
            int allZero = 1;
            for (size_t i = 0; i < 64 && allZero; ++i) if (xp[i] != 0) allZero = 0;
            if (allZero) g_prewarm_calls++;
        }
        run_packed_mm16((const uint16_t *)pra[1].buf.pv,
                        (const uint16_t *)pra[2].buf.pv,
                        (uint16_t *)pra[3].buf.pv,
                        op->m, op->n, op->k);
        return 0;
    }
    if (sc == 0x03030100u) {
        // Method 3: unpacked HTP op (B is transposed [N, K])
        const MockHtpOp *op = (const MockHtpOp *)pra[0].buf.pv;
        g_method3_calls++;
        if (op->op == 1u) {
            const uint16_t *A = (const uint16_t *)pra[1].buf.pv;
            const uint16_t *Bt = (const uint16_t *)pra[2].buf.pv;
            uint16_t *Y = (uint16_t *)pra[3].buf.pv;
            for (uint32_t m = 0; m < op->m; ++m) {
                for (uint32_t n = 0; n < op->n; ++n) {
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < op->k; ++k) {
                        acc += f16_to_f32(A[(size_t)m * op->k + k]) *
                               f16_to_f32(Bt[(size_t)n * op->k + k]);
                    }
                    Y[(size_t)m * op->n + n] = f32_to_f16(acc);
                }
            }
            return 0;
        }
        return -2;
    }
    return -1;
}

void mock_cdsprpc_get_counts(uint64_t *opens, uint64_t *closes,
                             uint64_t *m10, uint64_t *m3,
                             uint64_t *prewarms, uint64_t *errs) {
    if (opens) *opens = g_open_calls;
    if (closes) *closes = g_close_calls;
    if (m10) *m10 = g_method10_calls;
    if (m3) *m3 = g_method3_calls;
    if (prewarms) *prewarms = g_prewarm_calls;
    if (errs) *errs = g_injected_errors;
}
