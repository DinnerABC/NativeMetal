// SoftRayTracing.h
// GPU-buffer-ready flat BVH2 builder and two-level (TLAS/BLAS) software ray
// traversal & intersection prototype targeting Apple 44 (instanced triangles),
// Apple 47 (instance & primitive motion blur), and Apple 48 (curves + IFT).
//
// All serialized structures are POD and 16-byte aligned so the exact same
// buffer layout can be read directly by future Adreno 740 NIR/IR3 traversal.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <vector>

namespace nm::rt {

struct Vec3 {
    float x = 0.f, y = 0.f, z = 0.f;
    Vec3() = default;
    Vec3(float a, float b, float c) : x(a), y(b), z(c) {}
    float operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
    float &operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }
    Vec3 operator+(const Vec3 &o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3 &o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
};

static inline float dot(const Vec3 &a, const Vec3 &b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
static inline Vec3 cross(const Vec3 &a, const Vec3 &b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static inline Vec3 lerp(const Vec3 &a, const Vec3 &b, float t) {
    return a + (b - a) * t;
}

// Column-major 4x3 affine matrix matching MTLPackedFloat4x3:
// col[0..2] = linear 3x3 basis, col[3] = translation.
struct alignas(16) Mat4x3 {
    float col[4][3] = {
        {1.f, 0.f, 0.f},
        {0.f, 1.f, 0.f},
        {0.f, 0.f, 1.f},
        {0.f, 0.f, 0.f},
    };
};

static inline Vec3 xform_point(const Mat4x3 &m, const Vec3 &p) {
    return {
        m.col[0][0] * p.x + m.col[1][0] * p.y + m.col[2][0] * p.z + m.col[3][0],
        m.col[0][1] * p.x + m.col[1][1] * p.y + m.col[2][1] * p.z + m.col[3][1],
        m.col[0][2] * p.x + m.col[1][2] * p.y + m.col[2][2] * p.z + m.col[3][2],
    };
}

static inline Vec3 xform_dir(const Mat4x3 &m, const Vec3 &d) {
    return {
        m.col[0][0] * d.x + m.col[1][0] * d.y + m.col[2][0] * d.z,
        m.col[0][1] * d.x + m.col[1][1] * d.y + m.col[2][1] * d.z,
        m.col[0][2] * d.x + m.col[1][2] * d.y + m.col[2][2] * d.z,
    };
}

static inline Mat4x3 lerp_mat4x3(const Mat4x3 &a, const Mat4x3 &b, float t) {
    Mat4x3 r{};
    for (int c = 0; c < 4; ++c)
        for (int i = 0; i < 3; ++i)
            r.col[c][i] = a.col[c][i] + (b.col[c][i] - a.col[c][i]) * t;
    return r;
}

static inline bool invert_mat4x3(const Mat4x3 &m, Mat4x3 &out) {
    // 3x3 matrix A where A(row, col) = m.col[col][row]
    const float a00 = m.col[0][0], a01 = m.col[1][0], a02 = m.col[2][0];
    const float a10 = m.col[0][1], a11 = m.col[1][1], a12 = m.col[2][1];
    const float a20 = m.col[0][2], a21 = m.col[1][2], a22 = m.col[2][2];

    const float c00 = a11 * a22 - a12 * a21;
    const float c01 = a12 * a20 - a10 * a22;
    const float c02 = a10 * a21 - a11 * a20;
    const float det = a00 * c00 + a01 * c01 + a02 * c02;
    if (fabsf(det) < 1e-12f) return false;
    const float invDet = 1.f / det;

    // Inverse 3x3 stored column-major: inv.col[col][row] = cofactor(col, row) / det
    out.col[0][0] = c00 * invDet;
    out.col[0][1] = c01 * invDet;
    out.col[0][2] = c02 * invDet;

    out.col[1][0] = (a02 * a21 - a01 * a22) * invDet;
    out.col[1][1] = (a00 * a22 - a02 * a20) * invDet;
    out.col[1][2] = (a01 * a20 - a00 * a21) * invDet;

    out.col[2][0] = (a01 * a12 - a02 * a11) * invDet;
    out.col[2][1] = (a02 * a10 - a00 * a12) * invDet;
    out.col[2][2] = (a00 * a11 - a01 * a10) * invDet;

    const Vec3 t{m.col[3][0], m.col[3][1], m.col[3][2]};
    const Vec3 it = xform_dir(out, t) * -1.f;
    out.col[3][0] = it.x;
    out.col[3][1] = it.y;
    out.col[3][2] = it.z;
    return true;
}

struct Aabb {
    Vec3 lo{std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::infinity()};
    Vec3 hi{-std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity()};

    void expand(const Vec3 &p) {
        lo.x = std::min(lo.x, p.x); lo.y = std::min(lo.y, p.y); lo.z = std::min(lo.z, p.z);
        hi.x = std::max(hi.x, p.x); hi.y = std::max(hi.y, p.y); hi.z = std::max(hi.z, p.z);
    }
    void expand(const Aabb &b) {
        expand(b.lo);
        expand(b.hi);
    }
    void pad(float r) {
        lo.x -= r; lo.y -= r; lo.z -= r;
        hi.x += r; hi.y += r; hi.z += r;
    }
    Vec3 centroid() const { return (lo + hi) * 0.5f; }
    float surface_area() const {
        const Vec3 e = hi - lo;
        if (e.x < 0.f || e.y < 0.f || e.z < 0.f) return 0.f;
        return 2.f * (e.x * e.y + e.y * e.z + e.z * e.x);
    }
};

static inline Aabb transform_aabb(const Mat4x3 &m, const Aabb &b) {
    Aabb out;
    for (int i = 0; i < 8; ++i) {
        Vec3 c{(i & 1) ? b.hi.x : b.lo.x,
               (i & 2) ? b.hi.y : b.lo.y,
               (i & 4) ? b.hi.z : b.lo.z};
        out.expand(xform_point(m, c));
    }
    return out;
}

// 32-byte flat BVH2 node (GPU-friendly: 2 float4 loads per node).
// If primCount > 0, leaf covering [leftOrFirst, leftOrFirst + primCount).
// If primCount == 0, internal node with children leftOrFirst and leftOrFirst + 1.
struct alignas(16) BvhNode {
    float minX, minY, minZ;
    uint32_t leftOrFirst;
    float maxX, maxY, maxZ;
    uint32_t primCount;
};
static_assert(sizeof(BvhNode) == 32, "BvhNode must be 32 bytes");

enum class PrimKind : uint32_t {
    Triangle = 0,
    MotionTriangle = 1,
    Curve = 2,
};

enum class CurveBasis : uint32_t {
    BSpline = 0,
    CatmullRom = 1,
    Linear = 2,
    Bezier = 3,
};

enum class MotionBorderMode : uint32_t {
    Clamp = 0,
    Vanish = 1,
};

struct alignas(16) TriPrim {
    Vec3 v0; uint32_t geomIndex = 0;
    Vec3 v1; uint32_t primIndex = 0;
    Vec3 v2; uint32_t opaque = 1;
};

// Motion triangle: stores keyframe range in Blas::motionVerts (each keyframe = 3 Vec3s).
struct alignas(16) MotionTriPrim {
    uint32_t firstKeyframeOffset = 0; // index into motionVerts (in units of 3 Vec3s)
    uint32_t keyframeCount = 1;
    uint32_t geomIndex = 0;
    uint32_t primIndex = 0;
    float motionStartTime = 0.f;
    float motionEndTime = 1.f;
    uint32_t startBorderMode = 0; // MotionBorderMode
    uint32_t endBorderMode = 0;
};

// Curve segment: 2..4 control points + radii, basis type.
struct alignas(16) CurvePrim {
    Vec3 cp[4];
    float rad[4] = {0.f, 0.f, 0.f, 0.f};
    uint32_t cpCount = 4;
    uint32_t basis = static_cast<uint32_t>(CurveBasis::CatmullRom);
    uint32_t geomIndex = 0;
    uint32_t primIndex = 0;
    uint32_t opaque = 1;
    uint32_t pad[3] = {0, 0, 0};
};

struct Blas {
    PrimKind kind = PrimKind::Triangle;
    std::vector<BvhNode> nodes;
    std::vector<uint32_t> primIndices;
    std::vector<TriPrim> triangles;
    std::vector<MotionTriPrim> motionTriangles;
    std::vector<Vec3> motionVerts; // 3 Vec3 per keyframe
    std::vector<CurvePrim> curves;
    Aabb rootBounds;
};

struct alignas(16) InstanceEntry {
    uint32_t blasIndex = 0;
    uint32_t instanceId = 0;
    uint32_t mask = 0xFFu;
    uint32_t iftOffset = 0;
    uint32_t options = 0; // bit 0: disable triangle culling, bit 2: opaque, bit 3: non-opaque
    uint32_t firstTransform = 0;
    uint32_t transformCount = 1;
    uint32_t startBorderMode = 0;
    uint32_t endBorderMode = 0;
    float motionStartTime = 0.f;
    float motionEndTime = 1.f;
    uint32_t pad = 0;
};

struct Tlas {
    std::vector<BvhNode> nodes;
    std::vector<uint32_t> instanceOrder;
    std::vector<InstanceEntry> instances;
    std::vector<Mat4x3> transforms;
    std::vector<const Blas *> blasList;
    Aabb rootBounds;
};

struct Ray {
    Vec3 origin;
    Vec3 dir;
    float tmin = 0.f;
    float tmax = std::numeric_limits<float>::infinity();
    float time = 0.f;
    uint32_t mask = 0xFFu;
    bool acceptAnyHit = false;
};

enum class HitType : uint32_t {
    None = 0,
    Triangle = 1,
    Curve = 2,
};

struct Hit {
    HitType type = HitType::None;
    float distance = std::numeric_limits<float>::infinity();
    float u = 0.f; // triangle barycentric u OR curve parameter t in [0, 1]
    float v = 0.f; // triangle barycentric v
    uint32_t instanceId = 0;
    uint32_t geometryId = 0;
    uint32_t primitiveId = 0;
    uint32_t iftOffset = 0;
    bool frontFacing = true;
};

// Optional custom intersection filter callback (models [[intersection]] in Apple 48).
using IftCallback = std::function<bool(const Hit &)>;

// ---------------------------------------------------------------------------
// Shared SAH-binned BVH2 builder
// ---------------------------------------------------------------------------
static inline void build_bvh2(const std::vector<Aabb> &primBounds,
                              std::vector<BvhNode> &nodes,
                              std::vector<uint32_t> &order,
                              Aabb &outRootBounds, uint32_t leafLimit=2u) {
    nodes.clear();
    order.resize(primBounds.size());
    std::iota(order.begin(), order.end(), 0u);
    outRootBounds = Aabb{};
    if (primBounds.empty()) return;

    nodes.reserve(primBounds.size() * 2u);
    nodes.push_back(BvhNode{});

    auto buildNode = [&](auto &&self, uint32_t nodeIdx, uint32_t start, uint32_t count) -> void {
        Aabb box;
        Aabb centBox;
        for (uint32_t i = 0; i < count; ++i) {
            const Aabb &b = primBounds[order[start + i]];
            box.expand(b);
            centBox.expand(b.centroid());
        }
        nodes[nodeIdx].minX = box.lo.x; nodes[nodeIdx].minY = box.lo.y; nodes[nodeIdx].minZ = box.lo.z;
        nodes[nodeIdx].maxX = box.hi.x; nodes[nodeIdx].maxY = box.hi.y; nodes[nodeIdx].maxZ = box.hi.z;

        if (count <= leafLimit) {
            nodes[nodeIdx].leftOrFirst = start;
            nodes[nodeIdx].primCount = count;
            return;
        }

        // Binned SAH across all 3 axes (8 bins)
        constexpr int kBins = 8;
        int bestAxis = -1;
        int bestSplit = -1;
        float bestCost = static_cast<float>(count) * box.surface_area();

        for (int axis = 0; axis < 3; ++axis) {
            const float cmin = centBox.lo[axis];
            const float cmax = centBox.hi[axis];
            if (cmax - cmin < 1e-6f) continue;

            struct Bin { Aabb b; uint32_t n = 0; };
            Bin bins[kBins];
            const float scale = static_cast<float>(kBins) / (cmax - cmin);
            for (uint32_t i = 0; i < count; ++i) {
                const Aabb &pb = primBounds[order[start + i]];
                int bIdx = static_cast<int>((pb.centroid()[axis] - cmin) * scale);
                bIdx = std::clamp(bIdx, 0, kBins - 1);
                bins[bIdx].b.expand(pb);
                bins[bIdx].n++;
            }
            Aabb leftBox[kBins - 1], rightBox[kBins - 1];
            uint32_t leftN[kBins - 1], rightN[kBins - 1];
            Aabb lb, rb; uint32_t ln = 0, rn = 0;
            for (int i = 0; i < kBins - 1; ++i) {
                lb.expand(bins[i].b); ln += bins[i].n;
                leftBox[i] = lb; leftN[i] = ln;
                const int j = kBins - 1 - i;
                rb.expand(bins[j].b); rn += bins[j].n;
                rightBox[j - 1] = rb; rightN[j - 1] = rn;
            }
            for (int i = 0; i < kBins - 1; ++i) {
                if (leftN[i] == 0u || rightN[i] == 0u) continue;
                const float cost = 0.5f * box.surface_area() +
                    leftBox[i].surface_area() * static_cast<float>(leftN[i]) +
                    rightBox[i].surface_area() * static_cast<float>(rightN[i]);
                if (cost < bestCost) {
                    bestCost = cost;
                    bestAxis = axis;
                    bestSplit = i;
                }
            }
        }

        uint32_t mid = start + count / 2u;
        if (bestAxis >= 0) {
            const float cmin = centBox.lo[bestAxis];
            const float cmax = centBox.hi[bestAxis];
            const float splitVal = cmin + (cmax - cmin) * (static_cast<float>(bestSplit + 1) / static_cast<float>(kBins));
            auto it = std::partition(order.begin() + start, order.begin() + start + count,
                [&](uint32_t idx) { return primBounds[idx].centroid()[bestAxis] < splitVal; });
            mid = static_cast<uint32_t>(it - order.begin());
            if (mid == start || mid == start + count) mid = start + count / 2u;
        } else if (count <= 4u) {
            nodes[nodeIdx].leftOrFirst = start;
            nodes[nodeIdx].primCount = count;
            return;
        }

        const uint32_t leftIdx = static_cast<uint32_t>(nodes.size());
        nodes.push_back(BvhNode{});
        self(self, leftIdx, start, mid - start);
        const uint32_t rightIdx = static_cast<uint32_t>(nodes.size());
        nodes.push_back(BvhNode{});
        self(self, rightIdx, mid, start + count - mid);
        nodes[nodeIdx].leftOrFirst = static_cast<uint32_t>(nodes.size()); // DFS pre-order miss skip
        nodes[nodeIdx].primCount = 0u;
    };

    buildNode(buildNode, 0u, 0u, static_cast<uint32_t>(primBounds.size()));
    outRootBounds.lo = {nodes[0].minX, nodes[0].minY, nodes[0].minZ};
    outRootBounds.hi = {nodes[0].maxX, nodes[0].maxY, nodes[0].maxZ};
}

// ---------------------------------------------------------------------------
// Curve basis evaluation (Catmull-Rom, Bezier, B-Spline, Linear)
// ---------------------------------------------------------------------------
static inline void eval_curve(const CurvePrim &c, float t, Vec3 &pos, float &rad) {
    const float u = std::clamp(t, 0.f, 1.f);
    const auto basis = static_cast<CurveBasis>(c.basis);
    if (basis == CurveBasis::Linear || c.cpCount <= 2u) {
        pos = lerp(c.cp[0], c.cp[1], u);
        rad = c.rad[0] + (c.rad[1] - c.rad[0]) * u;
        return;
    }
    const float u2 = u * u, u3 = u2 * u;
    float w[4] = {0, 0, 0, 0};
    if (basis == CurveBasis::CatmullRom) {
        // Uniform Catmull-Rom (Metal MTLCurveBasisCatmullRom)
        w[0] = 0.5f * (-u3 + 2.f * u2 - u);
        w[1] = 0.5f * (3.f * u3 - 5.f * u2 + 2.f);
        w[2] = 0.5f * (-3.f * u3 + 4.f * u2 + u);
        w[3] = 0.5f * (u3 - u2);
    } else if (basis == CurveBasis::Bezier) {
        const float om = 1.f - u;
        w[0] = om * om * om;
        w[1] = 3.f * om * om * u;
        w[2] = 3.f * om * u2;
        w[3] = u3;
    } else {
        // Cubic uniform B-Spline (Metal MTLCurveBasisBSpline)
        const float om = 1.f - u;
        w[0] = (om * om * om) / 6.f;
        w[1] = (3.f * u3 - 6.f * u2 + 4.f) / 6.f;
        w[2] = (-3.f * u3 + 3.f * u2 + 3.f * u + 1.f) / 6.f;
        w[3] = u3 / 6.f;
    }
    pos = c.cp[0] * w[0] + c.cp[1] * w[1] + c.cp[2] * w[2] + c.cp[3] * w[3];
    rad = c.rad[0] * w[0] + c.rad[1] * w[1] + c.rad[2] * w[2] + c.rad[3] * w[3];
}

// ---------------------------------------------------------------------------
// BLAS & TLAS builders
// ---------------------------------------------------------------------------
// build_bvh2 stores DFS preorder with an exclusive subtree end in each
// interior node. Its right child follows the entire left subtree.
static inline bool refit_triangle_blas(Blas &blas) {
    if (blas.nodes.empty() || blas.primIndices.size() != blas.triangles.size()) return false;
    for (size_t i = blas.nodes.size(); i-- > 0;) {
        auto &n = blas.nodes[i];
        Aabb box;
        if (n.primCount) {
            for (uint32_t j = 0; j < n.primCount; ++j) {
                const auto &t = blas.triangles[blas.primIndices[n.leftOrFirst + j]];
                box.expand(t.v0);
                box.expand(t.v1);
                box.expand(t.v2);
            }
        } else {
            const auto &left = blas.nodes[i + 1];
            const auto &right = blas.nodes[left.primCount ? i + 2 : left.leftOrFirst];
            for (auto child : {&left, &right}) {
                box.expand(Vec3{child->minX, child->minY, child->minZ});
                box.expand(Vec3{child->maxX, child->maxY, child->maxZ});
            }
        }
        n.minX = box.lo.x; n.minY = box.lo.y; n.minZ = box.lo.z;
        n.maxX = box.hi.x; n.maxY = box.hi.y; n.maxZ = box.hi.z;
        if (!i) blas.rootBounds = box;
    }
    return true;
}

static inline void build_triangle_blas(Blas &blas, bool hardware=false) {
    blas.kind = PrimKind::Triangle;
    std::vector<Aabb> bounds(blas.triangles.size());
    for (size_t i = 0; i < blas.triangles.size(); ++i) {
        bounds[i].expand(blas.triangles[i].v0);
        bounds[i].expand(blas.triangles[i].v1);
        bounds[i].expand(blas.triangles[i].v2);
    }
    build_bvh2(bounds, blas.nodes, blas.primIndices, blas.rootBounds, hardware ? 4u : 2u);
}

static inline void build_motion_triangle_blas(Blas &blas) {
    blas.kind = PrimKind::MotionTriangle;
    std::vector<Aabb> bounds(blas.motionTriangles.size());
    for (size_t i = 0; i < blas.motionTriangles.size(); ++i) {
        const auto &mt = blas.motionTriangles[i];
        for (uint32_t k = 0; k < mt.keyframeCount; ++k) {
            const size_t base = (size_t)(mt.firstKeyframeOffset + k) * 3u;
            bounds[i].expand(blas.motionVerts[base + 0]);
            bounds[i].expand(blas.motionVerts[base + 1]);
            bounds[i].expand(blas.motionVerts[base + 2]);
        }
    }
    build_bvh2(bounds, blas.nodes, blas.primIndices, blas.rootBounds);
}

static inline void build_curve_blas(Blas &blas) {
    blas.kind = PrimKind::Curve;
    std::vector<Aabb> bounds(blas.curves.size());
    for (size_t i = 0; i < blas.curves.size(); ++i) {
        const auto &c = blas.curves[i];
        // Sample curve + endpoints conservatively with max radius padding
        float maxR = 0.f;
        for (uint32_t j = 0; j < c.cpCount; ++j) maxR = std::max(maxR, fabsf(c.rad[j]));
        for (int s = 0; s <= 8; ++s) {
            Vec3 p; float r = 0.f;
            eval_curve(c, static_cast<float>(s) / 8.f, p, r);
            bounds[i].expand(p);
            maxR = std::max(maxR, fabsf(r));
        }
        bounds[i].pad(maxR + 1e-4f);
    }
    build_bvh2(bounds, blas.nodes, blas.primIndices, blas.rootBounds);
}

static inline void build_tlas(Tlas &tlas) {
    std::vector<Aabb> bounds(tlas.instances.size());
    for (size_t i = 0; i < tlas.instances.size(); ++i) {
        const auto &inst = tlas.instances[i];
        if (inst.blasIndex >= tlas.blasList.size() || !tlas.blasList[inst.blasIndex]) continue;
        const Aabb &local = tlas.blasList[inst.blasIndex]->rootBounds;
        for (uint32_t k = 0; k < inst.transformCount; ++k) {
            bounds[i].expand(transform_aabb(tlas.transforms[inst.firstTransform + k], local));
        }
    }
    build_bvh2(bounds, tlas.nodes, tlas.instanceOrder, tlas.rootBounds);
}

// ---------------------------------------------------------------------------
// Primitive intersectors & slab AABB test
// ---------------------------------------------------------------------------
static inline bool intersect_aabb(const BvhNode &n, const Vec3 &ro, const Vec3 &invDir,
                                  float tmin, float tmax, float &outT) {
    float t0 = tmin, t1 = tmax;
    const float bmin[3] = {n.minX, n.minY, n.minZ};
    const float bmax[3] = {n.maxX, n.maxY, n.maxZ};
    for (int a = 0; a < 3; ++a) {
        const float d0 = (bmin[a] - ro[a]) * invDir[a];
        const float d1 = (bmax[a] - ro[a]) * invDir[a];
        t0 = std::max(t0, std::min(d0, d1));
        t1 = std::min(t1, std::max(d0, d1));
    }
    outT = t0;
    return t1 >= t0;
}

static inline bool intersect_triangle(const Vec3 &ro, const Vec3 &rd, float tmin, float tmax,
                                      const Vec3 &v0, const Vec3 &v1, const Vec3 &v2,
                                      float &outT, float &outU, float &outV, bool &outFront) {
    const Vec3 e1 = v1 - v0;
    const Vec3 e2 = v2 - v0;
    const Vec3 pvec = cross(rd, e2);
    const float det = dot(e1, pvec);
    if (fabsf(det) < 1e-12f) return false;
    const float invDet = 1.f / det;
    const Vec3 tvec = ro - v0;
    const float u = dot(tvec, pvec) * invDet;
    if (u < 0.f || u > 1.f) return false;
    const Vec3 qvec = cross(tvec, e1);
    const float v = dot(rd, qvec) * invDet;
    if (v < 0.f || u + v > 1.f) return false;
    const float t = dot(e2, qvec) * invDet;
    if (t < tmin || t > tmax) return false;
    outT = t;
    outU = u;
    outV = v;
    outFront = (det > 0.f);
    return true;
}

// Evaluate motion time into keyframe pair + fraction; returns false if vanished.
static inline bool resolve_motion_time(float time, float startT, float endT,
                                       uint32_t startMode, uint32_t endMode,
                                       uint32_t keyframeCount,
                                       uint32_t &k0, uint32_t &k1, float &frac) {
    if (keyframeCount <= 1u) { k0 = k1 = 0u; frac = 0.f; return true; }
    if (time < startT) {
        if (startMode == static_cast<uint32_t>(MotionBorderMode::Vanish)) return false;
        k0 = k1 = 0u; frac = 0.f; return true;
    }
    if (time > endT) {
        if (endMode == static_cast<uint32_t>(MotionBorderMode::Vanish)) return false;
        k0 = k1 = keyframeCount - 1u; frac = 0.f; return true;
    }
    const float span = std::max(endT - startT, 1e-8f);
    const float u = std::clamp((time - startT) / span, 0.f, 1.f) * static_cast<float>(keyframeCount - 1u);
    k0 = std::min<uint32_t>(static_cast<uint32_t>(u), keyframeCount - 1u);
    k1 = std::min<uint32_t>(k0 + 1u, keyframeCount - 1u);
    frac = u - static_cast<float>(k0);
    return true;
}

// Intersect ray with a linear tapered capsule (p0, r0) -> (p1, r1).
static inline bool intersect_capsule_segment(const Vec3 &ro, const Vec3 &rd, float tmin, float tmax,
                                             const Vec3 &p0, float r0, const Vec3 &p1, float r1,
                                             float &outT, float &outS) {
    const Vec3 ba = p1 - p0;
    const Vec3 oa = ro - p0;
    const float baba = dot(ba, ba);
    const float rdLen2 = dot(rd, rd);
    if (rdLen2 < 1e-12f) return false;
    // Approximate tapered capsule as closest-approach ray-segment distance test
    // refined with analytic quadratic for constant-avg-radius cylinder + end spheres.
    const float bard = dot(ba, rd);
    const float baoa = dot(ba, oa);
    const float rdoa = dot(rd, oa);
    const float oaoa = dot(oa, oa);
    const float rAvg = 0.5f * (r0 + r1);

    // Cylinder body (exact when r0 == r1; closely refined along s for tapered)
    const float a = baba * rdLen2 - bard * bard;
    const float b = baba * rdoa - baoa * bard;
    const float c = baba * oaoa - baoa * baoa - rAvg * rAvg * baba;
    float bestT = tmax;
    float bestS = 0.f;
    bool hit = false;

    if (a > 1e-12f) {
        const float h = b * b - a * c;
        if (h >= 0.f) {
            const float t = (-b - sqrtf(h)) / a;
            if (t >= tmin && t < bestT) {
                const float y = baoa + t * bard;
                if (y >= 0.f && y <= baba && baba > 1e-12f) {
                    const float s = y / baba;
                    const float rLocal = r0 + (r1 - r0) * s;
                    const Vec3 ptOnRay = ro + rd * t;
                    const Vec3 ptOnSeg = p0 + ba * s;
                    const Vec3 diff = ptOnRay - ptOnSeg;
                    if (dot(diff, diff) <= (rLocal + 1e-3f) * (rLocal + 1e-3f)) {
                        bestT = t;
                        bestS = s;
                        hit = true;
                    }
                }
            }
        }
    }
    // End-cap spheres
    auto testSphere = [&](const Vec3 &center, float rad, float sVal) {
        const Vec3 oc = ro - center;
        const float sb = dot(oc, rd);
        const float sc = dot(oc, oc) - rad * rad;
        const float disc = sb * sb - rdLen2 * sc;
        if (disc < 0.f) return;
        const float t = (-sb - sqrtf(disc)) / rdLen2;
        if (t >= tmin && t < bestT) {
            bestT = t;
            bestS = sVal;
            hit = true;
        }
    };
    testSphere(p0, r0, 0.f);
    testSphere(p1, r1, 1.f);

    if (hit) { outT = bestT; outS = bestS; }
    return hit;
}

static inline bool intersect_curve(const Vec3 &ro, const Vec3 &rd, float tmin, float tmax,
                                   const CurvePrim &c, float &outT, float &outParam) {
    constexpr int kSubdivs = 16;
    Vec3 prevP; float prevR = 0.f;
    eval_curve(c, 0.f, prevP, prevR);
    float bestT = tmax;
    float bestParam = 0.f;
    bool anyHit = false;
    for (int i = 1; i <= kSubdivs; ++i) {
        const float u0 = static_cast<float>(i - 1) / static_cast<float>(kSubdivs);
        const float u1 = static_cast<float>(i) / static_cast<float>(kSubdivs);
        Vec3 curP; float curR = 0.f;
        eval_curve(c, u1, curP, curR);
        float segT = 0.f, segS = 0.f;
        if (intersect_capsule_segment(ro, rd, tmin, bestT, prevP, prevR, curP, curR, segT, segS)) {
            bestT = segT;
            bestParam = u0 + (u1 - u0) * segS;
            anyHit = true;
        }
        prevP = curP;
        prevR = curR;
    }
    if (anyHit) { outT = bestT; outParam = bestParam; }
    return anyHit;
}

// ---------------------------------------------------------------------------
// BLAS & TLAS traversal
// ---------------------------------------------------------------------------
static inline void traverse_blas(const Blas &blas, const Vec3 &ro, const Vec3 &rd,
                                 float tmin, float time, uint32_t instanceId, uint32_t iftOffset,
                                 bool acceptAnyHit, const IftCallback &ift, Hit &best) {
    if (blas.nodes.empty()) return;
    const Vec3 invDir{
        fabsf(rd.x) > 1e-12f ? 1.f / rd.x : 1e12f,
        fabsf(rd.y) > 1e-12f ? 1.f / rd.y : 1e12f,
        fabsf(rd.z) > 1e-12f ? 1.f / rd.z : 1e12f,
    };

    const uint32_t nodeCount = static_cast<uint32_t>(blas.nodes.size());
    uint32_t idx = 0u;
    while (idx < nodeCount) {
        const BvhNode &node = blas.nodes[idx];
        float boxT = 0.f;
        if (!intersect_aabb(node, ro, invDir, tmin, best.distance, boxT)) {
            idx = (node.primCount > 0u) ? (idx + 1u) : node.leftOrFirst;
            continue;
        }
        if (node.primCount > 0u) {
            for (uint32_t i = 0; i < node.primCount; ++i) {
                const uint32_t pid = blas.primIndices[node.leftOrFirst + i];
                Hit cand{};
                bool hit = false;
                if (blas.kind == PrimKind::Triangle) {
                    const auto &tri = blas.triangles[pid];
                    float t, u, v; bool front;
                    if (intersect_triangle(ro, rd, tmin, best.distance, tri.v0, tri.v1, tri.v2, t, u, v, front)) {
                        cand.type = HitType::Triangle;
                        cand.distance = t; cand.u = u; cand.v = v;
                        cand.frontFacing = front;
                        cand.instanceId = instanceId;
                        cand.geometryId = tri.geomIndex;
                        cand.primitiveId = tri.primIndex;
                        cand.iftOffset = iftOffset;
                        hit = true;
                    }
                } else if (blas.kind == PrimKind::MotionTriangle) {
                    const auto &mt = blas.motionTriangles[pid];
                    uint32_t k0 = 0, k1 = 0; float frac = 0.f;
                    if (resolve_motion_time(time, mt.motionStartTime, mt.motionEndTime,
                                            mt.startBorderMode, mt.endBorderMode,
                                            mt.keyframeCount, k0, k1, frac)) {
                        const size_t b0 = (size_t)(mt.firstKeyframeOffset + k0) * 3u;
                        const size_t b1 = (size_t)(mt.firstKeyframeOffset + k1) * 3u;
                        const Vec3 v0 = lerp(blas.motionVerts[b0 + 0], blas.motionVerts[b1 + 0], frac);
                        const Vec3 v1 = lerp(blas.motionVerts[b0 + 1], blas.motionVerts[b1 + 1], frac);
                        const Vec3 v2 = lerp(blas.motionVerts[b0 + 2], blas.motionVerts[b1 + 2], frac);
                        float t, u, v; bool front;
                        if (intersect_triangle(ro, rd, tmin, best.distance, v0, v1, v2, t, u, v, front)) {
                            cand.type = HitType::Triangle;
                            cand.distance = t; cand.u = u; cand.v = v;
                            cand.frontFacing = front;
                            cand.instanceId = instanceId;
                            cand.geometryId = mt.geomIndex;
                            cand.primitiveId = mt.primIndex;
                            cand.iftOffset = iftOffset;
                            hit = true;
                        }
                    }
                } else if (blas.kind == PrimKind::Curve) {
                    const auto &cv = blas.curves[pid];
                    float t, param;
                    if (intersect_curve(ro, rd, tmin, best.distance, cv, t, param)) {
                        cand.type = HitType::Curve;
                        cand.distance = t; cand.u = param; cand.v = 0.f;
                        cand.frontFacing = true;
                        cand.instanceId = instanceId;
                        cand.geometryId = cv.geomIndex;
                        cand.primitiveId = cv.primIndex;
                        cand.iftOffset = iftOffset;
                        hit = true;
                    }
                }
                if (hit && (!ift || ift(cand))) {
                    best = cand;
                    if (acceptAnyHit) return;
                }
            }
        }
        ++idx;
    }
}

static inline Hit trace_tlas(const Tlas &tlas, const Ray &ray, const IftCallback &ift = {}) {
    Hit best{};
    best.distance = ray.tmax;
    if (tlas.nodes.empty()) return best;

    const Vec3 invDir{
        fabsf(ray.dir.x) > 1e-12f ? 1.f / ray.dir.x : 1e12f,
        fabsf(ray.dir.y) > 1e-12f ? 1.f / ray.dir.y : 1e12f,
        fabsf(ray.dir.z) > 1e-12f ? 1.f / ray.dir.z : 1e12f,
    };

    const uint32_t nodeCount = static_cast<uint32_t>(tlas.nodes.size());
    uint32_t idx = 0u;
    while (idx < nodeCount) {
        const BvhNode &node = tlas.nodes[idx];
        float boxT = 0.f;
        if (!intersect_aabb(node, ray.origin, invDir, ray.tmin, best.distance, boxT)) {
            idx = (node.primCount > 0u) ? (idx + 1u) : node.leftOrFirst;
            continue;
        }
        if (node.primCount > 0u) {
            for (uint32_t i = 0; i < node.primCount; ++i) {
                const auto &inst = tlas.instances[tlas.instanceOrder[node.leftOrFirst + i]];
                if ((inst.mask & ray.mask) == 0u) continue;
                if (inst.blasIndex >= tlas.blasList.size() || !tlas.blasList[inst.blasIndex]) continue;
                uint32_t k0 = 0, k1 = 0; float frac = 0.f;
                if (!resolve_motion_time(ray.time, inst.motionStartTime, inst.motionEndTime,
                                         inst.startBorderMode, inst.endBorderMode,
                                         inst.transformCount, k0, k1, frac))
                    continue;
                const Mat4x3 worldMat = lerp_mat4x3(tlas.transforms[inst.firstTransform + k0],
                                                    tlas.transforms[inst.firstTransform + k1], frac);
                Mat4x3 invMat{};
                if (!invert_mat4x3(worldMat, invMat)) continue;
                const Vec3 objOrigin = xform_point(invMat, ray.origin);
                const Vec3 objDir = xform_dir(invMat, ray.dir);
                traverse_blas(*tlas.blasList[inst.blasIndex], objOrigin, objDir,
                              ray.tmin, ray.time, inst.instanceId, inst.iftOffset,
                              ray.acceptAnyHit, ift, best);
                if (ray.acceptAnyHit && best.type != HitType::None) return best;
            }
        }
        ++idx;
    }
    return best;
}

// ---------------------------------------------------------------------------
// Flat GPU buffer serialization ABI (shared with air_to_nir.cpp BVH2 lowering)
// ---------------------------------------------------------------------------
// All offsets in bytes, 16-byte aligned. Primitives and instances are
// pre-reordered by primIndices / instanceOrder so leaf traversal on GPU needs
// zero indirection.

static constexpr uint32_t kGpuBlasMagic      = 0x53414C42u; // 'BLAS' (static triangles)
static constexpr uint32_t kGpuMotionTriMagic = 0x4952544Du; // 'MTRI' (motion triangles)
static constexpr uint32_t kGpuCurveMagic     = 0x56525543u; // 'CURV' (round curves)
static constexpr uint32_t kGpuTlasMagic      = 0x53414C54u; // 'TLAS'

struct alignas(16) GpuBlasHeader {
    uint32_t magic = kGpuBlasMagic;
    uint32_t nodeCount = 0;
    uint32_t triCount = 0;       // primCount (triangles, motionTriangles, or curves)
    uint32_t nodesOffset = 64u;
    uint32_t trisOffset = 64u;   // primsOffset
    uint32_t extraOffset = 64u;  // MTRI: motionVerts vec4 array offset
    uint32_t pad[10] = {0};
};
static_assert(sizeof(GpuBlasHeader) == 64, "GpuBlasHeader must be 64 bytes");

// 64 bytes = 4 x vec4 for fast shift-6 indexing on GPU.
struct alignas(16) GpuTri {
    float v0x, v0y, v0z; uint32_t geomIndex;
    float v1x, v1y, v1z; uint32_t primIndex;
    float v2x, v2y, v2z; uint32_t opaque;
    uint32_t pad[4];
};
static_assert(sizeof(GpuTri) == 64, "GpuTri must be 64 bytes");

// 32 bytes = 2 x vec4. Indexes into GpuBlasHeader::extraOffset (vec4 verts: 3 per keyframe).
struct alignas(16) GpuMotionTri {
    uint32_t firstKeyframe; // in units of 3 vec4s
    uint32_t keyframeCount;
    uint32_t geomIndex;
    uint32_t primIndex;
    float motionStartTime;
    float motionEndTime;
    uint32_t startBorderMode;
    uint32_t endBorderMode;
};
static_assert(sizeof(GpuMotionTri) == 32, "GpuMotionTri must be 32 bytes");

// 80 bytes = 5 x vec4. Each cp[k] packed as (x, y, z, radius).
struct alignas(16) GpuCurve {
    float cp0[4]; // x, y, z, r0
    float cp1[4]; // x, y, z, r1
    float cp2[4]; // x, y, z, r2
    float cp3[4]; // x, y, z, r3
    uint32_t cpCount;
    uint32_t basis;
    uint32_t geomIndex;
    uint32_t primIndex;
};
static_assert(sizeof(GpuCurve) == 80, "GpuCurve must be 80 bytes");

struct alignas(16) GpuTlasHeader {
    uint32_t magic = kGpuTlasMagic;
    uint32_t nodeCount = 0;
    uint32_t instCount = 0;
    uint32_t nodesOffset = 64u;
    uint32_t instsOffset = 64u;
    uint32_t xformsOffset = 64u; // array of GpuMotionXf (48 bytes = 3 x vec4 fwdRow0..2)
    uint32_t pad[10] = {0};
};
static_assert(sizeof(GpuTlasHeader) == 64, "GpuTlasHeader must be 64 bytes");

// 48 bytes = 3 x vec4 (object->world 3x4 affine rows).
struct alignas(16) GpuMotionXf {
    float fwdRow0[4];
    float fwdRow1[4];
    float fwdRow2[4];
};
static_assert(sizeof(GpuMotionXf) == 48, "GpuMotionXf must be 48 bytes");

// 160 bytes = 10 x vec4.
// Bytes 0..31: metadata
// Bytes 32..79: static world->object invRow0..2
// Bytes 80..127: static object->world fwdRow0..2
// Bytes 128..159: motion keyframe metadata
struct alignas(16) GpuInstance {
    uint32_t blasVaLo;
    uint32_t blasVaHi;
    uint32_t instanceId;
    uint32_t mask;
    uint32_t userId;
    uint32_t iftOffset;
    uint32_t options;
    uint32_t pad0;
    float invRow0[4];
    float invRow1[4];
    float invRow2[4];
    float fwdRow0[4];
    float fwdRow1[4];
    float fwdRow2[4];
    uint32_t firstTransform;
    uint32_t transformCount;
    uint32_t startBorderMode;
    uint32_t endBorderMode;
    float motionStartTime;
    float motionEndTime;
    uint32_t pad1[2];
};
static_assert(sizeof(GpuInstance) == 160, "GpuInstance must be 160 bytes");

// A7xx uncompressed BLAS leaf, matching the locked freedreno tu_leaf_node.
// Only the primitive intersection is hardware assisted. Traversal stays in NIR.
struct A740Leaf {
    uint32_t primitive;
    float vertices[9];
    uint32_t geometry;
    uint32_t reserved[4];
    uint32_t flags;
};
static_assert(sizeof(A740Leaf)==64 && offsetof(A740Leaf,flags)==60);
static inline void serialize_triangle_blas_gpu(const Blas &blas, std::vector<uint8_t> &out, bool hw=false) {
    const uint32_t nodeCount = static_cast<uint32_t>(blas.nodes.size());
    const uint32_t triCount = static_cast<uint32_t>(blas.primIndices.size());
    const uint32_t nodesOff = sizeof(GpuBlasHeader);
    const uint32_t end = nodesOff + nodeCount * static_cast<uint32_t>(sizeof(BvhNode));
    const uint32_t trisOff = hw ? (end+63u)&~63u : end;
    const size_t total = trisOff + static_cast<size_t>(triCount) * sizeof(GpuTri);
    out.assign(total, 0u);

    GpuBlasHeader hdr{};
    hdr.magic = hw ? 0x30343741u : kGpuBlasMagic;
    hdr.nodeCount = nodeCount;
    hdr.triCount = triCount;
    hdr.nodesOffset = nodesOff;
    hdr.trisOffset = trisOff;
    hdr.extraOffset = static_cast<uint32_t>(total);
    memcpy(out.data(), &hdr, sizeof(hdr));
    if (nodeCount > 0u) {
        memcpy(out.data() + nodesOff, blas.nodes.data(), nodeCount * sizeof(BvhNode));
    }
    auto *dstTris = reinterpret_cast<GpuTri *>(out.data() + trisOff);
    for (uint32_t i = 0; i < triCount; ++i) {
        const auto &src = blas.triangles[blas.primIndices[i]];
        if (hw) {
            A740Leaf leaf{src.primIndex,
                {src.v0.x,src.v0.y,src.v0.z,src.v1.x,src.v1.y,src.v1.z,src.v2.x,src.v2.y,src.v2.z},
                src.geomIndex, {}, (1u<<25) | (src.opaque ? 0u : 1u<<26)};
            memcpy(out.data()+trisOff+size_t(i)*64,&leaf,sizeof leaf);
            continue;
        }
        GpuTri &gt = dstTris[i];
        gt.v0x = src.v0.x; gt.v0y = src.v0.y; gt.v0z = src.v0.z; gt.geomIndex = src.geomIndex;
        gt.v1x = src.v1.x; gt.v1y = src.v1.y; gt.v1z = src.v1.z; gt.primIndex = src.primIndex;
        gt.v2x = src.v2.x; gt.v2y = src.v2.y; gt.v2z = src.v2.z; gt.opaque = src.opaque;
    }
}

static inline void serialize_motion_triangle_blas_gpu(const Blas &blas, std::vector<uint8_t> &out) {
    const uint32_t nodeCount = static_cast<uint32_t>(blas.nodes.size());
    const uint32_t triCount = static_cast<uint32_t>(blas.primIndices.size());
    const uint32_t vertCount = static_cast<uint32_t>(blas.motionVerts.size());
    const uint32_t nodesOff = sizeof(GpuBlasHeader);
    const uint32_t trisOff = nodesOff + nodeCount * static_cast<uint32_t>(sizeof(BvhNode));
    const uint32_t vertsOff = trisOff + triCount * static_cast<uint32_t>(sizeof(GpuMotionTri));
    const size_t total = vertsOff + static_cast<size_t>(vertCount) * 16u;
    out.assign(total, 0u);

    GpuBlasHeader hdr{};
    hdr.magic = kGpuMotionTriMagic;
    hdr.nodeCount = nodeCount;
    hdr.triCount = triCount;
    hdr.nodesOffset = nodesOff;
    hdr.trisOffset = trisOff;
    hdr.extraOffset = vertsOff;
    memcpy(out.data(), &hdr, sizeof(hdr));
    if (nodeCount > 0u) {
        memcpy(out.data() + nodesOff, blas.nodes.data(), nodeCount * sizeof(BvhNode));
    }
    auto *dstTris = reinterpret_cast<GpuMotionTri *>(out.data() + trisOff);
    for (uint32_t i = 0; i < triCount; ++i) {
        const auto &src = blas.motionTriangles[blas.primIndices[i]];
        GpuMotionTri &gm = dstTris[i];
        gm.firstKeyframe = src.firstKeyframeOffset;
        gm.keyframeCount = src.keyframeCount;
        gm.geomIndex = src.geomIndex;
        gm.primIndex = src.primIndex;
        gm.motionStartTime = src.motionStartTime;
        gm.motionEndTime = src.motionEndTime;
        gm.startBorderMode = src.startBorderMode;
        gm.endBorderMode = src.endBorderMode;
    }
    auto *dstVerts = reinterpret_cast<float *>(out.data() + vertsOff);
    for (uint32_t i = 0; i < vertCount; ++i) {
        dstVerts[4u * i + 0u] = blas.motionVerts[i].x;
        dstVerts[4u * i + 1u] = blas.motionVerts[i].y;
        dstVerts[4u * i + 2u] = blas.motionVerts[i].z;
        dstVerts[4u * i + 3u] = 0.f;
    }
}

static inline void serialize_curve_blas_gpu(const Blas &blas, std::vector<uint8_t> &out) {
    const uint32_t nodeCount = static_cast<uint32_t>(blas.nodes.size());
    const uint32_t curveCount = static_cast<uint32_t>(blas.primIndices.size());
    const uint32_t nodesOff = sizeof(GpuBlasHeader);
    const uint32_t curvesOff = nodesOff + nodeCount * static_cast<uint32_t>(sizeof(BvhNode));
    const size_t total = curvesOff + static_cast<size_t>(curveCount) * sizeof(GpuCurve);
    out.assign(total, 0u);

    GpuBlasHeader hdr{};
    hdr.magic = kGpuCurveMagic;
    hdr.nodeCount = nodeCount;
    hdr.triCount = curveCount;
    hdr.nodesOffset = nodesOff;
    hdr.trisOffset = curvesOff;
    hdr.extraOffset = static_cast<uint32_t>(total);
    memcpy(out.data(), &hdr, sizeof(hdr));
    if (nodeCount > 0u) {
        memcpy(out.data() + nodesOff, blas.nodes.data(), nodeCount * sizeof(BvhNode));
    }
    auto *dstCurves = reinterpret_cast<GpuCurve *>(out.data() + curvesOff);
    for (uint32_t i = 0; i < curveCount; ++i) {
        const auto &src = blas.curves[blas.primIndices[i]];
        GpuCurve &gc = dstCurves[i];
        gc.cp0[0] = src.cp[0].x; gc.cp0[1] = src.cp[0].y; gc.cp0[2] = src.cp[0].z; gc.cp0[3] = src.rad[0];
        gc.cp1[0] = src.cp[1].x; gc.cp1[1] = src.cp[1].y; gc.cp1[2] = src.cp[1].z; gc.cp1[3] = src.rad[1];
        gc.cp2[0] = src.cp[2].x; gc.cp2[1] = src.cp[2].y; gc.cp2[2] = src.cp[2].z; gc.cp2[3] = src.rad[2];
        gc.cp3[0] = src.cp[3].x; gc.cp3[1] = src.cp[3].y; gc.cp3[2] = src.cp[3].z; gc.cp3[3] = src.rad[3];
        gc.cpCount = src.cpCount;
        gc.basis = src.basis;
        gc.geomIndex = src.geomIndex;
        gc.primIndex = src.primIndex;
    }
}

static inline void serialize_tlas_gpu(const Tlas &tlas,
                                      const std::vector<uint64_t> &blasGpuVas,
                                      std::vector<uint8_t> &out) {
    const uint32_t nodeCount = static_cast<uint32_t>(tlas.nodes.size());
    const uint32_t instCount = static_cast<uint32_t>(tlas.instanceOrder.size());
    const uint32_t xfCount = static_cast<uint32_t>(tlas.transforms.size());
    const uint32_t nodesOff = sizeof(GpuTlasHeader);
    const uint32_t instsOff = nodesOff + nodeCount * static_cast<uint32_t>(sizeof(BvhNode));
    const uint32_t xfsOff = instsOff + instCount * static_cast<uint32_t>(sizeof(GpuInstance));
    const size_t total = xfsOff + static_cast<size_t>(xfCount) * sizeof(GpuMotionXf);
    out.assign(total, 0u);

    GpuTlasHeader hdr{};
    hdr.magic = kGpuTlasMagic;
    hdr.nodeCount = nodeCount;
    hdr.instCount = instCount;
    hdr.nodesOffset = nodesOff;
    hdr.instsOffset = instsOff;
    hdr.xformsOffset = xfsOff;
    memcpy(out.data(), &hdr, sizeof(hdr));
    if (nodeCount > 0u) {
        memcpy(out.data() + nodesOff, tlas.nodes.data(), nodeCount * sizeof(BvhNode));
    }
    auto *dstInsts = reinterpret_cast<GpuInstance *>(out.data() + instsOff);
    for (uint32_t i = 0; i < instCount; ++i) {
        const auto &src = tlas.instances[tlas.instanceOrder[i]];
        GpuInstance &gi = dstInsts[i];
        const uint64_t va = (src.blasIndex < blasGpuVas.size()) ? blasGpuVas[src.blasIndex] : 0ULL;
        gi.blasVaLo = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
        gi.blasVaHi = static_cast<uint32_t>(va >> 32);
        gi.instanceId = src.instanceId;
        gi.mask = src.mask;
        gi.userId = src.instanceId;
        gi.iftOffset = src.iftOffset;
        gi.options = src.options;
        gi.firstTransform = src.firstTransform;
        gi.transformCount = src.transformCount;
        gi.startBorderMode = src.startBorderMode;
        gi.endBorderMode = src.endBorderMode;
        gi.motionStartTime = src.motionStartTime;
        gi.motionEndTime = src.motionEndTime;
        if (src.firstTransform < tlas.transforms.size()) {
            const Mat4x3 &fwd = tlas.transforms[src.firstTransform];
            gi.fwdRow0[0] = fwd.col[0][0]; gi.fwdRow0[1] = fwd.col[1][0]; gi.fwdRow0[2] = fwd.col[2][0]; gi.fwdRow0[3] = fwd.col[3][0];
            gi.fwdRow1[0] = fwd.col[0][1]; gi.fwdRow1[1] = fwd.col[1][1]; gi.fwdRow1[2] = fwd.col[2][1]; gi.fwdRow1[3] = fwd.col[3][1];
            gi.fwdRow2[0] = fwd.col[0][2]; gi.fwdRow2[1] = fwd.col[1][2]; gi.fwdRow2[2] = fwd.col[2][2]; gi.fwdRow2[3] = fwd.col[3][2];
            Mat4x3 inv{};
            if (invert_mat4x3(fwd, inv)) {
                gi.invRow0[0] = inv.col[0][0]; gi.invRow0[1] = inv.col[1][0]; gi.invRow0[2] = inv.col[2][0]; gi.invRow0[3] = inv.col[3][0];
                gi.invRow1[0] = inv.col[0][1]; gi.invRow1[1] = inv.col[1][1]; gi.invRow1[2] = inv.col[2][1]; gi.invRow1[3] = inv.col[3][1];
                gi.invRow2[0] = inv.col[0][2]; gi.invRow2[1] = inv.col[1][2]; gi.invRow2[2] = inv.col[2][2]; gi.invRow2[3] = inv.col[3][2];
            } else if (src.transformCount <= 1u) {
                gi.blasVaLo = 0u;
                gi.blasVaHi = 0u;
            }
        }
    }
    auto *dstXfs = reinterpret_cast<GpuMotionXf *>(out.data() + xfsOff);
    for (uint32_t i = 0; i < xfCount; ++i) {
        const Mat4x3 &fwd = tlas.transforms[i];
        GpuMotionXf &gx = dstXfs[i];
        gx.fwdRow0[0] = fwd.col[0][0]; gx.fwdRow0[1] = fwd.col[1][0]; gx.fwdRow0[2] = fwd.col[2][0]; gx.fwdRow0[3] = fwd.col[3][0];
        gx.fwdRow1[0] = fwd.col[0][1]; gx.fwdRow1[1] = fwd.col[1][1]; gx.fwdRow1[2] = fwd.col[2][1]; gx.fwdRow1[3] = fwd.col[3][1];
        gx.fwdRow2[0] = fwd.col[0][2]; gx.fwdRow2[1] = fwd.col[1][2]; gx.fwdRow2[2] = fwd.col[2][2]; gx.fwdRow2[3] = fwd.col[3][2];
    }
}

} // namespace nm::rt
