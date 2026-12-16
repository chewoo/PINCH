// PINCH: Parallel Interactive Nesting of Charts. Texture atlas packing: charts are nested into the cavities
// of other charts (blocks), and the blocks are packed row by row at 64 candidate scale factors.
// (Development name: "pairpack"; the switches below keep the prefix PAIR_.)
//
//   pinch <charts.txt> <out.json> [atlas W=1024] [gutter g=1] [scales=64] [mode=2] [tau=0.3] [k=8] [rounds=4] [growH=1]
// The paper's setting: gutter 2, 64 scales, mode 5 with PAIR_GPU=1 (the whole run on the GPU):
//   PAIR_GPU=1 PAIR_REPEAT=3 bin/pinch charts.txt out.json 2048 2 64 5
// Build (build.sh): one source, two builds.
//   nvcc -O2 -std=c++17 -arch=sm_86 -fmad=false -x cu -DPAIR_GPU -Xcompiler -fopenmp -o bin/pinch pinch.cpp -lgomp
//   g++ -O2 -std=c++17 -fopenmp -o bin/pinch_cpu pinch.cpp
// Modes. 5: the paper's method; needs the nvcc build and PAIR_GPU=1 (the g++ build runs mode 4 instead).
//   4: the CPU counterpart used for the CPU comparison of the paper: nest once and replay, rows on the host
//      (OMP_NUM_THREADS threads). 0-3: earlier CPU variants (0 no nesting, 1 one setting, 2 several settings
//      per scale, 3 flat nesting searched scale by scale); they are kept for reference.
// Switches used for the paper's experiments (environment variables):
//   PAIR_REPEAT=<r>   best of r runs in one process (the first allocates)
//   PAIR_PROF=1       wait for the device after every stage and print the time of each ("profile:" line)
//   PAIR_NOPAIR=1     no nesting;  PAIR_LEFT=0: no left-over fill;  PAIR_ORIENTS=<n>: number of orientation rules
//   PAIR_NOBOUND=1    no upper bound on the scale range;  PAIR_ALLSCALES=1: no range at all
//   PAIR_FRAME=1      a guest may leave the box of its host (ablation)
//   PAIR_BUDGET=<ms>  time budget;  PAIR_AHEAD=<a>,<b>: look-ahead factors of the budget (2.6,1.2 in the paper)
//   PAIR_MEM=1, PAIR_TIMES=1   print the device memory / the time of every repeat
// Other PAIR_* variables read in the code are development switches.
//
// Input: n, then per chart m followed by m "x y" pairs (texels at scale 1). Output: the transformed
// polygons as JSON, the format of tabi_gpu (tools/validate.py reads both with mode "tabi").
// Everything is done on the texel grid of one candidate scale: a shape is the chart's extent in every
// texel row (L, R) and every texel column (T, B). A guest slides into a host from one of its four
// sides until the two profiles meet; the block's profile is the union, so a block is used like a chart.
// The blocks are placed in rows with TABI's method (Gu, Vining, Sheffer, arXiv 2602.07782), re-written
// here on the texel profiles; its Sec. 4.4 (prefix-sum folding) is not included.
#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#include <omp.h>

using namespace std;
struct P { double x, y; };
typedef vector<P> Poly;
static const double EPS = 1e-9;
static const int LO = INT_MIN / 4, HI = INT_MAX / 4;      // "no texel" for max / min profiles

// ceil() of a value that fits an int, without the library call (the host loops over charts x scales)
static inline int iceil(double x) { int c = (int)x; return c + (x > c); }
// Stable order of 64-bit keys, smallest first (LSD radix sort, a byte at a time; equal keys keep the index order)
static void radixOrder(const vector<unsigned long long>& key, vector<int>& order) {
    size_t n = key.size(); order.resize(n); vector<int> tmp(n);
    for (size_t i = 0; i < n; i++) order[i] = (int)i;
    for (int sh = 0; sh < 64; sh += 8) {
        size_t cnt[257] = {0};
        for (size_t i = 0; i < n; i++) cnt[((key[i] >> sh) & 255) + 1]++;
        if (n && cnt[((key[0] >> sh) & 255) + 1] == n) continue;   // every key has the same byte here
        for (int b = 0; b < 256; b++) cnt[b + 1] += cnt[b];
        for (size_t i = 0; i < n; i++) tmp[cnt[(key[order[i]] >> sh) & 255]++] = order[i];
        order.swap(tmp);
    }
}
static void toOrigin(Poly& p) {
    double x0 = 1e300, y0 = 1e300;
    for (auto& q : p) { x0 = min(x0, q.x); y0 = min(y0, q.y); }
    for (auto& q : p) { q.x -= x0; q.y -= y0; }
}
static P boxSize(const Poly& p) {
    P e{0, 0};
    for (auto& q : p) { e.x = max(e.x, q.x); e.y = max(e.y, q.y); }
    return e;
}
static double polyArea(const Poly& q) {
    double a = 0; size_t m = q.size();
    for (size_t i = 0; i < m; i++) a += q[i].x * q[(i + 1) % m].y - q[(i + 1) % m].x * q[i].y;
    return fabs(a) / 2;
}
// o in 0..7: mirror in x if o & 4, then o & 3 quarter turns, both about the chart's texel box
// (W x H at the start), so the turned outline stays on the texel grid of turnShape()
static Poly orientPoly(const Poly& p, int o, int W, int H) {
    Poly r = p;
    if (o & 4) for (auto& q : r) q.x = W - q.x;
    for (int k = 0; k < (o & 3); k++) { for (auto& q : r) { double t = q.x; q.x = H - q.y; q.y = t; } swap(W, H); }
    return r;
}

struct Shape {                     // texel extents: row r covers [L[r], R[r]), column c covers [T[c], B[c])
    int W = 0, H = 0;
    vector<int> L, R, T, B;
    void init(int w, int h) { W = w; H = h; L.assign(h, HI); R.assign(h, LO); T.assign(w, HI); B.assign(w, LO); }
};

// One axis of the conservative raster: every texel line the outline crosses gets the outline's extent.
static void rasterAxis(const Poly& p, bool rows, int n, int other, vector<int>& lo, vector<int>& hi) {
    size_t m = p.size();
    for (size_t i = 0; i < m; i++) {
        P a = p[i], b = p[(i + 1) % m];
        double u0 = rows ? a.y : a.x, u1 = rows ? b.y : b.x, v0 = rows ? a.x : a.y, v1 = rows ? b.x : b.y;
        if (u0 > u1) { swap(u0, u1); swap(v0, v1); }
        int r0 = max(0, (int)floor(u0 + EPS)), r1 = min(n - 1, (int)ceil(u1 - EPS) - 1);
        for (int r = r0; r <= r1; r++) {
            double va = v0, vb = v1;
            if (u1 - u0 > 1e-12) {
                double ta = (max((double)r, u0) - u0) / (u1 - u0), tb = (min((double)r + 1, u1) - u0) / (u1 - u0);
                va = v0 + (v1 - v0) * ta; vb = v0 + (v1 - v0) * tb;
            }
            if (va > vb) swap(va, vb);
            lo[r] = min(lo[r], max(0, (int)floor(va + EPS)));
            hi[r] = max(hi[r], min(other, (int)ceil(vb - EPS)));
        }
    }
    for (int r = 0; r < n; r++) {                          // a line the walk missed, or a zero-width one
        if (lo[r] == HI) { lo[r] = 0; hi[r] = other; }
        else if (hi[r] <= lo[r]) { lo[r] = min(lo[r], other - 1); hi[r] = lo[r] + 1; }
    }
}
static Shape makeShape(const Poly& p) {                    // p has its bounding box at the origin
    P e = boxSize(p);
    Shape s; s.init(max(1, (int)ceil(e.x - EPS)), max(1, (int)ceil(e.y - EPS)));
    rasterAxis(p, true, s.H, s.W, s.L, s.R);
    rasterAxis(p, false, s.W, s.H, s.T, s.B);
    return s;
}
static Shape quarterTurn(const Shape& s) {                 // (x, y) -> (H - y, x)
    Shape t; t.init(s.H, s.W);
    for (int r = 0; r < s.H; r++) if (s.R[r] > s.L[r]) { t.T[s.H - 1 - r] = s.L[r]; t.B[s.H - 1 - r] = s.R[r]; }
    for (int c = 0; c < s.W; c++) if (s.B[c] > s.T[c]) { t.L[c] = s.H - s.B[c]; t.R[c] = s.H - s.T[c]; }
    return t;
}
static Shape mirrorShape(const Shape& s) {
    Shape m = s;
    for (int r = 0; r < s.H; r++) if (s.R[r] > s.L[r]) { m.L[r] = s.W - s.R[r]; m.R[r] = s.W - s.L[r]; }
    reverse(m.T.begin(), m.T.end()); reverse(m.B.begin(), m.B.end());
    return m;
}
// Host with the guest added at (dx, dy); (sx, sy) is how far the host's frame moved.
static Shape turnShape(const Shape& s, int o) {            // the shape of orientPoly(p, o, W, H), without the outline
    Shape t = (o & 4) ? mirrorShape(s) : s;
    for (int k = 0; k < (o & 3); k++) t = quarterTurn(t);
    return t;
}
static Shape mergeShape(const Shape& h, const Shape& gs, int dx, int dy, int& sx, int& sy) {
    sx = -min(0, dx); sy = -min(0, dy);
    Shape s; s.init(max(h.W, dx + gs.W) + sx, max(h.H, dy + gs.H) + sy);
    auto add = [&](const Shape& a, int ox, int oy) {
        for (int r = 0; r < a.H; r++) if (a.R[r] > a.L[r]) {
            s.L[r + oy] = min(s.L[r + oy], a.L[r] + ox); s.R[r + oy] = max(s.R[r + oy], a.R[r] + ox);
        }
        for (int c = 0; c < a.W; c++) if (a.B[c] > a.T[c]) {
            s.T[c + ox] = min(s.T[c + ox], a.T[c] + oy); s.B[c + ox] = max(s.B[c + ox], a.B[c] + oy);
        }
    };
    add(h, sx, sy); add(gs, dx + sx, dy + sy);
    return s;
}

static vector<int> dilate(const vector<int>& v, int g, bool takeMax) {
    int n = v.size(); vector<int> d(n);
    for (int i = 0; i < n; i++) {
        int b = v[i];
        for (int j = max(0, i - g); j <= min(n - 1, i + g); j++) b = takeMax ? max(b, v[j]) : min(b, v[j]);
        d[i] = b;
    }
    return d;
}
struct HostProfile {               // the host's four profiles widened by the gutter along the line index
    vector<int> R, L, B, T;
    HostProfile(const Shape& s, int g) : R(dilate(s.R, g, true)), L(dilate(s.L, g, false)), B(dilate(s.B, g, true)), T(dilate(s.T, g, false)) {}
};

struct Fit {
    long long growth = LLONG_MAX; int key = 0, o = 0, side = 0, dx = 0, dy = 0, taller = 0;   // taller: texels added to the host's height
    bool better(const Fit& f) const { return growth != f.growth ? growth < f.growth : key < f.key; }
};
static const int MAX_OFFSETS = 48;
static const int FIT_WORK = 8192;                         // flat pairing: line comparisons one fit thread may do

// Guest slides into one side of the host (0 right, 1 left, 2 bottom, 3 top) at every offset along it.
static void fitSide(const Shape& h, const HostProfile& hp, const Shape& gs, int g, int o, int side, Fit& best) {
    bool horiz = side < 2;
    int span = horiz ? h.H - gs.H : h.W - gs.W, len = horiz ? gs.H : gs.W;
    if (span < 0) return;
    const vector<int>& hv = side == 0 ? hp.R : side == 1 ? hp.L : side == 2 ? hp.B : hp.T;
    const vector<int>& gv = side == 0 ? gs.L : side == 1 ? gs.R : side == 2 ? gs.T : gs.B;
    bool pushOut = side == 0 || side == 2;                 // guest ends at the largest / smallest coordinate that clears the host
    int step = max(1, (span + 1) / MAX_OFFSETS);
    for (int off = 0; off <= span; off += step) {
        int d = pushOut ? LO : HI;
        for (int q = 0; q < len; q++) {
            int v = hv[off + q];
            if (v <= LO / 2 || v >= HI / 2) continue;      // no host texel near this line
            d = pushOut ? max(d, v + g - gv[q]) : min(d, v - g - gv[q]);
        }
        if (d <= LO / 2 || d >= HI / 2) continue;
        Fit f; f.o = o; f.side = side; f.dx = horiz ? d : off; f.dy = horiz ? off : d; f.key = pushOut ? d : -d;
        long long w = max(h.W, f.dx + gs.W) - min(0, f.dx), ht = max(h.H, f.dy + gs.H) - min(0, f.dy);
        f.growth = w * ht - (long long)h.W * h.H; f.taller = (int)(ht - h.H);
        if (f.better(best)) best = f;
    }
}
static Fit bestFit(const Shape& h, const HostProfile& hp, const array<Shape, 8>& gs, int g) {
    Fit best;
    for (int o = 0; o < 8; o++) for (int side = 0; side < 4; side++) fitSide(h, hp, gs[o], g, o, side, best);
    return best;
}

// Phase times of a single-scale run (PAIR_K): raster, orientations, fitting, accept, rows
static bool g_prof = false, g_gpu = false; static double g_time[16] = {0};   // 5..8: inside the GPU fit: flatten, upload, kernel, download
struct Timer { int i; double t0; Timer(int phase) : i(phase), t0(omp_get_wtime()) {} ~Timer() { if (g_prof) g_time[i] += omp_get_wtime() - t0; } };

struct PairFit { long long growth; int key, os, dx, dy, taller; };   // os = orientation * 4 + side
#ifdef PAIR_GPU
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(3); } } while (0)
struct DevJob { const int *hW, *hH, *hRow, *hCol, *hR, *hL, *hB, *hT, *gW, *gH, *gRow, *gCol, *gL, *gR, *gT, *gB, *pairG, *pairH; PairFit* out; int g; };

// One block of 32 threads per (guest, host) pair: thread t fits orientation t / 4 into side t % 4
// (the loop of fitSide), then thread 0 keeps the best of the 32, the first one on ties.
__global__ void fitKernel(DevJob d) {
    __shared__ PairFit sh[32];
    int p = blockIdx.x, t = threadIdx.x, side = t & 3, h = d.pairH[p], gi = d.pairG[p] * 8 + (t >> 2);
    int hW = d.hW[h], hH = d.hH[h], gW = d.gW[gi], gH = d.gH[gi];
    bool horiz = side < 2, pushOut = side == 0 || side == 2;
    int span = horiz ? hH - gH : hW - gW, len = horiz ? gH : gW;
    const int* hv = (side == 0 ? d.hR : side == 1 ? d.hL : side == 2 ? d.hB : d.hT) + (horiz ? d.hRow[h] : d.hCol[h]);
    const int* gv = (side == 0 ? d.gL : side == 1 ? d.gR : side == 2 ? d.gT : d.gB) + (horiz ? d.gRow[gi] : d.gCol[gi]);
    PairFit best; best.growth = LLONG_MAX; best.key = 0; best.os = t; best.dx = best.dy = best.taller = 0;
    int step = (span + 1) / MAX_OFFSETS; if (step < 1) step = 1;
    for (int off = 0; off <= span; off += step) {
        int dd = pushOut ? LO : HI;
        for (int q = 0; q < len; q++) {
            int v = hv[off + q];
            if (v <= LO / 2 || v >= HI / 2) continue;
            int c = pushOut ? v + d.g - gv[q] : v - d.g - gv[q];
            dd = pushOut ? (c > dd ? c : dd) : (c < dd ? c : dd);
        }
        if (dd <= LO / 2 || dd >= HI / 2) continue;
        int dx = horiz ? dd : off, dy = horiz ? off : dd, key = pushOut ? dd : -dd;
        long long w = (hW > dx + gW ? hW : dx + gW) - (dx < 0 ? dx : 0), ht = (hH > dy + gH ? hH : dy + gH) - (dy < 0 ? dy : 0);
        long long growth = w * ht - (long long)hW * hH;
        if (growth < best.growth || (growth == best.growth && key < best.key)) { best.growth = growth; best.key = key; best.dx = dx; best.dy = dy; best.taller = (int)(ht - hH); }
    }
    sh[t] = best;
    __syncthreads();
    if (t == 0) {
        for (int i = 1; i < 32; i++) if (sh[i].growth < best.growth || (sh[i].growth == best.growth && sh[i].key < best.key)) best = sh[i];
        d.out[p] = best;
    }
}
// One thread per proposer: the best of its consecutive pairs, the first one on ties (candidate order)
__global__ void pickKernel(const PairFit* fit, const int* start, PairFit* best, int* bestPair, int nGroups) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nGroups) return;
    PairFit b; b.growth = LLONG_MAX; b.key = 0; b.os = b.dx = b.dy = b.taller = 0; int at = -1;
    for (int p = start[i]; p < start[i + 1]; p++) if (fit[p].growth < b.growth || (fit[p].growth == b.growth && fit[p].key < b.key)) { b = fit[p]; at = p; }
    best[i] = b; bestPair[i] = at;
}
// Device memory handed out from a few large blocks that are kept between runs: cudaMalloc costs a
// fraction of a millisecond, and one packing needs a dozen arrays.
// PAIR_PROF=1: the time of every step, each one waited for (so steps that normally overlap are counted one after another)
static bool g_pfOn = false; static vector<pair<string, double>> g_pf;
// Timing rule: from "the input is in device memory" to "the result is in device memory".
// wall(): the clock of the reported time. g_inputMs: preparing and uploading the input (the vertices), not counted.
static double wall() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double g_inputMs = 0;
static void pfAdd(const char* k, double s) { for (auto& e : g_pf) if (e.first == k) { e.second += s; return; } g_pf.push_back({k, s}); }
struct PfLap {
    double w = 0;
    PfLap() { if (g_pfOn) { cudaDeviceSynchronize(); w = omp_get_wtime(); } }
    void operator()(const char* k) { if (g_pfOn) { cudaDeviceSynchronize(); double x = omp_get_wtime(); pfAdd(k, x - w); w = x; } }
};
struct Arena {
    struct Chunk { char* p; size_t size, used; };
    vector<Chunk> chunks; bool on = false; size_t used = 0, peak = 0;   // bytes handed out now and at most (PAIR_MEM)
    void* take(size_t bytes) {
        bytes = (bytes + 255) & ~(size_t)255; used += bytes; if (used > peak) peak = used;
        for (Chunk& c : chunks) if (c.size - c.used >= bytes) { void* q = c.p + c.used; c.used += bytes; return q; }
        Chunk c; c.size = max(bytes, (size_t)256 << 20); c.used = bytes;
        CK(cudaMalloc(&c.p, c.size)); chunks.push_back(c);
        return c.p;
    }
    void reset() { for (Chunk& c : chunks) c.used = 0; used = 0; }
};
static Arena g_arena;
struct DevBuf {                    // a device array of ints that grows and frees itself (or lives in the arena)
    int* p = nullptr; size_t cap = 0; bool mine = true;
    DevBuf() {}
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() { if (p && mine) cudaFree(p); }
    void reserve(size_t n, size_t keep) {                  // room for n ints, the first `keep` survive
        if (n <= cap) return;
        if (g_arena.on) {
            int* q = (int*)g_arena.take((n + 16) * sizeof(int));
            if (keep) CK(cudaMemcpy(q, p, keep * sizeof(int), cudaMemcpyDeviceToDevice));
            if (p && mine) CK(cudaFree(p));
            p = q; cap = n + 16; mine = false;
            return;
        }
        size_t nc = n + n / 2 + 1024; int* q = nullptr;
        CK(cudaMalloc(&q, nc * sizeof(int)));
        if (keep) CK(cudaMemcpy(q, p, keep * sizeof(int), cudaMemcpyDeviceToDevice));
        if (p && mine) CK(cudaFree(p));
        p = q; cap = nc; mine = true;
    }
    void put(const int* src, size_t at, size_t n) { if (n) CK(cudaMemcpy(p + at, src, n * sizeof(int), cudaMemcpyHostToDevice)); }
    void set(const vector<int>& v) { reserve(v.size(), 0); put(v.data(), 0, v.size()); }
    void alias(const DevBuf& o) { if (p && mine) CK(cudaFree(p)); p = o.p; cap = o.cap; mine = false; }   // the same memory, owned by o
    void copyOf(const DevBuf& o, size_t n, size_t room) { reserve(room, 0); if (n) CK(cudaMemcpy(p, o.p, n * sizeof(int), cudaMemcpyDeviceToDevice)); }
};
static void addLines(vector<int>& off, vector<int>& a, vector<int>& b, const vector<int>& va, const vector<int>& vb) {
    off.push_back(a.size()); a.insert(a.end(), va.begin(), va.end()); b.insert(b.end(), vb.begin(), vb.end());
}
#endif

struct Member { int c, o, dx, dy; };                      // o < 0: the chart as prepared (the host)
struct Block { vector<Member> mem; Shape sh, mir; bool fx = false, fy = false; };   // fx, fy: the block is used mirrored / upside down
struct Params { int AW, g; bool pair; double tau; int k, rounds; bool growH; int tries = 0; bool flat = false; int spread = 0; };   // tries: hosts a chart may try in all (0 = no limit)   // growH: a guest may make its host taller

static void orientBlock(Block& b);
static long long cavity(const Shape& s);
// Every chart at one scale, and what all the packings tried at this scale share: shapes, the 8
// orientations, the widened profiles, the host order, and each chart as a ready single block.
struct Scaled {
    vector<Shape> sh;
    vector<long long> box, need, hostCav; vector<int> hosts;   // hosts sorted by cavity; see Pairing
    void prep(int g) {
        int n = sh.size();
        if (!box.empty() || n == 0) return;
        box.resize(n); need.resize(n); vector<long long> cav(n);
        #pragma omp parallel for schedule(dynamic, 256)
        for (int c = 0; c < n; c++) {
            box[c] = (long long)sh[c].W * sh[c].H; need[c] = (long long)(sh[c].W + g) * (sh[c].H + g); cav[c] = cavity(sh[c]);
        }
        hosts.resize(n); for (int c = 0; c < n; c++) hosts[c] = c;
        sort(hosts.begin(), hosts.end(), [&](int a, int b) { return cav[a] != cav[b] ? cav[a] < cav[b] : a < b; });
        hostCav.resize(n); for (int i = 0; i < n; i++) hostCav[i] = cav[hosts[i]];
    }
    // Flat layout for mode 3: every chart's lines at fixed offsets, plus the per-chart numbers as ints
    vector<int> fW, fH, fRow, fCol, fL, fR, fT, fB, fCav, fBox, fNeed;
    void flatBase() {
        if (!fW.empty() || sh.empty()) return;
        for (size_t c = 0; c < sh.size(); c++) {
            fW.push_back(sh[c].W); fH.push_back(sh[c].H); fBox.push_back((int)box[c]); fNeed.push_back((int)need[c]); fCav.push_back((int)hostCav[c]);
            fRow.push_back(fL.size()); fL.insert(fL.end(), sh[c].L.begin(), sh[c].L.end()); fR.insert(fR.end(), sh[c].R.begin(), sh[c].R.end());
            fCol.push_back(fT.size()); fT.insert(fT.end(), sh[c].T.begin(), sh[c].T.end()); fB.insert(fB.end(), sh[c].B.begin(), sh[c].B.end());
        }
    }
    vector<int> fgW, fgH, fgRow, fgCol, fgL, fgR, fgT, fgB;   // 8 orientations: layout always, lines only for the host run
    vector<char> fgDone;                                   // replay fills the lines it needs: which [c * 8 + o] are there
    size_t fgRows = 0, fgCols = 0;
    void flatGuestLayout() {
        if (!fgW.empty() || sh.empty()) return;
        for (size_t c = 0; c < sh.size(); c++) for (int o = 0; o < 8; o++) {
            int w = (o & 1) ? sh[c].H : sh[c].W, h = (o & 1) ? sh[c].W : sh[c].H;
            fgW.push_back(w); fgH.push_back(h); fgRow.push_back(fgRows); fgCol.push_back(fgCols); fgRows += h; fgCols += w;
        }
    }
    bool guestsOnDevice = false;
    vector<int> rowOrder;                                  // charts tallest first (then widest, then by index): the order blocks are folded in
#ifdef PAIR_GPU
    DevBuf dfRowOrder;
    DevBuf dfW, dfH, dfRow, dfCol, dfL, dfR, dfT, dfB, dfOrder, dfCav, dfBox, dfNeed, dgW, dgH, dgRow, dgCol, dgL, dgR, dgT, dgB; bool flatOnDevice = false;
    void flatToDevice() {
        if (flatOnDevice) return;
        flatOnDevice = true; flatGuestLayout();
        rowOrder.resize(sh.size()); for (size_t c = 0; c < sh.size(); c++) rowOrder[c] = c;
        stable_sort(rowOrder.begin(), rowOrder.end(), [&](int a, int b) { return sh[a].H != sh[b].H ? sh[a].H > sh[b].H : sh[a].W > sh[b].W; });
        dfRowOrder.set(rowOrder);
        dgW.set(fgW); dgH.set(fgH); dgRow.set(fgRow); dgCol.set(fgCol);
        dgL.reserve(fgRows, 0); dgR.reserve(fgRows, 0); dgT.reserve(fgCols, 0); dgB.reserve(fgCols, 0);
        dfW.set(fW); dfH.set(fH); dfRow.set(fRow); dfCol.set(fCol); dfL.set(fL); dfR.set(fR); dfT.set(fT); dfB.set(fB);
        dfOrder.set(hosts); dfCav.set(fCav); dfBox.set(fBox); dfNeed.set(fNeed);
    }
#endif
    vector<Block> ready;                                   // chart c alone as a block: oriented, with its mirror image
    const vector<Block>& singles() {
        if (ready.empty() && !sh.empty()) {
            double w0 = omp_get_wtime(); struct Add { double w; ~Add() { g_time[10] += omp_get_wtime() - w; } } add{w0};
            ready.resize(sh.size());
            #pragma omp parallel for schedule(dynamic, 64)
            for (int c = 0; c < (int)sh.size(); c++) {
                Block& b = ready[c]; b.mem = {{c, -1, 0, 0}}; b.sh = sh[c]; orientBlock(b); b.mir = mirrorShape(b.sh);
            }
        }
        return ready;
    }
    vector<unique_ptr<array<Shape, 8>>> turned;            // the 8 orientations, made when first needed
    vector<shared_ptr<HostProfile>> hp0;                   // widened profiles of the charts as they start, made once per scale
    const vector<shared_ptr<HostProfile>>& profiles(int g) {
        if (hp0.empty() && !sh.empty()) {
            hp0.resize(sh.size());
            #pragma omp parallel for schedule(dynamic, 64)
            for (int c = 0; c < (int)sh.size(); c++) hp0[c] = make_shared<HostProfile>(sh[c], g);
        }
        return hp0;
    }
#ifdef PAIR_GPU
    // On the device, once per scale: every chart in 8 orientations (the guests never change) and the
    // starting host profiles, which every pairing of this scale copies device to device.
    bool onDevice = false; DevBuf gW, gH, gRow, gCol, gL, gR, gT, gB, hR0, hL0, hB0, hT0;
    vector<int> h0W, h0H, h0Row, h0Col; size_t rows0 = 0, cols0 = 0;
    void toDevice(int g) {
        if (onDevice) return;
        double w0 = omp_get_wtime(); struct Add { double w; ~Add() { g_time[9] += omp_get_wtime() - w; } } add{w0};
        onDevice = true; int n = sh.size(); profiles(g);
        #pragma omp parallel for schedule(dynamic, 64)
        for (int c = 0; c < n; c++) orientations(c);
        vector<int> w, h, row, col, L, R, T, B, hR, hL, hB, hT;
        for (int c = 0; c < n; c++) {
            const array<Shape, 8>& gs = orientations(c);
            for (int o = 0; o < 8; o++) { w.push_back(gs[o].W); h.push_back(gs[o].H); addLines(row, L, R, gs[o].L, gs[o].R); addLines(col, T, B, gs[o].T, gs[o].B); }
            h0W.push_back(sh[c].W); h0H.push_back(sh[c].H);
            addLines(h0Row, hR, hL, hp0[c]->R, hp0[c]->L); addLines(h0Col, hB, hT, hp0[c]->B, hp0[c]->T);
        }
        gW.set(w); gH.set(h); gRow.set(row); gCol.set(col); gL.set(L); gR.set(R); gT.set(T); gB.set(B);
        hR0.set(hR); hL0.set(hL); hB0.set(hB); hT0.set(hT); rows0 = hR.size(); cols0 = hB.size();
    }
#endif
    Scaled(const vector<Poly>& base, double S) : sh(base.size()), turned(base.size()) {
        Timer t(0);
        #pragma omp parallel for schedule(dynamic, 64)
        for (size_t c = 0; c < base.size(); c++) { Poly p = base[c]; for (auto& q : p) { q.x *= S; q.y *= S; } sh[c] = makeShape(p); }
    }
    const array<Shape, 8>& orientations(int c) {
        if (!turned[c]) {
            turned[c].reset(new array<Shape, 8>());
            for (int o = 0; o < 8; o++) (*turned[c])[o] = turnShape(sh[c], o);
        }
        return *turned[c];
    }
};

static long long cavity(const Shape& s) {                  // largest empty area between the box and one profile
    long long r = 0, l = 0, b = 0, t = 0;
    for (int i = 0; i < s.H; i++) { r += s.W - s.R[i]; l += s.L[i]; }
    for (int i = 0; i < s.W; i++) { b += s.H - s.B[i]; t += s.T[i]; }
    return max(max(r, l), max(b, t));
}

// Pairing rounds: every free chart proposes to the best of its next k candidate hosts; a host takes
// its proposals from the largest guest down, re-fitting each against its updated profile.
struct Pairing {
    Scaled& sc; const Params& pr; int n;
    vector<char> role;                                     // 0 free, 1 host with guests, 2 guest
    vector<Block> blk;                                     // blk[h]: the block of a chart that has taken guests
    const vector<long long>& box; const vector<long long>& need; const vector<long long>& hostCav; const vector<int>& hosts;
    vector<int> cursor;
    vector<shared_ptr<HostProfile>> hp;                    // widened profiles of every block, kept up to date
#ifdef PAIR_GPU
    // Host profiles on the device. A block that took guests gets its new profiles appended and its
    // offsets redirected, so a round uploads only what changed.
    bool devReady = false; DevBuf dW, dH, dRow, dCol, dR, dL, dB, dT, dPairG, dPairH;
    PairFit* dOut = nullptr; size_t outCap = 0, rowsUsed = 0, colsUsed = 0;
    vector<int> hW, hH, hRow, hCol, dirty;
    ~Pairing() { if (dOut) cudaFree(dOut); if (dBest) cudaFree(dBest); }
    void syncHosts() {
        if (!devReady) {
            devReady = true; sc.toDevice(pr.g);
            hW = sc.h0W; hH = sc.h0H; hRow = sc.h0Row; hCol = sc.h0Col; rowsUsed = sc.rows0; colsUsed = sc.cols0;
            dR.copyOf(sc.hR0, rowsUsed, 2 * rowsUsed); dL.copyOf(sc.hL0, rowsUsed, 2 * rowsUsed);
            dB.copyOf(sc.hB0, colsUsed, 2 * colsUsed); dT.copyOf(sc.hT0, colsUsed, 2 * colsUsed);
        }
        vector<int> row, col, R, L, B, T;
        for (int h : dirty) {
            hW[h] = blk[h].sh.W; hH[h] = blk[h].sh.H;
            addLines(row, R, L, hp[h]->R, hp[h]->L); hRow[h] = rowsUsed + row.back();
            addLines(col, B, T, hp[h]->B, hp[h]->T); hCol[h] = colsUsed + col.back();
        }
        dirty.clear();
        dR.reserve(rowsUsed + R.size(), rowsUsed); dR.put(R.data(), rowsUsed, R.size());
        dL.reserve(rowsUsed + L.size(), rowsUsed); dL.put(L.data(), rowsUsed, L.size()); rowsUsed += R.size();
        dB.reserve(colsUsed + B.size(), colsUsed); dB.put(B.data(), colsUsed, B.size());
        dT.reserve(colsUsed + T.size(), colsUsed); dT.put(T.data(), colsUsed, T.size()); colsUsed += B.size();
        dW.set(hW); dH.set(hH); dRow.set(hRow); dCol.set(hCol);
    }
    PairFit* dBest = nullptr; size_t bestCap = 0; DevBuf dStart, dBestPair;
    // Fit every pair, then keep the best pair of every proposer; start = first pair of every proposer
    void fitOnGpu(const vector<pair<int, int>>& pairs, const vector<int>& start, vector<Fit>& best, vector<int>& bestPair) {
        double w0 = omp_get_wtime();
        syncHosts();
        int nPairs = pairs.size(), nGroups = (int)start.size() - 1; vector<int> pg(nPairs), ph(nPairs);
        for (int p = 0; p < nPairs; p++) { pg[p] = pairs[p].first; ph[p] = pairs[p].second; }
        double w1 = omp_get_wtime();
        dPairG.set(pg); dPairH.set(ph); dStart.set(start); dBestPair.reserve(nGroups, 0);
        if ((size_t)nPairs > outCap) { if (dOut) CK(cudaFree(dOut)); outCap = nPairs + nPairs / 2; CK(cudaMalloc(&dOut, outCap * sizeof(PairFit))); }
        if ((size_t)nGroups > bestCap) { if (dBest) CK(cudaFree(dBest)); bestCap = nGroups + nGroups / 2; CK(cudaMalloc(&dBest, bestCap * sizeof(PairFit))); }
        DevJob d{dW.p, dH.p, dRow.p, dCol.p, dR.p, dL.p, dB.p, dT.p, sc.gW.p, sc.gH.p, sc.gRow.p, sc.gCol.p, sc.gL.p, sc.gR.p, sc.gT.p, sc.gB.p, dPairG.p, dPairH.p, dOut, pr.g};
        double w2 = omp_get_wtime();
        fitKernel<<<nPairs, 32>>>(d);
        pickKernel<<<(nGroups + 255) / 256, 256>>>(dOut, dStart.p, dBest, dBestPair.p, nGroups);
        CK(cudaGetLastError());
        if (g_prof) CK(cudaDeviceSynchronize());
        double w3 = omp_get_wtime();
        vector<PairFit> out(nGroups); best.resize(nGroups); bestPair.resize(nGroups);
        CK(cudaMemcpy(out.data(), dBest, nGroups * sizeof(PairFit), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(bestPair.data(), dBestPair.p, nGroups * sizeof(int), cudaMemcpyDeviceToHost));
        for (int i = 0; i < nGroups; i++) {
            Fit& f = best[i]; f.growth = out[i].growth; f.key = out[i].key; f.o = out[i].os >> 2; f.side = out[i].os & 3;
            f.dx = out[i].dx; f.dy = out[i].dy; f.taller = out[i].taller;
        }
        if (g_prof) { g_time[5] += w1 - w0; g_time[6] += w2 - w1; g_time[7] += w3 - w2; g_time[8] += omp_get_wtime() - w3; }
    }
#endif
    vector<int> tried;                                     // hosts examined so far by every chart
    int guests = 0, refits = 0, waves = 0;               // refits: proposals that lost to an earlier guest of the same host
    vector<int> active, prop, wasCursor, wasTried; vector<char> target; vector<Fit> propFit;   // per round, kept to avoid refilling
    Pairing(Scaled& s, const Params& p) : sc(s), pr(p), n(s.sh.size()), role(n, 0), blk(n), box(s.box), need(s.need), hostCav(s.hostCav), hosts(s.hosts),
                                          cursor(n, -1), hp(n), tried(n, 0) {
        sc.prep(pr.g);
        if (!pr.pair) return;
        hp = sc.profiles(pr.g);
        active.resize(n); for (int c = 0; c < n; c++) active[c] = c;
        prop.assign(n, -1); wasCursor.resize(n); wasTried.resize(n); target.assign(n, 0); propFit.resize(n);
    }
    const Shape& shapeOf(int h) const { return role[h] == 1 ? blk[h].sh : sc.sh[h]; }
    bool mayHost(int h, int c) const { return h != c && role[h] != 2 && (box[h] > box[c] || (box[h] == box[c] && h < c)); }
    bool accepted(const Fit& f, int c) const { return f.growth != LLONG_MAX && f.growth <= pr.tau * need[c] && (pr.growH || f.taller == 0); }

    int candidates(int c, int* out) {                      // the next k charts that may host c; returns how many
        if (cursor[c] < 0) cursor[c] = lower_bound(hostCav.begin(), hostCav.end(), need[c]) - hostCav.begin();
        int room = pr.tries ? min(pr.k, pr.tries - tried[c]) : pr.k, m = 0;
        for (; m < room && cursor[c] < n; cursor[c]++) if (mayHost(hosts[cursor[c]], c)) out[m++] = hosts[cursor[c]];
        tried[c] += m;
        return m;
    }
    // Best fit of every (guest, host) pair against the blocks as they are now: GPU kernel or CPU threads
    // Best fit of every (guest, host) pair against the blocks as they are now, then the best host of
    // every proposer (its pairs are consecutive, hosts in candidate order): GPU kernels or CPU threads
    void fitBest(const vector<pair<int, int>>& pairs, const vector<int>& start, vector<Fit>& best, vector<int>& bestPair) {
        int nGroups = (int)start.size() - 1;
        if (pairs.empty()) return;
#ifdef PAIR_GPU
        if (g_gpu) { fitOnGpu(pairs, start, best, bestPair); return; }
#endif
        best.assign(nGroups, Fit()); bestPair.assign(nGroups, -1);
        #pragma omp parallel for schedule(dynamic, 4)
        for (int i = 0; i < nGroups; i++)
            for (int p = start[i]; p < start[i + 1]; p++) {
                Fit f = bestFit(shapeOf(pairs[p].second), *hp[pairs[p].second], sc.orientations(pairs[p].first), pr.g);
                if (f.better(best[i])) { best[i] = f; bestPair[i] = p; }
            }
    }
    // Propose: every free chart fits itself into its next k candidate hosts and keeps the best.
    // Accept: every host on its own (acceptAt).
    void round() {
        int nA = active.size(), k = pr.k;
        vector<int> cnt(nA, 0), candBuf((size_t)nA * k), start;
        vector<pair<int, int>> pairs;
        {
            Timer t(1);                                    // candidates of every chart that still has hosts to try
            #pragma omp parallel for schedule(dynamic, 256)
            for (int i = 0; i < nA; i++) {
                int c = active[i]; wasCursor[c] = cursor[c]; wasTried[c] = tried[c];
                cnt[i] = candidates(c, &candBuf[(size_t)i * k]);
                if (cnt[i] && !g_gpu) sc.orientations(c);
            }
            for (int i = 0; i < nA; i++) if (cnt[i]) { start.push_back(pairs.size()); for (int j = 0; j < cnt[i]; j++) pairs.push_back({active[i], candBuf[(size_t)i * k + j]}); }
            start.push_back(pairs.size());
        }
        vector<int> proposers;
        {
            Timer t(2);
            vector<Fit> best; vector<int> bestPair;
            fitBest(pairs, start, best, bestPair);
            for (size_t i = 0; i + 1 < start.size() && !pairs.empty(); i++) {
                int c = pairs[start[i]].first;
                if (bestPair[i] >= 0 && accepted(best[i], c)) { prop[c] = pairs[bestPair[i]].second; propFit[c] = best[i]; proposers.push_back(c); }
            }
        }
        Timer t(3);
        for (int c : proposers) target[prop[c]] = 1;
        vector<pair<int, int>> byHost;                     // (host, guest); a chart someone proposed to stays a host this round
        for (int c : proposers) if (!target[c]) byHost.push_back({prop[c], c});
        sort(byHost.begin(), byHost.end(), [&](const pair<int, int>& a, const pair<int, int>& b) {
            if (a.first != b.first) return a.first < b.first;
            return box[a.second] != box[b.second] ? box[a.second] > box[b.second] : a.second < b.second;
        });
        vector<int> first;                                 // start of every host's run of proposals
        for (size_t i = 0; i < byHost.size(); i++) if (i == 0 || byHost[i].first != byHost[i - 1].first) first.push_back(i);
        first.push_back(byHost.size());
        int nHosts = (int)first.size() - 1, lost = 0;
        #pragma omp parallel for schedule(dynamic, 16) reduction(+ : lost)
        for (int j = 0; j < nHosts; j++) lost += acceptAt(byHost, first[j], first[j + 1], propFit, wasCursor, wasTried);
        refits += lost;
#ifdef PAIR_GPU
        for (int j = 0; j < nHosts; j++) dirty.push_back(byHost[first[j]].first);
#endif
        for (int c : proposers) { target[prop[c]] = 0; prop[c] = -1; }
        vector<int> next;                                  // a chart with no candidate left never gets one again
        for (int i = 0; i < nA; i++) if (cnt[i] && role[active[i]] == 0) next.push_back(active[i]);
        active.swap(next);
    }
    // One host and its proposals, largest guest first. A proposal is taken where it was fitted if its
    // box (with the gutter) is clear of the guests already taken this round, so no fit is repeated and
    // hosts do not wait for each other; a guest that loses tries the same hosts again next round.
    int acceptAt(const vector<pair<int, int>>& byHost, int from, int to, const vector<Fit>& propFit, const vector<int>& cursorWas, const vector<int>& triedWas) {
        struct Box { int x0, y0, x1, y1; };
        vector<Box> taken; int h = byHost[from].first, SX = 0, SY = 0, lost = 0;
        if (blk[h].mem.empty()) { blk[h].mem = {{h, -1, 0, 0}}; blk[h].sh = sc.sh[h]; }
        for (int i = from; i < to; i++) {
            int c = byHost[i].second; const Fit& f = propFit[c]; const Shape& gs = sc.orientations(c)[f.o];
            Box bx{f.dx, f.dy, f.dx + gs.W, f.dy + gs.H}; bool clear = true;
            for (const Box& t : taken) if (bx.x0 < t.x1 + pr.g && t.x0 < bx.x1 + pr.g && bx.y0 < t.y1 + pr.g && t.y0 < bx.y1 + pr.g) { clear = false; break; }
            if (!clear) { cursor[c] = cursorWas[c]; tried[c] = triedWas[c]; lost++; continue; }
            int sx, sy;
            blk[h].sh = mergeShape(blk[h].sh, gs, f.dx + SX, f.dy + SY, sx, sy);
            for (auto& m : blk[h].mem) { m.dx += sx; m.dy += sy; }
            SX += sx; SY += sy;
            blk[h].mem.push_back({c, f.o, f.dx + SX, f.dy + SY});
            taken.push_back(bx); role[c] = 2;
        }
        hp[h] = make_shared<HostProfile>(blk[h].sh, pr.g); role[h] = 1;
        return lost;
    }
    // owned: the blocks that took guests; out: every block of the packing, in chart order
    void run(vector<Block>& owned, vector<const Block*>& out) {
        if (pr.pair) for (int t = 0; t < pr.rounds && !active.empty(); t++) round();
        const vector<Block>& single = sc.singles();
        int nOwned = 0;
        for (int c = 0; c < n; c++) nOwned += role[c] == 1;
        owned.reserve(nOwned);                             // no reallocation: out points into it
        for (int c = 0; c < n; c++) {
            if (role[c] == 2) { guests++; continue; }
            if (role[c] == 0) { out.push_back(&single[c]); continue; }
            owned.push_back(std::move(blk[c])); Block& b = owned.back();
            orientBlock(b); b.mir = mirrorShape(b.sh); out.push_back(&b);
        }
    }
};

// ---------------------------------------------------------------------------------------------------
// Flat pairing (mode 3). The same pairing with data that never changes size, so that every step is a
// kernel: a guest must lie inside its host's box, hence a block keeps the host's W, H and offsets and its
// profiles are updated in place; orientations and the gutter widening are computed where they are read.
// The step functions are compiled for the host and for the device: without a GPU they run as loops and
// give the same result.
#ifdef PAIR_GPU
#define HD __host__ __device__
#else
#define HD
#endif
struct Flat {                      // one packing; the pointers are host or device memory
    int n, g, k, tries, spread;                                // spread: candidates drawn from all hosts with room, not the next ones in order
    const int *W, *H, *rowOff, *colOff, *bL, *bR, *bT, *bB;   // per scale: the charts as they start
    const int *order, *cavS, *box, *need;                     // hosts sorted by cavity, and that cavity
    int *hL, *hR, *hT, *hB;                                    // block profiles
    int *wL, *wR, *wT, *wB;                                    // the same, widened by the gutter (refreshed every round)
    const int *gW, *gH, *gRow, *gCol; int *gL, *gR, *gT, *gB;  // per scale: every chart in 8 orientations, [c * 8 + o]
    int *role, *cursor, *tried, *wasCursor, *wasTried;
    int *cand, *cnt;                                           // [n * k] candidate hosts, [n] how many
    int *pKey, *pOs, *pDx, *pDy;                               // [n * k] best fit of every pair (key INT_MAX: none)
    int *prop, *fO, *fDx, *fDy, *x1, *y1;                      // [n] proposal: host or -1, orientation, box in the host
    int *target, *head, *next, *taken;                         // accept: proposals of a host are a linked list
    int *gHost, *gO, *gDx, *gDy;                               // result: where every guest sits
    int round; int *fS, *gSide, *gRound;                       // side of the proposal; side and round a guest was taken in
    const int *hDepth, *gMax;                                  // optional: [4 * n] deepest cavity of a chart per side, [2 * n] its widest row and tallest column
    int *stamp, *pRound;                                       // optional: [n] round after which a block last changed, [n * k] round a pair was fitted in
    int *live, *liveN;                                         // optional (device): [n * k] the pairs to fit this round, [2] how many and the next one to hand out
    const int *holeList; int nHole;                            // optional: the charts with hidden space; every chart keeps one candidate slot for one of them
    int* bb;                                                   // framed: [4 n] the box of what a block holds now, in its frame: x0, y0, x1, y1
    int frame;                                                 // 1: the profiles carry an empty frame around every chart (3 x 3 boxes), so a guest may leave its host's box
    unsigned long long* top;                                   // optional (device): [n] the largest proposal a host has this round, (box << 32) | ~chart
    int *sKey, *sOs, *sDx, *sDy, *used;                        // optional (device): [n * k * 4] best fit of every pair per side of the host, [n] sides a chart has asked this round
    const int *hole, *cR; int *cL;                             // optional: [n] chart has hidden space (>= 0), and per texel row of a block the run [cL, cR) a guest may use
};
HD inline void lowerTo(int* p, int v) {
#ifdef __CUDA_ARCH__
    atomicMin(p, v);
#else
    if (v < *p) *p = v;
#endif
}
HD inline void raiseTo(int* p, int v) {
#ifdef __CUDA_ARCH__
    atomicMax(p, v);
#else
    if (v > *p) *p = v;
#endif
}
HD inline int swapIn(int* p, int v) {
#ifdef __CUDA_ARCH__
    return atomicExch(p, v);
#else
    int old = *p; *p = v; return old;
#endif
}
// Profile `kind` (0 L, 1 R, 2 T, 3 B) at line idx of chart c in orientation o: turnShape() undone step by
// step down to the stored profiles (value = a + sgn * stored line).
HD inline int guestLine(const Flat& f, int c, int o, int kind, int idx) {
    int a = 0, sgn = 1, W = f.W[c], H = f.H[c];
    for (int j = o & 3; j >= 1; j--) {                     // quarter turn j was applied to a shape of height h
        int h = (j & 1) ? H : W;
        if (kind == 2) { kind = 0; idx = h - 1 - idx; }
        else if (kind == 3) { kind = 1; idx = h - 1 - idx; }
        else { a += sgn * h; sgn = -sgn; kind = kind == 0 ? 3 : 2; }
    }
    if (o & 4) {
        if (kind < 2) { a += sgn * W; sgn = -sgn; kind = 1 - kind; }
        else idx = W - 1 - idx;
    }
    const int* base = kind == 0 ? f.bL : kind == 1 ? f.bR : kind == 2 ? f.bT : f.bB;
    return a + sgn * base[(kind < 2 ? f.rowOff[c] : f.colOff[c]) + idx];
}
// guestLine() as a map, made once per (chart, orientation, profile): value(idx) = a + sgn * p[idx * d]
struct LineMap { const int* p; int a, sgn, d; };
HD inline LineMap lineMap(const Flat& f, int c, int o, int kind) {
    int a = 0, sgn = 1, W = f.W[c], H = f.H[c], c0 = 0, d = 1;   // the stored index is c0 + d * idx
    for (int j = o & 3; j >= 1; j--) {
        int h = (j & 1) ? H : W;
        if (kind == 2) { kind = 0; c0 = h - 1 - c0; d = -d; }
        else if (kind == 3) { kind = 1; c0 = h - 1 - c0; d = -d; }
        else { a += sgn * h; sgn = -sgn; kind = kind == 0 ? 3 : 2; }
    }
    if (o & 4) {
        if (kind < 2) { a += sgn * W; sgn = -sgn; kind = 1 - kind; }
        else { c0 = W - 1 - c0; d = -d; }
    }
    const int* base = kind == 0 ? f.bL : kind == 1 ? f.bR : kind == 2 ? f.bT : f.bB;
    LineMap m; m.p = base + (kind < 2 ? f.rowOff[c] : f.colOff[c]) + c0; m.a = a; m.sgn = sgn; m.d = d;
    return m;
}
HD inline int lineAt(const LineMap& m, int idx) { return m.a + m.sgn * m.p[idx * m.d]; }
// Block h's four profiles widened by the gutter along the line index (what a guest must clear)
HD inline void widenStep(const Flat& f, int h, int sub = 0, int nsub = 1) {   // sub of nsub: this caller takes every nsub-th line
    if (f.role[h] == 2) return;
    for (int side = 0; side < 4; side++) {
        bool mx = side == 0 || side == 2; int len = side < 2 ? f.H[h] : f.W[h], off = side < 2 ? f.rowOff[h] : f.colOff[h];
        const int* v = (side == 0 ? f.hR : side == 1 ? f.hL : side == 2 ? f.hB : f.hT) + off;
        int* w = (side == 0 ? f.wR : side == 1 ? f.wL : side == 2 ? f.wB : f.wT) + off;
        for (int i = sub; i < len; i += nsub) {
            int lo = i - f.g < 0 ? 0 : i - f.g, hi = i + f.g > len - 1 ? len - 1 : i + f.g, b = v[lo];
            for (int j = lo + 1; j <= hi; j++) b = mx ? (v[j] > b ? v[j] : b) : (v[j] < b ? v[j] : b);
            w[i] = b;
        }
    }
}
HD inline void orientStep(const Flat& f, int gi) {         // chart gi / 8 in orientation gi % 8, written out once per scale
    int c = gi >> 3, o = gi & 7;
    const LineMap mL = lineMap(f, c, o, 0), mR = lineMap(f, c, o, 1), mT = lineMap(f, c, o, 2), mB = lineMap(f, c, o, 3);
    const int gH = f.gH[gi], gW = f.gW[gi]; int* oL = f.gL + f.gRow[gi]; int* oR = f.gR + f.gRow[gi]; int* oT = f.gT + f.gCol[gi]; int* oB = f.gB + f.gCol[gi];
    for (int q = 0; q < gH; q++) { oL[q] = lineAt(mL, q); oR[q] = lineAt(mR, q); }
    for (int i = 0; i < gW; i++) { oT[i] = lineAt(mT, i); oB[i] = lineAt(mB, i); }
}
HD inline bool mayHostFlat(const Flat& f, int h, int c) { return h != c && f.role[h] != 2 && (f.box[h] > f.box[c] || (f.box[h] == f.box[c] && h < c)); }
// The next k charts that may host c
HD inline void candidateStep(const Flat& f, int c) {
    f.cnt[c] = 0;
    if (f.role[c] != 0) return;
    if (f.cursor[c] < 0) {                                 // first host whose cavity can hold the chart
        int lo = 0, hi = f.n;
        while (lo < hi) { int mid = (lo + hi) / 2; if (f.cavS[mid] < f.need[c]) lo = mid + 1; else hi = mid; }
        f.cursor[c] = lo;
    }
    f.wasCursor[c] = f.cursor[c]; f.wasTried[c] = f.tried[c];
    int room = f.k, m = 0, cur = f.cursor[c];
    if (f.tries && f.tries - f.tried[c] < room) room = f.tries - f.tried[c];
    if (f.spread) {                                        // charts of one size would all ask the same hosts otherwise
        int range = f.n - cur, seq = f.tried[c];
        if (f.spread > 1 && range > f.spread * f.k) range = f.spread * f.k;   // only among the next spread * k hosts: still tight fits first
        for (int a = 0; a < 2 * room && m < room && range > 0; a++, seq++) {
            unsigned x = (unsigned)c * 0x9E3779B1u + (unsigned)seq * 0x85EBCA6Bu;
            x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
            int h = f.order[cur + (int)(x % (unsigned)range)]; bool dup = false;
            for (int q = 0; q < m; q++) dup = dup || f.cand[c * f.k + q] == h;
            if (!dup && mayHostFlat(f, h, c)) f.cand[c * f.k + m++] = h;
        }
        f.tried[c] = seq; f.cnt[c] = m;
        return;
    }
    for (; m < room && cur < f.n; cur++) if (mayHostFlat(f, f.order[cur], c)) {
        if (f.pRound && f.cand[c * f.k + m] != f.order[cur]) f.pRound[c * f.k + m] = -1;   // another host in this slot: its stored fit is void
        f.cand[c * f.k + m++] = f.order[cur];
    }
    f.cursor[c] = cur; f.tried[c] += m; f.cnt[c] = m;
}
// Chart c in orientation t / 4 slides into side t % 4 of block h; only positions inside h's box count
// [lo, hi]: the offsets along the side to try (replay: around the planned one, every offset)
// sub of nsub: this caller takes every nsub-th offset, starting with the sub-th (several threads share one side and orientation)
HD inline void fitStep(const Flat& f, int c, int h, int t, int& key, int& dx, int& dy, int lo = 0, int hi = INT_MAX, int sub = 0, int nsub = 1) {
    key = INT_MAX; dx = dy = 0;
    int o = t >> 2, side = t & 3;
    int gi = c * 8 + o, hW = f.W[h], hH = f.H[h], gW = f.gL ? f.gW[gi] : ((o & 1) ? f.H[c] : f.W[c]), gH = f.gL ? f.gH[gi] : ((o & 1) ? f.W[c] : f.H[c]);   // no stored orientations (replay): computed where read
    if (gW > hW || gH > hH) return;
    bool horiz = side < 2, pushOut = side == 0 || side == 2;
    // every line of the guest must fit, with the gutter, into the host's cavity on that side: its longest line
    // against the deepest point (taken before any guest, so never too small)
    if (f.hDepth && f.hDepth[4 * h + side] < f.g + f.gMax[2 * c + ((horiz ? 0 : 1) ^ (o & 1))]) return;
    int span = horiz ? hH - gH : hW - gW, len = horiz ? gH : gW;
    const int* hv = (side == 0 ? f.wR : side == 1 ? f.wL : side == 2 ? f.wB : f.wT) + (horiz ? f.rowOff[h] : f.colOff[h]);
    const int* gv = f.gL ? (side == 0 ? f.gL : side == 1 ? f.gR : side == 2 ? f.gT : f.gB) + (horiz ? f.gRow[gi] : f.gCol[gi]) : nullptr;   // the guest's profile facing the host
    const int mo = f.frame ? 3 * MAX_OFFSETS : MAX_OFFSETS; const long long fw = f.frame ? 9LL * FIT_WORK : FIT_WORK;   // the frame triples spans and lines: the same density of offsets
    int step = (span + 1) / mo; if (step < 1) step = 1;
    if ((long long)(span / step + 1) * len > fw) step = (int)((long long)span * len / fw) + 1;   // a long guest tries fewer offsets
    if (hi != INT_MAX) step = 1;
    if (hi > span) hi = span;
    LineMap gm{}; if (!gv) gm = lineMap(f, c, o, side);
    for (int off = (lo < 0 ? 0 : lo) + sub * step; off <= hi; off += step * nsub) {
        int d = pushOut ? LO : HI;
        // d only moves one way over the lines: stop once it has left the host's box or cannot beat the best key
        int stop = pushOut ? (horiz ? hW - gW : hH - gH) : 0;
        if (key != INT_MAX && !f.frame) { if (pushOut) { if (key - 1 < stop) stop = key - 1; } else if (1 - key > stop) stop = 1 - key; }   // framed: the key is not the depth
#ifndef FIT_NOPROBE
        {   // three lines first (middle, first, last): if one of them already passes the stop, so does the scan below
            bool out = false;
            for (int e = 0; e < 3 && !out; e++) {
                const int q = e == 0 ? len >> 1 : e == 1 ? 0 : len - 1, gq = gv ? gv[q] : lineAt(gm, q);
                const int cnd = pushOut ? hv[off + q] + f.g - gq : hv[off + q] - f.g - gq;
                out = pushOut ? cnd > stop : cnd < stop;
            }
            if (out) continue;
        }
#endif
        for (int q = 0; q < len; q++) {
            int gq = gv ? gv[q] : lineAt(gm, q);
            int cnd = pushOut ? hv[off + q] + f.g - gq : hv[off + q] - f.g - gq;
            d = pushOut ? (cnd > d ? cnd : d) : (cnd < d ? cnd : d);
            if (pushOut ? d > stop : d < stop) break;
        }
        int x = horiz ? d : off, y = horiz ? off : d, kk = pushOut ? d : -d;
        if (x < 0 || y < 0 || x + gW > hW || y + gH > hH) continue;
        if (f.frame) {
            // No box to stay in: the fit is judged by how much the block's box grows. It must grow by less than the
            // guest's own box with its gutter (else pairing saves nothing); without growth the deepest fit wins as
            // before, any fit without growth before one with.
            const int n = f.n, ow = gW / 3, oh = gH / 3, bx0 = f.bb[h], by0 = f.bb[n + h], bx1 = f.bb[2 * n + h], by1 = f.bb[3 * n + h];
            const int ux0 = x + ow < bx0 ? x + ow : bx0, uy0 = y + oh < by0 ? y + oh : by0, ux1 = x + 2 * ow > bx1 ? x + 2 * ow : bx1, uy1 = y + 2 * oh > by1 ? y + 2 * oh : by1;
            const long long grow = (long long)(ux1 - ux0) * (uy1 - uy0) - (long long)(bx1 - bx0) * (by1 - by0);
            if (grow >= (long long)(ow + f.g) * (oh + f.g)) continue;
            if (grow > 0) kk = (int)grow + 20000;
        }
        if (kk < key) { key = kk; dx = x; dy = y; }
    }
}
// Best host of chart c (first on ties): its proposal
HD inline void pickStep(const Flat& f, int c) {
    f.prop[c] = -1; f.taken[c] = 0;
    int best = INT_MAX, at = -1;
    for (int j = 0; j < f.cnt[c]; j++) if (f.pKey[c * f.k + j] < best) { best = f.pKey[c * f.k + j]; at = c * f.k + j; }
    if (at < 0) return;
    int o = f.pOs[at] >> 2;
    f.prop[c] = f.cand[at]; f.fO[c] = o; f.fS[c] = best < LO / 4 ? 4 : f.pOs[at] & 3; f.fDx[c] = f.pDx[at]; f.fDy[c] = f.pDy[at];   // side 4: inside the hidden space (holeFit's keys)
    f.x1[c] = f.pDx[at] + ((o & 1) ? f.H[c] : f.W[c]); f.y1[c] = f.pDy[at] + ((o & 1) ? f.W[c] : f.H[c]);
}
HD inline void targetStep(const Flat& f, int c) { if (f.prop[c] >= 0) f.target[f.prop[c]] = 1; }
HD inline void linkStep(const Flat& f, int c) {            // a chart someone proposed to stays a host this round
    if (f.prop[c] >= 0 && !f.target[c]) {
        f.next[c] = swapIn(&f.head[f.prop[c]], c);
#ifdef __CUDA_ARCH__
        if (f.top) atomicMax(&f.top[f.prop[c]], ((unsigned long long)(unsigned)f.box[c] << 32) | (unsigned)~c);
#endif
    }
}
// A proposal is taken unless a larger guest proposed an overlapping box (gutter included) to the same
// host; a loser tries the same hosts again next round.
HD inline void decideStep(const Flat& f, int c) {
    if (f.prop[c] < 0 || f.target[c]) return;
    if (f.top) {                                           // the host's largest proposal first: most losers lose to it, without the walk
        const unsigned long long key = f.top[f.prop[c]]; const int j = (int)~(unsigned)(key & 0xffffffffu);
        if (key && j != c && f.fDx[c] < f.x1[j] + f.g && f.fDx[j] < f.x1[c] + f.g && f.fDy[c] < f.y1[j] + f.g && f.fDy[j] < f.y1[c] + f.g) {
            f.cursor[c] = f.wasCursor[c]; f.tried[c] = f.wasTried[c]; return;
        }
    }
    for (int j = f.head[f.prop[c]]; j >= 0; j = f.next[j]) {
        if (j == c || !(f.box[j] > f.box[c] || (f.box[j] == f.box[c] && j < c))) continue;
        if (f.fDx[c] < f.x1[j] + f.g && f.fDx[j] < f.x1[c] + f.g && f.fDy[c] < f.y1[j] + f.g && f.fDy[j] < f.y1[c] + f.g) {
            f.cursor[c] = f.wasCursor[c]; f.tried[c] = f.wasTried[c]; return;
        }
    }
    f.taken[c] = 1;
}
// own: one thread has the host to itself (replay), so plain minima / maxima do
HD inline void lowerP(int* p, int v, bool own) { if (own) { if (v < *p) *p = v; } else lowerTo(p, v); }
HD inline void raiseP(int* p, int v, bool own) { if (own) { if (v > *p) *p = v; } else raiseTo(p, v); }
// The guest's four profiles in orientation o: stored per orientation at the pairing scale, else mapped
HD inline void guestMaps(const Flat& f, int c, int o, LineMap& mL, LineMap& mR, LineMap& mT, LineMap& mB) {
    if (f.gL) {
        int gi = c * 8 + o; mL.a = mR.a = mT.a = mB.a = 0; mL.sgn = mR.sgn = mT.sgn = mB.sgn = 1; mL.d = mR.d = mT.d = mB.d = 1;
        mL.p = f.gL + f.gRow[gi]; mR.p = f.gR + f.gRow[gi]; mT.p = f.gT + f.gCol[gi]; mB.p = f.gB + f.gCol[gi];
    } else { mL = lineMap(f, c, o, 0); mR = lineMap(f, c, o, 1); mT = lineMap(f, c, o, 2); mB = lineMap(f, c, o, 3); }
}
// Chart c in orientation o inside the hidden space of block h (empty texels no side of h sees): pushed left in
// its rows, at the lowest offset that works. Every texel within the gutter of the guest lies inside h's row and
// column extents, so neither h, nor a guest on one of its sides, nor another block comes nearer than the gutter.
HD inline void holeFit(const Flat& f, int c, int h, int o, int& key, int& dx, int& dy, int lo = 0, int hi = INT_MAX) {
    key = INT_MAX; dx = dy = 0;
    if (!f.hole || f.hole[h] < 0) return;
    const int hW = f.W[h], hH = f.H[h], gW = (o & 1) ? f.H[c] : f.W[c], gH = (o & 1) ? f.W[c] : f.H[c], g = f.g;
    if (gW + 2 * g > hW || gH + 2 * g > hH) return;
    LineMap mL, mR, mT, mB; guestMaps(f, c, o, mL, mR, mT, mB);
    const int* cL = f.cL + f.rowOff[h]; const int* cR = f.cR + f.rowOff[h]; const int* bT = f.bT + f.colOff[h]; const int* bB = f.bB + f.colOff[h];
    int span = hH - gH, step = (span + 1) / MAX_OFFSETS, rot = 0; if (step < 1) step = 1;
    if ((long long)(span / step + 1) * gH > FIT_WORK) step = (int)((long long)span * gH / FIT_WORK) + 1;
    if (hi != INT_MAX) step = 1;
    else rot = (int)(((unsigned)c * 0x9E3779B1u + (unsigned)f.round * 0x85EBCA6Bu) >> 8);   // the pairing: every chart starts somewhere else, so one round fills many places
    if (hi > span) hi = span;
    if (lo < 0) lo = 0;
    const int cnt = hi >= lo ? (hi - lo) / step + 1 : 0;
    for (int it = 0; it < cnt; it++) {
        const int off = lo + (int)((unsigned)(it + rot) % (unsigned)cnt) * step;
        int x = LO; bool ok = true;
        for (int q = 0; q < gH; q++) { int l = cL[off + q]; if (l >= HI / 2) { ok = false; break; } int v = l - lineAt(mL, q); if (v > x) x = v; }
        if (!ok || x < 0 || x + gW > hW) continue;
        for (int q = 0; q < gH; q++) if (x + lineAt(mR, q) > cR[off + q]) { ok = false; break; }
        for (int i = 0; i < gW && ok; i++) {               // the columns: the guest stays the gutter inside h's top and bottom
            int t = off + lineAt(mT, i), b = off + lineAt(mB, i);
            for (int d = -g; d <= g; d++) { int X = x + i + d; if (X < 0 || X >= hW || t < bT[X] + g || b + g > bB[X]) { ok = false; break; } }
        }
        if (!ok) continue;
        key = LO / 2 + it; dx = x; dy = off;
        return;
    }
}
HD inline void mergeStep(const Flat& f, int c, bool own = false, int sub = 0, int nsub = 1) {   // sub of nsub: every nsub-th line (then own must be false)   // the guest's lines widen the host's profiles
    if (!f.taken[c]) return;
    int h = f.prop[c], o = f.fO[c], dx = f.fDx[c], dy = f.fDy[c], gW = f.x1[c] - dx, gH = f.y1[c] - dy, g = f.g, hW = f.W[h], hH = f.H[h];
    LineMap mL, mR, mT, mB; guestMaps(f, c, o, mL, mR, mT, mB);
    if (f.fS[c] == 4) {                                    // inside the hidden space: the block's profiles stay, the space left of the guest is used up
        int* cL = f.cL + f.rowOff[h] + dy;
        for (int q = sub; q < gH; q += nsub) {
            int v = dx + lineAt(mR, q) + g;
            for (int d = -g; d <= g; d++) if (dy + q + d >= 0 && dy + q + d < hH) raiseP(&cL[q + d], v, own);
        }
    } else {
    int* hL = f.hL + f.rowOff[h] + dy; int* hR = f.hR + f.rowOff[h] + dy; int* wL = f.wL + f.rowOff[h] + dy; int* wR = f.wR + f.rowOff[h] + dy;
    for (int q = sub; q < gH; q += nsub) {                         // profiles only move outward, so the widened ones follow with the same min / max
        int l = dx + lineAt(mL, q), r = dx + lineAt(mR, q);
        lowerP(&hL[q], l, own); raiseP(&hR[q], r, own);
        for (int d = -g; d <= g; d++) if (dy + q + d >= 0 && dy + q + d < hH) { lowerP(&wL[q + d], l, own); raiseP(&wR[q + d], r, own); }
    }
    int* hT = f.hT + f.colOff[h] + dx; int* hB = f.hB + f.colOff[h] + dx; int* wT = f.wT + f.colOff[h] + dx; int* wB = f.wB + f.colOff[h] + dx;
    for (int i = sub; i < gW; i += nsub) {
        int t = dy + lineAt(mT, i), bt = dy + lineAt(mB, i);
        lowerP(&hT[i], t, own); raiseP(&hB[i], bt, own);
        for (int d = -g; d <= g; d++) if (dx + i + d >= 0 && dx + i + d < hW) { lowerP(&wT[i + d], t, own); raiseP(&wB[i + d], bt, own); }
    }
    }
    if (f.frame && f.bb) { const int n = f.n, ow = gW / 3, oh = gH / 3; lowerTo(&f.bb[h], dx + ow); lowerTo(&f.bb[n + h], dy + oh); raiseTo(&f.bb[2 * n + h], dx + 2 * ow); raiseTo(&f.bb[3 * n + h], dy + 2 * oh); }
    f.role[c] = 2; f.role[h] = 1; f.gHost[c] = h; f.gO[c] = o; f.gDx[c] = dx; f.gDy[c] = dy; f.gSide[c] = f.fS[c]; f.gRound[c] = f.round;
    if (f.stamp) f.stamp[h] = f.round + 1;
}
#ifdef PAIR_GPU
#define EACH_CHART int c = blockIdx.x * blockDim.x + threadIdx.x; if (c >= f.n) return;
__global__ void kCandidates(Flat f) { EACH_CHART candidateStep(f, c); }
__global__ void kWiden(Flat f) { EACH_CHART widenStep(f, c); }
// widenStep with one thread per line (rows of the scale, then its columns): a tall chart does not hold the launch up
__global__ void kWidenLines(Flat f, int rb, int rows, int cb, int cols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    for (int axis = 0; axis < 2; axis++) {
        if (i >= (axis ? cols : rows)) continue;
        const int G = (axis ? cb : rb) + i; const int* offs = axis ? f.colOff : f.rowOff;
        int lo = 0, hi = f.n - 1;                          // the chart of this line: the last one that starts at or before it
        while (lo < hi) { int mid = (lo + hi + 1) / 2; if (offs[mid] <= G) lo = mid; else hi = mid - 1; }
        const int c = lo, len = axis ? f.W[c] : f.H[c], q = G - offs[c];
        if (f.role[c] == 2 || q >= len) continue;
        const int* vMax = (axis ? f.hB : f.hR) + offs[c]; const int* vMin = (axis ? f.hT : f.hL) + offs[c];
        int a = q - f.g < 0 ? 0 : q - f.g, b = q + f.g > len - 1 ? len - 1 : q + f.g, mx = vMax[a], mn = vMin[a];
        for (int j = a + 1; j <= b; j++) { if (vMax[j] > mx) mx = vMax[j]; if (vMin[j] < mn) mn = vMin[j]; }
        (axis ? f.wB : f.wR)[G] = mx; (axis ? f.wT : f.wL)[G] = mn;
    }
}
__global__ void kOrient(Flat f) { int gi = blockIdx.x * blockDim.x + threadIdx.x; if (gi < f.n * 8) orientStep(f, gi); }
__global__ void kFit(Flat f) {                             // one block of 32 threads per (chart, candidate)
    __shared__ int sk[32], sx[32], sy[32];
    int p = blockIdx.x, c = p / f.k, t = threadIdx.x;
    if (p % f.k >= f.cnt[c]) return;
    if (f.pRound && f.pRound[p] >= 0 && f.pRound[p] >= f.stamp[f.cand[p]]) return;   // the host has not changed since this pair was fitted: the result stands
    fitStep(f, c, f.cand[p], t, sk[t], sx[t], sy[t]);
    __syncthreads();
    if (t) return;
    int at = 0;
    for (int i = 1; i < 32; i++) if (sk[i] < sk[at]) at = i;
    f.pKey[p] = sk[at]; f.pOs[p] = at; f.pDx[p] = sx[at]; f.pDy[p] = sy[at];
    if (f.pRound) f.pRound[p] = f.round;                   // after the barrier: no thread of the block tests it any more
}
__global__ void kPick(Flat f, int* proposals) { EACH_CHART pickStep(f, c); if (f.prop[c] >= 0) atomicAdd(proposals, 1); }
__global__ void kTarget(Flat f) { EACH_CHART targetStep(f, c); }
__global__ void kLink(Flat f) { EACH_CHART linkStep(f, c); }
__global__ void kDecide(Flat f) { EACH_CHART decideStep(f, c); }
__global__ void kMerge(Flat f) { EACH_CHART mergeStep(f, c); }
#endif

#ifdef PAIR_GPU
// ---------------------------------------------------------------------------------------------------
// Row placement on the device: the algorithm of RowPacker (TABI's Algorithms 1-4) on the flat arrays,
// one CUDA block of 256 threads per packing. The 8 configurations of a row (atlas width | knee,
// left | right, compacting off | on) get 32 threads each: the first one does the sequential parts
// (folding, Algorithm 1), all 32 the per-block and per-texel loops; thread 0 chooses. Same result as
// RowPacker, block for block.
static const int ROW_SH = 1024;                            // positions / blocks of a row staged in shared memory
struct RowPos { int c, w, step, pad; };                    // a position of the order: chart (-1: a guest), its width, compacted step to the block before
struct RowJob {
    int n, AW, g, orient, seed; double S;                  // orient: which orientation rule kRowFlags applies; seed > 0: a randomised variant
    int left;                                              // 1: rows that run out of room stop there and report the first position they did not place
    const int *W, *H, *rowOff, *colOff, *order;            // per scale; order: charts tallest first
    const int *L, *R, *T, *B, *role;                       // block profiles of this packing; role may be null (no guests)
    int *fx, *fy; struct RowPos* pos;                      // [n] per chart: used mirrored / upside down; [n] per position, see RowPos
    int *front, *sfl, *rowV;                               // [AW], [8 * AW], [8 * AW]
    int *sx, *sxa, *sy, *sc, *cAB, *cBA;                   // [8 * n]: x in the fold region, x in the atlas, y, chart, Algorithm 1 flags
    int *px, *py, *prtl, *out;                             // [n] placement by chart; out: fits, rows
};
__device__ inline bool isGuest(const RowJob& j, int c) { return j.role && j.role[c] >= 2; }   // 2: placed with its host, 3: placed on the shelves
__device__ inline unsigned mix(unsigned a, unsigned b) {
    unsigned x = a * 0x9E3779B1u + b * 0x85EBCA6Bu + 0x27D4EB2Fu;
    x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
    return x;
}
// Position i of the order. A randomised variant swaps some neighbours of nearly the same height
// (the pairs (2q + s, 2q + s + 1) with s from the seed), which keeps "tallest first" almost true.
__device__ inline int orderAt(const RowJob& j, int i) {
    if (j.seed <= 0) return j.order[i];
    int s = j.seed & 1, q = (i - s) >> 1, lo = 2 * q + s;
    if (i < s || lo + 1 >= j.n || !(mix(j.seed, q) & 1)) return j.order[i];
    int a = j.order[lo], b = j.order[lo + 1];
    if (10 * (j.H[a] - j.H[b]) > j.H[a]) return j.order[i];   // more than 10% apart: keep
    return i == lo ? b : a;
}
// The block's profiles as placed: upside down if fy, mirrored if fx != mir
__device__ inline int eL(const RowJob& j, int c, bool mir, int r) { int o = j.rowOff[c] + (j.fy[c] ? j.H[c] - 1 - r : r); return (j.fx[c] != 0) != mir ? j.W[c] - j.R[o] : j.L[o]; }
__device__ inline int eR(const RowJob& j, int c, bool mir, int r) { int o = j.rowOff[c] + (j.fy[c] ? j.H[c] - 1 - r : r); return (j.fx[c] != 0) != mir ? j.W[c] - j.L[o] : j.R[o]; }
__device__ inline int eT(const RowJob& j, int c, bool mir, int i) { int o = j.colOff[c] + ((j.fx[c] != 0) != mir ? j.W[c] - 1 - i : i); return j.fy[c] ? j.H[c] - j.B[o] : j.T[o]; }
__device__ inline int eB(const RowJob& j, int c, bool mir, int i) { int o = j.colOff[c] + ((j.fx[c] != 0) != mir ? j.W[c] - 1 - i : i); return j.fy[c] ? j.H[c] - j.T[o] : j.B[o]; }

// A block's columns as placed (upside down if fy, mirrored if fx != mir): the per-chart values are loaded once
struct ColView { const int *T, *B; int step, H; bool fy; };
__device__ inline ColView colView(const RowJob& j, int c, bool mir) {
    ColView v; bool flip = (j.fx[c] != 0) != mir; int at = j.colOff[c] + (flip ? j.W[c] - 1 : 0);
    v.T = j.T + at; v.B = j.B + at; v.step = flip ? -1 : 1; v.H = j.H[c]; v.fy = j.fy[c] != 0;
    return v;
}
__device__ inline int cvTop(const ColView& v, int i) { return v.fy ? v.H - v.B[i * v.step] : v.T[i * v.step]; }
__device__ inline int cvBot(const ColView& v, int i) { return v.fy ? v.H - v.T[i * v.step] : v.B[i * v.step]; }

// STEP_T threads share the rows of one position, so a tall chart does not hold the launch up: a block of 256
// threads takes 256 / STEP_T positions. Launch with the grid of stepGrid().
#ifndef STEP_T
#define STEP_T 8
#endif
static dim3 stepGrid(int n, int nj) { const int P = 256 / STEP_T; return dim3((n + P - 1) / P, nj); }
// orientBlock(): empty area to the bottom and to the right
__global__ void kRowFlags(const RowJob* jobs) {           // STEP_T threads share the lines of a chart (grid of stepGrid()): integer sums, any split
    const RowJob j = jobs[blockIdx.y];
    __shared__ long long sS[256 * 8];
    const int t = threadIdx.x, c = blockIdx.x * (256 / STEP_T) + t / STEP_T, sub = t % STEP_T;
    if (c == 0 && sub == 0) j.out[3] = j.role ? 0 : j.n;   // one past the last position the rows place; with guests kRowSteps finds it
    const bool live = c < j.n && !isGuest(j, c);
    long long top = 0, bot = 0, left = 0, right = 0, tl = 0, tr = 0, bl = 0, br = 0;   // integer sums: FP64 is slow here
    int W = 0, H = 0;
    if (live) {
        W = j.W[c]; H = j.H[c];
        const int* Tc = j.T + j.colOff[c]; const int* Bc = j.B + j.colOff[c]; const int* Lc = j.L + j.rowOff[c]; const int* Rc = j.R + j.rowOff[c];
        for (int i = sub; i < W; i += STEP_T) {
            int tt = Tc[i], u = H - Bc[i];
            top += tt; bot += u; if (2 * i < W) { tl += tt; bl += u; } else { tr += tt; br += u; }
        }
        for (int r = sub; r < H; r += STEP_T) { left += Lc[r]; right += W - Rc[r]; }
    }
    long long* mine = sS + 8 * t;
    mine[0] = top; mine[1] = bot; mine[2] = left; mine[3] = right; mine[4] = tl; mine[5] = tr; mine[6] = bl; mine[7] = br;
    __syncthreads();
    if (sub != 0 || !live) return;
    for (int q = 1; q < STEP_T; q++) { const long long* o = mine + 8 * q; top += o[0]; bot += o[1]; left += o[2]; right += o[3]; tl += o[4]; tr += o[5]; bl += o[6]; br += o[7]; }
    double box = (double)W * H;
    bool fy = top > bot;
    if (fy) { bl = tl; br = tr; }                          // upside down: the area under the block is what was above it
    double lr = (double)(left - right);
    bool fx = lr > 0.1 * box || (fabs(lr) <= 0.1 * box && bl > br);
    // The greedy rows are sensitive to these two choices and no rule is best on every chart set, so a
    // packing is also tried with no reflection at all (1) and with the other mirror choice (2).
    if (j.orient == 1) fy = fx = false;
    if (j.orient == 2) fx = !fx;
    if (j.seed > 0) {                                      // randomised variant: every chart keeps the rule's choice with probability 3/4, per axis
        unsigned h = mix(j.seed * 2654435761u, c);
        if ((h & 3) == 0) fx = !fx;
        if (((h >> 2) & 3) == 0) fy = !fy;
    }
    j.fy[c] = fy; j.fx[c] = fx;
}
// compactedStep(): x distance to the previous block of the order when both are compacted, tops aligned
// compactedStep(): x distance from block a to block c when both are compacted, tops aligned; the blocks used
// mirrored (afx, cfx) or not, upside down as kRowFlags decided
// A share of the rows (every nsub-th, from the sub-th): the largest need found, LO if none. stepEnd() makes the step of it.
__device__ inline int stepPart(const RowJob& j, int c, int a, bool cfx, bool afx, int sub, int nsub) {
    const int Hc = j.H[c], Ha = j.H[a], Wc = j.W[c], Wa = j.W[a], g = j.g; int need = LO;
    // rows of c top to bottom as placed, and the same rows of a: the per-chart values loaded once
    const bool cfy = j.fy[c] != 0, afy = j.fy[a] != 0;
    const int cs = cfy ? -1 : 1, as = afy ? -1 : 1;
    const int* cE = (cfx ? j.R : j.L) + j.rowOff[c] + (cfy ? Hc - 1 : 0); const int* aE = (afx ? j.L : j.R) + j.rowOff[a] + (afy ? Ha - 1 : 0);
    const int qEnd = Hc < Ha + g ? Hc : Ha + g;            // below that no row of a is within the gutter
    for (int q = sub; q < qEnd; q += nsub) {
        int lq = cfx ? Wc - cE[q * cs] : cE[q * cs];
        for (int r = q - g < 0 ? 0 : q - g; r <= q + g && r < Ha; r++) { int v = (afx ? Wa - aE[r * as] : aE[r * as]) + g - lq; if (v > need) need = v; }
    }
    return need;
}
__device__ inline int stepEnd(const RowJob& j, int c, int a, int need) { if (need == LO) need = j.g - j.W[c]; return need < j.W[a] + j.g ? need : j.W[a] + j.g; }
__device__ inline int stepOf(const RowJob& j, int c, int a, bool cfx, bool afx) { return stepEnd(j, c, a, stepPart(j, c, a, cfx, afx, 0, 1)); }
// The same for all 16 cases at once: need[state of a * 4 + state of c], state = mirrored + 2 * upside down.
// One pass over the rows: 4 loads for c and 4 per row of a within the gutter, whatever the number of cases.
__device__ inline void stepsPart(const RowJob& j, int c, int a, int* need, int sub, int nsub) {
    const int Hc = j.H[c], Ha = j.H[a], Wc = j.W[c], Wa = j.W[a], g = j.g;
    const int* cL = j.L + j.rowOff[c]; const int* cR = j.R + j.rowOff[c]; const int* aL = j.L + j.rowOff[a]; const int* aR = j.R + j.rowOff[a];
    for (int k = 0; k < 16; k++) need[k] = LO;
    const int qEnd = Hc < Ha + g ? Hc : Ha + g;
    for (int q = sub; q < qEnd; q += nsub) {
        const int lq[4] = {cL[q], Wc - cR[q], cL[Hc - 1 - q], Wc - cR[Hc - 1 - q]}; int ra[4] = {LO, LO, LO, LO};
        for (int r = q - g < 0 ? 0 : q - g; r <= q + g && r < Ha; r++) {
            int v0 = aR[r], v1 = Wa - aL[r], v2 = aR[Ha - 1 - r], v3 = Wa - aL[Ha - 1 - r];
            if (v0 > ra[0]) ra[0] = v0; if (v1 > ra[1]) ra[1] = v1; if (v2 > ra[2]) ra[2] = v2; if (v3 > ra[3]) ra[3] = v3;
        }
        for (int as = 0; as < 4; as++) if (ra[as] > LO) for (int cs = 0; cs < 4; cs++) { int v = ra[as] + g - lq[cs]; if (v > need[as * 4 + cs]) need[as * 4 + cs] = v; }
    }
}
__device__ inline void stepsAll(const RowJob& j, int c, int a, int* out) {
    stepsPart(j, c, a, out, 0, 1);
    for (int k = 0; k < 16; k++) out[k] = stepEnd(j, c, a, out[k]);
}
__global__ void kRowSteps(const RowJob* jobs) {
    const RowJob j = jobs[blockIdx.y];
    __shared__ int sN[256 * 16];
    const int t = threadIdx.x, i = blockIdx.x * (256 / STEP_T) + t / STEP_T, sub = t % STEP_T;
    int c = -1, p = -1, a = -1; bool all = j.orient >= 3; int* mine = sN + 16 * t;
    if (i < j.n) {
        c = orderAt(j, i);
        if (isGuest(j, c)) c = -1;
        else { p = i - 1; while (p >= 0 && isGuest(j, orderAt(j, p))) p--; if (p >= 0) a = orderAt(j, p); }
    }
    if (c >= 0 && a >= 0) { if (all) stepsPart(j, c, a, mine, sub, STEP_T); else mine[0] = stepPart(j, c, a, j.fx[c] != 0, j.fx[a] != 0, sub, STEP_T); }
    __syncthreads();
    if (sub != 0 || i >= j.n) return;
    RowPos out; out.c = -1; out.w = 0; out.step = 0; out.pad = 0;
    if (c < 0) { j.pos[i] = out; return; }
    out.c = c; out.w = j.W[c];
    if (j.role && (i + 1 == j.n || isGuest(j, orderAt(j, i + 1)))) atomicMax(&j.out[3], i + 1);   // only the end of a run of placed positions can be the last one
    if (all) {                                             // the orientation is chosen by kRowTurn: the step for every case it may choose
        int st[16]; int* out16 = j.cAB + 16 * (size_t)i;   // cAB and cBA together: 16 per position
        if (a >= 0) for (int k = 0; k < 16; k++) { int v = mine[k]; for (int q = 1; q < STEP_T; q++) if (mine[16 * q + k] > v) v = mine[16 * q + k]; st[k] = stepEnd(j, c, a, v); }
        else for (int k = 0; k < 16; k++) st[k] = 0;
        // orient 3: only the mirror is free, upside down stays as kRowFlags decided; orient 4: both are free
        for (int k = 0; k < 16; k++) {
            bool okC = j.orient == 4 || ((k & 3) >> 1) == (j.fy[c] != 0), okA = a < 0 || j.orient == 4 || ((k >> 2) >> 1) == (j.fy[a] != 0);
            out16[k] = okC && okA ? st[k] : HI;
        }
    } else if (a >= 0) { int v = mine[0]; for (int q = 1; q < STEP_T; q++) if (mine[16 * q] > v) v = mine[16 * q]; out.step = stepEnd(j, c, a, v); }
    j.pos[i] = out;
}
// The orientation of every block (mirrored or not, upside down or not) chosen so that the compacted steps along the
// order add up to the least: a shortest path through four states per block. Chunks of the order are 4 x 4 min-plus
// maps (a parallel scan); one thread joins the 256 chunks and walks back, then every chunk writes its blocks' choice
// and step. One block of 256 threads per packing. A case kRowSteps ruled out has step HI.
__device__ inline int addHi(int a, int b) { int v = a + b; return v < HI ? v : HI; }
__global__ void kRowTurn(const RowJob* jobs) {
    const RowJob j = jobs[blockIdx.x];
    if (j.orient < 3) return;
    __shared__ int M[256][16], vin[256][4], sIn[256], sOut[256];
    const int t = threadIdx.x, n = j.n, len = (n + 255) / 256, a = t * len < n ? t * len : n, b = a + len < n ? a + len : n;
    int m[16];                                             // m[s * 4 + e]: least sum from "the block before the chunk in state s" to "its last block in state e"
    for (int k = 0; k < 16; k++) m[k] = (k >> 2) == (k & 3) ? 0 : HI;
    for (int i = a; i < b; i++) {
        if (j.pos[i].c < 0) continue;
        const int* st = j.cAB + 16 * (size_t)i; int nx[16];
        for (int s = 0; s < 4; s++) for (int e = 0; e < 4; e++) {
            int v = HI;
            for (int p = 0; p < 4; p++) { int u = addHi(m[s * 4 + p], st[p * 4 + e]); if (u < v) v = u; }
            nx[s * 4 + e] = v;
        }
        for (int k = 0; k < 16; k++) m[k] = nx[k];
    }
    for (int k = 0; k < 16; k++) M[t][k] = m[k];
    __syncthreads();
    if (t == 0) {
        int v[4] = {0, 0, 0, 0};
        for (int q = 0; q < 256; q++) {
            int w[4];
            for (int e = 0; e < 4; e++) { vin[q][e] = v[e]; w[e] = HI; }
            for (int e = 0; e < 4; e++) for (int p = 0; p < 4; p++) { int u = addHi(v[p], M[q][p * 4 + e]); if (u < w[e]) w[e] = u; }
            for (int e = 0; e < 4; e++) v[e] = w[e];
        }
        int e = 0; for (int q = 1; q < 4; q++) if (v[q] < v[e]) e = q;   // ties: the lower state
        for (int q = 255; q >= 0; q--) {
            sOut[q] = e; int best = 0;
            for (int p = 1; p < 4; p++) if (addHi(vin[q][p], M[q][p * 4 + e]) < addHi(vin[q][best], M[q][best * 4 + e])) best = p;
            sIn[q] = e = best;
        }
    }
    __syncthreads();
    int d[4];                                              // again from the known start, keeping where each state came from
    for (int e = 0; e < 4; e++) d[e] = e == sIn[t] ? 0 : HI;
    for (int i = a; i < b; i++) {
        if (j.pos[i].c < 0) continue;
        const int* st = j.cAB + 16 * (size_t)i; int nd[4], from = 0;
        for (int e = 0; e < 4; e++) {
            int best = 0;
            for (int p = 1; p < 4; p++) if (addHi(d[p], st[p * 4 + e]) < addHi(d[best], st[best * 4 + e])) best = p;
            nd[e] = addHi(d[best], st[best * 4 + e]); from |= best << (2 * e);
        }
        j.sx[i] = from;
        for (int e = 0; e < 4; e++) d[e] = nd[e];
    }
    int e = sOut[t];
    for (int i = b - 1; i >= a; i--) {
        if (j.pos[i].c < 0) continue;
        int from = (j.sx[i] >> (2 * e)) & 3, c = j.pos[i].c;
        j.fx[c] = e & 1; j.fy[c] = e >> 1; j.pos[i].step = j.cAB[16 * (size_t)i + from * 4 + e]; e = from;
    }
}
// Algorithm 3 as a max-plus recurrence: the state is the x of the last block and the ends (plus gutter) of the
// last two; a chunk of the order is a max-plus linear map of that state, so the fold is a parallel scan.
struct FoldState { int X, E1, E2; };
__device__ inline int satLo(int v) { return v < LO / 2 ? LO : v; }
__device__ inline int foldStep(FoldState& s, int step, int w, bool hc, int g, int zero) {
    int a = hc ? satLo(s.X + step) : s.E1, x = a > s.E2 ? a : s.E2;
    if (zero > x) x = zero;
    s.E2 = s.E1; s.E1 = satLo(x + w + g); s.X = x;
    return x;
}
static const int FOLD_CH = 32;                             // positions of the order one thread folds per round
static const int ROW_T = 512, ROW_C = ROW_T / 8;          // threads of a packing's block, and of one configuration (768 needs more registers than a block has)
__global__ void kRows(const RowJob* jobs) {
    const RowJob j = jobs[blockIdx.x];
    __shared__ int sM[8], sEnd[8], sX0[8], sX1[8], sAll[8], sReg[8], sLow[8], r1[ROW_T], r2[ROW_T], r3[ROW_T];
    __shared__ int start, state, rows, kValid, kLtr, kCl, kCr, bestJ, findKnee, top, wpos, active, kCur;   // state: 0 placing, 1 all placed, 2 does not fit
    __shared__ double rD[256];
    __shared__ int cT[256][12], cIn[256][3], cCnt[256], cBase[256], cViol[256], cLast[256], fS[8][3], fNext[8][3], fDone[8];
    __shared__ int aOwn[256], aThru[256], aEdge[256], aIn[256], bOwn[256], bThru[256], bEdge[256], bIn[256];
    // ROW_C threads per configuration; the scans use the first 32 of them (u: their index in the 256-wide tables)
    const int t = threadIdx.x, cfg = t / ROW_C, r = t % ROW_C, u = cfg * 32 + (r & 31), n = j.n, lim = j.out[3], AW = j.AW, g = j.g;   // lim: one past the last position the rows place
    const bool rtl = (cfg >> 1) & 1, hc = cfg & 1;
    for (int x = t; x < AW; x += ROW_T) j.front[x] = 0;
    if (t == 0) {
        start = 0; while (start < lim && j.pos[start].c < 0) start++;
        state = start >= lim ? 1 : 0; rows = 0; kValid = 0; kLtr = 1; kCl = kCr = 0; top = 0;
    }
    __syncthreads();
    while (state == 0) {
        if (t == 0) {                                      // Algorithm 2: the knee's border moves to the last column not below the frontline beside it
            if (kValid && (kLtr ? kCr >= AW : kCl <= 0)) kValid = 0;
            if (kValid) kCur = kLtr ? j.front[kCr] : j.front[kCl - 1];
        }
        __syncthreads();
        if (kValid) {
            int nk = kLtr ? kCl - 1 : kCr;
            for (int x = kCl + t; x < kCr; x += ROW_T) if (j.front[x] >= kCur) { if (kLtr) { if (x > nk) nk = x; } else if (x < nk) nk = x; }
            r1[t] = nk;
        }
        __syncthreads();
        if (t == 0) {
            if (kValid) {
                int nk = r1[0];
                for (int q = 1; q < ROW_T; q++) if (kLtr ? r1[q] > nk : r1[q] < nk) nk = r1[q];
                if (kLtr) kCr = nk + 1; else kCl = nk;
            }
            int a = kLtr ? kCr : 0, c = kLtr ? AW : kCl; bool knee = kValid && c - a > 0;
            for (int q = 0; q < 8; q++) {                  // the fold region of every configuration; empty: it folds nothing
                sX0[q] = q < 4 ? 0 : a; sX1[q] = q < 4 ? AW : (knee ? c : a);
                sM[q] = 0; sEnd[q] = -1; fDone[q] = sX1[q] - sX0[q] <= 0; fS[q][0] = fS[q][1] = fS[q][2] = LO;
            }
            wpos = start; active = 1;
        }
        __syncthreads();
        while (active) {                                   // Algorithm 3, 32 chunks of the order per round
            const int width = sX1[cfg] - sX0[cfg], c0 = wpos + r * FOLD_CH, c1 = c0 + FOLD_CH < lim ? c0 + FOLD_CH : lim;
            const bool work = !fDone[cfg] && r < 32;
            if (work) {                                    // the chunk as a map: where it leaves each unit state, and the constant
                FoldState b[4]; int cnt = 0;
                for (int q = 0; q < 4; q++) { b[q].X = q == 0 ? 0 : LO; b[q].E1 = q == 1 ? 0 : LO; b[q].E2 = q == 2 ? 0 : LO; }
                for (int i = c0; i < c1; i++) {
                    const RowPos ps = j.pos[i];
                    if (ps.c < 0) continue;
                    for (int q = 0; q < 4; q++) foldStep(b[q], ps.step, ps.w, hc, g, q == 3 ? 0 : LO);
                    cnt++;
                }
                for (int q = 0; q < 4; q++) { cT[u][q] = b[q].X; cT[u][4 + q] = b[q].E1; cT[u][8 + q] = b[q].E2; }
                cCnt[u] = cnt;
            }
            __syncthreads();
            if (work && r == 0) {                          // the state every chunk starts from
                int s0 = fS[cfg][0], s1 = fS[cfg][1], s2 = fS[cfg][2], base = sM[cfg];
                for (int q = 0; q < 32; q++) {
                    cIn[u + q][0] = s0; cIn[u + q][1] = s1; cIn[u + q][2] = s2; cBase[u + q] = base;
                    int o[3];
                    for (int e = 0; e < 3; e++) {
                        const int* T = cT[u + q] + 4 * e;
                        int v = T[3], u = satLo(T[0] + s0); if (u > v) v = u;
                        u = satLo(T[1] + s1); if (u > v) v = u;
                        u = satLo(T[2] + s2); if (u > v) v = u;
                        o[e] = v;
                    }
                    s0 = o[0]; s1 = o[1]; s2 = o[2]; base += cCnt[u + q];
                }
                fNext[cfg][0] = s0; fNext[cfg][1] = s1; fNext[cfg][2] = s2;
            }
            __syncthreads();
            if (work) {                                    // the chunk's blocks, up to the first one past the region
                FoldState s; s.X = cIn[u][0]; s.E1 = cIn[u][1]; s.E2 = cIn[u][2];
                int k = cBase[u], viol = -1, last = -1;
                for (int i = c0; i < c1; i++) {
                    const RowPos ps = j.pos[i];
                    if (ps.c < 0) continue;
                    int x = foldStep(s, ps.step, ps.w, hc, g, 0);
                    if (x + ps.w > width) { viol = i; break; }
                    j.sx[cfg * n + k] = x; j.sc[cfg * n + k] = ps.c; k++; last = i;
                }
                cViol[u] = viol; cLast[u] = last; cCnt[u] = k - cBase[u];
            }
            __syncthreads();
            if (work && r == 0) {
                int m = sM[cfg], last = sEnd[cfg]; bool done = false;
                for (int q = 0; q < 32 && !done; q++) { m += cCnt[u + q]; if (cLast[u + q] >= 0) last = cLast[u + q]; done = cViol[u + q] >= 0; }
                sM[cfg] = m; sEnd[cfg] = last;
                if (done || wpos + 32 * FOLD_CH >= lim) fDone[cfg] = 1;
                else for (int e = 0; e < 3; e++) fS[cfg][e] = fNext[cfg][e];
            }
            __syncthreads();
            if (t == 0) { active = 0; for (int q = 0; q < 8; q++) if (!fDone[q]) active = 1; wpos += 32 * FOLD_CH; }
            __syncthreads();
        }
        const int m = sM[cfg], X0 = sX0[cfg], X1 = sX1[cfg];
        const int *rel = j.sx + cfg * n, *ch = j.sc + cfg * n; int *xa = j.sxa + cfg * n, *ya = j.sy + cfg * n, *fl = j.sfl + cfg * AW;
        int *AB = j.cAB + cfg * n, *BA = j.cBA + cfg * n;
        for (int k = r; k < m; k += ROW_C) {               // push every block up to the frontline
            const int c = ch[k], Wc = j.W[c]; const ColView vc = colView(j, c, rtl);
            int X = rtl ? X1 - rel[k] - Wc : X0 + rel[k], y = 0; const int* fr = j.front + X;
            for (int i = 0; i < Wc; i++) { int v = fr[i] - cvTop(vc, i); if (v > y) y = v; }
            xa[k] = X; ya[k] = y;
            if (k == 0 || !hc) continue;                   // "detecting interlocking charts" for the pair (k - 1, k); without compacting no two blocks share a column
            const int a = ch[k - 1], Wa = j.W[a], dx = rel[k] - rel[k - 1]; const ColView pc = colView(j, c, false), pa = colView(j, a, false);
            bool shared = false, aAbove = true, bAbove = true;
            // only the columns of c within the gutter of a column of a; both answers known: nothing can change them
            int q0 = -dx - g < 0 ? 0 : -dx - g, q1 = Wa - 1 - dx + g < Wc - 1 ? Wa - 1 - dx + g : Wc - 1;
            for (int q = q0; q <= q1 && (aAbove || bAbove); q++) {
                int tq = cvTop(pc, q), bq = cvBot(pc, q);
                for (int i = q + dx - g < 0 ? 0 : q + dx - g; i <= q + dx + g && i < Wa; i++) {
                    shared = true;
                    if (cvBot(pa, i) + g > tq) aAbove = false;
                    if (bq + g > cvTop(pa, i)) bAbove = false;
                }
            }
            AB[k] = shared && !aAbove; BA[k] = shared && !bAbove;
        }
        __syncthreads();
        // Algorithm 1 has one fixed point: a block takes the largest y that reaches it through interlocked
        // neighbours, to the left through AB and to the right through BA: two segmented max scans.
        const bool scan = hc && r < 32; const int len = (m + 31) / 32, k0 = r * len < m ? r * len : m, k1 = k0 + len < m ? k0 + len : m;
        if (scan) {
            int own = LO, thru = 1;
            for (int k = k1 - 1; k >= k0; k--) { int v = ya[k]; if (k + 1 < k1) { if (AB[k + 1]) { if (own > v) v = own; } else thru = 0; } own = v; }
            aOwn[u] = own; aThru[u] = thru; aEdge[u] = k0 > 0 && k0 < m ? AB[k0] : 0;
            own = LO; thru = 1;
            for (int k = k0; k < k1; k++) { int v = ya[k]; if (k > k0) { if (BA[k]) { if (own > v) v = own; } else thru = 0; } own = v; }
            bOwn[u] = own; bThru[u] = thru; bEdge[u] = k0 > 0 && k0 < m ? BA[k0] : 0;
        }
        int* rv = j.rowV + cfg * AW;                       // what the row's blocks need per column, before the gutter is added sideways
        if (m > 0) for (int x = r; x < AW; x += ROW_C) rv[x] = 0;
        __syncthreads();
        if (hc && r == 0) {
            int out = LO;
            for (int q = 31; q >= 0; q--) { int in = q < 31 && aEdge[u + q + 1] ? out : LO; aIn[u + q] = in; out = aThru[u + q] && in > aOwn[u + q] ? in : aOwn[u + q]; }
            out = LO;
            for (int q = 0; q < 32; q++) { int in = q > 0 && bEdge[u + q] ? out : LO; bIn[u + q] = in; out = bThru[u + q] && in > bOwn[u + q] ? in : bOwn[u + q]; }
        }
        __syncthreads();
        if (scan) {
            int prev = aIn[u], f = 1;                      // to the left; the result waits in AB (f: the edge to the right lets a value through)
            for (int k = k1 - 1; k >= k0; k--) { int v = ya[k]; if (f && prev > v) v = prev; f = AB[k]; AB[k] = v; prev = v; }
            prev = bIn[u];
            for (int k = k0; k < k1; k++) { int v = ya[k]; if ((k == k0 || BA[k]) && prev > v) v = prev; prev = v; int z = AB[k]; ya[k] = z > v ? z : v; }
        }
        __syncthreads();
        int low = 0;
        for (int k = r; k < m; k += ROW_C) {               // the row's blocks lower the frontline: one atomic per texel column
            const int c = ch[k], y = ya[k], Wc = j.W[c]; const ColView vc = colView(j, c, rtl); int* out = rv + xa[k];
            if (y + vc.H > low) low = y + vc.H;
            if (hc) for (int i = 0; i < Wc; i++) atomicMax(&out[i], y + cvBot(vc, i) + g);
            else for (int i = 0; i < Wc; i++) { int v = y + cvBot(vc, i) + g; out[i] = v > 0 ? v : 0; }   // without compacting no two blocks share a column
        }
        r1[t] = low;
        __syncthreads();
        int all = 0, reg = 0;
        if (m > 0) for (int x = r; x < AW; x += ROW_C) {   // new frontline: the old one or a block within the gutter
            int v = j.front[x];
            for (int xx = x - g < 0 ? 0 : x - g; xx <= x + g && xx < AW; xx++) if (rv[xx] > v) v = rv[xx];
            fl[x] = v;
            if (v > all) all = v;
            if (x >= X0 && x < X1 && v > reg) reg = v;
        }
        r2[t] = all; r3[t] = reg;
        __syncthreads();
        if (r == 0) {
            int a = 0, b = 0, c = 0;
            for (int q = 0; q < ROW_C; q++) { if (r1[t + q] > a) a = r1[t + q]; if (r2[t + q] > b) b = r2[t + q]; if (r3[t + q] > c) c = r3[t + q]; }
            sLow[cfg] = a; sAll[cfg] = b; sReg[cfg] = c;
        }
        __syncthreads();
        if (t == 0) {                                      // Algorithm 4: the best configuration of the row
            int best = -1; findKnee = 0;
            for (int o = 0; o < 2; o++) {
                int pick = -1;
                for (int d = 0; d < 2; d++) {
                    int off = o * 4 + d * 2, on = off + 1, e = sM[on] > 0 && (sM[off] == 0 || sEnd[on] > sEnd[off]) ? on : off;
                    if (sM[e] == 0) continue;
                    int s = o ? sReg[e] : sAll[e], sb = pick < 0 ? 0 : (o ? sReg[pick] : sAll[pick]);
                    if (pick < 0 || s < sb) pick = e;
                }
                if (o == 0) { best = pick; findKnee = 1; }
                else if (pick >= 0 && (best < 0 || sAll[pick] < sAll[best])) { best = pick; findKnee = 0; }
            }
            if (best < 0 || sLow[best] > AW) state = 2;
            else bestJ = best;
        }
        __syncthreads();
        if (state == 0) {
            for (int x = t; x < AW; x += ROW_T) j.front[x] = j.sfl[bestJ * AW + x];
            const int* bc = j.sc + bestJ * n; const int* bx = j.sxa + bestJ * n; int mb = sM[bestJ];
            for (int k = t; k < mb; k += ROW_T) { int c = bc[k]; j.px[c] = bx[k]; j.py[c] = j.sy[bestJ * n + k]; j.prtl[c] = (bestJ >> 1) & 1; }
            double bestD = 0; int at = -1;                 // largest height drop of the row: every thread over its share of the blocks
            if (findKnee && t < 256) for (int k = t; k + 1 < mb; k += 256) {
                double tall = j.H[bc[k]] / j.S, diff = tall - j.H[bc[k + 1]] / j.S;
                if (diff >= 0.1 * AW && diff >= 0.2 * tall && diff > bestD) { bestD = diff; at = k; }
            }
            if (t < 256) { rD[t] = bestD; r1[t] = at; }
        }
        __syncthreads();
        if (t == 0 && state == 0) {
            if (findKnee) {                                // the first block with the largest drop, as a single pass would find it
                double bestD = 0; int at = -1;
                for (int q = 0; q < 256; q++) if (r1[q] >= 0 && (rD[q] > bestD || (rD[q] == bestD && at >= 0 && r1[q] < at))) { bestD = rD[q]; at = r1[q]; }
                kValid = at >= 0;
                if (at >= 0) {
                    int c = j.sc[bestJ * n + at], x = j.sxa[bestJ * n + at];
                    kLtr = !((bestJ >> 1) & 1); kCl = x - g < 0 ? 0 : x - g; kCr = x + j.W[c] + g > AW ? AW : x + j.W[c] + g;
                }
            }
            start = sEnd[bestJ] + 1; rows++; top = sAll[bestJ];
            while (start < lim && j.pos[start].c < 0) start++;
            if (start >= lim) state = 1;
        }
        __syncthreads();
    }
    if (t == 0) { j.out[0] = state == 1 ? 1 : j.left ? 2 : 0; j.out[1] = state == 1 || !j.left ? rows : start; j.out[2] = top; }   // 2: placed up to position out[1]   // top: the highest point of the frontline
}
static size_t rowScratch(size_t per, int AW) { return 6 * per + 17 * (size_t)AW + 6 * 8 * per + 3 * per + 4; }
static void layoutRowJob(RowJob& j, int* p, size_t per, int AW) {    // the job's working arrays inside one buffer
    j.fx = p; p += per; j.fy = p; p += per; j.pos = (RowPos*)p; p += 4 * per; j.front = p; p += AW; j.sfl = p; p += 8 * (size_t)AW; j.rowV = p; p += 8 * (size_t)AW;
    j.sx = p; p += 8 * per; j.sxa = p; p += 8 * per; j.sy = p; p += 8 * per; j.sc = p; p += 8 * per; j.cAB = p; p += 8 * per; j.cBA = p; p += 8 * per;
    j.px = p; p += per; j.py = p; p += per; j.prtl = p; p += per; j.out = p;
}
// All given scales without pairing in one launch (profiles copied from the host for now): fits per scale
static vector<int> rowsBatchOnDevice(vector<shared_ptr<Scaled>>& scales, int AW, int g, const vector<double>& S, double& kernelMs) {
    int ns = scales.size(), n = scales[0]->sh.size();
    vector<int> W, H, row, col, order, L, R, T, B;
    vector<size_t> at(ns);
    for (int s = 0; s < ns; s++) {
        Scaled& sc = *scales[s]; sc.prep(g); sc.flatBase();
        vector<int> ord(n); for (int c = 0; c < n; c++) ord[c] = c;
        stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return sc.sh[a].H != sc.sh[b].H ? sc.sh[a].H > sc.sh[b].H : sc.sh[a].W > sc.sh[b].W; });
        at[s] = W.size(); int r0 = L.size(), c0 = T.size();
        W.insert(W.end(), sc.fW.begin(), sc.fW.end()); H.insert(H.end(), sc.fH.begin(), sc.fH.end()); order.insert(order.end(), ord.begin(), ord.end());
        for (int c = 0; c < n; c++) { row.push_back(r0 + sc.fRow[c]); col.push_back(c0 + sc.fCol[c]); }
        L.insert(L.end(), sc.fL.begin(), sc.fL.end()); R.insert(R.end(), sc.fR.begin(), sc.fR.end()); T.insert(T.end(), sc.fT.begin(), sc.fT.end()); B.insert(B.end(), sc.fB.begin(), sc.fB.end());
    }
    DevBuf dW, dH, dRow, dCol, dOrder, dL, dR, dT, dB, buf, jobBuf;
    dW.set(W); dH.set(H); dRow.set(row); dCol.set(col); dOrder.set(order); dL.set(L); dR.set(R); dT.set(T); dB.set(B);
    size_t per = n, each = rowScratch(per, AW);
    buf.reserve(each * ns, 0);
    vector<RowJob> jobs(ns);
    for (int s = 0; s < ns; s++) {
        RowJob& j = jobs[s]; j = RowJob{}; j.n = n; j.AW = AW; j.g = g; j.S = S[s];
        j.W = dW.p + at[s]; j.H = dH.p + at[s]; j.rowOff = dRow.p + at[s]; j.colOff = dCol.p + at[s]; j.order = dOrder.p + at[s];
        j.L = dL.p; j.R = dR.p; j.T = dT.p; j.B = dB.p; j.role = nullptr;
        layoutRowJob(j, buf.p + each * s, per, AW);
    }
    jobBuf.reserve((sizeof(RowJob) * ns + 3) / 4, 0);
    CK(cudaMemcpy(jobBuf.p, jobs.data(), sizeof(RowJob) * ns, cudaMemcpyHostToDevice));
    const RowJob* dj = (const RowJob*)jobBuf.p; dim3 grid((n + 255) / 256, ns);
    CK(cudaDeviceSynchronize()); double w0 = omp_get_wtime();
    kRowFlags<<<stepGrid(n, ns), 256>>>(dj); kRowSteps<<<stepGrid(n, ns), 256>>>(dj); kRows<<<ns, ROW_T>>>(dj);
    CK(cudaDeviceSynchronize()); kernelMs = 1e3 * (omp_get_wtime() - w0);
    vector<int> fits(ns);
    for (int s = 0; s < ns; s++) { int out[2]; CK(cudaMemcpy(out, jobs[s].out, sizeof(out), cudaMemcpyDeviceToHost)); fits[s] = out[0]; }
    return fits;
}
struct RowsOut { bool ok = false; int rows = 0; vector<int> px, py, prtl; };
// One packing: the profiles are device arrays in the scale's flat layout (the base ones, or a pairing's)
static RowsOut rowsOnDevice(Scaled& sc, const int* L, const int* R, const int* T, const int* B, const int* role, int AW, int g, double S) {
    int n = sc.sh.size(); sc.flatToDevice();
    DevBuf buf, jobBuf; size_t per = (size_t)n, total = rowScratch(per, AW);
    buf.reserve(total, 0);
    RowJob j{}; j.n = n; j.AW = AW; j.g = g; j.S = S;
    j.W = sc.dfW.p; j.H = sc.dfH.p; j.rowOff = sc.dfRow.p; j.colOff = sc.dfCol.p; j.order = sc.dfRowOrder.p;
    j.L = L; j.R = R; j.T = T; j.B = B; j.role = role;
    layoutRowJob(j, buf.p, per, AW);
    jobBuf.reserve((sizeof(RowJob) + 3) / 4, 0);
    CK(cudaMemcpy(jobBuf.p, &j, sizeof(RowJob), cudaMemcpyHostToDevice));
    const RowJob* dj = (const RowJob*)jobBuf.p; dim3 grid((n + 255) / 256, 1);
    double w0 = omp_get_wtime();
    kRowFlags<<<stepGrid(n, 1), 256>>>(dj);
    kRowSteps<<<stepGrid(n, 1), 256>>>(dj);
    if (g_prof) CK(cudaDeviceSynchronize());
    double w1 = omp_get_wtime();
    kRows<<<1, ROW_T>>>(dj);
    CK(cudaGetLastError());
    if (g_prof) { CK(cudaDeviceSynchronize()); g_time[13] += w1 - w0; g_time[14] += omp_get_wtime() - w1; }
    RowsOut o; int out[2]; o.px.resize(n); o.py.resize(n); o.prtl.resize(n);
    CK(cudaMemcpy(out, j.out, sizeof(out), cudaMemcpyDeviceToHost));
    o.ok = out[0]; o.rows = out[1];
    if (o.ok && n) {
        CK(cudaMemcpy(o.px.data(), j.px, per * sizeof(int), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(o.py.data(), j.py, per * sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o.prtl.data(), j.prtl, per * sizeof(int), cudaMemcpyDeviceToHost));
    }
    return o;
}
#endif

// Who sits in whom, in which orientation, from which side, taken in which round: a pairing found at one
// scale, to be replayed at another one (same choices, positions fitted again)
struct Plan { vector<int> host, o, side, round, off; int rounds = 0, guests = 0; double S = 0; };   // off: offset along the side, at scale S

struct FlatPairing {
    Scaled& sc; const Params& pr; int n, guests = 0;
    vector<int> hL, hR, hT, hB, role, gHost, gO, gDx, gDy, gSide, gRound;  // the result, on the host
    FlatPairing(Scaled& s, const Params& p) : sc(s), pr(p), n(s.sh.size()) { sc.prep(pr.g); sc.flatBase(); sc.flatGuestLayout(); if (getenv("PAIR_SELFTEST")) selfTest(); }
    void selfTest() {                                      // guestLine() against the shapes turnShape() makes
        Flat f = base();
        long long bad = 0, all = 0;
        for (int c = 0; c < n; c++) for (int o = 0; o < 8; o++) {
            const Shape& t = sc.orientations(c)[o];
            for (int q = 0; q < t.H; q++) { bad += guestLine(f, c, o, 0, q) != t.L[q]; bad += guestLine(f, c, o, 1, q) != t.R[q]; all += 2; }
            for (int i = 0; i < t.W; i++) { bad += guestLine(f, c, o, 2, i) != t.T[i]; bad += guestLine(f, c, o, 3, i) != t.B[i]; all += 2; }
        }
        fprintf(stderr, "self-test: %lld of %lld oriented lines differ\n", bad, all);
    }

    Flat base() const {                                    // the per-scale part, host memory
        Flat f{}; f.n = n; f.g = pr.g; f.tries = pr.tries; f.spread = pr.spread;
        f.W = sc.fW.data(); f.H = sc.fH.data(); f.rowOff = sc.fRow.data(); f.colOff = sc.fCol.data();
        f.bL = sc.fL.data(); f.bR = sc.fR.data(); f.bT = sc.fT.data(); f.bB = sc.fB.data();
        f.gW = sc.fgW.data(); f.gH = sc.fgH.data(); f.gRow = sc.fgRow.data(); f.gCol = sc.fgCol.data();
        return f;
    }
    void runOnHost() {
        int k = pr.k; size_t nk = (size_t)n * k;
        hL = sc.fL; hR = sc.fR; hT = sc.fT; hB = sc.fB;
        role.assign(n, 0); gHost.assign(n, -1); gO.assign(n, 0); gDx.assign(n, 0); gDy.assign(n, 0); gSide.assign(n, 0); gRound.assign(n, 0);
        vector<int> fS(n);
        vector<int> cursor(n, -1), tried(n, 0), wasCursor(n), wasTried(n), cand(nk), cnt(n), pKey(nk), pOs(nk), pDx(nk), pDy(nk),
                    prop(n), fO(n), fDx(n), fDy(n), x1(n), y1(n), target(n), head(n), next(n), taken(n),
                    wL(hL.size()), wR(hL.size()), wT(hT.size()), wB(hT.size());
        Flat f = base(); f.k = k;
        f.order = sc.hosts.data(); f.cavS = sc.fCav.data(); f.box = sc.fBox.data(); f.need = sc.fNeed.data();
        f.hL = hL.data(); f.hR = hR.data(); f.hT = hT.data(); f.hB = hB.data(); f.wL = wL.data(); f.wR = wR.data(); f.wT = wT.data(); f.wB = wB.data();
        f.role = role.data(); f.cursor = cursor.data(); f.tried = tried.data(); f.wasCursor = wasCursor.data(); f.wasTried = wasTried.data();
        f.cand = cand.data(); f.cnt = cnt.data(); f.pKey = pKey.data(); f.pOs = pOs.data(); f.pDx = pDx.data(); f.pDy = pDy.data();
        f.prop = prop.data(); f.fO = fO.data(); f.fDx = fDx.data(); f.fDy = fDy.data(); f.x1 = x1.data(); f.y1 = y1.data();
        f.target = target.data(); f.head = head.data(); f.next = next.data(); f.taken = taken.data();
        f.gHost = gHost.data(); f.gO = gO.data(); f.gDx = gDx.data(); f.gDy = gDy.data(); f.fS = fS.data(); f.gSide = gSide.data(); f.gRound = gRound.data();
        if (sc.fgL.empty()) {                              // the 8 orientations of every chart, once per scale
            sc.fgL.resize(sc.fgRows); sc.fgR.resize(sc.fgRows); sc.fgT.resize(sc.fgCols); sc.fgB.resize(sc.fgCols);
            f.gL = sc.fgL.data(); f.gR = sc.fgR.data(); f.gT = sc.fgT.data(); f.gB = sc.fgB.data();
            #pragma omp parallel for schedule(dynamic, 256)
            for (int gi = 0; gi < n * 8; gi++) orientStep(f, gi);
        }
        f.gL = sc.fgL.data(); f.gR = sc.fgR.data(); f.gT = sc.fgT.data(); f.gB = sc.fgB.data();
        for (int round = 0; round < pr.rounds; round++) {
            int proposals = 0; f.round = round;
            #pragma omp parallel for schedule(dynamic, 256)
            for (int c = 0; c < n; c++) { candidateStep(f, c); widenStep(f, c); }
            #pragma omp parallel for schedule(dynamic, 16)
            for (int c = 0; c < n; c++) for (int j = 0; j < cnt[c]; j++) {
                int p = c * k + j; pKey[p] = INT_MAX;
                for (int t = 0; t < 32; t++) { int key, dx, dy; fitStep(f, c, cand[p], t, key, dx, dy); if (key < pKey[p]) { pKey[p] = key; pOs[p] = t; pDx[p] = dx; pDy[p] = dy; } }
            }
            for (int c = 0; c < n; c++) { pickStep(f, c); proposals += prop[c] >= 0; }
            if (!proposals) break;
            fill(target.begin(), target.end(), 0); fill(head.begin(), head.end(), -1);
            for (int c = 0; c < n; c++) targetStep(f, c);
            for (int c = 0; c < n; c++) linkStep(f, c);
            for (int c = 0; c < n; c++) decideStep(f, c);
            for (int c = 0; c < n; c++) mergeStep(f, c);
        }
    }
#ifdef PAIR_GPU
    DevBuf dL, dR, dT, dB, wL, wR, wT, wB, big, small;      // on the device after runOnDevice(); big: 5 arrays of n * k, small: 24 arrays of n
    bool onDevice = false;
    const int* devRole() const { return small.p; }
    void runOnDevice() {
        onDevice = true;
        int k = pr.k; size_t nk = (size_t)n * k; sc.flatToDevice();
        size_t rows = sc.fL.size(), cols = sc.fT.size();
        dL.copyOf(sc.dfL, rows, rows); dR.copyOf(sc.dfR, rows, rows); dT.copyOf(sc.dfT, cols, cols); dB.copyOf(sc.dfB, cols, cols);
        wL.reserve(rows, 0); wR.reserve(rows, 0); wT.reserve(cols, 0); wB.reserve(cols, 0);
        big.reserve(5 * nk, 0); small.reserve(24 * (size_t)n, 0);
        auto S = [&](int i) { return small.p + (size_t)i * n; };
        CK(cudaMemset(S(0), 0, 2 * (size_t)n * sizeof(int)));          // role, tried
        CK(cudaMemset(S(2), 0xff, (size_t)n * sizeof(int)));           // cursor = -1
        int* count = S(20);
        Flat f{}; f.n = n; f.g = pr.g; f.k = k; f.tries = pr.tries; f.spread = pr.spread;
        f.W = sc.dfW.p; f.H = sc.dfH.p; f.rowOff = sc.dfRow.p; f.colOff = sc.dfCol.p; f.bL = sc.dfL.p; f.bR = sc.dfR.p; f.bT = sc.dfT.p; f.bB = sc.dfB.p;
        f.order = sc.dfOrder.p; f.cavS = sc.dfCav.p; f.box = sc.dfBox.p; f.need = sc.dfNeed.p;
        f.hL = dL.p; f.hR = dR.p; f.hT = dT.p; f.hB = dB.p; f.wL = wL.p; f.wR = wR.p; f.wT = wT.p; f.wB = wB.p;
        f.gW = sc.dgW.p; f.gH = sc.dgH.p; f.gRow = sc.dgRow.p; f.gCol = sc.dgCol.p; f.gL = sc.dgL.p; f.gR = sc.dgR.p; f.gT = sc.dgT.p; f.gB = sc.dgB.p;
        f.role = S(0); f.tried = S(1); f.cursor = S(2); f.wasCursor = S(3); f.wasTried = S(4); f.cnt = S(5);
        f.cand = big.p; f.pKey = big.p + nk; f.pOs = big.p + 2 * nk; f.pDx = big.p + 3 * nk; f.pDy = big.p + 4 * nk;
        f.prop = S(6); f.fO = S(7); f.fDx = S(8); f.fDy = S(9); f.x1 = S(10); f.y1 = S(11);
        f.target = S(12); f.head = S(13); f.next = S(14); f.taken = S(15); f.gHost = S(16); f.gO = S(17); f.gDx = S(18); f.gDy = S(19); f.fS = S(21); f.gSide = S(22); f.gRound = S(23);
        if (!sc.guestsOnDevice) { sc.guestsOnDevice = true; kOrient<<<(n * 8 + 255) / 256, 256>>>(f); }   // once per scale
        int grid = (n + 255) / 256;
        for (int round = 0; round < pr.rounds; round++) {
            int proposals = 0; f.round = round;
            CK(cudaMemset(count, 0, sizeof(int)));
            kCandidates<<<grid, 256>>>(f);
            kWiden<<<grid, 256>>>(f);
            kFit<<<(unsigned)nk, 32>>>(f);
            kPick<<<grid, 256>>>(f, count);
            CK(cudaMemcpy(&proposals, count, sizeof(int), cudaMemcpyDeviceToHost));
            if (!proposals) break;
            CK(cudaMemset(f.target, 0, (size_t)n * sizeof(int))); CK(cudaMemset(f.head, 0xff, (size_t)n * sizeof(int)));
            kTarget<<<grid, 256>>>(f); kLink<<<grid, 256>>>(f); kDecide<<<grid, 256>>>(f); kMerge<<<grid, 256>>>(f);
        }
        CK(cudaGetLastError());
        hL.resize(rows); hR.resize(rows); hT.resize(cols); hB.resize(cols); role.resize(n); gHost.resize(n); gO.resize(n); gDx.resize(n); gDy.resize(n); gSide.resize(n); gRound.resize(n);
        auto get = [&](vector<int>& v, const int* p) { if (!v.empty()) CK(cudaMemcpy(v.data(), p, v.size() * sizeof(int), cudaMemcpyDeviceToHost)); };
        get(hL, dL.p); get(hR, dR.p); get(hT, dT.p); get(hB, dB.p); get(role, f.role); get(gHost, f.gHost); get(gO, f.gO); get(gDx, f.gDx); get(gDy, f.gDy); get(gSide, f.gSide); get(gRound, f.gRound);
    }
#endif
    Plan plan() const {                                    // what this run decided
        Plan p; p.host.assign(n, -1); p.o = gO; p.side = gSide; p.round = gRound;
        for (int c = 0; c < n; c++) if (role[c] == 2) { p.host[c] = gHost[c]; p.rounds = max(p.rounds, gRound[c] + 1); p.guests++; }
        return p;
    }
    // Replay a plan at this scale, round by round: every guest is fitted again into its host from the
    // same side in the same orientation; one that no longer fits, or now overlaps a larger guest of its
    // round, stays a block of its own. (Host loops; few charts are involved.)
    void runReplay(const Plan& pl) {
        hL = sc.fL; hR = sc.fR; hT = sc.fT; hB = sc.fB;
        role.assign(n, 0); gHost.assign(n, -1); gO.assign(n, 0); gDx.assign(n, 0); gDy.assign(n, 0); gSide.assign(n, 0); gRound.assign(n, 0);
        vector<int> wL(hL.size()), wR(hL.size()), wT(hT.size()), wB(hT.size()), prop(n, -1), fO(n), fS(n), fDx(n), fDy(n), x1(n), y1(n),
                    target(n, 0), head(n, -1), next(n), taken(n, 0), cursor(n), tried(n), wasCursor(n), wasTried(n);
        if (sc.fgL.size() != sc.fgRows) { sc.fgL.resize(sc.fgRows); sc.fgR.resize(sc.fgRows); sc.fgT.resize(sc.fgCols); sc.fgB.resize(sc.fgCols); sc.fgDone.assign((size_t)n * 8, 0); }
        if (sc.fgDone.empty()) sc.fgDone.assign((size_t)n * 8, 1);             // a full host run filled every line
        Flat f = base();
        f.box = sc.fBox.data(); f.hL = hL.data(); f.hR = hR.data(); f.hT = hT.data(); f.hB = hB.data(); f.wL = wL.data(); f.wR = wR.data(); f.wT = wT.data(); f.wB = wB.data();
        f.gL = sc.fgL.data(); f.gR = sc.fgR.data(); f.gT = sc.fgT.data(); f.gB = sc.fgB.data();
        f.role = role.data(); f.cursor = cursor.data(); f.tried = tried.data(); f.wasCursor = wasCursor.data(); f.wasTried = wasTried.data();
        f.prop = prop.data(); f.fO = fO.data(); f.fS = fS.data(); f.fDx = fDx.data(); f.fDy = fDy.data(); f.x1 = x1.data(); f.y1 = y1.data();
        f.target = target.data(); f.head = head.data(); f.next = next.data(); f.taken = taken.data();
        f.gHost = gHost.data(); f.gO = gO.data(); f.gDx = gDx.data(); f.gDy = gDy.data(); f.gSide = gSide.data(); f.gRound = gRound.data();
        vector<vector<int>> byRound(pl.rounds);
        for (int c = 0; c < n; c++) if (pl.host[c] >= 0) byRound[pl.round[c]].push_back(c);
        for (int r = 0; r < pl.rounds; r++) {
            f.round = r;
            for (int c : byRound[r]) {
                int h = pl.host[c], o = pl.o[c], gi = c * 8 + o, key, dx, dy;
                if (!sc.fgDone[gi]) { sc.fgDone[gi] = 1; orientStep(f, gi); }
                widenStep(f, h);
                fitStep(f, c, h, o * 4 + pl.side[c], key, dx, dy);
                if (key == INT_MAX) continue;
                prop[c] = h; fO[c] = o; fS[c] = pl.side[c]; fDx[c] = dx; fDy[c] = dy; x1[c] = dx + sc.fgW[gi]; y1[c] = dy + sc.fgH[gi];
                next[c] = head[h]; head[h] = c;
            }
            for (int c : byRound[r]) decideStep(f, c);
            for (int c : byRound[r]) mergeStep(f, c);
            for (int c : byRound[r]) { head[pl.host[c]] = -1; prop[c] = -1; taken[c] = 0; }
        }
    }
    const Plan* replay = nullptr;
    // owned: the blocks that took guests; out: every block of the packing, in chart order
    void run(vector<Block>& owned, vector<const Block*>& out) {
        {
            Timer t(2);
            if (replay) runReplay(*replay);
#ifdef PAIR_GPU
            else if (g_gpu) runOnDevice();
#endif
            else runOnHost();
        }
        Timer t(3);
        const vector<Block>& single = sc.singles();
        vector<int> slot(n, -1); int nOwned = 0;
        for (int c = 0; c < n; c++) if (role[c] == 1) slot[c] = nOwned++;
        owned.resize(nOwned);
        #pragma omp parallel for schedule(dynamic, 16)
        for (int c = 0; c < n; c++) if (role[c] == 1) {
            Block& b = owned[slot[c]]; const Shape& s0 = sc.sh[c];
            b.mem = {{c, -1, 0, 0}}; b.sh.W = s0.W; b.sh.H = s0.H;
            b.sh.L.assign(hL.begin() + sc.fRow[c], hL.begin() + sc.fRow[c] + s0.H); b.sh.R.assign(hR.begin() + sc.fRow[c], hR.begin() + sc.fRow[c] + s0.H);
            b.sh.T.assign(hT.begin() + sc.fCol[c], hT.begin() + sc.fCol[c] + s0.W); b.sh.B.assign(hB.begin() + sc.fCol[c], hB.begin() + sc.fCol[c] + s0.W);
        }
        for (int c = 0; c < n; c++) if (role[c] == 2) { owned[slot[gHost[c]]].mem.push_back({c, gO[c], gDx[c], gDy[c]}); guests++; }
        #pragma omp parallel for schedule(dynamic, 16)
        for (int i = 0; i < nOwned; i++) { orientBlock(owned[i]); owned[i].mir = mirrorShape(owned[i].sh); }
        for (int c = 0; c < n; c++) if (role[c] != 2) out.push_back(role[c] == 1 ? &owned[slot[c]] : &single[c]);
    }
};

struct Place { int x = 0, y = 0; bool mirror = false; };
struct Knee { bool valid = false, ltr = true; int cl = 0, cr = 0; };

static Shape flipShape(const Shape& s) {                   // upside down
    Shape f = s;
    reverse(f.L.begin(), f.L.end()); reverse(f.R.begin(), f.R.end());
    for (int c = 0; c < s.W; c++) if (s.B[c] > s.T[c]) { f.T[c] = s.H - s.B[c]; f.B[c] = s.H - s.T[c]; }
    return f;
}
// TABI appendix A, "Computing Chart Orientations": move the empty area to the bottom and to the right.
static void orientBlock(Block& b) {
    auto emptyAreas = [](const Shape& s, double& top, double& bot, double& left, double& right, double& bl, double& br) {
        top = bot = left = right = bl = br = 0;
        for (int c = 0; c < s.W; c++) {
            bool none = s.B[c] <= s.T[c]; double under = none ? s.H : s.H - s.B[c];
            top += none ? 0 : s.T[c]; bot += under; (2 * c < s.W ? bl : br) += under;
        }
        for (int r = 0; r < s.H; r++) { bool none = s.R[r] <= s.L[r]; left += none ? 0 : s.L[r]; right += none ? s.W : s.W - s.R[r]; }
    };
    double top, bot, left, right, bl, br, box = (double)b.sh.W * b.sh.H;
    emptyAreas(b.sh, top, bot, left, right, bl, br);
    if (top > bot) { b.sh = flipShape(b.sh); b.fy = true; emptyAreas(b.sh, top, bot, left, right, bl, br); }
    if (left - right > 0.1 * box || (fabs(left - right) <= 0.1 * box && bl > br)) { b.sh = mirrorShape(b.sh); b.fx = true; }
}

struct Eval { int end = -1; vector<int> x, y, fl; int scoreAll = 0, scoreRegion = 0, low = 0; };

// The rows are placed the way TABI does it (Sec. 4.1.2, 4.1.3, 4.2 and Algorithms 1-4), on the blocks'
// texel profiles: per row 2 directions x (atlas width | knee concavity) x compacting on / off.
struct RowPacker {
    const vector<const Block*>& b; int AW, g; double S; vector<Place> place; int rows = 0, reach = 0, placed = 0;   // reach: lowest texel used, placed: blocks placed before stopping
    vector<int> step;                                      // x distance from block i-1 to block i when compacted
    RowPacker(const vector<const Block*>& blocks, int aw, int gut, double s) : b(blocks), AW(aw), g(gut), S(s), place(blocks.size()), step(blocks.size(), 0) {
        for (size_t i = 1; i < b.size(); i++) step[i] = compactedStep(i);
    }
    // Sec. 4.1.2: tops aligned, block i moves toward block i-1 until their row profiles meet
    int compactedStep(int i) const {
        const Shape& a = b[i - 1]->sh; const Shape& c = b[i]->sh; int need = LO;
        for (int q = 0; q < c.H; q++) {
            if (c.R[q] <= c.L[q]) continue;
            for (int r = max(0, q - g); r <= min(a.H - 1, q + g); r++) if (a.R[r] > a.L[r]) need = max(need, a.R[r] + g - c.L[q]);
        }
        if (need == LO) need = g - c.W;                    // no rows in common
        return min(a.W + g, need);
    }
    // Algorithm 3: positions relative to the fold region, left to right; returns the last block of the row
    int foldRow(int start, int width, bool hc, vector<int>& x) const {
        int n = b.size(), c = start; x.clear();
        for (; c < n; c++) {
            int xc = 0;
            if (c > start) {
                xc = x[c - 1 - start] + (hc ? step[c] : b[c - 1]->sh.W + g);
                if (c - 2 >= start) xc = max(xc, x[c - 2 - start] + b[c - 2]->sh.W + g);   // interactions stay pairwise
                xc = max(xc, 0);
            }
            if (xc + b[c]->sh.W > width) break;
            x.push_back(xc);
        }
        return c - 1;
    }
    // "Detecting interlocking charts": may block k-1 / block k end above the other one
    void lockFlags(int start, int k, const vector<int>& rel, bool& cannotAB, bool& cannotBA) const {
        const Shape& a = b[start + k - 1]->sh; const Shape& c = b[start + k]->sh; int dx = rel[k] - rel[k - 1];
        bool shared = false, aAbove = true, bAbove = true;
        for (int j = 0; j < c.W; j++) {
            if (c.B[j] <= c.T[j]) continue;
            for (int i = max(0, j + dx - g); i <= min(a.W - 1, j + dx + g); i++) {
                if (a.B[i] <= a.T[i]) continue;
                shared = true;
                if (a.B[i] + g > c.T[j]) aAbove = false;
                if (c.B[j] + g > a.T[i]) bAbove = false;
            }
        }
        cannotAB = shared && !aAbove; cannotBA = shared && !bAbove;
    }
    // Reflect if right-to-left, push every block up to the frontline, Algorithm 1, new frontline, scores.
    Eval pushRow(int start, int end, const vector<int>& rel, int x0, int x1, bool rtl, const vector<int>& front) const {
        Eval e; e.end = end; int m = end - start + 1; e.x.resize(m); e.y.assign(m, 0);
        auto shape = [&](int k) -> const Shape& { return rtl ? b[start + k]->mir : b[start + k]->sh; };
        for (int k = 0; k < m; k++) {
            const Shape& s = shape(k); e.x[k] = rtl ? x1 - rel[k] - s.W : x0 + rel[k];
            for (int c = 0; c < s.W; c++) if (s.B[c] > s.T[c]) e.y[k] = max(e.y[k], front[e.x[k] + c] - s.T[c]);
        }
        vector<char> cannotAB(m, 0), cannotBA(m, 0);
        for (int k = 1; k < m; k++) { bool ab, ba; lockFlags(start, k, rel, ab, ba); cannotAB[k] = ab; cannotBA[k] = ba; }
        for (bool changed = true; changed;) {
            changed = false;
            for (int k = 1; k < m; k++) {
                int& ya = e.y[k - 1]; int& yb = e.y[k];
                if (cannotAB[k] && ya < yb) { ya = yb; changed = true; }
                if (cannotBA[k] && yb < ya) { yb = ya; changed = true; }
            }
        }
        e.fl = front;
        for (int k = 0; k < m; k++) {
            const Shape& s = shape(k); e.low = max(e.low, e.y[k] + s.H);
            for (int c = 0; c < s.W; c++) {
                if (s.B[c] <= s.T[c]) continue;
                int v = e.y[k] + s.B[c] + g;
                for (int xx = max(0, e.x[k] + c - g); xx <= min(AW - 1, e.x[k] + c + g); xx++) e.fl[xx] = max(e.fl[xx], v);
            }
        }
        for (int xx = 0; xx < AW; xx++) e.scoreAll = max(e.scoreAll, e.fl[xx]);
        for (int xx = x0; xx < x1; xx++) e.scoreRegion = max(e.scoreRegion, e.fl[xx]);
        return e;
    }
    Eval evaluate(int start, int x0, int x1, bool rtl, bool hc, const vector<int>& front) const {
        vector<int> rel;
        int end = foldRow(start, x1 - x0, hc, rel);
        return end < start ? Eval() : pushRow(start, end, rel, x0, x1, rtl, front);
    }
    // Appendix A, "Knee Detection Parameters": largest height drop between consecutive blocks, unscaled heights
    Knee findKnee(int start, const Eval& e, bool rtl) const {
        Knee kn; double best = 0;
        for (int c = start; c < e.end; c++) {
            double tall = b[c]->sh.H / S, diff = tall - b[c + 1]->sh.H / S;
            if (diff >= 0.1 * AW && diff >= 0.2 * tall && diff > best) {
                best = diff; kn.valid = true; kn.ltr = !rtl;
                kn.cl = max(0, e.x[c - start] - g); kn.cr = min(AW, e.x[c - start] + b[c]->sh.W + g);
            }
        }
        return kn;
    }
    void updateKnee(Knee& kn, const vector<int>& fl) const {   // Algorithm 2
        if (!kn.valid) return;
        if (kn.ltr) {
            if (kn.cr >= AW) { kn.valid = false; return; }
            int cur = fl[kn.cr], nk = kn.cl - 1;
            for (int x = kn.cl; x < kn.cr; x++) if (fl[x] >= cur) nk = max(nk, x);
            kn.cr = nk + 1;
        } else {
            if (kn.cl <= 0) { kn.valid = false; return; }
            int cur = fl[kn.cl - 1], nk = kn.cr;
            for (int x = kn.cl; x < kn.cr; x++) if (fl[x] >= cur) nk = min(nk, x);
            kn.cl = nk;
        }
    }
    // Best direction for one fold region; compacting only if it fits more blocks into the row
    Eval bestDirection(int start, int x0, int x1, bool region, const vector<int>& front, bool& rtlOut) const {
        Eval best;
        for (int rtl = 0; rtl < 2; rtl++) {
            Eval off = evaluate(start, x0, x1, rtl, false, front), on = evaluate(start, x0, x1, rtl, true, front);
            Eval& e = on.end > off.end ? on : off;
            if (e.end < start) continue;
            int s = region ? e.scoreRegion : e.scoreAll, sb = region ? best.scoreRegion : best.scoreAll;
            if (best.end < start || s < sb) { best = std::move(e); rtlOut = rtl; }
        }
        return best;
    }
    bool pack() {                                          // Algorithm 4
        int n = b.size(); vector<int> front(AW, 0); Knee knee;
        for (int start = 0; start < n;) {
            updateKnee(knee, front);
            bool rtl = false, kneeRtl = false, useKnee = false;
            Eval best = bestDirection(start, 0, AW, false, front, rtl);
            int a = knee.ltr ? knee.cr : 0, c = knee.ltr ? AW : knee.cl;
            if (knee.valid && c - a > 0) {
                Eval k = bestDirection(start, a, c, true, front, kneeRtl);
                if (k.end >= start && (best.end < start || k.scoreAll < best.scoreAll)) { best = std::move(k); rtl = kneeRtl; useKnee = true; }
            }
            if (best.end >= start) reach = max(reach, best.low);
            if (best.end < start || best.low > AW) return false;
            if (!useKnee) knee = findKnee(start, best, rtl);
            for (int i = start; i <= best.end; i++) place[i] = {best.x[i - start], best.y[i - start], rtl};
            front = std::move(best.fl); start = best.end + 1; rows++; placed = start;
        }
        return true;
    }
};

struct Result { bool ok = false; int variant = -1, refits = 0, waves = 0, k = 0, rows = 0, guests = 0, reach = 0, placed = 0; long long boxes = 0; double S = 0;
                vector<Block> owned; vector<const Block*> blocks; vector<Place> place; shared_ptr<Scaled> scaled; };   // blocks point into owned and scaled

static Result solveOne(Scaled& sc, const Params& pr, int k, double S, Plan* planOut = nullptr, const Plan* replay = nullptr) {
    Result res; res.k = k; res.S = S;
    bool devRows = false;                                  // rows placed by the kernel (mode 3 / 4 with the GPU)
#ifdef PAIR_GPU
    RowsOut ro;
#endif
    if (pr.flat && pr.pair) {
        FlatPairing pg(sc, pr); pg.replay = replay; pg.run(res.owned, res.blocks); res.guests = pg.guests; if (planOut) *planOut = pg.plan();
#ifdef PAIR_GPU
        if (g_gpu && pg.onDevice) { Timer t(4); ro = rowsOnDevice(sc, pg.dL.p, pg.dR.p, pg.dT.p, pg.dB.p, pg.devRole(), pr.AW, pr.g, S); devRows = true; }
#endif
    } else {
        Pairing pg(sc, pr); pg.run(res.owned, res.blocks); res.guests = pg.guests; res.refits = pg.refits; res.waves = pg.waves;
#ifdef PAIR_GPU
        if (g_gpu && pr.flat && !pr.pair) { Timer t(4); sc.flatBase(); sc.flatToDevice(); ro = rowsOnDevice(sc, sc.dfL.p, sc.dfR.p, sc.dfT.p, sc.dfB.p, nullptr, pr.AW, pr.g, S); devRows = true; }
#endif
    }
    Timer t(4);
    stable_sort(res.blocks.begin(), res.blocks.end(), [](const Block* a, const Block* b) { return a->sh.H != b->sh.H ? a->sh.H > b->sh.H : a->sh.W > b->sh.W; });
    for (const Block* bl : res.blocks) res.boxes += (long long)(bl->sh.W + pr.g) * (bl->sh.H + pr.g);
    bool check = getenv("PAIR_CHECKROWS") != nullptr;
#ifdef PAIR_GPU
    if (devRows) {
        res.ok = ro.ok; res.rows = ro.rows; res.place.resize(res.blocks.size());
        for (size_t i = 0; ro.ok && i < res.blocks.size(); i++) { int c = res.blocks[i]->mem[0].c; res.place[i] = {ro.px[c], ro.py[c], ro.prtl[c] != 0}; }
    }
#endif
    if (!devRows || check) {
        double a0 = omp_get_wtime(); RowPacker rp(res.blocks, pr.AW, pr.g, res.S); double a1 = omp_get_wtime(); g_time[11] += a1 - a0;
        bool ok = rp.pack(); g_time[12] += omp_get_wtime() - a1;
        if (devRows) {                                     // PAIR_CHECKROWS: the kernel against RowPacker
            long long diff = ok != res.ok;
            for (size_t i = 0; ok && res.ok && i < res.blocks.size(); i++) diff += rp.place[i].x != res.place[i].x || rp.place[i].y != res.place[i].y || rp.place[i].mirror != res.place[i].mirror;
            fprintf(stderr, "rows check k %d pair %d: host fits %d rows %d, device fits %d rows %d, %lld placements differ\n", k, (int)pr.pair, (int)ok, rp.rows, (int)res.ok, res.rows, diff);
        } else { res.ok = ok; res.rows = rp.rows; res.reach = rp.reach; res.placed = rp.placed; res.place = std::move(rp.place); }
    }
    return res;
}
// The pairing settings tried at every scale in portfolio mode: no single one is best on every chart
// set, and a scale counts as packed when any of them fits. {pair, tau, k, rounds, growH}
struct Variant { bool pair; double tau; int k, rounds; bool growH; };
static const Variant VARIANTS[] = {
    {true, 0.3, 8, 16, false}, {true, 0.3, 8, 16, true}, {true, 0.1, 8, 16, false},
    {true, 0.3, 32, 16, false}, {true, 0.3, 8, 48, false}, {false, 0, 0, 0, false},
};
static const Variant FLAT_VARIANTS[] = {             // mode 3: no growth, so tau and growH are not used
    {true, 0.0, 8, 16, false}, {true, 0.0, 32, 16, false}, {true, 0.0, 8, 48, false}, {false, 0, 0, 0, false},
};
static const Variant* g_var = VARIANTS; static int NVAR = sizeof(VARIANTS) / sizeof(VARIANTS[0]);
static int g_runs = 0;                                    // packings tried (one scale, one setting), sequential search only
// portfolio: the settings VARIANTS[v0 .. v1) in order until one fits
static Result solve(const vector<Poly>& base, const Params& pr, bool portfolio, int k, int NS, int v0 = 0, int v1 = -1) {
    if (v1 < 0) v1 = NVAR;
    shared_ptr<Scaled> keep = make_shared<Scaled>(base, (double)k / NS); Scaled& sc = *keep;
    if (!portfolio) { g_runs++; Result r = solveOne(sc, pr, k, (double)k / NS); r.scaled = keep; return r; }
    Result last;
    for (int v = v0; v < v1; v++) {
        g_runs++;
        Params p = pr; p.pair = g_var[v].pair; p.tau = g_var[v].tau; p.k = g_var[v].k; p.rounds = g_var[v].rounds; p.growH = g_var[v].growH;
        last = solveOne(sc, p, k, (double)k / NS); last.variant = v;
        if (last.ok) break;
    }
    last.scaled = keep;
    return last;
}

#ifdef PAIR_GPU
// ---------------------------------------------------------------------------------------------------
// Mode 5: the whole run on the device. Every scale is rasterised and placed without pairing in one
// batch (as TABI does); the pairing rounds run once, at a reference scale just above the best such
// scale; the plan is replayed at the scales around it and those packings are placed in a second batch.
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
template <class T> struct DevArr {                         // a device array that frees itself (or lives in the arena)
    T* p = nullptr; bool mine = true;
    DevArr() {}
    DevArr(const DevArr&) = delete;
    DevArr& operator=(const DevArr&) = delete;
    ~DevArr() { if (p && mine) cudaFree(p); }
    void alloc(size_t n) {
        if (p && mine) CK(cudaFree(p));
        if (g_arena.on) { p = (T*)g_arena.take((n ? n : 1) * sizeof(T)); mine = false; }
        else { p = nullptr; CK(cudaMalloc(&p, (n ? n : 1) * sizeof(T))); mine = true; }
    }
    void set(const vector<T>& v) { alloc(v.size()); if (!v.empty()) CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
};
__global__ void kSizes(const double* ex, const double* ey, const double* S, int n, int total, int* W, int* H, int* box) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int w = (int)ceil(ex[i % n] * S[i / n] - EPS), h = (int)ceil(ey[i % n] * S[i / n] - EPS);
    W[i] = w < 1 ? 1 : w; H[i] = h < 1 ? 1 : h; box[i] = W[i] * H[i];
}
__global__ void kFill(int* a, size_t count, int v) { size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i < count) a[i] = v; }
// rasterAxis() for one edge: every texel line the edge crosses gets the edge's extent
__device__ inline void rasterEdge(double u0, double u1, double v0, double v1, int lines, int other, int* lo, int* hi, int sub = 0, int nsub = 1) {   // sub of nsub: every nsub-th line of the edge
    if (u0 > u1) { double t = u0; u0 = u1; u1 = t; t = v0; v0 = v1; v1 = t; }
    int r0 = (int)floor(u0 + EPS), r1 = (int)ceil(u1 - EPS) - 1;
    if (r0 < 0) r0 = 0;
    if (r1 > lines - 1) r1 = lines - 1;
    for (int r = r0 + sub; r <= r1; r += nsub) {
        double va = v0, vb = v1;
        if (u1 - u0 > 1e-12) {
            double a = (double)r > u0 ? (double)r : u0, b = (double)r + 1 < u1 ? (double)r + 1 : u1;
            double ta = (a - u0) / (u1 - u0), tb = (b - u0) / (u1 - u0);
            va = v0 + (v1 - v0) * ta; vb = v0 + (v1 - v0) * tb;
        }
        if (va > vb) { double t = va; va = vb; vb = t; }
        int l = (int)floor(va + EPS), h = (int)ceil(vb - EPS);
        atomicMin(&lo[r], l < 0 ? 0 : l); atomicMax(&hi[r], h > other ? other : h);
    }
}
struct RasterIn { const double *x0, *y0, *S; const int *ec, *first, *W, *H, *row, *col; int *L, *R, *T, *B; int n, edges, total, share; };   // first[c]: chart c's first vertex; share: threads per (scale, edge)
__global__ void kRasterEdges(RasterIn in) {                // one thread per (scale, edge)
    const size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x; const int sub = (int)(id % in.share); const size_t i = id / in.share;
    if (i >= (size_t)in.total) return;
    int s = (int)(i / in.edges), e = (int)(i % in.edges), ch = in.ec[e], c = s * in.n + ch, e2 = e + 1 < in.first[ch + 1] ? e + 1 : in.first[ch]; double sc = in.S[s];
    double ax = in.x0[e] * sc, ay = in.y0[e] * sc, bx = in.x0[e2] * sc, by = in.y0[e2] * sc;
    rasterEdge(ay, by, ax, bx, in.H[c], in.W[c], in.L + in.row[c], in.R + in.row[c], sub, in.share);
    rasterEdge(ax, bx, ay, by, in.W[c], in.H[c], in.T + in.col[c], in.B + in.col[c], sub, in.share);
}
__global__ void kFixLines(RasterIn in, int charts) {       // a line the edges missed, or a zero-width one
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= charts) return;
    for (int axis = 0; axis < 2; axis++) {
        int lines = axis ? in.W[c] : in.H[c], other = axis ? in.H[c] : in.W[c];
        int* lo = (axis ? in.T + in.col[c] : in.L + in.row[c]); int* hi = (axis ? in.B + in.col[c] : in.R + in.row[c]);
        for (int r = 0; r < lines; r++) {
            if (lo[r] == HI) { lo[r] = 0; hi[r] = other; }
            else if (hi[r] <= lo[r]) { if (lo[r] > other - 1) lo[r] = other - 1; hi[r] = lo[r] + 1; }
        }
    }
}
// kFixLines with one thread per line (all rows of all scales, then all columns): the chart is found by its offset
__global__ void kFixLinesPer(RasterIn in, int charts, size_t rows, size_t cols) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (int axis = 0; axis < 2; axis++) {
        if (i >= (axis ? cols : rows)) continue;
        const int* offs = axis ? in.col : in.row; const int G = (int)i;
        int a = 0, b = charts - 1;
        while (a < b) { int mid = (a + b + 1) / 2; if (offs[mid] <= G) a = mid; else b = mid - 1; }
        const int c = a, r = G - offs[c], lines = axis ? in.W[c] : in.H[c], other = axis ? in.H[c] : in.W[c];
        if (r >= lines) continue;
        int* lo = (axis ? in.T : in.L) + G; int* hi = (axis ? in.B : in.R) + G;
        if (*lo == HI) { *lo = 0; *hi = other; }
        else if (*hi <= *lo) { if (*lo > other - 1) *lo = other - 1; *hi = *lo + 1; }
    }
}
// The framed store: chart c's lines sit in the middle third of a 3 W x 3 H box whose other lines are empty (HI / LO)
struct FrameIn { const int *W, *H, *row, *col, *L, *R, *T, *B, *fRow, *fCol; int *fL, *fR, *fT, *fB; int charts; };
__global__ void kFrameCopy(FrameIn in, size_t rows, size_t cols) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (int axis = 0; axis < 2; axis++) {
        if (i >= (axis ? cols : rows)) continue;
        const int* offs = axis ? in.col : in.row; const int G = (int)i;
        int a = 0, b = in.charts - 1;
        while (a < b) { int mid = (a + b + 1) / 2; if (offs[mid] <= G) a = mid; else b = mid - 1; }
        const int c = a, q = G - offs[c];
        if (axis) { const int d = in.fCol[c] + in.W[c] + q; in.fT[d] = in.T[G] + in.H[c]; in.fB[d] = in.B[G] + in.H[c]; }
        else { const int d = in.fRow[c] + in.H[c] + q; in.fL[d] = in.L[G] + in.W[c]; in.fR[d] = in.R[G] + in.W[c]; }
    }
}
// After the pairing on framed profiles: every block cut to the box of what it holds. tW, tH: the new box; tRow,
// tCol: where its lines start; oX, oY: the frame's columns and rows cut off before it. Lines move with it; a line
// of the box that holds nothing becomes (L = W, R = 0) / (T = H, B = 0): it constrains nobody.
__global__ void kBoxInit(Flat f) { EACH_CHART const int n = f.n, w = f.W[c] / 3, h = f.H[c] / 3; f.bb[c] = w; f.bb[n + c] = h; f.bb[2 * n + c] = 2 * w; f.bb[3 * n + c] = 2 * h; }
__global__ void kTrim(Flat f, int* tW, int* tH, int* tRow, int* tCol, int* oX, int* oY) {
    EACH_CHART
    int* L = f.hL + f.rowOff[c]; int* R = f.hR + f.rowOff[c]; int* T = f.hT + f.colOff[c]; int* B = f.hB + f.colOff[c];
    const int W = f.W[c], H = f.H[c]; int top = H, bot = -1, left = W, right = -1;
    for (int r = 0; r < H; r++) if (L[r] < HI / 2 && R[r] > LO / 2 && R[r] > L[r]) { if (r < top) top = r; bot = r; }
    for (int i = 0; i < W; i++) if (T[i] < HI / 2 && B[i] > LO / 2 && B[i] > T[i]) { if (i < left) left = i; right = i; }
    if (bot < top || right < left) { top = 0; bot = H - 1; left = 0; right = W - 1; }
    const int w = right - left + 1, h = bot - top + 1;
    tW[c] = w; tH[c] = h; tRow[c] = f.rowOff[c] + top; tCol[c] = f.colOff[c] + left; oX[c] = left; oY[c] = top;
    if (f.role[c] == 2) return;
    for (int r = top; r <= bot; r++) { if (L[r] < HI / 2 && R[r] > LO / 2 && R[r] > L[r]) { L[r] -= left; R[r] -= left; } else { L[r] = w; R[r] = 0; } }
    for (int i = left; i <= right; i++) { if (T[i] < HI / 2 && B[i] > LO / 2 && B[i] > T[i]) { T[i] -= top; B[i] -= top; } else { T[i] = h; B[i] = 0; } }
}
__global__ void kOrderKeys(const int* W, const int* H, int n, int total, unsigned long long* key) {   // scale, tallest, widest, index
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) key[i] = ((unsigned long long)(i / n) << 52) | ((unsigned long long)(16383 - H[i]) << 38) | ((unsigned long long)(16383 - W[i]) << 24) | (unsigned long long)(i % n);
}
__global__ void kOrderOfKeys(const unsigned long long* key, int total, int* order) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < total) order[i] = (int)(key[i] & 0xffffff); }
__global__ void kHostInfo(Flat f, int* need, int* cav, int* depth, int* gmax, const int* holeCav) {   // what a chart needs as a guest, and its cavities as a host
    EACH_CHART
    int W = f.W[c], H = f.H[c], r = 0, l = 0, b = 0, t = 0, dr = 0, dl = 0, db = 0, dt = 0, mw = 0, mh = 0;
    for (int i = 0; i < H; i++) {
        int L = f.bL[f.rowOff[c] + i], R = f.bR[f.rowOff[c] + i];
        r += W - R; l += L; if (W - R > dr) dr = W - R; if (L > dl) dl = L; if (R - L > mw) mw = R - L;
    }
    for (int i = 0; i < W; i++) {
        int T = f.bT[f.colOff[c] + i], B = f.bB[f.colOff[c] + i];
        b += H - B; t += T; if (H - B > db) db = H - B; if (T > dt) dt = T; if (B - T > mh) mh = B - T;
    }
    need[c] = (W + f.g) * (H + f.g); cav[c] = max(max(r, l), max(b, t));
    if (holeCav && holeCav[c] > cav[c]) cav[c] = holeCav[c];   // hidden space counts as room too
    depth[4 * c] = dr; depth[4 * c + 1] = dl; depth[4 * c + 2] = db; depth[4 * c + 3] = dt; gmax[2 * c] = mw; gmax[2 * c + 1] = mh;
}

// The rounds with as few launches as the dependencies allow (each launch costs tens of microseconds)
__global__ void kCandReset(Flat f, int* active) {
    EACH_CHART candidateStep(f, c); f.target[c] = 0; f.head[c] = -1; if (f.top) f.top[c] = 0;
    if (f.cnt[c]) *active = 1;                             // the host only asks whether any chart is left
    if (f.live) for (int q = 0; q < f.cnt[c]; q++) {       // the pairs kFitLive has to fit: not those whose host is unchanged since their last fit
        int p = c * f.k + q;
        if (!(f.pRound && f.pRound[p] >= 0 && f.pRound[p] >= f.stamp[f.cand[p]])) f.live[atomicAdd(&f.liveN[0], 1)] = p;
    }
}
// Second phase of the pairing: charts that found no host try the hidden space of a hollow chart (half of them per
// round, a different hollow chart every other round). The first phase is untouched, so what it paired stays.
__global__ void kHoleReset(Flat f) { EACH_CHART f.target[c] = 0; f.head[c] = -1; if (f.top) f.top[c] = 0; f.prop[c] = -1; f.taken[c] = 0; f.wasCursor[c] = f.cursor[c]; f.wasTried[c] = f.tried[c]; }   // decideStep puts these back for a chart that is turned down
__global__ void kHoleProp(Flat f) {
    EACH_CHART
    if (f.role[c] != 0) return;
    unsigned x = (unsigned)c * 0x9E3779B1u + (unsigned)f.round * 0x85EBCA6Bu; x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15;
    int h = f.holeList[(x >> 20) % (unsigned)f.nHole], r2 = f.spread;   // spread: the round of this phase
    // Large charts first (they save the most room in the rows): round r2 takes charts down to 1 / (16 * 4^r2) of the
    // hollow chart's box. From round 4 on at most half of the charts ask, and no more than about 2048 per hollow chart: decideStep walks the lists of proposals.
    if (r2 < 7 && (long long)f.box[c] * (16LL << (2 * r2)) < f.box[h]) return;
    if (r2 >= 4 && x % (unsigned)(f.n / (2048 * f.nHole) + 2)) return;   // later rounds: every chart is small enough; at most half of them ask
    if (!mayHostFlat(f, h, c)) return;
    for (int o = 0; o < 2; o++) {                          // upright, then a quarter turn
        int key, dx, dy; holeFit(f, c, h, o, key, dx, dy);
        if (key == INT_MAX) continue;
        f.prop[c] = h; f.fO[c] = o; f.fS[c] = 4; f.fDx[c] = dx; f.fDy[c] = dy;
        f.x1[c] = dx + (o ? f.H[c] : f.W[c]); f.y1[c] = dy + (o ? f.W[c] : f.H[c]); f.target[h] = 1;
        return;
    }
}
__global__ void kRoleNoHole(const int* role, const int* side, int* out, int n) {   // the roles as if nothing sat in hidden space
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < n) out[c] = role[c] == 2 && side[c] == 4 ? 0 : role[c];
}
// kFit over the list of live pairs: a fixed number of blocks that take pairs until none is left
__global__ void kFitLive(Flat f) {                         // 32 or 128 threads: 1 or 4 per (side, orientation), sharing its offsets
    __shared__ int sk[128], sx[128], sy[128], sp;
    const int t = threadIdx.x, T = blockDim.x, count = f.liveN[0];
    while (true) {
        if (t == 0) sp = atomicAdd(&f.liveN[1], 1);
        __syncthreads();
        const int idx = sp;
        if (idx >= count) break;
        const int p = f.live[idx];
        fitStep(f, p / f.k, f.cand[p], t & 31, sk[t], sx[t], sy[t], 0, INT_MAX, t >> 5, T >> 5);
        __syncthreads();
        if (t == 0) {                                      // smallest key; then the first side and orientation; then the first offset, as one thread would find it
            int at = 0;
            for (int i = 1; i < T; i++) {
                if (sk[i] > sk[at] || sk[i] == INT_MAX) continue;
                bool horiz = (i & 3) < 2; int oi = horiz ? sy[i] : sx[i], oa = horiz ? sy[at] : sx[at];
                if (sk[i] < sk[at] || (i & 31) < (at & 31) || ((i & 31) == (at & 31) && oi < oa)) at = i;
            }
            f.pKey[p] = sk[at]; f.pOs[p] = at & 31; f.pDx[p] = sx[at]; f.pDy[p] = sy[at];
            if (f.pRound) f.pRound[p] = f.round;
            if (f.sKey) for (int s2 = 0; s2 < 4; s2++) {   // the same choice within every side
                int b = s2;
                for (int i = s2 + 4; i < T; i += 4) {
                    if (sk[i] > sk[b] || sk[i] == INT_MAX) continue;
                    bool horiz = s2 < 2; int oi = horiz ? sy[i] : sx[i], ob = horiz ? sy[b] : sx[b];
                    if (sk[i] < sk[b] || (i & 31) < (b & 31) || ((i & 31) == (b & 31) && oi < ob)) b = i;
                }
                f.sKey[4 * p + s2] = sk[b]; f.sOs[4 * p + s2] = b & 31; f.sDx[4 * p + s2] = sx[b]; f.sDy[4 * p + s2] = sy[b];
            }
        }
        __syncthreads();
    }
}
__global__ void kPickTarget(Flat f) { EACH_CHART pickStep(f, c); targetStep(f, c); if (f.used) f.used[c] = f.prop[c] >= 0 && f.fS[c] < 4 ? 1 << f.fS[c] : 0; if (c == 0 && f.liveN) f.liveN[0] = f.liveN[1] = 0; }   // the list is empty again for the next round
__global__ void kDecideMerge(Flat f) { EACH_CHART decideStep(f, c); mergeStep(f, c); }
// A chart whose proposal lost asks again in the same round: its best fit on a side of a host it has not asked this
// round (4 sides, so 3 more passes). No fit is computed again; a place is free if no guest taken in this round
// and no larger chart asking in this pass overlaps it, the rule of decideStep.
__global__ void kSubPick(Flat f) {
    EACH_CHART
    f.head[c] = -1;
    if (f.taken[c]) return;
    f.prop[c] = -1;
    if (f.role[c] != 0 || f.target[c] || !f.used[c]) return;   // used = 0: the chart had no fit at all
    int best = INT_MAX, at = -1;
    for (int q = 0; q < f.cnt[c]; q++) {
        int p = c * f.k + q, h = f.cand[p];
        if (f.taken[h] || f.role[h] == 2) continue;        // a guest of this round is no host
        for (int s2 = 0; s2 < 4; s2++) if (!(f.used[c] >> s2 & 1) && f.sKey[4 * p + s2] < best) { best = f.sKey[4 * p + s2]; at = 4 * p + s2; }
    }
    if (at < 0) return;
    int o = f.sOs[at] >> 2, s2 = at & 3, h = f.cand[at >> 2];
    f.used[c] |= 1 << s2;
    f.prop[c] = h; f.fO[c] = o; f.fS[c] = s2; f.fDx[c] = f.sDx[at]; f.fDy[c] = f.sDy[at];
    f.x1[c] = f.sDx[at] + ((o & 1) ? f.H[c] : f.W[c]); f.y1[c] = f.sDy[at] + ((o & 1) ? f.W[c] : f.H[c]);
    f.target[h] = 1;
}
__global__ void kSubLink(Flat f) { EACH_CHART if (f.prop[c] >= 0 && (f.taken[c] || !f.target[c])) f.next[c] = swapIn(&f.head[f.prop[c]], c); }
__global__ void kSubDecide(Flat f) {
    EACH_CHART
    if (f.taken[c] || f.prop[c] < 0 || f.target[c]) return;
    for (int j = f.head[f.prop[c]]; j >= 0; j = f.next[j]) {
        if (j == c || !(f.taken[j] || f.box[j] > f.box[c] || (f.box[j] == f.box[c] && j < c))) continue;
        if (f.fDx[c] < f.x1[j] + f.g && f.fDx[j] < f.x1[c] + f.g && f.fDy[c] < f.y1[j] + f.g && f.fDy[j] < f.y1[c] + f.g) { f.cursor[c] = f.wasCursor[c]; f.tried[c] = f.wasTried[c]; return; }
    }
    f.taken[c] = 2;                                        // 2: taken in a later pass (kSubDecide must not count it among this pass's askers)
}
__global__ void kMergeTaken(Flat f) { EACH_CHART mergeStep(f, c); }
// The merge with MERGE_T threads sharing a guest's lines (grid: 256 / MERGE_T charts per block)
#ifndef MERGE_T
#define MERGE_T 32
#endif
__global__ void kMergeShare(Flat f) {
    const int c = blockIdx.x * (256 / MERGE_T) + threadIdx.x / MERGE_T;
    if (c < f.n) mergeStep(f, c, false, threadIdx.x % MERGE_T, MERGE_T);
}
// measurement (PAIR_ROUNDSTAT): the funnel of a round. o: charts asking, pairs, pairs that fit, proposals, proposals dropped (the chart is itself asked), taken, hosts asked
__global__ void kRoundStat(Flat f, int* o) {
    EACH_CHART
    if (f.cnt[c]) { atomicAdd(o, 1); atomicAdd(o + 1, f.cnt[c]); int fit = 0; for (int q = 0; q < f.cnt[c]; q++) fit += f.pKey[c * f.k + q] != INT_MAX; atomicAdd(o + 2, fit); }
    if (f.prop[c] >= 0) { atomicAdd(o + 3, 1); if (f.target[c]) atomicAdd(o + 4, 1); if (f.taken[c]) atomicAdd(o + 5, 1); }
    if (f.target[c]) atomicAdd(o + 6, 1);
}

// Hidden space of the largest charts: empty cells between the chart's outermost cells of their row AND of their
// column, which no side sees. Found once per run on a coarse grid in the chart's own coordinates (occupied cells
// are a superset of the chart); kept as the longest hidden run of every grid row, in real x.
struct Holes {
    vector<int> chart, rowAt, flag;                        // flag[c]: index of chart c here or -1; rowAt[i]: first grid row of entry i
    vector<double> cell, l, r, area;                       // cell size; the run [l, r) of a grid row (none: l > r); usable area
    void build(const vector<Poly>& base, const vector<double>& ex, const vector<double>& ey, const vector<int>& order) {
        const int n = base.size(), G = 192, MOST = 24; flag.assign(n, -1); rowAt.assign(1, 0);
        vector<pair<double, int>> cand;
        for (int q = 0; q < n && q < 256; q++) if (int c = order[q]; min(ex[c], ey[c]) >= 48 && polyArea(base[c]) < 0.8 * ex[c] * ey[c]) cand.push_back({-ex[c] * ey[c], c});
        sort(cand.begin(), cand.end());
        if ((int)cand.size() > MOST) cand.resize(MOST);
        vector<unsigned char> occ; vector<vector<double>> cross; vector<int> rmin, rmax, cmin, cmax;
        for (auto& cd : cand) {
            const int c = cd.second; const Poly& p = base[c]; const int m = p.size();
            double cs = max(ex[c], ey[c]) / G; if (cs < 1) cs = 1;
            const int gw = (int)ceil(ex[c] / cs) + 1, gh = (int)ceil(ey[c] / cs) + 1;
            occ.assign((size_t)gw * gh, 0);
            const double inv = 1 / cs;
            auto fl = [](double x) { int i = (int)x; return i - (x < i); };   // floor without the library call
            for (auto& v : cross) v.clear();
            if ((int)cross.size() < gh) cross.resize(gh);
            for (int e = 0; e < m; e++) {                  // every cell an edge touches, and where it crosses the centre lines of the rows
                const P a = p[e], b = p[e + 1 < m ? e + 1 : 0]; const double dy = b.y - a.y, dx = b.x - a.x, ylo = a.y < b.y ? a.y : b.y, yhi = a.y < b.y ? b.y : a.y;
                int j0 = fl(ylo * inv - 1e-6), j1 = fl(yhi * inv + 1e-6); if (j0 < 0) j0 = 0; if (j1 > gh - 1) j1 = gh - 1;
                const bool flat = dy < 1e-12 && dy > -1e-12; const double k = flat ? 0 : dx / dy;
                for (int j = j0; j <= j1; j++) {
                    double xa = a.x < b.x ? a.x : b.x, xb = a.x < b.x ? b.x : a.x;
                    if (!flat) {
                        double y0 = (j - 1e-6) * cs, y1 = (j + 1 + 1e-6) * cs; if (y0 < ylo) y0 = ylo; if (y1 > yhi) y1 = yhi;
                        double x0 = a.x + (y0 - a.y) * k, x1 = a.x + (y1 - a.y) * k; xa = x0 < x1 ? x0 : x1; xb = x0 < x1 ? x1 : x0;
                        const double yc = (j + 0.5) * cs;
                        if ((a.y <= yc) != (b.y <= yc)) cross[j].push_back(a.x + (yc - a.y) * k);
                    }
                    int i0 = fl(xa * inv - 1e-6), i1 = fl(xb * inv + 1e-6); if (i0 < 0) i0 = 0; if (i1 > gw - 1) i1 = gw - 1;
                    unsigned char* o = &occ[(size_t)j * gw];
                    for (int i = i0; i <= i1; i++) o[i] = 1;
                }
            }
            for (int j = 0; j < gh; j++) {                 // the inside: cells whose centre is inside
                vector<double>& xs = cross[j];
                sort(xs.begin(), xs.end());
                for (size_t q = 0; q + 1 < xs.size(); q += 2) {
                    int i0 = fl(xs[q] * inv - 0.5) + 1, i1 = fl(xs[q + 1] * inv - 0.5); if (i0 < 0) i0 = 0; if (i1 > gw - 1) i1 = gw - 1;
                    for (int i = i0; i <= i1; i++) occ[(size_t)j * gw + i] = 1;
                }
            }
            rmin.assign(gh, gw); rmax.assign(gh, -1); cmin.assign(gw, gh); cmax.assign(gw, -1);
            for (int j = 0; j < gh; j++) for (int i = 0; i < gw; i++) if (occ[(size_t)j * gw + i]) { rmin[j] = min(rmin[j], i); rmax[j] = max(rmax[j], i); cmin[i] = min(cmin[i], j); cmax[i] = max(cmax[i], j); }
            vector<double> rl(gh, 1), rr(gh, 0); double sum = 0;
            for (int j = 0; j < gh; j++) {                 // longest hidden run of the row
                int best = 0, at = 0, run = 0;
                for (int i = 0; i < gw; i++) {
                    bool hid = !occ[(size_t)j * gw + i] && i > rmin[j] && i < rmax[j] && j > cmin[i] && j < cmax[i];
                    run = hid ? run + 1 : 0;
                    if (run > best) { best = run; at = i - run + 1; }
                }
                if (best) { rl[j] = at * cs; rr[j] = (at + best) * cs; sum += best * cs * cs; }
            }
            if (sum < 0.02 * ex[c] * ey[c] || sum < 400) continue;   // not worth the extra fits
            flag[c] = chart.size(); chart.push_back(c); cell.push_back(cs); area.push_back(sum);
            l.insert(l.end(), rl.begin(), rl.end()); r.insert(r.end(), rr.begin(), rr.end()); rowAt.push_back((int)l.size());
        }
    }
};
// What does not depend on the scale, made once per run: box sizes, the charts tallest first, the vertices
struct Extents {
    Holes holes; double sumA = 0, sumRootA = 0, longest = 0;   // chart areas, their square roots, the longest box side: for the upper bound of the scale
    vector<double> ex, ey, sx, sy, vx, vy; vector<int> order, ec, first;   // sx, sy: the box sizes in `order`
    void flatten(const vector<Poly>& base) {              // the input as arrays for the upload: not part of the method's time
        int n = base.size(); first.resize(n + 1); size_t m = 0;
        for (int c = 0; c < n; c++) { first[c] = (int)m; m += base[c].size(); }
        first[n] = (int)m; vx.resize(m); vy.resize(m); ec.resize(m);
        for (int c = 0; c < n; c++) { const P* p = base[c].data(); int at = first[c], cnt = base[c].size(); for (int i = 0; i < cnt; i++) { vx[at + i] = p[i].x; vy[at + i] = p[i].y; ec[at + i] = c; } }
    }
    void build(const vector<Poly>& base) {
        int n = base.size(); ex.resize(n); ey.resize(n); order.resize(n);
        vector<unsigned long long> key(n);                 // tallest first: a height is not negative, so its bits order like the value
        for (int c = 0; c < n; c++) {
            P e = boxSize(base[c]); ex[c] = e.x; ey[c] = e.y; double hh = e.y + 0.0;
            { double a = polyArea(base[c]); sumA += a; sumRootA += sqrt(a); longest = max(longest, max(e.x, e.y)); } unsigned long long bits; memcpy(&bits, &hh, 8); key[c] = ~bits;
        }
        radixOrder(key, order);                            // then by index
        sx.resize(n); sy.resize(n); for (int i = 0; i < n; i++) { sx[i] = ex[order[i]]; sy[i] = ey[order[i]]; }
        if (getenv("PAIR_HOLES")) holes.build(base, ex, ey, order);   // experiment, off by default: among the 256 tallest charts
    }
};
// The hidden runs of a chart at a scale, per texel row: what a guest may cover there. The run is cut to what the
// grid rows the texel row touches allow, to the row's own extent, and the same for the rows within the gutter;
// then the gutter comes off both ends.
struct HoleIn { const int *chart, *rowAt, *H, *row, *L, *R; const double *cell, *l, *r, *S; int *cL, *cR; int n, g; };
__global__ void kHoleRuns(HoleIn in) {                     // one block per (chart with hidden space, scale)
    const int hi = blockIdx.x, s = blockIdx.y, c = in.chart[hi], ci = s * in.n + c, H = in.H[ci], base = in.row[ci], j0 = in.rowAt[hi], nj = in.rowAt[hi + 1] - j0, g = in.g;
    const double S = in.S[s], cs = in.cell[hi];
    for (int Y = threadIdx.x; Y < H; Y += blockDim.x) {
        int lo = LO, up = HI; bool ok = true;
        for (int Yp = Y - g < 0 ? 0 : Y - g; Yp <= Y + g && Yp < H && ok; Yp++) {
            int a = (int)floor(Yp / S / cs - 1e-9), b = (int)floor((Yp + 1) / S / cs + 1e-9);
            if (a < 0) a = 0;
            if (b >= nj) b = nj - 1;
            if (a > b) { ok = false; break; }
            for (int q = a; q <= b; q++) {
                double l = in.l[j0 + q], r = in.r[j0 + q];
                if (!(l < r)) { ok = false; break; }
                int tl = (int)ceil(l * S + 1e-9), tr = (int)floor(r * S - 1e-9);
                if (tl > lo) lo = tl;
                if (tr < up) up = tr;
            }
            int bl = in.L[base + Yp], br = in.R[base + Yp];
            if (bl > lo) lo = bl;
            if (br < up) up = br;
        }
        lo += g; up -= g;
        const bool has = ok && lo < up;                    // rows of other charts are never read, so only these rows are written
        in.cL[base + Y] = has ? lo : HI; in.cR[base + Y] = has ? up : LO;
    }
}
struct Store {                     // every chart at the scales of a window, on the device; offsets are global
    int n = 0, NS = 0, AW = 0, g = 0; vector<double> S; vector<int> K;   // NS scales: K[s] of `of`, S[s] = K[s] / of
    DevBuf dW, dH, dBox, dRow, dCol, dOrder, dOrderReal, dL, dR, dT, dB, dHole, dHoleList, dCL, dCR; int nHole = 0; const Holes* holes = nullptr;   // dHole, dCL, dCR: hidden space, see kHoleRuns   // dOrderReal: tallest first by the real height, one order for all scales
    vector<int> W, H, row, col, realOrder;                 // host copies, [NS * n]; realOrder [n]
    vector<size_t> rowBase, colBase;                       // [NS + 1]: where each scale's lines start
    void build(const Extents& X, const vector<int>& ks, int of, int aw, int gut) {
        DevArr<double> dS, dx0, dy0, dex, dey; DevBuf dec, dfirst;
        { CK(cudaDeviceSynchronize()); double u0 = wall(); dx0.set(X.vx); dy0.set(X.vy); dec.set(X.ec); dfirst.set(X.first); CK(cudaDeviceSynchronize()); g_inputMs += 1e3 * (wall() - u0); }   // the input: not counted
        PfLap pf; n = X.ex.size(); NS = ks.size(); K = ks; AW = aw; g = gut; int total = n * NS;
        const vector<double>& ex = X.ex; const vector<double>& ey = X.ey;
        for (int k : ks) S.push_back((double)k / of);
        dOrderReal.set(X.order); realOrder = X.order;
        dS.set(S); dex.set(ex); dey.set(ey);
        W.resize(total); H.resize(total); row.resize(total); col.resize(total);
        size_t r = 0, cc = 0;                              // sizes (makeShape()'s) and offsets: prefix sums on the host
        for (int s = 0; s < NS; s++) {
            rowBase.push_back(r); colBase.push_back(cc);
            int* Ws = &W[(size_t)s * n]; int* Hs = &H[(size_t)s * n]; int* rs = &row[(size_t)s * n]; int* cs = &col[(size_t)s * n]; const double sc = S[s];
            for (int c = 0; c < n; c++) {
                int w = iceil(ex[c] * sc - EPS), h = iceil(ey[c] * sc - EPS); if (w < 1) w = 1; if (h < 1) h = 1;
                Ws[c] = w; Hs[c] = h; rs[c] = (int)r; cs[c] = (int)cc; r += h; cc += w;
            }
        }
        rowBase.push_back(r); colBase.push_back(cc);
        if (r > (size_t)INT_MAX || cc > (size_t)INT_MAX) { fprintf(stderr, "too many texel lines for 32-bit offsets\n"); exit(3); }
        int grid = (total + 255) / 256;
        dW.reserve(total, 0); dH.reserve(total, 0); dBox.reserve(total, 0);
        kSizes<<<grid, 256>>>(dex.p, dey.p, dS.p, n, total, dW.p, dH.p, dBox.p);   // the same sizes on the device: three uploads less
        dRow.set(row); dCol.set(col); pf("raster|sizes, offsets, upload (host)");
        dL.reserve(r, 0); dR.reserve(r, 0); dT.reserve(cc, 0); dB.reserve(cc, 0);
        kFill<<<(unsigned)((r + 255) / 256), 256>>>(dL.p, r, HI); kFill<<<(unsigned)((r + 255) / 256), 256>>>(dR.p, r, LO);
        kFill<<<(unsigned)((cc + 255) / 256), 256>>>(dT.p, cc, HI); kFill<<<(unsigned)((cc + 255) / 256), 256>>>(dB.p, cc, LO);
        int edges = X.ec.size();
        if ((long long)edges * NS > INT_MAX) { fprintf(stderr, "too many edges for one raster launch\n"); exit(3); }
        static const int rastShare = getenv("PAIR_RAST") ? atoi(getenv("PAIR_RAST")) : 4;   // threads per (scale, edge), sharing the lines it crosses (1: 144 ms, 4: 137, 16: 245 over the 88 instances)
        static const bool fixPer = getenv("PAIR_FIX1") == nullptr;   // PAIR_FIX1=1: one thread per chart (as before)
        RasterIn in{dx0.p, dy0.p, dS.p, dec.p, dfirst.p, dW.p, dH.p, dRow.p, dCol.p, dL.p, dR.p, dT.p, dB.p, n, edges, edges * NS, rastShare};
        kRasterEdges<<<(unsigned)(((size_t)in.total * rastShare + 255) / 256), 256>>>(in);
        if (fixPer) kFixLinesPer<<<(unsigned)((max(r, cc) + 255) / 256), 256>>>(in, total, r, cc); else kFixLines<<<grid, 256>>>(in, total);
        pf("raster|edge kernels");
        holes = &X.holes; nHole = X.holes.chart.size();
        if (nHole) {                                       // the hidden space of the few charts that have some, at every scale
            DevBuf& hc = dHoleList; DevBuf hr; DevArr<double> hcell, hl, hrr; hc.set(X.holes.chart); hr.set(X.holes.rowAt); hcell.set(X.holes.cell); hl.set(X.holes.l); hrr.set(X.holes.r);
            dHole.set(X.holes.flag); dCL.reserve(r, 0); dCR.reserve(r, 0);
            HoleIn hin{hc.p, hr.p, dH.p, dRow.p, dL.p, dR.p, hcell.p, hl.p, hrr.p, dS.p, dCL.p, dCR.p, n, g};
            kHoleRuns<<<dim3(nHole, NS), 64>>>(hin); pf("raster|hidden space of hollow charts");
        }
        DevArr<unsigned long long> key; key.alloc(total);
        kOrderKeys<<<grid, 256>>>(dW.p, dH.p, n, total, key.p);
        thrust::sort(thrust::device_ptr<unsigned long long>(key.p), thrust::device_ptr<unsigned long long>(key.p) + total);
        dOrder.reserve(total, 0);
        kOrderOfKeys<<<grid, 256>>>(key.p, total, dOrder.p); pf("raster|order of the charts (sort)");
        CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    }
    // The same charts with an empty frame: every box 3 W x 3 H, the chart in the middle (experiment PAIR_FRAME=1)
    void buildFramed(const Store& t) {
        n = t.n; NS = t.NS; AW = t.AW; g = t.g; S = t.S; K = t.K; realOrder = t.realOrder; const int total = n * NS;
        W.resize(total); H.resize(total); row.resize(total); col.resize(total); size_t r = 0, cc = 0;
        for (int s = 0; s < NS; s++) {
            rowBase.push_back(r); colBase.push_back(cc);
            for (int c = 0; c < n; c++) { size_t i = (size_t)s * n + c; W[i] = 3 * t.W[i]; H[i] = 3 * t.H[i]; row[i] = (int)r; col[i] = (int)cc; r += H[i]; cc += W[i]; }
        }
        rowBase.push_back(r); colBase.push_back(cc);
        if (r > (size_t)INT_MAX || cc > (size_t)INT_MAX) { fprintf(stderr, "too many texel lines for 32-bit offsets (framed)\n"); exit(3); }
        dW.set(W); dH.set(H); dRow.set(row); dCol.set(col); dBox.alias(t.dBox); dOrder.alias(t.dOrder); dOrderReal.alias(t.dOrderReal);
        dL.reserve(r, 0); dR.reserve(r, 0); dT.reserve(cc, 0); dB.reserve(cc, 0);
        kFill<<<(unsigned)((r + 255) / 256), 256>>>(dL.p, r, HI); kFill<<<(unsigned)((r + 255) / 256), 256>>>(dR.p, r, LO);
        kFill<<<(unsigned)((cc + 255) / 256), 256>>>(dT.p, cc, HI); kFill<<<(unsigned)((cc + 255) / 256), 256>>>(dB.p, cc, LO);
        const size_t tr = t.rowBase.back(), tc = t.colBase.back();
        FrameIn in{t.dW.p, t.dH.p, t.dRow.p, t.dCol.p, t.dL.p, t.dR.p, t.dT.p, t.dB.p, dRow.p, dCol.p, dL.p, dR.p, dT.p, dB.p, total};
        kFrameCopy<<<(unsigned)((max(tr, tc) + 255) / 256), 256>>>(in, tr, tc);
        CK(cudaGetLastError());
    }
    Flat view(int s) const {                               // scale s as the per-scale part of a packing
        Flat f{}; f.n = n; f.g = g;
        f.W = dW.p + (size_t)s * n; f.H = dH.p + (size_t)s * n; f.rowOff = dRow.p + (size_t)s * n; f.colOff = dCol.p + (size_t)s * n; f.box = dBox.p + (size_t)s * n;
        f.bL = dL.p; f.bR = dR.p; f.bT = dT.p; f.bB = dB.p;
        if (nHole) { f.hole = dHole.p; f.cL = dCL.p; f.cR = dCR.p; f.holeList = dHoleList.p; f.nHole = nHole; }
        return f;
    }
    size_t rows(int s) const { return rowBase[s + 1] - rowBase[s]; }
    size_t cols(int s) const { return colBase[s + 1] - colBase[s]; }
    long long selfTest(const vector<Poly>& base, int s) {  // scale s against the host raster
        Scaled sc(base, S[s]); sc.prep(g); sc.flatBase();
        vector<int> L(rows(s)), R(rows(s)), T(cols(s)), B(cols(s)); long long bad = 0;
        CK(cudaMemcpy(L.data(), dL.p + rowBase[s], L.size() * sizeof(int), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(R.data(), dR.p + rowBase[s], R.size() * sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(T.data(), dT.p + colBase[s], T.size() * sizeof(int), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(B.data(), dB.p + colBase[s], B.size() * sizeof(int), cudaMemcpyDeviceToHost));
        for (int c = 0; c < n; c++) bad += W[s * n + c] != sc.fW[c] || H[s * n + c] != sc.fH[c];
        if (bad || L.size() != sc.fL.size() || T.size() != sc.fT.size()) return -1 - bad;
        for (size_t i = 0; i < L.size(); i++) bad += L[i] != sc.fL[i] || R[i] != sc.fR[i];
        for (size_t i = 0; i < T.size(); i++) bad += T[i] != sc.fT[i] || B[i] != sc.fB[i];
        return bad;
    }
};

// Short charts poured into the voids of a placed packing (PAIR_FILL=T). The charts the rows placed are drawn
// into a bitmap, every line widened by the gutter. The short ones (role 3) are boxes, tallest first, in bands
// from y = 0: a band is as tall as its first chart and offers every run of columns free over its height.
struct FillJob { RowJob r; unsigned *bits, *busy; int *seq, *pre, *run, *stp, *adv, *smax; int words, top, shape, rowBase, rowCount, tall; int* out; };   // tall: the list is not tallest first (blocks grown by a framed pairing): a band is as tall as the tallest chart still to come (smax)   // shape: the charts of a run are compacted by their profiles (the rows' steps), not set side by side as boxes
// The charts the rows did not place (positions from `start` on) get role 3: they go into the blank of the layout
struct LeftJob { RowJob r; int start; int* role; };
__global__ void kLeftRole(const LeftJob* jobs) {
    const LeftJob& f = jobs[blockIdx.y]; const RowJob& j = f.r;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= j.n) return;
    int c = orderAt(j, i), base = j.role ? j.role[c] : 0;
    f.role[c] = base < 2 && i >= f.start ? 3 : base;
}
__global__ void kFillMark(const FillJob* jobs) {           // one thread per (packing, texel row of a chart): a tall chart does not hold the launch up
    const FillJob& f = jobs[blockIdx.y]; const RowJob& j = f.r;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= f.rowCount) return;
    const int g0 = f.rowBase + idx; int lo = 0, hi = j.n - 1;   // the chart this row belongs to: the last one that starts at or before it
    while (lo < hi) { int mid = (lo + hi + 1) / 2; if (j.rowOff[mid] <= g0) lo = mid; else hi = mid - 1; }
    const int c = lo, r = g0 - j.rowOff[c];
    if (r >= j.H[c] || (j.role && j.role[c] >= 2)) return;
    const bool mir = j.prtl[c] != 0;
    const int y = j.py[c] + r, l = eL(j, c, mir, r), e = eR(j, c, mir, r);
    if (y < 0 || y >= f.top || e <= l) return;
    const int x0 = max(0, j.px[c] + l - j.g), x1 = min(j.AW, j.px[c] + e + j.g);
    if (x1 <= x0) return;
    const int w0 = x0 >> 5, w1 = (x1 - 1) >> 5; unsigned* row = f.bits + (size_t)y * f.words;
    for (int w = w0; w <= w1; w++) {
        unsigned m = 0xffffffffu;
        if (w == w0) m &= 0xffffffffu << (x0 & 31);
        if (w == w1) m &= 0xffffffffu >> (31 - ((x1 - 1) & 31));
        if (m == 0xffffffffu) row[w] = m; else atomicOr(row + w, m);   // a full word needs no atomic: every writer agrees
    }
}
__device__ inline int fillNext(const unsigned* b, int x, int AW, bool set) {   // first column >= x whose bit is `set`, or AW
    while (x < AW) {
        unsigned v = set ? b[x >> 5] : ~b[x >> 5];
        v &= 0xffffffffu << (x & 31);
        if (v) { int q = (x & ~31) + __ffs(v) - 1; return q < AW ? q : AW; }
        x = (x & ~31) + 32;
    }
    return AW;
}
static const int FILL_WIN = 2048;                          // charts of the list staged per band (more than a band usually takes)
// One block per packing. The short charts in order and the running sum of their widths are made first, so a
// run of free columns takes a whole stretch of the list with one binary search (thread 0); every chart then
// reads its place from the run it fell into. seq [n], pre [n + 1], run [3 n]: first chart, x, y of a run.
__global__ void kFillPour(const FillJob* jobs) {
    const FillJob& f = jobs[blockIdx.x]; const RowJob& j = f.r;
    __shared__ int sCnt[256], sSum[256], sY, sH, sI, sState, sM, sRuns; __shared__ unsigned sBusy[256];   // the band's busy columns, read by thread 0
    __shared__ int sPre[FILL_WIN], sWid[FILL_WIN];           // pre and width of the next charts of the list: thread 0's searches stay in shared memory
    int t = threadIdx.x, B = blockDim.x, per = (j.n + B - 1) / B, a = min(j.n, t * per), b = min(j.n, a + per);
    int cnt = 0, sum = 0;
    for (int i = a; i < b; i++) { int c = j.order[i]; if (j.role[c] == 3) { cnt++; sum += j.W[c] + j.g; } }
    sCnt[t] = cnt; sSum[t] = sum;
    __syncthreads();
    if (t == 0) {
        int c0 = 0, s0 = 0;
        for (int q = 0; q < B; q++) { int c1 = sCnt[q], s1 = sSum[q]; sCnt[q] = c0; sSum[q] = s0; c0 += c1; s0 += s1; }
        sM = c0; f.pre[c0] = s0; sY = 0; sI = 0; sState = 0; sRuns = 0;
    }
    __syncthreads();
    cnt = sCnt[t]; sum = sSum[t];
    for (int i = a; i < b; i++) { int c = j.order[i]; if (j.role[c] == 3) { f.seq[cnt] = c; f.pre[cnt] = sum; if (f.shape) f.stp[cnt] = j.pos[i].step; cnt++; sum += j.W[c] + j.g; } }
    __syncthreads();
    const int M = sM;
    if (f.shape) {
        // The advance from chart k - 1 to chart k of the list is the rows' compacted step (profiles and the chosen
        // orientation), not less than 0, and enough to clear the box of chart k - 2. pre[k] becomes the x of chart k
        // in a run that starts at chart 0; the charts of any run are then exactly as far apart.
        const int per2 = (M + B - 1) / B, ka = min(M, t * per2), kb = min(M, ka + per2); int s2 = 0;
        for (int k = ka; k < kb; k++) {
            int v = k ? f.stp[k] : 0; if (v < 0) v = 0;
            if (k >= 2) { int u = j.W[f.seq[k - 2]] + j.g - f.stp[k - 1]; if (u > v) v = u; }
            f.adv[k] = v; s2 += v;
        }
        sSum[t] = s2;
        __syncthreads();
        if (t == 0) { int s0 = 0; for (int q = 0; q < B; q++) { int s1 = sSum[q]; sSum[q] = s0; s0 += s1; } }
        __syncthreads();
        s2 = sSum[t];
        for (int k = ka; k < kb; k++) { s2 += f.adv[k]; f.pre[k] = s2; }
        __syncthreads();
    }
    if (f.tall) {                                          // smax[k]: the tallest of the charts k .. M - 1
        const int per4 = (M + B - 1) / B, ka = min(M, t * per4), kb = min(M, ka + per4); int m = 0;
        for (int k = ka; k < kb; k++) { int h = j.H[f.seq[k]]; if (h > m) m = h; }
        sSum[t] = m;
        __syncthreads();
        if (t == 0) { int later = 0; for (int q = B - 1; q >= 0; q--) { int own = sSum[q]; sCnt[q] = later; if (own > later) later = own; } }
        __syncthreads();
        m = sCnt[t];
        for (int k = kb - 1; k >= ka; k--) { int h = j.H[f.seq[k]]; if (h > m) m = h; f.smax[k] = m; }
        __syncthreads();
    }
    for (;;) {
        if (t == 0) {
            if (sI == M) sState = 1;
            else { sH = f.tall ? f.smax[sI] : j.H[f.seq[sI]]; if (sY + sH > j.AW) sState = 2; }
        }
        __syncthreads();
        if (sState) break;
        int ya = max(0, sY - j.g), yb = min(f.top, sY + sH + j.g);
        for (int w = t; w < f.words; w += B) {
            unsigned v = 0;
            for (int y = ya; y < yb; y++) v |= f.bits[(size_t)y * f.words + w];
            f.busy[w] = v; if (w < 256) sBusy[w] = v;
        }
        for (int q = t; q < FILL_WIN; q += B) {            // (sI is the band's first chart: set before the barrier above)
            int k = sI + q;
            sPre[q] = k <= M ? f.pre[k] : 0; sWid[q] = k < M ? j.W[f.seq[k]] : 0;
        }
        __syncthreads();
        if (t == 0) {
            const int i0 = sI; int i = sI, x = 0, r = sRuns; const unsigned* busy = f.words <= 256 ? sBusy : f.busy;
            #define PRE(k) ((k) - i0 < FILL_WIN ? sPre[(k) - i0] : f.pre[k])
            #define WID(k) ((k) - i0 < FILL_WIN ? sWid[(k) - i0] : j.W[f.seq[k]])
            while (i < M) {
                int x0 = fillNext(busy, x, j.AW, false);
                if (x0 >= j.AW) break;
                int x1 = fillNext(busy, x0, j.AW, true), room = x1 - x0 + j.g, base = PRE(i);
                x = x1;
                if (f.shape) {                             // charts i .. e: the last one must end inside the run
                    const int span = x1 - x0;
                    if (WID(i) > span) continue;
                    int lo = i, hi = i + 1, stepG = 1;         // a run takes few charts: gallop from i, then bisect
                    while (hi < M && PRE(hi) - base < span) { lo = hi; stepG *= 2; hi += stepG; }
                    if (hi > M - 1) hi = M - 1;
                    if (PRE(hi) - base >= span) hi = hi > lo ? hi - 1 : lo;
                    while (lo < hi) { int mid = (lo + hi + 1) / 2; if (PRE(mid) - base < span) lo = mid; else hi = mid - 1; }
                    while (lo > i && PRE(lo) - base + WID(lo) > span) lo--;
                    f.run[3 * r] = i; f.run[3 * r + 1] = x0; f.run[3 * r + 2] = sY; r++; i = lo + 1;
                    continue;
                }
                if (PRE(i + 1) - base > room) continue;
                int lo = i + 1, hi = M;                    // largest e with pre[e] - pre[i] <= room
                while (lo < hi) { int mid = (lo + hi + 1) / 2; if (PRE(mid) - base <= room) lo = mid; else hi = mid - 1; }
                f.run[3 * r] = i; f.run[3 * r + 1] = x0; f.run[3 * r + 2] = sY; r++; i = lo;
            }
            #undef PRE
            #undef WID
            sI = i; sRuns = r; sY += sH + j.g;
        }
        __syncthreads();
    }
    if (t == 0) f.out[0] = sState == 1;
    if (sState != 1) return;
    for (int k = t; k < M; k += B) {
        int lo = 0, hi = sRuns - 1;                        // the last run that starts at or before chart k
        while (lo < hi) { int mid = (lo + hi + 1) / 2; if (f.run[3 * mid] <= k) lo = mid; else hi = mid - 1; }
        int c = f.seq[k];
        j.px[c] = f.run[3 * lo + 1] + f.pre[k] - f.pre[f.run[3 * lo]]; j.py[c] = f.run[3 * lo + 2];
    }
}
struct RowBatch {                  // packings placed in one launch
    DevBuf buf, jobBuf, outs, fBits, fBusy, fJobs, fOuts, fList, leftRole, leftJobs; vector<RowJob> jobs; vector<int> fits, tops, filled, starts, leftWhich, jobRb, jobRows; int n = 0, AW = 0, shape = 0, tall = 0; size_t each = 0; bool left = false;   // fits: 0 no, 1 all placed, 2 (left) placed up to starts[]
    void add(const Store& st, int s, const int* L, const int* R, const int* T, const int* B, const int* role, int orient = 0, bool realOrder = false, int seed = 0) {
        RowJob j{}; j.n = st.n; j.AW = st.AW; j.g = st.g; j.S = st.S[s]; j.orient = orient; j.seed = seed;
        j.W = st.dW.p + (size_t)s * st.n; j.H = st.dH.p + (size_t)s * st.n; j.rowOff = st.dRow.p + (size_t)s * st.n; j.colOff = st.dCol.p + (size_t)s * st.n;
        j.order = realOrder ? st.dOrderReal.p : st.dOrder.p + (size_t)s * st.n; j.L = L; j.R = R; j.T = T; j.B = B; j.role = role;
        j.left = left; n = st.n; AW = st.AW; jobs.push_back(j); jobRb.push_back((int)st.rowBase[s]); jobRows.push_back((int)st.rows(s));
    }
    void run() { launch(0); finish(); }
    void launch(cudaStream_t stream) {                     // on its own stream the batch runs beside whatever else is queued
        int nj = jobs.size(); size_t per = n; each = rowScratch(per, AW); PfLap pf;
        if (!nj) return;
        buf.reserve(each * nj, 0);
        outs.reserve(4 * (size_t)nj, 0);
        if (getenv("PAIR_POISON")) CK(cudaMemset(buf.p, atoi(getenv("PAIR_POISON")), each * nj * sizeof(int)));   // debugging: the scratch starts with this byte everywhere
        for (int i = 0; i < nj; i++) { layoutRowJob(jobs[i], buf.p + each * i, per, AW); jobs[i].out = outs.p + 4 * i; }   // results side by side: one download
        jobBuf.reserve((sizeof(RowJob) * nj + 3) / 4, 0);
        CK(cudaMemcpyAsync(jobBuf.p, jobs.data(), sizeof(RowJob) * nj, cudaMemcpyHostToDevice, stream));   // in the kernels' own stream: a plain copy is not ordered before work on a non-blocking stream
        const RowJob* dj = (const RowJob*)jobBuf.p; dim3 grid((n + 255) / 256, nj);
        if (getenv("PAIR_ROWPROF")) {                      // time the three kernels one by one
            CK(cudaDeviceSynchronize()); double t0 = omp_get_wtime();
            kRowFlags<<<stepGrid(n, nj), 256, 0, stream>>>(dj); CK(cudaDeviceSynchronize()); double t1 = omp_get_wtime();
            kRowSteps<<<stepGrid(n, nj), 256, 0, stream>>>(dj); kRowTurn<<<nj, 256, 0, stream>>>(dj); CK(cudaDeviceSynchronize()); double t2 = omp_get_wtime();
            kRows<<<nj, ROW_T, 0, stream>>>(dj); CK(cudaDeviceSynchronize()); double t3 = omp_get_wtime();
            vector<int> o(4 * (size_t)nj); CK(cudaMemcpy(o.data(), outs.p, o.size() * sizeof(int), cudaMemcpyDeviceToHost));
            int mr = 0; for (int i = 0; i < nj; i++) mr = max(mr, o[4 * i + 1]);
            fprintf(stderr, "rows launch: %d jobs, flags %.2f ms, steps %.2f ms, rows %.2f ms (most rows in a job: %d)\n", nj, 1e3 * (t1 - t0), 1e3 * (t2 - t1), 1e3 * (t3 - t2), mr);
            return;
        }
        pf("rows|job set-up and upload");
        kRowFlags<<<stepGrid(n, nj), 256, 0, stream>>>(dj); pf("rows|orientation of every block (kRowFlags)");
        kRowSteps<<<stepGrid(n, nj), 256, 0, stream>>>(dj); pf("rows|compacted step to the neighbour (kRowSteps)");
        kRowTurn<<<nj, 256, 0, stream>>>(dj); pf("rows|orientation of every block by shortest path (kRowTurn)");
        kRows<<<nj, ROW_T, 0, stream>>>(dj); pf("rows|fold, push, choose per row (kRows)");
        CK(cudaGetLastError());
    }
    bool finished = false;
    void finish() {
        int nj = jobs.size(); PfLap pf;
        if (!nj || finished) return;
        finished = true;
        CK(cudaDeviceSynchronize());
        vector<int> all(4 * (size_t)nj); fits.resize(nj); tops.resize(nj); starts.resize(nj);
        CK(cudaMemcpy(all.data(), outs.p, all.size() * sizeof(int), cudaMemcpyDeviceToHost));
        for (int i = 0; i < nj; i++) { fits[i] = all[4 * i]; tops[i] = all[4 * i + 2]; starts[i] = all[4 * i + 1]; }
        pf("rows|results download");
    }
    // After finish(): the packings in `which` stopped early (fits 2). What they did not place gets role 3 and is
    // put into the blank of what they placed; filled[i] = 1 if everything found a place.
    void fillLeft(const vector<int>& which, cudaStream_t stream) {
        leftWhich = which; int m = which.size();
        if (!m) { fillWhich.clear(); filled.assign(jobs.size(), -1); return; }
        leftRole.reserve((size_t)n * m, 0); ljHost.assign(m, LeftJob{}); vector<LeftJob>& lj = ljHost;
        for (int q = 0; q < m; q++) { lj[q].r = jobs[which[q]]; lj[q].start = starts[which[q]]; lj[q].role = leftRole.p + (size_t)n * q; }
        leftJobs.reserve((sizeof(LeftJob) * m + 3) / 4, 0);
        CK(cudaMemcpyAsync(leftJobs.p, lj.data(), sizeof(LeftJob) * m, cudaMemcpyHostToDevice, stream));
        kLeftRole<<<dim3((n + 255) / 256, m), 256, 0, stream>>>((const LeftJob*)leftJobs.p);
        for (int q = 0; q < m; q++) jobs[which[q]].role = lj[q].role;
        fillLaunch(which, stream);
    }
    vector<int> leftRoleOf(int i) const {                  // roles of packing i after fillLeft
        vector<int> r(n, 0);
        for (size_t q = 0; q < leftWhich.size(); q++) if (leftWhich[q] == i) CK(cudaMemcpy(r.data(), leftRole.p + (size_t)n * q, (size_t)n * sizeof(int), cudaMemcpyDeviceToHost));
        return r;
    }
    vector<int> fillWhich; vector<LeftJob> ljHost; vector<FillJob> fjHost;   // the uploads' sources stay alive with the batch
    void fill(const vector<int>& which) { fillLaunch(which, 0); fillCollect(); }   // after finish(): pour the role-3 charts of these packings; filled[i] = 1 if all fit
    void fillLaunch(const vector<int>& which, cudaStream_t stream) {   // on its own stream it runs beside another batch's fill
        fillWhich = which; filled.assign(jobs.size(), -1); int m = which.size(), words = (AW + 31) / 32;
        if (!m) return;
        fjHost.assign(m, FillJob{}); vector<FillJob>& fj = fjHost; size_t total = 0; int mostRows = 0;
        for (int q = 0; q < m; q++) total += (size_t)min(AW, tops[which[q]]) * words;
        size_t list = 8 * (size_t)n + 1;                  // seq, pre, run, stp, adv, smax of one packing
        fBits.reserve(total + 1, 0); fBusy.reserve((size_t)words * m, 0); fOuts.reserve(m, 0); fList.reserve(list * m, 0);
        CK(cudaMemsetAsync(fBits.p, 0, (total + 1) * sizeof(int), stream));
        total = 0;
        for (int q = 0; q < m; q++) {
            fj[q].r = jobs[which[q]]; fj[q].words = words; fj[q].top = min(AW, tops[which[q]]);
            fj[q].bits = (unsigned*)fBits.p + total; fj[q].busy = (unsigned*)fBusy.p + (size_t)words * q; fj[q].out = fOuts.p + q;
            fj[q].seq = fList.p + list * q; fj[q].pre = fj[q].seq + n; fj[q].run = fj[q].pre + n + 1; fj[q].stp = fj[q].run + 3 * (size_t)n; fj[q].adv = fj[q].stp + n; fj[q].smax = fj[q].adv + n; fj[q].tall = tall; fj[q].shape = shape; fj[q].rowBase = jobRb[which[q]]; fj[q].rowCount = jobRows[which[q]]; mostRows = max(mostRows, fj[q].rowCount);
            total += (size_t)fj[q].top * words;
        }
        fJobs.reserve((sizeof(FillJob) * m + 3) / 4, 0);
        CK(cudaMemcpyAsync(fJobs.p, fj.data(), sizeof(FillJob) * m, cudaMemcpyHostToDevice, stream));
        const FillJob* dj = (const FillJob*)fJobs.p;
        if (getenv("PAIR_ROWPROF")) {
            CK(cudaDeviceSynchronize()); double t0 = omp_get_wtime();
            kFillMark<<<dim3((mostRows + 255) / 256, m), 256>>>(dj); CK(cudaDeviceSynchronize()); double t1 = omp_get_wtime();
            kFillPour<<<m, 256>>>(dj); CK(cudaDeviceSynchronize());
            fprintf(stderr, "fill launch: %d jobs, bitmap %.1f MB, mark %.2f ms, pour %.2f ms\n", m, total * 4e-6, 1e3 * (t1 - t0), 1e3 * (omp_get_wtime() - t1));
        } else { kFillMark<<<dim3((mostRows + 255) / 256, m), 256, 0, stream>>>(dj); kFillPour<<<m, 256, 0, stream>>>(dj); }
    }
    void fillCollect() {
        int m = fillWhich.size(); const vector<int>& which = fillWhich;
        if (!m) return;
        CK(cudaDeviceSynchronize());
        vector<int> o(m); CK(cudaMemcpy(o.data(), fOuts.p, m * sizeof(int), cudaMemcpyDeviceToHost));
        for (int q = 0; q < m; q++) filled[which[q]] = o[q];
    }
    void get(int i, vector<int>& fx, vector<int>& fy, vector<int>& px, vector<int>& py, vector<int>& prtl) const {
        const RowJob& j = jobs[i]; size_t b = (size_t)n * sizeof(int);
        fx.resize(n); fy.resize(n); px.resize(n); py.resize(n); prtl.resize(n);
        CK(cudaMemcpy(fx.data(), j.fx, b, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(fy.data(), j.fy, b, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(px.data(), j.px, b, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(py.data(), j.py, b, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(prtl.data(), j.prtl, b, cudaMemcpyDeviceToHost));
    }
};

// A replayed packing starts from the store's profiles with no roles: one launch instead of copies and fills from the host
__global__ void kPackInit(const int* sL, const int* sR, const int* sT, const int* sB, const int* sC, int* dst, size_t rows, size_t cols, int* role, int n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) { dst[i] = sL[i]; dst[rows + i] = sR[i]; if (sC) dst[2 * rows + 2 * cols + i] = sC[i]; }
    if (i < cols) { dst[2 * rows + i] = sT[i]; dst[2 * rows + cols + i] = sB[i]; }
    if (i < (size_t)n) role[i] = 0;
}
struct DevPack {                   // one packing with guests: its own profiles and per-chart arrays
    int s = 0, v = -1; DevBuf lines, wide, small, big, topBuf, trim; Flat f{}; int rb0 = 0, cb0 = 0, nRows = 0, nCols = 0;   // trim: [6 n] the blocks cut to their boxes after a framed pairing (kTrim);   // where the scale's lines start, and how many
    int* arr(int i) const { return small.p + (size_t)i * f.n; }
    void frameOn() { f.frame = 1; f.bb = arr(27); kBoxInit<<<(f.n + 255) / 256, 256>>>(f); }   // after init(): the store is a framed one
    void init(const Store& st, int scale, int k) {
        s = scale; f = st.view(s); f.k = k; int n = f.n; size_t rows = st.rows(s), cols = st.cols(s), rb = st.rowBase[s], cb = st.colBase[s]; rb0 = (int)rb; cb0 = (int)cb; nRows = (int)rows; nCols = (int)cols;
        lines.reserve(2 * rows + 2 * cols + (st.nHole ? rows : 0), 0); wide.reserve(2 * rows + 2 * cols, 0); small.reserve(31 * (size_t)n, 0);
        if (st.nHole) f.cL = lines.p + 2 * rows + 2 * cols - rb;   // the packing's own copy: guests use the hidden space up
        if (k) {
            if (st.nHole) CK(cudaMemcpy(lines.p + 2 * rows + 2 * cols, st.dCL.p + rb, rows * sizeof(int), cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(lines.p, st.dL.p + rb, rows * sizeof(int), cudaMemcpyDeviceToDevice)); CK(cudaMemcpy(lines.p + rows, st.dR.p + rb, rows * sizeof(int), cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(lines.p + 2 * rows, st.dT.p + cb, cols * sizeof(int), cudaMemcpyDeviceToDevice)); CK(cudaMemcpy(lines.p + 2 * rows + cols, st.dB.p + cb, cols * sizeof(int), cudaMemcpyDeviceToDevice));
        }
        // the offsets are global, so the pointers are moved back by the scale's base
        f.hL = lines.p - rb; f.hR = lines.p + rows - rb; f.hT = lines.p + 2 * rows - cb; f.hB = lines.p + 2 * rows + cols - cb;
        f.wL = wide.p - rb; f.wR = wide.p + rows - rb; f.wT = wide.p + 2 * rows - cb; f.wB = wide.p + 2 * rows + cols - cb;
        f.role = arr(0); f.tried = arr(1); f.cursor = arr(2); f.wasCursor = arr(3); f.wasTried = arr(4); f.cnt = arr(5);
        f.prop = arr(6); f.fO = arr(7); f.fDx = arr(8); f.fDy = arr(9); f.x1 = arr(10); f.y1 = arr(11);
        f.target = arr(12); f.head = arr(13); f.next = arr(14); f.taken = arr(15); f.gHost = arr(16); f.gO = arr(17); f.gDx = arr(18); f.gDy = arr(19);
        f.fS = arr(21); f.gSide = arr(22); f.gRound = arr(23);
        if (!k) {                                          // replay: kRpHost writes what it reads, except the roles
            size_t most = max(max(rows, cols), (size_t)n);
            kPackInit<<<(unsigned)((most + 255) / 256), 256>>>(st.dL.p + rb, st.dR.p + rb, st.dT.p + cb, st.dB.p + cb, st.nHole ? st.dCL.p + rb : nullptr, lines.p, rows, cols, arr(0), n);
            return;
        }
        CK(cudaMemset(arr(0), 0, 2 * (size_t)n * sizeof(int))); CK(cudaMemset(arr(2), 0xff, (size_t)n * sizeof(int)));
        CK(cudaMemset(f.target, 0, (size_t)n * sizeof(int))); CK(cudaMemset(f.head, 0xff, (size_t)n * sizeof(int)));
        CK(cudaMemset(f.prop, 0xff, (size_t)n * sizeof(int))); CK(cudaMemset(f.taken, 0, (size_t)n * sizeof(int)));
        if (k) {
            size_t nk = (size_t)n * k; big.reserve(23 * nk + 2, 0); f.live = big.p + 6 * nk; f.liveN = big.p + 7 * nk; CK(cudaMemset(f.liveN, 0, 2 * sizeof(int)));
            if (getenv("PAIR_SUB") && atoi(getenv("PAIR_SUB")) != 0) {   // experiment, off by default: 8 better / 6 worse of 88 at 16 rounds, 7 / 7 at 8
            f.sKey = big.p + 7 * nk + 2; f.sOs = f.sKey + 4 * nk; f.sDx = f.sOs + 4 * nk; f.sDy = f.sDx + 4 * nk; f.used = arr(26); CK(cudaMemset(f.used, 0, (size_t)n * sizeof(int))); }
            f.cand = big.p; f.pKey = big.p + nk; f.pOs = big.p + 2 * nk; f.pDx = big.p + 3 * nk; f.pDy = big.p + 4 * nk;
            f.pRound = big.p + 5 * nk; f.stamp = arr(24);
            if (getenv("PAIR_TOP")) {   // experiment, off: no gain (pairing 328 -> 331 ms over the 88 instances)
                topBuf.reserve(2 * (size_t)n + 2, 0); f.top = (unsigned long long*)topBuf.p; }
            CK(cudaMemset(f.cand, 0xff, 2 * 0 + nk * sizeof(int))); CK(cudaMemset(f.pRound, 0xff, nk * sizeof(int))); CK(cudaMemset(f.stamp, 0, (size_t)n * sizeof(int)));
        }
    }
    void get(vector<int>& v, const int* p) const { v.resize(f.n); if (f.n) CK(cudaMemcpy(v.data(), p, (size_t)f.n * sizeof(int), cudaMemcpyDeviceToHost)); }
};
struct RefScale {                  // what the pairing rounds need at their scale: host order, guests in 8 orientations
    DevBuf need, order, cavS, gW, gL, gR, gT, gB, depth, gmax; int gn = 0; bool framed = false;   // gW: widths, heights, row and column offsets of the 8 orientations
    void build(const Store& st, int s, const Store* truth = nullptr) {   // truth: st is its framed copy; what a chart needs and offers is measured on the charts themselves
        int n = st.n; gn = n; framed = truth != nullptr; Flat f = st.view(s); DevBuf cav; need.reserve(n, 0); cav.reserve(n, 0); depth.reserve(4 * (size_t)n, 0); gmax.reserve(2 * (size_t)n, 0);
        kHostInfo<<<(n + 255) / 256, 256>>>(truth ? truth->view(s) : f, need.p, cav.p, depth.p, gmax.p, nullptr);
        vector<int> c(n), ord(n), cs(n), four(32 * (size_t)n); size_t r = 0, cc = 0;
        if (n) CK(cudaMemcpy(c.data(), cav.p, (size_t)n * sizeof(int), cudaMemcpyDeviceToHost));
        vector<unsigned long long> key(n);                 // smallest cavity first, then by index
        for (int i = 0; i < n; i++) key[i] = (unsigned)c[i] ^ 0x80000000u;
        radixOrder(key, ord);
        for (int i = 0; i < n; i++) cs[i] = c[ord[i]];
        order.set(ord); cavS.set(cs);
        int* w = four.data(); int* h = w + 8 * (size_t)n; int* row = h + 8 * (size_t)n; int* col = row + 8 * (size_t)n;   // one upload for the four
        const int* Ws = &st.W[(size_t)s * n]; const int* Hs = &st.H[(size_t)s * n];
        for (int i = 0; i < n; i++) for (int o = 0; o < 8; o++) {
            int ww = (o & 1) ? Hs[i] : Ws[i], hh = (o & 1) ? Ws[i] : Hs[i], gi = i * 8 + o;
            w[gi] = ww; h[gi] = hh; row[gi] = (int)r; col[gi] = (int)cc; r += hh; cc += ww;
        }
        gW.set(four); gL.reserve(r, 0); gR.reserve(r, 0); gT.reserve(cc, 0); gB.reserve(cc, 0);
        attach(f);
        kOrient<<<(n * 8 + 255) / 256, 256>>>(f);
    }
    void attach(Flat& f) const {
        f.need = need.p; f.order = order.p; f.cavS = cavS.p; f.hDepth = getenv("PAIR_NOPRUNE") || framed ? nullptr : depth.p; f.gMax = gmax.p;   // framed: the depth of a cavity no longer bounds what fits
        f.gW = gW.p; f.gH = gW.p + 8 * (size_t)gn; f.gRow = gW.p + 16 * (size_t)gn; f.gCol = gW.p + 24 * (size_t)gn; f.gL = gL.p; f.gR = gR.p; f.gT = gT.p; f.gB = gB.p;
    }
};
// The pairing rounds of FlatPairing::runOnDevice on a store packing
static void pairRounds(DevPack& pk, const RefScale& ref, int rounds, int tries, int spread) {
    Flat& f = pk.f; ref.attach(f); f.tries = tries; f.spread = spread;
    int n = f.n, grid = (n + 255) / 256; size_t nk = (size_t)n * f.k;
    static const int fitWide = getenv("PAIR_FITWIDE") ? atoi(getenv("PAIR_FITWIDE")) : 100000;   // up to this many pairs the fit uses 4 threads per side and orientation
    static const bool mergeShare = getenv("PAIR_MERGE1") == nullptr;   // PAIR_MERGE1=1: one thread per guest, in the decision's launch (as before)
    PfLap pf; kWidenLines<<<(max(pk.nRows, pk.nCols) + 255) / 256, 256>>>(f, pk.rb0, pk.nRows, pk.cb0, pk.nCols); pf("pairing|widened profiles");   // once: mergeStep keeps the widened profiles current
    bool prof = getenv("PAIR_DEBUG") != nullptr || g_pfOn; double t[5] = {0, 0, 0, 0, 0}, w = 0;
    auto lap = [&](int i) { if (prof) { CK(cudaDeviceSynchronize()); double x = omp_get_wtime(); t[i] += x - w; w = x; } };
    if (prof) { CK(cudaDeviceSynchronize()); w = omp_get_wtime(); }
    // The rounds into the hidden space of hollow charts (8, large charts first). PAIR_HOLES=2: before the pairing, so
    // that large charts go in while they are still free; the pairing then works on what is left.
    static const bool holeFirst = getenv("PAIR_HOLES") && atoi(getenv("PAIR_HOLES")) == 2;
    auto holePhase = [&](int base) {
        if (!f.holeList || getenv("PAIR_SHELF")) return;
        PfLap ph;
        for (int r2 = 0; r2 < 8; r2++) {
            f.round = base + r2; f.spread = r2;
            kHoleReset<<<grid, 256>>>(f); kHoleProp<<<grid, 256>>>(f); kLink<<<grid, 256>>>(f); kDecideMerge<<<grid, 256>>>(f);
        }
        f.spread = spread; ph("pairing|into the hidden space of hollow charts");
    };
    const int base0 = holeFirst && f.holeList ? 8 : 0;
    if (holeFirst) { holePhase(0); if (prof) { CK(cudaDeviceSynchronize()); w = omp_get_wtime(); } }
    for (int round = 0; round < rounds; round++) {
        f.round = base0 + round;
        static const bool stat = getenv("PAIR_ROUNDSTAT") != nullptr;   // measurement: time and charts still trying, every round
        double r0 = 0; if (stat) { CK(cudaDeviceSynchronize()); r0 = omp_get_wtime(); }
        bool look = round % 4 == 3 || stat;                // reading the count back makes the host wait: not every round
        if (look) CK(cudaMemset(pk.arr(20), 0, sizeof(int)));
        kCandReset<<<grid, 256>>>(f, pk.arr(20)); lap(0);
        int active = 0;
        if (look) { CK(cudaMemcpy(&active, pk.arr(20), sizeof(int), cudaMemcpyDeviceToHost)); if (!active && (round % 4 == 3 || !stat)) break; }   // no chart has a host left to try: the later rounds would do nothing
        if (f.live) kFitLive<<<(unsigned)(nk < 8192 ? nk : 8192), nk <= (size_t)fitWide ? 128 : 32>>>(f); else kFit<<<(unsigned)nk, 32>>>(f);
        lap(1); kPickTarget<<<grid, 256>>>(f); lap(2); kLink<<<grid, 256>>>(f); lap(3);
        if (f.sKey && !getenv("PAIR_SHELF")) {              // the charts that lost ask their other sides: 3 more passes without a fit
            kDecide<<<grid, 256>>>(f);
            for (int pass = 1; pass < 4; pass++) { kSubPick<<<grid, 256>>>(f); kSubLink<<<grid, 256>>>(f); kSubDecide<<<grid, 256>>>(f); }
            kMergeTaken<<<grid, 256>>>(f);
        } else if (mergeShare) { kDecide<<<grid, 256>>>(f); kMergeShare<<<(n * MERGE_T + 255) / 256, 256>>>(f); }
        else kDecideMerge<<<grid, 256>>>(f);
        lap(4);
        if (stat) { CK(cudaDeviceSynchronize()); double dt = 1e3 * (omp_get_wtime() - r0); static DevBuf sb; sb.reserve(8, 0); CK(cudaMemset(sb.p, 0, 8 * sizeof(int))); kRoundStat<<<grid, 256>>>(f, sb.p); int o[8]; CK(cudaMemcpy(o, sb.p, sizeof(o), cudaMemcpyDeviceToHost));
            fprintf(stderr, "roundstat %d: %.3f ms | asking %d pairs %d fit %d | proposals %d dropped-as-host %d taken %d | hosts asked %d\n", round, dt, o[0], o[1], o[2], o[3], o[4], o[5], o[6]); }
    }
    if (g_pfOn) { pfAdd("pairing|candidate hosts (kCandReset)", t[0]); pfAdd("pairing|fit of every candidate pair (kFit)", t[1]); pfAdd("pairing|pick and target (kPickTarget)", t[2]); pfAdd("pairing|link (kLink)", t[3]); pfAdd("pairing|decide and merge (kDecideMerge)", t[4]); }
    else if (prof) fprintf(stderr, "  pairing kernels over %d rounds (ms): candidates %.2f  fit %.2f  pick %.2f  link %.2f  decide+merge %.2f\n", rounds, 1e3 * t[0], 1e3 * t[1], 1e3 * t[2], 1e3 * t[3], 1e3 * t[4]);
    if (!holeFirst) holePhase(rounds);                     // PAIR_HOLES=1: after the pairing, which stays as it was
    CK(cudaMemset(f.target, 0, (size_t)n * sizeof(int)));
    f.gL = f.gR = f.gT = f.gB = nullptr; f.hDepth = f.gMax = nullptr;   // the reference arrays belong to RefScale
}
static Plan planOf(const DevPack& pk) {
    Plan p; vector<int> role, host; int n = pk.f.n;
    vector<int> dx, dy;
    vector<int> four(4 * (size_t)n), two(2 * (size_t)n);  // gHost, gO, gDx, gDy and gSide, gRound sit side by side
    pk.get(role, pk.f.role);
    if (n) { CK(cudaMemcpy(four.data(), pk.arr(16), four.size() * sizeof(int), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(two.data(), pk.arr(22), two.size() * sizeof(int), cudaMemcpyDeviceToHost)); }
    host.assign(four.begin(), four.begin() + n); p.o.assign(four.begin() + n, four.begin() + 2 * n); dx.assign(four.begin() + 2 * n, four.begin() + 3 * n); dy.assign(four.begin() + 3 * n, four.end());
    p.side.assign(two.begin(), two.begin() + n); p.round.assign(two.begin() + n, two.end());
    p.host.assign(n, -1); p.off.assign(n, 0);
    for (int c = 0; c < n; c++) p.off[c] = p.side[c] < 2 ? dy[c] : dx[c];
    for (int c = 0; c < n; c++) if (role[c] == 2) { p.host[c] = host[c]; p.rounds = max(p.rounds, p.round[c] + 1); p.guests++; }
    return p;
}
// Replay. Guests of different hosts never touch the same data, so one thread per (packing, host) replays
// that host's guests round by round: fit the guests of a round, drop one that overlaps a larger one of
// the same round, merge, next round. One launch for all packings and all rounds.
struct ReplayJob { Flat f; const int *hosts, *first, *guest, *pO, *pSide, *pDx, *pDy, *pRound; int count, win; double ratio; };   // win > 0: only offsets within win of the scaled planned one
__global__ void kRpHost(const ReplayJob* jobs) {           // one block of 32 threads per (packing, host): the guests of a round side by side
    const ReplayJob j = jobs[blockIdx.y];
    const int i = blockIdx.x, t = threadIdx.x;
    if (i >= j.count) return;
    Flat f = j.f; const int h = j.hosts[i], end = j.first[i + 1];
    __shared__ int sK[32], sX[32], sY[32];
    widenStep(f, h, t, 32);                                // mergeStep keeps the widened profiles current from here on
    __syncthreads();
    for (int a = j.first[i]; a < end;) {
        int b = a, r = j.pRound[j.guest[a]];
        while (b < end && j.pRound[j.guest[b]] == r) b++;
        // fewer guests than threads: the threads share a guest's offsets and, below, its lines (share threads each)
        const int m = b - a, share = m < 32 ? 32 / m : 1, mine = m < 32 ? t % m : 0, sub = m < 32 ? t / m : 0;
        if (m < 32) {                                      // fit
            int c = j.guest[a + mine], o = j.pO[c], sd = j.pSide[c], key = INT_MAX, dx = 0, dy = 0, at = (int)floor((sd < 2 || sd == 4 ? j.pDy[c] : j.pDx[c]) * j.ratio + 0.5);
            if (sub < share) {
                if (sd == 4) { if (sub == 0) { if (j.win > 0) holeFit(f, c, h, o, key, dx, dy, at - j.win, at + j.win); else holeFit(f, c, h, o, key, dx, dy); } }
                else if (j.win > 0) fitStep(f, c, h, o * 4 + sd, key, dx, dy, at - j.win, at + j.win, sub, share);
                else fitStep(f, c, h, o * 4 + sd, key, dx, dy, 0, INT_MAX, sub, share);
            }
            sK[t] = key; sX[t] = dx; sY[t] = dy;
            __syncthreads();
            if (sub == 0) {                                // smallest key, then the first offset: what one thread finds
                int at2 = t; const bool horiz = sd < 2;
                for (int q = t + m; q < share * m; q += m) {
                    if (sK[q] == INT_MAX || sK[q] > sK[at2]) continue;
                    if (sK[q] < sK[at2] || (horiz ? sY[q] < sY[at2] : sX[q] < sX[at2])) at2 = q;
                }
                key = sK[at2]; dx = sX[at2]; dy = sY[at2];
                f.prop[c] = key == INT_MAX ? -1 : h; f.fO[c] = o; f.fS[c] = j.pSide[c]; f.fDx[c] = dx; f.fDy[c] = dy;
                f.x1[c] = dx + ((o & 1) ? f.H[c] : f.W[c]); f.y1[c] = dy + ((o & 1) ? f.W[c] : f.H[c]);
            }
        } else for (int e = a + t; e < b; e += 32) {
            int c = j.guest[e], o = j.pO[c], sd = j.pSide[c], key, dx, dy, at = (int)floor((sd < 2 || sd == 4 ? j.pDy[c] : j.pDx[c]) * j.ratio + 0.5);
            if (sd == 4) { if (j.win > 0) holeFit(f, c, h, o, key, dx, dy, at - j.win, at + j.win); else holeFit(f, c, h, o, key, dx, dy); }
            else if (j.win > 0) fitStep(f, c, h, o * 4 + sd, key, dx, dy, at - j.win, at + j.win);
            else fitStep(f, c, h, o * 4 + sd, key, dx, dy);
            f.prop[c] = key == INT_MAX ? -1 : h; f.fO[c] = o; f.fS[c] = j.pSide[c]; f.fDx[c] = dx; f.fDy[c] = dy;
            f.x1[c] = dx + ((o & 1) ? f.H[c] : f.W[c]); f.y1[c] = dy + ((o & 1) ? f.W[c] : f.H[c]);
        }
        __syncthreads();
        for (int e = a + t; e < b; e += 32) {              // decideStep()'s rule among the guests of this round
            int c = j.guest[e]; bool keep = f.prop[c] >= 0;
            for (int q = a; q < b && keep; q++) {
                int d = j.guest[q];
                if (d == c || f.prop[d] < 0 || !(f.box[d] > f.box[c] || (f.box[d] == f.box[c] && d < c))) continue;
                if (f.fDx[c] < f.x1[d] + f.g && f.fDx[d] < f.x1[c] + f.g && f.fDy[c] < f.y1[d] + f.g && f.fDy[d] < f.y1[c] + f.g) keep = false;
            }
            f.taken[c] = keep;
        }
        __syncthreads();
        f.round = r;
        if (m < 32) { if (sub < share) mergeStep(f, j.guest[a + mine], false, sub, share); }   // minima / maxima: any order, any number of writers
        else for (int e = a + t; e < b; e += 32) mergeStep(f, j.guest[e], false);
        __syncthreads();
        a = b;
    }
}
struct PlanDev { DevBuf all; const int *hosts = nullptr, *first = nullptr, *guest = nullptr; int count = 0; };   // guests grouped by host, then by round; one upload
static void replayBatch(vector<unique_ptr<DevPack>>& packs, const vector<Plan>& plans, const vector<unique_ptr<DevPack>>& refs, const Store& st) {
    int win = getenv("PAIR_RPWIN") ? atoi(getenv("PAIR_RPWIN")) : 3;
    int np = packs.size(), most = 0;
    if (!np) return;
    vector<PlanDev> pd(plans.size());
    for (size_t v = 0; v < plans.size(); v++) {
        const Plan& pl = plans[v]; int n = pl.host.size(); vector<int> g, hosts, first;
        for (int c = 0; c < n; c++) if (pl.host[c] >= 0) g.push_back(c);
        sort(g.begin(), g.end(), [&](int a, int b) { return pl.host[a] != pl.host[b] ? pl.host[a] < pl.host[b] : pl.round[a] != pl.round[b] ? pl.round[a] < pl.round[b] : a < b; });
        for (size_t i = 0; i < g.size(); i++) if (i == 0 || pl.host[g[i]] != pl.host[g[i - 1]]) { hosts.push_back(pl.host[g[i]]); first.push_back(i); }
        first.push_back(g.size());
        pd[v].count = hosts.size(); most = max(most, pd[v].count);
        vector<int> all(hosts); all.insert(all.end(), first.begin(), first.end()); all.insert(all.end(), g.begin(), g.end());
        pd[v].all.set(all); pd[v].hosts = pd[v].all.p; pd[v].first = pd[v].all.p + hosts.size(); pd[v].guest = pd[v].first + first.size();
    }
    if (!most) return;
    vector<ReplayJob> jobs(np); DevBuf jb;
    for (int i = 0; i < np; i++) {
        const PlanDev& p = pd[packs[i]->v]; ReplayJob& j = jobs[i];
        const DevPack& rp = *refs[packs[i]->v];           // the plan's per-guest values are still on the device, in the pairing's packing
        j.f = packs[i]->f; j.hosts = p.hosts; j.first = p.first; j.guest = p.guest; j.pO = rp.arr(17); j.pSide = rp.arr(22); j.pDx = rp.arr(18); j.pDy = rp.arr(19); j.pRound = rp.arr(23);
        j.count = p.count; j.win = win; j.ratio = st.S[packs[i]->s] / plans[packs[i]->v].S;
    }
    jb.reserve((sizeof(ReplayJob) * jobs.size() + 3) / 4, 0);
    CK(cudaMemcpy(jb.p, jobs.data(), sizeof(ReplayJob) * jobs.size(), cudaMemcpyHostToDevice));
    kRpHost<<<dim3(most, np), 32>>>((const ReplayJob*)jb.p);
    CK(cudaGetLastError());
}
// The packing as transformed outlines, from the flat arrays of the chosen packing
// bW, bH, ox, oy (framed pairing, else null): a block's box is no longer its host's; chart c lies at (ox, oy) in it
static void writeFlatJson(const char* path, const vector<Poly>& base, int AW, double S, const int* W, const int* H, const vector<int>& role,
                          const vector<int>& gHost, const vector<int>& gO, const vector<int>& gDx, const vector<int>& gDy,
                          const vector<int>& fx, const vector<int>& fy, const vector<int>& px, const vector<int>& py, const vector<int>& prtl, bool ok,
                          const int* bW = nullptr, const int* bH = nullptr, const int* ox = nullptr, const int* oy = nullptr) {
    FILE* f = fopen(path, "w");
    if (!f) { fprintf(stderr, "cannot write %s\n", path); exit(2); }
    fprintf(f, "{\"atlas\": %d, \"scale\": %.6f, \"charts\": [", AW, S);
    for (size_t c = 0; ok && c < base.size(); c++) {
        bool guest = !role.empty() && role[c] == 2; int h = guest ? gHost[c] : (int)c;
        Poly p = base[c];
        for (auto& q : p) { q.x *= S; q.y *= S; }
        if (guest) p = orientPoly(p, gO[c], W[c], H[c]);
        fprintf(f, "%s{\"id\": %zu, \"poly\": [", c ? ", " : "", c);
        for (size_t i = 0; i < p.size(); i++) {
            double x = p[i].x + (ox ? ox[c] : guest ? gDx[c] : 0), y = p[i].y + (oy ? oy[c] : guest ? gDy[c] : 0);
            const int Wh = bW ? bW[h] : W[h], Hh = bH ? bH[h] : H[h];
            if (fx[h]) x = Wh - x;
            if (fy[h]) y = Hh - y;
            if (prtl[h]) x = Wh - x;
            fprintf(f, "%s[%.6f, %.6f]", i ? ", " : "", x + px[h], y + py[h]);
        }
        fprintf(f, "]}");
    }
    fprintf(f, "]}\n"); fclose(f);
}
// Largest k of k / NS that is not ruled out. Charts are disjoint and keep the gutter g, so the charts grown by g / 2
// are disjoint inside the atlas grown by g / 2; a chart of area a grown by d covers at least (sqrt(a) + 2d)^2
// (Brunn-Minkowski with a square). Also the longest box side must fit. Scales above this cannot be packed by anyone.
static int scaleBound(const Extents& X, int NS, int AW, int g) {
    const double d = g / 2, room = ((double)AW + 2 * d) * ((double)AW + 2 * d), n = X.ex.size();
    int k = NS;
    for (; k > 1; k--) {
        double S = (double)k / NS;
        if (iceil(X.longest * S - EPS) <= AW && S * S * X.sumA + 4 * d * S * X.sumRootA + 4 * d * d * n <= room) break;
    }
    return k;
}
// Largest k of k / NS at which the chart boxes fit on plain shelves (tallest first, no pushing up): a
// quick estimate from below of the scale that fits, made on the host.
static int shelfBest(const Extents& X, int NS, int AW, int g) {
    const double* sx = X.sx.data(); const double* sy = X.sy.data(); const int n = X.sx.size();
    auto fits = [&](int k) {
        double S = (double)k / NS; long long x = 0, y = 0, rowH = 0;
        if (n && max(1, iceil(sy[0] * S - EPS)) > AW) return false;   // the tallest chart: no other is taller
        for (int i = 0; i < n; i++) {
            int w = max(1, iceil(sx[i] * S - EPS));
            if (w > AW) return false;
            if (x + w > AW) { y += rowH + g; x = 0; rowH = 0; }
            if (!rowH) rowH = max(1, iceil(sy[i] * S - EPS));   // a row is as tall as its first chart
            x += w + g;
        }
        return y + rowH <= AW;
    };
    int lo = 0, hi = NS + 1;
    while (hi - lo > 1) { int mid = (lo + hi) / 2; if (fits(mid)) lo = mid; else hi = mid; }
    return lo;
}
// Row variants: {orientation rule of kRowFlags, order by real height}. Every packing is placed once per variant
// in the same launch (the launch takes as long as its slowest packing, so they cost little time).
// Variant v >= 4 is randomised (seed v): rule 0 with random reflections and a slightly shuffled order.
static const int ROW_VARIANTS[4][2] = {{0, 0}, {1, 0}, {2, 0}, {0, 1}};
// Variants 4 and 5: the orientation of every block chosen by kRowTurn so that the steps along the order are shortest;
// 4: the mirror only (upside down by rule 0), 5: mirror and upside down.
static inline int rvOrient(int v) { return v < 4 ? ROW_VARIANTS[v][0] : v == 4 ? 3 : v == 5 ? 4 : 0; }
static inline bool rvReal(int v) { return v < 4 ? ROW_VARIANTS[v][1] != 0 : v < 6 ? false : (v & 2) != 0; }
static inline int rvSeed(int v) { return v < 6 ? 0 : v; }
// Short charts need no profiles: their boxes go on plain shelves above the rows (PAIR_SHELF=T: charts at most T
// texels tall at the scale). The shelves of a scale are prefix sums; here they are made on the host.
__global__ void kShelfRole(const int* role, const int* H, int* out, int n, int T) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < n) out[c] = role[c] == 0 && H[c] <= T ? 3 : role[c];
}
// Height of the shelves of the charts with role 3 (tallest first); with px: also their places from y0.
static int shelfPack(const Store& st, int s, const int* role, int y0, int* px, int* py) {
    const int* W = &st.W[(size_t)s * st.n]; const int* H = &st.H[(size_t)s * st.n];
    int x = 0, y = 0, rowH = 0;
    for (int c : st.realOrder) {
        if (role[c] != 3) continue;
        if (x + W[c] > st.AW) { y += rowH + st.g; x = 0; rowH = 0; }
        if (!rowH) rowH = H[c];
        if (px) { px[c] = x; py[c] = y0 + y; }
        x += W[c] + st.g;
    }
    return y + rowH;
}
// The whole run. Returns the best k (0: nothing fits) and writes the packing.
// ms: estimate, raster, pairing, replay, rows, output; windows: how many windows of scales were needed.
static int runOnStore(const vector<Poly>& base, const Params& pr, int NS, const char* outPath, int& guestsOut, int& variantOut, double ms[7], int& windows) {   // ms[5]: result download and file, ms[6]: input preparation and upload; both outside the reported time
    // PAIR_PHASES=1: wait for the device at every step, so that the times of the steps are exact; then the
    // placement without guests does not overlap the pairing and the total is larger
    g_pfOn = getenv("PAIR_PROF") != nullptr; g_pf.clear();
    // PAIR_BUDGET=<ms> (off by default): the rows without guests are waited for before the nesting starts, and at that
    // point and after the rows with guests the run stops if the budget is used up; it then writes the best packing
    // it has (no nesting, or no left-over fill). The result depends on the clock, so it is not deterministic.
    // PAIR_AHEAD=<a>,<b> (default 1,1): the nesting starts only if a times the time spent so far is within the
    // budget, the fill only if b times it is; a and b are the expected growth of the time over the next stage.
    static const double budget = getenv("PAIR_BUDGET") ? atof(getenv("PAIR_BUDGET")) : 0; const double wB = wall();
    static double aheadA = 1, aheadB = 1; static const bool aheadSet = getenv("PAIR_AHEAD") && sscanf(getenv("PAIR_AHEAD"), "%lf,%lf", &aheadA, &aheadB) == 2; (void)aheadSet;
    bool stopA = false, stopB = false; double stageMs[3] = {0, 0, 0}; int stageK[3] = {0, 0, 0}, stage = 2;
    auto spent = [&] { return 1e3 * (wall() - wB); };
    static const bool phases = getenv("PAIR_PHASES") != nullptr || g_pfOn; static cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));   // non-blocking: work on the default stream does not wait for it
    auto now = [] { if (phases) CK(cudaDeviceSynchronize()); return wall(); };
    g_arena.on = true;                                     // every buffer of this run comes from the arena
    int win = getenv("PAIR_WINDOW") ? atoi(getenv("PAIR_WINDOW")) : NS, refOff = getenv("PAIR_REF") ? atoi(getenv("PAIR_REF")) : 5;   // window: every scale from the estimate up, so one pass and no second window
    int nv = getenv("PAIR_PLANS") ? min(NVAR - 1, atoi(getenv("PAIR_PLANS"))) : 1;
    int nrv = getenv("PAIR_ORIENTS") ? max(1, atoi(getenv("PAIR_ORIENTS"))) : 6;   // 4 rules and 2 chosen by shape; PAIR_ORIENTS=4: the rules only   // row variants tried per packing
    {   // keep the working memory of one launch under about 6 GB
        size_t per = rowScratch(base.size(), pr.AW) * sizeof(int) * (size_t)win * 2;
        while (nrv > 4 && per * nrv > ((size_t)6 << 30)) nrv--;
    }
    bool noPair = getenv("PAIR_NOPAIR") != nullptr;      // experiment: rows only
    int shelfT = getenv("PAIR_SHELF") ? atoi(getenv("PAIR_SHELF")) : 0;   // experiment: charts this short go on shelves
    int fillT = getenv("PAIR_FILL") ? atoi(getenv("PAIR_FILL")) : 0;      // charts this short are poured into the voids of the rows
    // Experiment (PAIR_BIG=n, off by default): from n charts on, the pour instead of the pairing.
    // Measured on the 12 such instances of bench_all: the same scale as with pairing in 42% of the time.
    int bigN = getenv("PAIR_BIG") ? atoi(getenv("PAIR_BIG")) : 0;
    if (bigN && (int)base.size() >= bigN && !getenv("PAIR_FILL") && !getenv("PAIR_SHELF") && !noPair) { fillT = 32; noPair = true; }
    if (fillT) shelfT = fillT;
    for (int q = 0; q < 7; q++) ms[q] = 0;
    Extents ext; g_inputMs = 0; { double u0 = wall(); ext.flatten(base); g_inputMs += 1e3 * (wall() - u0); } ms[6] = g_inputMs;
    double w0 = wall();
    ext.build(base);
    int lo = max(1, shelfBest(ext, NS, pr.AW, pr.g)), bestK = 0, failedAt = NS + 1; guestsOut = 0; variantOut = NVAR - 1; windows = 0;
    // Experiment PAIR_ALLSCALES=1: no range at all, every scale 1..NS like TABI; the pairing keeps the
    // scale it has with the range (lo + refOff), so the result does not change.
    static const bool allScales = getenv("PAIR_ALLSCALES") != nullptr;
    if (allScales) { refOff += lo - 1; lo = 1; }
    // no scale above kUp can fit, so none is rasterised or placed (PAIR_NOBOUND=1: as before, every scale up to NS)
    const int kUp = getenv("PAIR_NOBOUND") || allScales ? NS : scaleBound(ext, NS, pr.AW, pr.g);
    ms[0] = 1e3 * (wall() - w0); if (g_pfOn) pfAdd("estimate|shelf bisection (host)", 1e-3 * ms[0]);
    for (int attempt = 0; attempt < 8; attempt++) {        // a window of scales; another one if the estimate was off
        int hi = min(min(NS, kUp), lo + win - 1); vector<int> ks;
        hi = max(hi, min(NS, lo + refOff));                // the pairing's scale stays where it was, so the result does not change
        for (int k = lo; k <= hi; k++) ks.push_back(k);
        g_arena.reset(); windows++;
        double w1 = now();
        Store st; st.build(ext, ks, NS, pr.AW, pr.g);
        double w2 = now(); ms[1] += 1e3 * (w2 - w1) - (g_inputMs - ms[6]); ms[6] = g_inputMs;   // the raster without the upload of the vertices
        if (getenv("PAIR_SELFTEST")) for (int s : {0, (int)ks.size() - 1}) fprintf(stderr, "self-test: scale %d/%d, %lld profile lines differ from the host raster\n", ks[s], NS, st.selfTest(base, s));
        w2 = now();
        vector<unique_ptr<DevPack>> refPacks, packs; vector<Plan> plans; RefScale ref; RowBatch off, on, top;
        // Experiment PAIR_FRAME=1: the pairing works on profiles with an empty frame around every chart, so a guest need
        // not stay inside its host's box; the blocks are cut to their new boxes before the rows (kTrim).
        static const bool framed = getenv("PAIR_FRAME") != nullptr; Store stF; const Store& sp = framed ? stF : st; on.tall = framed;
        // What the rows of a scale cannot place goes into the blank of what they placed (fillLeft). PAIR_LEFT=0: off
        // (as before), 1: as boxes side by side, default 2: compacted by shape.
        const int leftMode = getenv("PAIR_LEFT") ? atoi(getenv("PAIR_LEFT")) : 2;
        const bool leftOn = leftMode != 0 && !shelfT; off.left = on.left = leftOn;
        const bool leftShape = leftOn && leftMode != 1; off.shape = on.shape = leftShape;
        int rs = min((int)ks.size() - 1, refOff);          // the pairing rounds run at this scale of the window
        bool full = false;                                 // the largest scale of all fits without guests: nothing to gain
        int topJob = 0;
        if (hi == NS) {
            for (int rv = 0; rv < nrv; rv++) top.add(st, (int)ks.size() - 1, st.dL.p, st.dR.p, st.dT.p, st.dB.p, nullptr, rvOrient(rv), rvReal(rv), rvSeed(rv));
            top.run();
            for (int rv = nrv - 1; rv >= 0; rv--) if (top.fits[rv] == 1) { full = true; topJob = rv; }
            ms[4] += 1e3 * (now() - w2); w2 = now();
        }
        if (full) {                                        // done: the packing of that launch is the result
            int s = (int)ks.size() - 1; vector<int> none, fx, fy, px, py, prtl; CK(cudaDeviceSynchronize()); double w5 = now();
            top.get(topJob, fx, fy, px, py, prtl); bestK = NS; guestsOut = 0; variantOut = NVAR - 1;
            writeFlatJson(outPath, base, pr.AW, st.S[s], &st.W[(size_t)s * st.n], &st.H[(size_t)s * st.n], none, none, none, none, none, fx, fy, px, py, prtl, true);
            ms[5] += 1e3 * (now() - w5);
            break;
        }
        int nS0 = ks.size(); vector<int> offRole, offShelf(nS0, 0); DevBuf dOffRole;   // roles without guests: 3 = on the shelves
        if (shelfT) {
            offRole.assign((size_t)nS0 * st.n, 0);
            for (int s = 0; s < nS0; s++) {
                int* r = &offRole[(size_t)s * st.n];
                for (int c = 0; c < st.n; c++) r[c] = st.H[(size_t)s * st.n + c] <= shelfT ? 3 : 0;
                offShelf[s] = shelfPack(st, s, r, 0, nullptr, nullptr);
            }
            dOffRole.set(offRole);
        }
        // every scale of the window without guests: launched now on its own stream, it runs beside the pairing
        for (int rv = 0; rv < nrv; rv++) for (int s = 0; s < (int)ks.size(); s++) off.add(st, s, st.dL.p, st.dR.p, st.dT.p, st.dB.p, shelfT ? dOffRole.p + (size_t)s * st.n : nullptr, rvOrient(rv), rvReal(rv), rvSeed(rv));
        off.launch(side);
        if (phases) { off.finish(); ms[4] += 1e3 * (now() - w2); w2 = now(); }
        if (budget > 0 && !shelfT) {                       // first stop: the rows without guests are back
            off.finish(); int kA = 0;
            for (int i = 0; i < nrv * (int)ks.size(); i++) if (off.fits[i] == 1) kA = max(kA, ks[i % (int)ks.size()]);
            if (!stopA) { stageMs[0] = spent(); stageK[0] = max(bestK, kA); }
            if (aheadA * spent() >= budget) { stopA = true; stage = 0; }   // kept for a later window of scales too
        }
        if (pr.pair && !full && !noPair && !stopA) {
            double q0 = now();
            if (framed) { PfLap pf; stF.buildFramed(st); pf("pairing|framed copy of the profiles"); }
            { PfLap pf; ref.build(sp, rs, framed ? &st : nullptr); pf("pairing|reference scale: guests in 8 orientations, cavities"); }
            if (phases && getenv("PAIR_DEBUG")) fprintf(stderr, "  reference scale set-up %.2f ms\n", 1e3 * (now() - q0));
            for (int v = 0; v < nv; v++) {
                double q1 = now();
                PfLap pfp; refPacks.emplace_back(new DevPack()); DevPack& pk = *refPacks.back(); pk.init(sp, rs, g_var[v].k); pk.v = v; if (framed) pk.frameOn(); pfp("pairing|packing set-up (copies of the profiles)");
                if (phases && getenv("PAIR_DEBUG")) fprintf(stderr, "  packing set-up %.2f ms\n", 1e3 * (now() - q1));
                int cap = getenv("PAIR_ROUNDS") ? atoi(getenv("PAIR_ROUNDS")) : g_var[v].rounds;
                pairRounds(pk, ref, getenv("PAIR_ROUNDS") ? cap : g_var[v].rounds, pr.tries, pr.spread);   // PAIR_ROUNDS: experiments, also beyond the setting's number
                double q2 = now();
                { PfLap pf; plans.push_back(planOf(pk)); plans.back().S = st.S[rs]; pf("pairing|plan download"); }
                if (phases && getenv("PAIR_DEBUG")) fprintf(stderr, "  plan download %.2f ms\n", 1e3 * (now() - q2));
                if (getenv("PAIR_DEBUG")) {                // guests taken per round
                    vector<int> per(plans.back().rounds, 0); for (size_t c = 0; c < plans.back().host.size(); c++) if (plans.back().host[c] >= 0) per[plans.back().round[c]]++;
                    int inHole = 0; for (size_t c = 0; c < plans.back().host.size(); c++) inHole += plans.back().host[c] >= 0 && plans.back().side[c] == 4;
                    fprintf(stderr, "window %d-%d, plan %d at %d: %d guests (%d in hidden space of %d hollow charts) in %d rounds:", lo, hi, v, ks[rs], plans.back().guests, inHole, st.nHole, plans.back().rounds); for (int x : per) fprintf(stderr, " %d", x); fprintf(stderr, "\n");
                }
            }
        }
        double w3 = now(); ms[2] += 1e3 * (w3 - w2);
        // The batch without guests first: a packing with guests at a scale it already fits cannot win (at equal scale
        // the one without guests is taken), so the plan is replayed and placed only above its best scale.
        int offBest = -1;
        if (!shelfT) { off.finish(); for (int i = 0; i < nrv * (int)ks.size(); i++) if (off.fits[i] == 1 && i % (int)ks.size() > offBest) offBest = i % (int)ks.size(); }
        for (int s = 0; s < (int)ks.size(); s++) for (size_t v = 0; v < plans.size(); v++) if (s != rs && s > offBest && plans[v].guests) {
            packs.emplace_back(new DevPack()); packs.back()->init(sp, s, 0); packs.back()->v = v; if (framed) packs.back()->frameOn();
        }
        double q3 = now(); if (g_pfOn) pfAdd("replay|packing set-up (copies of the profiles)", q3 - w3);
        { PfLap pf; replayBatch(packs, plans, refPacks, sp); pf("replay|plan upload and kernel (kRpHost)"); }
        double w4 = now(); ms[3] += 1e3 * (w4 - w3);
        if (phases && getenv("PAIR_DEBUG")) fprintf(stderr, "  replay: set-up of %zu packings %.2f ms, rounds %.2f ms\n", packs.size(), 1e3 * (q3 - w3), 1e3 * (w4 - q3));
        vector<DevPack*> paired;                           // jobs: per row variant every scale without guests, then per row variant every paired packing
        int nS = ks.size(), nOff = nrv * nS;
        for (auto& p : refPacks) if (p->s > offBest) paired.push_back(p.get());
        for (auto& p : packs) if (p->s > offBest) paired.push_back(p.get());
        // Guests in hidden space do not change a block, so a packing is placed twice: without them (exactly the
        // packing of the first phase, listed first, so it wins ties) and with them.
        vector<int> withHole(paired.size(), 0); bool holeGuests = false;
        for (auto& pl : plans) for (size_t c = 0; c < pl.host.size() && !holeGuests; c++) holeGuests = pl.host[c] >= 0 && pl.side[c] == 4;
        if (shelfT) holeGuests = false;
        if (holeGuests) {
            size_t m = paired.size();
            for (size_t q = 0; q < m; q++) {
                kRoleNoHole<<<(st.n + 255) / 256, 256>>>(paired[q]->f.role, paired[q]->f.gSide, paired[q]->arr(25), st.n);
                paired.push_back(paired[q]); withHole.push_back(1);
            }
        }
        auto roleOf = [&](int q) { return holeGuests && !withHole[q] ? paired[q]->arr(25) : paired[q]->f.role; };
        int nP = paired.size();
        vector<vector<int>> onRole(nP); vector<int> onShelf(nP, 0);
        if (shelfT) for (DevPack* p : paired) kShelfRole<<<(st.n + 255) / 256, 256>>>(p->f.role, p->f.H, p->arr(25), st.n, shelfT);
        if (framed) for (DevPack* p : paired) {            // every block cut to the box of what it holds now
            const size_t n1 = st.n; p->trim.reserve(6 * n1, 0); int* t = p->trim.p;
            kTrim<<<(st.n + 255) / 256, 256>>>(p->f, t, t + n1, t + 2 * n1, t + 3 * n1, t + 4 * n1, t + 5 * n1);
        }
        for (int rv = 0; rv < nrv; rv++) for (int q = 0; q < nP; q++) {
            DevPack* p = paired[q]; on.add(st, p->s, p->f.hL, p->f.hR, p->f.hT, p->f.hB, shelfT ? p->arr(25) : roleOf(q), rvOrient(rv), rvReal(rv), rvSeed(rv));
            if (framed) {                                  // the rows see the blocks' own boxes and line offsets
                const size_t n1 = st.n; const int* t = p->trim.p; RowJob& j = on.jobs.back();
                j.W = t; j.H = t + n1; j.rowOff = t + 2 * n1; j.colOff = t + 3 * n1;
                on.jobRb.back() = (int)stF.rowBase[p->s]; on.jobRows.back() = (int)stF.rows(p->s);
            }
        }
        on.launch(0);
        if (shelfT) {
            for (int q = 0; q < nP; q++) paired[q]->get(onRole[q], paired[q]->arr(25));
            for (int q = 0; q < nP; q++) onShelf[q] = shelfPack(st, paired[q]->s, onRole[q].data(), 0, nullptr, nullptr);
        }
        off.finish(); on.finish();
        if (getenv("PAIR_ONSTAT")) {                       // debugging: what the rows made of every paired packing
            for (int i = 0; i < nrv * nP; i++) fprintf(stderr, "on job %d: scale %d variant %d fits %d rows/start %d top %d\n", i, ks[paired[i % nP]->s], i / nP, on.fits[i], on.starts[i], on.tops[i]);
            for (int i = 0; i < nOff; i++) if (i / nS == 0) fprintf(stderr, "off job %d: scale %d fits %d rows/start %d top %d\n", i, ks[i % nS], off.fits[i], off.starts[i], off.tops[i]);
        }
        if (fillT) {                                       // packings whose rows fit and that would beat the best so far
            vector<int> a, b;
            for (int i = 0; i < nOff; i++) if (off.fits[i] && offShelf[i % nS] && ks[i % nS] > bestK) a.push_back(i);
            for (int i = 0; i < nrv * nP; i++) if (on.fits[i] && onShelf[i % nP] && ks[paired[i % nP]->s] > bestK) b.push_back(i);
            off.fill(a); on.fill(b);
        }
        auto fits = [&](int i) {
            int ok = i < nOff ? off.fits[i] : on.fits[i - nOff], top = i < nOff ? off.tops[i] : on.tops[i - nOff], sh = i < nOff ? offShelf[i % nS] : onShelf[(i - nOff) % nP];
            if (fillT) return ok && (sh == 0 || (i < nOff ? off.filled[i] : on.filled[i - nOff]) == 1);
            return ok == 1 && (sh == 0 || top + sh <= pr.AW);   // the frontline already holds the gutter under the shelves
        };
        auto packOf = [&](int i) { return i < nOff ? (DevPack*)nullptr : paired[(i - nOff) % nP]; };
        auto scaleOf = [&](int i) { return i < nOff ? i % nS : paired[(i - nOff) % nP]->s; };
        int roundBest = 0, job = -1;
        for (int i = 0; i < nOff + nrv * nP; i++) { int k = ks[scaleOf(i)]; if (fits(i) && k > roundBest) { roundBest = k; job = i; } }
        int leftJob = -1;
        if (budget > 0) {                                  // second stop: the rows with guests are back
            if (!stopA && !stopB) { stageMs[1] = spent(); stageK[1] = max(bestK, roundBest); }
            if (!stopA && aheadB * spent() >= budget) { stopB = true; stage = 1; }
        }
        if (leftOn && !stopA && !stopB) {                                      // packings above that scale that stopped early: what is left goes into their blank
            PfLap pfl; vector<int> a, b; int floorK = max(roundBest, bestK);
            // Every packing that stopped early is tried. PAIR_LEFTONE=1: per scale and batch only the one that placed the
            // most positions (8.5% instead of 13% more time, 45 instead of 47 of 88 instances gain).
            static const bool leftAll = getenv("PAIR_LEFTONE") == nullptr;
            vector<int> bestOff(nS, -1), bestOn(nS, -1);
            static const int fillCap = getenv("PAIR_FILLCAP") ? atoi(getenv("PAIR_FILLCAP")) : NS;   // measurement only: no fill above this scale
            for (int i = 0; i < nOff; i++) if (off.fits[i] == 2 && ks[i % nS] > floorK && ks[i % nS] <= fillCap) {
                if (leftAll) a.push_back(i); else { int& q = bestOff[i % nS]; if (q < 0 || off.starts[i] > off.starts[q]) q = i; }
            }
            for (int i = 0; i < nrv * nP; i++) if (on.fits[i] == 2 && ks[paired[i % nP]->s] > floorK && ks[paired[i % nP]->s] <= fillCap) {
                if (leftAll) b.push_back(i); else { int& q = bestOn[paired[i % nP]->s]; if (q < 0 || on.starts[i] > on.starts[q]) q = i; }
            }
            if (!leftAll) for (int sc = 0; sc < nS; sc++) { if (bestOff[sc] >= 0) a.push_back(bestOff[sc]); if (bestOn[sc] >= 0) b.push_back(bestOn[sc]); }
            off.fillLeft(a, side); on.fillLeft(b, 0); off.fillCollect(); on.fillCollect();   // the two batches side by side
            for (int i = 0; i < nOff + nrv * nP; i++) {    // a packing that placed everything keeps its rank: only a higher scale wins
                int k = ks[scaleOf(i)]; bool ok = i < nOff ? off.fits[i] == 2 && off.filled[i] == 1 : on.fits[i - nOff] == 2 && on.filled[i - nOff] == 1;
                if (ok && k > roundBest) { roundBest = k; job = i; leftJob = i; }
            }
            if (getenv("PAIR_FILLSTAT")) {                 // per scale: packings tried and filled, most positions placed by the rows
                vector<int> tr(nS, 0), fi(nS, 0), mx(nS, 0);
                for (int i : a) { int sc = i % nS; tr[sc]++; mx[sc] = max(mx[sc], off.starts[i]); fi[sc] += off.filled[i] == 1; }
                for (int i : b) { int sc = paired[i % nP]->s; tr[sc]++; mx[sc] = max(mx[sc], on.starts[i]); fi[sc] += on.filled[i] == 1; }
                for (int sc = 0; sc < nS; sc++) if (tr[sc]) fprintf(stderr, "fillstat k %d: tried %d filled %d, placed by rows at most %d of %d\n", ks[sc], tr[sc], fi[sc], mx[sc], off.n);
            }
            pfl("rows|left-over charts into the blank of the layout");
        }
        CK(cudaDeviceSynchronize()); double w5 = now(); ms[4] += 1e3 * (w5 - w4);   // every kernel has ended: what follows is the result's way back
        if (budget > 0) stageMs[2] = spent();
        if (getenv("PAIR_DEBUG")) fprintf(stderr, "window %d-%d: best %d (%s, row variant %d)\n", lo, hi, roundBest, job < 0 ? "none" : packOf(job) ? "paired" : "no guests", job < 0 ? -1 : job < nOff ? job / nS : (job - nOff) / nP);
        if (roundBest > bestK) {
            bestK = roundBest; DevPack* p = packOf(job); int s = scaleOf(job); vector<int> role, gHost, gO, gDx, gDy, fx, fy, px, py, prtl;
            if (p) { p->get(role, roleOf((job - nOff) % nP)); p->get(gHost, p->f.gHost); p->get(gO, p->f.gO); p->get(gDx, p->f.gDx); p->get(gDy, p->f.gDy); }
            if (job < nOff) off.get(job, fx, fy, px, py, prtl); else on.get(job - nOff, fx, fy, px, py, prtl);
            guestsOut = 0; for (int r : role) guestsOut += r == 2;
            variantOut = p ? p->v : NVAR - 1;
            if (leftJob == job && job >= 0) {              // the charts placed in the blank: as stored, no reflection
                vector<int> lr = job < nOff ? off.leftRoleOf(job) : on.leftRoleOf(job - nOff); int cnt = 0;
                for (int c = 0; c < st.n; c++) if (lr[c] == 3) { if (!leftShape) fx[c] = fy[c] = 0; prtl[c] = 0; cnt++; }   // by shape: in the orientation the rows chose
                if (getenv("PAIR_DEBUG")) fprintf(stderr, "left-over charts placed in the blank: %d of %d\n", cnt, st.n);
            }
            if (shelfT) {                                  // the shelves start above everything the rows used
                const int* r3 = p ? onRole[(job - nOff) % nP].data() : &offRole[(size_t)s * st.n];
                int y0 = job < nOff ? off.tops[job] : on.tops[job - nOff], sh = 0;
                if (!fillT) shelfPack(st, s, r3, y0, px.data(), py.data());   // poured charts already have their places
                for (int c = 0; c < st.n; c++) if (r3[c] == 3) { fx[c] = fy[c] = prtl[c] = 0; sh++; }
                if (getenv("PAIR_DEBUG")) fprintf(stderr, "shelves: %d of %d charts, rows end at %d\n", sh, st.n, y0);
            }
            if (framed && p) {                             // block boxes, and where every chart lies in its block
                const int n1 = st.n; vector<int> t(6 * (size_t)n1), ox(n1), oy(n1); const int* Wt = &st.W[(size_t)s * n1]; const int* Ht = &st.H[(size_t)s * n1];
                CK(cudaMemcpy(t.data(), p->trim.p, t.size() * sizeof(int), cudaMemcpyDeviceToHost));
                const int* cutX = t.data() + 4 * (size_t)n1; const int* cutY = t.data() + 5 * (size_t)n1;
                for (int c = 0; c < n1; c++) {
                    if (role[c] == 2) { const int h = gHost[c], o = gO[c]; ox[c] = gDx[c] + ((o & 1) ? Ht[c] : Wt[c]) - cutX[h]; oy[c] = gDy[c] + ((o & 1) ? Wt[c] : Ht[c]) - cutY[h]; }
                    else { ox[c] = Wt[c] - cutX[c]; oy[c] = Ht[c] - cutY[c]; }
                }
                writeFlatJson(outPath, base, pr.AW, st.S[s], Wt, Ht, role, gHost, gO, gDx, gDy, fx, fy, px, py, prtl, true, t.data(), t.data() + n1, ox.data(), oy.data());
            } else
            writeFlatJson(outPath, base, pr.AW, st.S[s], &st.W[(size_t)s * st.n], &st.H[(size_t)s * st.n], role, gHost, gO, gDx, gDy, fx, fy, px, py, prtl, true);
            ms[5] += 1e3 * (now() - w5);
        }
        if (roundBest == 0) {                              // nothing of the window fits: the estimate was too high
            failedAt = lo;
            if (lo == 1 || bestK) break;
            lo = max(1, lo - win); continue;
        }
        if (roundBest == hi && hi < NS && hi < kUp && hi + 1 < failedAt) { lo = hi + 1; continue; }   // the top of the window fits: look above
        break;
    }
    if (g_pfOn) { fprintf(stderr, "profile:"); for (auto& e : g_pf) fprintf(stderr, " %s=%.4f;", e.first.c_str(), 1e3 * e.second); fprintf(stderr, "\n"); }
    if (!bestK) { vector<int> none; writeFlatJson(outPath, base, pr.AW, 0, nullptr, nullptr, none, none, none, none, none, none, none, none, none, none, false); }
    if (budget > 0)                                        // stage reached: 0 = rows without guests, 1 = with guests, 2 = everything
        fprintf(stderr, "budget %.2f ms: stage %d, rows %.3f ms k %d, nested %.3f ms k %d, end %.3f ms k %d, windows %d\n", budget, stage, stageMs[0], stageK[0], stageMs[1], stageK[1], stageMs[2], bestK, windows);
    return bestK;
}
#endif

static vector<Poly> readCharts(const char* path) {
    ifstream in(path); int n = 0;
    if (!(in >> n) || n < 0) { fprintf(stderr, "cannot read %s\n", path); exit(2); }
    vector<Poly> ch(n);
    for (int c = 0; c < n; c++) {
        int m = 0;
        if (!(in >> m) || m < 1) { fprintf(stderr, "%s: bad vertex count for chart %d\n", path, c); exit(2); }
        ch[c].resize(m);
        for (auto& p : ch[c]) in >> p.x >> p.y;
        if (!in) { fprintf(stderr, "%s: truncated at chart %d\n", path, c); exit(2); }
    }
    return ch;
}
static void makeTall(Poly& p) {                            // box at the origin, at least as tall as wide
    toOrigin(p);
    P e = boxSize(p);
    if (e.x > e.y) { for (auto& q : p) { double t = q.x; q.x = q.y; q.y = -t; } toOrigin(p); }
}
static void writeJson(const char* path, const vector<Poly>& base, const Params& pr, const Result& res) {
    FILE* f = fopen(path, "w");
    if (!f) { fprintf(stderr, "cannot write %s\n", path); exit(2); }
    fprintf(f, "{\"atlas\": %d, \"scale\": %.6f, \"charts\": [", pr.AW, res.S);
    bool first = true;
    for (size_t i = 0; res.ok && i < res.blocks.size(); i++) {
        const Block& bl = *res.blocks[i]; const Place& pl = res.place[i];
        for (const Member& m : bl.mem) {
            Poly p = base[m.c];
            for (auto& q : p) { q.x *= res.S; q.y *= res.S; }
            if (m.o >= 0) { Shape box = makeShape(p); p = orientPoly(p, m.o, box.W, box.H); }
            fprintf(f, "%s{\"id\": %d, \"poly\": [", first ? "" : ", ", m.c); first = false;
            for (size_t j = 0; j < p.size(); j++) {
                double x = p[j].x + m.dx, y = p[j].y + m.dy;
                if (bl.fx) x = bl.sh.W - x;
                if (bl.fy) y = bl.sh.H - y;
                if (pl.mirror) x = bl.sh.W - x;
                fprintf(f, "%s[%.6f, %.6f]", j ? ", " : "", x + pl.x, y + pl.y);
            }
            fprintf(f, "]}");
        }
    }
    fprintf(f, "]}\n"); fclose(f);
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: pinch <charts.txt> <out.json> [W] [gutter] [scales] [mode] [tau] [k] [rounds] [growH]\n"); return 2; }
    Params pr; pr.AW = argc > 3 ? atoi(argv[3]) : 1024; pr.g = argc > 4 ? atoi(argv[4]) : 1;
    int NS = argc > 5 ? atoi(argv[5]) : 64;
    int mode = argc > 6 ? atoi(argv[6]) : 2;             // 0 no pairing, 1 one pairing setting, 2 portfolio, 3 portfolio with the flat pairing
    bool onStore = mode == 5;                            // 5: the whole run on the device (pair once, replay)
    if (onStore) mode = 4;
    if (mode == 3 || mode == 4) { mode = mode == 3 ? 2 : 4; pr.flat = true; g_var = FLAT_VARIANTS; NVAR = sizeof(FLAT_VARIANTS) / sizeof(FLAT_VARIANTS[0]); }
    pr.pair = mode != 0; pr.tau = argc > 7 ? atof(argv[7]) : 0.3;
    pr.k = argc > 8 ? atoi(argv[8]) : 8; pr.rounds = argc > 9 ? atoi(argv[9]) : 4; pr.growH = argc > 10 ? atoi(argv[10]) != 0 : true;
    if (getenv("PAIR_TRIES")) pr.tries = atoi(getenv("PAIR_TRIES"));
    if (getenv("PAIR_SPREAD")) pr.spread = atoi(getenv("PAIR_SPREAD"));   // 1: spread the candidate hosts (flat pairing)   // experiments: hosts a chart may try in all
    vector<Poly> base = readCharts(argv[1]);
    int n = base.size(); double area = 0;
    Result best; vector<char> ok(NS + 1, 0);
    g_gpu = getenv("PAIR_GPU") != nullptr;
#ifdef PAIR_GPU
    if (g_gpu) CK(cudaFree(0));                            // create the context outside the timed part
#else
    if (g_gpu) { fprintf(stderr, "PAIR_GPU needs the nvcc build\n"); return 2; }
#endif
    auto t0 = chrono::steady_clock::now();
    for (auto& p : base) { makeTall(p); area += polyArea(p); }
#ifdef PAIR_GPU
    if (onStore) {
        if (!g_gpu) { fprintf(stderr, "mode 5 needs PAIR_GPU=1\n"); return 2; }
        int repeats = getenv("PAIR_REPEAT") ? atoi(getenv("PAIR_REPEAT")) : 1, k = 0, guests = 0, variant = 0, windows = 0; double ms[7] = {0}, bestMs = 1e30, bestParts[7] = {0};
        size_t memFree0 = 0, memTotal = 0; CK(cudaMemGetInfo(&memFree0, &memTotal));
        for (int i = 0; i < repeats; i++) {
            CK(cudaDeviceSynchronize()); double w0 = wall();
            k = runOnStore(base, pr, NS, argv[2], guests, variant, ms, windows);
            CK(cudaDeviceSynchronize());
            double total = 1e3 * (wall() - w0) - ms[5] - ms[6];   // without the input's upload, the result's download and the file
            if (total < bestMs) { bestMs = total; for (int q = 0; q < 7; q++) bestParts[q] = ms[q]; }
            if (getenv("PAIR_TIMES")) fprintf(stderr, "%s%.3f", i ? " " : "times ", total + ms[6]);   // measurement: every repeat, with the input's upload
        }
        if (getenv("PAIR_TIMES")) fprintf(stderr, "\n");
        if (getenv("PAIR_MEM")) { size_t f1 = 0, t1 = 0; CK(cudaMemGetInfo(&f1, &t1)); fprintf(stderr, "device memory %.1f MiB used %.1f MiB\n", (memFree0 - f1) / 1048576.0, g_arena.peak / 1048576.0); }   // held at the end (the arena keeps its blocks of at least 256 MiB) and handed out at most
        printf("charts %d  mode 5  gutter %d  scales %d  best %d/%d = %.4f  density %.1f%%  guests %d  variant %d  time %.2f ms: estimate %.2f  raster %.2f  pairing %.2f  replay %.2f  rows %.2f | output %.1f  windows %d  input %.2f\n",
               n, pr.g, NS, k, NS, (double)k / NS, 100 * area * k * k / ((double)NS * NS) / ((double)pr.AW * pr.AW), guests, variant, bestMs,
               bestParts[0], bestParts[1], bestParts[2], bestParts[3], bestParts[4], bestParts[5], windows, bestParts[6]);
        return k ? 0 : 1;
    }
    if (getenv("PAIR_BATCHTEST")) {                        // every scale without pairing: one batch on the device
        vector<shared_ptr<Scaled>> all; vector<double> SS;
        double w0 = omp_get_wtime();
        for (int k = 1; k <= NS; k++) { all.push_back(make_shared<Scaled>(base, (double)k / NS)); SS.push_back((double)k / NS); }
        double w1 = omp_get_wtime(), kernelMs = 0;
        for (int rep = 0; rep < 3; rep++) {
            vector<int> fits = rowsBatchOnDevice(all, pr.AW, pr.g, SS, kernelMs);
            int top = 0; for (int k = 1; k <= NS; k++) if (fits[k - 1]) top = k;
            printf("batch of %d scales, no pairing: best %d/%d  rows kernels %.2f ms  (host raster of all scales %.1f ms, host set-up and upload %.1f ms)\n",
                   NS, top, NS, kernelMs, 1e3 * (w1 - w0), 1e3 * (omp_get_wtime() - w1) - kernelMs);
            w1 = omp_get_wtime();
        }
        return 0;
    }
#endif
    if (const char* one = getenv("PAIR_K")) {              // one scale, threads inside the pairing, phase times
        g_prof = true; double w0 = omp_get_wtime();
        Result r = solve(base, pr, mode == 2, atoi(one), NS);
        printf("charts %d  mode %d  k %d  ok %d  guests %d  blocks %zu  threads %d  gpu %d  lost proposals %d  total %.1f ms: raster %.1f  orient %.1f  fit %.1f  accept %.1f  rows %.1f\n",
               n, mode, r.k, (int)r.ok, r.guests, r.blocks.size(), omp_get_max_threads(), (int)g_gpu, r.refits, 1e3 * (omp_get_wtime() - w0),
               1e3 * g_time[0], 1e3 * g_time[1], 1e3 * g_time[2], 1e3 * g_time[3], 1e3 * g_time[4]);
        writeJson(argv[2], base, pr, r);
        return 0;
    }
    bool searchAll = getenv("PAIR_SEARCH") && string(getenv("PAIR_SEARCH")) == "all";
    if (searchAll) {                                       // every scale, one thread per scale
        int kMin = getenv("PAIR_KMIN") ? max(1, atoi(getenv("PAIR_KMIN"))) : 1;   // experiments: skip the scales below this one
        #pragma omp parallel for schedule(dynamic, 1)
        for (int k = NS; k >= kMin; k--) {
            Result r = solve(base, pr, mode == 2, k, NS);
            ok[k] = r.ok;
            if (getenv("PAIR_DEBUG"))                          // one line per scale: why it fits or not
                fprintf(stderr, "k %d ok %d blocks %zu guests %d rows %d placed %d reach %d boxes+gutter %.1f%%\n", k, (int)r.ok, r.blocks.size(), r.guests, r.rows, r.placed, r.reach, 100.0 * r.boxes / ((double)pr.AW * pr.AW));
            #pragma omp critical
            if (r.ok && r.k > best.k) best = std::move(r);
        }
    } else if (mode == 4) {
        // Pair once, replay elsewhere: largest scale that fits without pairing (bisection), one pairing per
        // setting at a reference scale a little above it, then that plan replayed at every scale of a window.
        g_prof = true;
        int delta = getenv("PAIR_REF") ? atoi(getenv("PAIR_REF")) : 2, window = getenv("PAIR_WINDOW") ? atoi(getenv("PAIR_WINDOW")) : 10;
        vector<shared_ptr<Scaled>> at(NS + 2);
        auto runAt = [&](int k, int v, Plan* out, const Plan* replay) {
            if (!at[k]) at[k] = make_shared<Scaled>(base, (double)k / NS);
            Params p = pr; p.pair = g_var[v].pair; p.k = g_var[v].k; p.rounds = g_var[v].rounds;
            g_runs++;
            Result r = solveOne(*at[k], p, k, (double)k / NS, out, replay); r.variant = v; r.scaled = at[k];
            ok[k] = ok[k] || r.ok;
            if (r.ok && r.k > best.k) best = std::move(r);
            return (bool)ok[k];
        };
        int lo = 0, hi = NS + 1;
        while (hi - lo > 1) { int mid = (lo + hi) / 2; if (runAt(mid, NVAR - 1, nullptr, nullptr)) lo = mid; else hi = mid; at[mid].reset(); }
        int k0 = lo, ref = min(NS, k0 + delta);
        vector<Plan> plans(NVAR - 1);
        if (k0 < NS) for (int v = 0; v + 1 < NVAR; v++) runAt(ref, v, &plans[v], nullptr);
        for (int k = k0 + 1; k <= min(NS, k0 + window); k++) { for (int v = 0; v + 1 < NVAR; v++) if (k != ref) runAt(k, v, nullptr, &plans[v]); at[k].reset(); }
    } else {
        // "Fits" is close to monotone in the scale, so: largest scale that fits without pairing by
        // bisection, then upward from there with pairing (doubling steps, then bisection).
        // One packing at a time; the threads and the GPU work inside it.
        g_prof = true;
        auto tryScale = [&](int k, int v0, int v1) {
            Result r = solve(base, pr, mode == 2, k, NS, v0, v1);
            ok[k] = ok[k] || r.ok;
            if (r.ok && r.k > best.k) best = std::move(r);
            return (bool)ok[k];
        };
        int lo = 0, hi = NS + 1;
        if (mode == 2) {                                   // the last variant is "no pairing"
            while (hi - lo > 1) { int mid = (lo + hi) / 2; if (tryScale(mid, NVAR - 1, NVAR)) lo = mid; else hi = mid; }
            hi = NS + 1;
            for (int step = 1; lo + step < hi; step *= 2) { if (tryScale(lo + step, 0, NVAR - 1)) lo += step; else { hi = lo + step; break; } }
        }
        while (hi - lo > 1) { int mid = (lo + hi) / 2; if (tryScale(mid, 0, mode == 2 ? NVAR - 1 : NVAR)) lo = mid; else hi = mid; }
    }
    double ms = chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count();
    int firstBad = NS + 1, above = 0;
    for (int k = 1; k <= NS; k++) if (!ok[k]) { firstBad = k; break; }
    for (int k = firstBad; k <= NS; k++) above += ok[k];
    printf("charts %d  mode %d  gutter %d  scales %d  best %d/%d = %.4f  density %.1f%%  blocks %zu  guests %d  rows %d  feasible above first failure %d  variant %d  threads %d  time %.1f ms  packings %d: raster %.1f  orient %.1f  fit %.1f  accept %.1f  rows %.1f | fit on GPU: host update %.1f  pairs upload %.1f  kernel %.1f  download %.1f\n",
           n, mode, pr.g, NS, best.k, NS, best.S, 100 * area * best.S * best.S / ((double)pr.AW * pr.AW),
           best.blocks.size(), best.guests, best.rows, above, best.variant, omp_get_max_threads(), ms, g_runs,
           1e3 * g_time[0], 1e3 * g_time[1], 1e3 * g_time[2], 1e3 * g_time[3], 1e3 * g_time[4], 1e3 * g_time[5], 1e3 * g_time[6], 1e3 * g_time[7], 1e3 * g_time[8]);
    if (getenv("PAIR_DEBUG")) fprintf(stderr, "  detail: per-scale device upload %.1f  single blocks %.1f  row steps %.1f  row pack %.1f | device rows: flags+steps %.1f  rows kernel %.1f\n", 1e3*g_time[9], 1e3*g_time[10], 1e3*g_time[11], 1e3*g_time[12], 1e3*g_time[13], 1e3*g_time[14]);
    writeJson(argv[2], base, pr, best);
    return best.ok ? 0 : 1;
}
