// GPU (CUDA) re-implementation of TABI (Gu, Vining, Sheffer: "Tight and Balanced Interactive Atlas
// Packing", arXiv 2602.07782), written from the paper and its appendix. Section / algorithm numbers
// refer to it. It is a baseline, so it follows the paper wherever the paper says what to do.
//
//   tabi_gpu <charts.txt> <out.json> [atlas W=1024] [gutter g=1] [scales=64] [mode=full|chameleon]
//            [threads per block=256] [repeats=5]
//   mode full       the paper's method
//   mode chameleon  the Chameleon baseline: bounding boxes only, every row over the full width,
//                   directions alternate
//   TABI_TOPT=<percent>  threshold of Sec. 4.4; unset = the paper's setting (1 above 10,000 charts, else 0)
//   TABI_PROF=1          time after each kernel of the last repeat (waits after each one)
//
// Input: n, then per chart: m followed by m "x y" pairs (texel units at scale 1).
// Output: the packing with the largest (area-weighted) scale that fits, as transformed polygons.
//
// As in the paper: the two proxies of a chart (K local boxes per axis, a box of 8 tested rotations) are
// computed once, in the chart's own units; per candidate scale only the integer chart sizes, one
// compacting distance and two "cannot move above" flags per pair of adjacent charts are kept, so memory
// is linear in the number of charts; TopEdge / BottomEdge of a texel column are evaluated from the
// proxies while pushing; orientation, knee detection, the 8 configurations of a row and their
// hierarchical comparison, Algorithms 1 to 4 and the prefix-sum folding of Sec. 4.4 follow the text.
//
// Where the paper does not say how texel exactness is reached, this is what is done (all of it only
// rounds toward more space between charts):
//  * Gutter: g empty texels between any two charts. Chart boxes are ceil(size * scale); folding leaves
//    g texels between boxes and the frontline is raised by g under and beside a chart.
//  * Compacting distance: the paper's two distances (local boxes: smallest gap between the right boundary
//    of one chart and the left boundary of the next; boxes: horizontal distance), the larger one wins.
//    Two boundary pieces count as facing each other when their y ranges are within (1 + g) texels, so the
//    distance is evaluated per scale (K * K comparisons per pair, no rasterisation). The texel distance
//    is floor(scale * distance) - 1.
//  * TopEdge is rounded toward the top of the chart box and BottomEdge toward its bottom, i.e. outward.
//  * A chart may not start left of the end of the chart two places before it (interactions stay pairwise).
//  * A packing fails when a chart box passes the bottom of the atlas (no gutter is required at the border).
//  * Local boxes are clipped exactly to their interval, which makes the paper's merge of the two sets a no-op.
//  * Sec. 4.4: the "additional horizontal space" between the charts of the prefix-sum rows is 2 texels at
//    the candidate scale (the least that keeps g empty texels after the intermediate downscaling and the
//    rounding of positions and sizes); a compacting distance there is at most half a box (two neighbours
//    cannot both pass a narrow chart).
//  * Ties: left-to-right wins an equal score; the knee configuration needs a strictly smaller score.
//
// Structure (the paper: "one work group per scale factor", barrier synchronisation inside a group):
//   chartKernel   one block per chart, threads over its vertices: bounding box, rotate to tall, local
//                 boxes (K values T, B, L, R), orientation, box of 8 rotations      (Sec. 4.1.1, App. A)
//   host          stable sort of n heights: the order charts are folded in                     (Sec. 4.3)
//   sortKernel    chart proxies copied into that order
//   sizeKernel    one thread per (scale, chart): integer chart sizes W, H
//   pairKernel    one thread per (scale, pair of adjacent charts): compacting distance D and the two
//                 "may not move above" flags (pairInfo; Sec. 4.1.2, App. A)
//   packKernel    one block per scale: rows one by one (Algorithms 1 to 4). Per row: thread j folds
//                 configuration j (the 8 side by side), TopEdge / BottomEdge of the row's texel columns
//                 are computed from the proxies (one thread per texel), the push and the frontline
//                 update run over the texels of all configurations, thread j runs Algorithm 1 for
//                 configuration j, thread 0 chooses; __syncthreads() between the steps. The row's chart
//                 data (widths, distances, flags, texel offsets) is first copied to shared memory.
// Sec. 4.4, for the scales whose packKernel switched:
//   tailPairKernel one thread per (scale, pair of tail charts): pairInfo with the tail's gap and margin
//   tailKernel     one block per scale: prefix sum -> row and x of every chart, intermediate scale,
//                  sizes at that scale, then the rows left, right, right: push (texels in parallel),
//                  Algorithm 1, frontline.
// Per scale the memory is linear in the number of charts (plus a few atlas-width buffers).
// Floating-point: the output does not depend on thread scheduling or on the GPU model. Sums are added
// by one thread in a fixed order; reductions are min / max only; smin / smax behave as std::min /
// std::max; int conversions of possibly out-of-range doubles follow x86 (cvtX86); compile with
// -fmad=false. During development the output files were compared with stored ones (written by
// a CPU implementation of the same arithmetic that is no longer kept in this repository).
// Speed-ups that keep every value: i * h / K is tabulated per chart, quadAtY divides once (a == b), a
// breakpoint of obbClearance equal to an earlier one is skipped.
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>
#include <cuda_runtime.h>

#define K 10
#define NCFG 8
static const double INF = 1e300;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(3); } } while (0)

struct Dev {
    // charts, original order
    double *vx, *vy; int *voff;          // polygon vertices, voff[n+1]
    double *w, *h, *T, *B, *L, *R, *obb; char *has;   // [n], [n*K] x4, [n*8], [n]
    int *perm;                           // sorted position -> chart
    // the same proxies in sorted order
    double *sw, *sh, *sT, *sB, *sL, *sR, *sobb; char *shas;
    double *shk;                         // [n*(K+1)]: i * h / K, the y bounds of the local boxes (scale-free)
    // per scale
    int *W, *H, *D; char *aS, *bS;       // [NS*n]; D / flags of chart c: the pair (c - 1, c)
    int *px, *py; char *pm;              // placement [NS*n]
    int *front;                          // [NS*AW]
    int *sfl, *sx, *sy;                  // per configuration slot: [NS*NCFG*AW], [NS*NCFG*M] x2
    int *et, *eb;                        // TopEdge / BottomEdge of a row's texel columns [NS*E] x2
    int *ok, *rows;                      // [NS]
    // Sec. 4.4
    int *tinfo;                          // [NS*4]: tail start (-1 = none), gap G, rows of the tail
    double *trlb, *tS;                   // [NS]: lower bound of the intermediate factor, tail scale
    int *trow, *tx, *trs;                // [NS*n], [NS*n], [NS*(n+1)]
    int *err;                            // [1]: a buffer bound was exceeded (should never happen)
    int *rowg; size_t rowInts;           // [NS*rowInts] row buffers when they do not fit in shared memory, else null
};
struct Params { int n, AW, g, NS, full, M, E; double cs[8], sn[8]; double topt; int s0, SN; };   // s0, SN: the scales placed are s0 .. s0 + SN - 1 (TABI_RANGE; default all)

// std::min / std::max exactly (they differ from a < b ? a : b only for -0.0 / +0.0 and NaN)
__host__ __device__ inline double smin(double a, double b) { return b < a ? b : a; }
__host__ __device__ inline double smax(double a, double b) { return a < b ? b : a; }
__host__ __device__ inline double dmin(double a, double b) { return a < b ? a : b; }
__host__ __device__ inline double dmax(double a, double b) { return a > b ? a : b; }
__host__ __device__ inline int imin(int a, int b) { return a < b ? a : b; }
__host__ __device__ inline int imax(int a, int b) { return a > b ? a : b; }
// (int)v as on x86 (cvttsd2si): out of range or NaN gives INT_MIN; the GPU would saturate instead
__device__ inline int cvtX86(double v) { return v >= -2147483648.0 && v < 2147483648.0 ? (int)v : INT_MIN; }
__device__ inline int addWrap(int a, int b) { return (int)((unsigned)a + (unsigned)b); }

// Extent in the other coordinate of the closed polygon (interleaved x, y) inside the slab
// a <= coord(axis) <= b.
__device__ bool slabExtentP(const double* q, int n, int axis, double a, double b, double& lo, double& hi) {
    lo = INF; hi = -INF;
    for (int i = 0; i < n; i++) {
        int j = (i + 1) % n;
        double px = q[2 * i], py = q[2 * i + 1], rx = q[2 * j], ry = q[2 * j + 1];
        double u0 = axis == 0 ? px : py, u1 = axis == 0 ? rx : ry;
        double v0 = axis == 0 ? py : px, v1 = axis == 0 ? ry : rx;
        if (smax(u0, u1) < a || smin(u0, u1) > b) continue;
        double t0 = 0, t1 = 1;
        if (u0 != u1) {
            double ta = (a - u0) / (u1 - u0), tb = (b - u0) / (u1 - u0);
            if (ta > tb) { double t = ta; ta = tb; tb = t; }
            t0 = smax(t0, ta); t1 = smin(t1, tb);
            if (t0 > t1) continue;
        }
        double va = v0 + (v1 - v0) * t0, vb = v0 + (v1 - v0) * t1;
        lo = smin(lo, smin(va, vb)); hi = smax(hi, smax(va, vb));
    }
    return lo <= hi;
}

// ---------------------------------------------------------------- per chart (Sec. 4.1.1, 4.3, App. A)

#define CT 64                            // threads of a chart's block
#define NRED 40                          // values reduced at once: (min, max) pairs
// red[t][k] holds thread t's partial result; even k are minima, odd k maxima. Result in sv[k].
__device__ void combine(double (*red)[NRED], double* sv, int ncol, int tid) {
    __syncthreads();
    for (int k = tid; k < ncol; k += CT) {
        double v = red[0][k];
        if (k & 1) { for (int t = 1; t < CT; t++) v = dmax(v, red[t][k]); }
        else       { for (int t = 1; t < CT; t++) v = dmin(v, red[t][k]); }
        sv[k] = v;
    }
    __syncthreads();
}

// Bounding box to the origin; w and h of the chart go to sv[4], sv[5].
__device__ void normaliseB(double* x, double* y, int m, double (*red)[NRED], double* sv, int tid) {
    double x0 = INF, y0 = INF, x1 = -INF, y1 = -INF;
    for (int i = tid; i < m; i += CT) { x0 = dmin(x0, x[i]); y0 = dmin(y0, y[i]); x1 = dmax(x1, x[i]); y1 = dmax(y1, y[i]); }
    red[tid][0] = x0; red[tid][1] = x1; red[tid][2] = y0; red[tid][3] = y1;
    combine(red, sv, 4, tid);
    for (int i = tid; i < m; i += CT) { x[i] -= sv[0]; y[i] -= sv[2]; }
    if (tid == 0) { sv[4] = sv[1] - sv[0]; sv[5] = sv[3] - sv[2]; }
    __syncthreads();
}

// One edge's contribution to the extent inside the slab [a, b]: the loop body of slabExtent.
__device__ inline void edgeSlab(double u0, double u1, double v0, double v1, double a, double b, double& lo, double& hi) {
    if (smax(u0, u1) < a || smin(u0, u1) > b) return;
    double t0 = 0, t1 = 1;
    if (u0 != u1) {
        double ta = (a - u0) / (u1 - u0), tb = (b - u0) / (u1 - u0);
        if (ta > tb) { double t = ta; ta = tb; tb = t; }
        t0 = smax(t0, ta); t1 = smin(t1, tb);
        if (t0 > t1) return;
    }
    double va = v0 + (v1 - v0) * t0, vb = v0 + (v1 - v0) * t1;
    lo = dmin(lo, smin(va, vb)); hi = dmax(hi, smax(va, vb));
}

// buildProxy's local boxes: lb[0..K) = T, [K..2K) = B, [2K..3K) = L, [3K..4K) = R (shared memory).
// Every edge updates the K slabs of each axis; min / max over the block's threads.
__device__ void localBoxes(const double* x, const double* y, int m, double w, double h, bool useLocal,
                           double (*red)[NRED], double* sv, double* lb, int tid) {
    if (!useLocal) {
        for (int k = tid; k < K; k += CT) { lb[k] = 0; lb[K + k] = h; lb[2 * K + k] = 0; lb[3 * K + k] = w; }
        __syncthreads();
        return;
    }
    double l[NRED];
    for (int k = 0; k < K; k++) { l[4 * k] = INF; l[4 * k + 1] = -INF; l[4 * k + 2] = INF; l[4 * k + 3] = -INF; }
    for (int i = tid; i < m; i += CT) {
        int j = i + 1 == m ? 0 : i + 1;
        double xi = x[i], yi = y[i], xj = x[j], yj = y[j];
        for (int k = 0; k < K; k++) {
            edgeSlab(xi, xj, yi, yj, k * w / K, (k + 1) * w / K, l[4 * k], l[4 * k + 1]);
            edgeSlab(yi, yj, xi, xj, k * h / K, (k + 1) * h / K, l[4 * k + 2], l[4 * k + 3]);
        }
    }
    for (int k = 0; k < NRED; k++) red[tid][k] = l[k];
    combine(red, sv, NRED, tid);
    for (int k = tid; k < K; k += CT) {
        double lo = sv[4 * k], hi = sv[4 * k + 1];
        if (lo <= hi) { lb[k] = smax(0.0, lo); lb[K + k] = smin(h, hi); } else { lb[k] = 0; lb[K + k] = h; }
        lo = sv[4 * k + 2]; hi = sv[4 * k + 3];
        if (lo <= hi) { lb[2 * K + k] = smax(0.0, lo); lb[3 * K + k] = smin(w, hi); } else { lb[2 * K + k] = 0; lb[3 * K + k] = w; }
    }
    __syncthreads();
}

// orient's areas(): the K terms added in index order (one thread)
__device__ void areas(const double* lb, double w, double h, double& top, double& bot, double& left, double& right, double& bl, double& br) {
    top = bot = left = right = bl = br = 0;
    for (int k = 0; k < K; k++) {
        top += lb[k] * w / K; bot += (h - lb[K + k]) * w / K;
        if (k < K / 2) bl += (h - lb[K + k]) * w / K; else br += (h - lb[K + k]) * w / K;
        left += lb[2 * K + k] * h / K; right += (w - lb[3 * K + k]) * h / K;
    }
}

// One block per chart.
__global__ void chartKernel(Dev d, Params p) {
    const int c = blockIdx.x, tid = threadIdx.x;
    __shared__ double red[CT][NRED];
    __shared__ double sv[NRED];
    __shared__ double lb[4 * K];
    __shared__ int sFlipY, sFlipX;
    double* x = d.vx + d.voff[c]; double* y = d.vy + d.voff[c]; const int m = d.voff[c + 1] - d.voff[c];
    normaliseB(x, y, m, red, sv, tid);
    if (sv[4] > sv[5]) {
        for (int i = tid; i < m; i += CT) { double t = x[i]; x[i] = y[i]; y[i] = -t; }
        __syncthreads();
        normaliseB(x, y, m, red, sv, tid);
    }
    const double w = sv[4], h = sv[5];
    if (tid == 0) { d.w[c] = w; d.h[c] = h; }
    __syncthreads();
    if (p.full) {                       // orient(): empty area to the bottom and to the right
        localBoxes(x, y, m, w, h, true, red, sv, lb, tid);
        double top, bot, left, right, bl, br;
        if (tid == 0) { areas(lb, w, h, top, bot, left, right, bl, br); sFlipY = top > bot; }
        __syncthreads();
        if (sFlipY) {
            for (int i = tid; i < m; i += CT) y[i] = h - y[i];
            __syncthreads();
            localBoxes(x, y, m, w, h, true, red, sv, lb, tid);
            if (tid == 0) areas(lb, w, h, top, bot, left, right, bl, br);
        }
        if (tid == 0) {
            bool flip = false;
            if (left - right > 0.1 * w * h) flip = true;
            else if (fabs(left - right) <= 0.1 * w * h && bl > br) flip = true;
            sFlipX = flip;
        }
        __syncthreads();
        if (sFlipX) { for (int i = tid; i < m; i += CT) x[i] = w - x[i]; __syncthreads(); }
    }
    localBoxes(x, y, m, w, h, p.full, red, sv, lb, tid);
    for (int k = tid; k < K; k += CT) {
        d.T[c * K + k] = lb[k]; d.B[c * K + k] = lb[K + k]; d.L[c * K + k] = lb[2 * K + k]; d.R[c * K + k] = lb[3 * K + k];
    }
    if (tid == 0) d.has[c] = 0;
    if (p.full) {                       // box of the best of 8 rotations
        double l[32];
        for (int r = 0; r < 8; r++) { l[4 * r] = INF; l[4 * r + 1] = -INF; l[4 * r + 2] = INF; l[4 * r + 3] = -INF; }
        for (int i = tid; i < m; i += CT) {
            double xi = x[i], yi = y[i];
            for (int r = 0; r < 8; r++) {
                double u = xi * p.cs[r] + yi * p.sn[r], v = -xi * p.sn[r] + yi * p.cs[r];
                l[4 * r] = dmin(l[4 * r], u); l[4 * r + 1] = dmax(l[4 * r + 1], u); l[4 * r + 2] = dmin(l[4 * r + 2], v); l[4 * r + 3] = dmax(l[4 * r + 3], v);
            }
        }
        for (int k = 0; k < 32; k++) red[tid][k] = l[k];
        combine(red, sv, 32, tid);
        if (tid == 0) {
            double best = INF;
            for (int r = 0; r < 8; r++) {
                double cs = p.cs[r], sn = p.sn[r], u0 = sv[4 * r], u1 = sv[4 * r + 1], v0 = sv[4 * r + 2], v1 = sv[4 * r + 3];
                double area = (u1 - u0) * (v1 - v0);
                if (area < best) {
                    best = area; d.has[c] = 1;
                    double cu[4] = {u0, u1, u1, u0}, cv[4] = {v0, v0, v1, v1};
                    for (int i = 0; i < 4; i++) { d.obb[c * 8 + 2 * i] = cu[i] * cs - cv[i] * sn; d.obb[c * 8 + 2 * i + 1] = cu[i] * sn + cv[i] * cs; }
                }
            }
        }
    }
}

// The proxies in folding order: one thread per (sorted chart, value).
__global__ void sortKernel(Dev d, Params p) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.n) return;
    const int o = d.perm[c];
    d.sw[c] = d.w[o]; d.sh[c] = d.h[o]; d.shas[c] = d.has[o];
    for (int i = 0; i <= K; i++) d.shk[c * (K + 1) + i] = i * d.h[o] / K;
    for (int k = 0; k < K; k++) { d.sT[c * K + k] = d.T[o * K + k]; d.sB[c * K + k] = d.B[o * K + k]; d.sL[c * K + k] = d.L[o * K + k]; d.sR[c * K + k] = d.R[o * K + k]; }
    for (int k = 0; k < 8; k++) d.sobb[c * 8 + k] = d.obb[o * 8 + k];
}

// ---------------------------------------------------------------- per scale: sizes and pairs (Sec. 4.1.2)

__global__ void sizeKernel(Dev d, Params p) {
    const size_t loc = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int n = p.n, s = (int)(loc / n) + p.s0, c = (int)(loc % n);
    if (s >= p.s0 + p.SN) return;
    const size_t idx = (size_t)s * n + c;
    const double S = (double)(s + 1) / p.NS;
    d.W[idx] = imax(1, (int)ceil(d.sw[c] * S - 1e-9)); d.H[idx] = imax(1, (int)ceil(d.sh[c] * S - 1e-9));
}

struct Pair { int D; char aStuck, bStuck; };

// quadAtY, i.e. slabExtent(q, 4, 1, y, y): with a == b the two quotients ta, tb are the same
// value, so it is computed once.
__device__ bool quadAtY(const double* q, double y, double& lo, double& hi) {
    lo = INF; hi = -INF;
    for (int i = 0; i < 4; i++) {
        int j = (i + 1) % 4;
        double u0 = q[2 * i + 1], u1 = q[2 * j + 1], v0 = q[2 * i], v1 = q[2 * j];
        if (smax(u0, u1) < y || smin(u0, u1) > y) continue;
        double t0 = 0, t1 = 1;
        if (u0 != u1) {
            double ta = (y - u0) / (u1 - u0);
            t0 = smax(t0, ta); t1 = smin(t1, ta);
            if (t0 > t1) continue;
        }
        double va = v0 + (v1 - v0) * t0, vb = v0 + (v1 - v0) * t1;
        lo = smin(lo, smin(va, vb)); hi = smax(hi, smax(va, vb));
    }
    return lo <= hi;
}

// obbClearance: chart b's box right of a's, tops aligned; how far b can move left before
// its box comes within mu (vertically) of a's box. ao, bo: the two boxes (interleaved corners).
__device__ double obbClearance(double aw, const double* ao, const double* bo, double mu) {
    double a0 = INF, a1 = -INF, b0 = INF, b1 = -INF, ystar = 0, xbest = -INF;
    for (int i = 0; i < 4; i++) {
        a0 = smin(a0, ao[2 * i + 1]); a1 = smax(a1, ao[2 * i + 1]); b0 = smin(b0, bo[2 * i + 1]); b1 = smax(b1, bo[2 * i + 1]);
        if (ao[2 * i] > xbest) { xbest = ao[2 * i]; ystar = ao[2 * i + 1]; }
    }
    double lo = smax(b0, a0 - mu), hi = smin(b1, a1 + mu);
    if (lo > hi) return INF;
    double ys[14]; int m = 0;
    ys[m++] = lo; ys[m++] = hi;
    for (int i = 0; i < 4; i++) { ys[m++] = bo[2 * i + 1]; ys[m++] = ao[2 * i + 1] - mu; ys[m++] = ao[2 * i + 1] + mu; }
    double best = INF;
    long long seen[14];
    for (int i = 0; i < m; i++) {
        double y = smin(hi, smax(lo, ys[i])), l, r, t0, t1;
        // a breakpoint equal (bit for bit) to an earlier one gives the same term: skipped
        const long long yb = __double_as_longlong(y); bool dup = false;
        for (int k = 0; k < i; k++) dup |= seen[k] == yb;
        seen[i] = yb;
        if (dup) continue;
        double ya = smin(a1, smax(a0, smin(y + mu, smax(y - mu, ystar))));
        if (!quadAtY(bo, y, l, t1) || !quadAtY(ao, ya, t0, r)) continue;
        best = smin(best, (aw - r) + l);
    }
    return best;
}

// pairInfo for the sorted charts a and b = a + 1.
__device__ Pair pairInfo(const Dev& d, int a, int b, double S, double mu, int gap) {
    Pair r = {0, 0, 0};
    const double aw = d.sw[a], bw = d.sw[b], bh = d.sh[b];
    if (S * (aw + bw) < 2 - 1e-6) return r;
    const double* aR = d.sR + a * K; const double* bL = d.sL + b * K;
    double ahk[K + 1], bhk[K + 1];
    for (int i = 0; i <= K; i++) { ahk[i] = d.shk[a * (K + 1) + i]; bhk[i] = d.shk[b * (K + 1) + i]; }
    double dl = INF;
    for (int i = 0; i < K; i++) {
        double ai0 = ahk[i], ai1 = ahk[i + 1];
        int j0 = 0, j1 = K - 1;
        if (bh > 0) { j0 = imax(0, addWrap(cvtX86(floor((ai0 - mu) / bh * K)), -1)); j1 = imin(K - 1, addWrap(cvtX86(floor((ai1 + mu) / bh * K)), 1)); }
        for (int j = j0; j <= j1; j++) {
            double bj0 = bhk[j], bj1 = bhk[j + 1];
            if (ai0 <= bj1 + mu && bj0 <= ai1 + mu) dl = smin(dl, (aw - aR[i]) + bL[j]);
        }
    }
    double ao[8], bo[8];
    for (int i = 0; i < 8; i++) { ao[i] = d.sobb[a * 8 + i]; bo[i] = d.sobb[b * 8 + i]; }
    double dobb = d.shas[a] && d.shas[b] ? obbClearance(aw, ao, bo, mu) : -INF;
    bool useObb = dobb > dl; double dd = useObb ? dobb : dl;
    if (dd >= INF) return r;
    r.D = imax(0, addWrap(cvtX86(floor(S * dd + 1e-9)), -1));
    if (r.D == 0) return r;
    if (useObb) {
        double ya = 0, yb = 0, xa = -INF, xb = INF;
        for (int i = 0; i < 4; i++) { if (ao[2 * i] > xa) { xa = ao[2 * i]; ya = ao[2 * i + 1]; } if (bo[2 * i] < xb) { xb = bo[2 * i]; yb = bo[2 * i + 1]; } }
        if (ya > yb) r.aStuck = 1; else r.bStuck = 1;
        return r;
    }
    int dx = (int)ceil(aw * S - 1e-9) + gap - r.D;
    for (int i = 0; i < K; i++) for (int j = 0; j < K; j++) {
        double ai0 = ahk[i], ai1 = ahk[i + 1], bj0 = bhk[j], bj1 = bhk[j + 1];
        if (ai0 <= bj1 + mu && bj0 <= ai1 + mu) continue;
        if (dx + S * bL[j] - S * aR[i] >= gap + 1) continue;
        if (ai0 > bj1) r.aStuck = 1; else r.bStuck = 1;
    }
    return r;
}

// One thread per (scale, chart c): the pair (c - 1, c) at scale S with gap g (Packer::prepare).
__global__ void pairKernel(Dev d, Params p) {
    const size_t loc = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int n = p.n, s = (int)(loc / n) + p.s0, c = (int)(loc % n);
    if (s >= p.s0 + p.SN) return;
    const size_t idx = (size_t)s * n + c;
    Pair r = {0, 0, 0};
    if (c > 0) { const double S = (double)(s + 1) / p.NS; r = pairInfo(d, c - 1, c, S, (1 + p.g) / S, p.g); }
    d.D[idx] = r.D; d.aS[idx] = r.aStuck; d.bS[idx] = r.bStuck;
}

// ---------------------------------------------------------------- rows (Algorithms 1 to 4)

// TopEdge / BottomEdge of texel column i of sorted chart c at scale s, box height H (Packer::edges).
__device__ void edgesD(const Dev& d, int c, double s, int H, int i, int& t, int& b) {
    const double w = d.sw[c];
    const double* T = d.sT + c * K; const double* B = d.sB + c * K;
    double x0 = smin(w, i / s), x1 = smin(w, (i + 1) / s);
    int k0 = w > 0 ? imax(0, imin(K - 1, (int)floor(x0 / w * K))) : 0, k1 = w > 0 ? imax(0, imin(K - 1, (int)floor(x1 / w * K))) : 0;
    double lo = INF, hi = -INF, olo, ohi;
    for (int k = k0; k <= k1; k++) { lo = smin(lo, T[k]); hi = smax(hi, B[k]); }
    if (d.shas[c]) {
        double q[8];
        for (int k = 0; k < 8; k++) q[k] = d.sobb[c * 8 + k];
        if (slabExtentP(q, 4, 0, x0, x1, olo, ohi) && smax(lo, olo) <= smin(hi, ohi)) { lo = smax(lo, olo); hi = smin(hi, ohi); }
    }
    t = imax(0, (int)floor(lo * s + 1e-9)); b = imin(H, (int)ceil(hi * s - 1e-9));
    if (b <= t) { b = imin(H, t + 1); t = b - 1; }
}

// Largest k < m with off[k] <= q (off strictly increasing, off[0] = 0).
__device__ inline int findK(const int* off, int m, int q) {
    int lo = 0, hi = m - 1;
    while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (off[mid] <= q) lo = mid; else hi = mid - 1; }
    return lo;
}

// Edges of the texel columns [0, total) of the charts start, start + 1, ... (texel offsets woff, m charts)
// at scale s. Called by every thread of the block.
__device__ void rowEdges(const Dev& d, const int* H, int start, int m, const int* woff, int total, double s, int* et, int* eb) {
    for (int q = threadIdx.x; q < total; q += blockDim.x) {
        const int k = findK(woff, m, q), c = start + k;
        edgesD(d, c, s, H[c], q - woff[k], et[q], eb[q]);
    }
}

// Per-row data of a block: texel offsets woff[M+1] of the row's charts and, for the charts start,
// start + 1, ...: width, compacting distance (tail: y), x (tail), the two flags. It is in dynamic shared
// memory when that is large enough (atlas widths up to about 2,500 texels), otherwise in the block's
// slice of d.rowg (global memory; same values, slower).
struct RowBuf { int *woff, *w, *d, *x; char *a, *b; };
static size_t rowBufBytes(int M) { return ((size_t)(4 * M + 1) * sizeof(int) + 2 * (size_t)M + 3) / 4 * 4; }
__device__ inline RowBuf rowBuf(const Dev& dv, int M, int s) {
    extern __shared__ int dyn[];
    int* base = dv.rowg ? dv.rowg + (size_t)s * dv.rowInts : dyn;
    RowBuf r; r.woff = base; r.w = base + M + 1; r.d = r.w + M; r.x = r.d + M; r.a = (char*)(r.x + M); r.b = r.a + M;
    return r;
}

// One block packs the chart set at one scale factor.
__global__ void packKernel(Dev d, Params p) {
    const int s = blockIdx.x + p.s0, tid = threadIdx.x, T = blockDim.x;
    const int n = p.n, AW = p.AW, g = p.g, M = p.M;
    const double S = (double)(s + 1) / p.NS;
    const int* W = d.W + (size_t)s * n; const int* H = d.H + (size_t)s * n; const int* D = d.D + (size_t)s * n;
    const char* aS = d.aS + (size_t)s * n; const char* bS = d.bS + (size_t)s * n;
    int* front = d.front + (size_t)s * AW;
    int* et = d.et + (size_t)s * p.E; int* eb = d.eb + (size_t)s * p.E;
    const RowBuf rb = rowBuf(d, M, s); int* woff = rb.woff;
    __shared__ int sStart, sPrevRtl, sDone, sOk, sRows, sJ, sBest, sBestKnee, sSwitch, sWcnt, sWmax, sLowest;
    __shared__ int knValid, knLtr, knCl, knCr;
    __shared__ int cfgRtl[NCFG], cfgHc[NCFG], cfgX0[NCFG], cfgX1[NCFG], cEnd[NCFG], cM[NCFG], cAll[NCFG], cReg[NCFG];
    __shared__ double kDiff[1024]; __shared__ int kC[1024];

    if (tid == 0) { sStart = 0; sPrevRtl = 1; sDone = 0; sOk = 0; sRows = 0; sSwitch = 0; knValid = 0; d.tinfo[s * 4] = -1; d.tinfo[s * 4 + 2] = 0; }
    for (int x = tid; x < AW; x += T) front[x] = 0;
    __syncthreads();

    while (true) {
        if (tid == 0) {
            if (sStart >= n) { sDone = 1; sOk = 1; }
            else {
                if (knValid) {                                  // Algorithm 2
                    if (knLtr) {
                        if (knCr >= AW) knValid = 0;
                        else { int cur = front[knCr], nk = knCl - 1; for (int x = knCl; x < knCr; x++) if (front[x] >= cur) nk = imax(nk, x); knCr = nk + 1; }
                    } else {
                        if (knCl <= 0) knValid = 0;
                        else { int cur = front[knCl - 1], nk = knCr; for (int x = knCl; x < knCr; x++) if (front[x] >= cur) nk = imin(nk, x); knCl = nk; }
                    }
                }
                int J = 0;
                // Sec. 4.4: no knee left to fill and only small charts remain -> the tail kernels take over
                if (p.topt > 0 && p.full && !knValid && H[sStart] < p.topt * AW) { sSwitch = 1; sDone = 1; }
                else if (!p.full) { cfgRtl[0] = !sPrevRtl; cfgHc[0] = 0; cfgX0[0] = 0; cfgX1[0] = AW; J = 1; }
                else {
                    int nOpt = 1, rx0[2] = {0, 0}, rx1[2] = {AW, AW};
                    if (knValid) { int a = knLtr ? knCr : 0, b = knLtr ? AW : knCl; if (b - a > 0) { rx0[1] = a; rx1[1] = b; nOpt = 2; } }
                    for (int o = 0; o < nOpt; o++) for (int rtl = 0; rtl < 2; rtl++) for (int hc = 0; hc <= (p.full ? 1 : 0); hc++) {
                        cfgRtl[J] = rtl; cfgHc[J] = hc; cfgX0[J] = rx0[o]; cfgX1[J] = rx1[o]; J++;
                    }
                }
                sJ = J; sLowest = 0;
            }
        }
        __syncthreads();
        if (sDone) break;
        const int J = sJ, start = sStart, avail = imin(M, n - start);
        for (int k = tid; k < avail; k += T) {                  // the charts a row can hold, to shared memory
            rb.w[k] = W[start + k]; rb.d[k] = D[start + k]; rb.a[k] = aS[start + k]; rb.b[k] = bS[start + k];
        }
        __syncthreads();
        if (tid < J) {                                          // Algorithm 3, configuration tid
            const int j = tid;
            int* sx = d.sx + ((size_t)s * NCFG + j) * M; int* sy = d.sy + ((size_t)s * NCFG + j) * M;
            const int x0 = cfgX0[j], x1 = cfgX1[j], rtl = cfgRtl[j], hc = cfgHc[j], width = x1 - x0;
            int k = 0, r1 = 0, w1 = 0, r2 = 0, w2 = 0;          // position and width of the two charts before k
            while (k < avail) {
                const int wc = rb.w[k]; int xc = 0;
                if (k > 0) {
                    xc = r1 + w1 + g - (hc ? rb.d[k] : 0);
                    if (k >= 2) xc = imax(xc, r2 + w2 + g);
                    xc = imax(xc, 0);
                }
                if (xc + wc > width) break;
                sx[k] = rtl ? x1 - xc - wc : x0 + xc; sy[k] = 0;
                r2 = r1; w2 = w1; r1 = xc; w1 = wc; k++;
            }
            cEnd[j] = start + k - 1; cM[j] = k; cAll[j] = 0; cReg[j] = 0;
        } else if (tid == NCFG) {                               // texel offsets of the charts a row can hold
            int k = 0, t = 0; woff[0] = 0;                      // (a folded row has at most 2 AW texel columns)
            while (k < avail && t + rb.w[k] <= 2 * AW) { t += rb.w[k]; woff[++k] = t; }
            sWcnt = k;
        }
        __syncthreads();
        int tOff[NCFG + 1], maxM = 0; tOff[0] = 0;
        for (int j = 0; j < J; j++) { maxM = imax(maxM, cM[j]); }
        if (maxM > sWcnt) { if (tid == 0) d.err[0] = 1; maxM = sWcnt; }
        for (int j = 0; j < J; j++) tOff[j + 1] = tOff[j] + woff[imin(cM[j], maxM)];
        rowEdges(d, H, start, maxM, woff, maxM > 0 ? woff[maxM] : 0, S, et, eb);   // TopEdge / BottomEdge
        for (int j = 0; j < J; j++) {
            int* fl = d.sfl + ((size_t)s * NCFG + j) * AW;
            for (int x = tid; x < AW; x += T) fl[x] = front[x];
        }
        __syncthreads();
        for (int q = tid, j = 0; q < tOff[J]; q += T) {         // push up against the frontline
            while (q >= tOff[j + 1]) j++;
            const int qq = q - tOff[j], k = findK(woff, cM[j], qq), i = qq - woff[k], rtl = cfgRtl[j];
            const int* sx = d.sx + ((size_t)s * NCFG + j) * M; int* sy = d.sy + ((size_t)s * NCFG + j) * M;
            const int xx = sx[k] + i;
            if (xx >= 0 && xx < AW) atomicMax(&sy[k], front[xx] - et[woff[k] + (rtl ? rb.w[k] - 1 - i : i)]);
        }
        __syncthreads();
        if (tid < J && cfgHc[tid]) {                            // Algorithm 1
            const int j = tid, m = cM[j];
            int* sy = d.sy + ((size_t)s * NCFG + j) * M;
            for (bool changed = true; changed;) {
                changed = false;
                for (int k = 1; k < m; k++) {
                    if (rb.a[k] && sy[k - 1] < sy[k]) { sy[k - 1] = sy[k]; changed = true; }
                    if (rb.b[k] && sy[k] < sy[k - 1]) { sy[k] = sy[k - 1]; changed = true; }
                }
            }
        }
        __syncthreads();
        for (int q = tid, j = 0; q < tOff[J]; q += T) {         // new frontline, gutter included
            while (q >= tOff[j + 1]) j++;
            const int qq = q - tOff[j], k = findK(woff, cM[j], qq), i = qq - woff[k], rtl = cfgRtl[j];
            const int* sx = d.sx + ((size_t)s * NCFG + j) * M; const int* sy = d.sy + ((size_t)s * NCFG + j) * M;
            int* fl = d.sfl + ((size_t)s * NCFG + j) * AW;
            const int v = sy[k] + eb[woff[k] + (rtl ? rb.w[k] - 1 - i : i)] + g;
            for (int dd = -g; dd <= g; dd++) { int xx = sx[k] + i + dd; if (xx >= 0 && xx < AW) atomicMax(&fl[xx], v); }
        }
        __syncthreads();
        for (int j = 0; j < J; j++) {                           // score: highest point of the frontline
            const int* fl = d.sfl + ((size_t)s * NCFG + j) * AW;
            const int x0 = cfgX0[j], x1 = cfgX1[j];
            int la = 0, lr = 0;
            for (int x = tid; x < AW; x += T) { la = imax(la, fl[x]); if (x >= x0 && x < x1) lr = imax(lr, fl[x]); }
            atomicMax(&cAll[j], la); atomicMax(&cReg[j], lr);
        }
        __syncthreads();
        if (tid == 0) {                                         // choose the configuration
            int best = -1, bestKnee = 0;
            if (!p.full) best = 0;
            else {
                int pick[2] = {-1, -1}, per = p.full ? 2 : 1, nOpt = J / (2 * per);
                for (int o = 0; o < nOpt; o++) for (int rtl = 0; rtl < 2; rtl++) {
                    int off = (o * 2 + rtl) * per, e = off;
                    if (p.full && cEnd[off + 1] > cEnd[off]) e = off + 1;   // compact only if more charts fit
                    if (cEnd[e] < start) continue;
                    int sc = o == 0 ? cAll[e] : cReg[e];
                    if (pick[o] < 0 || sc < (o == 0 ? cAll[pick[o]] : cReg[pick[o]])) pick[o] = e;
                }
                if (nOpt == 2 && pick[1] >= 0 && (pick[0] < 0 || cAll[pick[1]] < cAll[pick[0]])) { best = pick[1]; bestKnee = 1; }
                else best = pick[0];
            }
            if (best < 0 || cEnd[best] < start) { sDone = 1; sOk = 0; }
            sBest = best; sBestKnee = bestKnee;
        }
        __syncthreads();
        if (sDone) break;
        {                                                       // commit the row; candidates for the knee
            const int best = sBest, end = cEnd[best], rtl = cfgRtl[best];
            const int* sx = d.sx + ((size_t)s * NCFG + best) * M; const int* sy = d.sy + ((size_t)s * NCFG + best) * M;
            int* px = d.px + (size_t)s * n; int* py = d.py + (size_t)s * n; char* pm = d.pm + (size_t)s * n;
            int lowest = 0;
            for (int c = start + tid; c <= end; c += T) {
                px[c] = sx[c - start]; py[c] = sy[c - start]; pm[c] = rtl;
                lowest = imax(lowest, sy[c - start] + H[c]);
            }
            atomicMax(&sLowest, lowest);
            // findKnee: the largest height drop, the first one on a tie
            double bd = 0; int bc = -1;
            if (!sBestKnee && p.full)
                for (int c = start + tid; c < end; c += T) {
                    double hc0 = d.sh[c], diff = hc0 - d.sh[c + 1];
                    if (diff >= 0.1 * AW && diff >= 0.2 * hc0 && diff > bd) { bd = diff; bc = c; }
                }
            kDiff[tid] = bd; kC[tid] = bc;
        }
        __syncthreads();
        if (tid == 0) {
            const int best = sBest, end = cEnd[best], rtl = cfgRtl[best];
            if (!sBestKnee) {
                double bd = 0; int bc = -1;
                for (int t = 0; t < T; t++) if (kC[t] >= 0 && (kDiff[t] > bd || (kDiff[t] == bd && kC[t] < bc))) { bd = kDiff[t]; bc = kC[t]; }
                knValid = 0;
                if (bc >= 0) {
                    const int* sx = d.sx + ((size_t)s * NCFG + best) * M;
                    knValid = 1; knLtr = !rtl;
                    knCl = imax(0, sx[bc - start] - g); knCr = imin(AW, sx[bc - start] + rb.w[bc - start] + g);
                }
            }
            if (sLowest > AW) { sDone = 1; sOk = 0; }
            else { sStart = end + 1; sPrevRtl = rtl; sRows++; }
        }
        __syncthreads();
        if (sDone) break;
        { const int* bf = d.sfl + ((size_t)s * NCFG + sBest) * AW; for (int x = tid; x < AW; x += T) front[x] = bf[x]; }
        __syncthreads();
    }
    if (sSwitch) {                                              // Packer::tail, first lines: wmax, rlb, G
        if (tid == 0) sWmax = 1;
        __syncthreads();
        int wm = 1;
        for (int c = sStart + tid; c < n; c += T) wm = imax(wm, W[c]);
        atomicMax(&sWmax, wm);
        __syncthreads();
        if (tid == 0) {
            double rlb = (AW - 1.0) / (AW + sWmax);
            int G = g + 2; while (!(rlb * G > g + 1 && rlb * (G + 1) > g + 2)) G++;
            d.tinfo[s * 4] = sStart; d.tinfo[s * 4 + 1] = G; d.trlb[s] = rlb;
        }
    }
    if (tid == 0) { d.ok[s] = sOk; d.rows[s] = sRows; }
}

// ---------------------------------------------------------------- Sec. 4.4 (Packer::tail)

// One thread per (scale, chart c > tail start): the pair (c - 1, c) with the tail's margin and gap,
// only where the head distance is nonzero, capped at half a box. In place: the head's values of the
// tail charts are not needed any more.
__global__ void tailPairKernel(Dev d, Params p) {
    const size_t loc = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int n = p.n, s = (int)(loc / n) + p.s0, c = (int)(loc % n);
    if (s >= p.s0 + p.SN) return;
    const size_t idx = (size_t)s * n + c;
    const int start = d.tinfo[s * 4];
    if (start < 0 || c <= start || d.D[idx] == 0) return;      // D == 0: the flags are 0 too
    const double S = (double)(s + 1) / p.NS; const int G = d.tinfo[s * 4 + 1];
    Pair r = pairInfo(d, c - 1, c, S, (1 + p.g) / (S * d.trlb[s]), G);
    const int* W = d.W + (size_t)s * n;
    r.D = imin(r.D, imin(W[c] + G, W[c - 1] + G) / 2);
    d.D[idx] = r.D; d.aS[idx] = r.aStuck; d.bS[idx] = r.bStuck;
}

// One block per scale that switched: prefix sum, rows, intermediate scale, sizes, then the rows pushed.
__global__ void tailKernel(Dev d, Params p) {
    const int s = blockIdx.x + p.s0, tid = threadIdx.x, T = blockDim.x, n = p.n, AW = p.AW, g = p.g, M = p.M;
    const int start = d.tinfo[s * 4];
    if (start < 0) return;
    const int G = d.tinfo[s * 4 + 1];
    const double S = (double)(s + 1) / p.NS;
    int* W = d.W + (size_t)s * n; int* H = d.H + (size_t)s * n; const int* D = d.D + (size_t)s * n;
    const char* aS = d.aS + (size_t)s * n; const char* bS = d.bS + (size_t)s * n;
    int* front = d.front + (size_t)s * AW;
    int* px = d.px + (size_t)s * n; int* py = d.py + (size_t)s * n; char* pm = d.pm + (size_t)s * n;
    int* trow = d.trow + (size_t)s * n; int* tx = d.tx + (size_t)s * n; int* trs = d.trs + (size_t)s * (n + 1);
    int* et = d.et + (size_t)s * p.E; int* eb = d.eb + (size_t)s * p.E;
    const RowBuf rb = rowBuf(d, M, s); int* woff = rb.woff;
    __shared__ long long sP[1024]; __shared__ int sC[1024];
    __shared__ int sOver, sNr, sFail, sTot; __shared__ double sR, sTS;
    if (tid == 0) { sOver = 0; sFail = 0; }
    const int chunk = (n - start + T - 1) / T, c0 = imin(n, start + tid * chunk), c1 = imin(n, c0 + chunk);
    long long a = 0;
    for (int c = c0; c < c1; c++) a += W[c] + G - (c + 1 < n ? D[c + 1] : 0);
    sP[tid] = a;
    __syncthreads();
    if (tid == 0) { long long b = 0; for (int t = 0; t < T; t++) { long long x = sP[t]; sP[t] = b; b += x; } }
    __syncthreads();
    a = sP[tid]; int over = 0;
    for (int c = c0; c < c1; c++) {
        trow[c] = (int)(a / AW); tx[c] = (int)(a % AW); over = imax(over, tx[c] + W[c] - AW);
        a += W[c] + G - (c + 1 < n ? D[c + 1] : 0);
    }
    atomicMax(&sOver, over);
    __syncthreads();
    if (tid == 0) { double r = sOver > 0 ? (AW - 1.0) / (AW + sOver) : 1.0; sR = r; sTS = S * r; d.tS[s] = S * r; }
    __syncthreads();
    const double r = sR, tS = sTS;
    int k = 0;
    for (int c = c0; c < c1; c++) {                             // sizes at the tail scale; row starts
        W[c] = imax(1, (int)ceil(d.sw[c] * tS - 1e-9)); H[c] = imax(1, (int)ceil(d.sh[c] * tS - 1e-9));
        k += c == start || trow[c] != trow[c - 1];
    }
    sC[tid] = k;
    __syncthreads();
    if (tid == 0) { int b = 0; for (int t = 0; t < T; t++) { int x = sC[t]; sC[t] = b; b += x; } sNr = b; trs[b] = n; }
    __syncthreads();
    k = sC[tid];
    for (int c = c0; c < c1; c++) if (c == start || trow[c] != trow[c - 1]) trs[k++] = c;
    __syncthreads();
    const int nr = sNr;
    for (int gi = 0; gi < nr; gi++) {
        const int rs = trs[gi], re = trs[gi + 1], m = re - rs, rtl = gi % 3 != 0;   // left, right, right
        if (m > M) { if (tid == 0) { d.err[0] = 1; sFail = 1; } break; }  // cannot happen: x grows inside a row
        for (int k = tid; k < m; k += T) {                      // the row to shared memory, at its positions
            const int c = rs + k, rel = (int)floor(tx[c] * r + 1e-9);
            rb.w[k] = W[c]; rb.a[k] = aS[c]; rb.b[k] = bS[c];
            rb.x[k] = rtl ? AW - rel - W[c] : rel; rb.d[k] = 0;    // x and y of the chart
            px[c] = rb.x[k]; pm[c] = rtl;
        }
        __syncthreads();
        if (tid == 0) {
            int t = 0; woff[0] = 0;
            for (int k = 0; k < m; k++) { t += rb.w[k]; woff[k + 1] = t; }
            if (t > p.E) { d.err[0] = 1; sFail = 1; }
            sTot = t;
        }
        __syncthreads();
        if (sFail) break;
        rowEdges(d, H, rs, m, woff, sTot, tS, et, eb);
        __syncthreads();
        for (int q = tid; q < sTot; q += T) {                   // push up against the frontline
            const int k = findK(woff, m, q), i = q - woff[k], xx = rb.x[k] + i;
            if (xx >= 0 && xx < AW) atomicMax(&rb.d[k], front[xx] - et[woff[k] + (rtl ? rb.w[k] - 1 - i : i)]);
        }
        __syncthreads();
        if (tid == 0) {                                         // Algorithm 1
            for (bool changed = true; changed;) {
                changed = false;
                for (int k = 1; k < m; k++) {
                    if (rb.a[k] && rb.d[k - 1] < rb.d[k]) { rb.d[k - 1] = rb.d[k]; changed = true; }
                    if (rb.b[k] && rb.d[k] < rb.d[k - 1]) { rb.d[k] = rb.d[k - 1]; changed = true; }
                }
            }
        }
        __syncthreads();
        for (int k = tid; k < m; k += T) {                      // the row must stay in the atlas
            const int c = rs + k;
            py[c] = rb.d[k];
            if (rb.x[k] < 0 || rb.x[k] + rb.w[k] > AW || rb.d[k] + H[c] > AW) sFail = 1;
        }
        __syncthreads();
        if (sFail) break;
        for (int q = tid; q < sTot; q += T) {                   // new frontline (every read of the old one is done)
            const int k = findK(woff, m, q), i = q - woff[k];
            const int v = rb.d[k] + eb[woff[k] + (rtl ? rb.w[k] - 1 - i : i)] + g;
            for (int dd = -g; dd <= g; dd++) { int xx = rb.x[k] + i + dd; if (xx >= 0 && xx < AW) atomicMax(&front[xx], v); }
        }
        __syncthreads();
    }
    if (tid == 0) { d.ok[s] = !sFail; d.tinfo[s * 4 + 2] = nr; if (!sFail) d.rows[s] += nr; }
}

// ---------------------------------------------------------------- host

template <class T> static T* dalloc(size_t count) { T* p; CK(cudaMalloc(&p, std::max<size_t>(1, count) * sizeof(T))); return p; }
static double msSince(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }
static unsigned blocks(size_t threads) { return (unsigned)((threads + 255) / 256); }

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: tabi_gpu <charts.txt> <out.json> [W] [gutter] [scales] [mode] [threads/block] [repeats]\n"); return 2; }
    Params p{};
    p.AW = argc > 3 ? atoi(argv[3]) : 1024; p.g = argc > 4 ? atoi(argv[4]) : 1; p.NS = argc > 5 ? atoi(argv[5]) : 64;
    std::string mode = argc > 6 ? argv[6] : "full";
    int T = argc > 7 ? atoi(argv[7]) : 256, repeats = argc > 8 ? atoi(argv[8]) : 5;
    if (mode != "full" && mode != "chameleon") { fprintf(stderr, "mode must be full or chameleon\n"); return 2; }
    p.full = mode == "full";
    p.M = 2 * p.AW + 2; p.E = 4 * p.AW + 8;
    for (int r = 0; r < 8; r++) { double th = r * M_PI / 16; p.cs[r] = cos(th); p.sn[r] = sin(th); }

    if (T < 32 || T > 1024 || repeats < 1) { fprintf(stderr, "threads/block must be in [32, 1024] and repeats >= 1\n"); return 2; }
    std::ifstream in(argv[1]); int n = 0;
    if (!(in >> n) || n < 0) { fprintf(stderr, "cannot read %s\n", argv[1]); return 2; }
    p.n = n;
    std::vector<int> voff(n + 1, 0); std::vector<double> vx0, vy0;
    for (int c = 0; c < n; c++) {
        int m = 0;
        if (!(in >> m) || m < 1) { fprintf(stderr, "%s: bad vertex count for chart %d\n", argv[1], c); return 2; }
        voff[c + 1] = voff[c] + m;
        for (int i = 0; i < m; i++) { double x, y; in >> x >> y; vx0.push_back(x); vy0.push_back(y); }
        if (!in) { fprintf(stderr, "%s: truncated at chart %d\n", argv[1], c); return 2; }
    }
    const char* te = getenv("TABI_TOPT");                       // percent of the atlas height
    p.topt = te ? atof(te) / 100 : (n > 10000 ? 0.01 : 0.0);    // unset: the paper's setting (Sec. 5)
    const bool hybrid = p.topt > 0 && p.full && n > 0;
    size_t nv = vx0.size(), NS = p.NS;
    p.s0 = 0; p.SN = p.NS;
    if (const char* r = getenv("TABI_RANGE")) {                // "lo-hi" (scales k/NS, 1-based): only these are placed
        int lo = 1, hi = p.NS; if (sscanf(r, "%d-%d", &lo, &hi) != 2 || lo < 1 || hi > p.NS || lo > hi) { fprintf(stderr, "bad TABI_RANGE\n"); return 2; }
        p.s0 = lo - 1; p.SN = hi - lo + 1;
    }
    const size_t SN = p.SN; const bool ranged = SN != NS;

    auto tInit = std::chrono::steady_clock::now();
    CK(cudaFree(0));                                             // create the context
    double msInit = msSince(tInit);
    size_t memFree0 = 0, memTotal = 0; CK(cudaMemGetInfo(&memFree0, &memTotal));

    Dev d{};
    d.vx = dalloc<double>(nv); d.vy = dalloc<double>(nv); d.voff = dalloc<int>(n + 1);
    d.w = dalloc<double>(n); d.h = dalloc<double>(n); d.obb = dalloc<double>((size_t)n * 8); d.has = dalloc<char>(n); d.perm = dalloc<int>(n);
    d.T = dalloc<double>((size_t)n * K); d.B = dalloc<double>((size_t)n * K); d.L = dalloc<double>((size_t)n * K); d.R = dalloc<double>((size_t)n * K);
    d.sw = dalloc<double>(n); d.sh = dalloc<double>(n); d.sobb = dalloc<double>((size_t)n * 8); d.shas = dalloc<char>(n); d.shk = dalloc<double>((size_t)n * (K + 1));
    d.sT = dalloc<double>((size_t)n * K); d.sB = dalloc<double>((size_t)n * K); d.sL = dalloc<double>((size_t)n * K); d.sR = dalloc<double>((size_t)n * K);
    d.W = dalloc<int>(NS * n); d.H = dalloc<int>(NS * n); d.D = dalloc<int>(NS * n); d.aS = dalloc<char>(NS * n); d.bS = dalloc<char>(NS * n);
    d.px = dalloc<int>(NS * n); d.py = dalloc<int>(NS * n); d.pm = dalloc<char>(NS * n);
    d.front = dalloc<int>(NS * p.AW); d.sfl = dalloc<int>(NS * NCFG * p.AW);
    d.sx = dalloc<int>(NS * NCFG * p.M); d.sy = dalloc<int>(NS * NCFG * p.M);
    d.et = dalloc<int>(NS * p.E); d.eb = dalloc<int>(NS * p.E);
    d.ok = dalloc<int>(NS); d.rows = dalloc<int>(NS);
    d.tinfo = dalloc<int>(NS * 4); d.trlb = dalloc<double>(NS); d.tS = dalloc<double>(NS); d.err = dalloc<int>(1);
    if (hybrid) { d.trow = dalloc<int>(NS * n); d.tx = dalloc<int>(NS * n); d.trs = dalloc<int>(NS * (n + 1)); }
    CK(cudaMemcpy(d.voff, voff.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemset(d.err, 0, sizeof(int)));
    const size_t shm = rowBufBytes(p.M);                        // per-row data of packKernel / tailKernel
    size_t shmDyn = shm;                                        // dynamic shared memory per block (0: row buffer in d.rowg)
    {
        int dev = 0, maxOptin = 0; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&maxOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
        cudaFuncAttributes fa, fb; CK(cudaFuncGetAttributes(&fa, packKernel)); CK(cudaFuncGetAttributes(&fb, tailKernel));
        // TABI_ROWBUF=global forces the global-memory row buffer (for testing that path at small widths)
        const char* rbEnv = getenv("TABI_ROWBUF");
        if ((rbEnv && std::string(rbEnv) == "global") || shm + std::max(fa.sharedSizeBytes, fb.sharedSizeBytes) > (size_t)maxOptin) {
            d.rowInts = shm / sizeof(int); d.rowg = dalloc<int>(NS * d.rowInts); shmDyn = 0;
        } else {
            CK(cudaFuncSetAttribute(packKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shm));
            CK(cudaFuncSetAttribute(tailKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shm));
        }
    }

    std::vector<double> w(n), h(n), tS(NS, 0); std::vector<int> perm(n), ok(NS), rows(NS), tinfo(NS * 4, -1);
    double bestTotal = 1e30, msChart = 0, msSort = 0, msPack = 0;
    for (int rep = 0; rep < repeats; rep++) {
        CK(cudaDeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        CK(cudaMemcpy(d.vx, vx0.data(), nv * sizeof(double), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d.vy, vy0.data(), nv * sizeof(double), cudaMemcpyHostToDevice));
        if (n > 0) { chartKernel<<<n, CT>>>(d, p); CK(cudaGetLastError()); }
        CK(cudaMemcpy(w.data(), d.w, n * sizeof(double), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h.data(), d.h, n * sizeof(double), cudaMemcpyDeviceToHost));
        double a = msSince(t0);
        auto t1 = std::chrono::steady_clock::now();
        std::iota(perm.begin(), perm.end(), 0);
        std::stable_sort(perm.begin(), perm.end(), [&](int i, int j) { return h[i] > h[j]; });
        CK(cudaMemcpy(d.perm, perm.data(), n * sizeof(int), cudaMemcpyHostToDevice));
        if (n > 0) sortKernel<<<blocks(n), 256>>>(d, p);
        double b = msSince(t1);
        auto t2 = std::chrono::steady_clock::now();
        const bool prof = getenv("TABI_PROF") && rep == repeats - 1;   // per-kernel times (adds a wait after each)
        auto lap = [&](const char* what) { if (prof) { CK(cudaDeviceSynchronize()); fprintf(stderr, "  %s %.2f ms\n", what, msSince(t2)); } };
        if (n > 0) {
            sizeKernel<<<blocks(SN * n), 256>>>(d, p); lap("sizes");
            if (p.full) { pairKernel<<<blocks(SN * n), 256>>>(d, p); lap("+ pairs (D, flags)"); }
            else { CK(cudaMemset(d.D, 0, NS * n * sizeof(int))); CK(cudaMemset(d.aS, 0, NS * n)); CK(cudaMemset(d.bS, 0, NS * n)); }
        }
        if (ranged) { CK(cudaMemset(d.ok, 0, NS * sizeof(int))); CK(cudaMemset(d.rows, 0, NS * sizeof(int))); CK(cudaMemset(d.tinfo, 0xff, NS * 4 * sizeof(int))); }   // scales outside the range: not placed
        packKernel<<<p.SN, T, shmDyn>>>(d, p); lap("+ rows");
        CK(cudaGetLastError());
        if (hybrid) {                                           // Sec. 4.4
            tailPairKernel<<<blocks(SN * n), 256>>>(d, p); lap("+ tail: pairs");
            tailKernel<<<p.SN, T, shmDyn>>>(d, p); lap("+ tail: prefix sum, rows");
            CK(cudaGetLastError());
        }
        CK(cudaMemcpy(ok.data(), d.ok, NS * sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rows.data(), d.rows, NS * sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(tinfo.data(), d.tinfo, NS * 4 * sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(tS.data(), d.tS, NS * sizeof(double), cudaMemcpyDeviceToHost));
        double c = msSince(t2);
        if (a + b + c < bestTotal) { bestTotal = a + b + c; msChart = a; msSort = b; msPack = c; }
        if (getenv("TABI_TIMES")) fprintf(stderr, "%s%.3f", rep ? " " : "times ", a + b + c);   // measurement: every repeat's total
    }
    if (getenv("TABI_TIMES")) fprintf(stderr, "\n");
    if (getenv("TABI_MEM")) { size_t f1 = 0, t1 = 0; CK(cudaMemGetInfo(&f1, &t1)); fprintf(stderr, "device memory %.1f MiB\n", (memFree0 - f1) / 1048576.0); }
    CK(cudaGetLastError());
    int err = 0; CK(cudaMemcpy(&err, d.err, sizeof(int), cudaMemcpyDeviceToHost));
    if (err) { fprintf(stderr, "internal error: a row exceeded its buffer\n"); return 3; }

    std::vector<double> vx(nv), vy(nv);                         // the oriented charts
    CK(cudaMemcpy(vx.data(), d.vx, nv * sizeof(double), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(vy.data(), d.vy, nv * sizeof(double), cudaMemcpyDeviceToHost));
    // Sec. 4.4: keep the candidate with the largest area-weighted average scale. The sums are added
    // in sorted chart order.
    std::vector<double> pre(n + 1, 0);
    for (int c = 0; c < n; c++) {
        int o = perm[c]; double a = 0;
        for (int i = voff[o]; i < voff[o + 1]; i++) { int j = i + 1 == voff[o + 1] ? voff[o] : i + 1; a += vx[i] * vy[j] - vx[j] * vy[i]; }
        pre[c + 1] = pre[c] + fabs(a) / 2;
    }
    auto tsOf = [&](int k) { return tinfo[(k - 1) * 4] < 0 ? n : tinfo[(k - 1) * 4]; };
    auto tSOf = [&](int k) { return tinfo[(k - 1) * 4] < 0 ? 0.0 : tS[k - 1]; };
    auto avgScale = [&](int k) {
        double S = (double)k / p.NS; int t = tsOf(k);
        return pre[n] > 0 ? (S * pre[t] + tSOf(k) * (pre[n] - pre[t])) / pre[n] : S;
    };
    int bestK = 0;
    for (int k = p.NS; k >= 1; k--) if (ok[k - 1] && (!bestK || avgScale(k) > avgScale(bestK))) bestK = k;
    double s = (double)bestK / p.NS, dens = 0, tailS = 0;
    int ts = bestK ? tsOf(bestK) : n;
    if (bestK) { tailS = tSOf(bestK); for (int c = 0; c < n; c++) { double sc = c >= ts ? tailS : s; dens += sc * sc * (pre[c + 1] - pre[c]); } }
    printf("charts %d  mode %s  gutter %d  scales %d  best %d/%d = %.4f  density %.1f%%  rows %d  gpu-threads/block %d  context %.0f ms  charts %.2f ms  sort+alloc %.2f ms  packing %.2f ms  total %.2f ms",
           n, mode.c_str(), p.g, p.NS, bestK, p.NS, s, 100 * dens / ((double)p.AW * p.AW), bestK ? rows[bestK - 1] : 0, T, msInit, msChart, msSort, msPack, bestTotal);
    if (ts < n) printf("  topt %.2f%%  prefix-sum charts %d rows %d scale %.4f  avg scale %.4f", 100 * p.topt, n - ts, tinfo[(bestK - 1) * 4 + 2], tailS, avgScale(bestK));
    printf("\n");

    FILE* f = fopen(argv[2], "w");
    if (!f) { fprintf(stderr, "cannot write %s\n", argv[2]); return 2; }
    fprintf(f, "{\"atlas\": %d, \"scale\": %.6f, \"tail_start\": %d, \"tail_scale\": %.6f, \"charts\": [", p.AW, s, ts, ts < n ? tailS : s);
    if (bestK) {
        std::vector<int> px(n), py(n), Wd(n); std::vector<char> pm(n);
        size_t sb = bestK - 1;
        CK(cudaMemcpy(px.data(), d.px + sb * n, n * sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(py.data(), d.py + sb * n, n * sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(pm.data(), d.pm + sb * n, n * sizeof(char), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(Wd.data(), d.W + sb * n, n * sizeof(int), cudaMemcpyDeviceToHost));   // tail charts: sizes at the tail scale
        for (int c = 0; c < n; c++) {
            int o = perm[c]; double sc = c >= ts ? tailS : s;
            fprintf(f, "%s{\"id\": %d, \"poly\": [", c ? ", " : "", o);
            for (int i = voff[o]; i < voff[o + 1]; i++) {
                double x = vx[i] * sc, y = vy[i] * sc;
                if (pm[c]) x = Wd[c] - x;
                fprintf(f, "%s[%.4f, %.4f]", i > voff[o] ? ", " : "", x + px[c], y + py[c]);
            }
            fprintf(f, "]}");
        }
    }
    fprintf(f, "]}\n"); fclose(f);
    return bestK ? 0 : 1;
}
