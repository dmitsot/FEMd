//
//  assembly.hpp  --  the three kernels of design doc Section 15.1, reading the
//  QuadratureCache, plus the banded accumulation buffer they scatter into.
//
//      rank 0:  integral c
//      rank 1:  f_i   += integral c (D^a N_i)
//      rank 2:  K_ij  += integral c (D^a N_i)(D^b N_j)      i = test (row), j = trial (column)
//
//  Indices are 0-based here.  The AssembledMatrix keeps a dense band
//  (|i-j| <= uband) plus an overflow list for the periodic corners, and
//  converts to the 1-based solver storage in fill() (solve/linear_solver.hpp).
//
#ifndef FEMD_FORMS_ASSEMBLY_HPP
#define FEMD_FORMS_ASSEMBLY_HPP

#include "femd/fe/quadrature_cache.hpp"
#include "femd/forms/coefficient.hpp"
#include "femd/util/omp.hpp"
#include <algorithm>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace femd {

namespace detail {
/// Rows [lo, hi) of y = K x with a compile-time band width, so the inner loop is
/// unrolled into 2P+1 multiply-adds with no bounds.  Same summation order as the
/// generic loop (row_dot), and neither fuses a multiply with its add
/// (FEMD_NO_FP_CONTRACT), so the result is bit-identical on every compiler.
template <int P>
inline void band_apply_interior(int lo, int hi, const double *band, const double *x, double *y)
{
    FEMD_NO_FP_CONTRACT
    constexpr int W = 2 * P + 1;
    FEMD_OMP_FOR_IF(hi - lo > FEMD_OMP_THRESHOLD)
    for (int i = lo; i < hi; ++i)
    {
        const double *row = band + static_cast<std::size_t>(i) * W;
        const double *xi = x + (i - P);
        double s = 0.0;
        for (int j = 0; j < W; ++j) s += FEMD_PRODUCT(row[j], xi[j]);
        y[i] = s;
    }
}
} // namespace detail

struct AssembledMatrix {
    int n = 0, p = 0, w = 0;                 // size, half-bandwidth, band width 2p+1
    std::vector<double> band;                // n * w row-major, band[i*w + (j-i+p)]
    std::vector<int> oi, oj;                 // out-of-band entries (periodic corners)
    std::vector<double> ov;
    bool symmetric = true;                   // set false by any (a != b) term with a non-symmetric role

    AssembledMatrix() = default;
    AssembledMatrix(int size, int half) : n(size), p(half), w(2 * half + 1), band(static_cast<std::size_t>(size) * (2 * half + 1), 0.0) {}

    inline void add(int i, int j, double v)
    {
        int off = j - i;
        if (off >= -p && off <= p) band[static_cast<std::size_t>(i) * w + (off + p)] += v;
        else { oi.push_back(i); oj.push_back(j); ov.push_back(v); }
    }
    /// @brief Entry (i,j), including overflow.  O(overflow) in the corner case; tests and oracles only.
    double at(int i, int j) const
    {
        int off = j - i;
        if (off >= -p && off <= p) return band[static_cast<std::size_t>(i) * w + (off + p)];
        double s = 0.0;
        for (std::size_t k = 0; k < ov.size(); ++k) if (oi[k] == i && oj[k] == j) s += ov[k];
        return s;
    }
    /// @brief Dense row-major copy (n x n).  Tests and oracles only.
    std::vector<double> dense() const
    {
        std::vector<double> D(static_cast<std::size_t>(n) * n, 0.0);
        for (int i = 0; i < n; ++i)
            for (int off = -p; off <= p; ++off)
            {
                int j = i + off;
                if (j >= 0 && j < n) D[static_cast<std::size_t>(i) * n + j] += band[static_cast<std::size_t>(i) * w + (off + p)];
            }
        for (std::size_t k = 0; k < ov.size(); ++k) D[static_cast<std::size_t>(oi[k]) * n + oj[k]] += ov[k];
        return D;
    }
    /**
     * @brief Matrix-vector product y = K x, straight off the banded store.
     *
     * O(n(2p+1) + |ov|), gathering 2p+1 contiguous doubles per row against
     * x[i-p .. i+p].  No index arrays, no sparse conversion: this is what the
     * Python `Matrix @ x` routes through, and it replaces rebuilding a CSR on
     * every product.  The band holds both triangles regardless of `symmetric`,
     * which is only a hint for solver selection, so there is no symmetric case.
     *
     * @param x input vector, length n.
     * @param y [out] result, length n, overwritten (not accumulated).
     */
    void apply(const double *x, double *y) const
    {
        FEMD_NO_FP_CONTRACT
        // Rows p .. n-p-1 see the whole band; the first and last p rows are clipped.
        const int a = std::min(p, n), e = std::max(n - p, a);
        const double *b = band.data();
        bool fixed = true;
        switch (p)          // the band widths degrees 0..7 give; anything wider takes the generic loop
        {
        case 0: detail::band_apply_interior<0>(a, e, b, x, y); break;
        case 1: detail::band_apply_interior<1>(a, e, b, x, y); break;
        case 2: detail::band_apply_interior<2>(a, e, b, x, y); break;
        case 3: detail::band_apply_interior<3>(a, e, b, x, y); break;
        case 4: detail::band_apply_interior<4>(a, e, b, x, y); break;
        case 5: detail::band_apply_interior<5>(a, e, b, x, y); break;
        case 6: detail::band_apply_interior<6>(a, e, b, x, y); break;
        case 7: detail::band_apply_interior<7>(a, e, b, x, y); break;
        default: fixed = false;
        }
        if (fixed)
        {
            for (int i = 0; i < a; ++i) y[i] = row_dot(i, x);
            for (int i = e; i < n; ++i) y[i] = row_dot(i, x);
        }
        else
        {
            FEMD_OMP_FOR_IF(n > FEMD_OMP_THRESHOLD)
            for (int i = 0; i < n; ++i) y[i] = row_dot(i, x);
        }
        // periodic corners: a handful of entries, scattered, so left serial
        for (std::size_t k = 0; k < ov.size(); ++k) y[oi[k]] += FEMD_PRODUCT(ov[k], x[oj[k]]);
    }

    /// @brief y^T K x: the band rows times x, each multiplied by y[i], added in the ordered
    ///        chunked sum, plus the periodic corners.  Nothing is allocated.
    double inner(const double *x, const double *y) const
    {
        double s = detail::ordered_sum(static_cast<std::size_t>(n), [&](std::size_t i) {
            return row_dot(static_cast<int>(i), x) * y[i]; });
        for (std::size_t k = 0; k < ov.size(); ++k) s += ov[k] * x[oj[k]] * y[oi[k]];
        return s;
    }

    /// @brief Row i of the band times x, clipped to the columns 0..n-1 (the generic loop).
    double row_dot(int i, const double *x) const
    {
        FEMD_NO_FP_CONTRACT
        const double *row = &band[static_cast<std::size_t>(i) * w];
        const int lo = (i - p < 0) ? -i : -p;
        const int hi = (i + p >= n) ? n - 1 - i : p;
        double s = 0.0;
        for (int off = lo; off <= hi; ++off) s += FEMD_PRODUCT(row[off + p], x[i + off]);
        return s;
    }

    /// @brief y = K x. @param x input vector of length n. @return K x.
    std::vector<double> apply(const std::vector<double> &x) const
    {
        if (static_cast<int>(x.size()) != n)
            throw std::invalid_argument("AssembledMatrix::apply: length mismatch");
        std::vector<double> y(static_cast<std::size_t>(n), 0.0);
        if (n > 0) apply(x.data(), y.data());
        return y;
    }

    void clear() { std::fill(band.begin(), band.end(), 0.0); oi.clear(); oj.clear(); ov.clear(); }
};

// ---------------------------------------------------------------------------
//  Algebra on the assembled store.
//
//  These are the operators behind Python's `Matrix` arithmetic.  They work on
//  the band buffer directly and return a new AssembledMatrix, so nothing goes
//  through a sparse format and nothing touches the solver storage (which LU()
//  overwrites in place anyway).
//
//  `symmetric` is a declaration the assembler makes, not a measurement, so it
//  is propagated conservatively: a sum is symmetric only when both terms are,
//  and a product is never declared symmetric, since A B is generally not
//  symmetric even when A and B both are.  Measure with detail::structure().
// ---------------------------------------------------------------------------

/// @brief C = alpha A + beta B. Result half-bandwidth is max(A.p, B.p).
/// @param A first matrix. @param B second, same dimension. @param alpha scale on A. @param beta scale on B.
inline AssembledMatrix combine(const AssembledMatrix &A, const AssembledMatrix &B, double alpha, double beta)
{
    if (A.n != B.n)
        throw std::invalid_argument("AssembledMatrix: dimension mismatch, " + std::to_string(A.n) +
                                    " vs " + std::to_string(B.n));
    AssembledMatrix C(A.n, std::max(A.p, B.p));
    C.symmetric = A.symmetric && B.symmetric;
    // the band of M lies inside the band of C, so rows are independent (parallel); the few
    // overflow entries are added afterwards, in the same order as before
    auto pour = [&](const AssembledMatrix &M, double c)
    {
        if (c == 0.0) return;
        FEMD_OMP_FOR_IF(M.n > FEMD_OMP_THRESHOLD)
        for (int i = 0; i < M.n; ++i)
            for (int off = -M.p; off <= M.p; ++off)
            {
                int j = i + off;
                if (j < 0 || j >= M.n) continue;
                double v = M.band[static_cast<std::size_t>(i) * M.w + (off + M.p)];
                if (v != 0.0) C.band[static_cast<std::size_t>(i) * C.w + (off + C.p)] += c * v;
            }
        for (std::size_t q = 0; q < M.ov.size(); ++q)
            if (M.ov[q] != 0.0) C.add(M.oi[q], M.oj[q], c * M.ov[q]);
    };
    pour(A, alpha);
    pour(B, beta);
    return C;
}

/// @brief A += beta B, in place. Requires A.p >= B.p. @param A [in,out] target. @param B addend. @param beta scale on B.
inline void axpy(AssembledMatrix &A, const AssembledMatrix &B, double beta)
{
    if (A.n != B.n)
        throw std::invalid_argument("AssembledMatrix::axpy: dimension mismatch");
    if (A.p < B.p)
        throw std::invalid_argument("AssembledMatrix::axpy: target half-bandwidth " + std::to_string(A.p) +
                                    " is narrower than " + std::to_string(B.p) + "; combine() instead");
    if (beta == 0.0) return;
    A.symmetric = A.symmetric && B.symmetric;
    FEMD_OMP_FOR_IF(B.n > FEMD_OMP_THRESHOLD)        // B's band lies inside A's: rows are independent
    for (int i = 0; i < B.n; ++i)
        for (int off = -B.p; off <= B.p; ++off)
        {
            int j = i + off;
            if (j < 0 || j >= B.n) continue;
            double v = B.band[static_cast<std::size_t>(i) * B.w + (off + B.p)];
            if (v != 0.0) A.band[static_cast<std::size_t>(i) * A.w + (off + A.p)] += beta * v;
        }
    for (std::size_t q = 0; q < B.ov.size(); ++q)
        if (B.ov[q] != 0.0) A.add(B.oi[q], B.oj[q], beta * B.ov[q]);
}

/// @brief C = a A, same bandwidth and the same `symmetric` declaration. @param A matrix. @param a scalar.
inline AssembledMatrix scaled(const AssembledMatrix &A, double a)
{
    AssembledMatrix C(A.n, A.p);
    C.symmetric = A.symmetric;
    const long nb = static_cast<long>(A.band.size());
    FEMD_OMP_FOR_IF(nb > FEMD_OMP_THRESHOLD)
    for (long k = 0; k < nb; ++k) C.band[k] = a * A.band[k];
    C.oi = A.oi; C.oj = A.oj;
    C.ov.resize(A.ov.size());
    for (std::size_t k = 0; k < A.ov.size(); ++k) C.ov[k] = a * A.ov[k];
    return C;
}

/// @brief C = A^T. Same bandwidth, O(nnz). @param A matrix.
inline AssembledMatrix transposed(const AssembledMatrix &A)
{
    AssembledMatrix C(A.n, A.p);
    C.symmetric = A.symmetric;
    // gathered by rows of C: C(j, j - off) = A(j - off, j), one write per entry, rows in parallel
    FEMD_OMP_FOR_IF(A.n > FEMD_OMP_THRESHOLD)
    for (int j = 0; j < A.n; ++j)
        for (int off = -A.p; off <= A.p; ++off)
        {
            int i = j - off;                                    // A(i, j) sits at offset off in row i
            if (i < 0 || i >= A.n) continue;
            double v = A.band[static_cast<std::size_t>(i) * A.w + (off + A.p)];
            if (v != 0.0) C.band[static_cast<std::size_t>(j) * C.w + (-off + C.p)] += v;
        }
    for (std::size_t q = 0; q < A.ov.size(); ++q)
        if (A.ov[q] != 0.0) C.add(A.oj[q], A.oi[q], A.ov[q]);
    return C;
}

/// @brief C = A B. Half-bandwidth min(A.p + B.p, n-1). O(nnz(A) * rowwidth(B)).
/// @param A left factor. @param B right factor, same dimension.
inline AssembledMatrix multiply(const AssembledMatrix &A, const AssembledMatrix &B)
{
    if (A.n != B.n)
        throw std::invalid_argument("AssembledMatrix: dimension mismatch, " + std::to_string(A.n) +
                                    " vs " + std::to_string(B.n));
    const int n = A.n;
    AssembledMatrix C(n, n > 0 ? std::min(A.p + B.p, n - 1) : 0);
    C.symmetric = false;                       // A B is not symmetric in general, even when both factors are
    if (n == 0) return C;

    std::vector<std::vector<std::pair<int, double> > > Brow(n);
    FEMD_OMP_FOR_IF(n > FEMD_OMP_THRESHOLD)          // each row of B on its own; overflow appended after
    for (int j = 0; j < n; ++j)
        for (int off = -B.p; off <= B.p; ++off)
        {
            int k = j + off;
            if (k < 0 || k >= n) continue;
            double v = B.band[static_cast<std::size_t>(j) * B.w + (off + B.p)];
            if (v != 0.0) Brow[j].push_back(std::make_pair(k, v));
        }
    for (std::size_t q = 0; q < B.ov.size(); ++q)
        if (B.ov[q] != 0.0) Brow[B.oi[q]].push_back(std::make_pair(B.oj[q], B.ov[q]));

    // out-of-band contributions are summed here, so the overflow list stays short
    std::map<std::pair<int, int>, double> corner;
    double *const Cb = C.band.data();                    // raw copies: no reloads through C in the loops
    const int Cp = C.p, Cw = C.w;
    auto emit = [Cb, Cp, Cw](std::map<std::pair<int, int>, double> &cm, int i, int k, double v)
    {
        int off = k - i;
        if (off >= -Cp && off <= Cp) Cb[static_cast<std::size_t>(i) * Cw + (off + Cp)] += v;
        else cm[std::make_pair(i, k)] += v;
    };
    auto rowdot = [&Brow, &emit](std::map<std::pair<int, int>, double> &cm, int i, int j, double a)
    {
        const std::vector<std::pair<int, double> > &Bj = Brow[j];
        for (std::size_t t = 0; t < Bj.size(); ++t) emit(cm, i, Bj[t].first, a * Bj[t].second);
    };
    // the band of A: row i of C is written only by row i, so rows run in parallel; a thread's
    // corner entries all lie in its own rows, so merging the per-thread maps adds nothing twice
    FEMD_OMP_PARALLEL_IF(n > FEMD_OMP_THRESHOLD)
    {
    std::map<std::pair<int, int>, double> mine;
    FEMD_OMP_FOR
    for (int i = 0; i < n; ++i)
        for (int off = -A.p; off <= A.p; ++off)
        {
            int j = i + off;
            if (j < 0 || j >= n) continue;
            double a = A.band[static_cast<std::size_t>(i) * A.w + (off + A.p)];
            if (a != 0.0) rowdot(mine, i, j, a);
        }
    if (!mine.empty())
    {
        FEMD_PRAGMA_CRITICAL
        corner.insert(mine.begin(), mine.end());
    }
    }
    for (std::size_t q = 0; q < A.ov.size(); ++q)
        if (A.ov[q] != 0.0) rowdot(corner, A.oi[q], A.oj[q], A.ov[q]);

    for (std::map<std::pair<int, int>, double>::const_iterator it = corner.begin(); it != corner.end(); ++it)
        if (it->second != 0.0) { C.oi.push_back(it->first.first); C.oj.push_back(it->first.second); C.ov.push_back(it->second); }
    return C;
}

// ---------------------------------------------------------------------------
//  The kernels below compute every element's contribution first, in parallel
//  when OpenMP is on and the problem is large (detail::parallel_elements), into
//  one buffer, and then add the buffer into the global object in element order.
//  Each entry is therefore summed in the same order whatever the number of
//  threads: the result is bit-for-bit independent of it, which matters for
//  schemes whose invariants are sensitive to rounding (manual, Section 7.7).
// ---------------------------------------------------------------------------
namespace detail {
/// elem(e, buf + e*stride) for every element (in parallel), then scatter(e, buf + e*stride) in order.
template <class Elem, class Scatter>
inline void by_elements(int ne, int nq, std::size_t stride, Elem &&elem, Scatter &&scatter)
{
    std::vector<double> buf(static_cast<std::size_t>(ne) * stride, 0.0);
    (void) nq;                                               // unused in the serial build
    FEMD_OMP_FOR_IF(parallel_elements(ne, nq))
    for (int e = 0; e < ne; ++e) elem(e, buf.data() + static_cast<std::size_t>(e) * stride);
    for (int e = 0; e < ne; ++e) scatter(e, buf.data() + static_cast<std::size_t>(e) * stride);
}

/// Element matrix  Ke[ki*nj + kj] = sum_q w c (D^a T_ki)(D^b S_kj)  on element e.
inline void element_matrix(const QuadratureCache &QT, const QuadratureCache &QS, const std::vector<double> &cq,
                           int e, int a, int b, double *Ke)
{
    const int ni = QT.nloc(e), nj = QS.nloc(e), nq = QT.nq();
    for (int q = 0; q < nq; ++q)
    {
        const double s = QT.weight(e, q) * cq[static_cast<std::size_t>(e) * nq + q];
        const double *ra = QT.basis_row(e, q, a);
        const double *rb = QS.basis_row(e, q, b);
        for (int ki = 0; ki < ni; ++ki)
        {
            const double sa = s * ra[ki];
            double *row = Ke + static_cast<std::size_t>(ki) * nj;
            for (int kj = 0; kj < nj; ++kj) row[kj] += sa * rb[kj];
        }
    }
}

/// Element vector  fe[k] = sum_q w c (D^a N_k)  on element e.
inline void element_vector(const QuadratureCache &Q, const std::vector<double> &cq, int e, int a, double *fe)
{
    const int nl = Q.nloc(e), nq = Q.nq();
    for (int q = 0; q < nq; ++q)
    {
        const double s = Q.weight(e, q) * cq[static_cast<std::size_t>(e) * nq + q];
        const double *row = Q.basis_row(e, q, a);
        for (int k = 0; k < nl; ++k) fe[k] += s * row[k];
    }
}
} // namespace detail

namespace detail {

/// Whether assemble_matrix may take the repeated-cell path (a switch for the tests).
inline bool &repeated_cells_enabled() { static bool on = true; return on; }
/// How many times assemble_matrix took it (for the tests).
inline long &repeated_cells_count() { static long n = 0; return n; }

/// Element matrix as element_matrix(), with the coefficient at the nodes of the element (cq, nq
/// values) or one constant.
inline void element_matrix_local(const QuadratureCache &Q, const double *cq, double cconst, int e, int a, int b, double *Ke)
{
    const int nl = Q.nloc(e), nq = Q.nq();
    for (int q = 0; q < nq; ++q)
    {
        const double s = Q.weight(e, q) * (cq ? cq[q] : cconst);
        const double *ra = Q.basis_row(e, q, a);
        const double *rb = Q.basis_row(e, q, b);
        for (int ki = 0; ki < nl; ++ki)
        {
            const double sa = s * ra[ki];
            double *row = Ke + static_cast<std::size_t>(ki) * nl;
            for (int kj = 0; kj < nl; ++kj) row[kj] += sa * rb[kj];
        }
    }
}

/**
 * @brief K_ij += integral c (D^a N_i)(D^b N_j) on a cache whose elements share tables, without the
 *        quadrature over the repeated cells.  Returns false, with K untouched, when the structure
 *        does not allow it; the caller then takes the element-by-element path.
 *
 * A run is a stretch of consecutive elements with the same tables, the same coefficient values
 * and local functions numbered with a constant shift from one cell to the next: all its element
 * matrices are one matrix.  A row all of whose elements lie in a run receives, in the
 * element-by-element path, a fixed list of (column offset, value) contributions in a fixed
 * order, the same for every such row of the run.  That list is recorded once, at the middle of
 * the run, and added to each of these rows.  The elements at the ends of a run and outside the
 * runs are scattered one by one, into the other rows only.
 *
 * Every entry of K receives the same numbers in the same order as in the element-by-element
 * path, so the result is the same to the last bit, whatever K held before.
 *
 * @param cq  the coefficient at the nodes, [e*nq + q], or null for the constant cconst
 */
inline bool assemble_matrix_repeated(const QuadratureCache &Q, int a, int b, const double *cq, double cconst, AssembledMatrix &K)
{
    const int ne = Q.nelem(), nq = Q.nq(), n = K.n;
    if (Q.table_slots() >= ne || ne < 2) return false;
    auto same_coeff = [&](int e, int f) {
        if (!cq) return true;
        const double *x = cq + static_cast<std::size_t>(e) * nq, *y = cq + static_cast<std::size_t>(f) * nq;
        for (int q = 0; q < nq; ++q) if (x[q] != y[q]) return false;
        return true;
    };
    auto same_cell = [&](int e, int f) { return Q.table_slot(e) == Q.table_slot(f) && Q.nloc(e) == Q.nloc(f) && same_coeff(e, f); };
    /// the shift of the local numbering from element e - 1 to e, or 0 when it is not one number
    auto shift_of = [&](int e) {
        const int nl = Q.nloc(e), s = Q.dof(e, 0) - Q.dof(e - 1, 0);
        if (s < 1) return 0;
        for (int k = 1; k < nl; ++k) if (Q.dof(e, k) - Q.dof(e - 1, k) != s) return 0;
        return s;
    };
    // ---- the runs: [lo, hi], shift s, half-window W in elements -------------------------------
    struct Run { int lo, hi, s, W; };
    std::vector<Run> runs;
    for (int lo = 0; lo < ne;)
    {
        int hi = lo, s = 0;
        while (hi + 1 < ne && same_cell(hi + 1, lo))
        {
            const int sh = shift_of(hi + 1);
            if (sh == 0 || (s != 0 && sh != s)) break;
            s = sh;
            ++hi;
        }
        if (hi > lo)
        {
            int dmin = Q.dof(lo, 0), dmax = dmin;
            for (int k = 1; k < Q.nloc(lo); ++k) { dmin = std::min(dmin, Q.dof(lo, k)); dmax = std::max(dmax, Q.dof(lo, k)); }
            const int spread = dmax - dmin;
            const int W = spread / s + 2;               // a row of the run meets elements within W of its own
            if (spread <= K.p && hi - lo + 1 >= 4 * W + 4) runs.push_back(Run{lo, hi, s, W});
        }
        lo = hi + 1;
    }
    if (runs.empty()) return false;
    // inner elements of a run, [lo + 2W, hi - 2W], meet only rows whose elements all lie in the run
    std::vector<int> edge, edge_run;                    // the other elements, in order, and their run or -1
    {
        std::size_t r = 0;
        for (int e = 0; e < ne;)
        {
            while (r < runs.size() && runs[r].hi < e) ++r;
            if (r < runs.size() && e >= runs[r].lo)
            {
                const int ilo = runs[r].lo + 2 * runs[r].W, ihi = runs[r].hi - 2 * runs[r].W;
                if (e >= ilo && e <= ihi) { e = ihi + 1; continue; }
                edge.push_back(e); edge_run.push_back(static_cast<int>(r));
            }
            else { edge.push_back(e); edge_run.push_back(-1); }
            ++e;
        }
    }
    // ---- element matrices of the edge elements (each run's first element among them) -------------
    const std::size_t nlm = static_cast<std::size_t>(Q.nloc_max()), stride = nlm * nlm;
    std::vector<double> Ke(edge.size() * stride, 0.0);
    const long nedge = static_cast<long>(edge.size());
    FEMD_OMP_FOR_IF(parallel_elements(static_cast<int>(nedge), nq))
    for (long i = 0; i < nedge; ++i)
        element_matrix_local(Q, cq ? cq + static_cast<std::size_t>(edge[i]) * nq : nullptr, cconst, edge[i], a, b, Ke.data() + static_cast<std::size_t>(i) * stride);
    std::vector<const double *> run_Ke(runs.size(), nullptr);
    for (long i = 0; i < nedge; ++i)
        if (edge_run[i] >= 0 && edge[i] == runs[static_cast<std::size_t>(edge_run[i])].lo) run_Ke[static_cast<std::size_t>(edge_run[i])] = Ke.data() + static_cast<std::size_t>(i) * stride;
    // ---- which rows the edge elements meet: none (-2), those of one run only (its index), mixed (-1)
    std::vector<int> mark(static_cast<std::size_t>(n), -2);
    for (long i = 0; i < nedge; ++i)
        for (int k = 0; k < Q.nloc(edge[i]); ++k)
        {
            int &m = mark[static_cast<std::size_t>(Q.dof(edge[i], k))];
            m = (m == -2 || m == edge_run[i]) ? edge_run[i] : -1;
        }
    // ---- per run and row type: the recorded contributions and the rows that take them ---------------
    struct Rows { int r, row0, s, jlo, jhi; std::size_t first, count; };     // rows row0 + j s, j = jlo..jhi
    std::vector<Rows> rows;
    std::vector<int> off;
    std::vector<double> val;
    for (std::size_t r = 0; r < runs.size(); ++r)
    {
        const Run &R = runs[r];
        const int eref = (R.lo + R.hi) / 2, nl = Q.nloc(eref), I0 = Q.dof(eref, 0);
        for (int rho = 0; rho < R.s; ++rho)
        {
            const int Irow = I0 + rho;
            Rows T{static_cast<int>(r), Irow, R.s, 0, -1, off.size(), 0};
            int wmin = 0, wmax = 0;
            bool any = false;
            for (int e = eref - R.W; e <= eref + R.W; ++e)
                for (int ki = 0; ki < nl; ++ki)
                {
                    if (Q.dof(e, ki) != Irow) continue;
                    if (!any) { wmin = wmax = e - eref; any = true; }
                    wmin = std::min(wmin, e - eref); wmax = std::max(wmax, e - eref);
                    for (int kj = 0; kj < nl; ++kj)
                    {
                        const int d = Q.dof(e, kj) - Irow;
                        if (d < -K.p || d > K.p) return false;
                        off.push_back(d + K.p);
                        val.push_back(run_Ke[r][static_cast<std::size_t>(ki) * nl + kj]);
                    }
                }
            if (!any) continue;
            T.count = off.size() - T.first;
            T.jlo = R.lo - eref - wmin;                 // all its elements eref + j + [wmin, wmax] inside the run
            T.jhi = R.hi - eref - wmax;
            // a row an element of another run or of no run meets is not one of these: it must then
            // lie outside the inner elements, which are not scattered
            for (int j = T.jlo; j <= T.jhi; ++j)
            {
                const int I = Irow + j * R.s;
                if (I < 0 || I >= n) return false;
                const int m = mark[static_cast<std::size_t>(I)];
                if (m == -2 || m == static_cast<int>(r)) continue;
                const int elo = eref + j + wmin, ehi = eref + j + wmax;
                if (ehi >= R.lo + 2 * R.W && elo <= R.hi - 2 * R.W) return false;
            }
            rows.push_back(T);
        }
    }
    // ---- from here on K is written -----------------------------------------------------------------
    const int w = K.w;
    double *const band = K.band.data();
    for (const Rows &T : rows)
    {
        const int *o = off.data() + T.first;
        const double *v = val.data() + T.first;
        const long cnt = static_cast<long>(T.count);
        FEMD_OMP_FOR_IF(T.jhi - T.jlo > FEMD_OMP_THRESHOLD)
        for (int j = T.jlo; j <= T.jhi; ++j)
        {
            const int I = T.row0 + j * T.s;
            int &m = mark[static_cast<std::size_t>(I)];
            if (!(m == -2 || m == T.r)) continue;        // met by other elements: scattered below
            m = -3;                                      // done here
            double *row = band + static_cast<std::size_t>(I) * w;
            for (long t = 0; t < cnt; ++t) row[o[t]] += v[t];
        }
    }
    for (long i = 0; i < nedge; ++i)
    {
        const int e = edge[i], nl = Q.nloc(e);
        const double *Kl = (edge_run[i] >= 0) ? run_Ke[static_cast<std::size_t>(edge_run[i])] : Ke.data() + static_cast<std::size_t>(i) * stride;
        for (int ki = 0; ki < nl; ++ki)
        {
            const int I = Q.dof(e, ki);
            if (mark[static_cast<std::size_t>(I)] == -3) continue;
            for (int kj = 0; kj < nl; ++kj) K.add(I, Q.dof(e, kj), Kl[static_cast<std::size_t>(ki) * nl + kj]);
        }
    }
    return true;
}
} // namespace detail

// ---- rank 0 ----------------------------------------------------------------
inline double assemble_scalar(const QuadratureCache &Q, const Coefficient &c)
{
    std::vector<double> cq = c.at_quad(Q);
    const int nq = Q.nq();
    double s = 0.0;
    detail::by_elements(Q.nelem(), nq, 1,
        [&](int e, double *se) { for (int q = 0; q < nq; ++q) *se += Q.weight(e, q) * cq[static_cast<std::size_t>(e) * nq + q]; },
        [&](int, const double *se) { s += *se; });
    return s;
}

// ---- rank 1 ----------------------------------------------------------------
/// @brief f_i += integral c (D^a N_i).  f must have length V.dim(); accumulates.
inline void assemble_vector(const QuadratureCache &Q, int a, const Coefficient &c, std::vector<double> &f)
{
    if (a > Q.nder()) throw std::invalid_argument("assemble_vector: cache holds fewer derivatives than requested");
    std::vector<double> cq = c.at_quad(Q);
    detail::by_elements(Q.nelem(), Q.nq(), static_cast<std::size_t>(Q.nloc_max()),
        [&](int e, double *fe) { detail::element_vector(Q, cq, e, a, fe); },
        [&](int e, const double *fe) { for (int k = 0; k < Q.nloc(e); ++k) f[Q.dof(e, k)] += fe[k]; });
}

// ---- rank 2 ----------------------------------------------------------------
/// @brief K_ij += integral c (D^a N_i)(D^b N_j), i = test, j = trial.  Accumulates into K.
inline void assemble_matrix(const QuadratureCache &Q, int a, int b, const Coefficient &c, AssembledMatrix &K)
{
    if (a > Q.nder() || b > Q.nder()) throw std::invalid_argument("assemble_matrix: cache holds fewer derivatives than requested");
    if (a != b) K.symmetric = false;
    std::vector<double> cq;
    if (detail::repeated_cells_enabled() && Q.table_slots() < Q.nelem())
    {
        // cells that share their tables and their coefficient values share their element matrix
        if (!c.is_constant()) cq = c.at_quad(Q);
        if (detail::assemble_matrix_repeated(Q, a, b, c.is_constant() ? nullptr : cq.data(), c.is_constant() ? c.constant() : 0.0, K))
        { ++detail::repeated_cells_count(); return; }
    }
    if (cq.empty()) cq = c.at_quad(Q);
    const std::size_t nlm = static_cast<std::size_t>(Q.nloc_max());
    detail::by_elements(Q.nelem(), Q.nq(), nlm * nlm,
        [&](int e, double *Ke) { detail::element_matrix(Q, Q, cq, e, a, b, Ke); },
        [&](int e, const double *Ke) {
            const int nl = Q.nloc(e);
            for (int ki = 0; ki < nl; ++ki)
            {
                const int I = Q.dof(e, ki);
                for (int kj = 0; kj < nl; ++kj) K.add(I, Q.dof(e, kj), Ke[static_cast<std::size_t>(ki) * nl + kj]);
            }
        });
}

/**
 * @brief Right-hand side of the inhomogeneous lift:  f_i -= sum_terms integral c (D^a N_i)(D^b u_g),
 *        with u_g given at the quadrature nodes and its derivatives (ug_der[b]).
 *        One rank-1 call per term (design doc 5.6).  Accumulates into f.
 */
inline void assemble_lift_rhs(const QuadratureCache &Q, int a, int b, const Coefficient &c,
                              const std::vector<std::vector<double>> &ug_der, std::vector<double> &f)
{
    std::vector<double> cq = c.at_quad(Q);
    const std::vector<double> &ug = ug_der.at(b);
    for (std::size_t i = 0; i < cq.size(); ++i) cq[i] *= -ug[i];
    assemble_vector(Q, a, Coefficient(cq), f);
}

} // namespace femd

#endif // FEMD_FORMS_ASSEMBLY_HPP
