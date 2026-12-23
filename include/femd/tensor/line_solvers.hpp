//
//  line_solvers.hpp  --  the 1D pieces of the exact solvers of a Kronecker operator (EXPERIMENTAL)
//
//      A = sum_t c_t  Ax_t (x) Ay_t
//
//  An exact solve REDUCES one direction or both:
//
//    * a direction with at most two different symmetric matrices, one of them positive definite, has
//      V with  V^T R V = I,  V^T B V = diag(lambda)  (LineReduction).  V comes from real transforms when
//      the space allows it (LineDiagonalization, tensor_space.hpp), or from a dense generalized
//      eigenproblem for any mesh and end conditions (DenseDiagonalization, here);
//    * the other direction may then stay as it is: for each mode m the banded matrix
//      sum_t c_t phi_t(m) A_t  is factored once (BandedModes, here).  It may be nonsymmetric and may
//      have any number of different matrices.
//
//  Also here: the description of a spline space with reflection end conditions (reflection_blocks),
//  whose matrices lie in a trigonometric algebra after a change of the few functions next to each end.
//
#ifndef FEMD_TENSOR_LINE_SOLVERS_HPP
#define FEMD_TENSOR_LINE_SOLVERS_HPP

#include "femd/forms/assembly.hpp"
#include "femd/util/omp.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace femd {
namespace detail {

// ---------------------------------------------------------------------------------------------
/// V with V^T R V = I and V^T B V = diag(lambda) for the matrices of one direction.
class LineReduction {
public:
    virtual ~LineReduction() = default;
    virtual int size() const = 0;
    /// @brief False when the reference matrix is not positive definite (then nothing else is valid).
    virtual bool positive() const = 0;
    /// @brief The smallest Cholesky pivot of the reference matrix, relative to its largest diagonal entry.
    virtual double min_pivot() const = 0;
    /// @brief lambda in the order of the transformed coefficients (all ones without a second matrix).
    virtual const std::vector<double> &eigenvalues() const = 0;
    virtual int work_size() const = 0;
    /// @brief x <- V^T x, in place.  work: work_size() doubles.
    virtual void forward(double *x, double *work) const = 0;
    /// @brief x <- V x, in place.
    virtual void backward(double *x, double *work) const = 0;
    virtual const char *name() const = 0;

    /// @brief Every row of Z (nrows x n, row-major): z <- V^T z (fwd) or V z.
    virtual void rows(double *Z, int nrows, bool fwd) const
    {
        const int n = size();
        FEMD_OMP_PARALLEL_IF(static_cast<std::size_t>(nrows) * n > FEMD_OMP_THRESHOLD)
        {
        std::vector<double> work(static_cast<std::size_t>(work_size()));
        FEMD_OMP_FOR
        for (int i = 0; i < nrows; ++i)
        {
            if (fwd) forward(Z + static_cast<std::size_t>(i) * n, work.data());
            else     backward(Z + static_cast<std::size_t>(i) * n, work.data());
        }
        }
    }
    /// @brief Every column of Z (n x ncols, row-major): z <- V^T z (fwd) or V z.
    virtual void cols(double *Z, int ncols, bool fwd) const
    {
        const int n = size();
        FEMD_OMP_PARALLEL_IF(static_cast<std::size_t>(ncols) * n > FEMD_OMP_THRESHOLD)
        {
        std::vector<double> work(static_cast<std::size_t>(work_size())), col(static_cast<std::size_t>(n));
        FEMD_OMP_FOR
        for (int j = 0; j < ncols; ++j)
        {
            for (int i = 0; i < n; ++i) col[i] = Z[static_cast<std::size_t>(i) * ncols + j];
            if (fwd) forward(col.data(), work.data());
            else     backward(col.data(), work.data());
            for (int i = 0; i < n; ++i) Z[static_cast<std::size_t>(i) * ncols + j] = col[i];
        }
        }
    }
};

// ---------------------------------------------------------------------------------------------
/// C (m x n) = A (m x k) B (k x n), all row-major.  Blocked over k so that a slab of B stays in cache.
inline void dense_multiply(const double *A, const double *B, double *C, int m, int k, int n)
{
    std::fill(C, C + static_cast<std::size_t>(m) * n, 0.0);
    const int block = std::max(8, std::min(k, static_cast<int>(131072 / std::max(1, n))));      // about 1 MB of B
    const bool par = static_cast<std::size_t>(m) * k * n > 4 * FEMD_OMP_THRESHOLD;
    (void) par;
    for (int k0 = 0; k0 < k; k0 += block)
    {
        const int k1 = std::min(k, k0 + block);
        FEMD_OMP_FOR_IF(par)
        for (int i = 0; i < m; ++i)
        {
            const double *a = A + static_cast<std::size_t>(i) * k;
            double *c = C + static_cast<std::size_t>(i) * n;
            int l = k0;
            for (; l + 3 < k1; l += 4)
            {
                const double a0 = a[l], a1 = a[l + 1], a2 = a[l + 2], a3 = a[l + 3];
                const double *b0 = B + static_cast<std::size_t>(l) * n, *b1 = b0 + n, *b2 = b1 + n, *b3 = b2 + n;
                for (int j = 0; j < n; ++j) c[j] += a0 * b0[j] + a1 * b1[j] + a2 * b2[j] + a3 * b3[j];
            }
            for (; l < k1; ++l)
            {
                const double a0 = a[l];
                const double *b0 = B + static_cast<std::size_t>(l) * n;
                for (int j = 0; j < n; ++j) c[j] += a0 * b0[j];
            }
        }
    }
}

/// The dense form of a 1D assembled matrix (band and corner entries), row-major, symmetrized.
inline std::vector<double> dense_symmetric(const AssembledMatrix &A)
{
    const int n = A.n;
    std::vector<double> D(static_cast<std::size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int j = std::max(0, i - A.p); j <= std::min(n - 1, i + A.p); ++j)
            D[static_cast<std::size_t>(i) * n + j] += A.band[static_cast<std::size_t>(i) * A.w + (j - i + A.p)];
    for (std::size_t k = 0; k < A.ov.size(); ++k) D[static_cast<std::size_t>(A.oi[k]) * n + A.oj[k]] += A.ov[k];
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
        {
            const double v = 0.5 * (D[static_cast<std::size_t>(i) * n + j] + D[static_cast<std::size_t>(j) * n + i]);
            D[static_cast<std::size_t>(i) * n + j] = D[static_cast<std::size_t>(j) * n + i] = v;
        }
    return D;
}

/// max |A - A^T| / max |A| of a 1D assembled matrix.
inline double asymmetry(const AssembledMatrix &A)
{
    double scale = 0.0, asym = 0.0;
    for (int i = 0; i < A.n; ++i)
        for (int j = std::max(0, i - A.p); j <= std::min(A.n - 1, i + A.p); ++j)
        {
            const double a = A.band[static_cast<std::size_t>(i) * A.w + (j - i + A.p)], b = A.band[static_cast<std::size_t>(j) * A.w + (i - j + A.p)];
            scale = std::max(scale, std::abs(a));
            asym = std::max(asym, std::abs(a - b));
        }
    for (std::size_t k = 0; k < A.ov.size(); ++k)                  // a corner entry may be stored in several pieces
    {
        const double a = A.at(A.oi[k], A.oj[k]), b = A.at(A.oj[k], A.oi[k]);
        scale = std::max(scale, std::abs(a));
        asym = std::max(asym, std::abs(a - b));
    }
    return scale > 0.0 ? asym / scale : 0.0;
}

/**
 * @brief Eigenvalues d and orthonormal eigenvectors of a dense symmetric matrix, by Householder
 *        tridiagonalization and the implicit QL method (the EISPACK routines tred2 and tql2).
 * @param S  n x n.  In: the matrix (only its symmetric content is used).  Out: eigenvector j is the
 *           contiguous run S[j n .. j n + n - 1].
 */
inline void symmetric_eig(std::vector<double> &S, int n, std::vector<double> &d)
{
    d.assign(static_cast<std::size_t>(n), 0.0);
    if (n == 0) return;
    std::vector<double> e(static_cast<std::size_t>(n), 0.0);
    auto V = [&](int i, int j) -> double & { return S[static_cast<std::size_t>(j) * n + i]; };      // column j is contiguous
    for (int j = 0; j < n; ++j) d[j] = V(n - 1, j);
    for (int i = n - 1; i > 0; --i)                                            // ---- tred2: reduction
    {
        double scale = 0.0, h = 0.0;
        for (int k = 0; k < i; ++k) scale += std::abs(d[k]);
        if (scale == 0.0)
        {
            e[i] = d[i - 1];
            for (int j = 0; j < i; ++j) { d[j] = V(i - 1, j); V(i, j) = 0.0; V(j, i) = 0.0; }
        }
        else
        {
            for (int k = 0; k < i; ++k) { d[k] /= scale; h += d[k] * d[k]; }
            double f = d[i - 1], g = std::sqrt(h);
            if (f > 0.0) g = -g;
            e[i] = scale * g;
            h -= f * g;
            d[i - 1] = f - g;
            for (int j = 0; j < i; ++j) e[j] = 0.0;
            for (int j = 0; j < i; ++j)
            {
                f = d[j];
                V(j, i) = f;
                g = e[j] + V(j, j) * f;
                const double *vj = &V(0, j);
                for (int k = j + 1; k <= i - 1; ++k) { g += vj[k] * d[k]; e[k] += vj[k] * f; }
                e[j] = g;
            }
            f = 0.0;
            for (int j = 0; j < i; ++j) { e[j] /= h; f += e[j] * d[j]; }
            const double hh = f / (h + h);
            for (int j = 0; j < i; ++j) e[j] -= hh * d[j];
            for (int j = 0; j < i; ++j)
            {
                f = d[j]; g = e[j];
                double *vj = &V(0, j);
                for (int k = j; k <= i - 1; ++k) vj[k] -= f * e[k] + g * d[k];
                d[j] = V(i - 1, j);
                V(i, j) = 0.0;
            }
        }
        d[i] = h;
    }
    for (int i = 0; i < n - 1; ++i)                                            // ---- tred2: accumulation
    {
        V(n - 1, i) = V(i, i);
        V(i, i) = 1.0;
        const double h = d[i + 1];
        if (h != 0.0)
        {
            const double *vi = &V(0, i + 1);
            for (int k = 0; k <= i; ++k) d[k] = vi[k] / h;
            for (int j = 0; j <= i; ++j)
            {
                double g = 0.0;
                double *vj = &V(0, j);
                for (int k = 0; k <= i; ++k) g += vi[k] * vj[k];
                for (int k = 0; k <= i; ++k) vj[k] -= g * d[k];
            }
        }
        for (int k = 0; k <= i; ++k) V(k, i + 1) = 0.0;
    }
    for (int j = 0; j < n; ++j) { d[j] = V(n - 1, j); V(n - 1, j) = 0.0; }
    V(n - 1, n - 1) = 1.0;
    e[0] = 0.0;
    for (int i = 1; i < n; ++i) e[i - 1] = e[i];                               // ---- tql2
    e[n - 1] = 0.0;
    double f = 0.0, tst1 = 0.0;
    const double eps = std::numeric_limits<double>::epsilon();
    for (int l = 0; l < n; ++l)
    {
        tst1 = std::max(tst1, std::abs(d[l]) + std::abs(e[l]));
        int m = l;
        while (m < n - 1 && std::abs(e[m]) > eps * tst1) ++m;
        if (m > l)
        {
            int iter = 0;
            do
            {
                if (++iter > 200) throw std::runtime_error("symmetric_eig: the QL iteration did not converge");
                double g = d[l];
                double p = (d[l + 1] - g) / (2.0 * e[l]);
                double r = std::hypot(p, 1.0);
                if (p < 0.0) r = -r;
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                const double dl1 = d[l + 1];
                double h = g - d[l];
                for (int i = l + 2; i < n; ++i) d[i] -= h;
                f += h;
                p = d[m];
                double c = 1.0, c2 = c, c3 = c, s = 0.0, s2 = 0.0;
                const double el1 = e[l + 1];
                for (int i = m - 1; i >= l; --i)
                {
                    c3 = c2; c2 = c; s2 = s;
                    g = c * e[i];
                    h = c * p;
                    r = std::hypot(p, e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    double *v0 = &V(0, i), *v1 = &V(0, i + 1);
                    for (int k = 0; k < n; ++k)
                    {
                        const double t = v1[k];
                        v1[k] = s * v0[k] + c * t;
                        v0[k] = c * v0[k] - s * t;
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
            } while (std::abs(e[l]) > eps * tst1);
        }
        d[l] += f;
        e[l] = 0.0;
    }
}

// ---------------------------------------------------------------------------------------------
/**
 * @brief The reduction of one direction by a dense generalized eigenproblem:  B v = lambda R v.
 *
 * R = L L^T (Cholesky within the band), S = L^{-1} B L^{-T} = Q diag(lambda) Q^T, V = L^{-T} Q.
 * Any mesh, any end conditions, any degree.  O(n^3) once, and a dense product per application.
 */
class DenseDiagonalization : public LineReduction {
public:
    /// @param B          the second matrix, or null
    /// @param test_only  stop after the Cholesky factorization of R: positive() and min_pivot() only
    DenseDiagonalization(const AssembledMatrix &R, const AssembledMatrix *B, bool test_only = false) : n_(R.n)
    {
        const std::size_t nn = static_cast<std::size_t>(n_) * n_;
        std::vector<double> L = dense_symmetric(R);
        const int bw = R.ov.empty() ? R.p : n_ - 1;                           // the bandwidth of the Cholesky factor
        auto l = [&](int i, int j) -> double & { return L[static_cast<std::size_t>(i) * n_ + j]; };
        double dscale = 0.0;
        for (int i = 0; i < n_; ++i) dscale = std::max(dscale, std::abs(l(i, i)));
        for (int j = 0; j < n_ && positive_; ++j)                              // lower triangle in place
        {
            double d = l(j, j);
            for (int k = std::max(0, j - bw); k < j; ++k) d -= l(j, k) * l(j, k);
            if (!(d > 1e-10 * dscale)) { positive_ = false; break; }
            min_pivot_ = std::min(min_pivot_, d / dscale);
            l(j, j) = std::sqrt(d);
            for (int i = j + 1; i <= std::min(n_ - 1, j + bw); ++i)
            {
                double v = l(i, j);
                for (int k = std::max(0, i - bw); k < j; ++k) v -= l(i, k) * l(j, k);
                l(i, j) = v / l(j, j);
            }
        }
        if (!positive_ || test_only) return;
        lam_.assign(static_cast<std::size_t>(n_), 1.0);
        Vt_.assign(nn, 0.0);                                                   // row m of Vt: eigenvector m
        if (B)
        {
            std::vector<double> S = dense_symmetric(*B);
            // S <- L^{-1} S (rows by forward substitution), then S <- S L^{-T} (the same on the columns, by symmetry of the roles)
            for (int pass = 0; pass < 2; ++pass)
            {
                FEMD_OMP_FOR_IF(nn > FEMD_OMP_THRESHOLD)
                for (int c = 0; c < n_; ++c)                                   // column c of S, or row c in the second pass
                {
                    auto s = [&](int i) -> double & { return pass == 0 ? S[static_cast<std::size_t>(i) * n_ + c] : S[static_cast<std::size_t>(c) * n_ + i]; };
                    for (int i = 0; i < n_; ++i)
                    {
                        double v = s(i);
                        for (int k = std::max(0, i - bw); k < i; ++k) v -= l(i, k) * s(k);
                        s(i) = v / l(i, i);
                    }
                }
            }
            for (int i = 0; i < n_; ++i)
                for (int j = i + 1; j < n_; ++j)
                {
                    const double v = 0.5 * (S[static_cast<std::size_t>(i) * n_ + j] + S[static_cast<std::size_t>(j) * n_ + i]);
                    S[static_cast<std::size_t>(i) * n_ + j] = S[static_cast<std::size_t>(j) * n_ + i] = v;
                }
            symmetric_eig(S, n_, lam_);
            Vt_.swap(S);
        }
        else
            for (int i = 0; i < n_; ++i) Vt_[static_cast<std::size_t>(i) * n_ + i] = 1.0;
        FEMD_OMP_FOR_IF(nn > FEMD_OMP_THRESHOLD)
        for (int m = 0; m < n_; ++m)                                           // v_m <- L^{-T} q_m (back substitution)
        {
            double *v = Vt_.data() + static_cast<std::size_t>(m) * n_;
            for (int i = n_ - 1; i >= 0; --i)
            {
                double s = v[i];
                for (int k = i + 1; k <= std::min(n_ - 1, i + bw); ++k) s -= l(k, i) * v[k];
                v[i] = s / l(i, i);
            }
        }
        V_.resize(nn);
        for (int i = 0; i < n_; ++i)
            for (int m = 0; m < n_; ++m) V_[static_cast<std::size_t>(i) * n_ + m] = Vt_[static_cast<std::size_t>(m) * n_ + i];
    }

    int size() const override { return n_; }
    bool positive() const override { return positive_; }
    double min_pivot() const override { return min_pivot_; }
    const std::vector<double> &eigenvalues() const override { return lam_; }
    int work_size() const override { return n_; }
    const char *name() const override { return "dense"; }

    void forward(double *x, double *work) const override { apply(Vt_, x, work); }
    void backward(double *x, double *work) const override { apply(V_, x, work); }

    /// Z (nrows x n): rows <- rows V (fwd: each row z becomes V^T z) or rows V^T.
    void rows(double *Z, int nrows, bool fwd) const override
    {
        std::vector<double> T(static_cast<std::size_t>(nrows) * n_);
        dense_multiply(Z, (fwd ? V_ : Vt_).data(), T.data(), nrows, n_, n_);
        std::copy(T.begin(), T.end(), Z);
    }
    /// Z (n x ncols): Z <- V^T Z (fwd) or V Z.
    void cols(double *Z, int ncols, bool fwd) const override
    {
        std::vector<double> T(static_cast<std::size_t>(n_) * ncols);
        dense_multiply((fwd ? Vt_ : V_).data(), Z, T.data(), n_, n_, ncols);
        std::copy(T.begin(), T.end(), Z);
    }

private:
    int n_;
    bool positive_ = true;
    double min_pivot_ = 1.0;
    std::vector<double> V_, Vt_, lam_;

    void apply(const std::vector<double> &M, double *x, double *work) const
    {
        for (int i = 0; i < n_; ++i)
        {
            const double *row = M.data() + static_cast<std::size_t>(i) * n_;
            double s = 0.0;
            for (int j = 0; j < n_; ++j) s += row[j] * x[j];
            work[i] = s;
        }
        std::copy(work, work + n_, x);
    }
};

// ---------------------------------------------------------------------------------------------
/**
 * @brief The banded matrices H_m = sum_t w_t(m) A_t of one direction, one for each mode m of the other
 *        direction, factored once: Cholesky when all of them are symmetric positive definite, else
 *        LU with partial pivoting.
 *
 * A matrix whose last pivot is at rounding level is singular (the constants of a Neumann problem):
 * its solve sets the last unknown to zero, which solves a consistent system.
 */
class BandedModes {
public:
    /// @param mats     the matrices A_t (no periodic corners)
    /// @param weights  weights[t * nmodes + m] = w_t(m)
    BandedModes(const std::vector<const AssembledMatrix *> &mats, const std::vector<double> &weights, int nmodes)
        : n_(mats.at(0)->n), nmodes_(nmodes)
    {
        bool symmetric = true;
        for (const AssembledMatrix *A : mats)
        {
            if (!A->ov.empty()) throw std::invalid_argument("KroneckerSolver: banded solves cannot take a direction with periodic corner entries");
            p_ = std::max(p_, A->p);
            symmetric = symmetric && asymmetry(*A) <= 1e-12;
        }
        const std::size_t nt = mats.size();
        auto build = [&](int m, double *H, int width, bool lower) {            // H(i, j) at H[i * width + (j - i + p)]
            std::fill(H, H + static_cast<std::size_t>(n_) * width, 0.0);
            for (std::size_t t = 0; t < nt; ++t)
            {
                const double w = weights[t * nmodes_ + m];
                if (w == 0.0) continue;
                const AssembledMatrix &A = *mats[t];
                for (int i = 0; i < n_; ++i)
                    for (int j = std::max(0, i - A.p); j <= std::min(n_ - 1, i + A.p); ++j)
                        if (!lower || j <= i)
                            H[static_cast<std::size_t>(i) * width + (j - i + p_)] += w * A.band[static_cast<std::size_t>(i) * A.w + (j - i + A.p)];
            }
        };
        if (symmetric)
        {
            cholesky_ = true;
            const int width = p_ + 1;                                          // L(i, j) at [i * width + p - (i - j)], j <= i
            chol_.resize(static_cast<std::size_t>(nmodes_) * n_ * width);
            int failed = 0;
            FEMD_OMP_FOR_IF(chol_.size() > FEMD_OMP_THRESHOLD)
            for (int m = 0; m < nmodes_; ++m)
            {
                double *L = chol_.data() + static_cast<std::size_t>(m) * n_ * width;
                build(m, L, width, true);
                auto l = [&](int i, int j) -> double & { return L[static_cast<std::size_t>(i) * width + (p_ - (i - j))]; };
                double dscale = 0.0;
                for (int i = 0; i < n_; ++i) dscale = std::max(dscale, std::abs(l(i, i)));
                bool ok = true;
                for (int j = 0; j < n_ && ok; ++j)
                {
                    double d = l(j, j);
                    for (int k = std::max(0, j - p_); k < j; ++k) d -= l(j, k) * l(j, k);
                    if (!(d > 1e-11 * dscale)) { ok = false; break; }
                    l(j, j) = std::sqrt(d);
                    for (int i = j + 1; i <= std::min(n_ - 1, j + p_); ++i)
                    {
                        double v = l(i, j);
                        for (int k = std::max(0, i - p_); k < j; ++k) v -= l(i, k) * l(j, k);
                        l(i, j) = v / l(j, j);
                    }
                }
                if (!ok)
                {
                    FEMD_PRAGMA_CRITICAL
                    ++failed;
                }
            }
            if (failed == 0) return;
            cholesky_ = false;
            chol_.clear(); chol_.shrink_to_fit();
        }
        // ---- LU with partial pivoting: U has the upper bandwidth 2p ----------------------------------
        const int width = 3 * p_ + 1;                                          // (i, j) at [i * width + (j - i + p)], j - i in [-p, 2p]
        lu_.resize(static_cast<std::size_t>(nmodes_) * n_ * width);
        piv_.resize(static_cast<std::size_t>(nmodes_) * n_);
        singular_.assign(static_cast<std::size_t>(nmodes_), 0);
        int broken = 0;
        FEMD_OMP_FOR_IF(lu_.size() > FEMD_OMP_THRESHOLD)
        for (int m = 0; m < nmodes_; ++m)
        {
            double *H = lu_.data() + static_cast<std::size_t>(m) * n_ * width;
            int *piv = piv_.data() + static_cast<std::size_t>(m) * n_;
            build(m, H, width, false);
            auto a = [&](int i, int j) -> double & { return H[static_cast<std::size_t>(i) * width + (j - i + p_)]; };
            double pmax = 0.0;
            bool bad = false;
            for (int k = 0; k < n_; ++k)
            {
                int r = k;
                for (int i = k + 1; i <= std::min(n_ - 1, k + p_); ++i) if (std::abs(a(i, k)) > std::abs(a(r, k))) r = i;
                piv[k] = r;
                const int jhi = std::min(n_ - 1, k + 2 * p_);
                if (r != k) for (int j = k; j <= jhi; ++j) std::swap(a(k, j), a(r, j));
                const double d = a(k, k);
                if (k < n_ - 1)
                {
                    if (d == 0.0) { bad = true; break; }
                    pmax = std::max(pmax, std::abs(d));
                    for (int i = k + 1; i <= std::min(n_ - 1, k + p_); ++i)
                    {
                        const double f = a(i, k) / d;
                        a(i, k) = f;
                        if (f != 0.0) for (int j = k + 1; j <= jhi; ++j) a(i, j) -= f * a(k, j);
                    }
                }
                else if (!(std::abs(d) > 1e-11 * std::max(pmax, std::abs(d))) || d == 0.0) singular_[m] = 1;
            }
            if (bad)
            {
                FEMD_PRAGMA_CRITICAL
                ++broken;
            }
        }
        if (broken > 0) throw std::invalid_argument("KroneckerSolver: a banded matrix of the exact solver is singular before its last pivot");
    }

    int size() const { return n_; }
    int modes() const { return nmodes_; }
    bool cholesky() const { return cholesky_; }
    /// @brief The modes whose matrix is singular.
    std::vector<int> singular_modes() const
    {
        std::vector<int> out;
        for (std::size_t m = 0; m < singular_.size(); ++m) if (singular_[m]) out.push_back(static_cast<int>(m));
        return out;
    }

    /// @brief x <- H_m^{-1} x, the unknowns x[0], x[stride], ...
    void solve(int m, double *x, std::ptrdiff_t stride) const
    {
        auto X = [&](int i) -> double & { return x[static_cast<std::ptrdiff_t>(i) * stride]; };
        if (cholesky_)
        {
            const int width = p_ + 1;
            const double *L = chol_.data() + static_cast<std::size_t>(m) * n_ * width;
            auto l = [&](int i, int j) { return L[static_cast<std::size_t>(i) * width + (p_ - (i - j))]; };
            for (int i = 0; i < n_; ++i)
            {
                double v = X(i);
                for (int k = std::max(0, i - p_); k < i; ++k) v -= l(i, k) * X(k);
                X(i) = v / l(i, i);
            }
            for (int i = n_ - 1; i >= 0; --i)
            {
                double v = X(i);
                for (int k = i + 1; k <= std::min(n_ - 1, i + p_); ++k) v -= l(k, i) * X(k);
                X(i) = v / l(i, i);
            }
            return;
        }
        const int width = 3 * p_ + 1;
        const double *H = lu_.data() + static_cast<std::size_t>(m) * n_ * width;
        const int *piv = piv_.data() + static_cast<std::size_t>(m) * n_;
        auto a = [&](int i, int j) { return H[static_cast<std::size_t>(i) * width + (j - i + p_)]; };
        for (int k = 0; k < n_ - 1; ++k)
        {
            if (piv[k] != k) std::swap(X(k), X(piv[k]));
            const double v = X(k);
            if (v != 0.0) for (int i = k + 1; i <= std::min(n_ - 1, k + p_); ++i) X(i) -= a(i, k) * v;
        }
        for (int i = n_ - 1; i >= 0; --i)
        {
            if (i == n_ - 1 && singular_[m]) { X(i) = 0.0; continue; }
            double v = X(i);
            for (int j = i + 1; j <= std::min(n_ - 1, i + 2 * p_); ++j) v -= a(i, j) * X(j);
            X(i) = v / a(i, i);
        }
    }

private:
    int n_, nmodes_, p_ = 0;
    bool cholesky_ = false;
    std::vector<double> chol_, lu_;
    std::vector<int> piv_;
    std::vector<char> singular_;
};

// ---------------------------------------------------------------------------------------------
/// The least-squares solution X (n x k) of P X = B, P m x n of full column rank (m >= n), all row-major,
/// by Householder reflections.  P and B are destroyed.  Returns max |P X - B|.
inline double small_least_squares(std::vector<double> &P, std::vector<double> &B, int m, int n, int k, std::vector<double> &X)
{
    auto p = [&](int i, int j) -> double & { return P[static_cast<std::size_t>(i) * n + j]; };
    auto b = [&](int i, int j) -> double & { return B[static_cast<std::size_t>(i) * k + j]; };
    for (int c = 0; c < n; ++c)
    {
        double norm = 0.0;
        for (int i = c; i < m; ++i) norm += p(i, c) * p(i, c);
        norm = std::sqrt(norm);
        if (norm == 0.0) throw std::invalid_argument("small_least_squares: rank deficient");
        const double alpha = p(c, c) > 0.0 ? -norm : norm;
        std::vector<double> v(static_cast<std::size_t>(m - c));
        for (int i = c; i < m; ++i) v[i - c] = p(i, c);
        v[0] -= alpha;
        double vv = 0.0;
        for (double t : v) vv += t * t;
        if (vv > 0.0)
        {
            for (int j = c; j < n; ++j)
            {
                double s = 0.0;
                for (int i = c; i < m; ++i) s += v[i - c] * p(i, j);
                s *= 2.0 / vv;
                for (int i = c; i < m; ++i) p(i, j) -= s * v[i - c];
            }
            for (int j = 0; j < k; ++j)
            {
                double s = 0.0;
                for (int i = c; i < m; ++i) s += v[i - c] * b(i, j);
                s *= 2.0 / vv;
                for (int i = c; i < m; ++i) b(i, j) -= s * v[i - c];
            }
        }
    }
    X.assign(static_cast<std::size_t>(n) * k, 0.0);
    for (int j = 0; j < k; ++j)
        for (int i = n - 1; i >= 0; --i)
        {
            double s = b(i, j);
            for (int l = i + 1; l < n; ++l) s -= p(i, l) * X[static_cast<std::size_t>(l) * k + j];
            X[static_cast<std::size_t>(i) * k + j] = s / p(i, i);
        }
    double res = 0.0;
    for (int i = n; i < m; ++i)
        for (int j = 0; j < k; ++j) res = std::max(res, std::abs(b(i, j)));
    return res;
}

/// The cardinal B-spline of degree p centered at zero (knots at the integers for odd p, at the half
/// integers for even p), at t.
inline double cardinal_bspline(int p, double t)
{
    const double u = t + 0.5 * (p + 1);
    if (!(u > 0.0 && u < p + 1)) return 0.0;
    std::vector<double> N(static_cast<std::size_t>(p) + 1, 0.0);
    const int k0 = std::min(p, static_cast<int>(std::floor(u)));
    N[k0] = 1.0;
    for (int d = 1; d <= p; ++d)
        for (int k = 0; k + d <= p; ++k)
            N[k] = (u - k) / d * N[k] + (k + d + 1 - u) / d * N[k + 1];
    return N[0];
}

/// Invert a small dense matrix (n x n, row-major) by Gauss-Jordan with partial pivoting.
inline std::vector<double> block_inverse(std::vector<double> A, int n)
{
    std::vector<double> I(static_cast<std::size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) I[static_cast<std::size_t>(i) * n + i] = 1.0;
    for (int c = 0; c < n; ++c)
    {
        int r = c;
        for (int i = c + 1; i < n; ++i) if (std::abs(A[static_cast<std::size_t>(i) * n + c]) > std::abs(A[static_cast<std::size_t>(r) * n + c])) r = i;
        if (A[static_cast<std::size_t>(r) * n + c] == 0.0) throw std::invalid_argument("block_inverse: singular");
        if (r != c)
            for (int j = 0; j < n; ++j)
            {
                std::swap(A[static_cast<std::size_t>(c) * n + j], A[static_cast<std::size_t>(r) * n + j]);
                std::swap(I[static_cast<std::size_t>(c) * n + j], I[static_cast<std::size_t>(r) * n + j]);
            }
        const double d = A[static_cast<std::size_t>(c) * n + c];
        for (int j = 0; j < n; ++j) { A[static_cast<std::size_t>(c) * n + j] /= d; I[static_cast<std::size_t>(c) * n + j] /= d; }
        for (int i = 0; i < n; ++i)
        {
            if (i == c) continue;
            const double f = A[static_cast<std::size_t>(i) * n + c];
            if (f == 0.0) continue;
            for (int j = 0; j < n; ++j)
            {
                A[static_cast<std::size_t>(i) * n + j] -= f * A[static_cast<std::size_t>(c) * n + j];
                I[static_cast<std::size_t>(i) * n + j] -= f * I[static_cast<std::size_t>(c) * n + j];
            }
        }
    }
    return I;
}

} // namespace detail
} // namespace femd

#endif // FEMD_TENSOR_LINE_SOLVERS_HPP
