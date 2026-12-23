//
//  tensor_space.hpp  --  tensor products of two 1D spaces on a rectangle (EXPERIMENTAL).
//
//  W = Vx (x) Vy with basis functions phi_i(x) psi_j(y), i < nx = dim Vx, j < ny = dim Vy.  The
//  boundary conditions are those built into the two 1D spaces, so each side of the rectangle has
//  the condition of its direction.  A coefficient array is U[i * ny + j] (x-major, row i is a
//  line of constant i), and so is every array of unknowns here.
//
//  Nothing two-dimensional is ever tabulated.  All work is done direction by direction:
//
//    * TensorSpace: the two quadrature caches; values of a function and of its derivatives at
//      the tensor quadrature points (values), the load vector of point values against the basis
//      or its derivatives (load), and values on a tensor grid of points (evaluate).  Each is two
//      1D passes (sum factorization).  With these any nonlinear term is formed at the quadrature
//      points by the caller.
//    * KroneckerOperator: A = sum_t c_t Ax_t (x) Ay_t from 1D matrices, applied as
//      A u = sum_t c_t Ax_t U Ay_t^T.  Mass is Mx (x) My, stiffness Kx (x) My + Mx (x) Ky.
//    * KroneckerSolver: for one term the exact solve by 1D solves in each direction; for several
//      terms conjugate gradients preconditioned by the same operator with each 1D matrix replaced
//      by the closest matrix of a trigonometric algebra (DST-I for a direction with a Dirichlet
//      end, DCT-II otherwise), which two-dimensional transforms invert exactly.  On uniform meshes
//      the number of iterations does not depend on the mesh, for splines (cubic: about 22 with
//      Dirichlet sides) and for Lagrange elements of any degree (quadratic: about 17).
//
//  Quadrature arrays are F[gx * nqy + gy] with gx = ex * nq + qx over the x points in order.
//  Row loops run in parallel; every output row is written by one thread, in a fixed order.
//
#ifndef FEMD_TENSOR_TENSOR_SPACE_HPP
#define FEMD_TENSOR_TENSOR_SPACE_HPP

#include "femd/fe/function_space.hpp"
#include "femd/fe/quadrature_cache.hpp"
#include "femd/fft/trig.hpp"
#include "femd/forms/assembly.hpp"
#include "femd/krylov/adapters.hpp"
#include "femd/krylov/cg.hpp"
#include "femd/solve/linear_solver.hpp"
#include "femd/tensor/line_solvers.hpp"
#include "femd/util/omp.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace femd {

/// The trigonometric algebra of one direction for the transform preconditioner: Sine for Dirichlet
/// conditions at both ends, Cosine for two free ends, SineCosine for Dirichlet left and free right,
/// CosineSine for free left and Dirichlet right, Fourier for a periodic direction.
enum class TrigAlgebra { Sine = 0, Cosine = 1, SineCosine = 2, CosineSine = 3, Fourier = 4 };

/// One direction as the transform reduction of KroneckerSolver needs it: `degree` unknowns per cell
/// (Lagrange elements of that degree, or 1 for splines) on `ncells` equal cells, with ends = 1
/// Dirichlet (odd reflection) at both ends, 2 free (even reflection) at both ends, 3 Dirichlet left and
/// free right, 4 free left and Dirichlet right, 5 periodic.  ends = 0: the direction has no such
/// description.
///
/// Splines with reflection end conditions: `centered` is set for an even degree (one unknown per cell,
/// at its middle), and `left`, `right` hold the change of basis next to each end, square and row-major:
/// the coefficients in the reflected cardinal B-splines are E times the coefficients of the space, for
/// the first (last) unknowns.  Empty: no change.
struct KroneckerLine {
    int ncells = 0, degree = 0, ends = 0, centered = 0;
    std::vector<double> left, right;
    KroneckerLine() = default;
    KroneckerLine(int cells, int per_cell, int ends_, int centered_ = 0) : ncells(cells), degree(per_cell), ends(ends_), centered(centered_) {}
};

namespace detail {

/// One direction of a tensor space: the cache, and for each unknown the quadrature points and
/// local functions that reach it.
struct TensorAxis {
    const FunctionSpace *V = nullptr;
    std::unique_ptr<QuadratureCache> Q;
    int n = 0, nq = 0, npts = 0;                  // unknowns, points per cell, points in all
    std::vector<int> start, pt, loc;              // unknown i: entries start[i]..start[i+1] of (point, local index)

    TensorAxis(const FunctionSpace &Vin, int nqin, int nder) : V(&Vin), Q(new QuadratureCache(Vin, nqin, nder))
    {
        n = Vin.dim();
        nq = Q->nq();
        npts = Q->nelem() * nq;
        start.assign(static_cast<std::size_t>(n) + 1, 0);
        for (int e = 0; e < Q->nelem(); ++e)
            for (int k = 0; k < Q->nloc(e); ++k) start[static_cast<std::size_t>(Q->dof(e, k)) + 1] += nq;
        for (int i = 0; i < n; ++i) start[i + 1] += start[i];
        pt.resize(static_cast<std::size_t>(start[n]));
        loc.resize(pt.size());
        std::vector<int> fill(start.begin(), start.end() - 1);
        for (int e = 0; e < Q->nelem(); ++e)
            for (int q = 0; q < nq; ++q)
                for (int k = 0; k < Q->nloc(e); ++k)
                {
                    const int at = fill[Q->dof(e, k)]++;
                    pt[at] = e * nq + q;
                    loc[at] = k;
                }
    }
    void check_order(int m, const char *who) const
    {
        if (m < 0 || m > Q->nder())
            throw std::invalid_argument(std::string(who) + ": derivative order " + std::to_string(m) + " is not tabulated (0.."
                                        + std::to_string(Q->nder()) + ")");
    }
    const double *row(int g, int m) const { return Q->basis_row(g / nq, g % nq, m); }
    int nloc(int g) const { return Q->nloc(g / nq); }
    int dof(int g, int k) const { return Q->dof(g / nq, k); }
    double weight(int g) const { return Q->weight(g / nq, g % nq); }
    double point(int g) const { return Q->x(g / nq, g % nq); }
};

/**
 * @brief The description of a spline space with reflection end conditions, for the transform
 *        reduction: at each end either the derivatives of odd order below the degree vanish (an even
 *        reflection, a wall for a symmetric quantity) or those of even order do (an odd reflection).
 *
 * Such a space is spanned by the cardinal B-splines of the uniform mesh folded at the ends, and its
 * matrices lie in a trigonometric algebra in that basis.  The basis of the space differs from it in
 * the few functions next to each end: the change is found by a least-squares fit of one basis to the
 * other on the first cells, which also checks the claim.  ends = 0 on return: not such a space, and
 * `why` says so.
 */
inline KroneckerLine reflection_line(const TensorAxis &A, std::string *why = nullptr)
{
    KroneckerLine none;
    auto no = [&](const char *msg) { if (why) *why = msg; return none; };
    const FunctionSpace &V = *A.V;
    const BCSpec &bc = V.bc();
    const int p = V.degree(), N = V.mesh().nelem(), n = A.n;
    if (bc.periodic) return no("the direction is periodic");
    if (V.broken()) return no("the space is discontinuous");
    if (!V.mesh().is_uniform_to_rounding()) return no("the mesh is not uniform");
    auto kind = [&](const BoundaryCondition &b) -> int {             // +1 even reflection, -1 odd, 0 neither
        std::vector<int> orders, even, odd;
        for (const BoundaryCondition::Functional &f : b.functionals)
        {
            if (f.size() != 1 || f[0].second == 0.0) return 0;
            orders.push_back(f[0].first);
        }
        std::sort(orders.begin(), orders.end());
        for (int m = 0; m < p; ++m) (m % 2 ? even : odd).push_back(m);
        return orders == even ? +1 : orders == odd ? -1 : 0;
    };
    const int kl = kind(bc.left), kr = kind(bc.right);
    if (kl == 0 || kr == 0) return no("an end has neither the even nor the odd reflection conditions");
    const bool centered = p % 2 == 0;
    if (n != (centered ? N : N + 1 - (kl < 0 ? 1 : 0) - (kr < 0 ? 1 : 0))) return no("the space is not a spline space of full smoothness");
    const int w = p + 2;                                               // cells of the fit at each end
    if (N < 2 * w + 2) return no("too few cells");
    const double a = V.mesh().a(), b = V.mesh().b(), h = (b - a) / N;
    KroneckerLine line;
    line.ncells = N; line.degree = 1; line.centered = centered ? 1 : 0;
    line.ends = kl < 0 && kr < 0 ? 1 : kl > 0 && kr > 0 ? 2 : kl < 0 ? 3 : 4;
    for (int side = 0; side < 2; ++side)
    {
        const int ks = side == 0 ? kl : kr;
        int J = 0;                                                     // unknowns that reach the cells of the fit
        for (int c = 0; c < w; ++c)
        {
            const int g = (side == 0 ? c : N - 1 - c) * A.nq;
            for (int k = 0; k < A.nloc(g); ++k) J = std::max(J, side == 0 ? A.dof(g, k) + 1 : n - A.dof(g, k));
        }
        const int m = w * A.nq;
        if (m < J) return no("too few quadrature points for the fit");
        std::vector<double> P(static_cast<std::size_t>(m) * J, 0.0), B(P.size(), 0.0), X;
        for (int c = 0; c < w; ++c)
            for (int q = 0; q < A.nq; ++q)
            {
                const int g = (side == 0 ? c : N - 1 - c) * A.nq + q, row = c * A.nq + q;
                const double t = side == 0 ? (A.point(g) - a) / h : (b - A.point(g)) / h;      // distance from the end, in cells
                for (int j = 0; j < J; ++j)                            // j counts the unknowns from the end
                {
                    const double center = centered ? j + 0.5 : j + (ks < 0 ? 1.0 : 0.0);
                    double v = cardinal_bspline(p, t - center) + ks * cardinal_bspline(p, -t - center);
                    if (center == 0.0) v *= 0.5;                       // the function at the wall is its own mirror image
                    P[static_cast<std::size_t>(row) * J + j] = v;
                }
                const double *val = A.row(g, 0);
                for (int k = 0; k < A.nloc(g); ++k)
                {
                    const int j = side == 0 ? A.dof(g, k) : n - 1 - A.dof(g, k);
                    if (j < J) B[static_cast<std::size_t>(row) * J + j] = val[k];
                }
            }
        double res;
        try { res = small_least_squares(P, B, m, J, J, X); }
        catch (const std::invalid_argument &) { return no("the fit of the reflected B-splines is rank deficient"); }
        if (!(res <= 1e-9)) return no("the space is not spanned by reflected cardinal B-splines");
        int s = 0;                                                     // X is the identity outside its leading s x s block
        for (int i = 0; i < J; ++i)
            for (int j = 0; j < J; ++j)
                if (std::abs(X[static_cast<std::size_t>(j) * J + i] - (i == j ? 1.0 : 0.0)) > 1e-9) s = std::max(s, std::max(i, j) + 1);
        if (s >= J - 1 || s > 16) return no("the functions next to an end are not a local change of the reflected B-splines");
        std::vector<double> E(static_cast<std::size_t>(s) * s);
        for (int i = 0; i < s; ++i)
            for (int j = 0; j < s; ++j)                                // natural order of the unknowns: reversed at the right end
                E[static_cast<std::size_t>(side == 0 ? j : s - 1 - j) * s + (side == 0 ? i : s - 1 - i)] = X[static_cast<std::size_t>(j) * J + i];
        (side == 0 ? line.left : line.right) = std::move(E);
    }
    return line;
}

/// y = A x for a 1D assembled matrix (band and corner entries).
inline void band_matvec(const AssembledMatrix &A, const double *x, double *y)
{
    const int n = A.n, p = A.p, w = A.w;
    for (int i = 0; i < n; ++i)
    {
        const double *row = A.band.data() + static_cast<std::size_t>(i) * w;
        const int lo = std::max(0, i - p), hi = std::min(n - 1, i + p);
        double s = 0.0;
        for (int j = lo; j <= hi; ++j) s += row[j - i + p] * x[j];
        y[i] = s;
    }
    for (std::size_t k = 0; k < A.ov.size(); ++k) y[A.oi[k]] += A.ov[k] * x[A.oj[k]];
}

/**
 * @brief The eigenvalues of the matrix Q diag(d) Q^T that is closest to A in the Frobenius norm,
 *        for the orthogonal matrix Q of a trigonometric transform: the Rayleigh quotients
 *        d_m = q_m^T A q_m / q_m^T q_m of its vectors.
 *
 *   Sine         q_m(i) = sin(pi (i+1)(m+1)/(n+1))          DST-I,   odd about both ends
 *   Cosine       q_m(i) = cos(pi m (2i+1)/(2n))             DCT-II,  even about both ends
 *   SineCosine   q_m(i) = sin(pi (2i+1)(2m+1)/(4n))         DST-IV,  odd about the left end, even about the right
 *   CosineSine   q_m(i) = cos(pi (2i+1)(2m+1)/(4n))         DCT-IV,  even about the left end, odd about the right
 *   Fourier      cos(2 pi m i/n) at m, sin(2 pi m i/n) at n - m   (halfcomplex order), periodic
 *
 * For a matrix that repeats its rows away from the ends (splines on a uniform mesh) these are
 * the values of the symbol of its stencil, up to the effect of the end rows, and for a
 * circulant matrix with the Fourier vectors they are its eigenvalues.  A must be symmetric.
 * O(n^2 band).
 */
inline std::vector<double> trig_symbol(const AssembledMatrix &A, TrigAlgebra alg, const char *axis)
{
    const int n = A.n;
    auto fail = [&](const std::string &why) {
        throw std::invalid_argument(std::string("KroneckerSolver: the transform preconditioner cannot take the matrix of the ")
                                    + axis + " direction: " + why);
    };
    if (!A.ov.empty() && alg != TrigAlgebra::Fourier) fail("it has periodic corner entries, but the direction is not described as periodic");
    if (n < 2) fail("it has fewer than two unknowns");
    const int p = A.p, w = A.w;
    double scale = 0.0, asym = 0.0;
    for (int i = 0; i < n; ++i)
        for (int j = std::max(0, i - p); j <= std::min(n - 1, i + p); ++j)
        {
            const double v = A.band[static_cast<std::size_t>(i) * w + (j - i + p)];
            scale = std::max(scale, std::abs(v));
            asym = std::max(asym, std::abs(v - A.band[static_cast<std::size_t>(j) * w + (i - j + p)]));
        }
    if (scale == 0.0) fail("it is zero");
    if (asym > 1e-9 * scale) fail("it is not symmetric");
    const double pi = std::acos(-1.0);
    std::vector<double> lam(static_cast<std::size_t>(n));
    FEMD_OMP_PARALLEL_IF(static_cast<std::size_t>(n) * n > FEMD_OMP_THRESHOLD)
    {
    std::vector<double> q(static_cast<std::size_t>(n)), y(static_cast<std::size_t>(n));
    FEMD_OMP_FOR
    for (int m = 0; m < n; ++m)
    {
        for (int i = 0; i < n; ++i)
        {
            switch (alg)
            {
            case TrigAlgebra::Sine:       q[i] = std::sin(pi * (i + 1.0) * (m + 1.0) / (n + 1.0)); break;
            case TrigAlgebra::Cosine:     q[i] = std::cos(pi * m * (2.0 * i + 1.0) / (2.0 * n)); break;
            case TrigAlgebra::SineCosine: q[i] = std::sin(pi * (2.0 * i + 1.0) * (2.0 * m + 1.0) / (4.0 * n)); break;
            case TrigAlgebra::CosineSine: q[i] = std::cos(pi * (2.0 * i + 1.0) * (2.0 * m + 1.0) / (4.0 * n)); break;
            default:                                                    // halfcomplex: cosines up to n/2, then the sines
                q[i] = (m <= n / 2) ? std::cos(2.0 * pi * m * i / n) : std::sin(2.0 * pi * (n - m) * i / n);
            }
        }
        band_matvec(A, q.data(), y.data());
        double s = 0.0, qq = 0.0;
        for (int i = 0; i < n; ++i) { s += q[i] * y[i]; qq += q[i] * q[i]; }
        lam[m] = s / qq;
    }
    }
    return lam;
}

/**
 * @brief The trigonometric basis that block-diagonalizes the 1D matrices of a space with k unknowns
 *        per cell on N equal cells: Lagrange elements of degree k, or periodic splines (k = 1).
 *
 * ends: 1 Dirichlet at both ends, 2 free at both ends, 3 Dirichlet left and free right, 4 free left
 * and Dirichlet right, 5 periodic.
 *
 * Reflecting a Lagrange basis function about an end of the interval gives another basis function,
 * so the space is the part of a periodic space on a multiple of the interval that is odd about a
 * Dirichlet end and even about a free end, and its matrices commute with the shift by one cell
 * there.  With the unknowns in line order, r = e k + j (cell e, node j of the cell), the columns of
 * G are, for each frequency theta_m:
 *
 *   ends          theta_m          vertices (j = 0)    nodes j, k - j equal      opposite
 *   1 (D, D)      pi m / N         sin(theta e)        sin(theta (e + 1/2))      cos(theta (e + 1/2))
 *   2 (F, F)      pi m / N         cos(theta e)        cos(theta (e + 1/2))      sin(theta (e + 1/2))
 *   3 (D, F)      pi (m + 1/2)/N   sin(theta e)        sin(theta (e + 1/2))      cos(theta (e + 1/2))
 *   4 (F, D)      pi (m + 1/2)/N   cos(theta e)        cos(theta (e + 1/2))      sin(theta (e + 1/2))
 *   5 periodic    2 pi m / N       cos(theta e) and sin(theta e) on each of the k nodes of the cell
 *
 * (the middle node of an even degree has the equal kind only).  G^T A G is block diagonal, one
 * block per frequency, of at most k coefficients, or 2k in the periodic case.  analysis() is G^T,
 * synthesis() is G: k real transforms of length about N.
 */
class CellTrigBasis {
public:
    /// @param centered  one unknown per cell, at its middle (splines of even degree), in place of the vertex layout
    CellTrigBasis(int ncells, int per_cell, int ends, bool centered = false) : N_(ncells), k_(per_cell), ends_(ends)
    {
        if (ends_ < 1 || ends_ > 5) throw std::invalid_argument("CellTrigBasis: ends is 1..5");
        if (N_ < (ends_ == 5 ? 3 : 2) || k_ < 1) throw std::invalid_argument("CellTrigBasis: too few cells, or no unknown per cell");
        if (centered && (k_ != 1 || ends_ == 5)) throw std::invalid_argument("CellTrigBasis: the centered layout has one unknown per cell and two ends");
        const bool left_d = ends_ == 1 || ends_ == 3;
        off_ = centered ? 0 : left_d ? 1 : 0;
        n_ = centered ? N_ : ends_ == 1 ? N_ * k_ - 1 : ends_ == 2 ? N_ * k_ + 1 : N_ * k_;
        if (centered)
            add_class(0, 0, +1, ends_ == 1 ? HSin2 : ends_ == 2 ? HCos2 : ends_ == 3 ? HSin4 : HCos4);
        else if (ends_ == 5)
            for (int j = 0; j < k_; ++j) add_class(j, j, +1, Fourier);
        else
        {
            // "equal" classes are odd about a Dirichlet left end (sines) and even about a free one (cosines)
            const bool half = ends_ >= 3;                       // half-integer frequencies
            add_class(0, 0, +1, ends_ == 1 ? VSin1 : ends_ == 2 ? VCos1 : ends_ == 3 ? VSin3 : VCos3);
            const Kind equal = left_d ? (half ? HSin4 : HSin2) : (half ? HCos4 : HCos2);
            const Kind opposite = left_d ? (half ? HCos4 : HCos2) : (half ? HSin4 : HSin2);
            for (int j = 1; 2 * j <= k_; ++j)
            {
                add_class(j, k_ - j, +1, equal);
                if (2 * j != k_) add_class(j, k_ - j, -1, opposite);
            }
        }
        // blocks: the coefficients of one frequency, over all classes
        std::vector<std::vector<int>> by_m(static_cast<std::size_t>(N_) + 1);
        for (const Class &c : cls_)
        {
            if (c.kind == Fourier)
            {
                for (int m = 0; m <= N_ / 2; ++m) by_m[m].push_back(c.offset + m);
                for (int m = 1; m < (N_ + 1) / 2; ++m) by_m[m].push_back(c.offset + N_ - m);       // the sine of frequency m
            }
            else
                for (int m = c.mlo; m <= c.mhi; ++m) by_m[m].push_back(c.offset + (m - c.mlo));
        }
        for (std::vector<int> &b : by_m)
            if (!b.empty()) blocks_.push_back(std::move(b));
        auto make = [](std::unique_ptr<TrigTransform> &t, int len, Trig kind) { t.reset(new TrigTransform(len, kind)); };
        switch (ends_)
        {
        case 1: make(va_, N_ - 1, Trig::DST1); make(ha_, N_, Trig::DCT2); make(hs_, N_, Trig::DCT3); break;
        case 2: make(va_, N_ + 1, Trig::DCT1); make(ha_, N_, Trig::DCT2); make(hs_, N_, Trig::DCT3); break;
        case 3: make(va_, N_, Trig::DST3); make(vs_, N_, Trig::DST2); make(ha_, N_, Trig::DST4); make(hs_, N_, Trig::DCT4); break;
        case 4: make(va_, N_, Trig::DCT3); make(vs_, N_, Trig::DCT2); make(ha_, N_, Trig::DST4); make(hs_, N_, Trig::DCT4); break;
        default: make(va_, N_, Trig::R2HC); make(vs_, N_, Trig::HC2R); break;
        }
    }
    int size() const { return n_; }
    int ends() const { return ends_; }
    /// @brief The coefficient indices of each block, in the order the frequencies come.
    const std::vector<std::vector<int>> &blocks() const { return blocks_; }
    int work_size() const { return N_ + 2; }

    /// @brief c = G^T f.  work: work_size() doubles.
    void analysis(const double *f, double *c, double *t) const
    {
        for (const Class &cl : cls_)
        {
            double *o = c + cl.offset;
            switch (cl.kind)
            {
            case VSin1:                                   // sum_e f sin(pi m e/N), e = 1..N-1
                for (int e = 1; e < N_; ++e) t[e - 1] = f[e * k_ - off_];
                va_->apply(t);
                for (int m = 1; m < N_; ++m) o[m - 1] = 0.5 * t[m - 1];
                break;
            case VCos1:                                   // sum_e f cos(pi m e/N), e = 0..N: DCT-I counts the ends once
                for (int e = 0; e <= N_; ++e) t[e] = f[e * k_];
                t[0] *= 2.0; t[N_] *= 2.0;
                va_->apply(t);
                for (int m = 0; m <= N_; ++m) o[m] = 0.5 * t[m];
                break;
            case VSin3:                                   // sum_e f sin(pi (m+1/2) e/N), e = 1..N: DST-III counts the last once
                for (int e = 1; e <= N_; ++e) t[e - 1] = f[e * k_ - off_];
                t[N_ - 1] *= 2.0;
                va_->apply(t);
                for (int m = 0; m < N_; ++m) o[m] = 0.5 * t[m];
                break;
            case VCos3:                                   // sum_e f cos(pi (m+1/2) e/N), e = 0..N-1: DCT-III counts the first once
                for (int e = 0; e < N_; ++e) t[e] = f[e * k_];
                t[0] *= 2.0;
                va_->apply(t);
                for (int m = 0; m < N_; ++m) o[m] = 0.5 * t[m];
                break;
            case Fourier:                                 // cos sums at m, sine sums at N - m
                for (int e = 0; e < N_; ++e) t[e] = f[e * k_ + cl.j];
                va_->apply(t);
                for (int m = 0; m <= N_ / 2; ++m) o[m] = t[m];
                for (int m = 1; m < (N_ + 1) / 2; ++m) o[N_ - m] = -t[N_ - m];
                break;
            default:
            {
                const bool sine = cl.kind == HSin2 || cl.kind == HSin4, four = cl.kind == HSin4 || cl.kind == HCos4;
                for (int e = 0; e < N_; ++e)
                {
                    double v = f[e * k_ + cl.j - off_];
                    if (cl.jj != cl.j) v += cl.sign * f[e * k_ + cl.jj - off_];
                    t[e] = (!four && sine && (e & 1)) ? -v : v;     // sum x sin(pi m (e+1/2)/N) = DCT-II of (-1)^e x at N - m
                }
                if (four) { (sine ? ha_ : hs_)->apply(t); for (int m = 0; m < N_; ++m) o[m] = 0.5 * t[m]; }
                else
                {
                    ha_->apply(t);
                    if (sine) for (int m = 1; m <= N_; ++m) o[m - 1] = 0.5 * t[N_ - m];
                    else      for (int m = 0; m < N_; ++m)  o[m] = 0.5 * t[m];
                }
            }
            }
        }
    }

    /// @brief u = G c.  work: work_size() doubles.
    void synthesis(const double *c, double *u, double *t) const
    {
        std::fill(u, u + n_, 0.0);
        for (const Class &cl : cls_)
        {
            const double *o = c + cl.offset;
            switch (cl.kind)
            {
            case VSin1:
                for (int m = 1; m < N_; ++m) t[m - 1] = o[m - 1];
                va_->apply(t);
                for (int e = 1; e < N_; ++e) u[e * k_ - off_] = 0.5 * t[e - 1];
                break;
            case VCos1:
                for (int m = 0; m <= N_; ++m) t[m] = o[m];
                t[0] *= 2.0; t[N_] *= 2.0;
                va_->apply(t);
                for (int e = 0; e <= N_; ++e) u[e * k_] = 0.5 * t[e];
                break;
            case VSin3:                                   // sum_m c sin(pi (m+1/2) e/N), e = 1..N: DST-II
                for (int m = 0; m < N_; ++m) t[m] = o[m];
                vs_->apply(t);
                for (int e = 1; e <= N_; ++e) u[e * k_ - off_] = 0.5 * t[e - 1];
                break;
            case VCos3:                                   // sum_m c cos(pi (m+1/2) e/N), e = 0..N-1: DCT-II
                for (int m = 0; m < N_; ++m) t[m] = o[m];
                vs_->apply(t);
                for (int e = 0; e < N_; ++e) u[e * k_] = 0.5 * t[e];
                break;
            case Fourier:                                 // HC2R gives r_0 + 2 sum (r_m cos - i_m sin) + (-1)^e r_{N/2}
                t[0] = o[0];
                for (int m = 1; m < (N_ + 1) / 2; ++m) { t[m] = 0.5 * o[m]; t[N_ - m] = -0.5 * o[N_ - m]; }
                if (N_ % 2 == 0) t[N_ / 2] = o[N_ / 2];
                vs_->apply(t);
                for (int e = 0; e < N_; ++e) u[e * k_ + cl.j] = t[e];
                break;
            default:
            {
                const bool sine = cl.kind == HSin2 || cl.kind == HSin4, four = cl.kind == HSin4 || cl.kind == HCos4;
                if (four) { for (int m = 0; m < N_; ++m) t[m] = o[m]; (sine ? ha_ : hs_)->apply(t); }
                else
                {
                    if (sine) for (int m = 0; m < N_; ++m) t[m] = o[(N_ - m) - 1];
                    else      for (int m = 0; m < N_; ++m) t[m] = o[m];
                    t[0] *= 2.0;                          // DCT-III counts its first coefficient once
                    hs_->apply(t);
                }
                for (int e = 0; e < N_; ++e)
                {
                    const double v = 0.5 * ((!four && sine && (e & 1)) ? -t[e] : t[e]);
                    u[e * k_ + cl.j - off_] += v;
                    if (cl.jj != cl.j) u[e * k_ + cl.jj - off_] += cl.sign * v;
                }
            }
            }
        }
    }

private:
    enum Kind { VSin1, VCos1, VSin3, VCos3, HSin2, HCos2, HSin4, HCos4, Fourier };
    struct Class { int j, jj, sign; Kind kind; int mlo, mhi, offset; };
    int N_, k_, ends_, n_ = 0, off_ = 0;
    std::vector<Class> cls_;
    std::vector<std::vector<int>> blocks_;
    // vertex analysis and synthesis; half-cell analysis and synthesis (types II/III), or the sine and the cosine of type IV
    std::unique_ptr<TrigTransform> va_, vs_, ha_, hs_;

    void add_class(int j, int jj, int sign, Kind kind)
    {
        int mlo = 0, mhi = N_ - 1;                        // types III and IV, and the count N of the Fourier class
        if (kind == VSin1) { mlo = 1; mhi = N_ - 1; }
        else if (kind == VCos1) { mlo = 0; mhi = N_; }
        else if (kind == HSin2) { mlo = 1; mhi = N_; }
        const int offset = cls_.empty() ? 0 : cls_.back().offset + (cls_.back().mhi - cls_.back().mlo + 1);
        cls_.push_back(Class{j, jj, sign, kind, mlo, mhi, offset});
    }
};

/// Eigenvalues and orthonormal eigenvectors (columns of Q, row-major) of a small symmetric matrix
/// S (n x n, row-major, destroyed), by cyclic Jacobi rotations.
inline void small_symmetric_eig(std::vector<double> &S, int n, std::vector<double> &lam, std::vector<double> &Q)
{
    Q.assign(static_cast<std::size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) Q[static_cast<std::size_t>(i) * n + i] = 1.0;
    auto a = [&](int i, int j) -> double & { return S[static_cast<std::size_t>(i) * n + j]; };
    for (int sweep = 0; sweep < 60; ++sweep)
    {
        double offd = 0.0, diag = 0.0;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) (i == j ? diag : offd) += a(i, j) * a(i, j);
        if (offd <= 1e-30 * diag || offd == 0.0) break;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q)
            {
                if (a(p, q) == 0.0) continue;
                const double th = (a(q, q) - a(p, p)) / (2.0 * a(p, q));
                const double t = (th >= 0.0 ? 1.0 : -1.0) / (std::abs(th) + std::sqrt(th * th + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
                for (int r = 0; r < n; ++r) { const double x = a(r, p), y = a(r, q); a(r, p) = c * x - s * y; a(r, q) = s * x + c * y; }
                for (int r = 0; r < n; ++r) { const double x = a(p, r), y = a(q, r); a(p, r) = c * x - s * y; a(q, r) = s * x + c * y; }
                for (int r = 0; r < n; ++r)
                {
                    const double x = Q[static_cast<std::size_t>(r) * n + p], y = Q[static_cast<std::size_t>(r) * n + q];
                    Q[static_cast<std::size_t>(r) * n + p] = c * x - s * y;
                    Q[static_cast<std::size_t>(r) * n + q] = s * x + c * y;
                }
            }
    }
    lam.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) lam[i] = a(i, i);
}

/**
 * @brief The simultaneous diagonalization of the 1D matrices of one direction through a
 *        CellTrigBasis: V with V^T R V = I and V^T B V = diag(lambda) for the reference matrix R
 *        (symmetric positive definite, the mass matrix) and a second matrix B (optional).
 *
 * V = G C with C block diagonal: for each frequency the small pencil (G^T B G, G^T R G) is
 * diagonalized by a Cholesky factorization and Jacobi rotations.  The blocks are measured by
 * applying the matrices to the columns of G, and the entries outside the blocks must vanish: this
 * is the test that the matrices belong to Lagrange elements on equal cells with these end
 * conditions.  O(n^2 log n) once.
 */
class LineDiagonalization : public LineReduction {
public:
    /// @param B  the second matrix, or null
    LineDiagonalization(const KroneckerLine &line, const AssembledMatrix &R, const AssembledMatrix *B, const char *axis)
        : G_(line.ncells, line.degree, line.ends, line.centered != 0), n_(G_.size())
    {
        const int ncells = line.ncells, degree = line.degree, ends = line.ends;
        auto fail = [&](const std::string &why) {
            throw std::invalid_argument(std::string("KroneckerSolver: the direct transform solver cannot take the ") + axis + " direction: " + why);
        };
        auto block = [&](const std::vector<double> &E, std::vector<double> &inv, int &size) {
            size = static_cast<int>(std::lround(std::sqrt(static_cast<double>(E.size()))));
            if (static_cast<std::size_t>(size) * size != E.size()) fail("an end block is not square");
            if (size > 0) inv = block_inverse(E, size);
        };
        if (line.left.size() > 256 || line.right.size() > 256) fail("an end block is too large");
        block(line.left, EiL_, nl_);
        block(line.right, EiR_, nr_);
        if (nl_ + nr_ > n_) fail("the end blocks overlap");
        if (R.n != n_ || (B && B->n != n_))
            fail("a matrix of " + std::to_string(R.n) + " unknowns does not belong to " + std::to_string(degree) + " unknown(s) per cell on "
                 + std::to_string(ncells) + " cells with these end conditions (" + std::to_string(n_) + " unknowns)");
        if (ends != 5 && (!R.ov.empty() || (B && !B->ov.empty()))) fail("periodic corner entries in a direction that is not periodic");
        const std::vector<std::vector<int>> &blocks = G_.blocks();
        std::vector<int> block_of(static_cast<std::size_t>(n_)), pos_in(static_cast<std::size_t>(n_));
        start_.assign(blocks.size() + 1, 0);
        for (std::size_t b = 0; b < blocks.size(); ++b)
        {
            const int s = static_cast<int>(blocks[b].size());
            start_[b + 1] = start_[b] + s * s;
            for (int a = 0; a < s; ++a) { block_of[blocks[b][a]] = static_cast<int>(b); pos_in[blocks[b][a]] = a; }
        }
        // ---- the blocks of G^T R G and G^T B G, column by column ---------------------------------------
        std::vector<double> BR(static_cast<std::size_t>(start_.back()), 0.0), BB(B ? BR.size() : 0, 0.0);
        double off_block = 0.0, scale = 0.0;
        FEMD_OMP_PARALLEL_IF(static_cast<std::size_t>(n_) * n_ > FEMD_OMP_THRESHOLD)
        {
        std::vector<double> e(static_cast<std::size_t>(n_), 0.0), g(e.size()), y(e.size()), c(e.size()), work(static_cast<std::size_t>(G_.work_size()));
        double off_t = 0.0, scale_t = 0.0;
        FEMD_OMP_FOR
        for (int t = 0; t < n_; ++t)
        {
            e[t] = 1.0;
            G_.synthesis(e.data(), g.data(), work.data());
            ends_apply(g.data(), false);
            e[t] = 0.0;
            const int b = block_of[t], s = static_cast<int>(blocks[b].size());
            for (int which = 0; which < (B ? 2 : 1); ++which)
            {
                band_matvec(which == 0 ? R : *B, g.data(), y.data());
                ends_apply(y.data(), true);
                G_.analysis(y.data(), c.data(), work.data());
                std::vector<double> &dst = which == 0 ? BR : BB;
                double inside = 0.0, all = 0.0;
                for (int i = 0; i < n_; ++i) all = std::max(all, std::abs(c[i]));
                for (int a = 0; a < s; ++a)
                {
                    dst[static_cast<std::size_t>(start_[b]) + static_cast<std::size_t>(a) * s + pos_in[t]] = c[blocks[b][a]];
                    inside = std::max(inside, std::abs(c[blocks[b][a]]));
                    c[blocks[b][a]] = 0.0;
                }
                double outside = 0.0;
                for (int i = 0; i < n_; ++i) outside = std::max(outside, std::abs(c[i]));
                (void) inside;
                off_t = std::max(off_t, outside);
                scale_t = std::max(scale_t, all);
            }
        }
        FEMD_PRAGMA_CRITICAL
        { off_block = std::max(off_block, off_t); scale = std::max(scale, scale_t); }
        }
        if (!(off_block <= 1e-9 * scale))
        {
            std::ostringstream msg;
            msg.precision(2);
            msg << std::scientific << "its matrices are not block diagonal in the cell transform (relative defect " << off_block / scale
                << "); it needs Lagrange elements, periodic splines or splines with reflection end conditions, on a uniform mesh "
                   "with constant coefficients";
            fail(msg.str());
        }
        // ---- each block: R_b = L L^T, S = L^{-1} B_b L^{-T} = Q diag(lam) Q^T, C_b = L^{-T} Q ----------
        C_.assign(BR.size(), 0.0);
        lam_.assign(static_cast<std::size_t>(n_), 1.0);
        bool spd = true;
        double dscale = 0.0;                                                   // the largest diagonal entry of all the blocks of R
        for (std::size_t b = 0; b < blocks.size(); ++b)
        {
            const int s = static_cast<int>(blocks[b].size());
            for (int j = 0; j < s; ++j) dscale = std::max(dscale, std::abs(BR[static_cast<std::size_t>(start_[b]) + static_cast<std::size_t>(j) * s + j]));
        }
        for (std::size_t b = 0; b < blocks.size() && spd; ++b)
        {
            const int s = static_cast<int>(blocks[b].size());
            double *Rb = BR.data() + start_[b];
            auto r = [&](int i, int j) -> double & { return Rb[static_cast<std::size_t>(i) * s + j]; };
            for (int j = 0; j < s && spd; ++j)                                  // Cholesky, lower triangle in place
            {
                double d = r(j, j);
                for (int l = 0; l < j; ++l) d -= r(j, l) * r(j, l);
                // a pivot at rounding level is a singular block (the constants of a stiffness matrix with free ends)
                if (!(d > 1e-10 * dscale)) { spd = false; break; }
                min_pivot_ = std::min(min_pivot_, d / dscale);
                r(j, j) = std::sqrt(d);
                for (int i = j + 1; i < s; ++i)
                {
                    double v = 0.5 * (r(i, j) + r(j, i));
                    for (int l = 0; l < j; ++l) v -= r(i, l) * r(j, l);
                    r(i, j) = v / r(j, j);
                }
            }
            if (!spd) break;
            std::vector<double> S(static_cast<std::size_t>(s) * s, 0.0), Q, lam;
            if (B)
            {
                const double *Bb = BB.data() + start_[b];
                std::vector<double> T(S.size());
                for (int i = 0; i < s; ++i)                                     // T = L^{-1} B (rows by forward substitution)
                    for (int j = 0; j < s; ++j)
                    {
                        double v = 0.5 * (Bb[static_cast<std::size_t>(i) * s + j] + Bb[static_cast<std::size_t>(j) * s + i]);
                        for (int l = 0; l < i; ++l) v -= r(i, l) * T[static_cast<std::size_t>(l) * s + j];
                        T[static_cast<std::size_t>(i) * s + j] = v / r(i, i);
                    }
                for (int i = 0; i < s; ++i)                                     // S = T L^{-T}
                    for (int j = 0; j < s; ++j)
                    {
                        double v = T[static_cast<std::size_t>(i) * s + j];
                        for (int l = 0; l < j; ++l) v -= S[static_cast<std::size_t>(i) * s + l] * r(j, l);
                        S[static_cast<std::size_t>(i) * s + j] = v / r(j, j);
                    }
                for (int i = 0; i < s; ++i)
                    for (int j = i + 1; j < s; ++j)
                    {
                        const double v = 0.5 * (S[static_cast<std::size_t>(i) * s + j] + S[static_cast<std::size_t>(j) * s + i]);
                        S[static_cast<std::size_t>(i) * s + j] = S[static_cast<std::size_t>(j) * s + i] = v;
                    }
                small_symmetric_eig(S, s, lam, Q);
            }
            else
            {
                Q.assign(S.size(), 0.0);
                for (int i = 0; i < s; ++i) Q[static_cast<std::size_t>(i) * s + i] = 1.0;
                lam.assign(static_cast<std::size_t>(s), 1.0);
            }
            double *Cb = C_.data() + start_[b];
            for (int j = 0; j < s; ++j)                                         // C = L^{-T} Q, column by column (back substitution)
                for (int i = s - 1; i >= 0; --i)
                {
                    double v = Q[static_cast<std::size_t>(i) * s + j];
                    for (int l = i + 1; l < s; ++l) v -= r(l, i) * Cb[static_cast<std::size_t>(l) * s + j];
                    Cb[static_cast<std::size_t>(i) * s + j] = v / r(i, i);
                }
            for (int a = 0; a < s; ++a) lam_[blocks[b][a]] = lam[a];
        }
        positive_ = spd;
    }

    int size() const override { return n_; }
    bool positive() const override { return positive_; }
    /// @brief The smallest Cholesky pivot of the reference blocks, relative to their largest diagonal entry.
    double min_pivot() const override { return min_pivot_; }
    const std::vector<double> &eigenvalues() const override { return lam_; }
    int work_size() const override { return n_ + G_.work_size(); }
    const char *name() const override { return "transform"; }

    /// @brief x <- V^T x, in place.  work: work_size() doubles.
    void forward(double *x, double *work) const override
    {
        double *c = work, *w = work + n_;
        ends_apply(x, true);
        G_.analysis(x, c, w);
        mix(c, x, true);
    }
    /// @brief x <- V x, in place.
    void backward(double *x, double *work) const override
    {
        double *c = work, *w = work + n_;
        mix(x, c, false);
        G_.synthesis(c, x, w);
        ends_apply(x, false);
    }

private:
    CellTrigBasis G_;
    int n_;
    int nl_ = 0, nr_ = 0;
    std::vector<double> EiL_, EiR_;                       // the inverses of the end blocks

    /// x <- E^{-1} x (the coefficients of the space from those of the reflected B-splines), or E^{-T} x.
    void ends_apply(double *x, bool transpose) const
    {
        double t[16];
        for (int side = 0; side < 2; ++side)
        {
            const int s = side == 0 ? nl_ : nr_;
            if (s == 0) continue;
            const double *M = (side == 0 ? EiL_ : EiR_).data();
            double *v = side == 0 ? x : x + (n_ - s);
            for (int i = 0; i < s; ++i)
            {
                double a = 0.0;
                for (int j = 0; j < s; ++j) a += (transpose ? M[j * s + i] : M[i * s + j]) * v[j];
                t[i] = a;
            }
            for (int i = 0; i < s; ++i) v[i] = t[i];
        }
    }
    bool positive_ = true;
    double min_pivot_ = 1.0;
    std::vector<int> start_;
    std::vector<double> C_, lam_;

    /// out = C^T in (transpose) or C in, block by block.
    void mix(const double *in, double *out, bool transpose) const
    {
        const std::vector<std::vector<int>> &blocks = G_.blocks();
        for (std::size_t b = 0; b < blocks.size(); ++b)
        {
            const std::vector<int> &idx = blocks[b];
            const int s = static_cast<int>(idx.size());
            const double *Cb = C_.data() + start_[b];
            for (int i = 0; i < s; ++i)
            {
                double v = 0.0;
                for (int j = 0; j < s; ++j) v += (transpose ? Cb[static_cast<std::size_t>(j) * s + i] : Cb[static_cast<std::size_t>(i) * s + j]) * in[idx[j]];
                out[idx[i]] = v;
            }
        }
    }
};

} // namespace detail

// ---------------------------------------------------------------------------------------------
class TensorSpace {
public:
    /**
     * @param nqx, nqy  Gauss points per cell in each direction (0: degree + 1)
     * @param nder      highest derivative tabulated in each direction
     */
    TensorSpace(const FunctionSpace &Vx, const FunctionSpace &Vy, int nqx = 0, int nqy = 0, int nder = 1)
        : X_(Vx, nqx > 0 ? nqx : Vx.degree() + 1, nder), Y_(Vy, nqy > 0 ? nqy : Vy.degree() + 1, nder) {}

    const FunctionSpace &space_x() const { return *X_.V; }
    const FunctionSpace &space_y() const { return *Y_.V; }
    int nx() const { return X_.n; }
    int ny() const { return Y_.n; }
    int dim() const { return X_.n * Y_.n; }
    int nqx() const { return X_.npts; }               ///< quadrature points in x, all cells
    int nqy() const { return Y_.npts; }
    int nder() const { return X_.Q->nder(); }

    std::vector<double> points(int axis) const
    {
        const detail::TensorAxis &A = axis == 0 ? X_ : Y_;
        std::vector<double> x(static_cast<std::size_t>(A.npts));
        for (int g = 0; g < A.npts; ++g) x[g] = A.point(g);
        return x;
    }
    std::vector<double> weights(int axis) const
    {
        const detail::TensorAxis &A = axis == 0 ? X_ : Y_;
        std::vector<double> w(static_cast<std::size_t>(A.npts));
        for (int g = 0; g < A.npts; ++g) w[g] = A.weight(g);
        return w;
    }

    /// @brief The 1D matrix  int D^a N_i D^b N_j  of one direction (axis 0: x, 1: y).
    AssembledMatrix matrix(int axis, int a, int b) const
    {
        const detail::TensorAxis &A = axis == 0 ? X_ : Y_;
        A.check_order(a, "TensorSpace::matrix");
        A.check_order(b, "TensorSpace::matrix");
        AssembledMatrix K(A.n, A.V->uband());
        assemble_matrix(*A.Q, a, b, Coefficient(1.0), K);
        return K;
    }

    /// @brief E[gx * nqy + gy] = d^ax/dx^ax d^ay/dy^ay of the function with coefficients U, at the quadrature points.
    void values(const double *U, int ax, int ay, double *E) const
    {
        X_.check_order(ax, "TensorSpace::values");
        Y_.check_order(ay, "TensorSpace::values");
        const int nx = X_.n, ny = Y_.n, gxn = X_.npts, gyn = Y_.npts;
        std::vector<double> T(static_cast<std::size_t>(nx) * gyn);
        FEMD_OMP_FOR_IF(static_cast<std::size_t>(nx) * gyn > FEMD_OMP_THRESHOLD)
        for (int i = 0; i < nx; ++i)
        {
            const double *u = U + static_cast<std::size_t>(i) * ny;
            double *t = T.data() + static_cast<std::size_t>(i) * gyn;
            for (int g = 0; g < gyn; ++g)
            {
                const double *r = Y_.row(g, ay);
                const int nl = Y_.nloc(g);
                double s = 0.0;
                for (int k = 0; k < nl; ++k) s += r[k] * u[Y_.dof(g, k)];
                t[g] = s;
            }
        }
        FEMD_OMP_FOR_IF(static_cast<std::size_t>(gxn) * gyn > FEMD_OMP_THRESHOLD)
        for (int g = 0; g < gxn; ++g)
        {
            double *e = E + static_cast<std::size_t>(g) * gyn;
            std::fill(e, e + gyn, 0.0);
            const double *r = X_.row(g, ax);
            const int nl = X_.nloc(g);
            for (int k = 0; k < nl; ++k)
            {
                const double c = r[k];
                const double *t = T.data() + static_cast<std::size_t>(X_.dof(g, k)) * gyn;
                for (int h = 0; h < gyn; ++h) e[h] += c * t[h];
            }
        }
    }

    /// @brief b[i * ny + j] = sum over the points of w F D^ax phi_i D^ay psi_j  (the load vector of F).
    void load(const double *F, int ax, int ay, double *b) const
    {
        X_.check_order(ax, "TensorSpace::load");
        Y_.check_order(ay, "TensorSpace::load");
        const int nx = X_.n, ny = Y_.n, gyn = Y_.npts;
        FEMD_OMP_PARALLEL_IF(static_cast<std::size_t>(X_.npts) * gyn > FEMD_OMP_THRESHOLD)
        {
        std::vector<double> t(static_cast<std::size_t>(gyn));
        FEMD_OMP_FOR
        for (int i = 0; i < nx; ++i)
        {
            std::fill(t.begin(), t.end(), 0.0);
            for (int s = X_.start[i]; s < X_.start[i + 1]; ++s)
            {
                const int g = X_.pt[s];
                const double c = X_.weight(g) * X_.row(g, ax)[X_.loc[s]];
                const double *f = F + static_cast<std::size_t>(g) * gyn;
                for (int h = 0; h < gyn; ++h) t[h] += c * f[h];
            }
            double *out = b + static_cast<std::size_t>(i) * ny;
            std::fill(out, out + ny, 0.0);
            for (int g = 0; g < gyn; ++g)
            {
                const double c = Y_.weight(g) * t[g];
                const double *r = Y_.row(g, ay);
                const int nl = Y_.nloc(g);
                for (int k = 0; k < nl; ++k) out[Y_.dof(g, k)] += c * r[k];
            }
        }
        }
    }

    /// @brief sum over the points of w F: the integral of F over the rectangle.
    double integrate(const double *F) const
    {
        const int gxn = X_.npts, gyn = Y_.npts;
        std::vector<double> wy = weights(1);
        return detail::ordered_sum(static_cast<std::size_t>(gxn), [&](std::size_t g) {
            const double *f = F + g * gyn;
            double s = 0.0;
            for (int h = 0; h < gyn; ++h) s += wy[h] * f[h];
            return X_.weight(static_cast<int>(g)) * s;
        });
    }

    /// @brief out[a * ys.size() + b] = d^ax d^ay of the function at (xs[a], ys[b]).
    void evaluate(const double *U, const std::vector<double> &xs, const std::vector<double> &ys, int ax, int ay, double *out) const
    {
        const int nx = X_.n, ny = Y_.n;
        const long mx = static_cast<long>(xs.size()), my = static_cast<long>(ys.size());
        std::vector<int> ex, ey;
        std::vector<double> bx, by;
        tabulate(*X_.V, xs, ax, ex, bx);
        tabulate(*Y_.V, ys, ay, ey, by);
        const int lx = X_.V->nloc_max(), ly = Y_.V->nloc_max();
        std::vector<double> T(static_cast<std::size_t>(nx) * my);
        FEMD_OMP_FOR_IF(static_cast<std::size_t>(nx) * my > FEMD_OMP_THRESHOLD)
        for (int i = 0; i < nx; ++i)
        {
            const double *u = U + static_cast<std::size_t>(i) * ny;
            for (long b = 0; b < my; ++b)
            {
                const std::vector<int> &d = Y_.V->element_dofs(ey[b]);
                double s = 0.0;
                for (std::size_t k = 0; k < d.size(); ++k) s += by[static_cast<std::size_t>(b) * ly + k] * u[d[k]];
                T[static_cast<std::size_t>(i) * my + b] = s;
            }
        }
        FEMD_OMP_FOR_IF(static_cast<std::size_t>(mx) * my > FEMD_OMP_THRESHOLD)
        for (long a = 0; a < mx; ++a)
        {
            double *o = out + static_cast<std::size_t>(a) * my;
            std::fill(o, o + my, 0.0);
            const std::vector<int> &d = X_.V->element_dofs(ex[a]);
            for (std::size_t k = 0; k < d.size(); ++k)
            {
                const double c = bx[static_cast<std::size_t>(a) * lx + k];
                const double *t = T.data() + static_cast<std::size_t>(d[k]) * my;
                for (long b = 0; b < my; ++b) o[b] += c * t[b];
            }
        }
    }

    const detail::TensorAxis &axis(int a) const { return a == 0 ? X_ : Y_; }

    /// @brief The description of one direction as a spline space with reflection end conditions
    ///        (ends = 0 when it is not one), for the transform reduction of KroneckerSolver.
    KroneckerLine reflection_line(int a, std::string *why = nullptr) const { return detail::reflection_line(a == 0 ? X_ : Y_, why); }

private:
    detail::TensorAxis X_, Y_;

    /// The cell and the values of the derivative of order m of its functions, for each point.
    static void tabulate(const FunctionSpace &V, const std::vector<double> &xs, int m, std::vector<int> &cell, std::vector<double> &vals)
    {
        if (m < 0) throw std::invalid_argument("TensorSpace::evaluate: negative derivative order");
        const int l = V.nloc_max();
        cell.resize(xs.size());
        vals.assign(xs.size() * static_cast<std::size_t>(l), 0.0);
        std::vector<double> v, raw;
        for (std::size_t a = 0; a < xs.size(); ++a)
        {
            const int e = V.mesh().element_of(xs[a]);
            cell[a] = e;
            V.eval_on_element(e, xs[a], m, v, raw);
            const int nl = V.nloc(e);
            for (int k = 0; k < nl; ++k) vals[a * l + k] = v[static_cast<std::size_t>(m) * nl + k];
        }
    }
};

// ---------------------------------------------------------------------------------------------
class KroneckerOperator {
public:
    struct Term { double c; AssembledMatrix Ax, Ay; };

    KroneckerOperator(int nx, int ny) : nx_(nx), ny_(ny) {}

    void add(double c, const AssembledMatrix &Ax, const AssembledMatrix &Ay)
    {
        if (Ax.n != nx_ || Ay.n != ny_)
            throw std::invalid_argument("KroneckerOperator: a term needs matrices of sizes " + std::to_string(nx_) + " and "
                                        + std::to_string(ny_) + ", got " + std::to_string(Ax.n) + " and " + std::to_string(Ay.n));
        terms_.push_back(Term{c, Ax, Ay});
    }
    int nx() const { return nx_; }
    int ny() const { return ny_; }
    int dim() const { return nx_ * ny_; }
    const std::vector<Term> &terms() const { return terms_; }

    /// @brief out = sum_t c_t (Ax_t (x) Ay_t) u, that is  sum_t c_t Ax_t U Ay_t^T.
    void apply(const double *u, double *out) const
    {
        const std::size_t n = static_cast<std::size_t>(nx_) * ny_;
        const bool par = n > FEMD_OMP_THRESHOLD;
        (void) par;
        std::fill(out, out + n, 0.0);
        std::vector<double> T(n);
        for (const Term &t : terms_)
        {
            FEMD_OMP_FOR_IF(par)
            for (int i = 0; i < nx_; ++i)
                detail::band_matvec(t.Ay, u + static_cast<std::size_t>(i) * ny_, T.data() + static_cast<std::size_t>(i) * ny_);
            const AssembledMatrix &A = t.Ax;
            FEMD_OMP_FOR_IF(par)
            for (int i = 0; i < nx_; ++i)
            {
                double *o = out + static_cast<std::size_t>(i) * ny_;
                const double *row = A.band.data() + static_cast<std::size_t>(i) * A.w;
                const int lo = std::max(0, i - A.p), hi = std::min(nx_ - 1, i + A.p);
                for (int k = lo; k <= hi; ++k)
                {
                    const double c = t.c * row[k - i + A.p];
                    if (c == 0.0) continue;
                    const double *s = T.data() + static_cast<std::size_t>(k) * ny_;
                    for (int j = 0; j < ny_; ++j) o[j] += c * s[j];
                }
            }
            for (std::size_t k = 0; k < A.ov.size(); ++k)
            {
                double *o = out + static_cast<std::size_t>(A.oi[k]) * ny_;
                const double *s = T.data() + static_cast<std::size_t>(A.oj[k]) * ny_;
                const double c = t.c * A.ov[k];
                for (int j = 0; j < ny_; ++j) o[j] += c * s[j];
            }
        }
    }

private:
    int nx_, ny_;
    std::vector<Term> terms_;
};

// ---------------------------------------------------------------------------------------------
/// How the exact solver of KroneckerSolver treats one direction: reduced by real transforms, reduced
/// by a dense generalized eigenproblem, or kept, with banded solves for each mode of the other
/// direction.
enum class LineMode { Auto = 0, Transform = 1, Dense = 2, Banded = 3 };

struct KroneckerOptions {
    LineMode mode_x = LineMode::Auto, mode_y = LineMode::Auto;
    int dense_limit = 1000;         ///< Auto takes the dense reduction only up to this many unknowns in the direction
};

/**
 * @brief Solver of a Kronecker operator.
 *
 *   Product    one term: 1D solves in each direction.
 *   Direct     exact.  Each direction is reduced by transforms or by a dense eigenproblem, or one of
 *              them keeps banded solves (LineMode).  A singular operator with a one-dimensional null
 *              space (a pure Neumann or periodic problem) is solved for a consistent right-hand side.
 *   Transform  conjugate gradients with the transform preconditioner, for a symmetric positive
 *              (semi)definite operator.
 *   Gmres      GMRES preconditioned by the solver of the symmetric part, for a nonsymmetric operator
 *              that Direct cannot take.
 */
class KroneckerSolver {
public:
    enum class Method { Auto, Product, Transform, Direct, Gmres };

    using Line = KroneckerLine;
    using Options = KroneckerOptions;

    /**
     * @param ax, ay  the algebra of each direction for the transform preconditioner (TrigAlgebra)
     * @param periodic_x, periodic_y  whether the 1D matrices have periodic corners (for the 1D solvers)
     * @param lx, ly          the two directions for the transform reduction of the direct method
     *
     * Auto takes the product solve for one term, else the direct method when it applies (transforms
     * where the lines allow them, else a dense reduction of a direction of at most opt.dense_limit
     * unknowns with banded solves in the other), else conjugate gradients with the transform
     * preconditioner, or GMRES for a nonsymmetric operator.
     */
    KroneckerSolver(const KroneckerOperator &A, Method method, TrigAlgebra ax, TrigAlgebra ay, bool periodic_x, bool periodic_y,
                    double tol = 1e-12, int max_iter = 500, Line lx = Line(), Line ly = Line(), Options opt = Options())
        : A_(A), nx_(A.nx()), ny_(A.ny()), tol_(tol), max_iter_(max_iter)
    {
        if (A.terms().empty()) throw std::invalid_argument("KroneckerSolver: the operator has no terms");
        for (const KroneckerOperator::Term &t : A.terms())
            symmetric_ = symmetric_ && detail::asymmetry(t.Ax) <= 1e-12 && detail::asymmetry(t.Ay) <= 1e-12;
        method_ = method;
        if (method == Method::Auto)
        {
            if (A.terms().size() == 1) method_ = Method::Product;
            else
            {
                try { setup_direct(lx, ly, opt); method_ = Method::Direct; return; }
                catch (const std::invalid_argument &e) { direct_refusal_ = e.what(); clear_direct(); }
                method_ = symmetric_ ? Method::Transform : Method::Gmres;
            }
        }
        if (method_ == Method::Direct) { setup_direct(lx, ly, opt); return; }
        if (method_ == Method::Product)
        {
            if (A.terms().size() != 1)
                throw std::invalid_argument("KroneckerSolver: the product solve is for one term Ax (x) Ay; a sum of terms takes "
                                            "the direct or the transform method");
            const KroneckerOperator::Term &t = A.terms()[0];
            if (t.c == 0.0) throw std::invalid_argument("KroneckerSolver: the operator is zero");
            Sx_.reset(new LinearSolver(t.Ax, periodic_x));
            Sy_.reset(new LinearSolver(t.Ay, periodic_y));
            return;
        }
        if (method_ == Method::Gmres) { setup_gmres(ax, ay, periodic_x, periodic_y, lx, ly, opt); return; }
        setup_transform(ax, ay);
    }

    Method method() const { return method_; }
    /// @brief Why Auto did not take the direct method, or empty.
    const std::string &direct_refusal() const { return direct_refusal_; }
    /// @brief What the direct method does in a direction (0: x, 1: y); Auto when the method is another one.
    LineMode line_mode(int axis) const { return axis == 0 ? mode_x_ : mode_y_; }
    bool symmetric() const { return symmetric_; }
    int iterations() const { return last_.iterations; }
    double residual() const { return last_.residual; }
    bool converged() const { return last_.converged; }
    double tol() const { return tol_; }
    void set_tol(double t) { tol_ = t; }
    int max_iter() const { return max_iter_; }
    void set_max_iter(int m) { max_iter_ = m; }

    /// @brief Steps of iterative refinement added to every direct solve (chosen by the constructor from
    ///        the residual of a test solve: none when it is at rounding level).
    int refine() const { return refine_; }
    void set_refine(int steps)
    {
        if (steps < 0) throw std::invalid_argument("KroneckerSolver: refine must be nonnegative");
        refine_ = steps;
    }
    /// @brief The relative residual of the test solve of the direct method, without refinement.
    double test_residual() const { return test_residual_; }
    /// @brief The error of the direct method, without refinement, for a smooth solution of size one.
    double test_error() const { return test_error_; }

    /// @brief Whether the operator is singular, with the null vector nullspace().  solve() then removes
    ///        the component of the right-hand side along it (inconsistency() says how large it was) and
    ///        returns the solution x with  weight . x = 0.
    bool singular() const { return singular_; }
    /// @brief The null vector, of Euclidean norm one (empty for a regular operator).
    const std::vector<double> &nullspace() const { return null_; }
    /// @brief |z . b| / (|z| |b|) of the last solve, for the null vector z.
    double inconsistency() const { return inconsistency_; }
    /// @brief The weight w of the normalization  w . x = 0  (the null vector itself by default; the mass
    ///        matrix times the null vector gives the solution of zero mean).
    void set_null_weight(const std::vector<double> &w)
    {
        if (!singular_) throw std::logic_error("KroneckerSolver: the operator is not singular");
        if (w.size() != null_.size()) throw std::invalid_argument("KroneckerSolver::set_null_weight: wrong length");
        double wz = 0.0, ww = 0.0;
        for (std::size_t i = 0; i < w.size(); ++i) { wz += w[i] * null_[i]; ww += w[i] * w[i]; }
        if (!(std::abs(wz) > 1e-8 * std::sqrt(ww))) throw std::invalid_argument("KroneckerSolver::set_null_weight: the weight is orthogonal to the null vector");
        weight_ = w;
    }

    /// @brief z = one application of the solver as an approximate inverse: the exact solve for the product
    ///        and the direct methods (no refinement), the preconditioner for the transform method and for
    ///        GMRES.  For use as a preconditioner of another operator.
    void approximate_inverse(const double *r, double *z) const
    {
        const std::size_t n = static_cast<std::size_t>(nx_) * ny_;
        if (method_ == Method::Product) { product_apply(r, z); return; }
        if (method_ == Method::Direct) { std::copy(r, r + n, z); direct_apply(z); return; }
        if (method_ == Method::Gmres) { pre_->approximate_inverse(r, z); return; }
        precondition(r, z);
    }

    /// @brief z = P^{-1} r, the transform preconditioner alone.
    void precondition(const double *r, double *z) const
    {
        if (method_ != Method::Transform) throw std::logic_error("KroneckerSolver: the transform preconditioner belongs to the transform method");
        const std::size_t n = static_cast<std::size_t>(nx_) * ny_;
        std::copy(r, r + n, z);
        along_y(*fy_, z);
        along_x(*fx_, z);
        const long nl = static_cast<long>(n);
        FEMD_OMP_FOR_IF(n > detail::vector_par_threshold)
        for (long i = 0; i < nl; ++i) z[i] *= winv_[i];
        along_x(bx_ ? *bx_ : *fx_, z);
        along_y(by_ ? *by_ : *fy_, z);
    }

    /// @brief Solve A x = b.  x holds the initial guess on entry (the iterative methods) and the solution on return.
    void solve(const std::vector<double> &b, std::vector<double> &x)
    {
        const std::size_t n = static_cast<std::size_t>(nx_) * ny_;
        if (b.size() != n || x.size() != n) throw std::invalid_argument("KroneckerSolver::solve: wrong length");
        if (!singular_) { solve_core(b, x); return; }
        std::vector<double> c(b);                                   // the consistent part of b
        double zb = 0.0, bb = 0.0;
        for (std::size_t i = 0; i < n; ++i) { zb += null_[i] * b[i]; bb += b[i] * b[i]; }
        inconsistency_ = bb > 0.0 ? std::abs(zb) / std::sqrt(bb) : 0.0;
        for (std::size_t i = 0; i < n; ++i) c[i] -= zb * null_[i];
        solve_core(c, x);
        double wx = 0.0, wz = 0.0;
        for (std::size_t i = 0; i < n; ++i) { wx += weight_[i] * x[i]; wz += weight_[i] * null_[i]; }
        const double shift = wx / wz;
        for (std::size_t i = 0; i < n; ++i) x[i] -= shift * null_[i];
    }

private:
    KroneckerOperator A_;
    int nx_, ny_;
    double tol_;
    int max_iter_;
    Method method_ = Method::Transform;
    bool symmetric_ = true;
    std::unique_ptr<LinearSolver> Sx_, Sy_;
    std::vector<double> winv_;
    std::unique_ptr<TrigTransform> fx_, fy_, bx_, by_;
    krylov::CGResult last_;
    // the direct method: a reduction in each direction, or one reduction and banded solves in the other direction
    std::unique_ptr<detail::LineReduction> Dx_, Dy_;
    std::unique_ptr<detail::BandedModes> banded_;
    std::vector<double> dinv_;
    LineMode mode_x_ = LineMode::Auto, mode_y_ = LineMode::Auto;
    int refine_ = 0;
    double test_residual_ = 0.0, test_error_ = 0.0;
    std::string direct_refusal_;
    // a singular operator
    bool singular_ = false;
    std::vector<double> null_, weight_;
    double inconsistency_ = 0.0;
    // GMRES: the symmetric part and its solver
    std::unique_ptr<KroneckerOperator> sym_;
    std::unique_ptr<KroneckerSolver> pre_;

    void clear_direct()
    {
        Dx_.reset(); Dy_.reset(); banded_.reset(); dinv_.clear();
        mode_x_ = mode_y_ = LineMode::Auto;
        singular_ = false; null_.clear(); weight_.clear();
        refine_ = 0;
    }

    /// One solve of a regular system, or of a consistent singular one.
    void solve_core(const std::vector<double> &b, std::vector<double> &x)
    {
        const std::size_t n = static_cast<std::size_t>(nx_) * ny_;
        if (method_ == Method::Product)
        {
            product_apply(b.data(), x.data());
            last_ = krylov::CGResult();
            last_.converged = true;
            return;
        }
        if (method_ == Method::Direct)
        {
            x = b;
            direct_apply(x.data());
            if (refine_ > 0)
            {
                std::vector<double> r(n);
                for (int it = 0; it < refine_; ++it)                 // x += A^{-1} (b - A x)
                {
                    A_.apply(x.data(), r.data());
                    for (std::size_t i = 0; i < n; ++i) r[i] = b[i] - r[i];
                    direct_apply(r.data());
                    for (std::size_t i = 0; i < n; ++i) x[i] += r[i];
                }
            }
            last_ = krylov::CGResult();
            last_.converged = true;
            return;
        }
        auto op = [this](const std::vector<double> &in, std::vector<double> &out) { out.resize(in.size()); A_.apply(in.data(), out.data()); };
        if (method_ == Method::Gmres)
        {
            auto pre = [this](const std::vector<double> &in, std::vector<double> &out) { out.resize(in.size()); pre_->approximate_inverse(in.data(), out.data()); };
            const krylov::Result g = krylov::solve(op, pre, x, b, krylov::Method::GMRES, 50, max_iter_, tol_);
            last_ = krylov::CGResult();
            last_.iterations = g.iterations; last_.residual = g.residual; last_.converged = g.converged;
            return;
        }
        auto pre = [this](const std::vector<double> &in, std::vector<double> &out) { out.resize(in.size()); precondition(in.data(), out.data()); };
        last_ = krylov::cg(op, pre, x, b, max_iter_, tol_);
        if (last_.breakdown)
            throw std::runtime_error("KroneckerSolver: conjugate gradients broke down; the operator is not symmetric positive definite");
    }

    /// x = (Ax (x) Ay)^{-1} b / c by 1D solves along y, then along x.  The lines of a direction do not
    /// depend on each other and run in parallel, each with the bits of the serial solve.  The first
    /// line is solved before the others start (a solver may factor at its first solve).
    void product_apply(const double *b, double *x) const
    {
        const double c = A_.terms()[0].c;
        const std::size_t uy = static_cast<std::size_t>(ny_);
        const bool par = static_cast<std::size_t>(nx_) * uy > static_cast<std::size_t>(FEMD_OMP_THRESHOLD);
        (void)par;                                       // unused without OpenMP
        auto along_y = [&](int i) {
            const std::vector<double> row(b + static_cast<std::size_t>(i) * uy, b + static_cast<std::size_t>(i + 1) * uy);
            const std::vector<double> s = Sy_->solve(row);
            std::copy(s.begin(), s.end(), x + static_cast<std::size_t>(i) * uy);
        };
        if (nx_ > 0) along_y(0);
        FEMD_OMP_FOR_IF(par && Sy_->reentrant())
        for (int i = 1; i < nx_; ++i) along_y(i);
        auto along_x = [&](int j) {
            std::vector<double> col(static_cast<std::size_t>(nx_));
            for (int i = 0; i < nx_; ++i) col[i] = x[static_cast<std::size_t>(i) * uy + j];
            const std::vector<double> s = Sx_->solve(col);
            for (int i = 0; i < nx_; ++i) x[static_cast<std::size_t>(i) * uy + j] = s[i] / c;
        };
        if (ny_ > 0) along_x(0);
        FEMD_OMP_FOR_IF(par && Sx_->reentrant())
        for (int j = 1; j < ny_; ++j) along_x(j);
    }

    // ---- the transform method ----------------------------------------------------------------------
    void setup_transform(TrigAlgebra ax, TrigAlgebra ay)
    {
        if (!symmetric_)
            throw std::invalid_argument("KroneckerSolver: the transform method is conjugate gradients, for a symmetric operator; "
                                        "a nonsymmetric one takes the direct method or GMRES");
        // the eigenvalues of the preconditioner: sum_t c_t lam_x,t (k) lam_y,t (l)
        const std::size_t n = static_cast<std::size_t>(nx_) * ny_;
        winv_.assign(n, 0.0);
        for (const KroneckerOperator::Term &t : A_.terms())
        {
            const std::vector<double> lx = detail::trig_symbol(t.Ax, ax, "x"), ly = detail::trig_symbol(t.Ay, ay, "y");
            for (int k = 0; k < nx_; ++k)
                for (int l = 0; l < ny_; ++l) winv_[static_cast<std::size_t>(k) * ny_ + l] += t.c * lx[k] * ly[l];
        }
        // forward and backward transform of each algebra (the backward one only when it differs)
        auto transforms = [](int n, TrigAlgebra a, std::unique_ptr<TrigTransform> &f, std::unique_ptr<TrigTransform> &b) {
            const Trig fk = a == TrigAlgebra::Sine ? Trig::DST1 : a == TrigAlgebra::Cosine ? Trig::DCT2
                          : a == TrigAlgebra::SineCosine ? Trig::DST4 : a == TrigAlgebra::CosineSine ? Trig::DCT4 : Trig::R2HC;
            f.reset(new TrigTransform(n, fk));
            if (a == TrigAlgebra::Cosine) b.reset(new TrigTransform(n, Trig::DCT3));
            if (a == TrigAlgebra::Fourier) b.reset(new TrigTransform(n, Trig::HC2R));
        };
        transforms(nx_, ax, fx_, bx_);
        transforms(ny_, ay, fy_, by_);
        double lmin = std::numeric_limits<double>::infinity(), lmax = 0.0;
        for (double v : winv_) { lmin = std::min(lmin, v); lmax = std::max(lmax, v); }
        if (!(lmin > 1e-13 * lmax))
        {
            // one vanishing eigenvalue and the others positive: a singular operator (the constants of a pure
            // Neumann problem).  The preconditioner leaves that mode out.
            std::size_t tiny = 0, at = 0;
            for (std::size_t i = 0; i < n; ++i) if (std::abs(winv_[i]) <= 1e-11 * lmax) { ++tiny; at = i; }
            if (!(lmin >= -1e-11 * lmax) || tiny != 1)
                throw std::invalid_argument("KroneckerSolver: the transform preconditioner is not positive definite (its smallest "
                                            "eigenvalue is " + std::to_string(lmin) + "); the operator must be symmetric positive "
                                            "definite, or positive semidefinite with one null vector");
            singular_ = true;
            winv_[at] = std::numeric_limits<double>::infinity();     // its inverse below is zero
        }
        const double scale = fx_->scale() * fy_->scale();
        for (double &v : winv_) v = 1.0 / (v * scale);
        if (singular_) find_null();
    }

    // ---- GMRES --------------------------------------------------------------------------------------
    static AssembledMatrix symmetric_part(const AssembledMatrix &A)
    {
        AssembledMatrix S(A.n, A.p);
        for (int i = 0; i < A.n; ++i)
            for (int j = std::max(0, i - A.p); j <= std::min(A.n - 1, i + A.p); ++j)
            {
                const double v = 0.5 * A.band[static_cast<std::size_t>(i) * A.w + (j - i + A.p)];
                S.add(i, j, v);
                S.add(j, i, v);
            }
        for (std::size_t k = 0; k < A.ov.size(); ++k) { S.add(A.oi[k], A.oj[k], 0.5 * A.ov[k]); S.add(A.oj[k], A.oi[k], 0.5 * A.ov[k]); }
        return S;
    }
    static double largest(const AssembledMatrix &A)
    {
        double m = 0.0;
        for (double v : A.band) m = std::max(m, std::abs(v));
        for (double v : A.ov) m = std::max(m, std::abs(v));
        return m;
    }
    void setup_gmres(TrigAlgebra ax, TrigAlgebra ay, bool periodic_x, bool periodic_y, const Line &lx, const Line &ly, const Options &opt)
    {
        // the preconditioner: the terms with the symmetric parts of their matrices (a term whose matrix is
        // skew in a direction, an advection term, drops out)
        sym_.reset(new KroneckerOperator(nx_, ny_));
        for (const KroneckerOperator::Term &t : A_.terms())
        {
            AssembledMatrix sx = symmetric_part(t.Ax), sy = symmetric_part(t.Ay);
            if (largest(sx) <= 1e-12 * largest(t.Ax) || largest(sy) <= 1e-12 * largest(t.Ay)) continue;
            sym_->add(t.c, sx, sy);
        }
        if (sym_->terms().empty())
            throw std::invalid_argument("KroneckerSolver: the operator has no symmetric part to precondition GMRES with");
        for (const KroneckerOperator::Term &t : sym_->terms())
            if (detail::asymmetry(t.Ax) > 1e-12 || detail::asymmetry(t.Ay) > 1e-12)
                throw std::logic_error("KroneckerSolver: the symmetric part is not symmetric");
        try { pre_.reset(new KroneckerSolver(*sym_, Method::Auto, ax, ay, periodic_x, periodic_y, tol_, max_iter_, lx, ly, opt)); }
        catch (const std::invalid_argument &e)
        {
            throw std::invalid_argument(std::string("KroneckerSolver: GMRES needs a solver of the symmetric part of the operator, and that failed: ") + e.what());
        }
        if (pre_->singular())
            throw std::invalid_argument("KroneckerSolver: the symmetric part of a nonsymmetric operator is singular; this is not supported");
    }

    // ---- the direct method ---------------------------------------------------------------------------
    static bool same(const AssembledMatrix &A, const AssembledMatrix &B)
    {
        return A.n == B.n && A.p == B.p && A.band == B.band && A.oi == B.oi && A.oj == B.oj && A.ov == B.ov;
    }

    /// The matrices of one direction.
    struct Dir {
        std::vector<const AssembledMatrix *> mats, distinct;
        std::vector<int> which;                                      // term -> distinct matrix
        bool symmetric = true, corners = false;
        bool reducible() const { return symmetric && distinct.size() <= 2; }
    };
    static Dir describe(const std::vector<const AssembledMatrix *> &mats)
    {
        Dir D;
        D.mats = mats;
        D.which.resize(mats.size());
        for (std::size_t t = 0; t < mats.size(); ++t)
        {
            std::size_t d = 0;
            while (d < D.distinct.size() && !same(*D.distinct[d], *mats[t])) ++d;
            if (d == D.distinct.size())
            {
                D.distinct.push_back(mats[t]);
                D.symmetric = D.symmetric && detail::asymmetry(*mats[t]) <= 1e-12;
                D.corners = D.corners || !mats[t]->ov.empty();
            }
            D.which[t] = static_cast<int>(d);
        }
        return D;
    }

    /// The simultaneous diagonalization of the matrices of one direction, by transforms or dense, and
    /// for each term whether its matrix is the reference (factor 1) or the other one (factor lambda).
    static std::unique_ptr<detail::LineReduction> reduce(const Dir &D, const Line &l, LineMode mode, const char *axis, std::vector<int> &is_ref)
    {
        if (!D.symmetric)
            throw std::invalid_argument(std::string("KroneckerSolver: the ") + axis + " direction has a nonsymmetric matrix; it cannot be "
                                        "reduced, only kept with banded solves");
        if (D.distinct.size() > 2)
            throw std::invalid_argument(std::string("KroneckerSolver: a direction is reduced with at most two different matrices "
                                                    "(mass and stiffness); the ") + axis + " direction has " + std::to_string(D.distinct.size()));
        if (mode == LineMode::Transform && l.ends == 0)
            throw std::invalid_argument(std::string("KroneckerSolver: no transform reduction in the ") + axis + " direction: it needs Lagrange "
                                        "elements, periodic splines or splines with reflection end conditions, on a uniform mesh");
        // the reference is the better conditioned of the two (the mass matrix, in practice)
        std::unique_ptr<detail::LineReduction> best;
        if (mode == LineMode::Transform)
        {
            for (std::size_t ref = 0; ref < D.distinct.size(); ++ref)
            {
                const AssembledMatrix *other = D.distinct.size() == 2 ? D.distinct[1 - ref] : nullptr;
                std::unique_ptr<detail::LineReduction> R(new detail::LineDiagonalization(l, *D.distinct[ref], other, axis));
                if (!R->positive() || (best && R->min_pivot() <= best->min_pivot())) continue;
                is_ref.resize(D.mats.size());
                for (std::size_t t = 0; t < D.mats.size(); ++t) is_ref[t] = D.which[t] == static_cast<int>(ref);
                best = std::move(R);
            }
        }
        else
        {
            int ref = -1;
            double pivot = 0.0;
            for (std::size_t r = 0; r < D.distinct.size(); ++r)
            {
                const detail::DenseDiagonalization test(*D.distinct[r], nullptr, true);
                if (test.positive() && test.min_pivot() > pivot) { pivot = test.min_pivot(); ref = static_cast<int>(r); }
            }
            if (ref >= 0)
            {
                best.reset(new detail::DenseDiagonalization(*D.distinct[ref], D.distinct.size() == 2 ? D.distinct[1 - ref] : nullptr));
                is_ref.resize(D.mats.size());
                for (std::size_t t = 0; t < D.mats.size(); ++t) is_ref[t] = D.which[t] == ref;
            }
        }
        if (best && best->positive()) return best;
        throw std::invalid_argument(std::string("KroneckerSolver: a direction is reduced with a positive definite matrix (the mass "
                                                "matrix) among its matrices; the ") + axis + " direction has none");
    }

    void setup_direct(const Line &lx, const Line &ly, const Options &opt)
    {
        std::vector<const AssembledMatrix *> mx, my;
        for (const KroneckerOperator::Term &t : A_.terms()) { mx.push_back(&t.Ax); my.push_back(&t.Ay); }
        const Dir X = describe(mx), Y = describe(my);
        std::vector<int> rx, ry;
        std::unique_ptr<detail::LineReduction> Rx, Ry;
        LineMode ox = opt.mode_x, oy = opt.mode_y;
        if (ox == LineMode::Banded && oy == LineMode::Banded)
            throw std::invalid_argument("KroneckerSolver: one direction at least must be reduced (transform or dense)");
        std::string whyx, whyy;
        auto attempt = [](const Dir &D, const Line &l, LineMode mode, const char *axis, std::vector<int> &is_ref, std::string &why) {
            std::unique_ptr<detail::LineReduction> R;
            try { R = reduce(D, l, mode, axis, is_ref); }
            catch (const std::invalid_argument &e) { why = e.what(); }
            return R;
        };
        // what was asked for
        if (ox == LineMode::Transform || ox == LineMode::Dense) Rx = reduce(X, lx, ox, "x", rx);
        if (oy == LineMode::Transform || oy == LineMode::Dense) Ry = reduce(Y, ly, oy, "y", ry);
        // transforms where the lines allow them
        if (ox == LineMode::Auto && lx.ends != 0 && X.reducible()) Rx = attempt(X, lx, LineMode::Transform, "x", rx, whyx);
        if (oy == LineMode::Auto && ly.ends != 0 && Y.reducible()) Ry = attempt(Y, ly, LineMode::Transform, "y", ry, whyy);
        auto dense_ok = [&](const Dir &D, int n) { return D.reducible() && n <= opt.dense_limit; };
        const bool keep_x = ox == LineMode::Banded || (ox == LineMode::Auto && !Rx);      // x has no reduction so far
        const bool keep_y = oy == LineMode::Banded || (oy == LineMode::Auto && !Ry);
        if (keep_x && keep_y)
        {
            // no reduction yet: a dense one in the shorter direction that allows it, banded solves in the other
            const bool dx = ox == LineMode::Auto && dense_ok(X, nx_), dy = oy == LineMode::Auto && dense_ok(Y, ny_);
            const bool bx = !X.corners, by = !Y.corners;                                   // may keep banded solves
            if (dx && by && (!(dy && bx) || nx_ <= ny_)) Rx = reduce(X, lx, LineMode::Dense, "x", rx);
            else if (dy && bx) Ry = reduce(Y, ly, LineMode::Dense, "y", ry);
            else if (dx && dy) { Rx = reduce(X, lx, LineMode::Dense, "x", rx); Ry = reduce(Y, ly, LineMode::Dense, "y", ry); }
            else
            {
                auto reason = [&](const Dir &D, const std::string &why, int n, bool other_banded) {
                    if (!D.symmetric) return std::string("it has a nonsymmetric matrix, so it cannot be reduced");
                    if (D.distinct.size() > 2) return "it has " + std::to_string(D.distinct.size()) + " different matrices, so it cannot be reduced";
                    std::string s = why.empty() ? std::string("its space has no transform reduction") : why;
                    if (n > opt.dense_limit)
                        s += ", and it is too long for a dense reduction (" + std::to_string(n) + " unknowns, dense_limit " + std::to_string(opt.dense_limit) + ")";
                    else if (!other_banded) s += ", and the other direction cannot keep banded solves (periodic corner entries)";
                    return s;
                };
                throw std::invalid_argument("KroneckerSolver: no exact method applies.  x: " + reason(X, whyx, nx_, by) + ".  y: "
                                            + reason(Y, whyy, ny_, bx) + ".");
            }
        }
        // one direction reduced: the other keeps banded solves when it can, else it is reduced too
        if (Rx && !Ry && (oy == LineMode::Auto) && Y.corners)
        {
            if (!dense_ok(Y, ny_)) throw std::invalid_argument("KroneckerSolver: the y direction is periodic without a transform reduction, and too long for a dense one");
            Ry = reduce(Y, ly, LineMode::Dense, "y", ry);
        }
        if (Ry && !Rx && (ox == LineMode::Auto) && X.corners)
        {
            if (!dense_ok(X, nx_)) throw std::invalid_argument("KroneckerSolver: the x direction is periodic without a transform reduction, and too long for a dense one");
            Rx = reduce(X, lx, LineMode::Dense, "x", rx);
        }
        auto mode_of = [](const std::unique_ptr<detail::LineReduction> &R) {
            return !R ? LineMode::Banded : std::string(R->name()) == "dense" ? LineMode::Dense : LineMode::Transform;
        };
        mode_x_ = mode_of(Rx); mode_y_ = mode_of(Ry);
        const std::size_t n = static_cast<std::size_t>(nx_) * ny_;
        if (Rx && Ry)
        {
            const std::vector<double> &lamx = Rx->eigenvalues(), &lamy = Ry->eigenvalues();
            std::vector<double> d(n, 0.0);
            for (std::size_t t = 0; t < A_.terms().size(); ++t)
            {
                const double c = A_.terms()[t].c;
                for (int k = 0; k < nx_; ++k)
                {
                    const double a = c * (rx[t] ? 1.0 : lamx[k]);
                    for (int l = 0; l < ny_; ++l) d[static_cast<std::size_t>(k) * ny_ + l] += a * (ry[t] ? 1.0 : lamy[l]);
                }
            }
            double dmax = 0.0;
            for (double v : d) dmax = std::max(dmax, std::abs(v));
            std::size_t tiny = 0;
            for (double &v : d)
            {
                if (std::abs(v) <= 1e-12 * dmax) { ++tiny; v = 0.0; }
                else v = 1.0 / v;
            }
            if (tiny > 1)
                throw std::invalid_argument("KroneckerSolver: the operator is singular with " + std::to_string(tiny) + " vanishing eigenvalues; "
                                            "one null vector at most is handled");
            singular_ = tiny == 1;
            dinv_ = std::move(d);
        }
        else
        {
            const bool bx = !Rx;                                                           // x keeps banded solves
            const detail::LineReduction &R = bx ? *Ry : *Rx;
            const std::vector<int> &ref = bx ? ry : rx;
            const int nm = R.size();
            const std::vector<double> &lam = R.eigenvalues();
            std::vector<double> weights(A_.terms().size() * static_cast<std::size_t>(nm));
            for (std::size_t t = 0; t < A_.terms().size(); ++t)
                for (int m = 0; m < nm; ++m) weights[t * nm + m] = A_.terms()[t].c * (ref[t] ? 1.0 : lam[m]);
            banded_.reset(new detail::BandedModes(bx ? X.mats : Y.mats, weights, nm));
            const std::vector<int> sing = banded_->singular_modes();
            if (sing.size() > 1)
                throw std::invalid_argument("KroneckerSolver: the operator is singular with " + std::to_string(sing.size()) + " singular modes; "
                                            "one null vector at most is handled");
            singular_ = sing.size() == 1;
        }
        if (singular_ && !symmetric_)
            throw std::invalid_argument("KroneckerSolver: a singular nonsymmetric operator is not supported");
        Dx_ = std::move(Rx); Dy_ = std::move(Ry);
        method_ = Method::Direct;
        if (singular_) find_null();
        // one solve as a test: the method is exact, so the residual must be at rounding level
        std::vector<double> u(n), b(n), r(n);
        for (std::size_t i = 0; i < n; ++i) u[i] = std::sin(0.7 * static_cast<double>(i % 1013) + 0.3 * static_cast<double>(i % 7));
        A_.apply(u.data(), b.data());
        std::vector<double> x = b;
        direct_apply(x.data());
        A_.apply(x.data(), r.data());
        double rn = 0.0, bn = 0.0;
        for (std::size_t i = 0; i < n; ++i) { rn = std::max(rn, std::abs(r[i] - b[i])); bn = std::max(bn, std::abs(b[i])); }
        test_residual_ = rn / bn;
        // a second test with a smooth solution, whose right-hand side is small against ||A|| ||u||: the error
        // of the solve shows there what rounding does to the low frequencies of an ill-conditioned operator
        // (a pure stiffness matrix on a fine mesh).  Above 1e-13, every solve gets a step of refinement.
        const double pi = std::acos(-1.0);
        for (int i = 0; i < nx_; ++i)
            for (int j = 0; j < ny_; ++j)
                u[static_cast<std::size_t>(i) * ny_ + j] = std::sin(pi * (i + 0.5) / nx_) * std::sin(pi * (j + 0.5) / ny_);
        A_.apply(u.data(), b.data());
        x = b;
        direct_apply(x.data());
        for (std::size_t i = 0; i < n; ++i) x[i] -= u[i];
        if (singular_)                                                                     // the error apart from the null vector
        {
            double zx = 0.0;
            for (std::size_t i = 0; i < n; ++i) zx += null_[i] * x[i];
            for (std::size_t i = 0; i < n; ++i) x[i] -= zx * null_[i];
        }
        double en = 0.0;
        for (std::size_t i = 0; i < n; ++i) en = std::max(en, std::abs(x[i]));
        test_error_ = en;
        refine_ = (en <= 1e-13) ? 0 : 1;
        if (!(rn <= 1e-8 * bn))
        {
            clear_direct();
            std::ostringstream msg;
            msg.precision(2);
            msg << std::scientific << "KroneckerSolver: the direct solver failed its test solve (relative residual " << rn / bn << ")";
            throw std::invalid_argument(msg.str());
        }
    }

    /// The null vector of a singular operator: the difference of two solutions of one system.
    void find_null()
    {
        const std::size_t n = static_cast<std::size_t>(nx_) * ny_;
        std::vector<double> r(n), b(n), x(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) r[i] = 1.0 + 0.5 * std::sin(1.3 * static_cast<double>(i % 911) + 0.7 * static_cast<double>(i % 13));
        A_.apply(r.data(), b.data());
        const double keep_tol = tol_;
        const int keep_refine = refine_;
        tol_ = std::min(tol_, 1e-13);
        refine_ = 1;
        singular_ = false;                                                                 // solve_core, not solve
        solve_core(b, x);
        singular_ = true;
        tol_ = keep_tol; refine_ = keep_refine;
        double zz = 0.0, rr = 0.0, bmax = 0.0;
        for (std::size_t i = 0; i < n; ++i) { x[i] = r[i] - x[i]; zz += x[i] * x[i]; rr += r[i] * r[i]; bmax = std::max(bmax, std::abs(b[i])); }
        if (!(zz > 1e-16 * rr))
            throw std::invalid_argument("KroneckerSolver: the operator looks singular, but no null vector was found");
        const double inv = 1.0 / std::sqrt(zz);
        for (double &v : x) v *= inv;
        A_.apply(x.data(), b.data());
        double az = 0.0;
        for (double v : b) az = std::max(az, std::abs(v));
        if (!(az <= 1e-7 * bmax))
            throw std::invalid_argument("KroneckerSolver: the operator looks singular, but its null vector could not be computed");
        null_ = x;
        weight_ = x;
    }

    /// z <- A^{-1} z (the pseudo-inverse for a singular operator).
    void direct_apply(double *z) const
    {
        const std::size_t n = static_cast<std::size_t>(nx_) * ny_;
        const bool par = n > FEMD_OMP_THRESHOLD;
        (void) par;
        if (Dx_ && Dy_)                                             // (Vx (x) Vy) D^{-1} (Vx (x) Vy)^T
        {
            Dy_->rows(z, nx_, true);
            Dx_->cols(z, ny_, true);
            const long nl = static_cast<long>(n);
            FEMD_OMP_FOR_IF(n > detail::vector_par_threshold)
            for (long i = 0; i < nl; ++i) z[i] *= dinv_[i];
            Dx_->cols(z, ny_, false);
            Dy_->rows(z, nx_, false);
        }
        else if (Dy_)                                               // y reduced: for each of its modes l a banded solve along x
        {
            Dy_->rows(z, nx_, true);
            FEMD_OMP_PARALLEL_IF(par)
            {
            std::vector<double> col(static_cast<std::size_t>(nx_));
            FEMD_OMP_FOR
            for (int l = 0; l < ny_; ++l)
            {
                for (int i = 0; i < nx_; ++i) col[i] = z[static_cast<std::size_t>(i) * ny_ + l];
                banded_->solve(l, col.data(), 1);
                for (int i = 0; i < nx_; ++i) z[static_cast<std::size_t>(i) * ny_ + l] = col[i];
            }
            }
            Dy_->rows(z, nx_, false);
        }
        else                                                        // x reduced: for each of its modes k a banded solve along y
        {
            Dx_->cols(z, ny_, true);
            FEMD_OMP_FOR_IF(par)
            for (int k = 0; k < nx_; ++k) banded_->solve(k, z + static_cast<std::size_t>(k) * ny_, 1);
            Dx_->cols(z, ny_, false);
        }
    }

    void along_y(const TrigTransform &t, double *z) const
    {
        FEMD_OMP_FOR_IF(static_cast<std::size_t>(nx_) * ny_ > FEMD_OMP_THRESHOLD)
        for (int i = 0; i < nx_; ++i) t.apply(z + static_cast<std::size_t>(i) * ny_);
    }
    void along_x(const TrigTransform &t, double *z) const
    {
        FEMD_OMP_PARALLEL_IF(static_cast<std::size_t>(nx_) * ny_ > FEMD_OMP_THRESHOLD)
        {
        std::vector<double> col(static_cast<std::size_t>(nx_));
        FEMD_OMP_FOR
        for (int j = 0; j < ny_; ++j)
        {
            for (int i = 0; i < nx_; ++i) col[i] = z[static_cast<std::size_t>(i) * ny_ + j];
            t.apply(col.data());
            for (int i = 0; i < nx_; ++i) z[static_cast<std::size_t>(i) * ny_ + j] = col[i];
        }
        }
    }
};

// ---------------------------------------------------------------------------------------------
/**
 * @brief An operator with variable coefficients on a tensor space, applied without a matrix:
 *
 *     (A u, v) = sum_t  int c_t(x, y)  d_x^{ax_t} d_y^{ay_t} u   d_x^{bx_t} d_y^{by_t} v ,
 *
 * with each coefficient given at the tensor quadrature points.  A product is values(), a
 * multiplication at the points and load(), each two 1D passes, so it costs
 * O(points per direction squared) operations per distinct pair of derivative orders.
 */
class QuadratureOperator {
public:
    struct Term { std::vector<double> c; int ax, ay, bx, by; };

    explicit QuadratureOperator(const TensorSpace &W) : W_(&W) {}

    void add(std::vector<double> c, int ax, int ay, int bx, int by)
    {
        if (c.size() != static_cast<std::size_t>(W_->nqx()) * W_->nqy())
            throw std::invalid_argument("QuadratureOperator: a coefficient needs one value for each quadrature point ("
                                        + std::to_string(W_->nqx()) + " x " + std::to_string(W_->nqy()) + ")");
        for (int m : {ax, ay, bx, by})
            if (m < 0 || m > W_->nder())
                throw std::invalid_argument("QuadratureOperator: derivative order " + std::to_string(m) + " is not tabulated (0.."
                                            + std::to_string(W_->nder()) + ")");
        terms_.push_back(Term{std::move(c), ax, ay, bx, by});
    }
    const TensorSpace &space() const { return *W_; }
    int dim() const { return W_->dim(); }
    const std::vector<Term> &terms() const { return terms_; }

    void apply(const double *u, double *out) const
    {
        const std::size_t n = static_cast<std::size_t>(W_->dim()), nq = static_cast<std::size_t>(W_->nqx()) * W_->nqy();
        std::fill(out, out + n, 0.0);
        // the values of each derivative of u are computed once, and each derivative of v is loaded once
        std::vector<std::pair<int, int>> tests;
        std::vector<std::vector<double>> F;
        std::vector<char> done(terms_.size(), 0);
        std::vector<double> E(nq), t(n);
        for (std::size_t a = 0; a < terms_.size(); ++a)
        {
            if (done[a]) continue;
            W_->values(u, terms_[a].ax, terms_[a].ay, E.data());
            for (std::size_t b = a; b < terms_.size(); ++b)
            {
                const Term &T = terms_[b];
                if (done[b] || T.ax != terms_[a].ax || T.ay != terms_[a].ay) continue;
                done[b] = 1;
                std::size_t k = 0;
                while (k < tests.size() && tests[k] != std::make_pair(T.bx, T.by)) ++k;
                if (k == tests.size()) { tests.emplace_back(T.bx, T.by); F.emplace_back(nq, 0.0); }
                double *f = F[k].data();
                const double *c = T.c.data();
                const long nql = static_cast<long>(nq);
                FEMD_OMP_FOR_IF(nq > detail::vector_par_threshold)
                for (long i = 0; i < nql; ++i) f[i] += c[i] * E[i];
            }
        }
        for (std::size_t k = 0; k < tests.size(); ++k)
        {
            W_->load(F[k].data(), tests[k].first, tests[k].second, t.data());
            for (std::size_t i = 0; i < n; ++i) out[i] += t[i];
        }
    }

private:
    const TensorSpace *W_;
    std::vector<Term> terms_;
};

/**
 * @brief Conjugate gradients for a QuadratureOperator (symmetric positive definite), preconditioned
 *        by one application of a KroneckerSolver of a constant-coefficient operator of the same kind:
 *        the exact solve of the direct or product method, or the transform preconditioner.
 */
class QuadratureSolver {
public:
    QuadratureSolver(const QuadratureOperator &A, const KroneckerSolver &P, double tol = 1e-12, int max_iter = 500)
        : A_(&A), P_(&P), tol_(tol), max_iter_(max_iter) {}

    int iterations() const { return last_.iterations; }
    double residual() const { return last_.residual; }
    bool converged() const { return last_.converged; }
    double tol() const { return tol_; }
    void set_tol(double t) { tol_ = t; }

    /// @brief Solve A x = b.  x holds the initial guess on entry and the solution on return.
    void solve(const std::vector<double> &b, std::vector<double> &x)
    {
        if (b.size() != static_cast<std::size_t>(A_->dim()) || x.size() != b.size())
            throw std::invalid_argument("QuadratureSolver::solve: wrong length");
        auto op = [this](const std::vector<double> &in, std::vector<double> &out) { out.resize(in.size()); A_->apply(in.data(), out.data()); };
        auto pre = [this](const std::vector<double> &in, std::vector<double> &out) { out.resize(in.size()); P_->approximate_inverse(in.data(), out.data()); };
        last_ = krylov::cg(op, pre, x, b, max_iter_, tol_);
        if (last_.breakdown)
            throw std::runtime_error("QuadratureSolver: conjugate gradients broke down; the operator or the preconditioner is not "
                                     "symmetric positive definite");
    }

private:
    const QuadratureOperator *A_;
    const KroneckerSolver *P_;
    double tol_;
    int max_iter_;
    krylov::CGResult last_;
};

} // namespace femd

#endif // FEMD_TENSOR_TENSOR_SPACE_HPP
