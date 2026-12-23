//
//  trig_solver.hpp  --  sine and cosine transform solvers for banded matrices that are Toeplitz
//  away from the two ends (EXPERIMENTAL).
//
//  A symmetric matrix A assembled from a constant-coefficient form on a uniform grid with a
//  shift-invariant basis (smooth splines, P1 elements) has the same stencil t_{-p..p} in every
//  row except a few at each end, where the boundary functions and the boundary conditions enter.
//  Write
//
//      A = T + U E U^T ,
//
//  where T is the matrix of the same stencil in a trigonometric matrix algebra,
//
//      Sine   :  T_ij = t_{i-j} - t_{i+j+2} - t_{2n-i-j}        (the tau algebra, diagonalized by DST-I)
//      Cosine :  T_ij = t_{i-j} + t_{i+j+1} + t_{2n-1-i-j}      (diagonalized by DCT-II)
//
//  with eigenvalues the symbol f(theta) = t_0 + 2 sum_k t_k cos(k theta) at theta_m = pi m/(n+1),
//  m = 1..n (Sine) or theta_m = pi m/n, m = 0..n-1 (Cosine), U selects the r_L first and r_R last
//  unknowns, and E = blockdiag(E_L, E_R) holds the difference there.  Then, by the
//  Sherman-Morrison-Woodbury formula,
//
//      A^{-1} b = y - Z (I + E U^T Z)^{-1} E U^T y ,     y = T^{-1} b ,   Z = T^{-1} U .
//
//  A solve is two transforms of length n and O(n (r_L + r_R)) further work; nothing is factored
//  but a dense matrix of order r_L + r_R, a few times the degree.
//
//  Everything is measured from the entries: the stencil is the mean over the interior rows, the
//  end blocks are the rows that differ from T, and a matrix whose interior is not Toeplitz to the
//  tolerance (a graded grid, a variable coefficient, a block stencil as for Lagrange elements of
//  degree two or more) is refused with the row and the defect.
//
//  Accuracy.  The transform inverts the Toeplitz idealization of the interior.  On a mesh that is
//  uniform to rounding (Mesh1D::is_uniform_to_rounding) the basis tables are the same in every
//  interior cell, the interior rows are equal to the last bit and nothing is idealized.  On a mesh
//  that is uniform only to some larger tolerance the assembled interior differs from the mean
//  stencil by that much, and one step of iterative refinement with the assembled matrix removes
//  the difference at the cost of a second solve.  refine < 0 (the default) measures the backward
//  error of one solve and refines only when it is above 1e-14.
//  The Toeplitz tolerance is 1e-9, which a uniform grid of up to about ten million cells meets.
//
#ifndef FEMD_SOLVE_TRIG_SOLVER_HPP
#define FEMD_SOLVE_TRIG_SOLVER_HPP

#include "femd/fft/trig.hpp"
#include "femd/forms/assembly.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace femd {

namespace detail {
/// A sum with a running compensation (Neumaier), exact to rounding of the result for the short and
/// the long sums below, where a plain sum would lose the small symbol values at low frequencies.
struct CompensatedSum {
    double s = 0.0, c = 0.0;
    void add(double x)
    {
        const double t = s + x;
        c += (std::abs(s) >= std::abs(x)) ? (s - t) + x : (x - t) + s;
        s = t;
    }
    double value() const { return s + c; }
};
} // namespace detail

class ToeplitzTrigSolver {
public:
    enum class Kind { Sine, Cosine };

    /**
     * @param Ain     the assembled matrix: symmetric, no periodic corner entries
     * @param kind    Sine (DST-I) or Cosine (DCT-II)
     * @param refine  steps of iterative refinement per solve; negative: chosen by measurement
     * @param tol     relative tolerance of the Toeplitz test and of the symmetry test
     */
    ToeplitzTrigSolver(const AssembledMatrix &Ain, Kind kind, int refine = -1, double tol = 1e-9)
        : n_(Ain.n), kind_(kind)
    {
        const char *name = (kind == Kind::Sine) ? "sine" : "cosine";
        for (double v : Ain.ov)
            if (v != 0.0)
                throw std::invalid_argument(std::string("LinearSolver: the ") + name + " backend cannot take periodic corner "
                                            "entries; a periodic matrix goes to the circulant (FFT) backend");
        // ---- the band the entries reach, and the scale ---------------------------------------
        double scale = 0.0;
        int p = 0;
        for (int i = 0; i < n_; ++i)
            for (int off = -Ain.p; off <= Ain.p; ++off)
            {
                const int j = i + off;
                if (j < 0 || j >= n_) continue;
                const double v = Ain.band[static_cast<std::size_t>(i) * Ain.w + (off + Ain.p)];
                if (v != 0.0) { scale = std::max(scale, std::abs(v)); p = std::max(p, std::abs(off)); }
            }
        if (scale == 0.0) throw std::invalid_argument(std::string("LinearSolver: the ") + name + " backend got the zero matrix");
        p_ = p;
        w_ = 2 * p + 1;
        const int cmax = 3 * p + 2;                       // the largest end block accepted
        if (n_ < 2 * cmax + 2 * p + 2)
            throw std::invalid_argument(std::string("LinearSolver: the ") + name + " backend needs at least "
                                        + std::to_string(2 * cmax + 2 * p + 2) + " unknowns for half-bandwidth "
                                        + std::to_string(p) + ", got " + std::to_string(n_));
        // ---- a copy of the band, for the residuals of the refinement and the tests below -----
        a_.assign(static_cast<std::size_t>(n_) * w_, 0.0);
        for (int i = 0; i < n_; ++i)
            for (int off = -p; off <= p; ++off)
            {
                const int j = i + off;
                if (j >= 0 && j < n_) a_[static_cast<std::size_t>(i) * w_ + (off + p)] = Ain.band[static_cast<std::size_t>(i) * Ain.w + (off + Ain.p)];
            }
        // ---- symmetry -------------------------------------------------------------------------
        double asym = 0.0;
        for (int i = 0; i < n_; ++i)
            for (int off = 1; off <= p && i + off < n_; ++off) asym = std::max(asym, std::abs(at(i, i + off) - at(i + off, i)));
        if (asym > tol * scale)
        {
            std::ostringstream msg;
            msg.precision(2);
            msg << std::scientific << "LinearSolver: the " << name << " backend needs a symmetric matrix (relative asymmetry "
                << asym / scale << ")";
            throw std::invalid_argument(msg.str());
        }
        // ---- the stencil of the middle row, then the rows at each end that differ from T -----
        const int i0 = n_ / 2;
        t_.assign(static_cast<std::size_t>(p) + 1, 0.0);
        for (int k = 0; k <= p; ++k) t_[k] = 0.5 * (at(i0, i0 + k) + at(i0, i0 - k));
        const double thr = tol * scale;
        int rl = 0, rr = 0, bad_row = -1;
        double bad = 0.0;
        for (int i = i0; i >= 0; --i)
        {
            const double d = row_defect(i);
            if (d > thr) { rl = i + 1; bad_row = i; bad = d; break; }
        }
        if (rl <= cmax)
            for (int i = i0; i < n_; ++i)
            {
                const double d = row_defect(i);
                if (d > thr) { rr = n_ - i; bad_row = i; bad = d; break; }
            }
        if (rl > cmax || rr > cmax)
        {
            std::ostringstream msg;
            msg.precision(2);
            msg << std::scientific << "LinearSolver: matrix is not Toeplitz away from its ends (row " << bad_row + 1 << " of "
                << n_ << " differs from the stencil of row " << i0 + 1 << " by a relative defect " << bad / scale
                << ", tolerance " << tol << "); the " << name << " backend needs a uniform grid, a shift-invariant basis "
                   "with one function per cell and constant coefficients";
            throw std::invalid_argument(msg.str());
        }
        // the Hankel part of T reaches the first p - 1 (Sine) or p (Cosine) rows at each end
        rl_ = std::max(rl, p);
        rr_ = std::max(rr, p);
        // ---- the stencil as the mean over the interior rows, and the defect left ---------------
        {
            std::vector<detail::CompensatedSum> s(static_cast<std::size_t>(p) + 1);
            const int lo = rl_ + p, hi = n_ - rr_ - p;                 // rows whose whole band is interior
            for (int i = lo; i < hi; ++i)
                for (int k = 0; k <= p; ++k) { s[k].add(0.5 * at(i, i + k)); s[k].add(0.5 * at(i, i - k)); }
            for (int k = 0; k <= p; ++k) t_[k] = s[k].value() / (hi - lo);
            double worst = 0.0;
            for (int i = rl_; i < n_ - rr_; ++i) worst = std::max(worst, row_defect(i));
            defect_ = worst / scale;
        }
        // ---- eigenvalues of T: the symbol, without cancellation at small angles -----------------
        //      f(theta) = f(0) - 4 sum_k t_k sin^2(k theta / 2),  f(0) by a compensated sum
        const double pi = std::acos(-1.0);
        detail::CompensatedSum f0;
        f0.add(t_[0]);
        for (int k = 1; k <= p; ++k) { f0.add(t_[k]); f0.add(t_[k]); }
        lam_.resize(n_);
        double lmin = std::numeric_limits<double>::infinity(), lmax = 0.0;
        for (int m = 0; m < n_; ++m)
        {
            const double theta = (kind == Kind::Sine) ? pi * (m + 1) / (n_ + 1.0) : pi * m / static_cast<double>(n_);
            detail::CompensatedSum v = f0;
            for (int k = 1; k <= p; ++k)
            {
                const double sn = std::sin(0.5 * k * theta);
                v.add(-4.0 * t_[k] * sn * sn);
            }
            lam_[m] = v.value();
            lmin = std::min(lmin, std::abs(lam_[m]));
            lmax = std::max(lmax, std::abs(lam_[m]));
        }
        if (!(lmin > 1e-14 * lmax))                       // f(0) is summed with compensation, so rounding level is the test
        {
            std::string why = (kind == Kind::Cosine)
                ? "the symbol of the stencil vanishes at zero frequency, as for a pure stiffness matrix; use the sine backend"
                : "the symbol of the stencil vanishes at one of the sine frequencies";
            throw std::invalid_argument(std::string("LinearSolver: the ") + name + " backend cannot invert this stencil: " + why);
        }
        fwd_.reset(new TrigTransform(n_, kind == Kind::Sine ? Trig::DST1 : Trig::DCT2));
        if (kind == Kind::Cosine) bwd_.reset(new TrigTransform(n_, Trig::DCT3));
        winv_.resize(n_);
        for (int m = 0; m < n_; ++m) winv_[m] = 1.0 / (lam_[m] * fwd_->scale());
        // ---- the end blocks E = (A - T) on the first rl_ and last rr_ unknowns --------------------
        r_ = rl_ + rr_;
        idx_.resize(r_);
        for (int a = 0; a < rl_; ++a) idx_[a] = a;
        for (int a = 0; a < rr_; ++a) idx_[rl_ + a] = n_ - rr_ + a;
        E_.assign(static_cast<std::size_t>(r_) * r_, 0.0);
        bool any = false;
        for (int a = 0; a < r_; ++a)
            for (int b = 0; b < r_; ++b)
            {
                if ((a < rl_) != (b < rl_)) continue;                 // the two ends do not couple
                const double e = at(idx_[a], idx_[b]) - T(idx_[a], idx_[b]);
                E_[static_cast<std::size_t>(a) * r_ + b] = e;
                if (std::abs(e) > thr) any = true;
            }
        if (!any) r_ = 0;                                              // A is T itself (P1 with Dirichlet ends)
        // ---- Z = T^{-1} U and the LU factors of I + E U^T Z --------------------------------------
        if (r_ > 0)
        {
            Z_.assign(static_cast<std::size_t>(n_) * r_, 0.0);
            std::vector<double> z(n_);
            for (int a = 0; a < r_; ++a)
            {
                std::fill(z.begin(), z.end(), 0.0);
                z[idx_[a]] = 1.0;
                t_inverse(z.data());
                for (int i = 0; i < n_; ++i) Z_[static_cast<std::size_t>(i) * r_ + a] = z[i];
            }
            S_.assign(static_cast<std::size_t>(r_) * r_, 0.0);
            for (int a = 0; a < r_; ++a)
                for (int b = 0; b < r_; ++b)
                {
                    double s = (a == b) ? 1.0 : 0.0;
                    for (int c = 0; c < r_; ++c) s += E_[static_cast<std::size_t>(a) * r_ + c] * Z_[static_cast<std::size_t>(idx_[c]) * r_ + b];
                    S_[static_cast<std::size_t>(a) * r_ + b] = s;
                }
            piv_.resize(r_);
            double snorm = 0.0;
            for (double v : S_) snorm = std::max(snorm, std::abs(v));
            for (int k = 0; k < r_; ++k)                                // dense LU with partial pivoting
            {
                int q = k;
                double big = std::abs(S_[static_cast<std::size_t>(k) * r_ + k]);
                for (int i = k + 1; i < r_; ++i)
                    if (std::abs(S_[static_cast<std::size_t>(i) * r_ + k]) > big) { big = std::abs(S_[static_cast<std::size_t>(i) * r_ + k]); q = i; }
                // T is invertible, so A is singular exactly when I + E U^T Z is: a pivot at rounding level
                // (a pure Neumann stiffness matrix, whose kernel holds the constants)
                if (!(big > 1e-13 * snorm))
                    throw std::domain_error(std::string("LinearSolver: the matrix is singular to working precision (") + name +
                                            " backend, the end correction has no inverse); a pure Neumann problem leaves a constant undetermined");
                piv_[k] = q;
                if (q != k)                                             // columns right of the pivot only: the solve replays the interchanges
                    for (int j = k; j < r_; ++j) std::swap(S_[static_cast<std::size_t>(k) * r_ + j], S_[static_cast<std::size_t>(q) * r_ + j]);
                const double d = S_[static_cast<std::size_t>(k) * r_ + k];
                for (int i = k + 1; i < r_; ++i)
                {
                    const double l = S_[static_cast<std::size_t>(i) * r_ + k] / d;
                    S_[static_cast<std::size_t>(i) * r_ + k] = l;
                    if (l != 0.0)
                        for (int j = k + 1; j < r_; ++j) S_[static_cast<std::size_t>(i) * r_ + j] -= l * S_[static_cast<std::size_t>(k) * r_ + j];
                }
            }
        }
        // ---- refinement: as asked, or by the measured backward error of one solve ----------------
        if (refine >= 0)
        {
            refine_ = refine;
            backward_ = measure_backward_error();
        }
        else
        {
            refine_ = 0;
            backward_ = measure_backward_error();
            for (int step = 1; step <= 2 && !(backward_ <= 1e-14); ++step)
            {
                refine_ = step;
                backward_ = measure_backward_error();
            }
        }
        if (!(backward_ <= 1e-11))
        {
            std::ostringstream msg;
            msg.precision(2);
            msg << std::scientific << "LinearSolver: the " << name << " backend failed its accuracy check (backward error "
                << backward_ << " after " << refine_ << " refinement steps); the matrix is singular or nearly so for this "
                   "transform; try the other of sine and cosine, or a banded backend";
            throw std::domain_error(msg.str());
        }
    }

    int size() const { return n_; }
    Kind kind() const { return kind_; }
    int bandwidth() const { return p_; }
    /// @brief Sizes of the end blocks that differ from the trigonometric algebra (0, 0 when A is in it).
    int corner_left() const { return r_ > 0 ? rl_ : 0; }
    int corner_right() const { return r_ > 0 ? rr_ : 0; }
    /// @brief Largest relative deviation of an interior row from the mean stencil.
    double toeplitz_defect() const { return defect_; }
    /// @brief Backward error of one solve of the constructor's test system, with the current refinement.
    double backward_error() const { return backward_; }
    int refine() const { return refine_; }
    void set_refine(int steps)
    {
        if (steps < 0) throw std::invalid_argument("LinearSolver: refine must be nonnegative");
        refine_ = steps;
        backward_ = measure_backward_error();
    }
    /// @brief The mean interior stencil t_0..t_p.
    const std::vector<double> &stencil() const { return t_; }
    /// @brief The eigenvalues of T in the order of the transform.
    const std::vector<double> &eigenvalues() const { return lam_; }

    /// @brief Solve A x = b; b and x are arrays of length n and must not overlap.
    void solve(const double *b, double *x) const
    {
        apply(b, x);
        if (refine_ == 0) return;
        std::vector<double> res(n_), d(n_);
        for (int it = 0; it < refine_; ++it)
        {
            residual(b, x, res.data());
            apply(res.data(), d.data());
            for (int i = 0; i < n_; ++i) x[i] += d[i];
        }
    }

    std::vector<double> solve(const std::vector<double> &b) const
    {
        if (static_cast<int>(b.size()) != n_) throw std::invalid_argument("ToeplitzTrigSolver::solve: wrong right-hand side length");
        std::vector<double> x(n_);
        solve(b.data(), x.data());
        return x;
    }

private:
    int n_, p_ = 0, w_ = 1, rl_ = 0, rr_ = 0, r_ = 0, refine_ = 0;
    Kind kind_;
    double defect_ = 0.0, backward_ = 0.0;
    std::vector<double> a_;          // the band of A, n x (2p+1) row-major
    std::vector<double> t_;          // stencil t_0..t_p
    std::vector<double> lam_, winv_; // eigenvalues of T, and 1 / (lambda * transform scale)
    std::vector<int> idx_, piv_;     // the end unknowns, and the pivots of S
    std::vector<double> E_, S_;      // r x r row-major: the end blocks, and the LU factors of I + E U^T Z
    std::vector<double> Z_;          // Z = T^{-1} U, n x r row-major
    std::unique_ptr<TrigTransform> fwd_, bwd_;

    double at(int i, int j) const
    {
        const int off = j - i;
        if (i < 0 || i >= n_ || j < 0 || j >= n_ || off < -p_ || off > p_) return 0.0;
        return a_[static_cast<std::size_t>(i) * w_ + (off + p_)];
    }
    double g(int k) const { k = std::abs(k); return k <= p_ ? t_[k] : 0.0; }
    double T(int i, int j) const
    {
        return (kind_ == Kind::Sine) ? g(i - j) - g(i + j + 2) - g(2 * n_ - i - j)
                                     : g(i - j) + g(i + j + 1) + g(2 * n_ - 1 - i - j);
    }
    /// Largest |A_ij - T_ij| over the band of row i.
    double row_defect(int i) const
    {
        double d = 0.0;
        for (int j = std::max(0, i - p_); j <= std::min(n_ - 1, i + p_); ++j) d = std::max(d, std::abs(at(i, j) - T(i, j)));
        return d;
    }
    /// x <- T^{-1} x, in place.
    void t_inverse(double *x) const
    {
        fwd_->apply(x);
        for (int m = 0; m < n_; ++m) x[m] *= winv_[m];
        (bwd_ ? bwd_ : fwd_)->apply(x);
    }
    /// x = (T + U E U^T)^{-1} b.
    void apply(const double *b, double *x) const
    {
        std::copy(b, b + n_, x);
        t_inverse(x);
        if (r_ == 0) return;
        std::vector<double> v(r_);
        for (int a = 0; a < r_; ++a)
        {
            double s = 0.0;
            for (int c = 0; c < r_; ++c) s += E_[static_cast<std::size_t>(a) * r_ + c] * x[idx_[c]];
            v[a] = s;
        }
        for (int k = 0; k < r_; ++k)                                    // L, with the interchanges
        {
            if (piv_[k] != k) std::swap(v[k], v[piv_[k]]);
            for (int i = k + 1; i < r_; ++i) v[i] -= S_[static_cast<std::size_t>(i) * r_ + k] * v[k];
        }
        for (int i = r_ - 1; i >= 0; --i)                               // U
        {
            double s = v[i];
            for (int j = i + 1; j < r_; ++j) s -= S_[static_cast<std::size_t>(i) * r_ + j] * v[j];
            v[i] = s / S_[static_cast<std::size_t>(i) * r_ + i];
        }
        const double *vp = v.data();
        const int r = r_;
        for (int i = 0; i < n_; ++i)                                    // x -= Z v, one pass over the rows of Z
        {
            const double *z = &Z_[static_cast<std::size_t>(i) * r];
            double s = 0.0;
            for (int a = 0; a < r; ++a) s += z[a] * vp[a];
            x[i] -= s;
        }
    }
    /// res = b - A x.
    void residual(const double *b, const double *x, double *res) const
    {
        for (int i = 0; i < n_; ++i)
        {
            const int lo = std::max(0, i - p_), hi = std::min(n_ - 1, i + p_);
            const double *row = &a_[static_cast<std::size_t>(i) * w_ + (lo - i + p_)];
            double s = b[i];
            for (int j = lo; j <= hi; ++j) s -= row[j - lo] * x[j];
            res[i] = s;
        }
    }
    /// |A x - b|_inf / (|A|_inf |x|_inf + |b|_inf) for b = A x0 with a fixed smooth x0.
    double measure_backward_error() const
    {
        std::vector<double> x0(n_), b(n_), x(n_), res(n_), zero(n_, 0.0);
        for (int i = 0; i < n_; ++i) x0[i] = 1.0 + 0.5 * std::sin(1.0 + 0.7 * i);
        residual(zero.data(), x0.data(), b.data());                    // -A x0
        double anorm = 0.0, bmax = 0.0;
        for (int i = 0; i < n_; ++i)
        {
            b[i] = -b[i];
            bmax = std::max(bmax, std::abs(b[i]));
            double rs = 0.0;
            for (int k = 0; k < w_; ++k) rs += std::abs(a_[static_cast<std::size_t>(i) * w_ + k]);
            anorm = std::max(anorm, rs);
        }
        solve(b.data(), x.data());
        residual(b.data(), x.data(), res.data());
        double xmax = 0.0, rmax = 0.0;
        for (int i = 0; i < n_; ++i)
        {
            if (!std::isfinite(x[i])) return std::numeric_limits<double>::infinity();
            xmax = std::max(xmax, std::abs(x[i]));
            rmax = std::max(rmax, std::abs(res[i]));
        }
        return rmax / (anorm * xmax + bmax);
    }
};

} // namespace femd

#endif // FEMD_SOLVE_TRIG_SOLVER_HPP
