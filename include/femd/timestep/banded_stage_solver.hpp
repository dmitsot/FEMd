//
//  banded_stage_solver.hpp  --  the simplified-Newton matrix of an implicit Runge-Kutta step in 1D,
//
//      I (x) M - dt A (x) J,     A the s x s Butcher matrix, M and J n x n banded (AssembledMatrix),
//
//  solved through the eigen decomposition A = T diag(lambda) T^{-1} (Butcher's transformation, as
//  StageSystemSolver does for sparse matrices on 2D meshes): one banded system  M - dt lambda_k J
//  of size n per real eigenvalue and one complex one per conjugate pair, each with the bandwidth
//  of M and J, instead of one real banded system of size s n and about s times the bandwidth.
//
//  Each system is factored by a banded LU with partial pivoting, real or complex.  With periodic
//  corner entries the unknowns are numbered 0, n-1, 1, n-2, ... first, which turns the cyclic band
//  of half-width p into an ordinary one of half-width at most 2p + 1 (as PivotedCyclicSolver does).
//  The systems do not depend on each other, so they are factored and solved in parallel, and the
//  combinations with T and T^{-1} run in parallel over the unknowns.  Every number is computed by
//  one thread in a fixed order, so the result has the same bits for any number of threads.
//
//      BandedStageSolver S(M, &J, A, s, dt);       // factor
//      S.solve(r, d);                              // d = (I (x) M - dt A (x) J)^{-1} r, stages stacked
//      S.refactor(M, &J2, dt);                     // new values in the same storage
//
#ifndef FEMD_TIMESTEP_BANDED_STAGE_SOLVER_HPP
#define FEMD_TIMESTEP_BANDED_STAGE_SOLVER_HPP

#include "femd/forms/assembly.hpp"
#include "femd/util/omp.hpp"
#include "femd/util/small_eig.hpp"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace femd {
namespace detail {

inline double pivot_size(double v) { return std::abs(v); }
inline double pivot_size(const std::complex<double> &v) { return std::abs(v.real()) + std::abs(v.imag()); }
/// a -= l * r.  The complex product is written by components: operator* of std::complex tests its
/// result for NaN and falls back to a library routine, which costs a branch in the innermost loop.
inline void mulsub(double &a, double l, double r) { a -= l * r; }
inline void mulsub(std::complex<double> &a, const std::complex<double> &l, const std::complex<double> &r)
{
    a = std::complex<double>(a.real() - (l.real() * r.real() - l.imag() * r.imag()),
                             a.imag() - (l.real() * r.imag() + l.imag() * r.real()));
}
inline double times(double a, double b) { return a * b; }
inline std::complex<double> times(const std::complex<double> &a, const std::complex<double> &b)
{
    return std::complex<double>(a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real());
}

/**
 * @brief Banded LU with partial pivoting, for real or complex entries.  Row i is stored over the
 *        columns i - kb .. i + 2 kb: the interchanges widen U to 2 kb super-diagonals.  They are
 *        applied to the columns right of the pivot only, and solve() replays them step by step.
 */
template <class T>
class PivotedBandLU {
public:
    PivotedBandLU(int n, int kb)
        : n_(n), kb_(kb), w_(3 * kb + 1), a_(static_cast<std::size_t>(n) * (3 * kb + 1), T(0)), piv_(static_cast<std::size_t>(n)) {}

    int size() const { return n_; }
    int half_bandwidth() const { return kb_; }
    T &at(int i, int j) { return a_[static_cast<std::size_t>(i) * w_ + (j - i + kb_)]; }
    const T &at(int i, int j) const { return a_[static_cast<std::size_t>(i) * w_ + (j - i + kb_)]; }
    void clear() { std::fill(a_.begin(), a_.end(), T(0)); }

    /// @brief Factor in place.  Throws std::domain_error at a column without a nonzero pivot.
    void factor()
    {
        const int n = n_, kb = kb_, ue = 2 * kb;                    // super-diagonals of U after interchanges
        for (int k = 0; k < n; ++k)
        {
            const int last = std::min(n - 1, k + kb), cend = std::min(n - 1, k + ue);
            int p = k;
            double big = pivot_size(at(k, k));
            for (int i = k + 1; i <= last; ++i)
            {
                const double v = pivot_size(at(i, k));
                if (v > big) { big = v; p = i; }
            }
            if (!(big > 0.0) || !std::isfinite(big))
                throw std::domain_error("the stage matrix is singular or not finite (banded LU, column " + std::to_string(k + 1) + ")");
            piv_[static_cast<std::size_t>(k)] = p;
            T *rk = &at(k, k);                                       // row k from column k on
            if (p != k)
            {
                T *rp = &at(p, k);
                for (int j = 0; j <= cend - k; ++j) std::swap(rk[j], rp[j]);
            }
            const T inv = T(1) / rk[0];
            for (int i = k + 1; i <= last; ++i)
            {
                T *ri = &at(i, k);
                const T l = times(ri[0], inv);
                ri[0] = l;
                if (l != T(0))
                    for (int j = 1; j <= cend - k; ++j) mulsub(ri[j], l, rk[j]);
            }
        }
    }

    /// @brief x <- A^{-1} x.
    void solve(T *x) const
    {
        const int n = n_, kb = kb_, ue = 2 * kb;
        for (int k = 0; k < n; ++k)                                  // L, with the interchanges replayed
        {
            const int p = piv_[static_cast<std::size_t>(k)];
            if (p != k) std::swap(x[k], x[p]);
            const T xk = x[k];
            const int last = std::min(n - 1, k + kb);
            for (int i = k + 1; i <= last; ++i) mulsub(x[i], at(i, k), xk);
        }
        for (int i = n - 1; i >= 0; --i)                             // U
        {
            const T *ri = &at(i, i);
            T s = x[i];
            const int cend = std::min(n - 1, i + ue);
            for (int j = 1; j <= cend - i; ++j) mulsub(s, ri[j], x[i + j]);
            x[i] = s / ri[0];
        }
    }

private:
    int n_, kb_, w_;
    std::vector<T> a_;
    std::vector<int> piv_;
};
} // namespace detail

class BandedStageSolver {
public:
    using cd = std::complex<double>;

    /**
     * @param M, J   the mass matrix and the Jacobian f'(t_n, u^n), on one space (J may be null: f' = 0)
     * @param A      s x s Butcher matrix, row-major
     */
    BandedStageSolver(const AssembledMatrix &M, const AssembledMatrix *J, const std::vector<double> &A, int s, double dt)
        : s_(s), n_(M.n), E_(SmallEigen::of(A, s))
    {
        if (J && J->n != n_) throw std::invalid_argument("banded stage solver: J must have the size of M");
        if (E_.condition > 1e10) throw std::invalid_argument("banded stage solver: the Butcher matrix is not (well) diagonalizable");
        // the numbering: as it is for a band without corner entries, folded 0, n-1, 1, n-2, ... with them
        folded_ = !M.ov.empty() || (J && !J->ov.empty());
        pos_.resize(static_cast<std::size_t>(n_));
        if (folded_) for (int t = 0; t < n_; ++t) pos_[static_cast<std::size_t>((t % 2 == 0) ? t / 2 : n_ - 1 - t / 2)] = t;
        else for (int i = 0; i < n_; ++i) pos_[static_cast<std::size_t>(i)] = i;
        kb_ = reach(M, J);
        sys_.resize(static_cast<std::size_t>(s));
        for (int k = 0; k < s; ++k)
        {
            if (E_.partner[k] >= 0) continue;
            reps_.push_back(k);
            Sys &S = sys_[static_cast<std::size_t>(k)];
            if (E_.values[k].imag() == 0.0) S.rlu.reset(new detail::PivotedBandLU<double>(n_, kb_));
            else S.clu.reset(new detail::PivotedBandLU<cd>(n_, kb_));
        }
        fill_and_factor(M, J, dt);
    }

    BandedStageSolver(const BandedStageSolver &) = delete;           // owns its factorizations
    BandedStageSolver &operator=(const BandedStageSolver &) = delete;

    /**
     * @brief New M, J and dt in the same storage.  False, with nothing changed, when the size differs
     *        or an entry lies outside the band this solver was built for.
     */
    bool refactor(const AssembledMatrix &M, const AssembledMatrix *J, double dt)
    {
        if (M.n != n_ || (J && J->n != n_)) return false;
        const bool folded = !M.ov.empty() || (J && !J->ov.empty());
        if (folded && !folded_) return false;
        if (reach(M, J) > kb_) return false;
        fill_and_factor(M, J, dt);
        return true;
    }

    int size() const { return s_ * n_; }
    int stages() const { return s_; }
    int factorizations() const { return factorizations_; }
    /// @brief Half-bandwidth of each system in its (folded) numbering.
    int half_bandwidth() const { return kb_; }
    /// @brief Whether the unknowns are numbered 0, n-1, 1, n-2, ... (periodic corner entries).
    bool folded() const { return folded_; }
    /// @brief The kind of each distinct system, in the order of the eigenvalues: "band" (real) or "complex band".
    std::vector<std::string> kinds() const
    {
        std::vector<std::string> k;
        for (int r : reps_) k.push_back(sys_[static_cast<std::size_t>(r)].rlu ? "band" : "complex band");
        return k;
    }

    /// @brief d = (I (x) M - dt A (x) J)^{-1} r, the stages stacked: r and d have s n entries.
    void solve(const double *r, double *d) const
    {
        const int s = s_, n = n_;
        const std::size_t un = static_cast<std::size_t>(n);
        const bool par = n > FEMD_OMP_THRESHOLD;
        (void)par;                                                  // unused without OpenMP
        const int nrep = static_cast<int>(reps_.size());
        // W_k = (M - dt lambda_k J)^{-1} sum_j T^{-1}_{kj} r_j for one eigenvalue of each pair, in the
        // numbering of the system.  The systems do not depend on each other.
        FEMD_OMP(parallel for schedule(static, 1) if(par && nrep > 1))
        for (int q = 0; q < nrep; ++q)
        {
            const int k = reps_[static_cast<std::size_t>(q)];
            const Sys &S = sys_[static_cast<std::size_t>(k)];
            const int *pos = pos_.data();
            if (S.rlu)
            {
                // a real eigenvalue: its row of T^{-1} is real (conj(T) = T P with P the swap of each
                // pair), so the transformed right-hand side is real up to round-off
                std::vector<double> &x = S.xr;
                x.assign(un, 0.0);
                for (int j = 0; j < s; ++j)
                {
                    const double t = E_.Tinv[static_cast<std::size_t>(k) * s + j].real();
                    if (t == 0.0) continue;
                    const double *rj = r + static_cast<std::size_t>(j) * un;
                    double *xd = x.data();
                    FEMD_OMP_FOR_IF(par && nrep == 1)                // pos is a permutation: one writer per entry
                    for (int i = 0; i < n; ++i) xd[pos[i]] += t * rj[i];
                }
                S.rlu->solve(x.data());
            }
            else
            {
                std::vector<cd> &x = S.xc;
                x.assign(un, cd(0.0));
                for (int j = 0; j < s; ++j)
                {
                    const cd t = E_.Tinv[static_cast<std::size_t>(k) * s + j];
                    if (t == cd(0.0)) continue;
                    const double *rj = r + static_cast<std::size_t>(j) * un;
                    cd *xd = x.data();
                    FEMD_OMP_FOR_IF(par && nrep == 1)
                    for (int i = 0; i < n; ++i) xd[pos[i]] += t * rj[i];
                }
                S.clu->solve(x.data());
            }
        }
        // D_j = Re sum_k T_{jk} W_k, the second of a pair being the conjugate of the first:
        // T_{jk} W_k + T_{jk'} conj(W_k), eigenvalue by eigenvalue in a fixed order
        for (int j = 0; j < s; ++j)
        {
            double *dj = d + static_cast<std::size_t>(j) * un;
            const int *pos = pos_.data();
            FEMD_OMP_FOR_IF(par)
            for (int i = 0; i < n; ++i)
            {
                const std::size_t pi = static_cast<std::size_t>(pos[i]);
                double v = 0.0;
                for (int k = 0; k < s; ++k)
                {
                    const cd t = E_.T[static_cast<std::size_t>(j) * s + k];
                    const int rep = E_.partner[k] >= 0 ? E_.partner[k] : k;
                    const Sys &S = sys_[static_cast<std::size_t>(rep)];
                    if (S.rlu) v += t.real() * S.xr[pi];
                    else
                    {
                        const cd w = E_.partner[k] >= 0 ? std::conj(S.xc[pi]) : S.xc[pi];
                        v += t.real() * w.real() - t.imag() * w.imag();
                    }
                }
                dj[i] = v;
            }
        }
    }

private:
    struct Sys {
        std::unique_ptr<detail::PivotedBandLU<double>> rlu;
        std::unique_ptr<detail::PivotedBandLU<cd>> clu;
        mutable std::vector<double> xr;                            // the solution of the last solve
        mutable std::vector<cd> xc;
    };
    int s_, n_, kb_ = 0;
    bool folded_ = false;
    SmallEigen E_;
    std::vector<int> pos_, reps_;                                  // the numbering; one eigenvalue of each pair
    std::vector<Sys> sys_;
    int factorizations_ = 0;

    /// Largest |pos[i] - pos[j]| over the band of M and J (every slot, whatever its value) and
    /// their corner entries: the half-bandwidth the systems need in the numbering pos.
    int reach(const AssembledMatrix &M, const AssembledMatrix *J) const
    {
        int kb = 0;
        auto one = [&](const AssembledMatrix &S) {
            if (!folded_) { kb = std::max(kb, std::min(S.p, std::max(n_ - 1, 0))); }
            else
            {
                // the fold is piecewise linear, so the largest reach of the band is attained at the
                // offsets +-p; the two ends of the fold are covered by scanning every row
                for (int i = 0; i < n_; ++i)
                    for (int off = -S.p; off <= S.p; ++off)
                    {
                        const int j = i + off;
                        if (j < 0 || j >= n_) continue;
                        kb = std::max(kb, std::abs(pos_[static_cast<std::size_t>(i)] - pos_[static_cast<std::size_t>(j)]));
                    }
            }
            for (std::size_t k = 0; k < S.ov.size(); ++k)
                kb = std::max(kb, std::abs(pos_[static_cast<std::size_t>(S.oi[k])] - pos_[static_cast<std::size_t>(S.oj[k])]));
        };
        one(M);
        if (J) one(*J);
        return kb;
    }

    template <class T>
    void fill(detail::PivotedBandLU<T> &B, const AssembledMatrix &M, const AssembledMatrix *J, const T &c) const
    {
        B.clear();
        auto add = [&](const AssembledMatrix &S, const T &scale) {
            for (int i = 0; i < n_; ++i)
            {
                const int pi = pos_[static_cast<std::size_t>(i)];
                const double *row = S.band.data() + static_cast<std::size_t>(i) * S.w;
                const int lo = std::max(-S.p, -i), hi = std::min(S.p, n_ - 1 - i);
                for (int off = lo; off <= hi; ++off)
                {
                    const double v = row[off + S.p];
                    if (v != 0.0) B.at(pi, pos_[static_cast<std::size_t>(i + off)]) += scale * v;
                }
            }
            for (std::size_t k = 0; k < S.ov.size(); ++k)
                if (S.ov[k] != 0.0)
                    B.at(pos_[static_cast<std::size_t>(S.oi[k])], pos_[static_cast<std::size_t>(S.oj[k])]) += scale * S.ov[k];
        };
        add(M, T(1));
        if (J) add(*J, c);
    }

    void fill_and_factor(const AssembledMatrix &M, const AssembledMatrix *J, double dt)
    {
        const int nrep = static_cast<int>(reps_.size());
        std::vector<std::string> err(static_cast<std::size_t>(nrep));
        const bool par = n_ > FEMD_OMP_THRESHOLD && nrep > 1;
        (void)par;                                                  // unused without OpenMP
        FEMD_OMP(parallel for schedule(static, 1) if(par))
        for (int q = 0; q < nrep; ++q)
        {
            const int k = reps_[static_cast<std::size_t>(q)];
            Sys &S = sys_[static_cast<std::size_t>(k)];
            const cd lam = E_.values[k];
            try                                                     // an exception must not leave the parallel loop
            {
                if (S.rlu) { fill(*S.rlu, M, J, -dt * lam.real()); S.rlu->factor(); }
                else { fill(*S.clu, M, J, -dt * lam); S.clu->factor(); }
            }
            catch (const std::exception &e) { err[static_cast<std::size_t>(q)] = e.what(); }
        }
        for (const std::string &e : err)
            if (!e.empty()) throw std::domain_error("banded stage solver: " + e);
        ++factorizations_;
    }
};

} // namespace femd

#endif // FEMD_TIMESTEP_BANDED_STAGE_SOLVER_HPP
