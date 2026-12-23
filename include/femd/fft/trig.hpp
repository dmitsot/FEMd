//
//  trig.hpp  --  discrete sine and cosine transforms (EXPERIMENTAL).
//
//  The three real transforms the sine and cosine solver backends need, unnormalized and with
//  FFTW's conventions (the same as scipy.fft's dst and dct with norm=None):
//
//      DST1 :  y_k = 2 sum_{j=0}^{n-1} x_j sin(pi (j+1)(k+1) / (n+1))          (RODFT00)
//      DCT2 :  y_k = 2 sum_{j=0}^{n-1} x_j cos(pi (j+1/2) k / n)               (REDFT10)
//      DCT3 :  y_k = x_0 + 2 sum_{j=1}^{n-1} x_j cos(pi j (k+1/2) / n)         (REDFT01)
//
//  DST1 is its own inverse up to the factor 2(n+1), and DCT3 inverts DCT2 up to the factor 2n.
//
//  With FFTW (FEMD_HAVE_FFTW) a transform is one real-to-real plan, made once in the constructor on
//  an aligned array, so that FFTW's SIMD kernels apply.  apply() copies the caller's values into an
//  aligned work array kept per thread, executes the plan there and copies back, so it is safe to
//  call from several threads at once.
//  Without FFTW the transform goes through the complex FFT of util/fft.hpp on an odd or even
//  extension of twice the length: O(n log n) for every n, about four times the work of a real
//  transform.  apply_fallback() is that path under any build, for the tests.
//
#ifndef FEMD_FFT_TRIG_HPP
#define FEMD_FFT_TRIG_HPP

#include "femd/util/fft.hpp"
#ifdef FEMD_HAVE_FFTW
#include <fftw3.h>
#endif
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <new>
#include <stdexcept>
#include <vector>

namespace femd {

enum class Trig { DST1, DCT2, DCT3, DCT1, DST2, DST3, DST4, DCT4, R2HC, HC2R };

class TrigTransform {
public:
    /**
     * @param n     length of the transform, n >= 1
     * @param kind  DST1, DCT2, DCT3, or DCT1 (n >= 2): y_k = x_0 + (-1)^k x_{n-1} + 2 sum_{0<j<n-1} x_j cos(pi j k/(n-1)),
     *              or one of (FFTW's names in brackets)
     *                DST2 [RODFT10]  y_k = 2 sum_j x_j sin(pi (j+1/2)(k+1)/n)
     *                DST3 [RODFT01]  y_k = (-1)^k x_{n-1} + 2 sum_{j<n-1} x_j sin(pi (j+1)(k+1/2)/n)
     *                DST4 [RODFT11]  y_k = 2 sum_j x_j sin(pi (j+1/2)(k+1/2)/n)
     *                DCT4 [REDFT11]  y_k = 2 sum_j x_j cos(pi (j+1/2)(k+1/2)/n)
     *                R2HC            the real FFT in halfcomplex order: r_0, r_1, ..., r_{n/2}, i_{(n+1)/2-1}, ..., i_1
     *                                with r_k + i i_k = sum_j x_j exp(-2 pi i j k/n)
     *                HC2R            its inverse up to the factor n
     */
    TrigTransform(int n, Trig kind) : n_(n), kind_(kind)
    {
        if (n < 1) throw std::invalid_argument("TrigTransform: the length must be at least 1");
        if (kind == Trig::DCT1 && n < 2) throw std::invalid_argument("TrigTransform: DCT-I needs at least 2 values");
#ifdef FEMD_HAVE_FFTW
        const fftw_r2r_kind k = (kind == Trig::DST1) ? FFTW_RODFT00 : (kind == Trig::DCT2) ? FFTW_REDFT10
                              : (kind == Trig::DCT3) ? FFTW_REDFT01 : (kind == Trig::DCT1) ? FFTW_REDFT00
                              : (kind == Trig::DST2) ? FFTW_RODFT10 : (kind == Trig::DST3) ? FFTW_RODFT01
                              : (kind == Trig::DST4) ? FFTW_RODFT11 : (kind == Trig::DCT4) ? FFTW_REDFT11
                              : (kind == Trig::R2HC) ? FFTW_R2HC : FFTW_HC2R;
        double *buf = work(n);                      // aligned, so the plan may use SIMD; ESTIMATE does not write to it
        plan_ = fftw_plan_r2r_1d(n, buf, buf, k, FFTW_ESTIMATE);
        if (!plan_) throw std::runtime_error("TrigTransform: FFTW could not make the plan");
#endif
    }

    ~TrigTransform()
    {
#ifdef FEMD_HAVE_FFTW
        if (plan_) fftw_destroy_plan(plan_);
#endif
    }

    TrigTransform(const TrigTransform &) = delete;
    TrigTransform &operator=(const TrigTransform &) = delete;

    int size() const { return n_; }
    Trig kind() const { return kind_; }

    /// @brief The factor f with inverse(apply(x)) = f x: 2(n+1) for DST1, 2(n-1) for DCT1, n for R2HC and HC2R,
    ///        2n for the others (the inverse of DCT2 is DCT3, of DST2 DST3, and DST4, DCT4 are their own).
    double scale() const
    {
        return (kind_ == Trig::DST1) ? 2.0 * (n_ + 1) : (kind_ == Trig::DCT1) ? 2.0 * (n_ - 1)
             : (kind_ == Trig::R2HC || kind_ == Trig::HC2R) ? 1.0 * n_ : 2.0 * n_;
    }

    /// @brief Transform the n values at x in place.
    void apply(double *x) const
    {
#ifdef FEMD_HAVE_FFTW
        double *buf = work(n_);
        std::copy(x, x + n_, buf);
        fftw_execute_r2r(plan_, buf, buf);          // new-array execution: same alignment as the planned array
        std::copy(buf, buf + n_, x);
#else
        apply_fallback(x, n_, kind_);
#endif
    }

    /// @brief The same transform through the complex FFT of util/fft.hpp, with or without FFTW.
    static void apply_fallback(double *x, int n, Trig kind)
    {
        using C = std::complex<double>;
        const double pi = std::acos(-1.0);
        if (kind == Trig::DST1)
        {
            // odd extension of period 2(n+1): z = (0, x_0, ..., x_{n-1}, 0, -x_{n-1}, ..., -x_0)
            const std::size_t m = 2 * (static_cast<std::size_t>(n) + 1);
            std::vector<C> z(m, C(0.0, 0.0));
            for (int j = 0; j < n; ++j)
            {
                z[static_cast<std::size_t>(j) + 1] = C(x[j], 0.0);
                z[m - 1 - static_cast<std::size_t>(j)] = C(-x[j], 0.0);
            }
            const std::vector<C> Z = fft(z);
            for (int k = 0; k < n; ++k) x[k] = -Z[static_cast<std::size_t>(k) + 1].imag();
            return;
        }
        if (kind == Trig::DCT1)
        {
            // even extension about both end samples, period 2(n-1): z = (x_0, ..., x_{n-1}, x_{n-2}, ..., x_1)
            const std::size_t m1 = 2 * (static_cast<std::size_t>(n) - 1);
            std::vector<C> z(m1);
            for (int j = 0; j < n; ++j) z[static_cast<std::size_t>(j)] = C(x[j], 0.0);
            for (int j = 1; j < n - 1; ++j) z[m1 - static_cast<std::size_t>(j)] = C(x[j], 0.0);
            const std::vector<C> Z = fft(z);
            for (int k = 0; k < n; ++k) x[k] = Z[static_cast<std::size_t>(k)].real();
            return;
        }
        if (kind == Trig::DST2 || kind == Trig::DST3 || kind == Trig::DST4 || kind == Trig::DCT4)
        {
            // every kernel is sin or cos of pi (2j + a)(2k + b)/(4n): a complex FFT of length 8n with x_j at the
            // place 2j + a, read at the places 2k + b
            const int a = (kind == Trig::DST3) ? 2 : 1, b = (kind == Trig::DST2) ? 2 : 1;
            const std::size_t m8 = 8 * static_cast<std::size_t>(n);
            std::vector<C> z(m8, C(0.0, 0.0));
            for (int j = 0; j < n; ++j) z[2 * static_cast<std::size_t>(j) + a] = C(x[j], 0.0);
            const double last = x[n - 1];
            const std::vector<C> Z = fft(z);
            for (int k = 0; k < n; ++k)
            {
                const C v = Z[2 * static_cast<std::size_t>(k) + b];
                x[k] = (kind == Trig::DCT4) ? 2.0 * v.real() : -2.0 * v.imag();
                if (kind == Trig::DST3) x[k] -= (k & 1) ? -last : last;        // FFTW counts the last value once
            }
            return;
        }
        if (kind == Trig::R2HC)
        {
            std::vector<C> z(static_cast<std::size_t>(n));
            for (int j = 0; j < n; ++j) z[j] = C(x[j], 0.0);
            const std::vector<C> Z = fft(z);
            for (int k = 0; k <= n / 2; ++k) x[k] = Z[static_cast<std::size_t>(k)].real();
            for (int k = 1; k < (n + 1) / 2; ++k) x[n - k] = Z[static_cast<std::size_t>(k)].imag();
            return;
        }
        if (kind == Trig::HC2R)
        {
            // x_j = sum_k Z_k exp(+2 pi i j k/n) with Z Hermitian, computed as conj(fft(conj(Z)))
            std::vector<C> z(static_cast<std::size_t>(n), C(0.0, 0.0));
            z[0] = C(x[0], 0.0);
            for (int k = 1; k < (n + 1) / 2; ++k)
            {
                z[static_cast<std::size_t>(k)] = C(x[k], -x[n - k]);          // conj(Z_k)
                z[static_cast<std::size_t>(n - k)] = C(x[k], x[n - k]);       // conj(Z_{n-k}) = Z_k
            }
            if (n % 2 == 0) z[static_cast<std::size_t>(n / 2)] = C(x[n / 2], 0.0);
            const std::vector<C> V = fft(z);
            for (int j = 0; j < n; ++j) x[j] = V[static_cast<std::size_t>(j)].real();
            return;
        }
        const std::size_t m = 2 * static_cast<std::size_t>(n);
        if (kind == Trig::DCT2)
        {
            // even extension about the half sample: z = (x_0, ..., x_{n-1}, x_{n-1}, ..., x_0)
            std::vector<C> z(m);
            for (int j = 0; j < n; ++j)
            {
                z[static_cast<std::size_t>(j)] = C(x[j], 0.0);
                z[m - 1 - static_cast<std::size_t>(j)] = C(x[j], 0.0);
            }
            const std::vector<C> Z = fft(z);
            for (int k = 0; k < n; ++k)
            {
                const double a = pi * k / static_cast<double>(m);                 // Z_k = exp(i a) y_k
                x[k] = Z[static_cast<std::size_t>(k)].real() * std::cos(a) + Z[static_cast<std::size_t>(k)].imag() * std::sin(a);
            }
            return;
        }
        // DCT3: the inverse FFT of the Hermitian sequence Z_k = exp(i pi k / (2n)) x_k, Z_n = 0,
        // Z_{2n-k} = conj(Z_k), computed as conj(fft(conj(Z)))
        std::vector<C> z(m, C(0.0, 0.0));
        z[0] = C(x[0], 0.0);
        for (int k = 1; k < n; ++k)
        {
            const double a = pi * k / static_cast<double>(m);
            const C v(x[k] * std::cos(a), x[k] * std::sin(a));
            z[static_cast<std::size_t>(k)] = std::conj(v);                        // conj(Z_k)
            z[m - static_cast<std::size_t>(k)] = v;                               // conj(Z_{2n-k}) = Z_k
        }
        const std::vector<C> V = fft(z);
        for (int j = 0; j < n; ++j) x[j] = V[static_cast<std::size_t>(j)].real();
    }

private:
    int n_;
    Trig kind_;
#ifdef FEMD_HAVE_FFTW
    fftw_plan plan_ = nullptr;

    /// An aligned array of at least n doubles, one per thread, grown as needed and freed with the thread.
    static double *work(int n)
    {
        struct Buffer {
            double *p = nullptr;
            std::size_t cap = 0;
            ~Buffer() { if (p) fftw_free(p); }
        };
        static thread_local Buffer b;
        if (b.cap < static_cast<std::size_t>(n))
        {
            if (b.p) fftw_free(b.p);
            b.p = static_cast<double *>(fftw_malloc(sizeof(double) * static_cast<std::size_t>(n)));
            b.cap = b.p ? static_cast<std::size_t>(n) : 0;
            if (!b.p) throw std::bad_alloc();
        }
        return b.p;
    }
#endif
};

} // namespace femd

#endif // FEMD_FFT_TRIG_HPP
