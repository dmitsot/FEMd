//
//  optimize.hpp  --  move the vertices of a mesh to make its triangles regular
//                    (optimal Delaunay triangulation, ODT).
//
//  The energy is the error of the linear interpolant of u = |x|^2,
//
//      E = sum over T of  rho_T int_T (u_I - u) = sum over T of  rho_T |T| (a^2 + b^2 + c^2) / 12,
//
//  with a, b, c the sides of T and rho = h^(-4) for a size that follows h(x, y).
//  See L. Chen and J. Xu, Optimal Delaunay triangulations, J. Comput. Math. 22
//  (2004) 299-308.  Two operations alternate, and with rho = 1 neither can raise E:
//
//    * the vertices are moved one after the other.  With its star fixed and rho = 1,
//      E is a convex quadratic function of the position of a vertex, with the
//      minimum at the mean of the circumcentres of its triangles, weighted by their
//      areas.  A step of gradient descent with the second derivative of that function
//      goes there exactly.  The same step is taken for other rho, with the change of
//      rho along the move in the gradient (without it graded meshes hardly improve).
//      It is lengthened by over-relaxation, and halved while a triangle would turn
//      over, E would grow or an angle would become too small
//    * edges are flipped until the mesh is constrained Delaunay again.  Of all
//      triangulations of given points this one has the smallest E (rho = 1), and
//      also the largest smallest angle
//
//  E says little about a thin triangle, whose area is small.  Hence the guard on
//  the angles: a move may lower the smallest angle around a vertex only as long as
//  it stays above a floor.  So the smallest angle of the mesh never falls below
//  the smaller of the floor and what it was.
//
//  The boundary.  A vertex inside a straight side slides along it, which leaves the
//  domain as it is: on a straight side the constrained minimum is the projection of
//  the unconstrained one.  Corners stay, and so do vertices where the marker changes.
//
//  This header only calls the public interface of Mesh2D and restore_delaunay().
//
#ifndef FEMD_TRIANGULATE_OPTIMIZE_HPP
#define FEMD_TRIANGULATE_OPTIMIZE_HPP

#include "femd/mesh/mesh2d.hpp"
#include "femd/triangulate/refine_to_size.hpp"
#include "femd/triangulate/smooth.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace femd {

/// @brief What optimize is asked for, beside h.
struct OptimizeOptions {
    /// Most passes over the vertices.
    int passes = 50;
    /// Stop when the root mean square of the moves of a pass, each relative to the size of the triangles there, is below this.
    double tol = 5e-3;
    /// Vertices inside straight sides slide along them; false keeps all of the boundary.
    bool slide = true;
    /// The smallest angle at a vertex may fall, but not below this many degrees.
    double angle_floor = 30.0;
    /// Largest slope of h, as SizeRefineOptions::grade.  0 takes h as it is.  Without an h it has no effect.
    double grade = 0.3;
    /// Over-relaxation, between 0 and 2; 1 goes to the minimum.  More is faster, and finds lower minima.
    double relax = 1.8;
};

/// @brief What optimize did.
struct OptimizeReport {
    int passes = 0;                  ///< passes done
    double move = 0.0;               ///< root mean square of the moves of the last pass, relative to the size of the triangles
    bool converged = false;          ///< move <= tol
    int moved = 0;                   ///< vertices that are not where they were
    int sliding = 0;                 ///< boundary (or interface) vertices that may slide
    int flips = 0;                   ///< edges flipped
    double energy_before = 0.0;      ///< E at the start, with the sizes at the start
    double energy_after = 0.0;       ///< E at the end, with the sizes at the end
    double angle_before = 0.0;       ///< smallest angle in degrees
    double angle_after = 0.0;
};

namespace detail {

/// @brief The size of the triangles of a mesh, as a function that can be evaluated while another copy of it changes.
class MeshSize {
public:
    explicit MeshSize(const Mesh2D &M, int sweeps = 3) : M_(M), log_(M.npoints(), 0.0)
    {
        std::vector<double> sum(M.npoints(), 0.0);
        std::vector<int> n(M.npoints(), 0);
        for (int t = 0; t < M.tri_capacity(); ++t)
            if (M.alive(t)) for (int v : M.triangle(t)) { sum[v] += M.area(t); ++n[v]; }
        for (int v = 0; v < M.npoints(); ++v) if (n[v]) log_[v] = 0.5 * std::log(4.0 / std::sqrt(3.0) * sum[v] / n[v]);
        for (int s = 0; s < sweeps; ++s)                     // the mean over the triangles around each vertex
        {
            std::fill(sum.begin(), sum.end(), 0.0);
            for (int t = 0; t < M.tri_capacity(); ++t)
            {
                if (!M.alive(t)) continue;
                const auto &T = M.triangle(t);
                const double m = (log_[T[0]] + log_[T[1]] + log_[T[2]]) / 3.0;
                for (int v : T) sum[v] += m;
            }
            for (int v = 0; v < M.npoints(); ++v) if (n[v]) log_[v] = sum[v] / n[v];
        }
        hint_.assign(M.npoints(), -1);
    }
    /// @brief The size at the vertices p of the changing copy: vertex v starts its search where it was last time.
    void operator()(const std::vector<Point> &p, std::vector<double> &h)
    {
        for (std::size_t v = 0; v < p.size(); ++v)
        {
            const int start = hint_[v] >= 0 ? hint_[v] : M_.vertex_triangle(static_cast<int>(v));
            const int t = M_.locate(p[v], start);
            if (t < 0) { h[v] = std::exp(log_[v]); continue; }                       // on the boundary, up to rounding
            hint_[v] = t;
            const auto &T = M_.triangle(t);
            const Point &a = M_.point(T[0]), &b = M_.point(T[1]), &c = M_.point(T[2]);
            const double A = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
            const double lb = ((p[v].x - a.x) * (c.y - a.y) - (p[v].y - a.y) * (c.x - a.x)) / A;
            const double lc = ((b.x - a.x) * (p[v].y - a.y) - (b.y - a.y) * (p[v].x - a.x)) / A;
            h[v] = std::exp((1.0 - lb - lc) * log_[T[0]] + lb * log_[T[1]] + lc * log_[T[2]]);
        }
    }
private:
    const Mesh2D &M_;
    std::vector<double> log_;
    std::vector<int> hint_;
};

} // namespace detail

/**
 * @brief Move the vertices of M to make its triangles regular, with sizes proportional to h.
 * @param h  the size, evaluated at the vertices in every pass; empty keeps the sizes that M has.
 *           Only its proportions matter, since no vertex is added or removed.
 * @return the number of vertices moved
 * @throws std::invalid_argument for an h that is not positive and finite, and for options out of range
 *
 * The vertices keep their numbers, the segments their ends, and the domain its shape.  Edges are
 * flipped, so the triangles are others, and the mesh is constrained Delaunay at the end.
 */
inline int optimize(Mesh2D &M, const SizeFunction &h, const OptimizeOptions &opt = {}, OptimizeReport *report = nullptr)
{
    const std::string who = "optimize";
    const int n = M.npoints();
    if (opt.passes < 0) throw std::invalid_argument(who + ": passes must not be negative");
    if (!(opt.tol >= 0.0)) throw std::invalid_argument(who + ": tol must not be negative");
    if (!(opt.angle_floor >= 0.0) || opt.angle_floor > 60.0)
        throw std::invalid_argument(who + ": angle_floor must be between 0 and 60 degrees");
    if (!(opt.grade >= 0.0) || !std::isfinite(opt.grade)) throw std::invalid_argument(who + ": grade must not be negative");
    if (!(opt.relax > 0.0) || !(opt.relax < 2.0)) throw std::invalid_argument(who + ": relax must be between 0 and 2");
    OptimizeReport rep;

    // ---- which vertices move, and how ---------------------------------------------------
    std::vector<std::array<int, 2>> side(n, {-1, -1});       // the neighbours along the side of a sliding vertex
    std::vector<char> kind(n, 0);                            // 0 free, 1 slides, 2 fixed
    {
        std::vector<int> count(n, 0), mark(n, 0);
        for (int s = 0; s < M.nsegments(); ++s)
            for (int k = 0; k < 2; ++k)
            {
                const int v = M.segments()[s][k], w = M.segments()[s][1 - k];
                if (count[v] < 2) side[v][count[v]] = w;
                if (count[v] == 0) mark[v] = M.segment_markers()[s];
                else if (mark[v] != M.segment_markers()[s]) mark[v] = -1;
                ++count[v];
            }
        for (int v = 0; v < n; ++v)
        {
            if (count[v] == 0) continue;
            kind[v] = 2;
            if (!opt.slide || count[v] != 2 || mark[v] < 0 || mark[v] != M.point_markers()[v]) continue;
            const Point &p = M.point(v), &a = M.point(side[v][0]), &b = M.point(side[v][1]);
            const double ax = a.x - p.x, ay = a.y - p.y, bx = b.x - p.x, by = b.y - p.y;
            const double len = std::sqrt((ax * ax + ay * ay) * (bx * bx + by * by));
            if (std::abs(ax * by - ay * bx) <= 1e-8 * len && ax * bx + ay * by < 0.0) { kind[v] = 1; ++rep.sliding; }
        }
    }

    const Mesh2D start = M;
    detail::MeshSize own(start);
    std::vector<double> size(n, 1.0);
    std::vector<Point> slope(n, Point{0.0, 0.0});            // the gradient of the size at the vertices
    auto sizes = [&]() {
        if (!h) own(M.points(), size);
        else
        {
            // a little inside a triangle of the vertex, so that h is never read outside the domain by rounding
            std::vector<Point> at(M.points());
            for (int v = 0; v < n; ++v)
            {
                const int t = M.vertex_triangle(v);
                if (t < 0) continue;
                const Point c = M.centroid(t);
                at[v] = Point{at[v].x + 1e-6 * (c.x - at[v].x), at[v].y + 1e-6 * (c.y - at[v].y)};
            }
            h(at, size);
            if (static_cast<int>(size.size()) != n) throw std::invalid_argument(who + ": h must give one value for every point");
            for (int v = 0; v < n; ++v)
                if (!(size[v] > 0.0) || !std::isfinite(size[v]))
                    throw std::invalid_argument(who + ": h must be positive and finite everywhere in the domain, and it is "
                        + (std::isnan(size[v]) ? std::string("nan") : detail::num(size[v])) + " at (" + detail::num(at[v].x) + ", "
                        + detail::num(at[v].y) + ")");
        }
        if (h && opt.grade > 0.0) detail::limit_slope(M, size, opt.grade);
        std::vector<double> area(n, 0.0);
        std::fill(slope.begin(), slope.end(), Point{0.0, 0.0});
        for (int t = 0; t < M.tri_capacity(); ++t)
        {
            if (!M.alive(t)) continue;
            const auto &T = M.triangle(t);
            const double a = M.area(t);
            double gx = 0.0, gy = 0.0;                       // 2 |T| times the gradient
            for (int k = 0; k < 3; ++k)
            {
                const Point &q = M.point(T[(k + 1) % 3]), &r = M.point(T[(k + 2) % 3]);
                gx += size[T[k]] * (q.y - r.y); gy += size[T[k]] * (r.x - q.x);
            }
            for (int v : T) { slope[v].x += 0.5 * gx; slope[v].y += 0.5 * gy; area[v] += a; }
        }
        for (int v = 0; v < n; ++v) if (area[v] > 0.0) { slope[v].x /= area[v]; slope[v].y /= area[v]; }
    };
    auto density = [&](int t) {
        const auto &T = M.triangle(t);
        const double m = 3.0 / (size[T[0]] + size[T[1]] + size[T[2]]), m2 = m * m;
        return m2 * m2;
    };
    auto sides2 = [&](int t) {
        const auto &T = M.triangle(t);
        return sqdist(M.point(T[0]), M.point(T[1])) + sqdist(M.point(T[1]), M.point(T[2])) + sqdist(M.point(T[2]), M.point(T[0]));
    };
    auto state = [&](double &E, double &angle) {
        E = 0.0; angle = 180.0;
        for (int t = 0; t < M.tri_capacity(); ++t)
            if (M.alive(t)) { E += density(t) * M.area(t) * sides2(t) / 12.0; angle = std::min(angle, M.min_angle(t)); }
    };

    sizes();
    state(rep.energy_before, rep.angle_before);
    if (opt.passes == 0)
    {
        rep.energy_after = rep.energy_before; rep.angle_after = rep.angle_before;
        if (report) *report = rep;
        return 0;
    }
    rep.flips = restore_delaunay(M);

    // area, sum of the squared sides and the cosine of the smallest angle, in one go
    struct Shape { double area, l2, cosine; };
    auto shape = [&](int t) {
        const auto &T = M.triangle(t);
        const Point &a = M.point(T[0]), &b = M.point(T[1]), &c = M.point(T[2]);
        const double A = sqdist(b, c), B = sqdist(c, a), C = sqdist(a, b);
        // the smallest angle is opposite the shortest side
        double s = A, u = B, w = C;
        if (B < s) { s = B; u = C; w = A; }
        if (C < s) { s = C; u = A; w = B; }
        return Shape{M.area(t), A + B + C, (u + w - s) / (2.0 * std::sqrt(u * w))};
    };
    const double cos_floor = std::cos(opt.angle_floor * 3.14159265358979323846 / 180.0);

    std::vector<int> fan;
    for (rep.passes = 0; rep.passes < opt.passes; )
    {
        double sum = 0.0;
        long count = 0;
        for (int v = 0; v < n; ++v)
        {
            if (kind[v] == 2) continue;
            M.one_ring(v, fan);
            if (fan.empty()) continue;
            ++count;
            const Point p = M.point(v);
            const double hv = size[v];
            const Point g = slope[v];
            double gx = 0.0, gy = 0.0, sw = 0.0, A = 0.0, E = 0.0, cosine = -1.0, hlow = hv, hhigh = hv;
            for (int t : fan)
            {
                const Shape f = shape(t);
                const double a = f.area, r = density(t), l2 = f.l2;
                const int i = M.local_index(t, v), iq = M.triangle(t)[(i + 1) % 3], is = M.triangle(t)[(i + 2) % 3];
                const Point &q = M.point(iq), &s = M.point(is);
                const double w = -4.0 * r * a * l2 / (hv + size[iq] + size[is]);     // from the change of the density
                gx += r * (0.5 * (q.y - s.y) * l2 + 2.0 * a * (2.0 * p.x - q.x - s.x)) + w * g.x;
                gy += r * (0.5 * (s.x - q.x) * l2 + 2.0 * a * (2.0 * p.y - q.y - s.y)) + w * g.y;
                sw += r * a; A += a;
                E += r * a * l2;
                cosine = std::max(cosine, f.cosine);
                hlow = std::min({hlow, size[iq], size[is]}); hhigh = std::max({hhigh, size[iq], size[is]});
            }
            // the second derivative of 12 E is 8 sum rho |T| in every direction (exact for a constant density)
            double dx = -opt.relax * gx / (8.0 * sw), dy = -opt.relax * gy / (8.0 * sw);
            if (kind[v] == 1)
            {
                const Point &a = M.point(side[v][0]), &b = M.point(side[v][1]);
                const double ux = b.x - a.x, uy = b.y - a.y, w = (dx * ux + dy * uy) / (ux * ux + uy * uy);
                dx = w * ux; dy = w * uy;
            }
            const double local = std::sqrt(4.0 / std::sqrt(3.0) * A / static_cast<double>(fan.size()));
            const double limit = std::max(cosine, cos_floor);
            double step = std::sqrt(dx * dx + dy * dy) / local;
            bool ok = false;
            for (int k = 0; k < 8 && step > 1e-12; ++k, dx *= 0.5, dy *= 0.5, step *= 0.5)
            {
                M.move_point(v, Point{p.x + dx, p.y + dy});
                size[v] = std::min(hhigh, std::max(hlow, hv + g.x * dx + g.y * dy));
                double E1 = 0.0;
                ok = true;
                for (int t : fan)
                {
                    const Shape f = shape(t);
                    if (!(f.area > 0.0) || f.cosine > limit) { ok = false; break; }
                    E1 += density(t) * f.area * f.l2;
                }
                if (ok && E1 <= E * (1.0 + 1e-14)) break;
                ok = false;
            }
            if (ok) sum += step * step;
            else { M.move_point(v, p); size[v] = hv; }
        }
        ++rep.passes;
        rep.move = count ? std::sqrt(sum / static_cast<double>(count)) : 0.0;
        rep.flips += restore_delaunay(M);
        sizes();
        if (rep.move <= opt.tol) { rep.converged = true; break; }
    }
    state(rep.energy_after, rep.angle_after);
    for (int v = 0; v < n; ++v) if (!(M.point(v) == start.point(v))) ++rep.moved;
    if (report) *report = rep;
    return rep.moved;
}

} // namespace femd

#endif // FEMD_TRIANGULATE_OPTIMIZE_HPP
