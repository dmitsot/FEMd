//
//  refine_graded.hpp  --  red refinement with a smooth grading inside every
//                         triangle of the coarse mesh.
//
//  refine_uniform() divides each triangle of a coarse mesh into equal ones, so the
//  size jumps from one coarse triangle to the next, and near a corner of the domain
//  it is the same as everywhere.  Here the vertices of the refined mesh are moved by a
//  fixed map of every coarse triangle K onto itself, given in its barycentric
//  coordinates (l1, l2, l3).  Two maps are used, the second after the first.
//
//  1. Towards a corner.  When vertex i of K is a corner to grade to, with power p >= 1,
//     and r = 1 - l_i (0 at the corner, 1 on the opposite side), then r -> r^p with the
//     ratio of the other two coordinates kept.  The size at the distance r from the corner
//     is then about r^(1 - 1/p) h.
//
//  2. The blend.  l_i -> w_i l_i / (w_1 l_1 + w_2 l_2 + w_3 l_3), with a weight w > 0 at every
//     vertex of the coarse mesh.  This is a projective map: straight lines stay straight, and
//     its Jacobian w_1 w_2 w_3 / (w_1 l_1 + w_2 l_2 + w_3 l_3)^3 is positive for all weights.
//
//  On a side of K both depend only on the two vertices of that side, so neighbours agree and
//  the mesh is conforming.  The sides of K are mapped onto themselves, so the domain, its
//  holes and all segments stay.
//
//  The weights.  Along a side shared by K1 and K2, with the opposite vertices k and l, the
//  logarithm of the ratio of the areas of the small triangles on both sides is
//
//      log |K1| - log |K2| + log w_k - log w_l,
//
//  the same all along the side, because the denominators agree there.  The weights minimise
//  the sum of the squares of these jumps plus the sum of (log w_i - log w_j)^2 over the edges,
//  which keeps the map close to the identity.  Equal triangles give equal weights, so a
//  uniform mesh stays uniform.
//
//  Smoothness.  The blend is a fixed smooth map with a positive Jacobian on every coarse
//  triangle, so neighbouring triangles inside it form parallelograms up to O(h^2), and the
//  exceptional set is the same as for refine_uniform(), the triangles along the coarse edges
//  with an area O(h).  The blended meshes of different levels are nested, since the map takes
//  lines to lines.  With the first map only the vertices are nested.
//
#ifndef FEMD_TRIANGULATE_REFINE_GRADED_HPP
#define FEMD_TRIANGULATE_REFINE_GRADED_HPP

#include "femd/mesh/mesh2d.hpp"
#include "femd/triangulate/refine_uniform.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace femd {

/// @brief What refine_graded is asked for.
struct GradedOptions {
    /// How many times every triangle is split into four.
    int levels = 1;
    /// Let the size change gradually from one coarse triangle to the next.
    bool blend = true;
    /// Vertices of the coarse mesh to grade to, and the power for each (1 is no grading).
    std::vector<int> corners;
    std::vector<double> powers;
    /// Hard cap on the vertex count; exceeding it throws.
    int max_points = 10000000;
};

/// @brief What refine_graded did.
struct GradedReport {
    int added = 0;                 ///< vertices added
    double jump_before = 0.0;      ///< root mean square of |log(area ratio)| over the coarse edges, for equal weights
    double jump_after = 0.0;       ///< with the weights that were used: the jump of the size across coarse edges
    double weight_ratio = 1.0;     ///< largest ratio of two weights in one coarse triangle
    double angle_before = 0.0;     ///< smallest angle of the coarse mesh, in degrees
    double angle_after = 0.0;      ///< smallest angle of the result
    bool split_first = false;      ///< two corners shared a coarse triangle, so the first level is without them
};

namespace detail {

/// @brief The jumps of the size over the interior edges: opposite vertices k and l, and log |K2| - log |K1|.
struct SizeJump { int k, l; double rhs; };

/// @brief The logarithms of the weights of the blend.  M has no dead triangle slots.
inline std::vector<double> blend_weights(const Mesh2D &M, std::vector<SizeJump> &jumps)
{
    std::vector<std::array<int, 2>> edges;
    jumps.clear();
    for (int t = 0; t < M.tri_capacity(); ++t)
        for (int i = 0; i < 3; ++i)
        {
            const int u = M.neighbour(t, i);
            if (u >= 0 && u < t) continue;                    // done from u
            edges.push_back({M.triangle(t)[(i + 1) % 3], M.triangle(t)[(i + 2) % 3]});
            if (u < 0) continue;
            // equal areas up to rounding are equal: a uniform mesh keeps equal weights exactly
            const double rhs = std::log(M.area(u) / M.area(t));
            jumps.push_back({M.triangle(t)[i], M.triangle(u)[M.local_neighbour(u, t)], std::abs(rhs) < 1e-9 ? 0.0 : rhs});
        }

    // Minimise  sum (x_k - x_l - rhs)^2 + sum (x_a - x_b)^2  by conjugate gradients with the diagonal.
    // The matrix is singular only for the constants, and the right side is orthogonal to them.
    const int n = M.npoints();
    std::vector<double> x(n, 0.0), r(n, 0.0), z(n), p(n, 0.0), q(n), d(n, 0.0);
    for (const SizeJump &j : jumps) { r[j.k] += j.rhs; r[j.l] -= j.rhs; d[j.k] += 1.0; d[j.l] += 1.0; }
    for (const auto &e : edges) { d[e[0]] += 1.0; d[e[1]] += 1.0; }
    for (double &v : d) if (v == 0.0) v = 1.0;                // a vertex of no triangle
    auto dot = [n](const std::vector<double> &a, const std::vector<double> &b) {
        double s = 0.0;
        for (int i = 0; i < n; ++i) s += a[i] * b[i];
        return s;
    };
    double rz = 0.0, stop = 0.0;
    for (int it = 0; it < 2 * n + 100; ++it)
    {
        for (int i = 0; i < n; ++i) z[i] = r[i] / d[i];
        const double now = dot(r, z);
        if (it == 0) stop = 1e-24 * now;
        if (!(now > stop)) break;
        const double beta = it == 0 ? 0.0 : now / rz;
        rz = now;
        for (int i = 0; i < n; ++i) p[i] = z[i] + beta * p[i];
        std::fill(q.begin(), q.end(), 0.0);
        for (const SizeJump &j : jumps) { const double v = p[j.k] - p[j.l]; q[j.k] += v; q[j.l] -= v; }
        for (const auto &e : edges) { const double v = p[e[0]] - p[e[1]]; q[e[0]] += v; q[e[1]] -= v; }
        const double alpha = rz / dot(p, q);
        for (int i = 0; i < n; ++i) { x[i] += alpha * p[i]; r[i] -= alpha * q[i]; }
    }
    return x;
}

/// @brief The barycentric coordinates, times 2^levels, of the vertices of the 4^levels children of a triangle.
inline std::vector<std::array<std::array<int, 3>, 3>> child_coordinates(int levels)
{
    typedef std::array<std::array<int, 3>, 3> Child;
    const int n = 1 << levels;
    std::vector<Child> now{Child{{{n, 0, 0}, {0, n, 0}, {0, 0, n}}}}, next;
    for (int k = 0; k < levels; ++k)
    {
        next.clear();
        next.reserve(4 * now.size());
        for (const Child &c : now)
        {
            Child m;                                         // m[i]: the midpoint of the side opposite vertex i
            for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) m[i][j] = (c[(i + 1) % 3][j] + c[(i + 2) % 3][j]) / 2;
            next.push_back({c[0], m[2], m[1]});              // the order of red_refined()
            next.push_back({m[2], c[1], m[0]});
            next.push_back({m[1], m[0], c[2]});
            next.push_back(m);
        }
        now.swap(next);
    }
    return now;
}

/**
 * @brief Refine M red `levels` times and map the vertices in every coarse triangle.
 * @param w      a positive weight for every vertex; on return also for the new ones
 * @param power  1, or the power of a corner; at most one corner in each triangle
 */
inline void graded_refined(Mesh2D &M, int levels, std::vector<double> &w, const std::vector<double> &power, int max_points)
{
    const Mesh2D C = M;
    refine_uniform(M, levels, max_points);
    const auto child = child_coordinates(levels);
    const int per = static_cast<int>(child.size()), nc = C.npoints();
    const double n = static_cast<double>(1 << levels);
    std::vector<char> done(M.npoints(), 0);
    std::fill(done.begin(), done.begin() + nc, 1);
    w.resize(M.npoints(), 0.0);
    for (int t = 0; t < C.tri_capacity(); ++t)
    {
        const auto &T = C.triangle(t);
        int corner = -1;
        for (int i = 0; i < 3; ++i) if (power[T[i]] != 1.0) corner = i;
        const int o = corner < 0 ? 0 : corner, a = (o + 1) % 3, b = (o + 2) % 3;    // positions are relative to vertex o
        const Point &P = C.point(T[o]), &A = C.point(T[a]), &B = C.point(T[b]);
        const double wo = w[T[o]], wa = w[T[a]], wb = w[T[b]];
        for (int k = 0; k < per; ++k)
            for (int i = 0; i < 3; ++i)
            {
                const int v = M.triangle(per * t + k)[i];
                if (done[v]) continue;
                done[v] = 1;
                double la = child[k][i][a] / n, lb = child[k][i][b] / n, lo = child[k][i][o] / n;
                if (corner >= 0)
                {
                    const double r = (child[k][i][a] + child[k][i][b]) / n, f = std::pow(r, power[T[o]] - 1.0);
                    la *= f; lb *= f; lo = 1.0 - r * f;
                }
                const double s = wo * lo + wa * la + wb * lb;
                la *= wa / s; lb *= wb / s;
                w[v] = s;                                    // the weight that continues the same map
                const bool opposite = child[k][i][o] == 0;                         // on the side from a to b
                if (wo == wa && wa == wb && (corner < 0 || opposite)) continue;    // the identity: keep the exact midpoints
                // a vertex on a side from the ends of that side only, which keeps it on the side
                if (opposite) M.move_point(v, Point{A.x + lb * (B.x - A.x), A.y + lb * (B.y - A.y)});
                else M.move_point(v, Point{P.x + la * (A.x - P.x) + lb * (B.x - P.x), P.y + la * (A.y - P.y) + lb * (B.y - P.y)});
            }
    }
}

} // namespace detail

/**
 * @brief Split every triangle of M into 4^levels, with the sizes graded inside it.
 * @return the number of vertices added
 * @throws std::invalid_argument for options out of range, std::runtime_error when the result would have
 *         more than max_points vertices or triangles too small for the coordinates; M is then unchanged
 *
 * Vertices, triangles and segments are numbered as by refine_uniform(), and markers are inherited in
 * the same way.  When two corners belong to one triangle the first level is done without them, after
 * which no two vertices of M share a triangle.
 */
inline int refine_graded(Mesh2D &M, const GradedOptions &opt = {}, GradedReport *report = nullptr)
{
    const std::string who = "refine_graded";
    if (opt.levels < 0) throw std::invalid_argument(who + ": levels must not be negative");
    if (opt.levels > 15) throw std::invalid_argument(who + ": more than 15 levels");
    if (opt.corners.size() != opt.powers.size()) throw std::invalid_argument(who + ": one power for every corner");
    std::vector<double> power(M.npoints(), 1.0);
    for (std::size_t i = 0; i < opt.corners.size(); ++i)
    {
        if (opt.corners[i] < 0 || opt.corners[i] >= M.npoints()) throw std::invalid_argument(who + ": a corner is not a vertex of the mesh");
        if (!(opt.powers[i] >= 1.0) || !(opt.powers[i] <= 20.0)) throw std::invalid_argument(who + ": a power must be between 1 and 20");
        power[opt.corners[i]] = opt.powers[i];
    }

    Mesh2D R = M;
    if (R.ntriangles() != R.tri_capacity()) R.compact(/*points_too=*/false);
    GradedReport rep;
    auto smallest = [](const Mesh2D &m) {
        double a = 180.0;
        for (int t = 0; t < m.tri_capacity(); ++t) a = std::min(a, m.min_angle(t));
        return a;
    };
    rep.angle_before = smallest(R);

    std::vector<detail::SizeJump> jumps;
    std::vector<double> x = detail::blend_weights(R, jumps), w(R.npoints(), 1.0);
    if (!opt.blend) std::fill(x.begin(), x.end(), 0.0);
    for (std::size_t v = 0; v < w.size(); ++v) w[v] = std::exp(x[v]);
    for (const detail::SizeJump &j : jumps)
    {
        const double y = x[j.k] - x[j.l] - j.rhs;
        rep.jump_before += j.rhs * j.rhs; rep.jump_after += y * y;
    }
    if (!jumps.empty())
    {
        rep.jump_before = std::sqrt(rep.jump_before / static_cast<double>(jumps.size()));
        rep.jump_after  = std::sqrt(rep.jump_after / static_cast<double>(jumps.size()));
    }
    int most = 0;                                            // corners in one triangle
    for (int t = 0; t < R.tri_capacity(); ++t)
    {
        int c = 0;
        double lo = x[R.triangle(t)[0]], hi = lo;
        for (int v : R.triangle(t)) { c += power[v] != 1.0; lo = std::min(lo, x[v]); hi = std::max(hi, x[v]); }
        most = std::max(most, c);
        rep.weight_ratio = std::max(rep.weight_ratio, std::exp(hi - lo));
    }

    int levels = opt.levels;
    if (levels > 0 && most > 1)
    {
        rep.split_first = true;
        detail::graded_refined(R, 1, w, std::vector<double>(R.npoints(), 1.0), opt.max_points);
        power.resize(R.npoints(), 1.0);
        --levels;
    }
    if (levels > 0) detail::graded_refined(R, levels, w, power, opt.max_points);
    for (int t = 0; t < R.tri_capacity(); ++t)
        if (!(R.area(t) > 0.0))
            throw std::runtime_error(who + ": the triangles at a corner are too small for the coordinates. Use a smaller power or fewer levels");
    rep.angle_after = smallest(R);
    rep.added = R.npoints() - M.npoints();
    M = std::move(R);
    if (report) *report = rep;
    return rep.added;
}

} // namespace femd

#endif // FEMD_TRIANGULATE_REFINE_GRADED_HPP
