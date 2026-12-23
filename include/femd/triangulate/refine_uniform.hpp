//
//  refine_uniform.hpp  --  uniform red refinement of a whole mesh, and a measure
//                          of how close a mesh is to a smoothly varying one.
//
//  Red refinement splits a triangle into four by joining the midpoints of its
//  sides.  The four are similar to it, so angles never change.  Every triangle
//  is split, so the midpoints of a shared side coincide, no hanging node can
//  arise and no closure is needed.
//
//  Why it is here.  In a mesh from triangulate() neighbouring triangles differ
//  in size and shape by a fixed relative amount however fine the mesh is.
//  After k levels of red refinement of a FIXED coarse mesh, the mesh inside
//  each coarse triangle is exactly uniform: two triangles sharing an edge there
//  form a parallelogram.  That fails only across the edges of the coarse mesh,
//  next to which the triangles cover an area O(h).  This is the condition under
//  which the P1 solution is superclose to the interpolant (Xu and Zhang, Math.
//  Comp. 73, 2004, with alpha arbitrary and sigma = 1), on any polygon with holes.
//
//  Flipping edges or moving vertices afterwards (restore_delaunay, smooth)
//  destroys that structure.  Improve the coarse mesh first, then refine.
//
//  This header only calls the public interface of Mesh2D.  triangulate(),
//  refine() and the local refinement functions do not use it.
//
#ifndef FEMD_TRIANGULATE_REFINE_UNIFORM_HPP
#define FEMD_TRIANGULATE_REFINE_UNIFORM_HPP

#include "femd/mesh/mesh2d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace femd {

namespace detail {

/// @brief Number of edges of a mesh without dead triangle slots.
inline std::int64_t count_edges(const Mesh2D &M)
{
    std::int64_t twice = 0;
    for (int t = 0; t < M.tri_capacity(); ++t)
        for (int i = 0; i < 3; ++i) twice += M.neighbour(t, i) < 0 ? 2 : 1;
    return twice / 2;
}

/// @brief One level of red refinement.  M has no dead triangle slots.
inline Mesh2D red_refined(const Mesh2D &M)
{
    const int nt = M.tri_capacity(), np = M.npoints(), ns = M.nsegments();
    Mesh2D R;
    for (int v = 0; v < np; ++v) R.add_point(M.point(v), M.point_markers()[v]);

    // the midpoint of the edge opposite local vertex i of triangle t
    std::vector<std::array<int, 3>> mid(nt);
    for (int t = 0; t < nt; ++t)
        for (int i = 0; i < 3; ++i)
        {
            const int u = M.neighbour(t, i);
            if (u >= 0 && u < t) { mid[t][i] = mid[u][M.local_neighbour(u, t)]; continue; }
            const int a = M.triangle(t)[(i + 1) % 3], b = M.triangle(t)[(i + 2) % 3];
            const int s = M.segment_index(a, b);
            const Point &p = M.point(a), &q = M.point(b);
            mid[t][i] = R.add_point(Point{0.5 * (p.x + q.x), 0.5 * (p.y + q.y)}, s < 0 ? 0 : M.segment_markers()[s]);
        }

    // Triangle t gives 4t + j, j = 0, 1, 2, at its vertex j, and 4t + 3 in the
    // middle.  Child j has the vertex j of t as its local vertex j and the
    // midpoint of the edge (j, k) as its local vertex k, so it is t scaled by
    // one half.  The middle one has the midpoint of edge i as local vertex i.
    for (int t = 0; t < nt; ++t)
    {
        const std::array<int, 3> &T = M.triangle(t), &m = mid[t];
        R.new_triangle(T[0], m[2], m[1]);
        R.new_triangle(m[2], T[1], m[0]);
        R.new_triangle(m[1], m[0], T[2]);
        R.new_triangle(m[0], m[1], m[2]);
    }
    for (int t = 0; t < nt; ++t)
        for (int i = 0; i < 3; ++i)
        {
            R.link(4 * t + i, i, 4 * t + 3, i);
            const int u = M.neighbour(t, i);
            if (u < t) continue;                              // the boundary (-1), or done from u
            // the halves of a shared edge: vertex i+1 of t is vertex j+2 of u
            const int j = M.local_neighbour(u, t);
            R.link(4 * t + (i + 1) % 3, i, 4 * u + (j + 2) % 3, j);
            R.link(4 * t + (i + 2) % 3, i, 4 * u + (j + 1) % 3, j);
        }

    // Segment s becomes s, its first half, and ns + s, its second.
    std::vector<int> half(ns, -1);
    for (int t = 0; t < nt; ++t)
        for (int i = 0; i < 3; ++i)
        {
            const int s = M.segment_index(M.triangle(t)[(i + 1) % 3], M.triangle(t)[(i + 2) % 3]);
            if (s >= 0) half[s] = mid[t][i];
        }
    for (int s = 0; s < ns; ++s)
        if (half[s] < 0) throw std::invalid_argument("refine_uniform: segment " + std::to_string(s) + " is not an edge of the mesh");
    for (int s = 0; s < ns; ++s) R.add_segment(M.segments()[s][0], half[s], M.segment_markers()[s]);
    for (int s = 0; s < ns; ++s) R.add_segment(half[s], M.segments()[s][1], M.segment_markers()[s]);
    return R;
}

} // namespace detail

/**
 * @brief Split every triangle of M into four similar ones, `levels` times.
 * @return the number of vertices added
 * @throws std::invalid_argument for levels < 0, std::runtime_error when the
 *         result would have more than max_points vertices (M is then unchanged)
 *
 * Vertices are only appended.  Triangle t of the input gives the triangles
 * 4^levels t, ..., 4^levels (t + 1) - 1, so the coarse triangle of a fine one is
 * its index divided by 4^levels, and data per triangle are repeated.  (Dead
 * triangle slots of M are squeezed out first.)  Every boundary or interior
 * segment is halved and its halves keep its marker, which the midpoint takes too.
 */
inline int refine_uniform(Mesh2D &M, int levels = 1, int max_points = 10000000)
{
    if (levels < 0) throw std::invalid_argument("refine_uniform: levels must not be negative");
    if (levels == 0) return 0;
    if (M.ntriangles() != M.tri_capacity()) M.compact(/*points_too=*/false);

    // the size is known in advance: one new vertex per edge, two halves of
    // every edge and three new edges in every triangle
    std::int64_t np = M.npoints(), ne = detail::count_edges(M), nt = M.ntriangles();
    for (int k = 0; k < levels; ++k)
    {
        np += ne; ne = 2 * ne + 3 * nt; nt *= 4;
        if (np > max_points || nt > 2000000000)
            throw std::runtime_error("refine_uniform: level " + std::to_string(k + 1) + " of " + std::to_string(levels)
                + " would have " + std::to_string(np) + " points and " + std::to_string(nt) + " triangles, above max_points = "
                + std::to_string(max_points) + ". Every level has four times the triangles of the one before.");
    }
    const int before = M.npoints();
    for (int k = 0; k < levels; ++k) M = detail::red_refined(M);
    return M.npoints() - before;
}

/**
 * @brief How far the pairs of neighbouring triangles are from parallelograms.
 *
 * Two triangles share the edge (a, b) and have the opposite vertices p and q.
 * They form a parallelogram exactly when p + q = a + b, so |p + q - a - b| is
 * the defect of the pair.  A family of meshes varies smoothly when the defect is
 * O(h^{1 + alpha}), alpha > 0, except on triangles of total area O(h^sigma).
 */
struct ParallelogramDefect {
    std::vector<std::array<int, 2>> edges;      ///< the interior edges (a, b)
    std::vector<std::array<int, 2>> triangles;  ///< the two triangles at each
    std::vector<double> defect;                 ///< |p + q - a - b|, a length
    std::vector<double> relative;               ///< defect over the longest edge of the pair
};

/// @brief The parallelogram defect of every interior edge, in the order of the triangles.
inline ParallelogramDefect parallelogram_defect(const Mesh2D &M)
{
    ParallelogramDefect D;
    for (int t = 0; t < M.tri_capacity(); ++t)
    {
        if (!M.alive(t)) continue;
        for (int i = 0; i < 3; ++i)
        {
            const int u = M.neighbour(t, i);
            if (u < t) continue;                              // the boundary, or done from u
            const int ia = M.triangle(t)[(i + 1) % 3], ib = M.triangle(t)[(i + 2) % 3];
            const Point &a = M.point(ia), &b = M.point(ib);
            const Point &p = M.point(M.triangle(t)[i]), &q = M.point(M.triangle(u)[M.local_neighbour(u, t)]);
            // differences first: the coordinates may be much larger than the triangles
            const double dx = (p.x - a.x) + (q.x - b.x), dy = (p.y - a.y) + (q.y - b.y);
            const double d = std::sqrt(dx * dx + dy * dy);
            D.edges.push_back({ia, ib});
            D.triangles.push_back({t, u});
            D.defect.push_back(d);
            D.relative.push_back(d / std::sqrt(std::max(M.longest_edge2(t), M.longest_edge2(u))));
        }
    }
    return D;
}

/// @brief Part of the area of M covered by the triangles with an edge of relative defect above tol.
inline double exceptional_area(const Mesh2D &M, const ParallelogramDefect &D, double tol)
{
    std::vector<char> bad(M.tri_capacity(), 0);
    for (std::size_t e = 0; e < D.relative.size(); ++e)
        if (D.relative[e] > tol) bad[D.triangles[e][0]] = bad[D.triangles[e][1]] = 1;
    double part = 0.0, total = 0.0;
    for (int t = 0; t < M.tri_capacity(); ++t)
    {
        if (!M.alive(t)) continue;
        const double a = M.area(t);
        total += a;
        if (bad[t]) part += a;
    }
    return total > 0.0 ? part / total : 0.0;
}

} // namespace femd

#endif // FEMD_TRIANGULATE_REFINE_UNIFORM_HPP
