//
//  local_refine.hpp  --  refine a mesh you already have, around triangles you name.
//
//  Three schemes, with different guarantees.  The differences are not academic:
//  measured on an equilateral triangle, refining every child each time,
//
//      level        barycentric 1->3           longest-edge bisection
//                 min angle   diameter        min angle   diameter
//        0           60.00     1.0000            60.00     1.0000
//        1           30.00     1.0000            30.00     1.0000
//        2           10.89     1.0000            30.00     0.8660
//        3            3.67     1.0000            30.00     0.5000
//        5            0.41     1.0000            30.00     0.2500
//
//  The barycentric split never reduces the element DIAMETER, because each child
//  keeps a whole edge of its parent, and the interpolation error of a finite
//  element is governed by the diameter.  It also loses roughly two thirds of the
//  minimum angle per level.  It is the right tool for "split this one element"
//  and the wrong one for an adaptive loop; the other two are for the loop.
//
//  All three work in place on an existing Mesh2D and only append vertices, so
//  vertex indices that were valid before are still valid afterwards.  Call
//  M.compact(false) when done to squeeze out the dead triangle slots while
//  keeping that property.
//
#ifndef FEMD_TRIANGULATE_LOCAL_REFINE_HPP
#define FEMD_TRIANGULATE_LOCAL_REFINE_HPP

#include "femd/mesh/mesh2d.hpp"
#include "femd/triangulate/refine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace femd {

/**
 * @brief Barycentric split: replace each named triangle by three.
 * @return the number of vertices added
 *
 * Conforming on its own, since it touches nothing outside the triangle, and it
 * leaves the mesh non-Delaunay there. See Mesh2D::split_triangle for why this
 * is a poor way to refine repeatedly.
 *
 * The triangle indices are read before anything changes, so a list taken from
 * the mesh as it stands is safe even though splitting recycles slots.
 */
inline int split_triangles(Mesh2D &M, const std::vector<int> &marked)
{
    std::vector<int> ok;
    for (int t : marked)
        if (t >= 0 && t < M.tri_capacity() && M.alive(t)) ok.push_back(t);
    int added = 0;
    for (int t : ok) if (M.split_triangle(t) >= 0) ++added;
    return added;
}

namespace detail {

/// @brief Is (a,b) the longest edge of triangle t as well?
inline bool is_longest_of(const Mesh2D &M, int t, int a, int b)
{
    int j = 0;
    M.longest_edge2(t, &j);
    int c = M.triangle(t)[(j + 1) % 3], d = M.triangle(t)[(j + 2) % 3];
    return (c == a && d == b) || (c == b && d == a);
}

/// @brief Halve the edge (a,b), segment or not, without legalizing.
inline int halve_edge(Mesh2D &M, int a, int b)
{
    int s = M.segment_index(a, b);
    if (s >= 0) return M.split_segment_midpoint(s, /*legalize=*/false);
    return M.split_edge_midpoint(a, b);
}

} // namespace detail

/**
 * @brief Rivara longest-edge bisection of the triangle containing p.
 * @return the number of vertices added
 *
 * Walk from that triangle to its longest-edge neighbour, and on, until a pair
 * is reached whose shared edge is the longest edge of both (or is on the
 * boundary): that is the longest-edge propagation path, LEPP. Halving the
 * terminal edge bisects both its triangles at once, so no hanging node is ever
 * created. Repeat until the triangle we started from has itself been bisected.
 *
 * The walk terminates because edge lengths strictly increase along it. The
 * refinement is non-degenerate: every angle it can ever produce is at least
 * half the smallest angle of the mesh it started from, however many times it
 * is applied, which is the property the barycentric split lacks.
 *
 * Identified by a POINT rather than a triangle index because bisection
 * recycles indices as it goes.
 */
inline int bisect_at(Mesh2D &M, const Point &p, int hint = -1, int max_steps = 1 << 16)
{
    int added = 0;
    int t0 = M.locate(p, hint);
    if (t0 < 0) return 0;
    std::array<int, 3> id0 = M.triangle(t0);

    for (int outer = 0; outer < max_steps; ++outer)
    {
        int t = M.locate(p, t0 >= 0 && M.alive(t0) ? t0 : hint);
        if (t < 0) return added;
        // once the triangle around p is no longer the one we started with, the
        // original has been bisected and we are done
        std::array<int, 3> id = M.triangle(t);
        bool same = (id[0] == id0[0] || id[0] == id0[1] || id[0] == id0[2])
                 && (id[1] == id0[0] || id[1] == id0[1] || id[1] == id0[2])
                 && (id[2] == id0[0] || id[2] == id0[1] || id[2] == id0[2]);
        if (!same) return added;

        // walk the LEPP to a terminal pair
        int cur = t;
        for (int step = 0; step < max_steps; ++step)
        {
            int i = 0;
            M.longest_edge2(cur, &i);
            int a = M.triangle(cur)[(i + 1) % 3], b = M.triangle(cur)[(i + 2) % 3];
            int u = M.neighbour(cur, i);
            if (u < 0 || detail::is_longest_of(M, u, a, b))
            {
                if (detail::halve_edge(M, a, b) < 0) return added;   // refuse rather than corrupt
                ++added;
                break;
            }
            cur = u;
        }
    }
    return added;
}

/**
 * @brief Rivara bisection of each named triangle, once per level.
 * @return the number of vertices added
 *
 * Each triangle is remembered by its centroid before anything moves, so the
 * list stays meaningful while earlier bisections renumber the mesh. Bisecting
 * one triangle may bisect others along its propagation path; that is how
 * conformity is kept, and it is why the count of new vertices can exceed the
 * number of triangles asked for.
 */
inline int bisect_triangles(Mesh2D &M, const std::vector<int> &marked, int levels = 1)
{
    // A seed is a point plus one of its triangle's VERTICES.  Vertex indices are
    // stable (the mesh only appends), so vertex_triangle() gives a live triangle
    // next to the seed at any later level -- a hint that keeps locate()'s walk
    // short and local instead of aiming it across the whole mesh.
    std::vector<std::pair<Point, int>> seeds;
    for (int t : marked)
        if (t >= 0 && t < M.tri_capacity() && M.alive(t))
            seeds.emplace_back(M.centroid(t), M.triangle(t)[0]);

    int added = 0;
    for (int lev = 0; lev < levels; ++lev)
        for (const auto &s : seeds) added += bisect_at(M, s.first, M.vertex_triangle(s.second));
    return added;
}

namespace detail {

/**
 * @brief Insert the circumcentre of each named triangle, by Ruppert's rule.
 * @param new_vertices when given, receives the vertices added
 * @param surviving    insert only for the triangles that are still in the mesh
 *                     when their turn comes
 * @return the number of vertices added
 *
 * A circumcentre inside the diametral circle of a segment is not inserted and
 * the segment is split instead.  The quality loop is left to the caller.
 *
 * Without `surviving` every circumcentre is computed first and then inserted,
 * whatever the earlier insertions did to its triangle.  Neighbouring triangles
 * have circumcentres close to each other, so this leaves short edges that the
 * quality loop then has to repair with many more points.  With `surviving` a
 * triangle that an earlier insertion has already replaced is passed over: it
 * has been refined.
 */
inline int insert_circumcentres(Mesh2D &M, const std::vector<int> &marked, std::vector<int> *new_vertices = nullptr,
                                bool surviving = false)
{
    // point plus a vertex of its triangle, so locate() gets a local hint later
    struct Item { Point c; int v; Point g; std::array<int, 3> id; };
    std::vector<Item> cc;
    for (int t : marked)
    {
        if (t < 0 || t >= M.tri_capacity() || !M.alive(t)) continue;
        std::array<int, 3> id = M.triangle(t);
        std::sort(id.begin(), id.end());
        try { cc.push_back(Item{M.circumcentre_of(t), M.triangle(t)[0], M.centroid(t), id}); }
        catch (const std::runtime_error &) {}
    }

    detail::SegmentGrid grid;
    grid.build(M);
    int added = 0;
    for (const Item &item : cc)
    {
        const Point &c = item.c;
        if (surviving)
        {
            int t = M.locate(item.g, M.vertex_triangle(item.v));
            if (t < 0) continue;
            std::array<int, 3> id = M.triangle(t);
            std::sort(id.begin(), id.end());
            if (id != item.id) continue;
        }
        if (grid.stale(M)) grid.build(M);
        std::vector<int> cand = grid.candidates(M, c);   // copy: splitting clobbers the buffer
        bool split_any = false;
        for (int s : cand)
        {
            if (s >= M.nsegments()) continue;
            int a = M.segments()[s][0], b = M.segments()[s][1];
            if (!detail::encroaches(M.point(a), M.point(b), c)) continue;
            int v = M.split_segment_midpoint(s);
            if (v < 0) continue;
            ++added; split_any = true;
            if (new_vertices) new_vertices->push_back(v);
        }
        if (split_any) continue;                 // the neighbourhood changed; the quality loop finishes it
        int v = M.insert_point(c, 0, M.vertex_triangle(item.v), /*respect_segments=*/true);
        if (v >= 0) { ++added; if (new_vertices) new_vertices->push_back(v); }
    }
    return added;
}

} // namespace detail

/**
 * @brief Delaunay refinement of the named triangles: insert their circumcentres.
 * @return the number of vertices added
 *
 * Unlike the other two this keeps the mesh a constrained Delaunay
 * triangulation and keeps the quality guarantee, because it is the same
 * operation Ruppert refinement performs and it obeys the same rule: a
 * circumcentre that would fall inside the diametral circle of a boundary
 * segment is not inserted, the segment is split instead.  After the pass the
 * ordinary quality loop runs over the whole mesh, so the result still meets
 * `opt`.
 *
 * One pass over the marked set. Call it again for another level.
 */
inline int refine_triangles(Mesh2D &M, const std::vector<int> &marked, const RefineOptions &opt)
{
    int added = detail::insert_circumcentres(M, marked);
    added += refine(M, opt);                     // restore the angle and size targets everywhere
    return added;
}

// ---------------------------------------------------------------------------
//  refine_local: refine the part of a mesh that a polygon covers.
//
//  The polygon only selects triangles.  It never becomes part of the mesh: no
//  vertex is put on it, no segment follows it, and the mesh does not conform
//  to it.  A mesh has triangles only inside its domain, so selecting triangles
//  cuts the polygon down to the domain by itself: a hole that the polygon
//  covers has no triangles to select and stays empty, and the part of the
//  polygon outside the outer boundary selects nothing.  Boundary segments
//  inside the polygon are split at their midpoints as the triangles next to
//  them shrink, and each half keeps the marker of its segment.
// ---------------------------------------------------------------------------

namespace detail {

/// @brief Do the closed segments (a,b) and (c,d) have a point in common?  Exact.
inline bool segments_touch(const Point &a, const Point &b, const Point &c, const Point &d)
{
    auto on = [](const Point &p, const Point &q, const Point &r) {   // r on [p,q], given the three are collinear
        return std::min(p.x, q.x) <= r.x && r.x <= std::max(p.x, q.x)
            && std::min(p.y, q.y) <= r.y && r.y <= std::max(p.y, q.y);
    };
    int o1 = pred::orient2d(a.x, a.y, b.x, b.y, c.x, c.y);
    int o2 = pred::orient2d(a.x, a.y, b.x, b.y, d.x, d.y);
    int o3 = pred::orient2d(c.x, c.y, d.x, d.y, a.x, a.y);
    int o4 = pred::orient2d(c.x, c.y, d.x, d.y, b.x, b.y);
    if (o1 != o2 && o3 != o4) return true;
    if (o1 == 0 && on(a, b, c)) return true;
    if (o2 == 0 && on(a, b, d)) return true;
    if (o3 == 0 && on(c, d, a)) return true;
    if (o4 == 0 && on(c, d, b)) return true;
    return false;
}

/// @brief Do (a,b) and (c,d) cross at a point inside both?  Exact.
inline bool segments_cross(const Point &a, const Point &b, const Point &c, const Point &d)
{
    int o1 = pred::orient2d(a.x, a.y, b.x, b.y, c.x, c.y);
    int o2 = pred::orient2d(a.x, a.y, b.x, b.y, d.x, d.y);
    int o3 = pred::orient2d(c.x, c.y, d.x, d.y, a.x, a.y);
    int o4 = pred::orient2d(c.x, c.y, d.x, d.y, b.x, b.y);
    return o1 * o2 < 0 && o3 * o4 < 0;
}

/**
 * @brief A simple polygon used as a region: which triangles does it cover?
 *
 * The constructor cleans the ring (a repeated closing vertex and repeated
 * consecutive vertices are dropped, the order is made counter-clockwise) and
 * refuses what is not a simple polygon: fewer than 3 distinct vertices, a
 * coordinate that is not finite, zero area, or two sides that touch or cross.
 */
class PolygonRegion {
public:
    explicit PolygonRegion(std::vector<Point> p, const std::string &who = "refine_local")
    {
        for (const Point &q : p)
            if (!std::isfinite(q.x) || !std::isfinite(q.y))
                throw std::invalid_argument(who + ": the polygon has a coordinate that is not finite");
        std::vector<Point> r;
        for (const Point &q : p) if (r.empty() || !(r.back() == q)) r.push_back(q);
        while (r.size() > 1 && r.front() == r.back()) r.pop_back();
        if (r.size() < 3)
            throw std::invalid_argument(who + ": the polygon needs at least 3 distinct vertices");

        const std::size_t n = r.size();
        double a2 = 0.0;
        for (std::size_t i = 0; i < n; ++i)
        {
            const Point &u = r[i], &v = r[(i + 1) % n];
            a2 += (u.x - r[0].x) * (v.y - r[0].y) - (u.y - r[0].y) * (v.x - r[0].x);
        }
        if (a2 == 0.0) throw std::invalid_argument(who + ": the polygon has zero area");
        if (a2 < 0.0) std::reverse(r.begin(), r.end());
        area_ = 0.5 * std::abs(a2);

        // simple: sides that are not neighbours must not meet at all, and
        // neighbours may share their common vertex only (no fold back)
        for (std::size_t i = 0; i < n; ++i)
        {
            const Point &a = r[i], &b = r[(i + 1) % n], &c = r[(i + 2) % n];
            if (pred::orient2d(a.x, a.y, b.x, b.y, c.x, c.y) == 0
                && (a.x - b.x) * (c.x - b.x) + (a.y - b.y) * (c.y - b.y) > 0.0)
                throw std::invalid_argument(who + ": the polygon folds back on itself at ("
                                            + num(b.x) + ", " + num(b.y) + ")");
            for (std::size_t j = i + 2; j < n; ++j)
            {
                if (i == 0 && j == n - 1) continue;          // neighbours through the closing vertex
                if (segments_touch(a, b, r[j], r[(j + 1) % n]))
                    throw std::invalid_argument(who + ": the polygon crosses or touches itself (sides "
                        + std::to_string(i) + " and " + std::to_string(j)
                        + "). A region must be a simple polygon.");
            }
        }

        lo_ = hi_ = r[0];
        for (const Point &q : r)
        {
            lo_.x = std::min(lo_.x, q.x); lo_.y = std::min(lo_.y, q.y);
            hi_.x = std::max(hi_.x, q.x); hi_.y = std::max(hi_.y, q.y);
        }
        pts_ = std::move(r);
    }

    double area() const { return area_; }
    const std::vector<Point> &points() const { return pts_; }

    /// @brief Is q inside the polygon?  Crossing number on orient2d, as Domain::contains.
    bool contains(const Point &q) const
    {
        if (q.x < lo_.x || q.x > hi_.x || q.y < lo_.y || q.y > hi_.y) return false;
        int wind = 0;
        const std::size_t n = pts_.size();
        for (std::size_t i = 0; i < n; ++i)
        {
            const Point &a = pts_[i], &b = pts_[(i + 1) % n];
            if (a.y <= q.y)
            {
                if (b.y > q.y && pred::orient2d(a.x, a.y, b.x, b.y, q.x, q.y) > 0) ++wind;
            }
            else
            {
                if (b.y <= q.y && pred::orient2d(a.x, a.y, b.x, b.y, q.x, q.y) < 0) --wind;
            }
        }
        return wind != 0;
    }

    /// @brief Does the segment (a,b) cross a side of the polygon?
    bool crossed_by(const Point &a, const Point &b) const
    {
        const std::size_t n = pts_.size();
        for (std::size_t i = 0; i < n; ++i)
            if (segments_cross(a, b, pts_[i], pts_[(i + 1) % n])) return true;
        return false;
    }

    /**
     * @brief Area of the part of the triangle (a,b,c) that the polygon covers.
     *
     * The polygon is clipped by the three sides of the triangle in turn
     * (Sutherland-Hodgman).  A polygon that is not convex can leave coincident
     * sides behind, which have no area, so the shoelace sum of what is left is
     * still the area of the intersection.
     */
    double overlap(const Point &a, Point b, Point c) const
    {
        if (std::max({a.x, b.x, c.x}) < lo_.x || std::min({a.x, b.x, c.x}) > hi_.x
         || std::max({a.y, b.y, c.y}) < lo_.y || std::min({a.y, b.y, c.y}) > hi_.y) return 0.0;
        const double o = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        if (o == 0.0) return 0.0;
        if (o < 0.0) std::swap(b, c);

        const Point tri[3] = {a, b, c};
        in_ = pts_;
        for (int e = 0; e < 3 && !in_.empty(); ++e)
        {
            const Point &p = tri[e], &q = tri[(e + 1) % 3];
            out_.clear();
            const std::size_t n = in_.size();
            for (std::size_t i = 0; i < n; ++i)
            {
                const Point &u = in_[i], &v = in_[(i + 1) % n];
                const double su = (q.x - p.x) * (u.y - p.y) - (q.y - p.y) * (u.x - p.x);
                const double sv = (q.x - p.x) * (v.y - p.y) - (q.y - p.y) * (v.x - p.x);
                if (su >= 0.0) out_.push_back(u);
                if ((su > 0.0 && sv < 0.0) || (su < 0.0 && sv > 0.0))
                {
                    const double w = su / (su - sv);
                    out_.push_back(Point{u.x + w * (v.x - u.x), u.y + w * (v.y - u.y)});
                }
            }
            in_.swap(out_);
        }
        if (in_.size() < 3) return 0.0;
        double s = 0.0;
        const std::size_t n = in_.size();
        for (std::size_t i = 0; i < n; ++i)
        {
            const Point &u = in_[i], &v = in_[(i + 1) % n];
            s += (u.x - in_[0].x) * (v.y - in_[0].y) - (u.y - in_[0].y) * (v.x - in_[0].x);
        }
        return s > 0.0 ? 0.5 * s : 0.0;
    }

    /// @brief A triangle is covered when more than this part of it, or of the polygon, is in the overlap.
    static constexpr double kCovered = 1e-12;

    /// @brief Is triangle t selected?  By its centroid, or by having area in common with the polygon.
    bool selects(const Mesh2D &M, int t, bool by_centroid) const
    {
        if (by_centroid) return contains(M.centroid(t));
        const auto &T = M.triangle(t);
        const double ov = overlap(M.point(T[0]), M.point(T[1]), M.point(T[2]));
        return ov > kCovered * std::min(std::abs(M.area(t)), area_);
    }

private:
    std::vector<Point> pts_;
    Point lo_, hi_;
    double area_ = 0.0;
    mutable std::vector<Point> in_, out_;       // clipping buffers
};

/**
 * @brief Is the edge opposite local vertex i of t Delaunay, up to rounding?
 *
 * The exact test fails on a structured mesh: the four corners of a cell are on
 * one circle only up to the rounding of their coordinates, so the exact
 * predicate calls one of the two diagonals wrong by an amount of that size.
 * Here the edge is accepted unless the two angles facing it add up to more
 * than pi by a margin, sin(alpha + beta) < -1e-10.
 */
inline bool delaunay_within_rounding(const Mesh2D &M, int t, int i)
{
    if (M.locally_delaunay(t, i)) return true;
    int u = M.neighbour(t, i);
    int j = M.local_neighbour(u, t);
    const Point &p = M.point(M.triangle(t)[i]), &q = M.point(M.triangle(u)[j]);
    const Point &a = M.point(M.triangle(t)[(i + 1) % 3]), &b = M.point(M.triangle(t)[(i + 2) % 3]);
    const double c1 = (a.x - p.x) * (b.y - p.y) - (a.y - p.y) * (b.x - p.x);     // |pa||pb| sin(alpha)
    const double d1 = (a.x - p.x) * (b.x - p.x) + (a.y - p.y) * (b.y - p.y);     // |pa||pb| cos(alpha)
    const double c2 = (b.x - q.x) * (a.y - q.y) - (b.y - q.y) * (a.x - q.x);
    const double d2 = (b.x - q.x) * (a.x - q.x) + (b.y - q.y) * (a.y - q.y);
    const double scale = std::sqrt(sqdist(p, a) * sqdist(p, b) * sqdist(q, a) * sqdist(q, b));
    return c1 * d2 + d1 * c2 >= -1e-10 * scale;
}

/// @brief A closed chain of boundary edges, the domain on its left.
struct BoundaryLoop {
    std::vector<int> vertices;
    double area = 0.0;          ///< signed: positive for an outer boundary, negative for a hole
};

/**
 * @brief The boundary of the mesh as closed loops.
 *
 * A boundary edge is an edge with a triangle on one side only.  Taken in the
 * order of its triangle it has the domain on its left, so an outer boundary
 * comes out counter-clockwise and a hole clockwise.
 */
inline std::vector<BoundaryLoop> boundary_loops(const Mesh2D &M)
{
    std::vector<std::array<int, 2>> edge;
    for (int t = 0; t < M.tri_capacity(); ++t)
    {
        if (!M.alive(t)) continue;
        for (int i = 0; i < 3; ++i)
            if (M.neighbour(t, i) < 0) edge.push_back({M.triangle(t)[(i + 1) % 3], M.triangle(t)[(i + 2) % 3]});
    }
    std::vector<int> first(M.npoints(), -1), next(edge.size(), -1);
    for (int e = static_cast<int>(edge.size()) - 1; e >= 0; --e) { next[e] = first[edge[e][0]]; first[edge[e][0]] = e; }

    std::vector<char> used(edge.size(), 0);
    std::vector<BoundaryLoop> loops;
    for (std::size_t e0 = 0; e0 < edge.size(); ++e0)
    {
        if (used[e0]) continue;
        BoundaryLoop L;
        int e = static_cast<int>(e0);
        while (e >= 0 && !used[e])
        {
            used[e] = 1;
            L.vertices.push_back(edge[e][0]);
            int f = first[edge[e][1]];
            while (f >= 0 && used[f]) f = next[f];
            e = f;
        }
        const Point &o = M.point(L.vertices[0]);
        double s = 0.0;
        for (std::size_t i = 0; i < L.vertices.size(); ++i)
        {
            const Point &u = M.point(L.vertices[i]), &v = M.point(L.vertices[(i + 1) % L.vertices.size()]);
            s += (u.x - o.x) * (v.y - o.y) - (u.y - o.y) * (v.x - o.x);
        }
        L.area = 0.5 * s;
        loops.push_back(std::move(L));
    }
    return loops;
}

/**
 * @brief Smallest angle the domain has at a boundary vertex, in degrees (180 on a straight side).
 * @param sharp when given, receives the vertices where it is below `limit` degrees
 */
inline double smallest_boundary_angle(const Mesh2D &M, const std::vector<BoundaryLoop> &loops,
                                      std::vector<int> *sharp = nullptr, double limit = 60.0)
{
    const double kPi = 3.14159265358979323846;
    double best = 2.0 * kPi;
    for (const BoundaryLoop &L : loops)
    {
        const std::size_t n = L.vertices.size();
        if (n < 3) continue;
        for (std::size_t i = 0; i < n; ++i)
        {
            const Point &p = M.point(L.vertices[(i + n - 1) % n]), &c = M.point(L.vertices[i]),
                        &q = M.point(L.vertices[(i + 1) % n]);
            // from the side that leaves c, counter-clockwise to the side that arrives: the domain is on the left
            double ang = std::atan2((q.x - c.x) * (p.y - c.y) - (q.y - c.y) * (p.x - c.x),
                                    (q.x - c.x) * (p.x - c.x) + (q.y - c.y) * (p.y - c.y));
            if (ang <= 0.0) ang += 2.0 * kPi;
            best = std::min(best, ang);
            if (sharp && ang * 180.0 / kPi < limit) sharp->push_back(L.vertices[i]);
        }
    }
    return best * 180.0 / kPi;
}

} // namespace detail

/// @brief What refine_local is asked for.
struct LocalRefineOptions {
    /// Largest area a selected triangle may keep.  0 means no limit.
    double max_area = 0.0;
    /// Longest edge a selected triangle may keep.  0 means no limit.
    double max_edge = 0.0;
    /// Without a size limit: how many times every selected triangle is refined.
    int levels = 0;
    /// false: Delaunay refinement (circumcentres).  true: Rivara longest-edge bisection.
    bool bisect = false;
    /// false: a triangle is selected when the polygon covers part of it.  true: when its centroid is inside.
    bool by_centroid = false;
    /**
     * Angle bound of the Delaunay refinement, in degrees.  Negative, the
     * default, takes the smaller of 20 and 0.999 times the smallest angle of the selected
     * triangles, so that the bound can be reached at a sharp corner the
     * polygon covers.  It holds for the selected triangles and for every
     * triangle the call creates; the rest of the mesh is left as it is.
     */
    double min_angle = -1.0;
    /// Hard cap on the vertex count; exceeding it throws.
    int max_points = 500000;
    /**
     * As MeshOptions::exempt_corners: the angle bound does not apply to
     * triangles whose smallest angle is at a corner of the domain sharper than
     * the bound, and the default bound is 20 whatever the selected triangles are.
     */
    bool exempt_corners = false;
};

/// @brief What refine_local found and did.
struct LocalRefineReport {
    int selected = 0;               ///< triangles the polygon selected at the start
    int passes = 0;                 ///< refinement passes done
    int added = 0;                  ///< vertices added
    int segment_splits = 0;         ///< boundary segments split
    std::vector<int> split_markers; ///< markers of the split segments, sorted
    int holes_inside = 0;           ///< holes of the mesh that lie wholly inside the polygon
    std::vector<int> hole_markers;  ///< their markers, sorted
    double polygon_area = 0.0;      ///< area of the polygon
    double covered_area = 0.0;      ///< area of the polygon that the mesh covers
    bool clipped = false;           ///< part of the polygon is outside the mesh (beyond the boundary or in a hole)
    double min_angle = 0.0;         ///< the angle bound used (0 for bisection)
    double boundary_angle = 180.0;  ///< smallest angle of the domain at a boundary vertex
    std::vector<int> sharp_corners; ///< exempt_corners: the vertices whose corner is sharper than the bound
};

/**
 * @brief Refine the triangles of M that the polygon covers.
 * @return the number of vertices added
 * @throws std::invalid_argument for a polygon that is not simple, for options
 *         that do not say how far to refine, and for Delaunay refinement of a
 *         mesh that is not constrained Delaunay
 * @throws std::runtime_error when the point budget is exhausted, or a boundary
 *         segment would have to be split below the feature floor
 *
 * With a size limit the selected triangles are refined until every one of
 * them meets it.  Without one, every selected triangle is refined `levels`
 * times.  The selection is made again from the polygon whenever it is needed,
 * so it follows the mesh as it changes.  When the polygon covers no triangle
 * nothing is done and 0 is returned, with `selected == 0` in the report.
 *
 * The mesh stays conforming.  Delaunay refinement inserts a point and rebuilds
 * the triangles around it, and bisection halves an edge only where it is the
 * longest edge of both its triangles, so neither can leave a hanging node.
 *
 * Works in place and only appends vertices.  Call M.compact(false) afterwards.
 */
inline int refine_local(Mesh2D &M, const std::vector<Point> &polygon, const LocalRefineOptions &opt,
                        LocalRefineReport *report = nullptr)
{
    const std::string who = "refine_local";
    if (!(opt.max_area >= 0.0) || !std::isfinite(opt.max_area))
        throw std::invalid_argument(who + ": max_area must be a positive number, or 0 for no limit");
    if (!(opt.max_edge >= 0.0) || !std::isfinite(opt.max_edge))
        throw std::invalid_argument(who + ": max_edge must be a positive number, or 0 for no limit");
    const bool sized = opt.max_area > 0.0 || opt.max_edge > 0.0;
    if (sized && opt.levels != 0)
        throw std::invalid_argument(who + ": give a size limit (max_area, max_edge) or levels, not both");
    if (!sized && opt.levels < 1)
        throw std::invalid_argument(who + ": nothing says how far to refine. Give max_area, max_edge, or levels >= 1");

    const detail::PolygonRegion R(polygon, who);
    LocalRefineReport rep;
    rep.polygon_area = R.area();

    // ---- what the polygon meets ------------------------------------------------
    std::vector<int> sel;
    for (int t = 0; t < M.tri_capacity(); ++t)
    {
        if (!M.alive(t)) continue;
        const auto &T = M.triangle(t);
        const double ov = R.overlap(M.point(T[0]), M.point(T[1]), M.point(T[2]));
        rep.covered_area += ov;
        const bool in = opt.by_centroid ? R.contains(M.centroid(t))
                                        : ov > detail::PolygonRegion::kCovered * std::min(std::abs(M.area(t)), R.area());
        if (in) sel.push_back(t);
    }
    rep.selected = static_cast<int>(sel.size());
    rep.clipped  = rep.covered_area < rep.polygon_area * (1.0 - 1e-9);

    const std::vector<detail::BoundaryLoop> loops = detail::boundary_loops(M);
    std::vector<int> sharp;                                  // corners below 60 degrees, see RefineOptions::corners
    rep.boundary_angle = std::min(180.0, detail::smallest_boundary_angle(M, loops, &sharp));
    for (const detail::BoundaryLoop &L : loops)
    {
        if (L.area >= 0.0) continue;                         // an outer boundary
        const std::size_t n = L.vertices.size();
        bool inside = true;
        for (std::size_t i = 0; i < n && inside; ++i) inside = R.contains(M.point(L.vertices[i]));
        for (std::size_t i = 0; i < n && inside; ++i)
            inside = !R.crossed_by(M.point(L.vertices[i]), M.point(L.vertices[(i + 1) % n]));
        if (!inside) continue;
        ++rep.holes_inside;
        for (std::size_t i = 0; i < n; ++i)
        {
            int s = M.segment_index(L.vertices[i], L.vertices[(i + 1) % n]);
            if (s >= 0) rep.hole_markers.push_back(M.segment_markers()[s]);
        }
    }
    std::sort(rep.hole_markers.begin(), rep.hole_markers.end());
    rep.hole_markers.erase(std::unique(rep.hole_markers.begin(), rep.hole_markers.end()), rep.hole_markers.end());

    if (sel.empty()) { if (report) *report = rep; return 0; }

    std::map<int, int> segs_before;
    for (int s = 0; s < M.nsegments(); ++s) ++segs_before[M.segment_markers()[s]];
    const int points_before = M.npoints(), nsegs_before = M.nsegments();

    auto selects = [&](const Mesh2D &m, int t) { return R.selects(m, t, opt.by_centroid); };
    auto over_budget = [&]() {
        if (M.npoints() > opt.max_points)
            throw std::runtime_error(who + ": stopped at the budget of " + std::to_string(opt.max_points)
                + " points with " + std::to_string(M.ntriangles()) + " triangles. Raise max_points, or ask for "
                  "larger triangles or fewer levels.");
    };

    if (!opt.bisect)
    {
        // The insertion rebuilds the triangles whose circumcircles hold the new
        // point, which is right only in a Delaunay mesh.
        for (int t = 0; t < M.tri_capacity(); ++t)
        {
            if (!M.alive(t)) continue;
            for (int i = 0; i < 3; ++i)
                if (!M.edge_is_segment(t, i) && !detail::delaunay_within_rounding(M, t, i))
                    throw std::invalid_argument(who + ": Delaunay refinement needs a constrained Delaunay mesh, and "
                        "this one is not (as after bisect_triangles, split_triangles or a mapped mesh). Use bisection "
                        "(method=\"bisect\" in Python), or restore_delaunay first, which changes triangles all "
                        "over the mesh.");
        }

        RefineOptions ro;
        ro.min_angle = opt.min_angle;
        if (ro.min_angle < 0.0)
        {
            ro.min_angle = 20.0;
            // a little below the smallest angle: where a corner of the domain has exactly that angle,
            // the new triangles in it have it only up to rounding, and would be split without end
            if (!opt.exempt_corners)
                for (int t : sel) ro.min_angle = std::min(ro.min_angle, 0.999 * M.min_angle(t));
        }
        if (opt.exempt_corners)
        {
            detail::smallest_boundary_angle(M, loops, &rep.sharp_corners, ro.min_angle / 0.999);
            ro.exempt = rep.sharp_corners;
        }
        rep.min_angle  = ro.min_angle;
        ro.max_points  = opt.max_points;
        ro.input_angle = rep.boundary_angle;
        ro.local       = true;
        ro.corners     = sharp;
        ro.size_where  = selects;
        Point lo{1e300, 1e300}, hi{-1e300, -1e300};
        for (const Point &p : M.points())
        {
            lo.x = std::min(lo.x, p.x); lo.y = std::min(lo.y, p.y);
            hi.x = std::max(hi.x, p.x); hi.y = std::max(hi.y, p.y);
        }
        ro.min_feature = 1e-9 * std::sqrt((hi.x - lo.x) * (hi.x - lo.x) + (hi.y - lo.y) * (hi.y - lo.y));

        auto run = [&]() {
            rep.passes = 0;
            if (sized)
            {
                ro.max_area = opt.max_area;
                ro.max_edge = opt.max_edge;
                refine(M, ro);
                rep.passes = 1;
            }
            else
            {
                for (int lev = 0; lev < opt.levels; ++lev)
                {
                    std::vector<int> marked, fresh;
                    for (int t = 0; t < M.tri_capacity(); ++t) if (M.alive(t) && selects(M, t)) marked.push_back(t);
                    if (marked.empty()) break;
                    detail::insert_circumcentres(M, marked, &fresh, /*surviving=*/true);
                    over_budget();
                    refine(M, ro, nullptr, &fresh);
                    ++rep.passes;
                }
            }
        };
        // The selected triangles can all be well shaped while the refinement still reaches a sharp
        // corner next to the polygon, where the default bound is out of reach.  Then start again
        // with the bound that this corner allows.
        const double reachable = 0.999 * rep.boundary_angle;
        if (opt.min_angle < 0.0 && !opt.exempt_corners && ro.min_angle > reachable)
        {
            const Mesh2D start = M;
            try { run(); }
            catch (const FeatureFloorError &) { M = start; rep.min_angle = ro.min_angle = reachable; run(); }
        }
        else run();
    }
    else
    {
        const double e2 = opt.max_edge * opt.max_edge;
        auto too_big = [&](int t) {
            return (opt.max_area > 0.0 && M.area(t) > opt.max_area) || (e2 > 0.0 && M.longest_edge2(t) > e2);
        };
        struct Seed { Point c; int v; std::array<int, 3> id; };
        for (int pass = 0; sized || pass < opt.levels; ++pass)
        {
            std::vector<Seed> seeds;
            for (int t = 0; t < M.tri_capacity(); ++t)
            {
                if (!M.alive(t) || (sized && !too_big(t)) || !selects(M, t)) continue;
                std::array<int, 3> id = M.triangle(t);
                std::sort(id.begin(), id.end());
                seeds.push_back(Seed{M.centroid(t), M.triangle(t)[0], id});
            }
            if (seeds.empty()) break;
            int n = 0;
            for (const Seed &s : seeds)
            {
                // a triangle that the bisection of an earlier one has already
                // split (to keep the mesh conforming) is not split again
                int t = M.locate(s.c, M.vertex_triangle(s.v));
                if (t < 0) continue;
                std::array<int, 3> id = M.triangle(t);
                std::sort(id.begin(), id.end());
                if (id != s.id) continue;
                n += bisect_at(M, s.c, t);
                over_budget();
            }
            ++rep.passes;
            if (n == 0) break;
        }
    }

    rep.added = M.npoints() - points_before;
    rep.segment_splits = M.nsegments() - nsegs_before;
    std::map<int, int> segs_after;
    for (int s = 0; s < M.nsegments(); ++s) ++segs_after[M.segment_markers()[s]];
    for (const auto &kv : segs_after)
        if (kv.second > segs_before[kv.first]) rep.split_markers.push_back(kv.first);
    if (report) *report = rep;
    return rep.added;
}


} // namespace femd

#endif // FEMD_TRIANGULATE_LOCAL_REFINE_HPP
