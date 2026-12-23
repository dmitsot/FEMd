//
//  refine_to_size.hpp  --  refine a mesh until its triangles have the size that a
//                          function h(x, y) asks for.
//
//  The size function is only evaluated, in batches, at points of the mesh.  In
//  every pass the triangles that were created since the last one are sampled on a
//  lattice, a target is found for every triangle, and those with an edge longer
//  than their target are refined.  A target is the smallest value sampled in the
//  triangle, so at the end
//
//      longest edge of t  <=  h  at every sample in t.
//
//  The samples are at most about one percent of the size of the domain apart, also
//  in a coarse mesh, and there are at least 7 in each triangle.  They lie strictly
//  inside it (by 1e-6 of its size), so an h with a jump between two triangles is
//  read on the right side, and an h that is known only in the domain is never read
//  outside because of rounding.
//
//  The grade.  An h that changes fast, or jumps, asks for a small triangle next to
//  a large one.  With grade g > 0 it is replaced by the largest function below it
//  whose slope is at most g:
//
//      H(x) = min over y of  h(y) + g |x - y|.
//
//  The minimum is taken along the edges of the mesh, by Dijkstra's algorithm from
//  all vertices at once, and is done again in every pass.
//
//  Nothing is coarsened: where the mesh is finer than h it stays as it is.
//
//  This header uses refine() and the public interface of Mesh2D and changes neither.
//
#ifndef FEMD_TRIANGULATE_REFINE_TO_SIZE_HPP
#define FEMD_TRIANGULATE_REFINE_TO_SIZE_HPP

#include "femd/mesh/mesh2d.hpp"
#include "femd/triangulate/local_refine.hpp"
#include "femd/triangulate/refine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace femd {

/// @brief The size at many points at once: writes h.size() == p.size() positive values (infinity is no limit).
using SizeFunction = std::function<void(const std::vector<Point> &p, std::vector<double> &h)>;

/// @brief What refine_to_size is asked for, beside h.
struct SizeRefineOptions {
    /// Largest slope of the size.  0 takes h as it is.
    double grade = 0.3;
    /// false: Delaunay refinement (circumcentres).  true: Rivara longest-edge bisection.
    bool bisect = false;
    /**
     * Angle bound of the Delaunay refinement in degrees, for every triangle the call creates.
     * Negative, the default: 20, or 0.999 times the sharpest corner of the domain when the
     * refinement gets stuck there.
     */
    double min_angle = -1.0;
    /// Hard cap on the vertex count; exceeding it throws.
    int max_points = 500000;
    /// As LocalRefineOptions::exempt_corners.
    bool exempt_corners = false;
};

/// @brief What refine_to_size did.
struct SizeRefineReport {
    int passes = 0;                 ///< refinement passes done
    int added = 0;                  ///< vertices added
    int segment_splits = 0;         ///< boundary segments split
    std::vector<int> split_markers; ///< markers of the split segments, sorted
    double h_min = 0.0;             ///< smallest target of a triangle at the end
    double h_max = 0.0;             ///< largest one (infinity where nothing limits the size)
    int graded = 0;                 ///< triangles at the end whose target is below h because of the grade
    int too_large = 0;              ///< triangles at the end above their target (0 unless an insertion was refused)
    double min_angle = 0.0;         ///< the angle bound used (0 for bisection)
    double boundary_angle = 180.0;  ///< smallest angle of the domain at a boundary vertex
    std::vector<int> sharp_corners; ///< exempt_corners: the vertices whose corner is sharper than the bound
};

namespace detail {

/**
 * @brief Lower the values at the vertices until none exceeds another by more than grade times the
 *        distance between them, measured along the edges: the largest such function below the given one.
 */
inline void limit_slope(const Mesh2D &M, std::vector<double> &value, double grade)
{
    typedef std::pair<double, int> Item;
    std::vector<Item> start;
    start.reserve(value.size());
    for (int i = 0; i < M.npoints(); ++i) if (std::isfinite(value[i])) start.emplace_back(value[i], i);
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap(std::greater<Item>(), std::move(start));
    std::vector<int> ring;
    while (!heap.empty())
    {
        const Item top = heap.top(); heap.pop();
        if (top.first > value[top.second]) continue;
        M.one_ring(top.second, ring);
        for (int t : ring)
            for (int w : M.triangle(t))
            {
                const double d = top.first + grade * std::sqrt(sqdist(M.point(top.second), M.point(w)));
                if (d < value[w]) { value[w] = d; heap.emplace(d, w); }
            }
    }
}

/// @brief The targets of the triangles of a mesh that is being refined.
class SizeField {
public:
    SizeField(const Mesh2D &M, const SizeFunction &h, double grade) : h_(h), grade_(grade)
    {
        double area = 0.0;
        for (int t = 0; t < M.tri_capacity(); ++t) if (M.alive(t)) area += M.area(t);
        spacing_ = 0.01 * std::sqrt(area);
    }

    /// @brief Bring the targets up to date: sample the new triangles, then limit the slope.
    void update(const Mesh2D &M)
    {
        const double inf = std::numeric_limits<double>::infinity();
        const int nt = M.tri_capacity();
        id_.resize(nt, {-1, -1, -1});
        low_.resize(nt, inf);
        at_.resize(nt, {inf, inf, inf});

        // ---- sample the triangles that were not here the last time -----------------------
        constexpr std::size_t kBatch = 1 << 18;
        std::vector<Point> p;
        std::vector<double> v;
        std::vector<std::pair<int, std::size_t>> own;               // triangle, end of its samples in p
        auto flush = [&]() {
            if (p.empty()) return;
            v.assign(p.size(), 0.0);
            h_(p, v);
            if (v.size() != p.size()) throw std::invalid_argument("refine_to_size: h must give one value for every point");
            std::size_t k = 0;
            for (const auto &o : own)
            {
                const auto &T = M.triangle(o.first);
                for (; k < o.second; ++k)
                {
                    if (!(v[k] > 0.0))
                        throw std::invalid_argument("refine_to_size: h must be positive everywhere in the domain, and it is "
                            + (std::isnan(v[k]) ? std::string("nan") : num(v[k])) + " at (" + num(p[k].x) + ", " + num(p[k].y) + ")");
                    low_[o.first] = std::min(low_[o.first], v[k]);
                    if (grade_ > 0.0)
                        for (int i = 0; i < 3; ++i)
                            at_[o.first][i] = std::min(at_[o.first][i], v[k] + grade_ * std::sqrt(sqdist(p[k], M.point(T[i]))));
                }
            }
            p.clear(); own.clear();
        };
        for (int t = 0; t < nt; ++t)
        {
            if (!M.alive(t) || id_[t] == M.triangle(t)) continue;
            id_[t] = M.triangle(t);
            low_[t] = inf; at_[t] = {inf, inf, inf};
            const Point &a = M.point(id_[t][0]), &b = M.point(id_[t][1]), &c = M.point(id_[t][2]);
            const int n = static_cast<int>(std::min(400.0, std::max(2.0, std::ceil(std::sqrt(M.longest_edge2(t)) / spacing_))));
            auto add = [&](double la, double lb) {
                const double e = 1e-6, x = (1.0 - e) * la + e / 3.0, y = (1.0 - e) * lb + e / 3.0, z = 1.0 - x - y;
                p.push_back(Point{x * a.x + y * b.x + z * c.x, x * a.y + y * b.y + z * c.y});
            };
            for (int i = 0; i <= n; ++i)
                for (int j = 0; i + j <= n; ++j) add(static_cast<double>(i) / n, static_cast<double>(j) / n);
            if (n % 3 != 0) add(1.0 / 3.0, 1.0 / 3.0);
            own.emplace_back(t, p.size());
            if (p.size() >= kBatch) flush();
        }
        flush();

        // ---- the slope: shortest paths along the edges, starting from all vertices ----------------
        if (!(grade_ > 0.0)) return;
        vertex_.assign(M.npoints(), inf);
        for (int t = 0; t < nt; ++t)
            if (M.alive(t))
                for (int i = 0; i < 3; ++i) vertex_[id_[t][i]] = std::min(vertex_[id_[t][i]], at_[t][i]);
        limit_slope(M, vertex_, grade_);
    }

    /// @brief The smallest h sampled in triangle t.
    double sampled(int t) const { return low_[t]; }

    /// @brief The longest edge that triangle t may have.
    double target(int t) const
    {
        double h = low_[t];
        if (grade_ > 0.0) for (int v : id_[t]) h = std::min(h, vertex_[v]);
        return h;
    }

private:
    const SizeFunction &h_;
    double grade_, spacing_ = 0.0;
    std::vector<std::array<int, 3>> id_;       // the triangle each slot had when it was sampled
    std::vector<double> low_;                  // the smallest sample in it
    std::vector<std::array<double, 3>> at_;    // what its samples allow at its vertices
    std::vector<double> vertex_;               // the limited size at the vertices
};

} // namespace detail

/**
 * @brief Refine M until no triangle has an edge longer than h.
 * @return the number of vertices added
 * @throws std::invalid_argument for an h that is not positive somewhere, for options out of range,
 *         and for Delaunay refinement of a mesh that is not constrained Delaunay
 * @throws std::runtime_error when the point budget is exhausted, or a boundary segment would have
 *         to be split below the feature floor
 *
 * Works in place and only appends vertices.  Call M.compact(false) afterwards.
 * What was in the mesh and is small enough is left alone, whatever its shape.
 */
inline int refine_to_size(Mesh2D &M, const SizeFunction &h, const SizeRefineOptions &opt = {}, SizeRefineReport *report = nullptr)
{
    const std::string who = "refine_to_size";
    if (!(opt.grade >= 0.0) || !std::isfinite(opt.grade))
        throw std::invalid_argument(who + ": grade must be a positive number, or 0 for no limit");
    if (opt.bisect && opt.exempt_corners)
        throw std::invalid_argument(who + ": exempt_corners belongs to Delaunay refinement; bisection has no angle target");

    SizeRefineReport rep;
    const std::vector<detail::BoundaryLoop> loops = detail::boundary_loops(M);
    std::vector<int> sharp;                                  // corners below 60 degrees, see RefineOptions::corners
    rep.boundary_angle = std::min(180.0, detail::smallest_boundary_angle(M, loops, &sharp));
    std::map<int, int> segs_before;
    for (int s = 0; s < M.nsegments(); ++s) ++segs_before[M.segment_markers()[s]];
    const int points_before = M.npoints(), nsegs_before = M.nsegments();

    RefineOptions ro;
    if (!opt.bisect)
    {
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
        ro.min_angle = opt.min_angle >= 0.0 ? opt.min_angle : 20.0;
        // a corner of exactly the bound has it only up to rounding
        if (opt.min_angle < 0.0 && !opt.exempt_corners && rep.boundary_angle >= 20.0)
            ro.min_angle = std::min(20.0, 0.999 * rep.boundary_angle);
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
        ro.size_where  = [](const Mesh2D &, int) { return false; };
        Point lo{1e300, 1e300}, hi{-1e300, -1e300};
        for (const Point &p : M.points())
        {
            lo.x = std::min(lo.x, p.x); lo.y = std::min(lo.y, p.y);
            hi.x = std::max(hi.x, p.x); hi.y = std::max(hi.y, p.y);
        }
        ro.min_feature = 1e-9 * std::sqrt((hi.x - lo.x) * (hi.x - lo.x) + (hi.y - lo.y) * (hi.y - lo.y));
    }

    auto over_budget = [&](double smallest) {
        if (M.npoints() > opt.max_points)
            throw std::runtime_error(who + ": stopped at the budget of " + std::to_string(opt.max_points) + " points with "
                + std::to_string(M.ntriangles()) + " triangles. The smallest size asked for is " + detail::num(smallest)
                + ". Raise max_points, or ask for larger triangles.");
    };

    struct Marked { double ratio; int t; };
    auto run = [&]() {
        detail::SizeField size(M, h, opt.grade);
        std::vector<Marked> marked;
        std::vector<int> list, fresh;
        for (rep.passes = 0; ; ++rep.passes)
        {
            size.update(M);
            marked.clear();
            rep.h_min = std::numeric_limits<double>::infinity(); rep.h_max = 0.0; rep.graded = 0;
            for (int t = 0; t < M.tri_capacity(); ++t)
            {
                if (!M.alive(t)) continue;
                const double H = size.target(t), ratio = std::sqrt(M.longest_edge2(t)) / H;
                rep.h_min = std::min(rep.h_min, H); rep.h_max = std::max(rep.h_max, H);
                if (H < size.sampled(t) * (1.0 - 1e-4)) ++rep.graded;
                if (ratio > 1.0 + 1e-9) marked.push_back({ratio, t});
            }
            rep.too_large = static_cast<int>(marked.size());
            if (marked.empty()) return;
            // the largest first: its new point often removes smaller ones as well
            std::sort(marked.begin(), marked.end(), [](const Marked &a, const Marked &b) {
                return a.ratio != b.ratio ? a.ratio > b.ratio : a.t < b.t; });

            const int before = M.npoints();
            if (opt.bisect)
            {
                struct Seed { Point c; int v; std::array<int, 3> id; };
                std::vector<Seed> seeds;
                for (const Marked &m : marked)
                {
                    std::array<int, 3> id = M.triangle(m.t);
                    std::sort(id.begin(), id.end());
                    seeds.push_back({M.centroid(m.t), M.triangle(m.t)[0], id});
                }
                for (const Seed &s : seeds)
                {
                    const int t = M.locate(s.c, M.vertex_triangle(s.v));
                    if (t < 0) continue;
                    std::array<int, 3> id = M.triangle(t);
                    std::sort(id.begin(), id.end());
                    if (id != s.id) continue;                // bisected already, to keep the mesh conforming
                    bisect_at(M, s.c, t);
                    over_budget(rep.h_min);
                }
            }
            else
            {
                list.clear(); fresh.clear();
                for (const Marked &m : marked) list.push_back(m.t);
                detail::insert_circumcentres(M, list, &fresh, /*surviving=*/true);
                over_budget(rep.h_min);
                if (fresh.empty())                           // every circumcentre was refused: halve the longest edges
                    for (int t : list)
                    {
                        if (!M.alive(t)) continue;
                        int i = 0;
                        M.longest_edge2(t, &i);
                        const int a = M.triangle(t)[(i + 1) % 3], b = M.triangle(t)[(i + 2) % 3], s = M.segment_index(a, b);
                        const Point mid{0.5 * (M.point(a).x + M.point(b).x), 0.5 * (M.point(a).y + M.point(b).y)};
                        const int v = s >= 0 ? M.split_segment_midpoint(s) : M.insert_point(mid, 0, t, /*respect_segments=*/true);
                        if (v >= 0) { M.legalize_around(v); fresh.push_back(v); break; }
                    }
                try { refine(M, ro, nullptr, &fresh); }
                catch (const FeatureFloorError &) { throw; }
                catch (const std::runtime_error &) { over_budget(rep.h_min); throw; }
            }
            if (M.npoints() == before) return;               // nothing can be split any more
        }
    };

    const double reachable = 0.999 * rep.boundary_angle;
    if (!opt.bisect && opt.min_angle < 0.0 && !opt.exempt_corners && ro.min_angle > reachable)
    {
        const Mesh2D start = M;
        try { run(); }
        catch (const FeatureFloorError &) { M = start; rep.min_angle = ro.min_angle = reachable; run(); }
    }
    else run();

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

#endif // FEMD_TRIANGULATE_REFINE_TO_SIZE_HPP
