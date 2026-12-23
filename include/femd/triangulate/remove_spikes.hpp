//
//  remove_spikes.hpp  --  find the spiky triangles in the sharp corners of a mesh,
//                         and cut them off.
//
//  A corner of the domain with a small angle forces a triangle with that angle.
//  No refinement removes it, only a change of the domain does: take the
//  triangles in the tip out and let the edge behind them be the new boundary.
//
//  A spike starts at a corner whose angle is below the bound, and there are two
//  ways to find how far it goes.
//
//  As a whole: all the triangles below the bound that are connected to the corner
//  through such triangles.  They are taken when what separates them from the rest
//  is one nearly straight line across the spike.  That is the case for a tip that
//  refine_uniform has divided into many triangles of the same shape.
//
//  Otherwise it is peeled from the tip inward.  The triangles at the corner go
//  first.  Then the triangle behind the new edge is looked at: when it is below the
//  bound itself and has a second edge on the boundary, it goes too.  Peeling stops
//  at the first triangle that is well shaped.
//
//  In a mesh whose only bad triangles are in the tips both take one from each.
//
//  What is never done: a triangle inside the domain is not taken out (that would
//  make a hole), the domain is not cut in two, and it does not vanish.
//
//  In a coarse mesh one triangle can fill a long wedge, and cutting it off takes a
//  large part of the domain.  A spike with more than the fraction max_removed of the
//  area is therefore kept as it is and reported.
//
//  This header only calls the public interface of Mesh2D.
//
#ifndef FEMD_TRIANGULATE_REMOVE_SPIKES_HPP
#define FEMD_TRIANGULATE_REMOVE_SPIKES_HPP

#include "femd/mesh/mesh2d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace femd {

/// @brief The spikes of a mesh.  Indices refer to the mesh that was searched.
struct SpikeReport {
    std::vector<int> triangles;      ///< the triangles of the spikes, in the order in which they are peeled
    std::vector<int> tips;           ///< the sharp corners they start from
    std::vector<int> kept_corners;   ///< sharp corners that cannot be cut without splitting or losing the domain
    std::vector<int> large_corners;  ///< sharp corners whose spike is kept because it has more than max_removed of the area
    std::vector<double> large_areas; ///< the area that each of these spikes has
    std::vector<std::array<int, 2>> new_edges;   ///< the edges that become boundary
    std::vector<int> new_markers;    ///< the marker of each
    double removed_area = 0.0;       ///< area of the triangles
    double total_area = 0.0;         ///< area of the mesh before
    int still_below = 0;             ///< other triangles below the bound, which are not spikes
    std::vector<int> vertex_map;     ///< remove_spikes: new index of every old vertex, -1 for those cut off
};

/**
 * @brief Find the triangles that remove_spikes() would cut off.  M is not changed.
 * @param min_angle  the bound in degrees, met up to 0.1 percent as in triangulate()
 * @param marker     marker of the new edges; 0 takes the marker of the sides that are cut off (of
 *                   the longer part, when they differ)
 * @param max_removed  a spike with more than this fraction of the area of M is kept; 1 is no limit.
 *                     The limit is for each spike, not for their sum.
 */
inline SpikeReport find_spikes(const Mesh2D &M, double min_angle = 20.0, int marker = 0, double max_removed = 0.05)
{
    if (!(min_angle >= 0.0) || min_angle > 60.0)
        throw std::invalid_argument("find_spikes: min_angle must be between 0 and 60 degrees");
    if (marker < 0) throw std::invalid_argument("find_spikes: marker must be positive");
    if (!(max_removed >= 0.0) || max_removed > 1.0)
        throw std::invalid_argument("find_spikes: max_removed must be between 0 and 1");
    const double bound = 0.999 * min_angle, deg = 180.0 / 3.14159265358979323846;
    typedef std::pair<int, int> Edge;
    auto edge = [](int a, int b) { return Edge(std::min(a, b), std::max(a, b)); };

    SpikeReport R;
    std::vector<char> gone(M.tri_capacity(), 0), on_boundary(M.npoints(), 0), blocked(M.npoints(), 0);
    std::vector<double> angle(M.npoints(), 0.0);             // of the domain at each vertex, over what is left
    auto alive = [&](int t) { return t >= 0 && M.alive(t) && !gone[t]; };
    auto angle_at = [&](int t, int i) {
        const Point &p = M.point(M.triangle(t)[i]), &a = M.point(M.triangle(t)[(i + 1) % 3]), &b = M.point(M.triangle(t)[(i + 2) % 3]);
        const double ux = a.x - p.x, uy = a.y - p.y, vx = b.x - p.x, vy = b.y - p.y;
        return deg * std::atan2(ux * vy - uy * vx, ux * vx + uy * vy);
    };
    for (int t = 0; t < M.tri_capacity(); ++t)
    {
        if (!M.alive(t)) continue;
        R.total_area += M.area(t);
        for (int i = 0; i < 3; ++i)
        {
            angle[M.triangle(t)[i]] += angle_at(t, i);
            if (M.neighbour(t, i) < 0) on_boundary[M.triangle(t)[(i + 1) % 3]] = on_boundary[M.triangle(t)[(i + 2) % 3]] = 1;
        }
    }

    std::map<Edge, int> fresh;                               // new boundary edges and their markers
    auto marker_of = [&](int a, int b) {
        auto it = fresh.find(edge(a, b));
        if (it != fresh.end()) return it->second;
        const int s = M.segment_index(a, b);
        return s < 0 ? 1 : M.segment_markers()[s];
    };

    // What a spike has changed at the vertices, to take it back when it turns out too large.
    struct Old { int v; double angle; char on_boundary, blocked; };
    std::vector<Old> journal;
    auto note = [&](int v) { journal.push_back({v, angle[v], on_boundary[v], blocked[v]}); };

    std::vector<int> ring, fan;
    std::deque<int> todo;                                    // vertices whose triangles are to go
    // Take out the triangles at the boundary vertex v and make the edges opposite to it boundary.
    auto cut = [&](int v) {
        M.one_ring(v, ring);
        fan.clear();
        for (int t : ring) if (alive(t)) fan.push_back(t);
        if (fan.empty()) return false;
        std::map<int, int> seen;                             // the vertices around v: twice for those inside the fan
        std::map<int, double> length;                        // of the sides that go, by marker
        for (int t : fan)
        {
            const int i = M.local_index(t, v), a = M.triangle(t)[(i + 1) % 3], b = M.triangle(t)[(i + 2) % 3];
            if (!alive(M.neighbour(t, i))) return false;     // nothing behind it: the domain would vanish or be cut
            ++seen[a]; ++seen[b];
        }
        for (const auto &s : seen)
            if (s.second > 1) { if (on_boundary[s.first]) return false; }          // the domain would hang on that vertex
            else length[marker_of(v, s.first)] += std::sqrt(sqdist(M.point(v), M.point(s.first)));
        int mk = marker;
        if (mk == 0)
        {
            double most = -1.0;
            for (const auto &l : length) if (l.second > most) { most = l.second; mk = l.first; }
        }
        note(v);
        for (const auto &s : seen) note(s.first);
        for (int t : fan)
        {
            const int i = M.local_index(t, v), a = M.triangle(t)[(i + 1) % 3], b = M.triangle(t)[(i + 2) % 3];
            gone[t] = 1;
            R.triangles.push_back(t);
            R.removed_area += M.area(t);
            for (int k = 0; k < 3; ++k) angle[M.triangle(t)[k]] -= angle_at(t, k);
            fresh[edge(a, b)] = mk;
            on_boundary[a] = on_boundary[b] = 1;
        }
        for (const auto &s : seen) fresh.erase(edge(v, s.first));
        on_boundary[v] = 0; angle[v] = 0.0;
        // what the cut has uncovered: a corner that is sharp now, or a bad triangle with two boundary edges
        for (const auto &s : seen) if (angle[s.first] < bound) todo.push_back(s.first);
        for (int t : fan)
        {
            const int u = M.neighbour(t, M.local_index(t, v));
            if (!alive(u) || M.min_angle(u) >= bound) continue;
            int sides = 0, inner = -1;
            for (int k = 0; k < 3; ++k) { if (alive(M.neighbour(u, k))) inner = k; else ++sides; }
            if (sides == 2) todo.push_back(M.triangle(u)[inner]);
        }
        return true;
    };

    // Take out all the bad triangles connected to the corner v, if one nearly straight line of edges
    // divides them from the rest.
    std::vector<char> in(M.tri_capacity(), 0);
    auto cut_whole = [&](int v) {
        std::vector<int> part;
        M.one_ring(v, ring);
        for (int t : ring) if (alive(t)) { part.push_back(t); in[t] = 1; }
        for (std::size_t k = 0; k < part.size(); ++k)
            for (int i = 0; i < 3; ++i)
            {
                const int u = M.neighbour(part[k], i);
                if (alive(u) && !in[u] && M.min_angle(u) < bound) { in[u] = 1; part.push_back(u); }
            }
        std::vector<std::array<int, 2>> line;                // the edges between the part and the rest
        std::vector<Edge> outer;                             // its edges on the boundary
        std::map<int, int> ends;                             // how many edges of the line meet at each vertex
        std::map<int, double> inside;                        // the angle of the part at each of its vertices
        int inner2 = 0;
        for (int t : part)
            for (int i = 0; i < 3; ++i)
            {
                const int u = M.neighbour(t, i), a = M.triangle(t)[(i + 1) % 3], b = M.triangle(t)[(i + 2) % 3];
                inside[M.triangle(t)[i]] += angle_at(t, i);
                if (!alive(u)) outer.push_back(edge(a, b));
                else if (in[u]) ++inner2;
                else { line.push_back({a, b}); ++ends[a]; ++ends[b]; }
            }
        for (int t : part) in[t] = 0;

        // one line from boundary to boundary, touching it nowhere else, and the part a disc
        int loose = 0;
        bool ok = !line.empty();
        for (const auto &e : ends)
        {
            if (e.second == 1) { ++loose; ok = ok && on_boundary[e.first]; }
            else ok = ok && e.second == 2 && !on_boundary[e.first]
                      && std::abs(angle[e.first] - inside[e.first] - 180.0) < 15.0;                  // straight
        }
        const int edges = static_cast<int>(line.size() + outer.size()) + inner2 / 2;
        ok = ok && loose == 2 && static_cast<int>(ends.size()) == static_cast<int>(line.size()) + 1
                && static_cast<int>(inside.size()) - edges + static_cast<int>(part.size()) == 1;
        if (!ok) return false;

        int mk = marker;
        if (mk == 0)
        {
            std::map<int, double> length;
            for (const Edge &e : outer) length[marker_of(e.first, e.second)] += std::sqrt(sqdist(M.point(e.first), M.point(e.second)));
            double most = -1.0;
            for (const auto &l : length) if (l.second > most) { most = l.second; mk = l.first; }
        }
        for (const auto &a : inside) note(a.first);
        for (int t : part) { gone[t] = 1; R.triangles.push_back(t); R.removed_area += M.area(t); }
        for (const Edge &e : outer) { fresh.erase(e); on_boundary[e.first] = on_boundary[e.second] = 0; }
        for (const auto &a : inside) angle[a.first] = ends.count(a.first) ? angle[a.first] - a.second : 0.0;
        for (const auto &e : line) { fresh[edge(e[0], e[1])] = mk; on_boundary[e[0]] = on_boundary[e[1]] = 1; }
        for (const auto &e : ends) if (angle[e.first] < bound) todo.push_back(e.first);
        return true;
    };

    // The spike at the corner v.  Returns its area when that is too much, and then nothing has changed; else 0.
    auto spike = [&](int v) {
        if (!on_boundary[v] || angle[v] <= 0.0 || angle[v] >= bound) return 0.0;
        const std::size_t before = R.triangles.size();
        const double area_before = R.removed_area;
        const std::map<Edge, int> fresh_before = fresh;
        journal.clear();
        todo.clear();
        if (!cut_whole(v)) todo.assign(1, v);
        while (!todo.empty())
        {
            const int w = todo.front(); todo.pop_front();
            if (!on_boundary[w] || angle[w] <= 0.0) continue;
            if (!cut(w)) { note(w); blocked[w] = 1; }
        }
        const double size = R.removed_area - area_before;
        if (size > max_removed * R.total_area)
        {
            for (std::size_t k = before; k < R.triangles.size(); ++k) gone[R.triangles[k]] = 0;
            R.triangles.resize(before);
            R.removed_area = area_before;
            fresh = fresh_before;
            for (auto o = journal.rbegin(); o != journal.rend(); ++o)
            {
                angle[o->v] = o->angle; on_boundary[o->v] = o->on_boundary; blocked[o->v] = o->blocked;
            }
            return size;
        }
        if (R.triangles.size() > before) R.tips.push_back(v);
        return 0.0;
    };
    std::vector<int> corners;
    for (int v = 0; v < M.npoints(); ++v) if (on_boundary[v]) corners.push_back(v);
    // Again for the large ones as long as something is cut: a neighbouring spike may have taken a part of them.
    for (std::size_t before = 0; ; before = R.triangles.size())
    {
        R.large_corners.clear(); R.large_areas.clear();
        for (int v : corners)
        {
            const double size = spike(v);
            if (size > 0.0) { R.large_corners.push_back(v); R.large_areas.push_back(size); }
        }
        if (R.large_corners.empty() || R.triangles.size() == before) break;
        corners = R.large_corners;
    }
    for (int v = 0; v < M.npoints(); ++v)
        if (blocked[v] && on_boundary[v] && angle[v] > 0.0 && angle[v] < bound) R.kept_corners.push_back(v);
    for (int t = 0; t < M.tri_capacity(); ++t) if (alive(t) && M.min_angle(t) < bound) ++R.still_below;
    for (const auto &e : fresh)
    {
        R.new_edges.push_back({e.first.first, e.first.second});
        R.new_markers.push_back(e.second);
    }
    return R;
}

/**
 * @brief Cut the spikes off: the mesh of the domain without them.
 *
 * The vertices that are left keep their order and are renumbered
 * (SpikeReport::vertex_map), and so are the triangles.  Nothing moves and nothing is
 * added, so a constrained Delaunay mesh stays one.
 */
inline Mesh2D remove_spikes(const Mesh2D &M, double min_angle = 20.0, int marker = 0, double max_removed = 0.05,
                            SpikeReport *report = nullptr)
{
    SpikeReport R = find_spikes(M, min_angle, marker, max_removed);
    std::vector<int> tmap(M.tri_capacity(), 0), nt;
    for (int t : R.triangles) tmap[t] = -1;
    std::vector<int> &vmap = R.vertex_map;
    vmap.assign(M.npoints(), -1);
    for (int t = 0; t < M.tri_capacity(); ++t)
    {
        if (!M.alive(t)) tmap[t] = -1;
        if (tmap[t] < 0) continue;
        tmap[t] = static_cast<int>(nt.size());
        nt.push_back(t);
        for (int v : M.triangle(t)) vmap[v] = 0;
    }
    std::vector<int> pm = M.point_markers();
    for (std::size_t e = 0; e < R.new_edges.size(); ++e)
        for (int v : R.new_edges[e]) if (pm[v] == 0) pm[v] = R.new_markers[e];       // it was inside the domain

    Mesh2D out;
    for (int v = 0; v < M.npoints(); ++v) if (vmap[v] == 0) vmap[v] = out.add_point(M.point(v), pm[v]);
    for (int t : nt) out.new_triangle(vmap[M.triangle(t)[0]], vmap[M.triangle(t)[1]], vmap[M.triangle(t)[2]]);
    for (int t : nt)
        for (int i = 0; i < 3; ++i)
        {
            const int u = M.neighbour(t, i);
            if (u > t && tmap[u] >= 0) out.link(tmap[t], i, tmap[u], M.local_neighbour(u, t));
        }
    for (int s = 0; s < M.nsegments(); ++s)
    {
        const int a = M.segments()[s][0], b = M.segments()[s][1];
        int t1, i1, t2, i2;
        if (!M.edge_triangles(a, b, t1, i1, t2, i2)) continue;
        if ((t1 >= 0 && tmap[t1] >= 0) || (t2 >= 0 && tmap[t2] >= 0)) out.add_segment(vmap[a], vmap[b], M.segment_markers()[s]);
    }
    for (std::size_t e = 0; e < R.new_edges.size(); ++e)     // in the direction of the triangle, as the mesher does
    {
        int a = vmap[R.new_edges[e][0]], b = vmap[R.new_edges[e][1]], t1, i1, t2, i2;
        if (out.edge_triangles(a, b, t1, i1, t2, i2) && out.triangle(t1)[(i1 + 1) % 3] != a) std::swap(a, b);
        out.add_segment(a, b, R.new_markers[e]);
    }
    if (report) *report = R;
    return out;
}

} // namespace femd

#endif // FEMD_TRIANGULATE_REMOVE_SPIKES_HPP
