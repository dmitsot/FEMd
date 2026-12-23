"""
femd.mesh2d -- two-dimensional triangular meshes: Delaunay meshing, structured meshes,
meshes from arrays, local refinement, vertex removal, smoothing and point location.
"""
from __future__ import annotations

import warnings

import numpy as np

from . import _femd as _C
from ._femd import Domain
from .spaces import _integer

# --------------------------------------------------------------------------- 2D meshing
class Mesh2D:
    """
    A 2D triangular mesh: arrays first, topology when you want it.

        m = fd.triangulate([(0,0), (1,0), (1,1), (0,1)], min_angle=30, max_area=1e-3)
        m.points        # (npoints, 2) float64
        m.triangles     # (ntriangles, 3) int32, counter-clockwise
        m.point_markers # (npoints,) int32; 0 interior, otherwise the ring marker

    The arrays are views onto the C++ mesh that owns them, so they cost nothing
    to take and must not be written to.  Call ``.copy()`` on one if you want to
    edit it.
    """

    __slots__ = ("_m", "report", "_loc")

    def __init__(self, core, report=None):
        self._m = core
        self.report = dict(report or {})
        self._loc = None                     # PointLocator, made on the first locate()

    # ---- arrays -------------------------------------------------------------
    @property
    def points(self):
        """(npoints, 2) float64 view of the vertex coordinates."""
        return self._m.points

    @property
    def triangles(self):
        """(ntriangles, 3) int32 view; every triangle is counter-clockwise."""
        return self._m.triangles

    @property
    def neighbours(self):
        """(ntriangles, 3) int32 view; [t, i] is the triangle across the edge
        opposite local vertex i of triangle t, or -1 on the boundary."""
        return self._m.neighbours

    @property
    def segments(self):
        """(nsegments, 2) int32 view of the constrained boundary edges."""
        return self._m.segments

    @property
    def point_markers(self):
        """(npoints,) int32 view; 0 for interior vertices, otherwise the marker
        of the boundary ring the vertex came from."""
        return self._m.point_markers

    @property
    def segment_markers(self):
        """(nsegments,) int32 view."""
        return self._m.segment_markers

    # ---- sizes --------------------------------------------------------------
    @property
    def npoints(self):
        return self._m.npoints

    @property
    def ntriangles(self):
        return self._m.ntriangles

    @property
    def nsegments(self):
        return self._m.nsegments

    # ---- per-triangle quantities --------------------------------------------
    def areas(self):
        """(ntriangles,) float64, positive."""
        return self._m.areas()

    def angles(self):
        """(ntriangles,) float64: the smallest interior angle of each triangle,
        in degrees."""
        return self._m.angles()

    def boundary_edge_counts(self):
        """(ntriangles,) int32: how many of each triangle's edges lie on the
        boundary. A value of 2 is a triangle filling a corner of the polygon."""
        return self._m.boundary_edge_counts()

    def has_interior_vertex(self):
        """(ntriangles,) int32, 1 where the triangle has at least one vertex off
        the boundary. A 0 means every vertex is constrained, so under Dirichlet
        data everywhere that element has no free degree of freedom. Pass
        ``interior_vertex=True`` to ``triangulate`` to rule them out."""
        return self._m.has_interior_vertex()

    def boundary_only_triangles(self):
        """Indices of the triangles whose three vertices are all on the boundary."""
        return np.flatnonzero(np.asarray(self.has_interior_vertex()) == 0)

    def qualities(self):
        """(ntriangles,) float64 in [0, 1]: 1 is equilateral, 0 degenerate.
        This is 4*sqrt(3)*A / (a^2+b^2+c^2), the same measure MATLAB's pdetriq
        uses."""
        return self._m.qualities()

    # ---- queries -------------------------------------------------------------
    def locate(self, points, *, barycentric=False):
        """
        The triangle containing each point, -1 for a point outside the mesh (or in a hole).

            t = m.locate((0.3, 0.2))                    # one point: an int
            t = m.locate(xy)                            # (n, 2) array: an int array of length n
            t, lam = m.locate(xy, barycentric=True)     # and the barycentric coordinates

        Each query walks through the mesh from the previous answer.  Where a walk runs into
        the boundary (the point is outside, in a hole, or across a hole or a reentrant
        corner), a bucket grid over the mesh is built once, in O(ntriangles), and from then
        on answers every query in O(1).  A batch of at least 1000 points and an eighth of
        the triangle count builds the grid up front.  The mesh keeps its locator, so later
        calls reuse the grid.  Containment is decided by the exact orient2d predicate, so a
        point on an edge or a vertex is reported in one of the triangles that contain it,
        and the answer is never a guess.

        Parameters
        ----------
        points : (x, y) pair, or (n, 2) array_like
        barycentric : bool
            Also return the barycentric coordinates of each point with respect to the
            vertices of its triangle, in the order of ``triangles[t]``.  NaN outside.

        Returns
        -------
        int or (n,) int32 array, and with barycentric=True a (3,) or (n, 3) float64 array.
        """
        p = np.asarray(points, dtype=np.float64)
        single = p.shape == (2,)
        p = np.ascontiguousarray(p.reshape(-1, 2) if single else p)
        if p.ndim != 2 or p.shape[1] != 2:
            raise ValueError(f"points must be an (x, y) pair or an (n, 2) array, got shape {np.shape(points)}")
        if self._loc is None:
            self._loc = _C.PointLocator(self._m)
        t = np.asarray(self._loc.locate(p, self.ntriangles), dtype=np.int32)
        if not barycentric:
            return int(t[0]) if single else t
        lam = np.full((len(t), 3), np.nan)
        ok = t >= 0
        if ok.any():
            P, T = np.asarray(self.points), np.asarray(self.triangles)
            A, B, C = (P[T[t[ok], k]] for k in range(3))
            q = p[ok]
            det = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (C[:, 0] - A[:, 0])
            l1 = ((q[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (q[:, 1] - A[:, 1]) * (C[:, 0] - A[:, 0])) / det
            l2 = ((B[:, 0] - A[:, 0]) * (q[:, 1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (q[:, 0] - A[:, 0])) / det
            lam[ok] = np.c_[1.0 - l1 - l2, l1, l2]
        return (int(t[0]), lam[0]) if single else (t, lam)

    def boundary_vertices(self, marker=None):
        """Indices of vertices on the boundary, optionally only those carrying
        the given marker."""
        mk = np.asarray(self.point_markers)
        return np.flatnonzero(mk != 0) if marker is None else np.flatnonzero(mk == marker)

    def boundary_edges(self, marker=None):
        """(k, 2) array of boundary edges, optionally filtered by marker."""
        seg = np.asarray(self.segments)
        if marker is None:
            return seg.copy()
        return seg[np.asarray(self.segment_markers) == marker]

    def remark(self, rule):
        """A copy of the mesh with new side markers, for boundaries that one ring marker does not split.

            m2 = m.remark(lambda x, y, old: np.where(x < 1e-9, 5, old))    # the left side gets marker 5

        rule(x, y, marker) receives the midpoints of the segments and their current markers (arrays)
        and returns the new markers.  Points and triangles keep their numbering; point markers are
        recomputed from the new side markers."""
        from .mesh2d import mesh_from_arrays as _mfa
        S = np.array(self.segments)
        P = np.array(self.points)
        mid = 0.5 * (P[S[:, 0]] + P[S[:, 1]])
        new = np.asarray(rule(mid[:, 0], mid[:, 1], np.array(self.segment_markers)))
        new = np.broadcast_to(new, (S.shape[0],)).astype(np.int64)
        if np.any(new <= 0):
            raise ValueError("remark(): markers must be positive (0 is reserved for interior vertices)")
        return _mfa(P, np.array(self.triangles), S, new)

    def validate(self):
        """Check the mesh against its invariants.  Returns an empty string when
        it is sound, otherwise a description of the first fault found."""
        return self._m.validate()

    def triangulation(self):
        """A ``matplotlib.tri.Triangulation`` over this mesh."""
        from matplotlib.tri import Triangulation
        p = np.asarray(self.points)
        return Triangulation(p[:, 0], p[:, 1], np.asarray(self.triangles))

    def plot(self, ax=None, **kw):
        """Draw the mesh with matplotlib.  Extra keywords go to ``triplot``."""
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots()
        kw.setdefault("linewidth", 0.4)
        kw.setdefault("color", "0.3")
        ax.triplot(self.triangulation(), **kw)
        ax.set_aspect("equal")
        return ax

    def __repr__(self):
        extra = f", min angle {np.min(self.angles()):.2f} deg" if self.ntriangles else ""
        return f"Mesh2D({self.npoints} points, {self.ntriangles} triangles, {self.nsegments} segments{extra})"


def _as_ring(pts):
    a = np.ascontiguousarray(np.asarray(pts, dtype=np.float64))
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError(f"a ring must be an (n, 2) array of points, got shape {a.shape}")
    if a.shape[0] < 3:
        raise ValueError("a ring needs at least 3 points")
    if not np.all(np.isfinite(a)):
        raise ValueError("a ring has a coordinate that is not finite (NaN or inf)")
    return a


def triangulate(boundary, holes=None, *, min_angle=20.0, max_area=None, max_edge=None,
                smooth=0, marker=1, hole_markers=None, vertex_markers=None, edge_markers=None,
                interior_vertex=False, max_points=500_000, check=False, exempt_corners=False):
    """
    Mesh a polygonal region with a quality-guaranteed Delaunay triangulation.

        m = fd.triangulate([(0,0), (2,0), (2,1), (0,1)],
                           holes=[fd.circle(1, 0.5, 0.2, 24)],
                           min_angle=30, max_area=2e-3, smooth=2)

    Parameters
    ----------
    boundary : (n, 2) array_like
        The outer polygon, first vertex not repeated.  Either winding is
        accepted; it is re-oriented counter-clockwise internally.
    holes : sequence of (n, 2) array_like, optional
        Polygons to cut out.  Either winding is accepted.
    min_angle : float
        Smallest interior angle to aim for, IN DEGREES.  Ruppert's algorithm is
        proved to terminate up to 20.7 and in practice reaches about 33; asking
        for 34 or more raises ValueError rather than running forever.  Pass 0 to
        turn the shape criterion off and refine on size alone.
    max_area : float, optional
        Largest triangle area allowed.
    max_edge : float, optional
        Longest edge allowed.
    smooth : int
        Laplacian smoothing passes after refinement.  Each pass moves interior
        vertices to the centroid of their neighbours, rejecting any move that
        would invert a triangle, worsen the worst angle or quality of its fan,
        or break max_area or max_edge there, and restores the Delaunay property
        by flipping.  A last refinement pass repairs what the flips may enlarge,
        so min_angle, max_area and max_edge hold for the smoothed mesh too.
    marker : int
        Marker for the outer boundary's vertices and segments.  0 is reserved
        for interior vertices, so boundary markers start at 1.
    hole_markers : sequence of int, optional
        One marker per hole; defaults to marker+1, marker+2, ..., or with
        edge_markers to the numbers after the largest edge marker.
    vertex_markers : (n,) array_like of int, optional
        Per-vertex markers for the outer boundary, overriding ``marker``.
        They mark the vertices only; the sides keep ``marker``.
    edge_markers : (n,) array_like of int, optional
        One marker per edge of the outer polygon, overriding ``marker``.  Edge i
        joins boundary[i] and boundary[i+1] (the last joins the last vertex and
        the first), in the order given.  Every boundary segment of the mesh on
        that edge gets the marker, and the point markers follow the sides, a
        boundary vertex taking the marker of the side leaving it counter-clockwise.
        Not combined with ``vertex_markers``.
    interior_vertex : bool
        Require every triangle to have at least one vertex OFF the boundary.

        Without it, the triangle filling a corner of the polygon typically has
        two of its edges on the boundary and therefore all three of its vertices
        constrained, so under Dirichlet data everywhere that element carries no
        free degree of freedom. The option removes those, and the thin-neck case
        too, by flipping the third edge to reach an interior vertex where that
        keeps the angle bound, and by inserting a vertex where it does not.

        It lowers the reachable ``min_angle``. Forcing an interior vertex at a
        corner of angle alpha means at least two triangles share that corner, so
        one of them has an angle of at most alpha/2. Asking for more than half
        the sharpest input corner raises ValueError and says so. On ordinary
        geometry with 90 degree corners this never bites, and the cost is a few
        extra triangles near the corners.
    max_points : int
        Refinement stops with a RuntimeError past this many vertices rather than
        exhausting memory.  The message names the smallest input angle, which is
        what caps the reachable min_angle near a sharp corner.
    check : bool
        Run the mesh invariant check before returning.
    exempt_corners : bool
        What to do with a corner of the input that is sharper than ``min_angle``.
        By default such a domain is refused, because the triangle in the tip
        cannot meet the bound (a thin notch is refused too). With True the triangles whose smallest angle is at
        such a corner are left out of the angle test and every other triangle
        still meets ``min_angle``. ``report["sharp_corners"]`` lists the
        vertices concerned and ``report["exempt_triangles"]`` the triangles below
        the bound. With ``interior_vertex`` a corner counts from below twice
        ``min_angle``, and its triangles may have all their vertices on the
        boundary; keep ``min_angle`` at 25 or less for that combination.

    Returns
    -------
    Mesh2D
    """
    d = Domain()
    b = _as_ring(boundary)
    em = None
    if edge_markers is not None:
        if vertex_markers is not None:
            raise ValueError("give edge_markers or vertex_markers, not both: with edge_markers the "
                             "vertex markers follow the sides")
        em = np.asarray(edge_markers).ravel().astype(np.int64)
        if em.shape[0] != b.shape[0]:
            raise ValueError(f"edge_markers must have one entry per edge of the boundary ({b.shape[0]}; "
                             f"edge i joins boundary[i] and boundary[i+1]), got {em.shape[0]}")
        if np.any(em <= 0):
            raise ValueError("edge_markers must be positive (0 is reserved for interior vertices)")
    vm = [] if vertex_markers is None else [int(v) for v in np.asarray(vertex_markers).ravel()]
    if vm and len(vm) != b.shape[0]:
        raise ValueError("vertex_markers must have one entry per boundary point")
    d.boundary(b, vm, int(marker))

    holes = list(holes or [])
    if hole_markers is None:
        first = (int(em.max()) if em is not None else marker) + 1
        hole_markers = [first + i for i in range(len(holes))]
    if len(hole_markers) != len(holes):
        raise ValueError("hole_markers must have one entry per hole")
    for h, hm in zip(holes, hole_markers):
        d.hole(_as_ring(h), [], int(hm))

    if int(smooth) < 0:
        raise ValueError(f"triangulate: smooth is a number of passes, got {smooth}")
    core, report = _C.triangulate(d, float(min_angle), _positive(max_edge, "max_edge", "triangulate"),
                                  _positive(max_area, "max_area", "triangulate"),
                                  int(smooth), int(max_points), bool(check), bool(interior_vertex),
                                  bool(exempt_corners))
    m = Mesh2D(core, report)
    if em is not None:
        m = _mark_outer_edges(m, b, em, int(marker))
    return m


def _mark_outer_edges(m, ring, em, marker):
    """The mesh m with each boundary segment of the outer ring marked by the input edge it lies on."""
    S = np.array(m.segments)
    P = np.array(m.points)
    old = np.array(m.segment_markers).astype(np.int64)
    A = ring
    mid = 0.5 * (P[S[:, 0]] + P[S[:, 1]])
    edge, dist = _C.nearest_segments(np.ascontiguousarray(mid, dtype=np.float64),
                                     np.ascontiguousarray(A, dtype=np.float64))      # mesh/point_match.hpp
    edge, dist = np.asarray(edge, dtype=np.int64), np.asarray(dist)
    ext = A.max(axis=0) - A.min(axis=0)
    diag = float(np.hypot(ext[0], ext[1]))
    on_outer = (old == marker) & (dist <= 1e-9 * diag)
    new = np.where(on_outer, em[edge], old)
    out = mesh_from_arrays(P, np.array(m.triangles), S, new)
    out.report = dict(m.report)
    return out


def circle(cx, cy, r, n=32, clockwise=False):
    """n points evenly spaced on a circle, as an (n, 2) array.  Handy for holes;
    the winding does not matter, triangulate() fixes it."""
    t = np.linspace(0.0, 2.0 * np.pi, int(n), endpoint=False)
    if clockwise:
        t = -t
    return np.c_[cx + r * np.cos(t), cy + r * np.sin(t)]


# --------------------------------------------------------------------- local refinement
def _need_triangles(mesh, who):
    if not isinstance(mesh, Mesh2D):
        raise TypeError(f"{who}: needs a triangular Mesh2D, got {type(mesh).__name__}"
                        + (" (quadrilateral meshes are not refined or smoothed)" if type(mesh).__name__ == "QuadMesh" else ""))


def _positive(value, name, who):
    """None, or a positive finite number: a size limit of the mesher."""
    if value is None:
        return 0.0
    v = float(value)
    if not (v > 0.0 and np.isfinite(v)):
        raise ValueError(f"{who}: {name} must be a positive number or None, got {value!r}")
    return v


def _marked(mesh, triangles):
    a = np.atleast_1d(np.asarray(triangles))
    if a.dtype == bool:
        if a.shape != (mesh.ntriangles,):
            raise ValueError(f"a boolean mask must have one entry per triangle "
                             f"({mesh.ntriangles}), got {a.shape}")
        a = np.flatnonzero(a)
    a = a.astype(np.int64, copy=False)
    if a.size and (a.min() < 0 or a.max() >= mesh.ntriangles):
        raise ValueError(f"triangle index out of range for a mesh of {mesh.ntriangles} triangles")
    return [int(i) for i in a]


def split_triangles(mesh, triangles):
    """
    Barycentric split: replace each named triangle by three meeting at its centroid.

    `triangles` is a list of indices or a boolean mask of length `ntriangles`.
    Returns a new `Mesh2D`; the one passed in is untouched, so any arrays taken
    from it stay valid.

    Conforming on its own, since it touches nothing outside the triangle, and
    it leaves the mesh non-Delaunay there. **Do not use it to refine
    repeatedly.** Each child keeps a whole edge of its parent, so the element
    diameter never shrinks, and the interpolation error of a finite element is
    governed by the diameter, not the area. Four levels on a 30-degree mesh
    take the smallest angle to under a degree while the local diameter does not
    move at all. Use `bisect_triangles` or `refine_triangles` for that.
    """
    core, n = _C.split_triangles(mesh._m, _marked(mesh, triangles))
    out = Mesh2D(core, dict(mesh.report))
    out.report["local_refine"] = ("barycentric", n)
    return out


def bisect_triangles(mesh, triangles, levels=1):
    """
    Rivara longest-edge bisection of each named triangle.

    Walks from each triangle to its longest-edge neighbour and on, until a pair
    is reached whose shared edge is longest for both, then halves that edge --
    the longest-edge propagation path. Bisecting the terminal edge splits both
    its triangles at once, so no hanging node is ever created and the mesh
    stays conforming without any closure step. Because the path can reach past
    the triangles you named, more of them get refined than you asked for; that
    is the price of conformity.

    Non-degenerate: every angle it can ever produce is at least half the
    smallest angle of the mesh it started from, no matter how many times it is
    applied. The angle drops once on the first level and then plateaus. The
    element diameter does shrink, and triangle count grows about 2x per level,
    which keeps refinement tightly local.

    The mesh it returns is conforming but NOT Delaunay; bisection and Delaunay
    are different triangulations of the same points.
    """
    _need_triangles(mesh, "bisect_triangles")
    core, n = _C.bisect_triangles(mesh._m, _marked(mesh, triangles), int(levels))
    out = Mesh2D(core, dict(mesh.report))
    out.report["local_refine"] = ("rivara", n)
    return out


def refine_triangles(mesh, triangles, *, min_angle=20.0, max_area=None, max_edge=None,
                     max_points=500_000):
    """
    Delaunay refinement: insert the circumcentre of each named triangle.

    The only one of the three that keeps the mesh a constrained Delaunay
    triangulation and keeps the quality guarantee, because it is the operation
    Ruppert refinement already performs and it obeys the same rule: a
    circumcentre that would fall inside the diametral circle of a boundary
    segment is not inserted, the segment is split instead. After the pass the
    ordinary quality loop runs over the whole mesh, so the result meets
    `min_angle`, `max_area` and `max_edge` everywhere.

    One pass over the marked set; call it again for another level. It refines
    hardest of the three, since each insertion can cascade through the quality
    loop, so check the triangle count before asking for several levels.
    """
    _need_triangles(mesh, "refine_triangles")
    core, n = _C.refine_triangles(mesh._m, _marked(mesh, triangles), float(min_angle),
                                  _positive(max_edge, "max_edge", "refine_triangles"),
                                  _positive(max_area, "max_area", "refine_triangles"),
                                  int(max_points), 180.0)
    out = Mesh2D(core, dict(mesh.report))
    out.report["local_refine"] = ("circumcentre", n)
    return out


def refine_local(mesh, polygon, *, max_area=None, max_edge=None, levels=None, method="delaunay",
                 select="intersect", min_angle=None, max_points=500_000, exempt_corners=False):
    """
    Refine the part of a mesh that a polygon covers.

        m2 = fd.refine_local(m, [(0.2, 0.2), (0.6, 0.2), (0.6, 0.8), (0.2, 0.8)], max_area=5e-4)
        m2 = fd.refine_local(m, fd.circle(1.0, 0.5, 0.3, 48), max_edge=0.02)

    The polygon only selects triangles. It does not become part of the mesh: no
    vertex is put on it, no segment follows it, and the mesh does not conform to
    it. The mesh has triangles only inside its domain, so the polygon may reach
    over the boundary or cover holes: the part of it outside the domain selects
    nothing, a hole it covers stays empty, and the boundary segments inside it
    are split at their midpoints as the triangles next to them shrink, each half
    keeping the marker of its segment. A hole made with `fd.circle` stays the
    polygon it was, with the new points on its sides.

    Parameters
    ----------
    mesh : Mesh2D
    polygon : (n, 2) array_like
        A simple polygon, n >= 3, either winding, first vertex not repeated.
        `fd.circle(cx, cy, r, n)` gives a circle.
    max_area, max_edge : float, optional
        Refine until every selected triangle has at most this area and no edge
        longer than this.
    levels : int, optional
        Without a size limit: refine every selected triangle this many times.
        Default 1 when no size limit is given. Not together with a size limit.
    method : "delaunay" or "bisect"
        "delaunay" inserts circumcentres with the rule of Ruppert refinement,
        as `refine_triangles`: the mesh stays a constrained Delaunay
        triangulation and the angle bound holds. It needs a mesh that is
        constrained Delaunay. "bisect" is Rivara longest-edge bisection, as
        `bisect_triangles`: it works on any mesh, keeps every angle above half
        the smallest of the mesh and keeps the shape of a structured grid, and
        its result is not Delaunay.
    select : "intersect" or "centroid"
        "intersect" selects a triangle when the polygon covers part of it, so a
        polygon smaller than a triangle still refines the triangle around it.
        Triangles that only touch the polygon along a side or at a vertex are
        not selected. "centroid" selects a triangle when its centroid is inside.
    min_angle : float, optional
        Angle bound of the Delaunay method, in degrees. Default: the smaller of
        20 and 0.999 times the smallest angle of the selected triangles, so that the bound
        can be reached at a sharp corner the polygon covers. It holds for the
        selected triangles and for every triangle that is created. The rest of
        the mesh is left as it is, also where it does not meet the bound.
    max_points : int
        Refinement stops with a RuntimeError past this many vertices.
    exempt_corners : bool
        For the Delaunay method, as in `triangulate`: triangles whose smallest
        angle is at a corner of the domain sharper than the bound are left out of
        the angle test, and the bound is `min_angle` or 20 for all others. Use it
        on a mesh made with ``triangulate(..., exempt_corners=True)``.
        ``report["refine_local"]["sharp_corners"]`` lists those vertices.

    Returns
    -------
    Mesh2D
        A refined copy. Vertex numbering is append-only, as for the other local
        refinement functions, and the mesh is conforming (no hanging nodes).
        `report["refine_local"]` is a dict: `selected` (triangles the polygon
        selected at the start), `passes`, `added` (vertices), `segment_splits`
        and `split_markers` (boundary segments split and their markers),
        `holes_inside` and `hole_markers` (holes of the mesh wholly inside the
        polygon), `polygon_area`, `covered_area` (the part of the polygon that
        the mesh covers) and `clipped` (part of the polygon is beyond the
        boundary or in a hole), `min_angle` (the bound used) and
        `boundary_angle` (the sharpest corner of the domain, in degrees).

    When the polygon covers no triangle (it is outside the domain or inside a
    hole) nothing is refined, and a RuntimeWarning says so.

    The refinement reaches a little outside the polygon: the triangles that the
    polygon cuts are refined whole, and the angle bound (or, for bisection,
    conformity) grades the mesh from the fine part to the coarse one.
    """
    who = "refine_local"
    _need_triangles(mesh, who)
    try:
        ring = _as_ring(polygon)
    except ValueError as e:
        raise ValueError(f"{who}: the polygon is not usable: {e}") from None
    meth = str(method).lower()
    if meth not in ("delaunay", "bisect"):
        raise ValueError(f'{who}: method must be "delaunay" or "bisect", got {method!r}')
    sel = str(select).lower()
    if sel not in ("intersect", "centroid"):
        raise ValueError(f'{who}: select must be "intersect" or "centroid", got {select!r}')
    area = _positive(max_area, "max_area", who)
    edge = _positive(max_edge, "max_edge", who)
    sized = area > 0.0 or edge > 0.0
    if levels is None:
        lev = 0 if sized else 1
    else:
        if sized:
            raise ValueError(f"{who}: give a size limit (max_area, max_edge) or levels, not both")
        lev = _integer(levels, "levels")
        if lev < 1:
            raise ValueError(f"{who}: levels must be at least 1, got {levels!r}")
    if min_angle is None:
        ang = -1.0
    else:
        if meth == "bisect":
            raise ValueError(f'{who}: min_angle belongs to method="delaunay". Bisection has no angle target '
                             "(it keeps every angle above half the smallest of the mesh)")
        ang = float(min_angle)
        if not (ang >= 0.0 and np.isfinite(ang)):
            raise ValueError(f"{who}: min_angle must be a number of degrees >= 0, got {min_angle!r}")
    if exempt_corners and meth == "bisect":
        raise ValueError(f'{who}: exempt_corners belongs to method="delaunay". Bisection has no angle target')
    core, rep = _C.refine_local(mesh._m, ring, area, edge, lev, meth == "bisect", sel == "centroid", ang,
                                _integer(max_points, "max_points"), bool(exempt_corners))
    out = Mesh2D(core, dict(mesh.report))
    rep = dict(rep)
    rep["method"] = meth
    rep["select"] = sel
    out.report["refine_local"] = rep
    if rep["selected"] == 0:
        warnings.warn(f"{who}: the polygon covers no triangle of the mesh (it lies outside the domain or inside "
                      "a hole), so nothing was refined", RuntimeWarning, stacklevel=2)
    return out


def _size_function(h, who):
    """h as a function of two arrays that returns one float64 value for every point."""
    from .forms import Expr
    if isinstance(h, Expr):                          # an expression in fd.x, fd.y, Constants and Functions
        from .spaces2d import _PointContext2D, _expr_values

        def f(x, y):
            with warnings.catch_warnings():          # points outside the mesh of a Function: an error below
                warnings.simplefilter("ignore", RuntimeWarning)
                v = _expr_values(h, _PointContext2D(np.column_stack([x, y])), who)
            bad = np.isnan(v)
            if bad.any():
                i = int(np.argmax(bad))
                raise ValueError(f"{who}: h is nan at ({x[i]:.6g}, {y[i]:.6g}). A Function in h must live on a mesh that "
                                 "covers the domain")
            return np.ascontiguousarray(v)
        return f
    if callable(h):
        def f(x, y):
            v = np.asarray(h(x, y))
            if np.iscomplexobj(v):
                raise TypeError(f"{who}: h returned complex values")
            v = np.asarray(v, dtype=np.float64)
            if v.shape not in ((), x.shape):
                raise ValueError(f"{who}: h(x, y) is called with two arrays of length {x.size} and must return one value "
                                 f"for every point, got the shape {v.shape}")
            return np.ascontiguousarray(np.broadcast_to(v, x.shape))
        return f
    if isinstance(h, np.ndarray) and h.ndim > 0 or isinstance(h, (list, tuple)):
        raise TypeError(f"{who}: h is a number, a function h(x, y), or an expression in fd.x and fd.y, not an array. For "
                        "values at the vertices of a mesh use a Function on fd.LagrangeSpace(mesh, 1)")
    if h is None or isinstance(h, str):
        raise TypeError(f"{who}: h is a number, a function h(x, y), or an expression in fd.x and fd.y, got {h!r}")
    v = float(h)
    if not (v > 0.0 and np.isfinite(v)):
        raise ValueError(f"{who}: h must be a positive number, got {h!r}")
    return lambda x, y: np.full(x.shape, v)


def refine_to_size(mesh, h, *, grade=0.3, method="delaunay", min_angle=None, max_points=500_000, exempt_corners=False):
    """
    Refine a mesh until its triangles have the size that h(x, y) asks for.

        m = fd.triangulate(boundary, holes=[...], max_area=0.1)          # coarse
        m2 = fd.refine_to_size(m, 0.02 + 0.1 * fd.abs(fd.x - 0.5))          # graded
        m2 = fd.refine_to_size(m, lambda x, y: np.minimum(0.2, 0.05 + 0.3 * np.hypot(x, y)))

    h is the longest edge a triangle may have, as `max_edge` of `triangulate`,
    but a function of the place. Where the mesh is finer already it is left as it
    is: nothing is coarsened. `mesh` is not changed.

    Parameters
    ----------
    mesh : Mesh2D
        Any polygon with holes. Start from a coarse one.
    h : float, callable, expression or Function
        The size. A callable is called with two arrays of coordinates and
        returns one value for every point, or one number. An expression may contain
        `fd.x`, `fd.y`, numbers, Constants and Functions, and a Function must live on a mesh
        that covers the domain. h must be positive. A callable may return
        `np.inf` where nothing limits the size.
    grade : float or None
        Largest slope of the size. h is replaced by the largest function below it
        that changes by at most `grade` times the distance (measured along the
        edges of the mesh), so that a jump of h becomes a gradual change and
        neighboring triangles have similar sizes. An h that is less steep is not
        changed by it. Smaller is smoother and costs more triangles. None or 0
        takes h as it is, and only the angle bound grades the mesh.
    method : "delaunay" or "bisect"
        As in `refine_local`: insertion of circumcenters, which needs a
        constrained Delaunay mesh and keeps it one, or longest-edge bisection, which works
        on any mesh and keeps every angle above half the smallest.
    min_angle : float, optional
        Angle bound of the Delaunay method in degrees, for every triangle that is
        created. Default 20. When a corner of the domain is sharper and
        the refinement gets stuck there, the default becomes 0.999 times that corner,
        for the whole mesh. `exempt_corners=True` avoids that.
    max_points : int
        Refinement stops with a RuntimeError past this many vertices.
    exempt_corners : bool
        As in `triangulate` and `refine_local`: `min_angle` (or 20) holds everywhere but for
        the triangles in the tip of a corner that is sharper.

    Returns
    -------
    Mesh2D
        A refined copy. The vertices of `mesh` keep their numbers and the new ones follow.
        ``report["refine_to_size"]`` is a dict: `passes`, `added` (vertices),
        `segment_splits` and `split_markers` (boundary segments split and their
        markers), `h_min` and `h_max` (range of the size used, after the grade),
        `graded` (triangles whose size the grade has made smaller), `too_large`
        (triangles above their size, 0 unless something could not be split, with a
        RuntimeWarning), `min_angle` (the bound used) and `boundary_angle`.

    h is sampled in every triangle at 7 points or more, at most about one percent of the
    size of the domain apart, and the smallest value counts. A detail of h that is smaller than
    this can be missed while the mesh is coarse.
    """
    who = "refine_to_size"
    _need_triangles(mesh, who)
    f = _size_function(h, who)
    meth = str(method).lower()
    if meth not in ("delaunay", "bisect"):
        raise ValueError(f'{who}: method must be "delaunay" or "bisect", got {method!r}')
    g = 0.0 if grade is None else float(grade)
    if not (g >= 0.0 and np.isfinite(g)):
        raise ValueError(f"{who}: grade must be a positive number, or None for no limit, got {grade!r}")
    ang = -1.0
    if min_angle is not None:
        if meth == "bisect":
            raise ValueError(f'{who}: min_angle belongs to method="delaunay". Bisection has no angle target '
                             "(it keeps every angle above half the smallest of the mesh)")
        ang = float(min_angle)
        if not (ang >= 0.0 and np.isfinite(ang)):
            raise ValueError(f"{who}: min_angle must be a number of degrees >= 0, got {min_angle!r}")
    if exempt_corners and meth == "bisect":
        raise ValueError(f'{who}: exempt_corners belongs to method="delaunay". Bisection has no angle target')
    core, rep = _C.refine_to_size(mesh._m, f, g, meth == "bisect", ang, _integer(max_points, "max_points"), bool(exempt_corners))
    rep = dict(rep)
    rep["method"] = meth
    rep["grade"] = g
    out = Mesh2D(core, dict(mesh.report))
    for key in ("structured", "exempt_triangles", "cell_markers"):                 # of the old triangles
        out.report.pop(key, None)
    out.report["refine_to_size"] = rep
    if rep["too_large"]:
        warnings.warn(f"{who}: {rep['too_large']} triangle(s) are still larger than h, because no point could be inserted there",
                      RuntimeWarning, stacklevel=2)
    return out


def _spike_angle(min_angle, who):
    a = float(min_angle)
    if not 0.0 <= a <= 60.0:
        raise ValueError(f"{who}: min_angle must be between 0 and 60 degrees, got {min_angle!r}")
    return a


def _spike_limit(max_removed, who):
    a = 1.0 if max_removed is None else float(max_removed)
    if not 0.0 <= a <= 1.0:
        raise ValueError(f"{who}: max_removed must be between 0 and 1 (a fraction of the area), or None, got {max_removed!r}")
    return a


def find_spikes(mesh, min_angle=20.0, *, max_removed=0.05):
    """
    The spiky triangles in the sharp corners of a mesh: an int array of triangle indices.

        t = fd.find_spikes(m)                     # what fd.remove_spikes(m) would cut off, nothing is changed

    A spike starts at a corner of the domain with an angle below `min_angle` (in
    degrees, less 0.1 % as in `triangulate`). It is the triangles below
    `min_angle` that are connected to that corner, when a nearly straight line
    of edges divides them from the rest of the mesh. Otherwise it is found from
    the tip inward: the triangles at the corner, then the triangle behind them as
    long as it is below `min_angle` and has a second edge on the boundary. The
    array is empty when no corner is sharp. A spike with more than the fraction
    `max_removed` of the area is left out, as in `remove_spikes`.
    """
    _need_triangles(mesh, "find_spikes")
    return _C.find_spikes(mesh._m, _spike_angle(min_angle, "find_spikes"), _spike_limit(max_removed, "find_spikes"))


def remove_spikes(mesh, min_angle=20.0, *, marker=None, max_removed=0.05):
    """
    Cut the spikes off a mesh: the edges behind them become the boundary.

        m = fd.triangulate(boundary, max_area=0.01, exempt_corners=True)
        m2 = fd.remove_spikes(m)
        m2.report["remove_spikes"]["removed_area"]

    A corner of the domain with a small angle forces a triangle with that angle,
    and only a change of the domain removes it. This function changes the
    domain: it takes out the triangles that `find_spikes` finds. No vertex
    moves and none is added. A triangle inside the domain is never taken out, so
    no hole appears, and the domain is not cut in two.

    On a mesh from ``triangulate(..., exempt_corners=True)`` that is usually one
    triangle for each sharp corner, and every triangle that is left meets
    `min_angle`. How much of the domain goes depends on the size of the
    triangles in the tips, so refine there first (`refine_local`) to lose less.

    Parameters
    ----------
    mesh : Mesh2D
    min_angle : float
        Degrees, at most 60. Corners below it are cut.
    marker : int, optional
        Marker of the new boundary edges, for a boundary condition of their own.
        By default they take the marker of the sides that were cut off (of the
        longer part, when the two sides differ).
    max_removed : float or None
        A spike with more than this fraction of the area of `mesh` is kept, with
        a RuntimeWarning. In a coarse mesh one triangle can fill a long wedge,
        and cutting it off would take a large part of the domain. The limit is
        for each spike, not for their sum. None or 1 is no limit.

    Returns
    -------
    Mesh2D
        A new mesh. The vertices that are left are renumbered in their order.
        ``report["remove_spikes"]`` is a dict: `triangles` and `tips` (what was
        cut, in the numbering of `mesh`), `new_edges` and `new_markers` (in the
        numbering of the result), `removed_area`, `total_area` (before),
        `still_below` (triangles below `min_angle` that are not spikes and stay),
        `kept_corners` (sharp corners that could not be cut without splitting or
        losing the domain, with a RuntimeWarning), `large_corners` and
        `large_areas` (sharp corners whose spike is kept because of
        `max_removed`, and its area) and `vertex_map` (the new index of every
        old vertex, -1 for those cut off).
    """
    who = "remove_spikes"
    _need_triangles(mesh, who)
    mk = 0
    if marker is not None:
        mk = _integer(marker, "marker")
        if mk <= 0:
            raise ValueError(f"{who}: marker must be positive (0 is reserved for interior vertices), got {marker!r}")
    core, rep = _C.remove_spikes(mesh._m, _spike_angle(min_angle, who), mk, _spike_limit(max_removed, who))
    rep = dict(rep)
    rep["new_edges"] = np.array(rep["new_edges"], dtype=np.int32).reshape(-1, 2)
    out = Mesh2D(core, dict(mesh.report))
    if len(rep["triangles"]):
        for key in ("structured", "sharp_corners", "exempt_triangles"):          # of the old numbering
            out.report.pop(key, None)
        if "cell_markers" in out.report:
            out.report["cell_markers"] = np.delete(np.asarray(out.report["cell_markers"]), rep["triangles"])
    out.report["remove_spikes"] = rep
    if len(rep["kept_corners"]):
        warnings.warn(f"{who}: {len(rep['kept_corners'])} sharp corner(s) could not be cut off without splitting or losing "
                      "the domain (report['remove_spikes']['kept_corners']); refine the mesh there first",
                      RuntimeWarning, stacklevel=2)
    if len(rep["large_corners"]):
        warnings.warn(f"{who}: {len(rep['large_corners'])} spike(s) kept, because each has more than max_removed={max_removed:g} of the "
                      f"area (the largest {rep['large_areas'].max() / rep['total_area']:.2g}); refine the mesh there first or raise "
                      "max_removed (report['remove_spikes']['large_corners'])", RuntimeWarning, stacklevel=2)
    return out


def optimize(mesh, h=None, *, passes=50, tol=5e-3, boundary="slide", min_angle=30.0, grade=0.3):
    """
    Move the vertices of a mesh to make its triangles regular (optimal Delaunay triangulation).

        m = fd.refine_to_size(coarse, h)
        m2 = fd.optimize(m)                       # the same sizes, better triangles
        m2 = fd.optimize(m, 1.0)                  # one size everywhere

    Each pass moves the vertices one after the other to lower the interpolation error of
    |x|^2 (the energy of Chen and Xu, 2004), and then flips edges until the mesh is
    constrained Delaunay again. No vertex is added or removed. Triangles come closer to
    equilateral, and neighbors closer in size, than with `smooth`.

    Parameters
    ----------
    mesh : Mesh2D
    h : optional
        The size the triangles should follow: a number, a function h(x, y), an expression or a
        Function, as in `refine_to_size`. Only its proportions matter, since the number
        of vertices is fixed: any number means equal sizes. Default None: the
        sizes that `mesh` has, averaged a little, so that a graded mesh stays graded.
    passes : int
        Most passes over the vertices.
    tol : float
        Stop when the root mean square of the moves of a pass is below this, each move relative
        to the size of the triangles there.
    boundary : "slide" or "fixed"
        "slide": boundary vertices inside a straight side move along it. Corners stay, and
        vertices where the marker changes, so the domain and the length of every marked
        part are the same. A vertex you have put on a straight side moves too. "fixed": the boundary
        vertices stay. Use it for a mesh with periodic sides, whose vertices have to match.
    min_angle : float
        A move may lower the smallest angle around a vertex, but not below this many degrees. The
        smallest angle of the mesh never falls below this or what it was, whichever is smaller.

    grade : float or None
        Largest slope of h, as in `refine_to_size`. Without an h it is not used.

    Returns
    -------
    Mesh2D
        A new mesh. The vertices keep their numbers and markers, the triangles are others.
        ``report["optimize"]`` is a dict: `passes`, `converged`, `move` (root mean square, in the
        last pass), `moved` (vertices), `sliding` (boundary vertices that may slide), `flips`,
        `energy_before` and `energy_after`, `angle_before` and `angle_after` (smallest angle).

    The vertices settle near where they are: an h that is very different from the
    sizes of `mesh` is followed only in part. Refine with `refine_to_size` first. An edge can become
    longer than the h of that call. Values at the vertices of `mesh` do not belong to the
    vertices of the result.
    """
    who = "optimize"
    _need_triangles(mesh, who)
    f = None if h is None else _size_function(h, who)
    side = str(boundary).lower()
    if side not in ("slide", "fixed"):
        raise ValueError(f'{who}: boundary must be "slide" or "fixed", got {boundary!r}')
    n = _integer(passes, "passes")
    if n < 0:
        raise ValueError(f"{who}: passes must be >= 0, got {passes!r}")
    tol = float(tol)
    if not (tol >= 0.0 and np.isfinite(tol)):
        raise ValueError(f"{who}: tol must be a number >= 0, got {tol!r}")
    g = 0.0 if grade is None else float(grade)
    if not (g >= 0.0 and np.isfinite(g)):
        raise ValueError(f"{who}: grade must be a positive number, or None for no limit, got {grade!r}")
    core, rep = _C.optimize(mesh._m, f, n, tol, side == "slide", _spike_angle(min_angle, who), g)
    out = Mesh2D(core, dict(mesh.report))
    if n > 0:
        for key in ("structured", "exempt_triangles", "cell_markers"):             # of the old triangles
            out.report.pop(key, None)
    out.report["optimize"] = dict(rep)
    return out


def refine_uniform(mesh, levels=1, *, max_points=10_000_000):
    """
    Split every triangle into four similar ones, `levels` times (red refinement).

        coarse = fd.triangulate(boundary, holes=[...], min_angle=30, max_area=0.05, smooth=3)
        m = fd.refine_uniform(coarse, 4)          # 256 times the triangles, h divided by 16

    The midpoints of the sides are joined, so all angles stay what they are and
    h is halved exactly at every level. Since every triangle is split there are
    no hanging nodes. It works on any `Mesh2D`: polygons with holes, structured
    meshes, meshes from Gmsh, locally refined meshes.

    Inside each triangle of `mesh` the result is exactly uniform: triangles that
    share an edge there form parallelograms. Only the pairs across the edges of
    `mesh` do not, and they cover an area O(h). Refining one fixed mesh this way
    gives a family of nested, smoothly varying meshes for convergence studies,
    which `triangulate` with a smaller and smaller `max_area` does not. See
    `parallelogram_defect`.

    `smooth` or `restore_delaunay` on the result destroys this structure. Improve
    the coarse mesh and then refine it. The result is Delaunay only if no
    triangle of `mesh` is obtuse (and `mesh` is Delaunay).

    Parameters
    ----------
    mesh : Mesh2D
    levels : int
        How many times, 0 for a copy. Each level has four times the triangles.
    max_points : int
        RuntimeError, before anything is built, if the result would have more vertices.

    Returns
    -------
    Mesh2D
        A refined copy. Old vertices keep their numbers and new ones follow.
        Triangle t of `mesh` becomes the triangles `4**levels*t` to
        `4**levels*(t + 1) - 1`, so `np.arange(m.ntriangles) // 4**levels` is the
        coarse triangle of each fine one, and data per triangle carry over with
        `np.repeat(data, 4**levels)`. The two halves of a side, and its midpoint,
        have the marker of the side. A side stays straight: a hole made with
        `fd.circle` stays the polygon it was. `report["refine_uniform"]` is a
        dict with `levels`, `coarse_triangles` and `added` (vertices).
    """
    who = "refine_uniform"
    _need_triangles(mesh, who)
    lev = _integer(levels, "levels")
    if lev < 0:
        raise ValueError(f"{who}: levels must not be negative, got {levels!r}")
    core, n = _C.refine_uniform(mesh._m, lev, _integer(max_points, "max_points"))
    out = Mesh2D(core, dict(mesh.report))
    if lev:
        out.report.pop("structured", None)                   # (nx, ny) and the numbering no longer hold
        if "cell_markers" in out.report:                     # of read_gmsh, one per triangle
            out.report["cell_markers"] = np.repeat(np.asarray(out.report["cell_markers"]), 4**lev)
    out.report["refine_uniform"] = {"levels": lev, "coarse_triangles": mesh.ntriangles, "added": n}
    return out


def _corner_angles(mesh):
    """The angle of the domain at every boundary vertex in degrees, 0 at the other vertices."""
    t = np.asarray(mesh.triangles)
    p = np.asarray(mesh.points)[t]
    ang = np.zeros(mesh.npoints)
    for i in range(3):
        a, b = p[:, (i + 1) % 3] - p[:, i], p[:, (i + 2) % 3] - p[:, i]
        np.add.at(ang, t[:, i], np.degrees(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1))))
    e = np.concatenate([t[:, [1, 2]], t[:, [2, 0]], t[:, [0, 1]]])
    nb = np.asarray(mesh.neighbours).T.ravel()
    on = np.zeros(mesh.npoints, dtype=bool)
    on[e[nb < 0].ravel()] = True
    return np.where(on, ang, 0.0)


def refine_graded(mesh, levels=1, *, blend=True, corners=None, power=None, degree=1, max_points=10_000_000):
    """
    Split every triangle into four, `levels` times, with sizes that change smoothly inside each coarse triangle.

        m = fd.refine_graded(coarse, 4)                              # as refine_uniform, without the jumps in size
        m = fd.refine_graded(coarse, 5, corners="reentrant")         # and finer towards the reentrant corners
        m = fd.refine_graded(coarse, 5, corners=[(1, 1)], power=2.5)

    `refine_uniform` divides each coarse triangle into equal ones. This function moves their
    vertices by a fixed map of each coarse triangle onto itself, which depends on a side only through
    the two vertices of that side. The mesh is conforming, the coarse edges, the
    boundary and the holes are where they were, and no triangle can turn over. The number of triangles and all numbering
    are those of `refine_uniform`.

    Parameters
    ----------
    mesh : Mesh2D
        The coarse mesh: any polygon with holes, best from `optimize`.
    levels : int
        Each one has four times the triangles of the one before.
    blend : bool
        Let the size change gradually from one coarse triangle to the next. The coarse mesh decides the
        sizes, so a graded one (`refine_to_size`) gives a graded fine one. A mesh of
        equal triangles stays uniform. False keeps equal triangles away from the corners.
    corners : None, "reentrant" or (n, 2) array_like
        Vertices of `mesh` to grade to, given as points. "reentrant" takes the corners of the domain with
        an angle above 230 degrees (not the vertices of a round hole). At the
        distance r from a corner the size is about r^(1 - 1/power) times that away from it.
    power : float or one for each corner, optional
        1 is no grading. Default: 1.2 * degree * angle / 180, enough for the full order of
        convergence of elements of this degree when the boundary condition is of one kind on both sides
        of the corner. Where a Dirichlet side meets a Neumann side the solution is
        less smooth, and twice that power is needed. It has to be given for a point inside the domain.
    degree : int
        The degree of the elements, for the default of `power`.
    max_points : int
        A RuntimeError is raised before anything is computed when the result would have more vertices.

    Returns
    -------
    Mesh2D
        ``report["refine_graded"]`` is a dict: `levels`, `coarse_triangles`, `added` (vertices), `corners` (vertex
        indices), `powers`, `jump_before` and `jump_after` (the jump of the size across the coarse
        edges, as the root mean square of the logarithm of the area ratio), `weight_ratio`, `angle_before` and
        `angle_after` (smallest angle), `split_first` (two corners shared a coarse triangle, so that
        the first level was done without them).

    A power well above 2 makes long triangles at the corner, but the smallest angle does not
    depend on the number of levels. Do not flip edges or move vertices afterwards.
    """
    who = "refine_graded"
    _need_triangles(mesh, who)
    lev = _integer(levels, "levels")
    if lev < 0:
        raise ValueError(f"{who}: levels must not be negative, got {levels!r}")
    deg = _integer(degree, "degree")
    if deg < 1:
        raise ValueError(f"{who}: degree must be at least 1, got {degree!r}")
    idx = np.zeros(0, dtype=np.int64)
    if isinstance(corners, str):
        if corners.lower() != "reentrant":
            raise ValueError(f'{who}: corners must be "reentrant", points or None, got {corners!r}')
        ang = _corner_angles(mesh)
        idx = np.where(ang > 230.0)[0]
    elif corners is not None:
        c = np.asarray(corners, dtype=np.float64)
        if c.size == 0:
            c = c.reshape(0, 2)
        c = c.reshape(1, 2) if c.shape == (2,) else c
        if c.ndim != 2 or c.shape[1] != 2:
            raise ValueError(f"{who}: corners must be an (n, 2) array of points, got shape {c.shape}")
        P = np.asarray(mesh.points)
        d = np.array([np.hypot(P[:, 0] - x, P[:, 1] - y) for x, y in c]).reshape(len(c), -1)
        idx = d.argmin(axis=1) if len(c) else idx
        far = ~(d.min(axis=1) <= 1e-9 * np.hypot(*np.ptp(P, axis=0))) if len(c) else np.zeros(0, dtype=bool)
        if far.any():
            raise ValueError(f"{who}: ({c[far][0][0]:.6g}, {c[far][0][1]:.6g}) is not a vertex of the mesh")
        if len(np.unique(idx)) != len(idx):
            raise ValueError(f"{who}: a corner is given twice")
        ang = _corner_angles(mesh)
    if power is None:
        if len(idx) and (ang[idx] == 0.0).any():
            raise ValueError(f"{who}: give power for a corner inside the domain")
        pw = np.maximum(1.0, 1.2 * deg * ang[idx] / 180.0) if len(idx) else np.zeros(0)
    else:
        if corners is None:
            raise ValueError(f"{who}: power needs corners")
        pw = np.asarray(power, dtype=np.float64)
        if pw.ndim > 1 or (pw.ndim == 1 and len(pw) != len(idx)):
            raise ValueError(f"{who}: power is one number, or one for each of the {len(idx)} corners")
        pw = np.broadcast_to(pw, idx.shape)
        if not np.all((pw >= 1.0) & (pw <= 20.0)):
            raise ValueError(f"{who}: power must be between 1 and 20, got {power!r}")
    core, rep = _C.refine_graded(mesh._m, lev, bool(blend), [int(i) for i in idx], [float(v) for v in pw],
                                 _integer(max_points, "max_points"))
    out = Mesh2D(core, dict(mesh.report))
    if lev:
        out.report.pop("structured", None)
        if "cell_markers" in out.report:
            out.report["cell_markers"] = np.repeat(np.asarray(out.report["cell_markers"]), 4**lev)
    out.report["refine_graded"] = {"levels": lev, "coarse_triangles": mesh.ntriangles, "corners": idx.tolist(), "powers": pw.tolist(), **rep}
    return out


class ParallelogramDefect:
    """
    How far the pairs of neighbouring triangles of a mesh are from parallelograms (see `parallelogram_defect`).

    edges : (n, 2) int array, the interior edges (a, b)
    triangles : (n, 2) int array, the two triangles at each edge
    defect : (n,) array, |p + q - a - b| with p and q the vertices opposite the edge, a length
    relative : (n,) array, the defect over the longest edge of the two triangles, 0 for a parallelogram
    """

    __slots__ = ("_mesh", "_d")

    def __init__(self, mesh):
        self._mesh = mesh
        self._d = _C.parallelogram_defect(mesh._m)

    edges = property(lambda self: self._d.edges)
    triangles = property(lambda self: self._d.triangles)
    defect = property(lambda self: self._d.defect)
    relative = property(lambda self: self._d.relative)

    def exceptional_area(self, tol=0.1):
        """The part of the area of the mesh, between 0 and 1, covered by the triangles that have an edge
        with a relative defect above `tol`."""
        t = float(tol)
        if not t >= 0.0:
            raise ValueError(f"exceptional_area: tol must be a number >= 0, got {tol!r}")
        return _C.exceptional_area(self._mesh._m, self._d, t)

    def __repr__(self):
        r = self.relative
        if not len(r):
            return "ParallelogramDefect(no interior edges)"
        return (f"ParallelogramDefect({len(r)} interior edges, relative defect mean {r.mean():.3g}, max {r.max():.3g}, "
                f"above 0.1 on {100*self.exceptional_area(0.1):.1f}% of the area)")


def parallelogram_defect(mesh):
    """
    Measure how smoothly a mesh varies.

        d = fd.parallelogram_defect(m)
        d.relative                    # one number per interior edge, 0 where the two triangles form a parallelogram
        d.exceptional_area(0.1)       # part of the area with a relative defect above 0.1

    Two triangles sharing the edge (a, b), with opposite vertices p and q, form a
    parallelogram when p + q = a + b. The defect of the edge is |p + q - a - b|.
    In a family of meshes that varies smoothly the relative defect goes to zero
    with h, except on triangles whose total area goes to zero as well. That is
    the condition for the superconvergence of P1 elements. It holds for
    `refine_uniform` of a fixed mesh and for `rectangle_mesh` and `mapped_mesh`
    with the diagonal "right" or "left", and not for `triangulate`, where the
    relative defect does not decrease.

    Returns a `ParallelogramDefect`.
    """
    _need_triangles(mesh, "parallelogram_defect")
    return ParallelogramDefect(mesh)


# --------------------------------------------------------------------------- coarsening
def remove_vertices(mesh, vertices, *, min_angle=0.0, max_edge=None, max_area=None, boundary=True):
    """
    Remove vertices from a mesh, filling each hole with new triangles on the vertices
    around it.  No other vertex moves and none is added.

        m2 = fd.remove_vertices(m, eta_v < tol)            # a boolean mask over the vertices
        u2 = u[m2.report["vertex_map"] >= 0]               # a nodal vector carries over by injection

    Each hole is refilled by Delaunay ear clipping, so on a Delaunay mesh the result is
    the Delaunay triangulation of the vertices that remain.

    Parameters
    ----------
    mesh : Mesh2D
    vertices : list of int, or bool mask of length npoints
        The vertices to remove.  A vertex that cannot go is kept, and the report says why.
    min_angle : float
        Degrees.  A removal whose new triangles would have a smaller angle is refused.
        Default 0: only inverted or degenerate triangles are refused.
    max_edge, max_area : float, optional
        A removal whose new triangles would break these is refused.
    boundary : bool
        Allow removing boundary vertices.  Default True.  Only a vertex on a straight side
        can go (never a corner), with the same marker on both its segments and a point marker
        equal to that marker or to both its neighbours' along the side.  Its two segments
        merge into one, so the boundary and the area are unchanged.

    Returns
    -------
    Mesh2D
        A new mesh; the one passed in is untouched.  The removed points are dropped and the
        others renumbered in their original order.  report keys:
        "removed" (count), "vertex_map" (int array over the old vertices, the new index or -1),
        "kept" (requested vertices still present, old indices), "kept_reasons" (one string each).

    An interior vertex is kept when it ends an interior segment, and any vertex when the fill
    would need an edge the mesh already has outside the hole or would break the bounds.
    Removing one vertex can make a neighbour removable, so the list is swept until a sweep
    removes nothing.
    """
    _need_triangles(mesh, "remove_vertices")
    a = np.atleast_1d(np.asarray(vertices))
    if a.dtype == bool:
        if a.shape != (mesh.npoints,):
            raise ValueError(f"a boolean mask must have one entry per vertex ({mesh.npoints}), got {a.shape}")
        a = np.flatnonzero(a)
    a = a.astype(np.int64, copy=False)
    if a.size and (a.min() < 0 or a.max() >= mesh.npoints):
        raise ValueError(f"vertex index out of range for a mesh of {mesh.npoints} vertices")
    core, n, pmap, kept, reasons, passes = _C.remove_vertices(
        mesh._m, [int(i) for i in a], float(min_angle), _positive(max_edge, "max_edge", "remove_vertices"),
        _positive(max_area, "max_area", "remove_vertices"), bool(boundary))
    out = Mesh2D(core, dict(mesh.report))
    out.report.update(removed=int(n), vertex_map=np.asarray(pmap, dtype=np.int64),
                      kept=np.asarray(kept, dtype=np.int64), kept_reasons=list(reasons))
    return out


# --------------------------------------------------------------------------- smoothing
def smooth(mesh, passes=1, *, restore_delaunay=True):
    """
    Laplacian smoothing of an existing mesh, without retriangulating.

    `triangulate(..., smooth=n)` runs the same thing as its last step; this is
    the standalone form, for when you want more passes, or want to smooth a mesh
    that has since been refined.

    Each pass moves every interior vertex to the centroid of its one-ring. A
    move is taken only if every incident triangle keeps positive area **and**
    neither the worst shape quality nor the worst angle in the fan gets worse,
    so smoothing can only improve the mesh and cannot tangle it. Vertices on the
    boundary never move, so the geometry and the area are exact.

    It converges, and fast. Measured against the fully converged positions on a
    1000-element mesh, the vertices are within 7e-3 after 3 passes, 3e-4 after 5,
    3e-7 after 10, and at machine precision by 25; the worst quality reaches its
    final value by the third pass. Three to five passes is the useful range and
    more than about ten buys nothing.

    `result.report["smoothed"]` counts the moves accepted in this call. It does
    NOT fall to zero once the mesh has settled, because a move is accepted when
    it leaves its fan no worse, which includes moves too small to measure. Use it
    to see that something happened, not as a convergence test; compare
    `qualities()` between two pass counts for that.

    Parameters
    ----------
    mesh : Mesh2D
    passes : int
        How many sweeps. Returns the mesh unchanged for `passes <= 0`.
    restore_delaunay : bool
        Flip back to Delaunay at the end of each pass, as `triangulate` does.
        Set it False for a mesh that carries deliberate non-Delaunay edges you
        want to keep, which is the case after `bisect_triangles` or
        `split_triangles`: restoring Delaunay would flip their structure away.

    Returns
    -------
    Mesh2D
        A new mesh; the one passed in is untouched, so any arrays taken from it
        stay valid. Vertex and triangle numbering are unchanged, since smoothing
        moves points rather than adding them.
    """
    _need_triangles(mesh, "smooth")
    if int(passes) < 0:
        raise ValueError(f"smooth: passes must be >= 0, got {passes}")
    core, n = _C.smooth(mesh._m, int(passes), bool(restore_delaunay))
    out = Mesh2D(core, dict(mesh.report))
    out.report["smoothed"] = n
    return out


def restore_delaunay(mesh, max_sweeps=64):
    """
    Flip edges until the mesh is a constrained Delaunay triangulation again.

    Segments are never flipped, so the boundary is untouched. Useful after
    `bisect_triangles` or `split_triangles`, which leave a valid conforming mesh
    that is not Delaunay. Returns a new mesh with the same points in the same
    order; only the triangles change. `report["flips"]` is how many were needed,
    so `0` means it was already Delaunay.
    """
    core, n = _C.restore_delaunay(mesh._m, int(max_sweeps))
    out = Mesh2D(core, dict(mesh.report))
    out.report["flips"] = n
    return out


# --------------------------------------------------------------------------- structured meshes
def _markers4(markers):
    if np.isscalar(markers):
        return [int(markers)] * 4
    mk = [int(m) for m in markers]
    if len(mk) != 4:
        raise ValueError(f"markers must be one int or four (bottom, right, top, left), got {len(mk)}")
    return mk


def mesh_from_arrays(points, triangles, segments=None, segment_markers=None, point_markers=None, *, marker=1,
                     check=True):
    """
    A Mesh2D from a point array and a triangle array, such as a mesh read from a file.

        m = fd.mesh_from_arrays(points, triangles)

    The neighbour links are built from the connectivity, every boundary edge becomes a
    constrained segment and the boundary vertices are marked, so the result is an ordinary
    Mesh2D: validate(), smooth() and the local refinement functions work on it unchanged.

    Parameters
    ----------
    points : (npoints, 2) array_like of float
    triangles : (ntriangles, 3) array_like of int
        Vertex indices, 0-based, either orientation.  Clockwise triangles are re-oriented,
        and triangle t of the result is triangle t of the input.
    segments : (k, 2) array_like of int, optional
        Edges to constrain with their own markers.  Each must be an edge of the mesh.
        Boundary edges not listed are constrained anyway, with `marker`.
    segment_markers : (k,) array_like of int, optional
        One marker per segment, default `marker`.
    point_markers : (npoints,) array_like of int, optional
        Default: 0 for interior vertices, and for a boundary vertex the marker of the
        boundary edge leaving it counter-clockwise.
    marker : int
        Marker of the boundary edges not listed in `segments`.  Default 1.
    check : bool
        Run Mesh2D.validate() on the result.  Default True.

    Returns
    -------
    Mesh2D
        report keys: "flipped" (triangles re-oriented), "boundary_edges", "boundary_loops".

    Raises
    ------
    ValueError
        For an index out of range, a triangle with a repeated or collinear vertices, a point
        used by no triangle, an edge shared by more than two triangles, two triangles on the
        same side of an edge (the mesh overlaps or folds), or a segment that is not an edge.
    """
    p = np.ascontiguousarray(np.asarray(points, dtype=np.float64))
    if p.ndim != 2 or p.shape[1] != 2:
        raise ValueError(f"points must be an (n, 2) array, got shape {p.shape}")
    t = np.asarray(triangles)
    if t.ndim != 2 or t.shape[1] != 3 or not np.issubdtype(t.dtype, np.integer):
        raise ValueError(f"triangles must be an (m, 3) integer array, got shape {t.shape} and dtype {t.dtype}")
    t = np.ascontiguousarray(t, dtype=np.int32)
    s = np.zeros((0, 2), dtype=np.int32) if segments is None else np.asarray(segments)
    if s.size == 0:
        s = np.zeros((0, 2), dtype=np.int32)
    if s.ndim != 2 or s.shape[1] != 2:
        raise ValueError(f"segments must be a (k, 2) integer array, got shape {s.shape}")
    s = np.ascontiguousarray(s, dtype=np.int32)
    sm = [] if segment_markers is None else [int(v) for v in np.asarray(segment_markers).ravel()]
    pm = [] if point_markers is None else [int(v) for v in np.asarray(point_markers).ravel()]
    core, report = _C.mesh_from_arrays(p, t, s, sm, pm, int(marker))
    m = Mesh2D(core, report)
    if check:
        msg = m.validate()
        if msg:
            raise ValueError(f"mesh_from_arrays: the result fails validation: {msg}")
    return m


def rectangle_mesh(x0, y0, x1, y1, nx, ny, *, diagonal="right", markers=(1, 2, 3, 4)):
    """
    Structured triangular mesh of the rectangle [x0, x1] x [y0, y1] with nx x ny equal cells.

        m = fd.rectangle_mesh(0, 0, 2, 1, 40, 20, diagonal="crossed")

    Parameters
    ----------
    x0, y0, x1, y1 : float
        Lower-left and upper-right corners, x1 > x0 and y1 > y0.
    nx, ny : int
        Cells along x and along y, at least 1.
    diagonal : str
        How each cell is split.  "right": the "/" diagonal, 2 triangles.  "left": the "\\"
        diagonal.  "alternate": "/" where i+j is even and "\\" where it is odd, which removes
        the directional bias.  "crossed" (also "crisscross"): a vertex at the cell centre and
        4 triangles.
    markers : int or 4 ints
        Markers of the bottom, right, top and left sides.  Default (1, 2, 3, 4).  Corner
        (x0, y0) carries the bottom marker, (x1, y0) right, (x1, y1) top, (x0, y1) left.

    Returns
    -------
    Mesh2D
        Grid vertex (i, j) is point j*(nx+1) + i, the centres of "crossed" follow as point
        (nx+1)*(ny+1) + j*nx + i, and triangles run cell by cell in the same order.
        report["structured"] is (nx, ny, diagonal).
    """
    core, report = _C.rectangle_mesh(float(x0), float(y0), float(x1), float(y1), _integer(nx, "nx"),
                                     _integer(ny, "ny"), str(diagonal), _markers4(markers))
    return Mesh2D(core, report)


def _side(side, n, what):
    """A side of mapped_mesh as n+1 points: from a callable on [0, 1], an array of n+1 points,
    or two end points (a straight side)."""
    if callable(side):
        if n is None:
            raise ValueError(f"mapped_mesh: {what} is a callable, so its number of cells must be given")
        s = np.linspace(0.0, 1.0, n + 1)
        try:
            r = np.asarray(side(s), dtype=np.float64)
        except Exception:
            r = None
        if r is None or r.shape not in ((n + 1, 2), (2, n + 1)):
            r = np.array([np.asarray(side(float(v)), dtype=np.float64).ravel() for v in s])
        elif r.shape == (2, n + 1) and r.shape != (n + 1, 2):
            r = r.T
        if r.shape != (n + 1, 2):
            raise ValueError(f"mapped_mesh: {what}(s) must return a point (x, y), got shape {r.shape[1:]}")
        return np.ascontiguousarray(r)
    a = np.asarray(side, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 2 or a.shape[0] < 2:
        raise ValueError(f"mapped_mesh: {what} must be a callable or an (m, 2) array of points, got shape {a.shape}")
    if a.shape[0] == 2 and n is not None and n != 1:              # two end points: a straight side
        s = np.linspace(0.0, 1.0, n + 1)[:, None]
        a = (1.0 - s) * a[0] + s * a[1]
    if n is not None and a.shape[0] != n + 1:
        raise ValueError(f"mapped_mesh: {what} has {a.shape[0]} points, {n} cells need {n + 1}")
    return np.ascontiguousarray(a)


def mapped_mesh(bottom, right, top, left, nx=None, ny=None, *, diagonal="right", markers=(1, 2, 3, 4)):
    """
    Structured triangular mesh of a four-sided region with curved sides, by transfinite
    (Coons) interpolation of the unit square.

        R, r = 2.0, 1.0                                    # a quarter annulus
        m = fd.mapped_mesh(bottom=[(r, 0), (R, 0)],
                           right=lambda s: np.c_[R*np.cos(s*np.pi/2), R*np.sin(s*np.pi/2)],
                           top=[(0, r), (0, R)],
                           left=lambda s: np.c_[r*np.cos(s*np.pi/2), r*np.sin(s*np.pi/2)],
                           nx=8, ny=24)

    The grid vertex (i, j) sits at X(i/nx, j/ny), where
    X(xi, eta) = (1-eta) B(xi) + eta T(xi) + (1-xi) L(eta) + xi R(eta), minus the bilinear
    interpolant of the four corners.  Boundary vertices are the side samples exactly.

    Parameters
    ----------
    bottom, right, top, left : callable, (m, 2) array_like, or two points
        The four sides, meeting at corners P00, P10, P11, P01.  Bottom runs P00 to P10, right
        P10 to P11, top P01 to P11, left P00 to P01, but a side given the other way round (as
        a counter-clockwise walk gives top and left) is detected and reversed.
        A callable maps s in [0, 1] to a point, vectorized (an (n, 2) or (2, n) result for an
        array s) or scalar.  It is sampled at s = i/n.  An array gives the points directly
        and fixes the count.  Two points give a straight side.
    nx, ny : int, optional
        Cells along bottom/top and along left/right.  Read from a side given as an array of
        more than two points, and required otherwise.
    diagonal, markers
        As in rectangle_mesh.

    Returns
    -------
    Mesh2D
        Numbered as in rectangle_mesh.  report["structured"] is (nx, ny, diagonal).

    Raises
    ------
    ValueError
        When the sides do not meet at four corners, have inconsistent counts, or when the map
        is not one-to-one (some triangles inverted: the sides cross, or cells are too
        distorted for this diagonal).
    """
    nx = None if nx is None else _integer(nx, "nx")
    ny = None if ny is None else _integer(ny, "ny")
    if nx is None:
        for sd in (bottom, top):
            if not callable(sd) and np.asarray(sd).shape[0] > 2:
                nx = np.asarray(sd).shape[0] - 1
                break
    if ny is None:
        for sd in (left, right):
            if not callable(sd) and np.asarray(sd).shape[0] > 2:
                ny = np.asarray(sd).shape[0] - 1
                break
    if nx is None:
        raise ValueError("mapped_mesh: pass nx, the number of cells along bottom and top; it can only be read "
                         "from a side given as an array of more than two points")
    if ny is None:
        raise ValueError("mapped_mesh: pass ny, the number of cells along left and right; it can only be read "
                         "from a side given as an array of more than two points")
    B, T = _side(bottom, nx, "bottom"), _side(top, nx, "top")
    L, R = _side(left, ny, "left"), _side(right, ny, "right")
    core, report = _C.mapped_mesh(B, R, T, L, str(diagonal), _markers4(markers))
    return Mesh2D(core, report)
