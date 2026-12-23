//
//  femd_bindings.cpp  --  nanobind layer over the C++ core (design doc M6).
//
//  The C++ objects are exposed almost one to one; the friendly grid-and-degree
//  API, bc parsing, scipy conversion and projections live in python/femd/.
//  All arrays cross as contiguous float64 / int32 NumPy views.  Indices are
//  0-based here, exactly as in the C++ core.
//
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/shared_ptr.h>
#include <complex>

#include "femd/femd.hpp"
#include "femd/krylov/adapters.hpp"
#include "femd/tensor/tensor_space.hpp"
#include <complex>
#include <functional>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <memory>

namespace nb = nanobind;
using namespace nb::literals;
using namespace femd;

using Vec  = nb::ndarray<double, nb::numpy, nb::shape<-1>, nb::c_contig>;
using IVec = nb::ndarray<int,    nb::numpy, nb::shape<-1>, nb::c_contig>;

// ---- helpers ---------------------------------------------------------------
static std::vector<double> to_vec(const nb::ndarray<const double, nb::shape<-1>, nb::c_contig> &a)
{
    return std::vector<double>(a.data(), a.data() + a.shape(0));
}
static Vec to_np(std::vector<double> v)
{
    double *p = new double[v.size()];
    std::copy(v.begin(), v.end(), p);
    nb::capsule owner(p, [](void *q) noexcept { delete[] static_cast<double *>(q); });
    return Vec(p, {v.size()}, owner);
}
static IVec to_np(std::vector<int> v)
{
    int *p = new int[v.size()];
    std::copy(v.begin(), v.end(), p);
    nb::capsule owner(p, [](void *q) noexcept { delete[] static_cast<int *>(q); });
    return IVec(p, {v.size()}, owner);
}
using DArr = nb::ndarray<const double, nb::shape<-1>, nb::c_contig>;
using IArr = nb::ndarray<const int, nb::shape<-1>, nb::c_contig>;

// Coefficient from a Python object: float, or array of values at the cache nodes.
static Coefficient make_coeff(nb::handle obj)
{
    if (nb::isinstance<nb::float_>(obj) || nb::isinstance<nb::int_>(obj)) return Coefficient(nb::cast<double>(obj));
    DArr a = nb::cast<DArr>(obj);
    return Coefficient(to_vec(a));
}

// Field evaluation without exposing Field<Scalar>: coefficients + points -> values
// The long loops below run without the GIL (other Python threads proceed) and, with
// OpenMP, over the points in parallel, each thread with its own evaluation buffers.
using GilRelease = nb::gil_scoped_release;

static Vec evaluate(const FunctionSpace &V, DArr coeffs, DArr x, int k)
{
    const double *c = coeffs.data(), *xs = x.data();
    const long np_ = static_cast<long>(x.shape(0));
    if (k < 0) throw std::invalid_argument("evaluate: the derivative order must be >= 0, got " + std::to_string(k));
    if (coeffs.shape(0) != static_cast<std::size_t>(V.dim()))
        throw std::invalid_argument("evaluate: " + std::to_string(coeffs.shape(0)) + " coefficients for a space of dim " +
                                    std::to_string(V.dim()));
    std::vector<double> out(static_cast<std::size_t>(np_));
    {
        GilRelease release;
        // the elements first, on one thread: a point outside the mesh throws, and an exception must
        // not leave an OpenMP region (it would end the program)
        std::vector<int> elem(static_cast<std::size_t>(np_));
        for (long i = 0; i < np_; ++i) elem[static_cast<std::size_t>(i)] = V.mesh().element_of(xs[i]);
        FEMD_OMP_PARALLEL_IF(np_ > FEMD_OMP_THRESHOLD)
        {
            std::vector<double> vals, raw;
            FEMD_OMP_FOR
            for (long i = 0; i < np_; ++i)
            {
                const int e = elem[static_cast<std::size_t>(i)];
                V.eval_on_element(e, xs[i], k, vals, raw);
                const std::vector<int> &d = V.element_dofs(e);
                const int na = static_cast<int>(d.size());
                out[static_cast<std::size_t>(i)] = detail::field_sum(c, d.data(), &vals[static_cast<std::size_t>(k) * na], na, k >= 1 && V.sums_to_one(e));
            }
        }
    }
    return to_np(std::move(out));
}
static Vec at_quad(const FunctionSpace &V, const QuadratureCache &Q, DArr coeffs, int k)
{
    std::vector<double> out;
    {
        Field<double> u(V, to_vec(coeffs));
        GilRelease release;
        out = u.at_quad(Q, k);
    }
    return to_np(std::move(out));
}

// Basis at points: COO triplets (row = point, col = adapted dof) of d^k N_j(x_i)
static nb::tuple basis_at(const FunctionSpace &V, DArr x, int k)
{
    const double *xs = x.data();
    const long np_ = static_cast<long>(x.shape(0));
    if (k < 0) throw std::invalid_argument("basis_at: the derivative order must be >= 0, got " + std::to_string(k));
    std::vector<int> rows, cols; std::vector<double> vals;
    {
        GilRelease release;
        // pass 1: the element of each point and where its entries start
        std::vector<int> elem(static_cast<std::size_t>(np_));
        std::vector<std::size_t> start(static_cast<std::size_t>(np_) + 1, 0);
        for (long i = 0; i < np_; ++i)
        {
            elem[i] = V.mesh().element_of(xs[i]);
            start[i + 1] = start[i] + V.element_dofs(elem[i]).size();
        }
        rows.resize(start.back()); cols.resize(start.back()); vals.resize(start.back());
        // pass 2: the values, each point writing its own slots
        FEMD_OMP_PARALLEL_IF(np_ > FEMD_OMP_THRESHOLD)
        {
            std::vector<double> buf, raw;
            FEMD_OMP_FOR
            for (long i = 0; i < np_; ++i)
            {
                V.eval_on_element(elem[i], xs[i], k, buf, raw);
                const std::vector<int> &d = V.element_dofs(elem[i]);
                const int na = static_cast<int>(d.size());
                for (int kk = 0; kk < na; ++kk)
                {
                    rows[start[i] + kk] = static_cast<int>(i); cols[start[i] + kk] = d[kk]; vals[start[i] + kk] = buf[k * na + kk];
                }
            }
        }
    }
    return nb::make_tuple(to_np(std::move(rows)), to_np(std::move(cols)), to_np(std::move(vals)));
}

// AssembledMatrix -> COO triplets
static nb::tuple to_coo(const AssembledMatrix &K)
{
    std::vector<int> rows, cols; std::vector<double> vals;
    for (int i = 0; i < K.n; ++i)
        for (int off = -K.p; off <= K.p; ++off)
        {
            int j = i + off;
            if (j < 0 || j >= K.n) continue;
            double v = K.band[static_cast<std::size_t>(i) * K.w + (off + K.p)];
            if (v != 0.0) { rows.push_back(i); cols.push_back(j); vals.push_back(v); }
        }
    for (std::size_t k = 0; k < K.ov.size(); ++k) { rows.push_back(K.oi[k]); cols.push_back(K.oj[k]); vals.push_back(K.ov[k]); }
    return nb::make_tuple(to_np(std::move(rows)), to_np(std::move(cols)), to_np(std::move(vals)));
}

// ---- 2D mesh helpers -------------------------------------------------------
// Point and array<int,3> are standard-layout and tightly packed, so the C++
// vectors ARE the NumPy buffers: the arrays below are views that borrow the
// owning Mesh2D, with no copy and no conversion pass.
static_assert(sizeof(Point) == 2 * sizeof(double), "Point must be two packed doubles");
static_assert(sizeof(std::array<int, 3>) == 3 * sizeof(int), "array<int,3> must be three packed ints");
static_assert(sizeof(std::array<int, 2>) == 2 * sizeof(int), "array<int,2> must be two packed ints");

using Arr2D = nb::ndarray<nb::numpy, const double, nb::shape<-1, 2>, nb::c_contig>;
using ArrI3 = nb::ndarray<nb::numpy, const int,    nb::shape<-1, 3>, nb::c_contig>;
using ArrI2 = nb::ndarray<nb::numpy, const int,    nb::shape<-1, 2>, nb::c_contig>;
using ArrI1 = nb::ndarray<nb::numpy, const int,    nb::shape<-1>,    nb::c_contig>;

/// Points of a Domain ring, or any (n,2) array, as a vector<Point>.
static std::vector<Point> to_points(const nb::ndarray<const double, nb::shape<-1, 2>, nb::c_contig> &a)
{
    std::vector<Point> p(a.shape(0));
    for (std::size_t i = 0; i < a.shape(0); ++i) p[i] = Point{a(i, 0), a(i, 1)};
    return p;
}

// ---- Krylov glue --------------------------------------------------------------
using CVec = nb::ndarray<std::complex<double>, nb::numpy, nb::shape<-1>, nb::c_contig>;
using CArr = nb::ndarray<const std::complex<double>, nb::shape<-1>, nb::c_contig>;
using KOp  = std::function<void(const std::vector<double> &, std::vector<double> &)>;

/// A Python function of two arrays, the coordinates of many points, as a SizeFunction.
static SizeFunction size_function(nb::callable h)
{
    return [h](const std::vector<Point> &p, std::vector<double> &v) {
        std::vector<double> x(p.size()), y(p.size());
        for (std::size_t i = 0; i < p.size(); ++i) { x[i] = p[i].x; y[i] = p[i].y; }
        nb::object r = h(to_np(std::move(x)), to_np(std::move(y)));
        auto a = nb::cast<nb::ndarray<const double, nb::shape<-1>, nb::c_contig>>(r);
        v.assign(a.data(), a.data() + a.shape(0));
    };
}

static CVec to_np(const std::vector<std::complex<double>> &v)
{
    auto *p = new std::complex<double>[v.size()];
    std::copy(v.begin(), v.end(), p);
    nb::capsule owner(p, [](void *q) noexcept { delete[] static_cast<std::complex<double> *>(q); });
    return CVec(p, {v.size()}, owner);
}

// A Python callable x -> y becomes a matvec / preconditioner; the Python side hands
// over callables that already return contiguous float64 arrays of the right length.
static KOp callable_op(nb::callable f, std::size_t n, const char *what)
{
    return [f, n, what](const std::vector<double> &x, std::vector<double> &y) {
        nb::object r = f(to_np(x));
        DArr a = nb::cast<DArr>(r);
        if (a.shape(0) != n) throw std::invalid_argument(std::string(what) + ": callable returned the wrong length");
        y.assign(a.data(), a.data() + a.shape(0));
    };
}

// An operator: an AssembledMatrix (kernel in C++) or a callable.
static KOp as_operator(nb::handle A, std::size_t n)
{
    if (nb::isinstance<AssembledMatrix>(A))
    {
        const AssembledMatrix *K = nb::cast<const AssembledMatrix *>(A);
        if (static_cast<std::size_t>(K->n) != n) throw std::invalid_argument("krylov: matrix and right-hand side differ in size");
        return krylov::matvec(*K);
    }
    if (nb::isinstance<CSRMatrix>(A))
    {
        const CSRMatrix *K = nb::cast<const CSRMatrix *>(A);
        if (static_cast<std::size_t>(K->nrows()) != n || K->ncols() != K->nrows())
            throw std::invalid_argument("krylov: matrix and right-hand side differ in size");
        return [K](const std::vector<double> &x, std::vector<double> &y) {
            y.resize(static_cast<std::size_t>(K->nrows()));
            if (K->nrows() > 0) K->apply(x.data(), y.data());
        };
    }
    return callable_op(nb::cast<nb::callable>(A), n, "krylov operator");
}

// A preconditioner: None (identity), a LinearSolver (factored in C++), or a callable.
static KOp as_precon(nb::handle M, std::size_t n)
{
    if (M.is_none()) return krylov::identity();
    if (nb::isinstance<LinearSolver>(M))
    {
        const LinearSolver *S = nb::cast<const LinearSolver *>(M);
        if (static_cast<std::size_t>(S->size()) != n) throw std::invalid_argument("krylov: preconditioner and right-hand side differ in size");
        return krylov::precon(*S);
    }
    if (nb::isinstance<SparsePreconditioner>(M))
    {
        const SparsePreconditioner *P = nb::cast<const SparsePreconditioner *>(M);
        if (static_cast<std::size_t>(P->size()) != n) throw std::invalid_argument("krylov: preconditioner and right-hand side differ in size");
        return [P](const std::vector<double> &r, std::vector<double> &z) { (*P)(r, z); };
    }
    return callable_op(nb::cast<nb::callable>(M), n, "krylov preconditioner");
}

// The entropy of a relaxed step (timestep/relaxation.hpp): E (an AssembledMatrix, CSRMatrix or callable,
// eta = 1/2 v.E v), or eta(v) with deta(v, w) = <eta'(v), w> or None.
static Entropy make_entropy(nb::handle E, nb::handle eta, nb::handle deta, std::size_t n)
{
    Entropy H;
    if (!E.is_none()) { H.E = as_operator(E, n); return H; }
    if (eta.is_none()) throw std::invalid_argument("relaxation: give E or eta");
    nb::callable fe = nb::cast<nb::callable>(eta);
    H.eta = [fe](const std::vector<double> &v) { return nb::cast<double>(fe(to_np(v))); };
    if (!deta.is_none())
    {
        nb::callable fd = nb::cast<nb::callable>(deta);
        H.deta = [fd](const std::vector<double> &v, const std::vector<double> &w) { return nb::cast<double>(fd(to_np(v), to_np(w))); };
    }
    return H;
}

static RelaxOptions make_relax_options(const std::string &solver, double tol, int maxiter, bool conserved,
                                       const std::string &reference, double floor, double atol)
{
    RelaxOptions o;
    o.solver = relax_solver(solver); o.tol = tol; o.maxiter = maxiter; o.conserved = conserved;
    o.reference = relax_reference(reference);
    o.floor = floor; o.atol = atol;
    return o;
}

// (gamma, iterations, converged, solver used, |r(gamma)|, dt e, message, target)
static nb::tuple relax_tuple(const RelaxInfo &I)
{
    return nb::make_tuple(I.gamma, I.iterations, I.converged, std::string(relax_solver_name(I.solver)), I.residual, I.production,
                          I.message, I.target);
}

// The running reference value of the entropy of a stepper's relaxation (None before the first
// relaxed step); setting None takes eta(u) again at the next relaxed step.
static nb::object relax_reference_get(const Relaxation &R)
{
    const double v = R.reference();
    return std::isfinite(v) ? nb::object(nb::float_(v)) : nb::none();
}
static void relax_reference_set(Relaxation &R, nb::handle v)
{
    R.set_reference(v.is_none() ? std::numeric_limits<double>::quiet_NaN() : nb::cast<double>(v));
}

void bind_2d(nb::module_ &m);     // femd_bindings_2d.cpp

NB_MODULE(_femd, m)
{
    m.doc() = "FEMd core bindings";
    m.attr("__version__") = FEMD_VERSION;
    // Spaces keep Python objects in their __dict__ (boundary data given as callables, caches), so
    // a script's globals and its spaces can form reference cycles that the interpreter breaks only
    // after nanobind has checked for leaks at exit.  Those objects are collected normally while the
    // program runs (tests/python/test_space_boundary_data.py checks it), so the exit-time report
    // would be a false alarm: switch it off.
    nb::set_leak_warnings(false);

    // ---- mesh -----------------------------------------------------------
    nb::class_<Mesh1D>(m, "Mesh1D")
        .def("__init__", [](Mesh1D *self, DArr v) { new (self) Mesh1D(to_vec(v)); }, "vertices"_a)
        .def_static("uniform", [](double a, double b, int n) { return Mesh1D::uniform(a, b, n); }, "a"_a, "b"_a, "nelem"_a)
        .def_prop_ro("nelem", &Mesh1D::nelem)
        .def_prop_ro("a", &Mesh1D::a).def_prop_ro("b", &Mesh1D::b)
        .def_prop_ro("is_uniform", [](const Mesh1D &m_) { return m_.is_uniform(); })
        .def_prop_ro("is_uniform_to_rounding", [](const Mesh1D &m_) { return m_.is_uniform_to_rounding(); },
                     "Whether every vertex is a + i (b - a)/n to rounding; the basis tables then use one cell size and cell-local coordinates.")
        .def("vertices", [](const Mesh1D &m_) { return to_np(m_.vertices()); })
        .def("h", [](const Mesh1D &m_, int e) { return m_.h(e); }, "e"_a)
        .def("element_of", &Mesh1D::element_of, "x"_a);


    // ---- 2D: predicates, domain, mesh, mesher --------------------------------
    m.def("orient2d", &pred::orient2d, "ax"_a, "ay"_a, "bx"_a, "by"_a, "cx"_a, "cy"_a,
          "Exact sign of the triangle area: +1 counter-clockwise, -1 clockwise, 0 collinear.");
    m.def("incircle", &pred::incircle, "ax"_a, "ay"_a, "bx"_a, "by"_a, "cx"_a, "cy"_a, "dx"_a, "dy"_a,
          "Exact sign of the in-circle test for a counter-clockwise triangle abc.");

    nb::class_<Domain>(m, "Domain")
        .def(nb::init<>())
        .def("boundary", [](Domain &d, const nb::ndarray<const double, nb::shape<-1, 2>, nb::c_contig> &p,
                            std::vector<int> vm, int sm) -> Domain & {
                 auto pts = to_points(p);
                 if (vm.empty()) vm.assign(pts.size(), sm);
                 return d.boundary(std::move(pts), std::move(vm), sm);
             }, "points"_a, "vertex_markers"_a = std::vector<int>{}, "marker"_a = 1, nb::rv_policy::reference_internal)
        .def("hole", [](Domain &d, const nb::ndarray<const double, nb::shape<-1, 2>, nb::c_contig> &p,
                        std::vector<int> vm, int sm) -> Domain & {
                 auto pts = to_points(p);
                 if (vm.empty()) vm.assign(pts.size(), sm);
                 return d.hole(std::move(pts), std::move(vm), sm);
             }, "points"_a, "vertex_markers"_a = std::vector<int>{}, "marker"_a = 2, nb::rv_policy::reference_internal)
        .def_prop_ro("nrings", &Domain::nrings)
        .def_prop_ro("nholes", &Domain::nholes)
        .def_prop_ro("nvertices", &Domain::nvertices)
        .def_prop_ro("smallest_input_angle", &Domain::smallest_input_angle)
        .def("contains", [](const Domain &d, double x, double y) { return d.contains(Point{x, y}); }, "x"_a, "y"_a)
        .def("bbox", [](const Domain &d) { Point lo, hi; d.bbox(lo, hi); return nb::make_tuple(lo.x, lo.y, hi.x, hi.y); });

    nb::class_<Mesh2D>(m, "Mesh2D")
        .def(nb::init<>())
        .def_prop_ro("npoints", &Mesh2D::npoints)
        .def_prop_ro("ntriangles", &Mesh2D::ntriangles)
        .def_prop_ro("nsegments", &Mesh2D::nsegments)
        .def_prop_ro("points", [](nb::object self) {
                 const Mesh2D &M = nb::cast<const Mesh2D &>(self);
                 return Arr2D(reinterpret_cast<const double *>(M.points().data()),
                              {M.points().size(), 2}, self);
             }, "(npoints, 2) float64 view of the vertex coordinates")
        .def_prop_ro("triangles", [](nb::object self) {
                 const Mesh2D &M = nb::cast<const Mesh2D &>(self);
                 return ArrI3(reinterpret_cast<const int *>(M.triangles().data()),
                              {M.triangles().size(), 3}, self);
             }, "(ntriangles, 3) int32 view; every triangle is counter-clockwise")
        .def_prop_ro("neighbours", [](nb::object self) {
                 const Mesh2D &M = nb::cast<const Mesh2D &>(self);
                 return ArrI3(reinterpret_cast<const int *>(M.neighbours().data()),
                              {M.neighbours().size(), 3}, self);
             }, "(ntriangles, 3) int32 view; [t,i] is the triangle across the edge opposite vertex i, or -1")
        .def_prop_ro("segments", [](nb::object self) {
                 const Mesh2D &M = nb::cast<const Mesh2D &>(self);
                 return ArrI2(reinterpret_cast<const int *>(M.segments().data()),
                              {M.segments().size(), 2}, self);
             }, "(nsegments, 2) int32 view of the constrained boundary edges")
        .def_prop_ro("point_markers", [](nb::object self) {
                 const Mesh2D &M = nb::cast<const Mesh2D &>(self);
                 return ArrI1(M.point_markers().data(), {M.point_markers().size()}, self);
             }, "(npoints,) int32 view; 0 for interior vertices")
        .def_prop_ro("segment_markers", [](nb::object self) {
                 const Mesh2D &M = nb::cast<const Mesh2D &>(self);
                 return ArrI1(M.segment_markers().data(), {M.segment_markers().size()}, self);
             }, "(nsegments,) int32 view")
        .def("areas", [](const Mesh2D &M) {
                 std::vector<double> a(M.tri_capacity());
                 for (int t = 0; t < M.tri_capacity(); ++t) a[t] = M.area(t);
                 return to_np(std::move(a));
             })
        .def("angles", [](const Mesh2D &M) {
                 std::vector<double> a(M.tri_capacity());
                 for (int t = 0; t < M.tri_capacity(); ++t) a[t] = M.min_angle(t);
                 return to_np(std::move(a));
             }, "smallest interior angle of each triangle, in degrees")
        .def("qualities", [](const Mesh2D &M) {
                 std::vector<double> a(M.tri_capacity());
                 for (int t = 0; t < M.tri_capacity(); ++t) a[t] = M.quality(t);
                 return to_np(std::move(a));
             }, "shape quality in [0,1]; 1 is equilateral")
        .def("boundary_edge_counts", [](const Mesh2D &M) {
                 std::vector<int> a(M.tri_capacity());
                 for (int t = 0; t < M.tri_capacity(); ++t) a[t] = M.boundary_edge_count(t);
                 return to_np(std::move(a));
             }, "how many of each triangle's three edges are boundary segments (0..3)")
        .def("has_interior_vertex", [](const Mesh2D &M) {
                 std::vector<int> a(M.tri_capacity());
                 for (int t = 0; t < M.tri_capacity(); ++t) a[t] = M.has_interior_vertex(t) ? 1 : 0;
                 return to_np(std::move(a));
             }, "1 where the triangle has at least one vertex off the boundary")
        .def("area", &Mesh2D::area, "t"_a)
        .def("boundary_edge_count", &Mesh2D::boundary_edge_count, "t"_a)
        .def("vertex_on_boundary", &Mesh2D::vertex_on_boundary, "v"_a)
        .def("quality", &Mesh2D::quality, "t"_a)
        .def("min_angle", &Mesh2D::min_angle, "t"_a)
        .def("validate", &Mesh2D::validate, "empty string when the mesh satisfies its invariants");

    // Point location.  A locator borrows its mesh (kept alive by nanobind) and caches the
    // bucket grid, so the Python Mesh2D keeps one and reuses it: Python meshes are never
    // changed in place, every operation returns a new one.
    nb::class_<PointLocator>(m, "PointLocator")
        .def(nb::init<const Mesh2D &>(), "mesh"_a, nb::keep_alive<1, 2>())
        .def("locate", [](PointLocator &L, const nb::ndarray<const double, nb::shape<-1, 2>, nb::c_contig> &p,
                          int ntriangles) {
                 const std::size_t n = p.shape(0);
                 const double *d = p.data();
                 std::vector<int> out(n, -1);
                 {
                     GilRelease release;
                     // a batch comparable in size to the mesh pays for the grid up front
                     if (n >= 1000 && 8 * n >= static_cast<std::size_t>(ntriangles))
                     {
                         L.prepare();                 // then answered from the grid alone, in parallel
                         const long nl = static_cast<long>(n);
                         FEMD_OMP_FOR_IF(nl > FEMD_OMP_THRESHOLD)
                         for (long i = 0; i < nl; ++i) out[i] = L.find(Point{d[2 * i], d[2 * i + 1]});
                     }
                     else
                         for (std::size_t i = 0; i < n; ++i) out[i] = L.locate(Point{d[2 * i], d[2 * i + 1]});
                 }
                 return to_np(std::move(out));
             }, "points"_a, "ntriangles"_a, "Triangle containing each point, -1 outside the mesh.")
        .def_prop_ro("grid_built", &PointLocator::grid_built);

    // Smoothing and Delaunay restoration, standalone.  Same copy-on-return rule
    // as the refinement functions below, for the same reason.
    m.def("smooth", [](const Mesh2D &src, int passes, bool restore) {
              Mesh2D out = src;
              int n = laplacian_smooth(out, passes, restore);
              return nb::make_tuple(std::move(out), n);
          }, "mesh"_a, "passes"_a = 1, "restore_delaunay"_a = true);

    m.def("restore_delaunay", [](const Mesh2D &src, int max_sweeps) {
              Mesh2D out = src;
              int n = restore_delaunay(out, max_sweeps);
              return nb::make_tuple(std::move(out), n);
          }, "mesh"_a, "max_sweeps"_a = 64);

    // Meshes from arrays, and structured meshes.  All return (mesh, report).
    m.def("mesh_from_arrays", [](const nb::ndarray<const double, nb::shape<-1, 2>, nb::c_contig> &p,
                                 const nb::ndarray<const int, nb::shape<-1, 3>, nb::c_contig> &t,
                                 const nb::ndarray<const int, nb::shape<-1, 2>, nb::c_contig> &s,
                                 std::vector<int> seg_markers, std::vector<int> point_markers, int marker) {
              auto pts = to_points(p);
              std::vector<std::array<int, 3>> tris(t.shape(0));
              for (std::size_t k = 0; k < t.shape(0); ++k) tris[k] = {t(k, 0), t(k, 1), t(k, 2)};
              std::vector<std::array<int, 2>> segs(s.shape(0));
              for (std::size_t k = 0; k < s.shape(0); ++k) segs[k] = {s(k, 0), s(k, 1)};
              FromArraysReport r;
              Mesh2D mesh = mesh_from_arrays(pts, std::move(tris), segs, seg_markers, point_markers, marker, &r);
              nb::dict rep;
              rep["flipped"] = r.flipped;
              rep["boundary_edges"] = r.boundary_edges;
              rep["boundary_loops"] = r.boundary_loops;
              return nb::make_tuple(std::move(mesh), rep);
          }, "points"_a, "triangles"_a, "segments"_a, "segment_markers"_a, "point_markers"_a, "marker"_a = 1);

    m.def("rectangle_mesh", [](double x0, double y0, double x1, double y1, int nx, int ny,
                               const std::string &diag, std::vector<int> mk) {
              if (mk.size() != 4) throw std::invalid_argument("rectangle_mesh: need four markers");
              Diagonal d = diagonal_from_name(diag);
              Mesh2D mesh = rectangle_mesh(x0, y0, x1, y1, nx, ny, d, {mk[0], mk[1], mk[2], mk[3]});
              nb::dict rep;
              rep["structured"] = nb::make_tuple(nx, ny, diagonal_name(d));
              return nb::make_tuple(std::move(mesh), rep);
          }, "x0"_a, "y0"_a, "x1"_a, "y1"_a, "nx"_a, "ny"_a, "diagonal"_a = "right",
             "markers"_a = std::vector<int>{1, 2, 3, 4});

    m.def("mapped_mesh", [](const nb::ndarray<const double, nb::shape<-1, 2>, nb::c_contig> &b,
                            const nb::ndarray<const double, nb::shape<-1, 2>, nb::c_contig> &r,
                            const nb::ndarray<const double, nb::shape<-1, 2>, nb::c_contig> &t,
                            const nb::ndarray<const double, nb::shape<-1, 2>, nb::c_contig> &l,
                            const std::string &diag, std::vector<int> mk) {
              if (mk.size() != 4) throw std::invalid_argument("mapped_mesh: need four markers");
              Diagonal d = diagonal_from_name(diag);
              Mesh2D mesh = mapped_mesh(to_points(b), to_points(r), to_points(t), to_points(l), d,
                                        {mk[0], mk[1], mk[2], mk[3]});
              nb::dict rep;
              rep["structured"] = nb::make_tuple(static_cast<int>(b.shape(0)) - 1, static_cast<int>(l.shape(0)) - 1,
                                                 diagonal_name(d));
              return nb::make_tuple(std::move(mesh), rep);
          }, "bottom"_a, "right"_a, "top"_a, "left"_a, "diagonal"_a = "right",
             "markers"_a = std::vector<int>{1, 2, 3, 4});

    // Vertex removal.  Same copy-on-return rule.  The removed points are compacted
    // away, so the old-to-new vertex map is returned with the mesh.
    m.def("remove_vertices", [](const Mesh2D &src, std::vector<int> vertices, double min_angle,
                                double max_edge, double max_area, bool boundary) {
              Mesh2D out = src;
              RemoveOptions o;
              o.min_angle = min_angle; o.max_edge = max_edge; o.max_area = max_area; o.boundary = boundary;
              RemoveReport r;
              remove_vertices(out, vertices, o, &r);
              std::vector<int> pmap = out.compact(/*points_too=*/true);
              return nb::make_tuple(std::move(out), r.removed, pmap, r.kept, r.reasons, r.passes);
          }, "mesh"_a, "vertices"_a, "min_angle"_a = 0.0, "max_edge"_a = 0.0, "max_area"_a = 0.0,
             "boundary"_a = true);

    // Local refinement.  The C++ side refines in place; these return a refined
    // COPY, because the Python mesh arrays are views borrowed from the mesh
    // that owns them and refining in place would leave any array the caller is
    // still holding pointing at freed memory.
    m.def("split_triangles", [](const Mesh2D &src, std::vector<int> marked) {
              Mesh2D out = src;
              int n = split_triangles(out, marked);
              out.compact(/*points_too=*/false);
              return nb::make_tuple(std::move(out), n);
          }, "mesh"_a, "triangles"_a);

    m.def("bisect_triangles", [](const Mesh2D &src, std::vector<int> marked, int levels) {
              Mesh2D out = src;
              int n = bisect_triangles(out, marked, levels);
              out.compact(false);
              return nb::make_tuple(std::move(out), n);
          }, "mesh"_a, "triangles"_a, "levels"_a = 1);

    m.def("refine_triangles", [](const Mesh2D &src, std::vector<int> marked, double min_angle,
                                 double max_edge, double max_area, int max_points, double input_angle) {
              Mesh2D out = src;
              RefineOptions ro;
              ro.min_angle = min_angle; ro.max_edge = max_edge; ro.max_area = max_area;
              ro.max_points = max_points; ro.input_angle = input_angle;
              Point lo{1e300, 1e300}, hi{-1e300, -1e300};
              for (const Point &p : out.points()) {
                  lo.x = std::min(lo.x, p.x); lo.y = std::min(lo.y, p.y);
                  hi.x = std::max(hi.x, p.x); hi.y = std::max(hi.y, p.y);
              }
              ro.min_feature = 1e-9 * std::sqrt((hi.x-lo.x)*(hi.x-lo.x) + (hi.y-lo.y)*(hi.y-lo.y));
              int n = refine_triangles(out, marked, ro);
              out.compact(false);
              return nb::make_tuple(std::move(out), n);
          }, "mesh"_a, "triangles"_a, "min_angle"_a = 20.0, "max_edge"_a = 0.0, "max_area"_a = 0.0,
             "max_points"_a = 500000, "input_angle"_a = 180.0);

    // Refinement of the part of the mesh that a polygon covers.  Same
    // copy-on-return rule.  The report says what the polygon met, so that the
    // wrapper can warn when it met nothing.
    m.def("refine_local", [](const Mesh2D &src, const nb::ndarray<const double, nb::shape<-1, 2>, nb::c_contig> &p,
                             double max_area, double max_edge, int levels, bool bisect, bool by_centroid,
                             double min_angle, int max_points, bool exempt_corners) {
              Mesh2D out = src;
              LocalRefineOptions o;
              o.exempt_corners = exempt_corners;
              o.max_area = max_area; o.max_edge = max_edge; o.levels = levels;
              o.bisect = bisect; o.by_centroid = by_centroid; o.min_angle = min_angle; o.max_points = max_points;
              LocalRefineReport r;
              refine_local(out, to_points(p), o, &r);
              out.compact(/*points_too=*/false);
              nb::dict rep;
              rep["selected"]       = r.selected;
              rep["passes"]         = r.passes;
              rep["added"]          = r.added;
              rep["segment_splits"] = r.segment_splits;
              rep["split_markers"]  = r.split_markers;
              rep["holes_inside"]   = r.holes_inside;
              rep["hole_markers"]   = r.hole_markers;
              rep["polygon_area"]   = r.polygon_area;
              rep["covered_area"]   = r.covered_area;
              rep["clipped"]        = r.clipped;
              rep["min_angle"]      = r.min_angle;
              rep["boundary_angle"] = r.boundary_angle;
              if (exempt_corners) rep["sharp_corners"] = r.sharp_corners;
              return nb::make_tuple(std::move(out), rep);
          }, "mesh"_a, "polygon"_a, "max_area"_a = 0.0, "max_edge"_a = 0.0, "levels"_a = 0, "bisect"_a = false,
             "by_centroid"_a = false, "min_angle"_a = -1.0, "max_points"_a = 500000, "exempt_corners"_a = false);

    // Refinement to a size function.  h is called with two arrays, the coordinates
    // of many points, and returns their sizes.
    m.def("refine_to_size", [](const Mesh2D &src, nb::callable h, double grade, bool bisect, double min_angle,
                               int max_points, bool exempt_corners) {
              Mesh2D out = src;
              SizeRefineOptions o;
              o.grade = grade; o.bisect = bisect; o.min_angle = min_angle; o.max_points = max_points;
              o.exempt_corners = exempt_corners;
              SizeFunction f = size_function(h);
              SizeRefineReport r;
              refine_to_size(out, f, o, &r);
              out.compact(/*points_too=*/false);
              nb::dict rep;
              rep["passes"]         = r.passes;
              rep["added"]          = r.added;
              rep["segment_splits"] = r.segment_splits;
              rep["split_markers"]  = r.split_markers;
              rep["h_min"]          = r.h_min;
              rep["h_max"]          = r.h_max;
              rep["graded"]         = r.graded;
              rep["too_large"]      = r.too_large;
              rep["min_angle"]      = r.min_angle;
              rep["boundary_angle"] = r.boundary_angle;
              if (exempt_corners) rep["sharp_corners"] = r.sharp_corners;
              return nb::make_tuple(std::move(out), rep);
          }, "mesh"_a, "h"_a, "grade"_a = 0.3, "bisect"_a = false, "min_angle"_a = -1.0, "max_points"_a = 500000,
             "exempt_corners"_a = false);

    // Optimal Delaunay triangulation: moves vertices and flips edges.  h may be None.
    m.def("optimize", [](const Mesh2D &src, nb::object h, int passes, double tol, bool slide, double angle_floor, double grade) {
              Mesh2D out = src;
              OptimizeOptions o;
              o.passes = passes; o.tol = tol; o.slide = slide; o.angle_floor = angle_floor; o.grade = grade;
              OptimizeReport r;
              optimize(out, h.is_none() ? SizeFunction() : size_function(nb::cast<nb::callable>(h)), o, &r);
              nb::dict rep;
              rep["passes"]        = r.passes;
              rep["move"]          = r.move;
              rep["converged"]     = r.converged;
              rep["moved"]         = r.moved;
              rep["sliding"]       = r.sliding;
              rep["flips"]         = r.flips;
              rep["energy_before"] = r.energy_before;
              rep["energy_after"]  = r.energy_after;
              rep["angle_before"]  = r.angle_before;
              rep["angle_after"]   = r.angle_after;
              return nb::make_tuple(std::move(out), rep);
          }, "mesh"_a, "h"_a.none(), "passes"_a = 50, "tol"_a = 5e-3, "slide"_a = true, "angle_floor"_a = 30.0,
             "grade"_a = 0.3);

    // The spiky triangles in the sharp corners, and the mesh without them.
    m.def("find_spikes", [](const Mesh2D &M, double min_angle, double max_removed) {
              return to_np(std::move(find_spikes(M, min_angle, 0, max_removed).triangles));
          }, "mesh"_a, "min_angle"_a = 20.0, "max_removed"_a = 0.05);
    m.def("remove_spikes", [](const Mesh2D &M, double min_angle, int marker, double max_removed) {
              SpikeReport r;
              Mesh2D out = remove_spikes(M, min_angle, marker, max_removed, &r);
              nb::list edges;                                       // in the numbering of the new mesh
              for (const auto &e : r.new_edges) edges.append(nb::make_tuple(r.vertex_map[e[0]], r.vertex_map[e[1]]));
              nb::dict rep;
              rep["triangles"]    = to_np(std::move(r.triangles));
              rep["tips"]         = to_np(std::move(r.tips));
              rep["kept_corners"] = to_np(std::move(r.kept_corners));
              rep["large_corners"] = to_np(std::move(r.large_corners));
              rep["large_areas"]  = to_np(std::move(r.large_areas));
              rep["new_edges"]    = edges;
              rep["new_markers"]  = to_np(std::move(r.new_markers));
              rep["removed_area"] = r.removed_area;
              rep["total_area"]   = r.total_area;
              rep["still_below"]  = r.still_below;
              rep["vertex_map"]   = to_np(std::move(r.vertex_map));
              return nb::make_tuple(std::move(out), rep);
          }, "mesh"_a, "min_angle"_a = 20.0, "marker"_a = 0, "max_removed"_a = 0.05);

    // Uniform red refinement of the whole mesh (a copy, as above), and the
    // parallelogram defect of the interior edges.
    m.def("refine_uniform", [](const Mesh2D &src, int levels, int max_points) {
              Mesh2D out = src;
              int n = refine_uniform(out, levels, max_points);
              return nb::make_tuple(std::move(out), n);
          }, "mesh"_a, "levels"_a = 1, "max_points"_a = 10000000);

    // Red refinement with a smooth grading inside the coarse triangles.
    m.def("refine_graded", [](const Mesh2D &src, int levels, bool blend, std::vector<int> corners,
                              std::vector<double> powers, int max_points) {
              Mesh2D out = src;
              GradedOptions o;
              o.levels = levels; o.blend = blend; o.corners = std::move(corners); o.powers = std::move(powers);
              o.max_points = max_points;
              GradedReport r;
              refine_graded(out, o, &r);
              nb::dict rep;
              rep["added"]        = r.added;
              rep["jump_before"]  = r.jump_before;
              rep["jump_after"]   = r.jump_after;
              rep["weight_ratio"] = r.weight_ratio;
              rep["angle_before"] = r.angle_before;
              rep["angle_after"]  = r.angle_after;
              rep["split_first"]  = r.split_first;
              return nb::make_tuple(std::move(out), rep);
          }, "mesh"_a, "levels"_a = 1, "blend"_a = true, "corners"_a = std::vector<int>(),
             "powers"_a = std::vector<double>(), "max_points"_a = 10000000);

    nb::class_<ParallelogramDefect>(m, "ParallelogramDefect")
        .def_prop_ro("edges", [](nb::object self) {
                 const ParallelogramDefect &d = nb::cast<const ParallelogramDefect &>(self);
                 return ArrI2(reinterpret_cast<const int *>(d.edges.data()), {d.edges.size(), 2}, self);
             })
        .def_prop_ro("triangles", [](nb::object self) {
                 const ParallelogramDefect &d = nb::cast<const ParallelogramDefect &>(self);
                 return ArrI2(reinterpret_cast<const int *>(d.triangles.data()), {d.triangles.size(), 2}, self);
             })
        .def_prop_ro("defect", [](nb::object self) {
                 const ParallelogramDefect &d = nb::cast<const ParallelogramDefect &>(self);
                 return nb::ndarray<nb::numpy, const double, nb::shape<-1>, nb::c_contig>(d.defect.data(), {d.defect.size()}, self);
             })
        .def_prop_ro("relative", [](nb::object self) {
                 const ParallelogramDefect &d = nb::cast<const ParallelogramDefect &>(self);
                 return nb::ndarray<nb::numpy, const double, nb::shape<-1>, nb::c_contig>(d.relative.data(), {d.relative.size()}, self);
             });
    m.def("parallelogram_defect", &parallelogram_defect, "mesh"_a);
    m.def("exceptional_area", &exceptional_area, "mesh"_a, "defect"_a, "tol"_a);

    m.def("triangulate", [](const Domain &d, double min_angle, double max_edge, double max_area,
                            int smooth_passes, int max_points, bool check, bool interior_vertex,
                            bool exempt_corners) {
              MeshOptions o;
              o.min_angle = min_angle; o.max_edge = max_edge; o.max_area = max_area;
              o.smooth_passes = smooth_passes; o.max_points = max_points; o.check = check;
              o.interior_vertex = interior_vertex; o.exempt_corners = exempt_corners;
              MeshReport r;
              Mesh2D mesh = triangulate(d, o, &r);
              nb::dict rep;
              rep["input_vertices"]  = r.input_vertices;
              rep["boundary_splits"] = r.boundary_splits;
              rep["refine_inserts"]  = r.refine_inserts;
              rep["smoothed"]        = r.smoothed;
              rep["min_angle"]       = r.min_angle;
              rep["min_quality"]     = r.min_quality;
              rep["max_area"]        = r.max_area;
              rep["total_area"]      = r.total_area;
              rep["corner_flips"]    = r.corner_flips;
              rep["corner_splits"]   = r.corner_splits;
              rep["corner_centres"]  = r.corner_centres;
              rep["boundary_only"]   = r.boundary_only;
              rep["two_boundary_edges"] = r.two_boundary_edges;
              if (exempt_corners) { rep["sharp_corners"] = r.sharp_corners; rep["exempt_triangles"] = r.exempt_triangles; }
              return nb::make_tuple(std::move(mesh), rep);
          }, "domain"_a, "min_angle"_a = 20.0, "max_edge"_a = 0.0, "max_area"_a = 0.0,
             "smooth_passes"_a = 0, "max_points"_a = 500000, "check"_a = false,
             "interior_vertex"_a = false, "exempt_corners"_a = false);

    // ---- boundary conditions ------------------------------------------------
    nb::class_<BoundaryCondition>(m, "BoundaryCondition")
        .def_static("free", &BoundaryCondition::free)
        .def_static("dirichlet", &BoundaryCondition::dirichlet)
        .def_static("neumann", &BoundaryCondition::neumann)
        .def_static("clamped", &BoundaryCondition::clamped)
        .def_static("robin", &BoundaryCondition::robin, "alpha"_a, "beta"_a)
        .def_static("derivative", &BoundaryCondition::derivative, "m"_a)
        .def_static("even", &BoundaryCondition::even, "degree"_a, "u^(m) = 0 for the odd m below the degree: the even reflection of a spline.")
        .def_static("odd", &BoundaryCondition::odd, "degree"_a, "u^(m) = 0 for the even m below the degree: the odd reflection of a spline.")
        .def_static("custom", [](std::vector<std::vector<std::pair<int, double>>> f) { return BoundaryCondition::custom(std::move(f)); }, "functionals"_a)
        .def_static("from_name", &BoundaryCondition::from_name, "name"_a)
        .def_prop_ro("name", [](const BoundaryCondition &b) { return b.name; })
        .def_prop_ro("count", &BoundaryCondition::count)
        .def_prop_ro("max_order", &BoundaryCondition::max_order)
        .def_prop_ro("functionals", [](const BoundaryCondition &b) { return b.functionals; });

    nb::class_<BCSpec>(m, "BCSpec")
        .def(nb::init<>())
        .def(nb::init<BoundaryCondition, BoundaryCondition>(), "left"_a, "right"_a)
        .def_static("periodic", &BCSpec::make_periodic)
        .def_static("from_name", &BCSpec::from_name, "name"_a)
        .def_prop_ro("is_periodic", [](const BCSpec &s) { return s.periodic; })
        .def_prop_ro("left", [](const BCSpec &s) { return s.left; })
        .def_prop_ro("right", [](const BCSpec &s) { return s.right; })
        .def("describe", &BCSpec::describe);

    // ---- spaces ---------------------------------------------------------------
    nb::class_<FunctionSpace>(m, "FunctionSpace")
        .def_prop_ro("dim", &FunctionSpace::dim)
        .def_prop_ro("degree", &FunctionSpace::degree)
        .def_prop_ro("uband", &FunctionSpace::uband)
        .def_prop_ro("nelem", &FunctionSpace::nelem)
        .def_prop_ro("raw_dim", &FunctionSpace::raw_dim)
        .def_prop_ro("nloc_max", &FunctionSpace::nloc_max)
        .def_prop_ro("mesh", &FunctionSpace::mesh, nb::rv_policy::reference_internal)
        .def_prop_ro("bc", &FunctionSpace::bc, nb::rv_policy::reference_internal)
        .def_prop_ro("n_constraints", &FunctionSpace::n_constraints)
        .def("dof_coordinates", [](const FunctionSpace &V) { return to_np(V.dof_coordinates()); })
        .def("element_dofs", [](const FunctionSpace &V, int e) { return to_np(V.element_dofs(e)); }, "e"_a)
        .def("lift", [](const FunctionSpace &V, DArr g) { return to_np(V.lift(to_vec(g))); }, "g"_a)
        .def("prolongate", [](const FunctionSpace &V, DArr c) { return to_np(V.constraints().prolongate(to_vec(c))); }, "coeffs"_a)
        .def("restrict", [](const FunctionSpace &V, DArr r) { return to_np(V.constraints().restrict_vector(to_vec(r))); }, "raw"_a)
        .def("evaluate", &evaluate, "coeffs"_a, "x"_a, "k"_a = 0)
        .def("at_quad", &at_quad, "cache"_a, "coeffs"_a, "k"_a = 0)
        .def("basis_at", &basis_at, "x"_a, "k"_a = 0);

    nb::class_<SplineSpace, FunctionSpace>(m, "SplineSpace")
        .def(nb::init<const Mesh1D &, int, const BCSpec &, int, const std::map<int, int> &>(),
             "mesh"_a, "degree"_a, "bc"_a = BCSpec::free(), "continuity"_a = -1, "continuity_at"_a = std::map<int, int>{})
        .def("greville", [](const SplineSpace &V) { return to_np(V.greville()); })
        .def("knots", [](const SplineSpace &V) { return to_np(V.knots().knots()); });

    nb::class_<LagrangeSpace, FunctionSpace>(m, "LagrangeSpace")
        .def(nb::init<const Mesh1D &, int, const BCSpec &, bool>(), "mesh"_a, "degree"_a, "bc"_a = BCSpec::free(), "equispaced"_a = true)
        .def_prop_ro("equispaced", &LagrangeSpace::equispaced)
        .def("nodes", [](const LagrangeSpace &V) { return to_np(V.nodes()); });

    // ---- quadrature cache -------------------------------------------------------
    nb::enum_<DGSpace::Basis>(m, "DGBasis")
        .value("Legendre", DGSpace::Basis::Legendre).value("Lobatto", DGSpace::Basis::Lobatto);

    nb::class_<DGSpace, FunctionSpace>(m, "DGSpace")
        .def(nb::init<const Mesh1D &, int, bool, DGSpace::Basis>(), "mesh"_a, "degree"_a, "periodic"_a = false,
             "basis"_a = DGSpace::Basis::Legendre)
        .def_prop_ro("basis", &DGSpace::basis)
        .def("reference_points", [](const DGSpace &V) { return to_np(V.reference_points()); })
        .def("interpolate_values", [](const DGSpace &V, DArr v) { return to_np(V.interpolate_values(to_vec(v))); }, "values"_a);

    nb::class_<FacetCache>(m, "FacetCache")
        .def(nb::init<const FunctionSpace &, int>(), "space"_a, "nder"_a, nb::call_guard<GilRelease>())
        .def_prop_ro("nf", &FacetCache::nf)
        .def_prop_ro("nder", &FacetCache::nder)
        .def("points", [](const FacetCache &F, int s) {
                 std::vector<double> x(F.nf());
                 for (int f = 0; f < F.nf(); ++f) x[f] = F.x(f, s);
                 return to_np(std::move(x));
             }, "side"_a = 0)
        .def("elements", [](const FacetCache &F, int s) {
                 std::vector<int> e(F.nf());
                 for (int f = 0; f < F.nf(); ++f) e[f] = F.element(f, s);
                 return to_np(std::move(e));
             }, "side"_a);

    // the cache reads its space, so it keeps it alive (keep_alive); dynamic_attr lets the Python side
    // record which space made it (Q._space) without a module-level table that would pin both forever
    nb::class_<QuadratureCache>(m, "QuadratureCache", nb::dynamic_attr())
        .def(nb::init<const FunctionSpace &, int, int, bool>(), "space"_a, "npts"_a, "nder"_a, "lobatto"_a = false,
             nb::call_guard<GilRelease>(), nb::keep_alive<1, 2>())
        .def_prop_ro("lobatto", &QuadratureCache::lobatto)
        .def_prop_ro("nelem", &QuadratureCache::nelem)
        .def_prop_ro("nq", &QuadratureCache::nq)
        .def_prop_ro("nder", &QuadratureCache::nder)
        .def("nodes", [](const QuadratureCache &Q) { return to_np(Q.nodes()); })
        .def("weights", [](const QuadratureCache &Q) { return to_np(Q.weights()); });

    // ---- assembled matrix + kernels ------------------------------------------------
    nb::class_<AssembledMatrix>(m, "AssembledMatrix")
        .def(nb::init<int, int>(), "n"_a, "uband"_a)
        .def_prop_ro("n", [](const AssembledMatrix &K) { return K.n; })
        .def_prop_ro("uband", [](const AssembledMatrix &K) { return K.p; })
        .def_prop_rw("symmetric", [](const AssembledMatrix &K) { return K.symmetric; }, [](AssembledMatrix &K, bool s) { K.symmetric = s; })
        .def("clear", &AssembledMatrix::clear)
        .def("add_entry", [](AssembledMatrix &K, int i, int j, double v) { K.add(i, j, v); }, "i"_a, "j"_a, "v"_a)
        .def("add_entries", [](AssembledMatrix &K, IArr i, IArr j, DArr v) {
                 const std::size_t m = v.shape(0);
                 if (i.shape(0) != m || j.shape(0) != m) throw std::invalid_argument("add_entries: i, j and v must have the same length");
                 for (std::size_t t = 0; t < m; ++t)
                 {
                     if (i.data()[t] < 0 || i.data()[t] >= K.n || j.data()[t] < 0 || j.data()[t] >= K.n) throw std::out_of_range("add_entries: index out of range");
                     K.add(i.data()[t], j.data()[t], v.data()[t]);
                 }
             }, "i"_a, "j"_a, "v"_a, "Add the triplets (i, j, v); entries outside the band become periodic corners.")
        .def("to_coo", &to_coo)
        .def("matvec",
             [](const AssembledMatrix &K, DArr x)
             {
                 if (static_cast<int>(x.shape(0)) != K.n)
                     throw std::invalid_argument("matvec: expected a vector of length " + std::to_string(K.n) +
                                                 ", got " + std::to_string(x.shape(0)));
                 // write straight into the NumPy buffer: no vector, no second copy
                 double *out = new double[static_cast<std::size_t>(K.n) > 0 ? K.n : 1];
                 nb::capsule owner(out, [](void *q) noexcept { delete[] static_cast<double *>(q); });
                 if (K.n > 0) { GilRelease release; K.apply(x.data(), out); }
                 return Vec(out, {static_cast<std::size_t>(K.n)}, owner);
             },
             "x"_a, "y = K x straight off the banded store, O(n(2p+1)); no sparse conversion.")
        .def("matvec_into",
             [](const AssembledMatrix &K, DArr x, nb::ndarray<double, nb::shape<-1>, nb::c_contig> y)
             {
                 if (static_cast<int>(x.shape(0)) != K.n || static_cast<int>(y.shape(0)) != K.n)
                     throw std::invalid_argument("matvec(x, out): x and out must both have length " + std::to_string(K.n));
                 const double *xb = x.data(), *xe = xb + K.n;
                 const double *yb = y.data(), *ye = yb + K.n;
                 if (K.n > 0 && xb < ye && yb < xe)      // the kernel reads x[i +- p] after writing y[i]
                     throw std::invalid_argument("matvec(x, out): out must not overlap x");
                 if (K.n > 0) { GilRelease release; K.apply(x.data(), y.data()); }
             },
             "x"_a, "out"_a, "out[:] = K x, no allocation.")
        .def("inner",
             [](const AssembledMatrix &K, DArr x, DArr y)
             {
                 if (static_cast<int>(x.shape(0)) != K.n || static_cast<int>(y.shape(0)) != K.n)
                     throw std::invalid_argument("inner(x, y): x and y must both have length " + std::to_string(K.n));
                 if (K.n == 0) return 0.0;
                 GilRelease release;
                 return K.inner(x.data(), y.data());
             },
             "x"_a, "y"_a, "y^T K x without forming K x; an ordered sum, the same bits for any thread count.")
        .def("combine", [](const AssembledMatrix &A, const AssembledMatrix &B, double alpha, double beta)
             { return combine(A, B, alpha, beta); }, "B"_a, "alpha"_a, "beta"_a, "alpha*self + beta*B.",
             nb::call_guard<GilRelease>())
        .def("scaled", [](const AssembledMatrix &A, double a) { return scaled(A, a); }, "a"_a, "a*self.")
        .def("transposed", [](const AssembledMatrix &A) { return transposed(A); }, "self^T.")
        .def("multiply", [](const AssembledMatrix &A, const AssembledMatrix &B) { return multiply(A, B); },
             "B"_a, "self @ B, half-bandwidth p_self + p_B.", nb::call_guard<GilRelease>())
        .def("axpy", [](AssembledMatrix &A, const AssembledMatrix &B, double beta) { axpy(A, B, beta); },
             "B"_a, "beta"_a, "self += beta*B in place; requires self.uband >= B.uband.")
        .def("copy", [](const AssembledMatrix &A) { return scaled(A, 1.0); }, "An independent copy.")
        .def("add_matrix", [](AssembledMatrix &K, const QuadratureCache &Q, int a, int b, nb::handle c)
             { Coefficient cc = make_coeff(c); GilRelease release; assemble_matrix(Q, a, b, cc, K); },
             "cache"_a, "a"_a, "b"_a, "coeff"_a)
        .def("add_block", [](AssembledMatrix &K, const ProductSpace &P, int I, int J, const QuadratureCache &QI, const QuadratureCache &QJ, int a, int b, nb::handle c)
             { Coefficient cc = make_coeff(c); GilRelease release; assemble_matrix(P, I, J, QI, QJ, a, b, cc, K); },
             "product"_a, "I"_a, "J"_a, "cache_I"_a, "cache_J"_a, "a"_a, "b"_a, "coeff"_a)
        .def("add_coo", [](AssembledMatrix &K, const ProductSpace &P, int I, int J, IArr r, IArr c, DArr v)
             {
                 std::size_t m = r.shape(0);
                 if (c.shape(0) != m || v.shape(0) != m) throw std::invalid_argument("add_coo: rows, cols and vals differ in length");
                 const int *rp = r.data(), *cp = c.data(); const double *vp = v.data();
                 for (std::size_t k = 0; k < m; ++k) K.add(P.global(I, rp[k]), P.global(J, cp[k]), vp[k]);
             },
             "product"_a, "I"_a, "J"_a, "rows"_a, "cols"_a, "vals"_a,
             "Scatter block (I, J), given as field-local triplets, through the product numbering.")
        .def("norm1", [](const AssembledMatrix &K) {
                 if (K.n == 0) return 1.0;
                 std::vector<double> col(static_cast<std::size_t>(K.n), 0.0);
                 bool any = false;
                 for (int i = 0; i < K.n; ++i)
                     for (int off = -K.p; off <= K.p; ++off)
                     {
                         const int j = i + off;
                         if (j < 0 || j >= K.n) continue;
                         const double v = K.band[static_cast<std::size_t>(i) * K.w + (off + K.p)];
                         if (v != 0.0) { col[static_cast<std::size_t>(j)] += std::abs(v); any = true; }
                     }
                 for (std::size_t q = 0; q < K.ov.size(); ++q) { col[static_cast<std::size_t>(K.oj[q])] += std::abs(K.ov[q]); any = true; }
                 if (!any) return 1.0;
                 return *std::max_element(col.begin(), col.end()); },
             "max_j sum_i |a_ij|, the largest column sum (1 for a zero matrix).")
        .def("add_csr_block", [](AssembledMatrix &K, const ProductSpace &P, int I, int J, const CSRMatrix &B, double alpha)
             {
                 GilRelease release;
                 for (int i = 0; i < B.nrows(); ++i)
                 {
                     const int gi = P.global(I, i);
                     for (int q = B.indptr()[i]; q < B.indptr()[i + 1]; ++q) K.add(gi, P.global(J, B.indices()[q]), alpha * B.data[q]);
                 }
             },
             "product"_a, "I"_a, "J"_a, "B"_a, "alpha"_a = 1.0,
             "Block (I, J) += alpha B for a CSRMatrix B (field-local rows and columns), through the product numbering.")
        .def("add_scaled_block", [](AssembledMatrix &K, const ProductSpace &P, int I, int J, const AssembledMatrix &B, double alpha)
             {
                 GilRelease release;
                 for (int i = 0; i < B.n; ++i)
                 {
                     const int gi = P.global(I, i);
                     const double *row = &B.band[static_cast<std::size_t>(i) * B.w];
                     for (int off = -B.p; off <= B.p; ++off)
                     {
                         const int j = i + off;
                         if (j < 0 || j >= B.n || row[off + B.p] == 0.0) continue;
                         K.add(gi, P.global(J, j), alpha * row[off + B.p]);
                     }
                 }
                 for (std::size_t k = 0; k < B.ov.size(); ++k) K.add(P.global(I, B.oi[k]), P.global(J, B.oj[k]), alpha * B.ov[k]);
             },
             "product"_a, "I"_a, "J"_a, "block"_a, "alpha"_a = 1.0,
             "Scatter a whole field matrix, times alpha, into block (I, J) through the product numbering.");
    m.def("krylov_solve",
          [](nb::handle A, nb::handle M, DArr b, DArr x0, bool lgmres, int restart, int max_iter, double tol, int k_aug)
          {
              std::size_t n = b.shape(0);
              if (x0.shape(0) != n) throw std::invalid_argument("krylov: x0 and b differ in length");
              // held by the lambdas below; A and M stay alive through the Python call frame
              KOp Aop = as_operator(A, n), Mop = as_precon(M, n);
              std::vector<double> x = to_vec(x0), bv = to_vec(b);
              krylov::Result r = krylov::solve(Aop, Mop, x, bv, lgmres ? krylov::Method::LGMRES : krylov::Method::GMRES,
                                               restart, max_iter, tol, k_aug);
              return nb::make_tuple(to_np(std::move(x)), r.converged, r.iterations, r.residual, r.precond_residual);
          },
          "A"_a, "M"_a.none(), "b"_a, "x0"_a, "lgmres"_a, "restart"_a, "max_iter"_a, "tol"_a, "k_aug"_a,
          "Preconditioned GMRES / LGMRES from the vendored csnewton, A an AssembledMatrix or callable, "
          "M None, a LinearSolver or a callable.  Returns (x, converged, iterations, residual, precond_residual).");
    m.def("cg_solve",
          [](nb::handle A, nb::handle M, DArr b, DArr x0, int max_iter, double tol)
          {
              std::size_t n = b.shape(0);
              if (x0.shape(0) != n) throw std::invalid_argument("cg: x0 and b differ in length");
              KOp Aop = as_operator(A, n);
              std::vector<double> x = to_vec(x0), bv = to_vec(b);
              // None and the Jacobi preconditioner take the fused path of krylov::cg_jacobi, which
              // never forms z = M^{-1} r; everything else goes through the generic callable.
              const double *inv = nullptr;
              bool jacobi = M.is_none();
              if (!jacobi && nb::isinstance<SparsePreconditioner>(M))
              {
                  const SparsePreconditioner *P = nb::cast<const SparsePreconditioner *>(M);
                  if (static_cast<std::size_t>(P->size()) != n) throw std::invalid_argument("krylov: preconditioner and right-hand side differ in size");
                  if (auto *J = dynamic_cast<const JacobiPreconditioner *>(P)) { inv = J->inverse_diagonal().data(); jacobi = true; }
              }
              KOp Mop = jacobi ? krylov::identity() : as_precon(M, n);
              krylov::CGResult r;
              {
                  // callables re-enter Python, so the GIL is kept unless both are native
                  bool native = !nb::isinstance<nb::callable>(A) && (M.is_none() || !nb::isinstance<nb::callable>(M));
                  if (native)
                  {
                      GilRelease release;
                      r = jacobi ? krylov::cg_jacobi(Aop, inv, x, bv, max_iter, tol) : krylov::cg(Aop, Mop, x, bv, max_iter, tol);
                  }
                  else if (jacobi) r = krylov::cg_jacobi(Aop, inv, x, bv, max_iter, tol);
                  else r = krylov::cg(Aop, Mop, x, bv, max_iter, tol);
              }
              return nb::make_tuple(to_np(std::move(x)), r.converged, r.iterations, r.residual, r.breakdown);
          },
          "A"_a, "M"_a.none(), "b"_a, "x0"_a, "max_iter"_a, "tol"_a,
          "Preconditioned conjugate gradients.  A an AssembledMatrix, CSRMatrix or callable; M None, a LinearSolver, "
          "a SparsePreconditioner or a callable.  Returns (x, converged, iterations, residual, breakdown).");
    // ---- explicit Runge-Kutta ------------------------------------------------------
    m.def("explicit_tableau", [](const std::string &name) {
              ExplicitTableau T = ExplicitTableau::named(name);
              return nb::make_tuple(to_np(T.A), to_np(T.b), to_np(T.c), T.order, T.name);
          }, "name"_a, "(A flattened row-major, b, c, order, canonical name) of a named explicit method.");
    nb::class_<ExplicitRK>(m, "ExplicitRK", "Explicit Runge-Kutta stepper for M u' = f(t, u) (timestep/explicit_rk.hpp).")
        .def("__init__", [](ExplicitRK *self, const std::string &name) { new (self) ExplicitRK(name); }, "method"_a)
        .def("__init__", [](ExplicitRK *self, DArr A, DArr b, DArr c, int order) {
                 ExplicitTableau T;
                 T.s = static_cast<int>(b.shape(0)); T.order = order; T.name = "tableau";
                 T.A = to_vec(A); T.b = to_vec(b); T.c = to_vec(c);
                 new (self) ExplicitRK(T);
             }, "A"_a, "b"_a, "c"_a, "order"_a = 0)
        .def_prop_ro("stages", [](const ExplicitRK &rk) { return rk.tableau().s; })
        .def_prop_ro("order", [](const ExplicitRK &rk) { return rk.tableau().order; })
        .def_prop_ro("name", [](const ExplicitRK &rk) { return rk.tableau().name; })
        .def_prop_ro("c", [](const ExplicitRK &rk) { return to_np(rk.tableau().c); }, nb::rv_policy::move)
        .def("step", [](ExplicitRK &rk, Vec u, double t, double dt, nb::callable f, nb::handle Minv) {
                 const std::size_t n = u.shape(0);
                 KOp Mop = as_precon(Minv, n);            // None: M = I; a LinearSolver in C++; or a callable
                 std::vector<double> uv(u.data(), u.data() + n), fb;
                 auto rate = [&](double tt, const std::vector<double> &U, std::vector<double> &k) {
                     nb::object r = f(tt, to_np(U));
                     DArr a = nb::cast<DArr>(r);
                     if (a.shape(0) != n) throw std::invalid_argument("ExplicitRK: f(t, U) returned the wrong length");
                     fb.assign(a.data(), a.data() + n);
                     Mop(fb, k);
                 };
                 rk.step(uv, t, dt, rate);
                 std::copy(uv.begin(), uv.end(), u.data());
             }, "u"_a, "t"_a, "dt"_a, "f"_a, "Minv"_a.none(),
             "One step in place: u <- u + dt sum b_i k_i, k_i = M^{-1} f(t + c_i dt, U_i).  Minv: None (M = I), a "
             "LinearSolver (the factored mass matrix, applied in C++) or a callable r -> M^{-1} r.")
        .def("step_relaxed",
             [](ExplicitRK &rk, Vec u, double t, double dt, nb::callable f, nb::handle Minv, nb::handle E, nb::handle eta,
                nb::handle deta, const std::string &solver, double tol, int maxiter, bool conserved, const std::string &reference,
                double floor, double atol) {
                 const std::size_t n = u.shape(0);
                 KOp Mop = as_precon(Minv, n);
                 std::vector<double> uv(u.data(), u.data() + n), fb;
                 auto rate = [&](double tt, const std::vector<double> &U, std::vector<double> &k) {
                     nb::object r = f(tt, to_np(U));
                     DArr a = nb::cast<DArr>(r);
                     if (a.shape(0) != n) throw std::invalid_argument("ExplicitRK: f(t, U) returned the wrong length");
                     fb.assign(a.data(), a.data() + n);
                     Mop(fb, k);
                 };
                 Entropy H = make_entropy(E, eta, deta, n);
                 RelaxInfo I = rk.step_relaxed(uv, t, dt, rate, H, make_relax_options(solver, tol, maxiter, conserved, reference, floor, atol));
                 if (I.converged) std::copy(uv.begin(), uv.end(), u.data());
                 return relax_tuple(I);
             },
             "u"_a, "t"_a, "dt"_a, "f"_a, "Minv"_a.none(), "E"_a.none(), "eta"_a.none(), "deta"_a.none(), "solver"_a = "auto",
             "tol"_a = 1e-14, "maxiter"_a = 20, "conserved"_a = false, "reference"_a = "initial", "floor"_a = 64.0, "atol"_a = 0.0,
             "One relaxed step (RRK) in place: u <- u + gamma dt sum b_i k_i, gamma the root of eta(u + gamma dt d) = "
             "eta_ref + gamma dt sum b_i <eta'(U_i), k_i> (that sum taken as 0 with conserved=True).  eta_ref: with "
             "reference='initial' the running reference value (relax_reference: eta(u) at the first relaxed step, then the "
             "target of each step), with 'previous' eta(u).  The entropy: E (an "
             "AssembledMatrix, CSRMatrix or callable, symmetric: eta = 1/2 v.E v), or eta(v) with deta(v, w) = <eta'(v), w> "
             "(None: eta conserved).  solver: auto, newton, secant, brent.  floor: the rounding level of r in units of "
             "eps |eta_ref|, where the iteration stops, atol an absolute level added to it (RelaxOptions).  u is left unchanged when no gamma is found.  "
             "Returns (gamma, iterations, converged, solver used, |r(gamma)|, dt e, message, target).")
        .def_prop_rw("relax_reference", [](const ExplicitRK &rk) { return relax_reference_get(rk.relaxation()); },
                     [](ExplicitRK &rk, nb::handle v) { relax_reference_set(rk.relaxation(), v); }, nb::arg("value").none(),
                     "The running reference value of the entropy of step_relaxed (reference='initial'), None before the first "
                     "relaxed step.  Set None to take eta(u) again at the next one.");
    // ---- compiled integrands ---------------------------------------------------------
    nb::class_<Integrand>(m, "Integrand",
            "The coefficient of a form as a short program over registers, evaluated at all quadrature points in C++ "
            "(forms/integrand.hpp), in parallel, each point by one thread.")
        .def("__init__", [](Integrand *self, IArr code, int nreg, int nconst, int ninput) {
                 new (self) Integrand(std::vector<int>(code.data(), code.data() + code.shape(0)), nreg, nconst, ninput);
             }, "code"_a, "nreg"_a, "nconst"_a, "ninput"_a,
             "code: 4 ints per instruction (op, out, a, b).  Ops: 0 CONST a, 1 X, 2 Y, 3 NX (a = sign), 4 NY, 5 INPUT a, "
             "6 ADD a b, 7 MUL a b, 8 POW a consts[b], 9 SIN, 10 COS, 11 EXP, 12 LOG, 13 TANH, 14 SQRT, 15 SINH, 16 COSH, "
             "17 SECH, 18 ABS, 19 SIGN (a).  The last instruction's out register is the result.")
        .def_prop_ro("instructions", &Integrand::instructions)
        .def_prop_ro("registers", &Integrand::registers)
        .def_prop_ro("needs_coordinates", &Integrand::needs_coordinates)
        .def_prop_ro("needs_normal", &Integrand::needs_normal)
        .def("evaluate", [](const Integrand &P, std::size_t npts, nb::handle xs, nb::handle ys, nb::handle nx, nb::handle ny,
                            const std::vector<DArr> &inputs, DArr consts) {
                 auto ptr = [npts](nb::handle h, const char *what) -> const double * {
                     if (h.is_none()) return static_cast<const double *>(nullptr);
                     DArr a = nb::cast<DArr>(h);
                     if (a.shape(0) != npts) throw std::invalid_argument(std::string("Integrand.evaluate: ") + what + " has the wrong length");
                     return a.data();
                 };
                 const double *px = ptr(xs, "xs"), *py = ptr(ys, "ys"), *pnx = ptr(nx, "nx"), *pny = ptr(ny, "ny");
                 std::vector<const double *> in;
                 in.reserve(inputs.size());
                 for (const DArr &a : inputs)
                 {
                     if (a.shape(0) != npts) throw std::invalid_argument("Integrand.evaluate: an input has the wrong length");
                     in.push_back(a.data());
                 }
                 std::vector<double> cv(consts.data(), consts.data() + consts.shape(0)), out(npts);
                 {
                     GilRelease g;
                     P.evaluate(npts, px, py, pnx, pny, in, cv, out.data());
                 }
                 return to_np(std::move(out));
             }, "npts"_a, "xs"_a.none(), "ys"_a.none(), "nx"_a.none(), "ny"_a.none(), "inputs"_a, "consts"_a,
             "The coefficient at npts points: xs, ys, nx, ny arrays or None, inputs the field values, consts the constants.");
    // ---- Arnoldi (solve/eigen.hpp) ----------------------------------------------------
    m.def("arnoldi_largest", [](int n, nb::handle op, nb::handle B, int k, int ncv, double tol, int maxiter, bool symmetric, DArr v0) {
              const std::size_t nn = static_cast<std::size_t>(n);
              KOp opf = as_operator(op, nn);
              std::function<void(const std::vector<double> &, std::vector<double> &)> bf;
              if (!B.is_none()) bf = as_operator(B, nn);
              ArnoldiOptions o; o.k = k; o.ncv = ncv; o.tol = tol; o.maxiter = maxiter; o.symmetric = symmetric;
              if (v0.shape(0) != nn) throw std::invalid_argument("arnoldi_largest: v0 must have length n");
              std::vector<double> start(v0.data(), v0.data() + nn);
              ArnoldiResult R = arnoldi_largest(n, opf, bf, o, start);     // the operators may call back into Python
              return nb::make_tuple(to_np(R.values), to_np(R.vectors), to_np(R.residuals), R.restarts, R.operator_applications,
                                    R.converged, R.message);
          }, "n"_a, "op"_a, "B"_a.none(), "k"_a, "ncv"_a = 0, "tol"_a = 0.0, "maxiter"_a = 0, "symmetric"_a = false, "v0"_a,
          "The k eigenvalues of largest magnitude of the operator op (an AssembledMatrix, a CSRMatrix or a callable x -> op x) "
          "by Arnoldi with restarts and locking, in the inner product of B (None: standard).  Returns (values, vectors as one "
          "array of k columns of length n, residual estimates, restarts, operator applications, converged, message).");
    // ---- Newton's method (solve/newton.hpp) --------------------------------------------
    m.def("newton_solve", [](Vec x, nb::callable residual, nb::callable direction, double tol, double rtol, double xtol,
                             int maxiter, bool line_search, nb::handle progress) {
              const std::size_t n = x.shape(0);
              std::vector<double> xv(x.data(), x.data() + n);
              auto res = [&](const std::vector<double> &xc, std::vector<double> &r) {
                  nb::object o = residual(to_np(xc));
                  DArr a = nb::cast<DArr>(o);
                  if (a.shape(0) != n) throw std::invalid_argument("newton_solve: the residual returned the wrong length");
                  r.assign(a.data(), a.data() + n);
              };
              // direction(x, r) -> d, or raises ValueError / RuntimeError when the Jacobian cannot be
              // factored, which ends the iteration with that message
              auto dir = [&](const std::vector<double> &xc, const std::vector<double> &r, std::vector<double> &d, int &lin, std::string &msg) {
                  try
                  {
                      nb::object o = direction(to_np(xc), to_np(r));
                      if (nb::isinstance<nb::tuple>(o))
                      {
                          nb::tuple t = nb::cast<nb::tuple>(o);
                          DArr a = nb::cast<DArr>(t[0]);
                          d.assign(a.data(), a.data() + a.shape(0));
                          lin = nb::cast<int>(t[1]);
                      }
                      else
                      {
                          DArr a = nb::cast<DArr>(o);
                          d.assign(a.data(), a.data() + a.shape(0));
                          lin = 0;
                      }
                      return true;
                  }
                  catch (nb::python_error &e)
                  {
                      if (e.matches(PyExc_ValueError) || e.matches(PyExc_RuntimeError) || e.matches(PyExc_ArithmeticError))
                      {
                          msg = std::string("the Jacobian could not be factored (") + nb::cast<std::string>(nb::str(e.value())) + ")";
                          return false;
                      }
                      throw;
                  }
              };
              NewtonOptions o; o.tol = tol; o.rtol = rtol; o.xtol = xtol; o.maxiter = maxiter; o.line_search = line_search;
              std::function<void(int, double, double, int)> prog;
              if (!progress.is_none())
              {
                  nb::callable pc = nb::cast<nb::callable>(progress);
                  prog = [pc](int it, double nr, double s, int lin) { pc(it, nr, s, lin); };
              }
              NewtonReport rep = newton_solve(xv, res, dir, o, prog);
              std::copy(xv.begin(), xv.end(), x.data());
              return nb::make_tuple(rep.converged, rep.iterations, to_np(rep.residuals), to_np(rep.steps), to_np(rep.linear_iterations), rep.message);
          }, "x"_a, "residual"_a, "direction"_a, "tol"_a = 1e-10, "rtol"_a = 0.0, "xtol"_a = 0.0, "maxiter"_a = 50,
          "line_search"_a = true, "progress"_a.none() = nb::none(),
          "Newton's method on F(x) = 0, x (a contiguous float64 array) updated in place to the last accepted iterate.  "
          "residual(x) -> F(x); direction(x, r) -> d solving J(x) d = -r, or (d, linear_iterations); it may raise ValueError "
          "or RuntimeError to say the Jacobian could not be factored.  progress(it, ||F||, step, linear_iterations) is called "
          "after each iteration.  Returns (converged, iterations, residuals, steps, linear_iterations, message).");
    // ---- SSP Runge-Kutta ---------------------------------------------------------------
    nb::class_<SSPRK>(m, "SSPRK", "Explicit strong-stability-preserving Runge-Kutta stepper, Shu-Osher form with a limiter after every stage (timestep/ssp_rk.hpp).")
        .def(nb::init<int, int>(), "stages"_a, "order"_a)
        .def_prop_ro("stages", &SSPRK::stages)
        .def_prop_ro("order", &SSPRK::order)
        .def_prop_ro("cfl", &SSPRK::cfl)
        .def_prop_ro("name", &SSPRK::name)
        .def("step", [](SSPRK &rk, Vec u, double t, double dt, nb::callable rate, nb::handle limiter) {
                 const std::size_t n = u.shape(0);
                 std::vector<double> uv(u.data(), u.data() + n);
                 auto r = [&](double tt, const std::vector<double> &U, std::vector<double> &k) {
                     nb::object o = rate(tt, to_np(U));
                     DArr a = nb::cast<DArr>(o);
                     if (a.shape(0) != n) throw std::invalid_argument("SSPRK: rate(t, u) returned the wrong length");
                     k.assign(a.data(), a.data() + n);
                 };
                 if (limiter.is_none())
                     rk.step(uv, t, dt, r, [](std::vector<double> &) {});
                 else
                 {
                     nb::callable lim = nb::cast<nb::callable>(limiter);
                     rk.step(uv, t, dt, r, [&](std::vector<double> &v) {
                         nb::object o = lim(to_np(v));
                         DArr a = nb::cast<DArr>(o);
                         if (a.shape(0) != n) throw std::invalid_argument("SSPRK: the limiter returned the wrong length");
                         v.assign(a.data(), a.data() + n);
                     });
                 }
                 std::copy(uv.begin(), uv.end(), u.data());
             }, "u"_a, "t"_a, "dt"_a, "rate"_a, "limiter"_a.none() = nb::none(),
             "One step in place.  rate(t, u) -> M^{-1} f(t, u); limiter(u) -> u, applied to every stage value, or None.")
        .def_prop_ro("weights", [](const SSPRK &rk) { return to_np(rk.weights()); }, nb::rv_policy::move,
                     "The Butcher weights b, in the order the stages are evaluated.")
        .def("step_relaxed",
             [](SSPRK &rk, Vec u, double t, double dt, nb::callable rate, nb::handle E, nb::handle eta, nb::handle deta,
                const std::string &solver, double tol, int maxiter, bool conserved, const std::string &reference, double floor,
                double atol) {
                 const std::size_t n = u.shape(0);
                 std::vector<double> uv(u.data(), u.data() + n);
                 auto r = [&](double tt, const std::vector<double> &U, std::vector<double> &k) {
                     nb::object o = rate(tt, to_np(U));
                     DArr a = nb::cast<DArr>(o);
                     if (a.shape(0) != n) throw std::invalid_argument("SSPRK: rate(t, u) returned the wrong length");
                     k.assign(a.data(), a.data() + n);
                 };
                 Entropy H = make_entropy(E, eta, deta, n);
                 RelaxInfo I = rk.step_relaxed(uv, t, dt, r, H, make_relax_options(solver, tol, maxiter, conserved, reference, floor, atol));
                 if (I.converged) std::copy(uv.begin(), uv.end(), u.data());
                 return relax_tuple(I);
             },
             "u"_a, "t"_a, "dt"_a, "rate"_a, "E"_a.none(), "eta"_a.none(), "deta"_a.none(), "solver"_a = "auto", "tol"_a = 1e-14,
             "maxiter"_a = 20, "conserved"_a = false, "reference"_a = "initial", "floor"_a = 64.0, "atol"_a = 0.0,
             "One relaxed step (RRK) in place, no limiter; the entropy and options as in ExplicitRK.step_relaxed.  "
             "Returns (gamma, iterations, converged, solver used, |r(gamma)|, dt e, message, target).")
        .def_prop_rw("relax_reference", [](const SSPRK &rk) { return relax_reference_get(rk.relaxation()); },
                     [](SSPRK &rk, nb::handle v) { relax_reference_set(rk.relaxation(), v); }, nb::arg("value").none(),
                     "The running reference value of the entropy, as in ExplicitRK.relax_reference.");
    // ---- implicit Runge-Kutta ------------------------------------------------------
    m.def("implicit_tableau", [](const std::string &name, int stages) {
              ImplicitTableau T = ImplicitTableau::named(name, stages);
              return nb::make_tuple(to_np(T.A), to_np(T.b), to_np(T.c), T.order, T.name);
          }, "name"_a, "stages"_a, "(A flattened row-major, b, c, order, canonical name) of gauss or radau with s stages.");
    nb::class_<ImplicitRK>(m, "ImplicitRK",
            "Implicit Runge-Kutta stepper for M u' = f(t, u): the stage iteration (simplified or classical Newton on "
            "R_i = M K_i - f(t_i, U_i), stages stacked) in C++ (timestep/implicit_rk.hpp).")
        .def("__init__", [](ImplicitRK *self, const std::string &method, int stages, double tol, double rtol, double xtol,
                            int maxiter, bool line_search) {
                 ImplicitRKOptions o; o.tol = tol; o.rtol = rtol; o.xtol = xtol; o.maxiter = maxiter; o.line_search = line_search;
                 new (self) ImplicitRK(method, stages, o);
             }, "method"_a, "stages"_a = 2, "tol"_a = 1e-12, "rtol"_a = 0.0, "xtol"_a = 1e-12, "maxiter"_a = 20, "line_search"_a = false)
        .def("__init__", [](ImplicitRK *self, DArr A, DArr b, DArr c, double tol, double rtol, double xtol, int maxiter,
                            bool line_search, int order, const std::string &name) {
                 ImplicitTableau T;
                 T.s = static_cast<int>(b.shape(0)); T.order = order; T.name = name;
                 T.A = to_vec(A); T.b = to_vec(b); T.c = to_vec(c);
                 ImplicitRKOptions o; o.tol = tol; o.rtol = rtol; o.xtol = xtol; o.maxiter = maxiter; o.line_search = line_search;
                 new (self) ImplicitRK(T, o);
             }, "A"_a, "b"_a, "c"_a, "tol"_a = 1e-12, "rtol"_a = 0.0, "xtol"_a = 1e-12, "maxiter"_a = 20, "line_search"_a = false,
             "order"_a = 0, "name"_a = "custom")
        .def_prop_ro("stages_count", [](const ImplicitRK &rk) { return rk.tableau().s; })
        .def_prop_ro("order", [](const ImplicitRK &rk) { return rk.tableau().order; })
        .def_prop_ro("name", [](const ImplicitRK &rk) { return rk.tableau().name; })
        .def_prop_ro("A", [](const ImplicitRK &rk) { return to_np(rk.tableau().A); }, nb::rv_policy::move)
        .def_prop_ro("b", [](const ImplicitRK &rk) { return to_np(rk.tableau().b); }, nb::rv_policy::move)
        .def_prop_ro("c", [](const ImplicitRK &rk) { return to_np(rk.tableau().c); }, nb::rv_policy::move)
        .def_prop_ro("stages", [](const ImplicitRK &rk) { return to_np(rk.stages()); }, nb::rv_policy::move,
                     "The stages of the last converged step, stacked [K_1; ...; K_s] (empty before the first).")
        .def("set_stages", [](ImplicitRK &rk, DArr K) { rk.set_stages(to_vec(K)); }, "K"_a)
        .def("forget_stages", &ImplicitRK::forget_stages)
        .def_prop_rw("tol", [](const ImplicitRK &rk) { return rk.options().tol; }, [](ImplicitRK &rk, double v) { rk.options().tol = v; })
        .def_prop_rw("rtol", [](const ImplicitRK &rk) { return rk.options().rtol; }, [](ImplicitRK &rk, double v) { rk.options().rtol = v; })
        .def_prop_rw("xtol", [](const ImplicitRK &rk) { return rk.options().xtol; }, [](ImplicitRK &rk, double v) { rk.options().xtol = v; })
        .def_prop_rw("maxiter", [](const ImplicitRK &rk) { return rk.options().maxiter; }, [](ImplicitRK &rk, int v) { rk.options().maxiter = v; })
        .def_prop_rw("line_search", [](const ImplicitRK &rk) { return rk.options().line_search; }, [](ImplicitRK &rk, bool v) { rk.options().line_search = v; })
        .def("stage_values", [](const ImplicitRK &rk, DArr u, double dt, DArr K) {
                 std::vector<double> U;
                 rk.stage_values(to_vec(u), dt, to_vec(K), U);
                 return to_np(std::move(U)); }, "u"_a, "dt"_a, "K"_a, "U_i = u + dt sum_j a_ij K_j, stacked.")
        .def("step", [](ImplicitRK &rk, Vec u, double t, double dt, nb::callable f, nb::handle M, nb::callable solve, nb::handle k0) {
                 const std::size_t n = u.shape(0);
                 KOp Mop = as_operator(M, n);             // an AssembledMatrix, a CSRMatrix or a callable K -> M K
                 std::vector<double> uv(u.data(), u.data() + n);
                 auto residual = [&](double tt, const std::vector<double> &U, std::vector<double> &out) {
                     nb::object r = f(tt, to_np(U));
                     DArr a = nb::cast<DArr>(r);
                     if (a.shape(0) != n) throw std::invalid_argument("ImplicitRK: f(t, U) returned the wrong length");
                     out.assign(a.data(), a.data() + n);
                 };
                 auto stage_solve = [&](const std::vector<double> &K, const std::vector<double> &r, std::vector<double> &d) {
                     nb::object x = solve(to_np(K), to_np(r));
                     DArr a = nb::cast<DArr>(x);
                     d.assign(a.data(), a.data() + a.shape(0));
                 };
                 std::vector<double> K0;
                 if (!k0.is_none()) K0 = to_vec(nb::cast<DArr>(k0));
                 NewtonReport rep = rk.step(uv, t, dt, residual, Mop, stage_solve, K0);
                 if (rep.converged) std::copy(uv.begin(), uv.end(), u.data());
                 return nb::make_tuple(rep.converged, rep.iterations, to_np(rep.residuals), to_np(rep.steps), rep.message);
             }, "u"_a, "t"_a, "dt"_a, "f"_a, "M"_a, "solve"_a, "k0"_a.none() = nb::none(),
             "One step in place when Newton converges (u is left alone otherwise).  f(t, U) -> array; M an AssembledMatrix, "
             "a CSRMatrix or a callable K -> M K; solve(K, r) -> array, the approximate inverse of the stage Jacobian at the "
             "stages K applied to r; k0 the first iterate for the stages (default: the last step's, or zero).  Returns "
             "(converged, iterations, residuals, steps, message).")
        .def("step_relaxed",
             [](ImplicitRK &rk, Vec u, double t, double dt, nb::callable f, nb::handle M, nb::callable solve, nb::handle k0,
                nb::handle E, nb::handle eta, nb::handle deta, const std::string &solver, double tol, int maxiter, bool conserved,
                const std::string &reference, double floor, double atol) {
                 const std::size_t n = u.shape(0);
                 KOp Mop = as_operator(M, n);
                 std::vector<double> uv(u.data(), u.data() + n);
                 auto residual = [&](double tt, const std::vector<double> &U, std::vector<double> &out) {
                     nb::object r = f(tt, to_np(U));
                     DArr a = nb::cast<DArr>(r);
                     if (a.shape(0) != n) throw std::invalid_argument("ImplicitRK: f(t, U) returned the wrong length");
                     out.assign(a.data(), a.data() + n);
                 };
                 auto stage_solve = [&](const std::vector<double> &K, const std::vector<double> &r, std::vector<double> &d) {
                     nb::object x = solve(to_np(K), to_np(r));
                     DArr a = nb::cast<DArr>(x);
                     d.assign(a.data(), a.data() + a.shape(0));
                 };
                 std::vector<double> K0;
                 if (!k0.is_none()) K0 = to_vec(nb::cast<DArr>(k0));
                 Entropy H = make_entropy(E, eta, deta, n);
                 RelaxInfo I;
                 NewtonReport rep = rk.step_relaxed(uv, t, dt, residual, Mop, stage_solve, H,
                                                    make_relax_options(solver, tol, maxiter, conserved, reference, floor, atol), I, K0);
                 if (rep.converged && I.converged) std::copy(uv.begin(), uv.end(), u.data());
                 return nb::make_tuple(rep.converged, rep.iterations, to_np(rep.residuals), to_np(rep.steps), rep.message,
                                       relax_tuple(I));
             },
             "u"_a, "t"_a, "dt"_a, "f"_a, "M"_a, "solve"_a, "k0"_a.none() = nb::none(), "E"_a.none() = nb::none(),
             "eta"_a.none() = nb::none(), "deta"_a.none() = nb::none(), "solver"_a = "auto", "tol"_a = 1e-14, "maxiter"_a = 20,
             "conserved"_a = false, "reference"_a = "initial", "floor"_a = 64.0, "atol"_a = 0.0,
             "step() followed by the relaxation (RRK) of the converged stages: u <- u + gamma dt sum b_i K_i.  u is changed "
             "only when Newton converges and gamma is found.  Returns the tuple of step() with the relaxation tuple "
             "(gamma, iterations, converged, solver used, |r(gamma)|, dt e, message, target) appended.")
        .def_prop_rw("relax_reference", [](const ImplicitRK &rk) { return relax_reference_get(rk.relaxation()); },
                     [](ImplicitRK &rk, nb::handle v) { relax_reference_set(rk.relaxation(), v); }, nb::arg("value").none(),
                     "The running reference value of the entropy, as in ExplicitRK.relax_reference.");
    m.def("csnewton",
          [](nb::callable F, nb::handle M, DArr x0, int max_newton, double tol, double h, int restart,
             int gmres_max_iter, double gmres_tol, bool lgmres, int k_aug)
          {
              std::size_t n = x0.shape(0);
              auto Fgen = [F, n](const auto &z) {
                  using T = typename std::decay_t<decltype(z)>::value_type;
                  nb::object r = F(to_np(z));
                  if constexpr (std::is_same_v<T, double>)
                  {
                      DArr a = nb::cast<DArr>(r);
                      if (a.shape(0) != n) throw std::invalid_argument("csnewton: F returned the wrong length");
                      return std::vector<double>(a.data(), a.data() + n);
                  }
                  else
                  {
                      CArr a = nb::cast<CArr>(r);
                      if (a.shape(0) != n) throw std::invalid_argument("csnewton: F returned the wrong length");
                      return std::vector<std::complex<double>>(a.data(), a.data() + n);
                  }
              };
              KOp Mop = as_precon(M, n);
              std::vector<double> x = to_vec(x0);
              krylov::SerialBelowThreshold serial(n);
              csnewton::NewtonResult r = csnewton::csnewton(Fgen, Mop, x, max_newton, tol, h, restart,
                                                            gmres_max_iter, gmres_tol, lgmres, k_aug);
              return nb::make_tuple(to_np(std::move(x)), r.converged, r.newton_iters, r.gmres_iters, r.residual);
          },
          "F"_a, "M"_a.none(), "x0"_a, "max_newton"_a, "tol"_a, "h"_a, "restart"_a, "gmres_max_iter"_a,
          "gmres_tol"_a, "lgmres"_a, "k_aug"_a,
          "The vendored complex-step Newton-Krylov solver on a Python F that accepts real and complex arrays.");
    m.def("assemble_rect", [](const QuadratureCache &QT, const QuadratureCache &QS, int a, int b, nb::handle c)
          {
              std::vector<int> rows, cols; std::vector<double> vals;
              Coefficient cc = make_coeff(c);
              { GilRelease release; assemble_rect(QT, QS, a, b, cc, rows, cols, vals); }
              return nb::make_tuple(to_np(std::move(rows)), to_np(std::move(cols)), to_np(std::move(vals)));
          },
          "test_cache"_a, "trial_cache"_a, "a"_a, "b"_a, "coeff"_a,
          "Triplets of integral c (D^a T_i)(D^b S_j), test cache rows, trial cache columns, same mesh.");

    m.def("facet_matrix", [](AssembledMatrix &K, const FacetCache &FT, const FacetCache &FS, int st, int ss, int a, int b, DArr c) {
              std::vector<double> cv = to_vec(c);
              if (static_cast<int>(cv.size()) != FT.nf()) throw std::invalid_argument("facet_matrix: one coefficient per facet");
              GilRelease release;
              assemble_facet_matrix(K, FT, FS, st, ss, a, b, cv.data());
          }, "K"_a, "FT"_a, "FS"_a, "st"_a, "ss"_a, "a"_a, "b"_a, "c"_a);
    m.def("facet_triplets", [](const FacetCache &FT, const FacetCache &FS, int st, int ss, int a, int b, DArr c) {
              std::vector<double> cv = to_vec(c);
              if (static_cast<int>(cv.size()) != FT.nf()) throw std::invalid_argument("facet_triplets: one coefficient per facet");
              std::vector<int> r, cc; std::vector<double> v;
              facet_triplets(FT, FS, st, ss, a, b, cv.data(), r, cc, v);
              return nb::make_tuple(to_np(std::move(r)), to_np(std::move(cc)), to_np(std::move(v)));
          }, "FT"_a, "FS"_a, "st"_a, "ss"_a, "a"_a, "b"_a, "c"_a);
    m.def("facet_vector", [](const FacetCache &F, int s, int a, DArr c, int n) {
              std::vector<double> cv = to_vec(c);
              if (static_cast<int>(cv.size()) != F.nf()) throw std::invalid_argument("facet_vector: one coefficient per facet");
              return to_np(assemble_facet_vector(F, s, a, cv.data(), n));
          }, "F"_a, "side"_a, "a"_a, "c"_a, "n"_a);
    m.def("facet_values", [](const FacetCache &F, DArr coeffs, int s, int mder) {
              return to_np(facet_values(F, to_vec(coeffs), s, mder));
          }, "F"_a, "coeffs"_a, "side"_a, "m"_a);
    m.def("assemble_vector", [](const QuadratureCache &Q, int a, nb::handle c, int n)
          { std::vector<double> f(n, 0.0); Coefficient cc = make_coeff(c);
            { GilRelease release; assemble_vector(Q, a, cc, f); } return to_np(std::move(f)); },
          "cache"_a, "a"_a, "coeff"_a, "n"_a);
    m.def("assemble_block_vector", [](const ProductSpace &P, int I, const QuadratureCache &QI, int a, nb::handle c)
          { std::vector<double> f(P.dim(), 0.0); Coefficient cc = make_coeff(c);
            { GilRelease release; assemble_vector(P, I, QI, a, cc, f); } return to_np(std::move(f)); },
          "product"_a, "I"_a, "cache_I"_a, "a"_a, "coeff"_a);
    m.def("assemble_scalar", [](const QuadratureCache &Q, nb::handle c)
          { Coefficient cc = make_coeff(c); GilRelease release; return assemble_scalar(Q, cc); }, "cache"_a, "coeff"_a);

    // ---- product space ----------------------------------------------------------------
    nb::class_<ProductSpace>(m, "ProductSpace")
        .def("__init__", [](ProductSpace *self, std::vector<const FunctionSpace *> fields, bool position)
             { new (self) ProductSpace(std::move(fields), position ? ProductSpace::Ordering::Position : ProductSpace::Ordering::FieldMajor); },
             "fields"_a, "position"_a = true, nb::keep_alive<1, 2>())
        .def_prop_ro("dim", &ProductSpace::dim)
        .def_prop_ro("uband", &ProductSpace::uband)
        .def_prop_ro("nfields", &ProductSpace::nfields)
        .def_prop_ro("periodic", &ProductSpace::periodic)
        .def("global_index", &ProductSpace::global, "field"_a, "j"_a)
        .def("local_index", &ProductSpace::local, "g"_a)
        .def("split", [](const ProductSpace &P, DArr x) { auto parts = P.split(to_vec(x)); std::vector<Vec> out; for (auto &p : parts) out.push_back(to_np(std::move(p))); return out; }, "x"_a)
        .def("gather", [](const ProductSpace &P, std::vector<DArr> parts) { std::vector<std::vector<double>> v; for (auto &p : parts) v.push_back(to_vec(p)); return to_np(P.gather(v)); }, "parts"_a);

    // ---- solver ---------------------------------------------------------------------------
    nb::enum_<Solver>(m, "Solver")
        .value("Auto", Solver::Auto).value("Dense", Solver::Dense).value("Band", Solver::Band)
        .value("SymBand", Solver::SymBand).value("Cyclic", Solver::Cyclic).value("SymCyclic", Solver::SymCyclic)
        .value("Circulant", Solver::Circulant).value("Diagonal", Solver::Diagonal)
        .value("Sine", Solver::Sine).value("Cosine", Solver::Cosine);
    m.def("has_fftw", &has_fftw, "Whether this build links FFTW (needed for Solver.Circulant).");
    m.def("ddot", [](DArr x, DArr y) {
              if (x.shape(0) != y.shape(0))
                  throw std::invalid_argument("ddot: lengths differ, " + std::to_string(x.shape(0)) + " and " + std::to_string(y.shape(0)));
              GilRelease release;
              return femd::ddot(x.data(), y.data(), x.shape(0));
          }, "x"_a, "y"_a, "sum_i x[i] y[i], an ordered chunked sum in C++ (no BLAS), the same bits for any thread count.");
    m.def("has_openmp", []() {
#ifdef _OPENMP
        return true;
#else
        return false;
#endif
    }, "Whether this build was compiled with OpenMP.");
    m.def("set_num_threads", [](int k) {
        if (k < 1) throw std::invalid_argument("set_num_threads: need at least one thread");
#ifdef _OPENMP
        omp_set_num_threads(k);
#else
        (void) k;
#endif
    }, "k"_a, "Threads for the OpenMP loops (a no-op without OpenMP).");
    m.def("get_num_threads", []() {
#ifdef _OPENMP
        return omp_get_max_threads();
#else
        return 1;
#endif
    }, "Threads the OpenMP loops will use (1 without OpenMP).");
    m.def("omp_threshold", []() { return static_cast<long>(FEMD_OMP_THRESHOLD); },
          "Loops go parallel above this size (elements x quadrature points, points, or rows).");
    m.def("circulant_defect", [](const AssembledMatrix &K) { return detail::circulant_defect(K); }, "K"_a,
          "Relative deviation of K from the circulant generated by its first column (0 means exactly circulant).");

    nb::class_<detail::Structure>(m, "Structure", "Measured structure of an assembled matrix; see Matrix.classify().")
        .def_ro("n", &detail::Structure::n)
        .def_ro("declared_uband", &detail::Structure::declared_uband)
        .def_ro("bandwidth", &detail::Structure::bandwidth)
        .def_ro("cyclic_bandwidth", &detail::Structure::cyclic_bandwidth)
        .def_ro("nnz", &detail::Structure::nnz)
        .def_ro("corner_entries", &detail::Structure::corner_entries)
        .def_ro("block_period", &detail::Structure::block_period)
        .def_ro("scale", &detail::Structure::scale)
        .def_ro("symmetry", &detail::Structure::symmetry)
        .def_ro("skew", &detail::Structure::skew)
        .def_ro("circulant", &detail::Structure::circulant)
        .def_ro("diagonal_dominance", &detail::Structure::diagonal_dominance);

    m.def("structure", [](const AssembledMatrix &K, double tol) { return detail::structure(K, tol); },
          "K"_a, "tol"_a = 1e-12, nb::call_guard<GilRelease>(),
          "Measure bandwidth, symmetry, skew, circulant defect, block period and diagonal dominance.");
    m.def("first_column", [](const AssembledMatrix &K) { return to_np(detail::first_column(K)); }, "K"_a);

    // ---- the stage systems of an implicit Runge-Kutta step in 1D (timestep/banded_stage_solver.hpp)
    nb::class_<BandedStageSolver>(m, "BandedStageSolver",
            "I (x) M - dt A (x) J for banded M and J, solved through the eigenvalues of the Butcher matrix A: one "
            "banded LU with partial pivoting per distinct eigenvalue, real or complex, of the size and bandwidth of M.")
        .def("__init__", [](BandedStageSolver *self, const AssembledMatrix &M, nb::handle J, DArr A, int s, double dt) {
                if (s < 1 || A.shape(0) != static_cast<std::size_t>(s) * s) throw std::invalid_argument("BandedStageSolver: A must have s*s entries");
                const AssembledMatrix *Jp = J.is_none() ? nullptr : nb::cast<const AssembledMatrix *>(J);
                std::vector<double> Av(A.data(), A.data() + A.shape(0));
                GilRelease g;
                new (self) BandedStageSolver(M, Jp, Av, s, dt); },
             "M"_a, "J"_a.none(), "A"_a, "s"_a, "dt"_a)
        .def("solve", [](const BandedStageSolver &S, DArr r) {
                if (r.shape(0) != static_cast<std::size_t>(S.size())) throw std::invalid_argument("BandedStageSolver.solve: length mismatch");
                std::vector<double> d(static_cast<std::size_t>(S.size()));
                { GilRelease g; S.solve(r.data(), d.data()); }
                return to_np(std::move(d)); }, "r"_a, "d = (I (x) M - dt A (x) J)^{-1} r, the stages stacked.")
        .def("refactor", [](BandedStageSolver &S, const AssembledMatrix &M, nb::handle J, double dt) {
                const AssembledMatrix *Jp = J.is_none() ? nullptr : nb::cast<const AssembledMatrix *>(J);
                GilRelease g;
                return S.refactor(M, Jp, dt); }, "M"_a, "J"_a.none(), "dt"_a,
             "New values in the same storage.  False (nothing changed) when the size differs or an entry lies outside the band.")
        .def_prop_ro("factorizations", &BandedStageSolver::factorizations)
        .def_prop_ro("kinds", &BandedStageSolver::kinds, "\"band\" or \"complex band\" for each distinct system.")
        .def_prop_ro("half_bandwidth", &BandedStageSolver::half_bandwidth)
        .def_prop_ro("folded", &BandedStageSolver::folded, "Whether the unknowns are numbered 0, n-1, 1, n-2, ... (periodic corners).")
        .def_prop_ro("stages", &BandedStageSolver::stages)
        .def_prop_ro("size", &BandedStageSolver::size);

    nb::class_<LinearSolver>(m, "LinearSolver")
        .def(nb::init<const AssembledMatrix &, bool, Solver>(), "K"_a, "periodic"_a, "solver"_a = Solver::Auto,
             nb::call_guard<GilRelease>())
        .def_prop_ro("size", &LinearSolver::size)
        .def_prop_ro("backend", &LinearSolver::backend)
        .def_prop_ro("pivoted", &LinearSolver::pivoted,
                     "True when Auto fell back to a banded LU with partial pivoting (an indefinite matrix, or a pivot-free LU that broke down or, with periodic corners, failed its accuracy check).")
        .def("solve", [](const LinearSolver &s, DArr b)
             { std::vector<double> bv = to_vec(b), x; { GilRelease release; x = s.solve(bv); } return to_np(std::move(x)); }, "b"_a)
        .def("solve_many", [](const LinearSolver &s, nb::ndarray<const double, nb::shape<-1, -1>, nb::c_contig> B)
             {
                 if (static_cast<int>(B.shape(0)) != s.size()) throw std::invalid_argument("LinearSolver.solve_many: B needs n rows");
                 const std::size_t n = B.shape(0), k = B.shape(1);
                 double *X = new double[n * k ? n * k : 1];
                 nb::capsule owner(X, [](void *q) noexcept { delete[] static_cast<double *>(q); });
                 { GilRelease release; s.solve_columns(B.data(), X, static_cast<int>(k)); }
                 return nb::ndarray<double, nb::numpy, nb::shape<-1, -1>, nb::c_contig>(X, {n, k}, owner);
             }, "B"_a,
             "X = K^{-1} B for the columns of the n x k array B, in parallel over the columns when the backend "
             "allows it (reentrant); each column has the bits of solve().")
        .def_prop_ro("reentrant", &LinearSolver::reentrant,
                     "Whether solves may run on several threads at once (every backend but the circulant one).")
        .def_prop_rw("refine",
             [](const LinearSolver &s) { return s.trig() ? s.trig()->refine() : 0; },
             [](LinearSolver &s, int steps)
             {
                 if (!s.trig()) throw std::invalid_argument("LinearSolver: refine belongs to the sine and cosine backends");
                 s.trig()->set_refine(steps);
             },
             "Steps of iterative refinement per solve of the sine and cosine backends (0 for the others).")
        .def("trig_info", [](const LinearSolver &s) -> nb::object
             {
                 const ToeplitzTrigSolver *t = s.trig();
                 if (!t) return nb::none();
                 nb::dict d;
                 d["kind"] = (t->kind() == ToeplitzTrigSolver::Kind::Sine) ? "sine" : "cosine";
                 d["bandwidth"] = t->bandwidth();
                 d["corners"] = nb::make_tuple(t->corner_left(), t->corner_right());
                 d["toeplitz_defect"] = t->toeplitz_defect();
                 d["backward_error"] = t->backward_error();
                 d["refine"] = t->refine();
                 d["stencil"] = to_np(std::vector<double>(t->stencil()));
                 d["eigenvalues"] = to_np(std::vector<double>(t->eigenvalues()));
                 return d;
             },
             "What the sine or cosine backend measured (None for the other backends): the stencil, the eigenvalues of "
             "the transform part, the sizes of the two end blocks, the Toeplitz defect of the interior, the backward "
             "error of a test solve and the refinement steps in use.");

    m.def("repeated_cells", [](nb::object on) -> bool
          {
              const bool was = detail::repeated_cells_enabled();
              if (!on.is_none()) detail::repeated_cells_enabled() = nb::cast<bool>(on);
              return was;
          }, "on"_a = nb::none(),
          "Whether matrix assembly on a uniform mesh adds one recorded row to the repeated rows instead of "
          "integrating over every cell (default True; the result is the same to the last bit).  Returns the "
          "previous setting; with an argument, sets it.  A switch for the tests.");

    m.def("repeated_cells_count", []() { return detail::repeated_cells_count(); },
          "How many matrix terms were assembled through the repeated-cell path so far (for the tests).");

    // ---- tensor products of 1D spaces ------------------------------------------------------------
    {
        auto need = [](const DArr &a, std::size_t n, const char *what) {
            if (a.shape(0) != n) throw std::invalid_argument(std::string(what) + ": expected " + std::to_string(n) + " values, got " + std::to_string(a.shape(0)));
        };
        nb::class_<TensorSpace>(m, "TensorSpace",
                "The tensor product of two 1D spaces on a rectangle (tensor/tensor_space.hpp).  Arrays of unknowns are "
                "[i * ny + j], arrays at the quadrature points [gx * nqy + gy].")
            .def(nb::init<const FunctionSpace &, const FunctionSpace &, int, int, int>(), "Vx"_a, "Vy"_a, "nqx"_a = 0, "nqy"_a = 0,
                 "nder"_a = 1, nb::keep_alive<1, 2>(), nb::keep_alive<1, 3>())
            .def_prop_ro("nx", &TensorSpace::nx).def_prop_ro("ny", &TensorSpace::ny).def_prop_ro("dim", &TensorSpace::dim)
            .def_prop_ro("nqx", &TensorSpace::nqx).def_prop_ro("nqy", &TensorSpace::nqy).def_prop_ro("nder", &TensorSpace::nder)
            .def("points", [](const TensorSpace &W, int axis) { return to_np(W.points(axis)); }, "axis"_a)
            .def("weights", [](const TensorSpace &W, int axis) { return to_np(W.weights(axis)); }, "axis"_a)
            .def("matrix", &TensorSpace::matrix, "axis"_a, "a"_a, "b"_a)
            .def("reflection_line", [](const TensorSpace &W, int axis) {
                    std::string why;
                    const KroneckerLine l = W.reflection_line(axis, &why);
                    return nb::make_tuple(std::vector<int>{l.ncells, l.degree, l.ends, l.centered}, l.left, l.right, why);
                 }, "axis"_a, "A direction as a spline space with reflection end conditions: ([ncells, 1, ends, centered], left block, "
                 "right block, why not).  ends = 0 when it is not one.")
            .def("values", [need](const TensorSpace &W, DArr U, int ax, int ay) {
                    need(U, static_cast<std::size_t>(W.dim()), "TensorSpace.values");
                    std::vector<double> E(static_cast<std::size_t>(W.nqx()) * W.nqy());
                    { GilRelease g; W.values(U.data(), ax, ay, E.data()); }
                    return to_np(std::move(E));
                 }, "U"_a, "ax"_a = 0, "ay"_a = 0)
            .def("load", [need](const TensorSpace &W, DArr F, int ax, int ay) {
                    need(F, static_cast<std::size_t>(W.nqx()) * W.nqy(), "TensorSpace.load");
                    std::vector<double> b(static_cast<std::size_t>(W.dim()));
                    { GilRelease g; W.load(F.data(), ax, ay, b.data()); }
                    return to_np(std::move(b));
                 }, "F"_a, "ax"_a = 0, "ay"_a = 0)
            .def("integrate", [need](const TensorSpace &W, DArr F) {
                    need(F, static_cast<std::size_t>(W.nqx()) * W.nqy(), "TensorSpace.integrate");
                    return W.integrate(F.data());
                 }, "F"_a)
            .def("evaluate", [need](const TensorSpace &W, DArr U, DArr xs, DArr ys, int ax, int ay) {
                    need(U, static_cast<std::size_t>(W.dim()), "TensorSpace.evaluate");
                    const std::vector<double> x = to_vec(xs), y = to_vec(ys);
                    std::vector<double> out(x.size() * y.size());
                    W.evaluate(U.data(), x, y, ax, ay, out.data());
                    return to_np(std::move(out));
                 }, "U"_a, "xs"_a, "ys"_a, "ax"_a = 0, "ay"_a = 0);

        nb::class_<KroneckerOperator>(m, "KroneckerOperator", "sum_t c_t Ax_t (x) Ay_t from 1D assembled matrices.")
            .def(nb::init<int, int>(), "nx"_a, "ny"_a)
            .def("add", &KroneckerOperator::add, "c"_a, "Ax"_a, "Ay"_a)
            .def_prop_ro("nx", &KroneckerOperator::nx).def_prop_ro("ny", &KroneckerOperator::ny)
            .def_prop_ro("nterms", [](const KroneckerOperator &A) { return A.terms().size(); })
            .def("apply", [need](const KroneckerOperator &A, DArr u) {
                    need(u, static_cast<std::size_t>(A.dim()), "KroneckerOperator.apply");
                    std::vector<double> out(static_cast<std::size_t>(A.dim()));
                    { GilRelease g; A.apply(u.data(), out.data()); }
                    return to_np(std::move(out));
                 }, "u"_a);

        nb::class_<KroneckerSolver>(m, "KroneckerSolver",
                "Solver of a KroneckerOperator: 'product' (one term, 1D solves in each direction), 'direct' (exact: each "
                "direction reduced by transforms or by a dense eigenproblem, or one of them kept with banded solves), 'transform' "
                "(conjugate gradients with the sine and cosine transform preconditioner) or 'gmres' (nonsymmetric operators).")
            .def("__init__", [](KroneckerSolver *self, const KroneckerOperator &A, const std::string &method, int algebra_x, int algebra_y,
                                bool periodic_x, bool periodic_y, double tol, int max_iter, std::vector<int> line_x, std::vector<int> line_y,
                                std::vector<double> left_x, std::vector<double> right_x, std::vector<double> left_y, std::vector<double> right_y,
                                const std::string &mode_x, const std::string &mode_y, int dense_limit) {
                    const KroneckerSolver::Method mth = method == "auto" ? KroneckerSolver::Method::Auto
                        : method == "product" ? KroneckerSolver::Method::Product
                        : method == "transform" ? KroneckerSolver::Method::Transform
                        : method == "direct" ? KroneckerSolver::Method::Direct
                        : method == "gmres" ? KroneckerSolver::Method::Gmres
                        : throw std::invalid_argument("KroneckerSolver: method is 'auto', 'product', 'direct', 'transform' or 'gmres'");
                    auto line = [](const std::vector<int> &v, std::vector<double> &left, std::vector<double> &right) {
                        KroneckerSolver::Line l;
                        if (v.size() >= 3) { l.ncells = v[0]; l.degree = v[1]; l.ends = v[2]; }
                        if (v.size() >= 4) l.centered = v[3];
                        l.left = std::move(left); l.right = std::move(right);
                        return l;
                    };
                    auto mode = [](const std::string &s) {
                        return s == "auto" ? LineMode::Auto : s == "transform" ? LineMode::Transform : s == "dense" ? LineMode::Dense
                             : s == "banded" ? LineMode::Banded
                             : throw std::invalid_argument("KroneckerSolver: a line is 'auto', 'transform', 'dense' or 'banded'");
                    };
                    if (algebra_x < 0 || algebra_x > 4 || algebra_y < 0 || algebra_y > 4)
                        throw std::invalid_argument("KroneckerSolver: an algebra is 0 (sine), 1 (cosine), 2 (sine-cosine), 3 (cosine-sine) or 4 (Fourier)");
                    KroneckerOptions opt;
                    opt.mode_x = mode(mode_x); opt.mode_y = mode(mode_y);
                    if (dense_limit >= 0) opt.dense_limit = dense_limit;
                    new (self) KroneckerSolver(A, mth, static_cast<TrigAlgebra>(algebra_x), static_cast<TrigAlgebra>(algebra_y),
                                               periodic_x, periodic_y, tol, max_iter, line(line_x, left_x, right_x), line(line_y, left_y, right_y), opt);
                 }, "A"_a, "method"_a = "auto", "algebra_x"_a = 0, "algebra_y"_a = 0, "periodic_x"_a = false, "periodic_y"_a = false,
                 "tol"_a = 1e-12, "max_iter"_a = 500, "line_x"_a = std::vector<int>(), "line_y"_a = std::vector<int>(),
                 "left_x"_a = std::vector<double>(), "right_x"_a = std::vector<double>(), "left_y"_a = std::vector<double>(),
                 "right_y"_a = std::vector<double>(), "mode_x"_a = "auto", "mode_y"_a = "auto", "dense_limit"_a = -1)
            .def_prop_ro("method", [](const KroneckerSolver &S) {
                    return std::string(S.method() == KroneckerSolver::Method::Product ? "product"
                                       : S.method() == KroneckerSolver::Method::Direct ? "direct"
                                       : S.method() == KroneckerSolver::Method::Gmres ? "gmres" : "transform"); })
            .def_prop_ro("lines", [](const KroneckerSolver &S) {
                    auto name = [](LineMode m) { return std::string(m == LineMode::Transform ? "transform" : m == LineMode::Dense ? "dense"
                                                                    : m == LineMode::Banded ? "banded" : ""); };
                    return nb::make_tuple(name(S.line_mode(0)), name(S.line_mode(1)));
                 }, "What the direct method does in each direction: 'transform', 'dense' or 'banded' (empty for the other methods).")
            .def_prop_ro("symmetric", &KroneckerSolver::symmetric)
            .def_prop_ro("singular", &KroneckerSolver::singular)
            .def("nullspace", [](const KroneckerSolver &S) { return to_np(std::vector<double>(S.nullspace())); })
            .def_prop_ro("inconsistency", &KroneckerSolver::inconsistency)
            .def("set_null_weight", [](KroneckerSolver &S, DArr w) { S.set_null_weight(to_vec(w)); }, "w"_a)
            .def_prop_ro("direct_refusal", [](const KroneckerSolver &S) { return S.direct_refusal(); })
            .def_prop_rw("refine", &KroneckerSolver::refine, &KroneckerSolver::set_refine)
            .def_prop_ro("test_residual", &KroneckerSolver::test_residual)
            .def_prop_ro("test_error", &KroneckerSolver::test_error)
            .def("approximate_inverse", [](const KroneckerSolver &S, DArr r) {
                    std::vector<double> z(r.shape(0));
                    { GilRelease g; S.approximate_inverse(r.data(), z.data()); }
                    return to_np(std::move(z));
                 }, "r"_a)
            .def_prop_ro("iterations", &KroneckerSolver::iterations)
            .def_prop_ro("residual", &KroneckerSolver::residual)
            .def_prop_ro("converged", &KroneckerSolver::converged)
            .def_prop_rw("tol", &KroneckerSolver::tol, &KroneckerSolver::set_tol)
            .def_prop_rw("max_iter", &KroneckerSolver::max_iter, &KroneckerSolver::set_max_iter)
            .def("solve", [](KroneckerSolver &S, DArr b, DArr x0) {
                    std::vector<double> rhs = to_vec(b), x = to_vec(x0);
                    { GilRelease g; S.solve(rhs, x); }
                    return to_np(std::move(x));
                 }, "b"_a, "x0"_a)
            .def("precondition", [](const KroneckerSolver &S, DArr r) {
                    std::vector<double> z(r.shape(0));
                    S.precondition(r.data(), z.data());
                    return to_np(std::move(z));
                 }, "r"_a);
    }

    {
        nb::class_<QuadratureOperator>(m, "QuadratureOperator",
                "sum_t int c_t D^(ax,ay) u D^(bx,by) v on a TensorSpace, with the coefficients at the quadrature points; no matrix.")
            .def(nb::init<const TensorSpace &>(), "W"_a, nb::keep_alive<1, 2>())
            .def("add", [](QuadratureOperator &A, DArr c, int ax, int ay, int bx, int by) { A.add(to_vec(c), ax, ay, bx, by); },
                 "c"_a, "ax"_a, "ay"_a, "bx"_a, "by"_a)
            .def_prop_ro("nterms", [](const QuadratureOperator &A) { return A.terms().size(); })
            .def("apply", [](const QuadratureOperator &A, DArr u) {
                    if (u.shape(0) != static_cast<std::size_t>(A.dim())) throw std::invalid_argument("QuadratureOperator.apply: wrong length");
                    std::vector<double> out(static_cast<std::size_t>(A.dim()));
                    { GilRelease g; A.apply(u.data(), out.data()); }
                    return to_np(std::move(out));
                 }, "u"_a);
        nb::class_<QuadratureSolver>(m, "QuadratureSolver",
                "Conjugate gradients for a QuadratureOperator, preconditioned by a KroneckerSolver.")
            .def(nb::init<const QuadratureOperator &, const KroneckerSolver &, double, int>(), "A"_a, "P"_a, "tol"_a = 1e-12,
                 "max_iter"_a = 500, nb::keep_alive<1, 2>(), nb::keep_alive<1, 3>())
            .def_prop_ro("iterations", &QuadratureSolver::iterations)
            .def_prop_ro("residual", &QuadratureSolver::residual)
            .def_prop_ro("converged", &QuadratureSolver::converged)
            .def_prop_rw("tol", &QuadratureSolver::tol, &QuadratureSolver::set_tol)
            .def("solve", [](QuadratureSolver &S, DArr b, DArr x0) {
                    std::vector<double> rhs = to_vec(b), x = to_vec(x0);
                    { GilRelease g; S.solve(rhs, x); }
                    return to_np(std::move(x));
                 }, "b"_a, "x0"_a);
    }

    m.def("trig_transform", [](DArr x, const std::string &kind, bool fallback)
          {
              const Trig k = (kind == "dst1") ? Trig::DST1 : (kind == "dct2") ? Trig::DCT2 : (kind == "dct3") ? Trig::DCT3
                           : (kind == "dct1") ? Trig::DCT1 : (kind == "dst2") ? Trig::DST2 : (kind == "dst3") ? Trig::DST3
                           : (kind == "dst4") ? Trig::DST4 : (kind == "dct4") ? Trig::DCT4
                           : (kind == "r2hc") ? Trig::R2HC : (kind == "hc2r") ? Trig::HC2R
                           : throw std::invalid_argument("trig_transform: kind is 'dst1', 'dst2', 'dst3', 'dst4', 'dct1', 'dct2', "
                                                         "'dct3', 'dct4', 'r2hc' or 'hc2r'");
              std::vector<double> v = to_vec(x);
              if (v.empty()) throw std::invalid_argument("trig_transform: empty array");
              if (fallback) TrigTransform::apply_fallback(v.data(), static_cast<int>(v.size()), k);
              else TrigTransform(static_cast<int>(v.size()), k).apply(v.data());
              return to_np(std::move(v));
          }, "x"_a, "kind"_a, "fallback"_a = false,
          "The unnormalized DST-I, DCT-II or DCT-III of x (scipy.fft's dst type 1, dct types 2 and 3 with norm=None).  "
          "fallback=True takes the path without FFTW.");

    // ---- the whole 1D form in C++ ------------------------------------------------------------
    {
        using VRef = FormAssembler1D::VectorRef;
        auto refs = [](const std::vector<DArr> &v) {
            std::vector<VRef> r;
            r.reserve(v.size());
            for (const DArr &a : v) r.push_back(VRef{a.data(), a.shape(0)});
            return r;
        };
        auto cvec = [](const DArr &c) { return std::vector<double>(c.data(), c.data() + c.shape(0)); };
        nb::class_<FormAssembler1D>(m, "FormAssembler1D",
                "A 1D form compiled for C++ assembly (forms/assembler_1d.hpp): point sets (cells, interior facets, end "
                "points), the fields read at them and the terms with their Integrand programs, in the order of the form.  "
                "Built once by Form._compiled_1d; assemble_* runs without the GIL.")
            .def(nb::init<int, int, int, int, int>(), "rank"_a, "nvectors"_a, "nconsts"_a, "n"_a, "ncols"_a = -1)
            .def_prop_ro("rectangular", &FormAssembler1D::rectangular)
            .def_prop_ro("ncols", &FormAssembler1D::columns)
            .def_prop_ro("rank", &FormAssembler1D::rank)
            .def_prop_ro("nvectors", &FormAssembler1D::vectors)
            .def_prop_ro("nconsts", &FormAssembler1D::constants)
            .def_prop_ro("nvalues", &FormAssembler1D::values)
            .def_prop_ro("nterms", &FormAssembler1D::terms)
            .def_prop_ro("n", &FormAssembler1D::size)
            .def("add_cells", &FormAssembler1D::add_cells, "Q"_a, nb::keep_alive<1, 2>())
            .def("add_facets", &FormAssembler1D::add_facets, "F"_a, nb::keep_alive<1, 2>())
            .def("add_point", &FormAssembler1D::add_point, "x"_a)
            .def("add_quad_field", &FormAssembler1D::add_quad_field, "ps"_a, "V"_a, "Q"_a, "vec"_a, "map"_a, "k"_a,
                 nb::keep_alive<1, 3>(), nb::keep_alive<1, 4>())
            .def("add_point_field", &FormAssembler1D::add_point_field, "ps"_a, "V"_a, "vec"_a, "map"_a, "k"_a, nb::keep_alive<1, 3>())
            .def("add_facet_field", &FormAssembler1D::add_facet_field, "ps"_a, "V"_a, "F"_a, "vec"_a, "map"_a, "side"_a, "k"_a,
                 nb::keep_alive<1, 3>(), nb::keep_alive<1, 4>())
            .def("add_cell_term", &FormAssembler1D::add_cell_term, "ps"_a, "prog"_a, "inputs"_a, "consts"_a, "a"_a, "b"_a,
                 "P"_a.none(), "I"_a, "J"_a, "QS"_a.none(), nb::keep_alive<1, 8>(), nb::keep_alive<1, 11>())
            .def("add_facet_term", &FormAssembler1D::add_facet_term, "ps"_a, "prog"_a, "inputs"_a, "consts"_a, "st"_a, "ss"_a,
                 "a"_a, "b"_a, "nt"_a, "map"_a, "FS"_a.none(), "P"_a.none(), "I"_a, "J"_a, "clear_symmetric"_a,
                 nb::keep_alive<1, 12>(), nb::keep_alive<1, 13>())
            .def("add_point_term", &FormAssembler1D::add_point_term, "ps"_a, "prog"_a, "inputs"_a, "consts"_a,
                 "T"_a.none(), "a"_a, "mapT"_a, "S"_a.none(), "b"_a, "mapS"_a, nb::keep_alive<1, 6>(), nb::keep_alive<1, 9>())
            .def("assemble_scalar", [refs, cvec](const FormAssembler1D &A, std::vector<DArr> vectors, DArr consts) {
                     auto r = refs(vectors);
                     auto cv = cvec(consts);
                     GilRelease release;
                     return A.assemble_scalar(r, cv);
                 }, "vectors"_a, "consts"_a)
            .def("assemble_vector", [refs, cvec](const FormAssembler1D &A, std::vector<DArr> vectors, DArr consts) {
                     auto r = refs(vectors);
                     auto cv = cvec(consts);
                     std::vector<double> f(static_cast<std::size_t>(A.size()), 0.0);
                     { GilRelease release; A.assemble_vector(r, cv, f.data(), f.size()); }
                     return to_np(std::move(f));
                 }, "vectors"_a, "consts"_a, "The rank-1 form as a vector of n entries.")
            .def("assemble_matrix", [refs, cvec](const FormAssembler1D &A, std::vector<DArr> vectors, DArr consts, AssembledMatrix &K) {
                     auto r = refs(vectors);
                     auto cv = cvec(consts);
                     GilRelease release;
                     A.assemble_matrix(r, cv, K);
                 }, "vectors"_a, "consts"_a, "K"_a, "K += the rank-2 form (an AssembledMatrix of order n).")
            .def("assemble_complex", [refs, cvec](const FormAssembler1D &A, std::vector<DArr> vre, std::vector<nb::object> vim,
                                                  DArr cre, DArr cim) {
                     auto r = refs(vre);
                     std::vector<VRef> i;
                     for (const nb::object &o : vim)
                     {
                         if (o.is_none()) { i.push_back(VRef{nullptr, 0}); continue; }
                         DArr a = nb::cast<DArr>(o);
                         i.push_back(VRef{a.data(), a.shape(0)});
                     }
                     auto kr = cvec(cre), ki = cvec(cim);
                     if (A.rank() == 0)
                     {
                         double sr, si;
                         { GilRelease release; A.assemble_scalar_complex(r, i, kr, ki, sr, si); }
                         return nb::object(nb::make_tuple(sr, si));
                     }
                     std::vector<double> fr(static_cast<std::size_t>(A.size())), fi(fr.size());
                     { GilRelease release; A.assemble_vector_complex(r, i, kr, ki, fr.data(), fi.data(), fr.size()); }
                     return nb::object(nb::make_tuple(to_np(std::move(fr)), to_np(std::move(fi))));
                 }, "vectors_re"_a, "vectors_im"_a, "consts_re"_a, "consts_im"_a,
                 "A rank-0 or rank-1 form with complex values (the complex-step derivative): (re, im), numbers or vectors.  "
                 "An imaginary vector may be None (a real field).")
            .def("assemble_rect", [refs, cvec](const FormAssembler1D &A, std::vector<DArr> vectors, DArr consts) {
                     auto r = refs(vectors);
                     auto cv = cvec(consts);
                     GilRelease release;
                     return A.assemble_rect(r, cv);
                 }, "vectors"_a, "consts"_a, "The rectangular rank-2 form as a CSRMatrix (n x ncols).");
    }

    // ---- CSR from triplets, and between the banded and the CSR store ------------------------
    m.def("csr_from_triplets", [](int nrows, int ncols, IArr I, IArr J, DArr V) {
              std::vector<int> i(I.data(), I.data() + I.shape(0)), j(J.data(), J.data() + J.shape(0));
              std::vector<double> v(V.data(), V.data() + V.shape(0));
              GilRelease release;
              return from_triplets(nrows, ncols, i, j, v);
          }, "nrows"_a, "ncols"_a, "I"_a, "J"_a, "V"_a,
          "The CSRMatrix of the triplets, duplicates summed in the order they come, explicit zeros kept.");
    m.def("banded_to_csr", [](const AssembledMatrix &K) {
              std::vector<int> I, J; std::vector<double> V;
              for (int i = 0; i < K.n; ++i)
                  for (int off = -K.p; off <= K.p; ++off)
                  {
                      const int j = i + off;
                      if (j < 0 || j >= K.n) continue;
                      const double v = K.band[static_cast<std::size_t>(i) * K.w + (off + K.p)];
                      if (v != 0.0) { I.push_back(i); J.push_back(j); V.push_back(v); }
                  }
              for (std::size_t q = 0; q < K.ov.size(); ++q) { I.push_back(K.oi[q]); J.push_back(K.oj[q]); V.push_back(K.ov[q]); }
              GilRelease release;
              CSRMatrix C = from_triplets(K.n, K.n, I, J, V);
              C.symmetric = K.symmetric;
              return C;
          }, "K"_a, "The banded matrix (its nonzero band entries and the periodic corners) as a CSRMatrix.");

    // ---- small dense linear algebra, FFT and point searches for the setup code ------------------
    {
        using D2 = nb::ndarray<const double, nb::shape<-1, -1>, nb::c_contig>;
        using M2 = nb::ndarray<double, nb::numpy, nb::shape<-1, -1>, nb::c_contig>;
        auto np2 = [](std::vector<double> v, std::size_t r, std::size_t c) {
            double *p = new double[v.size() ? v.size() : 1];
            std::copy(v.begin(), v.end(), p);
            nb::capsule owner(p, [](void *q) noexcept { delete[] static_cast<double *>(q); });
            return M2(p, {r, c}, owner);
        };
        auto square = [](const D2 &A, const char *what) {
            if (A.shape(0) != A.shape(1)) throw std::invalid_argument(std::string(what) + ": the matrix is not square");
            return std::vector<double>(A.data(), A.data() + A.shape(0) * A.shape(1));
        };
        nb::class_<DenseLU>(m, "DenseLU", "P A = L U of a dense matrix with partial pivoting (util/dense.hpp).")
            .def("__init__", [square](DenseLU *self, D2 A) { new (self) DenseLU(square(A, "DenseLU"), static_cast<int>(A.shape(0))); }, "A"_a)
            .def_prop_ro("size", &DenseLU::size)
            .def("solve", [](const DenseLU &L, DArr b) {
                     if (static_cast<int>(b.shape(0)) != L.size()) throw std::invalid_argument("DenseLU.solve: length mismatch");
                     std::vector<double> x(b.data(), b.data() + b.shape(0));
                     L.solve(x.data());
                     return to_np(std::move(x)); }, "b"_a)
            .def("solve_many", [np2](const DenseLU &L, D2 B) {
                     if (static_cast<int>(B.shape(0)) != L.size()) throw std::invalid_argument("DenseLU.solve_many: B needs n rows");
                     std::vector<double> b(B.data(), B.data() + B.shape(0) * B.shape(1));
                     return np2(L.solve_many(b, static_cast<int>(B.shape(1))), B.shape(0), B.shape(1)); }, "B"_a)
            .def("inverse", [np2](const DenseLU &L) { return np2(L.inverse(), L.size(), L.size()); });
        m.def("dense_inverse", [square, np2](D2 A) {
                  DenseLU L(square(A, "dense_inverse"), static_cast<int>(A.shape(0)));
                  return np2(L.inverse(), A.shape(0), A.shape(0)); }, "A"_a, "A^{-1} by LU with partial pivoting.");
        m.def("legendre_vandermonde", [np2](DArr x, int p) {
                  std::vector<double> xv(x.data(), x.data() + x.shape(0));
                  return np2(legendre_vandermonde(xv, p), x.shape(0), static_cast<std::size_t>(p) + 1); }, "x"_a, "p"_a,
              "V[i, k] = P_k(x_i), the Legendre Vandermonde matrix (numpy.polynomial.legendre.legvander).");
        m.def("gauss_legendre", [](int n) {
                  if (n < 1) throw std::invalid_argument("gauss_legendre: n >= 1");
                  GaussLegendre g(n);
                  std::vector<double> x(n), w(n);
                  std::vector<int> o(n);
                  for (int q = 0; q < n; ++q) o[q] = q;
                  std::stable_sort(o.begin(), o.end(), [&g](int a, int b) { return g.node(a) < g.node(b); });
                  for (int q = 0; q < n; ++q) { x[q] = g.node(o[q]); w[q] = g.weight(o[q]); }
                  return nb::make_tuple(to_np(std::move(x)), to_np(std::move(w))); }, "n"_a,
              "(nodes, weights) of the n-point Gauss-Legendre rule on [-1, 1], nodes increasing.");
        m.def("norm2", [](DArr x, nb::object y) {
                  const double *py = nullptr;
                  if (!y.is_none())
                  {
                      DArr ya = nb::cast<DArr>(y);
                      if (ya.shape(0) != x.shape(0)) throw std::invalid_argument("norm2: x and y differ in length");
                      py = ya.data();
                      GilRelease release;
                      return norm2(x.data(), py, x.shape(0));
                  }
                  GilRelease release;
                  return norm2(x.data(), nullptr, x.shape(0)); }, "x"_a, "y"_a = nb::none(),
              "sqrt(x.x + y.y) (y the imaginary part, optional), ordered sums without BLAS.");
        m.def("fft", [](DArr re, nb::object im) {
                  std::vector<std::complex<double>> x(re.shape(0));
                  for (std::size_t i = 0; i < x.size(); ++i) x[i] = re.data()[i];
                  if (!im.is_none())
                  {
                      DArr ia = nb::cast<DArr>(im);
                      if (ia.shape(0) != re.shape(0)) throw std::invalid_argument("fft: re and im differ in length");
                      for (std::size_t i = 0; i < x.size(); ++i) x[i] = {re.data()[i], ia.data()[i]};
                  }
                  std::vector<std::complex<double>> X = fft(x);
                  std::vector<double> xr(X.size()), xi(X.size());
                  for (std::size_t i = 0; i < X.size(); ++i) { xr[i] = X[i].real(); xi[i] = X[i].imag(); }
                  return nb::make_tuple(to_np(std::move(xr)), to_np(std::move(xi))); }, "re"_a, "im"_a = nb::none(),
              "The DFT X_k = sum_j x_j exp(-2 pi i jk/n) as (re, im), numpy.fft.fft's convention (util/fft.hpp).");
        m.def("nearest_points", [](D2 P, D2 Q) {
                  if (P.shape(1) != 2 || Q.shape(1) != 2) throw std::invalid_argument("nearest_points: (n, 2) arrays");
                  std::vector<double> p(P.data(), P.data() + P.shape(0) * 2), q(Q.data(), Q.data() + Q.shape(0) * 2), d;
                  std::vector<int> j;
                  { GilRelease release; nearest_points(p, q, j, d); }
                  return nb::make_tuple(to_np(std::move(d)), to_np(std::move(j))); }, "P"_a, "Q"_a,
              "(distance, index) of the nearest point of P to each point of Q (mesh/point_match.hpp).");
        m.def("nearest_segments", [](D2 X, D2 ring) {
                  if (X.shape(1) != 2 || ring.shape(1) != 2) throw std::invalid_argument("nearest_segments: (n, 2) arrays");
                  std::vector<double> x(X.data(), X.data() + X.shape(0) * 2), r(ring.data(), ring.data() + ring.shape(0) * 2), d;
                  std::vector<int> e;
                  { GilRelease release; nearest_segments(x, r, e, d); }
                  return nb::make_tuple(to_np(std::move(e)), to_np(std::move(d))); }, "X"_a, "ring"_a,
              "(segment, distance) of the nearest segment of the closed polygon `ring` to each point.");
    }

    bind_2d(m);
}
