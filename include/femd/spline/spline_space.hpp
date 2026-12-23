//
//  spline_space.hpp  --  the B-spline family.
//
//  Built from a grid and a degree.  The knot vector is an implementation detail
//  (KnotVector), the boundary conditions come from the family-agnostic builder,
//  periodicity identifies B_{j+M} with B_j for j < p.  Default continuity is
//  C^{p-1}; `continuity` lowers it everywhere, `continuity_at` at chosen nodes.
//  continuity = 0 spans the same space as LagrangeSpace(p) on a Bernstein
//  basis (design doc, Section 6.1): coefficients are NOT nodal values here.
//
#ifndef FEMD_SPLINE_SPLINE_SPACE_HPP
#define FEMD_SPLINE_SPLINE_SPACE_HPP

#include "femd/fe/function_space.hpp"
#include "femd/spline/knot_vector.hpp"
#include "femd/spline/bspline_basis.hpp"
#include <cmath>
#include <string>
#include <map>
#include <vector>

namespace femd {

class SplineSpace : public FunctionSpace {
public:
    SplineSpace(const Mesh1D &mesh, int degree, const BCSpec &bc = BCSpec::free(),
                int continuity = -1, const std::map<int, int> &continuity_at = {})
        : FunctionSpace(mesh, degree, KnotVector(mesh, degree, bc.periodic ? KnotVector::Flavor::Periodic : KnotVector::Flavor::Open,
                                                 continuity, continuity_at).n_raw()),
          kv_(mesh, degree, bc.periodic ? KnotVector::Flavor::Periodic : KnotVector::Flavor::Open, continuity, continuity_at)
    {
        apply_boundary_conditions(bc);
        build_local_tables();
        // the periodic identification B_{j+M} = B_j, j < p, needs at least p functions per period;
        // with fewer the space built is not periodic
        if (bc.periodic && dim() < degree)
            throw std::invalid_argument("SplineSpace: a periodic space of degree " + std::to_string(degree) + " needs at least " +
                                        std::to_string(degree) + " functions per period, this mesh gives " + std::to_string(dim()) +
                                        "; use more elements or a lower degree");
    }

    const KnotVector &knots() const { return kv_; }

    int raw_dof(int e, int l) const override { return kv_.span(e) - degree() + l; }

    void raw_eval(int e, double x, int nder, double *out) const override
    {
        ders_basis_funs(kv_.knots(), kv_.span(e), x, degree(), nder, out);
    }

    /**
     * @brief Raw basis at the reference coordinate xi of element e.  On a mesh that is uniform to
     *        rounding the knots are taken as whole numbers of cells counted from the left vertex of
     *        the element, and x as (xi + 1)/2: the differences x - t_j the recurrence is made of
     *        are then the same numbers in every cell with the same knot pattern, where in global
     *        coordinates they carry an error eps |x| / h that differs from cell to cell.
     *        Derivatives are scaled by powers of the single cell size (b - a)/n.
     */
    void raw_eval_ref(int e, double xi, int nder, double *out) const override
    {
        if (kpos_.empty()) { FunctionSpace::raw_eval_ref(e, xi, nder, out); return; }
        const int p = degree(), nl = p + 1, sp = kv_.span(e);
        thread_local std::vector<double> lk;                    // the cache is built in parallel
        lk.resize(static_cast<std::size_t>(2 * p + 2));
        for (int i = 0; i < 2 * p + 2; ++i) lk[i] = static_cast<double>(kpos_[sp - p + i] - e);
        ders_basis_funs(lk, p, 0.5 * (xi + 1.0), p, nder, out);
        const double hinv = 1.0 / mesh().cell_size(e);
        double s = 1.0;
        for (int m = 1; m <= nder; ++m)
        {
            s *= hinv;
            for (int l = 0; l < nl; ++l) out[m * nl + l] *= s;
        }
    }

    /// @brief Periodic: B_{j+M} is B_j shifted by one period, identify them for j < p.
    ConstraintOperator make_periodic() const override
    {
        int M = kv_.M(), p = degree();
        std::vector<ConstraintOperator::Row> rows(M);
        for (int j = 0; j < M; ++j)
        {
            rows[j].push_back(std::make_pair(j, 1.0));
            if (j < p) rows[j].push_back(std::make_pair(j + M, 1.0));
        }
        return ConstraintOperator(raw_dim(), std::move(rows));
    }

    /// @brief Greville abscissae of the RAW functions (the natural coefficient locations).
    std::vector<double> greville_raw() const
    {
        std::vector<double> g(raw_dim());
        for (int j = 0; j < raw_dim(); ++j) g[j] = kv_.greville(j);
        return g;
    }

    double raw_coordinate(int i) const override { return kv_.greville(i); }
    bool raw_partition_of_unity() const override { return true; }

    /// @brief Greville abscissa of each ADAPTED function (== dof_coordinates()).
    std::vector<double> greville() const { return dof_coordinates(); }

private:
    KnotVector kv_;
    std::vector<long long> kpos_;     // knot j as a number of cells from a (uniform-to-rounding meshes only)

    /// On a mesh that is uniform to rounding: the knots as whole cell counts, and the classes of
    /// elements that share their tables (same knot pattern, same adaptation).
    void build_local_tables()
    {
        const Mesh1D &m = mesh();
        if (!m.is_uniform_to_rounding()) return;
        const std::vector<double> &t = kv_.knots();
        const double a = m.a(), h = m.h();
        std::vector<long long> pos(t.size());
        for (std::size_t j = 0; j < t.size(); ++j)
        {
            const double r = (t[j] - a) / h;
            pos[j] = std::llround(r);
            if (std::abs(r - static_cast<double>(pos[j])) > 1e-6) return;     // not a vertex: keep the global evaluation
        }
        kpos_ = std::move(pos);
        const int p = degree();
        build_table_classes([&](int e, std::vector<double> &key) {
            const int sp = kv_.span(e);
            for (int i = 0; i < 2 * p + 2; ++i) key.push_back(static_cast<double>(kpos_[sp - p + i] - e));
        });
    }
};

} // namespace femd

#endif // FEMD_SPLINE_SPLINE_SPACE_HPP
