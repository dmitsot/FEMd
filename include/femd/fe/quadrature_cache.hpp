//
//  quadrature_cache.hpp  --  precomputed ADAPTED basis values and derivatives
//  at the quadrature nodes, in PHYSICAL coordinates (design doc, Section 14).
//
//  Assembly never calls a basis evaluator; it reads these tables.  Layout is
//  flat with the local index innermost:
//      tab[((slot(e)*nq + q)*(nder+1) + m)*nloc_max + k]  =  d^m N_{dof(e,k)} / dx^m  (x_{e,q})
//  where slot(e) = e unless elements share a table (the cells of a uniform mesh, table_slot()).
//  Weights already carry the Jacobian h_e/2.  nloc(e) may be smaller than
//  nloc_max near a boundary (never larger); dof(e,k) for k >= nloc(e) is -1.
//
#ifndef FEMD_FE_QUADRATURE_CACHE_HPP
#define FEMD_FE_QUADRATURE_CACHE_HPP

#include "femd/fe/function_space.hpp"
#include "femd/quadrature/gauss_legendre.hpp"
#include "femd/quadrature/gauss_lobatto.hpp"
#include "femd/util/omp.hpp"
#include <algorithm>
#include <cstddef>
#include <vector>

namespace femd {

class QuadratureCache {
public:
    QuadratureCache() = default;

    /// @brief Tabulate space V against an npts Gauss-Legendre rule, derivatives 0..nder, or with
    ///        lobatto = true the npts Gauss-Lobatto rule (npts >= 2): with a Lobatto nodal basis of
    ///        degree npts-1 its mass matrix is diagonal, the lumped mass.
    QuadratureCache(const FunctionSpace &V, int npts, int nder, bool lobatto = false)
        : nelem_(V.nelem()), nq_(npts), nder_(nder), nloc_max_(V.nloc_max()), lobatto_(lobatto)
    {
        if (lobatto) build(V, GaussLobatto(npts));
        else build(V, GaussLegendre(npts));
    }

    bool lobatto() const { return lobatto_; }

private:
    template <class Rule>
    void build(const FunctionSpace &V, const Rule &rule)
    {
        const Mesh1D &m = V.mesh();
        xq_.assign(static_cast<std::size_t>(nelem_) * nq_, 0.0);
        w_.assign(xq_.size(), 0.0);
        nloc_.assign(nelem_, 0);
        dofs_.assign(static_cast<std::size_t>(nelem_) * nloc_max_, -1);
        pou_.assign(static_cast<std::size_t>(nelem_), 0);
        for (int e = 0; e < nelem_; ++e) pou_[static_cast<std::size_t>(e)] = V.sums_to_one(e) ? 1 : 0;

        // Elements of one table class (FunctionSpace::table_class: the cells of a uniform mesh with
        // the same local basis and the same adaptation to the boundary conditions) have the same
        // tables to the last bit.  A table is stored once per slot: one slot for each class, one
        // for each element without a class.  Classes count only on a mesh that is uniform to
        // rounding, where the weights are the same as well.
        slot_.assign(nelem_, 0);
        std::vector<int> rep;                         // slot -> the element that is tabulated
        {
            std::vector<int> class_slot;
            const bool shared = m.is_uniform_to_rounding();
            for (int e = 0; e < nelem_; ++e)
            {
                const int c = shared ? V.table_class(e) : -1;
                if (c >= 0)
                {
                    if (c >= static_cast<int>(class_slot.size())) class_slot.resize(c + 1, -1);
                    if (class_slot[c] < 0) { class_slot[c] = static_cast<int>(rep.size()); rep.push_back(e); }
                    slot_[e] = class_slot[c];
                }
                else { slot_[e] = static_cast<int>(rep.size()); rep.push_back(e); }
            }
        }
        nslots_ = static_cast<int>(rep.size());
        tab_.assign(static_cast<std::size_t>(nslots_) * nq_ * (nder_ + 1) * nloc_max_, 0.0);

        // Elements are independent and each writes its own slices of the arrays, so
        // they run in parallel, each thread with its own evaluation buffers.
        FEMD_OMP_PARALLEL_IF(detail::parallel_elements(nelem_, nq_))
        {
        std::vector<double> vals, raw;
        FEMD_OMP_FOR
        for (int e = 0; e < nelem_; ++e)
        {
            const std::vector<int> &d = V.element_dofs(e);
            nloc_[e] = static_cast<int>(d.size());
            for (int k = 0; k < nloc_[e]; ++k) dofs_[e * nloc_max_ + k] = d[k];
            double jac = 0.5 * m.cell_size(e);          // one size on a mesh that is uniform to rounding
            for (int q = 0; q < nq_; ++q)
            {
                double x = m.from_reference(e, rule.node(q));
                xq_[e * nq_ + q] = x;
                w_[e * nq_ + q]  = jac * rule.weight(q);
            }
        }
        FEMD_OMP_FOR
        for (int sl = 0; sl < nslots_; ++sl)
        {
            const int e = rep[sl];
            for (int q = 0; q < nq_; ++q)
            {
                V.eval_on_element_ref(e, rule.node(q), nder_, vals, raw);     // (nder+1) x nloc(e), at the exact xi
                for (int mm = 0; mm <= nder_; ++mm)
                    for (int k = 0; k < nloc_[e]; ++k)
                        tab_[idx(e, q, mm, k)] = vals[mm * nloc_[e] + k];
            }
        }
        }
    }

public:
    int nelem()    const { return nelem_; }
    int nq()       const { return nq_; }
    int nder()     const { return nder_; }
    int nloc_max() const { return nloc_max_; }
    int nloc(int e) const { return nloc_[e]; }
    int dof(int e, int k) const { return dofs_[e * nloc_max_ + k]; }
    /// @brief The nloc(e) dofs of element e, contiguous.
    const int *dofs(int e) const { return &dofs_[static_cast<std::size_t>(e) * nloc_max_]; }
    /// @brief Whether the functions of element e sum to one (FunctionSpace::sums_to_one).
    bool sums_to_one(int e) const { return pou_[static_cast<std::size_t>(e)] != 0; }
    double x(int e, int q)      const { return xq_[e * nq_ + q]; }
    double weight(int e, int q) const { return w_[e * nq_ + q]; }
    /// @brief d^m N_{dof(e,k)} / dx^m at node (e,q).
    double basis(int e, int q, int m, int k) const { return tab_[idx(e, q, m, k)]; }
    /// @brief Pointer to the nloc_max contiguous values for (e,q,m): the inner assembly loop.
    const double *basis_row(int e, int q, int m) const { return &tab_[idx(e, q, m, 0)]; }

    const std::vector<double> &nodes()   const { return xq_; }
    const std::vector<double> &weights() const { return w_; }

    /// @brief The slot of the tables of element e.  Two elements with the same slot have the same
    ///        tables and the same weights, to the last bit.
    int table_slot(int e) const { return slot_[e]; }
    /// @brief Number of tables stored: nelem() when no two elements share one.
    int table_slots() const { return nslots_; }

private:
    std::size_t idx(int e, int q, int m, int k) const
    {
        return ((static_cast<std::size_t>(slot_[e]) * nq_ + q) * (nder_ + 1) + m) * nloc_max_ + k;
    }
    int nelem_ = 0, nq_ = 0, nder_ = 0, nloc_max_ = 0, nslots_ = 0;
    bool lobatto_ = false;
    std::vector<double> xq_, w_, tab_;
    std::vector<int> nloc_, dofs_, slot_;
    std::vector<char> pou_;
};

} // namespace femd

#endif // FEMD_FE_QUADRATURE_CACHE_HPP
