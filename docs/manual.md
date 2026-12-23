# FEMd 1.0 manual

FEMd is a Finite Element Library for problems in one and two space dimensions, designed to run simulations efficiently on modern personal computers. Its core is header-only C++17 and is used from Python through bindings. The user provides a domain, a polynomial degree and boundary conditions, writes the equations in weak form using inner products, and FEMd does the rest. The design follows the FEniCS project, so FEniCS users will find the form language and the workflow familiar.

In one dimension the basis functions can be B-splines of any degree and continuity, classical Lagrange elements or discontinuous (DG) elements. Boundary conditions such as Dirichlet, Neumann, clamped, periodic and Robin are built into the basis, and banded, cyclic and FFT solvers exploit the structure of the resulting matrices.

In two dimensions FEMd generates its own meshes. The triangular mesh generator produces Delaunay meshes with a guaranteed minimum angle, holes and boundary markers, and a mesh can be refined locally, smoothed or coarsened. Structured and mapped meshes of triangles or quadrilaterals are also available, and meshes can be imported from Gmsh. On these meshes FEMd provides continuous $P_k$ elements on triangles and $Q_k$ elements on quadrilaterals of any degree. It also provides vector-valued and mixed spaces for systems such as the Stokes and Navier-Stokes equations, and Raviart-Thomas, Nédélec and discontinuous Galerkin elements for mixed methods, electromagnetics and conservation laws. The boundary conditions in 2D are Dirichlet, natural, periodic and slip. Solutions can be written to VTK files for visualization in ParaView.

On a rectangle FEMd also has tensor-product spaces, built from two one-dimensional spaces, with B-splines or Lagrange elements in each direction. Their matrices are never assembled in two dimensions, and problems with constant coefficients are solved exactly by transforms and banded solves along the lines of the grid ([Section 13](#13-tensor-product-spaces-on-rectangles)).

Both dimensions share the same form language, with symbolic Jacobians for nonlinear problems. The solvers include sparse direct factorizations, preconditioned Krylov methods (CG, GMRES and LGMRES), Newton and Newton-Krylov iterations, implicit and explicit Runge-Kutta time steppers, and sparse eigenvalue solvers. Any other scheme can be built from the same pieces. OpenMP parallelism is optional.

FEMd was designed and developed by D. Mitsotakis. The first version of the Delaunay mesh generator was developed in C in collaboration with T. Katsaounis. The code has been tested and used by the developer only on macOS.

**How to cite.** If you use FEMd in your work, please cite the technical report, D. Mitsotakis, *FEMd: a finite element library*, 2026, [doi:10.5281/zenodo.23289708](https://doi.org/10.5281/zenodo.23289708), and the software, [doi:10.5281/zenodo.23289658](https://doi.org/10.5281/zenodo.23289658). The second DOI always points to the latest release, and each release has a DOI of its own on that page.

This is the user manual. Every function and class is documented in the [API reference](reference/index.md).

---


## 1. Installation

Requirements: a C++17 compiler, Python 3.10 or later, NumPy and SciPy. FFTW is optional and enables the FFT solver backend. Matplotlib is optional and is used by the plot methods and the examples.

Download the repository from GitHub, with `git clone` or with Code > Download ZIP, and install it from its folder:

```bash
cd FEMd
pip install .                      # builds the C++ extension, installs `femd`
```

Run `pip install .` again after changing anything under `include/`, `python/src/` or `python/femd/`. Editing your own scripts or the examples needs no reinstall. `pip` installs into the Python it belongs to, so run it from the environment your notebook kernel uses, then restart the kernel.

`fd.__version__` gives the installed version, for example `python -c "import femd; print(femd.__version__)"`. The C++ header `femd/version.hpp` has the same number as `FEMD_VERSION`.

**Rounding on different compilers.** A compiler may merge a product and the addition that follows it into one fused operation, which rounds once instead of twice. Clang and GCC both do so where the processor has the instruction, as on Apple silicon. In the kernels where the rounding decides a property that the library promises, such as the derivative of a constant being exactly zero or a conserved mass staying at rounding level ([Section 7.7](#77-tolerances-round-off-and-conservation)), FEMd keeps the products apart on both compilers, so these results agree between them. Elsewhere the last bits of a result can differ from one compiler or machine to another. With GCC, `pip install . -C cmake.define.FEMD_STRICT_FP=ON` builds the whole library without fused operations. It is not the default, because the sparse factorizations are slower without them.

### 1.1 OpenMP

```bash
brew install libomp                                  # macOS only; Linux compilers ship OpenMP
pip install . -C cmake.define.FEMD_OPENMP=ON       # the extension with OpenMP (and threaded FFTW if present)
```

```python
fd.has_openmp()          # True for such a build
fd.set_num_threads(4)    # threads for the parallel loops; fd.get_num_threads()
```

OpenMP speeds up both 1D and 2D computations.

**When a loop goes parallel.** Each parallel loop stays on one thread until its size passes a threshold, 4096 by default, so small problems do not pay the cost of starting threads. `fd.omp_threshold()` returns the value. The size is measured per loop.

| loop | parallel when | for example |
|---|---|---|
| assembly in 1D and 2D, quadrature tables | elements (or cells) × quadrature points > 4096 | cubic splines with 5 points, above about 820 elements. $P_2$ triangles, above about 600 cells |
| evaluation and location at points | points > 4096 | `u.at` at 5000 points |
| matrix-vector products, sums and products of matrices, sparsity patterns | rows > 4096 | a matrix of dimension 5000 |
| GMRES and LGMRES | unknowns > 4096 | their inner products are ordered sums, so the iterates are the same for any number of threads |
| the Arnoldi vectors of `fd.eigs` | unknowns > 4096 | |
| several right-hand sides of a banded solver, `S.solve(B)` | unknowns × (columns - 1) > 4096 | an array with 8 columns for a 1D matrix of dimension 1000 |
| the operators, load vectors, point values and solvers of a tensor-product space ([Section 13](#13-tensor-product-spaces-on-rectangles)) | unknowns, or quadrature points, of the rectangle > 4096 | the lines of one direction are transformed or solved in parallel, with the same bits for any number of threads |
| the vector updates and inner products of CG, and the vector updates of `fd.ERK`, `fd.SSPRK` and `fd.IRK` | unknowns > $2^{20}$, about $10^6$ | the matrix-vector product of CG goes parallel from 4096 rows |
| the solves with the sparse Cholesky factor | unknowns > 8192 | the mass solve of each explicit Runge-Kutta stage |
| the sparse Cholesky factorization | unknowns > 8192 | the factorization of a mass matrix |
| the sparse LU factorization and its solves | unknowns > 8192 | a Navier-Stokes Jacobian |
| the pivoting $LDL^T$ factorization and its solves | unknowns > 8192 | a Stokes or Helmholtz matrix |

`fd.set_num_threads(k)` sets how many threads a parallel loop uses. It does not change the threshold, which is fixed when the library is built. To change it, rebuild with the new value, for example 2048:

```bash
pip install . -C cmake.define.FEMD_OPENMP=ON -C cmake.define.CMAKE_CXX_FLAGS="-DFEMD_OMP_THRESHOLD=2048"
```

Restart the Python kernel afterwards. `fd.omp_threshold()` then reports the new value. The value stays in the build folder, so a later `pip install .` keeps it. To return to 4096, rebuild with an empty flag:

```bash
pip install . -C cmake.define.FEMD_OPENMP=ON -C cmake.define.CMAKE_CXX_FLAGS=""
```

The solves with a sparse Cholesky factor, $L y = b$ and $L^T x = y$, are sequential by nature, since each unknown needs the ones before it. They run in parallel through the elimination tree of the factor. The tree is cut into independent subtrees, which are solved concurrently. The nodes above them hold the long columns. They first gather what the subtrees owe them, in parallel. Then they are swept as dense blocks (supernodes, cut into chunks of at most 32 columns), and the rows of each block are shared between the threads.

The solves with the sparse LU factors run in parallel the same way. They use the elimination tree of the pattern of $L + U$, which holds the dependencies of both sweeps whatever pivots were taken. The top of the tree is swept by rows in blocks, and the rows of a block gather their entries in parallel.

The multifrontal LU factorization also runs in parallel. Independent subtrees of its supernodal tree are factored concurrently, and the dense updates of the top fronts are shared between the threads. The factors are the same for any number of threads. The sparse Cholesky factorization runs in parallel the same way, with the same factor for any number of threads. A new factorization also finds the stored zeros, builds the graph of its ordering and analyzes the pattern in parallel, with the same result for any number of threads. The minimum degree elimination itself is sequential. The pivoting $LDL^T$ factorization and its solves run in parallel the same way. Each front's pivots are chosen by one thread, so the pivots, the factor and the solution are the same for any number of threads.

Two things to know.

- **Set NumPy's BLAS to one thread** when OpenMP threads are used, `OPENBLAS_NUM_THREADS=1` (or `MKL_NUM_THREADS=1`, or `threadpoolctl`), in the environment before Python starts. Otherwise the two thread pools compete for the cores, and assembly can run slower than on one thread.
- **One OpenMP runtime per process.** On macOS the build links Homebrew's `libomp`. A Python environment that loads another runtime (conda's MKL brings Intel's) can fail with "OMP: Error #15". Build and run in an environment with one runtime.

The C++ kernels also release the GIL, whether or not OpenMP is on, so Python threads assembling different forms run at the same time.

## 2. Quick start

Solve $-u'' + u = f$ on $(0, 1)$ with $u(0) = 0$ and $u(1) = 1$, where $f = (\pi^2 + 1)\sin \pi x + x$ so that the exact solution is $u = x + \sin \pi x$, with cubic splines on 20 elements:

```python
import numpy as np
import matplotlib.pyplot as plt
import femd as fd
from femd import D, dx

grid = np.linspace(0, 1, 21)
V = fd.SplineSpace(grid, 3, bc="dirichlet", left=0.0, right=1.0)
u, v = fd.TrialFunction(V), fd.TestFunction(V)
f = (np.pi**2 + 1) * fd.sin(np.pi * fd.x) + fd.x

uh = fd.solve(D(u) * D(v) * dx + u * v * dx, f * v * dx)

xs = np.linspace(0, 1, 401)
print(np.max(np.abs(uh(xs) - (xs + np.sin(np.pi * xs)))))
plt.plot(xs, uh(xs))
```

The space is a grid, a degree and the boundary conditions, here with their values ([Section 3](#3-spaces-in-one-dimension), [Section 4](#4-boundary-conditions)). The weak form $\int_0^1 (u'v' + uv)\,dx = \int_0^1 f v\,dx$ is written as it reads ([Section 6](#6-forms)), and `fd.solve` assembles it, factors the matrix and solves ([Section 7](#7-solving)). The result `uh` is a `Function`: `uh(x)` evaluates it and `uh(x, 1)` gives its derivative ([Section 5](#5-functions)).

## 3. Spaces in one dimension

The spaces of this section live on an interval, given by its grid. Spaces on triangle and quadrilateral meshes are in [Section 11](#11-spaces-in-two-dimensions).

### 3.1 `SplineSpace(grid, degree, bc="free", continuity=None, continuity_at=None, left=None, right=None)`

B-splines of degree $p$ on the grid, $C^{p-1}$ across every interior vertex by default (`continuity=None`), the maximal smoothness for the degree: $C^1$ for quadratic and $C^2$ for cubic splines. `continuity=k` lowers the global continuity to $C^k$. `continuity_at={node: k}` lowers it at chosen interior nodes only. `continuity=0` spans the same space as `LagrangeSpace` on a different (Bernstein) basis.

`left=` and `right=` give the values of the boundary conditions built in at the two ends, zero by default ([Section 4](#4-boundary-conditions)).

Every `k` must be an integer in $[0, p-1]$, and every node an interior one, `1..nelem-1`. Anything else raises. In particular `continuity=-1` is refused rather than read as the default. A discontinuous space is `DGSpace` ([Section 3.6](#36-dgspacegrid-degree-bcfree-basislegendre)), whose forms carry the interior facet terms `dS`, `jump` and `avg`. Leave `continuity` out for the default $C^{p-1}$.

The coefficients of a spline Function are **not** point values. `V.dof_coordinates()` gives the Greville abscissa each coefficient is associated with, and `u(x)` evaluates the function.

### 3.2 `LagrangeSpace(grid, degree, bc="free", nodes="equispaced", left=None, right=None)`

Classical $C^0$ nodal elements. Coefficients **are** the values at the nodes `V.nodes()`, so `u.interpolate(f)` is just `f` at the nodes. `left=` and `right=` give the values of the boundary conditions built in at the two ends, zero by default ([Section 4](#4-boundary-conditions)).

The nodes of each element are $p+1$ equally spaced points by default. `nodes="lobatto"` puts them at the $p+1$ Gauss-Lobatto points instead. Use `nodes="lobatto"` from about $p = 5$. The space, and so the Galerkin solution, is the same either way. Only the basis differs, and for $p \le 2$ the two node sets coincide. The equispaced basis interpolates badly at high degree and leads to worse-conditioned matrices. The same option exists on 2D meshes ([Section 11.1](#111-p_k-elements-on-triangles)).

Derivatives of any order, `u(x, k)`, are the exact derivatives of the basis functions in each element. A form on this $C^0$ space takes only `D(u, 1)` ([Section 6.5](#65-higher-derivatives)).

### 3.3 Dimension

`V.dim` is the number of degrees of freedom, and it is **not** the number of grid points. For $n_e$ elements:

| | free | one end constrained by $k$ functionals | periodic |
|---|---|---|---|
| splines, $C^{p-1}$ | $n_e + p$ | $-k$ per end | $n_e$ |
| Lagrange | $n_e p + 1$ | $-k$ per end | $n_e p$ |

### 3.4 Non-uniform grids

Any strictly increasing grid works, for both families and all boundary conditions. Nothing in the library assumes equal elements. `V.mesh` is the 1D mesh the space was built on, and two of its members describe the element widths.

| member | returns | meaning |
|---|---|---|
| `V.mesh.is_uniform` | bool | `True` when all elements have the same width. It is measured from the grid points (to a relative $10^{-10}$), not assumed. |
| `V.mesh.h(e)` | float | The width $x_{e+1} - x_e$ of element `e`, for `e` from 0 to `V.nelem - 1`. It works on any grid. |

```python
V = fd.SplineSpace(np.linspace(0, 1, 21), 3)
V.mesh.is_uniform                    # True
V.mesh.h(0)                          # 0.05

W = fd.SplineSpace([0, 0.1, 0.3, 0.6, 1.0], 3)
W.mesh.is_uniform                    # False
[W.mesh.h(e) for e in range(4)]      # [0.1, 0.2, 0.3, 0.4]
```

Uniformity matters for the transform solver backends of [Section 7](#7-solving) and for the transform solvers of tensor-product spaces ([Section 13.2](#132-solvers)), which need equal elements.

**Grids that are uniform to rounding.** When every grid point is $a + i\,(b - a)/n$ up to the rounding of the coordinates, as for a grid from `np.linspace`, `V.mesh.is_uniform_to_rounding` is `True` and the space uses the single width $(b - a)/n$ for every element. The basis functions are then tabulated once for each kind of cell and the table is repeated, where a kind is a knot pattern together with its adaptation to the end conditions. Cubic splines with Dirichlet ends have 7 kinds at any number of cells. The interior rows of a matrix with constant coefficients are equal to the last bit, a periodic one is circulant to rounding, and the assembly of such a matrix computes one element matrix for a whole run of equal cells. The result is the matrix of element-by-element assembly, bit for bit. A coefficient that varies from cell to cell is integrated cell by cell as before.

### 3.5 `ProductSpace(*fields)`

Several spaces on one mesh, numbered together by position so that the coupled matrix stays banded. Each field keeps its own degree and boundary conditions, so `ProductSpace(fd.SplineSpace(grid, 3, bc="dirichlet"), fd.LagrangeSpace(grid, 2, bc=("free", "neumann")))` is fine. The one restriction is that the fields are either all periodic or all non-periodic. The constructor raises `ValueError` for a mix. `P.split(x)` and `P.gather(parts)` move between the global vector and per-field vectors. [Section 6.6](#66-coupled-systems) shows the forms.

### 3.6 `DGSpace(grid, degree, bc="free", basis="legendre")`

Discontinuous piecewise polynomials of degree $p \ge 0$. Every element carries its own $p + 1$ functions, so `V.dim` is $n_e (p+1)$ and a function has two values at every interior vertex. The elements are coupled only through the facet terms of a DG formulation, written with `dS`, `jump` and `avg` ([Section 6.10](#610-interior-facets-ds-jump-avg)).

```python
V = fd.DGSpace(grid, 2)                         # Legendre basis: diagonal mass matrix
V = fd.DGSpace(grid, 3, basis="lobatto")        # nodal at the Gauss-Lobatto points
V = fd.DGSpace(grid, 0, bc="periodic")          # piecewise constants, finite volumes
```

- **`basis="legendre"`** (the default) is $P_0, \dots, P_p$ mapped to each element, with $P_l(1) = 1$. It is orthogonal, so the mass matrix is diagonal with entries $h_e/(2l+1)$.
- **`basis="lobatto"`** is the Lagrange basis on the $p+1$ Gauss-Lobatto points of each element, $p \ge 1$. The coefficients are the values at the nodes, and the two end nodes of an element are its traces.
- **`bc`** is `"free"` or `"periodic"`. Nothing is built into a DG space, so boundary data enter weakly through `ds`. Periodicity leaves the basis alone and adds the seam between the last and the first element as an interior facet. The matrices are then cyclic, and the cyclic solvers apply.

Derivatives `D(u, k)` are taken element by element, at any order (zero above $p$). The half-bandwidth is $2p+1$, since a facet couples two neighboring elements. `V.interpolate(f)` works element by element, at the Gauss points (Legendre) or at the Gauss-Lobatto nodes (Lobatto). The Lobatto interpolant samples the element ends, so at a vertex where $f$ jumps both elements get the one value $f$ has there, while the Legendre interpolant reproduces the jump.

### 3.7 The space protocol and `FunctionSpace`

Every space states what it is through three attributes, which the form compiler reads instead of testing types.

| attribute | `SplineSpace` | `LagrangeSpace` | `DGSpace` |
|---|---|---|---|
| `family` | `"spline"` | `"lagrange"` | `"dg"` |
| `tdim` | 1 | 1 | 1 |
| `broken` | `False` | `False` | `True` |

`fd.FunctionSpace(mesh, family, degree, **options)` builds a space by family name, so code can take the family as a parameter.

```python
V = fd.FunctionSpace(grid, "spline", 3, bc="dirichlet")     # = fd.SplineSpace(grid, 3, bc="dirichlet")
V = fd.FunctionSpace(grid, "spline", 3, bc="dirichlet", left=0.0, right=1.0)   # with the boundary values
V = fd.FunctionSpace(grid, "dg-lobatto", 2)                 # = fd.DGSpace(grid, 2, basis="lobatto")
```

Given a `Mesh2D` or a `QuadMesh` instead of a grid, `fd.FunctionSpace(mesh, "lagrange", k)` builds the $P_k$ or $Q_k$ space of [Section 11](#11-spaces-in-two-dimensions). On triangles the families `"DG"`, `"RT"` and `"N1curl"` give `fd.DGSpace2D`, `fd.RTSpace` and `fd.N1curlSpace` ([Section 11.4](#114-raviart-thomas-nédélec-and-broken-p_k)). These spaces have `tdim` 2, and their `family` is `"lagrange"`, `"dg"`, `"RT"` or `"N1curl"`.

## 4. Boundary conditions

```python
bc="free"                              # nothing built in (default)
bc="dirichlet"                         # u = 0 at both ends
bc=("dirichlet", "neumann")            # per end
bc=("free", fd.Robin(1.0, 0.5))        # left natural, right: u + 0.5 u' = 0 built in
bc="clamped"                           # u = u' = 0
bc=fd.Derivative(2)                    # u'' = 0 built in
bc="even"                              # splines: reflection at a wall, the odd derivatives vanish
bc=("odd", "free")                     # splines: the even derivatives vanish at the left end
bc="periodic"
```

Each end takes its own condition, given as a pair such as `("dirichlet", "neumann")`. What is built in is always homogeneous. Data are added in one of two ways.

- **Natural data** (an end left `"free"`) enter the right-hand side through `ds`, [Section 6.4](#64-boundary-terms).
- **Data on a built-in condition** are given to the space or to `fd.solve`. They are lifted ([Section 4.1](#41-lifting-step-by-step)).

```python
V = fd.SplineSpace(grid, 3, bc=("dirichlet", "free"), left=1.0)   # u(0) = 1, built in, with its value
u, v = fd.TrialFunction(V), fd.TestFunction(V)
a = D(u)*D(v)*dx
L = f*v*dx + g*v*ds("right")           # u'(1) = g, natural
uh = fd.solve(a, L)                    # the value comes from the space, and is lifted
```

**`left` and `right`.** They carry the values of the conditions built into the space. `left` is for the left end of the grid, $x = a$ (the first grid point), and `right` for the right end, $x = b$ (the last one). Both default to `None`, which means zero data. So `bc="dirichlet"` alone gives $u(a) = u(b) = 0$, and an end without a value keeps homogeneous data. What a value means depends on the condition built in at that end.

| condition at that end | `left=` or `right=` | condition imposed |
|---|---|---|
| `"dirichlet"` | a number $g$ | $u = g$ |
| `"neumann"` | a number $g$ | $u' = g$ |
| `"clamped"` | a pair $(g_0, g_1)$ | $u = g_0$ and $u' = g_1$ |
| `fd.Robin(alpha, beta)` | a number $g$ | $\alpha u + \beta u' = g$ |
| `fd.Derivative(m)` | a number $g$ | $u^{(m)} = g$ |
| `"free"` | not allowed | natural data enter through `ds` |
| `"periodic"` | not allowed | the two ends are identified |

A value at an end with nothing built in raises `ValueError` when the space is made. With a derivative condition (Neumann, Robin, `Derivative`) and nonzero data, the data must also appear in the boundary term of the weak form ([Section 4.1](#41-lifting-step-by-step)).

**Reflection conditions.** `"even"` and `"odd"` are conditions of a `SplineSpace` for a solution that continues across the end by reflection, as at a wall. `"even"` (also `"symmetric"`) builds in $u^{(m)} = 0$ for every odd $m$ below the degree, and `"odd"` (also `"antisymmetric"`) for every even $m$ below the degree, the value included. For cubic splines these are $u' = 0$, and $u = u'' = 0$. A solution with that symmetry is approximated at the optimal order. A solution without it is not, since the extra conditions do not hold for it. For cubics `"even"` is the space of `"neumann"`, and for quadratics `"odd"` is the space of `"dirichlet"`. They are meant with zero data, and each end may have its own, as in `("even", "odd")`. Since they impose conditions on derivatives strongly, the warning of [Section 6.8](#68-the-strong-versus-natural-warning) appears when such a space is used with a second-order operator, and here that is intended. On a uniform grid the matrices of these spaces are diagonalized by sine and cosine transforms up to a change of a few functions next to each end, which the solvers of tensor-product spaces use ([Section 13.2](#132-solvers)).

**Where the data are given.** Boundary values given to the space are used by every `fd.solve`, `fd.newton` and `fd.IRK` on it and by `V.lift()`, so they are written once. Values given to a call instead, `fd.solve(a, L, left=1.0)`, apply to that call only. They replace all the data of the space, so an end the call leaves out gets zero data. `V.boundary_data` shows what the space holds. A callable of $t$ is data in time for `fd.IRK` ([Section 7.6](#76-implicit-runge-kutta-time-stepping-and-algebraic-systems)). With data, the unknown of `fd.newton` and `fd.IRK` is a Function of `V.unconstrained`, which can hold them.

### 4.1 Lifting, step by step

`fd.solve` writes $u = u_0 + u_g$. The lift $u_g$ satisfies the conditions with the data, and $u_0 \in V$ solves $a(u_0, v) = L(v) - a(u_g, v)$. The lift lives outside $V$, in `V.unconstrained`, the space with the same grid, degree and continuity and nothing built in. Its coefficients are the raw coefficients of $V$, so `V.prolongate(c)` is a vector of `V.unconstrained`. The same steps by hand:

```python
ug = V.lift(left=1.0)                  # a Function of V.unconstrained
A  = fd.form(a).assemble()
b  = fd.form(L).assemble() - fd.form(a).action(ug).assemble()   # L(v) - a(ug, v)
uh = A.solver().solve(b, lift=ug)      # V.prolongate(c) + ug, a Function of V.unconstrained
```

`fd.form(a).action(w)` is the linear form $a(w, v)$, with the trial function replaced by the Function `w`. A Function of any space on the interval may appear in a form on $V$. One on the same grid is read at the quadrature nodes directly, and one on another grid is evaluated there.

**A derivative condition built in with nonzero data still needs its boundary term.** Integrating $-u''$ by parts leaves $u'(b)v(b) - u'(a)v(a)$, and a test function vanishes only at an end where $u$ itself is prescribed. So with `bc=("dirichlet", "neumann")` and $u'(1) = g$, the right-hand side is still `f*v*dx + g*v*ds("right")`, and the built-in version buys nothing over `"free"`. Built-in Robin $\alpha u + \beta u' = g$ likewise needs $u'(a) = (g - \alpha u(a))/\beta$ substituted into the boundary term. This is why the strong-versus-natural warning ([Section 6.8](#68-the-strong-versus-natural-warning)) recommends `"free"` for these conditions. Built-in derivative conditions pay off for higher-order operators, for instance clamped ends of a beam, where the conditions are essential.

## 5. Functions

```python
u = fd.Function(V)                     # zero; the name "u" is read from the variable
u.project(f)                           # L2 projection of a callable, returns u
u.interpolate(f)                       # interpolation at the dof coordinates (nodes / Greville points)
u.vector                               # NumPy array, writable in place
u(x), u(x, k)                          # value, k-th derivative at points
u.at_quad(Q, k)                        # values at the quadrature nodes of a cache
u.copy()
u.project_to(W), u.interpolate_to(W)   # a new Function in another space W (Section 5.4)
```

`u(x)` returns an array, even for a single point. A point outside the grid raises `IndexError`.

`u.project(f)` and `u.interpolate(f)` take a callable `f(x)`, a number, or an expression in `fd.x`, numbers, Constants and Functions. In `u.interpolate(fd.sin(np.pi*fd.x) + v**2 + fd.D(v, 1))` the Function `v` may live on another grid, and it is evaluated at the dof coordinates of `u`. Test and trial functions are not allowed. `u.interpolate` also takes an array of values at `V.dof_coordinates()`. `u.project(f, npts)` takes an array of values at `V.cache(npts).nodes()`, with `npts = V.degree + 2` by default.

### 5.1 What `u.vector` is

`u.vector` holds the coefficients $c_j$ of the expansion

$$u_h(x) = \sum_{j=0}^{\dim V - 1} c_j\, N_j(x),$$

one entry per degree of freedom, indexed exactly as the rows and columns of every matrix on `V`. It is what a solve returns and what a form reads. Assigning to it, `u.vector = a`, keeps the array `a` as it is and checks that it is one-dimensional with `V.dim` entries.

Whether a coefficient is a *value* depends on the family.

- **Lagrange.** The basis is interpolatory, $N_j(x_i) = \delta_{ij}$, so $c_j$ is the value of $u_h$ at node $j$. Thus `u.vector[j] == u(V.dof_coordinates()[j])`, and `u.interpolate(f)` is just `f(V.dof_coordinates())`.
- **Splines.** The basis is not interpolatory. B-splines are overlapping positive bumps. Several are nonzero at any point, and none equals one at a node. So $c_j$ is a **weight**, not a value. `u(x)` blends the $p+1$ weights whose bumps cover $x$. Each weight is loosely located at its Greville abscissa $\gamma_j$, `V.dof_coordinates()[j]`. The polygon through $(\gamma_j, c_j)$ shadows the curve without touching it.
- **DG.** With `basis="legendre"` the coefficients are Legendre coefficients per element, not values. With `basis="lobatto"` they are the values at the Gauss-Lobatto nodes of each element, two at every interior vertex.

So plot a spline solution by evaluating it, `u(xs)`, never by plotting `u.vector`. Set it from data with `u.project(f)` (L2 projection) or `u.interpolate(f)` (collocation at the Greville abscissae, a banded solve), not by writing samples into the vector. Compare two solutions through `u1(xs)` and `u2(xs)`, or through their vectors only when both live in the same space. Everything *linear* in the discretization acts on `u.vector` directly, which is why a time stepper can work there. `u.assign(u + dt*k)` is exactly `u.vector + dt*k.vector`.

### 5.2 Arithmetic and `assign`

**Arithmetic is symbolic.** `u + 0.5*dt*k` is an expression, not a Function. It can be used in a form, passed to `assign`, or converted with `np.asarray`.

```python
w.assign(u + 0.5*dt*k)                 # evaluate a linear combination into w
u += dt * k.vector                     # in-place on the array
np.abs(u - v)                          # a linear combination converts to an array on demand
z = fd.Function(V, u + v)              # a new Function from a linear combination
w.assign(u * v)                        # ValueError: not linear, use project
```

Do not write `u = u + dt*k` in a loop: each iteration would wrap the previous expression, and the tree grows without bound. Write `u.assign(u + dt*k)`.

### 5.3 Names

The name is read from the source line at construction. So `eta = fd.Function(V)` is named `"eta"`, also in tuple assignments. Several `fd.Function` calls on one line, as in `a, b = fd.Function(V), fd.Function(V)`, need Python 3.11 or later. Older versions raise a `ValueError` there, so pass the names. Also pass the name, as in `fd.Function(V, "eta")`, where it cannot be read. At a bare interpreter prompt the Function is named `"w"`, with a warning. A call nested inside a larger expression raises a `ValueError`. The name is what `repr` shows and what the keyword override in `assemble` uses.

### 5.4 Moving a Function to another space

Some tasks need a Function of `V` expressed in another space `W`. Examples are a coupled system with fields of different degree, a solution carried to a finer grid, and a spline field written out on a Lagrange space.

```python
uW = u.project_to(W)                   # L2 projection, a Function in W named like u
uW = u.interpolate_to(W)               # collocation at W.dof_coordinates()
T  = W.transfer_matrix(V)              # the operator, assembled and factored once
T  = W.transfer_matrix(V, kind="interpolate")
uW = T(u)                              # Function in, Function out
cW = T @ u.vector                      # array in, array out
fd.Function(W).project(u)              # the same as u.project_to(W)
```

**The projection is exact.** It solves $M_W c_W = B c_V$ with the mixed mass matrix $B_{ij} = \int N^W_i N^V_j$ over the interval of $W$. When the grids differ, the integrand is a polynomial only between consecutive points of the union of the two grids, so $B$ is integrated there, with $\lfloor (p_V+p_W)/2 \rfloor + 1$ Gauss points per piece. A rule on the elements of $W$ alone cannot do this. The result is the true $L^2$ projection, $\left(u - u_W, v\right) = 0$ for every $v$ in $W$, and it conserves $\int u$ whenever constants lie in $W$. `fd.mixed_mass(W, V)` returns $B$ as a `scipy.sparse` matrix.

**Interpolation** solves $C c_W = E c_V$ with $C = N^W(\xi)$ and $E = N^V(\xi)$ at the dof coordinates $\xi$ of $W$. For a Lagrange target $C$ is the identity and nothing is solved. It is cheaper to build, but it is neither optimal in $L^2$ nor conservative.

Both reproduce $u$ to round-off whenever $V \subset W$. Examples are a refined grid, a higher degree with the same continuity (`continuity=p-1` for the target of a $C^{p-1}$ space of degree $p$), a spline into a Lagrange space of the same degree on the same grid, or a periodic space into a free one. Raising the degree of a spline space with default continuity is *not* nested, since the target is smoother.

**Boundary conditions.** The target's built-in conditions hold by construction. If the source violates one of them, for instance a free Function moved into a Dirichlet space, the result is the projection onto the constrained space and departs from $u$ near that end. A warning names the condition and the defect. Pass `check=False` to silence it. A non-periodic source moved into a periodic space is checked for $u(a) = u(b)$ the same way.

**Intervals.** The interval of `W` must lie inside that of `V`, so restricting a Function to a subinterval works and extending one does not.

**Cost.** `project_to` and `interpolate_to` build and factor a new operator on every call. In a loop build `T = W.transfer_matrix(V)` once. Applying it costs much less than building it. `T.toarray()` gives the dense operator, since $M_W^{-1}B$ is not sparse even though $B$ is. `T.rhs` and `T.lhs` hold the two sparse factors.

## 6. Forms

### 6.1 Symbols and measures

```python
u = fd.TrialFunction(V)                # the unknown, becomes the column index
v = fd.TestFunction(V)                 # the test function, becomes the row index
w = fd.Function(V)                     # a known field, read live at assembly
D(u), D(u, k)                          # derivatives, k up to the continuity + 1 (any k on a DGSpace)
fd.x                                   # the coordinate
fd.sin, fd.cos, fd.exp, fd.log, fd.tanh, fd.sqrt   # pointwise functions of known fields and x
fd.sinh, fd.cosh, fd.sech, fd.abs, fd.sign         # more of them; the derivative of fd.abs is fd.sign
fd.max_value(a, b), fd.min_value(a, b)             # pointwise max and min, written with fd.abs
dx                                     # the interval measure; dx(quad_degree=n) overrides the rule
dx(scheme="lobatto")                   # the Gauss-Lobatto rule, a diagonal mass on Lobatto nodes
ds, ds("left"), ds("right")            # endpoint evaluation, for natural conditions with data
dS, jump(u), avg(u), u('-'), u('+')    # interior facets, Section 6.10
```

`dx(n)` needs $n \ge 1$. On a 2D mesh `ds(marker)` raises a `ValueError` when no side of the mesh carries the marker, rather than integrating over nothing.

### 6.2 Compiling and assembling

```python
a = fd.form((D(u)*D(v) + u*v) * dx)    # rank 2 -> Matrix
L = fd.form(fd.sin(fd.x) * v * dx)     # rank 1 -> vector
E = fd.form((w*w + D(w)*D(w)) * dx)    # rank 0 -> float

A = a.assemble()                       # a constant form is assembled once and cached
b = L.assemble()
e = E.assemble()                       # uses w.vector as it is now
e = E.assemble(w=other)                # keyword override by name, for this call
```

Rank is decided by which symbols appear. A form must be linear in the test and trial functions, so `u*u*v` and `fd.sin(v)` are rejected. Nonlinearity in known fields is unrestricted: `w*D(w)*v`, `fd.sin(w)*v`, `fd.exp(D(w))*v`.

**What assembly does.** `fd.form` splits the expression into terms. Each term has a test function (and a trial function for rank 2), a derivative code, a measure and a *coefficient*. The coefficient is the part made of known fields, constants and coordinates, for instance $u_1\,\partial_x u_1 + u_2\,\partial_y u_1$ in the convection term of Navier-Stokes. Assembling evaluates each coefficient at the quadrature points and hands it to the C++ kernels. The kernels multiply it by the basis functions and the weights and add the products into the vector or matrix.

The coefficient is evaluated in C++ too. The expression tree is compiled once into a short program (`Integrand`), with one instruction per node and the values of the fields at the points as inputs. The program runs over the points in parallel and gives the same bits for any number of threads. Complex field values (the complex-step derivative, [Section 7.2](#72-newtons-method)) go through the same programs in complex arithmetic. They follow NumPy's rules for products, powers and the elementary functions, with $|z| = \mathrm{sign}(\mathrm{Re}\, z)\, z$ and $\mathrm{sech}\, z = 1/\cosh z$. The fields and the kernels are real and linear, so they act on the real and the imaginary parts separately.

Since 0.5 the whole assembly of a form is one C++ call, `FormAssembler1D` in 1D (`forms/assembler_1d.hpp`) and `FormAssembler2D` in 2D (`forms/assembler_2d.hpp`). Both evaluate the coefficients with the same `Integrand` programs. The form is compiled once into its point sets, the fields read at each of them, and its terms with their programs. Each `assemble()` passes the current coefficient vectors and `Constant` values to C++. C++ then evaluates the fields and the coefficients and runs the kernels, with no Python in the loop and without the GIL. So several threads can assemble the same form with different data at the same time. The derivative terms of `jacobian()` are built once per field and reuse their compiled form. In 2D the position in the matrix of every entry of the element matrices is found once per group of terms and kept, so a matrix assembled again from the same form (a Jacobian at each Newton step) adds its entries without searching for them, and the mirror positions behind the symmetry test of a square matrix are kept with its pattern. Complex field values (rank 0 and 1) are assembled in C++ too.

`fd.set_compiled_integrands(False)` switches to the term-by-term Python driver, which evaluates the coefficients with NumPy. `fd.compiled_integrands()` reads the switch. Both paths do the same left-to-right sums and products and give the same numbers, except for rounding in three cases. These are a 2D field whose derivatives are read by some groups of terms and not others, an elementary function that libm (`std::pow` and the others) and NumPy round differently, and a rank-0 `dS` form in 1D, whose facets NumPy sums pairwise.

### 6.3 Jacobians

For a rank-1 form, `R.jacobian(w)` is the matrix $\partial R/\partial w$, obtained by symbolic differentiation of the coefficient tree and exact to round-off. `R.jacobian("w")` by name also works.

### 6.4 Boundary terms

A natural condition with data is a boundary term. For $-u''+u=f$ with $u'(1) + u(1) = g$:

```python
f = (1 + np.pi**2) * fd.cos(np.pi * fd.x)         # data as an expression in fd.x (or a Function)
a = fd.form((D(u)*D(v) + u*v) * dx + u*v * ds("right"))
L = fd.form(f * v * dx + (-1.0) * v * ds("right"))
```

Data enter a form as an expression in `fd.x`, as a `Function`, as a number or as a `fd.Constant` ([Section 6.9](#69-constants)). A plain Python callable is not accepted and raises `TypeError`. Project it into a `Function` first if it has no closed form.

`ds` has no meaning on a periodic space, and a form with it raises `ValueError`.

**Robin data in general.** For $\alpha u + \beta\,\partial u/\partial n = c$ at an end, where $\partial u/\partial n$ is the outward derivative ($u'$ at the right end, $-u'$ at the left end), add `(alpha/beta)*u*v*ds(end)` to the bilinear form and `(c/beta)*v*ds(end)` to the right-hand side, the same at both ends. With $\alpha/\beta > 0$ the problem is well posed. Written with $+u'$ at the left end instead, the boundary term changes sign and the matrix can become indefinite, which `Auto` then solves with a pivoted LU ([Section 7](#7-solving)).

### 6.5 Higher derivatives

`D(u, k)` is allowed when the space is $C^{k-1}$, so cubic splines take `D(u, 2)` and `D(u, 3)`, Lagrange only `D(u, 1)`. A `DGSpace` takes any order, element by element ([Section 3.6](#36-dgspacegrid-degree-bcfree-basislegendre)). Fourth-order operators are therefore primal on splines:

```python
V = fd.SplineSpace(grid, 3, bc="clamped")          # u = u' = 0 are essential here
a = fd.form(D(u, 2) * D(v, 2) * dx)                 # u''''
```

### 6.6 Coupled systems

```python
P = fd.ProductSpace(U, W)
(u1, u2), (v1, v2) = fd.TrialFunctions(P), fd.TestFunctions(P)
a = fd.form((D(u1)*D(v1) + u1*v1 + u2*v1 + D(u2)*D(v2) + u2*v2 + u1*v2) * dx)
A = a.assemble(); A.symmetric = True                # the assembler cannot see block symmetry
sol = A.solver().solve(L.assemble())                # a ProductFunction
c1, c2 = sol.split()                                # per-field Functions
W_ = fd.Function(P)                                  # a ProductFunction on P, one global vector (or fd.Functions(P))
W_.project([f1, f2])                                 # set it field by field, L2 projection (or interpolate)
(w1, w2) = W_                                        # its components for forms
```

The same system can be built one block at a time. A form whose test and trial functions come from two different spaces assembles to a `RectMatrix`. It is stored in FEMd's compressed sparse row format, and its products, transpose and algebra run in C++. `fd.block` puts the blocks together into one banded `Matrix` on the `ProductSpace`:

```python
u, phi = fd.TrialFunction(U), fd.TestFunction(U)
w, psi = fd.TrialFunction(W), fd.TestFunction(W)
A = fd.form((D(u)*D(phi) + u*phi) * dx).assemble()     # U x U, a Matrix
B = fd.form(w*phi * dx).assemble()                      # U <- W, a RectMatrix, U.dim x W.dim
C = fd.form(D(u)*psi * dx).assemble()                   # W <- U
M = fd.form((D(w)*D(psi) + w*psi) * dx).assemble()     # W x W
K = fd.block([[A, B], [C, M]])                          # on ProductSpace(U, W), banded
P = K.space
sol = K.solver().solve(P.gather([f1, f2]))              # a ProductFunction
uh, wh = sol.split()
```

Blocks are assembled by the same kernels as the product form and give the same matrix to round-off. They are the natural route when the blocks are reused on their own, for instance a coupling `B` applied in a splitting scheme, or `B.T` in a Schur complement. `fd.block` measures the symmetry of the result, so `[[A, B], [B.T, M]]` with symmetric `A` and `M` is solved by Cholesky without setting the flag by hand. `None` or `0` marks a zero block. Field $I$ must use the same space as test space in row $I$ and as trial space in column $I$.

The two spaces of a rectangular form must share the grid. Across grids, use `fd.mixed_mass(W, V)`, which integrates the mass coupling exactly on the union of the two grids ([Section 5.4](#54-moving-a-function-to-another-space)).

### 6.7 Quadrature

The rule is inferred per form from the polynomial degree of its terms. So $u\,u_x\,v$ at $p=3$ gets 5 points and is exact. A non-polynomial function, of the data ($\sin x$) or of a field ($\sin u$), counts as a polynomial of degree $p+1$. This is its interpolant of degree $p$ plus the leading term of the remainder. So $f\,v$ is integrated exactly for degree $2p+1$, and an error norm $(u_h - u)^2$ for degree $2p+2$, which is what the square of the leading error term needs. This is the lowest rule that leaves the convergence order and the measured errors unchanged. Raise it with `dx(quad_degree=n)`, or `dx(n)`, when the data vary on a scale below the mesh. In 1D $n$ is the number of Gauss points per element. On a 2D mesh it is the degree of exactness ([Section 12.2](#122-the-form-language-in-2d)). In 1D a form uses one Gauss rule for all its `dx` terms, the largest that any term needs or asks for.

To use one rule in every form of a code, call `fd.set_quadrature_degree(n)` once. Every form made afterwards then takes $n$ on all its measures, as if each carried `quad_degree=n`. A measure with its own `quad_degree=` still wins, `dx(scheme="lobatto")` is not affected, and forms made earlier keep their rule. `fd.set_quadrature_degree(None)` returns to the inferred rules, and `fd.quadrature_degree()` reads the setting. Each form builds its own quadrature caches at its first assembly and keeps them.

**Lumped mass.** `dx(scheme="lobatto")` integrates with the Gauss-Lobatto rule instead, and `dx(n, scheme="lobatto")` with $n \ge 2$ points per element. Without $n$ the rule has $p+1$ points, where $p$ is the highest degree of the term's test and trial spaces. These points are the nodes of `LagrangeSpace(grid, p, nodes="lobatto")`, so on that space `u*v*dx(scheme="lobatto")` is exactly diagonal. This is the lumped mass. `V.mass_matrix(lumped=True)` returns the same matrix. On the other spaces it returns the row sums of the mass matrix, $d_i = \sum_j M_{ij}$, on the diagonal. A diagonal matrix is solved by the `Diagonal` backend, so an explicit time stepper needs no factorization. The rule is exact to degree $2p-1$, so the lumped mass is not the exact $\int u v$, but the eigenvalues of $-u''$ keep their order $2p$. `mass_matrix(lumped=True)` raises `ValueError` when a row sum is not positive. This happens for equispaced Lagrange nodes at $p = 8$ and from $p = 10$. On a 2D mesh it is the tensor Gauss-Lobatto rule on quadrilaterals, so `u*v*dx(scheme="lobatto")` is exactly diagonal on a $Q_k$ space with `nodes="lobatto"`, and `mass_matrix(lumped=True)` works the same way ([Section 12.3](#123-matrices-and-solvers)). Triangles have no such rule.

```python
V = fd.LagrangeSpace(grid, 4, bc="dirichlet", nodes="lobatto")
u, v = fd.TrialFunction(V), fd.TestFunction(V)
M = fd.form(u*v*dx(scheme="lobatto")).assemble()     # diagonal
M = V.mass_matrix(lumped=True)                       # the same matrix
```

### 6.8 The strong-versus-natural warning

Compiling a symmetric form of order $2k$ on a space that has a derivative condition of order $\ge k$ built in emits a warning. Such a condition is natural for this operator, but the space imposes it strongly. Use `"free"` for the classical treatment. There is no warning for `"clamped"` under `D(u,2)*D(v,2)`, since $u'$ is essential there.

### 6.9 Constants

A plain number in a form is fixed when the form is compiled. `fd.Constant` is a number whose value is read when the form is assembled, as a Function's coefficients are. It is the time in a source term, or a parameter swept without recompiling.

```python
t = fd.Constant(0.0)                               # named "t" after the variable
L = fd.form(fd.exp(-t) * fd.sin(np.pi * fd.x) * v * dx)
t.assign(0.5); b = L.assemble()                    # at t = 0.5
b = L.assemble(t=0.7)                              # this call only, t stays 0.5
```

A Constant can appear anywhere a number can: in rank 0, 1 and 2 forms, inside `fd.sin` and the other pointwise functions, in Jacobians (its derivative is zero), and in `assign` of a linear combination, `w.assign(u + dt*k)` with `dt` a Constant. `L.constants` lists the names. A form that contains a Constant is never cached, since its value can change between assemblies. Name inference works as for Functions ([Section 5.3](#53-names)), except that it never fails. A Constant whose name cannot be read is named `"c"`, with no error or warning. `fd.Constant(0.0, "t")` names it explicitly.

### 6.10 Interior facets: `dS`, `jump`, `avg`

This section is about 1D meshes. On triangles the same measure and restrictions work with the facet normal, see [Section 12.9](#129-discontinuous-galerkin-on-triangles).

`dS` is the measure of the interior facets, which in 1D are the vertices between elements, plus the seam of a periodic space. On a facet every broken quantity has two values. `u('-')` is the value from the left element and `u('+')` from the right one, and

$$\mathrm{jump}(u) = u^- - u^+, \qquad \mathrm{avg}(u) = \tfrac12\left(u^- + u^+\right).$$

The outward normal of the left element is $+1$, so $\mathrm{jump}(u)$ is also the jump times that normal. An upwind flux for $a > 0$ is `a*u('-')`, and a Lax-Friedrichs flux is `avg(F) + 0.5*alpha*jump(u)`.

Upwind DG for $u_t + u_x = 0$, periodic:

```python
V = fd.DGSpace(grid, 2, bc="periodic")
u, v, w = fd.TrialFunction(V), fd.TestFunction(V), fd.Function(V)
M = fd.form(u*v*dx)
R = fd.form(w*D(v)*dx - w('-')*jump(v)*dS)          # (w, v_x) - sum over facets of w^- [v]
irk = fd.IRK(M, R, dt, "gauss", 3)
```

Symmetric interior penalty for $-u'' = f$, with $u(0) = u(1) = 0$ imposed weakly (Nitsche), $\sigma$ of order $p^2/h$:

```python
V = fd.DGSpace(grid, p)
u, v = fd.TrialFunction(V), fd.TestFunction(V)
a = fd.form(D(u)*D(v)*dx
            + (-avg(D(u))*jump(v) - avg(D(v))*jump(u) + sigma*jump(u)*jump(v)) * dS
            + (-D(u)*v - D(v)*u + sigma*u*v) * ds("right")
            + ( D(u)*v + D(v)*u + sigma*u*v) * ds("left"))
```

Both converge at order $p + 1$ in $L^2$, and the upwind scheme conserves $\int u$ to round-off across the seam. Measure the mass as `fd.form(w*dx).assemble()`. Summing `M @ c` gives $\int u \sum_i N_i$, which is not the mass for the Legendre basis, since it is not a partition of unity.

**Systems.** `dS` works on a `ProductSpace` too. Each field is restricted, jumped and averaged on its own, and a term may couple any two fields. The shallow water equations $h_t + m_x = 0$, $m_t + \left(m^2/h + g h^2/2\right)_x = 0$ with a Lax-Friedrichs flux:

```python
V = fd.DGSpace(grid, 2, bc="periodic")
W = fd.ProductSpace(V, V)
(h, m), (a, b) = fd.TrialFunctions(W), fd.TestFunctions(W)
q = fd.Functions(W, name="q")
qh, qm = q
F1, F2 = qm, qm**2/qh + 0.5*g*qh**2
M = fd.form(h*a*dx + m*b*dx)
R = fd.form(F1*D(a)*dx + F2*D(b)*dx
            - (avg(F1) + 0.5*alpha*jump(qh))*jump(a)*dS
            - (avg(F2) + 0.5*alpha*jump(qm))*jump(b)*dS)
rk = fd.SSPRK(M, R, dt, limiter=fd.TVBLimiter(W))    # or fd.IRK(M, R, dt), with the exact Jacobian
```

When a field of a `ProductSpace` is discontinuous, its half-bandwidth covers the coupling of neighboring elements through the facets, so the banded and cyclic solvers still apply. A product of continuous fields keeps the band of one element.

- **Rules.** Restrictions and `jump`/`avg` belong only in `dS` terms. In a `dS` term the test and trial functions must be restricted, and so must a Function of a broken space or a derivative. A Function of a continuous space may appear unrestricted, since its value is single-valued.
- **Nonlinear fluxes.** Restricted Functions differentiate like any other, so `R.jacobian(w)`, `fd.newton` and `fd.IRK` get the exact Jacobian of a flux such as `avg(0.5*w**2) + 0.5*alpha*jump(w)`.
- **Continuous spaces.** `dS` works on them too. `jump(u)` is then zero and `jump(D(u))` is the derivative jump, the continuous interior penalty term.
- **Symmetry.** A facet term that mixes sides clears the symmetric flag, even when the whole form is symmetric, as for interior penalty. `A.classify()` measures it, and `A.symmetric = True` then lets `Auto` pick Cholesky.

## 7. Solving

```python
solve = A.solver()                     # Auto: chosen from the structure of the matrix (below)
solve = A.solver("fft")                # a transform backend: Circulant when periodic, else Sine or Cosine (below)
solve = A.solver("dst")                # Sine, also "sine". "dct" or "cosine" is Cosine
solve = A.solver("dense")              # pivoted dense LU, for checks
k = solve.solve(b)                     # a Function in A's space
X = solve.solve(B)                     # B of shape (n, k): k right-hand sides, an (n, k) array
solve.solve(b, into=k)                 # write into an existing Function
solve.solve(b, lift=ug)                # V.prolongate(c) + ug, Section 4.1
y = A @ x                              # banded matvec, a Function in A's space
A.matvec(x, out=y_buf)                 # the same into a buffer you keep, for inner loops
uh = fd.solve(a, L)                    # assemble, lift the space's boundary values, solve
A.tocsr()                              # scipy.sparse, for anything else
```

| backend | requires | cost per solve |
|---|---|---|
| `Diagonal` | a diagonal matrix | $O(N)$, a division |
| `SymBand` | symmetric positive definite (`Auto` falls back to a pivoted `Band` LU otherwise) | $O(Np)$ |
| `Band` | none (no pivoting, fine for diffusion and mass terms) | $O(Np)$ |
| `SymCyclic`, `Cyclic` | periodic space | $O(Np)$ |
| `Circulant` | periodic, uniform grid, constant coefficients, FFTW | $O(N\log N)$ |
| `Sine`, `Cosine` | not periodic, symmetric, uniform grid, constant coefficients, a basis with one function per cell (splines, $P_1$) | $O(N\log N)$ |
| `Dense` | none | $O(N^3)$ factor |

`Auto` chooses a backend from the structure of the assembled matrix rather than from the space. Entries below $10^{-14}$ times the largest entry count as zero, so the quadrature round-off of an orthogonal basis is not mistaken for structure. Then

- only the diagonal remains: `Diagonal` (the Legendre DG mass matrix),
- entries across the periodic seam: `SymCyclic` or `Cyclic`,
- otherwise `SymBand` or `Band`, even on a periodic space (the Lobatto DG mass, any form without facet or wrap coupling).

The banded backends factor the band the entries reach, not the band the space reserves. A DG space reserves $2p+1$ for facet terms, while a mass matrix only reaches $p$ (Lobatto) or 0 (Legendre). `Auto` picks a Cholesky backend (`SymBand` or `SymCyclic`) when the `symmetric` flag is set. If the Cholesky refuses the matrix, `Auto` falls back to a pivoted LU (below). It never picks `Circulant`. An explicit backend counts every nonzero, so `A.solver("diagonal")` refuses a matrix with any off-diagonal entry. Measuring costs one pass over the band per `solver()` call.

**Matrices that are not positive definite.** `Auto` factors at once. A symmetric matrix that is not positive definite, such as the Helmholtz operator $-u'' - k^2 u$ or a boundary term of the unstable sign, is refused by the Cholesky and solved by a banded LU with partial pivoting instead. A pivot-free `Band` LU that meets a zero pivot is redone with pivoting too. `solve.pivoted` tells whether that happened. With periodic corners the fallback is a pivoted LU too, and `solve.backend` is then `Cyclic`. An explicit `SymBand` or `SymCyclic` raises an error on such a matrix instead of returning NaN.

**The FFT backend checks the matrix first.** On a periodic space `A.solver("fft")`, the same as `"circulant"`, computes how far the matrix is from the circulant generated by its first column and refuses it above a relative defect of $10^{-10}$, since the FFT would otherwise invert a different matrix. The refusal names the cause: a non-uniform grid (with the range of element widths), periodic Lagrange of degree 2 or more, splines with reduced continuity or `continuity_at`, a coefficient that varies in $x$, or a coupled `ProductSpace`. Round-off in a uniform grid passes. Only the check for a periodic space comes before it, and the check for FFTW after it. `A.is_circulant()` and `fd.has_fftw()` tell you whether `Circulant` will work. `A.symbol()` gives the eigenvalues of a circulant operator, the discrete dispersion relation, without needing FFTW (it uses FEMd's own FFT, `util/fft.hpp`).

**Sine and cosine backends.** On a space that is not periodic, a symmetric matrix with constant coefficients on a uniform grid has the same stencil in every interior row. It differs from a matrix that a sine or a cosine transform diagonalizes only in a few rows and columns at its two ends. `A.solver("dst")`, the same as `"sine"`, and `A.solver("dct")`, the same as `"cosine"`, solve with two transforms and a small correction for the ends by the Sherman-Morrison-Woodbury formula. Any combination of Dirichlet, free, clamped, Robin and reflection ends works, since everything is measured from the entries of the matrix. On such a space `"fft"` takes `Sine` when an end has a Dirichlet, clamped or odd condition and `Cosine` otherwise, and `solve.backend` tells which. Both are exact for either kind of end, and the matching choice keeps the correction well conditioned. `"circulant"` is the periodic backend alone and refuses a space that is not periodic.

The basis must have one function per cell, so splines of any degree and $P_1$ elements qualify. Lagrange elements of degree 2 or more, a graded grid, a variable coefficient and a nonsymmetric matrix are refused, with the cause in the message. So is a matrix with fewer than $8p + 6$ unknowns, where $p$ is its half-bandwidth (30 for cubic splines). A pure stiffness matrix with free ends is singular and is refused as well. The two backends need no FFTW, and `Auto` never picks them. In one dimension the banded Cholesky is the faster solver. These backends are the kernel of the solvers of tensor-product spaces ([Section 13.2](#132-solvers)). `solve.refine` is the number of steps of iterative refinement per solve. It is chosen when the solver is built so that the backward error is at rounding level, and it is 0 on a grid that is uniform to rounding. `solve.trig_info()` returns the stencil, the eigenvalues, the sizes of the two end blocks, the defect from the stencil and the backward error.

**Several right-hand sides.** `solve.solve(B)` with an array of shape $(n, k)$ solves for its $k$ columns and returns an $(n, k)$ array. The columns are solved in parallel, each with the bits of the single solve. `into=` and `lift=` need one right-hand side. The solvers of a `SparseMatrix` on a 2D mesh take such an array too.

A singular system, for instance a coupled periodic problem whose operator annihilates $(c, -c)$, gives garbage from every backend. Well-posedness is the user's to check. The direct solvers do say when it shows: `solve` gives a `RuntimeWarning` when the solution is not finite, or so large that $\|A\|_1 \|x\|_\infty > 10^{14} \|b\|_\infty$. That ratio is at most about the condition number, so a well-posed problem does not reach it, while a pure Neumann problem, a missing boundary condition or a pressure that is not pinned does. The solves inside `fd.newton`, `fd.IRK` and `fd.eigs` are not checked, as those report a singular matrix themselves.

### 7.1 Krylov solvers

```python
x, info = fd.gmres(A, b, M=A0.solver())        # left-preconditioned GMRES(30)
x, info = fd.lgmres(A, b, M=A0)                # LGMRES(20, 2); a Matrix M is factored once
x, info = fd.gmres(lambda y: ..., b, M=lambda r: ...)   # any operator, any preconditioner
```

GMRES and LGMRES come from the vendored `csnewton`. `fd.cg(A, b, M=None)` is preconditioned conjugate gradients for a symmetric positive definite `A`, in 1D and 2D. `A` is a `Matrix`, a 2D `SparseMatrix`, an `fd.block` system, anything with `.matvec`, or a callable. `M` is `None`, a `LinearSolver`, a `Matrix` or `SparseMatrix` (factored once), anything with `.solve`, or a callable $r \mapsto M^{-1} r$. The whole iteration runs in C++ when `A` is a `Matrix` or a `SparseMatrix` and `M` is `None`, a `LinearSolver`, a `Matrix`, a sparse Cholesky factor or a sparse `Preconditioner` (`A.preconditioner("ilu0")`, `"ssor"`, `"jacobi"`). Otherwise each application calls back into Python.

For GMRES and LGMRES, `tol` bounds $\|M^{-1} r\| / \|M^{-1} b\|$, the left-preconditioned relative residual, so it does not depend on how $M$ is scaled. For CG it bounds the true relative residual $\|b - Ax\| / \|b\|$. The default is `tol=1e-10` for all three. `info.residual` is the true $\|b - Ax\| / \|b\|$, recomputed at the end, and a `RuntimeWarning` is issued when `tol` is not met. The solution is a Function or `ProductFunction` when `A` knows its space.

In 1D a direct banded solve is already $O(Np)$. A Krylov solver pays only when an exact factorization is unavailable or expensive and a cheap preconditioner is close to the operator. Examples are a variable coefficient preconditioned by the constant-coefficient operator (19 iterations where plain GMRES stalls), a coupled system preconditioned by its factored diagonal blocks, and an FFT solve preconditioning a nearly circulant matrix.

### 7.2 Newton's method

A nonlinear problem is written as a **residual**, a form linear in the test function: find $u$ with $R(u; v) = 0$ for every $v \in V$. Newton's method solves $J(u)\,\delta = -R(u)$ and updates $u \leftarrow u + s\,\delta$, where $J = \partial R / \partial u$ is the Jacobian and $s \le 1$ the step length.

```python
V = fd.SplineSpace(grid, 3, bc=("dirichlet", "free"), left=1.0)   # u(0) = 1, with the space
v = fd.TestFunction(V)
u = fd.Function(V.unconstrained)                        # the unknown, holding the initial guess
R = fd.form((D(u)*D(v) + u**3*v - f*v) * dx - g*v*ds("right"))   # u'(1) = g, natural
info = fd.newton(R, u)                                  # u(0) = 1 from the space; u is updated in place
```

Each iteration of `fd.newton` does four things.

1. It assembles the residual vector $r = R(u)$.
2. It assembles the exact Jacobian `R.derivative(u).assemble()`, a banded `Matrix` in 1D and a `SparseMatrix` in 2D ([Section 7.3](#73-the-exact-jacobian)).
3. It solves $J\,\delta = -r$ with the matrix's `solver(backend)`, a banded or cyclic direct solve at $O(Np)$ in 1D and a sparse factorization in 2D.
4. It halves $s$, starting from 1, until $\|R(u + s\,\delta)\| \le (1 - 10^{-4} s)\,\|R(u)\|$ (Armijo backtracking), then takes the step.

It stops when $\|R\| \le \max(\text{tol}, \text{rtol}\,\|R(u_0)\|)$, with $\|\cdot\|$ the Euclidean norm of the residual vector.

**Complex-step Newton, without forming the Jacobian.** With `linear="gmres"` (or `"lgmres"`) and `jv="complex-step"`, step 2 is skipped. Each Newton system is solved by GMRES, which needs only products $J v$, and each product is one evaluation of the residual at a complex field, $J v = \mathrm{Im}\, R(u + i h v)/h$ with $h = 10^{-20}$, exact to rounding since nothing is subtracted. The method and its convergence are analyzed in D. Mitsotakis, *The complex-step Newton method and its convergence*, Numerische Mathematik 157 (2025) 993–1021, [doi:10.1007/s00211-025-01471-w](https://doi.org/10.1007/s00211-025-01471-w). With `precond=None` no Jacobian matrix is formed at all. The default, `precond="frozen"`, assembles and factors $J$ at the first iterate to precondition GMRES. `precond="linear"` factors only its constant-coefficient part ([Section 7.5](#75-newton-krylov)). The line search and the boundary data work as in the direct mode.

```python
info = fd.newton(R, u, linear="gmres",     # GMRES for each Newton system
                 jv="complex-step",        # J v = Im R(u + i h v) / h, no Jacobian formed
                 precond=None)             # no preconditioner: free of any Jacobian matrix
```

With `line_search=False` as well, it takes the same Newton steps as `fd.csnewton` when the Krylov settings agree ([Section 7.5](#75-newton-krylov)). `examples/example2.ipynb` compares a complex-step solve with the direct one.

| argument | default | meaning |
|---|---|---|
| `tol`, `rtol` | `1e-10`, `0` | absolute and relative stopping tolerances on $\|R\|$ |
| `maxiter` | `50` | Newton iterations |
| `line_search` | `True` | Armijo backtracking. `False` gives the classical full step |
| `backend` | `"Auto"` | the direct solver, as in `Matrix.solver` |
| `left`, `right`, `dirichlet` | `None` | data on the conditions built into $V$, `left=` and `right=` in 1D, `dirichlet=` in 2D ([Section 7.4](#74-boundary-data-and-coupled-systems)) |
| `linear`, `jv`, `precond`, `krylov_tol`, `restart`, `krylov_maxiter`, `cs_h` | `"direct"`, `"assembled"`, `"frozen"`, `1e-8`, `30`, `1000`, `1e-20` | Newton-Krylov ([Section 7.5](#75-newton-krylov)) |
| `verbose`, `warn` | `False`, `True` | print each iteration, warn when not converged |

The result is a `NewtonInfo` with `converged`, `iterations`, `residuals` (the norm at every iterate, the first one initial), `steps` (the line-search step lengths), `linear_iterations` and `message` (why it stopped early, if it did). The residual history shows the quadratic convergence of an exact Jacobian. For $-u'' + u^3 = f$ above, with cubic splines on 32 elements:

    ||R||: 6.9e+01  3.5e+00  8.8e-01  1.4e-01  6.2e-03  1.4e-05  7.2e-11

The line search matters away from the solution. For $10^{-3} u'' = \tanh(u) - f$ started at $u = 3$, the full Newton step overshoots and diverges, while the damped iteration converges. Near the solution the full step is accepted, so the line search costs nothing there.

`fd.newton` refuses instead of guessing. A singular Jacobian, a residual that is not finite along the Newton direction, or a line search that cannot reduce $\left\| R \right\|$ before the step falls below $2^{-30}$ ends the iteration with the reason in `info.message` and a `RuntimeWarning`, and `u` is left at the last good iterate.

### 7.3 The exact Jacobian

```python
J = R.derivative(u)              # a rank-2 Form: d R / d u, not yet assembled
A = J.assemble()                 # the same as R.jacobian(u), a RectMatrix for u in V.unconstrained
Jd = J.action(d).assemble()      # J applied to a Function d, matrix-free
A = R.jacobian(w, w=U)           # at the coefficient vector U, leaving w.vector untouched
Jc = R.derivative(u, part="constant").assemble()   # only the terms whose coefficient has no Function
```

The Jacobian is symbolic. The form compiler differentiates each term with respect to the field and its derivatives, with the product rule and the chain rule through `sin`, `cos`, `exp`, `log`, `tanh`, `sinh`, `cosh`, `sech`, `sqrt`, `abs`, `max_value`, `min_value` and powers, so it is exact and assembled with the same quadrature as the residual.

- **Where it is evaluated.** At the current `u.vector`. A keyword override, `R.jacobian(w, w=U)` or `J.assemble(w=U)`, evaluates it at another vector without changing the Function. This is how the Jacobian of a right-hand side $f(U)$ is taken at several stage values ([Section 7.6](#76-implicit-runge-kutta-time-stepping-and-algebraic-systems)).
- **Its trial space.** The space of `u` by default. For `u` in `V.unconstrained`, `space=V` gives the square Jacobian on $V$, the one Newton needs when $u$ carries boundary data. When the trial space differs from the test space, the result is a `RectMatrix`. This is the case for a field of another space on the same grid, and for `u` in `V.unconstrained` without `space=V`.
- **Several fields.** With respect to a `ProductFunction` it differentiates with respect to every field, and the result is a banded `Matrix` on the `ProductSpace`.
- **Its constant part.** `part="constant"` keeps the terms whose coefficient does not depend on any Function, the linear constant-coefficient part of the operator. It is assembled once and makes a good preconditioner.

### 7.4 Boundary data and coupled systems

Data on a built-in condition work as for `fd.solve` ([Section 4.1](#41-lifting-step-by-step)). The unknown is a Function of `V.unconstrained`, written $u = u_g + P c$ with $c \in V$ and $P$ = `V.prolongate`. The lift $u_g$ = `V.lift()` carries the values given with the space. Values given to `fd.newton` as `left=` and `right=` replace them. Newton moves $c$ only, so the data hold exactly at every iterate. The initial guess is whatever `u` holds, reduced to $V$ by subtracting $u_g$ and interpolating. Without data, `u` may be a Function of $V$ itself. On a 2D mesh `dirichlet=` takes the place of `left=` and `right=` ([Section 12.1](#121-boundary-conditions)). The unknown may then be a Function of any 2D space, `RTSpace` and `N1curlSpace` included. It may also be a `ProductFunction` of a 2D `ProductSpace` $W$, of $W$ itself when no field carries data and of `W.unconstrained` otherwise. In 2D an unknown in `V.unconstrained` given no data, neither with the space nor in the call, keeps the boundary values it already holds. In 1D its boundary values are then set to zero.

A built-in derivative condition with nonzero data still needs its `ds` term in `R`, since the test functions do not vanish there ([Section 4.1](#41-lifting-step-by-step)).

A coupled system uses a `ProductFunction`:

```python
V = fd.SplineSpace(grid, 3, bc="dirichlet")
W = fd.LagrangeSpace(grid, 3, bc=("dirichlet", "free"))
P = fd.ProductSpace(V, W)
U = fd.Functions(P, "U")
a, b = U                                      # its fields, for the form
p, q = fd.TestFunctions(P)
R = fd.form((D(a)*D(p) + a*b*p - p + D(b)*D(q) + b**3*q - a*q) * dx)
fd.newton(R, U)                               # U.vector is updated; U.split() gives the fields
```

Boundary data on the fields work in the same way. The unknown is then a `ProductFunction` of `P.unconstrained`. The data are those given with the fields, or `left=` and `right=` given to `fd.newton`. Each of these is a list with one entry per field, `None` for a field without data, as in `P.lift`. Newton moves the free coefficients of $P$ only, so the data of every field hold exactly at every iterate. All the `jv=` and `precond=` options of [Section 7.5](#75-newton-krylov) work on systems, and so does `fd.residual_function`.

```python
V = fd.SplineSpace(grid, 3, bc="dirichlet", left=1.0, right=2.0)
W = fd.LagrangeSpace(grid, 3, bc=("dirichlet", "free"), left=1.0)
P = fd.ProductSpace(V, W)
U = fd.Functions(P.unconstrained, "U")        # can hold the data of both fields
a, b = U
p, q = fd.TestFunctions(P)
R = fd.form((D(a)*D(p) + a*b*p - p + D(b)*D(q) + b**3*q - a*q) * dx)
fd.newton(R, U)                               # a(0) = 1, a(1) = 2 and b(0) = 1 at every iterate
fd.newton(R, U, left=[1.0, 1.0], right=[2.0, None])   # the same data given in the call
```

### 7.5 Newton-Krylov

`linear="gmres"` or `"lgmres"` solves the same Newton systems by Krylov iteration, with the Jacobian-vector product chosen by `jv=`:

| `jv=` | $J v$ from | cost per product |
|---|---|---|
| `"assembled"` (default) | $J$ assembled each step, banded kernel | one assembly per Newton step |
| `"exact"` | the action of `R.derivative(u)` on $v$, matrix-free | one rank-1 assembly |
| `"complex-step"` | $\mathrm{Im}\, R(u + ihv)/h$, $h = 10^{-20}$, exact to round-off | one complex residual |
| `"fd"` | a one-sided difference | two residuals, $O(\sqrt{\varepsilon})$ accurate |

`precond=` chooses the left preconditioner. The default, `"frozen"`, is the Jacobian at the first iterate. It is factored again when a Krylov solve takes more than `max(5, restart // 2)` iterations. `"linear"` is `R.derivative(u, part="constant")`, factored once. `"jacobian"` factors the Jacobian at every step, for testing. `None` means no preconditioner. A `LinearSolver` or a callable is used as given, and a `Matrix` is factored at every Newton step. `krylov_tol` bounds the preconditioned relative residual of each linear solve ([Section 7.1](#71-krylov-solvers)).

The complex step needs a residual that is analytic in $u$. Every operation of the form language is analytic except `fd.abs`, `fd.sign`, `fd.max_value` and `fd.min_value`. These four are evaluated so that the complex step still gives their derivative away from their kinks. A residual form evaluates at complex field values directly. `R.assemble(u=z)` with a complex `z` gives a complex vector. For a system that is not a form, `fd.csnewton(F, x0, M=None)` runs the vendored complex-step Newton-Krylov solver on any NumPy function `F` that accepts complex arrays.

`fd.residual_function(R, u)` turns a residual form into such a function, for `fd.csnewton` or any other solver that works on plain arrays (`scipy.optimize.root`, a Newton loop of your own). It returns three things. `F` is the residual as a function of the free coefficients $c$ of $V$. It evaluates the form at the field $u = u_g + P c$, where the lift $u_g$ carries the boundary data, as `fd.newton` does internally. `c0` is the initial guess, taken from `u`. `set_u` writes a solution back into `u`. `F` accepts complex $c$ and leaves `u` alone. The boundary data come from the space, or from `left=`, `right=` (1D) and `dirichlet=` (2D) given to `fd.residual_function`, which replace those of the space. Like `fd.newton`, `fd.residual_function` itself first writes the boundary data into `u`.

```python
F, c0, set_u = fd.residual_function(R, u)
c, info = fd.csnewton(F, c0)            # matrix free: J v = Im F(c + i h v) / h
set_u(c)                                # u = u_g + P c, the boundary data included
```

The complex-step mode of `fd.newton` ([Section 7.2](#72-newtons-method)) does the same without leaving the form: `fd.newton(R, u, linear="gmres", jv="complex-step", precond=None, line_search=False)` takes the same Newton steps as `fd.csnewton` when the Krylov settings agree. Their defaults differ. `fd.newton` has `krylov_tol=1e-8`, `restart=30` and `krylov_maxiter=1000`, and `fd.csnewton` has `krylov_tol=1e-6`, `restart=20` and `krylov_maxiter=200`.

In 1D the direct solve is already $O(Np)$, so `linear="direct"` is usually the fastest. A Krylov solve pays when the Jacobian is expensive to assemble or to factor and a cheap operator is close to it.

### 7.6 Implicit Runge-Kutta time stepping and algebraic systems

`fd.newton` handles one unknown Function in one residual form. Two more entry points cover what does not fit that shape.

**`fd.IRK`** advances a semi-discrete system $M u' = f(t, u)$ by an implicit Runge-Kutta method. It builds the stage equations, their exact Jacobian and the Newton iteration, so a time loop is one call per step:

```python
M = fd.form(u*v*dx).assemble()
f = fd.form((D(w, 2)*D(v) - w*D(w)*v)*dx)        # KdV: f(w) = (w_xx, v_x) - (w w_x, v), w a Function of V
irk = fd.IRK(M, f, dt, method="gauss", stages=2)   # M u' = f(u)
for n in range(nsteps):
    info = irk.step(w)                             # w updated in place; info is a NewtonInfo
```

- **The right-hand side `rhs`** is usually one rank-1 `Form` in a Function of $V$ that holds the whole of $f$, as `f` above does in `w`. `fd.IRK` evaluates it with that Function replaced by the stage value $U$, `f.assemble(w=U)`. It takes the exact Jacobian from the form, `f.jacobian(w, w=U)`. Linear terms belong in the form too. The residual then never applies an assembled matrix, and this keeps conserved quantities at round-off ([Section 7.7](#77-tolerances-round-off-and-conservation)).

  A list of terms, $f(U) = \sum_k c_k\,T_k(U)$, is for what one form cannot hold: an assembled `Matrix` $A$ (a linear term $A U$ with Jacobian $A$), a rank-2 `Form` (used as a `Matrix`, assembled once, or at every evaluation when it contains a Function or a Constant), or separately defined forms to combine with weights. Each entry is a term on its own ($c_k = 1$) or a pair `(c_k, T_k)`, so `[A, (-1.0, Nf)]` is $f(U) = A U - \mathcal N(U)$. A rank-1 form that contains no Function, such as `fd.form(fd.cos(t)*v*dx)`, is a source term. It is evaluated as it is and left out of the Jacobian, in `fd.IRK`, `fd.ERK` and `fd.SSPRK` alike. The Jacobian $f'(U)$ is then exact, the matrices plus `Form.jacobian` of each form. When the forms contain more than one Function, `unknown=` names the one that is the state. A callable `rhs` works too, with `jacobian=` a callable returning a `Matrix`.
- **The method.** `"gauss"` (Gauss-Legendre, order $2s$, symplectic, conserves every quadratic invariant) or `"radau"` (Radau IIA, order $2s - 1$, L-stable, stiffly accurate), with $s$ = 1, 2 or 3 stages, or `method=(A, b)` for any other tableau. `fd.butcher(method, s)` returns $(A, b, c)$.
- **The Newton iteration.** The $s$ stages are solved together. `newton=` sets how their matrix is formed and how often it is factored. `"exact"`, the default in 1D, re-evaluates the Jacobian $\delta_{ij} M - \Delta t\,a_{ij} f'(U_i)$ at every iteration, the classical Newton method ([Section 12.6](#126-implicit-time-stepping) gives the 2D default). It is assembled by `fd.block` into one banded matrix on `ProductSpace(V, ..., V)`, so each iteration is one direct solve. `"simplified"` takes the Jacobian $J = f'(u^n)$ at $(t_n, u^n)$ for every stage, factors once per step and reuses the factorization. It needs more iterations, but each one costs less. The stage matrix is then $I \otimes M - \Delta t\, A \otimes J$, and it is split by the eigenvalues $\lambda_k$ of the Butcher matrix $A$ into $s$ banded systems $M - \Delta t\, \lambda_k J$ of size $n$ with the bandwidth of $M$, complex for a conjugate pair and one per pair (Butcher's transformation, as on 2D meshes). They are factored by a banded LU with partial pivoting and solved in parallel, and `irk.stage_kinds` lists them. A `backend=` other than `"Auto"`, or a Butcher matrix that is not diagonalizable, keeps the one banded matrix of size $sn$. `"frozen"` keeps the factorization of `"simplified"` from step to step. It renews it at once when Newton fails, and at the next step when Newton slows down. `refresh=` sets when, with the default `"auto"` and the same rule as in 2D ([Section 12.6](#126-implicit-time-stepping)). A linear problem with a fixed step is then factored once. For a BBM solitary wave on 801 cubic splines, Gauss 2, 50 steps, `"exact"` makes 149 factorizations, `"simplified"` 50 and `"frozen"` 6. `irk.factorizations` counts the factorizations. The stages of one step start the next.

  `tol` (default $10^{-12}$), `rtol` and `maxiter` (default 20) apply to the stage residual. The line search of `fd.newton` is off unless `line_search=True` is given. A step whose Newton iteration fails raises a `RuntimeError` with the reason. `tol` is absolute, but the round-off floor of $\|F\|$ grows with the problem (about $2\cdot 10^{-13}$ for KdV at $n = 400$, $3\cdot 10^{-10}$ at $n = 8000$). `xtol` (default $10^{-12}$) handles that. Newton also stops when the step shows that the stages have converged. That is when $\frac{\theta}{1-\theta}\|d_k\| \le \texttt{xtol}\,\|K\|$, with the contraction rate $\theta = \|d_k\| / \|d_{k-1}\|$ (as in Hairer and Wanner's IRK codes), or when a full step leaves $\|F\|$ where it was while $\|d_k\| \le \sqrt{\texttt{xtol}}\,\|K\|$. So large problems need no retuning of `tol`. `xtol=0` switches this test off ([Section 7.7](#77-tolerances-round-off-and-conservation)).
- **Time.** For $M u' = f(t, u)$, write $t$ as a `fd.Constant` in the forms of `rhs` and pass it as `time=`. `fd.IRK` sets it to the stage time $t_n + c_i \Delta t$ before every evaluation of $f$ and of its Jacobian, and to $t_{n+1}$ after the step. `t0=` is the initial time, and `irk.t` the current one. A callable `rhs` may take `(t, U)` instead of `U`, and its `jacobian` likewise.
- **Boundary data.** The data on the conditions built into $V$ are the values given with the space, `left=` and `right=`, each a number, a tuple, or a callable of $t$ ([Section 4](#4-boundary-conditions)). The same keywords given to `fd.IRK` replace them. The field is $u = u_g(t) + P c$ with the lift $u_g(t)$ = `V.lift(left=g_L(t), right=g_R(t))`, and the stages solve for the coefficients $c$ in $V$,
  $$M c' = f\left(t, u_g(t) + P c\right) - M u_g'(t).$$
  The unknown `u` is then a Function of `V.unconstrained`, `M` must be a rank-2 `Form` (it acts on $u_g'$), and the right-hand side must be forms in a Function of `V.unconstrained`, as for `fd.newton` ([Section 7.4](#74-boundary-data-and-coupled-systems)). $u_g'$ comes from the data by the complex step $\mathrm{Im}\, g(t + ih)/h$, exact to round-off for data written with NumPy, and by a fourth-order central difference for a callable that does not accept a complex $t$. The data hold exactly at every stage and every step.

```python
V = fd.SplineSpace(grid, 3, bc="dirichlet",
                   left=lambda t: np.cos(t), right=lambda t: 2*np.cos(t) + np.sin(t))   # data in time
u, v = fd.TrialFunction(V), fd.TestFunction(V)
w = fd.Function(V.unconstrained)                     # the state carries the data
t = fd.Constant(0.0)
M = fd.form(u*v*dx)
src = fd.exp(-t) * fd.sin(np.pi * fd.x)              # a source f(x, t), an expression in fd.x and t
R = fd.form((-D(w)*D(v) + src*v) * dx)               # u_t = u_xx + f(x, t)
irk = fd.IRK(M, R, dt, "radau", 3, time=t)          # the boundary data come from V
un = fd.Function(V.unconstrained).interpolate(u0)
for n in range(nsteps):
    irk.step(un)                                     # un(0) = cos(t), un(1) = 2 cos(t) + sin(t) exactly
```

- **Systems.** `M` may be a matrix or form on a `ProductSpace` $W$. The state is then a `ProductFunction` of $W$ and the forms of `rhs` are written in its components, as in [Section 6.10](#610-interior-facets-ds-jump-avg). The stages live on one `ProductSpace` holding every field of $W$ once per stage, numbered by position, so each Newton iteration is still one banded solve. Boundary data are given per field, `left=[g_0, None]`, with `None` for a field without data. The state is then a `ProductFunction` of `W.unconstrained`, and the data of each field hold exactly.
- **Relaxation.** `relax=` makes every step conserve an entropy $\eta$, or change it at exactly the rate the stages give, by taking $u_{n+1} = u_n + \gamma \Delta t \sum_i b_i K_i$ with $\gamma$ close to 1 and advancing the time by $\gamma \Delta t$. With `fd.IRK(M, f, dt, "radau", 2, relax=M)` Radau IIA keeps $\tfrac12 u^T M u$ for a problem that conserves it, instead of dissipating it. With `relax_conserved=True` Gauss keeps a conserved quantity to rounding even with a loose Newton tolerance. Relaxation is not available with boundary data. The method, the choice of entropy and the root solvers are described in [Section 7.9](#79-classical-explicit-runge-kutta), under Relaxation (RRK).

With a time-dependent right-hand side the methods keep their classical order, $2s$ for Gauss and $2s - 1$ for Radau IIA. With time-dependent boundary data a stiff problem shows the usual order reduction of Runge-Kutta methods. For the heat equation above on four cubic elements, Gauss with 2 stages approaches order 4 as $\Delta t$ falls, Radau IIA with 2 stages keeps order 3, and Radau IIA with 3 stages gives about 4.2 instead of 5.

For the KdV solitary wave with 400 cubic elements and $\Delta t = 0.05$ there are two Newton iterations per step, $\|F\| = 2.4\cdot 10^{-2} \to 3.0\cdot 10^{-7} \to 1.7\cdot 10^{-13}$.

**`fd.newton_system(F, J, x0)`** is Newton's method for any algebraic system $F(x) = 0$. `J(x)` returns the Jacobian as a `Matrix` (factored with `backend`), a `LinearSolver` (used as it is, so returning the same one every time is the simplified method), a SciPy sparse matrix, or a dense array. A SciPy matrix is factored by FEMd's sparse LU and a dense array by its dense LU with partial pivoting, so neither goes through SciPy or NumPy. It has the same line search, stopping test and `NewtonInfo` as `fd.newton`, and returns `(x, info)`. It also takes the step test `xtol=` that `fd.IRK` uses (default 0, off). The iteration itself (the norms, the line search and the stopping tests) is one C++ routine, `newton_solve` in `solve/newton.hpp`. `fd.newton`, `fd.newton_system` and the stage equations of `fd.IRK` share it. For `fd.IRK` the class `ImplicitRK` (`timestep/implicit_rk.hpp`) also forms the stage values, the residuals and the update $u^{n+1} = u^n + \Delta t \sum_i b_i K_i$ in C++. Python supplies two callables. The residual assembles the form at the current iterate, with the lift of the boundary data. The direction factors the Jacobian, runs GMRES on it, or hands over the frozen stage factorization.

The pieces stay available for a scheme neither of these covers. For instance the stage Jacobian of `fd.IRK` is written with `fd.block` from `Nf.jacobian(w, w=U)`, the Jacobian of the form at a given coefficient vector.

### 7.7 Tolerances, round-off and conservation

**The residual has a floor.** $\|R\|$ cannot fall below the rounding error of evaluating it, roughly the machine precision times the largest terms of the operator times $\sqrt{n}$. For the KdV stages that floor is about $2 \cdot 10^{-13}$. A tolerance below it makes Newton stall at the floor until `maxiter`. Since convergence is quadratic, one iteration takes $10^{-7}$ to $10^{-13}$, and a tolerance a little above the floor costs nothing extra. In `fd.IRK` the default `xtol` stops on the step instead, so a `tol` below the floor is harmless there.

**Invariants drift with the operators, not with the tolerance.** A scheme that conserves a quantity exactly does so through discrete identities. For KdV with $S_{ij} = (N_j'', N_i')$, the mass needs the column sums of $S$ to vanish and the $L^2$ norm needs $S$ to be skew-symmetric. Tightening the Newton tolerance does not touch these. Relaxation does: with `relax_conserved=True` a chosen invariant is restored at every step ([Section 7.9](#79-classical-explicit-runge-kutta)).

**Apply operators in the residual through forms, not assembled matrices.** `S @ U` and the form $(U_{xx}, v_x)$ are equal in exact arithmetic but not in floating point. The entries $S_{ij}$ are $O(h^{-2})$ and each is rounded with an error of about $\varepsilon h^{-2}$, so the identities above hold only to that error, a fixed pattern. A solitary wave has positive coefficients, so in $e^{\mathsf T} S U$ and $U^{\mathsf T} S U$ the pattern adds up with the same sign step after step. The form instead sums $U_{xx} = \sum_j U_j N_j''$ at each quadrature point first, an $O(1)$ number, so the $O(h^{-2})$ values never appear, and its rounding errors multiply $U_{xx}$, which changes sign and cancels. For the solitary wave at 81 positions, one evaluation of the mass identity was off by $1.2 \cdot 10^{-13}$ on average with the matrix (the same sign at 80% of the positions) and by $1.8 \cdot 10^{-17}$ with the form. With the matrix it grows like $h^{-3}$ under refinement ($2 \cdot 10^{-14}$ at 200 elements, $3 \cdot 10^{-11}$ at 1600). With the form it stays below $10^{-15}$.

So write the residual with forms, and keep assembled matrices for Jacobians and preconditioners, where rounding only changes the speed of Newton's method. With `fd.IRK`:

```python
f = fd.form((D(w, 2)*D(v) - w*D(w)*v) * dx)        # both terms in one form in w
irk = fd.IRK(M, f, dt)                              # not [S, (-1.0, Nf)] with S assembled
```

The Jacobian of the linear part of the form is the assembled $S$, so Newton is unchanged (two iterations per step), and the relative drift in mass and $L^2$ norm over one cycle falls from $8.4 \cdot 10^{-13}$ to $9 \cdot 10^{-15}$, at a small extra cost.

**Derivatives of a constant are exactly zero.** A scheme $u_t = -\partial_x(\dots)$ keeps the mass when the discrete derivative annihilates the constants. The derivative of a field on an element is therefore evaluated by differences of its coefficients,

$$\partial_x^m u_h = \sum_{k<n-1} (c_k - c_{k+1})\, S_k, \qquad S_k = \partial_x^m N_0 + \dots + \partial_x^m N_k,$$

on every element whose $n$ local functions sum to one. That is every element of a free or periodic spline, Lagrange or Lobatto DG space. Next to an essential condition, where a function is missing, the plain sum $\sum_k c_k\, \partial_x^m N_k$ is kept. In exact arithmetic the two are equal. In floating point the plain sum gives a constant $c$ the derivative $c\, S_{n-1}$, where $S_{n-1}$ is the rounding error of $\sum_k \partial_x^m N_k = 0$. On a uniform mesh it is the same in every element, so it adds up with one sign over the elements and over the steps. For $u_t + u_x = 0$ with 256 periodic cubic Lagrange elements the mass drifts linearly by $6 \cdot 10^{-12}$ over $10^4$ steps of RK4 with the plain sum, and stays within $2 \cdot 10^{-14}$ with the differences. This holds for `D(w, m)` of any order in a form and for `u(x, m)`, in 1D. An assembled matrix applied to a vector does not have this property, which is one more reason to write the residual with forms.

When an assembled matrix must be applied in the residual, imposing the identity in floating point also works: `S = 0.5 * (S - S.T)` is exactly skew and `M = 0.5 * (M + M.T)` exactly symmetric. For KdV this gives about $2 \cdot 10^{-14}$. More accurate entries do not help. Building the quadrature tables in coordinates local to each element, as FEMd does on grids that are uniform to rounding ([Section 3.4](#34-non-uniform-grids)), shrinks the largest entry of $S + S^{\mathsf T}$ from $1.6 \cdot 10^{-11}$ to about $10^{-14}$, and the drift does not fall, because what accumulates is the sign-coherent part of the rounding, not its size.

### 7.8 Explicit SSP Runge-Kutta and limiting

**`fd.SSPRK`** advances $M u' = f(t, u)$ explicitly by a strong-stability-preserving Runge-Kutta method, for DG and other hyperbolic problems where an implicit solve does not pay. It takes `M` and `rhs` as `fd.IRK` does. `M` is a `Matrix`, a 2D `SparseMatrix` or a rank-2 form, of a space or a `ProductSpace`. `rhs` is one term, a list of terms, or a callable. No Jacobian is needed, and `M` is factored once. A rank-1 term without the unknown is a source. On triangles it runs DG with `fd.VertexLimiter` ([Section 12.9](#129-discontinuous-galerkin-on-triangles)). The Legendre DG mass matrix is diagonal, so every solve is a division ([Section 7](#7-solving)).

```python
lim = fd.TVBLimiter(V, M=50.0)                       # optional
rk = fd.SSPRK(fd.form(u*v*dx), R, dt, order=3, limiter=lim)
for n in range(nsteps):
    rk.step(w)                                       # w a Function or ProductFunction, in place
```

| `order`, `stages` | method | SSP coefficient `rk.cfl` |
|---|---|---|
| 1, 1 | forward Euler | 1 |
| 2, 2 | Heun | 1 |
| 3, 3 (default) | Shu-Osher | 1 |
| 3, 4 | four stages | 2 |
| 4, 10 (`order=4`) | Ketcheson, low storage | 6 |

Each method is a convex combination of forward Euler steps. A property forward Euler has for $\Delta t \le \Delta t_{FE}$ (TVD in the means, a maximum principle, positivity) therefore holds for $\Delta t \le$ `rk.cfl` $\cdot \Delta t_{FE}$. For DG of degree $p$ with the Lax-Friedrichs flux, $\Delta t \approx 0.3\,h / \left((2p+1)\alpha\right)$ is a safe start. `time=` and `t0=` work as for `fd.IRK`, and the stages are evaluated at their own times, so a time-dependent source keeps the full order. `limiter=` is any callable, array in and array out, applied after every stage.

Without a limiter, `relax=` makes an SSP step conserve an entropy, as for `fd.ERK` ([Section 7.9](#79-classical-explicit-runge-kutta)).

**`fd.TVBLimiter(V, M=0.0)`** is the Cockburn-Shu TVB minmod limiter for a `DGSpace` of any degree and either basis. On each element it compares the jumps from the mean to the two end values with the jumps between neighboring means. When their minmod changes an end jump, the element keeps its mean, its slope becomes the minmod of the slope and the two mean jumps, and its higher modes are dropped. The TVB constant skips elements whose end jumps are below $M h^2$, which leaves smooth extrema alone when $M$ is about $|u_{xx}|$ there. `M = 0` is plain minmod, which also clips smooth extrema and costs an order of accuracy at them. The means never change, so the limiter conserves mass. On a `ProductSpace` it limits every DG field component by component (`fields=` picks some) and leaves the other fields alone. Characteristic limiting for systems is not provided. Call it on a Function to limit in place, `lim(u)`, or on an array for a limited copy. `lim.troubled` counts the elements the last call limited. The limiting runs in C++ (`fe/limiters.hpp`), in parallel over the elements, with the same result for any number of threads. `fd.SlopeLimiter` runs the same way.

For Burgers with $\sin(2\pi x)$ on 100 elements and $M = 50$: before the shock the limited and unlimited solutions are identical (errors $2.5\cdot 10^{-3}$, $1.4\cdot 10^{-4}$, $4.3\cdot 10^{-6}$ for $p = 1, 2, 3$), and after it the solution stays in $\left[-0.96, 0.96\right]$ for every degree with the mass conserved to round-off. The Lobatto basis gives the same numbers.

**`fd.SlopeLimiter(V, limiter, reconstruction)`** gives a DG space the reconstructions of finite volume schemes. On every element the mean $W_j$ is kept, the slope is replaced by a limited slope $S_j$ of the means and the higher modes are dropped, so the end values are the reconstructed interface values $W_j + \tfrac12 S_j$ and $W_j - \tfrac12 S_j$. Each of the four limiters works with either reconstruction.

- **TVD2** applies the limiter to the differences of the means, $S_j = \phi(r_j)\, d_{j+1/2} W$ with $r_j = d_{j-1/2} W / d_{j+1/2} W$ and $d_{j+1/2} W = W_{j+1} - W_j$.
- **UNO2** applies it to the differences corrected by the second differences, $S_j = \phi(r_j)\, S_j^+$ with $r_j = S_j^- / S_j^+$, $S_j^\pm = d_{j\pm1/2} W \mp \tfrac12 D_{j\pm1/2} W$, $D_{j+1/2} W = m(D_j W, D_{j+1} W)$, $D_j W = W_{j+1} - 2W_j + W_{j-1}$ and $m$ the minmod function. With minmod this is $S_j = m(S_j^+, S_j^-)$, the reconstruction of Harten and Osher.

| `limiter` | | $\phi(r)$ |
|---|---|---|
| `"minmod"` | minmod | $\max\left(0, \min(1, r)\right)$ |
| `"vanleer"` | Van Leer | $(r + \lvert r\rvert)/(1 + \lvert r\rvert)$ |
| `"mc"` | monotonized central | $\max\left(0, \min\left((1 + r)/2, 2, 2r\right)\right)$ |
| `"vanalbada"` | Van Albada | $(r + r^2)/(1 + r^2)$ |

On a non-uniform grid the same formulas are used with divided differences. With elements of degree 1 and the default `troubled="all"`, the means evolve, to round-off, exactly as the cell averages of the finite volume scheme with the same numerical flux. So TVD2 is first order at smooth extrema and UNO2 second order. For $u_t + u_x = 0$ with $\sin 2\pi x$ on 40 to 320 elements, the maximum error decreases at a rate between 1 and 1.6 with TVD2 and at the rate 2 with UNO2, for every limiter.

```python
lim = fd.SlopeLimiter(V, "vanalbada", "uno2")             # every element, as in the finite volume scheme
lim = fd.SlopeLimiter(V, "mc", troubled="tvb", M=50.0)    # TVD2, only on the elements the TVB test flags
rk = fd.SSPRK(fd.form(u*v*dx), R, dt, order=3, limiter=lim)
```

### 7.9 Classical explicit Runge-Kutta

**`fd.ERK(M, rhs, dt, method="rk4")`** advances $M u' = f(t, u)$ by an explicit Runge-Kutta method, for problems that are not stiff. It takes `M` and `rhs` exactly as `fd.IRK` does, but needs no Jacobian and no Newton iteration. Each stage is one evaluation of $f$ and one solve with $M$, factored once. The stage loop runs in C++ (`timestep/explicit_rk.hpp`).

```python
M = fd.form((u*v + D(u)*D(v)) * dx)
f = fd.form((-3*w*D(w)*v - (w*D(w, 2) + 0.5*D(w)**2) * D(v)) * dx)   # Camassa-Holm
rk = fd.ERK(M, f, dt, "rk4")
for n in range(nsteps):
    rk.step(w)                                   # w updated in place, rk.t advanced
```

| `method` | stages | order | tableau |
|---|---|---|---|
| `"euler"` | 1 | 1 | forward Euler |
| `"midpoint"`, `"rk2"` | 2 | 2 | explicit midpoint rule |
| `"heun"` | 2 | 2 | explicit trapezoidal rule (the same as `fd.SSPRK(order=2)`) |
| `"ralston"` | 2 | 2 | Ralston's method, the smallest error constant among two-stage methods of order 2 |
| `"rk3"` | 3 | 3 | Kutta's third-order method |
| `"rk4"` | 4 | 4 | the classical fourth-order method |
| `"3/8"` | 4 | 4 | Kutta's 3/8 rule |

Any other explicit tableau is given as `(A, b)` or `(A, b, c)`, with `A` strictly lower triangular. `fd.butcher("rk4")` returns the named ones.

- **Mass matrices.** `M` is a `Matrix` (1D, the factored solve then runs in C++), a `SparseMatrix` (2D, sparse Cholesky when symmetric positive definite, the pivoting $LDL^T$ when symmetric otherwise, the sparse LU when nonsymmetric) or a rank-2 `Form`, of a space or a `ProductSpace`. `M=None` with a callable `rhs` integrates the plain ODE $u' = f(t, u)$ on NumPy arrays.
- **Krylov mass solves.** `backend="cg"`, `"gmres"` or `"lgmres"` solves $M k = f$ at every stage iteratively instead of factoring $M$, in 1D and 2D alike. `solver_options=` sets `precond` (`"jacobi"` by default, `"ssor"`, `"ilu0"`, `None` or a preconditioner object), `tol` (the relative residual of every solve, `1e-12`), `maxiter`, `restart` and `k_aug` (GMRES, LGMRES) and `warm_start` (`True`: each solve starts from the previous stage's rate, which differs by $O(\Delta t)$). A mass matrix is spectrally equivalent to its diagonal, so Jacobi-preconditioned CG needs a fixed number of iterations however fine the mesh: 10 per solve for $P_2$ at 40 401 and at 160 801 unknowns. There a step costs about as much as with the sparse Cholesky. It needs no factorization and adds no fill, which is what makes it worth having for large meshes and for memory. Warm starting saves about 40% of the iterations. `rk.solver.iterations` lists the iterations of every solve, `rk.solver.info` the last `KrylovInfo`, and a solve that misses `tol` raises with the reason.

  ```python
  rk = fd.ERK(M, f, dt, "rk4", backend="cg")                                   # Jacobi, tol 1e-12
  rk = fd.ERK(M, f, dt, "rk4", backend="cg", solver_options=dict(precond="ilu0", tol=1e-13))
  ```
- **Time.** `time=` is a `fd.Constant` in the forms, set to $t_n + c_i \Delta t$ before each stage. A callable `rhs(t, U)` receives $t$ directly.
- **Stability.** An explicit method is stable only below a step limit set by the fastest mode of $M^{-1} f'$, a CFL condition $\Delta t \lesssim h / |a|$ for advection and $\Delta t \lesssim h^2$ for diffusion. For stiff problems use `fd.IRK` with Radau IIA, and `fd.SSPRK` when a limiter or a strong stability property is needed. Unlike Gauss, the explicit methods do not conserve quadratic invariants exactly, unless relaxed (below).

For Camassa-Holm on 400 cubic elements up to $t = 20$, RK4 with 400 steps of $\Delta t = 0.05$ is much cheaper than Gauss with 2 stages. It is less accurate at the same step, since the steepening peaks bring RK4 close to its stability limit. The error against a fine Gauss solution is $2.7\cdot10^{-1}$, $1.2\cdot10^{-2}$ and $4.2\cdot10^{-4}$ for $\Delta t = 0.05$, $0.025$ and $0.0125$, against $2.7\cdot10^{-3}$ for Gauss at $\Delta t = 0.05$. RK4 at $\Delta t = 0.0125$ is then both cheaper and more accurate.

**Relaxation (RRK).** `relax=` makes every step conserve an entropy $\eta$, or change it at exactly the semi-discrete rate. The step is $u_{n+1} = u_n + \gamma \Delta t\, d$ with $d = \sum_i b_i k_i$, and $\gamma$ is the positive root of
$$
r(\gamma) = \eta(u_n + \gamma \Delta t\, d) - \eta_{\mathrm{ref}} - \gamma \Delta t \sum_i b_i \left\langle \eta'(U_i), k_i \right\rangle = 0
$$
(Ketcheson 2019, Ranocha et al. 2020). The time advances by $\gamma \Delta t$, which keeps the order of the method, and $\gamma = 1 + O(\Delta t^{p-1})$. An entropy that $f$ conserves then stays constant to rounding. A dissipated one changes in each step by $\gamma$ times `rk.relax_info.production`, the Runge-Kutta approximation of $\int \langle \eta'(u), u' \rangle\, dt$.

The reference value $\eta_{\mathrm{ref}}$ is chosen by `relax_reference=`. With `"initial"`, the default, it is $\eta(u_0)$ at the first relaxed step, and every step then adds $\gamma$ times its production. For a conserved entropy each step therefore aims at the initial value, and the rounding errors of the steps do not add up. With `"previous"`, $\eta_{\mathrm{ref}} = \eta(u_n)$ as in the original method, and they do add up. For the pendulum with RK4 and $\Delta t = 0.01$ the energy drifts by $4 \cdot 10^{-13}$ in 20000 steps with `"previous"` and stays within $5 \cdot 10^{-16}$ of its initial value with `"initial"`. A number gives the value to start from instead of $\eta(u_0)$. `rk.relax_reference_value` reads the running value, or sets it from the next step on. `None` takes $\eta(u)$ again at the next relaxed step, for example after `u` was given a new initial state. Steps taken with `relax=False` leave it alone, so the next relaxed step brings the entropy back to it. For a quadratic entropy and a reference other than $\eta(u_n)$, $\gamma$ is the root of the full quadratic next to the closed form.

```python
rk = fd.ERK(M, f, dt, "rk4", relax=M)                                    # eta = 1/2 u^T M u, gamma in closed form
rk = fd.ERK(M, f, dt, "rk4", relax=fd.form((w**3/6 - D(w)**2/2) * dx))  # a functional of the unknown
rk = fd.ERK(M, f, dt, "rk4", relax=(eta, grad), relax_solver="brent")
while T - rk.t > dt:
    rk.step(w)
rk.step(w, T - rk.t, relax=False)                                        # land on T
```

| `relax` | entropy | derivative |
|---|---|---|
| symmetric `Matrix`, `SparseMatrix` or constant rank-2 `Form` $E$ | $\eta(u) = \tfrac12 u^T E u$ | exact, $\gamma$ in closed form |
| rank-0 `Form` in the unknown | the functional | by the complex step |
| `(eta, grad)`, two callables | `eta(U)` | `grad(U)`, an array |
| a callable `eta` alone | `eta(U)`, conserved by $f$ | none needed |

`relax_solver=` chooses how the root is found. `"auto"` takes the closed form for a quadratic entropy, Newton when the derivative is known and the secant method otherwise, and Brent's method when these fail. `"newton"` (needs the derivative), `"secant"` and `"brent"` force one. Brent works on a bracket around 1 that excludes the trivial root $\gamma = 0$. All of them give the same $\gamma$ to rounding. The iteration runs in C++ and calls back only $\eta$ and its derivative. `relax_tol` (`1e-14`, on $\gamma$) and `relax_maxiter` (20) bound it. Since $r'(\gamma) = O(\Delta t^2)$, $\gamma$ is determined only to about $\epsilon |\eta| / \Delta t^2$. For small steps the iteration therefore stops when $|r|$ has reached the rounding level of $\eta$ and stops falling, which is where the entropy is conserved anyway.

**The rounding level `relax_floor`.** The test that usually ends the iteration is the one on the residual. The solver stops once two iterates in a row have $|r(\gamma)| \le$ `relax_floor` $\cdot\, \epsilon\, (|\eta_{\mathrm{ref}}| + |\Delta t\, e|)$, and returns the iterate with the smallest $|r|$. Here $\epsilon$ is the machine epsilon and $\Delta t\, e$ is the production of the step. The default is `relax_floor=64`, so a conserved entropy stays within $64\, \epsilon\, |\eta_{\mathrm{ref}}|$ of its reference, and usually much closer. A smaller value brings the entropy closer to the reference with more evaluations of $\eta$. It matters when the iteration converges slowly, for instance with an approximate derivative of the entropy, and for small steps, where the entropy error of the plain step is already near this level and the iteration ends after one correction. With `relax_floor=4` a few steps take one or two more iterations. Values near 1 are below the rounding error of $\eta$ itself. Newton and the secant method then often fail to converge, `"auto"` falls back to Brent's method with many evaluations of $\eta$ in those steps, and `"newton"` or `"secant"` raise. `relax_floor=0` removes the test, and only `relax_tol` ends the iteration. The closed form of a quadratic entropy does not use it. `relax_atol` (0 by default) is an absolute level for the same test, in the units of the entropy. The two are added as the absolute and relative tolerances of NumPy are, so the solver stops once $|r(\gamma)| \le$ `relax_atol` $+$ `relax_floor` $\cdot\, \epsilon\, (|\eta_{\mathrm{ref}}| + |\Delta t\, e|)$. It is needed for an entropy whose reference value is zero or very small. The relative level is then zero, the test never fires, and Newton ends in Brent's method in many steps. A value at the rounding error of $\eta$ lets Newton stop. `relax_floor=0` with `relax_atol > 0` is an absolute test alone.

`rk.gamma` and `rk.relax_info` (a `fd.RelaxInfo` with `gamma`, `iterations`, `converged`, `solver`, `residual`, `production`, `message`, `target`) report the last step. When no positive root exists, usually because $\Delta t$ is too large, `step` raises `RuntimeError` and leaves `u` and `rk.t` unchanged. `step(u, relax=False)` takes one plain step, for instance the last one to land on a given time. `relax_time="fixed"` advances the time by $\Delta t$ instead of $\gamma \Delta t$. The relaxation is then a projection and the method loses one order. One entropy is relaxed at a time. Linear invariants such as the mass are kept by every Runge-Kutta method anyway.

**Relaxation in `fd.SSPRK` and `fd.IRK`.** Both take the same `relax=`, `relax_solver=`, `relax_tol=`, `relax_maxiter=`, `relax_floor=`, `relax_atol=`, `relax_time=` and `relax_reference=` arguments, report through `gamma`, `relax_info` and `relax_reference_value`, and take `step(u, relax=False)`. The relaxation runs in C++ in each stepper (`timestep/relaxation.hpp`).

- **`fd.SSPRK`** records the stages of its Shu-Osher form with the Butcher weights of the method, so the relaxed direction is exactly the increment of the plain step. It needs order 2 or more and no limiter, since a limiter changes the step after its stages. Forward Euler cannot be relaxed, as $r(\gamma) = \tfrac12 \gamma^2 \Delta t^2 \|k\|^2$ has no root but 0.
- **`fd.IRK`** relaxes the converged stages, $u_{n+1} = u_n + \gamma \Delta t \sum_i b_i K_i$, in 1D and 2D. Radau IIA then conserves what it would otherwise dissipate, at no cost beyond the entropy evaluations. Boundary data (`left=`, `right=`, `dirichlet=`) are refused, because the entropy of $u_g(t) + Pc$ changes with the data.

```python
irk = fd.IRK(M, f, dt, "radau", 2, relax=M)                       # L-stable and conservative
irk = fd.IRK(M, f, dt, "gauss", 2, newton="simplified", tol=1e-6, relax=M, relax_conserved=True)
```

**`relax_conserved=True`** (all three steppers) takes the stage sum as zero, for an entropy that $f$ conserves. Each step then returns the entropy to its reference value to rounding (the initial value by default), whatever error the stages carry. Gauss conserves quadratic invariants only up to the Newton tolerance ([Section 7.7](#77-tolerances-round-off-and-conservation)), and an explicit method with a Krylov mass solve only up to the Krylov tolerance. With `relax_conserved=True` a loose tolerance no longer shows in the invariant. For KdV with Gauss 2, simplified Newton and `tol=1e-6`, the $L^2$ norm drifts by $7 \cdot 10^{-9}$ in 50 steps without relaxation and by $10^{-15}$ with `relax_conserved=True`. Relaxation without it gives the same $7 \cdot 10^{-9}$, as the stage sum then carries the Newton error into the target.

### 7.10 Eigenproblems

**`fd.eigs(a, m, k=6, sigma=0.0)`** computes the $k$ eigenpairs of $A x = \lambda M x$ nearest the shift $\sigma$, for any space in 1D or 2D. `a` and `m` are bilinear forms, their expressions, or assembled matrices, and `m=None` gives the standard problem $A x = \lambda x$, but only for a 2D `SparseMatrix`. In 1D pass a mass matrix, or the identity, as `m`.

```python
V = fd.SplineSpace(np.linspace(0, np.pi, 41), 3, bc="dirichlet")
u, v = fd.TrialFunction(V), fd.TestFunction(V)
r = fd.eigs(fd.D(u) * fd.D(v) * fd.dx, u * v * fd.dx, k=5)
r.values                  # 1, 4, 9, 16, 25 (to 3e-6)
lam, X = r                # the eigenvalues and the coefficient vectors, columns of X
modes = r.functions       # one Function per eigenvector
```

The method is shift-invert Arnoldi in C++ (`solve/eigen.hpp`), with full reorthogonalization and explicit restarts. The $k$ Ritz pairs of largest magnitude are kept from one restart to the next and deflated once converged. For a symmetric problem it works in the $M$ inner product, where it is Lanczos and the values come out real. The inner solve $(A - \sigma M)^{-1}$ uses FEMd's own factorization of the shifted matrix, banded or cyclic in 1D, and sparse Cholesky, the pivoting $LDL^T$ or the sparse LU in 2D. One factorization serves the whole iteration.

- **The shift.** The result is the $k$ eigenvalues nearest $\sigma$, sorted by their distance to it. $\sigma$ must not be an eigenvalue. For an operator with a large kernel, such as curl-curl, put $\sigma$ inside the spectrum of interest, so that the kernel is farther from it than the eigenvalues wanted ([Section 12.8](#128-mixed-and-hcurl-problems)).
- **Symmetry.** `symmetric=None` measures $A$ and $M$. A symmetric problem needs $M$ positive definite. A nonsymmetric one may return complex values, and real ones are returned as real.
- **Checks.** `r.residuals[i]` is the backward error $\|Ax - \lambda Mx\| / ((\|A\|_1 + |\lambda|\,\|M\|_1)\|x\|)$ of each pair. `which="largest"` iterates on $M^{-1}A$ (no shifted factorization) and `"smallest"` is the shift $0$. `tol=` is the relative residual tolerance of a Ritz pair ($10^{-10}$ by default), `maxiter=` the number of restarts (300), and `ncv=` the number of Arnoldi vectors per restart ($\max(2k + 1, 20)$). `vectors=False` skips the eigenvectors, and `backend=` picks the solver of the shifted matrix. The starting vector `v0=` is a fixed pseudo-random one by default, so a call returns the same result every time.
- **Clusters.** An eigenvalue of very high multiplicity near the shift, such as the kernel of curl-curl, slows the iteration and can fill the result with copies of it. Ask for the eigenvalues on the far side of the shift from it.

## 8. A complete example

The BBM equation $u_t - u_{xxt} + u_x + u\,u_x = 0$, RK4:

```python
import numpy as np, femd as fd
from femd import D, dx

V = fd.SplineSpace(np.linspace(-60, 60, 601), 3, bc="periodic")
u, v, w = fd.TrialFunction(V), fd.TestFunction(V), fd.Function(V)

solve = fd.form((u*v + D(u)*D(v)) * dx).assemble().solver()   # (1 - d_xx), factored once
R = fd.form(-(D(w) + w*D(w)) * v * dx)                          # -(u_x + u u_x, v)

def rhs(state):
    w.assign(state); return solve.solve(R.assemble())

un = fd.Function(V).project(lambda x: 1.5 / np.cosh(0.5 * np.sqrt(1/3) * x) ** 2)
dt = 0.01
for n in range(2000):
    k1 = rhs(un); k2 = rhs(un + 0.5*dt*k1); k3 = rhs(un + 0.5*dt*k2); k4 = rhs(un + dt*k3)
    un.assign(un + dt/6 * (k1 + 2*k2 + 2*k3 + k4))
```

## 9. Low-level assembly

In 1D the form language sits on three kernels that can also be called directly. Terms are `(a, b, coeff)` for $\int c\,(D^a N_i)(D^b N_j)$ and `(a, coeff)` for $\int c\,D^a N_i$, with `coeff` a number or an array of values at the cache nodes.

```python
Q = V.cache(npts=5, nder=1)                        # tables at 5 Gauss points, values and first derivatives
A = fd.assemble(Q, [(0, 0, 1.0), (1, 1, 1.0)])    # (u,v) + (u',v')
b = fd.assemble_vector(Q, [(0, f(Q.nodes()))], V.dim)
s = fd.assemble_scalar(Q, g(Q.nodes()))
wq, wxq = w.at_quad(Q, 0), w.at_quad(Q, 1)        # a known field at the nodes
r = -fd.assemble_vector(Q, [(0, wxq + wq*wxq)], V.dim)
```

Every 1D form ends up in these kernels, called from C++ by `FormAssembler1D` ([Section 6.2](#62-compiling-and-assembling)).

## 10. Two-dimensional meshes

The meshes of this section carry the spaces of [Section 11](#11-spaces-in-two-dimensions). `triangulate` takes a polygon and returns a Delaunay triangulation of it with a guaranteed minimum angle: arrays of points and triangles, full neighbor topology, and markers carried through from the input rings.

```python
m = fd.triangulate([(0, 0), (2, 0), (2, 1), (0, 1)],      # outer polygon
                   holes=[fd.circle(1.0, 0.5, 0.2, 24)],
                   min_angle=30, max_area=2e-3, smooth=2)

m.points          # (npoints, 2) float64
m.triangles       # (ntriangles, 3) int32, counter-clockwise
m.point_markers   # (npoints,) int32; 0 interior, otherwise the ring's marker
```

The pipeline is Bowyer-Watson for the initial Delaunay triangulation, midpoint splitting to make the input segments appear as edges, a flood fill to discard the outside, and Ruppert refinement to reach the shape and size targets.

**`min_angle` is in true degrees, and has a ceiling.** Ruppert's algorithm is proved to terminate up to $20.7^\circ$ and in practice reaches about $33^\circ$. A `min_angle` of $34^\circ$ or more raises `ValueError` up front. The geometry sets its own limit. A corner of the input polygon with interior angle $\alpha$ forces a triangle with an angle of at most $\alpha$. So asking for more than the sharpest input corner also raises `ValueError`, and the message gives the angle of that corner. Nothing here runs until it exhausts memory. A target that is merely expensive stops at `max_points` with a `RuntimeError` that counts the triangles still failing each criterion.

**Sharp corners.** Where two sides meet at a small angle, splitting them at their midpoints can go on without end, because each new point disturbs the other side. When that happens `triangulate` starts again and splits the sides of such corners at distances from the corner that are powers of two, so that the pieces next to the corner have the same length on both sides. The mesh then ends with every triangle above `min_angle`, whatever the lengths of the two sides. A domain that does not run into this problem gets the mesh of the plain algorithm. `min_angle` may be the angle of the sharpest corner itself, and is then met up to $0.1\%$. The triangle in the tip always keeps the angle of the corner, and a very sharp corner costs triangles, since the elements along it are as small as the gap between the two sides.

**A bound for everything but the tip.** `min_angle` is one number for the whole domain, so a corner of $5^\circ$ allows a request of at most $5^\circ$ everywhere. `exempt_corners=True` removes that limit.

```python
m = fd.triangulate(boundary, min_angle=20, max_area=0.05, exempt_corners=True)
m.report["sharp_corners"]                              # the vertices whose corner is sharper than min_angle
m.report["exempt_triangles"]                           # the triangles below min_angle, at those vertices
m2 = fd.refine_local(m, polygon, max_area=1e-3, exempt_corners=True)
```

The triangles whose smallest angle is at a sharp corner are left out of the angle test, usually one for each corner, and every other triangle meets `min_angle`. At a thin notch, where the domain is on the wide side of the corner, nothing needs to be exempt and nothing is. Without the option both kinds of domain are refused, as before. With `interior_vertex=True` a corner counts as sharp from below twice `min_angle`, its triangles may have all their vertices on the boundary, and `min_angle` should be $25^\circ$ or less.

**Corner triangles.** By default the triangle that fills a corner of the polygon often has two of its edges on the boundary. Then all three of its vertices are constrained, and the element has no free degree of freedom once Dirichlet data are imposed everywhere. `interior_vertex=True` rules that out. Where flipping the third edge reaches an interior vertex and keeps the angle bound, it flips that edge. Elsewhere it inserts a vertex. A flipped corner edge is not Delaunay, so with this option the mesh is not always a Delaunay triangulation. The option halves the ceiling. Two triangles must then share each corner, so one of them has an angle of at most $\alpha/2$. On the usual geometry with $90^\circ$ corners the ceiling is $45^\circ$, so this never bites.

The arrays are views onto the C++ mesh that owns them, so they cost nothing to take and must not be written to. Call `.copy()` on one to edit it. The full argument list is in [the API reference](reference/meshing-2d.md#j-2d-meshing).

**Markers.** The outer boundary gets the marker `marker` (1 by default) and the holes `marker+1, marker+2, ...` in the order they are given, or the markers in `hole_markers=`. To give the edges of the outer polygon their own markers, list one per edge with `edge_markers=`, where edge $i$ joins vertex $i$ and vertex $i+1$ and the last edge closes the polygon. The holes then get the numbers after the largest edge marker:

```python
m = fd.triangulate([(-15, -6), (20, -6), (20, 6), (-15, 6)],     # bottom, right, top, left
                   holes=[fd.circle(4, 0, 1.0, 48)],             # marker 5
                   edge_markers=[1, 2, 3, 4], max_edge=0.3)
```

`np.unique(m.segment_markers)` lists the markers of a mesh, and `m.remark(rule)` returns a copy of the mesh with new markers, given by a rule on the side midpoints.

### 10.1 Smoothing a mesh you already have

`smooth(mesh, passes)` runs Laplacian smoothing on a mesh without retriangulating it. `triangulate(..., smooth=n)` does the same as its final step, so this is for when you want more passes than you asked for, or want to smooth a mesh that has been refined since.

```python
m  = fd.triangulate(poly, min_angle=30, max_area=1e-3)     # smooth=0 by default
m2 = fd.smooth(m, 5)                                        # a new mesh, m untouched
```

Every interior vertex moves to the centroid of its one-ring, but only if the move leaves every incident triangle positive in area and makes neither the worst quality nor the worst angle of its fan worse. Smoothing therefore cannot tangle the mesh or undo the angle bound that refinement established. Boundary vertices do not move, so the area is exact and the numbering is unchanged.

Three to five passes is the useful range. The worst quality reaches its final value by the third pass, and the vertex positions settle to machine precision by the twenty-fifth. On a mesh from `bisect_triangles` or `split_triangles`, pass `restore_delaunay=False` so the flip back to Delaunay does not undo their structure. `restore_delaunay(mesh)` does that flip on its own when you do want it.

**Inside `triangulate` the size bounds hold too.** A vertex that moves to the centroid of its ring enlarges the triangles on the far side. Inside `triangulate` a move is therefore also rejected when it makes a triangle of the fan larger than `max_area`, or an edge at the vertex longer than `max_edge`. The Delaunay flips that end each pass can still enlarge a triangle, since a flip keeps its quadrilateral but changes the diagonal. So `triangulate` refines once more after smoothing. That adds one or two points on a mesh of a thousand and restores `min_angle`, `max_area`, `max_edge` and the Delaunay property. With `interior_vertex=True` the corner repair runs after smoothing instead. Every triangle then keeps an interior vertex, and `min_angle`, `max_area` and `max_edge` still hold, but the mesh is not always Delaunay. `fd.smooth` on its own knows no size bounds and keeps only the shape guards.

### 10.2 Refining a mesh you already have

Three schemes take a mesh and a set of triangles, and return a refined copy. They differ in what they guarantee, and the difference decides which is usable in an adaptive loop. Refining the same corner of a $30^\circ$ mesh repeatedly:

| level | `split_triangles` | | `bisect_triangles` | | `refine_triangles` | |
|---|---|---|---|---|---|---|
| | min angle | local $h$ | min angle | local $h$ | min angle | local $h$ |
| 0 | 31.21 | 0.1250 | 31.21 | 0.1250 | 31.21 | 0.1250 |
| 1 | 17.90 | **0.1250** | 26.70 | 0.0955 | 30.03 | 0.0955 |
| 2 | 6.34 | **0.1250** | 26.70 | 0.0785 | 30.01 | 0.0437 |
| 3 | 2.12 | **0.1250** | 26.70 | 0.0487 | 30.00 | 0.0264 |

`split_triangles` is the barycentric $1 \to 3$ split. It is conforming on its own and touches nothing outside the triangle, which makes it the right answer to "split this one element". It is the wrong answer to "refine this region". Each child keeps a whole edge of its parent, so the element **diameter never shrinks**. The interpolation error of a finite element is governed by the diameter, not the area. Meanwhile the angles fall by about two thirds per level.

`bisect_triangles` is Rivara longest-edge bisection. From each marked triangle it walks to the neighbor across the longest edge, and on, until it reaches two triangles whose shared edge is the longest edge of both. This walk is the longest-edge propagation path. Halving its terminal edge splits both triangles at once, so no hanging node is ever created and no closure step is needed. The scheme is non-degenerate. Every angle it can produce is at least half the smallest angle of the starting mesh, however many levels are applied. The plateau at $26.70^\circ$ above shows this. Growth is about $2\times$ per level, so refinement stays tightly local. The result is conforming but not Delaunay.

`refine_triangles` inserts circumcenters through the same Ruppert machinery `triangulate` uses, so it is the only one that keeps the mesh constrained Delaunay **and** keeps the quality guarantee. It refines hardest of the three, because each insertion can cascade through the quality loop.

All three **return a refined copy** and leave the mesh passed in untouched. The arrays handed out are borrowed views, so refining in place would leave any array you still hold pointing at freed memory. Vertex numbering is append-only, so a solution vector indexed by vertex can be extended rather than re-projected:

```python
bad = eta > tol                              # an error indicator per triangle
m2 = fd.bisect_triangles(m, bad)             # or a list of indices
u2 = np.concatenate([u, np.zeros(m2.npoints - m.npoints)])   # old dofs keep their index
```

**Refining inside a polygon.** `fd.refine_local(mesh, polygon, ...)` refines the part of a mesh that a polygon covers, with no list of triangles to build:

```python
m2 = fd.refine_local(m, [(0.75, 0.25), (1.25, 0.25), (1.25, 0.75), (0.75, 0.75)], max_area=5e-4)
m2 = fd.refine_local(m, fd.circle(0.45, 0.5, 0.2, 48), max_edge=0.03)     # a circle
m2 = fd.refine_local(m, polygon, levels=2, method="bisect")               # every selected triangle bisected twice
```

The selected triangles are refined until each has at most the area `max_area` and no edge longer than `max_edge`. Without a size limit every selected triangle is refined `levels` times, once by default. `method="delaunay"`, the default, inserts circumcenters as `refine_triangles` does, and `method="bisect"` is the bisection of `bisect_triangles`. With either method the mesh stays conforming, with no hanging nodes, the function returns a refined copy, and the vertex numbering is append-only.

- **The polygon only selects.** It does not become part of the mesh: no vertex is put on it and no segment follows it. A triangle is selected when the polygon covers part of it (`select="intersect"`), so a polygon smaller than a triangle still refines the triangle around it, and a triangle that only touches the polygon along a side or at a vertex is not selected. `select="centroid"` selects the triangles whose centroid is inside.
- **Holes and boundaries.** The mesh has triangles only inside its domain, so the polygon may reach over the boundary and may contain holes. The part of it outside the domain selects nothing, and a hole it contains stays empty. Boundary segments inside the polygon are split at their midpoints as the triangles next to them shrink, and each half keeps the marker of its segment. A hole made with `fd.circle` stays the polygon it was, with the new points on its sides and not on the circle. `report["refine_local"]` says what the polygon met: `holes_inside` and `hole_markers`, `segment_splits` and `split_markers`, `polygon_area` and `covered_area`, and `clipped` when part of the polygon has no mesh under it. A polygon that covers no triangle refines nothing and gives a `RuntimeWarning`.
- **Only the selected part is held to the bounds.** The size limits apply to the selected triangles. The angle bound of the Delaunay method applies to them and to every triangle that is created. The rest of the mesh is left as it is, even where it does not meet the bound, which is the difference from `refine_triangles`, whose bounds hold over the whole mesh. The refinement still reaches a little outside the polygon, since a triangle that the polygon cuts is refined whole and the angle bound grades the mesh from the fine part to the coarse one.
- **Angle bound.** `min_angle` defaults to the smaller of $20^\circ$ and the smallest angle of the selected triangles (less $0.1\%$ for rounding), so that it can be reached at a sharp corner that the polygon covers. When the refinement reaches a sharper corner next to the polygon, the default is lowered to what that corner allows. `report["refine_local"]["min_angle"]` is the bound that was used. Asking for more than such a corner allows raises a `RuntimeError` that names the place.
- **Which method.** The Delaunay method needs a constrained Delaunay mesh, as `triangulate`, `smooth` and `rectangle_mesh` return. After `bisect_triangles` or `split_triangles`, and on a mesh from `mapped_mesh` that is not Delaunay, it raises a `ValueError`. Use `method="bisect"` there, or `fd.restore_delaunay` first, which changes triangles all over the mesh. On a structured mesh `method="bisect"` keeps the right-angled triangles, while the Delaunay method replaces them by an unstructured patch.

**Refining to a size function.** `fd.refine_to_size(mesh, h)` refines a mesh until no triangle has an edge longer than $h(x, y)$, for graded meshes. It is `max_edge` as a function of the place:

```python
coarse = fd.triangulate(boundary, holes=holes, max_area=0.1)
m = fd.refine_to_size(coarse, 0.02 + 0.1 * fd.abs(fd.x - 0.5))                         # an expression
m = fd.refine_to_size(coarse, lambda x, y: np.minimum(0.2, 0.01 + 0.3 * np.hypot(x, y)))   # a function of two arrays
```

- **What h can be.** A number, a function `h(x, y)` that is called with arrays, an expression in `fd.x`, `fd.y`, Constants and Functions, or a Function on another mesh that covers the domain. It must be positive. A function may return `np.inf` where nothing limits the size. Nothing is coarsened, so start from a coarse mesh.
- **The grade.** A size that jumps would put a small triangle next to a large one. `grade` (0.3 by default) is the largest slope of the size: $h$ is replaced by the largest function below it that changes by at most `grade` times the distance. An $h$ that is less steep stays as it is. A smaller grade gives a smoother mesh with more triangles. With `grade=None` only the angle bound grades the mesh.
- **What is guaranteed.** $h$ is sampled in each triangle at 7 points or more, at most about one percent of the size of the domain apart, and the smallest value is the longest edge allowed. For a constant $h$ the number of triangles is about that of `triangulate(max_edge=h)`. A detail of $h$ that is smaller than the distance of the samples can be missed.
- **Shape and method.** As in `refine_local`: every triangle that is created meets `min_angle` (20 by default), `exempt_corners=True` leaves out the tips of sharper corners, and `method="bisect"` works on a mesh that is not Delaunay. Without `exempt_corners` a sharp corner can lower the default bound for the whole mesh, and `report["refine_to_size"]["min_angle"]` has the bound that was used.
- **The report.** `h_min` and `h_max` are the range of the size that was used, and `graded` counts the triangles that the grade has made smaller.

**Optimizing the triangles.** `fd.optimize(mesh)` moves the vertices of a mesh so that its triangles come closer to equilateral and neighbors closer in size. It keeps the number of vertices and the domain:

```python
m  = fd.refine_to_size(coarse, 0.02 + 0.1 * fd.abs(fd.x - 0.5))
m2 = fd.optimize(m)                              # the same grading, better triangles
m2 = fd.optimize(fd.triangulate(boundary, max_area=1e-3), 1.0)     # equal sizes, for a uniform mesh
m2 = fd.optimize(m, boundary="fixed")            # the boundary vertices stay, for periodic sides
```

- **What it does.** It lowers the error of the linear interpolant of $|x|^2$, the energy of the optimal Delaunay triangulation (Chen and Xu, *J. Comput. Math.* 22 (2004), 299-308). Each pass moves the vertices one after the other and then flips edges until the mesh is constrained Delaunay again. For equal sizes neither step can raise the energy.
- **Against `smooth`.** On a mesh of an L-shaped domain with a hole and 9101 triangles, the mean of the smallest angles is $45.9^\circ$ after `triangulate`, $49.1^\circ$ after `smooth` and about $51^\circ$ after `optimize`. The standard deviation of the edge lengths falls from 19% of their mean to 16% and 10%.
- **The sizes.** By default the triangles keep the sizes that the mesh has, so a graded mesh stays graded. An `h` as in `refine_to_size` asks for others, and only its proportions matter. The vertices settle near where they are, so an `h` very different from the sizes of the mesh is followed only in part. Refine first, optimize after. An edge can become longer than the `h` of `refine_to_size`, which was rare in tests.
- **The boundary.** Vertices inside a straight side slide along it. Corners stay, and so do vertices where the marker changes, so the domain and every marked part are the same as before. With `boundary="fixed"` none of them moves.
- **The smallest angle** never falls below `min_angle` ($30^\circ$ by default) or what it was, whichever is smaller.
- **What it is not.** The vertices with 5 or 7 neighbors stay scattered, so the mesh is not smooth in the sense that superconvergence needs. Use `refine_uniform` for that, after `optimize`. Values at the vertices of the old mesh do not belong to the new one.

About 20 passes settle a mesh. The result is the same for any number of threads.

**Refining the whole mesh uniformly.** `fd.refine_uniform(mesh, levels)` splits every triangle into four similar ones by joining the midpoints of its sides, `levels` times. All angles stay what they are, $h$ is halved exactly at every level, and since every triangle is split there are no hanging nodes.

```python
coarse = fd.triangulate(boundary, holes=holes, min_angle=28, max_area=0.1, smooth=3)
m = fd.refine_uniform(coarse, 3)                       # 64 times the triangles, h divided by 8
parent = np.arange(m.ntriangles) // 4**3               # the coarse triangle of each fine one
fd.parallelogram_defect(m).exceptional_area(0.1)       # the part of the area where the mesh does not vary smoothly
```

- **Why it differs from a smaller `max_area`.** In a mesh from `triangulate` two neighboring triangles differ in size and shape by a fixed relative amount, however fine the mesh is. After `refine_uniform` the mesh inside each triangle of `coarse` is exactly uniform, and any two triangles that share an edge there form a parallelogram. That fails only across the edges of `coarse`, and the triangles next to those edges cover an area $O(h)$. This holds for any polygon with holes.
- **What it gives.** On such meshes the $P_1$ solution $u_h$ is closer to the interpolant $u_I$ than to the solution, $|u_h - u_I|_1 = O(h^{1+\rho})$ with $\rho = \min(\alpha, \sigma/2, 1/2)$, when the pairs of triangles are parallelograms up to $O(h^{1+\alpha})$ except on an area $O(h^\sigma)$ (J. Xu and Z. Zhang, Math. Comp. 73, 2004). Here $\sigma = 1$ and $\alpha$ is arbitrary, so the rate is at least $3/2$. The table is for a Poisson problem with a smooth solution on an L-shaped region with two holes.
- **Convergence studies.** Refining one coarse mesh gives a family of nested meshes with the same shapes at every level, so the rates are not disturbed by the differences between independent meshes.
- **Order of the steps.** Improve and refine locally first, with `smooth` and `fd.refine_local`, and call `refine_uniform` last. `smooth` or `restore_delaunay` on its result destroys the structure. The result is Delaunay only when `coarse` is Delaunay and has no obtuse triangle.
- **Numbering, markers and data.** Old vertices keep their numbers. Triangle $t$ becomes the triangles $4^k t, \dots, 4^k (t+1) - 1$ after $k$ levels, so data per triangle carry over with `np.repeat(data, 4**k)`. The halves of a side keep its marker, and opposite sides that match for a periodic space still match. Sides stay straight, so a hole made with `fd.circle` stays the polygon it was.

| levels | triangles | $\lvert u_h - u_I \rvert_1$ | rate | exceptional area | triangles from `triangulate` | $\lvert u_h - u_I \rvert_1$ | rate | exceptional area |
|---|---|---|---|---|---|---|---|---|
| 2 | 1440 | 6.48e-03 | 1.82 | 48% | 1202 | 2.02e-02 | 0.95 | 99% |
| 3 | 5760 | 1.78e-03 | 1.86 | 27% | 4705 | 1.06e-02 | 0.95 | 99% |
| 4 | 23040 | 4.82e-04 | 1.89 | 14% | 18854 | 5.04e-03 | 1.07 | 99% |
| 5 | 92160 | 1.29e-04 | 1.90 | 7% | 74877 | 2.59e-03 | 0.97 | 99% |

`fd.parallelogram_defect(mesh)` measures how smoothly any mesh varies. Two triangles that share the edge $(a, b)$ and have the opposite vertices $p$ and $q$ form a parallelogram when $p + q = a + b$. The defect of the edge is $|p + q - a - b|$, and `d.relative` is the defect over the longest edge of the pair. `d.exceptional_area(tol)` is the part of the area covered by triangles with an edge of relative defect above `tol`. On `rectangle_mesh` and `mapped_mesh` with the diagonal `"right"` or `"left"` the relative defect is zero or $O(h)$ everywhere. With `"alternate"` and `"crossed"` it is not.

**Refining with a grading.** `fd.refine_graded(mesh, levels)` makes the same triangles as `refine_uniform` and then moves their vertices by a fixed map of each coarse triangle onto itself. It grades towards corners and removes much of the jump in size between coarse triangles:

```python
coarse = fd.optimize(fd.triangulate(boundary, holes=holes, max_area=0.1))
m = fd.refine_graded(coarse, 4)                                     # gradual sizes
m = fd.refine_graded(coarse, 5, corners="reentrant", degree=2)      # and finer at the reentrant corners, for P2
m = fd.refine_graded(coarse, 5, corners=[(1, 1)], power=2.5)        # a corner and a power of your own
```

- **Towards a corner.** At a corner with the angle $\omega > \pi$ the solution behaves like $r^{\pi/\omega}$, and on uniform meshes the error of the gradient is only $O(h^{\pi/\omega})$ for every degree. With the power $p$ the size at the distance $r$ from the corner is about $r^{1 - 1/p}$ times that away from it. The full order $k$ needs $p > k\omega/\pi$, and the default is $1.2$ times that bound. Where a Dirichlet side meets a Neumann side the exponent is $\pi/(2\omega)$, so give twice that power.
- **Which corners.** `corners="reentrant"` takes the corners with an angle above $230^\circ$, which leaves out the vertices of a round hole. Otherwise give the points. They must be vertices of the coarse mesh.
- **The blend.** Each vertex of the coarse mesh gets a weight $w > 0$, and the barycentric coordinates change by $\lambda_i \to w_i \lambda_i / \sum_j w_j \lambda_j$. The Jacobian $w_1 w_2 w_3 / (\sum_j w_j \lambda_j)^3$ is positive, so no triangle turns over. The weights are those that make the jumps of the size across the coarse edges small. Equal triangles stay equal. The coarse mesh still decides the sizes, so use `refine_to_size` and `optimize` on it first.
- **Smoothness.** The map is fixed and smooth on each coarse triangle, so two neighbors inside one form a parallelogram up to $O(h^2)$, and the exceptional triangles along the coarse edges cover an area $O(h)$. This is the condition of `refine_uniform`, now for graded meshes. It does not hold at a corner that is graded to, where the map is not smooth. Superconvergence on graded meshes for such corners is studied by Chen and Li (*J. Comput. Math.* 28 (2010), 11-31).
- **Nested levels.** Without corners the map takes lines to lines, so the P1 functions of one level are P1 functions on the next. With corners only the vertices are nested.
- **What stays.** The coarse edges, the domain, the holes and the markers. Do not flip edges or move vertices afterwards.

On an L-shaped domain with the solution $r^{2/3}\sin(2\theta/3)$ the last observed rates of the gradient error are:

| elements | `refine_uniform` | `refine_graded(..., corners="reentrant")` | smallest angle |
|---|---|---|---|
| P1 | 0.66 | 0.97 | $25^\circ$ |
| P2 | 0.67 | 1.94 | $5.7^\circ$ |
| P3 | 0.67 | 2.85 | $1.5^\circ$ |

The large powers of the higher degrees make long triangles at the corner. The smallest angle settles as the levels grow. For smooth solutions the blend changes little: in two tests the error of the gradient fell by about 1%, and $|u_h - u_I|_1$ by 9% and 19%, with the rates of `refine_uniform`.

**Cutting spikes off.** A sharp corner of the domain forces a triangle with that angle, and only a change of the domain removes it. `fd.remove_spikes(mesh)` makes that change. It takes the thin triangles in the sharp corners out, and the edges behind them become the boundary.

```python
m = fd.triangulate(boundary, holes=holes, max_area=0.05, exempt_corners=True)
fd.find_spikes(m)                                      # the triangles that would go, nothing is changed
m2 = fd.remove_spikes(m, min_angle=20, marker=5)       # the new edges get the marker 5
r = m2.report["remove_spikes"]
r["removed_area"] / r["total_area"]                    # the part of the domain that is lost
```

- **What a spike is.** It starts at a corner of the domain with an angle below `min_angle`, and consists of the triangles below `min_angle` that are connected to that corner, when a nearly straight line of edges divides them from the rest. Otherwise it is taken from the tip inward, as long as the next triangle is below `min_angle` and has two edges on the boundary. On a mesh from `triangulate(..., exempt_corners=True)` that is usually one triangle for each sharp corner, and every triangle that is left meets `min_angle`.
- **What stays.** No vertex moves and none is added. A triangle inside the domain is never taken out, so no hole appears, and the domain is not cut in two. Thin triangles that are not in a sharp corner stay, and `r["still_below"]` counts all the triangles below `min_angle` that are left. A corner that cannot be cut without splitting or losing the domain is kept, with a `RuntimeWarning`.
- **Boundary conditions.** The new edges take the marker of the sides that were cut off, of the longer part when the two sides differ. `marker=` gives them one of their own, for a condition of their own.
- **How much is lost.** The triangles in the tips decide it. Refine there first, with `fd.refine_local(..., exempt_corners=True)`, to cut less of the domain.
- **Protection.** In a coarse mesh a single triangle can fill a long wedge, and cutting it off would take a large part of the domain. A spike with more than the fraction `max_removed` of the area (0.05 by default) is therefore kept, with a `RuntimeWarning`, and `r["large_corners"]` and `r["large_areas"]` list its corner and its area. The limit is for each spike, not for their sum. `max_removed=None` cuts all of them.
- **Numbering.** The vertices that are left keep their order, and `r["vertex_map"]` gives the new index of every old vertex, or $-1$. A nodal vector carries over as `u[r["vertex_map"] >= 0]`.

The solution on the new domain is not that of the old problem near the cut, since the domain is another one.

### 10.3 Structured meshes

`triangulate` decides where the vertices go. When you want to decide, build a structured mesh: a grid of $n_x \times n_y$ cells, each cut into triangles by a fixed rule.

```python
m = fd.rectangle_mesh(0, 0, 2, 1, 40, 20)                       # [0,2] x [0,1], 1600 triangles
m = fd.rectangle_mesh(0, 0, 2, 1, 40, 20, diagonal="crossed")   # 4 triangles per cell

arc = lambda r: (lambda s: np.c_[r*np.cos(s*np.pi/2), r*np.sin(s*np.pi/2)])
m = fd.mapped_mesh(bottom=[(1, 0), (2, 0)], right=arc(2.0),     # a quarter annulus
                   top=[(0, 1), (0, 2)], left=arc(1.0), nx=8, ny=24)
```

**Diagonals.** `"right"` cuts every cell along the `/` diagonal and `"left"` along `\`. Both are the classical test meshes, and both carry a directional bias that shows in anisotropic problems. `"alternate"` switches between them cell by cell like a checkerboard, which removes the bias. `"crossed"` adds a vertex at the center of each cell and makes four triangles, a mesh with the full symmetry of the grid. On square cells every pattern has all angles at least $45^\circ$.

**Curved regions.** `mapped_mesh` takes four sides meeting at four corners and fills the region by transfinite (Coons) interpolation of the unit square. A side is a callable $s \mapsto (x, y)$ on $[0, 1]$, an array of points, or two points for a straight side. The boundary vertices are the side samples exactly, and a straight-sided region gets its bilinear map, so a rectangle comes out as the exact tensor grid of the samples. A map that folds, because the sides cross or a cell is too distorted for the chosen diagonal, is refused with the first bad cell named. More cells or another diagonal usually cures the second case.

**Numbering and markers.** Grid vertex $(i, j)$ is point `j*(nx+1) + i`, so the grid is stored row by row from the bottom, and `crossed` puts the cell centers after the grid. Triangles follow cell by cell in the same order. This makes it easy to go back and forth between a mesh vector and a 2D array, `u.reshape(ny+1, nx+1)`. The four sides get the markers `(1, 2, 3, 4)` for bottom, right, top and left, or the `markers=` you pass. Each corner carries the marker of the side leaving it counter-clockwise, so $(0,0)$ is bottom and $(n_x, 0)$ right.

The result is an ordinary `Mesh2D`. `smooth`, `bisect_triangles`, `refine_triangles` and `m.validate()` all work on it. Smoothing leaves a uniform grid where it is, since every vertex already sits at the centroid of its ring. Refinement keeps the numbering append-only as usual, but the grid structure is of course lost where it refines.

**A mesh from somewhere else.** `fd.mesh_from_arrays(points, triangles)` turns any triangulation, for instance one read from a file, into a `Mesh2D`. It builds the neighbor links, re-orients clockwise triangles, constrains every boundary edge and marks the boundary vertices. It refuses overlapping or folded input, edges shared by more than two triangles, degenerate triangles and unused points. The structured generators are built on it.

### 10.4 Removing vertices

`remove_vertices(mesh, vertices)` coarsens a mesh by taking vertices out. Each removed vertex leaves a hole, the polygon of its neighbors, and the hole is refilled with triangles on those neighbors. No other vertex moves and none is added.

```python
P = np.asarray(m.points)
far = np.hypot(P[:, 0] - 0.5, P[:, 1] - 0.5) > 0.6          # a boolean mask, or a list of indices
m2 = fd.remove_vertices(m, far, min_angle=20)
u2 = u[m2.report["vertex_map"] >= 0]                           # a nodal vector carries over
```

**What the fill is.** Each hole is refilled by Delaunay ear clipping. On a Delaunay mesh, which is what `triangulate` returns, the result is exactly the Delaunay triangulation of the vertices that remain, since deleting a vertex changes nothing outside the triangles around it. On a mesh that is not Delaunay, for instance after `bisect_triangles`, the fill picks the valid ears with the largest angles instead. Either way no triangle is ever inverted or degenerate.

**Which vertices can go.** Any interior vertex, unless it ends an interior segment or its hole cannot be refilled without inverting a triangle or duplicating an edge. On the boundary, only a vertex in the middle of a straight side goes. Its two segments must carry the same marker, and its own marker must be that of the side (or of both its neighbors along the side). The two segments then merge into one, so the boundary and the area stay exactly as they were. Corners never go, and neither does a vertex that a marker singles out. `boundary=False` keeps every boundary vertex. A vertex that cannot go is kept, and `report["kept_reasons"]` says why. Removing one vertex can make a neighbor removable, so the list is swept until a sweep removes nothing.

**Quality.** Removing many neighboring vertices at once produces large triangles joined to small ones, and without a bound nothing stops that from making slivers. Removing everything outside a disk around a hole took a $28^\circ$ mesh down to $2.1^\circ$. `min_angle=`, `max_edge=` and `max_area=` refuse each removal whose new triangles would break them. With `min_angle=20` the same request kept 35 more vertices and ended at $20.4^\circ$.

**Numbering.** The removed points are dropped and the others renumbered in their original order. `report["vertex_map"]` gives, for every old vertex, its new index or $-1$. Because the surviving vertices do not move, a $P_1$ nodal vector restricts to the coarse mesh exactly by dropping entries, `u[vertex_map >= 0]`. This is interpolation onto the coarse mesh, not $L^2$ projection.

### 10.5 Quadrilateral meshes

A `QuadMesh` holds points, counter-clockwise convex quads, neighbors across each edge, and marked boundary segments, like `Mesh2D`.

| function | mesh |
|---|---|
| `rectangle_quad_mesh(x0, y0, x1, y1, nx, ny, markers=(1, 2, 3, 4))` | $n_x \times n_y$ rectangles, numbered as `rectangle_mesh` |
| `mapped_quad_mesh(bottom, right, top, left, nx, ny, markers=...)` | a four-sided region with curved sides, by transfinite interpolation (sides as in `mapped_mesh`) |
| `quadrangulate(boundary, holes, max_area=, max_edge=, min_angle=28, smooth=3, ...)` | any polygonal domain with holes, all quads |
| `quad_mesh_from_triangles(mesh, smooth=3)` | the all-quad mesh of any triangle mesh, for instance one refined locally |
| `quad_mesh_from_arrays(points, quads, segments=None, segment_markers=None, ...)` | from arrays, clockwise quads re-oriented, non-convex ones refused |

`quadrangulate` triangulates the domain with `triangulate`, splits every triangle into three quads at its edge midpoints and centroid, and smooths the interior vertices. Every quad of the split is convex, and a smoothing move that would break that is halved and then dropped, so the result is always valid. `max_area` and `max_edge` refer to the quads, and the triangles are made three times larger in area (twice as long in edge) to match. With the default `min_angle` the quad angles lie between about 30 and 145 degrees. Side markers carry over, and `m.remark(rule)` splits a ring into sides as `Mesh2D.remark` does for triangles ([Section 12.5](#125-systems-vector-fields-and-several-unknowns)).

## 11. Spaces in two dimensions

On a two-dimensional mesh `LagrangeSpace(mesh, k)` is the space of continuous piecewise polynomials of degree $k$: the $P_k$ element on the triangles of a `Mesh2D`, and the $Q_k$ element on the quadrilaterals of a `QuadMesh`. Everything in Sections [5](#5-functions) to [7](#7-solving) that is not tied to an interval carries over. Functions carry their coefficients, forms are written as inner products and compiled once, Jacobians are symbolic, and boundary data enter through a lift. Boundary conditions, the form language, the solvers and time stepping on these spaces are in [Section 12](#12-finite-elements-in-two-dimensions).

### 11.1 $P_k$ elements on triangles

With a `Mesh2D`, `LagrangeSpace(mesh, k)` is the classical $P_k$ element on the triangles, for any degree $k \ge 1$. The object it returns is a `LagrangeSpace2D`, the class that holds the 2D options, and `fd.FunctionSpace(mesh, "lagrange", k)` gives the same.

The nodes are the vertices, $k-1$ points on every edge and $(k-1)(k-2)/2$ points inside every triangle, so a triangle holds $(k+1)(k+2)/2$ of them. By default they sit on the uniform lattice. `nodes="lobatto"` moves them to Warburton's warp-and-blend points. These coincide with the equispaced points for $k \le 2$, put the 1D Gauss-Lobatto points on every edge, and keep the interpolation well conditioned at high degree. The basis is nodal, so the coefficients of a Function are its values at `V.dof_coordinates()` and `V.interpolate(f)` needs no solve. Internally each basis function is a combination of the orthonormal Dubiner polynomials, which keeps the evaluation accurate for any degree (tested to $k = 10$).

`V.interpolate(f)` takes a callable `f(x, y)`, a number, the values at `V.dof_coordinates()`, `None` for zero, or an expression in `fd.x`, `fd.y`, numbers, Constants and Functions, such as `u**2 + fd.Dx(u, 0)`. Test and trial functions are not allowed. A Function in the expression may live on any 2D space, its derivatives and components included. On the mesh of `V` it is read in a cell that holds the node, with no point location, so where a field or a derivative jumps across cells the node takes the value of one of them. On another mesh it is evaluated at the node, and a node outside that mesh gets NaN with a warning. The same holds on quadrilaterals and on `DGSpace2D`. A vector space takes `fd.as_vector([...])` or a `VectorFunction`, and a system takes one entry per block, `None` for zero.

`nodes=` works the same way on triangles and quads. The space, and so the Galerkin solution, does not depend on it, which the tests check to $10^{-11}$. Only the basis changes. The uniform basis is worse conditioned and interpolates worse at high degree. At $k = 8$ the $Q_k$ mass matrix on a $4 \times 4$ mesh with Dirichlet conditions has condition number 11 500 with uniform nodes and 68 with Lobatto nodes. At $k = 10$ the interpolation error of $1/(1 + 25 r^2)$ is 2.5 times larger with uniform nodes. The choice matters from about $k = 5$, so pass `nodes="lobatto"` for high degree. The 1D `LagrangeSpace` has the same option ([Section 3.2](#32-lagrangespacegrid-degree-bcfree-nodesequispaced-leftnone-rightnone)).

| numbering | rule |
|---|---|
| vertex $v$ | node $v$ |
| node $j$ of edge $g$ | node $n_v + g(k-1) + j$, counted from the lower vertex index of the edge |
| interior node $j$ of triangle $c$ | node $n_v + n_e(k-1) + c\,(k-1)(k-2)/2 + j$ |

Two triangles that share an edge read its nodes in opposite directions. The reference edge nodes are symmetric, so both see the same points and the basis is continuous across the edge.

### 11.2 $Q_k$ elements on quadrilaterals

`fd.LagrangeSpace(quadmesh, k)` is the space of continuous $Q_k$ elements on a quadrilateral mesh. The object it returns is a `LagrangeSpaceQ`. It is used exactly like the triangle space: the same forms, systems and vector spaces, Dirichlet elimination by marker, `ds(marker)`, the solvers and Newton. Interior-facet terms (`dS`) are implemented for triangles only.

The nodes are the tensor product of $k+1$ points in each direction, equally spaced by default and the Gauss-Lobatto points with `nodes="lobatto"`. That is $(k+1)^2$ per quad: the vertices, $k-1$ on each edge (the same points as on a triangle edge) and $(k-1)^2$ inside. The basis is the product of the 1D Lagrange polynomials on those points, so it is nodal without a Vandermonde inverse. With Lobatto nodes it is also well conditioned at high degree. The geometry is bilinear, so the cells need not be parallelograms. The Jacobian then varies inside a cell, and the quadrature cache stores $J^{-1}$ at every point. The mapped space contains every polynomial of total degree $k$ on any convex quad, and all of $Q_k$ on parallelograms, which is what the approximation needs.

Quadrature is the tensor Gauss rule. On quads the degree inference counts the degree **per variable**, where a derivative lowers the degree in one variable only, so a $Q_1$ stiffness matrix gets two points per direction and has no spurious (hourglass) modes.

### 11.3 Vector fields and systems

`fd.VectorFunctionSpace(mesh, k, ...)` is a vector field, one `LagrangeSpace(mesh, k, ...)` per component with the same conditions, and `fd.ProductSpace(V, Q, ...)` joins spaces on one 2D mesh into a system (it returns a `ProductSpace2D`). The unknowns are numbered block by block. Test, trial and known functions of a system unpack **by block**, so a vector block arrives as a vector expression and a scalar block as a scalar one.

```python
V = fd.VectorFunctionSpace(m, 2, dirichlet=[1, 3, 4])     # P2 velocity, one P2 space per component
Q = fd.LagrangeSpace(m, 1)                                 # P1 pressure
W = fd.ProductSpace(V, Q)                                  # the pair (u, p), numbered u first
```

**Known fields.** `fd.Function(W)` is a `ProductFunction`, and on a `VectorFunctionSpace` a `VectorFunction`, which is also a vector expression (`dot(grad(w), w)`, `div(w)`, `w[0]`). `u, p = w` unpacks it by block for forms, and `w.split()` gives copies as Functions. On a `VectorFunction`, `w.at(points)` evaluates the field and `w.plot()` draws its magnitude. `w.project([u0, p0])` and `w.interpolate([u0, p0])` set it from per-block data (`W.project` is the $L^2$ projection, and with a slip condition it projects the velocity components together).

The unpacked `u` and `p` are symbols, not arrays. They hold no coefficients of their own and point back to `w`, so a form built from them reads `w.vector` each time it is assembled. Whatever changes `w.vector` in place (`fd.newton(R, w)`, `rk.step(w)`, `w.assign(...)`, `w.vector[:] = ...`) is seen by every form that contains `u` or `p`, with no need to unpack again:

```python
W = fd.ProductSpace(fd.LagrangeSpace(m, 1), fd.VectorFunctionSpace(m, 1))   # (eta, u): scalar block first
w = fd.Function(W)
eta, vel = w                                   # symbols for forms, tied to w
mass = fd.form(eta * fd.dx)
rk.step(w)                                     # w.vector is overwritten in place
mass.assemble()                                # the mass of the new state
snapshot = w.split()[0].vector.copy()          # split() copies: later steps leave it alone
```

### 11.4 Raviart-Thomas, Nédélec and broken $P_k$

Three more families live on the triangles of a `Mesh2D`. They are what mixed methods and electromagnetics need.

| family | call | conformity | per triangle |
|---|---|---|---|
| Raviart-Thomas $RT_k$, $k \ge 1$ | `fd.FunctionSpace(m, "RT", k)` or `fd.RTSpace(m, k)` | $H(\mathrm{div})$, normal component continuous | $k(k+2)$ |
| Nédélec, first kind $N1curl_k$, $k \ge 1$ | `fd.FunctionSpace(m, "N1curl", k)` or `fd.N1curlSpace(m, k)` | $H(\mathrm{curl})$, tangential component continuous | $k(k+2)$ |
| broken $P_k$, $k \ge 0$ | `fd.FunctionSpace(m, "DG", k)` or `fd.DGSpace(m, k)` | none, every triangle its own | $(k+1)(k+2)/2$ |

The degree follows UFL. $RT_k$ and $N1curl_k$ contain $P_{k-1}^2$ and lie in $P_k^2$, so $RT_1$ and $N1curl_1$ are the lowest order, with one function per edge. $RT_k = P_{k-1}^2 + \mathbf{x}\,\tilde P_{k-1}$ and $N1curl_k = P_{k-1}^2 + (-y, x)\,\tilde P_{k-1}$, with $\tilde P_{k-1}$ the homogeneous polynomials of degree $k-1$. In 2D the second is the first turned by 90 degrees. The reference basis is the dual of the degrees of freedom, built by inverting a generalized Vandermonde matrix on the Dubiner polynomials as for $P_k$, and it is mapped to each triangle by the contravariant Piola map $\varphi = J\hat\varphi/\det J$ ($RT$) or the covariant one $\varphi = J^{-T}\hat\varphi$ ($N1curl$).

**Degrees of freedom.** On each edge, $k$ of them: the normal ($RT$) or tangential ($N1curl$) component times the edge length, at the $k$ Gauss-Legendre points of the edge. The direction is that of the global edge, from its lower to its higher vertex index, and the normal is that direction turned clockwise. A triangle whose own edge runs the other way reads the points in reverse and takes minus the global function. On the space, the $k$ edge values are equivalent to the moments of the trace against $P_{k-1}$ on the edge. Inside each triangle (for $k \ge 2$) there are $k(k-1)$ moments against the polynomials of degree $k-2$. The edge values and the interior moments are the coefficients of a Function. `V.interpolate(f)` is the canonical interpolant. It projects the trace on each edge onto $P_{k-1}$ (a Gauss rule of $k+3$ points) and takes the interior moments with a rule exact to degree $2k+4$. It reproduces $RT_k$ and $N1curl_k$ exactly, and it commutes with the derivative, so $\mathrm{div}$ of the $RT$ interpolant is the $L^2$ projection of $\mathrm{div}\, u$ onto $DG_{k-1}$ (the curl likewise for $N1curl$). A divergence-free field therefore stays divergence-free to quadrature accuracy. `V.interpolate` also takes a vector expression, `fd.as_vector([...])` in `fd.x`, `fd.y`, numbers, Constants and Functions, a `VectorFunction` or a Function of an $RT$ or $N1curl$ space, evaluated at the sample points by point location, and `None` for zero.

**Vector arguments.** The test, trial and known functions of $RT$ and $N1curl$ are vectors of two components, so `fd.div(u)`, `fd.curl(u)`, `fd.dot(u, v)`, `u[0]` and `fd.grad(u)` act on them as on a `VectorFunctionSpace`. `fd.curl(u)` of a 2D vector is the scalar $\partial_x u_y - \partial_y u_x$, and of a scalar $s$ the vector $(\partial_y s, -\partial_x s)$ (`fd.rot` is the same). `fd.Function(V)` is a `VectorElementFunction`. `w.at(points)` gives $(n, 2)$ values, `w.at(points, what="div")` or `"curl"` the derivative, and `w.plot(what=...)` draws the magnitude with arrows, or the divergence or curl.

```python
V = fd.RTSpace(m, 2)
w = fd.Function(V).interpolate(lambda x, y: (1 + 2*x - y, 3*y + x))
w.at([[0.3, 0.4]]), w.at([[0.3, 0.4]], what="div")     # [[1.2, 1.5]] and [5.0]
fd.form(fd.div(w) * fd.dx).assemble()                   # 5.0, the integral over the unit square
```

**Essential conditions.** $u\cdot n$ is essential in $H(\mathrm{div})$ and $u \times n$ in $H(\mathrm{curl})$. `dirichlet=[markers]`, `bc="dirichlet"` and `dirichlet={marker: data}` eliminate the edge degrees of freedom on those sides, as for Lagrange nodes. The data are either a vector field `lambda x, y: (gx, gy)`, whose normal or tangential part is used, or a scalar `g(x, y)`. For $RT$ a scalar is the normal component $u\cdot n$, with the outward normal. For $N1curl$ it is the tangential component $u\cdot t$, with the boundary positively oriented (the domain on the left). That is counter-clockwise on the outer boundary and clockwise around a hole. An interior side has no outward normal, so it takes vector data only. The edge values are $L^2$ projections of the data, so the flux or circulation through every side is exact. `V.lift(...)`, `fd.solve` and `fd.newton` use these data as they use Dirichlet data. Natural data enter through `ds`, with `fd.FacetNormal()`.

**Broken $P_k$.** `fd.DGSpace(m, k)` on a `Mesh2D` returns a `DGSpace2D`: the nodal $P_k$ basis of `LagrangeSpace2D` on every triangle with nothing shared, so a Function is two-valued on every edge. It has no condition built in, and boundary data enter weakly through `ds`. Forms couple its triangles through interior facets (`dS`, `jump`, `avg`, `n('-')`), for DG schemes ([Section 12.9](#129-discontinuous-galerkin-on-triangles)), and it is also the scalar partner of mixed methods ($RT_{k} \times DG_{k-1}$).

All three join systems through `fd.ProductSpace(V, Q)`, where an $RT$ or $N1curl$ block unpacks as a vector and a DG block as a scalar ([Section 12.8](#128-mixed-and-hcurl-problems)). They are written to VTK with every cell's points apart, so the jumps show as they are. Quadrilaterals and curved edges are not supported for these families yet. Of the three, only `DGSpace` supports periodic sides ([Section 12.9](#129-discontinuous-galerkin-on-triangles)). The tests check the duality of the basis, the continuity of the normal or tangential component across every edge to $10^{-14}$ on distorted meshes with random vertex numbering, the interpolation and its commuting property, the exact sequence ($\nabla P_k \subset N1curl_k$, $\mathrm{rot}\, P_k \subset RT_k$), and the convergence rates of [Section 12.8](#128-mixed-and-hcurl-problems). They also compare the reference spaces with those of Basix for $k \le 5$, and the discrete spectra of div-div and curl-curl with scikit-fem's elements on the same mesh (agreement to $10^{-15}$), when those packages are installed.

## 12. Finite elements in two dimensions

A Poisson problem with mixed boundary conditions on a rectangle:

```python
import numpy as np, femd as fd

m = fd.rectangle_mesh(0, 0, 2, 1, 32, 16)          # markers 1, 2, 3, 4: bottom, right, top, left
V = fd.LagrangeSpace(m, 3, dirichlet=[1, 4])     # u given on the bottom and the left
u, v = fd.TrialFunction(V), fd.TestFunction(V)

f = 3 * fd.exp(fd.x) * fd.sin(2 * fd.y)            # g, h, g1, g4 below are data of the same kind
a = fd.dot(fd.grad(u), fd.grad(v)) * fd.dx + 3 * u * v * fd.ds(3)       # Robin on the top
L = f * v * fd.dx + g * v * fd.ds(2) + h * v * fd.ds(3)                 # Neumann on the right
uh = fd.solve(a, L, dirichlet={1: g1, 4: g4})      # numbers or callables g(x, y)
uh.plot(mesh=True)
```

### 12.1 Boundary conditions

A side of the mesh is named by its segment marker, the one `triangulate`, `rectangle_mesh` and `mapped_mesh` assign ([Section 10](#10-two-dimensional-meshes)). A Dirichlet condition is **built in by elimination**, as the 1D spaces build theirs in. The nodes on the named sides are not degrees of freedom of `V`, so `V.dim` counts only the free ones, matrices are square on them and stay symmetric positive definite for an elliptic form.

| constructor | condition |
|---|---|
| `LagrangeSpace(m, k)` | none built in. Every side is natural (homogeneous Neumann unless a `ds` term says otherwise). |
| `LagrangeSpace(m, k, bc="dirichlet")` | Dirichlet on every exterior side, whatever its marker. |
| `LagrangeSpace(m, k, dirichlet=[1, 3])` | Dirichlet on the sides with markers 1 and 3. |
| `LagrangeSpace(m, k, periodic=[(4, 2), (1, 3)])` | side 2 identified with side 4, side 3 with side 1 (below). |
| `LagrangeSpace(m, k, dirichlet={1: 0.0, 3: g})` | Dirichlet on sides 1 and 3, with their data. |
| `LagrangeSpace(m, k, bc="dirichlet", data=g)` | Dirichlet on every exterior side, with the data $g$. |

Data are carried by a lift, a Function of `V.unconstrained` that holds the boundary values on the eliminated nodes and zero elsewhere.

```python
ug = V.lift(0.5)                             # the same value on every Dirichlet side
ug = V.lift(lambda x, y: x * y)              # g(x, y), vectorized over arrays
ug = V.lift(fd.x * fd.y)                     # the same, as an expression in fd.x and fd.y
ug = V.lift({1: 0.0, 3: g3})                 # per marker, sides left out get zero data
```

Data given with the space, `dirichlet={marker: data}` or `data=` (anything `V.lift` takes), are used by every `fd.solve`, `fd.newton` and `fd.IRK` on the space and by `V.lift()`. Data given to a call, `fd.solve(a, L, dirichlet=...)`, apply to that call only and replace them. A callable $g(x, y, t)$ or $g(t)$ is data in time for `fd.IRK`. An expression in `fd.x`, `fd.y`, numbers and Constants, such as the inflow profile `(4*y*(1 - y), 0.0)` of a vector block, is data constant in time, and `V.interpolate` takes one too.

The solution of $a(u, v) = L(v)$ with these data is $u = u_0 + u_g$ with $u_0$ in $V$ solving $a(u_0, v) = L(v) - a(u_g, v)$, exactly as in [Section 4.1](#41-lifting-step-by-step). `fd.solve(a, L, dirichlet=...)` does those steps. Without `dirichlet=` it uses the data given with the space. Either way it returns a Function of `V.unconstrained`. With no data anywhere it returns a Function of `V`, with homogeneous data. Where two sides with different data meet, the corner takes the data of the larger marker.

**Periodic conditions** identify two sides. `periodic=(a, b)` makes side `b` a copy of side `a`, and a list of pairs combines several, so a rectangle from `rectangle_mesh` is doubly periodic with

```python
V = fd.LagrangeSpace(m, 3, periodic=[(4, 2), (1, 3)])       # left = right, bottom = top
V = fd.LagrangeSpace(m, 2, dirichlet=[1, 3], periodic=(4, 2)) # a channel, periodic in x
```

The two sides must match node for node after a translation, which is found from the sides themselves, so any parallelogram works (`V.periodic_info` gives the shift of each pair). The structured meshes and `rectangle_quad_mesh` qualify. A `triangulate` mesh qualifies only when its refinement puts the same nodes on both sides, which it often does not. A mesh that does not match, such as one refined near one side only, is refused with a `ValueError`. The error names the node that has no partner, or gives the node counts of the two sides when they differ. The nodes of side `b` are not degrees of freedom of their own. They share those of side `a`, the four corners of a doubly periodic rectangle become one node, and assembly adds the element contributions of identified nodes, so forms, solvers, `fd.IRK` and `fd.ERK` need nothing new. `V.dim` counts one node per class, $N^2 k^2$ for $P_k$ on an $N \times N$ torus. A side may not be both periodic and Dirichlet, so `bc="dirichlet"` does not combine with `periodic=`. The two combine on different sides, and a class touching a Dirichlet side is eliminated. `VectorFunctionSpace(m, k, periodic=...)` passes it to every component, and it combines with `slip=` on the other sides. A doubly periodic operator such as $-\Delta$ has the constants in its kernel, so it needs a zeroth-order term or a mean-value constraint to be solvable. The tests find the rates $k + 1$ in $L^2$ for $k = 1, 2, 3$ on triangles and quads, and Gauss IRK advection on the torus keeps the mass and the $L^2$ norm to round-off.

Neumann and Robin data are natural, written with `ds`.

| measure | integrates over |
|---|---|
| `ds` | every exterior side |
| `ds(2)` | the sides with marker 2 |
| `ds((2, 3))` | the sides with marker 2 or 3 |

`fd.FacetNormal()` is the outward unit normal on those sides, so a flux is `fd.dot(q, fd.FacetNormal()) * v * fd.ds`.

### 12.2 The form language in 2D

| symbol | meaning |
|---|---|
| `fd.x`, `fd.y` | the coordinates |
| `fd.Dx(e, 0)`, `fd.Dx(e, 1)` | $\partial e / \partial x$, $\partial e / \partial y$ |
| `fd.grad(e)` | $(\partial_x e, \partial_y e)$, a vector expression |
| `fd.div(w)` | $\partial_x w_0 + \partial_y w_1$ |
| `fd.dot(a, b)`, `fd.inner(a, b)` | $a \cdot b$ for vectors, $ab$ for scalars |
| `fd.as_vector([a, b])` | a vector from two scalar expressions |
| `fd.curl(e)`, `fd.rot(e)` | $\partial_x e_1 - \partial_y e_0$ for a vector, $(\partial_y e, -\partial_x e)$ for a scalar |
| `fd.abs`, `fd.sign`, `fd.max_value(a, b)`, `fd.min_value(a, b)` | for numerical fluxes, with symbolic derivatives |
| `e('-')`, `e('+')`, `fd.jump(e)`, `fd.jump(e, n)`, `fd.avg(e)` | the two traces on an interior facet and their combinations, in `dS` terms on triangles ([Section 12.9](#129-discontinuous-galerkin-on-triangles)) |
| `fd.FacetNormal()` | the outward normal in `ds` terms, `n('-')` and `n('+')` in `dS` terms |

`D(u)` belongs to 1D meshes and is refused on a 2D space with a pointer to `grad` and `Dx`. A vector is not an integrand. Reduce it to a scalar with `dot`, `inner` or a component first. Only first derivatives enter a form on a 2D space, broken $P_k$ included, so a form with $\partial_x^2 u$ is refused. Integrate it by parts.

A Function is evaluated with `u.at(points)` for an `(n, 2)` array, or `u.at(x, y)` with arrays of any shape. `deriv="x"` or `deriv="y"` gives a derivative, and points outside the mesh give NaN. `u.plot()` draws it, and `V.triangulation(u)` returns a matplotlib `Triangulation` and the values on it, for custom plots. A Function of a space on another mesh can enter a form. It is then evaluated at the quadrature points by point location.

The quadrature degree is inferred from the polynomial degree of every term, as in 1D, with a non-polynomial function counted as degree $k+1$ ([Section 6.7](#67-quadrature)). On triangles, low degrees use symmetric rules (1, 3 and 7 points, exact to degrees 1, 2 and 5). Higher degrees use a collapsed Gauss rule, exact at any degree. Quadrilaterals use the tensor Gauss-Legendre rule. `dx(8)` or `ds(2, quad_degree=6)` override the inference. On a 2D mesh this number is the degree of exactness, not a number of points.

### 12.3 Matrices and solvers

A bilinear form on a 2D space assembles into a `SparseMatrix`, FEMd's own compressed sparse row store. The pattern is built once per pair of spaces and shared, so a mass and a stiffness matrix of one space hold one copy of the indices and their sum adds two value arrays. `A.tocsr()` is a SciPy view of the same arrays, with no copy.

| solver | call | use |
|---|---|---|
| sparse Cholesky | `A.solver()` | the default for a symmetric matrix with a positive diagonal. FEMd's own $LDL^T$ with AMD ordering, in C++, factored once. |
| pivoting $LDL^T$ | `A.solver()`, `A.solver("ldlt")` | the default for a symmetric matrix that is not positive definite (a saddle point such as Stokes, Helmholtz), and the fallback when the Cholesky meets a pivot $\le 0$. FEMd's own multifrontal $LDL^T$ with $1\times1$ and $2\times2$ pivots, in C++. |
| sparse LU | `A.solver()`, `A.solver("lu")` | the default for a nonsymmetric matrix (convection-diffusion, the Navier-Stokes Jacobian). FEMd's own multifrontal LU with threshold pivoting, in C++, real or complex. Options `method=` (`"frontal"`, `"columns"`), `ordering=` (`"auto"`, `"ata"`, `"amd"`, `"natural"`) and `pivot_tol=` (0.1). |
| SuperLU | `A.solver("superlu")` | SciPy's LU, kept for comparison. SciPy's solver is looked up only here, so if a SciPy update breaks it, only this backend fails. |
| CG | `fd.cg(A, b, M=A.preconditioner("ilu0"))` | symmetric positive definite systems. Runs in C++. |
| GMRES, LGMRES | `fd.gmres(A, b, M=...)`, `fd.lgmres(A, b, M=...)` | nonsymmetric systems. Runs in C++ with a native `A` and `M`. |
| iterative as a solver | `A.solver("cg", M="ssor", tol=1e-12)` | the same, behind the `solve()` interface |
| dense LU | `A.solver("dense")` | small problems and tests |

The preconditioners `"jacobi"`, `"ssor"` (with `omega`) and `"ilu0"` are built in C++ from the matrix and are applied without a round trip through Python. For a symmetric matrix SSOR and ILU(0) are symmetric, so either may precondition CG. ILU(0) of a $P_2$ or higher stiffness matrix is not guaranteed positive, and `P.min_pivot` reports the smallest pivot it met. SSOR and ILU(0) work on the matrix reordered by reverse Cuthill-McKee (`ordering="rcm"`, the default), which brings the entries they drop closer to the diagonal. On unstructured meshes ILU(0) then needs 30 to 45 percent fewer CG iterations, and SSOR 10 to 20 percent. `ordering="natural"` keeps the numbering of the space.

**Lumped mass.** `V.mass_matrix(lumped=True)` is a diagonal `SparseMatrix`. On a $Q_k$ space with `nodes="lobatto"` it is the tensor Gauss-Lobatto rule at the nodes, the entries of `u*v*dx(scheme="lobatto")`, whose off-diagonal entries are exactly zero on any quadrilateral mesh. On the other Lagrange and DG spaces it is the row sums of the mass matrix. $RT$ and $N1curl$ spaces have no lumped mass. The row sums are positive for $P_1$, $P_3$ and $P_5$, and for $Q_k$ up to $k = 7$. Where one is not positive, `lumped=True` raises `ValueError`. This happens for $P_2$, whose vertex rows sum to zero, and for $P_4$ and $P_6$. Systems (`VectorFunctionSpace`, `ProductSpace`) are lumped field by field, also with a slip condition. With the Gauss-Lobatto rule on $Q_k$ the eigenvalues of $-\Delta$ keep their order $2k$ ([Section 6.7](#67-quadrature)).

On the unit square with $P_2$ and $h = 1/150$ (89 401 unknowns), CG with ILU(0) needs 207 iterations, against 353 in the natural numbering. The sparse Cholesky solves this system faster than SuperLU and than CG.

**The sparse Cholesky.** `sparse/cholesky.hpp` factors $P A P^T = L D L^T$ with $L$ unit lower triangular, in three phases. The ordering $P$ is an approximate minimum degree ordering (`sparse/amd.hpp`, after Amestoy, Davis and Duff), with supervariables, mass elimination, aggressive absorption, dense rows held back, and a post-order of the assembly tree. The symbolic phase finds the elimination tree (Liu's algorithm with path compression) and the column counts of $L$ (Gilbert, Ng and Peyton), in time about linear in the entries of $A$. The numeric phase is multifrontal. The columns are grouped into supernodes, runs of columns with nested structure, and a supernode absorbs the child just before it when the merged front keeps few explicit zeros (CHOLMOD's rule, as in the sparse LU). The front of a supernode is the dense lower triangle on its columns and the rows below them. It is assembled from $A$ and the contribution blocks of its children, its columns are eliminated in panels of 32 with dense updates, and what is left on the rows below is the contribution block for its parent. The supernodal tree is cut into subtrees that are factored concurrently, and the large fronts above them share their work between the threads ([Section 1.1](#11-openmp)). The factor has the same bits for any number of threads. `S.factor.supernodes`, `max_front` and `factor_subtrees` report the fronts and the cut. `S.factor.timings` gives the seconds of each phase of the last factorization (`prune`, `ordering`, `symbolic`, `numeric`, `partition`), as for the sparse LU. A new factor of a matrix with the same pattern and the same exact zeros as a factor still in use, such as a matrix assembled again from the same form at each Newton step, takes that factor's ordering and analysis, and only the numeric phase is done. The result is the same bit for bit as with a new analysis. `S.factor.analysis_reused` tells whether it happened. No square roots are taken and no pivoting is done, which a symmetric positive definite matrix never needs. `S.factor` of `S = A.solver()` holds the factorization, with `nnz_L`, `flops`, `min_pivot`, `permutation()` and `refactor(K)` for new values on the same pattern. It is a `SparsePreconditioner`, so `fd.cg(A, b, M=S)`, and `fd.ERK` on a `SparseMatrix`, apply it in C++ without a Python round trip.

**Exact zeros in the pattern.** The sparse Cholesky, the pivoting $LDL^T$ and the sparse LU leave the stored entries that are exactly zero out of the ordering and the factor. A form on a `ProductSpace` stores every pair of fields, including the pairs that no term couples, such as the $\eta$-$u$ blocks of a Boussinesq left side or the pressure block of Stokes. Counted as couplings, these zeros would join independent fields and fill the factor with entries that come out zero. `S.factor.dropped_zeros` gives the number of entries left out. A `refactor(K)` with values that are nonzero where zeros were left out orders and analyzes the matrix again.

| BBM-BBM matrix (205 531 unknowns, P2, slip) | stored factor |
|---|---|
| sparse Cholesky (AMD) | $L$: 13.4 M entries |
| SuperLU (symmetric mode) | $L$ and $U$: 27.3 M entries |

On this matrix the sparse Cholesky also factors and solves faster than SuperLU.

`positive_definite=False` (`A.solver("cholesky", positive_definite=False)`) accepts negative pivots and refuses only a zero one. That factors symmetric quasi-definite matrices, such as $\begin{pmatrix} K & G \\ G^T & -C \end{pmatrix}$ with $K$ and $C$ positive definite, but an indefinite matrix may then be factored inaccurately. The Stokes saddle point, with its zero pressure block, needs pivoting and goes to the pivoting $LDL^T$.

**The pivoting $LDL^T$.** A symmetric matrix that is not positive definite is factored by `sparse/ldlt.hpp`, a multifrontal $LDL^T$ after Duff and Reid. It uses the AMD ordering, post-orders the elimination tree, merges small supernodes with a child as the Cholesky does, and eliminates each supernode in a dense front. $D$ has $1\times1$ and $2\times2$ blocks, chosen by a threshold test that bounds the growth of the factors (`threshold=0.01` by default), so the factorization is stable for any nonsingular symmetric matrix. A variable that fails the test is delayed to the parent front. `S.factor.inertia` gives the numbers of positive, negative and zero eigenvalues. For Stokes these are the velocity and the pressure unknowns, which checks that the discrete problem is well posed. On a Taylor-Hood channel with 179 501 unknowns it factors much faster than SuperLU. The pivots of a front are taken from a window of 32 fully summed columns, which are kept up to date, and the rest of the front is updated afterwards by dense blocks. Independent subtrees are factored concurrently, and the solves run in parallel through the same tree ([Section 1.1](#11-openmp)). `S.factor.factor_subtrees` reports the cut and `S.factor.timings` the seconds of each phase.

**The sparse LU.** A nonsymmetric matrix is factored by `sparse/lu.hpp` with threshold pivoting. The pivot of a column is an entry at least `pivot_tol` (0.1) times the largest entry of the column. It is the diagonal when the diagonal passes this test, and the largest candidate otherwise. This bounds the growth of the factors per step by the reciprocal of `pivot_tol`. The default method (`method="frontal"`, `sparse/lu_frontal.hpp`) is multifrontal, after Duff and Reid and MA41. It orders the pattern of $A + A^T$ by AMD (any `ordering=` but `"natural"` gives this order) and groups its elimination tree into supernodes. The front of a supernode is a dense square matrix on its variables, on the rows and columns below them, and on the variables its children could not eliminate. It is assembled from $A$ and the children's contribution blocks, and eliminated in panels with dense updates. A supernode absorbs the child just before it when the merged front keeps few explicit zeros (relaxed amalgamation, with CHOLMOD's thresholds). Fewer and larger fronts mean less copying and more room for pivots. On the vortex-shedding matrix the fronts drop from 4063 to 2135 and the delayed pivots from about 250 to 20. The pivot rows are chosen among the fully summed rows of the front only, so the fill is that of the symmetric pattern. A column with no acceptable pivot there is delayed, with its row, to the parent front, where more of it is summed. `S.factor` reports `method`, `ordering`, `nnz_L`, `nnz_U`, `off_diagonal_pivots`, `delayed_pivots`, `fronts`, `max_front`, `min_pivot` and `max_pivot`. The alternative `method="columns"` is the left-looking column algorithm of Gilbert and Peierls, whose pivots may move anywhere. It suits a matrix whose pattern is far from symmetric. With `ordering="auto"` it orders the columns by AMD of $A + A^T$ when the diagonal is full and nonzero, and otherwise by AMD of the pattern of $A^T A$ (the bound of Gilbert and Ng behind COLAMD). On the complex stage matrix of the vortex-shedding problem with 17 051 unknowns the frontal method fills 2.0 million entries against 3.3 for the column method and 4.5 for SuperLU, and factors faster than both. The complex systems of `fd.IRK` go through it as two real matrices on one pattern. The solves run in parallel through the tree of the fronts, which holds $L$ and $U$ ([Section 1.1](#11-openmp)). `S.factor` reports `subtrees`, `top_nodes`, `top_chains`, `top_levels`, `top_steps` and `top_fraction`. `tree_contained` is `True` when the factors lie in the tree, which they always do by construction. Otherwise the solves would run serially. `S.factor.refactor(A2)` keeps the ordering and the symbolic analysis and repeats only the numeric phase, for a matrix with the same pattern. `S.factor.timings` gives the seconds spent in each phase of the last factorization (`ordering`, `symbolic`, `numeric`, `export`, `partition`).

### 12.4 Accuracy

The tests solve $-\Delta u = f$ with $u = \sin \pi x \sin \pi y$ for $k = 1$ to $4$ and observe the optimal rates, $k+1$ in $L^2$ and $k$ in $H^1$. The same rates hold with Dirichlet data on two sides, Neumann data on a third and Robin data on the fourth, and for $u - \Delta u = f$ with a flux written through the normal. On a curved domain the boundary is the polygon of the mesh, which limits the accuracy to second order whatever $k$ is. Curved (isoparametric) elements are not available yet.

**Quadrilaterals.** The same problem converges at the rate $k+1$ in $L^2$ for $k = 1$ to $4$ on rectangles, on smoothly distorted non-parallelogram quads, and on `quadrangulate` meshes with holes (1.98, 3.11, 4.07 for $k = 1, 2, 3$). Taylor-Hood $Q_2/Q_1$ Stokes converges at 3 (velocity) and 2 (pressure). The cylinder benchmark of [Section 12.5](#125-systems-vector-fields-and-several-unknowns) on a quad mesh from the same refined triangulation gives $c_D = 5.5763$, $c_L = 0.01058$ and $\Delta p = 0.1175$.

### 12.5 Systems: vector fields and several unknowns

A system is written as on paper. Taylor-Hood elements for the Stokes equations, on the spaces of [Section 11.3](#113-vector-fields-and-systems):

```python
V = fd.VectorFunctionSpace(m, 2, dirichlet=[1, 3, 4])     # P2 velocity
Q = fd.LagrangeSpace(m, 1)                                 # P1 pressure
W = fd.ProductSpace(V, Q)                                  # Taylor-Hood
(u, p), (v, q) = fd.TrialFunctions(W), fd.TestFunctions(W)
a = (nu * fd.inner(fd.grad(u), fd.grad(v)) - p * fd.div(v) - q * fd.div(u)) * fd.dx
L = fd.dot(f, v) * fd.dx + fd.dot(g, v) * fd.ds(2)         # f, g vector expressions
w = fd.solve(a, L, dirichlet=[u_data, None])              # one entry per block
uh, ph = w.split()
```

**Vector and matrix expressions.** `grad` of a vector is the matrix $\nabla u_{ij} = \partial u_i / \partial x_j$, so `dot(grad(u), b)` is $(b \cdot \nabla) u$ and the convective term $(u\cdot\nabla)u \cdot v$ is `dot(dot(grad(u), u), v)`.

| expression | meaning |
|---|---|
| `grad(u)` | $\partial u_i / \partial x_j$ (a matrix) for a vector $u$ |
| `nabla_grad(u)` | its transpose, $\partial u_j / \partial x_i$ |
| `div(u)`, `div(A)` | $\partial_i u_i$, and the row divergence $\partial_j A_{ij}$ (so `div(grad(u))` is $\Delta u$) |
| `dot(a, b)` | vector-vector, matrix-vector, vector-matrix or matrix-matrix product |
| `inner(A, B)` | full contraction, $A : B$ for matrices |
| `outer(a, b)`, `transpose(A)`, `A.T`, `sym(A)`, `skew(A)`, `tr(A)`, `Identity(2)` | the usual |
| `as_vector([...])`, `as_matrix([[...], [...]])`, `u[i]`, `A[i, j]` | building and indexing |

Linear elasticity is written the same way:

```python
eps = lambda z: fd.sym(fd.grad(z))
sigma = lambda z: 2 * mu * eps(z) + lam * fd.tr(eps(z)) * fd.Identity(2)
a = fd.inner(sigma(u), eps(v)) * fd.dx
```

**Data.** A vector block takes a pair (one entry per component, each anything `LagrangeSpace.lift` takes), a callable returning the pair, or a dict `{marker: pair or callable}`. A system takes one entry per block, `None` for a block without data. `W.lift(...)`, `W.interpolate(...)`, `fd.solve(..., dirichlet=...)` and `fd.newton(..., dirichlet=...)` all read it this way. The data can also be given with the spaces, `VectorFunctionSpace(m, 2, dirichlet={3: (1.0, 0.0), 1: (0.0, 0.0)})` or `data=`, and a `ProductSpace` collects the data of its blocks.

**Newton.** A residual in $w = (u, p)$ of `W.unconstrained` (which carries the boundary data) is solved by `fd.newton(R, w, dirichlet=[u_data, None])`, with the exact Jacobian taken symbolically from the form, and the Newton-Krylov modes of [Section 7.5](#75-newton-krylov) work as well. Three checks:

| problem | result |
|---|---|
| Stokes, Taylor-Hood $P_2/P_1$, $N = 4 \ldots 32$ | rates 2.98 ($u$, $L^2$), 2.00 ($u$, $H^1$), 2.09 ($p$, $L^2$) |
| Navier-Stokes, Kovasznay flow, $Re = 40$ | Newton in 5 iterations, $\|R\|$ from $1$ to $7\cdot10^{-13}$, velocity rate 3 |
| 2D-1 cylinder benchmark (Schäfer and Turek), $Re = 20$, 74 826 unknowns | $c_D = 5.5764$ (ref. 5.5795), $c_L = 0.01061$ (0.010619), $\Delta p = 0.1178$ (0.11752) |

The benchmark computes the force on the cylinder from the residual, as the reaction of the discrete momentum equation at the cylinder nodes, which is much more accurate than integrating the traction over the polygonal surface. A pressure determined only up to a constant (velocity given on the whole boundary) makes the system singular. The pivoting $LDL^T$ still factors it and returns one solution, whose pressure carries an arbitrary constant. Subtract its mean afterwards, or keep one side natural, as in these examples. Pressure pinning and a mean-value constraint are not built in yet.

`Mesh2D.remark(rule)` gives a mesh new side markers from a rule on the side midpoints, which is how the benchmark splits the single outer ring of `triangulate` into walls, inlet and outlet.

**Slip walls.** On a slip wall the fluid slides but does not cross it, $u\cdot n = 0$, with the tangential traction natural. `VectorFunctionSpace(m, k, slip=[markers])` imposes it strongly:

```python
V = fd.VectorFunctionSpace(m, 2, dirichlet=[4], slip=[1, 3])   # u . n = 0 on sides 1 and 3
W = fd.ProductSpace(V, fd.LagrangeSpace(m, 1))                 # the condition carries into W
```

At every node on a slip side only the tangential component is a degree of freedom, $u_i = a_i t_i$, so $u\cdot n = 0$ holds exactly at the nodes. The coefficients of the system are $x_B = Z x$ with $Z$ sparse with orthonormal columns (`W.slip_matrix`, a `RectMatrix`). A form is assembled without the condition and reduced to $Z^T A Z$, a residual to $Z^T r$, both in C++ (the nodes, normals and $Z$ in `fe/slip.hpp`, the reduction in one pass over the rows by `triple_product`), so `solve`, `newton`, `ERK`, `lift`, `interpolate`, `split` and `plot` work unchanged. A free-slip wall needs no boundary term, and a prescribed tangential traction $g_t$ enters as `dot(g, v) * ds(marker)` (only $g\cdot t$ counts).

The normal at a node inside an edge is the edge's normal. At a vertex between two slip edges it is the length-weighted mean of their normals, the mass-conserving normal $n_i \propto \int\varphi_i n\, ds$, which makes $\int_\Gamma u_h\cdot n\, ds = 0$ exact. Where the two normals differ by more than `corner_angle` (45 degrees by default) the vertex is a corner, and both components are fixed, $u = 0$. A Dirichlet side wins at the nodes it shares with a slip side. `W.slip_info` lists the nodes, their normals and the corners.

| problem | result |
|---|---|
| Stokes P2/P1, channel tilted by 30 degrees, slip walls, $N = 4 \ldots 32$ | rates 3.00 ($u$), 2.00 ($\nabla u$), 1.96 ($p$), the same errors as Nitsche's method |
| free-slip channel, uniform inflow | the plug flow to $10^{-14}$ |
| slip on all four sides (four corners fixed), P2 | rate 2.99 |
| quarter annulus, slip on both arcs | $O(h^2)$ for P1, P2, and P3 with `slip_normal="smooth"` |

On a curved wall the mesh sees a polygon, and no method that uses only the mesh can beat $O(h^2)$ there. For $k \ge 3$ the edge's normal at the nodes inside an edge is off by $O(h)$ and the rate drops to 1. `slip_normal="smooth"` blends the vertex normals along the edge instead of using the edge's normal (the default, `slip_normal="conservative"`). It restores $O(h^2)$ but gives up the exact mass conservation. The two options coincide on straight walls. The weak alternative, Nitsche's method, needs only the form language.

### 12.6 Implicit time stepping

`fd.IRK` ([Section 7.6](#76-implicit-runge-kutta-time-stepping-and-algebraic-systems)) works on 2D spaces and systems with the same call. It dispatches on the mass matrix: a `SparseMatrix`, or a rank-2 `Form`, on a 2D space. `fd.ERK` ([Section 7.9](#79-classical-explicit-runge-kutta)) and `fd.SSPRK` ([Section 7.8](#78-explicit-ssp-runge-kutta-and-limiting)) need nothing new either. Relaxation (`relax=`, [Section 7.9](#79-classical-explicit-runge-kutta)) works here too, but not with `dirichlet=` data.

```python
V = fd.LagrangeSpace(m, 3, bc="dirichlet")
U = V.unconstrained
u, v = fd.TrialFunction(V), fd.TestFunction(V)
w = fd.Function(U)
t = fd.Constant(0.0)
R = fd.form((-fd.dot(fd.grad(w), fd.grad(v)) + f * v) * fd.dx)       # f may contain t
g = lambda x, y, t: (1 + x**2 + y**2) * np.cos(t)                       # data in time
irk = fd.IRK(fd.form(u * v * fd.dx), R, dt, "radau", 3, time=t, dirichlet=g)
un = fd.Function(U)
for n in range(N):
    irk.step(un)
```

**Boundary data.** `dirichlet=` takes anything `V.lift` takes (a number, a callable, a dict per marker, a pair for a vector block, a list per block of a system). A callable $g(x, y, t)$ or $g(t)$ makes the data depend on time, while $g(x, y)$ and numbers are constant. The state is a Function of `V.unconstrained`, $u = u_g(t) + Pc$, and the stages solve $M c' = f(t, u_g + Pc) - M u_g'(t)$ as in 1D. $u_g'$ comes from the data by the complex step in $t$, or by a fourth-order central difference when a callable refuses a complex $t$. The data hold exactly at every step. Time-dependent data need `M` as a form, since it acts on $u_g'$. Constant data also accept an assembled `SparseMatrix`.

**Newton.** The stages are stacked, $K = [K_1; \dots; K_s]$, and `newton=` chooses how the stage system is solved.

| `newton` | stage matrix | factorizations |
|---|---|---|
| `"simplified"` (default in 2D) | $f'$ frozen at $(t_n, u^n)$, and $I \otimes M - \Delta t\, A \otimes f'$ split by the eigenvalues of $A$ into systems $M - \Delta t \lambda_k f'$ of size $n$, complex for a conjugate pair (one per pair) | $\lceil s/2 \rceil$ per step (1 for Gauss 2 and Radau 2, 2 for Radau 3) |
| `"frozen"` | the same, kept from step to step, renewed at once when Newton fails and at the next step when it slows down (`refresh=`, below) | once for a linear problem with a fixed step |
| `"exact"` | $\delta_{ij} M - \Delta t\, a_{ij} f'(t_i, U_i)$, one $sn \times sn$ matrix in the CSR store | one per iteration |

The splitting is Butcher's transformation, as in Hairer and Wanner's RADAU5. A 2D factorization of the $sn$ system costs about $s^3$ times one of size $n$, so the simplified modes are much cheaper while converging to the same stages. `irk.factorizations` counts the factorizations. A new factorization of the stage systems keeps the orderings and symbolic analyses of the last one, since the patterns of $M$ and $f'$ do not change, and repeats only the numeric phase. With `"frozen"`, `refresh="auto"` (the default) renews the factorization at the next step when a step took more than half of `maxiter` iterations, or when a step on an older factorization took more than 1.5 times the iterations of the last new one (at least 2 more). The first test matters when even a new factorization converges slowly: an older one would then fail, and a failed step spends `maxiter` iterations before it refactors and starts again. `refresh=k` renews it after any step with more than `k` iterations, the rule of FEMd 0.1.3 with `k = 6`. On the flow of [example15](../examples/example15.ipynb) (Radau 2, 17 546 unknowns, 150 steps from the Stokes start) `"auto"` is faster than the earlier rule and than `"simplified"`. The real systems go through the default `SparseSolver` (sparse Cholesky when symmetric positive definite, as for the heat equation), the complex ones through FEMd's sparse LU (`sparse/lu.hpp`).

**Singular mass.** For Stokes and Navier-Stokes the mass form $(u, v)$ has no pressure block, and the stage equations are differential-algebraic (index 2). They are solved as they stand. Use Radau IIA: Gauss methods reach only order 2 in the velocity there. The first Newton guess is $M^{-1} f$ when $M$ factors, and zero when it does not. A mass matrix with a zero on its diagonal (the pressure rows) is taken as singular without trying to factor it. This saves a factorization attempt that would fail.

```python
W = fd.ProductSpace(fd.VectorFunctionSpace(m, 2, dirichlet=[1, 3, 4]), fd.LagrangeSpace(m, 1))
(u, p), (v, q) = fd.TrialFunctions(W), fd.TestFunctions(W)
w = fd.Function(W.unconstrained)
uw, pw = w
R = fd.form((-nu * fd.inner(fd.grad(uw), fd.grad(v)) - fd.dot(fd.dot(fd.grad(uw), uw), v)
             + pw * fd.div(v) + q * fd.div(uw)) * fd.dx + fd.dot(g, v) * fd.ds(2))
irk = fd.IRK(fd.form(fd.dot(u, v) * fd.dx), R, dt, "radau", 2, time=t, dirichlet=[Uc, None])
```

**Accuracy.** The heat equation with a cubic solution (exact in P3) and data $g(x, y, t)$ on the whole boundary gives the temporal rates of the 1D test of [Section 7.6](#76-implicit-runge-kutta-time-stepping-and-algebraic-systems), with the same order reduction from data in time: 1.9 for Gauss with 1 stage, 3.7 for Gauss with 2, 2.8 for Radau IIA with 2 and 4.0 for Radau IIA with 3. For the Taylor-Green vortex the velocity converges at a rate of about 2.8 with 2 stages of Radau IIA and 4.2 with 3.

### 12.7 Files: VTK output and Gmsh import

**VTK.** `fd.write_vtk` writes Functions on a 2D mesh to a VTK XML unstructured grid (`.vtu`), which ParaView and VisIt open directly.

```python
fd.write_vtk("flow.vtu", w)                          # a system: w_0 (velocity, a vector), w_1 (pressure)
fd.write_vtk("fields.vtu", uh, ("speed", s))         # several fields; (name, Function) renames one
fd.write_vtk("mesh.vtu", mesh=m)                     # the mesh alone, with its sides and their markers
series = fd.VTKSeries("results/run.pvd")             # a time series
for n in range(N):
    irk.step(w)
    series.write(irk.t, w)                           # results/run_000000.vtu, ...; run.pvd rewritten
```

- **High order without loss.** A field of degree $k > 1$ is written on VTK's Lagrange cells of order $k$ (triangle 69, quadrilateral 70), so ParaView draws the element polynomial itself, not a linear sub-triangulation. The points are the equispaced lattice of every cell, shared between neighbors, so a continuous field stays continuous. For Lobatto nodes the values are evaluated at that lattice. `degree=` sets the order. The default is the highest degree among the fields, so a Taylor-Hood pair is written on order 2 and the $P_1$ pressure exactly. A field of degree 0 alone needs `degree=1`.
- **What is written.** A scalar Function is a scalar array, a `VectorFunction` a 3-component vector ($z = 0$), a `ProductFunction` one array per block (`w_0`, `w_1`, ...). `cell_data={name: array}` adds per-cell values, such as an error indicator. A mesh read by `read_gmsh` also gets its region tags as `cell_marker`. `segments=True` adds the sides as line cells with their markers as `marker`, the default for the mesh alone, which shows at a glance which marker each side carries. A `VectorElementFunction` ($RT$, $N1curl$) is a 3-component vector, and with a discontinuous field among them (DG, $RT$, $N1curl$) every cell keeps its own points, so jumps show as they are.
- **Format.** Binary (base64) by default, `binary=False` for ASCII. Periodic spaces are written on the mesh as it is. `VTKSeries` writes one file per call and rewrites the `.pvd` collection each time, so a run that stops early still leaves a readable series. Open the `.pvd` for the time slider.

The output was checked with VTK 9.7: probing every file at arbitrary points reproduces `u.at(points)` to the probe's tolerance for $P_1$ to $P_4$ and $Q_2$, $Q_3$, and the integrated area of mapped quads is exact.

**Gmsh.** `fd.read_gmsh("domain.msh")` reads the ASCII formats 4.1 (Gmsh's default) and 2.2.

```python
m = fd.read_gmsh("channel.msh")                      # Mesh2D for triangles, QuadMesh for quads
side = m.report["physical_names"]                    # {"inlet": 1, "outlet": 2, "walls": 3, ...}
V = fd.VectorFunctionSpace(m, 2, dirichlet=[side["inlet"], side["walls"]])
```

- **Markers.** Each line element becomes a segment whose marker is the tag of its physical group, or of its curve when it belongs to none. These are the markers `dirichlet=`, `slip=`, `periodic=` and `ds(marker)` name, and `report["physical_names"]` maps the group names to them. Boundary edges without a line element get the marker given by `marker=`, 0 by default. The physical (or surface) tag of every cell is in `report["cell_markers"]`, in the cells' order, and `report["region_names"]` names the 2D groups.
- **Cells.** Triangles give a `Mesh2D`, quadrilaterals (`Mesh.RecombineAll = 1`) a `QuadMesh`. A file with both is refused. Only the nodes the cells use are kept, in their original order.
- **Higher order.** Second- and higher-order elements are read by their corners, so curved sides become straight, and a warning gives how far the dropped nodes were from them. Isoparametric elements would use them ([Section 12.4](#124-accuracy)).
- **Refused.** Binary files (save with `Mesh.Binary = 0`), 3D elements, and meshes that are not planar.

### 12.8 Mixed and H(curl) problems

**Mixed Poisson and Darcy flow.** With $\sigma = \nabla u$, the Poisson problem $-\Delta u = f$ becomes a saddle point problem for the flux $\sigma \in RT_k$ and $u \in DG_{k-1}$. The Dirichlet value of $u$ is now natural and enters through `ds`. A side with no `ds` term gets $u = 0$. A prescribed flux $\sigma\cdot n$ is essential and is built into the $RT$ space.

```python
V, Q = fd.FunctionSpace(m, "RT", k), fd.FunctionSpace(m, "DG", k - 1)
W = fd.ProductSpace(V, Q)
(s, u), (t, v) = fd.TrialFunctions(W), fd.TestFunctions(W)
n = fd.FacetNormal()
a = (fd.dot(s, t) + u * fd.div(t) + fd.div(s) * v) * fd.dx
L = -f * v * fd.dx + g * fd.dot(t, n) * fd.ds(2)         # u = g on side 2
w = fd.solve(a, L)                                        # u = 0 weakly on the other sides
sh, uh = w.split()
```

The matrix is symmetric and indefinite, so `solver()` picks the pivoting sparse $LDL^T$. On the unit square with $u = \sin\pi x \sin\pi y$, $u$, $\sigma$ and $\mathrm{div}\,\sigma$ converge in $L^2$ at the optimal rate $k$ for $k = 1, 2, 3$ (rates 1.00, 2.00, 3.00 between $16\times16$ and $32\times32$ squares). With the flux given on two sides, as a vector field or as $\sigma\cdot n$, and $u$ on the other two, the rates are the same. A nonlinear coefficient, such as $\sigma/(1+u^2)$, goes to `fd.newton(R, w)` as on any system.

**Maxwell eigenvalues.** The curl-curl eigenproblem $\nabla\times\nabla\times E = \lambda E$ on $[0,\pi]^2$ with $E\times n = 0$ has the eigenvalues $m^2 + n^2$, $m, n \ge 0$ not both zero, and a kernel made of all gradients. Nodal elements produce spurious eigenvalues here, and Nédélec elements do not.

```python
E = fd.FunctionSpace(m, "N1curl", 2, bc="dirichlet")
u, v = fd.TrialFunction(E), fd.TestFunction(E)
r = fd.eigs(fd.curl(u) * fd.curl(v) * fd.dx, fd.dot(u, v) * fd.dx, k=12, sigma=5.5)
np.sort(r.values)   # 1, 1, 2, 4, 4, 5, 5, 8, 9, 9, 10, 10 to 5e-4 on 16 x 16 squares
```

$\sigma = 5.5$ sits inside the spectrum of interest, so the kernel (the eigenvalue 0, of large multiplicity) is farther from the shift than every eigenvalue below 11 ([Section 7.10](#710-eigenproblems)). The error decreases as $h^{2k}$ (0.37 to 0.094 for $k = 1$, and $6.9\cdot10^{-3}$ to $4.6\cdot10^{-4}$ for $k = 2$ from $8\times8$ to $16\times16$ squares), and no spurious value appears. With free sides the nonzero eigenvalues are $m^2+n^2$ with $m, n \ge 1$ ($2, 5, 5, 8, \dots$).

### 12.9 Discontinuous Galerkin on triangles

`fd.DGSpace(m, k)` on a `Mesh2D` is broken $P_k$, $k \ge 0$ ([Section 11.4](#114-raviart-thomas-nédélec-and-broken-p_k)). Forms couple its triangles through the interior-facet measure `dS`, as in 1D ([Section 6.10](#610-interior-facets-ds-jump-avg)). On a facet between the triangles $K^-$ and $K^+$, `u('-')` and `u('+')` are the two traces, `fd.jump(u)` is $u^- - u^+$, `fd.avg(u)` is $(u^- + u^+)/2$, and `n('-')` is the unit normal pointing out of $K^-$. `n('+')` is its opposite. `fd.jump(u, n)` is UFL's $u^- n^- + u^+ n^+$. In a `dS` term the test and trial functions, broken fields, derivatives and the normal must carry a side. A continuous field may appear unrestricted. Which triangle of a facet is `'-'` is a fixed choice of the mesh (the lower cell index), and a flux written with `n('-')` and `jump` is the same whichever it is.

`fd.abs`, `fd.sign`, `fd.max_value` and `fd.min_value` complete the language for numerical fluxes. Their derivatives are taken symbolically ($|z|' = \mathrm{sign}\, z$), so `jacobian`, `fd.newton` and `fd.IRK` work with them. The upwind flux for $u_t + \nabla\cdot(\mathbf{b} u) = 0$ is

```python
V = fd.DGSpace(m, 2, periodic=[(4, 2), (1, 3)])          # doubly periodic unit square
u, v, n = fd.TrialFunction(V), fd.TestFunction(V), fd.FacetNormal()
b = fd.as_vector([1.0, 0.5])
bn = fd.dot(b, n('-'))
a = (u * fd.dot(b, fd.grad(v)) * fd.dx
     - (bn * fd.avg(u) + 0.5 * fd.abs(bn) * fd.jump(u)) * fd.jump(v) * fd.dS)
rk = fd.SSPRK(fd.form(u * v * fd.dx), fd.form(a), dt, order=3)
```

With $u_0 = \sin 2\pi x \sin 2\pi y$ up to $t = 0.25$, the $L^2$ error converges at rate $k + 1$ (1.99, 2.99 and 3.98 for $k = 1, 2, 3$ between $16 \times 16$ and $32 \times 32$ squares), and the mass is conserved to $10^{-17}$. On distorted meshes with inflow data through `ds` (`fd.min_value(dot(b, n), 0) * g * v * ds`, outflow `fd.max_value(dot(b, n), 0) * u * v * ds`) the rate is the same. The mass matrix is block diagonal, so its sparse Cholesky factor has no fill and `fd.SSPRK` (which takes a 2D `SparseMatrix` or form) costs one assembly and one cheap solve per stage. `fd.IRK` works too.

**Periodic sides.** `periodic=[(a, b)]` joins every edge of side $b$ to the edge of side $a$ it is a translate of, as interior facets with the '+' side moved by the shift. No degree of freedom is shared, unlike in `LagrangeSpace`, which identifies nodes. `V.n_periodic_facets` counts them, and the vertex patches of the limiter are joined across the sides too.

**`fd.VertexLimiter(V)`** is the vertex-based limiter of Kuzmin (2010), for `SSPRK(..., limiter=lim)`. On each triangle the linear part of the solution, its $L^2$ projection onto $P_1$, is scaled about the cell mean by the largest $\alpha \in [0, 1]$ that keeps its three vertex values between the smallest and the largest mean of the triangles around each vertex. For $P_1$ this is Kuzmin's limiter. For $k \ge 2$ a triangle with $\alpha < 1$ is replaced by its limited linear part, and the others keep every mode. The means never change, so mass is conserved, and there is no parameter. Like any such limiter, it also clips smooth extrema and a linear field near the boundary. The error there is then of first order. On a `ProductSpace` it limits every DG field one by one (`fields=` picks some). Limiting in characteristic variables is not provided. When a square of height 1 is advected on $32 \times 32$ squares, the unlimited $P_2$ solution reaches $[-0.11, 1.19]$, and the limited one keeps every mean in $[0, 1]$, with the mass conserved to $10^{-15}$. `V.cell_means(c)` gives the means. The limiting runs in C++ (`fe/limiters.hpp`), in parallel over the triangles.

**Shallow water.** The equations $U_t + \nabla\cdot F(U) = 0$ for $U = (h, hu, hv)$ take a `ProductSpace` of three DG fields, the local Lax-Friedrichs (Rusanov) flux and reflecting walls through the pressure on `ds`:

```python
Q = fd.DGSpace(m, 1)
W = fd.ProductSpace(Q, Q, Q)
w = fd.Function(W)
h, hu, hv = w
tests = fd.TestFunctions(W)
n = fd.FacetNormal()
p = 0.5 * g * h * h
F = [fd.as_vector([hu, hv]), fd.as_vector([hu*hu/h + p, hu*hv/h]), fd.as_vector([hv*hu/h, hv*hv/h + p])]
nm = n('-')
lam = lambda s: fd.abs((hu(s)*nm[0] + hv(s)*nm[1]) / h(s)) + fd.sqrt(g * h(s))
alpha = fd.max_value(lam('-'), lam('+'))                 # the largest wave speed on the facet
R = fd.form(sum(fd.dot(Fi, fd.grad(vi)) for Fi, vi in zip(F, tests)) * fd.dx
            - sum((fd.dot(fd.avg(Fi), nm) + 0.5*alpha*fd.jump(Ui)) * fd.jump(vi)
                  for Fi, Ui, vi in zip(F, (h, hu, hv), tests)) * fd.dS
            - p * (n[0]*tests[1] + n[1]*tests[2]) * fd.ds)
M = fd.form(sum(a * b for a, b in zip(fd.TrialFunctions(W), tests)) * fd.dx)
rk = fd.SSPRK(M, R, dt, order=3, limiter=fd.VertexLimiter(W))
```

For the dam break $h = 2$ for $x < 5$ and $h = 1$ beyond, in the channel $[0, 10] \times [0, 1]$ up to $t = 0.5$, the depth matches Stoker's exact solution with an $L^1$ error of $0.117$, $0.060$ and $0.030$ on $50 \times 5$, $100 \times 10$ and $200 \times 20$ squares (first order, as a shock allows), stays in $[1, 2]$ without over- or undershoots, and conserves the mass to $10^{-13}$. The transverse momentum, which the diagonals of the mesh excite, decreases at the same rate. Field values and shared subexpressions such as the wave speed are evaluated once per assembly. The tests also check the Jacobian of a nonlinear facet residual against finite differences. The facet assembly adds its contributions in facet order, so its result does not depend on the number of threads (1 and 4 threads agreed bit for bit on 19 040 facets).

## 13. Tensor-product spaces on rectangles

`fd.TensorSpace(Vx, Vy)` is the tensor product of two one-dimensional spaces on a rectangle. Its functions are

$$
u(x, y) = \sum_{i, j} U_{ij}\, \phi_i(x)\, \psi_j(y),
$$

with $\phi_i$ the basis of `Vx` and $\psi_j$ the basis of `Vy`. Each direction is a `SplineSpace` or a `LagrangeSpace` of any degree, with its own grid and its own end conditions, so the four sides of the rectangle take the conditions of the two 1D spaces. Two Lagrange spaces of degree $k$ give the $Q_k$ element, and two spline spaces give tensor-product splines.

These spaces are separate from the spaces on meshes of [Section 11](#11-spaces-in-two-dimensions) and [Section 12](#12-finite-elements-in-two-dimensions). Nothing is tabulated or assembled in two dimensions. A function is the array $U$ of its coefficients, an operator is a short sum of Kronecker products of 1D matrices, and every operation is 1D work along the lines of the grid, first in one direction and then in the other. Problems with constant coefficients have exact solvers built on transforms and banded solves ([Section 13.2](#132-solvers)).

The interface covers linear problems through `fd.solve`, explicit time stepping through `fd.ERK`, and output for ParaView. [Section 13.5](#135-what-is-not-there-yet) lists what is missing.

```python
x, y = np.linspace(0, 1, 33), np.linspace(0, 2, 65)
Vx = fd.SplineSpace(x, 3, bc="dirichlet")
Vy = fd.SplineSpace(y, 3, bc="dirichlet")
W = fd.TensorSpace(Vx, Vy)                        # W.shape = (Vx.dim, Vy.dim), W.dim their product

u, v = fd.TrialFunction(W), fd.TestFunction(W)
f = 1.25*np.pi**2*fd.sin(np.pi*fd.x)*fd.sin(np.pi*fd.y/2)
uh = fd.solve(fd.dot(fd.grad(u), fd.grad(v))*fd.dx, f*v*fd.dx)   # -Laplace(u) = f with u = 0 on the sides

uh.array                                          # the coefficients U, shape W.shape
uh(xs, ys)                                        # values on the grid xs x ys, shape (len(xs), len(ys))
uh.at(points)                                     # values at an (n, 2) array of points
uh.plot()                                         # kind="pcolormesh", "contourf", "contour" or "surface"
```

### 13.1 The space and its operators

`fd.TensorSpace(Vx, Vy, quad=None)` takes the two 1D spaces. `quad` is the number of Gauss points per cell in each direction, a number or a pair. The default is the degree plus one, which is exact for the mass matrix. Take more for nonlinear terms.

| member | returns | meaning |
|---|---|---|
| `W.shape`, `W.dim` | `(nx, ny)`, int | The dimensions of the two 1D spaces, and their product. |
| `W.mass()`, `W.stiffness()` | `KroneckerOperator` | $M_x \otimes M_y$ and $K_x \otimes M_y + M_x \otimes K_y$. |
| `W.operator(terms)` | `KroneckerOperator` | $\sum_t c_t\, A^x_t \otimes A^y_t$ for terms `(c, Ax, Ay)`, with `Ax` and `Ay` matrices of 1D forms on `Vx` and `Vy`. |
| `W.variable_operator(terms)` | an operator without a matrix | $\sum_t \int c_t(x, y)\, \partial_x^{a_x} \partial_y^{a_y} u\; \partial_x^{b_x} \partial_y^{b_y} v$ for terms `(c, (ax, ay), (bx, by))`, or `(c, (ax, ay))` when the test function has the same orders. `c` is a number, a callable `c(x, y)` or an array at the quadrature points. |
| `W.load(f, dx=0, dy=0)` | array `(nx, ny)` | $\int f\, \partial_x^{dx} \phi_i\, \partial_y^{dy} \psi_j$. `f` is a callable `f(x, y)`, a number or an array at the quadrature points. |
| `W.values(U, dx=0, dy=0)` | array `W.quad_shape` | The function with coefficients `U`, or a derivative of it, at the quadrature points. |
| `W.evaluate(U, xs, ys, dx=0, dy=0)` | array `(len(xs), len(ys))` | The same on the grid of points `xs` × `ys`. |
| `W.project(f)` | array `(nx, ny)` | The coefficients of the $L^2$ projection of `f`. |
| `W.integrate(f)` | float | The integral over the rectangle of a callable or of an array at the quadrature points. |
| `W.at_quad(f)`, `W.quad_points()` | array, pair of arrays | `f(x, y)` at the quadrature points, and the points of the two directions. |
| `W.unconstrained` | `TensorSpace` | The space of the same two 1D spaces with nothing built in, which holds boundary data. |

```python
Wq = fd.TensorSpace(Vx, Vy, quad=5)               # 5 Gauss points per cell and direction, for nonlinear terms
A = W.mass() + 0.1*W.stiffness()                  # a KroneckerOperator
S = A.solver()                                    # its solver (Section 13.2)
U = S.solve(W.load(lambda x, y: x*y))             # the load of f(x, y), then the coefficients of the solution
R = A @ U                                         # the operator applied, without a 2D matrix
w = W.values(U)                                   # at the quadrature points
wx = W.values(U, dx=1)                            # the x derivative there
b = W.load(w*wx)                                  # a nonlinear term, formed at the points
W.integrate(w**2)                                 # an integral over the rectangle
```

An operator with other 1D matrices is built from 1D forms. An advection term $\int u_x v$ needs the matrix of $\int \phi_j' \phi_i$ in $x$ and the mass matrix in $y$.

```python
p, q = fd.TrialFunction(Vx), fd.TestFunction(Vx)
r, s = fd.TrialFunction(Vy), fd.TestFunction(Vy)
Cx = fd.form(fd.D(p)*q*fd.dx).assemble()
My = fd.form(r*s*fd.dx).assemble()
B = W.mass() + 0.1*W.stiffness() + W.operator([(1.0, Cx, My)])
```

`A.tocsr()` assembles the sparse matrix of a `KroneckerOperator` in two dimensions, for checks.

### 13.2 Solvers

`A.solver(method="auto", tol=1e-12, maxiter=500, lines=None, dense_limit=None)` returns the solver of a `KroneckerOperator`, and `S.solve(F)` the coefficients for a load `F`.

| `method` | what it does | for |
|---|---|---|
| `"product"` | 1D solves in each direction, exact | one term $A^x \otimes A^y$, such as the mass matrix, on any grid |
| `"direct"` | exact and without iteration, with each direction treated as in the next table | a sum of terms with constant coefficients |
| `"transform"` | conjugate gradients with a transform preconditioner | a symmetric positive definite operator on any grid |
| `"gmres"` | GMRES, preconditioned by the solver of the operator with the symmetric parts of its 1D matrices | a nonsymmetric operator |

`"auto"` takes `"product"` for one term and `"direct"` whenever it applies. Otherwise it takes `"transform"`, or `"gmres"` for a nonsymmetric operator. `S.method` tells what was taken, and `S.direct_refusal` why the direct method was not.

The direct method treats each direction in one of three ways, which `S.lines` reports as a pair.

| line | the direction is | it needs |
|---|---|---|
| `"transform"` | reduced by sine, cosine or Fourier transforms | a uniform grid, and one of three kinds of space: Lagrange elements of any degree with Dirichlet or free ends, a periodic space (splines of any degree too), or splines with the reflection ends `"even"` and `"odd"` ([Section 4](#4-boundary-conditions)) |
| `"dense"` | reduced by a dense generalized eigenproblem, solved once | nothing, so any grid, end conditions and degree. The cost is cubic in the unknowns of that direction, so it is for a direction of moderate length |
| `"banded"` | kept, and a banded system is solved for each mode of the other direction | one direction at most. Its matrices may be nonsymmetric, as with advection, and there may be any number of them |

A reduced direction has symmetric 1D matrices, at most two different ones (mass and stiffness, in any combination and with any coefficients), one of them positive definite. By default the transforms are taken where the spaces have them and the other direction keeps the banded solves. Without transforms the shorter direction is reduced densely when it has at most `dense_limit` unknowns, 1000 by default. `lines=("dense", "banded")` chooses the treatment of each direction.

For the common spaces this gives the following.

- **Lagrange elements on uniform grids, periodic splines and reflection splines.** Transforms in both directions, so a solve is exact and costs a few fast transforms.
- **Splines with Dirichlet or free ends.** A dense reduction of one direction and banded solves in the other, exact. Beyond `dense_limit` unknowns in the shorter direction `"auto"` falls back to conjugate gradients, whose number of iterations on a uniform grid does not grow with the grid.
- **Mixed cases.** A periodic or Lagrange direction is transformed and a spline direction is kept banded.
- **Advection in one direction.** That direction is kept banded and solved by LU, and the solve stays exact.

**Refinement.** The transform reduction of Lagrange elements of degree 2 or more measures its blocks numerically, which loses some accuracy in the smooth part of a solution on fine grids. A solver is therefore tested on a smooth solution when it is built, and if the error of that test is too large, every solve gets one step of iterative refinement. `S.refine` is the number of steps and `S.test_error` the error of the test.

**Singular operators.** A stiffness operator with free or periodic sides all around has the constants in its null space. The solver finds that (`S.singular`, `S.nullspace`), removes from the right-hand side its component along the null vector (`S.inconsistency` is its size), and returns the solution that is $L^2$-orthogonal to the null function, the one with zero mean.

**Iterative methods.** After a solve `S.iterations`, `S.residual` (the relative residual $\|F - AU\| / \|F\|$) and `S.converged` report it. `tol` and `maxiter` are their limits.

**Variable coefficients.** `W.variable_operator(...)` has no matrix. A product with it is `values`, a multiplication at the quadrature points and `load`. Its `solver()` is conjugate gradients, preconditioned by the solver of the operator with every coefficient replaced by its mean. The number of iterations grows with the variation of the coefficients and not with the grid.

```python
c = lambda x, y: 1 + x*y
B = W.variable_operator([(c, (1, 0)), (c, (0, 1)), (1.0, (0, 0))])     # int c grad u . grad v + u v
S = B.solver()
U = S.solve(W.load(lambda x, y: np.sin(np.pi*x)))
S.iterations, S.converged
```

### 13.3 Forms, Functions and boundary data

The form language works on a tensor space with `fd.TrialFunction(W)`, `fd.TestFunction(W)`, `fd.Function(W)` and `fd.form`. Expressions are built from numbers, `fd.x`, `fd.y`, `fd.Constant`, Functions, the pointwise functions `fd.sin`, `fd.exp` and the others, and NumPy functions such as `np.tanh(w)`. Derivatives are `fd.Dx(e, 0)`, `fd.Dx(e, 1)`, `fd.grad(e)`, `e.dx()` and `e.dy()`, with `fd.dot` and `fd.inner` for gradients. The measure is `fd.dx`.

```python
w = fd.Function(W)                                # a TensorFunction, zero
w.project(lambda x, y: np.sin(np.pi*x)*y)         # L2 projection
a = fd.form((u*v + 0.1*fd.dot(fd.grad(u), fd.grad(v)))*fd.dx)
L = fd.form((1 + w)*fd.sin(fd.x)*fd.Dx(v, 0)*fd.dx)             # w is read at every assemble()
uh = fd.solve(a, L)                               # zero on the Dirichlet sides
ug = fd.solve(a, L, dirichlet=lambda x, y: 1 + x) # u = g on the Dirichlet sides
energy = fd.form(0.5*w**2*fd.dx).assemble()       # a float
```

- **Forms.** `assemble()` of a rank-0 form gives a float, and of a rank-1 form the array of shape `W.shape`. A bilinear form whose coefficients are all numbers gives a `KroneckerOperator`, with the solvers of [Section 13.2](#132-solvers). One whose coefficients depend on $x$, $y$ or on Functions gives the operator without a matrix, which is solved by conjugate gradients. `fd.solve(a, L)` works with both.
- **Functions.** `w.array` is the coefficient array of shape `W.shape`, writable in place, and `w.vector` is the same as one vector. `w.project(g)`, `w.assign(other)` and `w.copy()` set and copy it. `w(xs, ys, dx=0, dy=0)` evaluates on a grid of points, `w.at(points)` at given points and `w.values(dx, dy)` at the quadrature points, and `w.integral()` integrates.
- **Boundary data.** The Dirichlet sides are those whose 1D space has `bc="dirichlet"`. `fd.solve(a, L, dirichlet=g)` takes a number or a callable `g(x, y)`, interpolates it along each Dirichlet side in the 1D space of that side, and returns a Function of `W.unconstrained`. On the other sides the natural condition holds with zero data.
- **Where the work is done.** The expressions are evaluated at the quadrature points with NumPy. The loads, the operators and the solves are C++.

### 13.4 Time stepping and output

`fd.ERK` with forms on a tensor space advances $M w' = F(w)$ by the explicit methods of [Section 7.9](#79-classical-explicit-runge-kutta).

```python
M = fd.form(u*v*fd.dx)
F = fd.form(-(fd.Dx(w, 0) + 0.5*fd.Dx(w, 1))*v*fd.dx)           # written in the unknown w
rk = fd.ERK(M, F, dt, "rk4", unknown=w)
for n in range(nsteps):
    rk.step()                                     # advances w in place, and rk.t

rk = fd.ERK([M, M], [F1, F2], dt, "rk4", unknown=[eta, q])      # a system, one mass form per field
fd.write_vtk("out.vtr", eta, q)                   # a rectilinear grid for ParaView
series = fd.VTKSeries("run.pvd")
series.write(rk.t, eta, q)
```

- **Mass and right-hand side.** The mass forms have constant coefficients, and their solvers are set up once. The right-hand sides are linear forms written in the unknown Functions and are assembled again at every stage. A callable that returns the load array is accepted in place of a form.
- **Steps.** `step()` takes no Function, since the unknowns are given once. `step(dt)` takes one step of another size.
- **Systems.** A system has one mass form per field, so its mass matrix is block diagonal. The fields may live in different tensor spaces on the same grids, with the same quadrature points.
- **Mass solver.** `solver=dict(method="transform", tol=1e-10)` passes options to the mass solvers. An iterative mass solver starts from the solution of the previous stage.
- **Output.** `fd.write_vtk` and `fd.VTKSeries` write tensor Functions as a rectilinear grid, a `.vtr` file, sampled at `samples` points per cell and direction. The default is the highest degree among the fields.

### 13.5 What is not there yet

- Boundary integrals. There is no `fd.ds`, so Robin conditions and natural data other than zero cannot be written.
- `fd.IRK`, `fd.SSPRK`, `fd.newton` and `fd.eigs` on tensor spaces, and the arguments `relax=` and `time=` of `fd.ERK`.
- The keyword overrides of `assemble`.
- Dirichlet data on a side whose 1D space is clamped or odd.
- Coupled systems whose left side is not block diagonal.
- Mapped geometries and three dimensions.

Until then such problems on a rectangle go through `fd.rectangle_quad_mesh` or `fd.rectangle_mesh` and the spaces of [Section 11](#11-spaces-in-two-dimensions).
