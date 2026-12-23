# Tensor-product spaces on rectangles

[Manual](../manual.md) · [API reference](index.md)

## M. Tensor-product spaces

The tensor product of two 1D spaces on a rectangle, its operators and solvers,
and the form language on it ([manual, Section 13](../manual.md#13-tensor-product-spaces-on-rectangles)).

| name | kind | purpose |
|---|---|---|
| `TensorSpace(Vx, Vy, quad=None)` | class | the tensor product of two 1D spaces |
| `KroneckerOperator` | class | $\sum_t c_t\, A^x_t \otimes A^y_t$, applied without a 2D matrix |
| `KroneckerSolver` | class | the solver of a `KroneckerOperator` |
| `VariableOperator` | class | an operator with variable coefficients, without a matrix |
| `TensorFunction` | class | a function of a `TensorSpace`, returned by `Function(W)` |
| `TensorForm` | class | a form on a `TensorSpace`, returned by `form(...)` |
| `TensorERK` | class | the explicit Runge-Kutta stepper, returned by `ERK(...)` |

### M.1 `TensorSpace(Vx, Vy, quad=None, nder=None)`

| argument | type | default | meaning |
|---|---|---|---|
| `Vx`, `Vy` | `SplineSpace` or `LagrangeSpace` | required | The 1D spaces of the two directions, each with its own grid, degree and end conditions. |
| `quad` | int, pair of int, or `None` | `None` | Gauss points per cell in each direction. `None` gives the degree plus one. |
| `nder` | int or `None` | `None` | Highest derivative tabulated in each direction. `None` gives the degree minus one for splines (at least 1), and 1 otherwise. |

| member | inputs | returns | meaning |
|---|---|---|---|
| `shape`, `dim` | attribute | `(nx, ny)`, int | The dimensions of `Vx` and `Vy`, and their product. |
| `quad_shape` | attribute | `(nqx, nqy)` | The numbers of quadrature points of the two directions. |
| `x`, `y` | attribute | expression | The coordinates in forms, as `fd.x` and `fd.y`. |
| `unconstrained` | attribute | `TensorSpace` | The space of the two unconstrained 1D spaces. |
| `mass()`, `stiffness()` | none | `KroneckerOperator` | $M_x \otimes M_y$, and $K_x \otimes M_y + M_x \otimes K_y$. |
| `operator(terms)` | list of `(c, Ax, Ay)`, `c` a number, `Ax` and `Ay` 1D matrices of `Vx` and `Vy` (`Matrix` of a 1D form, or `matrix_1d`) | `KroneckerOperator` | $\sum_t c_t\, A^x_t \otimes A^y_t$. |
| `matrix_1d(axis, a=0, b=0)` | `axis` 0 or 1, derivative orders `a`, `b` | 1D matrix | $\int D^a N_i\, D^b N_j$ of that direction. |
| `variable_operator(terms)` | list of `(c, (ax, ay), (bx, by))`, or `(c, (ax, ay))` for equal orders. `c` a number, a callable `c(x, y)` or an array of shape `quad_shape` | `VariableOperator` | $\sum_t \int c_t\, \partial_x^{a_x} \partial_y^{a_y} u\; \partial_x^{b_x} \partial_y^{b_y} v$. |
| `load(f, dx=0, dy=0)` | `f` a callable `f(x, y)`, a number or an array of shape `quad_shape` | array `(nx, ny)` | $\int f\, \partial_x^{dx} \phi_i\, \partial_y^{dy} \psi_j$. |
| `values(U, dx=0, dy=0)` | coefficients `U` of shape `(nx, ny)` | array `quad_shape` | The function, or a derivative, at the quadrature points. |
| `evaluate(U, xs, ys, dx=0, dy=0)` | `U`, two 1D arrays of points | array `(len(xs), len(ys))` | The same on the grid `xs` × `ys`. |
| `project(f)` | as `load` | array `(nx, ny)` | Coefficients of the $L^2$ projection. |
| `integrate(f)` | a callable or an array of shape `quad_shape` | float | The integral over the rectangle. |
| `at_quad(f)` | a callable `f(x, y)` | array `quad_shape` | `f` at the quadrature points. |
| `quad_points()`, `quad_weights()` | none | pair of 1D arrays | The points and the weights of the two directions. |
| `prolongate(U)`, `restrict(R)` | arrays | arrays | Between the coefficients of the space and those of `unconstrained`, as in 1D. |
| `lift(g)` | a number or a callable `g(x, y)` | array | On `unconstrained`: coefficients of a function equal to `g` on the Dirichlet sides. Used by `solve(a, L, dirichlet=g)`. |
| `Function(name=None)`, `TrialFunction()`, `TestFunction()` | | | As `fd.Function(W)`, `fd.TrialFunction(W)`, `fd.TestFunction(W)`. |

### M.2 `KroneckerOperator`

Returned by `W.mass()`, `W.stiffness()`, `W.operator(terms)` and by
`assemble()` of a bilinear form with constant coefficients. `A + B` and `c * A`
give operators.

| member | inputs | returns | meaning |
|---|---|---|---|
| `A @ U`, `apply(U)` | coefficients `(nx, ny)` | array `(nx, ny)` | $\sum_t c_t\, A^x_t\, U\, (A^y_t)^T$. |
| `solver(method="auto", tol=1e-12, maxiter=500, lines=None, dense_limit=None)` | see M.3 | `KroneckerSolver` | The solver. |
| `tocsr()` | none | `scipy.sparse` matrix of size `dim` | The assembled 2D matrix, for checks. Row `i*ny + j` belongs to $U_{ij}$. |

### M.3 `KroneckerSolver`

| argument | type | default | meaning |
|---|---|---|---|
| `method` | str | `"auto"` | `"product"`: 1D solves in each direction, for one term. `"direct"`: exact, each direction a transform, dense or banded line. `"transform"` (also `"fft"`): conjugate gradients with the transform preconditioner, for symmetric positive definite operators. `"gmres"`: GMRES for nonsymmetric operators. `"auto"`: `"product"` for one term, `"direct"` when it applies, else `"transform"` or `"gmres"`. |
| `tol`, `maxiter` | float, int | `1e-12`, `500` | Relative residual and iteration limit of the iterative methods. |
| `lines` | pair of str, or `None` | `None` | The treatment of each direction in the direct method: `"auto"`, `"transform"`, `"dense"` or `"banded"`. |
| `dense_limit` | int or `None` | `None` | Longest direction that `"auto"` reduces densely. `None` gives 1000. |

| member | returns | meaning |
|---|---|---|
| `solve(F, x0=None)` | array `(nx, ny)` | The solution for the load `F`. `x0` starts an iterative method. |
| `method` | str | The method taken. |
| `lines` | pair of str | The treatment of each direction in the direct method. |
| `direct_refusal` | str | Why `"auto"` did not take the direct method. Empty when it did. |
| `refine`, `test_error`, `test_residual` | int, float, float | Steps of iterative refinement per solve, and the error and residual of the smooth test solve that set it. `refine` is writable. |
| `iterations`, `residual`, `converged` | int, float, bool | Of the last solve with an iterative method. |
| `singular`, `nullspace`, `inconsistency` | bool, array or `None`, float | A singular operator with one null vector, that vector, and the size of the component of the last right-hand side along it. The solution returned is $L^2$-orthogonal to the null function. |
| `symmetric` | bool | Whether every 1D matrix is symmetric. |

A line of the direct method. `"transform"` needs a uniform grid and Lagrange
elements with Dirichlet or free ends, a periodic space, or splines with `"even"`
and `"odd"` ends. `"dense"` works for any space and costs the cube of its
dimension once. `"banded"` is allowed in one direction, and takes nonsymmetric
matrices and more than two different ones. A reduced direction (transform or
dense) needs symmetric matrices, at most two different ones, one positive
definite.

**Raises** `ValueError` when a method does not apply, for instance `"product"`
for a sum of terms.

### M.4 `VariableOperator`

Returned by `W.variable_operator(terms)` and by `assemble()` of a bilinear form
whose coefficients are not all numbers.

| member | inputs | returns | meaning |
|---|---|---|---|
| `A @ U`, `apply(U)` | coefficients | array | The operator applied through `values`, a product at the quadrature points and `load`. |
| `mean_operator()` | none | `KroneckerOperator` | The operator with every coefficient replaced by its mean. |
| `solver(preconditioner=None, tol=1e-12, maxiter=500)` | `preconditioner` a `KroneckerOperator` or a `KroneckerSolver`. `None` gives `mean_operator()` | solver with `solve(F)`, `iterations`, `residual`, `converged`, `tol` | Conjugate gradients for a symmetric positive definite operator. |

### M.5 Forms, `TensorFunction` and `solve`

`TrialFunction(W)`, `TestFunction(W)`, `Function(W)`, `form`, `grad`, `dot`,
`inner`, `Dx(e, 0)`, `Dx(e, 1)`, the pointwise functions, `x`, `y`, `Constant`
and the measure `dx` work on a `TensorSpace`. NumPy functions apply to
expressions, as in `np.tanh(w)`. `ds`, `dS` and the keyword overrides of
`assemble` are not available.

| call | returns | meaning |
|---|---|---|
| `form(e*dx).assemble()` of rank 0 | float | The integral. |
| of rank 1 | array `(nx, ny)` | The load, assembled again at every call from the current Functions. |
| of rank 2 | `KroneckerOperator` or `VariableOperator` | The first when every coefficient is a number. |
| `solve(a, L, dirichlet=None)` | `TensorFunction` | The solution of $a(u, v) = L(v)$. With `dirichlet=g`, a number or a callable `g(x, y)`, $u = g$ on the sides whose 1D space has `bc="dirichlet"`, and the result is a Function of `W.unconstrained`. |

| `TensorFunction` member | returns | meaning |
|---|---|---|
| `array` | array `(nx, ny)` | The coefficients, writable in place. |
| `vector` | array of length `dim` | The same as one vector. |
| `project(g)`, `assign(other)`, `copy(name=None)` | the Function, the Function, a new Function | $L^2$ projection of a callable, a copy of the values of a Function or an array, a copy. |
| `f(xs, ys, dx=0, dy=0)` | array `(len(xs), len(ys))` | Values or derivatives on the grid `xs` × `ys`. |
| `at(points, dx=0, dy=0)` | array of length `n` | At an `(n, 2)` array of points. |
| `values(dx=0, dy=0)` | array `quad_shape` | At the quadrature points. |
| `dx(k=1)`, `dy(k=1)` | expression | Derivatives, for forms. |
| `integral()` | float | The integral over the rectangle. |
| `plot(n=201, ax=None, kind="pcolormesh", colorbar=True)` | the Matplotlib artist | `kind` is `"pcolormesh"`, `"contourf"`, `"contour"` or `"surface"`. |

### M.6 `TensorERK` and output

`ERK(M, F, dt, method="rk4", unknown=None, t0=0.0, solver=None)` with forms on
tensor spaces returns a `TensorERK` ([manual, Section 13.4](../manual.md#134-time-stepping-and-output)).

| argument | type | default | meaning |
|---|---|---|---|
| `M` | a bilinear form with constant coefficients, a `KroneckerOperator` or a `KroneckerSolver`, or a list of them | required | The mass of each field. Set up once. |
| `F` | a linear form written in the unknowns, or a callable that returns the load array, or a list | required | The right-hand side of each field, assembled at every stage. |
| `dt` | float | required | The step. |
| `method` | str or tableau | `"rk4"` | As for `ERK` ([G.10](time-stepping.md#g-nonlinear-solvers-and-time-stepping)). |
| `unknown` | `TensorFunction` or a list | `None` | The unknown of each field. |
| `t0` | float | `0.0` | The initial time. |
| `solver` | dict or `None` | `None` | Options of the mass solvers, as in `KroneckerOperator.solver`. |

`step(dt=None)` advances the unknowns in place and `t`. `relax=` and `time=`
are not available.

`write_vtk("name.vtr", *fields, samples=None, binary=True)` writes
`TensorFunction`s on one rectangle as a VTK rectilinear grid, sampled at
`samples` points per cell and direction (default: the highest degree among the
fields). A field is a Function, named by its name, or a `(name, Function)`
pair. `VTKSeries.write(t, *fields)` writes such files into a `.pvd` collection.
