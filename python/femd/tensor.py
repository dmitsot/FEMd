"""Tensor products of two 1D spaces on a rectangle (EXPERIMENTAL).

    Vx = fd.SplineSpace(x, 3, bc="dirichlet")
    Vy = fd.SplineSpace(y, 3, bc="dirichlet")
    W  = fd.TensorSpace(Vx, Vy)

    A = W.stiffness()                          # Kx (x) My + Mx (x) Ky, never assembled in 2D
    F = W.load(lambda x, y: np.sin(np.pi*x)*np.sin(np.pi*y))
    U = A.solver().solve(F)                    # direct for Lagrange elements, else preconditioned CG
    W.evaluate(U, xs, ys)                      # values on the tensor grid xs x ys

    A = W.variable_operator([(a, (1, 0)), (a, (0, 1)), (c, (0, 0))])   # int a grad u . grad v + c u v
    U = A.solver().solve(F)                    # CG, preconditioned by the constant-coefficient solver

A function of W is its array of coefficients U of shape (nx, ny): U[i, j] multiplies phi_i(x) psi_j(y).
Arrays at the quadrature points have shape (nqx, nqy).  The boundary conditions are those of the two
1D spaces, so each side of the rectangle takes the condition of its direction.

Nonlinear terms are formed at the quadrature points by the caller:

    u, ux = W.values(U), W.values(U, dx=1)     # arrays (nqx, nqy)
    b = W.load(u*ux)                           # int u u_x phi_i psi_j
    b = W.load(u**2/2, dx=1)                   # int (u^2/2) d/dx (phi_i psi_j)

The numerical work is in C++ (include/femd/tensor/tensor_space.hpp)."""
from __future__ import annotations

import numpy as np

from . import _femd as _C

__all__ = ["TensorSpace", "KroneckerOperator", "KroneckerSolver", "VariableOperator", "VariableSolver"]


def _flat(a, shape, what):
    a = np.ascontiguousarray(a, dtype=np.float64)
    if a.shape != shape and a.shape != (shape[0] * shape[1],):
        raise ValueError(f"{what}: expected an array of shape {shape}, got {a.shape}")
    return a.reshape(-1)


def _ends(V):
    """The two ends of a 1D space as the solvers see them: 'P' for a periodic space, else a pair of 'D'
    (a Dirichlet, clamped or odd-reflection end) and 'F' (any other end)."""
    bc = getattr(V, "bc", None)
    if bc is None:
        return ("D", "D")
    if bc.is_periodic:
        return "P"
    return tuple("D" if e.name in ("dirichlet", "clamped", "odd") else "F" for e in (bc.left, bc.right))


_ALGEBRA = {("D", "D"): 0, ("F", "F"): 1, ("D", "F"): 2, ("F", "D"): 3, "P": 4}


def _line(V):
    """[cells, unknowns per cell, ends] for the direct transform solver, or [] when it does not apply.
    Lagrange elements of any degree and linear splines on a uniform mesh, with each end either
    'dirichlet' or 'free' (ends 1: both Dirichlet, 2: both free, 3: Dirichlet left and free right,
    4: free left and Dirichlet right), or periodic (5), where splines of any degree qualify too."""
    from .spaces import LagrangeSpace, SplineSpace
    bc = getattr(V, "bc", None)
    mesh = V.mesh() if callable(getattr(V, "mesh", None)) else getattr(V, "mesh", None)
    if bc is None or mesh is None or not mesh.is_uniform_to_rounding:
        return []
    if bc.is_periodic:
        if isinstance(V, LagrangeSpace):
            return [int(mesh.nelem), int(V.degree), 5] if mesh.nelem >= 3 else []
        if isinstance(V, SplineSpace) and V.dim == mesh.nelem and mesh.nelem >= 3:      # full smoothness: one function per cell
            return [int(mesh.nelem), 1, 5]
        return []
    if not (isinstance(V, LagrangeSpace) or (isinstance(V, SplineSpace) and V.degree == 1)) or mesh.nelem < 2:
        return []
    ends = {("dirichlet", "dirichlet"): 1, ("free", "free"): 2, ("dirichlet", "free"): 3, ("free", "dirichlet"): 4}.get(
        (bc.left.name, bc.right.name), 0)
    return [int(mesh.nelem), int(V.degree), ends] if ends else []


def _line_full(W, axis):
    """(line, left block, right block) of a direction for the transform reduction: _line(V), or the description
    of a spline space with reflection end conditions (found and checked in C++)."""
    from .spaces import SplineSpace
    V = W.Vx if axis == 0 else W.Vy
    base = _line(V)
    if base:
        return base, [], []
    bc = getattr(V, "bc", None)
    if isinstance(V, SplineSpace) and bc is not None and not bc.is_periodic:
        ints, left, right, _ = W._W.reflection_line(axis)
        if ints[2] != 0:
            return [int(v) for v in ints], list(left), list(right)
    return [], [], []


def _periodic(V) -> bool:
    bc = getattr(V, "bc", None)
    return bool(bc is not None and bc.is_periodic)


class TensorSpace:
    """The tensor product Vx (x) Vy of two 1D spaces (see the module docstring).

    quad: Gauss points per cell in each direction, a number or a pair (default: degree + 1, exact
      for the mass matrix).  Take more for nonlinear terms.
    nder: the highest derivative tabulated in each direction (default: degree - 1 for splines, at
      least 1; 1 for the other families)."""

    def __init__(self, Vx, Vy, quad=None, nder=None):
        from .spaces import SplineSpace
        qx, qy = (quad if isinstance(quad, (tuple, list)) else (quad, quad)) if quad is not None else (0, 0)
        if nder is None:
            nder = min(max(V.degree - 1, 1) if isinstance(V, SplineSpace) else 1 for V in (Vx, Vy))
        self.Vx, self.Vy = Vx, Vy
        self._W = _C.TensorSpace(Vx, Vy, int(qx or 0), int(qy or 0), int(nder))
        self._mats = {}
        self._options = (quad, int(nder))
        self._full = self._P = None

    # ---- sizes --------------------------------------------------------------------------------
    @property
    def shape(self): return (self._W.nx, self._W.ny)
    @property
    def dim(self): return self._W.dim
    @property
    def quad_shape(self): return (self._W.nqx, self._W.nqy)
    @property
    def nder(self): return self._W.nder

    def __repr__(self):
        return f"TensorSpace({self.Vx!r} x {self.Vy!r}, dim {self.shape[0]} x {self.shape[1]} = {self.dim})"

    # ---- the form language (tensor_forms.py) -------------------------------------------------------
    @property
    def x(self):
        """The coordinate x as a coefficient in forms (np.sin(W.x), W.x**2 ...)."""
        from .tensor_forms import Coord
        return Coord(0)

    @property
    def y(self):
        from .tensor_forms import Coord
        return Coord(1)

    def TrialFunction(self):
        from .tensor_forms import Arg
        return Arg("trial", self)

    def TestFunction(self):
        from .tensor_forms import Arg
        return Arg("test", self)

    def Function(self, name=None, array=None):
        from .tensor_forms import TensorFunction
        return TensorFunction(self, name, array)

    # ---- boundary data --------------------------------------------------------------------------------
    @property
    def unconstrained(self):
        """The tensor space of the two unconstrained 1D spaces, with the same quadrature points.  Functions
        with boundary data live there."""
        if self._full is None:
            Ux, Uy = self.Vx.unconstrained, self.Vy.unconstrained
            self._full = self if (Ux is self.Vx and Uy is self.Vy) or (Ux.dim == self.Vx.dim and Uy.dim == self.Vy.dim) \
                else TensorSpace(Ux, Uy, quad=self._options[0], nder=self._options[1])
            if self._full is not self:
                self._full._constrained = self
        return self._full

    def _prolongations(self):
        if self._P is None:
            import scipy.sparse as sp

            def P(V):
                n = V.dim
                cols = [np.asarray(V.prolongate(np.eye(1, n, i).ravel()), dtype=np.float64) for i in range(n)]
                return sp.csr_matrix(np.array(cols).T) if n * len(cols[0]) <= 4_000_000 else sp.csc_matrix(
                    sp.hstack([sp.csc_matrix(c[:, None]) for c in cols]))
            self._P = (P(self.Vx), P(self.Vy))
        return self._P

    def prolongate(self, U):
        """The coefficients in W.unconstrained of the function with coefficients U here."""
        Px, Py = self._prolongations()
        return np.asarray(Px @ (Py @ np.asarray(U, dtype=np.float64).reshape(self.shape).T).T)

    def restrict(self, R):
        """A load vector on W.unconstrained tested with the functions of this space only."""
        Px, Py = self._prolongations()
        R = np.asarray(R, dtype=np.float64).reshape(Px.shape[0], Py.shape[0])
        return np.asarray(Px.T @ (Py.T @ R.T).T)

    def lift(self, g):
        """Coefficients, on this (unconstrained) space, of a function that equals g on the sides where the
        1D spaces of `self.constrained_by` (or of this space) have a Dirichlet condition, and whose other
        coefficients vanish.  g: a number or g(x, y) on arrays.  Use W.unconstrained.lift(g) through
        fd.solve(a, L, dirichlet=g)."""
        from .forms import Function as Function1D
        src = getattr(self, "_constrained", self)
        G = np.zeros(self.shape)
        gf = (lambda x, y: g + 0.0 * x + 0.0 * y) if np.isscalar(g) else g
        mx, my = self.Vx.mesh, self.Vy.mesh

        def trace(V, f):
            w = Function1D(V, "g")
            w.interpolate(f)
            return np.array(w.vector)
        ends = lambda V: tuple(e.name == "dirichlet" for e in (V.bc.left, V.bc.right)) if not V.bc.is_periodic else (False, False)
        (xl, xr), (yl, yr) = ends(src.Vx), ends(src.Vy)
        if yl: G[:, 0] = trace(self.Vx, lambda x: gf(x, my.a + 0.0 * x))
        if yr: G[:, -1] = trace(self.Vx, lambda x: gf(x, my.b + 0.0 * x))
        if xl: G[0, :] = trace(self.Vy, lambda y: gf(mx.a + 0.0 * y, y))
        if xr: G[-1, :] = trace(self.Vy, lambda y: gf(mx.b + 0.0 * y, y))
        return G

    # ---- quadrature ----------------------------------------------------------------------------
    def quad_points(self):
        """The quadrature points of the two directions, (xq, yq), 1D arrays of lengths nqx and nqy."""
        return np.asarray(self._W.points(0)), np.asarray(self._W.points(1))

    def quad_weights(self):
        return np.asarray(self._W.weights(0)), np.asarray(self._W.weights(1))

    def at_quad(self, f):
        """f(x, y) at the tensor quadrature points, an array (nqx, nqy).  f takes arrays that broadcast."""
        xq, yq = self.quad_points()
        return np.broadcast_to(np.asarray(f(xq[:, None], yq[None, :]), dtype=np.float64), self.quad_shape).copy()

    def values(self, U, dx=0, dy=0):
        """The derivative d^dx/dx^dx d^dy/dy^dy of the function U at the quadrature points, (nqx, nqy)."""
        return np.asarray(self._W.values(_flat(U, self.shape, "values"), int(dx), int(dy))).reshape(self.quad_shape)

    def load(self, f, dx=0, dy=0):
        """The load vector  int f D^dx phi_i D^dy psi_j, an array (nx, ny).  f is an array at the
        quadrature points (nqx, nqy), a number, or a callable f(x, y)."""
        if callable(f):
            F = self.at_quad(f)
        elif np.isscalar(f):
            F = np.full(self.quad_shape, float(f))
        else:
            F = f
        return np.asarray(self._W.load(_flat(F, self.quad_shape, "load"), int(dx), int(dy))).reshape(self.shape)

    def integrate(self, f):
        """The integral over the rectangle of f, an array at the quadrature points or a callable f(x, y)."""
        F = self.at_quad(f) if callable(f) else f
        return float(self._W.integrate(_flat(F, self.quad_shape, "integrate")))

    def evaluate(self, U, xs, ys, dx=0, dy=0):
        """Values (or derivatives) of the function U on the tensor grid xs x ys: an array (len(xs), len(ys))."""
        xs = np.ascontiguousarray(np.atleast_1d(xs), dtype=np.float64)
        ys = np.ascontiguousarray(np.atleast_1d(ys), dtype=np.float64)
        out = self._W.evaluate(_flat(U, self.shape, "evaluate"), xs, ys, int(dx), int(dy))
        return np.asarray(out).reshape(xs.size, ys.size)

    # ---- matrices ------------------------------------------------------------------------------
    def matrix_1d(self, axis, a=0, b=0):
        """The 1D matrix  int D^a N_i D^b N_j  of direction axis (0: x, 1: y), a C++ AssembledMatrix."""
        key = (int(axis), int(a), int(b))
        if key not in self._mats:
            self._mats[key] = self._W.matrix(*key)
        return self._mats[key]

    def operator(self, terms):
        """sum_t c_t Ax_t (x) Ay_t.  terms: (c, Ax, Ay) with Ax, Ay 1D matrices of Vx and Vy (fd.Matrix from a
        1D form, or matrix_1d)."""
        return KroneckerOperator(self, [(float(c), getattr(Ax, "_K", Ax), getattr(Ay, "_K", Ay)) for c, Ax, Ay in terms])

    def mass(self):
        """Mx (x) My."""
        return self.operator([(1.0, self.matrix_1d(0), self.matrix_1d(1))])

    def stiffness(self):
        """Kx (x) My + Mx (x) Ky, the matrix of int grad u . grad v."""
        return self.operator([(1.0, self.matrix_1d(0, 1, 1), self.matrix_1d(1)), (1.0, self.matrix_1d(0), self.matrix_1d(1, 1, 1))])

    def variable_operator(self, terms):
        """An operator with variable coefficients, applied without a matrix:

            (A u, v) = sum  int c(x, y)  d_x^ax d_y^ay u  d_x^bx d_y^by v

        terms: (c, (ax, ay), (bx, by)), or (c, (ax, ay)) when the test function has the same orders.
        c is a number, an array at the quadrature points (nqx, nqy), or a callable c(x, y).
        Example, int a grad u . grad v + int c u v:

            A = W.variable_operator([(a, (1, 0)), (a, (0, 1)), (c, (0, 0))])
            U = A.solver().solve(W.load(f))"""
        return VariableOperator(self, terms)

    def project(self, f):
        """The L2 projection of f(x, y) (or of an array at the quadrature points): coefficients (nx, ny)."""
        if not hasattr(self, "_mass_solver"):
            self._mass_solver = self.mass().solver()
        return self._mass_solver.solve(self.load(f))


class KroneckerOperator:
    """A = sum_t c_t Ax_t (x) Ay_t on a TensorSpace, applied as  sum_t c_t Ax_t U Ay_t^T.

    A @ U, A + B, c * A.  A.solver() gives the solver, A.tocsr() the assembled sparse matrix (for checks)."""

    def __init__(self, W: TensorSpace, terms):
        self.space, self.terms = W, list(terms)
        self._A = _C.KroneckerOperator(*W.shape)
        for c, Ax, Ay in self.terms:
            self._A.add(c, Ax, Ay)

    def apply(self, U):
        return np.asarray(self._A.apply(_flat(U, self.space.shape, "apply"))).reshape(self.space.shape)

    __matmul__ = apply

    def __add__(self, other):
        if not isinstance(other, KroneckerOperator) or other.space is not self.space:
            return NotImplemented
        return KroneckerOperator(self.space, self.terms + other.terms)

    def __mul__(self, c):
        if not np.isscalar(c):
            return NotImplemented
        return KroneckerOperator(self.space, [(float(c) * a, Ax, Ay) for a, Ax, Ay in self.terms])

    __rmul__ = __mul__

    def __neg__(self): return self * -1.0
    def __sub__(self, other): return self + (-1.0) * other

    def tocsr(self):
        """The assembled matrix (scipy CSR) in the numbering i * ny + j.  For checks and small problems."""
        import scipy.sparse as sp

        def csr(K):
            r, c, v = K.to_coo()
            return sp.coo_matrix((v, (r, c)), shape=(K.n, K.n)).tocsr()
        out = None
        for c, Ax, Ay in self.terms:
            t = c * sp.kron(csr(Ax), csr(Ay), format="csr")
            out = t if out is None else out + t
        return out

    def solver(self, method="auto", tol=1e-12, maxiter=500, lines=None, dense_limit=None):
        """method: 'auto', 'product', 'direct', 'transform' or 'gmres'.

        'product': one term Ax (x) Ay, solved exactly by 1D solves in each direction.

        'direct': exact, no iteration.  Each direction is treated in one of three ways (S.lines tells):
          'transform'  the direction is reduced by sine, cosine or Fourier transforms.  It needs a uniform
                       mesh and Lagrange elements of any degree with 'dirichlet' or 'free' ends, a periodic
                       direction (splines of any degree too), or splines with the reflection ends 'even'
                       and 'odd' in any combination.
          'dense'      the direction is reduced by a dense generalized eigenproblem, solved once: any mesh,
                       any end conditions, any degree.  O(n^3) once and a dense product per solve, so it
                       is for a direction of moderate length.
          'banded'     the direction is kept, and a banded system is solved for each mode of the other
                       direction.  It may have nonsymmetric matrices (an advection term) and any number of
                       different matrices.  One direction at most.
        A reduced direction has symmetric matrices, at most two different ones (mass and stiffness), one
        of them positive definite.  lines=(x, y) chooses, each 'auto', 'transform', 'dense' or 'banded'.
        By default transforms are taken where they apply, the other direction keeps banded solves, and
        without transforms the shorter direction gets the dense reduction if it has at most dense_limit
        unknowns (1000).  One step of refinement is added when a smooth test solution asks for it
        (S.refine, S.test_error).

        'transform' (also 'fft'): conjugate gradients with the transform preconditioner, for symmetric
        positive definite operators of any kind.  Each direction takes the transform that matches its
        ends: DST-I (two Dirichlet ends), DCT-II (two free ends), DST-IV or DCT-IV (one of each), real FFT
        (periodic).  On uniform meshes the number of iterations does not depend on the mesh.

        'gmres': GMRES preconditioned by the solver of the symmetric part, for a nonsymmetric operator.

        'auto': 'product' for one term, else 'direct' when it applies, else 'transform', or 'gmres' for a
        nonsymmetric operator (S.method tells; S.direct_refusal says why the direct method was not taken).

        A singular operator with one null vector (a pure Neumann or periodic problem) is accepted by
        'direct' and 'transform': S.singular is set, the right side is made consistent (S.inconsistency
        is the relative size of what was removed) and the solution has zero mean, in the sense that it
        is L2-orthogonal to the null function (S.nullspace holds its coefficients)."""
        return KroneckerSolver(self, method, tol, maxiter, lines, dense_limit)

    def __repr__(self):
        return f"KroneckerOperator({len(self.terms)} term(s) on {self.space.shape[0]} x {self.space.shape[1]})"


class KroneckerSolver:
    """The solver of a KroneckerOperator.  S.solve(F, x0=None) returns the coefficients (nx, ny).
    After a solve with an iterative method: S.iterations, S.residual (||F - A U|| / ||F||), S.converged."""

    def __init__(self, A: KroneckerOperator, method="auto", tol=1e-12, maxiter=500, lines=None, dense_limit=None):
        W = A.space
        method = {"fft": "transform"}.get(str(method).lower(), str(method).lower())
        self.operator = A
        if lines is None:
            lines = ("auto", "auto")
        if isinstance(lines, str) or len(lines) != 2:
            raise ValueError("solver: lines is a pair (x, y), each 'auto', 'transform', 'dense' or 'banded'")
        (lx, llx, lrx), (ly, lly, lry) = _line_full(W, 0), _line_full(W, 1)
        self._S = _C.KroneckerSolver(A._A, method, _ALGEBRA[_ends(W.Vx)], _ALGEBRA[_ends(W.Vy)], _periodic(W.Vx), _periodic(W.Vy),
                                     float(tol), int(maxiter), lx, ly, llx, lrx, lly, lry, str(lines[0]).lower(), str(lines[1]).lower(),
                                     -1 if dense_limit is None else int(dense_limit))
        if self._S.singular:                                  # the solution of zero mean: L2-orthogonal to the null function
            Z = np.asarray(self._S.nullspace()).reshape(W.shape)
            self._S.set_null_weight(np.ascontiguousarray(W.mass() @ Z).reshape(-1))

    @property
    def method(self): return self._S.method
    @property
    def lines(self):
        """What the direct method does in each direction: 'transform', 'dense' or 'banded'."""
        return tuple(self._S.lines)
    @property
    def symmetric(self): return self._S.symmetric
    @property
    def singular(self):
        """Whether the operator is singular (one null vector, S.nullspace)."""
        return self._S.singular
    @property
    def nullspace(self):
        """The coefficients (nx, ny) of the null function, of Euclidean norm one, or None."""
        return np.asarray(self._S.nullspace()).reshape(self.operator.space.shape) if self._S.singular else None
    @property
    def inconsistency(self):
        """|z . F| / |F| of the last solve, for the null vector z: what was removed from the right side."""
        return self._S.inconsistency
    @property
    def direct_refusal(self): return self._S.direct_refusal
    @property
    def refine(self):
        """Steps of iterative refinement added to every direct solve.  The constructor sets one step when
        its test solve with a smooth solution has an error above 1e-13 (S.test_error), as for a pure
        stiffness operator on a fine mesh."""
        return self._S.refine
    @refine.setter
    def refine(self, steps): self._S.refine = int(steps)
    @property
    def test_residual(self): return self._S.test_residual
    @property
    def test_error(self):
        """The error of the direct method without refinement for a smooth solution of size one."""
        return self._S.test_error
    @property
    def iterations(self): return self._S.iterations
    @property
    def residual(self): return self._S.residual
    @property
    def converged(self): return self._S.converged
    @property
    def tol(self): return self._S.tol
    @tol.setter
    def tol(self, t): self._S.tol = float(t)

    def solve(self, F, x0=None):
        shape = self.operator.space.shape
        b = _flat(F, shape, "solve")
        x = np.zeros_like(b) if x0 is None else _flat(x0, shape, "solve")
        U = np.asarray(self._S.solve(b, x)).reshape(shape)
        if self._S.method in ("transform", "gmres") and not self._S.converged:
            import warnings
            warnings.warn(f"KroneckerSolver: no convergence in {self._S.iterations} iterations (relative residual "
                          f"{self._S.residual:.2e}, tolerance {self._S.tol:.1e})", RuntimeWarning, stacklevel=2)
        return U

    def precondition(self, R):
        shape = self.operator.space.shape
        return np.asarray(self._S.precondition(_flat(R, shape, "precondition"))).reshape(shape)

    def __repr__(self):
        return f"KroneckerSolver({self.method})"


class VariableOperator:
    """An operator with variable coefficients on a TensorSpace (see TensorSpace.variable_operator).
    A @ U applies it by sum factorization.  A.solver() is conjugate gradients, preconditioned by the
    solver of a constant-coefficient operator."""

    def __init__(self, W: TensorSpace, terms):
        self.space, self.terms = W, []
        self._A = _C.QuadratureOperator(W._W)
        for t in terms:
            c, trial = t[0], tuple(int(m) for m in t[1])
            test = tuple(int(m) for m in t[2]) if len(t) > 2 else trial
            C = W.at_quad(c) if callable(c) else (np.full(W.quad_shape, float(c)) if np.isscalar(c) else
                                                  np.ascontiguousarray(c, dtype=np.float64).reshape(W.quad_shape))
            self._A.add(C.reshape(-1), trial[0], trial[1], test[0], test[1])
            self.terms.append((C, trial, test))

    def apply(self, U):
        return np.asarray(self._A.apply(_flat(U, self.space.shape, "apply"))).reshape(self.space.shape)

    __matmul__ = apply

    def mean_operator(self):
        """The Kronecker operator with each coefficient replaced by its mean over the rectangle.  Terms whose
        trial and test functions have different derivative orders are left out."""
        W = self.space
        area = W.integrate(np.ones(W.quad_shape))
        terms = [(W.integrate(C) / area, W.matrix_1d(0, a[0], a[0]), W.matrix_1d(1, a[1], a[1]))
                 for C, a, b in self.terms if a == b]
        if not terms:
            raise ValueError("VariableOperator: no term with the same derivative orders on the trial and the test function, "
                             "so there is no default preconditioner; pass one")
        return W.operator(terms)

    def solver(self, preconditioner=None, tol=1e-12, maxiter=500):
        """Conjugate gradients for a symmetric positive definite operator.

        preconditioner: a KroneckerOperator or a KroneckerSolver of a constant-coefficient operator that
          resembles this one.  Default: mean_operator().  One application of its solver is used per
          iteration: the exact solve of the direct or product method, or the transform preconditioner.
          The number of iterations grows with the variation of the coefficients, not with the mesh."""
        return VariableSolver(self, preconditioner, tol, maxiter)

    def __repr__(self):
        return f"VariableOperator({len(self.terms)} term(s) on {self.space.shape[0]} x {self.space.shape[1]})"


class VariableSolver:
    """S.solve(F, x0=None) returns the coefficients (nx, ny).  S.iterations, S.residual, S.converged,
    S.preconditioner (the KroneckerSolver in use)."""

    def __init__(self, A: VariableOperator, preconditioner=None, tol=1e-12, maxiter=500):
        P = A.mean_operator() if preconditioner is None else preconditioner
        self.operator = A
        self.preconditioner = P.solver() if isinstance(P, KroneckerOperator) else P
        self._S = _C.QuadratureSolver(A._A, self.preconditioner._S, float(tol), int(maxiter))

    @property
    def iterations(self): return self._S.iterations
    @property
    def residual(self): return self._S.residual
    @property
    def converged(self): return self._S.converged
    @property
    def tol(self): return self._S.tol
    @tol.setter
    def tol(self, t): self._S.tol = float(t)

    def solve(self, F, x0=None):
        shape = self.operator.space.shape
        b = _flat(F, shape, "solve")
        x = np.zeros_like(b) if x0 is None else _flat(x0, shape, "solve")
        U = np.asarray(self._S.solve(b, x)).reshape(shape)
        if not self._S.converged:
            import warnings
            warnings.warn(f"VariableSolver: no convergence in {self._S.iterations} iterations (relative residual "
                          f"{self._S.residual:.2e}, tolerance {self._S.tol:.1e})", RuntimeWarning, stacklevel=2)
        return U

    def __repr__(self):
        return f"VariableSolver(preconditioner {self.preconditioner.method})"
