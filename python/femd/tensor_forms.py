"""Functions, forms, boundary data, time stepping and output on tensor-product spaces (EXPERIMENTAL).

    W = fd.TensorSpace(Vx, Vy)
    u, v = fd.TrialFunction(W), fd.TestFunction(W)
    eta = fd.Function(W, "eta")                              # a TensorFunction, coefficients eta.array

    a = fd.form((u*v + b*fd.dot(fd.grad(u), fd.grad(v)))*fd.dx)      # constant coefficients: a Kronecker operator
    L = fd.form(((1 + eta)*np.sin(W.x)*fd.Dx(v, 0))*fd.dx)           # evaluated again at every assemble()
    uh = fd.solve(a, L)                                      # a TensorFunction
    uh = fd.solve(a, L, dirichlet=g)                         # u = g(x, y) on the Dirichlet sides

A coefficient is a number, an array at the quadrature points, a coordinate (W.x, W.y), a Function, or
any expression of these, also through NumPy functions (np.sin(eta), eta**2).  Expressions are lazy:
they are evaluated at the quadrature points when the form is assembled, with the coefficients the
Functions have at that moment.  Derivatives: fd.Dx(e, 0), fd.Dx(e, 1), fd.grad(e), or e.dx(), e.dy().

The forms are a thin layer over TensorSpace: a bilinear form with constant coefficients becomes a
KroneckerOperator, one with variable coefficients a VariableOperator, a linear form W.load(...), a
functional W.integrate(...).  There is no ds: boundary integrals are not available."""
from __future__ import annotations

import base64
import os

import numpy as np

from .tensor import KroneckerOperator, TensorSpace, VariableOperator

__all__ = ["TensorFunction", "TensorForm", "TensorERK", "tensor_solve", "write_vtr"]


# ---- pointwise expressions, evaluated at the quadrature points when a form is assembled ---------
class _Context:
    def __init__(self, W):
        self.W, self.cache = W, {}


def _as_expr(o):
    if isinstance(o, Expr):
        return o
    if isinstance(o, (int, float, np.integer, np.floating)):
        return Const(float(o))
    if isinstance(o, np.ndarray):
        return Quad(o)
    return _from_forms(o)


def _from_forms(o):
    """An expression of the 1D/2D form language without test, trial or Function nodes (fd.x, fd.y,
    fd.Constant, numbers, sums, products, powers, fd.sin ...), as a tensor expression."""
    from . import forms as F
    if not isinstance(o, F.Expr):
        return None
    if isinstance(o, F.Spatial):
        return Coord(int(o.index))
    if isinstance(o, F.Constant):
        return _Live(o)
    if isinstance(o, F.Const):
        return Const(o.value)
    if isinstance(o, (F.Sum, F.Prod)):
        parts = [_from_forms(t) for t in (o.terms if isinstance(o, F.Sum) else o.factors)]
        if not parts or any(p is None for p in parts):
            return None
        out = parts[0]
        for p in parts[1:]:
            out = Binary("+" if isinstance(o, F.Sum) else "*", out, p)
        return out
    if isinstance(o, F.Pow):
        base = _from_forms(o.base)
        return None if base is None else Binary("**", base, Const(float(o.n)))
    if isinstance(o, F.Func):
        arg = _from_forms(o.arg)
        return None if arg is None else func(o.name, arg)
    return None


class Expr:
    """A scalar quantity at the quadrature points of a tensor space."""
    __array_priority__ = 1000.0
    _tensor_form_ = True

    def _eval(self, ctx):
        raise NotImplementedError

    def _d(self, axis):
        raise NotImplementedError(f"the derivative of {type(self).__name__} is not available; write it out, or integrate by parts")

    def _functions(self, out):
        return out

    def dx(self, k=1):
        e = self
        for _ in range(k):
            e = e._d(0)
        return e

    def dy(self, k=1):
        e = self
        for _ in range(k):
            e = e._d(1)
        return e

    def _binary(self, other, op, swap=False):
        if isinstance(other, (Arg, Bilinear)) or _is_measure(other):
            return NotImplemented
        o = _as_expr(other)
        if o is None:
            return NotImplemented
        return Binary(op, o, self) if swap else Binary(op, self, o)

    def __add__(self, o): return self._binary(o, "+")
    def __radd__(self, o): return self._binary(o, "+", True)
    def __sub__(self, o): return self._binary(o, "-")
    def __rsub__(self, o): return self._binary(o, "-", True)
    def __truediv__(self, o): return self._binary(o, "/")
    def __rtruediv__(self, o): return self._binary(o, "/", True)
    def __pow__(self, o): return self._binary(o, "**")
    def __rpow__(self, o): return self._binary(o, "**", True)
    def __neg__(self): return Binary("*", Const(-1.0), self)
    def __pos__(self): return self

    def __mul__(self, o):
        if _is_measure(o):
            return TensorForm(self, measure=o)
        if isinstance(o, (Arg, Bilinear)):
            return o._scale(self)
        return self._binary(o, "*")

    def __rmul__(self, o):
        return self._binary(o, "*", True)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__" or kwargs:
            return NotImplemented
        args = [_as_expr(i) for i in inputs]
        if any(a is None for a in args):
            return NotImplemented
        if ufunc in _UFUNC_OPS and len(args) == 2:
            return Binary(_UFUNC_OPS[ufunc], *args)
        return UFunc(ufunc, args, _UFUNC_NAMES.get(ufunc.__name__, ufunc.__name__))


_UFUNC_OPS = {np.add: "+", np.subtract: "-", np.multiply: "*", np.true_divide: "/", np.power: "**"}


class Const(Expr):
    def __init__(self, value): self.value = float(value)
    def _eval(self, ctx): return self.value
    def _d(self, axis): return Const(0.0)


class _Live(Expr):
    """An fd.Constant: its current value at every assembly."""
    def __init__(self, c): self.c = c
    def _eval(self, ctx): return float(self.c.value)
    def _d(self, axis): return Const(0.0)


class Quad(Expr):
    """Given values at the quadrature points, shape (nqx, nqy) or broadcastable to it."""
    def __init__(self, a): self.a = np.asarray(a, dtype=np.float64)
    def _eval(self, ctx): return self.a


class Coord(Expr):
    """The coordinate x (axis 0) or y (axis 1)."""
    def __init__(self, axis): self.axis = axis

    def _eval(self, ctx):
        xq, yq = ctx.W.quad_points()
        return xq[:, None] if self.axis == 0 else yq[None, :]

    def _d(self, axis): return Const(1.0 if axis == self.axis else 0.0)


class FuncVal(Expr):
    """A derivative of a TensorFunction at the quadrature points."""
    def __init__(self, f, ax=0, ay=0): self.f, self.ax, self.ay = f, ax, ay

    def _eval(self, ctx):
        key = (id(self.f), self.ax, self.ay)
        if key not in ctx.cache:
            v = self.f.space.values(self.f.array, self.ax, self.ay)
            if v.shape != ctx.W.quad_shape:
                raise ValueError(f"the Function {self.f.name!r} has other quadrature points ({v.shape}) than the form "
                                 f"({ctx.W.quad_shape}); build the spaces on the same meshes with the same quad")
            ctx.cache[key] = v
        return ctx.cache[key]

    def _d(self, axis): return FuncVal(self.f, self.ax + (axis == 0), self.ay + (axis == 1))
    def _functions(self, out): out.append(self.f); return out


class Binary(Expr):
    def __init__(self, op, a, b): self.op, self.a, self.b = op, a, b

    def _eval(self, ctx):
        a, b = self.a._eval(ctx), self.b._eval(ctx)
        return a + b if self.op == "+" else a - b if self.op == "-" else a * b if self.op == "*" else a / b if self.op == "/" else a ** b

    def _d(self, axis):
        a, b = self.a, self.b
        if self.op in "+-":
            return Binary(self.op, a._d(axis), b._d(axis))
        if self.op == "*":
            return a._d(axis) * b + a * b._d(axis)
        if self.op == "/":
            return a._d(axis) / b - a * b._d(axis) / (b * b)
        if isinstance(b, Const):
            return Const(b.value) * a ** Const(b.value - 1.0) * a._d(axis)
        return super()._d(axis)

    def _functions(self, out): self.a._functions(out); self.b._functions(out); return out


_UFUNC_NAMES = {"absolute": "abs", "fabs": "abs"}


def _sech(z):
    return 1.0 / np.cosh(z)


_NAMED = {"sin": np.sin, "cos": np.cos, "exp": np.exp, "log": np.log, "tanh": np.tanh, "sqrt": np.sqrt, "sinh": np.sinh,
          "cosh": np.cosh, "sech": _sech, "abs": np.abs, "sign": np.sign}
_DERIVATIVES = {"sin": lambda u: func("cos", u), "cos": lambda u: -func("sin", u), "exp": lambda u: func("exp", u),
                "log": lambda u: 1.0 / u, "sqrt": lambda u: 0.5 / func("sqrt", u), "tanh": lambda u: func("sech", u)**2,
                "sinh": lambda u: func("cosh", u), "cosh": lambda u: func("sinh", u),
                "sech": lambda u: -func("sech", u) * func("tanh", u), "abs": lambda u: func("sign", u),
                "sign": lambda u: Const(0.0), "negative": lambda u: Const(-1.0), "square": lambda u: 2.0 * u}


class UFunc(Expr):
    """A pointwise function of expressions: a NumPy ufunc, or one of fd.sin, fd.cos ... by name."""
    def __init__(self, fn, args, name=None): self.fn, self.args, self.name = fn, args, name
    def _eval(self, ctx): return self.fn(*[a._eval(ctx) for a in self.args])

    def _d(self, axis):
        if len(self.args) == 1 and self.name in _DERIVATIVES:
            return _DERIVATIVES[self.name](self.args[0]) * self.args[0]._d(axis)
        raise NotImplementedError(f"the derivative of {self.name}(...) is not available; write it out, or integrate by parts")

    def _functions(self, out):
        for a in self.args:
            a._functions(out)
        return out


def func(name, e):
    """fd.sin, fd.cos, fd.exp, fd.log, fd.tanh, fd.sqrt, fd.sinh, fd.cosh, fd.sech, fd.abs, fd.sign of a tensor expression."""
    e = _as_expr(e)
    if e is None:
        raise TypeError(f"{name}() of a test or trial function is not a valid form")
    return UFunc(_NAMED[name], [e], name)


def _is_zero(e):
    return isinstance(e, Const) and e.value == 0.0


def _is_measure(o):
    return type(o).__name__ == "Measure" and hasattr(o, "kind")


# ---- test and trial functions, and their products ---------------------------------------------------
class Arg:
    """A test or trial function of a tensor space, or a linear combination of its derivatives with
    pointwise coefficients: {(orders in x, in y): coefficient}."""
    __array_priority__ = 2000.0
    _tensor_form_ = True

    def __init__(self, kind, W, terms=None):
        self.kind, self.space = kind, W
        self.terms = {(0, 0): Const(1.0)} if terms is None else terms

    def _scale(self, e):
        return Arg(self.kind, self.space, {k: e * c for k, c in self.terms.items()})

    def _d(self, axis):
        out = {}
        for (ax, ay), c in self.terms.items():
            _add(out, (ax + (axis == 0), ay + (axis == 1)), c)
            if not isinstance(c, Const):
                dc = c._d(axis)
                if not _is_zero(dc):
                    _add(out, (ax, ay), dc)
        return Arg(self.kind, self.space, out)

    def dx(self, k=1):
        a = self
        for _ in range(k):
            a = a._d(0)
        return a

    def dy(self, k=1):
        a = self
        for _ in range(k):
            a = a._d(1)
        return a

    def __neg__(self): return self._scale(Const(-1.0))
    def __pos__(self): return self

    def __add__(self, o):
        if not (isinstance(o, Arg) and o.kind == self.kind and o.space is self.space):
            return NotImplemented
        out = dict(self.terms)
        for k, c in o.terms.items():
            _add(out, k, c)
        return Arg(self.kind, self.space, out)

    def __sub__(self, o): return self + (-o) if isinstance(o, Arg) else NotImplemented

    def __mul__(self, o):
        if _is_measure(o):
            return TensorForm(self, measure=o)
        if isinstance(o, Arg):
            if o.kind == self.kind:
                raise TypeError(f"a form cannot contain the product of two {self.kind} functions")
            trial, test = (self, o) if self.kind == "trial" else (o, self)
            if trial.space is not test.space:
                raise ValueError("the trial and the test function must belong to the same TensorSpace")
            out = {}
            for ku, cu in trial.terms.items():
                for kv, cv in test.terms.items():
                    _add(out, (ku, kv), cu * cv)
            return Bilinear(test.space, out)
        e = _as_expr(o)
        return NotImplemented if e is None else self._scale(e)

    __rmul__ = __mul__

    def __truediv__(self, o):
        e = _as_expr(o)
        return NotImplemented if e is None else self._scale(Const(1.0) / e)

    __array_ufunc__ = None                                   # NumPy defers to __rmul__


class Bilinear:
    """trial x test: {((trial orders), (test orders)): coefficient}."""
    __array_priority__ = 2000.0
    __array_ufunc__ = None
    _tensor_form_ = True

    def __init__(self, W, terms): self.space, self.terms = W, terms
    def _scale(self, e): return Bilinear(self.space, {k: e * c for k, c in self.terms.items()})
    def __neg__(self): return self._scale(Const(-1.0))

    def __add__(self, o):
        if not (isinstance(o, Bilinear) and o.space is self.space):
            return NotImplemented
        out = dict(self.terms)
        for k, c in o.terms.items():
            _add(out, k, c)
        return Bilinear(self.space, out)

    def __sub__(self, o): return self + (-o) if isinstance(o, Bilinear) else NotImplemented

    def __mul__(self, o):
        if _is_measure(o):
            return TensorForm(self, measure=o)
        if isinstance(o, Arg):
            raise TypeError("a form is linear in the trial and in the test function")
        e = _as_expr(o)
        return NotImplemented if e is None else self._scale(e)

    __rmul__ = __mul__

    def __truediv__(self, o):
        e = _as_expr(o)
        return NotImplemented if e is None else self._scale(Const(1.0) / e)


def _add(terms, key, c):
    terms[key] = c if key not in terms else terms[key] + c


class Vec(tuple):
    """A pair of expressions or arguments, the gradient of a scalar."""
    _tensor_form_ = True

    def __mul__(self, o): return Vec(a * o for a in self)
    __rmul__ = __mul__
    def __add__(self, o): return Vec(a + b for a, b in zip(self, o))
    def __sub__(self, o): return Vec(a - b for a, b in zip(self, o))
    def __neg__(self): return Vec(-a for a in self)


def is_tensor(o):
    """Whether o belongs to the tensor form language (for the dispatch in fd.grad, fd.dot, fd.Dx, fd.form)."""
    if isinstance(o, (Expr, Arg, Bilinear, Vec, TensorForm)):
        return True
    return isinstance(o, (list, tuple)) and len(o) > 0 and any(isinstance(a, (Expr, Arg, Bilinear)) for a in o)


def Dx(e, i):
    if i not in (0, 1):
        raise ValueError("Dx: i is 0 (x) or 1 (y)")
    return e._d(i)


def grad(e):
    return Vec((e._d(0), e._d(1)))


def dot(a, b):
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        if not (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b)):
            raise ValueError("dot: two vectors of the same length")
        out = a[0] * b[0]
        for x, y in zip(a[1:], b[1:]):
            out = out + x * y
        return out
    return a * b


# ---- functions ----------------------------------------------------------------------------------
class TensorFunction(FuncVal):
    """A function of a TensorSpace: the array of its coefficients, f.array of shape (nx, ny).

        f = fd.Function(W, "f")           # zero
        f.project(lambda x, y: ...)       # L2 projection
        f(xs, ys), f(xs, ys, dx=1)        # values on the tensor grid xs x ys, shape (len(xs), len(ys))
        f.at(points)                      # values at points (m, 2)
        f.values(dx, dy)                  # values at the quadrature points
        f.plot()                          # a picture
    In a form it stands for its values at the quadrature points, read at every assemble()."""

    def __init__(self, W, name=None, array=None):
        if not isinstance(W, TensorSpace):
            raise TypeError("TensorFunction: the space must be a TensorSpace")
        self.space, self.name = W, name or "f"
        self.array = np.zeros(W.shape) if array is None else np.array(array, dtype=np.float64).reshape(W.shape)
        FuncVal.__init__(self, self, 0, 0)

    @property
    def vector(self):
        """The coefficients as a flat view (writable)."""
        return self.array.reshape(-1)

    def assign(self, other):
        self.array[...] = other.array if isinstance(other, TensorFunction) else np.asarray(other, dtype=np.float64).reshape(self.space.shape)
        return self

    def copy(self, name=None):
        return TensorFunction(self.space, name or self.name, self.array.copy())

    def project(self, f):
        """Set the coefficients to the L2 projection of f(x, y), of an expression, or of values at the quadrature
        points.  On a space with Dirichlet sides the projection is onto the functions that vanish there."""
        if isinstance(f, Expr):
            f = np.broadcast_to(f._eval(_Context(self.space)), self.space.quad_shape)
        self.array[...] = self.space.project(f)
        return self

    def values(self, dx=0, dy=0):
        return self.space.values(self.array, dx, dy)

    def __call__(self, xs, ys, dx=0, dy=0):
        return self.space.evaluate(self.array, xs, ys, dx, dy)

    def at(self, points, dx=0, dy=0):
        """Values at scattered points, an array (m, 2) of (x, y)."""
        P = np.atleast_2d(np.asarray(points, dtype=np.float64))
        return np.array([self.space.evaluate(self.array, [x], [y], dx, dy)[0, 0] for x, y in P])

    def integral(self):
        return self.space.integrate(self.values())

    def plot(self, n=201, ax=None, kind="pcolormesh", colorbar=True, **kwargs):
        """Draw the function on an n x n grid: kind 'pcolormesh', 'contourf', 'contour' or 'surface'."""
        import matplotlib.pyplot as plt
        mx, my = self.space.Vx.mesh, self.space.Vy.mesh
        xs, ys = np.linspace(mx.a, mx.b, n), np.linspace(my.a, my.b, n)
        Z = self(xs, ys).T
        if kind == "surface":
            ax = ax or plt.figure().add_subplot(projection="3d")
            im = ax.plot_surface(*np.meshgrid(xs, ys), Z, **{"cmap": "viridis", **kwargs})
        else:
            ax = ax or plt.gca()
            im = getattr(ax, kind)(xs, ys, Z, **({"shading": "auto"} if kind == "pcolormesh" else {}), **kwargs)
            ax.set_aspect("equal")
            if colorbar and kind != "contour":
                plt.colorbar(im, ax=ax)
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_title(self.name)
        return im

    def __repr__(self):
        return f"TensorFunction({self.name!r} on {self.space.shape[0]} x {self.space.shape[1]})"


# ---- forms ----------------------------------------------------------------------------------------
class TensorForm:
    """integrand * fd.dx on a tensor space: a functional (rank 0), a linear form (rank 1) or a bilinear
    form (rank 2).  assemble() gives a float, the array (nx, ny), or the operator (KroneckerOperator for
    constant coefficients, VariableOperator otherwise).  Coefficients are evaluated at each assemble()."""

    def __init__(self, integrand, measure=None, space=None):
        if measure is not None and getattr(measure, "kind", "dx") != "dx":
            raise NotImplementedError(f"tensor forms have the measure dx only, not {measure.kind}")
        self.integrand = integrand
        self.rank = 2 if isinstance(integrand, Bilinear) else 1 if isinstance(integrand, Arg) else 0
        if self.rank == 1 and integrand.kind != "test":
            raise TypeError("a linear form needs the test function, not the trial function")
        self.space = integrand.space if self.rank else space
        if self.space is None:
            fs = integrand._functions([])
            if fs:
                self.space = fs[0].space
        self._static = None

    def _combine(self, o, sign):
        if not isinstance(o, TensorForm) or o.rank != self.rank:
            return NotImplemented
        return TensorForm(self.integrand + o.integrand if sign > 0 else self.integrand - o.integrand, space=self.space or o.space)

    def __add__(self, o): return self._combine(o, +1)
    def __sub__(self, o): return self._combine(o, -1)
    def __neg__(self): return TensorForm(-self.integrand, space=self.space)

    def functions(self):
        """The TensorFunctions the form depends on."""
        out = []
        if self.rank == 0:
            self.integrand._functions(out)
        else:
            for c in self.integrand.terms.values():
                c._functions(out)
        return list({id(f): f for f in out}.values())

    def assemble(self, space=None):
        """space (rank 2 only): assemble the same terms on another TensorSpace with the same quadrature points,
        used for the columns of the unconstrained space when boundary data are lifted."""
        W = self.space
        if W is None:
            raise ValueError("this functional contains no Function; give the space, fd.form(expr*fd.dx, space=W)")
        ctx = _Context(W)
        full = lambda e: np.broadcast_to(np.asarray(e._eval(ctx), dtype=np.float64), W.quad_shape)
        if self.rank == 0:
            return W.integrate(np.ascontiguousarray(full(self.integrand)))
        if self.rank == 1:
            out = np.zeros(W.shape)
            for (bx, by), c in self.integrand.terms.items():
                out += W.load(np.ascontiguousarray(full(c)), bx, by)
            return out
        target = space or W
        if space is None and self._static is not None:
            return self._static
        values = {k: c._eval(ctx) for k, c in self.integrand.terms.items()}
        if all(np.ndim(v) == 0 for v in values.values()):
            A = KroneckerOperator(target, [(float(v), target.matrix_1d(0, kv[0], ku[0]), target.matrix_1d(1, kv[1], ku[1]))
                                           for (ku, kv), v in values.items() if float(v) != 0.0])
        else:
            A = VariableOperator(target, [(np.ascontiguousarray(np.broadcast_to(v, W.quad_shape)), ku, kv)
                                          for (ku, kv), v in values.items()])
        if space is None and not self.functions():
            self._static = A                                  # nothing in it can change
        return A

    def solver(self, *args, **kwargs):
        if self.rank != 2:
            raise TypeError("only a bilinear form has a solver")
        return self.assemble().solver(*args, **kwargs)

    def __repr__(self):
        return f"TensorForm(rank {self.rank})"


def form(fe, space=None):
    if isinstance(fe, TensorForm):
        if fe.space is None and space is not None:
            fe.space = space
        return fe
    raise TypeError("fd.form on a tensor space takes integrand*fd.dx")


# ---- boundary data --------------------------------------------------------------------------------
def tensor_solve(a, L, dirichlet=None, **solver_options):
    """Solve a(u, v) = L(v).  dirichlet: g(x, y) (or a number) taken on the sides whose 1D space has a
    Dirichlet condition; the solution is then a Function of W.unconstrained.  Without it the Dirichlet
    sides are homogeneous and the solution is a Function of W."""
    if not (isinstance(a, TensorForm) and a.rank == 2):
        raise TypeError("fd.solve on a tensor space: a is a bilinear form")
    W = a.space
    F = L.assemble() if isinstance(L, TensorForm) else np.asarray(L, dtype=np.float64).reshape(W.shape)
    A = a.assemble()
    S = A.solver(**solver_options)
    if dirichlet is None:
        return TensorFunction(W, "u", S.solve(F))
    Wf = W.unconstrained
    G = Wf.lift(dirichlet)
    R = F - W.restrict(a.assemble(space=Wf) @ G)
    return TensorFunction(Wf, "u", W.prolongate(S.solve(R)) + G)


# ---- time stepping --------------------------------------------------------------------------------
class TensorERK:
    """An explicit Runge-Kutta method for  M_i d(w_i)/dt = F_i(w_1, ..., w_m)  on tensor spaces.

        rk = fd.ERK(M, F, dt, "rk4", unknown=w)                       # one field
        rk = fd.ERK([M1, M2], [F1, F2], dt, "rk4", unknown=[eta, u])  # a system with block-diagonal mass
        rk.step()                                                      # advances the unknowns in place, and rk.t

    M: bilinear forms (or operators, or solvers) with constant coefficients, factored or set up once.
    F: linear forms written in the unknown Functions, assembled again at every stage; or callables that
       return the load array.  The fields may live in different tensor spaces on the same meshes.
    solver: options of the mass solvers, as in KroneckerOperator.solver, for instance
       solver=dict(method="transform", tol=1e-10) for conjugate gradients in place of the exact solver.
    The stage loop is fd.ERK's.  An iterative mass solver starts from the previous stage's solution."""

    def __init__(self, M, F, dt, method="rk4", unknown=None, t0=0.0, solver=None, **solver_options):
        from .timestep import ERK
        solver_options = {**(solver or {}), **solver_options}
        Ms = list(M) if isinstance(M, (list, tuple)) else [M]
        Fs = list(F) if isinstance(F, (list, tuple)) else [F]
        if unknown is None:
            found = {id(f): f for form_ in Fs if isinstance(form_, TensorForm) for f in form_.functions()}
            if len(found) != 1 or len(Ms) != 1:
                raise ValueError("ERK on tensor spaces: name the unknown Functions, unknown=[...], in the order of M and F")
            unknown = list(found.values())
        self.unknown = list(unknown) if isinstance(unknown, (list, tuple)) else [unknown]
        if not (len(Ms) == len(Fs) == len(self.unknown)):
            raise ValueError("ERK on tensor spaces: M, F and unknown must have the same number of entries")
        self.solvers = [m if hasattr(m, "solve") else (m.assemble() if isinstance(m, TensorForm) else m).solver(**solver_options) for m in Ms]
        self.F = Fs
        self._sizes = [w.array.size for w in self.unknown]
        self._last = [None] * len(Ms)
        self.solves = 0
        self.iterations = 0
        self._erk = ERK(None, self._rate, dt, method, t0=t0)

    @property
    def t(self): return self._erk.t
    @property
    def dt(self): return self._erk.dt

    def _unpack(self, U):
        at = 0
        for w, n in zip(self.unknown, self._sizes):
            w.array[...] = U[at:at + n].reshape(w.array.shape)
            at += n

    def _rate(self, U):
        self._unpack(U)
        out = []
        for i, (S, F) in enumerate(zip(self.solvers, self.F)):
            b = F.assemble() if isinstance(F, TensorForm) else np.asarray(F(), dtype=np.float64)
            k = S.solve(b, x0=self._last[i]) if getattr(S, "method", "") in ("transform", "gmres") or hasattr(S, "preconditioner") else S.solve(b)
            self._last[i] = k
            self.solves += 1
            self.iterations += int(getattr(S, "iterations", 0) or 0)
            out.append(np.ravel(k))
        return np.concatenate(out)

    def step(self, dt=None):
        vec = np.concatenate([w.array.ravel() for w in self.unknown])
        self._erk.step(vec, dt)
        self._unpack(vec)
        return self.unknown[0] if len(self.unknown) == 1 else self.unknown

    def __repr__(self):
        return f"TensorERK({len(self.unknown)} field(s), t = {self.t:g})"


# ---- VTK output: a rectilinear grid -------------------------------------------------------------------
def _b64(a):
    raw = np.ascontiguousarray(a).tobytes()
    return (base64.b64encode(np.array([len(raw)], dtype=np.uint32).tobytes()) + base64.b64encode(raw)).decode("ascii")


def write_vtr(filename, *fields, samples=None, binary=True):
    """Write TensorFunctions on one rectangle to a VTK XML rectilinear grid, a .vtr file, for ParaView.

        fd.write_vtk("out.vtr", eta, u)                 # named by their names
        fd.write_vtk("out.vtr", ("depth", h))           # (name, Function) pairs name them

    The functions are sampled at the vertices of the cells divided into `samples` parts per direction
    (default: the highest degree among the fields, so that curved profiles are resolved)."""
    named = [(f[0], f[1]) if isinstance(f, (tuple, list)) else (f.name, f) for f in fields]
    if not named or not all(isinstance(f, TensorFunction) for _, f in named):
        raise TypeError("write_vtr: the fields are TensorFunctions, or (name, TensorFunction) pairs")
    W = named[0][1].space
    s = int(samples) if samples else max(max(f.space.Vx.degree, f.space.Vy.degree) for _, f in named)

    def grid(mesh):
        v = np.asarray(mesh.vertices() if callable(mesh.vertices) else mesh.vertices, dtype=np.float64)
        t = np.linspace(0.0, 1.0, s + 1)[:-1]
        return np.append((v[:-1, None] + t[None, :] * np.diff(v)[:, None]).ravel(), v[-1])
    xs, ys = grid(W.Vx.mesh), grid(W.Vy.mesh)
    fmt = "binary" if binary else "ascii"
    enc = _b64 if binary else (lambda a: " ".join(repr(float(v)) for v in np.ravel(a)))
    arr = lambda name, a: f'<DataArray type="Float64" Name="{name}" format="{fmt}">{enc(a)}</DataArray>\n'
    ext = f"0 {xs.size - 1} 0 {ys.size - 1} 0 0"
    out = ['<?xml version="1.0"?>\n<VTKFile type="RectilinearGrid" version="0.1" byte_order="LittleEndian">\n',
           f'<RectilinearGrid WholeExtent="{ext}">\n<Piece Extent="{ext}">\n<PointData>\n']
    for name, f in named:
        out.append(arr(name, f(xs, ys).T))                    # VTK runs x fastest
    out.append("</PointData>\n<Coordinates>\n" + arr("x", xs) + arr("y", ys) + arr("z", np.zeros(1))
               + "</Coordinates>\n</Piece>\n</RectilinearGrid>\n</VTKFile>\n")
    with open(filename, "w") as fh:
        fh.write("".join(out))
    return os.fspath(filename)
