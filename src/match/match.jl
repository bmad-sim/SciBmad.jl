"""
    Target(expr, value; tol=1e-8, weight=1, name)
    Target(expr; lower=-Inf, upper=Inf, tol=1e-8, weight=1, name)
    expr == value,  expr <= value,  expr >= value

A goal for [`optimize!`](@ref): the expression ([`LatticeExpr`](@ref)) `expr` should equal `value`,
or lie between `lower` and `upper`. The target is met when it is within `tol`. `weight` multiplies
its residual, to make it count more or less than the other targets while they are not all met
(with [`CMAES`](@ref), it is the scale of a violation).
"""
struct Target
  expr::LatticeExpr
  lower::Float64
  upper::Float64
  tol::Float64
  weight::Float64
  name::String
end
function Target(expr::LatticeExpr, value::Real; tol=1e-8, weight=1, name=repr(expr))
  return Target(expr, value, value, tol, weight, name)
end
function Target(expr::LatticeExpr; lower=-Inf, upper=Inf, tol=1e-8, weight=1, name=repr(expr))
  lower <= upper || error("Target $name: lower must be <= upper")
  return Target(expr, lower, upper, tol, weight, name)
end

Base.broadcastable(t::Target) = Ref(t)
Base.:!(::Target) = error("A Target is not a Bool. To compare a plain vector of expressions " *
                          "elementwise, use `.==`, `.<=` or `.>=`.")
Base.:(==)(a::LatticeExpr, b::Real) = Target(a, b)
Base.:(==)(a::Real, b::LatticeExpr) = Target(b, a)
Base.:(==)(a::LatticeExpr, b::LatticeExpr) = Target(a - b, 0.0)
Base.:(<=)(a::LatticeExpr, b::Real) = Target(a; upper=b)
Base.:(>=)(a::LatticeExpr, b::Real) = Target(a; lower=b)
Base.:(<=)(a::Real, b::LatticeExpr) = Target(b; lower=a)
Base.:(>=)(a::Real, b::LatticeExpr) = Target(b; upper=a)
Base.:(<=)(a::LatticeExpr, b::LatticeExpr) = Target(a - b; upper=0.0)
Base.:(>=)(a::LatticeExpr, b::LatticeExpr) = Target(a - b; lower=0.0)
for op in (:(==), :(<=), :(>=))
  @eval begin
    Base.$op(a::ExprVector, b::Real) = Target[$op(x, b) for x in a.v]
    Base.$op(a::ExprVector, b::LatticeExpr) = Target[$op(x, b) for x in a.v]
    Base.$op(a::Real, b::ExprVector) = Target[$op(a, x) for x in b.v]
    Base.$op(a::LatticeExpr, b::ExprVector) = Target[$op(a, x) for x in b.v]
    Base.$op(a::ExprVector, b::ExprVector) = _elementwise_targets($op, a, b)
    Base.$op(a::ExprVector, b::AbstractVector{<:Real}) = _elementwise_targets($op, a, b)
    Base.$op(a::AbstractVector{<:Real}, b::ExprVector) = _elementwise_targets($op, a, b)
  end
end
function _elementwise_targets(op, a, b)
  length(a) == length(b) || error("Vectors must have the same length " *
                                  "($(length(a)) and $(length(b)))")
  return Target[op(x, y) for (x, y) in zip(a, b)]
end

function _goal(t::Target)
  t.lower == t.upper && return "== " * repr(t.lower)
  isinf(t.lower) && return "<= " * repr(t.upper)
  isinf(t.upper) && return ">= " * repr(t.lower)
  return "in [" * repr(t.lower) * ", " * repr(t.upper) * "]"
end
Base.show(io::IO, t::Target) = print(io, "Target: ", t.name, " ", _goal(t))

value(t::Target) = value(t.expr)

_flatten_targets!(out, t::Target) = push!(out, t)
function _flatten_targets!(out, t)
  t isa Union{AbstractArray,Tuple} || error("Expected targets (e.g. `tw.q1 == 0.25`), got a " *
    "$(typeof(t)). (Comparing a plain vector of expressions with `==` gives a Bool: use `.==`.)")
  for x in t
    _flatten_targets!(out, x)
  end
  return out
end

"""
    SciBmad.OptimizeProblem(; vary, targets=[], minimize=[])

An optimization problem: the [`Knob`](@ref)s `vary` (or `obj => :property` pairs), the
[`Target`](@ref)s to meet, and the objectives `minimize`, expressions ([`LatticeExpr`](@ref))
whose values should be as small as possible: one expression, or a vector of them, each an
objective of its own. [`optimize!`](@ref) solves it. To use any other optimizer (the type and
these functions are not exported: write them with `SciBmad.`):

- `prob.x`, `prob.lower`, `prob.upper`: the current values and the bounds of the knobs
- `value(prob, x) -> (f, g)`: at the knob values `x`, the values of the objectives `f`, and for
  each target `g` = its weight times (its distance from its goal minus its `tol`), so that the
  target is met where `g <= 0`. Where the lattice has no solution (e.g. it is unstable), all of
  them are `Inf`
- `SciBmad.residuals(prob, x)`: the residual vector of a least-squares problem (see below)
- `SciBmad.residuals_and_jacobian(prob, x)`: the residuals and their exact Jacobian in the knobs
- `SciBmad.penalty(prob, x)`: the sum of the squared residuals, `Inf` where the lattice has no
  solution (for optimizers that take a scalar and no derivatives)
- `setknobs!(prob, x)`: sets the knobs

These functions leave the knobs at `x`.

A least-squares problem has targets and at most one objective, which is a sum of squares
`c*sum(abs2, exprs)` (or `c*abs2(expr)`) with a positive number `c` (or none). Its residuals are,
for each target, its weight times its distance from its goal (zero where it is met), and then √c
times each expression of `exprs`.

A `SciBmad.OptimizeProblem` keeps the last Jacobian that `optimize!` computed for it with
[`GN`](@ref) or [`LM`](@ref), so that the next `optimize!(prob)` (with their default
`reuse_jacobian=true`) starts from it.
"""
struct OptimizeProblem
  knobs::Vector{Knob}
  targets::Vector{Target}
  minimize::Vector{LatticeExpr} # the objectives
  # The last Jacobian of the residuals GN or LM computed, the first one of the next optimize! of
  # this problem with reuse_jacobian
  jacobian::Base.RefValue{Union{Nothing,Matrix{Float64}}}
end
function OptimizeProblem(; vary, targets=Target[], minimize=LatticeExpr[])
  ts = _flatten_targets!(Target[], targets)
  objs = _flatten_exprs(minimize)
  for e in objs
    e isa LatticeExpr || error("Expected expressions (LatticeExpr) to minimize, got a " *
                               "$(typeof(e))")
  end
  isempty(ts) && isempty(objs) && error("Nothing to optimize: give `targets` and/or `minimize`")
  return OptimizeProblem(_knobs(vary), ts, LatticeExpr[objs...],
                        Ref{Union{Nothing,Matrix{Float64}}}(nothing))
end

# The terms e and the factor c of an objective c*sum(abs2, e) (also c*abs2(e), c > 0), or nothing
_sum_of_squares(e) = nothing
function _sum_of_squares(e::_Call)
  if e.f === _eabs2
    return (LatticeExpr[e.args[1]], 1.0)
  elseif e.f === _esum
    all(a -> a isa _Call && a.f === _eabs2, e.args) || return nothing
    return (LatticeExpr[a.args[1] for a in e.args], 1.0)
  elseif (e.f === (*) || e.f === (/)) && length(e.args) == 2
    c, s = e.f === (*) && e.args[1] isa Real ? (e.args[1], e.args[2]) : (e.args[2], e.args[1])
    (c isa Real && isfinite(c) && c > 0) || return nothing
    t = _sum_of_squares(s)
    isnothing(t) && return nothing
    return (t[1], e.f === (/) ? t[2]/c : t[2]*c)
  end
  return nothing
end

# The expressions whose values give the residuals of a least-squares problem (those of the
# targets, then the terms of the objective c*sum(abs2, terms), if any) and √c
function _least_squares(prob)
  exprs = Any[t.expr for t in prob.targets]
  isempty(prob.minimize) && return exprs, 1.0
  t = length(prob.minimize) == 1 ? _sum_of_squares(prob.minimize[1]) : nothing
  isnothing(t) && error("Gauss-Newton and Levenberg-Marquardt minimize a sum of squares: give " *
    "one objective `minimize=sum(abs2, exprs)` (or `abs2(expr)`, either times a positive " *
    "number). A vector `minimize=exprs` is an objective for each expression.")
  return append!(exprs, t[1]), sqrt(t[2])
end

function Base.getproperty(prob::OptimizeProblem, key::Symbol)
  if key == :x
    return Float64[_knob_value(k) for k in getfield(prob, :knobs)]
  elseif key == :lower
    return Float64[k.lower for k in getfield(prob, :knobs)]
  elseif key == :upper
    return Float64[k.upper for k in getfield(prob, :knobs)]
  end
  return getfield(prob, key)
end
Base.propertynames(::OptimizeProblem) = (:x, :lower, :upper, :knobs, :targets, :minimize)

Base.show(io::IO, prob::OptimizeProblem) = print(io, "OptimizeProblem with ",
  length(prob.knobs), " knobs, ", length(prob.targets), " targets", isempty(prob.minimize) ? "" :
  " and $(length(prob.minimize)) objective" * (length(prob.minimize) == 1 ? "" : "s"))

setknobs!(prob::OptimizeProblem, x) = (setknobs!(prob.knobs, x); prob)

# Residuals from the values of the expressions of _least_squares: the weighted distance of each
# target from its goal (zero inside an interval), then w = √c times the terms of the sum of
# squares. A row of the Jacobian of a target that is met inside its interval is zero
function _residuals!(prob::OptimizeProblem, vals, J, w)
  for (i, t) in enumerate(prob.targets)
    d = vals[i] - clamp(vals[i], t.lower, t.upper)
    vals[i] = t.weight*d
    if !isnothing(J)
      J[i, :] .*= (d == 0 && t.lower != t.upper) ? 0.0 : t.weight
    end
  end
  for i in length(prob.targets)+1:length(vals)
    vals[i] *= w
    isnothing(J) || (J[i, :] .*= w)
  end
  return vals, J
end

"""
    value(prob::OptimizeProblem, x) -> (f, g)

At the knob values `x`, the values `f` of the objectives of `prob`, and for each target `g` = its
weight times (its distance from its goal minus its `tol`): the target is met where `g <= 0`.
Where the lattice has no solution (e.g. it is unstable), `f` and `g` are `Inf`. The knobs are
left at `x`.
"""
function value(prob::OptimizeProblem, x)
  setknobs!(prob, x)
  nt = length(prob.targets)
  vals = try
    _evaluate(Any[(t.expr for t in prob.targets)..., prob.minimize...], prob.knobs, false;
              complex_ok=true)[1]
  catch err
    err isa InterruptException && rethrow()
    return fill(Inf, length(prob.minimize)), fill(Inf, nt)
  end
  eltype(vals) <: Real || error("A target or objective is complex (e.g. an h term): it needs " *
                                "`abs`, `real` or `imag` of it")
  g = Float64[t.weight*(abs(vals[i] - clamp(vals[i], t.lower, t.upper)) - t.tol)
              for (i, t) in enumerate(prob.targets)]
  return vals[nt+1:end], g
end

"""
    value(prob::OptimizeProblem, X::AbstractMatrix; fidelity=nothing) -> (F, G)

`value(prob, x)` for each row `x = X[c, :]` (a candidate): `F[c, :]` and `G[c, :]`. Sources
that can compute all candidates at once do so (e.g. a lazy dynamic aperture whose knobs are all
variables of its ring's context, with [`batch_dynamic_aperture`](@ref)); the others are computed
once per candidate. A candidate whose values cannot be computed has `Inf` in its rows. Afterwards
the knobs have their values from before the call.

`fidelity` (a `NamedTuple`) replaces keyword arguments of the sources that take them, for this
call, e.g. `fidelity=(n_turns=100,)` computes a [`lazy_dynamic_aperture`](@ref) with 100 turns.
It is an error if no source takes one of them, and for those that change the shape of a
dynamic aperture (`deltas`, `n_theta`, `theta_lims`).
"""
value(prob::OptimizeProblem, X::AbstractMatrix; fidelity=nothing) =
  _value_batch(prob, X; fidelity=_fidelity_level(fidelity))[1:2]

# A fidelity level may also be a Dict, e.g. from Python, whose keys are strings
_fidelity_level(f) = f
_fidelity_level(f::AbstractDict) = (; (Symbol(k) => v for (k, v) in f)...)

# value(prob, X) and the values of the target expressions T[c, :] (NaN where they could not be
# computed)
function _value_batch(prob::OptimizeProblem, X::AbstractMatrix; fidelity=nothing)
  nt = length(prob.targets)
  vals, ok = _evaluate_batch(Any[(t.expr for t in prob.targets)..., prob.minimize...], prob.knobs,
                             X; fidelity)
  F = fill(Inf, size(X, 1), length(prob.minimize))
  G = fill(Inf, size(X, 1), nt)
  for c in axes(X, 1)
    ok[c] || continue
    F[c, :] .= view(vals, c, nt+1:size(vals, 2))
    for (i, t) in enumerate(prob.targets)
      G[c, i] = t.weight*(abs(vals[c, i] - clamp(vals[c, i], t.lower, t.upper)) - t.tol)
    end
  end
  return F, G, vals[:, 1:nt]
end

"""
    SciBmad.residuals(prob::OptimizeProblem, x)

The residual vector of the least-squares problem `prob` at the knob values `x` (see
[`SciBmad.OptimizeProblem`](@ref)). The knobs are left at `x`.
"""
function residuals(prob::OptimizeProblem, x)
  exprs, w = _least_squares(prob)
  setknobs!(prob, x)
  return _residuals!(prob, _evaluate(exprs, prob.knobs, false)[1], nothing, w)[1]
end

"""
    SciBmad.residuals_and_jacobian(prob::OptimizeProblem, x) -> (r, J)

The residual vector of the least-squares problem `prob` at the knob values `x` (see
[`SciBmad.OptimizeProblem`](@ref)) and its exact Jacobian in the knobs. The knobs are left at
`x`.
"""
function residuals_and_jacobian(prob::OptimizeProblem, x)
  exprs, w = _least_squares(prob)
  setknobs!(prob, x)
  return _residuals!(prob, _evaluate(exprs, prob.knobs, true)..., w)
end

"""
    SciBmad.penalty(prob::OptimizeProblem, x)

The sum of the squared residuals of the least-squares problem `prob` at the knob values `x`, or
`Inf` if the lattice has no solution there (e.g. it is unstable). The knobs are left at `x`.
"""
function penalty(prob::OptimizeProblem, x)
  _least_squares(prob) # (an error for other problems)
  try
    return sum(abs2, residuals(prob, x))
  catch err
    err isa InterruptException && rethrow()
    return Inf
  end
end

"""
    GN(; rcond=1e-10, reuse_jacobian=true, final_jacobian=true)

The Gauss-Newton solver of [`optimize!`](@ref), for targets and at most one objective that is a
sum of squares (`minimize=sum(abs2, exprs)`). Each step is the Gauss-Newton step from the
singular value decomposition of the Jacobian of the residuals; where it does not reduce them, its
half, quarter and eighth are tried, then damped (Levenberg-Marquardt) steps.

- `rcond`: singular values of the Jacobian below `rcond` times the largest are ignored (knob
  combinations the targets do not respond to)
- `reuse_jacobian`: if `true`, the Jacobian (with its singular value decomposition) is kept for
  the next steps while they do about as well as it predicts. If `false`, it is computed after
  every step. Every step counts as an iteration, so with `true` an optimization may take more
  iterations, but fewer Jacobians. `optimize!(prob)` and `optimize!(res)` also start from the last
  Jacobian of the same problem (e.g. when correcting the orbit after every step of a slow change
  of the lattice)
- `final_jacobian`: if `true`, only a newly computed Jacobian ends the optimization with "no
  further improvement possible": the result is a minimum of the sum of squares. If `false`, a
  kept Jacobian may end it too, which saves the last Jacobian; the result is then the minimum
  according to that Jacobian, off from the true one by about the change of the Jacobian since it
  was computed
"""
struct GN
  rcond::Float64
  reuse_jacobian::Bool
  final_jacobian::Bool
end
GN(; rcond::Real=1e-10, reuse_jacobian::Bool=true, final_jacobian::Bool=true) =
  GN(rcond, reuse_jacobian, final_jacobian)

"""
    LM(; reuse_jacobian=true, final_jacobian=true)

The Levenberg-Marquardt solver of [`optimize!`](@ref) (`BatchSolve.levenberg_marquardt!`), for
targets and at most one objective that is a sum of squares (`minimize=sum(abs2, exprs)`).
`reuse_jacobian` and `final_jacobian` are as for [`GN`](@ref) (`reuse_jac` and `final_jac` of
`BatchSolve.levenberg_marquardt!`).
"""
struct LM
  reuse_jacobian::Bool
  final_jacobian::Bool
end
LM(; reuse_jacobian::Bool=true, final_jacobian::Bool=true) = LM(reuse_jacobian, final_jacobian)

_solver_name(::GN) = "Gauss-Newton"
_solver_name(::LM) = "Levenberg-Marquardt"

"""
    OptimizeResult

The result of [`optimize!`](@ref): `converged` (all targets met; with `GN` or `LM`, an objective
and no targets: a minimum was found), `status`, `iterations`, the number of `evaluations` of the targets
and objectives and how many of them with the Jacobian (`jacobians`), the time taken (`elapsed`, in
seconds), the knob values before and after (`x0`, `x`), the `values` of the target expressions
and then of the objectives, the sum of squared residuals after each iteration (`history`), the
`problem`, the `solver` and `maxiter`. `undo!(res)` sets the knobs back to `x0`;
`optimize!(res)` continues with the same solver and `maxiter`, unless others are given.

With [`CMAES`](@ref) the iterations are generations, `evaluations` counts the candidates, and
`history` holds the best value so far after each generation (see `CMAES`). `archive` holds every
evaluated candidate (empty for the other solvers): `archive.x[c, :]` the knob values, `archive.f[c,
:]` the values of the objectives, `archive.g[c, :]` the target values as `g` of
[`value`](@ref)`(prob, x)` (met where `<= 0`), `archive.t[c, :]` the values of the target
expressions, `archive.run[c]`, `archive.generation[c]` and the fidelity level `archive.level[c]`.
`runs` has the statistics of each run of `CMAES`, and `state` its state, from which `optimize!(res)`
continues.
"""
struct OptimizeResult
  problem::OptimizeProblem
  converged::Bool
  status::String
  iterations::Int
  evaluations::Int
  jacobians::Int
  elapsed::Float64
  x0::Vector{Float64}
  x::Vector{Float64}
  values::Vector{Float64}
  history::Vector{Float64}
  solver::Any
  maxiter::Int
  archive::NamedTuple
  runs::Vector{Any}
  state::Any
end
OptimizeResult(prob, converged, status, iterations, evaluations, jacobians, elapsed, x0, x, values,
               history, solver, maxiter) =
  OptimizeResult(prob, converged, status, iterations, evaluations, jacobians, elapsed, x0, x,
                 values, history, solver, maxiter, _empty_archive(prob), Any[], nothing)

# An archive without candidates
_empty_archive(prob) = (x=zeros(0, length(prob.knobs)), f=zeros(0, length(prob.minimize)),
                        g=zeros(0, length(prob.targets)), t=zeros(0, length(prob.targets)),
                        run=Int[], generation=Int[], level=Int[])

# The values of the target expressions and of the objective from the values raw of the
# expressions of _least_squares: the objective c*sum(abs2, terms) is c times the sum of the
# squared terms
function _result_values(prob::OptimizeProblem, raw)
  nt = length(prob.targets)
  vals = raw[1:nt]
  if !isempty(prob.minimize)
    s = _eabs2(raw[nt+1])
    for k in nt+2:length(raw)
      s += _eabs2(raw[k])
    end
    push!(vals, _sum_of_squares(prob.minimize[1])[2]*s)
  end
  return vals
end

"""
    undo!(res::OptimizeResult)

Sets the knobs back to their values before the `optimize!` that returned `res`.
"""
undo!(res::OptimizeResult) = (setknobs!(res.problem, res.x0); res)

_num(x) = string(round(x; sigdigits=10))
# print shows every row; the display in the REPL (limited) fits the tables into the terminal
Base.show(io::IO, res::OptimizeResult) = _show_result(io, res, typemax(Int))
function Base.show(io::IO, ::MIME"text/plain", res::OptimizeResult)
  get(io, :limit, false) || return _show_result(io, res, typemax(Int))
  prob = res.problem
  ntables = (isempty(prob.targets) ? 0 : 1) + (isempty(prob.minimize) ? 0 : 1) + 1 +
            (isempty(res.runs) ? 0 : 1)
  # (the terminal less the first line, a header and a "more" line per table, and the prompt)
  maxrows = max(3, (displaysize(io)[1] - 4 - 2*ntables) ÷ ntables)
  return _show_result(io, res, maxrows)
end
function _show_result(io::IO, res::OptimizeResult, maxrows)
  prob = res.problem
  println(io, res.converged ? "Converged" : "NOT converged", " (", res.status,
          ") with ", _solver_name(res.solver), ": ",
          res.iterations, " iterations, ", res.evaluations, " evaluations (", res.jacobians,
          " with derivatives), ",
          round(res.elapsed; sigdigits=3), " s")
  nt = length(prob.targets)
  if nt > 0
    rows = [(t.name, _num(res.values[i]), _goal(t),
             abs(res.values[i] - clamp(res.values[i], t.lower, t.upper)) <= t.tol ? "yes" : "NO")
            for (i, t) in enumerate(prob.targets)]
    _print_table(io, ("Target", "value", "goal", "met"), rows, maxrows)
  end
  if !isempty(prob.minimize)
    rows = [(repr(e), _num(res.values[nt+i])) for (i, e) in enumerate(prob.minimize)]
    _print_table(io, ("Minimized", "value"), rows, maxrows)
  end
  rows = [(k.name, _num(res.x0[i]), _num(res.x[i]), _num(k.lower), _num(k.upper))
          for (i, k) in enumerate(prob.knobs)]
  _print_table(io, ("Knob", "before", "after", "lower", "upper"), rows, maxrows)
  if !isempty(res.runs)
    rows = [(string(r.run), string(r.weights), (r.feasible ? "" : "violation ") * _num(r.best),
             string(r.nfeasible, " of ", r.lambda), _num(r.sigma), string(r.restarts),
             _num(r.distance)) for r in res.runs]
    _print_table(io, ("Run", "weights", "best", "feasible", "σ", "restarts", "distance"), rows,
                 maxrows)
  end
  return
end
function _print_table(io, header, rows, maxrows)
  shown = length(rows) > maxrows ? rows[1:maxrows] : rows
  w = [maximum(length, (header[j], (r[j] for r in shown)...)) for j in eachindex(header)]
  println(io, " ", rstrip(join((rpad(header[j], w[j]) for j in eachindex(header)), "  ")))
  for r in shown
    println(io, " ", rstrip(join((rpad(r[j], w[j]) for j in eachindex(header)), "  ")))
  end
  length(rows) > maxrows && println(io, " … ", length(rows) - maxrows, " more")
  return
end

# With reuse_jacobian, a Jacobian is kept after a step that achieved at least this fraction of the
# reduction of the sum of squares that it predicted (for as many targets as knobs, the residuals
# then fell by at least √10). Measured on the 29 matches of the test problems, `optimize.md` and
# the ring design tutorial: 0.9 took the least time (0.5 and 0.75: long tails of steps that each
# reduce the residuals only a little)
const _REUSE_RATIO = 0.9

"""
    optimize!(; vary, targets=[], minimize=[], solver=GN(), maxiter=50, verbose=false,
              callback=nothing, state=nothing)
    optimize!(prob::OptimizeProblem; solver=GN(), maxiter=50, verbose=false, callback=nothing,
              state=nothing)
    optimize!(res::OptimizeResult; solver=res.solver, maxiter=res.maxiter, verbose=false,
              callback=nothing)

Varies the [`Knob`](@ref)s `vary` (also `obj => :property` pairs) until the [`Target`](@ref)s
`targets` are met and the objectives `minimize` are as small as possible, and leaves the lattice
there. Targets and objectives are written with expressions ([`LatticeExpr`](@ref)) of the
quantities of a [`lazy_twiss`](@ref):

```julia
tw = lazy_twiss(cell)
optimize!(vary=[@knob(qf.Kn1), @knob(qd.Kn1)], targets=[tw.q1 == 0.25, tw.q2 == 0.25])
```

The solvers [`GN`](@ref) (Gauss-Newton, the default) and [`LM`](@ref) (Levenberg-Marquardt) solve
least-squares problems: targets, and at most one objective that is a sum of squares,
`minimize=sum(abs2, exprs)` or `abs2(expr)`, either times a positive number `c`. The sum of the
squared distances from the targets (each times its `weight`) and of `c` times the squared
expressions is made as small as possible, so targets and expressions are balanced against each
other when they cannot all vanish. Larger target weights hold the targets more tightly.

```julia
optimize!(vary=[@knob(qf.Kn1), @knob(qd.Kn1)],
          minimize=sum(abs2, [tw.beta1[1] - 8, tw.beta2[1] - 12]))
```

The derivatives are exact (see [`SciBmad.value_and_jacobian`](@ref)). Each step is a
Gauss-Newton step from the singular value decomposition of the Jacobian: the smallest change of
the knobs that meets the targets to first order. Steps that do not reduce the residuals, or where
the lattice has no solution (e.g. it is unstable), are rejected and shorter or damped ones taken,
so there may be fewer, as many, or more targets than knobs.
The Jacobian costs more than the values alone (for many knobs, many times more), so it is kept
for the next steps as long as each step reduces the residuals about as much as it predicts.
Where a step does clearly worse, the Jacobian is computed anew. Only a newly computed Jacobian,
not a kept one, can end the optimization with "no further improvement possible" (see
`final_jacobian` of [`GN`](@ref)).
Knobs stay within their bounds and step limits, and `<=` and `>=` targets only count while they
are violated. Like every such method it finds a nearby solution: targets of very different size
(a tune and a beta function) should get `weight`s that make their residuals comparable. To use
another optimizer, see [`SciBmad.OptimizeProblem`](@ref).

The solver [`CMAES`](@ref) (an evolution strategy) needs no derivatives and takes any targets and
objectives: targets are constraints, and several objectives are minimized together (see there).

## Keyword arguments
- `solver`: [`GN()`](@ref GN) (default), [`LM()`](@ref LM) or [`CMAES()`](@ref CMAES), with their
  settings
- `maxiter`: Maximum number of iterations (generations of `CMAES`), default is `50`
- `verbose`: If `true`, prints the progress of the solver at each iteration. Default is `false`
- `callback`: With `CMAES`, called as `callback(res)` with the result so far after each
  generation (e.g. to save `res.state`). Default is `nothing`
- `state`: With `CMAES`, the `state` of an earlier result to continue from, e.g. saved to a file
  and loaded in another session: the optimization continues exactly as `optimize!(res)` would,
  for the same knobs, targets, objectives and solver (built again). Default is `nothing`

Returns an [`OptimizeResult`](@ref). `optimize!(res)` continues from the current lattice, with
the solver and `maxiter` of the optimization that returned `res` unless given; with `CMAES` it
continues from the state of the solver in `res`.
"""
function optimize!(prob::OptimizeProblem; solver=GN(), maxiter::Integer=50,
                   verbose::Bool=false, callback=nothing, state=nothing)
  isnothing(callback) || solver isa CMAES ||
    error("`callback` is only supported with the solver CMAES")
  isnothing(state) || solver isa CMAES || error("`state` is only supported with the solver CMAES")
  solver isa CMAES && return _optimize!(prob, solver, Int(maxiter), verbose, callback, state)
  return _optimize!(prob, solver, Int(maxiter), verbose)
end
function optimize!(; vary, targets=Target[], minimize=LatticeExpr[], kwargs...)
  return optimize!(OptimizeProblem(; vary, targets, minimize); kwargs...)
end
function optimize!(res::OptimizeResult; solver=res.solver, maxiter::Integer=res.maxiter,
                   verbose::Bool=false, callback=nothing)
  # (CMAES continues from its state, the other solvers from the lattice as it is)
  solver isa CMAES && solver === res.solver &&
    return _optimize!(res.problem, solver, Int(maxiter), verbose, callback, res.state)
  return optimize!(res.problem; solver, maxiter, verbose, callback)
end

# The bounds of the knobs for GN and LM: none for a periodic knob, which is wrapped when set
_solver_bounds(knobs) = (Float64[k.periodic ? -Inf : k.lower for k in knobs],
                         Float64[k.periodic ? Inf : k.upper for k in knobs])

_optimize!(prob, solver, maxiter, verbose) =
  error("Unknown solver $(repr(solver)): use GN(), LM() or CMAES()")
_optimize!(prob::OptimizeProblem, solver::LM, maxiter, verbose) =
  _optimize_levenberg_marquardt!(prob, solver, maxiter, verbose)

# The Gauss-Newton solver
function _optimize!(prob::OptimizeProblem, solver::GN, maxiter, verbose)
  rcond, reuse_jacobian, final_jacobian = solver.rcond, solver.reuse_jacobian,
                                          solver.final_jacobian
  exprs, w = _least_squares(prob)
  t_start = time()
  knobs = prob.knobs
  lower, upper = _solver_bounds(knobs)
  maxstep = Float64[k.step for k in knobs]
  nt = length(prob.targets)
  x0 = prob.x
  all(lower .<= x0 .<= upper) || error("A knob starts outside of its bounds")
  x = copy(x0)
  # (with reuse_jacobian, start with the Jacobian of the last optimize! of this problem, if any)
  cached = reuse_jacobian ? getfield(prob, :jacobian)[] : nothing
  vals, J = try
    _evaluate(exprs, knobs, isnothing(cached))
  catch err
    err isa InterruptException && rethrow()
    error("optimize!: the targets cannot be computed at the starting values of the knobs (",
          sprint(showerror, err), "). Start from a lattice that has a solution.")
  end
  evaluations = 1
  jacobians = isnothing(cached) ? 1 : 0
  met(v) = all(abs(v[i] - clamp(v[i], t.lower, t.upper)) <= t.tol
               for (i, t) in enumerate(prob.targets))
  raw = copy(vals)
  r, J = _residuals!(prob, vals, J, w)
  isnothing(cached) || (J = cached)
  f = sum(abs2, r)
  history = Float64[f]
  status = "maximum number of iterations"
  iterations = 0
  lambda = -1.0 # Levenberg-Marquardt damping (set from the first Jacobian) and its growth factor
  nu = 2.0
  gauss_newton = true
  # With reuse_jacobian, J is kept after a step that does about as well as it predicted, and is
  # then the Jacobian of an earlier point (not fresh); else it is computed (needjac) here. Only a
  # fresh one ends the optimization (except as allowed by final_jacobian=false)
  fresh = isnothing(cached)
  needjac = false
  local F # the singular value decomposition of J[:, Ffree], kept with J
  Fjac, Ffree = nothing, Int[]
  verbose && println("optimize!: iteration 0, sum of squared residuals ", f)
  while true
    if nt > 0 && met(raw) && isempty(prob.minimize)
      status = "all targets met"
      break
    elseif iterations == maxiter
      break
    end
    if needjac
      vals, J = _evaluate(exprs, knobs, true)
      evaluations += 1
      jacobians += 1
      raw = copy(vals)
      r, J = _residuals!(prob, vals, J, w)
      fresh, needjac = true, false
    end
    # Knobs at a bound that the step would push outside stay there
    g = J'*r
    free = [k for k in eachindex(x) if !((x[k] <= lower[k] && g[k] > 0) ||
                                         (x[k] >= upper[k] && g[k] < 0))]
    stalled = nt > 0 && met(raw) ? "all targets met" : "no further improvement possible"
    if isempty(free) || norm(view(g, free)) <= 1e-13*(norm(J)*norm(r) + floatmin())
      # (an earlier point's gradient is not the one here)
      fresh || !final_jacobian || (needjac = true; continue)
      status = stalled
      break
    end
    if J !== Fjac || free != Ffree
      F, Fjac, Ffree = svd(J[:, free]), J, free
    end
    c = F.U'*r
    # The reduction the linear model predicts for the Gauss-Newton step, the most any trial can
    # predict. At the level of the stop for a small improvement (below), trials only measure the
    # rounding of the residuals: end, or first compute the Jacobian here
    if sum(abs2(c[k]) for k in eachindex(F.S) if F.S[k] > rcond*F.S[1] && F.S[k] > 0; init=0.0) <=
       1e-13*f
      fresh || !final_jacobian || (needjac = true; continue)
      status = stalled
      break
    end
    lambda < 0 && (lambda = 1e-6*F.S[1]^2)
    accepted = false
    xt, rt, Jt, rawt, ft = x, r, J, raw, f
    rho = 0.0
    # Trials (kind 0: the Gauss-Newton step; < 0: that fraction of it; NaN: a Levenberg-Marquardt
    # step, shorter and turned towards steepest descent as the damping grows). The Gauss-Newton
    # step and its first fractions come first while they keep being accepted, else last. With
    # the Jacobian of an earlier point only the Gauss-Newton step is tried
    kinds = !fresh ? [0.0] :
            gauss_newton ? [0.0; -0.5; -0.25; -0.125; fill(NaN, 40)] :
                           [fill(NaN, 40); -(0.5 .^ (0:12))]
    for (trial, kind) in enumerate(kinds)
      isinf(kind) && continue
      damping = kind == 0 || kind < 0 ? 0.0 : lambda
      dx = zeros(length(x))
      for k in eachindex(F.S)
        if F.S[k] > rcond*F.S[1] && F.S[k] > 0
          dx[free] .-= (c[k]*F.S[k]/(F.S[k]^2 + damping)) .* view(F.Vt, k, :)
        end
      end
      scale = min(1.0, minimum(maxstep[k]/abs(dx[k]) for k in eachindex(dx) if dx[k] != 0;
                               init=1.0))
      kind < 0 && (scale *= -kind)
      xt = clamp.(x .+ scale .* dx, lower, upper)
      all(abs.(xt .- x) .<= 1e-15 .* (1 .+ abs.(x))) && (isnan(kind) ? continue : break)
      predicted = f - sum(abs2, r .+ J*(xt .- x)) # reduction if the residuals were linear
      try
        setknobs!(prob, xt)
        # (the first trial is usually accepted: compute its Jacobian with it, unless it is
        # reused)
        vt, Jt = _evaluate(exprs, knobs, trial == 1 && !reuse_jacobian)
        evaluations += 1
        isnothing(Jt) || (jacobians += 1)
        rawt = copy(vt)
        rt, Jt = _residuals!(prob, vt, Jt, w)
        ft = sum(abs2, rt)
      catch err
        err isa InterruptException && (setknobs!(prob, x); rethrow())
        ft = Inf
      end
      if ft < f
        rho = predicted > 0 ? (f - ft)/predicted : 0.0
        if isnan(kind)
          # (Nielsen's update: less damping the better the linear prediction was)
          lambda *= max(1/3, 1 - (2*rho - 1)^3)
          nu = 2.0
          gauss_newton = rho > 0.75
        else
          gauss_newton = true
        end
        accepted = true
        break
      end
      if kind == -0.125
        gauss_newton = false
      elseif isnan(kind)
        lambda *= nu
        nu *= 2
        if lambda > 1e12*F.S[1]^2 # (no damped step helps: go on with the trials after them)
          lambda = 1e-6*F.S[1]^2
          nu = 2.0
          for k in trial+1:length(kinds)
            isnan(kinds[k]) && (kinds[k] = Inf)
          end
        end
      end
    end
    if !accepted
      setknobs!(prob, x)
      fresh || (needjac = true; continue) # (try again with the Jacobian at x)
      status = stalled
      break
    end
    stepfresh = fresh
    if reuse_jacobian
      # The Jacobian is kept unless the step achieved less than _REUSE_RATIO of the reduction it
      # predicted
      Jt = J
      fresh = false
      needjac = rho < _REUSE_RATIO
    elseif isnothing(Jt)
      vt, Jt = _evaluate(exprs, knobs, true)
      evaluations += 1
      jacobians += 1
      rawt = copy(vt)
      rt, Jt = _residuals!(prob, vt, Jt, w)
    end
    small = f - ft <= 1e-13*f
    x, r, J, raw, f = map(_wrap, knobs, xt), rt, Jt, rawt, ft
    iterations += 1
    push!(history, f)
    verbose && println("optimize!: iteration ", iterations, ", sum of squared residuals ", f,
                       ", damping ", lambda, stepfresh ? "" : ", Jacobian of an earlier point")
    if small && !(nt > 0 && met(raw) && isempty(prob.minimize))
      # (the step may be small because of the Jacobian)
      stepfresh || !final_jacobian || (needjac = true; continue)
      status = nt > 0 && met(raw) ? "all targets met" : "no further improvement possible"
      break
    end
  end
  converged = nt > 0 ? met(raw) : status == "no further improvement possible"
  getfield(prob, :jacobian)[] = J
  return OptimizeResult(prob, converged, status, iterations, evaluations, jacobians,
                        time() - t_start, x0, x, _result_values(prob, raw), history, solver,
                        maxiter)
end

# optimize! with the Levenberg-Marquardt method of BatchSolve. The residuals and their Jacobian come
# from one evaluation, so the Jacobian is taken at the trial points (trial_jac), unless it is
# reused (reuse_jac: only the residuals at the trial points; the last Jacobian of the problem is
# the first one, as a kept one); an evaluation that fails (e.g. an unstable lattice) is a
# non-finite residual, which rejects the step
function _optimize_levenberg_marquardt!(prob::OptimizeProblem, solver::LM, maxiter, verbose)
  reuse_jacobian, final_jacobian = solver.reuse_jacobian, solver.final_jacobian
  exprs, w = _least_squares(prob)
  t_start = time()
  knobs = prob.knobs
  x0 = prob.x
  lower, upper = _solver_bounds(knobs)
  all(lower .<= x0 .<= upper) || error("A knob starts outside of its bounds")
  maxstep = Float64[k.step for k in knobs]
  evaluations = Ref(0)
  jacobians = Ref(0)
  history = Float64[]
  seen_x = Vector{Float64}[] # the last points evaluated and the values of the expressions there
  seen_vals = Vector{Float64}[]
  function evaluate!(y, J, x)
    evaluations[] += 1
    isnothing(J) || (jacobians[] += 1)
    try
      setknobs!(prob, x)
      vals, Jx = _evaluate(exprs, knobs, !isnothing(J))
      push!(seen_x, copy(x))
      push!(seen_vals, copy(vals))
      length(seen_x) > 4 && (popfirst!(seen_x); popfirst!(seen_vals))
      _residuals!(prob, vals, Jx, w)
      y .= vals
      isnothing(J) || (J .= Jx)
      cost = sum(abs2, vals)
      (isempty(history) || cost < history[end]) && push!(history, cost)
    catch err
      err isa InterruptException && (setknobs!(prob, x0); rethrow())
      if evaluations[] == 1
        setknobs!(prob, x0)
        error("optimize!: the targets cannot be computed at the starting values of the knobs (",
              sprint(showerror, err), "). Start from a lattice that has a solution.")
      end
      y .= NaN
      isnothing(J) || (J .= NaN)
    end
    return nothing
  end
  y = zeros(length(exprs))
  jac = zeros(length(exprs), length(knobs))
  # Converged when the residuals are below the tightest tolerance (then every target is met),
  # else at a point that small steps do not improve
  abstol = minimum((t.tol*t.weight for t in prob.targets); init=Inf)
  abstol = isempty(prob.minimize) && isfinite(abstol) ? abstol : 0.0
  cached = reuse_jacobian ? getfield(prob, :jacobian)[] : nothing
  initial = nothing
  if !isnothing(cached)
    evaluate!(y, nothing, x0)
    initial = (copy(y), cached)
  end
  sol = BatchSolve.levenberg_marquardt!((y, x) -> evaluate!(y, nothing, x), evaluate!, y, jac,
          copy(x0); maxiter, verbose, abstol, reltol=1e-12, gradtol=1e-9,
          trial_jac=!reuse_jacobian, reuse_jac=reuse_jacobian, reuse_ratio=_REUSE_RATIO,
          final_jac=final_jacobian, initial, initial_fresh=false,
          lower=any(isfinite, lower) ? lower : nothing, upper=any(isfinite, upper) ? upper : nothing,
          maxstep=any(isfinite, maxstep) ? maxstep : nothing)
  x = map(_wrap, knobs, sol.u)
  setknobs!(prob, x)
  k = findlast(==(sol.u), seen_x)
  raw = isnothing(k) ? _evaluate(exprs, knobs, false)[1] : seen_vals[k]
  met = all(abs(raw[i] - clamp(raw[i], t.lower, t.upper)) <= t.tol
            for (i, t) in enumerate(prob.targets))
  nt = length(prob.targets)
  if sol.retcode == RETCODE_MAXITER
    status = "maximum number of iterations"
  elseif nt > 0 && met
    status = "all targets met"
  else
    status = "no further improvement possible"
  end
  converged = nt > 0 ? met : sol.retcode == RETCODE_SUCCESS
  all(isfinite, sol.jac) && (getfield(prob, :jacobian)[] = copy(sol.jac))
  return OptimizeResult(prob, converged, status, sol.iters, evaluations[], jacobians[],
                        time() - t_start, x0, x, _result_values(prob, raw), history, solver,
                        maxiter)
end
