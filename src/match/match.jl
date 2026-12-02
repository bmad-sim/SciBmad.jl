"""
    Target(expr, value; tol=1e-8, weight=1, name)
    Target(expr; lower=-Inf, upper=Inf, tol=1e-8, weight=1, name)
    expr == value,  expr <= value,  expr >= value

A goal for [`match!`](@ref): the expression ([`LatticeExpr`](@ref)) `expr` should equal `value`,
or lie between `lower` and `upper`. The target is met when it is within `tol`. `weight` multiplies
its residual, to make it count more or less than the other targets while they are not all met.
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
    MatchProblem(; vary, targets=[], minimize=[], minimize_weight=1)

A matching/optimization problem: the [`Knob`](@ref)s `vary` (or `obj => :property` pairs), the
[`Target`](@ref)s to meet, and expressions `minimize` whose sum of squares should be as small as
possible. [`match!`](@ref) solves it with its built-in solver. To use any other optimizer:

- `prob.x`, `prob.lower`, `prob.upper`: the current values and the bounds of the knobs
- `value(prob, x)`: the residual vector at the knob values `x`: for each target its weight times
  its distance from its goal (zero where it is met), then `minimize_weight` times each
  expression to minimize
- `SciBmad.value_and_jacobian(prob, x)`: the residuals and their exact Jacobian in the knobs
- `penalty(prob, x)`: the sum of the squared residuals, `Inf` where the lattice has no solution
  (for optimizers that take a scalar and no derivatives, e.g. genetic algorithms)
- `setknobs!(prob, x)`: sets the knobs

These functions leave the knobs at `x`.

The sum of the squared residuals is what is minimized, so targets and expressions to minimize
are balanced against each other when they cannot all vanish. Larger target weights (or a smaller
`minimize_weight`) hold the targets more tightly.

A `MatchProblem` keeps the last Jacobian that `match!` computed for it, so that the next
`match!(prob)` (with its default `reuse_jacobian=true`) starts from it.
"""
struct MatchProblem
  knobs::Vector{Knob}
  targets::Vector{Target}
  minimize::Vector{Any}
  minimize_weight::Float64
  exprs::Vector{Any} # of the targets, then minimize
  # The last Jacobian of the residuals match! computed, the first one of the next match! of this
  # problem with reuse_jacobian
  jacobian::Base.RefValue{Union{Nothing,Matrix{Float64}}}
end
function MatchProblem(; vary, targets=Target[], minimize=LatticeExpr[], minimize_weight=1)
  ts = _flatten_targets!(Target[], targets)
  mins = _flatten_exprs(minimize)
  isempty(ts) && isempty(mins) && error("Nothing to match: give `targets` and/or `minimize`")
  return MatchProblem(_knobs(vary), ts, mins, minimize_weight,
                      Any[(t.expr for t in ts)..., mins...],
                      Ref{Union{Nothing,Matrix{Float64}}}(nothing))
end

function Base.getproperty(prob::MatchProblem, key::Symbol)
  if key == :x
    return Float64[_knob_value(k) for k in getfield(prob, :knobs)]
  elseif key == :lower
    return Float64[k.lower for k in getfield(prob, :knobs)]
  elseif key == :upper
    return Float64[k.upper for k in getfield(prob, :knobs)]
  end
  return getfield(prob, key)
end
Base.propertynames(::MatchProblem) = (:x, :lower, :upper, :knobs, :targets, :minimize,
                                      :minimize_weight)

Base.show(io::IO, prob::MatchProblem) = print(io, "MatchProblem with ", length(prob.knobs),
  " knobs, ", length(prob.targets), " targets", isempty(prob.minimize) ? "" :
  " and $(length(prob.minimize)) expressions to minimize")

setknobs!(prob::MatchProblem, x) = (setknobs!(prob.knobs, x); prob)

# Residuals from the values of the expressions: the weighted distance of each target from its
# goal (zero inside an interval), then the expressions to minimize. A row of the Jacobian of a
# target that is met inside its interval is zero
function _residuals!(prob::MatchProblem, vals, J)
  for (i, t) in enumerate(prob.targets)
    d = vals[i] - clamp(vals[i], t.lower, t.upper)
    vals[i] = t.weight*d
    if !isnothing(J)
      J[i, :] .*= (d == 0 && t.lower != t.upper) ? 0.0 : t.weight
    end
  end
  for i in length(prob.targets)+1:length(vals)
    vals[i] *= prob.minimize_weight
    isnothing(J) || (J[i, :] .*= prob.minimize_weight)
  end
  return vals, J
end

function value(prob::MatchProblem, x)
  setknobs!(prob, x)
  return _residuals!(prob, _evaluate(prob.exprs, prob.knobs, false)[1], nothing)[1]
end
function value_and_jacobian(prob::MatchProblem, x)
  setknobs!(prob, x)
  return _residuals!(prob, _evaluate(prob.exprs, prob.knobs, true)...)
end

"""
    penalty(prob::MatchProblem, x)

The sum of the squared residuals of `prob` at the knob values `x`, or `Inf` if the lattice has no
solution there (e.g. it is unstable).
"""
function penalty(prob::MatchProblem, x)
  try
    return sum(abs2, value(prob, x))
  catch err
    err isa InterruptException && rethrow()
    return Inf
  end
end

"""
    MatchResult

The result of [`match!`](@ref): `converged` (all targets met), `status`, `iterations`, the
number of `evaluations` of the targets and how many of them with the Jacobian (`jacobians`), the
time taken (`elapsed`, in seconds), the knob values before and after (`x0`, `x`), the values of
the target expressions (`values`), the sum of squared residuals after each iteration (`history`),
the `problem`, and the `settings` of the match (`solver`, `maxiter`, `rcond`, `reuse_jacobian`,
`final_jacobian`). `undo!(res)` sets the knobs back to `x0`; `match!(res; kwargs...)` continues
with the same settings, except those given in `kwargs`.
"""
struct MatchResult
  problem::MatchProblem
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
  settings::NamedTuple
end

"""
    undo!(res::MatchResult)

Sets the knobs back to their values before the `match!` that returned `res`.
"""
undo!(res::MatchResult) = (setknobs!(res.problem, res.x0); res)

_num(x) = string(round(x; sigdigits=10))
# print shows every row; the display in the REPL (limited) fits the tables into the terminal
Base.show(io::IO, res::MatchResult) = _show_result(io, res, typemax(Int))
function Base.show(io::IO, ::MIME"text/plain", res::MatchResult)
  get(io, :limit, false) || return _show_result(io, res, typemax(Int))
  prob = res.problem
  ntables = (isempty(prob.targets) ? 0 : 1) + (isempty(prob.minimize) ? 0 : 1) + 1
  # (the terminal less the first line, a header and a "more" line per table, and the prompt)
  maxrows = max(3, (displaysize(io)[1] - 4 - 2*ntables) ÷ ntables)
  return _show_result(io, res, maxrows)
end
function _show_result(io::IO, res::MatchResult, maxrows)
  prob = res.problem
  solver = res.settings.solver == :gauss_newton ? "Gauss-Newton" : "Levenberg-Marquardt"
  println(io, res.converged ? "Match converged" : "Match NOT converged", " (", res.status,
          ") with ", solver, ": ",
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
    match!(; vary, targets=[], minimize=[], kwargs...) -> MatchResult
    match!(bl::Beamline; vary, targets, twiss=(;), kwargs...)
    match!(prob::MatchProblem; kwargs...)
    match!(res::MatchResult; kwargs...)

Varies the [`Knob`](@ref)s `vary` (also `obj => :property` pairs) until the [`Target`](@ref)s
`targets` are met, and leaves the lattice there. `minimize` are expressions whose sum of squares is
made as small as possible together with the distances from the targets (each times its `weight`;
the expressions times `minimize_weight`, default `1`). Targets are written with expressions
([`LatticeExpr`](@ref)) of the quantities of a [`TwissExpr`](@ref):

```julia
tw = TwissExpr(cell)
match!(vary=[@knob(qf.Kn1), @knob(qd.Kn1)], targets=[tw.q1 == 0.25, tw.q2 == 0.25])
```

Given a `Beamline`, `targets` (and `minimize`) may be functions of its `TwissExpr` (made with the
`twiss` keyword arguments in `twiss`), which can also be written as a `do` block:

```julia
match!(cell; vary=[@knob(qf.Kn1), @knob(qd.Kn1)], targets = tw -> [tw.q1 == 0.25, tw.q2 == 0.25])
```

The derivatives are exact (see [`SciBmad.value_and_jacobian`](@ref)). Each step is a
Gauss-Newton step from the singular value decomposition of the Jacobian: the smallest change of
the knobs that meets the targets to first order. Steps that do not reduce the residuals, or where
the lattice has no solution (e.g. it is unstable), are rejected and shorter or damped ones taken,
so there may be fewer, as many, or more targets than knobs.
The Jacobian costs more than the values alone (for many knobs, many times more), so it is kept
for the next steps as long as each step reduces the residuals about as much as it predicts.
Where a step does clearly worse, the Jacobian is computed anew. Only a newly computed Jacobian,
not a kept one, can end the match with "no further improvement possible" (see
`final_jacobian`).
Knobs stay within their bounds and step limits, and `<=` and `>=` targets only count while they
are violated. Like every such method it finds a nearby solution: targets of very different size
(a tune and a beta function) should get `weight`s that make their residuals comparable. To use
another optimizer, see [`MatchProblem`](@ref).

## Keyword arguments
- `maxiter`: Maximum number of iterations, default is `50`
- `verbose`: If `true`, prints the progress of the solver at each iteration. Default is `false`
- `solver`: `:gn` (default, or `:gauss_newton`): Gauss-Newton steps from the singular value
    decomposition of the Jacobian (their halves, quarters and eighths, then damped steps, where a
    step does not reduce the residuals), or `:lm` (or `:levenberg_marquardt`): the
    Levenberg-Marquardt method of `BatchSolve` (`BatchSolve.levenberg_marquardt!`)
- `rcond`: For `solver=:gn`, singular values of the Jacobian below `rcond` times the
    largest are ignored (knob combinations the targets do not respond to). Default is `1e-10`
- `reuse_jacobian`: If `true` (default), the Jacobian (with its singular value decomposition)
    is kept for the next steps while they do about as well as it predicts (with
    `:lm`, `reuse_jac` of `BatchSolve.levenberg_marquardt!`). If `false`, it is
    computed after every step. Every step counts as an iteration, so with `true` a match may
    take more iterations, but fewer Jacobians. `match!(prob)` and `match!(res)` also start from
    the last Jacobian of the same problem (e.g. when correcting the orbit after every step of a
    slow change of the lattice)
- `final_jacobian`: If `true` (default), only a newly computed Jacobian ends the match with "no
    further improvement possible": the result is a minimum of the sum of squares. If `false`, a
    kept Jacobian may end it too, which saves the last Jacobian; the result is
    then the minimum according to that Jacobian, off from the true one by about the change of
    the Jacobian since it was computed

Returns a [`MatchResult`](@ref). `match!(res)` continues the match from the current lattice,
with the keyword arguments of the match that returned `res` (except `verbose`) unless given.
"""
function match!(prob::MatchProblem; maxiter::Integer=50, verbose::Bool=false,
                solver::Symbol=:gn, rcond::Real=1e-10, reuse_jacobian::Bool=true,
                final_jacobian::Bool=true)
  solver = get((gn=:gauss_newton, lm=:levenberg_marquardt), solver, solver)
  settings = (; solver, maxiter, rcond, reuse_jacobian, final_jacobian)
  if solver == :levenberg_marquardt
    return _match_levenberg_marquardt!(prob, maxiter, verbose, reuse_jacobian, final_jacobian,
                                       settings)
  elseif solver != :gauss_newton
    error("Unknown solver $(repr(solver)): use :gn (:gauss_newton) or :lm (:levenberg_marquardt)")
  end
  t_start = time()
  knobs = prob.knobs
  lower, upper = prob.lower, prob.upper
  maxstep = Float64[k.step for k in knobs]
  nt = length(prob.targets)
  x0 = prob.x
  all(lower .<= x0 .<= upper) || error("A knob starts outside of its bounds")
  x = copy(x0)
  # (with reuse_jacobian, start with the Jacobian of the last match! of this problem, if any)
  cached = reuse_jacobian ? getfield(prob, :jacobian)[] : nothing
  vals, J = try
    _evaluate(prob.exprs, knobs, isnothing(cached))
  catch err
    err isa InterruptException && rethrow()
    error("match!: the targets cannot be computed at the starting values of the knobs (",
          sprint(showerror, err), "). Start from a lattice that has a solution.")
  end
  evaluations = 1
  jacobians = isnothing(cached) ? 1 : 0
  met(v) = all(abs(v[i] - clamp(v[i], t.lower, t.upper)) <= t.tol
               for (i, t) in enumerate(prob.targets))
  raw = copy(vals)
  r, J = _residuals!(prob, vals, J)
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
  # fresh one ends the match (except as allowed by final_jacobian=false)
  fresh = isnothing(cached)
  needjac = false
  local F # the singular value decomposition of J[:, Ffree], kept with J
  Fjac, Ffree = nothing, Int[]
  verbose && println("match!: iteration 0, sum of squared residuals ", f)
  while true
    if nt > 0 && met(raw) && isempty(prob.minimize)
      status = "all targets met"
      break
    elseif iterations == maxiter
      break
    end
    if needjac
      vals, J = _evaluate(prob.exprs, knobs, true)
      evaluations += 1
      jacobians += 1
      raw = copy(vals)
      r, J = _residuals!(prob, vals, J)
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
        vt, Jt = _evaluate(prob.exprs, knobs, trial == 1 && !reuse_jacobian)
        evaluations += 1
        isnothing(Jt) || (jacobians += 1)
        rawt = copy(vt)
        rt, Jt = _residuals!(prob, vt, Jt)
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
      vt, Jt = _evaluate(prob.exprs, knobs, true)
      evaluations += 1
      jacobians += 1
      rawt = copy(vt)
      rt, Jt = _residuals!(prob, vt, Jt)
    end
    small = f - ft <= 1e-13*f
    x, r, J, raw, f = xt, rt, Jt, rawt, ft
    iterations += 1
    push!(history, f)
    verbose && println("match!: iteration ", iterations, ", sum of squared residuals ", f,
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
  return MatchResult(prob, converged, status, iterations, evaluations, jacobians,
                     time() - t_start, x0, x, raw, history, settings)
end

# match! with the Levenberg-Marquardt method of BatchSolve. The residuals and their Jacobian come
# from one evaluation, so the Jacobian is taken at the trial points (trial_jac), unless it is
# reused (reuse_jac: only the residuals at the trial points; the last Jacobian of the problem is
# the first one, as a kept one); an evaluation that fails (e.g. an unstable lattice) is a
# non-finite residual, which rejects the step
function _match_levenberg_marquardt!(prob::MatchProblem, maxiter, verbose, reuse_jacobian,
                                     final_jacobian, settings)
  t_start = time()
  knobs = prob.knobs
  x0 = prob.x
  lower, upper = prob.lower, prob.upper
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
      vals, Jx = _evaluate(prob.exprs, knobs, !isnothing(J))
      push!(seen_x, copy(x))
      push!(seen_vals, copy(vals))
      length(seen_x) > 4 && (popfirst!(seen_x); popfirst!(seen_vals))
      _residuals!(prob, vals, Jx)
      y .= vals
      isnothing(J) || (J .= Jx)
      cost = sum(abs2, vals)
      (isempty(history) || cost < history[end]) && push!(history, cost)
    catch err
      err isa InterruptException && (setknobs!(prob, x0); rethrow())
      if evaluations[] == 1
        setknobs!(prob, x0)
        error("match!: the targets cannot be computed at the starting values of the knobs (",
              sprint(showerror, err), "). Start from a lattice that has a solution.")
      end
      y .= NaN
      isnothing(J) || (J .= NaN)
    end
    return nothing
  end
  y = zeros(length(prob.exprs))
  jac = zeros(length(prob.exprs), length(knobs))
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
  x = sol.u
  setknobs!(prob, x)
  k = findlast(==(x), seen_x)
  raw = isnothing(k) ? _evaluate(prob.exprs, knobs, false)[1] : seen_vals[k]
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
  return MatchResult(prob, converged, status, sol.iters, evaluations[], jacobians[],
                     time() - t_start, x0, x, raw, history, settings)
end

function match!(; vary, targets=Target[], minimize=LatticeExpr[], minimize_weight=1,
                kwargs...)
  return match!(MatchProblem(; vary, targets, minimize, minimize_weight); kwargs...)
end
function match!(bl::Beamline; vary, targets=Target[], minimize=LatticeExpr[],
                minimize_weight=1, twiss=(;), kwargs...)
  # (`twiss` may also be a Dict, e.g. from Python, whose keys are strings)
  tw = TwissExpr(bl; (Symbol(k) => v for (k, v) in pairs(twiss))...)
  targets isa Function && (targets = targets(tw))
  minimize isa Function && (minimize = minimize(tw))
  return match!(MatchProblem(; vary, targets, minimize, minimize_weight); kwargs...)
end
match!(targets::Function, bl::Beamline; kwargs...) = match!(bl; targets, kwargs...)
match!(res::MatchResult; kwargs...) = match!(res.problem; merge(res.settings, values(kwargs))...)
