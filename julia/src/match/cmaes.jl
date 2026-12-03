# CMA-ES, the covariance matrix adaptation evolution strategy (N. Hansen, "The CMA Evolution
# Strategy: A Tutorial", arXiv:1604.00772), in the knobs scaled to [0, 1] over their bounds. The
# arithmetic is that of the prototype of the ESR optimization (`cmaes` of da-tools.jl), checked
# bitwise against it

# The constants of a run with n knobs and lambda candidates per generation
function _cma_constants(n, lambda)
  mu = lambda ÷ 2
  w = log(mu + 1/2) .- log.(1:mu)
  w ./= sum(w)
  mueff = 1/sum(abs2, w)
  cc = (4 + mueff/n)/(n + 4 + 2*mueff/n)
  cs = (mueff + 2)/(n + mueff + 5)
  c1 = 2/((n + 1.3)^2 + mueff)
  cmu = min(1 - c1, 2*(mueff - 2 + 1/mueff)/((n + 2)^2 + mueff))
  damps = 1 + 2*max(0, sqrt((mueff - 1)/(n + 1)) - 1) + cs
  chin = sqrt(n)*(1 - 1/(4*n) + 1/(21*n^2))
  return (; mu, w, mueff, cc, cs, c1, cmu, damps, chin)
end

# The state of one run: the number of candidates per generation, the generations done, the mean,
# the step size, the covariance matrix, the evolution paths, and the best candidate seen with its
# value (of any type that sorts; `worst` before the first generation)
mutable struct _CMARun{K}
  lambda::Int
  iter::Int
  m::Vector{Float64}
  sigma::Float64
  C::Matrix{Float64}
  ps::Vector{Float64}
  pc::Vector{Float64}
  xbest::Vector{Float64}
  fbest::K
end
function _CMARun(m, sigma, lambda, worst)
  n = length(m)
  return _CMARun(Int(lambda), 0, float.(collect(m)), float(sigma), Matrix(1.0I, n, n), zeros(n),
                 zeros(n), float.(collect(m)), worst)
end

# The candidates of the next generation of run r (the columns of m + sigma*Y) and the
# decomposition C = B*D^2*B' with the steps Y = B*D*z (z standard normal, drawn from rng)
function _cma_ask(r::_CMARun, rng::AbstractRNG)
  E = eigen(Symmetric(r.C))
  D = sqrt.(max.(E.values, 0))
  Y = E.vectors*(D .* randn(rng, length(r.m), r.lambda))
  return r.m .+ r.sigma .* Y, (E.vectors, D, Y)
end

# Updates run r with the values f of its candidates X (columns), from _cma_ask with (B, D, Y).
# Only the order of the values is used
function _cma_tell!(r::_CMARun, X, (B, D, Y), f)
  n = length(r.m)
  (; mu, w, mueff, cc, cs, c1, cmu, damps, chin) = _cma_constants(n, r.lambda)
  order = sortperm(f)
  r.iter += 1
  if f[order[1]] < r.fbest
    r.xbest, r.fbest = X[:, order[1]], f[order[1]]
  end
  Ymu = Y[:, order[1:mu]]
  yw = Ymu*w
  r.m = r.m .+ r.sigma .* yw
  r.ps = (1 - cs) .* r.ps .+ sqrt(cs*(2 - cs)*mueff) .* (B*((B'*yw) ./ max.(D, 1e-300)))
  hsig = norm(r.ps)/sqrt(1 - (1 - cs)^(2*r.iter))/chin < 1.4 + 2/(n + 1)
  r.pc = (1 - cc) .* r.pc .+ hsig*sqrt(cc*(2 - cc)*mueff) .* yw
  r.C = (1 - c1 - cmu + (1 - hsig)*c1*cc*(2 - cc)) .* r.C .+ c1 .* (r.pc*r.pc') .+
        cmu .* (Ymu*Diagonal(w)*Ymu')
  r.sigma *= exp((cs/damps)*(norm(r.ps)/chin - 1))
  return r
end

"""
    CMAES(; lambda=nothing, sigma=0.3, repeats=1, weights=nothing, reference=nothing,
          rng=Random.default_rng(), archive=:all, restarts=:ipop, repair=true, fidelity=[],
          ftol=nothing)

The covariance matrix adaptation evolution strategy (CMA-ES, N. Hansen, "The CMA Evolution
Strategy: A Tutorial", arXiv:1604.00772) as a solver of [`optimize!`](@ref). It needs no
derivatives, so it works with any expression (e.g. of a [`lazy_dynamic_aperture`](@ref)), and
with many candidates at once: each generation, the candidates of all runs are computed with one
`value(prob, X)` (see [`SciBmad.OptimizeProblem`](@ref)), e.g. tracked as one bunch.

Every knob needs finite bounds: the search is in the knobs scaled to [0, 1] over their bounds. A
candidate outside the bounds is computed at the closest point inside them (a periodic knob
wrapped), and its value is increased by a penalty in the squared distance to that point, scaled
so that a distance of one standard deviation of the candidates costs twice the interquartile
range of the values of the run's candidates in that generation (separately for the feasible ones
and the others).

Targets are constraints: a candidate is feasible if it meets all of them. Feasible candidates
rank before the others, which rank by their mean violation (the mean of the positive `g` of
`value(prob, x)`, so the `weight` of a target is the scale of its violation). Feasible candidates
rank by the largest weighted objective, `max(w[i]*(f[i] - z[i]))` (`w` the `weights`, `z` the
`reference`), whose minimum is a point of the Pareto front of the objectives where they are in
the proportions of 1/`w` relative to `z`. With one objective this is the objective itself.

A target that is a linear function of the knobs (an expression of knobs and `lazy(f)` alone, e.g.
the strength of a sextupole that follows several knobs, `lazy(() -> sf.Kn2) <= 7`) is met by
every candidate that is computed: like the bounds, a candidate is moved to the closest point
(in the knobs scaled to [0, 1]) where these targets and the bounds hold, with the same penalty.
This is checked with exact derivatives at three points. A target that depends on a periodic knob
stays an ordinary constraint.

- `lambda`: candidates per run and generation. Default is `4 + floor(3*log(n))` for `n` knobs
- `sigma`: initial step size, as a fraction of the bounds. Default is 0.3
- `repeats`: independent runs per weight vector, each from its own random mean. Runs that find
  the same best value with the same knobs are evidence that it is the best one can get
- `weights`: one weight per objective, or a vector of such vectors (or a matrix with one in each
  row) for runs aiming at several points of the Pareto front (each with `repeats` runs). Default
  is 1 for each
- `reference`: the point `z`. Default is 0 for each objective
- `rng`: the random number generator (a copy of it is used, and kept in the result so that
  `optimize!(res)` continues exactly as an uninterrupted optimization)
- `archive`: which candidates the result keeps, `:all`, `:feasible` or `:none`
- `repair`: if `true` (default), a candidate that does not meet a linear target (see above) is
  computed at the closest point that does, with the same penalty as for the bounds
- `fidelity`: cheaper settings of the sources to start with, e.g. `[(n_turns=100,),
  (n_turns=300,)]`: each level is the keyword arguments that replace those of every source that
  takes them (see `value(prob, X; fidelity)`). A run moves to the next level when the best value
  it found at its level has improved by less than `ftol` over the last `10 + 30n/λ` generations
  and the median candidate of its generation meets all targets. Its candidates of that
  generation are then also computed at the new level: they start its best value there (values of
  different levels are not compared). So are up to 16 of its earlier candidates (the best of a
  generation, among those that meet all targets, spread over their range of values), and the
  rank correlation of their values at both levels is in `res.state.switches` (a warning if it is
  below 0.5: the cheaper level is then a poor guide; `NaN` if their values span less than 4
  `ftol`, too little to tell)
- `ftol`: with `fidelity`, the change of each objective that counts as an improvement. Default is
  the resolution of the quantity (for a quantity of a [`lazy_dynamic_aperture`](@ref), its
  negative, or a minimum or maximum of them: the step of its grid), otherwise it must be given
- `restarts`: what a run does when it has converged or stagnates (N. Hansen, "Benchmarking a
  BI-Population CMA-ES on the BBOB-2009 Function Testbed", GECCO 2009: its step size has
  become negligible, its covariance matrix degenerate, or the median of its recent best and
  median values is not better than of earlier ones, over at least 120 + 30n/λ generations): start
  again from a new random mean with twice as many candidates (`:ipop`, the default), with as many
  (`:same`), or go on (`:none`). A run keeps its best candidate

The result `res.x` is the best candidate of the runs of the first weight vector (of those at the
highest fidelity level; the lattice is left there; `res.converged` if it meets all targets), and
[`pareto_front`](@ref)`(res)` the candidates of the archive that no other feasible candidate beats
in every objective. `res.history` is the best value so far of those runs (the largest weighted
objective while feasible, else the mean violation) after each generation, and `res.runs` the
statistics of each run (best value, its knobs, step size, feasible candidates of the last
generation, candidates per generation, restarts, fidelity level, and the distance of its best knobs,
scaled to [0, 1], from those of the best run of its weight vector).
"""
struct CMAES
  lambda::Union{Nothing,Int}
  sigma::Float64
  repeats::Int
  weights::Union{Nothing,Vector{Vector{Float64}}}
  reference::Union{Nothing,Vector{Float64}}
  rng::AbstractRNG
  archive::Symbol
  restarts::Symbol
  repair::Bool
  fidelity::Vector{NamedTuple}
  ftol::Union{Nothing,Vector{Float64}}
end
function CMAES(; lambda=nothing, sigma::Real=0.3, repeats::Integer=1, weights=nothing,
               reference=nothing, rng::AbstractRNG=Random.default_rng(), archive::Symbol=:all,
               restarts::Symbol=:ipop, repair::Bool=true, fidelity=NamedTuple[],
               ftol=nothing)
  isnothing(lambda) || lambda >= 2 || error("CMAES: lambda must be at least 2")
  sigma > 0 || error("CMAES: sigma must be positive")
  repeats >= 1 || error("CMAES: repeats must be at least 1")
  archive in (:all, :feasible, :none) || error("CMAES: archive must be :all, :feasible or :none")
  restarts in (:ipop, :same, :none) || error("CMAES: restarts must be :ipop, :same or :none")
  ws = isnothing(weights) ? nothing :
       weights isa AbstractMatrix ? [Float64.(w) for w in eachrow(weights)] :
       first(weights) isa AbstractVector ? [Float64.(w) for w in weights] : [Float64.(weights)]
  isnothing(ws) || all(w -> all(>(0), w), ws) || error("CMAES: weights must be positive")
  ref = isnothing(reference) ? nothing : Float64.(reference)
  fid = NamedTuple[_fidelity_level(f) for f in fidelity]
  tol = isnothing(ftol) ? nothing : ftol isa Real ? [Float64(ftol)] : Float64.(ftol)
  return CMAES(isnothing(lambda) ? nothing : Int(lambda), sigma, repeats, ws, ref, rng, archive,
               restarts, repair, fid, tol)
end

_solver_name(::CMAES) = "CMA-ES"

# The value of a candidate for the ranking: (infeasible, mean violation or the largest weighted
# objective, plus the penalty for the distance to the bounds)
const _CMAKey = Tuple{Bool,Float64}

# The state of CMAES (copied into each result, from which optimize!(res) continues)
mutable struct _CMAState
  runs::Vector{_CMARun{_CMAKey}}
  group::Vector{Int}                # the weight vector of each run
  bestvals::Vector{Vector{Float64}} # the target and objective values of the best of each run
  nfeasible::Vector{Int}            # feasible candidates of each run in the last generation
  hbest::Vector{Vector{_CMAKey}}    # the best and the median value of each generation of each
  hmedian::Vector{Vector{_CMAKey}}  # run since its start
  restarts::Vector{Int}
  level::Vector{Int}                # the fidelity level of each run
  htol::Vector{Vector{Float64}}     # the ftol of the objective that sets the best value of each
                                    # generation (hbest)
  hpoints::Vector{Vector{Tuple{Vector{Float64},_CMAKey}}} # the best candidate inside the bounds
                                    # of each generation of each run at its level, and its value
  switches::Vector{Any}             # (run, generation, level, correlation) of each move up
  lin::Any                          # the linear targets that are repaired (_cma_linear)
  rng::AbstractRNG
  generation::Int
  archive::NamedTuple
end

# The largest weighted objective of the objective values f
function _chebyshev(f, w, z)
  isempty(f) && return 0.0
  s = maximum(w[i]*(f[i] - z[i]) for i in eachindex(f))
  return isnan(s) ? Inf : s
end

# The interquartile range of the finite values v (0 for fewer than two)
function _iqr(v)
  u = filter(isfinite, v)
  length(u) < 2 && return 0.0
  q = Statistics.quantile(u, (0.25, 0.75))
  return q[2] - q[1]
end

# A key as text: the largest weighted objective, or the mean violation
_keystring(k::_CMAKey) = (k[1] ? "violation " : "") * _num(k[2])

# Why run r (with the best and median value of each of its generations, hbest and hmedian) should
# stop, or nothing (N. Hansen, "Benchmarking a BI-Population CMA-ES on the BBOB-2009 Function
# Testbed", GECCO 2009): it has converged (TolX: every component of sigma*pc and of
# sigma*sqrt(diag(C)) below 1e-12 of the initial step size sigma0), its covariance matrix is
# degenerate (condition number above 1e14), or it stagnates: over the last 20% of its
# generations, but at least 120 + 30n/lambda (and at most 20000), the median of the most recent
# 30% of the best values and of the median values is not better than that of the oldest 30%
function _cma_stop(r::_CMARun, hbest, hmedian, sigma0)
  n = length(r.m)
  r.sigma*max(maximum(abs, r.pc), sqrt(maximum(diag(r.C)))) < 1e-12*sigma0 &&
    return "converged"
  E = eigvals(Symmetric(r.C))
  E[end] > 1e14*E[1] && return "degenerate covariance matrix"
  wmin = ceil(Int, 120 + 30*n/r.lambda)
  length(hbest) < wmin && return nothing
  w = min(20000, max(wmin, ceil(Int, 0.2*length(hbest))))
  k = ceil(Int, 0.3*w)
  med(h) = sort(h)[(length(h) + 1) ÷ 2]
  stale(h) = med(h[end-k+1:end]) >= med(h[end-w+1:end-w+k])
  return stale(hbest) && stale(hmedian) ? "stagnation" : nothing
end

# Whether the expression e is a function of the knobs and lazy getters alone (cheap to compute)
_cma_cheap(e) = e isa Union{Knob,_Getter,Real} || (e isa _Call && all(_cma_cheap, e.args))

# The targets of prob that are linear in the knobs, as lo <= s + A*u <= hi in the knobs u scaled to
# [0, 1] over their bounds (targets: their indexes), or nothing if there are none. A target is
# linear if its expression is cheap (_cma_cheap), and its exact Jacobian at the current knobs and at
# two random points within the bounds is the same and predicts its values there (to 1e-10). A
# target that depends on a periodic knob is not taken (projecting onto it is not a convex step)
function _cma_linear(prob)
  idx = [i for (i, t) in enumerate(prob.targets) if _cma_cheap(t.expr)]
  isempty(idx) && return nothing
  knobs = prob.knobs
  n = length(knobs)
  x0, lower, upper = prob.x, prob.lower, prob.upper
  w = upper .- lower
  exprs = Any[prob.targets[i].expr for i in idx]
  rng = Random.Xoshiro(0)
  points = [x0, lower .+ rand(rng, n) .* w, lower .+ rand(rng, n) .* w]
  lin = trues(length(idx))
  v0, J0 = zeros(length(idx)), zeros(length(idx), n)
  try
    for (k, x) in enumerate(points)
      setknobs!(knobs, x)
      v, J = _evaluate(exprs, knobs, true)
      if k == 1
        v0, J0 = v, J
        continue
      end
      for i in eachindex(idx)
        a = view(J0, i, :)
        scale = maximum(abs, a)
        lin[i] &= maximum(abs, view(J, i, :) .- a) <= 1e-10*scale &&
                  abs(v[i] - v0[i] - dot(a, x .- x0)) <= 1e-10*(abs(v0[i]) + scale*maximum(w))
      end
    end
  catch err
    err isa InterruptException && rethrow()
    lin .= false # (some cannot be computed or differentiated)
  finally
    setknobs!(knobs, x0)
  end
  keep = [i for i in eachindex(idx) if lin[i] && any(!=(0), view(J0, i, :)) &&
          !any(knobs[k].periodic && J0[i, k] != 0 for k in 1:n)]
  isempty(keep) && return nothing
  ts = prob.targets[idx[keep]]
  return (targets=idx[keep], A=J0[keep, :] .* permutedims(w),
          s=v0[keep] .+ J0[keep, :]*(lower .- x0), lo=[t.lower for t in ts],
          hi=[t.upper for t in ts])
end

# The point closest to the scaled knobs u that is within the bounds and meets the linear targets
# lin (_cma_linear), with the periodic knobs wrapped: Dykstra's alternating projections onto the
# box [0, 1] of the knobs that are not periodic and onto each slab lo <= s + A[i, :]'u <= hi
function _cma_repair(u, periodic, lin)
  x = [periodic[k] ? mod(u[k], 1) : u[k] for k in eachindex(u)]
  met(x) = all(periodic[k] || 0 <= x[k] <= 1 for k in eachindex(x)) &&
           all(lin.lo[i] <= lin.s[i] + dot(view(lin.A, i, :), x) <= lin.hi[i]
               for i in eachindex(lin.s))
  met(x) && return x
  p = [zeros(length(x)) for _ in 0:length(lin.s)]
  for _ in 1:10000
    # (done when neither x nor the corrections p change: x alone can repeat before that)
    change = 0.0
    y = [periodic[k] ? x[k] : clamp(x[k] + p[1][k], 0, 1) for k in eachindex(x)]
    q = x .+ p[1] .- y
    change = max(change, maximum(abs, y .- x), maximum(abs, q .- p[1]))
    p[1], x = q, y
    for i in eachindex(lin.s)
      a = view(lin.A, i, :)
      y = x .+ p[i+1]
      t = lin.s[i] + dot(a, y)
      y = y .- ((t - clamp(t, lin.lo[i], lin.hi[i]))/sum(abs2, a)) .* a
      q = x .+ p[i+1] .- y
      change = max(change, maximum(abs, y .- x), maximum(abs, q .- p[i+1]))
      p[i+1], x = q, y
    end
    change <= 1e-14 && break
  end
  # (within the bounds exactly; the targets to the precision of the projections)
  return [periodic[k] ? x[k] : clamp(x[k], 0, 1) for k in eachindex(x)]
end

# The scaled knobs u into the bounds: clamped, a periodic knob wrapped
_cma_into(u, periodic) = [periodic[k] ? mod(u[k], 1) : clamp(u[k], 0, 1) for k in eachindex(u)]

# The resolution of an objective (its grid step) at the fidelity level fid, or nothing: of a
# leaf of a source that has one, its negative, or a minimum or maximum of such
_resolution(e, fid) = e isa Real ? 0.0 : nothing
function _resolution(e::_Call, fid)
  if e.f === (-) && length(e.args) == 1
    return _resolution(e.args[1], fid)
  elseif e.f === _emin || e.f === _emax
    rs = [_resolution(a, fid) for a in e.args]
    return any(isnothing, rs) ? nothing : maximum(rs)
  end
  return nothing
end

# The ftol of each objective at each fidelity level (one level without fidelity)
function _cma_ftol(prob, solver)
  isempty(solver.fidelity) && return [zeros(length(prob.minimize))]
  return map(solver.fidelity) do fid
    _check_fidelity(Any[(t.expr for t in prob.targets)..., prob.minimize...], fid)
    isnothing(solver.ftol) || return length(solver.ftol) == 1 ?
      fill(solver.ftol[1], length(prob.minimize)) : solver.ftol
    map(prob.minimize) do e
      r = _resolution(e, fid)
      isnothing(r) && error("CMAES: the objective $e has no resolution: give `ftol`")
      return r
    end
  end
end

# Whether a run (with the best and median value of each generation at its level, hbest and hmedian,
# and the ftol of the best, htol) moves to the next fidelity level: over the last W generations
# its best has improved by less than the ftol of the objective that sets it, and the median
# candidate of its last generation is feasible
function _cma_moveup(hbest, hmedian, htol, W)
  length(hbest) > W && !hmedian[end][1] || return false
  i = argmin(hbest)
  b = hbest[i]
  b0 = minimum(view(hbest, 1:length(hbest)-W))
  return !b[1] && !b0[1] && b0[2] - b[2] < htol[i]
end

# The keys (without the penalty) of the candidates with objective values F and target values G,
# for the weights w and reference z, and the ftol of the objective that sets each (ftol)
function _cma_keys(F, G, w, z, ftol)
  nt = size(G, 2)
  keys = Vector{_CMAKey}(undef, size(F, 1))
  tols = zeros(size(F, 1))
  for c in axes(F, 1)
    v = nt == 0 ? 0.0 : sum(max(g, 0.0) for g in view(G, c, :))/nt
    isnan(v) && (v = Inf) # (a target that is NaN is not met)
    keys[c] = (v > 0, v > 0 ? v : _chebyshev(view(F, c, :), w, z))
    if !isempty(w)
      k = argmax([w[i]*(F[c, i] - z[i]) for i in eachindex(w)])
      tols[c] = w[k]*ftol[k]
    end
  end
  return keys, tols
end

# The candidates whose values at two fidelity levels are compared when a run moves up, from the
# best candidate (x, value) of each generation of the run at its level: up to 16 of those that
# meet the targets (the others rank by violations that need not depend on the level), spread over
# their range of values; none if fewer than 3, or if their values span less than 4 tol (their
# ranks would be noise)
function _cma_switch_sample(points, tol)
  pts = sort(unique(p -> p[2], filter(p -> !p[2][1], points)); by=p -> p[2])
  (length(pts) < 3 || pts[end][2][2] - pts[1][2][2] < 4*tol) && return empty(pts)
  return pts[unique(round.(Int, range(1, length(pts), length=min(16, length(pts)))))]
end

# Spearman's rank correlation of the keys a and b (equal keys share their mean rank; NaN if all
# keys of a or of b are equal)
function _rankcor(a, b)
  function ranks(v)
    o = sortperm(v)
    r = zeros(length(v))
    i = 1
    while i <= length(o)
      k = i
      while k < length(o) && v[o[k+1]] == v[o[i]]
        k += 1
      end
      r[o[i:k]] .= (i + k)/2
      i = k + 1
    end
    return r
  end
  return Statistics.cor(ranks(a), ranks(b))
end

function _optimize!(prob::OptimizeProblem, solver::CMAES, maxiter, verbose, callback, from)
  # (from: nothing, or the state to continue from)
  t_start = time()
  knobs = prob.knobs
  n = length(knobs)
  lower, upper = prob.lower, prob.upper
  bad = findfirst(k -> !(isfinite(k.lower) && isfinite(k.upper) && k.lower < k.upper), knobs)
  isnothing(bad) || error("CMAES needs finite bounds lower < upper for every knob " *
                          "($(knobs[bad].name))")
  periodic = Bool[k.periodic for k in knobs]
  nobj = length(prob.minimize)
  nt = length(prob.targets)
  ws = something(solver.weights, [ones(nobj)])
  z = something(solver.reference, zeros(nobj))
  all(w -> length(w) == nobj, ws) && length(z) == nobj ||
    error("CMAES: weights and reference need one entry for each of the $nobj objectives")
  isnothing(solver.ftol) || length(solver.ftol) in (1, nobj) ||
    error("CMAES: ftol needs one entry, or one for each of the $nobj objectives")
  ftol = _cma_ftol(prob, solver)
  levels = isempty(solver.fidelity) ? [nothing] : solver.fidelity
  x0 = prob.x
  if isnothing(from)
    # (the default generator gives a seed, so that the next optimization starts elsewhere)
    rng = solver.rng isa Random.TaskLocalRNG ? Random.Xoshiro(rand(solver.rng, UInt64)) :
                                               copy(solver.rng)
    lambda = something(solver.lambda, 4 + floor(Int, 3*log(n)))
    group = repeat(eachindex(ws), inner=solver.repeats)
    runs = [_CMARun(rand(rng, n), solver.sigma, lambda, (true, Inf)) for _ in group]
    nr = length(group)
    st = _CMAState(runs, group, [fill(NaN, nt + nobj) for _ in group], zeros(Int, nr),
                   [_CMAKey[] for _ in 1:nr], [_CMAKey[] for _ in 1:nr], zeros(Int, nr),
                   ones(Int, nr), [Float64[] for _ in 1:nr],
                   [Tuple{Vector{Float64},_CMAKey}[] for _ in 1:nr], Any[],
                   solver.repair ? _cma_linear(prob) : nothing, rng, 0, _empty_archive(prob))
  else
    a = from.archive
    size(a.x, 2) == n && size(a.g, 2) == nt && size(a.f, 2) == nobj &&
      maximum(from.group) <= length(ws) && maximum(from.level) <= length(levels) ||
      error("CMAES: the state is of another problem or solver (knobs, targets, objectives, " *
            "weights or fidelity levels)")
    st = deepcopy(from)
  end
  if verbose && !isnothing(st.lin)
    println("CMA-ES: candidates are moved to meet the linear targets ",
            join((prob.targets[i].name for i in st.lin.targets), ", "))
  end
  first_runs = findall(==(1), st.group)
  evaluations = 0
  history = Float64[]
  status = "maximum number of iterations"
  for _ in 1:maxiter
    asks = [_cma_ask(r, st.rng) for r in st.runs]
    U = reduce(vcat, [permutedims(a[1]) for a in asks])
    # The candidates into the bounds (and the linear targets), with their squared distance from
    # there
    place(u) = isnothing(st.lin) ? _cma_into(u, periodic) : _cma_repair(u, periodic, st.lin)
    V = reduce(vcat, [permutedims(place(view(U, c, :))) for c in axes(U, 1)])
    d2 = [sum(abs2(U[c, k] - V[c, k]) for k in 1:n if !periodic[k]; init=0.0) for c in axes(U, 1)]
    X = permutedims(lower) .+ V .* permutedims(upper .- lower)
    run = reduce(vcat, [fill(j, size(a[1], 2)) for (j, a) in enumerate(asks)])
    level = st.level[run]
    # One evaluation of all candidates of each fidelity level
    F, G, T = zeros(size(X, 1), nobj), zeros(size(X, 1), nt), zeros(size(X, 1), nt)
    for l in unique(level)
      rows = findall(==(l), level)
      F[rows, :], G[rows, :], T[rows, :] = _value_batch(prob, X[rows, :]; fidelity=levels[l])
    end
    evaluations += size(X, 1)
    st.generation += 1
    feasible = falses(size(X, 1))
    newrows = Tuple{Matrix{Float64},Matrix{Float64},Matrix{Float64},Matrix{Float64},Int,Int}[]
    row = 0
    for (j, (r, (_, BDY))) in enumerate(zip(st.runs, asks))
      rows = row+1:row+r.lambda
      row += r.lambda
      l = st.level[j]
      keys, tols = _cma_keys(view(F, rows, :), view(G, rows, :), ws[st.group[j]], z, ftol[l])
      raw = copy(keys)
      feasible[rows] .= [!k[1] for k in keys]
      inside = [i for i in eachindex(raw) if d2[rows[i]] == 0]
      if !isempty(inside)
        ib = inside[argmin(raw[inside])]
        push!(st.hpoints[j], (X[rows[ib], :], raw[ib]))
      end
      # The penalty, per kind (feasible or not): twice the interquartile range of the values for
      # a distance of one standard deviation of the candidates
      s2 = r.sigma^2*sum(r.C[k, k] for k in 1:n)/n
      for b in (false, true)
        idx = findall(k -> k[1] == b, keys)
        gamma = 2*_iqr([keys[i][2] for i in idx])/s2
        for i in idx
          d2[rows[i]] > 0 && (keys[i] = (b, keys[i][2] + gamma*d2[rows[i]]))
        end
      end
      i = argmin(keys) # (the first smallest, which _cma_tell! takes)
      keys[i] < r.fbest && (st.bestvals[j] = [T[rows[i], :]; F[rows[i], :]])
      st.nfeasible[j] = count(view(feasible, rows))
      if verbose
        med = sort(keys)[(length(keys) + 1) ÷ 2]
        println("CMA-ES generation ", st.generation, ", run ", j, ": best so far ",
                _keystring(min(keys[i], r.fbest)), ", median ", _keystring(med), ", feasible ",
                st.nfeasible[j], " of ", r.lambda, ", σ ", _num(r.sigma),
                length(levels) > 1 ? ", level $l" : "")
      end
      # (the best candidate recorded as computed: within the bounds and the linear targets)
      _cma_tell!(r, permutedims(V[rows, :]), BDY, keys)
      order = sortperm(keys)
      push!(st.hbest[j], keys[order[1]])
      push!(st.htol[j], tols[order[1]])
      push!(st.hmedian[j], keys[order[(length(order) + 1) ÷ 2]])
      # A run that has converged or stagnates starts again from a random mean (with IPOP with
      # twice as many candidates), keeping its best candidate and its level
      why = solver.restarts == :none ? nothing :
                                       _cma_stop(r, st.hbest[j], st.hmedian[j], solver.sigma)
      if !isnothing(why)
        lambda = solver.restarts == :ipop ? 2*r.lambda : r.lambda
        new = _CMARun(rand(st.rng, n), solver.sigma, lambda, r.fbest)
        new.xbest = r.xbest
        st.runs[j] = new
        empty!(st.hbest[j])
        empty!(st.hmedian[j])
        empty!(st.htol[j])
        st.restarts[j] += 1
        verbose && println("CMA-ES generation ", st.generation, ", run ", j, ": ", why,
                           ", restarted with ", lambda, " candidates")
      elseif l < length(levels) &&
             _cma_moveup(st.hbest[j], st.hmedian[j], st.htol[j], 10 + ceil(Int, 30*n/r.lambda))
        # The next fidelity level: this generation's candidates computed there start its best
        Fl, Gl, Tl = _value_batch(prob, X[rows, :]; fidelity=levels[l+1])
        evaluations += length(rows)
        kl, _ = _cma_keys(Fl, Gl, ws[st.group[j]], z, ftol[l+1])
        # The rank correlation of the values at both levels, of earlier candidates of the run
        # (the candidates of this generation differ by about the resolution: their ranks are
        # noise)
        w = ws[st.group[j]]
        pts = _cma_switch_sample(st.hpoints[j], isempty(w) ? 0.0 : maximum(w .* ftol[l]))
        cor = NaN
        if !isempty(pts)
          Fs, Gs, _ = _value_batch(prob, reduce(vcat, [permutedims(p[1]) for p in pts]);
                                   fidelity=levels[l+1])
          evaluations += length(pts)
          ks, _ = _cma_keys(Fs, Gs, ws[st.group[j]], z, ftol[l+1])
          cor = _rankcor([p[2] for p in pts], ks)
        end
        r.fbest, r.xbest = (true, Inf), r.xbest
        if !isempty(inside)
          i = inside[argmin(kl[inside])]
          r.fbest, r.xbest = kl[i], V[rows[i], :]
          st.bestvals[j] = [Tl[i, :]; Fl[i, :]]
        end
        st.level[j] = l + 1
        empty!(st.hbest[j])
        empty!(st.hmedian[j])
        empty!(st.htol[j])
        empty!(st.hpoints[j])
        push!(st.switches, (run=j, generation=st.generation, level=l + 1, correlation=cor))
        push!(newrows, (X[rows, :], Fl, Gl, Tl, j, l + 1))
        verbose && println("CMA-ES generation ", st.generation, ", run ", j, ": to level ", l + 1,
                           " (rank correlation with level ", l, ": ", _num(cor), ")")
        cor < 0.5 && @warn "CMAES: run $j moved to fidelity level $(l + 1) at generation " *
          "$(st.generation); the values of its earlier candidates there have a rank " *
          "correlation of only $(round(cor; digits=2)) with those at level $l, which is then " *
          "a poor guide"
      end
    end
    keep = solver.archive == :all ? trues(size(X, 1)) :
           solver.archive == :feasible ? feasible : falses(size(X, 1))
    a = st.archive
    st.archive = (x=[a.x; X[keep, :]], f=[a.f; F[keep, :]], g=[a.g; G[keep, :]],
                  t=[a.t; T[keep, :]], run=[a.run; run[keep]],
                  generation=[a.generation; fill(st.generation, count(keep))],
                  level=[a.level; level[keep]])
    for (Xl, Fl, Gl, Tl, j, l) in newrows
      keep = solver.archive == :all ? trues(size(Xl, 1)) :
             solver.archive == :feasible ? vec(all(Gl .<= 0; dims=2)) : falses(size(Xl, 1))
      a = st.archive
      st.archive = (x=[a.x; Xl[keep, :]], f=[a.f; Fl[keep, :]], g=[a.g; Gl[keep, :]],
                    t=[a.t; Tl[keep, :]], run=[a.run; fill(j, count(keep))],
                    generation=[a.generation; fill(st.generation, count(keep))],
                    level=[a.level; fill(l, count(keep))])
    end
    top = maximum(st.level[first_runs])
    push!(history, minimum(st.runs[j].fbest for j in first_runs if st.level[j] == top)[2])
    isnothing(callback) ||
      callback(_cma_result(prob, solver, maxiter, st, x0, evaluations, history, t_start, status))
    if nobj == 0 && any(j -> !st.runs[j].fbest[1] && st.level[j] == length(levels), first_runs)
      status = "all targets met"
      break
    end
  end
  res = _cma_result(prob, solver, maxiter, st, x0, evaluations, history, t_start, status)
  setknobs!(prob, res.x)
  return res
end

# The result of CMAES from its state: the best of the runs of each weight vector among those at
# their highest fidelity level
function _cma_result(prob, solver, maxiter, st, x0, evaluations, history, t_start, status)
  knobs = prob.knobs
  periodic = Bool[k.periodic for k in knobs]
  lower, upper = prob.lower, prob.upper
  best = Dict{Int,Int}()
  for g in unique(st.group)
    js = findall(==(g), st.group)
    top = maximum(st.level[js])
    best[g] = argmin(j -> st.runs[j].fbest, [j for j in js if st.level[j] == top])
  end
  runs = Any[]
  for (j, r) in enumerate(st.runs)
    u = _cma_into(r.xbest, periodic)
    # (the distance in the scaled knobs, the shorter way round for a periodic one)
    du = u .- _cma_into(st.runs[best[st.group[j]]].xbest, periodic)
    du = [periodic[k] ? du[k] - round(du[k]) : du[k] for k in eachindex(du)]
    push!(runs, (run=j, weights=st.group[j], best=r.fbest[2], feasible=!r.fbest[1],
                 x=lower .+ u .* (upper .- lower), values=copy(st.bestvals[j]), sigma=r.sigma,
                 nfeasible=st.nfeasible[j], lambda=r.lambda, restarts=st.restarts[j],
                 level=st.level[j], distance=sqrt(sum(abs2, du)/length(du))))
  end
  b = runs[best[1]]
  converged = b.feasible && isfinite(b.best)
  return OptimizeResult(prob, converged, status, length(history), evaluations, 0,
                        time() - t_start, x0, b.x, b.values, copy(history), solver, maxiter,
                        st.archive, runs, deepcopy(st))
end

"""
    pareto_front(res::OptimizeResult)

The candidates of the archive of `res` (see [`CMAES`](@ref)) at its highest fidelity level that
meet all targets and that no other such candidate beats in every objective (is at least as good
in all of them and better in one), sorted by the first objective. Returns `(x, f, index)`: `x[i]`
the knob values (for `setknobs!(res.problem, x[i])`), `f[i, :]` the objective values, `index[i]`
the row of the archive.
"""
function pareto_front(res::OptimizeResult)
  a = res.archive
  top = isempty(a.level) ? 0 : maximum(a.level)
  ok = [a.level[c] == top && all(<=(0), view(a.g, c, :)) && all(isfinite, view(a.f, c, :))
        for c in axes(a.f, 1)]
  cand = findall(ok)
  dominated(i, j) = all(a.f[j, :] .<= a.f[i, :]) && any(a.f[j, :] .< a.f[i, :])
  front = [i for i in cand if !any(j -> dominated(i, j), cand)]
  # (the same objective values more than once: the first)
  front = [i for (k, i) in enumerate(front) if !any(j -> a.f[j, :] == a.f[i, :], front[1:k-1])]
  sort!(front; by=i -> Tuple(a.f[i, :]))
  return (x=[a.x[i, :] for i in front], f=a.f[front, :], index=front)
end
