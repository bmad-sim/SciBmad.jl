---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
kernelspec:
  display_name: Julia
  language: julia
  name: julia
---

(optimize.external)=
# Using Other Optimizers

```{code-cell} julia
:tags: [remove-cell]
ENV["COLUMNS"] = 100
ENV["LINES"] = 30
```

The solvers of `optimize!` find a nearby solution (see [Solvers](#optimize.solvers)). For a global
search, or any other method, an optimization problem can be given to the optimization packages of
Julia. The examples use the FODO cell of [Matching and Optimization](optimize.md) and its
`TwissExpr`:

```{code-cell} julia
using SciBmad

@elements begin
  qf = Quadrupole(Kn1=0.36, L=0.5)
  sf = Sextupole(Kn2=1.2, L=0.2)
  d = Drift(L=0.2)
  b = SBend(L=6.5, angle=pi/132)
  qd = Quadrupole(Kn1=-0.36, L=0.5)
  sd = Sextupole(Kn2=-1.2, L=0.2)
end

fodo = Beamline([qf, sf, d, b, d, qd, sd, d, b, d],
        species_ref=Species("electron"), pc_ref=18e9)
tw = TwissExpr(fodo)
```

For other optimizers, `SciBmad.OptimizeProblem` provides what the optimization packages of Julia
ask for. It and its functions are not exported: write them with `SciBmad.`.

```{code-cell} julia
prob = SciBmad.OptimizeProblem(vary    = [@knob(qf.Kn1, lower=0.2, upper=0.6),
                                          @knob(qd.Kn1, lower=-0.6, upper=-0.2)],
                               targets = [tw.q1 == 0.25, tw.q2 == 0.25])
```

- `prob.x`, `prob.lower`, `prob.upper`: the current values and the bounds of the knobs
- `SciBmad.residuals(prob, x)`: the vector of the distances from the targets (each times its
  weight), at the knob values `x`, followed by the expressions of the sum of squares to minimize,
  if any
- `SciBmad.residuals_and_jacobian(prob, x)`: these and their exact derivatives with respect to the
  knobs
- `SciBmad.penalty(prob, x)`: one number, the sum of their squares. It is `Inf` where the lattice
  has no solution, for example where it is unstable
- `value(prob, x)`: the values `f` of the quantities to minimize (one per entry of `minimize`), and
  for each target `g`, its weight times (its distance from its goal minus its tolerance). A target
  is met where `g <= 0`, the form that optimizers with constraints take. Where the lattice has no
  solution, `f` and `g` are `Inf`
- `setknobs!(prob, x)`: sets the knobs

The residuals and the penalty need a problem that the solvers of `optimize!` can solve: targets,
and at most one sum of squares to minimize. These functions set the knobs to `x`, so the lattice is
left at the last `x` an optimizer tried. Finish with `setknobs!` at the solution, as below.

For example, with `NewtonRaphson` of
[`NonlinearSolve`](https://docs.sciml.ai/NonlinearSolve/stable/):

```{code-cell} julia
using NonlinearSolve

f = NonlinearFunction((x, p) -> SciBmad.residuals(prob, x);
                      jac = (x, p) -> SciBmad.residuals_and_jacobian(prob, x)[2])
sol = solve(NonlinearProblem(f, prob.x), NewtonRaphson())
setknobs!(prob, sol.u)
twiss(fodo, at=[])
```

With the gradient-based `LBFGS` of [`Optim`](https://github.com/JuliaNLSolvers/Optim.jl):

```julia
import Optim

function g!(G, x) # gradient of the penalty
  r, J = SciBmad.residuals_and_jacobian(prob, x)
  G .= 2 .* (J'*r)
end
res = Optim.optimize(x -> SciBmad.penalty(prob, x), g!, prob.x, Optim.LBFGS())
setknobs!(prob, Optim.minimizer(res))
```

And with a genetic algorithm that needs no derivatives, here differential evolution of
[`Metaheuristics`](https://github.com/jmejia8/Metaheuristics.jl), within the bounds of the knobs:

```julia
import Metaheuristics

bounds = [prob.lower prob.upper]'
res = Metaheuristics.optimize(x -> SciBmad.penalty(prob, x), bounds, Metaheuristics.DE())
setknobs!(prob, Metaheuristics.minimizer(res))
```

Such a global search can be finished with `optimize!(prob)`, which then starts from its result.

## How It Works

The knobs are made parameters of the truncated power series that `twiss` computes with (see
[Parametric Normal Form](parametric-nf.md)), with the truncation orders that the quantities and
their derivatives need. One `twiss` calculation per `TwissExpr` then gives the values and all
derivatives, and the lattice is restored afterwards. While this runs, the lattice holds these
parameters, so `optimize!`, `value` and `value_and_jacobian` must not be used from several threads
at once on the same lattice.

Making a parameter a knob sets it, as `qf.Kn1 = 0.38` does. If the parameter was set to a deferred
expression, that dependence is then broken, also by `value` and `value_and_jacobian`. To keep it,
vary the variable the expression depends on. Deferred expressions and contexts that knobs act
through must not be restricted to a number type such as `DefExpr{Float64}` or
`Context{Float64}`.

```{docstring} SciBmad.OptimizeProblem
```

```{docstring} SciBmad.residuals
```

```{docstring} SciBmad.residuals_and_jacobian
```

```{docstring} SciBmad.penalty
```
