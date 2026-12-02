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

(optimize.setup)=
# Targets, Knobs and Solvers

```{code-cell} julia
:tags: [remove-cell]
ENV["COLUMNS"] = 100
ENV["LINES"] = 30
```

This page describes the parts of an optimization in detail: the targets, the quantities to
minimize, the knobs, and the solvers. The examples use the FODO cell of
[Matching and Optimization](optimize.md) and its lazy twiss:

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
tw = lazy_twiss(fodo)
```

## Targets

Besides `==`, a target can be an inequality:

```julia
tw.beta1[qd] <= 30
tw.beta1["q*"] <= 30            # at each of these elements
maximum(tw.beta1[:]) <= 100     # everywhere
```

An inequality only acts while it is violated. A target counts as met when it is within its
tolerance, which is `1e-8` unless you set it with `Target`. A `weight` makes a target count more
or less than the others while they cannot all be met:

```julia
Target(tw.q1, 0.25; tol=1e-6)
Target(tw.beta1[qd]; lower=5, upper=30, weight=0.1)
```

There may be fewer, as many, or more targets than knobs. With more knobs than needed, many
solutions exist, and the default solver returns one near the starting point: each step is the
smallest change of the knobs that meets the targets to first order. With more targets than can be
met, it returns the closest it can get (in the least-squares sense) and reports the match as not
converged.

## Objectives

`minimize` is for quantities that should just be as small as possible. The solvers `GN` and `LM`
(see [Solvers](#optimize.solvers)) make a sum of squares as small as possible, written
`sum(abs2, exprs)`. For example,
we can minimize the driving terms of a ring with four sextupoles while also requiring that the
chromaticities are +1 (using `reim`, which returns a tuple of the real and imaginary parts, and
splatting those values with `...` into the vector):

```julia
twc = lazy_twiss(ring; rf_on=false)
optimize!(vary = [@knob(s1.Kn2), @knob(s2.Kn2), @knob(s3.Kn2), @knob(s4.Kn2)],
          targets = [Target(twc.dq1, 1; weight=100, tol=1e-4),
                     Target(twc.dq2, 1; weight=100, tol=1e-4)],
          minimize = sum(abs2, [reim(twc.h3000[1])..., reim(twc.h2100[1])...,
                                reim(twc.h1020[1])...]))
```

The sum of the squares of the expressions in `minimize` and of the distances from the targets
(each times its weight) is made as small as possible. If they cannot all vanish, the result
balances them, so give targets that must hold a larger weight, as here. A positive factor, as in
`10*sum(abs2, exprs)`, weighs all the expressions together.

`minimize` can also be a vector of expressions, each an objective of its own, for solvers that
take several: `CMAES` (see [Several Objectives](#optimize.dynamicaperture.objectives)) and other
optimizers (see [Using Other Optimizers](optimize-external.md)). `GN` and `LM` take only one sum of
squares, and give an error otherwise.

(optimize.knobs)=
## Knobs

A knob is any parameter that can be set with `object.parameter = value`:

```julia
@knob qf.Kn1                           # an element parameter
@knob qf.Kn1 lower=0 upper=0.6         # with bounds
@knob d.L                              # also lengths
@knob ring.context.kqf                 # a variable used by deferred expressions
@knob ring.context.coilstrengths       # a vector variable: one knob per entry
@knob ring.context.coilstrengths[2]    # one entry of it
```

`@knob qf.Kn1` is the same as `Knob(qf, :Kn1)`. Setting a parameter of an element changes it
everywhere the element is placed (see [Defining a Beamline](beamline.md)), so `@knob(qf.Kn1)`
varies all `qf`s together. To vary several different elements together, or to build any other
knob, use a [deferred expression](defexpr.md) and vary the variable it depends on:

```{code-cell} julia
:tags: [remove-cell]
kqf, kqd = qf.Kn1, qd.Kn1
```

```{code-cell} julia
qf.Kn1 = DefExpr(c -> c.kq)
qd.Kn1 = DefExpr(c -> -c.kq)
fodo.context.kq = 0.38

res = optimize!(vary = [@knob(fodo.context.kq)], targets = [tw.q1 == 0.25])
```

```{code-cell} julia
:tags: [remove-cell]
qf.Kn1 = kqf
qd.Kn1 = kqd
```

A variable can also be a vector, e.g. the strengths of many correctors, each set by a deferred
expression such as `DefExpr(c -> c.coilstrengths[3])`. `@knob(ring.context.coilstrengths)` then
varies every entry. The result lists them as `coilstrengths[1]`, `coilstrengths[2]`, and so on,
as many as fit in the terminal. `print(res)` shows all of them.

`step` limits how much a knob may change in one iteration of `GN` or `LM`
(`@knob qf.Kn1 step=0.01`). A knob is also an expression, so it can appear in targets:
`@knob(qf.Kn1) + @knob(qd.Kn1) <= 0.05`.

A knob whose effect repeats, such as the phase advance of a [phase trombone](def-tools.md) in
units of 2π, is `periodic`. Its value is wrapped into `[lower, upper)`, and the solvers move it
across a bound instead of stopping there:

```julia
@knob ring.context.dphi1 lower=-0.5 upper=0.5 periodic=true
```

(optimize.solvers)=
## Solvers

`optimize!` takes Gauss-Newton steps (`solver = GN()`, the default), which find a nearby
solution. With `solver = LM()` it uses the Levenberg-Marquardt method of
[BatchSolve](https://mattsignorelli.github.io/BatchSolve.jl/dev/guide/) instead. Like every such
method, it can stop at a point that small changes cannot improve, even though a solution exists
elsewhere. A better starting point, bounds on the knobs, or a search of the whole range of the
knobs with `CMAES` (below) then help.

Computing the Jacobian costs more than computing the values alone, for many knobs many times
more. Both methods therefore keep the Jacobian for the next steps as long as each step does about
as well as it predicts, and compute it anew where a step does clearly worse.
`GN(reuse_jacobian = false)` (or `LM(reuse_jacobian = false)`) computes it after every
step.

The settings of a solver are given with it, as here, and are listed below. The largest number of
iterations is a keyword argument of `optimize!`, `maxiter` (50 by default).

Optimizing the same problem again with `optimize!(res)`, for an earlier result `res`, starts
from the last Jacobian of the problem, as in the [orbit correction](#optimize.orbit) with the
sextupoles turned on in steps.

`solver = CMAES()` is an evolution strategy. It needs no derivatives, and searches the whole range
between the bounds of the knobs, which every knob must have. It takes any targets and objectives:
targets are constraints, and several objectives are minimized together. It computes many settings
of the knobs at once and needs many more evaluations than `GN`, so it is meant for quantities
without derivatives, such as the dynamic aperture, and for problems with many local minima. Its
iterations are generations, each a set of settings of the knobs.
[Dynamic Aperture Optimization](optimize-dynamic-aperture.md) shows it at work.

```{docstring} Target
```

```{docstring} Knob
```

```{docstring} GN
```

```{docstring} LM
```

```{docstring} CMAES
```

```{docstring} pareto_front
```
