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

(optimize)=
# Matching and Optimization

```{code-cell} julia
:tags: [remove-cell]
ENV["COLUMNS"] = 100
ENV["LINES"] = 30
```

```{code-cell} python
:tags: [remove-cell]
import numpy as np
import scibmad as sb
sb.options.display_width = 100
sb.options.display_height = 30
```

Matching means varying parameters of a lattice (the "knobs") until quantities such as the tunes, the
beta functions at some point, chromaticities, etc have the values you want. In SciBmad all you need
to do is write down the quantities and their goals, say what knobs should be varied to achieve that
goal, and call {jl}`optimize!`{py}`sb.optimize`.

Most optimizers need the derivatives of the quantities with respect to the knobs. In
non-differentiable codes, these are computed with finite differences, which are approximate and
need one more calculation per knob. Because SciBmad is fully differentiable, the default solver of
{jl}`optimize!`{py}`sb.optimize` gets the *exact* derivatives with respect to all knobs from a
single calculation. For quantities without derivatives, such as the dynamic aperture,
{jl}`optimize!`{py}`sb.optimize` has the solver `CMAES` (see
[Dynamic Aperture Optimization](optimize-dynamic-aperture.md)).

## A First Match

Let's make the phase advance of a FODO cell $90^\circ$ in both planes by varying its two
quadrupoles.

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
```

```{code-cell} python
import numpy as np
import scibmad as sb

with sb.elements():
    qf = sb.Quadrupole(Kn1=0.36, L=0.5)
    sf = sb.Sextupole(Kn2=1.2, L=0.2)
    d = sb.Drift(L=0.2)
    b = sb.SBend(L=6.5, angle=np.pi/132)
    qd = sb.Quadrupole(Kn1=-0.36, L=0.5)
    sd = sb.Sextupole(Kn2=-1.2, L=0.2)

fodo = sb.Beamline([qf, sf, d, b, d, qd, sd, d, b, d],
                   species_ref=sb.Species("electron"), pc_ref=18e9)
```

First we need a way to refer to what `twiss` computes for `fodo`:
{jl}`lazy_twiss`{py}`sb.lazy_twiss` gives exactly that. It is a lazily-evaluated `twiss` call that
can be read in the same way that `twiss` can, however nothing is actually computed until it is
requested. Furthermore, it will automatically infer the `at`, `cols`, `base_cols`,
`as_taylor_series` and `GTPSA_descriptor` keyword arguments to `twiss` based on what you request.
Other than those inputs, `lazy_twiss` accepts all the same arguments as [`twiss`](twiss.md).

```{code-cell} julia
tw = lazy_twiss(fodo)
```

```{code-cell} python
tw = sb.lazy_twiss(fodo)
tw
```

The tunes of the cell are then `tw.q1` and `tw.q2`. A target is written with `==`, and a knob with
{jl}`@knob`{py}`sb.Knob(object, "parameter")`:

```{code-cell} julia
res = optimize!(vary    = [@knob(qf.Kn1), @knob(qd.Kn1)],
                targets = [tw.q1 == 0.25, tw.q2 == 0.25])
```

```{code-cell} python
res = sb.optimize(vary=[sb.Knob(qf, "Kn1"), sb.Knob(qd, "Kn1")],
                  targets=[tw.q1 == 0.25, tw.q2 == 0.25])
res
```

The quadrupole strengths have been changed, and `twiss` confirms the tunes:

```{code-cell} julia
twiss(fodo, at=[])
```

```{code-cell} python
sb.twiss(fodo, at=[])
```

{jl}`undo!(res)`{py}`sb.undo(res)` would set the knobs back to where they were, and
{jl}`optimize!(res)`{py}`sb.optimize(res)` continues a match that stopped early, with the same
solver and `maxiter`.

Now let's make the chromaticities $+1$ in both planes with the sextupoles. The chromaticities are
`tw.dq1` and `tw.dq2`. They are only defined without synchrotron motion, so for a beamline with RF
cavities use {jl}`lazy_twiss(ring; rf_on=false)`{py}`sb.lazy_twiss(ring, rf_on=False)`.

```{code-cell} julia
res = optimize!(vary    = [@knob(sf.Kn2), @knob(sd.Kn2)],
                targets = [tw.dq1 == 1, tw.dq2 == 1])
```

```{code-cell} python
res = sb.optimize(vary=[sb.Knob(sf, "Kn2"), sb.Knob(sd, "Kn2")],
                  targets=[tw.dq1 == 1, tw.dq2 == 1])
res
```

## Quantities and Locations

Every summary value and every numeric column of [`twiss`](twiss.md) is available from a
lazy twiss, written in the same way as for the result of `twiss`: `tw.q1`, `tw.dq1`,
{jl}`tw.q1[J1=1]`{py}`tw.q1(J1=1)`, `tw.beta1[qd]`,
{jl}`tw.beta1[qd, :exit]`{py}`tw.beta1[qd, "exit"]`, `tw.beta1[[b], :]`, `tw.beta1["q*"]`,
`tw.dbeta1[qd]`, `tw.h3000[1]`, and so on. Unlike for `twiss`, you do not choose truncation
orders or rows: `lazy_twiss` knows what you need based on what you ask for.

You can form arbitrary expressions with the Twiss output to serve as targets/minimization goals
using ordinary arithmetic and functions. For example, the square of the beta function at `qd` minus
five times the average of the alpha function through the bends:

```{code-cell} julia
e = tw.beta1[qd]^2 - 5*mean(tw.alpha1[[b], :])
```

```{code-cell} python
e = tw.beta1[qd]**2 - 5*sb.mean(tw.alpha1[[b], :])
e
```

The `h` terms are complex numbers. {jl}`value`{py}`sb.value` gives them as such, but a target or a
quantity to minimize needs their `real` and `imag` parts separately.

{jl}`value`{py}`sb.value` computes an expression. Only the rows and columns of `twiss` that it needs
are computed:

```{code-cell} julia
value(e)
```

```{code-cell} python
sb.value(e)
```

A location with several places gives a vector, and arithmetic and comparisons apply to each of
its entries. {jl}`sum`{py}`sb.sum`, {jl}`mean`{py}`sb.mean`, {jl}`maximum`{py}`sb.maximum`, and
{jl}`minimum`{py}`sb.minimum` reduce it to one
expression{pytext}` (they are Julia's functions, which build an expression, not Python's)`:

```{code-cell} julia
value(tw.beta1["q*"]) # beta1 at qf and at qd
```

```{code-cell} python
sb.value(tw.beta1["q*"])  # beta1 at qf and at qd
```

```{code-cell} julia
value(maximum(tw.beta1[:]))
```

```{code-cell} python
sb.value(sb.maximum(tw.beta1[:]))
```

A phase advance between two points is simply a difference:

```{code-cell} julia
value(tw.phi1[qd] - tw.phi1[qf]) # in units of 2π
```

```{code-cell} python
sb.value(tw.phi1[qd] - tw.phi1[qf])  # in units of 2π
```

Anything else can be included with {jl}`lazy`{py}`sb.lazy`: {jl}`lazy(f)`{py}`sb.lazy(f)` is the
result of the function `f()`, computed
from the lattice itself when it is needed. For example, the field gradient of `qf` in this
beamline:

```{code-cell} julia
value(lazy(() -> fodo[1].Bn1))
```

```{code-cell} python
sb.value(sb.lazy(lambda: fodo[1].Bn1))
```

(optimize.derivatives)=
## Values and Derivatives

{jl}`SciBmad.value_and_jacobian`{py}`sb.value_and_jacobian` gives the values of expressions and
their exact derivatives with respect to knobs, for your own purposes.
{jltext}`It is not exported, because DifferentiationInterface exports a function of the same name:`{pytext}`(In Julia it is not exported, because DifferentiationInterface exports a function of the same name.)`

```{code-cell} julia
v, J = SciBmad.value_and_jacobian([tw.beta1[qd], tw.q1], [@knob(qf.Kn1), @knob(qd.Kn1)])
J # [dbeta1/dqf dbeta1/dqd; dq1/dqf dq1/dqd]
```

```{code-cell} python
v, J = sb.value_and_jacobian([tw.beta1[qd], tw.q1], [sb.Knob(qf, "Kn1"), sb.Knob(qd, "Kn1")])
J  # [[dbeta1/dqf, dbeta1/dqd], [dq1/dqf, dq1/dqd]]
```

{jl}`deriv(expr, knob)`{py}`sb.deriv(expr, knob)` is the derivative of an expression with respect to
a knob as a new expression, as for the orbit response matrix in [Orbit Correction](#optimize.orbit).
Such derivatives can be used like any other expression, also in targets. For more, see [Parametric
Normal Form](#pnf).

## More on Optimization

The next pages of this section cover:

- [Targets, Knobs and Solvers](optimize-setup.md): inequalities, tolerances and weights,
  quantities to minimize, the kinds of knobs, and the solvers of {jl}`optimize!`{py}`sb.optimize`
- [Orbit Correction, LOCO and Open Lines](optimize-applications.md): examples of these
- [Dynamic Aperture Optimization](optimize-dynamic-aperture.md): the solver `CMAES`, which needs
  no derivatives, with constraints, several objectives and cheaper settings to start with
- [Using Other Optimizers](optimize-external.md): an optimization problem as the functions that
  the optimization packages {jltext}`of Julia`{pytext}`of Julia and Python` ask for, and how the
  derivatives are computed

```{docstring} optimize!
```

```{docstring} OptimizeResult
```

```{docstring} lazy_twiss
```

```{docstring} value
```

```{docstring} SciBmad.value_and_jacobian
```
