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

(optimize.dynamicaperture)=
# Dynamic Aperture Optimization

```{code-cell} julia
:tags: [remove-cell]
ENV["COLUMNS"] = 100
ENV["LINES"] = 30
```

The quantities of a [dynamic aperture](dynamic-aperture.md) can be targets and objectives of an
optimization. The examples use a small ring with two sextupoles, whose strengths are variables of
the ring's [context](defexpr.md):

```{code-cell} julia
using SciBmad

@elements begin
  qf = Quadrupole(Kn1=1.2, L=0.4)
  sf = Sextupole(Kn2=DefExpr(c -> c.ksf), L=0.2)
  d = Drift(L=0.3)
  b = SBend(L=1.5, angle=pi/16)
  qd = Quadrupole(Kn1=-1.2, L=0.4)
  sd = Sextupole(Kn2=DefExpr(c -> c.ksd), L=0.2)
end
ring = Beamline(repeat([qf, sf, d, b, d, qd, sd, d, b, d], 16);
                species_ref=Species("electron"), pc_ref=3e9)
ring.context.ksf = 1.66
ring.context.ksd = -2.80;
```

`lazy_dynamic_aperture` gives the quantities of `dynamic_aperture` as expressions, as `lazy_twiss`
does for `twiss` (see [Matching and Optimization](optimize.md)). They are read in the same way as
the result of `dynamic_aperture`, and nothing is computed until a value is needed:

```{code-cell} julia
lda = lazy_dynamic_aperture(ring; n_turns=500, emit_1=1e-6, emit_2=1e-7, n_r=21, n_theta=9,
                            max_sig_x=80, max_sig_y=500, deltas=[0.0, 0.005])
value(lda.area[end]) # the area at δ = 0.5%
```

An optimization problem (see [Using Other Optimizers](optimize-external.md)) gives the values for
many settings of its knobs at once, one setting per row of a matrix. When every knob is a
variable of the ring's context, the dynamic apertures of all settings are computed together, with
`batch_dynamic_aperture` (see [Batched Dynamic Aperture Scans](#dynamicaperture.batched)):

```{code-cell} julia
prob = SciBmad.OptimizeProblem(vary = [@knob(ring.context.ksf), @knob(ring.context.ksd)],
                               minimize = [-lda.area[1], -lda.area[end]])
#     ksf    ksd
X = [1.66  -2.80;
     2.64  -4.42;
     3.63  -6.04]
F, G = value(prob, X)
F # rows: the settings of X, columns: the two objectives
```

The dynamic aperture has no derivatives, so it needs optimizers that do not use them.

```{docstring} lazy_dynamic_aperture
```
