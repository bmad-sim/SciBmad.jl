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

(dynamicaperture)=
# (GPU-Batched) Dynamic Aperture

```{code-cell} julia
:tags: [remove-cell]
using SciBmad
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

The dynamic aperture is the region of starting amplitudes in which particles survive a given number
of turns in a ring. The `dynamic_aperture` function finds its boundary in units of the beam sizes,
for several energy deviations δ, as described in the example below.

As with [`track`](track.md), the parameters of the beamline, including
[deferred expressions](defexpr.md), are evaluated once when `dynamic_aperture` is called, and
kept for all turns of that call. To have parameters change during tracking, use
[time-dependent parameters](timedependent.md).

```{notebook} examples/julia/dynamic-aperture-gpu.ipynb
:skip-heading:
```

(dynamicaperture.batched)=
## Batched Dynamic Aperture Scans

Often one wants to do dynamic aperture scans over many different parameter values - for example,
over sextupole strengths scanned in brute-force genetic algorithm dynamic aperture optimizations.
While this can be done by spawning separate SciBmad processes for each sextupole strength setting,
one can also do parallel SciBmad dynamic aperture scans in **a single process** (or, **on a single
GPU**) using `batch_dynamic_aperture`. To do this, the parameter values to be scanned should be
variables set in the beamline's [context](defexpr.md), which are then used as the elements'
parameters through deferred expressions. For example, in this ring the strengths of the two
sextupoles are context variables:

```{code-cell} julia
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

```{code-cell} python
with sb.elements():
    qf = sb.Quadrupole(Kn1=1.2, L=0.4)
    sf = sb.Sextupole(Kn2=sb.DefExpr(lambda c: c.ksf), L=0.2)
    d = sb.Drift(L=0.3)
    b = sb.SBend(L=1.5, angle=np.pi/16)
    qd = sb.Quadrupole(Kn1=-1.2, L=0.4)
    sd = sb.Sextupole(Kn2=sb.DefExpr(lambda c: c.ksd), L=0.2)
ring = sb.Beamline([qf, sf, d, b, d, qd, sd, d, b, d] * 16,
                   species_ref=sb.Species("electron"), pc_ref=3e9)
ring.context.ksf = 1.66
ring.context.ksd = -2.80
```

Next, a matrix should be constructed where each row holds the values of one parameter setting in the
batch, and each column corresponds to the context variable, in an order provided to
`batch_dynamic_aperture`. In this case, these three parameter settings set the chromaticities to
about 0, 2 and 4 in both planes:

```{code-cell} julia
#     ksf    ksd
X = [1.66  -2.80;
     2.64  -4.42;
     3.63  -6.04]
x_norm_da, y_norm_da = batch_dynamic_aperture(ring, [:ksf, :ksd], X; n_turns=500,
  emit_1=1e-6, emit_2=1e-7, n_r=21, n_theta=9, max_sig_x=80, max_sig_y=500,
  deltas=[0.0, 0.005], verbose=false)
size(x_norm_da)
```

```{code-cell} python
#              ksf    ksd
X = np.array([[1.66, -2.80],
              [2.64, -4.42],
              [3.63, -6.04]])
x_norm_da, y_norm_da = sb.batch_dynamic_aperture(ring, [sb.Symbol("ksf"), sb.Symbol("ksd")], X,
    n_turns=500, emit_1=1e-6, emit_2=1e-7, n_r=21, n_theta=9, max_sig_x=80, max_sig_y=500,
    deltas=[0.0, 0.005], verbose=False)
x_norm_da.shape
```

All of the keyword arguments of `dynamic_aperture`, except for `output_file`, are accepted by
`batch_dynamic_aperture`. After the dynamic aperture scan is complete, the context variables are
returned to their previous values again.

:::{warning}
The dynamic aperture is scanned around the closed orbits for each parameter setting in the batch
individually using SciBmad's [batched closed orbit finder](co.md). However, until `batch_twiss` is
implemented in SciBmad (planned), `batch_dynamic_aperture` currently uses the linear beam sizes of
the ring when it is first called _prior to setting any of the batch parameter values_. Therefore, if
the linear Twiss parameters change significantly across different parameter settings, then the beam
size initialized for the scan will be invalid.
:::


The first index of the results is the parameter setting, as in `X`: `x_norm_da[c, :, :]` and
`y_norm_da[c, :, :]` are the dynamic aperture boundaries of parameter setting `c`, as
`dynamic_aperture` returns them. In this case, along the positive x axis (the first angle), the
boundary moves inward as the sextupoles get stronger:

```{code-cell} julia
x_norm_da[:, 1, :] # rows: each set of parameters, columns: δ = 0 and 0.5%
```

```{code-cell} python
x_norm_da[:, 0, :]  # rows: each set of parameters, columns: δ = 0 and 0.5%
```


Unlike `dynamic_aperture`, if the closed orbit for a set of parameters is not found, it will
continue and the dynamic aperture boundaries are zero for that set.

```{docstring} dynamic_aperture
```

```{docstring} batch_dynamic_aperture
```
