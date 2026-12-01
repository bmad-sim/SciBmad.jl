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
# Dynamic Aperture

```{code-cell} julia
:tags: [remove-cell]
using SciBmad
ENV["COLUMNS"] = 100
ENV["LINES"] = 30
```

The dynamic aperture is the region of starting amplitudes in which particles survive a given
number of turns in a ring, limited by the nonlinear fields (and apertures) of its elements. The
`dynamic_aperture` function finds its boundary in units of the beam sizes, for several energy
deviations δ, as described in the example below.

As with [`track`](track.md), the parameters of the beamline, including
[deferred expressions](defexpr.md), are evaluated once when `dynamic_aperture` is called, and
kept for all turns of that call. To have parameters change during tracking, use
[time-dependent parameters](timedependent.md).

```{notebook} examples/julia/dynamic-aperture-gpu.ipynb
:skip-heading:
```

(dynamicaperture.batched)=
## Many versions of a ring

Optimizing the dynamic aperture means computing it for many versions of a ring, e.g. for all
candidates of one generation of a genetic algorithm. `batched_dynamic_aperture` computes it for
many versions at once. The versions differ in the values of variables of the ring's
[context](defexpr.md), which the deferred expressions of its elements use. In this ring the
strengths of the two sextupole families are context variables:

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

Each column of a matrix holds the values of one version, in the order of the variable names.
These three versions set the chromaticities to about 0, 2 and 4 in both planes:

```{code-cell} julia
X = [ 1.66  2.64  3.63;  # ksf
     -2.80 -4.42 -6.04]  # ksd
x_norm_da, y_norm_da = batched_dynamic_aperture(ring, [:ksf, :ksd], X; n_turns=500,
  emit_1=1e-6, emit_2=1e-7, n_r=21, n_theta=9, max_sig_x=80, max_sig_y=500,
  deltas=[0.0, 0.005], verbose=false)
size(x_norm_da)
```

The results have a third index for the version: `x_norm_da[:, :, c]` and `y_norm_da[:, :, c]`
are the boundary of version `c`, as `dynamic_aperture` returns it. Along the positive x axis
(the first angle), the boundary moves inward as the sextupoles get stronger:

```{code-cell} julia
x_norm_da[1, :, :] # rows: δ = 0 and 0.5%, columns: the versions
```

Each version gives what `dynamic_aperture` gives with the same values of the variables (here
set with [`withvalues`](defexpr.md)), up to rounding in the beam sizes:

```{code-cell} julia
x2, y2 = withvalues(ring.context; ksf=2.64, ksd=-4.42) do
  dynamic_aperture(ring; n_turns=500, emit_1=1e-6, emit_2=1e-7, n_r=21, n_theta=9,
    max_sig_x=80, max_sig_y=500, deltas=[0.0, 0.005], verbose=false)
end
x2 ≈ x_norm_da[:, :, 2] && y2 ≈ y_norm_da[:, :, 2]
```

`batched_dynamic_aperture` sets each variable to a [`BatchParam`](batch.md) with the value of
its version for every particle. The closed orbits of all versions are then found together, and
the grids of all versions are tracked together as one bunch. The keyword arguments are those of
`dynamic_aperture` except `output_file`, including `backend` and `coordinates_number_type` for
tracking on a GPU.
Afterwards the variables have their previous values again.

The beam sizes are those of the ring as it is when called, the same for all versions, so the
boundaries of all versions are in the same units. When the versions change the linear optics
(e.g. quadrupole strengths), a version's boundary therefore differs from what
`dynamic_aperture` gives for it, which uses the beam sizes of that version.

If the closed orbit of a version is not found, its boundaries are zero, as when the particle on
the closed orbit is lost. `dynamic_aperture` throws an error instead, but an optimizer can then
still use the results of the other versions.

```{docstring} dynamic_aperture
```

```{docstring} batched_dynamic_aperture
```
