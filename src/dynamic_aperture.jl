"""
    DynamicAperture

The result of [`dynamic_aperture`](@ref) (and of each setting of [`batch_dynamic_aperture`](@ref)):
the dynamic aperture on a polar grid in `x/sig_x` and `y/sig_y`, for each δ of `deltas`. Its
arrays are indexed by position, by the angle `j` of the grid (`thetas[j]`) and `i` of `deltas`:

- `da.x[j, i]`, `da.y[j, i]`: the starting position, in units of `sig_x` and `sig_y`, of the
  first particle lost along angle `j`; `Inf` if none is lost, and zero for all angles if the
  particle on the closed orbit itself is lost
- `da.r[j, i]`: the same boundary as a fraction of the radius of the grid,
  `min(sqrt((x/max_sig_x)^2 + (y/max_sig_y)^2), 1)` (1 if no particle along the angle is lost)
- `da.area[i]`: the area inside the boundary as a fraction of the area of the grid (the mean of
  `r^2` over the angles)
- `da.reach`: the largest δ up to which the area stays at least `min_area`: the first δ where it
  is smaller, interpolated linearly with the δ before, or `deltas[end]` if it never is (`deltas`
  in increasing order of `|δ|` make this a reach in δ)
- `da.resolution`: the change of `area` when the boundary along one angle moves by one radial
  step of the grid at half its radius, `1/((n_r - 1)*n_theta)`, the smallest change the grid
  resolves; the default `min_area`
- `da.lost[k, j, i]`: whether the `k`-th particle along angle `j` (`k = 1` nearest the closed
  orbit) was lost, and `da.orbit_lost[i]` whether the particle on the closed orbit was lost
- `da.grid_x[k, j]`, `da.grid_y[k, j]`: the starting position of that particle relative to the
  closed orbit, in units of `sig_x` and `sig_y`
- `da.thetas`, `da.deltas`, `da.max_sig_x`, `da.max_sig_y`, `da.min_area`
"""
struct DynamicAperture
  x::Matrix{Float64}
  y::Matrix{Float64}
  lost::Array{Bool,3}
  orbit_lost::Vector{Bool}
  grid_x::Matrix{Float64}
  grid_y::Matrix{Float64}
  thetas::Vector{Float64}
  deltas::Vector{Float64}
  max_sig_x::Float64
  max_sig_y::Float64
  min_area::Float64
end

function Base.getproperty(da::DynamicAperture, key::Symbol)
  if key == :r
    x, y = getfield(da, :x), getfield(da, :y)
    return @. min(sqrt((x/da.max_sig_x)^2 + (y/da.max_sig_y)^2), 1)
  elseif key == :area
    r = da.r
    return vec(sum(abs2, r; dims=1)) ./ size(r, 1)
  elseif key == :reach
    a, d = da.area, da.deltas
    k = findfirst(<(da.min_area), a)
    isnothing(k) && return d[end]
    return k == 1 ? d[1] : d[k-1] + (d[k] - d[k-1])*(a[k-1] - da.min_area)/(a[k-1] - a[k])
  elseif key == :resolution
    lost = getfield(da, :lost)
    return 1/(size(lost, 1)*size(lost, 2))
  end
  return getfield(da, key)
end
Base.propertynames(::DynamicAperture) = (fieldnames(DynamicAperture)..., :r, :area, :reach,
                                         :resolution)

function Base.show(io::IO, ::MIME"text/plain", da::DynamicAperture)
  println(io, "DynamicAperture: ", length(da.thetas), " angles, ", length(da.deltas), " δ, ",
          size(da.lost, 1) + 1, " radial points (up to ", da.max_sig_x, " sig_x, ", da.max_sig_y,
          " sig_y)")
  println(io, " δ     ", join((string(round(d; sigdigits=4)) for d in da.deltas), "  "))
  println(io, " area  ", join((string(round(a; digits=4)) for a in da.area), "  "))
  print(io, " reach ", round(da.reach; sigdigits=4), " (min_area ", round(da.min_area; sigdigits=4),
        ")")
end

# For plotting the grid of deltas[i] (Makie and Plots extensions): the starting positions, in units
# of sig_x and sig_y, of the particles that survived (including the closed orbit at 0) and of
# those lost, and the boundary (r along each angle; at the edge of the grid where none is lost)
function _da_plot_points(da::DynamicAperture, i::Integer)
  lost = view(da.lost, :, :, i)
  xs, ys = vec(da.grid_x), vec(da.grid_y)
  alive = (Float64[0.0; xs[.!vec(lost)]], Float64[0.0; ys[.!vec(lost)]])
  dead = (xs[vec(lost)], ys[vec(lost)])
  if da.orbit_lost[i]
    alive = (alive[1][2:end], alive[2][2:end])
    dead = ([0.0; dead[1]], [0.0; dead[2]])
  end
  r = view(da.r, :, i)
  boundary = (r .* da.max_sig_x .* cos.(da.thetas), r .* da.max_sig_y .* sin.(da.thetas))
  return (; alive, lost=dead, boundary)
end

# The grid of a DynamicAperture, shared by those of batch_dynamic_aperture
function _da_grid(rs, thetas, deltas, max_sig_x, max_sig_y, min_area)
  min_area = isnothing(min_area) ? 1/(length(rs)*length(thetas)) : Float64(min_area)
  return (grid_x=[max_sig_x*r*cos(theta) for r in rs, theta in thetas],
          grid_y=[max_sig_y*r*sin(theta) for r in rs, theta in thetas],
          thetas=collect(Float64, thetas), deltas=collect(Float64, deltas),
          max_sig_x=Float64(max_sig_x), max_sig_y=Float64(max_sig_y), min_area)
end

# The DynamicAperture with the boundaries x and y, from the states of the tracked grid (state[1, i]:
# the particle on the closed orbit of deltas[i]; state[1+(j-1)*nr+k, i]: the k-th particle along
# angle j)
function _dynamic_aperture(x, y, state, g)
  nr, nt = size(g.grid_x)
  lost = Bool[state[1+(j-1)*nr+k, i] != 0x1 for k in 1:nr, j in 1:nt, i in eachindex(g.deltas)]
  orbit_lost = Bool[state[1, i] != 0x1 for i in eachindex(g.deltas)]
  return DynamicAperture(x, y, lost, orbit_lost, g.grid_x, g.grid_y, g.thetas, g.deltas,
                         g.max_sig_x, g.max_sig_y, g.min_area)
end

# True if the lattice has BatchParams (in its kernel chains, as tracking with coordinates of type T
# sees them: strengths, lengths, the reference energy, also through deferred expressions)
function _has_batches(bl, T)
  p = bl.p_over_q_ref
  p = p isa TimeDependentParam ? p(0) : p
  (p isa BatchParam || any(e -> e.L isa BatchParam, bl.line)) && return true
  b = Bunch(zeros(T, 1, 6); p_over_q_ref=p, species=bl.species_ref, t_ref=zero(T))
  for pc in BTBL.prepare(b, bl; notify=false)
    kc = pc.kc
    r = kc.ref
    BeamTracking.static_batchcheck((r.L, r.ds_step, r.beta_gamma_enter, r.beta_gamma_exit)) &&
      return true
    any(c -> BeamTracking.static_batchcheck(c.args), kc.chain) && return true
  end
  return false
end

"""
    dynamic_aperture(ring::Beamline; kwargs...) -> DynamicAperture

Computes the acceptance of the ring by pushing a polar grid in `x/sig_x` and `y/sig_y` 
space, for each of the provided `deltas`. The beam sizes `sig_x` and `sig_y` are those at the
beginning of the beamline for the given emittances. Returns a [`DynamicAperture`](@ref): e.g.
`da.x[j, i]`, `da.y[j, i]` is the starting position, in units of `sig_x` and `sig_y`, of the
first particle lost along the `j`-th angle of the grid for `deltas[i]`; `Inf` if no particle
along that angle is lost, and the column `i` is zero if the particle on the closed orbit itself
is lost. `BatchParam`s in the lattice are not supported (an error: each particle of the grid
would see another entry).

## Required Keyword arguments
- `n_r::Int`: Number of radial points of the polar grid, from 0 to the maximum: each angle has
    `n_r - 1` particles, and the closed orbit one for each δ
- `n_theta::Int`: Number of angles to sample on the polar grid (see `theta_lims`)
- `deltas::AbstractArray`: Array of each δ to compute the transverse acceptance
- `max_sig_x::Real`: Maximum sigma-x of the polar grid, in units of sigma (e.g. 
    `max_sig_x=20` to check up to 20 sigma)
- `max_sig_y::Real`: Maximum sigma-y of the polar grid, in units of sigma (e.g. 
    `max_sig_y=20` to check up to 20 sigma)
- `emit_1::Real`: Horizontal-like emittance to assume [m]
- `emit_2::Real`: Vertical-like emittance to assume [m]
- `n_turns::Int`: Number of turns to track

## Optional Keyword Arguments
- `backend`: A CPU/GPU device backend to use, e.g. `CPU()`, or `CUDA.CUDABackend()` to 
    use the GPU. Default is `CPU()`
- `coordinates_number_type::Type`: The type of the phase space coordinates to use in 
    tracking. Default is `Float64`
- `delta_dependent_orbits::Bool`: If `true`, then for each δ in `deltas`, the 
    computed acceptance line will be centered around that δ-dependent closed orbit 
    (computed with `rf_on=false`). Else, all acceptance lines are centered around the 
    6D closed orbit. Default is `true` if coasting beam is detected, `false` if 
    longitudinal motion is detected. The tracking itself includes RF cavities in either case,
    unless `rf_on=false` is given too.
- `theta_lims`: A tuple specifying the range of thetas to scan on the polar grid. Default 
    is `(0, pi)`, the upper half plane (`y >= 0`)
- `sig_pz::Real`: sigma-δ of the beam to assume, default is 0
- `emit_3::Real`: Longitudinal-like emittance to assume [m]
- `min_area::Real`: The area (a fraction of the area of the grid) below which the dynamic aperture
    counts as closed, for `da.reach`. Default is `da.resolution`
- `output_file`: If provided, then a file containing the initial particle coordinates (w.r.t. 
    the closed orbit(s)) as rows, with the last column specifying the particle state at the 
    end of tracking, will be written to the file. Default is `nothing`.
- `track_kwargs...`: Any of the settings in `TrackConfig` except for `n_turns` and 
    `save_every_n_turns` may be provided to configure the tracking.
"""
function dynamic_aperture(
    bl::Beamline;

    # Required kwargs:
    n_r::Int,
    n_theta::Int,
    deltas::AbstractArray,
    max_sig_x::Real,
    max_sig_y::Real,
    emit_1::Real,
    emit_2::Real,
    n_turns::Int,

    # Optional kwargs:
    backend=KA.CPU(),
    coordinates_number_type::Type=Float64, 
    sig_pz::Real=0,
    emit_3::Real=0,
    delta_dependent_orbits::Bool=coast_check(bl),
    min_area=nothing,
    output_file=nothing,
    theta_lims=(0, pi),
    track_kwargs... # Get passed to track
  )
  Base.require_one_based_indexing(deltas)
  # The grid is one particle per point: with BatchParams in the lattice each particle would see
  # another entry of them (a batched dynamic aperture will be a separate function)
  !_has_batches(bl, coordinates_number_type) ||
    error("dynamic_aperture does not support BatchParams in the lattice")
  verbose = get(track_kwargs, :verbose, true)
  if delta_dependent_orbits && emit_3 != 0
    error("delta_dependent_orbits = true, but a nonzero emit_3 was provided. Instead specify sig_pz")
  elseif !delta_dependent_orbits && sig_pz != 0
    error("delta_dependent_orbits = false, but a nonzero sig_pz was provided. Instead specify emit_3")
  end
  
  n_deltas = length(deltas)
  co = zeros(n_deltas, 6)
  co[:,6] .= deltas
  
  if delta_dependent_orbits
    tw = twiss(bl, at=[1], cols=["E1", "E2", "dx", "dy"], rf_on=false)
    if (:q3 in propertynames(tw))
      error("
        To compute delta_dependent_orbits, the beam must be coasting. We tried turning off 
        all cavities, but still did not detect coasting beam. Please turn off any elements 
        that cause longitudinal motion.
      ")
    end

    # Now compute sigmas at first element, just first order:
    sig_x = tw.E1[1][1,1]*emit_1 + tw.E2[1][1,1]*emit_2 
    sig_y = tw.E1[1][3,3]*emit_1 + tw.E2[1][3,3]*emit_2 
    sig_x += (tw.dx[1]*sig_pz)^2
    sig_y += (tw.dy[1]*sig_pz)^2
    sig_x = sqrt(sig_x)
    sig_y = sqrt(sig_y)

    # Compute delta-dependent closed orbits (with RF off)
    sol = find_closed_orbit(bl; v0=co, batch=Val{true}(), coasting_beam=true, rf_on=false)
    if any(sol.sol.retcode .!= BatchSolve.RETCODE_SUCCESS) # If any failed:
      error(
        """
        Unable for find delta-dependent closed orbits (with RF off) for deltas = $(deltas[findall(sol.sol.retcode .!= 0x0)]).
        Please remove these deltas from the input.
        """
      )
    end
  else
    tw = twiss(bl, at=[1], cols=["E1", "E2", "E3"])
    # Now compute sigmas at first element, just first order:
    sig_x = tw.E1[1][1,1]*emit_1 + tw.E2[1][1,1]*emit_2 + tw.E3[1][1,1]*emit_3
    sig_y = tw.E1[1][3,3]*emit_1 + tw.E2[1][3,3]*emit_2 + tw.E3[1][3,3]*emit_3
    sig_x = sqrt(sig_x)
    sig_y = sqrt(sig_y)
    sol = find_closed_orbit(bl)
    if sol.sol.retcode != BatchSolve.RETCODE_SUCCESS
      error("Unable to find closed orbit")
    end
    for i in 1:n_deltas
      co[i,:] = sol.v0
      co[i,6] += deltas[i]
    end
  end

  thetas = range(theta_lims[1], theta_lims[2], length=n_theta)
  rs = range(0, 1, length=n_r)[2:end]

  n_particles = n_deltas*(1+length(rs)*length(thetas))
  verbose && println("Initializing dynamic_aperture with $n_particles particles")
  v0 = zeros(n_particles, 6)
  v = zeros(n_particles, 6)
  idx_particle = 1
  for i in 1:n_deltas
    delta = deltas[i]
    # Initialize v0 in closed orbit basis, v in integration basis:
    v0[idx_particle,:] = [0, 0, 0, 0, 0, delta]
    v[idx_particle,:] = co[i,:]
    idx_particle += 1
    for theta in thetas
      for r in rs
        x_grid = max_sig_x * r * cos(theta)
        y_grid = max_sig_y * r * sin(theta)
        x = x_grid * sig_x
        y = y_grid * sig_y
        v0[idx_particle,:] = [x, 0, y, 0, 0, delta]
        v[idx_particle,:] = co[i,:] + [x, 0, y, 0, 0, 0]
        idx_particle += 1
      end
    end
  end

  if !(backend isa KA.CPU)
    verbose && println("Initializing bunch on GPU")
    vt = KA.zeros(backend, coordinates_number_type, size(v))
    copy!(vt, v)
  else
    vt = coordinates_number_type == eltype(v) ? v : coordinates_number_type.(v)
  end

  b0 = Bunch(vt; p_over_q_ref=bl.p_over_q_ref, species=bl.species_ref)
  # Only the particles at the end are needed (no locations saved)
  track(bl; bunch=b0, n_turns, at=[], merge((; scalar_params=true, verbose=true), track_kwargs)...)
  verbose && println("Tracking complete")

  if !(backend isa KA.CPU)
    copy!(v, vt)
  end

  state = Array(b0.coords.state)

  # each column is a DA line
  x_norm_da = zeros(length(thetas), n_deltas)
  y_norm_da = zeros(length(thetas), n_deltas)

  # Loop thru the thetas, find max for each along r
  idx_particle = 1
  for i in LinearIndices(deltas)
    if state[idx_particle] != 0x1
      idx_particle += length(thetas)*length(rs)+1
      continue
    end
    idx_particle += 1
    for j in LinearIndices(thetas)
          
      # Sanity check:
      x = v0[idx_particle:idx_particle+length(rs)-1,1]./(max_sig_x.*sig_x)
      y = v0[idx_particle:idx_particle+length(rs)-1,3]./(max_sig_y.*sig_y)
      for (xi, yi) in zip(x,y)
            
        # (the angle modulo 2π: atan gives it in (-π, π], theta_lims may be outside)
        if !isapprox(rem2pi(atan(yi, xi) - thetas[j], RoundNearest), 0; atol=sqrt(eps()))
          writedlm("error.dlm", hcat(v, state))
          println()
          error("Something went wrong with the analysis. Submit an issue including output files.")
        end
              
      end
          
      if !isnothing(findfirst(t->t != 0x1, state[idx_particle:idx_particle+length(rs)-1]))
        idx_da = idx_particle-1 + findfirst(t->t != 0x1, state[idx_particle:idx_particle+length(rs)-1])

        # Sanity check:
            
        if idx_da-(idx_particle-1) != 1 && state[idx_da-1] != 0x1
          error("Something went wrong")
        end
            
        x_norm_da[j,i] = v0[idx_da,1]/sig_x
        y_norm_da[j,i] = v0[idx_da,3]/sig_y
        idx_particle += length(rs)
      else
        x_norm_da[j,i] = Inf
        y_norm_da[j,i] = Inf
        idx_particle += length(rs)
      end
    end
  end

  # output file will have first 6 columns as INITIAL coordinates wrt
  # closed orbit, followed by the state (alive or dead)
  if !isnothing(output_file)
    hcat(v0, state)
    #drow = vcat(deltas, deltas)
    #da_norms = hcat(x_norm_da, y_norm_da)
    #output_matrix = vcat(drow', da_norms)
    writedlm(output_file, hcat(v0, state), ';')
  end

  return _dynamic_aperture(x_norm_da, y_norm_da, reshape(state, :, n_deltas),
                           _da_grid(rs, thetas, deltas, max_sig_x, max_sig_y, min_area))
end

"""
    batch_dynamic_aperture(ring::Beamline, names, X; kwargs...) -> Vector{DynamicAperture}

Computes the dynamic aperture of the ring for many parameter settings at once, as
`dynamic_aperture` does for one, in a single process (or on a single GPU). The parameters are the
variables `names` of the ring's context, which the elements use through deferred expressions.
Each row of `X` is one parameter setting, and column `j` holds the values of `names[j]`: in
setting `c` the variables `names` have the values `X[c, :]`. Each variable is set to a
`BatchParam`, so that the closed orbits of all settings are found by one batched
`find_closed_orbit` and the grids of all settings are tracked together as one bunch. Afterwards
the variables have their previous values again.

Returns a vector of [`DynamicAperture`](@ref)s, one for each setting, in the order of the rows of
`X`: element `c` is what `dynamic_aperture` returns for setting `c`, with two differences:
- The beam sizes `sig_x` and `sig_y` are those of the ring as it is when called, before any of
    the values in `X` are set, the same for all settings. If the linear optics change much
    between settings, the beam sizes do not fit them (a batched `twiss` is planned).
- Where the closed orbit of a setting (or, with `delta_dependent_orbits`, of a setting and δ)
    is not found, its boundaries are zero and its particles count as lost, instead of an error.

Other `BatchParam`s in the lattice are not supported (an error).

## Required Keyword arguments
- `n_r`, `n_theta`, `deltas`, `max_sig_x`, `max_sig_y`, `emit_1`, `emit_2`, `n_turns`: As in
    `dynamic_aperture`

## Optional Keyword Arguments
- All keyword arguments of `dynamic_aperture` except `output_file`: `backend`,
    `coordinates_number_type`, `delta_dependent_orbits`, `theta_lims`, `sig_pz`, `emit_3`,
    `min_area`, `track_kwargs...`. On the CPU the closed orbits are found in `Float64`; on a GPU `backend`
    (e.g. `MetalBackend()`) they are found there too, in `coordinates_number_type`, to the
    round-off of that type
"""
function batch_dynamic_aperture(
    bl::Beamline,
    names,
    X::AbstractMatrix;

    # Required kwargs:
    n_r::Int,
    n_theta::Int,
    deltas::AbstractArray,
    max_sig_x::Real,
    max_sig_y::Real,
    emit_1::Real,
    emit_2::Real,
    n_turns::Int,

    # Optional kwargs:
    backend=KA.CPU(),
    coordinates_number_type::Type=Float64,
    sig_pz::Real=0,
    emit_3::Real=0,
    delta_dependent_orbits::Bool=coast_check(bl),
    min_area=nothing,
    theta_lims=(0, pi),
    track_kwargs... # Get passed to track
  )
  Base.require_one_based_indexing(deltas)
  length(names) == size(X, 2) || error("X must have one column for each of the names")
  !_has_batches(bl, coordinates_number_type) ||
    error("batch_dynamic_aperture does not support other BatchParams in the lattice")
  verbose = get(track_kwargs, :verbose, true)
  if delta_dependent_orbits && emit_3 != 0
    error("delta_dependent_orbits = true, but a nonzero emit_3 was provided. " *
          "Instead specify sig_pz")
  elseif !delta_dependent_orbits && sig_pz != 0
    error("delta_dependent_orbits = false, but a nonzero sig_pz was provided. " *
          "Instead specify emit_3")
  end

  ctx = bl.context
  n_deltas = length(deltas)
  n_versions = size(X, 1)
  # The closed orbits are found on the CPU in Float64, or on a GPU in coordinates_number_type
  on_backend(A) = backend isa KA.CPU ? A :
                  copyto!(KA.allocate(backend, coordinates_number_type, size(A)),
                          coordinates_number_type.(A))
  # Row k = (c - 1)*n_deltas + i of co is the closed orbit of version c for deltas[i]
  co = zeros(n_versions*n_deltas, 6)
  co[:,6] .= repeat(deltas, n_versions)

  # The beam sizes at the first element, as in dynamic_aperture, of the ring as called
  if delta_dependent_orbits
    tw = twiss(bl, at=[1], cols=["E1", "E2", "dx", "dy"], rf_on=false)
    if (:q3 in propertynames(tw))
      error("
        To compute delta_dependent_orbits, the beam must be coasting. We tried turning off 
        all cavities, but still did not detect coasting beam. Please turn off any elements 
        that cause longitudinal motion.
      ")
    end
    sig_x = tw.E1[1][1,1]*emit_1 + tw.E2[1][1,1]*emit_2
    sig_y = tw.E1[1][3,3]*emit_1 + tw.E2[1][3,3]*emit_2
    sig_x += (tw.dx[1]*sig_pz)^2
    sig_y += (tw.dy[1]*sig_pz)^2
    sig_x = sqrt(sig_x)
    sig_y = sqrt(sig_y)

    # δ-dependent closed orbits (with RF off) of every version
    batches = [s => BatchParam(on_backend(repeat(X[:,j], inner=n_deltas)))
               for (j, s) in enumerate(names)]
    sol = withvalues(ctx; batches...) do
      find_closed_orbit(bl; v0=on_backend(co), batch=Val{true}(), coasting_beam=true, rf_on=false,
                        warn=false)
    end
    found = vec(Array(sol.sol.retcode) .== BatchSolve.RETCODE_SUCCESS)
    co .= Array(sol.v0)
  else
    tw = twiss(bl, at=[1], cols=["E1", "E2", "E3"])
    sig_x = tw.E1[1][1,1]*emit_1 + tw.E2[1][1,1]*emit_2 + tw.E3[1][1,1]*emit_3
    sig_y = tw.E1[1][3,3]*emit_1 + tw.E2[1][3,3]*emit_2 + tw.E3[1][3,3]*emit_3
    sig_x = sqrt(sig_x)
    sig_y = sqrt(sig_y)

    # The closed orbit of every version
    batches = [s => BatchParam(on_backend(X[:,j])) for (j, s) in enumerate(names)]
    sol = withvalues(ctx; batches...) do
      find_closed_orbit(bl; v0=on_backend(zeros(n_versions, 6)), batch=Val{true}(), warn=false)
    end
    found = repeat(vec(Array(sol.sol.retcode) .== BatchSolve.RETCODE_SUCCESS), inner=n_deltas)
    v0_co = Array(sol.v0)
    for c in 1:n_versions, i in 1:n_deltas
      k = (c - 1)*n_deltas + i
      co[k,:] = v0_co[c,:]
      co[k,6] += deltas[i]
    end
  end
  for k in findall(!, found) # (start them on the ideal orbit; their columns stay zero)
    co[k,1:5] .= 0
  end

  thetas = range(theta_lims[1], theta_lims[2], length=n_theta)
  rs = range(0, 1, length=n_r)[2:end]
  n_grid = 1 + length(thetas)*length(rs) # the particle on the closed orbit, then the grid

  n_particles = n_versions*n_deltas*n_grid
  verbose && println("Initializing batch_dynamic_aperture with $n_particles particles")
  # v0 relative to the closed orbit, v in the integration basis (as in dynamic_aperture)
  v0 = zeros(n_particles, 6)
  v = zeros(n_particles, 6)
  idx_particle = 1
  for k in 1:n_versions*n_deltas
    delta = deltas[mod1(k, n_deltas)]
    v0[idx_particle,:] = [0, 0, 0, 0, 0, delta]
    v[idx_particle,:] = co[k,:]
    idx_particle += 1
    for theta in thetas
      for r in rs
        x_grid = max_sig_x * r * cos(theta)
        y_grid = max_sig_y * r * sin(theta)
        x = x_grid * sig_x
        y = y_grid * sig_y
        v0[idx_particle,:] = [x, 0, y, 0, 0, delta]
        v[idx_particle,:] = co[k,:] + [x, 0, y, 0, 0, 0]
        idx_particle += 1
      end
    end
  end

  if !(backend isa KA.CPU)
    verbose && println("Initializing bunch on GPU")
    vt = KA.zeros(backend, coordinates_number_type, size(v))
    copy!(vt, v)
  else
    vt = coordinates_number_type == eltype(v) ? v : coordinates_number_type.(v)
  end

  # Each particle sees the entry of its version in every BatchParam
  batches = map(enumerate(names)) do (j, s)
    x = KA.allocate(backend, coordinates_number_type, n_particles)
    copy!(x, coordinates_number_type.(repeat(X[:,j], inner=n_deltas*n_grid)))
    s => BatchParam(x)
  end
  b0 = Bunch(vt; p_over_q_ref=bl.p_over_q_ref, species=bl.species_ref)
  withvalues(ctx; batches...) do
    # Only the particles at the end are needed (no locations saved)
    track(bl; bunch=b0, n_turns, at=[],
          merge((; scalar_params=true, verbose=true), track_kwargs)...)
  end
  verbose && println("Tracking complete")

  state = reshape(Array(b0.coords.state), n_grid, n_deltas, n_versions)

  # Along each angle, the first particle lost
  x_norm_da = zeros(n_versions, length(thetas), n_deltas)
  y_norm_da = zeros(n_versions, length(thetas), n_deltas)
  for c in 1:n_versions, i in 1:n_deltas
    k = (c - 1)*n_deltas + i
    (found[k] && state[1,i,c] == 0x1) || continue
    for j in eachindex(thetas)
      l = findfirst(t -> t != 0x1, view(state, 1+(j-1)*length(rs)+1:1+j*length(rs), i, c))
      if isnothing(l)
        x_norm_da[c,j,i] = Inf
        y_norm_da[c,j,i] = Inf
      else
        idx_da = (k - 1)*n_grid + 1 + (j - 1)*length(rs) + l
        x_norm_da[c,j,i] = v0[idx_da,1]/sig_x
        y_norm_da[c,j,i] = v0[idx_da,3]/sig_y
      end
    end
  end

  g = _da_grid(rs, thetas, deltas, max_sig_x, max_sig_y, min_area)
  das = map(1:n_versions) do c
    da = _dynamic_aperture(x_norm_da[c,:,:], y_norm_da[c,:,:], view(state, :, :, c), g)
    for i in 1:n_deltas # (without a closed orbit, every particle counts as lost)
      found[(c - 1)*n_deltas + i] && continue
      da.orbit_lost[i] = true
      da.lost[:,:,i] .= true
    end
    da
  end
  return das
end
