# The dynamic aperture as a source of expressions (lazy_dynamic_aperture)

"""
    lazy_dynamic_aperture(ring::Beamline; kwargs...)

The quantities of `dynamic_aperture(ring; kwargs...)` (a [`DynamicAperture`](@ref)) as expressions,
computed only when they are needed (by [`value`](@ref) or an optimization). `kwargs` are those of
[`dynamic_aperture`](@ref) except `output_file` and `verbose`. The quantities are read as from
the result of `dynamic_aperture`, by position:

- `da.x[j, i]`, `da.y[j, i]`, `da.r[j, i]` (angle `j`, δ `i`), `da.area[i]`, `da.reach`:
  expressions
- `da.resolution`, `da.deltas`, `da.thetas`, `da.min_area`: plain numbers, from the keyword
  arguments

e.g. `da.area[end]`, `da.area[:]`, `da.r[:, 1]`. For many candidates of the knobs at once (a
generation of [`CMAES`](@ref), or `value(prob, X)`), it is computed with [`batch_dynamic_aperture`](@ref) when every knob is a
variable of the context of `ring`, with what that function does (e.g. the beam sizes of the ring
as it is, for all candidates), else with one `dynamic_aperture` per candidate. The dynamic
aperture has no derivatives:
`SciBmad.value_and_jacobian`, `deriv` and the solvers [`GN`](@ref) and [`LM`](@ref) cannot use
these expressions.
"""
function lazy_dynamic_aperture(bl::Beamline; kwargs...)
  for k in (:output_file, :verbose)
    haskey(kwargs, k) && error("lazy_dynamic_aperture does not take `$k`")
  end
  for k in (:n_r, :n_theta, :deltas, :max_sig_x, :max_sig_y, :emit_1, :emit_2, :n_turns)
    haskey(kwargs, k) || error("lazy_dynamic_aperture needs `$k` (as dynamic_aperture)")
  end
  return DAExpr(bl, Dict{Symbol,Any}(kwargs))
end

# The result of lazy_dynamic_aperture
struct DAExpr
  bl::Beamline
  kwargs::Dict{Symbol,Any}
end

# A quantity of a DAExpr: `name` (:x, :y, :r, :area) at the linear index `index` of its array, or
# :reach (index 0)
struct _DALeaf <: _Leaf
  da::DAExpr
  name::Symbol
  index::Int
end

struct _DAExprColumn
  da::DAExpr
  name::Symbol
end

_source(l::_DALeaf) = l.da
_fidelity_keys(::DAExpr) = (:n_turns, :n_r, :max_sig_x, :max_sig_y, :emit_1, :emit_2, :emit_3,
                            :sig_pz, :backend, :coordinates_number_type, :delta_dependent_orbits,
                            :min_area)

# The resolution of the quantity of a leaf (its grid step), with the keyword arguments of the
# fidelity level fid (nothing for the reach)
function _resolution(l::_DALeaf, fid)
  kw = merge(getfield(l.da, :kwargs), Dict{Symbol,Any}(pairs(something(fid, (;)))))
  steps = kw[:n_r] - 1
  l.name == :area && return 1/(steps*kw[:n_theta])
  l.name == :r && return 1/steps
  l.name == :x && return kw[:max_sig_x]/steps
  l.name == :y && return kw[:max_sig_y]/steps
  return nothing
end
_source_inputs(::DAExpr) = ()
_source_order(::DAExpr, leaves) = 1
_source_beamlines(da::DAExpr) = (getfield(da, :bl),)
_leaf_vector(::DAExpr) = _DALeaf[]

# The size of each array of the DynamicAperture
function _da_size(da::DAExpr, name)
  kw = getfield(da, :kwargs)
  return name == :area ? (length(kw[:deltas]),) : (kw[:n_theta], length(kw[:deltas]))
end

function Base.getproperty(da::DAExpr, key::Symbol)
  kw = getfield(da, :kwargs)
  if key in (:x, :y, :r, :area)
    return _DAExprColumn(da, key)
  elseif key == :reach
    return _DALeaf(da, :reach, 0)
  elseif key == :resolution
    return 1/((kw[:n_r] - 1)*kw[:n_theta])
  elseif key == :min_area
    return Float64(get(kw, :min_area, da.resolution))
  elseif key == :deltas
    return collect(Float64, kw[:deltas])
  elseif key == :thetas
    return collect(Float64, range(get(kw, :theta_lims, (0, pi))...; length=kw[:n_theta]))
  end
  error("A lazy dynamic aperture has no quantity `$key` (x, y, r, area, reach, resolution, " *
        "deltas, thetas, min_area)")
end
Base.propertynames(::DAExpr) = (:x, :y, :r, :area, :reach, :resolution, :deltas, :thetas,
                                :min_area)

# Indexed as the array of a DynamicAperture: the linear indexes of an array of the same size,
# indexed with Julia's own rules
Base.size(c::_DAExprColumn) = _da_size(c.da, c.name)
Base.size(c::_DAExprColumn, d) = size(c)[d]
Base.firstindex(c::_DAExprColumn, d...) = 1
Base.lastindex(c::_DAExprColumn) = prod(size(c))
Base.lastindex(c::_DAExprColumn, d) = size(c, d)
function Base.getindex(c::_DAExprColumn, args...)
  i = reshape(1:prod(size(c)), size(c))[args...]
  i isa Integer && return _DALeaf(c.da, c.name, i)
  leaves = LatticeExpr[_DALeaf(c.da, c.name, k) for k in i] # (of the shape of the index)
  return leaves isa AbstractVector ? ExprVector(leaves) : leaves
end

Base.show(io::IO, da::DAExpr) = print(io, "lazy dynamic aperture of a Beamline with ",
                                      length(getfield(da, :bl).line), " elements")
Base.show(io::IO, c::_DAExprColumn) = print(io, "lazy dynamic aperture ", c.name,
                                            " (index it by position, e.g. [end])")
function Base.show(io::IO, l::_DALeaf)
  l.name == :reach && return print(io, "reach")
  idx = CartesianIndices(_da_size(l.da, l.name))[l.index]
  print(io, l.name, "[", join(Tuple(idx), ", "), "]")
end

# One dynamic_aperture call for all quantities used of a DAExpr
function _run_group!(st::_EvalState, da::DAExpr, leaves, D, dzero, pzero)
  isnothing(pzero) || error("The dynamic aperture has no derivatives (a Jacobian, deriv, or " *
                            "the solvers GN and LM): $(first(leaves))")
  d = dynamic_aperture(getfield(da, :bl); verbose=false, getfield(da, :kwargs)...)
  _da_values!(st.vals, d, leaves)
  return
end

# The values of the leaves from the DynamicAperture d
function _da_values!(vals, d::DynamicAperture, leaves)
  arrays = Dict{Symbol,Any}()
  for l in leaves
    vals[l] = l.name == :reach ? d.reach :
              get!(() -> getproperty(d, l.name), arrays, l.name)[l.index]
  end
  return vals
end

# All candidates in one batch_dynamic_aperture, when every knob is a variable of the context of the
# ring (else nothing: one dynamic_aperture per candidate). The beam sizes are those of the ring as
# it is, the same for all candidates (see batch_dynamic_aperture)
function _run_group_batch(da::DAExpr, leaves, knobs, X)
  bl = getfield(da, :bl)
  all(k -> k.obj === bl.context && !isnothing(k.prop) && k.index == 0, knobs) || return nothing
  das = batch_dynamic_aperture(bl, Symbol[k.prop for k in knobs], X; verbose=false,
                               getfield(da, :kwargs)...)
  return [_da_values!(IdDict{Any,Any}(), d, leaves) for d in das]
end
