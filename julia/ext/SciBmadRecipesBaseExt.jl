module SciBmadRecipesBaseExt
using SciBmad, RecipesBase

# A column of a Twiss table is plotted as the vector of its rows (e.g. plot(tw.s, tw.beta1))
RecipesBase.@recipe f(::Type{T}, c::T) where {T<:SciBmad.TwissColumn} = collect(c)

# plot(da; delta=i): the grid of a DynamicAperture for deltas[i], the particles that survived in
# green and those lost in red, and the boundary
RecipesBase.@recipe function f(da::SciBmad.DynamicAperture; delta=1)
  q = SciBmad._da_plot_points(da, delta)
  xguide --> "x/sig_x"
  yguide --> "y/sig_y"
  RecipesBase.@series begin
    seriestype := :scatter
    color := :green
    label := "survived"
    q.alive
  end
  RecipesBase.@series begin
    seriestype := :scatter
    color := :red
    label := "lost"
    q.lost
  end
  RecipesBase.@series begin
    seriestype := :path
    color := :black
    label := "boundary"
    q.boundary
  end
end

end
