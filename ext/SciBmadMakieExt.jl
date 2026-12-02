module SciBmadMakieExt
using SciBmad, Makie

# A column of a Twiss table is plotted as the vector of its rows (e.g. lines(tw.s, tw.beta1))
Makie.convert_single_argument(c::SciBmad.TwissColumn) = collect(c)

# plot(da; delta=i): the grid of a DynamicAperture for deltas[i], the particles that survived in
# green and those lost in red, and the boundary
Makie.@recipe DynamicAperturePlot (da,) begin
  "The index of the δ of `da.deltas` to show"
  delta = 1
end
Makie.plottype(::SciBmad.DynamicAperture) = DynamicAperturePlot
function Makie.plot!(p::DynamicAperturePlot)
  pts = lift((da, i) -> SciBmad._da_plot_points(da, i), p[1], p.delta)
  scatter!(p, lift(q -> Point2f.(q.alive...), pts); color=:green, label="survived")
  scatter!(p, lift(q -> Point2f.(q.lost...), pts); color=:red, label="lost")
  lines!(p, lift(q -> Point2f.(q.boundary...), pts); color=:black, label="boundary")
  return p
end

end
