
"""
    phase_trombone!(ele::LatElement; phi1=0.0, phi2=0.0, phi3=0.0, rf_on=true)

Makes `ele` into a phase trombone - a matrix expanded around the _current_ closed orbit
(at the time of calling this function) which applies a linear rotation in normal form
coordinates (which are also computed at the time of calling this function). Useful for
creating zero-length elements where the phase advance can be tuned without impacting the
linear optics. The `LatElement` must be in a `Beamline` in order to
use this function.

`phi1`, `phi2`, and `phi3` are the changes of the phase advances of the three normal modes, in
units of 2π (i.e. the changes of the tunes). The `LatElement` property `transport_map` is filled
with the corresponding phase trombone transport map, and `transport_map_params` with its parameters.
The first three entries of `transport_map_params` are `phi1`, `phi2`, and `phi3`, and can be
changed later to change the phase advances.

With `rf_on=false`, the normal form is that of the beamline with its RF cavities turned off (as
in `twiss`), and the map does not change δ. Use it if the beamline is analyzed without
synchrotron motion, e.g. for its chromatic functions with `twiss(…; rf_on=false)`: with RF
cavities on, the normal modes mix the transverse and longitudinal coordinates, and the map
then changes δ, so that the beamline does not have a coasting beam with its cavities off.

Spin tracking is NOT currently compatible with phase trombones.
  
!!! warn
    If the closed orbit and/or linear optics at `ele` are changed *after* calling 
    this function, then the phase trombone map is no longer valid.
"""
function phase_trombone!(ele::LatElement; phi1=0.0, phi2=0.0, phi3=0.0, rf_on=true)
  bl = ele.beamline
  i = ele.beamline_index
  tw = twiss(bl, base_cols=["index"], cols=["a", "x", "px", "y", "py", "z", "pz"], at=[i],
             rf_on=rf_on)
  a = SMatrix{6,6}(tw.a[i])
  ai = inv(a)
  ele.transport_map = _make_trombone_map()
  ele.transport_map_params = (phi1, phi2, phi3, a, ai, tw.x[i], tw.px[i], tw.y[i],
                              tw.py[i], tw.z[i], tw.pz[i])
  return ele
end

function _make_trombone_map()
  return (v, q::Nothing, p) -> begin
    # (π in the number type of the phase: 2*pi*p is Float64 for a Float32 p, which Metal can't
    # compute)
    nu1 = 2*(convert(float(eltype(p[1])), pi)*p[1])
    nu2 = 2*(convert(float(eltype(p[2])), pi)*p[2])
    nu3 = 2*(convert(float(eltype(p[3])), pi)*p[3])
    a   = p[4]
    ai  = p[5]
    x   = p[6]
    px  = p[7]
    y   = p[8]
    py  = p[9]
    z   = p[10]
    pz  = p[11]
    @FastGTPSA begin
      v1n = ai[1,1]*(v[1] - x) + ai[1,2]*(v[2] - px) + ai[1,3]*(v[3] - y) + ai[1,4]*(v[4] - py) + ai[1,5]*(v[5] - z) + ai[1,6]*(v[6] - pz)
      v2n = ai[2,1]*(v[1] - x) + ai[2,2]*(v[2] - px) + ai[2,3]*(v[3] - y) + ai[2,4]*(v[4] - py) + ai[2,5]*(v[5] - z) + ai[2,6]*(v[6] - pz)
      v3n = ai[3,1]*(v[1] - x) + ai[3,2]*(v[2] - px) + ai[3,3]*(v[3] - y) + ai[3,4]*(v[4] - py) + ai[3,5]*(v[5] - z) + ai[3,6]*(v[6] - pz)
      v4n = ai[4,1]*(v[1] - x) + ai[4,2]*(v[2] - px) + ai[4,3]*(v[3] - y) + ai[4,4]*(v[4] - py) + ai[4,5]*(v[5] - z) + ai[4,6]*(v[6] - pz)
      v5n = ai[5,1]*(v[1] - x) + ai[5,2]*(v[2] - px) + ai[5,3]*(v[3] - y) + ai[5,4]*(v[4] - py) + ai[5,5]*(v[5] - z) + ai[5,6]*(v[6] - pz)
      v6n = ai[6,1]*(v[1] - x) + ai[6,2]*(v[2] - px) + ai[6,3]*(v[3] - y) + ai[6,4]*(v[4] - py) + ai[6,5]*(v[5] - z) + ai[6,6]*(v[6] - pz)
      
      v1nn =  cos(nu1)*v1n + sin(nu1)*v2n
      v2nn = -sin(nu1)*v1n + cos(nu1)*v2n
      v3nn =  cos(nu2)*v3n + sin(nu2)*v4n
      v4nn = -sin(nu2)*v3n + cos(nu2)*v4n
      v5nn =  cos(nu3)*v5n + sin(nu3)*v6n
      v6nn = -sin(nu3)*v5n + cos(nu3)*v6n

      v1 = a[1,1]*v1nn + a[1,2]*v2nn + a[1,3]*v3nn + a[1,4]*v4nn + a[1,5]*v5nn + a[1,6]*v6nn + x
      v2 = a[2,1]*v1nn + a[2,2]*v2nn + a[2,3]*v3nn + a[2,4]*v4nn + a[2,5]*v5nn + a[2,6]*v6nn + px
      v3 = a[3,1]*v1nn + a[3,2]*v2nn + a[3,3]*v3nn + a[3,4]*v4nn + a[3,5]*v5nn + a[3,6]*v6nn + y
      v4 = a[4,1]*v1nn + a[4,2]*v2nn + a[4,3]*v3nn + a[4,4]*v4nn + a[4,5]*v5nn + a[4,6]*v6nn + py
      v5 = a[5,1]*v1nn + a[5,2]*v2nn + a[5,3]*v3nn + a[5,4]*v4nn + a[5,5]*v5nn + a[5,6]*v6nn + z
      v6 = a[6,1]*v1nn + a[6,2]*v2nn + a[6,3]*v3nn + a[6,4]*v4nn + a[6,5]*v5nn + a[6,6]*v6nn + pz
    end
    return ((v1, v2, v3, v4, v5, v6), q)  
  end
end