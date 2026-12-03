# Chooses the SciBmad of the distribution, before staging (.github/workflows/Release.yml):
#
#     julia --project=distribution distribution/meta/scibmad.jl latest|<version>|checkout
#
# `latest` is the newest registered version, `<version>` (e.g. 0.9.0) that registered version,
# `checkout` julia/ at the commit checked out (committed changes only). The packages of the
# SciBmad ecosystem take the newest versions that SciBmad allows; all others keep the versions of
# Manifest.toml (the patches in meta/patches are made for them), unless that SciBmad needs others.
using Pkg
ENV["JULIA_PKG_PRECOMPILE_AUTO"] = "0" # (staging compiles everything)

const ECOSYSTEM = ["AtomicAndPhysicalConstants", "BatchSolve", "BeamTracking", "Beamlines",
                   "FundamentalFrequencies", "GTPSA", "NonlinearNormalForm", "TPSAInterface"]

arg = only(ARGS)
scibmad = if arg == "checkout"
  root = abspath(joinpath(@__DIR__, "..", ".."))
  PackageSpec(url=root, subdir="julia", rev=readchomp(`git -C $root rev-parse HEAD`))
else
  Pkg.Registry.update()
  version = if arg == "latest"
    general = only(filter(r -> r.name == "General", Pkg.Registry.reachable_registries()))
    entry = general[Base.UUID("7bf6e793-a2ec-421f-8700-d1465381ee80")]
    maximum(keys(Pkg.Registry.registry_info(general, entry).version_info))
  else
    VersionNumber(arg)
  end
  PackageSpec(name="SciBmad", version=version)
end
# The versions of the ecosystem that SciBmad resolves to alone
project = Base.active_project()
Pkg.activate(temp=true)
Pkg.add(deepcopy(scibmad))
ecosystem = [PackageSpec(name=d.name, version=d.version)
             for d in values(Pkg.dependencies()) if d.name in ECOSYSTEM]
Pkg.activate(project)
specs = [scibmad; ecosystem]
try
  Pkg.add(specs; preserve=Pkg.PRESERVE_ALL)
catch err
  @warn "SciBmad needs other versions of packages outside its ecosystem" err
  Pkg.add(specs)
end
Pkg.status("SciBmad")
