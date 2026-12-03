# Developing SciBmad

This repository holds SciBmad in Julia and in Python, its documentation, and the SciBmad
distribution (a Julia with SciBmad and related packages precompiled, installed with conda).
See [GOVERNANCE.md](GOVERNANCE.md) for how the project is run and the rules for AI-assisted
contributions.

## Layout

| Directory | Contents |
|---|---|
| `julia/` | The Julia package SciBmad (`src`, `ext`, `test`, `benchmark`), registered in the General registry from this subdirectory |
| `python/` | The Python package `pyscibmad` (`import scibmad`), see [python/README.md](python/README.md) |
| `distribution/` | The conda distribution, see [distribution/README.md](distribution/README.md) |
| `docs/` | The documentation of both languages, see [docs/README.md](docs/README.md) |
| `examples/` | Notebooks in Julia and Python |
| `lattices/` | Lattice files used by the examples |

`python/` was the repository bmad-sim/PySciBmad and `distribution/` the repository
bmad-sim/SciBmad-Distribution until December 2026. Both moved here with their history; their
old pull requests are referred to as `bmad-sim/PySciBmad#n` and `bmad-sim/SciBmad-Distribution#n`.

## Working on the Julia package

Develop `julia/` (and, if you change them too, the other SciBmad packages) in an environment of
your own:

```bash
julia --project=myenv -e 'using Pkg; Pkg.develop(path="path/to/SciBmad/julia")'
julia --project=myenv -e 'using Pkg; Pkg.add(["Test", "GTPSA", "DelimitedFiles", "Random"])'
julia --project=myenv -e 'include("path/to/SciBmad/julia/test/runtests.jl")'
```

SciBmad's precompile workload takes several minutes. To turn it off while developing, put this in
the environment's `LocalPreferences.toml`:

```toml
[SciBmad]
precompile_workload = false
```

## Continuous integration

| Workflow | Runs on | Does |
|---|---|---|
| `CI.yml` | every PR, `main`, tags | Julia tests (lts and 1; Ubuntu, Windows), docs build and deployment |
| `Python.yml` | PRs that change `python/`, `julia/src`, `julia/ext`, `julia/Project.toml` | Python tests against `julia/` of the checkout |
| `Benchmark.yml` | PRs into `main` | `julia/benchmark/benchmarks.jl` with SciBmad of the PR and of `main`, in the job summary |
| `Release.yml` | release tags, PRs that change `distribution/`, by hand | builds the distribution, and for a release publishes it and the Python package (below) |
| `TagBot.yml`, `CompatHelper.yml` | after a registration, daily | tags releases, proposes compat updates for `julia/` |

## Making a release

A release of SciBmad is a release of the Julia package, the Python package and the distribution,
all with the same version.

1. In a PR, set the new version in all of these files:
   - `julia/Project.toml` (`version`)
   - `python/src/scibmad/_version.py`
   - `python/src/scibmad/_runtime.py` (`SCIBMAD_VERSION`; for a new minor version also
     `SUPPORTED`)
   - `python/src/scibmad/juliapkg.json`
   - `python/conda/recipe.yaml` (`version`; for a new minor version also the `scibmad`
     requirement)
2. After the PR is merged, register the Julia package by commenting on the merge commit:
   ```
   @JuliaRegistrator register subdir=julia
   ```
3. Once the General registry has merged the registration, TagBot tags the commit `v<version>`
   and makes a GitHub release. The tag starts `Release.yml`, which:
   - checks that the versions of step 1 all equal the tag (otherwise nothing is built),
   - builds the distribution with this SciBmad on five platforms (about an hour each),
   - publishes it to the `bmad-sim` channel on anaconda.org, deleting releases older than the
     previous one (the channel has room for two),
   - attaches its packages to the GitHub release, where every release stays downloadable,
   - publishes `pyscibmad` to PyPI and to the `bmad-sim` channel.

If a step fails, rerun the failed jobs of that run (Actions > Release). To rebuild the
distribution of a release, for example after a fix in `distribution/`, run the workflow by hand
on the release tag with a higher `build_number` and `publish` ticked
(see [distribution/README.md](distribution/README.md)).

Releasing a fix of the Python package alone, without a new SciBmad version, is not set up yet.

The workflow needs the repository secret `ANACONDA_API_TOKEN` (an organization token of
`bmad-sim` on anaconda.org with write access), and PyPI must list `Release.yml` of this repository
with the environment `pypi` as a trusted publisher of `pyscibmad`.
