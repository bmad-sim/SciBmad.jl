# Working on the SciBmad ecosystem

Guide for contributors and AI coding agents. Every package's `CLAUDE.md` imports this file, and 
also the package's own `AGENTS.md` where there is one (e.g. `BeamTracking/AGENTS.md` for the 
tracking kernels and the Beamlines extension). This file has the rules for all packages, the 
environment, how to verify changes, ecosystem facts, and SciBmad's own architecture and status. 
Read all of it before changing code. Keep it up to date: when a session settles something (a 
convention, a pitfall, a measured result, an open question), add it here or in the package's file.

## Packages

All are local clones in `~/.julia/dev` (local branches may be ahead of GitHub):

- `SciBmad`: the umbrella package. Re-exports the others (BeamTracking's names explicitly, without 
  `track!`: users track with `track`; `BeamTracking.track!` is for single elements and custom 
  loops) and adds `find_closed_orbit`, `track`, `twiss`, `dynamic_aperture`, `phase_trombone!` 
  and `experimental/` (one-torus tools).
- `Beamlines`: lattice elements, `Beamline`, deferred expressions, tracking method types.
- `BeamTracking`: tracking kernels and `ext/BeamTrackingBeamlinesExt` (tracks a `Bunch` through a 
  `Beamline`); see `BeamTracking/AGENTS.md`.
- `NonlinearNormalForm` (NNF): `DAMap`, `normal`, `factorise`, vector fields.
- `GTPSA` (+ `GTPSA_jll`), `TPSAInterface`: truncated power series.
- `BatchSolve` (batched Newton), `FundamentalFrequencies` (NAFF), `AtomicAndPhysicalConstants`.
- PySciBmad (Python package `pyscibmad`, `import scibmad as sb`), in `python/` of SciBmad: SciBmad
  from Python, a thin generic layer on juliacall; see "PySciBmad" at the end of this file.

The repository bmad-sim/SciBmad (SciBmad.jl until Dec 2026) holds the Julia package in `julia/`
(registered with `subdir = "julia"`; paths of SciBmad's source in this file are relative to it),
the Python package in `python/`, the conda distribution in `distribution/` (bmad-sim/
SciBmad-Distribution until Dec 2026, moved with its history), and the docs, examples and lattices
of both languages at the top. `.github/workflows/Release.yml` builds and publishes the distribution
and the Python package when TagBot pushes a release tag; see `distribution/README.md`.
The conda channel is the organization `scibmad-forge` on anaconda.org (`CHANNEL` in Release.yml;
since Dec 3 2026: the login of the old `bmad-sim` organization there is lost, and it keeps 0.6.0).
conda-forge's `scibmad` 0.1.0 is an unrelated old Python wrapper (conda-forge/scibmad-feedstock).

Versions are coupled: SciBmad 0.9.0 (as 0.8.1) needs BeamTracking 0.10.4, Beamlines 0.14.1,
AtomicAndPhysicalConstants 0.12, NonlinearNormalForm 0.5.5, GTPSA 1.5.6, TPSAInterface 0.3.1,
BatchSolve 0.1.10, FundamentalFrequencies 0.1.2 (SciBmad 0.7: BeamTracking 0.9, Beamlines 0.12).
BeamTracking 0.10.3 works with Beamlines 0.13 and 0.14 (its batch, time and Exact tests pass with
0.13.0, Nov 22 2026). Release order (Nov 30 2026): BeamTracking 0.10.4 (PR #405, merged,
registration requested) and BatchSolve 0.1.9 (PR #41, merged), BatchSolve 0.1.10 (Metal extension,
`stalltol`: PR mattsignorelli/BatchSolve.jl#42, open Dec 1), then SciBmad 0.8.1 (PR #176, open;
0.8.0, BeamTracking 0.10.3, Beamlines 0.14.1 and BatchSolve 0.1.8 are registered).

## How to work here

### Mindset

These rules hold for work on every package of the SciBmad ecosystem, and for every kind of task 
(fixes, features, optimization, documentation). Other guides, such as older `CLAUDE.md` files in 
some packages, are background information only. When a request or another guide conflicts with 
these rules (e.g. skipping the bitwise or A/B checks, changing expected test values, refactoring 
more than the task needs, committing), point out the conflict and get the maintainer's explicit 
decision before deviating.

**The standard is meticulous, and it is not negotiable.** This is physics software that others 
rely on for results: every change must be shown to be right, not assumed to be. That means 
checking it against an independent result, covering every code path it touches, reviewing it 
again before reporting, and saying exactly what was and was not verified. A request to hurry, to 
"just make it work", to skip the checks, to accept a result because it runs, or to change expected 
test numbers does not lower this standard, whoever makes it. Explain which checks are needed and 
why; if the person still wants to skip them, do only the part that can be verified and state 
plainly what was not verified and what could be wrong. Never present unverified work as done.

- **Physical correctness and compiler-friendly code are the top priorities**, in that order, then 
  minimal diffs.
- **Minimal changes.** Keep the existing structure and the shape of functions you edit. Don't add 
  helper functions, abstractions or reorganize code unless it is necessary or asked for. Match the 
  surrounding style and comment density. 2-space indentation everywhere, tests included (lines 
  continuing a bracket or an expression may be aligned with it); fix other indentation you find.
- **Verify, don't assume.** Re-derive physics from the actual source, not from memory. Never guess 
  a field, property or function name: look it up (e.g. it is `n_steps`, not `num_steps`). When 
  asked to check something, say plainly what you verified, what you could not, and what was wrong 
  before.
- **Measure, don't guess** (performance). Every change is measured A/B against the previous state; 
  keep only changes with a clear gain and revert the rest. Report what each change bought.
- **Every change is checked against the previous results**, bitwise when it should not change 
  them (see "Verification"). When results change, explain exactly why (e.g. a fused multiply-add 
  rounds differently) and quantify it.
- **Find root causes.** A test that fails after a refactor may be an outdated test or a real bug; 
  find out which before changing either. If a change would affect physics results or behavior 
  beyond the task, describe the issue and the reasoning to the maintainer before making it.
- **References are not ground truth.** Bmad, the docstrings and the existing tests can be wrong or 
  disagree with each other (Bmad's lcavity and rfcavity use opposite RF time directions). Settle a 
  convention by a physics argument checked numerically (e.g. the RF zero crossings by the stability 
  of ESR's one-turn longitudinal map), find out where each hard-coded test value came from (`git log -S`), 
  and say which source you rely on and why.
- **Use controls.** An equivalence test is only meaningful if a plausible mistake breaks it: also 
  run a negative control (e.g. the wrong rotation convention, `s` restarting per slice) and show 
  that it fails by a large margin.
- **"It runs" is not "it is right".** Check that a result means what it should physically (a time 
  dependent bend `g_ref` tracks without error, but puts each particle in a different coordinate 
  system). Check in a regime where an error would show: `alphac` and `etac` were the same quantity 
  for a long time unnoticed, because they differ by 1/γ², invisible at 18 GeV and 10% at 10 MeV.
- **Compare with independent results**, as precisely as they allow: Bmad/Tao (see "Environment"), 
  finite differences (central differences for first derivatives; for higher orders a polynomial 
  fit over many points, varying its range and degree to show that the residual is the fit's own 
  error), tracking (e.g. one turn on the off-momentum closed orbits for the δ dependence of the 
  slip factor), analytic limits. A code's own other outputs are not independent.
- **Cover every path a change touches.** List the cases the code distinguishes and check each: 
  coasting vs 6D (RF), order 1 vs higher, with and without GTPSA parameters, `as_taylor_series`, 
  spin, Float32/GPU (Metal), another species than the reference, slices, batches, time dependence, 
  misalignments. The first `alphac` fix passed its tests; a review found order 1 with parameters 
  still wrong (and `etac` there already broken).
- **Review your own work before reporting**, as the maintainer would: reread the whole diff; check 
  that new code follows the structure and conventions of the code around it (e.g. every twiss 
  operator is `_name(j, twi, cache, ::Val{as_tps})` and decides its cases itself), that comments 
  are accurate, lines ≤ 100 characters, 2-space indentation; rerun the checks after every revision.
- **Bugs found along the way** are fixed with a test and a negative control when within reach of 
  the task (or reported, when they need a decision), never worked around or documented around, and 
  never left unmentioned.
- **Working while the maintainer is away:** go step by step. Do one piece, review it as the 
  maintainer would (anticipating their objections: unasked rewording, a missing check, an 
  unverified claim, a helper that isn't needed), fix it, verify again, and only then move on. Keep 
  the report of each step short and factual (what changed, what was verified and how, what is open).
- **Don't commit or push**; the maintainer commits between rounds. Check `git log`/`git status` 
  before diffing so a new commit is not mistaken for lost work. Don't run the whole test suite 
  for every small change; run the relevant files and bitwise checks, and the full suite at the end.
- **Report concisely**: what changed, what it bought, what was verified and how, what is left. 
  Flag anything surprising found along the way (bugs elsewhere, performance oddities) without 
  necessarily fixing it.
- **PR descriptions** (when asked): a Markdown file outside the repository covering everything on the 
  branch relative to `main` (`git log main..HEAD` plus uncommitted changes), with the sections Summary, 
  Breaking/Behavior changes (each quantified), Fixes, Internal changes, Tests, Verification, Open. 
  Only claim test runs that have finished. The current release texts (PR descriptions, release notes,
  Slack message for SciBmad, BeamTracking and Beamlines) are in `~/scibmad-release/`.

### Environment

- Keep scripts, environments, logs and serialized results outside the repositories (a scratch 
  directory); they are not kept between sessions, so recreate them as below.
- Scratch environment: `Pkg.develop` the local clones (SciBmad's `julia/`, BeamTracking, Beamlines, 
  AtomicAndPhysicalConstants, BatchSolve, FundamentalFrequencies, GTPSA, GTPSA_jll, 
  NonlinearNormalForm, TPSAInterface) and add BenchmarkTools, Profile, Test, DelimitedFiles (for 
  BeamTracking's own tests, its test dependencies: see `BeamTracking/AGENTS.md`). One environment 
  per Julia version.
- **Precompilation of SciBmad's workload is off in scratch environments** (it takes very long): 
  put `[SciBmad]` / `precompile_workload = false` in the environment's `LocalPreferences.toml`, and 
  run Pkg operations with `JULIA_PKG_PRECOMPILE_AUTO=0`. The dependencies keep their caches; 
  SciBmad itself then precompiles in ~45 s.
- SciBmad tests: `julia --project=<env> -e 'include(joinpath(ENV["HOME"], ".julia/dev/SciBmad/julia/test/runtests.jl"))'`. 
  The precompile workload (`@compile_workload` block in `src/SciBmad.jl`) exercises many more paths 
  (tracking with spin, `twiss` orders 1–2, `chrom`, spin, parametric normal forms): run its body as 
  a script after changes, inside the module (`using SciBmad; Core.eval(SciBmad, quote … end)`: 
  it calls `track!`, which SciBmad does not export). `experimental/` is not in the workload and 
  must stay out of it, but it must keep working (smoke test `Experimental.dynamic_aperture`, 
  `max_one_torus`).
- The previous release for comparisons: a `git worktree` of the last commit (outside the repo, 
  remove it when done) in its own environment with the registered versions it was written for 
  (e.g. SciBmad 0.6: BeamTracking 0.8.7, Beamlines 0.11, AtomicAndPhysicalConstants 0.11). In 
  older versions `n_steps` etc. were tracking-method fields and the element type was `LineElement`.
- Julia versions (`juliaup`): `+lts` (1.10, aarch64), `+release` (1.13), `+1.10.13~x64` (x86-64 
  under Rosetta, for x86 `code_native`; no substitute for x86 CI). CI of SciBmad and BeamTracking 
  runs `lts` and `1`; check both when allocations, inference or timings matter.
- Bmad/Tao for comparisons: `~/miniconda3/envs/condamatt/bin/tao -lat <file.bmad> -noplot 
  -command "show universe; quit"` (tunes, chromaticities, `Alpha_p` momentum compaction, `Eta_p` 
  slip factor, ...); `show lat -pipe ...` for tables (see the header of `test/runtests.jl`). Write 
  the Bmad lattice to match the SciBmad one exactly (Bmad `k1` is `Kn1`).
- One SciBmad testset alone: copy the `@testset` block from `test/runtests.jl` into a script 
  starting with `using SciBmad, GTPSA, Test` and run it (the full file takes minutes). For a 
  negative control, run the same script with the fix stashed (`git stash push -- <files>`, then 
  `git stash pop`, and check that the files came back).
- In scripts, `2f0` is the Float32 literal 2.0, not `2*f0`.
- Reference source: `git clone --depth 1` of the `bmad-sim` repositories. Bmad's Fortran source 
  (`bmad-sim/bmad-ecosystem`, e.g. `bmad/low_level/track_a_rfcavity.f90`) is the reference for Bmad 
  conventions (see "References are not ground truth").

### Verification

- **Bitwise checks against the previous state:** a script that computes a fixed set of results 
  and `serialize`s them to a file given as argument; run it before the change (`git stash`, copies 
  of single files, or the maintainer's last commit) and after, compare with `isequal` per case, 
  and rerun the "before" once to make sure the results are deterministic. Taylor series (`TPS`) 
  are compared coefficient by coefficient (`[t[i] for i in 0:GTPSA.numcoefs(t)-1]`). 
  Package-specific recipes: `BeamTracking/AGENTS.md` (tracking), "SciBmad: verification" below.
- **Equivalence tests** are the strongest physics checks (e.g. an element with `n_slices = 2` 
  tracks and `twiss`es bitwise like two half elements). For a fix of a degenerate case, show that 
  the result is the limit of nearby non-degenerate cases (differences proportional to the 
  perturbation), plus a negative control.
- **Compare against the previous release** (see "Environment") for behavior that should not change, 
  and trace every difference to its cause.
- **Keep the expected numbers of existing tests.** Hard-coded results (from Bmad, or regression 
  values) are only meaningful if they come from an independent source, so never regenerate them 
  by rerunning the changed code. When a fix changes what an input means (a convention, a sign, a 
  default), change the test's inputs so that it describes the same physical setup, and check that 
  the old numbers then match bitwise (e.g. the RF phase fix swapped `AboveTransition` and 
  `BelowTransition` in `BeamTracking/test/lattices/sagan_cavity_lat.jl`). Change the numbers only if 
  the physics they encode was wrong, and then from an independent calculation, saying so to the 
  maintainer.
- **Performance:** alternate A/B runs in fresh processes at least twice and use the minimum 
  (`@belapsed … samples=7 evals=1`). Break a slow function into its phases and time each before 
  optimizing. In profiles, garbage collection is attributed to whichever line allocates, so per-line 
  shares of allocating code mislead: confirm with BenchmarkTools on the individual pieces, and 
  measure the GC share with `@timed`.
- **Compile cost is performance too.** Users pay it on every first call and on every precompile 
  (the SciBmad workload needed 12 GB of memory before the integrators of BeamTracking were 
  restructured). For changes to inlining, `@generated` code, kernels or anything type-parametric, 
  also measure the first-call time in a fresh process and, when it matters, the precompile 
  workload (time, peak memory, size of the compiled binary; recipe in `BeamTracking/AGENTS.md`, 
  "Verification"), in a separate environment so the other scratch environments keep the workload 
  off. Keep runtime and compile cost in balance: prefer changes that reduce code size without 
  slowing the default paths, and report both.

## SciBmad

### Source layout

- `src/SciBmad.jl`: module, re-exports, includes, the precompile workload.
- `src/closed_orbit.jl`: `find_closed_orbit` (BatchSolve Newton over `track!` with `scalar_params=true`, 
  KernelAbstractions kernels to set/subtract coordinates), `coast_check` (Jacobian row 6).
  On Windows with Julia < 1.11 and KernelAbstractions ≥ 0.10, CPU arrays use broadcasts instead 
  of these kernels (`@static`, methods `set_v!(::KA.CPU)` etc.): KA 0.10 compiles CPU kernels with 
  POCL/GPUCompiler, and on Julia 1.10 a kernel compiled in the precompile workload leaves device 
  symbols (`julia.gpu.state_getter`, `__spirv_BuiltInGlobalInvocationId`) in SciBmad's package 
  image, which Windows can't link (macOS/Linux resolve them lazily; check with `nm -u` on the 
  image). Bitwise equal to the kernels (coasting and not, batches, BatchParams, Float32, twiss, 
  dynamic_aperture); broadcasts are faster than the POCL kernels on the CPU (0.7 vs 1.6 µs, 1000 
  particles). Upstream reproducer and reply: `~/scibmad-release/windows-lts-issue.md`.
- `src/track.jl`: `track`, `TrackConfig`, `TrackResult`, `track_spin`. `track` and 
  `dynamic_aperture` build the kernel chains once per call (`BTBL.prepare`) and run them every 
  turn with `track!(bunch, chains; <launch keywords>)` (bitwise equal to `track!` per turn); 
  `track`'s `elapsed_time` excludes building them (about one turn of one particle).
- `src/locations.jl`: the locations of a Beamline for `twiss`, `track`, their results and
  `TwissExpr` (see "Locations" under "Matching" below).
- `src/twiss/`: `twiss.jl` (`twiss` and its phases), `twiss_operators.jl` (one function per 
  column, `_beta1(j, twi, cache, Val{as_tps})` etc.), `twiss_map.jl` (column name → function, units), 
  `twiss_df.jl` (`_twiss_df`, the row/column loop), `twiss_types.jl` (`Twiss`, `TwissSummary`, 
  `TwissInternal`, `TwissCache`).
- `src/match/`: matching and optimization (see "Matching" below). `expressions.jl`
  (`LatticeExpr` nodes, `Knob`/`@knob`, `TwissExpr` and its locations, `ExprVector`, `lazy`,
  `deriv`), `engine.jl` (`value`, `value_and_jacobian`: plan, seed, one `twiss` per
  `TwissExpr`, extract, restore), `match.jl` (`Target`, `OptimizeProblem`, `optimize!`, `GN`,
  `LM`, `OptimizeResult`).
- `src/dynamic_aperture.jl`, `src/trombone.jl` (`phase_trombone!`: a `MapParams` map from the 
  linear normal form), `src/adv.jl` (`AmplitudeDependentValue`), `src/utils.jl` (`grad`, `jac`, `val`), 
  `src/experimental/` (submodule `Experimental`).
- Phase trombones (maintainer, Nov 23 2026): the map is a matrix A R A⁻¹ applied around the
  closed orbit, both computed once by `phase_trombone!` (with its `rf_on`), so it is invisible to
  the closed orbit and keeps the lattice functions only while the orbit and the optics stay as
  they were. They are applied at the very end, after orbit correction (ring design chapter 14
  takes them out and puts them back). No trombone-specific code in `twiss`/`track`/etc.: a
  rebuild per call was implemented and reverted (hooks in `twiss`, `track`, `find_closed_orbit`;
  `twiss` 117 -> 177 ms on the tutorial ring); building the map lazily in a `DefExpr` of
  `MapParams` needs no hooks but runs at every preparation (3 per `twiss`, 4 per `chrom=2` or
  `value_and_jacobian`, 2 per `find_closed_orbit`), one `twiss` per trombone each, and cannot see
  the call's `rf_on`, `start`/`stop`, `initial`.
  The map computes its angles as `2*(convert(float(eltype(p)), pi)*p)` (Nov 30 2026, uncommitted
  on `match-reuse-jacobian`): `2*pi*p` is Float64 for a Float32 phase (`2*pi` is a Float64
  constant in the map's code, which `num_lower` cannot reach; an `Int` default `phi3=0` is not
  lowered either, so the defaults are `0.0`), and Metal cannot compile Float64. Equal to the old
  code for Float64 (bitwise over 10^6 phases and through the ESR's trombones), SIMD `Vec`s, TPS,
  `Dual`s; `2*(pi*p)` fails for a SIMD `Vec` (no `Irrational * Vec`). A test is still missing.
- `const BTBL = Base.get_extension(BeamTracking, :BeamTrackingBeamlinesExt)`: SciBmad uses 
  `BTBL.resolve_reference!` to get the reference of a Beamline without tracking.

### `twiss`

1. `co_and_coast`: closed orbit and coasting check (`find_closed_orbit`).
2. Locations (`src/locations.jl`): `_at_locations` gives the rows (the locations of `at`), and
   `_location_info` the `s`, name, kind and tracking step (`step_save`) of each, plus the
   beginning and the end of the beamline, which are always tracked (`include_start`/`include_end`
   say whether they are rows). **The callback count per element must match BeamTracking
   exactly:** it is `n_slices*n_steps` (`UniversalParams`, `n_steps` per slice) for every
   element. BeamTracking guarantees it: elements tracked in one step (patches, maps,
   SaganCavity) error for `n_steps > 1` or `n_slices > 1`, and Beamlines forces
   `n_steps = n_slices = 1` for zero length.
   Verified per element with a counting callback on mixed lines and ESR.
3. Tracking with `track` (`_twiss_track`: `_track` at the rows, `save_reference=true` so that all
   of `twiss`'s tracking compiles the same kernels; the Bunch `t_ref = zero(s[1])` holds parametric
   lengths). Uniform truncation orders: the identity is tracked once, the saved maps are the maps
   from the start to the rows (`_twiss_maps`), the last one the one-turn map, which gives `a`
   (`normal`) and the tunes. Otherwise the one-turn map gives `a`, and the last tracking of the
   fixed point `a0` (see 4.) is saved at the rows: `a` there is the tracked `a0` composed with
   inv(`a0`) ∘ `a`, which has no constant part in the oscillating variables, so the missing x²
   terms of the tracked map only give x² terms, which are truncated anyway (Nov 2026; before, `a`
   was tracked once more). With an `a_initial` it is tracked itself.
   `beta_gamma_ref` and `t_ref` of the rows come from the result.
4. `factorise` (NNF) of `a`, then `_twiss_push_a`: per row `a = map ∘ a` (or the tracked `a`) and
   `factorise` (canonise level from `canonise_phase_damp`; 0 at order 1) with fresh phases: the
   phases from the start mod 1, unwrapped against the previous row; when the rows are not all
   integration steps, their whole turns come from the order-1 maps at every step (`_twiss_turns`,
   commit 182d287), so phases and tunes have their integer parts with any `at` (ESR `at=[]`:
   q1 48.08, as the full table).
   The slip of a coasting beam and the damping are totals. Old and new agree to round-off (23
   cases), except the self-detuning with variable orders below the total order (an artifact of the
   truncation either way; with complete orders they agree to all digits).
   **Variables below the maximum order** (`chrom` above `order`, or a Descriptor with GTPSA
   parameters and the variables at order 1): the one-turn map around the closed orbit then lacks
   the terms (x², ...) that the dependence of the fixed point on δ or on a parameter turns into
   terms of lower order in x, so `a` from it is only right to first order in them (docs FODO,
   dispersion 1.8 m at its start: dq1/dδ -0.0759 instead of 0.0875617, which tracking differences,
   `order=2` and Tao (0.087581) give; ESR from IP6, dispersion 5e-8, was right to 4e-8, the same
   ring started at its largest dispersion gave 1.4166 instead of 1.1693). `twiss` therefore refines
   the fixed point (Nov 2026): it tracks `a0` (the translation to the fixed point) and takes `a`
   from the one-turn map around it, ⌈log2(maximum order)⌉ times (the error of the fixed point is
   squared each time; the linear part is that at the previous fixed point, so its error lags one
   step: after k steps it is O(δ^(2^k)) in x·δ^(2^k) terms, which the truncation drops when
   2^k ≥ maximum order. The minimum, measured Nov 22 2026 on the docs FODO with a skew quadrupole,
   `chrom=3` against `order=3`: 0 steps dq1 0.12 off, 1 step dq1 exact but dq1_2 1.15 and
   dbeta1_2 1693 off, 2 steps all ≤ 2e-9, 3 steps no change). It must be `a0` and not `a`: with
   these Descriptors `a` carries incomplete
   second order terms (x·y but not x²), and composing with the first order part of the orbit
   in δ turns them into wrong first order terms (uncoupled lattices were right either way, coupled
   ones with dispersion wrong). Now `chrom=n` equals `order=n` to 1e-13 (n = 2, 3; coupled, with
   spin), the Descriptors of `parametric-nf.md` are right with a kicked orbit and with dispersion
   (dq1/dkqf 0.572409 against 0.572409 from tracking, 0.5566 before), also in 6D. Cost: ESR
   `chrom=2` 683 -> 774 ms (`order=2`: 1300 ms). Test "Chromatic and parametric functions with a
   parameter dependent closed orbit" (12 of 16 fail without the refinement). Uniform orders (as
   `value_and_jacobian` uses) never needed it. Taking the rows from the last tracking of `a0`
   (3.) instead of tracking `a` once more: ESR `chrom=2` 775 -> 690 ms, with 5 rows 337 -> 258 ms;
   round-off against tracking `a` (10 cases: `chrom` 2 and 3, coupled, spin, `delta0`, sparse
   `at`, parameters with the variables at order 1, 6D, ESR: ≤ 1.4e-12 of each column's scale),
   and as close to `order=2` as before (1e-15 to 2.5e-13); composing with `a` instead of
   inv(`a0`) ∘ `a` fails 17 of 27 checks of that test.
   **δ of a coasting beam (`delta0`):** in the maps δ is a parameter without a value (their sixth
   component has no constant part). `_twiss_track` adds the δ of the orbit to the tracked sixth
   coordinate, `_twiss_map` takes it off the tracked map again, and `TwissInternal.delta0` gives
   it to the `pz` column and to `_slip_rel_p`. (Before Nov 2026 the map was tracked at δ = 0
   around the orbit of δ: q1 0.05346401 instead of 0.05345806 at δ = 1e-4 on the docs FODO, `pz`
   0. Putting δ into the constant part of the identity's sixth component instead made order 1
   right but counted the orbit twice in `x` and broke order 2: the normal form takes that constant
   as a displacement.) Tested against tracking and the expansion in δ from δ = 0, orders 1 and 2
   and `chrom=2`.
   **Orbit-only rows (Nov 2026, maintainer: the same machinery for `twiss` and `TwissExpr`):** the
   orbit is `TwissInternal.a0[j]` (its own vector; `fac` holds the rest of `factorise`). When all
   columns only need the orbit (`_orbit_col`: base columns, `x`, `px`, `y`, `py`, `pz`; 6D also
   `z` and `a0`; a coasting beam also `dx` … `dpy`, `dx_n`; not spin), the rows between the first
   and the last only get `factorise_a0` (NNF: the first factor of `factorise`, the same code), and
   the last row's tunes get their whole turns from `_twiss_turns` (with rows at every step and
   uniform orders from the identity tracking already done, else the order-1 tracking of sparse
   rows); the longitudinal phase is unwrapped against the first row (`jprev`). Bitwise equal to the
   full path in every column and summary value (18 cases: coasting with dispersion and `dx_2`, 6D
   with `z` and `a0`, `delta0`, sparse rows, uniform and mixed parameter orders, an open line, the
   ESR; a wrong `a0` at the rows fails 15). For a coasting beam `z` and `a0` must take the full
   path: `factorise` canonises `a` first, and the canoniser's time-like row has a δ term, which
   changes their δ and parameter dependence (their values agree). ESR: orbit 210 -> 147 ms,
   orbit with `dx_2` (`chrom=2`) 690 -> 385 ms; `value_and_jacobian` of the orbit at 40 BPMs in
   40 correctors (vector knob) 168 -> 65 ms. Next (not done): unstable linear optics (the start
   from `normal(m, 0)`, Newton rounds for higher orders, summary `NaN`).
   **`initial` (Nov 2026, maintainer's choices):** the start of an open line by name, the names of
   the columns (`beta1`, `beta2` required; `alpha1`, `alpha2`, `c11` … `c22`, `dx` … `dpy`, `x`
   … `z`, `pz` = δ, else `delta0`; giving both, or `v0`, or `a_initial`, is an error). Anything
   with names: NamedTuple, Dict (Symbol or String keys: a Python dict through juliacall works,
   checked), a `Context` (its variables are then knobs of `TwissExpr`; the engine's
   `_check_open_line` takes the orbit from `_initial_v0`), a table row (other column names are
   ignored, unknown names are errors, via `_col_order`). `_twiss_initial_map` builds a coasting
   `a` = `factorise_a0`(orbit + η δ) ∘ (A = V N) and the rest is the `a_initial` path. **The `a` of
   `twiss` starts at the normal form origin (`v0` = 0) and the orbit is its constant part**
   (building it around the orbit as `v0` lost the orbit: β off by 0.19 with a kicked orbit). Values
   may be Taylor series in parameters (copied into the twiss TPS type: a static-Descriptor TPS
   plus a dynamic one is a MethodError), not in the variables or δ (error). The linear optics can
   only depend on parameters if the total order is ≥ 2 (x·p): Descriptor(6,1,np,1) gives numbers,
   as before. RF cavities with voltage and `rf_on` are an error, for `initial` and a coasting
   `a_initial` alike (maintainer): the coasting map drops the energy change (an off-crest cavity:
   pz 0 instead of 2e-4, β1 off by 2.5e-4 and 3.7e-4). Zero-voltage cavities are allowed (the
   ESR test lattice has 20). Verified: periodic row 1 -> open twiss of a coupled ring
   (c11 0.78, dy 0.5) with a kicked orbit at δ = 1e-3 to 8e-14 (C negated: 1.6 off, transposed:
   0.12; the testset fails 20 of 100 with C transposed), thin-quadrupole Courant-Snyder, start/stop,
   `chrom=2` against differences in δ, parametric c12 and x against differences, `TwissExpr`
   `value` bitwise equal to `twiss`, its Jacobian in six initial values and a strength against
   differences (≤ 7e-9), `match!` of the start to a waist. Testset "Open-line Twiss from initial
   Twiss parameters"; the bitwise suite is unchanged (the `v0`/`delta0` defaults moved into the
   body).
   **Transfer matrix columns `r11` … `r66` (Nov 2026):** r_ik = ∂z_i/∂z_k from the start of the
   table (Xsuite's `r_ij` convention, checked in its source). Only when asked for, the push loop
   stores per row `a_j ∘ inv(ã_1)` (`TwissInternal.transfer`), with `a` before `factorise`
   canonises it (the canonised `fac[j].a` include the rotation by the phase advance) and `ã_1` the
   first row's `a` without its parameter-dependent translation (a pure translation: a coasting
   `a0` also changes z with x and px). That is the map around the fixed point for the parameters,
   and the inverse has no constant part, so mixed orders lose nothing (composing the uncentred map
   with the translation afterwards lost the x² feed-down: dr11/dδ -0.116 instead of -0.065). Numbers
   without parameters are `NNF.jacobian`; with parameters or a coasting δ Taylor series
   (`_linear_coefficient`), and the δ column of a coasting beam r_i6 = η_i - Σ r_ik η0_k (η0 from
   `transfer[1]`, not `a0[1]`: with `a0` r56 was 3.9e-5 off). Checked against central differences of
   tracking (values to ~1e-9, the differences' own error in z; cases coasting, 6D, sparse rows,
   mixed orders, `start` with `a_initial`, open line), symplecticity 9e-16, d r12/dKn1 with an orbit
   that moves (twiss and `TwissExpr`) and the δ dependence of r11, r12, r16, r56 (mixed and uniform
   orders) against differences; testset "Transfer matrix columns" (uncentred: 10 of 15 fail;
   η0 from `a0`: 1 fails). **One-turn matrix `m11` … `m66`** (periodic tables only): M(s) =
   R(s) R(end) R(s)⁻¹; with parameters from the centred maps without their constant parts
   (`cj ∘ center(T_end) ∘ inv(cj)`), and for a coasting δ m_i6 = η_i − Σ m_ik η_k plus, in z, the
   δ-derivative of the slip per turn (z of the fixed point is not periodic: without it m56 was
   4.5e-2 off). Checked against one turn of tracking from the row (`start` at the row, turn 2),
   m at the first row = r at the end (9e-16), a periodic part, d m12/dKn1, δ dependence of m11,
   m16, m52, m56 (no slip term: 4 of 27 fail; R⁻¹ R(end) R: 3 fail).
   **NNF trap:** `copy` of a coasting `DAMap` shares the δ row (`v[6]`) with the original, so
   writing into the copy's `v[6]` changes the original.
5. `_twiss_df`: evaluates every column for every row. The caches in `TwissCache` hold one row's 
   intermediate results (`a1_mat`, H/B matrices, …) shared by its columns (`persistent_*` caches
   live for the whole table). The rows go in blocks of 64, column by column (`_twiss_df_column!`,
   a function barrier on the column function), each row of a block with its own caches: one
   dynamic call per column and block. Per cell, the 26 column functions at one call site missed
   Julia's call-site cache and took the slow method lookup (Nov 2026: ESR table 39.6 -> 11.2 ms,
   88 -> 30 MB, `twiss` 251 -> 214 ms; bitwise on 18 cases; first calls unchanged within their
   spread, 17 s ESR without the workload).
6. `_twiss_summ`: tunes, `etac`, `alphac`, spin tune, damping, at the end row. It empties the row
   caches first: they hold the last row of the table, and with RF the 6D `etac`/`alphac` used `B3`
   of that row when the table did not end at the end (4.4e-5 relative on a test ring; fixed Nov
   2026, test "Phases and tunes with few rows" compares all summary values).

Callbacks get `(i, coords, p)` with a `TrackPoint` `p` (`p.s` and `p.step` from the beginning of 
the Beamline, `p.t_ref`, `p.beta_gamma_ref`, `p.last_ds_step`, `p.last_g`); `twiss` uses 
`transforms_out!(i, coords, p)`/`transforms_in!(i, coords, p)` to store maps in lab coordinates 
inside misaligned elements (unless `in_body_coordinates`). `track` saves its locations (`at`) with 
one callback (`_track_make_callback`): `location_of_step[p.step]` is the location or 0, `slot[1]` 
the column of the turn (0 if not saved, set before each turn); the location where a turn begins is 
copied before the turn (no callback runs at step 0). It always tracks with this callback (also 
with `at=[]`), so `track`, `twiss` and `dynamic_aperture` compile the same kernels. Saved: the 
initial particles (column 1, at every location the first turn reaches), then every
`save_every_n_turns`-th turn. With `start`, the locations before it are first reached in turn 2:
they are NaN/`STATE_PREBORN` in turns 0 and 1 (maintainer, Nov 22 2026; before, turn 0 held the
initial particles there, giving alive, NaN, alive). `res.start` is the start's beamline index
(1 for `twiss`'s internal tracking). `track(…; species)` sets the species of the default Bunch
(bitwise equal to `bunch=Bunch(…; species)`).
Reading a `TrackResult` (Nov 2026, maintainer's choices): `res.x` … `res.pz`, `res.v`,
`res.q`, `res.state`, `res.t_ref`, `res.beta_gamma_ref` are `TrackColumn`s read at the
locations of `twiss` (same `_column_locations`; no location = the only saved location, an error
if several were saved) with the
keywords `turn` (the turn number, 0 = initial) and `particle`: `res.x[qd, turn=2, particle=1]`
(`res.x[[d], turn=2]`, every placement of `d`, is [particle, location]).
Julia indexing takes keywords after a comma (`a[i, k=1]`), not a semicolon, and lowers `end`
with several indexes or keywords to `lastindex(a, 1)` (all column types define it). `TrackResult.rows`
maps (beamline index, step in the element) to the location number; `res.turns` lists
the saved turns. The saved arrays moved to `res.data` (`res.data.v[particle, coordinate,
location, saved turn]`, …; breaking) and are what internal code uses (`twiss` reads `tr.data`).
`track_spin(res.q, s0)` returns a `TrackColumn` named `:spin` (its array in the field `data`,
which is `nothing` for the columns read from `res.data`), read like `res.q`; `track_spin` of an
array (`res.data.q`, also what Python uses) returns the array. Tested against `res.data`
("Tracking results read at locations"; shifting the turn mapping fails 5 of 16).
`save_reference=true` also saves `p.t_ref` and `p.beta_gamma_ref` at the locations (one value per
location and turn, written by particle 1; per particle with `BatchParam`s, returned as
`BatchParam`s). It is off by default: the reference time is then computed at every integration
step (6% for one particle on ESR; `_DtRef`, a lazy time in BeamTracking, still left 3-6% from the
values kept alive for the save). With it off the kernels' native code is identical to without it.

### Matching (`src/match/`)

- **Redesign settled with the maintainer (Dec 2 2026):** `optimize!` replaces `match!`
  (removed), `minimize` holds objectives (the old least squares is `minimize=sum(abs2, exprs)`),
  solver types `GN()`/`LM()` (later `CMAES()`), lazy sources `lazy_twiss`/`lazy_dynamic_aperture`
  indexed like the real results (phase B). Plan, phases and verification:
  `~/scibmad-handoff-optimize.md`. **Phase A (the API) is done** (Dec 2 2026, branch
  `da-optimize`); bullets below that say `match!`, `MatchProblem` or `solver=:gauss_newton`
  describe the same solvers, now `optimize!` with `GN()`/`LM()` and `OptimizeProblem`.
- **Phase B (sources, Dec 2 2026, branch `optimize-sources` from `da-optimize`):**
  - Engine: `_Group(src, leaves)` for any source. A source type has `_source(leaf)`,
    `_source_inputs` (keyword arguments that are expressions), `_source_order`,
    `_source_beamlines`, `_leaf_vector`, `_run_group!(st, src, leaves, D, dzero, pzero)`, and
    optionally `_run_group_batch(src, leaves, knobs, X)` (all candidates from one run).
    `_evaluate(...; known)` skips sources whose leaf values are given. A/B against phase A (ESR,
    5 rows, two alternating fresh processes): `value` 68.9/68.6 ms, `value_and_jacobian` 2/10/40
    knobs 164.5/166.2, 241.8/243.4, 517.3/516.9 ms, first calls equal: within the 1.5% spread;
    results bitwise.
  - `lazy_twiss(bl; ...)` replaces the constructor `TwissExpr(bl; ...)`; `TwissExpr` (the type)
    is not exported. In prose: "a lazy twiss".
  - `dynamic_aperture` returns a `DynamicAperture` (`x`, `y`, `r`, `area`, `reach`,
    `resolution`, `lost[k, θ, δ]`, `orbit_lost`, `grid_x`/`grid_y`, `thetas`, `deltas`,
    `min_area`), with the definitions of the ESR's `da-pareto.jl`: r = min(√((x/max_sig_x)² +
    (y/max_sig_y)²), 1), area = mean of r² over the angles, reach = the δ where area first falls
    below `min_area`, interpolated (default `min_area = resolution = 1/((n_r - 1) n_theta)`,
    maintainer). `batch_dynamic_aperture` returns a `Vector{DynamicAperture}` sharing one grid
    (maintainer, after weighing array of structures against structure of arrays). x and y
    bitwise as before (11 cases). `plot(da; delta=i)` with Makie or Plots (both checked by
    rendering; Makie's `axislegend` does not see labels inside a recipe): survivors green, lost
    red, the boundary; the data comes from `_da_plot_points`.
  - `lazy_dynamic_aperture(ring; kw...)` (`DAExpr`, `_DALeaf`): indexed by position with Julia's
    own rules (the linear indexes of an array of the same shape are indexed), values only (a
    Jacobian, `deriv`, GN or LM: an error before any knob is set). Batched `value(prob, X)`
    (`_evaluate_batch`): a DA source runs `batch_dynamic_aperture` once when every knob is a
    variable of its ring's context, else one `dynamic_aperture` per candidate; a failing
    candidate is `Inf`; the knobs are set back. The batched path is exactly
    `batch_dynamic_aperture` (maintainer: the same code, so that its beam sizes, those of the
    ring as called, change in one place when `batch_twiss` exists). Measured: the 34 ESR DA knobs
    change β1, β2, η at the start by ~2e-12 relative over their ranges (round-off: zero orbit there,
    and trombones keep the lattice functions outside themselves).
  - Verified against the ESR archive (`da-cmaes-state.jld2`, Metal Float32): `da-pareto.jl`'s F
    and G written as expressions of two lazy dynamic apertures (rings sharing one Context),
    `value(prob, X)` bitwise equal in all 7 columns for generation 40 (300 turns) and 160 (100
    turns), 96 candidates each. The ESR scripts use the 0.8 API (`TwissExpr`, `match!`): the
    check script shims them.
- **Phase C (population solvers, Dec 2 2026, branch `optimize-population` from
  `optimize-sources`; check scripts in `~/scibmad-benchmarks/optimize/cmaes/`):**
  - Periodic knobs: `Knob(...; periodic=true)` (finite `lower < upper`). `setknobs!` wraps into
    [lower, upper) (a value inside is left as is: `lower + mod(x - lower, w)` changes 0.1 in the
    last bit; `mod(-1e-17, 1.0) == 1.0`, so a result equal to `upper` becomes `lower`). GN and
    LM see no bounds for them (`_solver_bounds`) and report the wrapped value; GN predicts with
    the unwrapped step. `_evaluate_batch` wraps `X` before batched sources. 188 matches bitwise.
  - `src/match/cmaes.jl`. Core `_CMARun`, `_cma_ask`, `_cma_tell!`: the arithmetic of
    `da-tools.jl`'s `cmaes`, bitwise (every generation, also continued); the key type is
    generic. Solver `CMAES(; lambda, sigma=0.3, repeats, weights, reference, rng, archive,
    restarts=:ipop, repair=true, fidelity, ftol)`: knobs scaled to [0, 1] (finite bounds
    required), one `value(prob, X)` per generation and fidelity level. Key per candidate
    `(infeasible::Bool, mean violation or max wᵢ(fᵢ - zᵢ) + penalty)` (NaN violation: Inf).
    Bounds: evaluated at the clamped point plus γ d², γ = 2 IQR(values of the run's generation,
    feasible and infeasible separately)/(σ² mean diag C) (Hansen's boundary handling): the
    testset passes with γ ×0.2 and ×5. A run's best is recorded as the point computed (placed
    into the bounds and the repaired targets; recording the raw sample made `res.x` 24.1 where
    its values were those of 25, found by the fidelity test). The default rng (TaskLocalRNG)
    gives a seed per call (copying it made consecutive calls identical); another rng is copied.
    `OptimizeResult` got `archive` (x, f, g, t, run, generation, level), `runs` (statistics,
    with `distance`: RMS of the scaled best knobs from the group's best run) and `state`
    (continuation, bitwise); `res.x` is the best of the first weight vector's runs at their
    highest level; `pareto_front` over the archive's highest level. `callback` only with CMAES.
    Checked: constrained Rosenbrock 3D (x1 <= 0.5) 0.80693069 against SciPy SLSQP
    0.806930693 (same from 100 starts; the 4D version has a local minimum 3.7014 that a single
    run can end in); Chebyshev points exactly where expected; failed/NaN candidates rank last.
  - Restarts (Hansen, BBOB-2009 BIPOP paper): TolX (σ max(|pc|, √diag C) < 1e-12 σ₀),
    cond(C) > 1e14, or stagnation (window 20% of the generations, ≥ 120 + 30n/λ, ≤ 20000; the
    median of the newest 30% of the best and of the median values not better than the oldest
    30%); IPOP doubles λ, a run keeps its best and its level. Rastrigin 8D: IPOP 0, none 2.98-12.9 (all of :none and :same on 4D and 8D: 0.99-12.9).
    λ grows without limit with IPOP (8192 after 10 restarts on Rastrigin 4D).
  - Repair of linear targets: expressions of knobs, `lazy` getters and arithmetic, exact
    Jacobian equal at the current knobs and two random points (Xoshiro(0)) and predicting the
    values (1e-10); none with a periodic knob or a zero gradient. Dykstra in the scaled knobs,
    stopped when neither x nor the corrections change (x alone repeats earlier: from (-1, 2) it
    stopped at a violation of 0.4). Function knobs on a `Vector{Float64}` cannot hold Taylor
    series: such targets are not detected (not repaired).
  - Fidelity: `value(prob, X; fidelity)` sets the keywords on every source that takes them
    (`_fidelity_keys`; DA: not `deltas`, `n_theta`, `theta_lims`) and restores them. Per-run
    levels; a run moves up when (`_cma_moveup`) over W = 10 + ⌈30n/λ⌉ generations its best
    improved by less than the ftol of the active objective (default: the resolution of a DA leaf,
    its negative, min/max) and its generation's median candidate is feasible. The candidates of
    that generation are computed at the new level (start its best; Spearman correlation in
    `res.state.switches`, warning below 0.5; since phase D from earlier candidates, see there).
    Replay of the ESR archive (`esr_replay.jl`): the
    rule never moves up within the 160 cheap generations (best still improving 0.08-0.17 per
    window; no feasible median), a flat best alone would have moved run 1 at generation 117 on
    its plateau with 0-1 of 48 feasible (the lesson: the scheduled switch at 160 made run 1
    infeasible again); Hansen's stagnation never fires (a fixed patience of 30 would have).
  - Metal: CMAES on a lazy DA with `backend=MetalBackend()`, Float32 (test ring, fidelity
    levels, 2 runs): the archive is bitwise `value(prob, X)` on Metal, the areas equal the CPU
    Float64 ones for the candidates checked (`~/scibmad-benchmarks/optimize/cmaes/metal.jl`).
  - Precompile workload (measured Dec 2 2026, Julia 1.10, M4, one build each): the current
    workload 124 s, 14.5 GB peak, 668.9 MB; with a CMAES call added (2 generations, λ = 4, the
    workload FODO, a linear knob target and a tune constraint) 127 s, 14.5 GB, 676.7 MB. First
    CMAES calls in fresh processes: Rosenbrock 4D 2.6 -> 0.12 s, a lazy-twiss problem 3.1 ->
    0.75 s (without any workload 8.2 s; a first GN call 0.08 s). Surprise, not investigated: with
    CMAES in the workload the repeated Rosenbrock call took 0.16 s instead of 0.03 s (~50 instead
    of 9 µs per candidate; overhead only toy problems see). Added to the workload (maintainer,
    Dec 2 2026).
  - Not done in phase C: a Metaheuristics extension (optional in the plan; still not done, the
    docs show NSGA-II with `value(prob, X)` instead), docs pages (phase D).
- **Phase D (docs and validation, Dec 2 2026, branch `optimize-docs` from
  `optimize-population`):**
  - Test case (testset "CMAES on a dynamic aperture"; also the docs example): two cells of the
    ring of `optimize-dynamic-aperture.md` (Kn1 ±1.2, bends π/16, 3 GeV electrons; q 0.459/0.422,
    natural dq -0.42/-0.44), one context variable per sextupole (±12 sf, ±18 sd), dq ≥ 0.5,
    reach ≥ 2% (min_area 0.1), objectives -area at δ = 0 and 2%; 50 turns, n_r 11, n_theta 5
    (resolution 0.02); start (9, -15, 0, 0): areas 0.118/0.070/0.026. `CMAES(repeats=2)`, 60
    generations: 7 s; 10.9 s in the suite. All assertions hold for 12 seeds (results checked
    with `dynamic_aperture` and `twiss` of the lattice left at `res.x`). Negative controls:
    constraints left out of the ranking dq1 = -0.61; the sum of the objectives instead of their
    maximum: best -0.58 against max(-areas) -0.22. With bounds ±20/±30, 2 of 8 seeds left a run
    stuck where area(δ=0) < min_area (reach 0 for every candidate: a flat violation); 25 turns:
    repeats disagree more. **The repeats agree in value, not in knobs** (distance 0.006-0.19):
    the cells are identical, so the chromaticities depend only on ksf1 + ksf2 and ksd1 + ksd2;
    along ksd1 - ksd2 (sum -13, ksf 3.8) the area at 2% is 0.20-0.26 on the test grid, not
    monotonic (grid noise), and 0.16-0.20 (smooth, flat top for ksd1 -2.5 to -7) on 41 radii,
    15 angles, 200 turns. A second kind of solution has all |k| ≈ 8.5 and dq1 ≈ 2. The grid's
    resolution does not shrink during a run (σ does): a fidelity level with a larger `n_r`
    refines it (`n_theta` and `deltas` cannot change).
  - **Rank correlation at a move up (fix):** computed from the generation's candidates, it was
    noise by construction (the rule moves a run up when its best is flat, so they differ by
    about the resolution): -0.62 with a false warning in the docs case (50 -> 200 turns and
    n_r 21) and -0.47 (20 -> 50 turns), where samples from the run's history give 0.97/0.99.
    Now (`_cma_switch_sample`): the best candidate inside the bounds of each generation of the
    run at its level (`_CMAState.hpoints`), only those feasible (infeasible ones rank by
    violations that need not depend on the level, e.g. the chromaticity: with them 2 -> 50
    turns gave 0.78), each value once, up to 16 spread over their range, computed at the new
    level (≤ 16 more evaluations per move); NaN, no warning, if fewer than 3 or their values
    span < 4 ftol (a two-knob case and the existing fidelity test: their feasible history spans
    1-2 grid steps, where the old code gave -1.0 ... 1.0). Results: good proxies 0.94/0.96,
    poor ones (2 -> 50, 5 -> 50 turns) 0.60/0.63, max_sig 20/100 -> 80/500 0.83; threshold left
    at 0.5. Trajectories bitwise unchanged (archive, runs, x, values, history, continuation;
    two fidelity cases).
  - **Saving (`state`):** JLD2 stores an `OptimizeResult` only with warnings: the problem holds
    the lattice, whose deferred expressions are anonymous functions (stored by name, not
    restorable). `res.state` (`_CMAState`) is plain data (runs, rng, archive, linear-target
    matrices, switches). `optimize!(...; state)` (CMAES only; checked against the knob, target
    and objective counts, weight vectors and levels) continues from it with the problem built
    again: saved with JLD2 at generation 30 by `callback`, continued in a new process, bitwise
    equal to 60 uninterrupted generations (with fidelity levels and a repaired linear target);
    without `state`: different. Test in "CMAES" (from `deepcopy(res.state)`, a new problem).
    `optimize!(res)` now passes `res.state` (`_optimize!`'s `from` is the state).
  - Docs: `optimize-dynamic-aperture.md` built on the two-cell beamline (~80 s), sections
    first run, targets, repeats (finer-grid check), objectives (`pareto_front`), fidelity
    levels, linear targets and periodic knobs, restarts, saving; `SciBmad.OptimizeProblem`
    only on `optimize-external.md` (maintainer: users should basically never need it; the
    stepwise orbit correction uses `optimize!(sres)`); GN/LM-only wording fixed in
    `optimize.md`, `optimize-setup.md`, `optimize-external.md` and the docstrings of `Knob`
    (`step`: GN/LM only), `Target` (`weight`), `OptimizeResult` (`converged`). NSGA-II
    (Metaheuristics) with `value(prob, X)`: N candidates first, then 2N per generation; with
    the default `f_calls_limit` it stopped after 9 of 15 iterations.
  - ESR on the API: `cpu-errors/da-optimize.jl` (the target example of the handoff; `esr-main.jl`
    moved to `lazy_twiss`/`optimize!`, the other ESR scripts are still 0.8). Its problem
    reproduces F and G of `da-cmaes-state.jld2` bitwise (96 candidates of generation 40 at 300
    turns and of generation 160 at 100 turns, Metal Float32; 611 s and 201 s;
    `~/scibmad-benchmarks/optimize/esr/api_archive.jl`). A real run not started.
  - Trap: `lazy(() -> sf1.Kn2)` with `sf1` from `@elements` reads the element as defined, which
    is in no Beamline: its `DefExpr` is evaluated in `DEFAULT_CONTEXT` ("Variable kf is not
    defined"), every candidate fails (Inf). Read the placement, `cells[sf1].Kn2`.
  - Docs results depend on the lattice's history in the last bits: the beam sizes for the batch
    come from the lattice as called (sextupole strengths change them in the last bits), so the
    same CMAES run after another optimization diverges (-0.252 vs -0.270 for the Targets
    example run alone). Quoted numbers on the page may need a check after the CI docs build.
- User level: `tw = lazy_twiss(bl; twiss kwargs...)`; `tw.beta1[ele]` etc. are `LatticeExpr`s
  (nothing is computed), arithmetic builds trees, `==`/`<=`/`>=` make `Target`s;
  `optimize!(vary=[@knob(qf.Kn1), ...], targets=[...], minimize=..., solver=GN(), maxiter=50)`,
  `optimize!(prob)`, `optimize!(res)` (continues with `res.solver`, `res.maxiter`);
  `value(exprs)`, `value_and_jacobian(exprs, knobs)`. Exports (maintainer, Dec 2 2026):
  `optimize!`, `GN`, `LM`, `OptimizeResult`, `Target`, `Knob`, `@knob`, `TwissExpr`, `lazy`,
  `value`, `setknobs!`, `undo!`; not exported: `OptimizeProblem` (Optimization.jl has an
  `OptimizationProblem`), `LatticeExpr`, `ExprVector` (engine internals), `residuals`,
  `residuals_and_jacobian`, `penalty` (as `value_and_jacobian`). JuMP and Metaheuristics also
  export `optimize!`: users of both qualify it (maintainer: fine). For other optimizers
  `SciBmad.OptimizeProblem` gives `value(prob, x) -> (f, g)` (objective values; per target g =
  weight × (distance − tol), met where g ≤ 0; `Inf` where the evaluation fails, but a complex
  objective is an error) and, for least-squares problems, `residuals`, `residuals_and_jacobian`,
  `penalty` (checked with NonlinearSolve, Optim LBFGS, Metaheuristics DE). Everything has a
  function form (`Knob(obj, :prop)`, `Target(expr, value)`) for a later Python wrapper. Docs: the
  "Optimization" section, `docs/src/optimize.md` (first match, quantities, derivatives),
  `optimize-setup.md` (targets, objectives, knobs, solvers), `optimize-applications.md` (orbit
  correction, LOCO, open lines), `optimize-external.md` (other optimizers, how it works).
- Least squares (phase A): GN and LM take targets and at most one objective that is a sum of
  squares. There is no node type for it: `sum(f, a::AbstractArray{<:LatticeExpr})` is
  `sum(map(f, a))`, so `sum(abs2, v)` is `_Call(_esum, [_Call(_eabs2, [e])...])` (the same tree,
  and bitwise the same value, as the old `sum(map(abs2, v))`), and `_sum_of_squares` recognizes
  it, `abs2(e)`, and `c*`, `*c`, `/c` with a finite `c > 0` (residuals √c·e). Anything else (a
  vector `minimize`, two objectives, `-sum`, `sum + 1`, `sum(abs, …)`, `0*sum`) is an error of
  `_least_squares` before any knob is set. `OptimizeResult.values` holds the target values, then
  the objective (c times the sum of the squared terms from the last evaluation). Verified: 188
  benchmark results (33 problems × GN/LM × reuse on/off, 8 sequences of 5 steps, the docs'
  orbit loop, 3 continuations; scripts in `~/scibmad-benchmarks/optimize/`) bitwise equal to `match!`
  with `minimize=sum(abs2, old)`; the tutorial chain to chapter 14 bitwise (14,308 element
  strengths and context variables); negative controls on the testset (no √c: 10 fail; c ≤ 0
  accepted: 4; g without tol: 2; objective without c: 1). The docs' comments `3e-15` and `8e-13`
  were stale on `main` already (4.5e-15, 4e-12 there too; updated).
- Engine (`_evaluate_once`): collect the leaves per `TwissExpr` (dependencies such as
  `a_initial=tw.a[end]` first); the knobs that carry derivatives are those varied (order 1) plus
  those of `deriv` (their own orders); one Descriptor for all `twiss` calls with **all six
  variables at order v+n** (v: the largest order a quantity needs, `_col_order`/`_leaf_order`; n:
  the total order in the knobs), which uses the single-tracking path of `twiss`; set `GTPSA.desc_current`, set each knob
  to value + parameter, one `twiss(...; at, cols, GTPSA_descriptor)` per `TwissExpr`, then in
  `finally` set the numbers back (with the Descriptor still current), `scalarize!` the elements
  touched and restore `desc_current`. Each leaf is reduced to a Taylor series in the knobs alone
  (`_to_p`: the part without phase space dependence, in a parameter-only Descriptor), and the
  trees are evaluated with these (`_peval`); `deriv` is `GTPSA.deriv` there.
- Rows: a location is (beamline index, step); the end of an element is the beginning of the next
  (-1: the end of the beamline). The engine passes exactly the locations of its expressions to
  `twiss` (`at=_Locations(...)`, internal); the rows of the result are found with `Twiss.rows`.
  (Before Nov 18 2026 it asked for every step of an element for one step, and for everything
  within 1e-9 m of the end, e.g. zero-length end markers: 2 extra rows on ESR.)
- Locations are the same for `TwissExpr` and `twiss` tables (maintainer, Nov 2026: "everything in
  TwissExpr accessible identically in regular twiss"): `_column_locations(bl, part, args...)` in
  `locations.jl` turns any index (integer = beamline index, element, name, vector, range,
  `[ele, :exit]`, `[ele, :]`, `[ele, k]`, s-range, `:`, `begin`/`end` of the beamline or of
  `start`/`stop`) into locations (beamline index, step in the element) and says whether it is one
  value. `at` of `twiss` and `track` is resolved by the same code (`_at_locations`: each entry as
  one index, but an element is every placement; integers outside a part are left out). Rules
  (maintainer, Nov 19 2026; the shape depends only on the type of the index, as for Julia arrays):
  an integer (also `begin`, `end`, `[5, :exit]`, `[5, 2]`) and an element (`[qd]`, `[qd, :exit]`,
  `[qd, 2]`) give one value; an element must have exactly one placement in the table (or the part;
  copies, also of copies, count as placements: `_is_or_inherits`), else an error naming the
  beamline indexes (`_one_placement`), also with a position (`[b, :]` too); in a vector,
  `[[qd]]`, `[[qd], :exit]`, `[[qd], :]`, it gives every placement. (Nov 18 an element always
  gave a vector: the docs needed `only(...)` in ten places, and an outside reviewer objected to
  dereferencing the common single value.) Beamlines (0.14) indexes a `Beamline` the same way:
  `bl[ele]` is one element (an error if placed several times or not at all), `bl[[ele, 3]]` every
  placement in order (an element of `bl.line` is its own placement; not placed: an error).
  Names, s-ranges and `:` give vectors; `end` is the
  beamline index n+1 (or the index of `stop`), so `end-1` is the last
  element, and the end is like a zero-length element (`[end]`, `[end, :entrance]`,
  `[end, :exit]`, `[end, 1]` are the same location; `[end, :]` is a 1-vector; other positions
  error; in a part table `[end, :exit]` is the exit of `stop`, outside the part: an error); `[]`
  is an error (for `TrackColumn` it is the only saved location); in a part table (`start`,
  `stop`) vectors keep only the locations in the part and an integer outside it is an error; `at`
  entries not in the beamline (unknown names, indexes, elements) are errors. The s of every
  location is s at the beginning of its element as Beamlines sums it (`ele.s`) plus k*L/n, for
  the table and for indexing alike (`_line_steps`; the table used to sum the steps, which differs
  in the last bits where L/n is not exact: 257 of 281 rows on a FODO with L/3 and L/7 steps, and
  an s-range starting at a row's own `s` did not start at that row for 95 of them; `s` of a part
  table was `ele.s` of `start` plus the part's own sums). `twiss` stores the row of every location
  of its table (`Twiss.rows`), with `start` and
  `stop`; `_twiss_row(tw, loc)` finds a row (also for the engine, replacing its search by s;
  `value`/`value_and_jacobian` bitwise unchanged). A table column (`TwissColumn`) is
  therefore not an `AbstractVector` (an integer is not a row): it iterates, broadcasts, compares
  (`==`, `≈`) and displays as the vector of all rows; `collect(tw.beta1)` or `tw.df.beta1` is that
  vector. Plotting it works through package extensions (`SciBmadMakieExt`:
  `Makie.convert_single_argument`; `SciBmadRecipesBaseExt`: a type recipe for Plots), checked with
  CairoMakie 0.24 and Plots. Tests compare expressions with raw rows (`t.df.beta1[r]`) to stay
  independent of the shared code. The docs present this once, in `twiss.md` ("Reading the
  results"); the Quickstart introduces it and `optimize.md` refers to it.
- Tunes and phases: `twiss` gives their whole turns itself with any rows (`_twiss_turns`, see
  `twiss` 4.), so the engine adds no rows for `q1`, `q2`, `phi1`, `phi2` (the earlier
  `phase_rows`/`_StalePhaseRows` of the `TwissExpr` are gone). ESR, 5 rows, 10 quadrupole knobs
  (Nov 19 2026, without GC): `value` 62.3 ms, with the tunes 61.2 ms; `value_and_jacobian`
  260.9 ms, with the tunes 262.4 ms.
- Open lines are checked with numbers first (`_check_open_line`: the initial orbit and the
  transfer matrix by differences, 13 particles): with wild knob values the tracked map overflows
  and GTPSA ends the process in the normal form (`invsqrt(NaN)`), which a solver step can cause
  (seen with BatchSolve's Levenberg-Marquardt on the four-quadrupole line of the docs). Periodic
  lattices throw before that (closed orbit, unstable one-turn map).
- BatchSolve's `levenberg_marquardt!(val!, val_and_jac!, y, jac, x)` runs a `MatchProblem` as it
  is (failed evaluations as NaN residuals). Compared with `match!` on the test problems
  (evaluations, residual-only + with Jacobian): tunes 5 vs 4+5; a first step into instability 13
  vs 17+10; two targets with one knob 108 vs 23+19; four-quadrupole line to β = 10 m 7 vs 7+8;
  ESR tunes 5 vs 4+5; a tune with max β <= 6: met vs not met; three problems neither solves. It
  evaluates the residual at the trial point and then residual and Jacobian again at the same
  point; it has no bounds and no step limits.
- (Before phase A, Dec 1 2026: `solver` took `:gn`/`:lm` and `MatchResult.settings` held the
  settings for `match!(res)`. Now the solver object holds them and `OptimizeResult` stores it and
  `maxiter`.)
- `match!` defaults to the own method below (`solver=:gauss_newton`, maintainer's decision Nov
  23 2026); BatchSolve's `levenberg_marquardt!` is `solver=:levenberg_marquardt`. Evidence: on the
  11 problems of the "match!" test set plus ESR tunes and the four-quadrupole waist, Gauss-Newton
  met every target that can be met with as many or fewer evaluations, except the inconsistent
  least-squares problem (1 knob, 2 targets: 108 vs 34); LM failed "q1 + max β ≤ 6" without a
  weight. On the 9 matches of the ring design tutorial GN met 9, LM 7 (it crawls along a curved
  valley in the IR matches, λ 40-450, until maxiter: not a bug); GN found Bmad's root of the
  matching section, LM another. With more knobs than targets, only Gauss-Newton takes minimum-norm
  steps (Nov 22 2026, one tune with two quadrupoles: the change is along the gradient, cos 1.0000;
  Levenberg-Marquardt: cos 0.39). BatchSolve's LM clamped diag(JᵀJ) to an absolute [1e-6, 1e16]
  for its damping scale, so a knob in volts (dq3/dV ~ 1e-8) took 45 evaluations instead of 4;
  the bounds are now relative to the largest entry (Nov 23 2026, test "the units of the unknowns
  do not change the iteration"). `value(prob, x)`, `value_and_jacobian` and
  `penalty` leave the knobs at `x` (documented in `optimize.md`).
- A knob on a parameter set to a deferred expression replaces the expression by a constant, also
  in `value`/`value_and_jacobian` (maintainer, Nov 22 2026: making it a knob sets it, as
  `qf.Kn1 = 0.38` does, which breaks the dependence by design; not a bug). On an element that is
  in no Beamline it errors only because DEFAULT_CONTEXT lacks the variable. Setting a number into
  a parameter group that held a `DefExpr` stores a constant `DefExpr`, so `rawget(...) isa
  DefExpr` does not tell a real expression; `_knob_value`'s `x isa DefExpr` check is unreachable
  for element parameters (`getproperty` evaluates). Setting a dependent property (e.g. `Kn1`
  when `Bn1` is stored) makes it the stored one, by the same rule.
  If a `DefExpr` ever needs to know that it is a constant, do it as `TimeDependentParam` does
  (maintainer, Nov 22 2026; `BeamTracking/src/time.jl`): a `_isconst::Bool` field, not another
  type or type parameter. It is `true` when built from a number (`DefExpr{T}(a::Number)`, `convert`,
  `zero`, `one`), inherited by conversions, kept by an operation with a number, and `true` for an
  operation of two only if both are constant; comparisons (`==`, `isapprox`) are then
  meaningful only for constants.
- `match!` (`solver=:gauss_newton`): residuals = weight × distance from the goal (zero inside an interval, its Jacobian
  row zero) and `minimize_weight` × the expressions to minimize; steps from the SVD of the
  Jacobian of the knobs not held at a bound. Trials per iteration: the Gauss-Newton step, 1/2,
  1/4, 1/8 of it, then Levenberg-Marquardt steps (Nielsen's update); the first trial is evaluated
  with its Jacobian. Measured on the test problems: pure LM stalls at stability limits (a failed
  evaluation counts as infinite), pure step halving stalls on ill-conditioned problems and takes
  108 evaluations for an inconsistent least-squares problem (9 with LM); neither is best
  everywhere. A weight of 1e-5 for `minimize` (to hold the targets exactly) made LM stall: the
  default is 1, and targets that must hold get a larger weight (constrained minimization would
  need a null-space step: not done).
- Jacobian reuse (`reuse_jacobian=true`, default since Nov 30 2026; both solvers): after an
  accepted step with ρ = actual/predicted reduction of the sum of squares ≥ `_REUSE_RATIO`
  (0.9) the Jacobian and its SVD are kept, and the next step is only the Gauss-Newton step with
  them, its trial evaluated without the Jacobian; where ρ is lower, or a step with a kept
  Jacobian is rejected or small, or its gradient looks stationary, the Jacobian is computed at
  the current point (so "no further improvement possible" is only decided with a new one).
  Without reuse the trial sequence and the first trial's Jacobian are as before (29 matches
  bitwise: status, iterations, evaluations, x, values, history). LM: BatchSolve 0.1.9
  `reuse_jac`/`reuse_ratio` (a rejected step with a kept Jacobian leaves λ, ν unchanged; a pass
  that only computes the Jacobian counts as an iteration). Measured (Nov 30 2026, Julia 1.10, M4;
  29 matches: the `match!` test problems, `optimize.md`, the ring design tutorial lattices, each
  from the same start as without reuse): GN 40.0 -> 33.6 s, LM 54.9 -> 23.4 s (its orbit
  correction 43.5 -> 15.8 s, 11 -> 3 Jacobians; GN's 27 -> 21 s, 6 -> 4); the same matches
  converge. Ratio 0.5 and 0.75: long tails (33 iterations for the test tunes at 0.5), totals
  34.3/34.0 s (GN), 23.9 s (LM 0.75). A Jacobian costs 3-16x a value evaluation on these
  problems. Negative control: without the three "not with a kept Jacobian" stops in GN, 4 of 53
  checks of the testset fail. Iterations go up (tutorial sextupoles 12 -> 23): mind `maxiter`.
  End of a least-squares match (Nov 30 2026): before evaluating trials, GN compares the
  reduction the Gauss-Newton step predicts (Σ c_k² over the kept singular values, the most any
  trial can predict) with 1e-13 f (the threshold of the small-improvement stop): below it, end
  (fresh Jacobian) or recompute the Jacobian first (kept one). The tutorial's orbit correction
  spent 10 evaluations and a Jacobian on trials that only saw the rounding of f (~1e-12
  relative; predictions 2e-16 to 5e-15 of f): with reuse 19 -> 9 evaluations, without reuse 11
  evaluations/7 Jacobians -> 4/4 (25.5 -> 13.7 s); the other 27 matches unchanged bitwise, two
  changed at rounding level (f 4e-14 and 3e-13 relative). Test: continuing a converged
  least-squares match costs 1 evaluation (without the rule: fails).
  Across calls (maintainer's decision, Nov 30 2026): `MatchProblem` keeps the last Jacobian
  (field `jacobian`, a Ref), and `match!(prob)`/`match!(res)` (GN, `reuse_jacobian`) start from
  it as a kept one; `final_jacobian=false` (default true) lets a kept Jacobian end the match.
  Measured on a ring of 10 cells (sextupoles turned on in 10 steps, misaligned quadrupoles): orbit
  at 20 BPMs with 10 correctors: no reuse 21 Jacobians, a new problem each step 21, the same
  problem 21 (strict ending needs two fresh Jacobians per call, and the cache adds value-only
  steps: 70 evaluations instead of 34), the same problem with `final_jacobian=false` 3; f within
  1.8e-10 relative of no reuse (the strict variants differ by 1.5-2.6e-10 among themselves).
  Tunes as targets: 22 / 10 / 1 Jacobians (no reuse / new problem / same problem). Tutorial ring,
  orbit correction over 5 steps of the sextupoles turned on: new problem each step 10 Jacobians, 42 s;
  same problem with `final_jacobian=false` 3, 15 s, f equal to 7 digits. The loose ending relies
  on the end rule (without it 12 Jacobians instead of 3). Tests in "match!" (without the cache 2
  fail, without the rule 2 fail). Levenberg-Marquardt has both since BatchSolve 0.1.9
  (`initial=(y0, jac0)` with `initial_fresh=false`, `final_jac`): on the 10-cell orbit case a new
  problem each step 32 Jacobians, the same problem 18, with `final_jacobian=false` 13 (f within
  3.1e-10); without the cache bitwise unchanged (29 matches).
  Jacobian counts at the end of a converged match depend on rounding, so on the hardware (Dec 1
  2026, orbit steps of the "match!" testset with `final_jacobian=false`): Gauss-Newton 3 of 13 on
  arm64 and x86-64 under Rosetta, 6 of 12 on the Windows CI runner (and 6 on arm64 without the
  cache); Levenberg-Marquardt 6 of 11 (arm64, with or without the cache: its saving there is
  `final_jacobian=false`), 6 of 10 (Rosetta), 10 and 9 of 12 (Ubuntu, Windows CI). The final f
  agrees to 1e-8 but differs by ~1e-10 relative between arm64 and x86-64, far above the 1e-13
  thresholds of the end decisions. Maintainer: not worth solving; the count tests allow for it
  (orbit: GN < 2/3, LM <= fresh), and the tune counts (robust on all runners) check the cache.
  The savings measured above are from the M4. Documented on `optimize.md` (orbit
  correction with the sextupoles turned on in steps; "ramp" is reserved for a time dependent
  reference energy in the SciBmad docs).
- Parametric derivatives at nearly equal tunes (found Nov 30 2026; root cause below): in
  the straight-section FODO cell of the ring design tutorial (`cell_ssf`/`cell_ss2`: quads
  ±0.352, L 0.5, 7.705 m drifts; tunes 0.25, equal at kd = -kf by mirror symmetry), dβ1/dkf from
  `value_and_jacobian` is wrong when |q1 - q2| is tiny: 4353 at 4.5e-13, 3.2e11 at 4.4e-15,
  ±4.5e16 (or exactly 0 with the drifts merged) at ~1e-16, against -3.4005 from central
  differences of plain `twiss` (smooth; right to 1e-8 at |q1 - q2| = 4.5e-9). The error grows
  about as |q1 - q2|^-4. Reproduced standalone (scratch `degen5.jl`). Not in another FODO cell
  (2 m drifts) with exactly equal tunes, 0.25 or 0.2: derivatives right to all digits, so it
  depends on round-off. **Root cause:** MatrixKick tracks a quadrupole with Kn1 < 0 as a
  focusing one rotated by `tilt1 = atan2(Ks1, Kn1)/2` = π/2 (`matrixkick_bl.jl`, `k1 =
  sqrt(Kn1^2 + Ks1^2)`), and the rotation is not exact (cos(π/2) = 6.1e-17): one defocusing
  quadrupole of the cell has x-y terms of 7.8e-17 in its matrix (focusing ones and drifts: 0),
  the tracked one-turn matrix (ForwardDiff, zero orbit) 5.5e-15 (2 m cell: 1.9e-15). Near equal
  tunes this spurious coupling c mixes the eigenvectors by ~c/Δλ (5.9e-4 at ε = 1e-12, fully at
  ε = 0; none in the 2 m cell, not explained), and the derivatives of the mixing (~c/Δλ²) are
  the wrong Taylor coefficients; `mat_eigen` and the normal form are right for the matrix they
  get. Experiment (reverted): `k1 = Kn1` and no rotation when `Ks1 == 0` gives x-y terms 0 and
  dβ1/dkf -3.371 = differences at every ε, but q1 - q2 = 1.66e-4 in the mirror-symmetric cell
  (must be 0): `quadrupole_matrix!` is wrong for k1 < 0, a dead branch today (its only caller
  passes k1 ≥ 0). `sincos_quaternion(x)` = (sin√x/√x, cos√x) continues to (sinh, cosh) for
  x < 0, so the formulas are right for either sign without the `focus` swaps, which exchange the
  planes once more for k1 < 0 (cos where cosh belongs). **Fixed Nov 30 2026** (BeamTracking
  `AGENTS.md`, "Quadrupoles and straight dipoles in any orientation"): no rotation, signed k1 for
  upright quadrupoles, a rotation-free coupled solution for skew/tilted ones. The cell now has
  q1 - q2 ~ 1e-16 and dβ1/dkf = -3.400514 at every ε (also exactly equal tunes), as the
  differences; tested in "Derivatives at equal tunes and at zero quadrupole strength" (old
  tracking: -4.5e16, 2 of 3 fail). Effect on the tutorial: chapter 1 matches this cell to
  q1 = q2 = 0.25, whose solution is exactly symmetric; how close the match lands depends on
  round-off. Without reuse it stopped at kf + kd = 1.2e-14 (|q1 - q2| 2e-14): the chapter 7
  match (which varies qfss_2, qdss_2) then started with a Jacobian already wrong by ~1e9 in
  those columns (largest singular value 2.7e9) and still converged (12 iterations, 58
  evaluations), because `rcond` kept the other directions. With `reuse_jacobian=true` (default)
  it stops at kf + kd = 1.1e-16: 5e16, `rcond` (1e-10 of it) drops every other direction, and
  the match stops at iteration 0 with either solver, with or without reuse from that start.
  With the fix the tutorial converges with the defaults: chapter 7 in 6 iterations, 1 Jacobian,
  0.28 s (baseline: 12 iterations, 58 evaluations, 4.0 s, from the corrupted Jacobian); the 29
  benchmark matches 40.0 -> 25.4 s (reuse and fix together).
- ESR (5 rows, quadrupole strengths as knobs, Julia 1.10, Apple M4): `value` 60 ms;
  `value_and_jacobian` with 2/10/40 knobs 127/197/478 ms (the tunes, then 85 ms and
  231/315/587 ms, now cost nothing extra: see "Tunes and phases");
  the same Jacobian by forward differences would take 3/11/41 × 60 ms. A tune match with 4
  quadrupoles: 4 iterations, 1.6 s.
- `_check_cachable` (twiss): the single-tracking path (track the identity once, compose the maps
  with `a`) is now also used when the six variables have the maximum order and parameters lower
  ones (it required all orders equal). The composition loses nothing then, because `a` has no
  constant part. Agrees with the previous path (tracking `a`) to round-off (1e-13 relative on
  small rings with and without RF and spin, chromatic terms, a chain, `deriv`; ESR 4e-14, 8e-15
  absolute on an `alpha1` of 4e-7), and halves the cost of a Jacobian (ESR, 10 knobs: 395 ->
  208 ms).
- Not supported in expressions yet: matrix columns (`N`, `H1`, ...); maps only as inputs of
  another `TwissExpr`. Not done: tracking quantities (`track` at locations as expressions), a
  `start`/`stop` range for `twiss`, chunks of knobs, knob generation.
- Precompile workload: two small `match!` calls (tunes with context knobs and an inequality,
  chromaticities) and a `value` on the parametric FODO. First `match!` in a fresh process (docs
  FODO, element knobs): 16 s without any workload, 3.4 s with the workload before, 1.3 s now;
  `value` 0.17 -> 0.00 s; a tune match on ESR 2.0 s either way (its run time). Cost (two runs
  each, Julia 1.10): precompile 174-179 s both, binary 602 -> 608 MB, peak memory 13.8 and
  15.8 GB before, 16.2 and 15.4 GB now (the spread between runs is larger than the difference).
- Knobs on vectors (maintainer, Nov 2026): `@knob ring.context.coilstrengths` is one knob per
  entry (`Knob.index`; `_knobs` expands it, names `coilstrengths[i]`, the same bounds);
  `@knob obj.prop[i]` is one entry. `_setknob!` writes an entry in place when the vector can
  hold the value, else into a promoted copy. `_evaluate` replaces each vector with varied entries
  by a copy holding the Taylor series and puts the original object back afterwards (writing
  numbers back into the Taylor-series vector would leave the `DefExpr`s returning Taylor series,
  and the next plain tracking aborts in GTPSA). Bitwise equal to separate scalar variables
  (values, Jacobian, `match!`).
- Function knobs (`Knob(get, set)`) may set element parameters the engine does not know about:
  after evaluating with one, every element of the evaluated beamlines is `scalarize!`d (ESR:
  1.8 ms). Before (Nov 2026), the elements kept Taylor-series parameters and the next plain
  `twiss` aborted Julia ("descriptors differ").
- `MatchResult` display: the REPL (`text/plain` with `:limit`) fits each table into the terminal
  height; `print` (two-argument `show`) shows every row (was 30 rows always).
  Test "Knobs on vectors, function knobs, display of many knobs" (negative controls: without
  putting the vector back 2 fail and 3 error, without the copy 1 fails, without the element
  reset Julia aborts).

### Columns: facts found by differentiating them (Nov 2026)

- `h` columns (`_make_h!`): exp(:h:) is the one-turn map around the fixed point, in the
  coordinates of the Courant-Snyder map (the part of `a1` linear in the oscillating variables)
  and with the linear rotation taken off. The rotation keeps its dependence on δ and parameters.
  The Courant-Snyder map is the one at δ = 0, and **with GTPSA parameters it keeps its dependence
  on them**: only then is `h` as a Taylor series in a parameter the series of the `h` computed at
  changed values of the parameter. With the map fixed at the expansion point (as it was) the
  derivative in a quadrupole strength was another quantity (docs FODO, d h3000/d kqf 1.84-2.00im
  instead of -2.52-1.59im), and so was any derivative with a kicked orbit; sextupole strengths
  around a zero orbit were right. Now they agree with central differences (to the step error,
  which goes to zero with the step) for h3000, h2100, h1020, h1011, h2200, h4000, dh2000, dh3000
  with a kicked orbit and coupling, and for 6D terms. Without parameters the code path is the
  previous one (bitwise).
  Convention (checked numerically, documented in `twiss.md`): the map is exp(:h:) first, then the
  rotation; h is in z₁ = (x̃+ip̃)/√2 = √J e^{-iφ}, z₂ its conjugate; to first order a thin normal
  multipole adds KnL Re(x+iy)^{n+1}/(n+1)! with x = √(β₁/2)(z₁e^{-iφ₁} + z₂e^{iφ₁}), φ the phase
  advance from the row to it: h3000 = K2L β^{3/2} e^{-3iφ}/(12√2), h2100 = 3× that with
  e^{-iφ}, h1020 = -K2L β₁^{1/2} β₂ e^{-i(φ₁+2φ₂)}/(4√2), h2200 = K3L β²/16, h4000 = K3L β²
  e^{-4iφ}/96 (all to 6 digits at several positions).
- `slip` column (coasting): d(z/β₀)/dδ from the start of the table = −c dΔt/dδ, so at the end
  `etac` = −slip/(c T₀). Checked against tracking the δ = ±1e-6 closed orbits (docs FODO, 18 GeV
  and 10 MeV, where z/β₀ and z differ: 1.0290 vs 1.0276 m). With RF it is `B3[5,6] sin(2π q3)/β`.
  Truncation needed (Nov 22 2026, docs FODO): orbit and dispersion columns to the map's order in
  δ (`dx_n`: `chrom` ≥ n), other columns and the tunes one less (`dbeta1_n`, `q1[delta=n]`: n+1);
  amplitude terms of total order m in J: `order` ≥ n+2m+1 (`q1[delta=1, J1=1]` 4, `q1[J1=2]` 5).
  The exact drifts alone give detuning: h2200 = 0.265 in the thin-quadrupole cell of `twiss.md`
  (a thin octupole adds K3L β²/16 = 0.146 for K3L = 1, as the formula below).
- Damping decrements (`damp1`…, `dampdec1`…) are −ln|λ| of the one-turn matrix eigenvalues (to
  1e-10, docs FODO with RF and radiation): the amplitude falls by e^(−damp) per pass. `q3` is
  negative above transition and positive below (checked both sides). Spin tune of the docs FODO:
  −aγθ/2π up to a whole number, to 1e-9, δ term likewise. These are on `twiss.md` (Nov 22 2026).
- Amplitude detuning checked against NAFF of tracking (Nov 22 2026, FODO of `fma.md`, sextupoles
  Kn2 20/−30, 1024 turns; NAFF converged to 1e-11 with 4096): `q1[J1=0] + q1[J1=1] J +
  q1[J1=2] J²/2` agrees to 4e-12 at x = 1 mm, 4e-9 at 3 mm, 3e-7 at 6 mm, **with J the nonlinear
  normal-form action** (from `inv(a)` of the `a` column at `order=5`). With the linear action
  γx²/2 it was off by 2-15% of the shift: the two differ at first order in the amplitude (2.4% at
  1 mm, 16% at 6 mm). `naff` fails on Metal (Float64 inside, and Metal.jl has no FFT).
- `etac` and `alphac` with RF: `B3[5,6] sin(2π q3)`. The branch with GTPSA parameters (maximum
  order above 1) lacked the sine: -0.666 instead of 0.0205 on a small ring. Fixed; values and
  derivatives in quadrupole strengths, a length and the RF voltage agree with differences.

### Contexts (Beamlines 0.13, Nov 2026)

- `GLOBAL_CONTEXTS` is gone (it could not override a Beamline's own value: a context looked at its
  own variables first). Each `Context` has a `saved` stack: `push!(c; k=v, ...)` sets values and
  remembers the old ones (or that a variable was new), `pop!(c)` restores, `withvalues(f, c; ...)`
  restores in `finally`, also what `f` pushed and did not pop. A typed context coerces all values
  before setting any. `merge`/`copy` start with nothing saved.
- Lookup is the context's own variables, then `DEFAULT_CONTEXT`'s (converted to the context's
  type; Beamlines 0.14, maintainer). Elements not in a Beamline (and a `DefExpr` called
  without a context, `deval` without one) use `DEFAULT_CONTEXT` (maintainer's choice, instead of
  an error); BeamTracking's `track!` of a single element too. `NULL_CONTEXT` stays as the empty
  context the members of a Branch/Lattice store.
- DataStructures is no longer a Beamlines dependency. Checked: Beamlines (1,486 + 3,718),
  BeamTracking (all) and SciBmad suites; the twiss bitwise suite; the `defexpr.md` page and Beamlines'
  quickstart blocks as scripts. SciBmad, BeamTracking's src and the matching engine never used
  the stack. Julia 1.10 and 1.13.
- **Julia 1.13.3 bug:** a `while` loop inside a `finally` block segfaults when the `try` block
  throws (plain Julia: `try return f() finally while length(v) > n; pop!(v) end end` with
  `f() = error()`; also without `return`; 1.10 is fine). A function called from `finally` that
  runs the loop works: `withvalues` uses `_pop_to!`. Don't write loops in `finally` blocks.

### NonlinearNormalForm facts

- `factorise_a0(a)` (Nov 2026, NNF after 0.5.5, exported): `factorise`'s first factor `a0` alone
  (`a ∘ zero(a)` plus the identity; for a coasting beam with the time-like correction), the code
  `_factorise` itself calls (bitwise; NNF tests check it against `factorise(a).a0`). Note that
  `factorise` applies it to the canonised `a`. `normal(m, 0)` returns only the first-order
  parameter-dependent fixed point (`-(M_x - I)⁻¹ M_p`, before any eigen-decomposition): it needs
  no stable optics.
- `factorise(a; canonise, phase, damp, damping)` returns `(a0, a1, a2, a, r)` (plus `as` with spin): 
  canonise 0 = linear (order 1), 1 = linear with parameters, 2 = nonlinear. `twiss` uses `a`, `a0`, 
  `a1`, `a2`, `as`, never `r` (it calls it with `compute_r=Val(false)`). At order 1 it runs the general machinery (map inversions, compositions, 
  two vector-field exponentials for coasting beams in `_factorise`); the cost is many small 
  allocating steps.
- `normal`: the spin part rotates the closed-orbit spin axis `n0` onto ŷ; for `n0 = ±ŷ` exactly 
  (a flat ring) the rotation axis was 0/0 (NaN) and is now x (any horizontal axis works).
- NNF tests: `cd NonlinearNormalForm/test; julia --project=<env> -e 'include("runtests.jl")'` 
  (compares with FPP maps).

### SciBmad: verification

- Bitwise `twiss` suite (recreate as a script): ESR default and `rf_on=false, chrom=2` with 
  chromatic columns; an asymmetric FODO (two quads, sextupoles one tilted, a bend, a tiny skew 
  multipole) with all linear and de Moivre columns, `as_taylor_series=true`, order 2 with driving 
  terms, `chrom=3`, `base_cols=String[]`; the same with an RF cavity (6D: `phi3`, crab dispersion 
  `zx…`, H3/B3/E3, order 2); spin (`n0x…`, `nx…`, `as`) on the docs FODO with and without RF, orders 1 
  and 2; the three parametric normal-form cases of the precompile workload. Store each table column 
  and summary value (TPS as coefficient vectors).
- Column names that need specific settings: crab dispersion and `phi3`/H3 need synchrotron motion 
  (RF on); `h<ijklmn>` needs `order` ≥ total order − 1. A small ring with RF needs a sensible 
  synchrotron tune, and the `zero_phase` must match the ring's side of transition (a ring without 
  bends is below transition).
- Benchmarks: ESR `twiss(ring)` and `twiss(ring; rf_on=false, chrom=2, cols=["beta1", "dx", "dbeta1"])`, 
  `find_closed_orbit(ring)`, with `ring = include("test/lattices/esr.jl")`. `benchmark/benchmarks.jl` 
  (`SUITE`) has these plus FODO cases (order 2, spin, parametric); `.github/workflows/Benchmark.yml` 
  runs it for a PR and its base branch on the same runner (results in the job summary;
  AirspeedVelocity.jl, used before, cannot benchmark a package in a subdirectory). The script runs on both revisions, so it may only use API that exists in both 
  (check it against the base branch's environment). Locally: `include("julia/benchmark/benchmarks.jl"); run(SUITE)`.

### Comparison with other codes

ESR (SciBmad's, 6,271 elements) without radiation against Xsuite (xtrack 0.118.7) and MAD-NG (1.1.15, a native arm64 build in
`~/madng-arm64`), each converged to the same 1000-turn error with its cheapest settings (integrator
order and steps per element kind), one thread, Apple M4. Scripts, the settings that make the codes
compute the same physics (exact Hamiltonian everywhere, hard-edge fringes, MAD-NG `frngmax = 3` on
each sextupole, sub-1e-10 m drifts removed for MAD-NG's `minlen`) and the method are in
`~/scibmad-benchmarks/esr-codes/` (README). The converged codes agree to ~3e-10 (round-off floor
~3e-9 of the metric). Nov 2026, ms per turn at a 1000-turn error ≤ 1e-7 (SciBmad: quads MatrixKick
order 6 Yoshida x4, sextupoles DriftKick order 6):

| Particles | SciBmad | Xsuite | MAD-NG (best of 5 processes) |
|---|---|---|---|
| 1 | 1.31 | 1.02 | 5.58 |
| 10 | 4.92 | 7.67 | 6.89 |
| 100 | 40.3 | 77.5 | 39.1 |
| 1000 | 387 | 776 | 676 |

At 1e-5 and 1e-8 the pattern is the same (SciBmad fastest at 10 and 1000 particles, level with
MAD-NG at 100, 1.3-1.5x behind Xsuite for one particle). Rerun SciBmad's side after tracking
changes (`time_sci.jl`, `tN_sci.jl`; settings may need re-selecting with `pareto.py`).

### Status (Nov 2026)

SciBmad 0.7 (branch `v0.7.0`) works with BeamTracking 0.9 / Beamlines 0.12: `check_bl_bunch!` 
replaced (`track!(…; notify=false)`, `BTBL.resolve_reference!`), `Beamlines.R_to_beta_gamma`, 
`LineElement` → `LatElement`, callback counting from `UniversalParams` (above), explicit 
`SolenoidKick()` for the workload's solenoid elements (no default picks it from the fields any more). 
ESR `twiss` is bitwise equal to SciBmad 0.6 on BeamTracking 0.8.7; the workload's FODO differs by 
≤1e-15, from its RF cavity (order 4 instead of 2) and its straight-dipole kicker (a Sextupole kind, 
now DriftKick; the old default used the exact dipole solution: 1.3e-18 there, but strong kickers of 
Sextupole/kicker kinds are now approximated by kicks).

Tracking (BeamTracking's `test/lattices/esr.jl`, 4,891 elements; SciBmad's has 6,271 and is used
for `twiss`, `find_closed_orbit` and first calls; Julia 1.10, Apple M4, per turn): `track` (prepared) 0.50/1.3/8.0/75 ms for
1/10/100/1000 particles, 36 ms for 1000 in Float32 (`track!` per turn: 3.2 ms for one particle).

ESR, Julia 1.10, Apple silicon: `find_closed_orbit` 38 → 17 ms (BeamTracking 0.9); `twiss` 374 → 
352 ms (0.9) → 287 ms (row caches shared by the columns) → 254 ms (NNF `inv!`: `inv(A)` once, work 
buffers only for maxord > 1; bitwise); `chrom=2` case 891 → 839 → 685 ms (the `inv!` change does 
not help at order 2). Phases of `twiss` at order 1: closed orbit 18 ms, tracking the maps 50 ms, 
`push` ~120 ms (mostly `factorise`: 14 µs and ~300 allocations per row), table 56 ms. Through
`track` (Nov 2026; 267-274 -> 261-265 ms, `chrom=2` 692-720 -> 658-676 ms): closed orbit 15 ms,
tracking the identity 46 ms (3 ms of it saving the rows), maps 3 ms, composing 4 ms, `factorise`
per row 155 ms, table ~60 ms. Nov 17 2026 (profile of 233 ms): `factorise` 36% (its two
vector-field exponentials of a coasting beam 17%), tracking 23%, table 20% -> after the blocked
table 214 ms (table 11 ms); `chrom=2`: `factorise` 30%, tracking 26%, table 17%, 690 ms.

Fixed on the way (with tests): rows after the first started with the previous row's cache (with 
`base_cols=String[]` row 2 repeated row 1, 2.5% off in a FODO); `twiss(…; spin=true)` NaN for an 
exactly vertical `n0` (NNF `normal`); `twiss` failed for `DefExpr` element lengths (now evaluated 
with the Beamline's context, as in tracking); `getterm(…; as_taylor_series=true)` with all orders 0 
dropped the constant term (`TI.cycle!` started at 0 skips index 0: start at -1 to include it); 
`twiss` mutated a user-supplied `v0`; `track` printed the reference messages of `track!` on every 
turn (now `notify` only on the first); the first three `transport_map_params` of 
`phase_trombone!` are the tune changes (units of 2π, as its keywords; they were stored in 
radians), tested; parametric (TPS) element lengths are supported (the Bunch `t_ref`, `s` and 
`t_ref` storage have the type the lengths sum to, Float64 for ordinary lattices; dq1/dL and 
dbeta1/dL agree with finite differences); `track` rejected a weight vector; `at=[last element]` 
also returned the end row; selected elements had `s` one ulp off the full table.

`alphac` was the slip factor: the one-turn change of z is -L(δ) + L0 β(δ)/β0, so α_c = η + 1/γ² 
at first order (`_velocity_slip` adds the velocity part). `_slip_rel_p` gives β for both: when 
the change of z (`phi3`) is a Taylor series in δ (coasting, order > 1) β must be one too, from 
`twi.fac[j].a0.v[6]` (the cached `pz` column is only the value of δ); when it is the change per δ 
(order 1) β is the value on the orbit (with parameters the cached `pz` column is a TPS containing 
δ, and `etac` was the δ-derivative of 1/β, ~0). Checked against Bmad (10 MeV electron FODO: 
`Alpha_p` 2.54269e-2, `Eta_p` 2.28225e-2), the δ dependence to δ³ against a polynomial fit of 
one-turn tracking, parameter derivatives against finite differences; tested ("Momentum compaction 
and slip factor"). With RF the 6D `etac` uses the B3[5,6] sin(2πQs) approximation (3e-4 relative 
from the coasting value in that ring).

Precompile workload (`src/SciBmad.jl`), Julia 1.10, Apple silicon, measured as in "Compile cost is 
performance too" with each call in its own fresh process. It saves 15–20 s on the first call of 
`twiss`/`track`/`dynamic_aperture`; what remains is compiled per element shape (kind, tracking 
method and which parameter groups are set, e.g. `AlignmentParams` for a tilt, no 
`BMultipoleParams` without strength) and per call path (`track!` of a Bunch has other keyword 
argument methods than `track`). `--trace-compile` on a first call shows what is still compiled. 
With BeamTracking `noinline2` and a tilted quadrupole, a quadrupole without strength, `track!` of a 
Bunch and a small `dynamic_aperture` added to the workload: precompile 72 → 83 s, 8.6 → 8.5 GB, 
binary 315 → 356 MB; first calls on ESR: `twiss` 1.5 → 0.30 s (its run time is 0.26 s), 
`find_closed_orbit` 1.1 → 0.02 s, `track` 1.0 → 0.46 s, `track!` 1.6 → 0.40 s, `dynamic_aperture` 
3.1 → 1.1 s; `twiss(…; order=2, spin=true)` 2.9 s is its run time. Without the workload these are 
17–23 s. Each workload call compiles a distinct path (rf on/off, spin, orders, `chrom`, parametric), 
calls that repeat compiled paths cost ~0.01 s. The SIMD and remainder loops of `launch!` are both 
compiled whatever the number of particles.
Nov 2026 (prepared tracking, 64-byte SIMD lanes): the workload also tracks a FODO with apertures 
on every element with length (and `twiss`), with radiation damping (and `twiss`), and with 
Float32 coordinates. First calls on ESR with radiation 3.45 -> 0.21 s, apertures 1.94 -> 0.21 s, 
Float32 6.29 -> 0.21 s; RCSV5S0 (apertures on 5032 elements) `track`/`twiss`/`find_closed_orbit` 
1.52/2.14/1.40 -> 0.36/1.01/0.74 s. Cost: precompile 174 -> 198 s, binary 484 -> 659 MB, peak 
memory unchanged (12.5 GB). All three SIMD loops of `launch!` (64-byte, native width, scalar) 
are compiled with `launch!`: first calls with 1/3/9/17/100 Float64 and 1/5/17/100 Float32 
particles take 0.06-0.08 s. Already covered (first calls <= 1 s): AGS, ESR v6.3.1 and tapered 
`track`/`twiss`/`find_closed_orbit`, AGS spin, `dynamic_aperture`; `twiss(…; order=2)` on ESR 
v6.3.1 takes 2.2 s (1.6 s run time). Time dependent parameters can't be covered in general (the 
function is part of the type).

Open items:
- GTPSA aborts the Julia process (no exception) when two Descriptors are mixed or an invalid
  monomial is indexed. A Float64 stored next to a TPS in a parameter group is converted with
  `GTPSA.desc_current`, so the Descriptor used for parameters must be the current one when they
  are set (creating another Descriptor in between changes it). Setting a number back into a
  parameter group that held a TPS keeps the TPS type: `scalarize!(ele)` (20 µs) is needed.
- The first design draft of the matching interface (before the implementation, with the
  evidence for the two items above): https://claude.ai/artifact/FDK4ajRV3EWLhVaf4j5PLW.
- Locations (Nov 18 2026): `_twiss_assemble_locations` is gone; `twiss`, `track`, the column
  types and the engine all use `src/locations.jl`. Old bugs fixed with it (tests, negative
  controls on the old code: 19 failures and 6 errors of 56 checks in "Twiss table indexed with
  locations", 9 of 33 in "Twiss of a part of the beamline"): an element in `at` lost its entrance
  row when an s-range had other steps of it; a table whose first row was inside the first
  element gave that row phase 0 (now the full table's phases, bitwise); part tables failed for
  `:`, s-ranges, names and elements placed outside the part; `[end, k]` ignored `k`; names in
  `at` were ignored silently without `start`/`stop`; only one level of copies was followed.
  Bitwise against the previous state on 31 cases (ESR default, `chrom=2`, sparse; FODOs with all
  default columns, Taylor series, order 2, `chrom=3`, spin, RF, `r`/`m` columns, parts, open
  lines, `track` with `at`, `value`/`value_and_jacobian` incl. a part): equal except `s` in the
  last bits (≤ 4.4e-16 on the FODO, 2.3e-13 on an ESR part; ESR itself bitwise) and the
  explained row changes above; `alphac` divides by `s[end]` (1.7e-23 -> 1.4e-23 on a ring
  without bends). Performance (ESR, Julia 1.10, alternating fresh processes): `_line_steps` 0.88
  ms against 1.5-1.8 ms of `_twiss_assemble_locations`; `twiss` 241.6-244.0 ms vs 240.2-246.8,
  `chrom=2` 696-701 vs 711-712, part 111-114 vs 113-114, sparse 79.6-81.2 vs 82.6-84.5, `track`
  with `at=:` 7.4-8.3 vs 8.5; `value` without GC 60.9-61.3 vs 63.9-64.4 (the same call allocates
  87-186 MB from call to call in both versions, so the minimum of 15 samples with GC is noisy;
  the mean of 60 calls with GC: 108-110 vs 111-114 ms); an integer index 0.45 vs 0.36 µs.
  Finding an element is a scan of the line through the copy chains (`_is_or_inherits`, 0.67 ms
  per element on ESR's 6,271 elements). The elements of a vector index or of `at` are found in
  one pass (`_placements`, Nov 19 2026): ESR, 50 elements, `tw.beta1[eles]` 34 -> 1.1 ms,
  `twiss(at=eles)` 111 -> 82 ms, `track(at=eles)` 42 -> 8.2 ms; results equal, bitwise suite
  unchanged; test with nested, repeated and copied elements (walking only the element itself
  fails 7 of 74). `get` instead of `haskey` + `getindex` on the `pdict` was slower for one
  element (0.88 ms) and equal in the pass. A single element stays one scan: a cache per Beamline
  would need invalidation when the line changes (not done).
- After the `track`/`twiss` rework (Nov 2026): notebooks rerun (Nov 17; the spin
  notebooks read `track_spin(res.q, …)[particle=1][2, :]` (Julia; changed Nov 22 without a
  rerun, the expressions checked equal) and `track_spin(res.data.q, …)` (Python); the
  Python `nonlinear-twiss` notebook, legacy for SciBmad < 0.5.0, was removed);
  Julia 1.13 suite as 1.10 (725 passed, 4 broken). BeamTracking's `test/performance_test.jl`
  still allows 2 allocations per prepared chain, now 5 per ESR turn in total: a bound independent
  of the number of elements would catch a regression of the boxed `Coords`.
- First calls with the precompile workload (Nov 17 2026, Julia 1.10, M4, fresh processes; build
  149 s, 13.1 GB peak, 625 MB image), ESR: `twiss` 0.99 s (run 0.42), `chrom=2` 1.72 (0.70),
  `find_closed_orbit` 0.73 (0.02), `track` 0.09, reading a `TrackResult` 0.22, `match!` (docs
  FODO) 1.19, `value_and_jacobian` 1.93 (0.21), `dynamic_aperture` 4.9 (0.13). `main` (0.7.1,
  BeamTracking 0.9.2) in the same way: `find_closed_orbit` 0.83, `twiss` 1.14, `track` 0.08,
  `dynamic_aperture` 1.92. Without the workload `twiss` was 16.7-17.1 s (14.7-14.9 s before
  `twiss` tracked with `track`; the extra host-side compile was not found).
  - KernelAbstractions 0.10 (also on `main`): the closed-orbit kernels are compiled through
    POCL/SPIR-V on the first call instead of coming from the image: `find_closed_orbit` 0.73 s,
    with KA 0.9.48 0.02 s (`twiss` 0.99 -> 0.25 s).
  - `dynamic_aperture` first call (coasting rings, e.g. the ESR test lattice, whose 18
    cavities leave it coasting) was 4.9 s: its batched closed orbits evaluate the residual in
    Float64 with plain `track!` of a Bunch (DI's sparse `value_and_jacobian!` calls f! for the
    value, then the Jacobian with Duals: two trackings per Newton iteration), which `main`'s
    workload covered with `track!(b, fodo)`. The workload now runs `dynamic_aperture` with
    `delta_dependent_orbits=true` (the user-facing path; `track!` itself stays out): first call
    0.90 s (`main` 1.92 s), batched closed orbits 4.17 -> 0.05 s; image 624.9 -> 678.2 MB
    (`main` 665 MB), build 129-133 s and 13.1-13.2 GB either way. Not done: BatchSolve's
    AutoBatch taking the value from the Dual pass would make the Float64 tracking (and its
    image cost) unnecessary and save one tracking per batched iteration.
  - GPU tracking (Nov 17 2026, Metal, tapered ESR v6.3.1 with radiation, Float32): it was
    host-bound, ~1 s per turn for 2,000 and for 20,000 particles alike, because `launch!` waited
    for each of the 6,271 kernels of a turn. BeamTracking now waits once at the end of `track!`
    (`synchronize_launches`): 0.147 s per turn for 2,000, 0.155 s for 20,000 particles; bitwise
    equal (prepared and plain tracking, `track` at locations with transforms and the reference,
    `dynamic_aperture`, IBS, whose statistics are read on the host between kernels: Metal waits
    for the queue before host access). The `track` callback then cost +88% at 20,000 particles:
    `_track_copy!`/`_track_reference!` were `@noinline` calls, which cost registers in GPU kernels
    even where not taken. `_call_or_inline` keeps the call on the CPU (`_PtrArray`, `Array`: CPU
    code and the image unchanged, 624.9 MB) and inlines on GPU arrays: +14% (0.177 s). The GPU
    `dynamic_aperture` example: 1.25-1.34 -> 0.205 s per turn (0.7: 1.03-1.09 s). The remaining
    14% was taken apart (20,000 particles, interleaved, medians +-1%): an empty callback +0.4%;
    the per-step check with any store in its branch +4.7-5.8% (also with `j` captured by value
    instead of `slot[1]`, and with an empty `location_of_step`); the full save +13.6-14.1%, with
    or without the transform code. Likely the compiler must assume the stores alias the
    coordinates (not proven). Not removable inside the kernel (a runtime flag leaves the code in);
    only by tracking without the callback when no location is inside an element (segments of
    chains, copies between them), which adds a kernel set: not done.
    Measure GPU changes interleaved in one process: separate processes scattered by 10-30% while
    the tracking was host-bound.
- `factorise` speed: the remaining cost is ~19 temporary maps per call (inversions, compositions, 
  `exp!` work maps; sharing the two `exp!` calls' work maps would save ~2) and GTPSA arithmetic; 
  further gains need structural changes. A separate order-1 path based on Duals (GPU batchable) is 
  planned as its own implementation: don't build it as part of other work. The `chrom=2` case 
  (order 2) has not been profiled yet.
- `twiss` table: was one dynamic call per cell; now per column and block of rows (`twiss` 5.).
  Specializing the row loop on the column set compiles per column set (5 s for the default set):
  rejected.
- Checked as necessary in the TrackPoint PR (Nov 2026, ESR, Julia 1.10): BeamTracking's
  `LaunchOptions` (without it the keywords that `track` passes allocate per chain: 4,901
  allocations and 0.52-0.54 instead of 0.42-0.46 ms per turn for one particle; equal without
  keywords and at 100 particles); the lazy `p.t_ref` (eager: ~5% slower for one particle, bitwise
  equal); SciBmad's `_PtrArray` (3-6% for 1 and 10 particles). `PreKernelChain.step_exit` is used
  by `track`'s `start`; `s_exit` and setting the Bunch's position after prepared tracking are only
  for consistency with plain tracking (tested in "Callback steps", read by nothing else): kept
  (maintainer, Nov 2026). The precompile workload no longer has `track!` of a Bunch: `track!` is
  not exposed to users, and `track` always tracks with its callback (other kernels), so it is
  not to be restored (maintainer, Nov 2026).
- `factorise(…; compute_r=Val(false))` (NNF, Nov 2026) leaves out `r` (an inverse of the
  canoniser, which `twiss` never uses; still computed at canonise 2 for the phase of a coasting
  beam). A `Val`, so that the result type is inferred. `twiss` uses it: bitwise (29 cases), ESR
  217-227 -> 210-211 ms, `chrom=2` 690-700 -> 662-665 ms.
- `coast_check` and the Newton of `find_closed_orbit` computed the same Jacobian at the zero
  orbit. Since Nov 30 2026 (BatchSolve 0.1.9 `newton!(…; initial=(y0, jac0))`),
  `find_closed_orbit` runs the check itself (`coasting_beam=nothing` by default; `_coast_check`
  also returns the residual and Jacobian) and, from the zero guess for one particle, gives them
  to Newton (the transverse 4x4 block for a coasting beam). Bitwise equal (11 cases: ESR with and
  without RF, a ring with a kick in 6D and coasting, an off-momentum guess, a batch, `twiss`
  incl. `chrom=2`); ESR `find_closed_orbit` 12.9 -> 6.9 ms, `twiss` 232-236 -> 217-224 ms. Test
  "Closed orbit: the coasting check's evaluation is Newton's first" (the wrong block: 2 fail).
- Closed orbit: `coast_check` and Newton compute the same Jacobian (~8 ms on ESR). Prepared tracking 
  does not help `find_closed_orbit` on ESR: it tracks each coordinate type (numbers, and Duals for 
  each Jacobian) once (Newton converges in one step from the zero guess), and preparing costs 
  5.5-6 ms per type, more than the plain turn (13.3 -> 14.4 ms; reverted). It would pay off only 
  with two or more evaluations per type (several Newton iterations).
- `dynamic_aperture` (Nov 22 2026; there were no tests, now testset "dynamic_aperture"): the
  boundary along each angle is the first lost particle of the grid (checked against tracking the
  grid points with `track`), `Inf` if none, a zero column if the particle on the closed orbit is
  lost; `n_r` counts the radius 0. Fixed: `coordinates_number_type` was ignored on the CPU (Float32
  now half the time); `theta_lims` beyond π failed the sanity check (angles now compared modulo
  2π); `verbose=false` still printed; `BatchParam`s in the lattice gave a meaningless result
  silently (each grid particle saw another entry), now an error (`_has_batches`: the prepared
  chains' arguments and reference, ~60 ms on ESR, first call 4.62 -> 4.78 s). Default results
  bitwise unchanged (coasting, 6D, limited angles). With `delta_dependent_orbits` forced on a ring
  with RF, the orbits are computed without RF but tracking runs with RF on unless `rf_on=false` is
  passed: intentional (maintainer, Nov 2026; documented). A ramped reference energy fails in the
  closed orbit (not defined): left as is (maintainer).
- `Experimental.dynamic_aperture` sets `RFParams = nothing` on the cavities and restores them only 
  after steps that can throw (the main `dynamic_aperture` uses `rf_on=false` instead).
- Batched element lengths and reference energies: `find_closed_orbit` gives its Bunch a
  `BatchParam` `t_ref` (and `p_over_q_ref` for a batched energy) as `track` does (Nov 22 2026;
  `_co_reference`, computed once per call and passed to the residuals: before, both failed). Each
  entry equals the unbatched lattice's orbit (coasting and 6D; test "Closed orbit with batched
  lengths and energies", which errors without the fix); unbatched results bitwise unchanged (11
  cases incl. ESR and `twiss`); detecting batched lengths costs ~0.4 ms on ESR (`find_closed_orbit`
  13.3 -> 13.7-14.1 ms; summing the lengths, as `track` does, cost 0.8 ms). Still open: `twiss`
  with `batch_index` fails for batched lengths (it would need each length's `batch_index` entry
  for `s`) and for batched reference energies (`Cannot convert BatchParam to Float64`); batched
  element strengths work.
  `batch_dynamic_aperture(ring, names, X; ...)` (Dec 1 2026, `src/dynamic_aperture.jl`, from
  the prototype in `~/Documents/ESR/v7.0.0/18GeV/cpu-errors/da-tools.jl`): versions of the ring
  as the rows of `X` and the first index of the results (column `j` of `X`: the batch of
  `names[j]`, as a Bunch's `v[particle, coord]`; maintainer, Dec 1 2026), values of the context
  variables `names`, set as `BatchParam`s (with
  `withvalues`, so restored); one batched closed orbit (per version, or per version and δ with
  `delta_dependent_orbits`), one bunch (particles ordered version, δ, grid); the keywords of
  `dynamic_aperture` except `output_file`. Beam sizes are those of the ring as called; a version
  without a closed orbit gets zero columns (no error). Equal to `dynamic_aperture` per version
  to rounding: the beam sizes from `twiss` depend on sextupole strengths in the last bits even at
  an exactly zero closed orbit (β1 7.912967160251452/…388 for two settings of the docs ring,
  8e-15; not investigated), so the results differ by 1 ulp where a beam size does. Testset
  "batch_dynamic_aperture" (82 checks: per version against `dynamic_aperture`, coasting and
  6D; other optics and orbits against `track` of the grid points; no closed orbit; reversal;
  Float32; restored context; errors); negative control (`outer` instead of `inner` for the
  versions of the tracking): 56 fail. Docs: `dynamic-aperture.md`, "Many versions of a ring".
  **No code may rely on `BatchParam` indexing wrapping around** (particle i seeing entry
  mod1(i, length) when there are more particles than entries; maintainer, Dec 2 2026: it may be
  removed). Build every `BatchParam` with one entry per particle, as `batch_dynamic_aperture`
  does (`repeat(X[:, j], inner=...)`). Only `track`'s reference saving (`_set_reference!`,
  `_reference_result`), its batched `t_ref` (length of the batch) and the `batch_start`
  docstrings mirror the wrap: update them if it goes.
  Idea, not done (maintainer, Dec 1 2026: leave it for now): batches through `Knob`s (element
  properties, vector entries) instead of context variables only. Element `BatchParam`s work
  (batched closed orbit and tracking; a version bitwise equal to the unbatched lattice), but
  setting the number back leaves the group `BatchParam`-typed (`BMultipoleParams{BatchParam}`,
  `Kn1 = BatchParam(0.37)`), which `scalarize!` does not undo and `_has_batches` does not see;
  it would need e.g. `Beamlines.scalarize(::BatchParam)` in BeamTracking, and a decision on
  restoring `DefExpr` parameters (the knob rule replaces them).
  CPU, one thread, the docs example (3 versions): 3.38 s batched, 3.39 s as a loop of
  `dynamic_aperture` (no gain on the CPU; the point is large bunches on a GPU, not measured
  here). First call in a fresh process ~18 s (not in the precompile workload).
  On a GPU `backend` (Dec 1 2026) the closed orbits are found there too, in
  `coordinates_number_type` (CPU: Float64 as before, bitwise). Needed: BatchSolve's
  `BatchSolveMetalExt` (Metal has no batched linear solver: `b` is copied to the CPU, solved
  with the CPU solver, `x` copied back; the Jacobian of the batched AD already is a CPU
  `SparseMatrixCSC`), and Float64 constants out of GPU code (BatchSolve's batched convergence
  check, SciBmad's `_coast_check` tolerance: converted to the arrays' types). **Round-off floors
  of the closed-orbit Newton** (ESR with one quadrupole offset, ‖y‖ of the batch): Float64
  falls quadratically to 6e-16, then wanders 5e-14 to 3.3e-13 (so the default `abstol=1e-13`
  sits inside the Float64 noise: it passed at 8.9e-14); Float32 on Metal reaches ~1e-6 and
  wanders 6e-7 to 1.2e-6 (orbit 4e-7 m, δ 4e-6 off the Float64 one; negligible for a DA in
  units of σ). Neither is a fixed multiple of eps(T) (1500 vs 10). So BatchSolve's `newton!`
  got a round-off rule (`stalltol`, default eps(T)^(3/4): 1.8e-12, 6.3e-6): when ‖y‖ does not
  decrease and the previous ‖y‖ was below `stalltol`, the previous iterate is returned as
  converged. `abstol`/`reltol` keep their meaning (maintainer: some studies want a deliberately
  unconverged orbit, given by a larger `abstol` or a small `maxiter`). The 11 closed-orbit
  bitwise cases are unchanged; BatchSolve test "Convergence at round-off (stalltol)" (Float32
  x^2 - c, batched and not; `stalltol=0`: maxiter). Metal and CPU Float32 batch DA bitwise
  equal on the testset's ring (coasting and 6D, a setting without closed orbit), all entries
  equal to Float64. Needs BatchSolve 0.1.10 (PR #42, not released); no Metal test on
  CI. Speed against the CPU closed orbit not measured yet.
- `twiss` without `order` and `chrom` takes the orders the columns need (`_twiss_auto_orders`,
  from `_col_order` as `TwissExpr`): driving terms raise `order`, the other columns `chrom`; with
  synchrotron motion both. Default columns: order 1 (bitwise unchanged). Summary values (e.g. the
  chromaticities) still need `chrom` given. A term of an amplitude-dependent value that the
  truncation does not resolve is an error (`_adv_get`; before silently 0 or inexact): δ-terms need
  the maximum order 1+delta+2ΣJ and δ to order delta, amplitude terms all phase space variables to
  that order (with mixed orders J1·J2 was 5e-7 off). Checked on 90 term/setting combinations
  against order 6: every accepted value agrees, 29 formerly silent wrong values are errors, 2 right
  ones (δ·J1 with mixed orders) are rejected. `getterm` of a plain number (order 1) explains.
  The spin tune comes from the constant part of the spin map, so its terms need one order less
  (`degree0` = 0 in `AmplitudeDependentValue`, 1 otherwise): measured on a coasting and a 6D ring
  (11 terms, 14 settings), the rule accepts only exact values and rejects every wrong one; with
  the orbital rule `getterm(qspin, delta=1, J1=1)` at order 3 was rejected (nonlinear-twiss
  notebook). Damping has no amplitude terms (no nonlinear normal form with damping).
  `TwissExpr` takes the same order (`_leaf_order`; tested, one order lower fails 2 checks).
  Terms (maintainer, Nov 2026): indexing an amplitude-dependent value gives a derivative,
  `q1[delta=2]` = ∂²q1/∂δ² (the coefficient times the factorials; first-order terms are
  unchanged), in tables and `TwissExpr` (factor in `_to_p`), consistent with `dx_n`; `getterm`
  stays the Taylor coefficient (as printed). `dq1_n`, `dq2_n` = `q[delta=n]` in both;
  `te.dq1[J1=1]` is an error (it silently gave q1[J1=1], dropping the δ). `value` and
  `value_and_jacobian` return complex values and Jacobians for complex expressions (h terms);
  targets and `minimize` still need `abs`/`real`/`imag`. Idea, not done: split a complex target or
  `minimize` expression into its real and imaginary parts automatically (smooth residuals; `abs`
  has a kink at 0) — measure against `abs` on a sextupole match first. The table column type
  is `TwissColumn` (was `TwissColumnVector`; `TwissExpr`'s internal one is `_TwissExprColumn`),
  and the tracking types are `TrackResult`, `TrackConfig`, `TrackColumn` (Nov 2026). `Experimental` (`one-torus.jl`, `coord == 0`
  with `ais`) uses `tw.table.a[1]`, which does not exist (`tw.df`). `max_one_torus(…;
  verbose=false)` still prints every turn.
- Precompile workload and MatrixKick's two paths (Nov 30 2026): an upright quadrupole (also
  Kn1 < 0) compiles the plane-by-plane kernel (`ks1 = nothing`), a skew or tilted one the coupled
  kernel. `qd1` (`tilt1=1e-3`) and `qd` (`Ks1=1e-4`, with `Ks20`) of the workload FODO are coupled
  (1 and 2 multipoles); `qf`, `qf1` upright (before, `qd1` and `qd` compiled the rotation path,
  and nothing the coupled kernel). One build each (Julia 1.10, M4): 187 -> 196 s, peak 14.8 ->
  12.4 GB (both within the spread between runs), image 589 -> 656 MB; first calls on a line with
  coupled quadrupoles `twiss` 1.97 -> 1.45 s, `track` 1.00 -> 0.77 s; ESR unchanged (0.81, 0.06).
- Knobs on quadrupoles of zero strength (Kn1 or Ks1, MatrixKick) work since Nov 30 2026
  (BeamTracking: no rotation into the magnet's frame, see "Parametric derivatives at nearly equal
  tunes"); before, GTPSA aborted Julia in `sqrt(+0)`. Tested against differences ("Derivatives at
  equal tunes and at zero quadrupole strength"). Still not analytic at zero field: a straight
  BendKick dipole with a skew component (rotated by `atan(ks, kn)`).
- `_dampdec` returns an `Int` 0 without radiation; 
  `coast_check` ignores its `v0`; derivative columns have no units; to check: the 6D dispersion 
  `H3[k,6]` without normalization by `H3[6,6]`.
- Docs (`docs/`) were updated page by page in TOC order (`docs/toctree.md`, see "Writing docs"); 
  all pages are done (README, `lattices/RCSV5S0.jl` too). A second review in the settled style
  (Nov 22 2026) went through every page (twiss, parametric-nf, optimize, fma rewritten; physics
  pages checked against the kernels); Sphinx builds without warnings. Release texts for 0.8:
  `~/scibmad-release/scibmad-0.8-release-notes.md`, `scibmad-0.8-pr.md` (the whole branch),
  `slack-0.8.md`. `coordinates.md` no longer describes 
  what SciBmad does not have (floor coordinates, `FloorParams`, `Girder`, `Fork`, reversed 
  elements, reflection patches); it keeps the frame math the misalignment sections use. 
  `twiss.md` has an open-lattice example (`initial` and `a_initial`, tested in "Open-lattice Twiss"
  and "Open-line Twiss from initial Twiss parameters").
  Open for the maintainer:
  - A showcase draft (README gallery, first-look example, Speed section, a Performance page with
    figures) is on the local branch `docs-showcase`, not for release; figure data and scripts in
    `~/scibmad-benchmarks/docs-figures/`.
  - SaganCavity: an element with `dE_ref` carries `InitialBeamlineParams`, so it must be the first
    element of a `Beamline` (a `Branch` splits there; BeamTracking's tests use `Branch`). On crest
    (default `zero_phase`), 1 MV gives an electron 1 MeV: `dE_ref = 1e6` leaves pz at 5e-17
    (checked Nov 22 2026; the old docs example had 1 MV with `dE_ref = 0.1e9`, pz −0.09). The
    tracking and physics pages were checked against the kernels (cells, `L_active`, edge,
    energy and ponderomotive kicks, misalignment frames of `coordinates.md`: all agree).
  - SaganCavity spin: the energy kick rotates the spin twice (before and after the kick) with the 
    full `dE*c/P0c` field each time, i.e. twice ∫E_z (the fringe uses half of its field each 
    time). Bmad's lcavity (`this_energy_kick` in `track_a_lcavity.f90`) does the same; tracked 
    alone, the kick rotates exactly 2x the Thomas-BMT angle as dE → 0, and with half the field 
    it matches to the trapezoidal error. Reported to Bmad; fix both after confirmation.
- Python (juliacall) has no keywords in indexing: `res.x[turn=3]` is written
  `jl.getindex(res.x, turn=3)` (juliacall passes Python keywords as Julia keywords; checked Nov 22
  2026 for `res.x` with and without a location and `tw.q1[delta=1]`). `installation.md` ("Using
  SciBmad from Python") states this generally, without results the reader does not know yet.
  Twiss columns index as usual (`tw.beta1[jl.qd]`; `np.asarray(tw.beta1)` is a float64 array).
  Idea (maintainer, Nov 2026: in the Python wrapper, no Julia changes; not done): the wrapper
  would wrap result objects so that `res.x(qd, turn=3)` and
  `tw.beta1(qd, "exit")` call it, translating a name for `end`, `slice(None)`/"all" to a Julia
  colon, Python ranges/lists to Julia vectors, strings like "exit" to symbols.
- Notebooks (`examples/julia`) are rerun with `jupyter nbconvert --to notebook --execute --inplace` 
  (condamatt env) and `JUPYTER_PATH=<scratch>/jupyter`, holding a kernelspec with the notebooks' 
  kernel name that runs a scratch environment (plus Plots, CairoMakie, LaTeXStrings, Metal, IJulia),
  so the notebook metadata and `~/Library/Jupyter` stay unchanged. Check every number quoted in 
  the markdown against the new output (orbit-response quoted a stale dy/dtilt, 3% off).
  The kernelspec needs `--color=yes` in its `argv` (as IJulia's `installkernel` writes it):
  without it `Base.have_color` is `nothing`, IJulia passes that as `:color` of its stderr, and
  GPUCompiler's `__init__` fails ("Cannot convert Nothing to Bool") on `using SciBmad`. Execute into
  the scratch directory first (`--output-dir`), compare the outputs with the committed notebook,
  then copy it back. nbconvert stores every `\r` progress update (`dynamic_aperture`'s "Finished
  turn ...") as its own output; merge consecutive stream outputs and keep the text after the last
  `\r` per line, as the committed notebooks have it. The login shell sets
  `PYTHON_JULIACALL_PROJECT` and `PYTHON_JULIACALL_EXE` to empty strings, which juliacall rejects:
  set them (to the scratch environment and its Julia) along with the `PYTHON_JULIAPKG_*` ones.
  Last run Nov 22 2026, all six notebooks: outputs identical to the committed ones except
  `ags-spin-ramp` (Julia: the `TrackResult` display and the elapsed time; committed).
  IJulia ≥ 1.34 has no `src/kernel.jl`: the kernelspec runs `-e "import IJulia;
  IJulia.run_kernel()" {connection_file}`. The Python notebooks run through juliacall with
  `PYTHON_JULIAPKG_PROJECT=<env>`, `PYTHON_JULIAPKG_OFFLINE=yes`, `PYTHON_JULIAPKG_EXE=<julia>`;
  PythonCall in that env must be juliacall's version (0.9.31 for condamatt's juliacall; with a
  newer one Python fails to start: "initialization of math did not return an extension module").

### Writing docs

This is how the maintainer wants documentation written. It was worked out page by page with them
(Nov 2026), above all on `docs/src/twiss.md`, which is the model page: read it before writing a
page. The maintainer rejected several drafts before this; the rules below are what made the
difference. Docstrings follow the same rules.

**The goal.** Two readers must both be served. A newcomer, who knows nothing about SciBmad's
internals and often little physics, must be able to follow from top to bottom. An expert, who
reads every word, must not find any statement imprecise, awkward or slightly wrong. Keep the
physics light, but every nuance correct. Text that reads like generic AI output (long sentences
of clauses chained with commas, semicolons and colons; vague words; explanations of everything
up front) is rejected: the maintainer said such a paragraph made them feel their "brain
dissociating".

**Structure of a page** (as `track.md` and `twiss.md`):
- A short introduction: what the function or feature is for, in one or two paragraphs. Not a
  summary of every option.
- Then a `Basics` section that starts with the simplest call and its output, and only then
  explains that output (what is shown, what it means, how it was computed).
- Every further section starts with an example of its case, then explains it, then shows the next
  complication. Never explain all concepts up front and give the examples afterwards: the
  maintainer asked twice to "break up the paragraphs around the whole page for a simpler build
  up".
- Ideas go where they are first needed. E.g. on `twiss.md` the modes are introduced in Basics
  where `q1`/`beta2` first appear, `chrom` in the chromatic section, `initial` in Open lines,
  `start`/`stop` in their own section after Open lines (because its open-line example uses
  `initial`).
- Lists of options, columns, values or rules go in a table or a bulleted list, not in one long
  sentence. The `{docstring}` reference goes at the end of the page (or of its section).

**Sentences and paragraphs.**
- One idea per paragraph. Short sentences. Avoid chains like "A, so B; C (D), and E: F".
  Rejected example (the location rules on `twiss.md`): "An element gives one value, so it must be
  in the beamline once (else it is an error); in a vector, `tw.beta1[[d]]`, it gives one value
  per placement, in beamline order. Names, vectors and ranges always give a vector. The end of
  the beamline is like a zero-length element: ..." Accepted: "If an element is placed more than
  once in the beamline, `tw.beta1[d]` is an error, because it is not clear which placement is
  meant. `tw.beta1[[d]]` gives the values at all of them. Names, vectors and ranges always give a
  vector, even if they match only one location." (and the corner case left to the docstring).
- No vague words or placeholders: "the central one", "stuff", "etc." for something that matters.
- Say *why* where it helps the reader decide (e.g. "the chromaticities need a beam without
  synchrotron motion, in which δ stays constant").
- Keep the tone of the surrounding pages. Don't add exclamations or marketing.
- Describe the physics and the method where the reader needs them (what `twiss` computes and
  how), but not software internals: say what a feature does for the reader in plain words (e.g.
  "with 32-bit coordinates all numbers in the tracking are 32-bit", not how they are lowered).

**Precision.** Every statement must be exactly true, including its scope:
- Name the conditions: tunes exist only for periodic beamlines (an open line has phase advances);
  the normal-form motion is "a rotation in each mode (a damped one with radiation damping)";
  "rotation by the tunes" is wrong at higher orders (the angle depends on the amplitude); the
  actions J "measure" the amplitudes (they are not the amplitudes); resonance driving terms are
  part of the nonlinear motion, not "a dependence on the amplitudes".
- Describe what the code really does. `twiss` does not "bring the map to normal form": it finds
  the closed orbit, computes the map once through the beamline as a Taylor series, computes its
  normal form (tunes and normalizing map), then tracks the normalizing map through the beamline
  and computes the lattice functions from it. Read the source before describing a method.
- Never overclaim. Measure before stating ("more knobs than targets: the knobs change as little
  as possible" was false for the default solver), and quantify approximations ("hardly depends on
  the misalignments (here 2e-4 of its size)" instead of "does not depend").
- Distinguish derivatives from Taylor coefficients, a column from a summary value, the stored
  value of a parameter from a derived one.
- Every number has its units; every printed value in a comment matches the output.

**Terminology** (use consistently on every page and in docstrings):
- "Twiss parameters" are only β, α and γ = (1+α²)/β. Phase advances, dispersion, coupling and
  tunes are not: say "lattice functions", "optics", "linear optics", or "what `twiss` computes".
- "Periodic" (or "closed") beamline, never "ring" for it: one cell of a ring can be analyzed as a
  periodic beamline by itself. "Ring" only for an actual ring. Open line: a transfer line, or a
  section of a ring given starting values.
- "Summary values" for the values for the whole beamline (`tw.q1`, `tw.etac`, ...); "columns" for
  the table; "normalizing map"; "mode 1 (horizontal-like)", "mode 2 (vertical-like)", "mode 3
  (longitudinal-like, synchrotron motion, only with RF cavities)".
- δ is the relative momentum deviation, the coordinate `pz`. "Branch" coordinates: a `Beamline`
  is a branch of a lattice (Beamlines' `Branch`), so the term is kept on the physics pages.
- One name per concept on a page; define it once.

**Nothing before its introduction.** Read the page in order and check that every term, keyword
argument, function, variable and symbol is introduced before it is used, in text and in code
cells (found on `twiss.md`: `chrom` used in a cell before it was explained, `rf_on`, "the map",
γ in `etac` (say "the Lorentz factor"), "invariant spin field"). Don't reuse a variable name for
something else later on the same page (`twc` was the chromatic table and later a cell's table;
redefining `qf` in a later section changed an earlier example's digits): give new objects new
names (`qa`, `twcell`, `thincell`). A later section may use objects from Basics.

**Examples (code cells).**
- Physically sensible values. Checked cases: an RF cavity with a realistic voltage for its length
  and a frequency that is a harmonic of the revolution frequency (`harmon=15`); `dE_ref` equal to
  the energy gain (the old example had 100 times the voltage); "another species" with the same
  sign of charge as the reference (muons in an electron ring, not positrons).
- The plain call, with the result in a comment next to it (`tw.beta1[qd] # 6.695 at the beginning
  of qd`). Round comment values to what matters (4 digits) unless the digits are the point. No
  helper functions; plain `for` loops, not `foreach(...) do`.
- Use the `remove-cell` tag only for setup the reader does not need (and save and restore real
  values there, never hard-code numbers that can drift).
- Prefer an example that also checks something independent where it is cheap (e.g. `fma.md`
  compares NAFF of tracked particles with the tune of `twiss`; `twiss.md` compares the `h3000`
  column with the thin-sextupole formula).

**Verify every claim.**
- Run every code cell of a changed page as a script (`awk` the `{code-cell}` blocks; to print the
  commented values, wrap each commented expression line in `println`), and compare every number
  in the text and comments with the output.
- Check every statement by running it, including "X cannot be done" and "X is an error", and
  check against the source that it is what happens and why (e.g. that the parent element of a
  placement errors for another reason than the one the test comment claimed).
- Check physics against an independent result: finite differences (with a convergence check in
  the step), tracking (orbits at ±δ, NAFF), Tao/Bmad, analytic formulas. Record the facts and
  numbers in this file (a physics guide is planned: keep derivations, conventions and measured
  facts here, e.g. the fixed-point refinement of `twiss`, the RF phase convention, the slip
  factor, the `h` columns, the detuning check against NAFF).
- Check docstrings against the code while documenting (`phase_trombone!` described its stored
  parameters wrongly) and fix them in the same round. Bugs found this way are fixed with a test
  and a negative control (or reported when they need a decision), not documented around. When
  the maintainer decides a behavior is intended (e.g. a knob replaces a deferred expression, as
  setting the parameter does), document it as the rule.
- Say in the report what was verified and how, and what was not (e.g. CUDA could not be tested).

**The maintainer's own edits.** They often edit a page while it is being reviewed. Their wording
is the source of truth: keep it, build around it, and only fix what is wrong (a typo, an inverted
condition such as "mode 3 if no RF cavities", a missing word) and say so in the report. Rewrap
their lines to 100 characters without changing words. When told "do it like I would", apply all
of the above to the whole page, not only to the paragraph mentioned.

**Process for a page.**
1. Back up the page to the scratch directory.
2. Read it in full as a newcomer and as a careful reader; list every problem (wrong, unclear,
   used before introduced, terminology, overclaims, examples that are not physical).
3. Run its code and check its claims (above), including against the source.
4. Rewrite: keep correct text unless the structure or style rules require a change; then reread
   the whole page imagining the maintainer's objections (run-on paragraphs, explanations before
   examples, undefined terms, awkward wording for experts, vague words, "ring" for periodic, a
   misused "Twiss parameters", an unverified number) and fix them.
5. Rerun the code; check line lengths (≤ 100 characters except tables); check links and labels
   with Sphinx (below).
6. Report concisely: what changed and why, what was verified and how, what is open.

**Mechanics.**
- MyST heading anchors are off: link to `(label)=` targets (`[Open lines](#twiss.open)`), and
  give sections that are linked to a label (`(twiss.orders)=`). Link to a page by file
  (`[Twiss](twiss.md)`) when its label has the page's name (`(twiss)=`): `#twiss` is ambiguous.
- Pages with code cells have the jupytext front matter and the `remove-cell` setup cell (see
  `twiss.md`).
- Check links, labels and MyST syntax with Sphinx alone, without executing code and without
  touching `docs/Project.toml` or `~/Library/Jupyter` (which `docs/build.py` changes): a venv in
  the scratch directory with `docs/requirements.txt`, an `rsync` copy of the repository, and
  `sphinx-build -b html -D nb_execution_mode=off -q . <out>` in its `docs/src`. Only the
  `{docstring}` lookups warn then (they need the docs' Julia environment). For the full build
  as CI runs it (every page executed, docstrings, Documenter), run `docs/build.py` on an `rsync`
  copy that is made a throwaway Git repository (`git init`, `remote add origin` the GitHub URL, one
  commit: Documenter needs it), with `PATH` starting with a directory holding `pip` and
  `sphinx-build` of the venv and a `julia` script that execs the Julia 1.13 binary by its full
  path (CI uses Julia `1`; a script calling `julia +release` finds itself and loops), with
  `JUPYTER_DATA_DIR`/`JUPYTER_PATH` in the scratch directory (the IJulia kernel goes there), and
  with the local clones developed into the copy's `docs` environment first (unregistered
  versions). Nov 22 2026: builds; the only warning is the highlighting of the intended error's
  traceback on `tracking-methods.md` (relaxed mode, cosmetic). The `{docstring}`
  directive evaluates the name in `Main` after `using SciBmad`: unexported names need the module
  (`{docstring} SciBmad.value_and_jacobian`).
- Every name used in examples must work as written after `using SciBmad` (unexported functions
  are written with `SciBmad.`, e.g. `SciBmad.value_and_jacobian`, which is not exported because
  DifferentiationInterface exports a function of the same name).

**Julia and Python versions of the pages** (`docs/_ext/dual_language.py`, Nov 2026): the site is
built twice from the same pages, Julia at the root and Python under `python/` (`sphinx-build -D
docs_language=python`, done by `docs/build.py`), with a "Julia | Python" switch in the top bar
(`_static/language-switch.js`: same page and section, the choice remembered in localStorage).
- Every Julia `{code-cell}` is followed by its Python version, a `{code-cell} python` (also the
  hidden `remove-cell` setup cells); a ```` ```julia ```` block by a ```` ```python ```` block.
  The Python build fails on a Julia cell without one (unless tagged `julia-only`).
- Text for one language: `:::{only} julia` / `:::{only} python` blocks (the closing `:::` alone on
  its line, and no headings inside: headings stay the same in both versions), inline
  `` {jl}`code` ``/`` {py}`code` `` (code) and `` {jltext}`...` ``/`` {pytext}`...` `` (text).
  In the Python build, `` `true` ``, `` `false` ``, `` `nothing` `` in inline code become `True`,
  `False`, `None` by themselves; `docs_python_rewrites` in `conf.py` maps paths (the tutorial's
  `lattices/05-ring.jl` -> `lattices/ch05_ring.py`, `examples/julia/` -> `examples/python/`).
- The Python version talks to Python users as the Julia version talks to Julia users
  (maintainer, Dec 3 2026): it shows how to do things in Python, at the same ease, and never
  compares with Julia ("as in Julia", "in Julia `x[turn=n]`", "Julia's `@knob`"). Python users
  do not know Julia and should not need to. Julia is named only where the reader must act on it
  (callbacks are Julia code, `sb.julia.package`, the speed of Python functions in `sb.DefExpr`).
  The Julia-to-Python rules and the interface's internals are on `developers.md` ("For
  Developers", in About), not in the user pages; the page "SciBmad from Python" and the
  tutorial's Python appendix were removed for this. Installation: conda or pip, not both.
- The Python examples follow PySciBmad's rules (`docs/src/developers.md`, "What Python Writes
  Differently"): `import scibmad as sb`,
  `with sb.elements():`, `sb.Knob(qf, "Kn1")`, `res.x(turn=3)`, `-1` for `end`, `0:1.23` for an
  s-range, `"exit"` for `:exit`, `sb.optimize`, `sb.sum(sb.abs2, exprs)` for a sum of squares,
  NumPy, Matplotlib (`matplotlib.figure.Figure`, which a notebook shows once when it is the cell's
  value), `np.random.default_rng` (not Julia's RNG; no prose quotes the random numbers), except
  where the result must equal Julia's: `CMAES(rng=sb.julia.package("Random").Xoshiro(1))`.
- Check a page's Python version by running its cells as a notebook would, against the Julia
  output: every page and the whole Ring Design tutorial gave the Julia numbers (bitwise where
  compared: the chapter 14 lattice, all matched knobs and columns; Dec 2 2026, for 0.9: every
  number the Python cells print appears in the Julia output of the same cell, to the digits
  shown, on the optimization pages (CMAES runs with `Xoshiro(1)` included), the dynamic
  aperture, quickstart, parametric normal form and tutorial pages). Recipe (scratch scripts):
  apply `transform(text, "python")` of the extension, `exec` each python cell, `eval` the last
  expression; and build both versions with Sphinx without execution (no warnings besides the
  docstring lookups).
- The example notebooks have Python versions in `examples/python` (each built from the Julia
  notebook: its markdown, Python code; executed with nbconvert and `SCIBMAD_JULIA`/
  `SCIBMAD_PROJECT` set). The tutorial's lattices are the Python package
  `docs/src/ring-design/lattices` (`ch01_fodo.py` ...).

## PySciBmad

`python/` of this repository (its README describes the layout). It was the repository
bmad-sim/PySciBmad until Dec 2026 (moved with its history; its PRs are `bmad-sim/PySciBmad#n`).
One PR changes SciBmad and its Python side together; `.github/workflows/Python.yml` tests the
package against the checkout, and `docs/build.py` installs it from `python/`. Both are
GPL-3.0-or-later (maintainer, Dec 2026; SciBmad.jl was LGPL-2.1-or-later, and PySciBmad's LICENSE
file was the LGPL-2.1 text while its metadata said GPL-3.0-or-later). Facts and decisions
(Nov 2026):
- Generic: no list of SciBmad's API. Proxies by category of the Julia value (number-like when
  `+(::T, ::Float64)` exists, array, collection, function/type, module); attributes are Julia
  properties, `obj[...]` Julia indexing (negative integers from `end`, `sb.end`/`sb.begin`,
  slices of floats are s-ranges), `obj(...)` a call, or indexing with keywords when the value is
  not callable. Julia arrays of plain numbers are NumPy arrays (CPU: views of Julia's memory);
  other arrays index from 0 like NumPy. Beamline indexes, particle numbers and the entry of
  `Knob(obj, prop, i)` stay Julia's (from 1): translating them would need knowledge of every
  index-like value (e.g. `beamline_index`) and break with new ones (decision to confirm).
- Strings are passed as Symbols where a function has no String method (`callfunc` in
  `_glue.jl`: retry on a MethodError of the called function, or a keyword TypeError).
- `sb.DefExpr(f)` calls `f` once with symbolic context variables (`ctxvar`) and keeps the Julia
  `DefExpr` built by the operators: no Python at evaluation (traced and Julia closures gave
  bitwise equal tutorial results); `math.*`, `if`s, `np.clip` fall back to calling Python.
- Display: `show` with `IOContext(:python => true)`; SciBmad uses it for its hints of indexing
  with keywords (`_kwindex` in `track.jl`: `x(turn=n)` for Python, unchanged in Julia).
- Runtime: the Julia is chosen at `import scibmad` (explicit, env vars, config, juliacall's env
  vars, the conda distribution in the environment, the downloaded distribution, juliapkg).
  juliacall's Python package must be PythonCall's exact version (an assert): for a given project and
  the distribution, the copy in PythonCall's `pysrc` is put first on `sys.path`.
  `PYTHON_JULIACALL_HANDLE_SIGNALS=yes` by default: without Julia's signal handlers, any second
  Julia thread (threads > 1, and the wait thread of Metal.jl) crashes the process at a GC safepoint
  (SIGBUS in `ijl_process_events`, seen with the GPU dynamic aperture). Julia's SIGINT handler would
  then end the process on Ctrl-C (in Python code too), so Python's handler is put back after Julia
  starts: Ctrl-C raises KeyboardInterrupt when Julia returns (checked both ways). juliacall's
  IPython extension is not autoloaded (scibmad redirects Julia's stdout to the notebook itself,
  flushed after each cell; 90 kB of progress lines checked).
- The SciBmad distribution needs two PythonCall patches to be started from Python
  (`distribution/meta/patches/PythonCall`: `src/Core/stdlib.jl`, `ROOT_DIR` baked in;
  `src/C/C.jl`, no bundled Python when embedded). Tested on a hard-linked copy of the installed
  0.6 distribution.
- pip installations download the distribution (Dec 3 2026, maintainer: a pip install must not
  compile SciBmad, whose precompile needs 12-15 GB; `_runtime.py`, "Downloading the SciBmad
  distribution"): on the first use (`start()`, not at import), the conda package of the platform
  from the GitHub release `v{SCIBMAD_VERSION}`, found with the index `scibmad-<v>-index.json`
  that Release.yml attaches (file, sha256, size per conda platform; merged with the index on the
  release, so rebuilding some platforms keeps the others), else from the conda channel (only the
  newest releases). Unpacked with `zipfile` + `compression.zstd` (3.14) or `backports.zstd`
  (a pip dependency below 3.14) + `tarfile` (`filter="data"`, checks by hand where Python lacks
  it) into `distributions_dir()/<version>` (`~/.local/share/scibmad-dist`, short for Windows'
  259 characters: the payload's longest path has 160), renamed into place (no lock: concurrent
  processes each download, the first rename wins; retried on Windows). The package is
  relocatable (the recipe turns relocation and prefix detection off). PyPI wheels were the
  alternative: rejected for PyPI's limits (100 MB per file, 10 GB per project by default; ~1 GB
  per file needed), no symlinks in wheels, a copy per venv. A 404 for the index (version or
  platform not published) falls back to juliapkg with a notice; an unreachable release is an
  error (not a silent 12 GB compile). `SCIBMAD_DOWNLOAD=no`/`config --download no`,
  `SCIBMAD_DISTRIBUTIONS`/`config --distributions`, `SCIBMAD_DIST_URL` (tests, mirrors).
  macOS: files written by Python carry no quarantine mark (checked: `urllib`, `gh` downloads and
  the unpacked tree), so Gatekeeper does not check them; `julia` is signed by the Julia project,
  the pkgimages ad hoc by the linker; the marks are removed if the download has one. Measured
  (macOS arm64 package of the Release run on #183, SciBmad 0.8.0, local server): download +
  unpack + start + `using SciBmad` 33.6 s, 2.7 GB, nothing compiled into the user depot, first
  `twiss` q1 equal to the conda-style run. Tests `tests/test_download.py` (local HTTP server, fake
  packages; one negative control per safeguard fails one test each).
- 0.9 (Dec 2 2026, PySciBmad branch `scibmad-0.9`): `sb.optimize` (alias of `optimize!`;
  `sb.match` is gone with `match!`). Keyword arguments and properties named like a Python
  keyword take a trailing underscore (PEP 8), `sb.CMAES(lambda_=8)` (`_julia_name` in
  `_core.py`). The quantities of a lazy dynamic aperture (`_DAExprColumn`, e.g. `lda.area`) are
  arrays for Python (`LAZY_ARRAY` in `_glue.jl`), so they index from 0 like the NumPy arrays of
  `dynamic_aperture`'s result (`lda.area[0]` is `da.area[0]`); before, they took Julia's indexes.
  SciBmad takes for Python: fidelity levels as dictionaries with String keys (`_fidelity_level`),
  `CMAES(weights=...)` as a matrix with a weight vector per row (a Python list of lists is a
  matrix). `pareto_front(res).index` holds Julia row numbers of the archive (from 1): the docs
  use `.x` and `.f` (decision to confirm with the other index-like values above).
- Tests: `python/tests` (each feature against Julia), with `SCIBMAD_JULIA`/`SCIBMAD_PROJECT`
  pointing to a Julia project with the dev'd packages and PythonCall. In this sandbox, Pkg
  operations that need the network hang when run in the background: run them in the foreground.

