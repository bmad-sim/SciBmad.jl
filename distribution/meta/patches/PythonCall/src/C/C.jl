"""
    module PythonCall.C

This module provides a direct interface to the Python C API.
"""
module C

using ..Utils

using Base: @kwdef
using UnsafePointers: UnsafePtr
using Libdl:
    dlpath, dlopen, dlopen_e, dlclose, dlsym, dlsym_e, RTLD_LAZY, RTLD_DEEPBIND, RTLD_GLOBAL
using Preferences: @load_preference

# do not load CondaPkg if the exe preference is set to something else
if @load_preference("exe", "@CondaPkg") == "@CondaPkg"
    using CondaPkg: CondaPkg
end

import ..PythonCall:
    python_executable_path, python_library_path, python_library_handle, python_version

include("consts.jl")
include("pointers.jl")
include("extras.jl")
include("context.jl")
include("api.jl")

# --- SciBmad-Distribution patch -------------------------------------------
# See README.md, "Patches".
#
# Left to itself, `init_context` below asks CondaPkg to download and resolve a
# Python environment. Inside this distribution that is wrong twice over: an
# installed bundle is read-only, and during the build the environment resolves
# empty, so initialisation dies with
#
#     Python executable ".../.CondaPkg/.pixi/envs/default/bin/python" does not exist
#
# taking every package that has a PythonCall extension down with it. Point
# PythonCall at the Python_jll interpreter that ships in the bundle instead.
#
# This runs in `__init__` rather than from `meta/startup.jl` because the build
# needs it too: `Pkg.precompile` compiles extensions in worker processes that
# never see a startup file, and loading an extension loads its triggers, which
# runs this `__init__`.
#
# In a normal session the JLL is loaded every time, even when the environment
# variables below are already set. Loading it is not only how the paths are
# found: it dlopens the interpreter's dependent libraries into this process, and
# Python needs them there. `_ctypes.so`, which `juliacall` imports while
# initialising, asks the dynamic loader for `@rpath/libffi.8.dylib`, which lives
# in a different artifact than the interpreter and resolves only because the JLL
# has already loaded it. Environment variables are inherited by Pkg's precompile
# workers but loaded libraries are not, so a worker that skipped this would find
# an interpreter it cannot import `ctypes` from.
#
# A precompile worker gets the same result without loading the JLL; see
# `use_bundled_python_while_precompiling!`.
#
# An interpreter chosen with `JULIA_PYTHONCALL_EXE` or the `exe` preference is
# left alone, and the JLL is not loaded at all then. Loading it would put the
# bundled libpython into a process that is about to load another one, and unless
# both are the same version Julia crashes.
const PYTHON_JLL = Base.PkgId(
    Base.UUID("93d3a430-8e7c-50da-8e8d-3dfcfb3baf05"),
    "Python_jll",
)

# Point PythonCall at the bundled interpreter without loading Python_jll.
#
# A cache file records every module that was loaded in the process that wrote
# it, and loading the cache loads them all again. If this `__init__` loaded
# Python_jll in a precompile worker, the cache of every PythonCall extension
# would require it, and `using SciBmad` in a Julia started from Python would
# load it into the user's Python. That puts a second libpython into the process,
# and Python_jll's `__init__` sets `PYTHONHOME` to its own artifact, after which
# every Python that process starts (`subprocess`, `multiprocessing`) looks for
# its packages in the bundled interpreter. `meta/conda/stage.jl` checks that no
# cache requires Python_jll.
#
# So find the interpreter through its `Artifacts.toml`, and dlopen libffi, the one
# dependent library that initialising PythonCall needs. `PYTHONHOME` is not set:
# PythonCall asks the interpreter where its home is and tells libpython.
function use_bundled_python_while_precompiling!()
    python = jll_artifact_dir(PYTHON_JLL, "Python")
    python === nothing && return
    exe = joinpath(python, "bin", "python3")
    libpython = find_library(python, r"^libpython3(\.\d+)?\.(so|dylib)$")
    (isfile(exe) && libpython !== nothing) || return
    libffi_jll = Base.identify_package(PYTHON_JLL, "Libffi_jll")
    if libffi_jll !== nothing
        dir = jll_artifact_dir(libffi_jll, "Libffi")
        libffi = dir === nothing ? nothing : find_library(dir, r"^libffi\..*(so|dylib)$")
        libffi === nothing || dlopen(libffi)
    end
    get!(ENV, "JULIA_CONDAPKG_BACKEND", "Null")
    get!(ENV, "JULIA_PYTHONCALL_EXE", exe)
    get!(ENV, "JULIA_PYTHONCALL_LIB", libpython)
    return
end

# Whether the user chose an interpreter other than the bundled one. The variable
# may also hold the bundled one, inherited from the Julia process that started
# this one. `samefile` follows links, so a virtual environment made with the
# bundled interpreter counts as bundled, as it should: it needs its libraries.
function chose_other_python()
    choice = Utils.getpref_exe()
    choice == "" && return false
    exe = chosen_python(choice)
    python = jll_artifact_dir(PYTHON_JLL, "Python")
    (exe === nothing || python === nothing) && return true
    bundled = joinpath(python, "bin", "python3")
    return !(ispath(exe) && ispath(bundled) && Base.samefile(exe, bundled))
end

# The path of the interpreter that `init_context` will use for an `exe` setting
# that names one, or `nothing` (`@CondaPkg`, `@PyCall`, or not found).
function chosen_python(exe::String)
    if exe == "@venv"
        venv = abspath(dirname(Base.active_project()), ".venv")
        return Sys.iswindows() ? joinpath(venv, "Scripts", "python.exe") :
               joinpath(venv, "bin", "python")
    end
    startswith(exe, "@") && return nothing
    isabspath(exe) && return exe
    ('/' in exe || '\\' in exe) && return abspath(dirname(Base.active_project()), exe)
    return Sys.which(exe)
end

const ARTIFACTS = Base.PkgId(
    Base.UUID("56f22d72-fd6d-98f1-02f0-08ddc0907c33"),
    "Artifacts",
)

# The directory of a JLL's artifact, or `nothing` if it is not installed.
function jll_artifact_dir(jll::Base.PkgId, name::String)
    src = Base.locate_package(jll)
    src === nothing && return nothing
    toml = joinpath(dirname(dirname(src)), "Artifacts.toml")
    isfile(toml) || return nothing
    # Not a dependency of PythonCall, so it cannot be imported above.
    artifacts = Base.require(ARTIFACTS)
    call(f, args...) =
        Base.invokelatest(Base.invokelatest(getglobal, artifacts, f), args...)
    hash = call(:artifact_hash, name, toml)
    hash === nothing && return nothing
    dir = call(:artifact_path, hash)::String
    return isdir(dir) ? dir : nothing
end

function find_library(dir::String, pattern::Regex)
    libdir = joinpath(dir, "lib")
    isdir(libdir) || return nothing
    libs = filter(contains(pattern), readdir(libdir))
    return isempty(libs) ? nothing : joinpath(libdir, first(libs))
end

function use_bundled_python!()
    # Python_jll's `x86_64-apple-darwin` build is unusable, so this platform is
    # treated like the ones that have no build at all. The library is compiled
    # with a 10.10 deployment target, which makes clang guard the 10.12-only
    # `getentropy` call in `pyurandom` with `__builtin_available` -- a call to
    # the compiler-rt helper `___isPlatformVersionAtLeast`. In this build that
    # symbol is a flat-namespace dynamic lookup that nothing in the process
    # resolves (not libSystem, not the interpreter, not Julia), so it binds to
    # NULL and the first thing `Py_InitializeFromConfig` does is jump to
    # address zero. `python3 -V` survives because it returns before reaching
    # that code; everything else dies with SIGSEGV. The `aarch64-apple-darwin`
    # build targets macOS 11, where `getentropy` needs no guard, which is why
    # this one platform is affected and the others are not.
    Sys.isapple() && Sys.ARCH === :x86_64 && return
    # Python_jll has no Windows build, and is absent from projects that do not
    # depend on it. Both are fine; PythonCall then resolves Python as usual.
    Base.locate_package(PYTHON_JLL) === nothing && return
    if chose_other_python()
        # CondaPkg would make its environment inside the install directory. Unless
        # the user configured it, keep it off here too.
        get!(ENV, "JULIA_CONDAPKG_BACKEND", "Null")
        return
    end
    if ccall(:jl_generating_output, Cint, ()) != 0
        use_bundled_python_while_precompiling!()
        return
    end
    jll = Base.require(PYTHON_JLL)
    Base.invokelatest(jll.is_available) || return
    get!(ENV, "JULIA_CONDAPKG_BACKEND", "Null")
    get!(ENV, "JULIA_PYTHONCALL_EXE", getfield(jll, :python_path)::String)
    get!(ENV, "JULIA_PYTHONCALL_LIB", getfield(jll, :libpython_path)::String)
    return
end

# Second half of the same problem, for every interpreter but the bundled one:
# CondaPkg's, on the platforms `use_bundled_python!` leaves to it, and one the
# user chose. There PythonCall has to find libpython itself, which it does by
# running `src/C/find_libpython.py` -- at a path baked in by `@__DIR__`
# when PythonCall was precompiled, which is inside the build machine's staging
# directory and does not exist on the installed machine. (This is the same
# relocation problem the `src/Core/juliacall.jl` patch solves for `ROOT_DIR`.)
# Run the script from where PythonCall actually is and hand the result over in
# `JULIA_PYTHONCALL_LIB`, which stops `init_context` reaching the baked path.
#
# Every step is allowed to give up: anything that goes wrong here just leaves
# PythonCall to do what it would have done anyway.
const PYTHONCALL = Base.PkgId(
    Base.UUID("6099a3de-0909-46bc-b1f4-468b9a2dfc0d"),
    "PythonCall",
)

function find_libpython!()
    # Set by `use_bundled_python!`, by the user, or by a `lib` preference -- in
    # every case there is nothing to find.
    Utils.getpref_lib() === nothing || return
    choice = Utils.getpref_exe()
    exe = choice in ("", "@CondaPkg") ? condapkg_python() : chosen_python(choice)
    (exe !== nothing && isfile(exe)) || return
    src = Base.locate_package(PYTHONCALL)
    src === nothing && return
    script = joinpath(dirname(src), "C", "find_libpython.py")
    isfile(script) || return
    # The same environment `init_context` runs Python in.
    cmd = addenv(`$exe $script --list-all`,
                 "PYTHONIOENCODING" => "UTF-8", "PYTHONHOME" => nothing)
    for lib in eachline(cmd)
        # Opened here as `init_context` does, so that it gets one that works.
        if isfile(lib) && dlopen_e(lib, CTX.dlopen_flags) != C_NULL
            ENV["JULIA_PYTHONCALL_LIB"] = lib
            return
        end
    end
    error("Found no libpython (a shared library) for $exe that can be loaded.")
end

function condapkg_python()
    isdefined(@__MODULE__, :CondaPkg) || return nothing
    # `Null` means "use the `python` on PATH", and `envdir` throws there. The
    # builds without a bundled interpreter run like this too.
    Base.invokelatest(CondaPkg.backend) === :Null && return Sys.which("python")
    envdir = Base.invokelatest(CondaPkg.envdir)::String
    return Sys.iswindows() ? joinpath(envdir, "python.exe") :
           joinpath(envdir, "bin", "python")
end

function __init__()
    # Started from Python (juliacall: `__JULIA_PYTHONCALL_EMBEDDED_LIBPTR__` is set by
    # juliacall), PythonCall uses the Python it is embedded in. The bundled interpreter must
    # not be loaded into that process then (a second libpython), and there is nothing to find.
    if !haskey(ENV, "__JULIA_PYTHONCALL_EMBEDDED_LIBPTR__")
        try
            use_bundled_python!()
        catch err
            @warn "Could not point PythonCall at the bundled Python interpreter." err
        end
        try
            find_libpython!()
        catch err
            @warn "Could not locate a Python library for PythonCall to load." err
        end
    end
    init_context()
end

end
