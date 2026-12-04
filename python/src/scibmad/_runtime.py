"""Finding and starting the Julia that runs SciBmad.

Julia is started once per Python process, on the first use of a SciBmad name (or by
:func:`scibmad.init`). Which Julia is used is decided in this order:

1. the arguments of :func:`scibmad.init`;
2. the environment variables ``SCIBMAD_JULIA`` (a Julia executable) and ``SCIBMAD_PROJECT``
   (a Julia project in which SciBmad is installed);
3. the configuration file (``python -m scibmad config --julia ...``);
4. the SciBmad distribution installed in the current (conda) environment
   (``conda install -c scibmad-forge scibmad``), which comes with everything precompiled;
5. otherwise the same distribution, downloaded once per user from the GitHub release of
   SciBmad (``download_distribution``; turned off with ``SCIBMAD_DOWNLOAD=no`` or
   ``python -m scibmad config --download no``);
6. where there is no distribution for this platform, or downloads are turned off, Julia and
   SciBmad are installed automatically (with juliapkg, into the Python environment) the first
   time, which compiles SciBmad: this takes long, and a lot of memory, once.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

# The SciBmad release this version of the Python package is made for. With an automatic
# installation exactly this version is installed; other Julia installations are checked against
# SUPPORTED (a newer minor release may need a newer Python package).
SCIBMAD_VERSION = "0.9.1"
SUPPORTED = ((0, 9), (0, 10))  # [lower, upper) as (major, minor)

_GLUE = Path(__file__).with_name("_glue.jl")

STATE: dict = {"jl": None, "info": None}


class JuliaNotFoundError(RuntimeError):
    pass


class DistributionDownloadError(JuliaNotFoundError):
    pass


# ---------------------------------------------------------------------------------------------
# Configuration


def config_dir() -> Path:
    if os.name == "nt":
        base = os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming"
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "pyscibmad"


def cache_dir() -> Path:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "pyscibmad"


def config_file() -> Path:
    return config_dir() / "config.json"


def read_config() -> dict:
    try:
        return json.loads(config_file().read_text())
    except (OSError, ValueError):
        return {}


def write_config(cfg: dict) -> None:
    path = config_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2) + "\n")


# ---------------------------------------------------------------------------------------------
# The SciBmad distribution


def _prefixes():
    seen = []
    for p in (sys.prefix, os.environ.get("CONDA_PREFIX")):
        if p and p not in seen:
            seen.append(p)
    return [Path(p) for p in seen]


def find_distribution(prefix=None):
    """The Julia executable of the SciBmad distribution in a conda prefix, or None."""
    prefixes = [Path(prefix)] if prefix else _prefixes()
    for p in prefixes:
        for exe in (p / "libexec" / "scibmad" / "bin" / "julia",
                    p / "sb" / "bin" / "julia.exe"):
            if exe.is_file():
                return exe
    return None


def is_distribution(julia) -> bool:
    """Whether a Julia executable is that of a SciBmad distribution (it has an AppEnv config)."""
    root = Path(julia).resolve().parent.parent
    return (root / "config").is_file() and (root / "etc" / "julia" / "startup.jl").is_file()


def _user_data() -> str:
    # As the distribution's launcher sets it (bin/scibmad and its startup.jl)
    if os.environ.get("USER_DATA"):
        return os.environ["USER_DATA"]
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    else:
        base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return str(Path(base) / "scibmad")


# ---------------------------------------------------------------------------------------------
# Downloading the SciBmad distribution (installations with pip)
#
# The Release workflow attaches the distribution's conda packages to the GitHub release of each
# SciBmad version, with an index `scibmad-<version>-index.json`: {"version": ..., "platforms":
# {<conda platform>: {"file": ..., "sha256": ..., "size": ...}}}. The package of this platform
# is unpacked into a directory of its own per SciBmad version, which `find_distribution` finds
# as it finds a conda environment (nothing in the package depends on where it is).

RELEASES_URL = "https://github.com/bmad-sim/SciBmad/releases/download"
CHANNEL_URL = "https://conda.anaconda.org/scibmad-forge"


def conda_subdir():
    """The conda platform of this Python, if the distribution is built for it, else None."""
    import platform
    machine = platform.machine().lower()
    if sys.platform == "darwin":
        return {"arm64": "osx-arm64", "x86_64": "osx-64"}.get(machine)
    if sys.platform.startswith("linux"):
        try:  # (the distribution's Julia needs glibc, not musl)
            libc = os.confstr("CS_GNU_LIBC_VERSION") or ""
        except (ValueError, OSError):
            libc = ""
        if not libc.startswith("glibc"):
            return None
        return {"x86_64": "linux-64", "aarch64": "linux-aarch64"}.get(machine)
    if sys.platform == "win32":
        return {"amd64": "win-64"}.get(machine)
    return None


def download_allowed() -> bool:
    v = os.environ.get("SCIBMAD_DOWNLOAD") or read_config().get("download") or "yes"
    return str(v).lower() not in ("no", "false", "0", "off")


def distributions_dir() -> Path:
    """Where downloaded distributions are kept, one directory per SciBmad version. (The path is
    kept short: Windows limits paths to 259 characters, and the distribution's longest path has
    160.)"""
    d = os.environ.get("SCIBMAD_DISTRIBUTIONS") or read_config().get("distributions")
    if d:
        return Path(d).expanduser()
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
    else:
        base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(base) / "scibmad-dist"


def _open(url):
    from urllib.request import Request, urlopen
    from ._version import __version__
    return urlopen(Request(url, headers={"User-Agent": f"pyscibmad/{__version__}"}), timeout=60)


def _locate(version, subdir):
    """[(url, sha256, size), ...] for the distribution package of `version` for `subdir`: from
    the GitHub release (its index), else from the conda channel, which has the same files but
    keeps only the newest releases. [] if it is not published; an error if that could not be
    found out."""
    from urllib.error import HTTPError
    base = os.environ.get("SCIBMAD_DIST_URL", RELEASES_URL).rstrip("/")
    failed = []  # (sources not reached, or not understood)
    try:
        with _open(f"{base}/v{version}/scibmad-{version}-index.json") as r:
            entry = json.load(r)["platforms"].get(subdir)
        if entry is None:
            return []
        urls = [f"{base}/v{version}/{entry['file']}"]
        if base == RELEASES_URL:
            urls.append(f"{CHANNEL_URL}/{subdir}/{entry['file']}")
        return [(u, entry["sha256"], entry["size"]) for u in urls]
    except HTTPError as e:
        if e.code != 404:
            failed.append(f"{base}: {e}")
    except Exception as e:  # (no connection, a proxy's page instead of the index, ...)
        failed.append(f"{base}: {e}")
    release_failed = bool(failed)  # (else it answered 404, which is final)
    if base == RELEASES_URL:  # (not with another URL, for tests or a mirror)
        try:
            with _open(f"{CHANNEL_URL}/{subdir}/repodata.json") as r:
                packages = json.load(r).get("packages.conda", {})
            found = [(p["build_number"], name, p) for name, p in packages.items()
                     if p.get("name") == "scibmad" and p.get("version") == version]
            if found:
                _, name, p = max(found, key=lambda t: t[:2])
                return [(f"{CHANNEL_URL}/{subdir}/{name}", p["sha256"], p["size"])]
        except Exception as e:
            failed.append(f"{CHANNEL_URL}: {e}")
    if release_failed:  # (the channel only has the newest releases: not there is not final)
        raise DistributionDownloadError(
            f"Could not find out where to download the SciBmad distribution {version} for "
            f"{subdir}:\n  " + "\n  ".join(failed) + "\n" + _DOWNLOAD_HELP)
    return []


_DOWNLOAD_HELP = (
    "Try again, or install with conda (conda install -c scibmad-forge -c conda-forge pyscibmad), "
    "or set SCIBMAD_DOWNLOAD=no to install and compile SciBmad.jl with juliapkg instead (this "
    "takes long and needs a lot of memory).")


def download_distribution(version=SCIBMAD_VERSION, quiet=False):
    """The Julia executable of the SciBmad distribution `version` for this platform, downloaded
    (once) into ``distributions_dir()``. None if there is none for this platform."""
    subdir = conda_subdir()
    if subdir is None:
        return None
    root = distributions_dir()
    final = root / version
    exe = find_distribution(final)
    if exe is not None:
        return exe
    sources = _locate(version, subdir)
    if not sources:
        return None

    def say(msg, end="\n"):
        if not quiet:
            print(msg, end=end, file=sys.stderr, flush=True)

    root.mkdir(parents=True, exist_ok=True)
    _remove_stale(root)
    tmp = Path(tempfile.mkdtemp(prefix=".t", dir=root))
    try:
        errors = []
        for url, sha256, size in sources:
            say(f"scibmad: downloading the SciBmad distribution {version} for {subdir} "
                f"({size / 1e6:.0f} MB, only the first time) from {url}")
            try:
                _download(url, tmp / "p.conda", sha256, size, say)
                break
            except Exception as e:
                errors.append(f"{url}: {e}")
        else:
            raise DistributionDownloadError(
                "Could not download the SciBmad distribution:\n  " + "\n  ".join(errors) +
                "\n" + _DOWNLOAD_HELP)
        say(f"scibmad: unpacking it into {final}")
        _unpack(tmp / "p.conda", tmp / "x")
        _unquarantine(tmp / "p.conda", tmp / "x")
        _move(tmp / "x", final)
    finally:
        _rmtree(tmp)
    exe = find_distribution(final)
    if exe is None:
        raise DistributionDownloadError(f"There is no Julia in the distribution in {final}")
    return exe


def _download(url, path, sha256, size, say):
    h = hashlib.sha256()
    done, shown = 0, -1
    with _open(url) as r, open(path, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            h.update(chunk)
            done += len(chunk)
            pct = 5 * (20 * done // size) if size else 0
            if pct != shown:
                say(f"\r  {pct}%", end="")
                shown = pct
    say("")
    if done != size or h.hexdigest() != sha256:
        raise DistributionDownloadError(
            f"the file does not match the release ({done} of {size} bytes, sha256 "
            f"{h.hexdigest()} instead of {sha256})")


def _unpack(conda_file, dest):
    """Unpacks the files of a conda package (the zstd-compressed tar `pkg-*.tar.zst` inside the
    zip file `.conda`) into `dest`."""
    import tarfile
    import zipfile
    if sys.version_info >= (3, 14):
        from compression import zstd
    else:
        from backports import zstd
    with zipfile.ZipFile(conda_file) as z:
        name = next((n for n in z.namelist() if n.startswith("pkg-") and n.endswith(".tar.zst")),
                    None)
        if name is None:
            raise DistributionDownloadError(f"{conda_file} is not a conda package")
        with z.open(name) as raw, zstd.ZstdFile(raw) as f, \
                tarfile.open(fileobj=f, mode="r|") as tar:
            if hasattr(tarfile, "data_filter"):
                tar.extractall(dest, filter="data")
            else:  # (Python before 3.10.12 and 3.11.4: the main checks of the filter by hand)
                tar.extractall(dest, members=_checked_members(tar, dest))


def _checked_members(tar, dest):
    root = os.path.realpath(dest)

    def inside(path):
        return os.path.commonpath([root, os.path.realpath(path)]) == root

    for m in tar:
        target = os.path.join(root, m.name)
        if not (m.isfile() or m.isdir() or m.issym() or m.islnk()) or os.path.isabs(m.name) \
                or not inside(target) \
                or (m.issym() and not inside(os.path.join(os.path.dirname(target), m.linkname))) \
                or (m.islnk() and not inside(os.path.join(root, m.linkname))):
            raise DistributionDownloadError(f"Unexpected entry in the distribution: {m.name}")
        yield m


def _unquarantine(download, tree):
    """macOS has Gatekeeper check files that are marked as downloaded ("quarantine") before they
    run. Files that Python writes are not marked, unless the app that started Python marks
    every file its processes write: then the marks are removed."""
    if sys.platform != "darwin":
        return
    marked = subprocess.run(["xattr", "-p", "com.apple.quarantine", str(download)],
                            capture_output=True).returncode == 0
    if marked:
        subprocess.run(["xattr", "-d", "-r", "com.apple.quarantine", str(tree)],
                       capture_output=True)


def _move(src, dest):
    """Renames the unpacked tree into place, so that other processes see all of it or none. If
    another process was first, its copy is used. (On Windows a virus scanner can hold new files
    for a moment, which makes the rename fail: it is tried again.)"""
    for i in range(20):
        try:
            os.rename(src, dest)
            return
        except OSError:
            if find_distribution(dest) is not None:
                return
            if i == 19:
                raise
            time.sleep(0.5)


def _remove_stale(root):
    """Removes what downloads interrupted a day or more ago left behind."""
    for p in root.glob(".t*"):
        try:
            if time.time() - p.stat().st_mtime > 86400:
                _rmtree(p)
        except OSError:
            pass


def _rmtree(path):
    def retry(func, p, _):  # (read-only files, on Windows)
        try:
            os.chmod(p, 0o700)
            func(p)
        except OSError:
            pass
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=retry)
    else:
        shutil.rmtree(path, onerror=retry)


_PROBE = r"""
import Libdl
pc = Base.locate_package(Base.PkgId(Base.UUID("6099a3de-0909-46bc-b1f4-468b9a2dfc0d"),
                                   "PythonCall"))
sb = Base.locate_package(Base.PkgId(Base.UUID("7bf6e793-a2ec-421f-8700-d1465381ee80"), "SciBmad"))
q(s) = s === nothing ? "null" : repr(String(s))
println("\n@@PYSCIBMAD@@{",
  "\"depot\": [", join(map(q, DEPOT_PATH), ","), "],",
  "\"load_path\": [", join(map(q, LOAD_PATH), ","), "],",
  "\"project\": ", q(something(Base.active_project(), "")), ",",
  "\"libjulia\": ", q(abspath(Libdl.dlpath("libjulia"))), ",",
  "\"bindir\": ", q(Sys.BINDIR), ",",
  "\"pythoncall\": ", q(pc === nothing ? nothing : dirname(dirname(pc))), ",",
  "\"scibmad\": ", q(sb), ",",
  "\"julia_version\": ", q(string(VERSION)), "}")
"""


def _probe(julia, args, env):
    """Runs Julia once to learn its paths (cached, keyed by the executable and its options)."""
    exe = Path(julia).resolve()
    key = json.dumps([str(exe), exe.stat().st_mtime, args,
                      {k: env.get(k) for k in ("JULIA_DEPOT_PATH", "JULIA_LOAD_PATH",
                                                "USER_DATA")}])
    cache = cache_dir() / "probe.json"
    try:
        entries = json.loads(cache.read_text())
    except (OSError, ValueError):
        entries = {}
    if key in entries:
        return entries[key]
    out = subprocess.run([str(exe), *args, "-e", _PROBE], env=env, capture_output=True,
                         text=True)
    if out.returncode != 0 or "@@PYSCIBMAD@@" not in out.stdout:
        raise JuliaNotFoundError(f"Could not run {exe}:\n{out.stderr[-2000:]}")
    info = json.loads(out.stdout.split("@@PYSCIBMAD@@", 1)[1].strip().splitlines()[0])
    entries[key] = info
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(entries))
    except OSError:
        pass
    return info


# ---------------------------------------------------------------------------------------------
# Starting Julia


def _choose(julia=None, project=None):
    """(kind, julia, project) of the Julia to start."""
    if julia or project:
        return "explicit", julia, project
    if os.environ.get("SCIBMAD_JULIA") or os.environ.get("SCIBMAD_PROJECT"):
        return "environment", os.environ.get("SCIBMAD_JULIA"), os.environ.get("SCIBMAD_PROJECT")
    cfg = read_config()
    if cfg.get("julia") or cfg.get("project"):
        return "config", cfg.get("julia"), cfg.get("project")
    if os.environ.get("PYTHON_JULIACALL_EXE") and os.environ.get("PYTHON_JULIACALL_PROJECT"):
        return ("juliacall", os.environ["PYTHON_JULIACALL_EXE"],
                os.environ["PYTHON_JULIACALL_PROJECT"])
    exe = find_distribution()
    if exe is not None:
        return "distribution", str(exe), None
    exe = find_distribution(distributions_dir() / SCIBMAD_VERSION)
    if exe is not None:
        return "distribution", str(exe), None
    if download_allowed() and conda_subdir() is not None:
        return "download", None, None  # (in start(), on the first use)
    return "juliapkg", None, None


def _which_julia():
    from shutil import which
    exe = which("julia")
    if exe is None:
        raise JuliaNotFoundError("No Julia executable given and none found on the PATH")
    return exe


def prepare(julia=None, project=None, threads=None):
    """Decides which Julia runs SciBmad and sets juliacall's environment variables for it,
    without starting Julia (done at `import scibmad`, so that `import juliacall` afterwards
    starts the same Julia)."""
    if STATE["jl"] is not None or "juliacall" in sys.modules:
        return STATE.get("prepared")
    kind, julia, project = _choose(julia, project)
    threads = threads if threads is not None else (read_config().get("threads")
                                                    or os.environ.get("SCIBMAD_THREADS"))
    env = os.environ
    info = {"kind": kind}
    if threads is not None:
        env["PYTHON_JULIACALL_THREADS"] = str(threads)
    # Julia's signal handlers are needed as soon as Julia has more than one thread (with
    # threads > 1, and the threads that GPU packages such as Metal.jl start): its garbage
    # collector stops the other threads with them. Without them the process crashes (SIGBUS in
    # a GC safepoint). Julia's SIGINT handler is replaced by Python's again in start(), so that
    # Ctrl-C still raises KeyboardInterrupt.
    env.setdefault("PYTHON_JULIACALL_HANDLE_SIGNALS", "yes")
    # In IPython and Jupyter, scibmad itself sends Julia's output to the notebook (_core.py);
    # juliacall's IPython extension would do it a second time (and print a message)
    env.setdefault("PYTHON_JULIACALL_AUTOLOAD_IPYTHON_EXTENSION", "no")
    if kind not in ("juliapkg", "download"):
        julia = julia or _which_julia()
        if kind == "distribution" or is_distribution(julia):
            _prepare_distribution(julia, project, info)
        else:
            if project is None:
                raise JuliaNotFoundError(
                    "A Julia project with SciBmad is needed with this Julia executable: give "
                    "`project` (scibmad.init(project=...), SCIBMAD_PROJECT or "
                    "python -m scibmad config --project ...)")
            project = str(Path(project).expanduser().resolve())
            p = _probe(julia, [f"--project={project}", "--startup-file=no"], dict(env))
            if not p.get("pythoncall"):
                raise JuliaNotFoundError(
                    f"PythonCall.jl is not installed in the Julia project {project}: add it "
                    "(julia --project=... -e 'using Pkg; Pkg.add(\"PythonCall\")')")
            if not p.get("scibmad"):
                raise JuliaNotFoundError(f"SciBmad.jl is not installed in the Julia project "
                                         f"{project}")
            env["PYTHON_JULIACALL_EXE"] = str(julia)
            env["PYTHON_JULIACALL_PROJECT"] = project
            env["PYTHON_JULIACALL_LIB"] = p["libjulia"]
            env["PYTHON_JULIACALL_BINDIR"] = p["bindir"]
            _use_juliacall_of(p)
            info.update(julia=str(julia), project=project)
    else:
        for k in ("PYTHON_JULIACALL_EXE", "PYTHON_JULIACALL_PROJECT", "PYTHON_JULIACALL_LIB",
                  "PYTHON_JULIACALL_BINDIR"):
            env.pop(k, None)
    STATE["prepared"] = info
    return info


def start(julia=None, project=None, threads=None, quiet=False):
    """Starts Julia (once) and loads SciBmad. Returns juliacall's ``Main``."""
    if STATE["jl"] is not None:
        if julia or project:
            warnings.warn("Julia is already running; scibmad.init(julia=..., project=...) can "
                          "only take effect before the first use of SciBmad", stacklevel=3)
        return STATE["jl"]
    if STATE.get("prepare_error") is not None and not (julia or project):
        raise STATE["prepare_error"]
    if "juliacall" in sys.modules:
        info = dict(STATE.get("prepared") or {"kind": "running"})
        if info["kind"] == "download":  # (juliacall was imported first: its juliapkg Julia)
            info = {"kind": "juliapkg"}
    else:
        if julia or project or threads is not None:
            STATE["prepared"] = None
        info = prepare(julia, project, threads) if STATE.get("prepared") is None else \
            STATE["prepared"]
        info = dict(info)
        if info["kind"] == "download":
            info = _download_and_prepare(quiet)
        if info["kind"] == "juliapkg" and not quiet:
            _note_juliapkg()
    sigint = _python_sigint()
    import juliacall  # noqa: E402  (starts Julia)
    _restore_sigint(sigint)
    jl = juliacall.Main
    if info["kind"] == "juliapkg":
        import juliapkg
        info.update(julia=juliapkg.executable(), project=juliapkg.project())
    try:
        jl.seval("using SciBmad")
    except Exception as e:
        raise JuliaNotFoundError(f"SciBmad.jl could not be loaded in this Julia ({info}): {e}")
    jl.seval(f"Base.include(Main, {json.dumps(str(_GLUE))})")
    glue = jl.PySciBmad
    info["scibmad_version"] = str(glue.version(jl.SciBmad))
    info["julia_version"] = str(jl.seval("string(VERSION)"))
    info["threads"] = int(jl.seval("Threads.nthreads()"))
    STATE["jl"] = jl
    STATE["info"] = info
    _check_version(info["scibmad_version"])
    return jl


def _python_sigint():
    import signal
    import threading
    if threading.current_thread() is not threading.main_thread():
        return None
    return signal.getsignal(signal.SIGINT)


def _restore_sigint(handler):
    """With Julia's signal handlers, Julia's SIGINT handler ends the process on Ctrl-C: put back
    Python's, so that Ctrl-C raises KeyboardInterrupt (when Julia returns to Python)."""
    if handler is None or os.environ.get("PYTHON_JULIACALL_HANDLE_SIGNALS") != "yes":
        return
    import signal
    signal.signal(signal.SIGINT, handler)


def _prepare_distribution(julia, project, info):
    """Environment for the SciBmad distribution, as its launcher and startup file set it up:
    its own depot and load path (the bundled packages), a per-user depot (USER_DATA) and the
    juliacall Python package that belongs to its PythonCall."""
    env = os.environ
    user_data = _user_data()
    Path(user_data).mkdir(parents=True, exist_ok=True)
    env["USER_DATA"] = user_data
    p = _probe(julia, ["--startup-file=yes"], dict(env))
    sep = ";" if os.name == "nt" else ":"
    env["JULIA_DEPOT_PATH"] = sep.join(p["depot"])
    env["JULIA_LOAD_PATH"] = sep.join(p["load_path"])
    # The user's project of this distribution, as its startup.jl sets it
    # (USER_DATA/environments/<SciBmad version>)
    default = str(Path(p["project"]).parent) if p.get("project") else user_data
    project = str(Path(project).expanduser().resolve()) if project else default
    if not Path(project, "Project.toml").exists() and project == default:
        Path(project).mkdir(parents=True, exist_ok=True)
        Path(project, "Project.toml").touch()
    env["PYTHON_JULIACALL_EXE"] = str(julia)
    env["PYTHON_JULIACALL_PROJECT"] = project
    env["PYTHON_JULIACALL_LIB"] = p["libjulia"]
    env["PYTHON_JULIACALL_BINDIR"] = p["bindir"]
    _use_juliacall_of(p)
    info.update(distribution=True, julia=str(julia), project=project)


def _download_and_prepare(quiet):
    """The distribution downloaded for this user (now, the first time), else juliapkg."""
    info = dict(STATE["prepared"])
    exe = download_distribution(quiet=quiet)
    if exe is None:  # (none published for this SciBmad version and platform)
        info["kind"] = "juliapkg"
    else:
        info["kind"] = "distribution"
        _prepare_distribution(str(exe), None, info)
    STATE["prepared"] = info
    return dict(info)


def _use_juliacall_of(p):
    """The Python package juliacall must be the version of the Julia package PythonCall: use the
    copy that comes with PythonCall (its `pysrc`), whatever juliacall pip installed."""
    if p.get("pythoncall"):
        pysrc = str(Path(p["pythoncall"]) / "pysrc")
        if Path(pysrc, "juliacall", "__init__.py").exists() and pysrc not in sys.path:
            sys.path.insert(0, pysrc)


def _note_juliapkg():
    try:
        import juliapkg
        juliapkg.project()  # fast if already resolved
        resolved = Path(juliapkg.project(), "Manifest.toml").exists()
    except Exception:
        resolved = False
    if not resolved:
        why = ("there is no precompiled SciBmad distribution for this platform"
               if conda_subdir() is None else
               "downloading the precompiled SciBmad distribution is turned off"
               if not download_allowed() else
               f"there is no precompiled SciBmad distribution {SCIBMAD_VERSION} for this platform")
        print(f"scibmad: installing Julia and SciBmad.jl for this Python environment with "
              f"juliapkg ({why}). This happens only the first time, but compiling SciBmad takes "
              "long and needs a lot of memory.", file=sys.stderr)


def _check_version(v):
    try:
        major, minor = (int(x) for x in v.split(".")[:2])
    except ValueError:
        return
    lo, hi = SUPPORTED
    if not (lo <= (major, minor) < hi):
        warnings.warn(f"SciBmad.jl {v} is outside the versions this scibmad Python package "
                      f"supports ({lo[0]}.{lo[1]} up to, not including, {hi[0]}.{hi[1]}); "
                      "update the Python package (pip install -U pyscibmad)", stacklevel=4)


def info() -> dict:
    """Which Julia and SciBmad are running (starts them if needed)."""
    start()
    return dict(STATE["info"])
