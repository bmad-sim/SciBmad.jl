"""Downloading the SciBmad distribution (installations with pip), with small fake packages served
from a local HTTP server. Julia is not started."""

import functools
import hashlib
import http.server
import io
import json
import os
import sys
import tarfile
import threading
import zipfile

import pytest

from scibmad import _runtime as rt

if sys.version_info >= (3, 14):
    from compression import zstd
else:
    from backports import zstd

SUBDIR = rt.conda_subdir()
pytestmark = pytest.mark.skipif(SUBDIR is None, reason="no distribution for this platform")

EXE = "libexec/scibmad/bin/julia"


def conda_package(path, extra=()):
    """A conda package (.conda) with the layout of the distribution: a julia executable, a
    symlink (not on Windows), and the tar members `extra`."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        def add(name, data=b"", **kw):
            ti = tarfile.TarInfo(name)
            for k, v in kw.items():
                setattr(ti, k, v)
            ti.size = len(data)
            tar.addfile(ti, io.BytesIO(data))
        add(EXE, b"#!/bin/sh\n", mode=0o755)
        add("libexec/scibmad/lib/libx.so.1", b"lib")
        if os.name != "nt":
            add("libexec/scibmad/lib/libx.so", type=tarfile.SYMTYPE, linkname="libx.so.1")
        for kw in extra:
            add(**kw)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("metadata.json", '{"conda_pkg_format_version": 2}')
        z.writestr("pkg-scibmad-0-h0_0.tar.zst", zstd.compress(buf.getvalue()))
        z.writestr("info-scibmad-0-h0_0.tar.zst", zstd.compress(b""))
    return path


def publish(server, version, extra=(), sha256=None, subdir=SUBDIR):
    """Puts a package and the index of `version` where the release URL of the server is."""
    d = server.root / f"v{version}"
    d.mkdir(parents=True, exist_ok=True)
    pkg = conda_package(d / "scibmad-0-h0_0.conda", extra)
    data = pkg.read_bytes()
    index = {"version": version, "platforms": {subdir: {
        "file": pkg.name, "sha256": sha256 or hashlib.sha256(data).hexdigest(),
        "size": len(data)}}}
    (d / f"scibmad-{version}-index.json").write_text(json.dumps(index))


class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        self.server.requests.append(self.path)


@pytest.fixture
def server(tmp_path):
    root = tmp_path / "server"
    root.mkdir()
    srv = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(Handler, directory=str(root)))
    srv.root, srv.requests = root, []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch, server):
    monkeypatch.setenv("SCIBMAD_DISTRIBUTIONS", str(tmp_path / "dists"))
    monkeypatch.setenv("SCIBMAD_DIST_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))  # (no user configuration)
    monkeypatch.setenv("APPDATA", str(tmp_path / "config"))
    monkeypatch.delenv("SCIBMAD_DOWNLOAD", raising=False)
    return tmp_path / "dists"


def leftovers(dists):
    return [p.name for p in dists.glob(".t*")] if dists.exists() else []


def test_download_and_reuse(server, isolated):
    publish(server, "0.0.1")
    exe = rt.download_distribution("0.0.1", quiet=True)
    assert exe == isolated / "0.0.1" / EXE and exe.read_bytes() == b"#!/bin/sh\n"
    if os.name != "nt":
        link = isolated / "0.0.1" / "libexec/scibmad/lib/libx.so"
        assert link.is_symlink() and link.read_bytes() == b"lib"
        assert os.access(exe, os.X_OK)
    assert leftovers(isolated) == []
    n = len(server.requests)
    assert rt.download_distribution("0.0.1", quiet=True) == exe  # (not downloaded again)
    assert len(server.requests) == n


def test_wrong_checksum(server, isolated):
    publish(server, "0.0.1", sha256="0" * 64)
    with pytest.raises(rt.DistributionDownloadError, match="does not match"):
        rt.download_distribution("0.0.1", quiet=True)
    assert not (isolated / "0.0.1").exists() and leftovers(isolated) == []


def test_not_published(server):
    assert rt.download_distribution("0.0.2", quiet=True) is None  # (no release: 404)
    publish(server, "0.0.3", subdir="no-such-platform")
    assert rt.download_distribution("0.0.3", quiet=True) is None


def test_unreachable(monkeypatch):
    import socket
    with socket.socket() as s:  # (a port nothing listens on)
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setenv("SCIBMAD_DIST_URL", f"http://127.0.0.1:{port}")
    with pytest.raises(rt.DistributionDownloadError, match="Could not find out"):
        rt.download_distribution("0.0.1", quiet=True)


def test_concurrent_downloads(server, isolated):
    publish(server, "0.0.1")
    results, errors = [], []

    def run():
        try:
            results.append(rt.download_distribution("0.0.1", quiet=True))
        except Exception as e:
            errors.append(e)
    threads = [threading.Thread(target=run) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == [] and results == [isolated / "0.0.1" / EXE] * 4
    assert sorted(p.name for p in isolated.iterdir()) == ["0.0.1"]


@pytest.mark.parametrize("data_filter", [True, False])
@pytest.mark.filterwarnings("ignore:Python 3.14 will:DeprecationWarning")
def test_entries_outside_are_refused(server, isolated, tmp_path, monkeypatch, data_filter):
    if not data_filter:  # (Python before 3.10.12 and 3.11.4: the checks by hand)
        monkeypatch.delattr(tarfile, "data_filter", raising=False)
    publish(server, "0.0.1", extra=[dict(name="../../evil", data=b"x")])
    with pytest.raises(Exception):
        rt.download_distribution("0.0.1", quiet=True)
    assert not (tmp_path / "evil").exists() and not (isolated / "evil").exists()
    assert not (isolated / "0.0.1").exists() and leftovers(isolated) == []
    if os.name != "nt":
        publish(server, "0.0.4", extra=[dict(name="libexec/up", type=tarfile.SYMTYPE,
                                             linkname="../../../outside")])
        with pytest.raises(Exception):
            rt.download_distribution("0.0.4", quiet=True)
        assert not (isolated / "0.0.4").exists()


def test_choice_of_julia(server, isolated, monkeypatch):
    for k in ("SCIBMAD_JULIA", "SCIBMAD_PROJECT", "PYTHON_JULIACALL_EXE",
              "PYTHON_JULIACALL_PROJECT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(rt, "_prefixes", lambda: [])  # (no conda environment's distribution)
    assert rt._choose()[0] == "download"
    monkeypatch.setenv("SCIBMAD_DOWNLOAD", "no")
    assert rt._choose()[0] == "juliapkg"
    monkeypatch.delenv("SCIBMAD_DOWNLOAD")
    publish(server, rt.SCIBMAD_VERSION)
    exe = rt.download_distribution(quiet=True)
    assert rt._choose() == ("distribution", str(exe), None)
