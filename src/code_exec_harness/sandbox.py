"""Run one block of model-written Python in a separate, restricted process.

Each run starts a fresh interpreter (no state carries over between runs) in an empty temporary folder, with
an empty environment (no API keys), resource limits and an audit hook. Then helpers.py is executed, and
after it the model's code. Like a notebook cell, a final bare expression is printed.

Backends (`backend` in every result, recorded in the run's provenance):
  bwrap   bubblewrap: no network namespace, read-only /usr and .venv, a tmpfs /tmp. It is used when a probe
          succeeds. It does not on the student cluster, where AppArmor blocks unprivileged user namespaces
          (kernel.apparmor_restrict_unprivileged_userns = 1, checked 2026-12-07).
  audit   the same interpreter with a Python audit hook (PEP 578), installed after the imports and before the
          model's code. It refuses: sockets, subprocesses, exec/fork/spawn, ctypes, opening, listing or
          changing files outside the work folder, importing ctypes/cffi/multiprocessing (reads are allowed under the Python installation only, so
          data/, the answer keys and .env cannot be read), and adding audit hooks. Limits: CPU seconds,
          address space, file size, no core dumps; a wall-clock timeout kills the process group.
The threat model is the model's own mistakes and curiosity (writing files, reading the repository, loops), not a
determined attacker. The audit backend is not a security boundary against hostile code.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import functools
import hashlib
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
HELPERS = HERE / "helpers.py"
MAX_OUTPUT_CHARS = 3000
MAX_CODE_CHARS = 20000
DEFAULT_TIMEOUT = 20.0
MEMORY_BYTES = 2 * 1024**3
FILE_BYTES = 10 * 1024**2

# Runs inside the child. argv: work folder, allowed read roots (os.pathsep-joined).
RUNNER = r'''
import ast, linecache, os, sys, traceback
work, roots = sys.argv[1], [r for r in sys.argv[2].split(os.pathsep) if r]
helpers_src = open(os.path.join(work, "helpers.py"), encoding="utf-8").read()
code = open(os.path.join(work, "main.py"), encoding="utf-8").read()
namespace = {"__name__": "__main__", "__builtins__": __builtins__}
exec(compile(helpers_src, "<helpers>", "exec"), namespace)
os.remove(os.path.join(work, "helpers.py")); os.remove(os.path.join(work, "main.py"))
import io, traceback as _tb  # imported before the hook
work = os.path.realpath(work)

def inside(path, bases):
    try:
        p = os.path.realpath(os.fsdecode(path) if not isinstance(path, int) else "")
    except Exception:
        return False
    return any(p == b or p.startswith(b.rstrip(os.sep) + os.sep) for b in bases)

BLOCKED_PREFIXES = ("socket.", "subprocess.", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty",
                    "os.system", "os.kill", "os.killpg", "ctypes.", "pty.", "winreg.", "webbrowser.", "urllib.",
                    "http.", "ftplib.", "smtplib.", "telnetlib.", "sys.addaudithook", "os.chroot", "os.setuid",
                    "resource.setrlimit", "sys.remote_exec")
WRITE_EVENTS = {"os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.chmod", "os.chown", "os.symlink", "os.link",
                "os.truncate", "os.utime", "shutil.rmtree", "shutil.copyfile", "shutil.move", "os.chdir"}
LIST_EVENTS = {"os.listdir", "os.scandir", "glob.glob"}

BLOCKED_MODULES = {"ctypes", "_ctypes", "cffi", "_posixsubprocess", "multiprocessing", "_multiprocessing"}

def hook(event, args):
    if event == "import" and args and str(args[0]).split(".")[0] in BLOCKED_MODULES:
        raise PermissionError(f"not allowed in the sandbox: import {args[0]}")
    if event.startswith(BLOCKED_PREFIXES):
        raise PermissionError(f"not allowed in the sandbox: {event}")
    if event == "open":
        path, mode, flags = (list(args) + [None, None, None])[:3]
        if isinstance(path, int) or path is None:
            return
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC))
        if not inside(path, [work] if writing else [work, *roots]):
            raise PermissionError("not allowed in the sandbox: files outside the work folder")
    elif event in WRITE_EVENTS:
        for a in args:
            if isinstance(a, (str, bytes, os.PathLike)) and not inside(a, [work]):
                raise PermissionError(f"not allowed in the sandbox: {event} outside the work folder")
    elif event in LIST_EVENTS:
        if args and isinstance(args[0], (str, bytes, os.PathLike)) and not inside(args[0], [work, *roots]):
            raise PermissionError(f"not allowed in the sandbox: {event} outside the work folder")

for _name in [m for m in sys.modules if m.split(".")[0] in BLOCKED_MODULES]:
    del sys.modules[_name]  # loaded by the helpers' imports; a fresh import now raises the audit event
sys.addaudithook(hook)
linecache.cache["<code>"] = (len(code), None, code.splitlines(True), "<code>")
try:
    tree = ast.parse(code, "<code>")
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    exec(compile(tree, "<code>", "exec"), namespace)
    if last is not None:
        value = eval(compile(ast.Expression(last.value), "<code>", "eval"), namespace)
        if value is not None:
            print(repr(value))
except SystemExit:
    pass
except BaseException:
    etype, evalue, tb = sys.exc_info()
    while tb is not None and tb.tb_frame.f_code.co_filename != "<code>":
        tb = tb.tb_next  # hide the runner's own frames
    sys.stderr.write("".join(_tb.format_exception(etype, evalue, tb)))
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(1)
'''


@dataclass
class ExecResult:
    stdout: str
    stderr: str
    exit_code: int | None
    timed_out: bool
    truncated: bool
    seconds: float
    backend: str

    def record(self) -> dict:
        return asdict(self)

    def feedback(self, limit: int = MAX_OUTPUT_CHARS) -> str:
        """The text the model gets back."""
        parts = []
        if self.stdout:
            parts.append(self.stdout.rstrip())
        if self.stderr:
            parts.append(("[stderr]\n" if self.stdout else "") + self.stderr.rstrip())
        if self.timed_out:
            parts.append(f"[stopped: time limit reached after {self.seconds:.0f} s]")
        elif self.exit_code not in (0, None) and not self.stderr:
            parts.append(f"[exit code {self.exit_code}]")
        text = "\n".join(parts) or "[no output: use print() to show results]"
        if len(text) > limit:
            text = text[:limit] + f"\n[... output truncated to {limit} characters]"
        elif self.truncated:
            text += f"\n[... output truncated to {limit} characters]"
        return text


def helpers_sha256() -> str:
    return hashlib.sha256(HELPERS.read_bytes()).hexdigest()


def _read_roots() -> list[str]:
    """Folders the code may read: the Python installation and the virtual environment."""
    roots = {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix, "/usr/lib", "/usr/share/zoneinfo"}
    roots |= {p for p in sys.path if p and "site-packages" in p}
    return sorted(os.path.realpath(r) for r in roots if r and os.path.isdir(r))


def _limits(timeout: float):
    def apply():
        os.setsid()
        cpu = int(timeout) + 2
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))
        resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_BYTES, FILE_BYTES))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return apply


@functools.lru_cache(maxsize=1)
def bwrap_available() -> bool:
    """True when bubblewrap can create its namespaces here (a probe run, cached per process)."""
    if not shutil.which("bwrap"):
        return False
    try:
        probe = subprocess.run([*_bwrap_prefix(tempfile.gettempdir()), sys.executable, "-I", "-c", "print(1)"],
                               capture_output=True, timeout=20, env={})
    except (OSError, subprocess.SubprocessError):
        return False
    return probe.returncode == 0 and probe.stdout.strip() == b"1"


def _bwrap_prefix(work: str) -> list[str]:
    venv = os.path.realpath(sys.prefix)
    prefix = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session",
              "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
              "--symlink", "usr/bin", "/bin", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
              "--bind", work, work, "--chdir", work]
    if not venv.startswith("/usr"):
        prefix[prefix.index("--tmpfs"):prefix.index("--tmpfs")] = ["--ro-bind", venv, venv]
    return prefix


def choose_backend(requested: str = "auto") -> str:
    if requested not in {"auto", "bwrap", "audit"}:
        raise ValueError(f"Unknown sandbox backend: {requested}")
    if requested == "bwrap" and not bwrap_available():
        raise RuntimeError("bwrap cannot create namespaces on this machine; use --sandbox audit or auto")
    if requested == "auto":
        return "bwrap" if bwrap_available() else "audit"
    return requested


def run_code(code: str, *, timeout: float = DEFAULT_TIMEOUT, backend: str = "auto") -> ExecResult:
    """Run `code` once; never raises for anything the code does."""
    backend = choose_backend(backend)
    if len(code) > MAX_CODE_CHARS:
        return ExecResult("", f"[code longer than {MAX_CODE_CHARS} characters; not run]", None, False, False, 0.0, backend)
    work = tempfile.mkdtemp(prefix="code_exec_")
    try:
        Path(work, "helpers.py").write_text(HELPERS.read_text(encoding="utf-8"), encoding="utf-8")
        Path(work, "main.py").write_text(code, encoding="utf-8")
        command = [sys.executable, "-I", "-B", "-c", RUNNER, work, os.pathsep.join(_read_roots())]
        if backend == "bwrap":
            command = [*_bwrap_prefix(work), *command]
        env = {"PATH": "/usr/bin:/bin", "HOME": work, "TMPDIR": work, "LANG": "C.UTF-8",
               "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1"}
        started = time.monotonic()
        with open(Path(work, ".stdout"), "w+b") as out, open(Path(work, ".stderr"), "w+b") as err:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=err, cwd=work,
                                       env=env, preexec_fn=_limits(timeout), close_fds=True)
            timed_out = False
            try:
                code_ = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                code_ = process.wait()
            seconds = time.monotonic() - started
            texts, truncated = [], False
            for handle in (out, err):
                handle.seek(0)
                raw = handle.read(MAX_OUTPUT_CHARS * 4 + 1)
                truncated |= len(raw) > MAX_OUTPUT_CHARS * 4
                texts.append(raw.decode("utf-8", errors="replace"))
        if code_ in (-signal.SIGXCPU, -signal.SIGKILL) and not timed_out:
            timed_out = True  # CPU limit
        if code_ == -signal.SIGXFSZ:
            texts[1] += "\n[stopped: file size limit]"
        return ExecResult(texts[0], texts[1], code_, timed_out, truncated, round(seconds, 3), backend)
    finally:
        shutil.rmtree(work, ignore_errors=True)
