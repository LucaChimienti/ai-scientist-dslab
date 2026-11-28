"""Run model-written Python in a separate process: no keys in its environment, a temporary working
folder, a time limit and capped output. A guard rail for calculations, not a security boundary."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

MAX_OUTPUT = 8000  # characters kept of stdout and of stderr each
# Runs first in the child: an audit hook (cannot be removed once added) refuses file and folder access
# outside the interpreter's installation and the temporary folder (so no exam, solution or key file can
# be read), sockets, and starting processes. Then the model's code runs as code.py.
BOOTSTRAP = r'''import os, sys
_ALLOWED = [os.path.normcase(os.path.realpath(p)) for p in {sys.prefix, sys.base_prefix, os.getcwd()}]
_BLOCKED = ("socket.", "subprocess.", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.startfile",
            "os.fork", "winreg.", "_winapi.CreateProcess", "urllib.", "http.", "ftplib.", "smtplib.")
def _inside(path):
    p = os.path.normcase(os.path.realpath(os.fsdecode(path)))
    return any(p == a or p.startswith(a + os.sep) for a in _ALLOWED)
def _hook(event, args):
    if event in ("open", "os.listdir", "os.scandir", "os.remove", "os.rename", "os.rmdir", "os.mkdir", "shutil.copyfile"):
        if args and isinstance(args[0], (str, bytes, os.PathLike)) and not _inside(args[0]):
            raise PermissionError("file access outside the sandbox folder is not allowed")
    elif event.startswith(_BLOCKED):
        raise PermissionError(event + " is not allowed in the sandbox")
sys.addaudithook(_hook)
del _hook
with open("code.py", encoding="utf-8") as _f:
    _code = compile(_f.read(), "code.py", "exec")
exec(_code, {"__name__": "__main__"})
'''
_PASSED = ("SYSTEMROOT", "WINDIR", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE")  # Windows needs these


def _path() -> str:
    """Only the interpreter's own folders (conda keeps numpy/scipy DLLs under Library/bin)."""
    prefix = Path(sys.prefix)
    folders = [prefix, prefix / "Library" / "mingw-w64" / "bin", prefix / "Library" / "usr" / "bin",
               prefix / "Library" / "bin", prefix / "Scripts", prefix / "bin", Path(sys.executable).parent]
    return os.pathsep.join(dict.fromkeys(str(f) for f in folders if f.exists()))


def _cut(text: str) -> str:
    return text if len(text) <= MAX_OUTPUT else text[:MAX_OUTPUT] + f"\n... [{len(text) - MAX_OUTPUT} characters cut]"


def run(code: str, timeout: float = 30) -> dict:
    """{"ok", "stdout", "stderr", "timed_out", "seconds"}; ok = exit code 0 within the time limit."""
    if not isinstance(code, str):
        raise TypeError("code must be a string")
    timeout = max(1.0, min(float(timeout), 60.0))
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="mh_py_") as folder:
        script = Path(folder) / "main.py"
        script.write_text(BOOTSTRAP, encoding="utf-8")
        (Path(folder) / "code.py").write_text(code, encoding="utf-8")
        env = {k: os.environ[k] for k in _PASSED if k in os.environ}
        env.update(PATH=_path(), TEMP=folder, TMP=folder, HOME=folder, USERPROFILE=folder,
                   PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.run([sys.executable, "-I", str(script)], cwd=folder, env=env, capture_output=True,
                                  text=True, encoding="utf-8", errors="replace", timeout=timeout,
                                  stdin=subprocess.DEVNULL, creationflags=flags)
            result = {"ok": proc.returncode == 0, "stdout": _cut(proc.stdout), "stderr": _cut(proc.stderr),
                      "timed_out": False}
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            result = {"ok": False, "stdout": _cut(out), "stderr": f"Time limit of {timeout:g} s exceeded",
                      "timed_out": True}
    result["seconds"] = round(time.monotonic() - started, 2)
    return result
