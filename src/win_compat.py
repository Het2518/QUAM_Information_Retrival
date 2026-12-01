"""
win_compat.py
=============
Windows compatibility helpers for running Quam / PyTerrier / ir_datasets on Windows:
1. Redirects large dataset/model caches to E:\\ir_cache (preserving C: space).
2. Fixes upstream ir_datasets Windows bug where NamedTemporaryFile(delete=False)
   keeps the file handle open across atexit, causing os.replace() to fail with
   PermissionError [WinError 5].
"""

import os
import sys
import tempfile
import types


def setup_cache_dirs(base_dir: str = r"E:\ir_cache") -> None:
    os.makedirs(base_dir, exist_ok=True)
    mapping = {
        "PYTERRIER_HOME": os.path.join(base_dir, "pyterrier"),
        "IR_DATASETS_HOME": os.path.join(base_dir, "ir_datasets"),
        "HF_HOME": os.path.join(base_dir, "huggingface"),
        "IR_DATASETS_TMP": os.path.join(base_dir, "tmp"),
    }
    for key, path in mapping.items():
        os.makedirs(path, exist_ok=True)
        os.environ.setdefault(key, path)


def apply_ir_datasets_windows_fix() -> None:
    if sys.platform != "win32":
        return

    import ir_datasets.util.download as dl_mod

    if getattr(dl_mod, "_win_compat_patched", False):
        return

    real_tempfile = dl_mod.tempfile

    class _ClosedNamedTempProxy(types.ModuleType):
        def __getattr__(self, name):
            return getattr(real_tempfile, name)

        def NamedTemporaryFile(self, *args, **kwargs):
            f = real_tempfile.NamedTemporaryFile(*args, **kwargs)
            f.close()
            return f

    dl_mod.tempfile = _ClosedNamedTempProxy("tempfile")

    orig_cleanup = dl_mod._cleanup_tmp

    def _safe_cleanup(file):
        try:
            file.close()
        except Exception:
            pass
        try:
            orig_cleanup(file)
        except PermissionError:
            pass

    dl_mod._cleanup_tmp = _safe_cleanup
    dl_mod._win_compat_patched = True


def init_windows_compat(cache_dir: str = r"E:\ir_cache") -> None:
    setup_cache_dirs(cache_dir)
    apply_ir_datasets_windows_fix()
