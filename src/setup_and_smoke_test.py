#!/usr/bin/env python3
"""
setup_and_smoke_test.py
=======================
Environment setup verification and smoke test for the Quam IR project.
Run this AFTER installing all dependencies.

Usage:
    cd quam/
    python ../ir_project/src/setup_and_smoke_test.py
"""

import sys
import os
import subprocess
from datetime import datetime

LOG_FILE = os.path.join(os.path.dirname(__file__), "..", "..", "ir_project", "environment", "setup_log.txt")

def log(msg, file=None):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {msg}"
    print(line)
    if file:
        file.write(line + "\n")

def main():
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        log("=" * 70, f)
        log("QUAM PROJECT — ENVIRONMENT SETUP & SMOKE TEST", f)
        log("=" * 70, f)
        
        # 1. Python version
        log(f"Python version: {sys.version}", f)
        log(f"Python executable: {sys.executable}", f)
        log(f"Platform: {sys.platform}", f)
        
        # 2. Check critical imports
        checks = {
            "torch": None,
            "numpy": None,
            "pandas": None,
            "transformers": None,
            "ir_datasets": None,
        }
        
        log("\n--- Dependency Import Checks ---", f)
        
        try:
            import torch
            checks["torch"] = torch.__version__
            log(f"✓ torch {torch.__version__}  |  CUDA available: {torch.cuda.is_available()}", f)
            if torch.cuda.is_available():
                log(f"  GPU: {torch.cuda.get_device_name(0)}", f)
                log(f"  CUDA version: {torch.version.cuda}", f)
            else:
                log("  ⚠ No GPU detected. MonoT5 will be SLOW on CPU.", f)
        except ImportError as e:
            log(f"✗ torch — IMPORT FAILED: {e}", f)
        
        try:
            import numpy as np
            checks["numpy"] = np.__version__
            log(f"✓ numpy {np.__version__}", f)
        except ImportError as e:
            log(f"✗ numpy — IMPORT FAILED: {e}", f)
        
        try:
            import pandas as pd
            checks["pandas"] = pd.__version__
            log(f"✓ pandas {pd.__version__}", f)
        except ImportError as e:
            log(f"✗ pandas — IMPORT FAILED: {e}", f)
        
        try:
            import transformers
            checks["transformers"] = transformers.__version__
            log(f"✓ transformers {transformers.__version__}", f)
        except ImportError as e:
            log(f"✗ transformers — IMPORT FAILED: {e}", f)
        
        try:
            import ir_datasets
            checks["ir_datasets"] = "imported"
            log(f"✓ ir_datasets imported", f)
        except ImportError as e:
            log(f"✗ ir_datasets — IMPORT FAILED: {e}", f)
        
        log("\n--- PyTerrier Stack ---", f)
        
        try:
            import pyterrier as pt
            if not pt.started():
                pt.init()
            ver = pt.__version__ if hasattr(pt, "__version__") else "imported (no __version__)"
            log(f"✓ pyterrier {ver}", f)
        except Exception as e:
            log(f"✗ pyterrier — FAILED: {e}", f)
        
        try:
            import pyterrier_alpha as pta
            log(f"✓ pyterrier_alpha imported", f)
        except ImportError as e:
            log(f"✗ pyterrier_alpha — IMPORT FAILED: {e}", f)
        
        try:
            from pyterrier_t5 import MonoT5ReRanker
            log(f"✓ pyterrier_t5 (MonoT5ReRanker) imported", f)
        except ImportError as e:
            log(f"✗ pyterrier_t5 — IMPORT FAILED: {e}", f)
        
        try:
            from pyterrier_adaptive import CorpusGraph
            log(f"✓ pyterrier_adaptive (CorpusGraph) imported", f)
        except ImportError as e:
            log(f"✗ pyterrier_adaptive — IMPORT FAILED: {e}", f)
        
        try:
            from pyterrier_pisa import PisaIndex
            log(f"✓ pyterrier_pisa (PisaIndex) imported", f)
        except ImportError as e:
            log(f"✗ pyterrier_pisa — IMPORT FAILED: {e}", f)
        
        try:
            from pyterrier_dr import TasB
            log(f"✓ pyterrier_dr (TasB) imported", f)
        except ImportError as e:
            log(f"✗ pyterrier_dr — IMPORT FAILED: {e}", f)
        
        # 3. Check Quam-specific modules
        log("\n--- Quam Repository Modules ---", f)
        quam_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "quam"))
        if quam_root not in sys.path:
            sys.path.insert(0, quam_root)
        
        try:
            from pyterrier_quam import QUAM
            log(f"✓ pyterrier_quam.QUAM imported", f)
        except Exception as e:
            log(f"✗ pyterrier_quam — FAILED: {e}", f)
        
        try:
            from gar_aff import GAR
            log(f"✓ gar_aff.GAR imported", f)
        except Exception as e:
            log(f"✗ gar_aff — FAILED: {e}", f)
        
        # 4. Disk space check
        log("\n--- System Checks ---", f)
        try:
            import shutil
            total, used, free = shutil.disk_usage(os.path.expanduser("~"))
            log(f"Disk: {free // (1024**3)} GB free / {total // (1024**3)} GB total", f)
            if free < 10 * (1024**3):
                log("⚠ Less than 10 GB free. MS MARCO + graphs may need significant space.", f)
        except Exception as e:
            log(f"Could not check disk space: {e}", f)
        
        # 5. Summary
        log("\n--- Summary ---", f)
        all_ok = all(v is not None for v in checks.values())
        if all_ok:
            log("✓ All core dependencies imported successfully.", f)
            log("Next step: Run the DL19 budget-50 baseline command.", f)
        else:
            failed = [k for k, v in checks.items() if v is None]
            log(f"✗ FAILED imports: {', '.join(failed)}", f)
            log("Fix these before proceeding.", f)
        
        log("=" * 70, f)
        log(f"Log saved to: {os.path.abspath(LOG_FILE)}", f)


if __name__ == "__main__":
    main()
