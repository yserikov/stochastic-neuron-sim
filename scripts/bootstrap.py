"""Workspace launcher; usable with Python or the local Calibre fallback."""
from pathlib import Path
import os
import runpy
import sys

root = Path(__file__).resolve().parents[1]
os.chdir(root)
sys.path.insert(0, str(root / "src"))
# Calibre's bundled 3.14 interpreter can load the existing cp314 plot extras.
# A normal venv already supplies its own matching dependencies.
if "calibre" in sys.executable.lower():
    sys.path.append(str(root / ".venv/Lib/site-packages"))
mode = sys.argv.pop(1)
if mode == "test":
    import unittest
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests"))
    sys.exit(not result.wasSuccessful())
if mode == "reference":
    runpy.run_path(str(root / "scripts/check_reference.py"), run_name="__main__")
else:
    runpy.run_module("neuron_sim", run_name="__main__")
