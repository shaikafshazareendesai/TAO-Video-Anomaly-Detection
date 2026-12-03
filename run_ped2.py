#!/usr/bin/env python3
"""
Root workspace wrapper for run_ped2.py.
Delegates commands to TAO-main/run_ped2.py with the proper working directory.
"""
import os
import sys
import subprocess

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
TAO_DIR = os.path.join(ROOT_DIR, "TAO-main")

if __name__ == "__main__":
    script_path = os.path.join(TAO_DIR, "run_ped2.py")
    if not os.path.exists(script_path):
        print(f"Error: {script_path} not found.")
        sys.exit(1)
    
    cmd = [sys.executable, script_path] + sys.argv[1:]
    result = subprocess.run(cmd, cwd=TAO_DIR)
    sys.exit(result.returncode)
