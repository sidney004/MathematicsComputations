"""Make each project folder importable so tests can `import <module>`."""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
for name in sorted(os.listdir(ROOT)):
    path = os.path.join(ROOT, name)
    if os.path.isdir(path) and name[:2].isdigit():
        sys.path.insert(0, path)
sys.path.insert(0, ROOT)
