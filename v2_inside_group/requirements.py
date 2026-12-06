# Writes requirements.txt with the exact versions installed in YOUR environment.
from importlib.metadata import version
import sys
lines = [f"numpy=={version('numpy')}", f"matplotlib=={version('matplotlib')}"]
open("requirements.txt", "w").write("\n".join(lines) + "\n")
print("Python", sys.version.split()[0])
print("\n".join(lines))
print("saved requirements.txt")
