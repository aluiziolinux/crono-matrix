"""Explicit optional install: python scripts/setup_mcp_loop.py (network required)."""
from pathlib import Path
import os
import subprocess
import venv


def main():
    root = Path(__file__).resolve().parents[1]
    environment = root / "mcp-loop" / ".venv"
    interpreter = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not interpreter.is_file():
        venv.EnvBuilder(with_pip=True).create(environment)
    subprocess.run([str(interpreter), "-m", "pip", "install", "-r", str(root / "mcp-loop" / "requirements.txt")], check=True)
    print(f"MCP Loop instalado. Python para selecionar na interface: {interpreter}")


if __name__ == "__main__":
    main()
