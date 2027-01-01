"""Create the four isolated input directories for the portable sandbox, without launching a model."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("work"))
    parser.add_argument("--agents", nargs="+", choices=list("ABCD"), default=list("ABCD"))
    parser.add_argument("--note", default="16 CPU cores, 128 GiB RAM. CPU only. No GPU broker in this setup.")
    args = parser.parse_args()
    root = args.root.resolve()
    for agent in args.agents:
        spec = HERE.parent / "programs" / agent / "resources.json"
        original = json.loads(spec.read_text(encoding="utf8"))
        dest = root / "sessions" / agent
        cmd = [sys.executable, "-B", str(HERE / "kit/host/session.py"),
               "--root", str(root / "data"), "--out", str(dest), "--mode", "mount",
               "--prompt", original["prompt"], "--p95-ms", str(original["p95_ms_cap"]),
               "--note", args.note]
        if original["start"] is not None:
            cmd.extend(["--start", "bm25"])
        subprocess.run(cmd, check=True)
        current = json.loads((dest / "resources.json").read_text(encoding="utf8"))
        for k in ("prompt", "start", "seed", "hours", "p95_ms_cap"):
            if current[k] != original[k]:
                raise ValueError(f"{agent}: {k} differs from the experiment")
        if current["public_hash"] != original["public_hash"]:
            print(f"{agent}: the data manifest differs from the original experiment.")


if __name__ == "__main__":
    main()
