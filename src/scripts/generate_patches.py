import argparse
import pathlib
import subprocess
import io
import re

RX = re.compile(r"diff --git a/([a-zA-Z0-9_\./]+) b/([a-zA-Z0-9_\./]+)")


parser = argparse.ArgumentParser()
parser.add_argument("--input", default=pathlib.Path("vendor", "cu_hpc_hmmer"), type=pathlib.Path)
parser.add_argument("--base", default="main")
parser.add_argument("--head", default="martin-update")
parser.add_argument("--output", default=pathlib.Path("patches"), type=pathlib.Path)
args = parser.parse_args()



proc = subprocess.run(["git", "checkout", args.head], cwd=args.input)
proc.check_returncode()

proc = subprocess.run(["git", "diff", args.base], cwd=args.input, capture_output=True)
proc.check_returncode()
patch = proc.stdout.decode()

proc = subprocess.run(["git", "checkout", args.base], cwd=args.input)
proc.check_returncode()



path = None
buffer = []

args.output.mkdir(exist_ok=True)

for line in io.StringIO(patch):
    m = RX.match(line)
    if m:
        if path is not None:
            if path.parent is not None:
                args.output.joinpath(path.parent).mkdir(exist_ok=True, parents=True)
            with args.output.joinpath(f"{path}.patch").open("w") as dst:
                dst.writelines(buffer)
                buffer.clear()
        path = pathlib.Path(m.group(1))
    buffer.append(line)

if path is not None:
    if path.parent is not None:
        args.output.joinpath(path.parent).mkdir(exist_ok=True, parents=True)
    with args.output.joinpath(f"{path}.patch").open("w") as dst:
        dst.writelines(buffer)
        buffer.clear()

