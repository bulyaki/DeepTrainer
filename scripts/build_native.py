"""Build, smoke-test and stage the native runtime outside the checkout."""
import argparse
import filecmp
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "native/Cargo.toml"


def build(root):
    root = Path(root).resolve()
    if not root.is_dir() or root.is_relative_to(ROOT):
        raise ValueError("Choose an existing external build directory")
    env = dict(os.environ, CARGO_HOME=str(root/"cargo"), CARGO_TARGET_DIR=str(root/"target"),
               CARGO_BUILD_JOBS="4", PYO3_PYTHON=sys.executable)
    args = ["--locked","--manifest-path",str(MANIFEST)]
    subprocess.run(["cargo","build",*args,"--features","extension","--release"],env=env,check=True)
    metadata = json.loads(subprocess.check_output(
        ["cargo","metadata",*args,"--format-version","1"],env=env))
    runtime = root/"python"
    runtime.mkdir(exist_ok=True)
    win = sys.platform=="win32"
    prefix = "" if win else "lib"
    suffix = {"win32":".dll","darwin":".dylib"}.get(sys.platform,".so")
    src = root/"target/release"/(prefix+"_deeptrainer_native"+suffix)
    dest = runtime/("_deeptrainer_native"+(".pyd" if win else ".so"))
    with tempfile.TemporaryDirectory(dir=runtime) as temporary:
        staged = Path(temporary)/dest.name
        shutil.copy2(src,staged)
        # Import with just the new binary and source. A failed build cannot
        # replace the last working development copy.
        check = ("import sys;sys.path[:0]=sys.argv[1:];from deeptrainer.native import core;"
                 "assert core.admits(5,5) and not core.admits(6,5)")
        subprocess.run([sys.executable,"-I","-B","-c",check,temporary,str(ROOT)],check=True,env=env)
        if not dest.exists() or not filecmp.cmp(staged, dest, shallow=False):
            staged.replace(dest)
    return runtime,metadata["packages"]


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("build_root",type=Path)
    print(build(cli.parse_args().build_root)[0])
