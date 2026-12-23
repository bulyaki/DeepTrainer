"""Run Verus on the Rust core's executable contracts without copying their logic."""
import argparse
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import tempfile

SOURCE = Path(__file__).resolve().parents[1] / "native/src/contracts.rs"


def verify(verus):
    source = SOURCE.read_text(encoding="utf-8")
    # Verus names the return value for ensures. Only change the signature and
    # expose specification markers. Executable expressions are shared verbatim.
    pattern = r"(?m)^(pub fn \w+\([^{}]*?\) -> )([<>A-Za-z0-9]+)(?=\n//% ensures )"
    annotated, count = re.subn(pattern, r"\1(result: \2)", source)
    if not count or count != source.count("fn ") or count != source.count("//% ensures "):
        raise ValueError("Every executable function must have an explicit verified result")
    annotated = re.sub(r"(?m)^([ \t]*)//% ", r"\1", annotated)
    if re.search(r"\b(assume|admit|external_body|external|axiom|unimplemented|todo)\b", annotated):
        raise ValueError("Unchecked code in contract module")
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "contracts.rs"
        path.write_text("use vstd::prelude::*;\nverus! {\n"+annotated+"\n}\n", encoding="utf-8")
        subprocess.run([verus,"--version"],check=True,cwd=temp)
        result = subprocess.run([verus,str(path),"--crate-type=lib"],cwd=temp,
                                stdout=subprocess.PIPE,text=True,check=True)
        print(result.stdout.strip())
        expected = count + source.count("by (nonlinear_arith)") + source.count("//% invariant")
        if not re.search(rf"\b{expected} verified, 0 errors\b", result.stdout):
            raise ValueError("Incomplete verification")
        print("contracts.rs",sha256(SOURCE.read_bytes()).hexdigest())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verus", default="verus")
    verify(parser.parse_args().verus)
