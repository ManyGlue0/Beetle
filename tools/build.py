"""Build the program of a release: with the kernels for all supported GPUs, without debug information, on Windows with
the C runtime inside, and without the paths of the machine it is built on.

Usage: python tools/build.py [FOLDER]

It is written to FOLDER/dist/monopoly(.exe); FOLDER is target/portable if not given. Needs what every build needs: Rust
and the CUDA toolkit (docs/RELEASING.md). MONOPOLY_CUDA_ARCHS can choose other GPUs.
"""
import os
import subprocess
import sys

# RTX 20 (and 16), A100, RTX 30, RTX 40, H100, B100, RTX 50
ARCHITECTURES = "75,80,86,89,90,100,120"


def short(path):
    """The path as C:\\Users\\NAME\\CARGO~1: builds of C code shorten long ones to that."""
    import ctypes
    name = ctypes.create_unicode_buffer(32768)
    return name.value if ctypes.windll.kernel32.GetShortPathNameW(path, name, len(name)) else path


if len(sys.argv) > 2 or "--help" in sys.argv:
    sys.exit(__doc__)
windows = os.name == "nt"
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
folder = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, "target", "portable"))
home = os.path.expanduser("~")
cargo = os.environ.get("CARGO_HOME", os.path.join(home, ".cargo"))
crates = os.path.join(cargo, "registry", "src")
crates = [os.path.join(crates, index) for index in os.listdir(crates)] if os.path.isdir(crates) else []

# the last one that fits counts, so the longest come last
hidden = [(home, "home"), (cargo, "cargo"), (folder, "build"), (root, "monopoly"), *((path, "crates") for path in crates)]
rust = [f"--remap-path-prefix={path}={name}" for path, name in hidden]
if windows:
    # /PDBALTPATH: the program names its .pdb file by its whole path otherwise
    rust += ["-Ctarget-feature=+crt-static", "-Clink-arg=/PDBALTPATH:%_PDB%"]
    c = [f"/d1trimfile:{path}\\" for path in crates + [short(path) for path in crates]]
else:
    c = [f"-ffile-prefix-map={path}={name}" for path, name in hidden]
    # C code that is compiled with the headers of glibc 2.38 or later asks for these, and all they add are binary numbers
    os.makedirs(folder, exist_ok=True)
    older = os.path.join(folder, "older_glibc")
    with open(older + ".c", "w") as file:
        file.write("""#include <stdarg.h>
long strtol(const char*, char**, int);
int vsscanf(const char*, const char*, va_list);
long __isoc23_strtol(const char* text, char** end, int base) { return strtol(text, end, base); }
int __isoc23_sscanf(const char* text, const char* format, ...) {
    va_list values;
    va_start(values, format);
    int n = vsscanf(text, format, values);
    va_end(values);
    return n;
}
""")
    subprocess.run(["cc", "-O2", "-fno-builtin", "-fPIC", "-c", older + ".c", "-o", older + ".o"], check=True)
    rust += [f"-Clink-arg={older}.o"]

env = dict(os.environ, CARGO_TARGET_DIR=folder, CARGO_ENCODED_RUSTFLAGS="\x1f".join(rust))
env.setdefault("MONOPOLY_CUDA_ARCHS", ARCHITECTURES)
for name in ("CFLAGS", "CXXFLAGS"):
    env[name] = " ".join(filter(None, [os.environ.get(name), *c]))
subprocess.run(["cargo", "build", "--locked", "--profile", "dist", "-p", "monopoly-cli"], cwd=root, env=env, check=True)

program = os.path.join(folder, "dist", "monopoly.exe" if windows else "monopoly")
with open(program, "rb") as file:
    data = file.read()
print(f"{program}: {len(data) / 1e6:.1f} MB")
if not windows:
    symbols = subprocess.run(["objdump", "-T", program], capture_output=True, text=True, check=True).stdout.splitlines()
    # a weak one may be missing
    needed = {part.strip("()") for line in symbols if " w " not in line for part in line.split() if "GLIBC_2" in part}
    print("needs", max(needed, key=lambda name: [int(n) for n in name.split("_")[1].split(".")]))
private = {home, root, folder, os.path.basename(home)}
if windows:
    private |= {short(home)}
private |= {path.replace("\\", "/") for path in private}
found = [text for text in private if text.encode() in data or text.encode("utf-16-le") in data]
if found:
    sys.exit(f"the program contains {', '.join(found)}: do not publish it")
