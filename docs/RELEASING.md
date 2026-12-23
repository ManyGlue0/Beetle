# Making a release

What a release has: a program for Windows and one for Linux, each with code for every GPU from the RTX 20 series on, and
its checksums. The installers (`install.ps1`, `install.sh`) take the latest one from GitHub, so the names of the files
stay the same.

Needs Rust, Python 3.11 and the CUDA toolkit 12.9 on both systems. For Linux, WSL will do.

1. Set the version in `Cargo.toml`, run `cargo build` for `Cargo.lock`, and run all tests on both systems.
2. Build the programs. This compiles the kernels for seven architectures, which takes a while the first time:

   ```
   python tools/build.py                              # Windows: target/portable/dist/monopoly.exe
   python3 tools/build.py ~/monopoly-portable         # Linux: ~/monopoly-portable/dist/monopoly
   ```

   It fails if the program still contains a path of your machine.
3. Try both with a model that has pictures, and with one that has to run partly on the CPU.

   RTX 20 cards take other ways through some kernels. The tests can run those on a newer card, for which the driver then
   compiles them:

   ```
   MONOPOLY_CUDA_ARCHS=75 MONOPOLY_COMPUTE_CAPABILITY=7.5 cargo test --release --target-dir target/rtx20 --no-fail-fast
   ```
4. Pack them, with the licenses of all crates in them:

   ```
   python tools/third_party.py
   python tools/package.py target/portable/dist/monopoly.exe windows-x64
   python3 tools/package.py ~/monopoly-portable/dist/monopoly linux-x64
   ```

5. Try the installers with these files before anyone else does. They take another address from `MONOPOLY_RELEASES`, and
   another folder, without changing your PATH, from `MONOPOLY_INSTALL`:

   ```
   mkdir -p /tmp/releases/latest && cp -r target/dist /tmp/releases/latest/download
   python3 -m http.server 8000 --bind 127.0.0.1 --directory /tmp/releases &
   MONOPOLY_RELEASES=http://127.0.0.1:8000 MONOPOLY_INSTALL=/tmp/monopoly sh install.sh
   ```

6. Tag the commit (`v0.1.0`) and publish all four files of `target/dist`:

   ```
   gh release create v0.1.0 target/dist/* --title "Monopoly 0.1.0" --notes-file NOTES.md
   ```
