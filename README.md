# rsemu-usermode

[![CI](https://github.com/rsemu/rsemu-usermode/actions/workflows/ci.yml/badge.svg)](https://github.com/rsemu/rsemu-usermode/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/rsemu-usermode.svg)](https://crates.io/crates/rsemu-usermode)
[![docs.rs](https://img.shields.io/docsrs/rsemu-usermode)](https://docs.rs/rsemu-usermode)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Linux user-mode emulation for the rsemu emulator.

Part of [rsemu](https://github.com/rsemu/rsemu), a multiplatform emulator in
pure Rust built bottom-up on a generic framework. rsemu is split into one
crate per family (CPU cores, device families, buses, host frontends), each in
its own repository under [github.com/rsemu](https://github.com/rsemu), so a
program can depend on exactly the parts it runs. `rsemu` itself is the CLI and
browser frontend over all of them.

## Using it

```toml
[dependencies]
rsemu-usermode = "0.2"
```

Create a 32-bit guest address space, map a writable page and copy
a byte string into guest memory.

```rust
use rsemu_usermode::{PAGE_SIZE, Prot, UserMemory};

fn main() {
    let memory = UserMemory::new(32);
    let addr = memory.map(PAGE_SIZE, Prot::RW, "data").expect("map a page");
    memory.write_bytes(addr, b"hello").expect("copy to guest");
    let mut bytes = [0; 5];
    memory
        .read_bytes(addr, &mut bytes)
        .expect("copy from guest");
    assert_eq!(&bytes, b"hello");
}
```

Use `memory.space()` to attach a CPU core to the same address space.
Your application supplies the guest system calls. The default features
are `usermode` and `std`. For `no_std` with `alloc`, disable default
features and enable `usermode`.

## Developing

Clone [rsemu-dev](https://github.com/rsemu/rsemu-dev) and run these commands
from its root.

```sh
./clone-all.sh
cd crates/rsemu-usermode
cargo test --all-features
```

The script checks out the crates side by side and writes
`crates/.cargo/config.toml`. Run Cargo inside the crate directory to use
the local dependencies. Each checkout has its own Git history.

See [the project guidelines](https://github.com/rsemu/rsemu/blob/master/CLAUDE.md)
for design rules, source provenance and commit conventions.

## License

MIT. See [LICENSE](LICENSE).
