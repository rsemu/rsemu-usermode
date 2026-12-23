# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

`rsemu-usermode` was split out of [`rsemu`](https://github.com/rsemu/rsemu) after
rsemu 0.0.29. For the history of this code before 0.1.0, see
[rsemu's changelog](https://github.com/rsemu/rsemu/blob/master/CHANGELOG.md).

## [Unreleased]
## [0.2.8](https://github.com/rsemu/rsemu-usermode/compare/v0.2.7...v0.2.8) - 2026-12-23

### Other

- *(usermode)* describe the counter enable and the exits for EL0 exceptions
- *(usermode)* pin an AArch32 BKPT under the user mask as a debug-event fault
- *(usermode)* enter an AArch64 process with the virtual counter open and classify its EL0 traps
- require rsemu-cpu-arm 0.4.18 and rsemu-cpu-x86 0.4.9
## [0.2.7](https://github.com/rsemu/rsemu-usermode/compare/v0.2.6...v0.2.7) - 2026-12-23

### Other

- *(a64)* check the stack pointer's alignment at EL0, as Linux does
- *(a64)* enter an AArch64 process with the EL0 enables Linux sets
- run the mapping-edge store tests against the fixed x86 core
## [0.2.6](https://github.com/rsemu/rsemu-usermode/compare/v0.2.5...v0.2.6) - 2026-12-23

### Other

- attach an access watch from a level-3 host
- drive the access observer over UserMemory on x86 and A64
## [0.2.5](https://github.com/rsemu/rsemu-usermode/compare/v0.2.4...v0.2.5) - 2026-12-13

### Other

- build sibling crates only for components that need them
- publish releases using crates.io trusted publishing
- use the core and family crates directly
- align contributor guidance with the split repositories
- map and access guest memory in the README
## [0.2.4](https://github.com/rsemu/rsemu-usermode/compare/v0.2.3...v0.2.4) - 2026-12-13

### Added

- expose the crate version for snapshot metadata
## [0.2.3](https://github.com/rsemu/rsemu-usermode/compare/v0.2.2...v0.2.3) - 2026-12-13

### Other

- move to rsemu-cpu-arm 0.4 and rsemu-cpu-x86 0.4
## [0.2.2](https://github.com/rsemu/rsemu-usermode/compare/v0.2.1...v0.2.2) - 2026-12-12

### Other

- move to rsemu-cpu-arm 0.3 and rsemu-cpu-x86 0.3
## [0.2.1](https://github.com/rsemu/rsemu-usermode/compare/v0.2.0...v0.2.1) - 2026-12-12

### Other

- carry the level-3 guest sources that src/proof.rs runs
- point the usage snippet at the 0.2 series
## [0.2.0](https://github.com/rsemu/rsemu-usermode/compare/v0.1.0...v0.2.0) - 2026-12-11

### Other

- start the 0.2 series with rsemu-core 0.2
- ask for every rsemu crate at 0.2
- enable cpu-arm's A-profile core for the tests
- *(usermode)* run the level-3 proof on x86-64
- *(usermode)* translate each architecture's syscall ABI at the edge
- *(usermode)* assemble synthetic guests as bytes and load either ELF class
- *(usermode)* a hand-assembled 32-bit ARM guest writes and exits
## [0.1.0](https://github.com/rsemu/rsemu-usermode/releases/tag/v0.1.0) - 2026-12-09

### Added

- First release as a crate of its own, split out of [rsemu](https://github.com/rsemu/rsemu) (`docs/split/design.md`, Phase B). The code's history is rsemu's: see its changelog.
