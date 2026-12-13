//! Level-3 execution: running a program with no guest kernel under it.
//!
//! `ROADMAP.md` §2 describes three depths a guest can be fed to rsemu at.
//! Level 1 emulates a machine, level 2 skips its firmware, and **level 3 has no
//! guest kernel at all**: the guest's `ecall` / `syscall` / `svc` does not
//! vector to a handler inside the guest, it leaves the core, and something in
//! Rust services it. There is no interrupt controller, no timer chip and no
//! block device, because nothing in the guest can see one.
//!
//! # Where the line is
//!
//! §2.1 settles which crate owns which half, with one test — *is it hardware?*
//! rsemu supplies the machine; [`KarpelesLab/nixvm`] supplies the Linux kernel
//! that runs on it and depends on this crate for the rest. So **this module
//! contains no syscall table, no file descriptors, no errno, no `procfs`, no
//! ELF loader and no process model.** It contains the four things a consumer
//! cannot build for itself:
//!
//! | | |
//! | --- | --- |
//! | [`core::exec`](crate::core::exec) | a core that stops *at* a syscall instruction and says so |
//! | [`mem`] | a memory map with no devices in it |
//! | [`sched`] | when guest threads run, and for how long |
//! | [`journal`] | the one door non-deterministic answers come through |
//!
//! Everything here is public, documented, and shaped to be driven from another
//! crate. That is not a nice property of this module, it is the point of it:
//! §2.1 calls a downstream consumer *"the strongest available test"* of §2's
//! claim that embedding rsemu is a supported use rather than a fork.
//!
//! [`KarpelesLab/nixvm`]: https://github.com/KarpelesLab/nixvm
//!
//! # Determinism is designed in, not added
//!
//! A syscall's result crossing into the guest is §0's *"non-deterministic input
//! crossing into the machine"*, and phase 5b makes that a gate rather than an
//! aspiration. Three decisions here discharge it, and they reinforce each
//! other:
//!
//! * **Time is virtual.** [`GuestClock`] advances by executed ticks, so a
//!   consumer's `clock_gettime` is a function of the program. There is nothing
//!   to record because there is nothing non-deterministic left.
//! * **Preemption is in ticks.** [`ThreadSet`] gives each thread a tick
//!   quantum, so the interleaving is a function of the program too. A
//!   wall-clock quantum — the obvious implementation — makes instruction counts
//!   depend on how busy the host was, and quietly destroys replayability.
//! * **Everything else goes through [`Journal::ask`].** One funnel, three
//!   modes, and a replay that reports the first divergence instead of
//!   producing wrong output.
//!
//! # What that adds up to, measured
//!
//! The four pieces above are enough to run **real Linux binaries, statically
//! and dynamically linked, on two architectures** — statically linked on a
//! third.
//!
//! An ordinary `std` Rust `hello world` starts through `musl`'s
//! `__libc_start_main`, finds its own program headers through the auxiliary
//! vector, sets up thread-local storage, installs a stack-overflow handler,
//! sizes a heap with `brk`, prints, and exits zero — twenty-five syscalls,
//! matching the same program's `strace` on the host one for one. An ordinary
//! `std` Rust program that spawns four threads, contends an atomic, joins
//! them, and then blocks three more on a condition variable does 166 calls
//! against the host's 168, and every difference is a `futex` retry a genuinely
//! parallel host made and this one did not.
//!
//! Both run identically on `riscv64gc-unknown-linux-musl` and
//! `aarch64-unknown-linux-musl`, and the second architecture needed **no new
//! syscall, no loader change and no policy change** — only five register
//! numbers and the unprivileged state a kernel would have established. §2.1's
//! claim that a syscall exit is *"a property of a core"* rather than a
//! property of RISC-V is now measured.
//!
//! The static pair runs on `x86_64-unknown-linux-musl` too, through the
//! x86 core's [`ExitingCore`](crate::core::exec::ExitingCore) — the first
//! architecture whose syscall interface is not `asm-generic`, so the
//! consumer translates numbers and structures at its edge, and the first that
//! needs a page table, because long mode has no translation-off state.
//!
//! A **dynamically linked** program runs too, on both architectures, under a
//! real `ld.so`: an `ET_DYN` executable with a `PT_INTERP`, one `DT_NEEDED`, a
//! data relocation and a function relocation, in twenty-two syscalls on
//! AArch64 and eighteen on RISC-V — the difference being the 64 KiB `p_align`
//! the first trims and the second has nothing to trim. The loader opens the
//! library by path, maps its segments out of a descriptor and resolves both
//! relocations. Nothing here processes a relocation; the consumer places two
//! images and builds an auxiliary vector that describes each to the other,
//! which is the whole of what a kernel does for a dynamically linked process.
//!
//! And a **whole C library** runs, on both architectures: `hello` and
//! `threads` linked against a real glibc rather than statically against musl,
//! under that glibc's own loader — two objects and fifty-nine syscalls on
//! AArch64, four objects and sixty-two on RISC-V, and two hundred and five
//! with four guest threads in it. Against the same threaded program's `strace`
//! on the host, every thread-related count is *equal*: seven `clone3`, seven
//! `exit`, eight each of `set_robust_list`, `sched_getaffinity`, `gettid` and
//! `futex`, twenty-nine `rt_sigprocmask`, twenty-four `sigaltstack`.
//!
//! And **software nobody here wrote** runs on it. SQLite 3.45 opens a real
//! database file, takes a lock on it, reads its pages at absolute offsets and
//! answers a query in ninety-three syscalls — the *same* ninety-three, in the
//! same order, on both architectures. Lua 5.4 runs a program with a garbage
//! collector, coroutines and double-precision arithmetic in it. sbase's
//! `sha256sum`, `wc` and `cksum` produce the byte-identical answers the host's
//! own do over the same file. None of the three has heard of this emulator,
//! which is the point: our own guests can only ask for what somebody here
//! thought to implement, and these found four things nobody had — a
//! floating-point unit left switched off on RISC-V, and a missing `readv`,
//! `pread64` and `fcntl`. glibc then found two more: `riscv_hwprobe`, which is
//! the one syscall number the two architectures do **not** share, and
//! `clone3`, which `pthread_create` asks for before falling back to `clone`.
//! Every one of them was in the *consumer's* half.
//!
//! And a guest can now be told something that changes **what it executes**
//! rather than what it prints. `AT_HWCAP` was a number a test asserted until
//! there were two AArch64 *parts* to assert it against: the same
//! `threads-aarch64` binary on a Cortex-A53 takes an `ldxr`/`stxr` loop for
//! each of its forty thousand increments and needs 851702 ticks, and on a
//! Neoverse N1 that says `HWCAP_ATOMICS` it takes compiler-rt's `LDADD` path
//! instead and needs 690851 — one file, one answer, two instruction streams.
//! A second guest compiled `-C target-feature=+lse` has the atomics inline and
//! runs only on the part that has the feature; the Armv8.0 part refuses its
//! first `LDADD`, which is exactly how a guest probes for one.
//!
//! That needed the one policy change level 3 has had. A dynamic loader opens
//! files, so *"the guest may be told about itself"* became *"the guest may be
//! told about itself and about what it was handed"* — a set of `(guest path,
//! bytes)` fixed before the first instruction. What is unchanged is the reason
//! the rule existed: the syscall kernel still does not link `std`, so there is
//! no code path from a guest pointer to a host path. `docs/system/usermode-abi.md`
//! argues it.
//!
//! None of the code that does that is in this module, and that is the result.
//! The ELF loader, the interpreter, the sandbox policy, the syscall table, the
//! descriptors, the errno values and
//! the process model live in `src/usermode/proof.rs`, which is `#[cfg(test)]`
//! and is the *consumer's* half written out longhand — §2.1's line, held, with
//! working programs on the far side of it. `docs/system/usermode-abi.md` has
//! the ABI sources, the host-filesystem policy, the trace comparisons and the
//! two things this exercise has found that are **not** on the consumer's side.
//! Both are closed. The first: the exclusive monitor used to be per core, so
//! two guest threads' `lr`/`sc` pairs were not coherent with each other. The
//! second was never this module's to close either —
//! [`Perms::EXEC`](crate::core::space::Perms::EXEC) was carried and not
//! enforced, because a guest's instruction fetch reached the address space
//! indistinguishable from a load. It no longer is: a core marks a fetch with
//! [`AccessPurpose::FETCH`](crate::core::space::AccessPurpose::FETCH) and the
//! mapping is checked for execute permission. `mem`'s header says which half
//! of that belongs here.
//!
//! # The cores that can be driven this way
//!
//! Any core that implements [`ExitingCore`](crate::core::exec::ExitingCore).
//! What differs between them is the unprivileged state a kernel would have
//! established, and each core offers that through its own public surface:
//!
//! | Core | Unprivileged state | Thread pointer | Syscall number, arguments, result |
//! | --- | --- | --- | --- |
//! | RISC-V (`cpu-riscv`) | `Csrs::priv_mode = User`, `mstatus.FS` on | `x4` (`tp`) | `a7`; `a0`..`a5`; `a0` |
//! | AArch64 (`cpu-arm-a64`) | `SysRegs::el = El0`, `cpacr` `FPEN = 0b11` | `SysRegs::tpidr_el0` | `x8`; `x0`..`x5`; `x0` |
//! | 32-bit ARM (`cpu-arm-aprofile`) | `Arm::enter_user_mode` | `Arm::set_tpidruro` | `R7`; `R0`..`R6`; `R0` (Linux EABI) |
//!
//! The 32-bit core needs a part with an ARMv6K-or-later CP15 for the
//! thread pointer — `Config::CORTEX_A9` or `Config::ARM1176JZFS` — and a
//! Thumb entry point is the `CPSR`'s `T` bit, set after `enter_user_mode`.
//! `proof.rs` runs real binaries on the first two; the third has a
//! hand-assembled guest in this module's tests.
//!
//! # Driving it
//!
//! The loop is the consumer's; rsemu is pulled from, never called back into.
//!
//! ```no_run
//! use alloc::sync::Arc;
//! # extern crate alloc;
//! use rsemu_core::exec::{ExitMask, ExitReason, ExitingCore};
//! use rsemu_usermode::{GuestClock, Prot, ThreadSet, UserMemory};
//!
//! # fn demo(core: Arc<dyn ExitingCore>) -> rsemu_core::Result<()> {
//! let mem = Arc::new(UserMemory::new(48));
//! mem.map_at(0x1000, 0x1000, Prot::RX, "text")?;
//!
//! core.set_exit_mask(ExitMask::USER);
//! let threads = ThreadSet::new(Arc::new(GuestClock::new()));
//! let id = threads.insert(core);
//!
//! while let Some(stop) = threads.run_next() {
//!     match stop.exit.map(|e| e.reason) {
//!         Some(ExitReason::SYSCALL) => { /* service it, write the result register */ }
//!         Some(ExitReason::FAULT) => { /* map a page, or deliver a signal */ }
//!         _ => {} // the quantum ended; go round again
//!     }
//! }
//! # let _ = id;
//! # Ok(())
//! # }
//! ```

#![cfg(feature = "usermode")]
#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]

extern crate alloc;

/// Package version of this crate, for recording the build alongside a snapshot.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

// Path-preserving imports (rsemu docs/split/design.md §1.1). The code here
// moved out of the rsemu monolith and still names `crate::core::…`,
// `crate::dev::…` and so on; these resolve those paths to the crates that
// hold them now. Transitional: the paths can be rewritten to the direct form
// at leisure.
#[allow(unused_imports)]
use crate as usermode;
#[allow(unused_imports)]
use rsemu_core as core;
#[allow(unused_imports)]
use rsemu_core::host;
#[allow(unused_imports)]
use rsemu_core::machine;
#[allow(unused_imports)]
pub(crate) mod cpu {
    #[cfg(test)]
    pub(crate) use rsemu_cpu_arm as arm;
    #[cfg(test)]
    pub(crate) use rsemu_cpu_riscv as riscv;
    #[cfg(test)]
    pub(crate) use rsemu_cpu_x86 as x86;
}
#[allow(unused_imports)]
pub(crate) mod dev {
    pub(crate) use rsemu_core::dev::*;
    pub(crate) use rsemu_core::dt::fdt;
}

pub mod clock;
pub mod journal;
pub mod mem;
pub mod sched;

/// The consumer's half, written out longhand so rsemu's half can be proven
/// against a real binary. `#[cfg(test)]` and staying that way: §2.1 puts a
/// syscall table, an ELF loader and a process model in the *consumer*, and
/// this module exists to demonstrate that line is holdable, not to cross it.
#[cfg(all(
    test,
    any(feature = "cpu-riscv", feature = "cpu-arm-a64", feature = "cpu-x86")
))]
mod proof;
#[cfg(test)]
mod tests;

pub use clock::{DEFAULT_HZ, GuestClock};
pub use journal::{Answer, Journal, JournalMode, Tag};
pub use mem::{MappingInfo, PAGE_SIZE, Prot, UserMemory};
pub use sched::{DEFAULT_QUANTUM, Stop, ThreadId, ThreadSet, ThreadState};
