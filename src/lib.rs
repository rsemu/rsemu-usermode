//! Level-3 execution: running a program with no guest kernel under it.

// Keep the summary when this component is disabled. The links below need its API.
#![cfg(feature = "usermode")]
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
//! | [`core::exec`](rsemu_core::exec) | a core that stops *at* a syscall instruction and says so |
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
//! x86 core's [`ExitingCore`](rsemu_core::exec::ExitingCore) — the first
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
//! [`Perms::EXEC`](rsemu_core::space::Perms::EXEC) was carried and not
//! enforced, because a guest's instruction fetch reached the address space
//! indistinguishable from a load. It no longer is: a core marks a fetch with
//! [`AccessPurpose::FETCH`](rsemu_core::space::AccessPurpose::FETCH) and the
//! mapping is checked for execute permission. `mem`'s header says which half
//! of that belongs here.
//!
//! # The cores that can be driven this way
//!
//! Any core that implements [`ExitingCore`](rsemu_core::exec::ExitingCore).
//! What differs between them is the unprivileged state a kernel would have
//! established, and each core offers that through its own public surface:
//!
//! | Core | Unprivileged state | Thread pointer | Syscall number, arguments, result |
//! | --- | --- | --- | --- |
//! | RISC-V (`cpu-riscv`) | `Csrs::priv_mode = User`, `mstatus.FS` on | `x4` (`tp`) | `a7`; `a0`..`a5`; `a0` |
//! | AArch64 (`cpu-arm-a64`) | `SysRegs::el = El0`, `cpacr` `FPEN = 0b11`, `sctlr` `DZE`, `UCT`, `UCI` and `SA0`, `cntkctl` `EL0VCTEN`, and a counter rate (`Config::with_counter`) | `SysRegs::tpidr_el0` | `x8`; `x0`..`x5`; `x0` |
//! | 32-bit ARM (`cpu-arm-aprofile`) | `Arm::enter_user_mode` | `Arm::set_tpidruro` | `R7`; `R0`..`R6`; `R0` (Linux EABI) |
//!
//! The 32-bit core needs a part with an ARMv6K-or-later CP15 for the
//! thread pointer — `Config::CORTEX_A9` or `Config::ARM1176JZFS` — and a
//! Thumb entry point is the `CPSR`'s `T` bit, set after `enter_user_mode`.
//! `proof.rs` runs real binaries on the first two; the third has a
//! hand-assembled guest in this module's tests.
//!
//! The first three `SCTLR_EL1` bits are the EL0 enables a Linux process finds set
//! (`rsemu_cpu_arm::a64::sysreg::sctlr`): `DZE` lets it execute `DC ZVA` and
//! makes `DCZID_EL0.DZP` read as zero, which is what a C library's `memset`
//! looks at before zeroing that way; `UCT` lets it read `CTR_EL0`; `UCI`
//! lets it execute `DC CVAU`, `DC CVAC`, `DC CIVAC` and `IC IVAU`, which is
//! how code that writes code flushes it. Left clear, each of those is a
//! `FAULT` exit the host has to answer in the kernel's place. `SA0` is the
//! stack pointer alignment check at EL0, a process's `SIGBUS`. `M`, `A` and
//! `E0E` stay clear: no MMU, unaligned accesses allowed, little-endian data.
//!
//! `CNTKCTL_EL1` (`rsemu_cpu_arm::a64::sysreg::cntkctl`) resets to zero, which
//! traps every EL0 read of the generic timer. A Linux process finds
//! `EL0VCTEN` set: it may read the virtual counter `CNTVCT_EL0`, and
//! `CNTFRQ_EL0`, which either counter enable opens (DDI 0487 D11.2). The
//! physical counter stays the kernel's, so `EL0PCTEN` is left clear, and so
//! are the timer-control enables. What the two registers read is the
//! embedder's to say and is never the host's clock: `Config::with_counter(hz,
//! div)` makes `CNTFRQ_EL0` read `hz` and the count the core's own ticks
//! divided by `div`, so a replayed run reads the same counts. `proof.rs`
//! reports [`DEFAULT_HZ`] with a divisor of one — the [`GuestClock`]'s rate,
//! one count per tick. The count is **per core**, and a guest thread is a
//! core: it is monotonic within a thread, starts at zero in a new one, and is
//! not the process-wide [`GuestClock`].
//!
//! # Exceptions with no kernel to take them
//!
//! Under [`ExitMask::USER`](rsemu_core::exec::ExitMask::USER) every
//! synchronous exception an unprivileged guest raises leaves the core as
//! [`ExitReason::FAULT`] with the program counter **at the instruction**,
//! rather than vectoring into a privileged level that has no handler. The
//! consumer is the kernel: it delivers a signal, or emulates the instruction
//! and resumes after it ([`Exit::len`](rsemu_core::exec::Exit::len) past
//! [`Exit::pc`](rsemu_core::exec::Exit::pc)). On the ARM cores the exit's
//! detail says which exception it was:
//!
//! | Guest | Exit detail | What a Linux-shaped consumer answers |
//! | --- | --- | --- |
//! | A64, an encoding the part lacks | `ESR_EL1` `EC` 0x00 in bits 31:26 | `SIGILL` |
//! | A64 `WFI` (`SCTLR_EL1.nTWI` clear) | `EC` 0x01, `ISS` below it | step over it, or yield the thread first; a strict host may refuse it |
//! | A64 `MRS`/`MSR`/`SYS` that `SCTLR_EL1` or `CNTKCTL_EL1` does not open | `EC` 0x18; the `ISS` names the register and `Rt` | emulate the access, or `SIGILL` |
//! | A64 misaligned `PC` or `SP` | `EC` 0x22 or 0x26 | `SIGBUS` |
//! | A64 `BRK #imm` | `EC` 0x3c, the immediate in the `ISS` | `SIGTRAP` |
//! | AArch32 `BKPT` | `fault_detail::PREFETCH_ABORT` with `fault_detail::IFSR_DEBUG` as the fault status; `Access::Execute` at the instruction | `SIGTRAP` |
//!
//! A mask that also names
//! [`ExitReason::BREAKPOINT`](rsemu_core::exec::ExitReason::BREAKPOINT) gets
//! that exit for `BRK` and `BKPT` instead, which is the debugger's form.
//! `proof.rs` holds the A64 rows and its `a64::answer` is the table above as
//! code; this module's tests hold the AArch32 one. Nothing in this crate maps
//! an exit to a signal — a signal number is the consumer's ABI.
//!
//! The 32-bit core's optional instruction sets are `Arm::features()`
//! (Advanced SIMD, CRC32, AES, PMULL, SHA-1, SHA-2), named after the Linux
//! `HWCAP`/`HWCAP2` bits so a consumer building an AArch32 auxiliary vector
//! derives it from the core rather than from a table of parts. This crate
//! builds no AArch32 auxiliary vector: its 32-bit guest is hand-assembled.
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
//!
//! # Watching what the guest loads and stores
//!
//! A reverse-engineering host wants an ordered log of every store into a few
//! buffers; one that hunts self-modifying code wants every stored byte. Both
//! are an [`AccessWatch`](rsemu_core::exec::observe::AccessWatch) attached to
//! the *core* — [`ExitingCore::set_access_watch`] — and nothing here needs to
//! know: the map is the same map, and the loop gains one arm at most.
//!
//! ```no_run
//! use alloc::sync::Arc;
//! # extern crate alloc;
//! use rsemu_core::exec::observe::{AccessKinds, AccessLog, AccessWatch, WatchSet};
//! use rsemu_core::exec::{ExitMask, ExitReason, ExitingCore};
//! use rsemu_usermode::{GuestClock, PAGE_SIZE, Prot, ThreadSet, UserMemory};
//!
//! # fn demo(core: Arc<dyn ExitingCore>) -> rsemu_core::Result<()> {
//! let mem = Arc::new(UserMemory::new(32));
//! let buffer = mem.map(PAGE_SIZE, Prot::RW, "codec output")?;
//!
//! // Every store into the buffer, in order. `AccessWatch::everything` is the
//! // always-on form: every store anywhere, the stack's included.
//! let log = Arc::new(AccessLog::new());
//! let mut armed = WatchSet::new();
//! armed.watch(AccessKinds::STORE, buffer..buffer + PAGE_SIZE);
//! if !core.set_access_watch(Some(AccessWatch::new(armed, log.clone()))) {
//!     // This core reports nothing: ask `core.observable_accesses()` first.
//! }
//!
//! core.set_exit_mask(ExitMask::USER);
//! let threads = ThreadSet::new(Arc::new(GuestClock::new()));
//! threads.insert(core.clone());
//! while let Some(stop) = threads.run_next() {
//!     match stop.exit {
//!         Some(exit) if exit.reason == ExitReason::SYSCALL => { /* service it */ }
//!         Some(exit) if exit.reason == ExitReason::FAULT => {
//!             // Map the page, or break the sharing, and restart the
//!             // instruction. The store is logged when it lands, once.
//!             core.set_pc(exit.pc);
//!         }
//!         Some(exit) if exit.reason == ExitReason::WATCH => {
//!             // An observer of your own answered `Verdict::Stop`: the
//!             // instruction at `exit.pc` is complete and its record is in.
//!         }
//!         _ => {} // the quantum ended; go round again
//!     }
//!     for store in log.take() {
//!         let _ = (store.pc(), store.address(), store.width(), store.bytes());
//!     }
//! }
//! # Ok(())
//! # }
//! ```
//!
//! What a record means over a [`UserMemory`], each point held by
//! `tests/access_watch.rs` on x86 in 16-bit protected mode, 32-bit protected
//! mode and long mode, and on A64:
//!
//! * **The address is the one the map uses.** On x86 that is the *linear*
//!   address, segment base included: a 16-bit task's `DS:0100h` is armed, and
//!   reported, at its segment's base plus `0x100`, which is also where
//!   [`UserMemory::read_bytes`] finds it. `pc` is the offset in `CS`, as
//!   [`Exit::pc`](rsemu_core::exec::Exit::pc) is. On A64 both are virtual
//!   addresses.
//! * **`physical()` is `Some` of that same address.** A level-3 guest has no
//!   translation of its own — the MMU is off, or the tables are the identity
//!   ones long mode cannot run without — so it tells a consumer nothing new.
//!   Which mapping the bytes are in is [`UserMemory::mapping_at`]'s answer.
//! * **Only the guest's accesses are reported.** What the host does through
//!   [`UserMemory`] for a system call — [`read_bytes`](UserMemory::read_bytes),
//!   [`write_bytes`](UserMemory::write_bytes) — is not a record; a host that
//!   wants `read(2)`'s bytes in its store log adds them itself.
//! * **A store that faults is reported when it has happened.** A store into a
//!   page that is not mapped, is read-only, or is still shared after
//!   [`UserMemory::duplicate`] leaves as [`ExitReason::FAULT`] with no
//!   record; restarted after the host has resolved it, it is reported once.
//!   The exception is A64's own: a store that crosses a page boundary and
//!   faults on the far side has already written the near bytes, and reports
//!   them as a narrower record first.
//! * **A stop is an exit like the others.** An observer that answers
//!   [`Verdict::Stop`](rsemu_core::exec::observe::Verdict::Stop) gets
//!   [`ExitReason::WATCH`] out of [`ThreadSet::run_next`], whatever the exit
//!   mask says, after the instruction that stored and before the next
//!   system call — and never for the attempt that faulted.
//! * **The watch belongs to a core.** A new guest thread is a new core and
//!   needs the watch attached to it; hand every core the same observer for
//!   one log across threads.
//!
//! [`ExitingCore::set_access_watch`]: rsemu_core::exec::ExitingCore::set_access_watch
//! [`ExitReason::FAULT`]: rsemu_core::exec::ExitReason::FAULT
//! [`ExitReason::WATCH`]: rsemu_core::exec::ExitReason::WATCH

#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]

extern crate alloc;

/// Package version of this crate, for recording the build alongside a snapshot.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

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
