//! The proof consumer: the level-3 half rsemu deliberately does **not** ship.
//!
//! `ROADMAP.md` §2.1 draws the line at *"is it hardware?"* and puts the ELF
//! loader, the syscall table, file descriptors, errno and the process model on
//! the other side of it, in [`KarpelesLab/nixvm`]. `Cargo.toml`'s `usermode`
//! feature says the same thing in the same words. So none of that is public
//! API here and none of it ever will be — **this module is `#[cfg(test)]`**,
//! and every line of it is the *consumer's* half written out longhand so that
//! rsemu's half can be proven sufficient.
//!
//! That is not a workaround. §2.1's stated reason for keeping the two crates
//! apart is that *"a downstream consumer that needs cores, memory, a syscall
//! exit and accel — and needs them through the public API, from another crate
//! — will find every place that surface is not actually usable"*. A stand-in
//! that runs a **real** statically linked Linux binary is that consumer,
//! in-tree, on `cargo test`, without rsemu depending on anything.
//!
//! # What it proves
//!
//! `src/usermode/tests.rs` already carries phase 5b's literal gate: a
//! hand-assembled RV64 program that writes to fd 1 and exits. That proves the
//! *seam*. It does not prove the seam is **enough**, because a program somebody
//! wrote by hand to fit the seam always fits it. A compiler's output does not:
//! a static `musl` binary starts by finding its own program headers through the
//! auxiliary vector, setting up thread-local storage, sizing a heap with `brk`,
//! installing signal handlers, and asking for entropy — none of which the hand
//! assembled guest does, and every one of which goes through this module's
//! public surface.
//!
//! A **dynamically** linked one does more still, and it is the shape almost
//! every program on a real system has: an `ET_DYN` image the loader places
//! wherever it likes, a `PT_INTERP` naming a second program that has to be
//! loaded *as well* and entered *instead*, and an auxiliary vector that is the
//! only way either of them can find the other. rsemu's consumer supplies
//! exactly those three things and processes no relocation at all — the
//! interpreter does that, which is the whole point of there being one.
//!
//! # The host-filesystem policy, and what dynamic linking did to it
//!
//! > **A level-3 guest may be told about itself, and about what it was handed.
//! > It may not be told about the host.**
//!
//! The first clause is the original rule and it has not moved. The second is
//! new, and it is what a dynamically linked program needs: an interpreter
//! opens `libc.so.6` **by path**, and a policy of "there is no such file"
//! stops every real program on a real system from running at all.
//!
//! The rule that was worth holding was never "the guest cannot open files".
//! It was that the guest cannot reach *the host*, and the reason to prefer it
//! over "which paths are safe" is that it is **checkable**. So the widening
//! keeps the check rather than the prohibition:
//!
//! * Every path a guest names is looked up in a [`Stage`] — a map from guest
//!   path to bytes, **fixed before the guest executes its first instruction
//!   and never added to while it runs**. The set of openable names is an
//!   argument to the run, as reviewable as `argv` is.
//! * `openat`, `faccessat` and `newfstatat` all resolve through that one map
//!   and one function, so there is a single place where a name becomes
//!   content rather than four. A miss is `-ENOENT` — an empty namespace,
//!   which is a coherent thing for a filesystem to be, rather than a
//!   permission error that invites a retry.
//! * The one *generated* name, `/proc/self/maps`, is the same shape: it is
//!   rendered from [`UserMemory::mappings`], the guest's own address space,
//!   which `usermode::mem`'s documentation names it as the reason for
//!   keeping. `readlinkat` still answers `-ENOENT` for everything, because
//!   nothing in a stage is a symbolic link.
//! * `mmap` of a descriptor is served by **copying** out of the same bytes
//!   `read` would have returned. That is what `MAP_PRIVATE` means and there is
//!   nothing else it could mean here; `MAP_SHARED` of a file is `-ENODEV`,
//!   because a store to one has to go somewhere.
//! * Descriptors 0, 1 and 2 are the harness's: `write` to 1 or 2 appends to a
//!   buffer the test asserts on, and `read` from 0 is a clean end of file.
//!   Every descriptor above 2 came from an `openat` of a name that was
//!   already in the stage, and **no descriptor can be written**, so a guest
//!   cannot change what the next thing to open a name will see.
//!
//! The property this preserves, stated so it can be checked mechanically
//! rather than argued: **nothing that services a syscall links `std`.**
//! [`Kernel`] and every function it calls compiles in a build where `std`
//! does not exist — there is no `open`, no path type, no filesystem for a
//! guest pointer to reach. CI's **feature-combination** job builds exactly
//! that on every commit — `cargo test --no-default-features --features
//! ...,usermode`, which is a `no_std` build of this module and its tests. The two places a host file is read are
//! [`guest_binary`] and [`guest_root`], both `#[cfg(feature = "std")]`, both
//! in the harness, and both finished before a guest exists. By the time
//! anything is running there is no host path left to reach.
//!
//! There is still no `--allow` flag, and that is the same decision as before
//! rather than a survival of it: a flag makes the *guest's* question decide
//! which host file is opened, and that is precisely the code path this design
//! does not have. Staging is the opposite shape — the harness decides, up
//! front, in one place. A real consumer will need genuine passthrough
//! (`npm install` writes files, and reads directories it was not told about),
//! and §2.1 already says that design is nixvm's.
//!
//! # `AT_RANDOM` and `getrandom` are the determinism seam
//!
//! Everything else a level-3 guest can observe is a function of the program:
//! virtual time comes from [`GuestClock`], the schedule from [`ThreadSet`],
//! and placement from [`UserMemory`]'s deterministic top-down search. Entropy
//! is the exception — it is genuinely outside the machine — so both doors it
//! comes through are [`Journal::ask`] calls and neither reaches the entropy
//! source directly:
//!
//! * the sixteen bytes the auxiliary vector's `AT_RANDOM` points at, asked for
//!   once while the stack is being built, before the guest has executed an
//!   instruction; and
//! * every `getrandom(2)`, asked for at the virtual instant of the `ecall`.
//!
//! [`Kernel::replay_guard`] is what makes that a checked claim rather than a
//! comment: in [`JournalMode::Replay`] the entropy closure is replaced by one
//! that panics, so a run that reached the host anywhere else fails the test
//! instead of quietly producing a different answer.
//!
//! [`KarpelesLab/nixvm`]: https://github.com/KarpelesLab/nixvm

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use rsemu_core::clock::GlobalTime;
use rsemu_core::exec::{Access, ExitReason, ExitingCore};

use super::{
    Answer, GuestClock, Journal, JournalMode, PAGE_SIZE, Prot, Tag, ThreadId, ThreadSet,
    ThreadState, UserMemory,
};

// ---------------------------------------------------------------------------
// A minimal ELF64 program loader
// ---------------------------------------------------------------------------
//
// Field offsets are transcribed from the System V gABI's `Elf64_Ehdr` and
// `Elf64_Phdr`, and the initial-stack layout from the same document's
// "Process Initialization" plus Linux's `fs/binfmt_elf.c` *behaviour* as it is
// described in `getauxval(3)` and `elf(5)` — documentation, not source.

/// What went wrong reading an image. A `String` because this is test
/// scaffolding and the message is the whole value of the error.
type LoadResult<T> = ::core::result::Result<T, String>;

const ET_EXEC: u16 = 2;
const ET_DYN: u16 = 3;
const PT_LOAD: u32 = 1;
const PT_INTERP: u32 = 3;
const PF_X: u32 = 1;
const PF_W: u32 = 2;
const PF_R: u32 = 4;

/// Where a position-independent image goes, and where an interpreter goes.
///
/// Constants rather than a search, and that is the determinism argument
/// rather than laziness: Linux picks these with ASLR and a level-3 run must
/// not, so a base that is a function of *nothing at all* is the only one that
/// replays. Three properties and one convenience:
///
/// * 64 KiB aligned, because a real AArch64 object's `p_align` is;
/// * the interpreter below the executable, so the break — which starts above
///   the executable and grows up — has the whole space above it and cannot
///   walk into the interpreter;
/// * both far below [`UserMemory`]'s top-down `mmap` search, which steps over
///   whatever is already mapped anyway;
/// * and both nameable by a `lui`/`addi` pair, so the synthetic guests below
///   can jump to one. There is nothing to prefer about a high base here —
///   there is no address space layout to randomise — and a low one is
///   assemblable by hand on both architectures.
const INTERP_BASE: u64 = 0x1000_0000;
const PIE_BASE: u64 = 0x2000_0000;

/// Everything the initial process image needs that only the file knows.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Image {
    /// `e_entry` plus the load bias: where the first instruction is.
    entry: u64,
    /// Where the program header table ended up in guest memory — `AT_PHDR`.
    ///
    /// A static binary finds its own `PT_TLS` through this, so getting it
    /// wrong is the classic "starts and immediately faults".
    phdr: u64,
    /// `e_phentsize` — `AT_PHENT`.
    phent: u64,
    /// `e_phnum` — `AT_PHNUM`.
    phnum: u64,
    /// The first page above every loaded segment: where `brk` starts.
    brk: u64,
    /// The bias every `p_vaddr` was loaded at.
    ///
    /// Zero for an `ET_EXEC`, which says where it goes; the base the loader
    /// chose for an `ET_DYN`, which does not. For an interpreter this is
    /// `AT_BASE`, and it is the only thing a dynamic loader has to find
    /// itself with before it has relocated a single pointer of its own.
    base: u64,
    /// `PT_INTERP`'s path, if the image asked for an interpreter.
    ///
    /// The *name* only. Finding a file behind a name is a policy question and
    /// the loader is not where policy lives — see [`Stage`].
    interp: Option<String>,
}

fn at(file: &[u8], off: u64, len: u64) -> LoadResult<&[u8]> {
    let end = off
        .checked_add(len)
        .ok_or_else(|| "ELF: an offset overflowed".to_string())?;
    let (off, end) = (off as usize, end as usize);
    if end > file.len() || off > end {
        return Err(format!(
            "ELF: {len} byte(s) at {off:#x} run off the end of a {}-byte file",
            file.len()
        ));
    }
    Ok(&file[off..end])
}

/// `EI_CLASS`: how wide an image's addresses are.
///
/// A property of the *architecture* as a level-3 process sees it, not of the
/// file: a RISC-V, AArch64 or x86-64 Linux process is ELFCLASS64 and an ARM,
/// m68k, SH-4 or MIPS o32 one is ELFCLASS32, and the loader refuses the other
/// rather than guessing. The class decides every field width below and the
/// width of a word on the initial stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    /// `ELFCLASS32`: 32-bit addresses, `Elf32_Ehdr` and `Elf32_Phdr`.
    Elf32,
    /// `ELFCLASS64`: 64-bit addresses, `Elf64_Ehdr` and `Elf64_Phdr`.
    Elf64,
}

/// `EI_DATA`: the byte order of every multi-byte field in the file — and,
/// because a file is only ever run by the architecture it was built for, of
/// every word the loader puts on the guest's stack too.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Endian {
    /// `ELFDATA2LSB`.
    Little,
    /// `ELFDATA2MSB`.
    Big,
}

/// What an ELF file has to say about itself to be run as this architecture's.
///
/// Field offsets are the System V gABI's, "ELF Header" and "Program Header":
/// the two classes have the same fields in different widths, and in the
/// program header a different order — `p_flags` moved up beside `p_type` in
/// `Elf64_Phdr`, which keeps the 64-bit fields after it naturally aligned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Elf {
    /// `EI_CLASS`.
    class: Class,
    /// `EI_DATA`.
    data: Endian,
    /// `e_machine`, from the architecture's psABI.
    machine: u16,
}

impl Elf {
    /// `EI_CLASS`'s byte.
    const fn class_byte(self) -> u8 {
        match self.class {
            Class::Elf32 => 1,
            Class::Elf64 => 2,
        }
    }

    /// `EI_DATA`'s byte.
    const fn data_byte(self) -> u8 {
        match self.data {
            Endian::Little => 1,
            Endian::Big => 2,
        }
    }

    /// The width of an address, of an offset in the file, and of a word on
    /// the initial stack.
    const fn word(self) -> u64 {
        match self.class {
            Class::Elf32 => 4,
            Class::Elf64 => 8,
        }
    }

    /// `sizeof(ElfN_Ehdr)`, which is also where a linker puts the program
    /// header table.
    const fn ehdr_size(self) -> u64 {
        match self.class {
            Class::Elf32 => 52,
            Class::Elf64 => 64,
        }
    }

    /// `sizeof(ElfN_Phdr)`: the smallest `e_phentsize` this class allows.
    const fn phdr_size(self) -> u64 {
        match self.class {
            Class::Elf32 => 32,
            Class::Elf64 => 56,
        }
    }

    /// The ELF header plus `n` program headers: where the code starts in a
    /// synthetic image whose first segment carries both.
    const fn headers(self, n: u64) -> u64 {
        self.ehdr_size() + n * self.phdr_size()
    }

    /// Where `e_entry`, `e_phoff`, `e_ehsize`, `e_phentsize` and `e_phnum`
    /// are.
    const fn ehdr_fields(self) -> EhdrAt {
        match self.class {
            Class::Elf32 => EhdrAt {
                entry: 24,
                phoff: 28,
                ehsize: 40,
                phentsize: 42,
                phnum: 44,
            },
            Class::Elf64 => EhdrAt {
                entry: 24,
                phoff: 32,
                ehsize: 52,
                phentsize: 54,
                phnum: 56,
            },
        }
    }

    /// Where each field of a program header is, from the start of the entry.
    const fn phdr_fields(self) -> PhdrAt {
        match self.class {
            Class::Elf32 => PhdrAt {
                kind: 0,
                offset: 4,
                vaddr: 8,
                paddr: 12,
                filesz: 16,
                memsz: 20,
                flags: 24,
                align: 28,
            },
            Class::Elf64 => PhdrAt {
                kind: 0,
                flags: 4,
                offset: 8,
                vaddr: 16,
                paddr: 24,
                filesz: 32,
                memsz: 40,
                align: 48,
            },
        }
    }

    /// One past the highest address an image of this class can name.
    const fn space(self) -> u128 {
        match self.class {
            Class::Elf32 => 1 << 32,
            Class::Elf64 => 1 << 64,
        }
    }

    /// Read an unsigned `len`-byte field in this file's byte order.
    fn get(self, file: &[u8], off: u64, len: u64) -> LoadResult<u64> {
        let bytes = at(file, off, len)?;
        let fold = |acc: u64, b: &u8| (acc << 8) | u64::from(*b);
        Ok(match self.data {
            Endian::Big => bytes.iter().fold(0, fold),
            Endian::Little => bytes.iter().rev().fold(0, fold),
        })
    }

    /// Read an address-sized field: four bytes or eight, by class.
    fn addr(self, file: &[u8], off: u64) -> LoadResult<u64> {
        self.get(file, off, self.word())
    }

    /// `value` as `len` bytes in this file's byte order.
    fn bytes(self, value: u64, len: u64) -> Vec<u8> {
        let mut out = value.to_le_bytes()[..len as usize].to_vec();
        if self.data == Endian::Big {
            out.reverse();
        }
        out
    }

    /// Write `value` as a `len`-byte field at `off`.
    fn put(self, file: &mut [u8], off: u64, len: u64, value: u64) {
        let off = off as usize;
        file[off..off + len as usize].copy_from_slice(&self.bytes(value, len));
    }
}

/// [`Elf::ehdr_fields`]: the header fields whose position depends on class.
#[derive(Debug, Clone, Copy)]
struct EhdrAt {
    entry: u64,
    phoff: u64,
    ehsize: u64,
    phentsize: u64,
    phnum: u64,
}

/// [`Elf::phdr_fields`]: every field of a program header, by offset.
#[derive(Debug, Clone, Copy)]
struct PhdrAt {
    kind: u64,
    flags: u64,
    offset: u64,
    vaddr: u64,
    paddr: u64,
    filesz: u64,
    memsz: u64,
    align: u64,
}

const fn page_down(a: u64) -> u64 {
    a & !(PAGE_SIZE - 1)
}

const fn page_up(a: u64) -> u64 {
    (a + PAGE_SIZE - 1) & !(PAGE_SIZE - 1)
}

/// One `PT_LOAD`, as read.
#[derive(Debug, Clone, Copy)]
struct Phdr {
    kind: u32,
    flags: u32,
    offset: u64,
    vaddr: u64,
    filesz: u64,
    memsz: u64,
}

/// `PT_INTERP`'s payload: the path of the interpreter the image wants.
///
/// Bounded and checked rather than trusted, because the segment is the
/// *file's* and a hostile one can say whatever it likes: a `p_filesz` of four
/// gigabytes, a string with no terminator, or bytes that are not a path at
/// all. `PATH_MAX` is the ceiling Linux applies and it is applied here for the
/// same reason — a loader that reads as much as it is told to is a loader an
/// image can make read anything.
fn interp_path(file: &[u8], ph: &Phdr) -> LoadResult<String> {
    /// `PATH_MAX`.
    const MAX: u64 = 4096;
    if ph.filesz == 0 || ph.filesz > MAX {
        return Err(format!(
            "ELF: PT_INTERP is {} byte(s), and an interpreter's path is 1..={MAX}",
            ph.filesz
        ));
    }
    let bytes = at(file, ph.offset, ph.filesz)?;
    let Some(end) = bytes.iter().position(|b| *b == 0) else {
        return Err("ELF: PT_INTERP is not NUL terminated".to_string());
    };
    String::from_utf8(bytes[..end].to_vec())
        .map_err(|_| "ELF: PT_INTERP is not a UTF-8 path".to_string())
}

/// Map every `PT_LOAD` of `file` into `mem` and say where the entry, the
/// program headers and the break are.
///
/// The three things that are easy to get wrong and are therefore spelled out:
/// **`p_memsz` beyond `p_filesz` is zeroed** (that is `.bss`, and a static
/// binary's uninitialised globals are load-bearing); **segments are page
/// granular and may share a page**, so the map is built from the *union* of
/// their page ranges with the *union* of their permissions rather than one
/// mapping per segment; and **`AT_PHDR` is a guest address**, derived from the
/// `PT_LOAD` whose file range covers `e_phoff`, not from `e_phoff` itself.
///
/// `dyn_base` is where an `ET_DYN` image goes, and it is *ignored* for an
/// `ET_EXEC`. That is not a convenience default: it is the whole difference
/// between the two types. A `p_vaddr` in an executable is an address, and a
/// `p_vaddr` in a shared object — which is what a position-independent
/// executable and a dynamic loader both are — is an offset from wherever the
/// loader decided to put it.
///
/// `elf` is what the architecture says an image of its own looks like: a file
/// of the other class or byte order is refused rather than read, because a
/// level-3 process is the one architecture it was started as.
fn load(mem: &UserMemory, file: &[u8], elf: &Elf, dyn_base: u64) -> LoadResult<Image> {
    let elf = *elf;
    if at(file, 0, 4)? != b"\x7fELF" {
        return Err("ELF: bad magic — not an ELF file".to_string());
    }
    let class = at(file, 4, 1)?[0];
    if class != elf.class_byte() {
        return Err(format!(
            "ELF: class {class}, and this architecture's processes are {:?}",
            elf.class
        ));
    }
    let data = at(file, 5, 1)?[0];
    if data != elf.data_byte() {
        return Err(format!(
            "ELF: data encoding {data}, and this architecture is {:?}-endian",
            elf.data
        ));
    }
    let half = |off: u64| elf.get(file, off, 2);
    let etype = half(16)? as u16;
    let bias = match etype {
        ET_EXEC => 0,
        ET_DYN => dyn_base,
        other => {
            return Err(format!(
                "ELF: e_type {other}, and this loader takes ET_EXEC ({ET_EXEC}) \
                 and ET_DYN ({ET_DYN}) only"
            ));
        }
    };
    let em = half(18)? as u16;
    if em != elf.machine {
        return Err(format!("ELF: e_machine {em}, expected {}", elf.machine));
    }

    let eh = elf.ehdr_fields();
    let entry = bias
        .checked_add(elf.addr(file, eh.entry)?)
        .filter(|e| u128::from(*e) < elf.space())
        .ok_or_else(|| "ELF: e_entry plus the load bias wraps the address space".to_string())?;
    let phoff = elf.addr(file, eh.phoff)?;
    let phent = half(eh.phentsize)?;
    let phnum = half(eh.phnum)?;
    if phent < elf.phdr_size() {
        return Err(format!(
            "ELF: e_phentsize {phent} is below {:?}'s {}-byte program header",
            elf.class,
            elf.phdr_size()
        ));
    }
    if phnum == 0 {
        return Err("ELF: no program headers, so nothing to load".to_string());
    }
    // Bounds-check the whole table once, before reading any of it.
    at(file, phoff, phnum * phent)?;

    let mut loads: Vec<Phdr> = Vec::new();
    let mut interp: Option<String> = None;
    let f = elf.phdr_fields();
    for i in 0..phnum {
        let base = phoff + i * phent;
        let mut ph = Phdr {
            kind: elf.get(file, base + f.kind, 4)? as u32,
            flags: elf.get(file, base + f.flags, 4)? as u32,
            offset: elf.addr(file, base + f.offset)?,
            vaddr: elf.addr(file, base + f.vaddr)?,
            filesz: elf.addr(file, base + f.filesz)?,
            memsz: elf.addr(file, base + f.memsz)?,
        };
        if ph.kind == PT_INTERP {
            if interp.is_some() {
                return Err(
                    "ELF: two PT_INTERP segments, and a process has one interpreter".to_string(),
                );
            }
            interp = Some(interp_path(file, &ph)?);
            continue;
        }
        if ph.kind != PT_LOAD || ph.memsz == 0 {
            continue;
        }
        if ph.filesz > ph.memsz {
            return Err(format!(
                "ELF: segment {i} has p_filesz {:#x} above p_memsz {:#x}",
                ph.filesz, ph.memsz
            ));
        }
        // Read it now so a truncated file is refused before anything is mapped.
        at(file, ph.offset, ph.filesz)?;
        // The bias is applied here, once, so everything below it — the
        // mapping, the fill, the permissions, `AT_PHDR` and the break — is
        // written in guest addresses and cannot forget to. Both additions are
        // checked: a `p_vaddr` near the top of the space plus a base is
        // precisely the wrap a hostile image reaches for, and it is a wrap the
        // static case could not produce. "The address space" is the class's:
        // an ELF32 segment that ends above 4 GiB wraps on the machine it was
        // built for, whatever width the arithmetic here happens to have.
        ph.vaddr = bias
            .checked_add(ph.vaddr)
            .ok_or_else(|| format!("ELF: segment {i} plus the load bias wraps"))?;
        if u128::from(ph.vaddr) + u128::from(ph.memsz) >= elf.space() {
            return Err(format!("ELF: segment {i} wraps the address space"));
        }
        loads.push(ph);
    }
    if loads.is_empty() {
        return Err("ELF: no PT_LOAD segment with a non-zero p_memsz".to_string());
    }

    // The union of the segments' page ranges, coalesced, mapped writable so
    // the loader can fill it. Permissions are applied afterwards, because
    // `init_bytes` may not straddle two mappings and `protect` is what splits
    // one mapping into several.
    let mut pages: Vec<(u64, u64)> = loads
        .iter()
        .map(|p| (page_down(p.vaddr), page_up(p.vaddr + p.memsz)))
        .collect();
    pages.sort_unstable();
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    for (lo, hi) in pages {
        match ranges.last_mut() {
            Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
            _ => ranges.push((lo, hi)),
        }
    }
    for &(lo, hi) in &ranges {
        mem.map_at(lo, hi - lo, Prot::RW, "elf")
            .map_err(|e| format!("ELF: mapping {lo:#x}..{hi:#x}: {e}"))?;
    }

    for (i, ph) in loads.iter().enumerate() {
        mem.init_bytes(ph.vaddr, at(file, ph.offset, ph.filesz)?)
            .map_err(|e| format!("ELF: filling segment {i} at {:#x}: {e}", ph.vaddr))?;
        // `p_memsz` beyond `p_filesz` is `.bss`. The mapping is fresh and
        // therefore already zero, but a well-formed ELF is allowed to place a
        // later segment's file data in a page an earlier segment's `.bss`
        // reaches into, so the zeroing is done explicitly and in file order
        // rather than left to luck.
        let bss = ph.memsz - ph.filesz;
        if bss > 0 {
            mem.init_bytes(ph.vaddr + ph.filesz, &vec![0u8; bss as usize])
                .map_err(|e| format!("ELF: zeroing segment {i}'s bss: {e}"))?;
        }
    }

    // Permissions, per page, as the union over every segment covering it —
    // then applied over maximal runs so the map stays a handful of ranges.
    let mut prot: BTreeMap<u64, Prot> = BTreeMap::new();
    for &(lo, hi) in &ranges {
        for page in (lo..hi).step_by(PAGE_SIZE as usize) {
            prot.insert(page, Prot::NONE);
        }
    }
    for ph in &loads {
        let (lo, hi) = (page_down(ph.vaddr), page_up(ph.vaddr + ph.memsz));
        let mut p = Prot::NONE;
        if ph.flags & PF_R != 0 {
            p = p.union(Prot::READ);
        }
        if ph.flags & PF_W != 0 {
            p = p.union(Prot::WRITE);
        }
        if ph.flags & PF_X != 0 {
            p = p.union(Prot::EXEC);
        }
        for page in (lo..hi).step_by(PAGE_SIZE as usize) {
            let slot = prot.get_mut(&page).expect("every page was just inserted");
            *slot = slot.union(p);
        }
    }
    let mut run: Option<(u64, u64, Prot)> = None;
    for (&page, &p) in &prot {
        match run {
            Some((base, end, have)) if end == page && have == p => {
                run = Some((base, page + PAGE_SIZE, p));
            }
            Some((base, end, have)) => {
                mem.protect(base, end - base, have)
                    .map_err(|e| e.to_string())?;
                run = Some((page, page + PAGE_SIZE, p));
            }
            None => run = Some((page, page + PAGE_SIZE, p)),
        }
    }
    if let Some((base, end, have)) = run {
        mem.protect(base, end - base, have)
            .map_err(|e| e.to_string())?;
    }

    // `AT_PHDR` is the *guest* address of the program header table: find the
    // segment whose file range covers `e_phoff` and translate through it.
    let table = phnum * phent;
    let phdr = loads
        .iter()
        .find(|p| p.offset <= phoff && phoff + table <= p.offset + p.filesz)
        .map(|p| p.vaddr + (phoff - p.offset))
        .ok_or_else(|| {
            format!("ELF: the program header table at {phoff:#x} is in no PT_LOAD segment")
        })?;

    let brk = loads
        .iter()
        .map(|p| page_up(p.vaddr + p.memsz))
        .max()
        .expect("loads is non-empty");

    Ok(Image {
        entry,
        phdr,
        phent,
        phnum,
        brk,
        base: bias,
        interp,
    })
}

// ---------------------------------------------------------------------------
// The initial stack
// ---------------------------------------------------------------------------

/// `AT_*`, the ones a static binary actually reads.
mod auxv {
    /// End of the vector.
    pub(super) const NULL: u64 = 0;
    /// Program header table address.
    pub(super) const PHDR: u64 = 3;
    /// Size of one program header.
    pub(super) const PHENT: u64 = 4;
    /// Number of program headers.
    pub(super) const PHNUM: u64 = 5;
    /// Page size.
    pub(super) const PAGESZ: u64 = 6;
    /// Where the program interpreter was loaded — its load bias.
    ///
    /// Zero when there is no interpreter, which is what Linux puts there for
    /// a static binary and what `getauxval(AT_BASE)` therefore returns. A
    /// dynamic loader has *only* this: it is entered with no relocations
    /// applied, so every address it knows is `AT_BASE` plus a link-time
    /// offset, and a wrong one is a fault inside its first few instructions.
    pub(super) const BASE: u64 = 7;
    /// Flags. Zero on every Linux architecture.
    pub(super) const FLAGS: u64 = 8;
    /// The program's entry point.
    pub(super) const ENTRY: u64 = 9;
    /// Real user id.
    pub(super) const UID: u64 = 11;
    /// Effective user id.
    pub(super) const EUID: u64 = 12;
    /// Real group id.
    pub(super) const GID: u64 = 13;
    /// Effective group id.
    pub(super) const EGID: u64 = 14;
    /// Hardware capability bitmap.
    pub(super) const HWCAP: u64 = 16;
    /// Clock ticks per second.
    pub(super) const CLKTCK: u64 = 17;
    /// Whether the image is setuid.
    pub(super) const SECURE: u64 = 23;
    /// Sixteen bytes of entropy.
    pub(super) const RANDOM: u64 = 25;
    /// The pathname the program was executed with.
    ///
    /// A dynamic loader uses it for `$ORIGIN` and for the name in its own
    /// diagnostics. Level 3 has no `execve` and therefore no such pathname
    /// except the one the harness put in `argv[0]`, which is what Linux would
    /// have used too.
    pub(super) const EXECFN: u64 = 31;
}

/// One auxiliary-vector value: a number, or bytes that get a stack address.
#[derive(Debug, Clone)]
enum Aux {
    /// The value is the number.
    Num(u64),
    /// The bytes are pushed onto the stack and the value is their address.
    Bytes(Vec<u8>),
}

/// Build the initial stack and return the value the stack pointer starts at.
///
/// The layout is the System V one every Linux `_start` walks:
///
/// ```text
///   sp -> argc
///         argv[0] .. argv[argc-1], NULL
///         envp[0] .. envp[n-1],    NULL
///         auxv pairs .., AT_NULL 0
///         (gap)
///         the strings and AT_RANDOM's bytes
///   top ->
/// ```
///
/// `sp` is sixteen-byte aligned, which the RISC-V psABI requires of every
/// stack pointer and which `_start` does not re-establish.
///
/// Every slot is one of the architecture's words — `elf`'s class says how wide
/// and its byte order which way round — because `_start` reads them with the
/// same loads it reads any pointer with. A 32-bit process's `argv[1]` is four
/// bytes past `argv[0]`, not eight.
///
/// Returns the stack pointer and the auxiliary vector as the guest will read
/// it — every [`Aux::Bytes`] resolved to the address its bytes landed at — so
/// a test can assert on what a real run actually handed a guest rather than
/// on what it meant to.
fn build_stack(
    mem: &UserMemory,
    elf: &Elf,
    top: u64,
    argv: &[&str],
    envp: &[&str],
    aux: &[(u64, Aux)],
) -> LoadResult<(u64, Vec<(u64, u64)>)> {
    let mut p = top;
    let push = |bytes: &[u8], p: &mut u64| -> LoadResult<u64> {
        *p -= bytes.len() as u64;
        mem.write_bytes(*p, bytes).map_err(|e| e.to_string())?;
        Ok(*p)
    };

    let mut argv_ptrs = Vec::new();
    for s in argv {
        let mut b = s.as_bytes().to_vec();
        b.push(0);
        argv_ptrs.push(push(&b, &mut p)?);
    }
    let mut envp_ptrs = Vec::new();
    for s in envp {
        let mut b = s.as_bytes().to_vec();
        b.push(0);
        envp_ptrs.push(push(&b, &mut p)?);
    }
    let mut aux_pairs = Vec::new();
    for (key, value) in aux {
        let v = match value {
            Aux::Num(n) => *n,
            Aux::Bytes(b) => push(b, &mut p)?,
        };
        aux_pairs.push((*key, v));
    }

    let words = 1                       // argc
        + argv_ptrs.len() as u64 + 1    // argv, NULL
        + envp_ptrs.len() as u64 + 1    // envp, NULL
        + 2 * aux_pairs.len() as u64 + 2; // auxv, AT_NULL
    let width = elf.word();
    let sp = (p - words * width) & !15;

    let mut w = sp;
    let word = |value: u64, w: &mut u64| -> LoadResult<()> {
        mem.write_bytes(*w, &elf.bytes(value, width))
            .map_err(|e| e.to_string())?;
        *w += width;
        Ok(())
    };
    word(argv_ptrs.len() as u64, &mut w)?;
    for a in &argv_ptrs {
        word(*a, &mut w)?;
    }
    word(0, &mut w)?;
    for e in &envp_ptrs {
        word(*e, &mut w)?;
    }
    word(0, &mut w)?;
    for (k, v) in &aux_pairs {
        word(*k, &mut w)?;
        word(*v, &mut w)?;
    }
    word(auxv::NULL, &mut w)?;
    word(0, &mut w)?;
    Ok((sp, aux_pairs))
}

// ---------------------------------------------------------------------------
// The syscall stand-in
// ---------------------------------------------------------------------------
//
// Linux's `asm-generic` syscall numbers, which RISC-V, AArch64 and every
// architecture added since 2012 share. Facts about an ABI the *consumer* owns
// (§2.1) — nothing outside this module names them, and rsemu does not know
// they exist.

/// `include/uapi/asm-generic/unistd.h`.
mod nr {
    pub(super) const FCNTL: u64 = 25;
    pub(super) const IOCTL: u64 = 29;
    pub(super) const FACCESSAT: u64 = 48;
    pub(super) const OPENAT: u64 = 56;
    pub(super) const CLOSE: u64 = 57;
    pub(super) const LSEEK: u64 = 62;
    pub(super) const READ: u64 = 63;
    pub(super) const WRITE: u64 = 64;
    pub(super) const READV: u64 = 65;
    pub(super) const WRITEV: u64 = 66;
    pub(super) const PREAD64: u64 = 67;
    pub(super) const PPOLL: u64 = 73;
    pub(super) const READLINKAT: u64 = 78;
    pub(super) const NEWFSTATAT: u64 = 79;
    pub(super) const FSTAT: u64 = 80;
    pub(super) const EXIT: u64 = 93;
    pub(super) const EXIT_GROUP: u64 = 94;
    pub(super) const SET_TID_ADDRESS: u64 = 96;
    pub(super) const FUTEX: u64 = 98;
    pub(super) const SET_ROBUST_LIST: u64 = 99;
    pub(super) const NANOSLEEP: u64 = 101;
    pub(super) const CLOCK_GETRES: u64 = 114;
    pub(super) const CLOCK_GETTIME: u64 = 113;
    pub(super) const CLOCK_NANOSLEEP: u64 = 115;
    pub(super) const SCHED_YIELD: u64 = 124;
    pub(super) const SCHED_GETAFFINITY: u64 = 123;
    pub(super) const TKILL: u64 = 130;
    pub(super) const TGKILL: u64 = 131;
    pub(super) const SIGALTSTACK: u64 = 132;
    pub(super) const RT_SIGACTION: u64 = 134;
    pub(super) const RT_SIGPROCMASK: u64 = 135;
    pub(super) const UNAME: u64 = 160;
    pub(super) const GETPID: u64 = 172;
    pub(super) const GETPPID: u64 = 173;
    pub(super) const GETUID: u64 = 174;
    pub(super) const GETEUID: u64 = 175;
    pub(super) const GETGID: u64 = 176;
    pub(super) const GETEGID: u64 = 177;
    pub(super) const GETTID: u64 = 178;
    pub(super) const BRK: u64 = 214;
    pub(super) const MUNMAP: u64 = 215;
    pub(super) const MREMAP: u64 = 216;
    pub(super) const MMAP: u64 = 222;
    pub(super) const MPROTECT: u64 = 226;
    pub(super) const MADVISE: u64 = 233;
    pub(super) const PRLIMIT64: u64 = 261;
    pub(super) const CLONE: u64 = 220;
    pub(super) const GETRANDOM: u64 = 278;
    pub(super) const MEMBARRIER: u64 = 283;
    pub(super) const RSEQ: u64 = 293;
    pub(super) const CLONE3: u64 = 435;

    /// `__NR_riscv_hwprobe`, and the one number in this table that is **not**
    /// architecture-neutral.
    ///
    /// `asm-generic/unistd.h` reserves 244..259 "for architecture specific
    /// syscalls" and RISC-V spends two of them
    /// (`arch/riscv/include/uapi/asm/unistd.h`:
    /// `__NR_arch_specific_syscall + 14`). On AArch64 the same number is
    /// unassigned, so the dispatch has to know which architecture it is on
    /// before it can answer — which is why every other constant here can be
    /// shared and this one is matched with a guard.
    pub(super) const RISCV_HWPROBE: u64 = 258;

    /// Set on a number that is an architecture's own rather than
    /// `asm-generic`'s — see [`Abi::generic`](super::Abi::generic). Above
    /// every generic number and every native one, so a call that has no
    /// generic meaning can neither alias one nor be mistaken for one in a
    /// trace.
    pub(super) const NATIVE: u64 = 1 << 32;

    /// x86-64's `arch_prctl`, number 158 there and nothing at all in
    /// `asm-generic`: how a libc on x86-64 sets `FS.base`, its thread
    /// pointer, which the other architectures set with an ordinary
    /// instruction.
    pub(super) const X86_64_ARCH_PRCTL: u64 = NATIVE | 158;
}

/// `CLONE_*`, from the same header.
///
/// Only the ones a threaded libc sets. `CLONE_VM | CLONE_THREAD |
/// CLONE_SIGHAND` together are what makes a `clone` a *thread* rather than a
/// process, and this stand-in insists on all three rather than guessing from
/// one.
mod cl {
    /// Share the address space.
    pub(super) const VM: u64 = 0x0000_0100;
    /// Share the signal handlers.
    pub(super) const SIGHAND: u64 = 0x0000_0800;
    /// Join the caller's thread group.
    pub(super) const THREAD: u64 = 0x0001_0000;
    /// The `tls` argument sets the child's thread pointer.
    pub(super) const SETTLS: u64 = 0x0008_0000;
    /// Write the child's id into `*ptid`.
    pub(super) const PARENT_SETTID: u64 = 0x0010_0000;
    /// Zero `*ctid` and wake it when the child exits — `pthread_join`.
    pub(super) const CHILD_CLEARTID: u64 = 0x0020_0000;
    /// Write the child's id into `*ctid`.
    pub(super) const CHILD_SETTID: u64 = 0x0100_0000;
}

/// `FUTEX_*` operations, from `include/uapi/linux/futex.h`.
mod fx {
    /// Sleep while the word still holds the expected value.
    pub(super) const WAIT: u64 = 0;
    /// Wake waiters.
    pub(super) const WAKE: u64 = 1;
    /// `WAIT` with a bitset and an *absolute* timeout.
    pub(super) const WAIT_BITSET: u64 = 9;
    /// `WAKE` with a bitset.
    pub(super) const WAKE_BITSET: u64 = 10;
    /// The futex is process private. Always true here, so it is masked off
    /// rather than checked: a level-3 process is alone in its address space.
    pub(super) const PRIVATE_FLAG: u64 = 128;
    /// The timeout is against the realtime clock. There is one clock here and
    /// it is virtual, so this is masked off too.
    pub(super) const CLOCK_REALTIME: u64 = 256;
}

/// The errno values this stand-in returns. Negated into `a0`, which is how
/// every `asm-generic` architecture reports a failure.
mod errno {
    /// No such file or directory. The answer to every path.
    pub(super) const NOENT: i64 = 2;
    /// Bad file descriptor.
    pub(super) const BADF: i64 = 9;
    /// Try again — what a `FUTEX_WAIT` whose word already changed gets.
    pub(super) const AGAIN: i64 = 11;
    /// Out of memory.
    pub(super) const NOMEM: i64 = 12;
    /// Bad address — a pointer argument that does not resolve. Distinct from
    /// `EINVAL`, because a caller retries one and not the other.
    pub(super) const FAULT: i64 = 14;
    /// No such device — what a file-backed `mmap` gets.
    pub(super) const NODEV: i64 = 19;
    /// Invalid argument.
    pub(super) const INVAL: i64 = 22;
    /// Not a typewriter.
    pub(super) const NOTTY: i64 = 25;
    /// Read-only file system — what the [`Stage`] is, said at `openat` rather
    /// than at the first `write`.
    pub(super) const ROFS: i64 = 30;
    /// Function not implemented.
    pub(super) const NOSYS: i64 = 38;
    /// A timed wait reached its deadline.
    pub(super) const TIMEDOUT: i64 = 110;
}

/// `O_*`, the bits `openat` actually has to look at.
///
/// `asm-generic/fcntl.h`. The access mode is the low two bits and everything
/// else is a flag, which is why the mask is `3` rather than a bit test.
mod o {
    /// The access-mode field: `O_RDONLY`, `O_WRONLY`, `O_RDWR`.
    pub(super) const ACCMODE: u64 = 3;
    /// Create the file if it is not there.
    pub(super) const CREAT: u64 = 0o100;
    /// Truncate it if it is.
    pub(super) const TRUNC: u64 = 0o1000;
    /// Close the descriptor across an `execve`.
    pub(super) const CLOEXEC: u64 = 0o2_000_000;
}

/// `F_*`, the `fcntl(2)` commands a program that opens a file actually issues.
///
/// `asm-generic/fcntl.h`. The lock commands are here because a **real**
/// program reached for them: SQLite's unix VFS takes a shared lock on a
/// database it is about to read, and a `fcntl` that answers `-ENOSYS` makes it
/// report "disk I/O error" rather than anything about locking.
mod fc {
    /// Read the close-on-exec flag.
    pub(super) const GETFD: u64 = 1;
    /// Set it.
    pub(super) const SETFD: u64 = 2;
    /// Read the access mode and the status flags.
    pub(super) const GETFL: u64 = 3;
    /// Set the status flags. Nothing here has one that does anything.
    pub(super) const SETFL: u64 = 4;
    /// Ask who holds a conflicting lock.
    pub(super) const GETLK: u64 = 5;
    /// Take or release a lock, failing rather than waiting.
    pub(super) const SETLK: u64 = 6;
    /// Take or release a lock, waiting for it.
    pub(super) const SETLKW: u64 = 7;
    /// `FD_CLOEXEC`, the only bit `F_GETFD` reports.
    pub(super) const CLOEXEC: u64 = 1;
    /// `F_UNLCK`, in a `struct flock`'s `l_type`: nobody holds this range.
    pub(super) const UNLCK: u16 = 2;
}

/// `MAP_*` and `PROT_*`, `asm-generic` values.
mod mm {
    /// Writes go back to whatever is behind the mapping. There is nowhere for
    /// them to go here, so it is refused rather than silently made private.
    pub(super) const MAP_SHARED: u64 = 0x01;
    /// Put the mapping exactly where asked.
    pub(super) const MAP_FIXED: u64 = 0x10;
    /// The mapping is not backed by a file.
    pub(super) const MAP_ANONYMOUS: u64 = 0x20;
    /// Readable.
    pub(super) const PROT_READ: u64 = 1;
    /// Writable.
    pub(super) const PROT_WRITE: u64 = 2;
    /// Executable.
    pub(super) const PROT_EXEC: u64 = 4;
}

// ---------------------------------------------------------------------------
// The architectures
// ---------------------------------------------------------------------------
//
// §2.1's claim is that a syscall exit is *"a property of a core"* — not a
// property of RISC-V. The only way to find that out is to run the same
// consumer on a second one, so everything above this comment (the loader, the
// initial stack, the file descriptors, the policy, the journal) is written
// once, and what follows is the whole of what an architecture contributes:
// which register carries a syscall number, which carry its arguments, and what
// state a core has to be in before a `_start` will run on it.
//
// The measure of whether the seam is architecture-shaped is how short this
// section is. `Thread` has eight methods and none of them is a special case.

/// One guest thread, reached the way a syscall kernel reaches one.
///
/// Deliberately *not* rsemu's [`ExitingCore`]: that trait is the seam for
/// **running** a core and says nothing about registers, because rsemu does not
/// know which register carries a syscall number and refuses to guess. This
/// trait is the consumer's other half of the same seam — the ABI knowledge —
/// and it lives here because §2.1 puts it here.
trait Thread: Send + Sync + ::core::fmt::Debug {
    /// The core the scheduler runs.
    fn core(&self) -> Arc<dyn ExitingCore>;

    /// The syscall number the guest just asked for, as the architecture
    /// numbers it. [`Abi::generic`] translates it.
    fn nr(&self) -> u64;

    /// Argument `i`, zero based, from the register the architecture's ABI
    /// passes it in. Every Linux architecture passes six.
    fn arg(&self, i: u32) -> u64;

    /// Write what the call returns — negative for an errno.
    fn set_ret(&self, value: i64);

    /// Point the guest at a stack.
    fn set_sp(&self, sp: u64);

    /// Set the thread pointer, which is what `clone`'s `tls` argument means
    /// and what a libc reads thread-local storage through.
    fn set_tls(&self, tls: u64);

    /// Where the guest will resume.
    fn pc(&self) -> u64;

    /// What a `FAULT` exit with no access behind it was, when the
    /// architecture can say more than *"an instruction this core does not
    /// implement"*: a trap the unprivileged state asked for, a breakpoint.
    /// `None` for an encoding the core declined.
    fn refusal(&self, _exit: &rsemu_core::exec::Exit) -> Option<String> {
        None
    }

    /// A second thread of the same process: this thread's registers exactly,
    /// on a new stack, with **zero** where the call's result goes.
    ///
    /// That zero is the whole of how a child of `clone` tells itself apart
    /// from its parent — every libc's `__clone` branches on it — and it is the
    /// same fact on both architectures, which is why it is stated here and not
    /// in either implementation.
    fn spawn(&self, sp: u64) -> Arc<dyn Thread>;
}

/// The encodings the synthetic guests below are assembled from.
///
/// A struct of function pointers rather than a trait, because this is a
/// handful-of-instructions assembler and a trait would be more ceremony than
/// code. Registers are named by **role** — `0..6` are the syscall's arguments
/// — so one program text assembles for every architecture and the ABI's
/// register mapping is the only thing that differs.
///
/// Every encoder returns **bytes**, in the order they sit in memory. That is
/// the only shape that fits every instruction set rsemu has a Linux-capable
/// core for: RISC-V and AArch64 are fixed 32-bit words, but x86 is one to
/// fifteen bytes, Thumb and SH-4 are 16-bit halfwords (Thumb-2 mixes in 32),
/// m68k is a stream of big-endian 16-bit words, and Xtensa is 16 or 24 bits.
/// An encoder knows its own byte order; nothing outside it does.
///
/// The one rule a variable-length encoder must keep is [`li`](Asm::li)'s: its
/// length may depend on the register but **not on the value**, because
/// [`assemble`] lays the code out once to learn where it ends and once more
/// with the addresses that layout produced.
#[derive(Debug, Clone, Copy)]
struct Asm {
    /// Load a register-width constant into a role register, in a number of
    /// bytes that does not depend on the constant, so an address *inside* the
    /// code can be computed before the code exists.
    li: fn(role: u32, value: u64) -> Vec<u8>,
    /// Load the register-width word at `[base]` into role register `dst` —
    /// eight bytes on a 64-bit architecture, four on a 32-bit one.
    ld: fn(dst: u32, base: u32) -> Vec<u8>,
    /// Store role register `src` to `[base]`, the same width.
    st: fn(src: u32, base: u32) -> Vec<u8>,
    /// A load-reserved / store-conditional pair, where the architecture has
    /// one. `None` where it does not, and **not faked**: x86's `LOCK CMPXCHG`
    /// compares a *value* where a reservation watches an *address*, so a
    /// store of the same value in between is invisible to one and fatal to
    /// the other. A test about reservations runs on the architectures that
    /// have them and says which it skipped.
    reservation: Option<Reservation>,
    /// Do nothing. What a program that needs to take up time is made of.
    nop: &'static [u8],
    /// Send role register `r` out to the floating-point unit and back, leaving
    /// the same integer in it.
    ///
    /// Two instructions that are arithmetically a no-op and architecturally
    /// the whole question: **is the floating-point unit on?** Every
    /// architecture here resets it to trap or to absent — `mstatus.FS`,
    /// `CPACR_EL1.FPEN`, x86's `CR0.EM` and `CR4.OSFXSR` — and leaves turning
    /// it on to the kernel, so a level-3 consumer that forgets takes an
    /// illegal instruction the first time a guest saves a callee-saved FP
    /// register — which is what a third-party C program does about six
    /// syscalls in, and none of the guests in this repository ever did.
    fpu: fn(r: u32) -> Vec<u8>,
    /// Jump to the address in role register `to`, and do not come back.
    ///
    /// Here because a program interpreter is the only thing in a level-3 run
    /// that has to transfer control to a *second* program. `jalr x0, 0(rs)`,
    /// `br xn`, `jmp r64`.
    jr: fn(to: u32) -> Vec<u8>,
    /// The environment call.
    syscall: &'static [u8],
}

/// [`Asm::reservation`]: the two halves of a load-reserved /
/// store-conditional pair.
#[derive(Debug, Clone, Copy)]
struct Reservation {
    /// Reserve `[base]` and load it into `dst` — `lr.d`, `ldxr`.
    lr: fn(dst: u32, base: u32) -> Vec<u8>,
    /// Store `src` to `[base]` **if the reservation still holds**, reporting
    /// in `status`: zero means it stored, on every architecture that has one.
    sc: fn(status: u32, src: u32, base: u32) -> Vec<u8>,
}

/// Fixed 32-bit instruction words, little-endian, as RISC-V and AArch64 lay
/// them out in memory.
#[cfg(any(feature = "cpu-riscv", feature = "cpu-arm-a64"))]
fn le32(code: &[u32]) -> Vec<u8> {
    code.iter().flat_map(|w| w.to_le_bytes()).collect()
}

impl Asm {
    /// The role of the register carrying the syscall number.
    const NR: u32 = 6;
    /// The role of a register a synthetic guest may scribble in.
    const TMP: u32 = 7;
}

/// What an architecture contributes to a level-3 run.
///
/// The whole list, for whoever adds the next one: the ELF identity its
/// processes have ([`Elf`]), what it tells a guest about itself (`hwcap`,
/// `uname`), how its system calls differ from `asm-generic`'s ([`Abi`]), a
/// function that builds a core in the state a Linux kernel leaves a process
/// in (`start`, returning a [`Thread`]), and the encodings the synthetic
/// guests are assembled from ([`Asm`]).
#[derive(Debug, Clone, Copy)]
struct Arch {
    /// What this is called in a test name and a diagnostic.
    name: &'static str,
    /// The class, byte order and `e_machine` of this architecture's images.
    elf: Elf,
    /// `AT_HWCAP`. Claimed honestly: a guest reading it is asking what this
    /// core has, and a bit set here that the core does not implement is a
    /// promise the first instruction breaks.
    hwcap: u64,
    /// `utsname.machine`.
    uname: &'static str,
    /// The suffix `scripts/fetch-testdata.sh usermode-guests` puts on a guest
    /// built for this architecture.
    ///
    /// Only a `std` build can read a built guest off a disk, and these two
    /// fields are facts *about* one, so they are gated with the tests that use
    /// them rather than sitting unread in a `no_std` build — which the
    /// per-feature sweep is entitled to complain about, and did.
    #[cfg(feature = "std")]
    suffix: &'static str,
    /// The first thread of a process: a core over `mem`, at `entry`, with
    /// `sp`, in whatever state that architecture calls unprivileged.
    start: fn(mem: &Arc<UserMemory>, entry: u64, sp: u64) -> Arc<dyn Thread>,
    /// The instructions the synthetic guests are made of.
    asm: Asm,
    /// How this architecture's system calls are numbered and laid out.
    abi: Abi,
}

impl Arch {
    /// Ask for `asm-generic` system call `nr` with whatever is already in the
    /// argument registers: the architecture's number for it into its
    /// register, then the call instruction.
    fn sys(&self, nr: u64) -> Vec<u8> {
        let mut c = (self.asm.li)(Asm::NR, (self.abi.native)(nr));
        c.extend_from_slice(self.asm.syscall);
        c
    }
}

/// How an architecture's Linux system-call interface differs from
/// `asm-generic`'s, which is the one the syscall table below is written in.
///
/// For RISC-V and AArch64 it does not: they *are* `asm-generic`
/// ([`Abi::ASM_GENERIC`]). Every architecture older than 2012 has a table of
/// its own, a few calls `asm-generic` dropped (`open`, `stat`, `poll`, …), a
/// few argument orders of its own (`clone`'s, most famously), and its own
/// `struct stat`. That is what this translates — at the edge, once per call,
/// so the table itself never learns which architecture asked.
#[derive(Debug, Clone, Copy)]
struct Abi {
    /// The architecture's number for `asm-generic` call `nr` — what a
    /// synthetic guest loads before its call instruction.
    native: fn(nr: u64) -> u64,
    /// A call as the guest made it — the architecture's number and its six
    /// argument registers — as the `asm-generic` call that means the same.
    ///
    /// A number with no `asm-generic` meaning comes back as
    /// [`nr::NATIVE`]` | nr`, so it can neither alias a generic number nor be
    /// mistaken for one in a trace; the table matches the architecture's own
    /// calls ([`nr::X86_64_ARCH_PRCTL`]) in that form.
    generic: fn(nr: u64, args: [u64; 6]) -> (u64, [u64; 6]),
    /// `struct stat`, as this architecture lays it out, for a file of `mode`
    /// and `size` with inode `ino`.
    stat: fn(mode: u32, size: u64, ino: u64) -> Vec<u8>,
    /// `sizeof(struct sigaction)` as the kernel reads and writes it.
    sigaction: usize,
}

impl Abi {
    /// `asm-generic` itself: RISC-V, AArch64, and every architecture added
    /// since — LoongArch, ARC, C-SKY, Nios II, OpenRISC.
    ///
    /// Compiled with the architectures that use it, as are [`stat_bytes`] and
    /// [`K_SIGACTION`] — an x86-only build has no use for any of the three,
    /// and the per-feature sweep says so. An `asm-generic` architecture added
    /// later joins this `cfg`.
    #[cfg(any(feature = "cpu-riscv", feature = "cpu-arm-a64"))]
    const ASM_GENERIC: Abi = Abi {
        native: |nr| nr,
        generic: |nr, args| (nr, args),
        stat: stat_bytes,
        sigaction: K_SIGACTION,
    };
}

/// Every architecture this build can run a level-3 guest on.
///
/// A build with one CPU feature enabled runs one of them and every test below
/// still runs, which is the per-feature sweep's requirement and also the
/// honest shape: an architecture is a feature.
const ARCHES: &[&Arch] = &[
    #[cfg(feature = "cpu-riscv")]
    &riscv::ARCH,
    #[cfg(feature = "cpu-arm-a64")]
    &a64::ARCH,
    #[cfg(feature = "cpu-x86")]
    &x86_64::ARCH,
];

/// `EM_RISCV`.
///
/// Named rather than spelled inline because two things need to agree on it:
/// the ELF loader's machine check, and the one place the syscall table is not
/// architecture-neutral — see [`nr::RISCV_HWPROBE`].
const EM_RISCV: u16 = 243;

/// RISC-V: `a7` carries the number, `a0`..`a5` the arguments, `a0` the result,
/// and `tp` is the thread pointer. Volume I's register-usage table plus the
/// `asm-generic` convention every architecture added since 2012 shares.
#[cfg(feature = "cpu-riscv")]
mod riscv {
    use alloc::sync::Arc;
    use alloc::vec::Vec;

    use rsemu_core::exec::{ExitMask, ExitingCore};
    use rsemu_core::space::AddressSpace;
    use rsemu_cpu_riscv::csr::{Priv, status};
    use rsemu_cpu_riscv::{Config, Hart};

    use super::{Abi, Arch, Asm, Class, Elf, Endian, Reservation, Thread, UserMemory, le32};

    /// The hardware register a role maps onto: `a0`..`a5` are `x10`..`x15`,
    /// the number is in `a7` (`x17`), and a synthetic guest's scratch is `t0`.
    const fn reg(role: u32) -> u32 {
        match role {
            Asm::NR => 17,
            Asm::TMP => 5,
            n => 10 + n,
        }
    }

    /// The `AT_HWCAP` bitmap for an RV64GC hart: one bit per single-letter
    /// extension, bit 0 being `A`, as `Documentation/arch/riscv/hwprobe.rst`
    /// describes `ELF_HWCAP`.
    const HWCAP: u64 = (1 << 0)   // A
        | (1 << 2)                 // C
        | (1 << 3)                 // D
        | (1 << 5)                 // F
        | (1 << 8)                 // I
        | (1 << 12); // M

    /// `addi rd, rs1, imm` — I-type, and with `rs1 = x0` the `li` a
    /// hand-assembled program is mostly made of.
    const fn addi(rd: u32, rs1: u32, imm: i32) -> u32 {
        ((imm as u32) << 20) | (rs1 << 15) | (rd << 7) | 0b001_0011
    }

    /// `lui rd, imm20` — U-type.
    const fn lui(rd: u32, imm20: u32) -> u32 {
        (imm20 << 12) | (rd << 7) | 0b011_0111
    }

    /// `ecall`.
    const ECALL: [u8; 4] = 0x0000_0073u32.to_le_bytes();

    /// The `lui`/`addi` pair a `li` expands to. The `addi` immediate is sign
    /// extended, so the upper half is pre-compensated when the lower half's
    /// top bit is set — a fact about the encoding, not a trick.
    fn li(role: u32, value: u64) -> Vec<u8> {
        let rd = reg(role);
        let lo = (value & 0xfff) as i32;
        let lo = if lo & 0x800 != 0 { lo - 0x1000 } else { lo };
        let hi = ((value as i64 - i64::from(lo)) >> 12) as u32 & 0xf_ffff;
        le32(&[lui(rd, hi), addi(rd, rd, lo)])
    }

    /// `ld rd, 0(rs1)` — I-type, opcode `0000011`, funct3 `011`.
    fn ld(dst: u32, base: u32) -> Vec<u8> {
        le32(&[(reg(base) << 15) | (0b011 << 12) | (reg(dst) << 7) | 0b000_0011])
    }

    /// `sd rs2, 0(rs1)` — S-type, opcode `0100011`, funct3 `011`. The
    /// immediate is zero, so both of its split halves are.
    fn st(src: u32, base: u32) -> Vec<u8> {
        le32(&[(reg(src) << 20) | (reg(base) << 15) | (0b011 << 12) | 0b010_0011])
    }

    /// `lr.d rd, (rs1)` — the A extension's R-type `AMO` format, funct5
    /// `00010`, with `aq` and `rl` clear. Volume I, "Load-Reserved/Store
    /// Conditional Instructions".
    fn lr(dst: u32, base: u32) -> Vec<u8> {
        le32(&[(0b00010 << 27) | (reg(base) << 15) | (0b011 << 12) | (reg(dst) << 7) | 0b010_1111])
    }

    /// `sc.d rd, rs2, (rs1)` — funct5 `00011`. `rd` is zero if the store
    /// happened and non-zero if the reservation had been broken.
    fn sc(status: u32, src: u32, base: u32) -> Vec<u8> {
        le32(&[(0b00011 << 27)
            | (reg(src) << 20)
            | (reg(base) << 15)
            | (0b011 << 12)
            | (reg(status) << 7)
            | 0b010_1111])
    }

    /// `jalr x0, 0(rs1)` — I-type, opcode `1100111`, and with `rd = x0` the
    /// return address is discarded, which is what makes it a plain jump.
    fn jr(to: u32) -> Vec<u8> {
        le32(&[(reg(to) << 15) | 0b110_0111])
    }

    /// `nop`, which is `addi x0, x0, 0`.
    const NOP: [u8; 4] = 0x0000_0013u32.to_le_bytes();

    /// `fcvt.d.l f0, rs1` then `fcvt.l.d rd, f0`, both rounding to zero — an
    /// integer out through the D extension and back unchanged.
    ///
    /// Volume I, "Single-Precision Floating-Point Conversion and Move
    /// Instructions" and its double-precision counterpart: funct7 `1101001`
    /// is `FCVT.D.*` and `1100001` is `FCVT.*.D`, with `rs2 = 00010`
    /// selecting the signed 64-bit integer form.
    fn fpu(role: u32) -> Vec<u8> {
        let r = reg(role);
        le32(&[
            (0b110_1001 << 25) | (0b00010 << 20) | (r << 15) | 0b101_0011,
            (0b110_0001 << 25) | (0b00010 << 20) | (0b001 << 12) | (r << 7) | 0b101_0011,
        ])
    }

    /// One RISC-V guest thread: a hart, and the map it shares with its
    /// siblings.
    #[derive(Debug)]
    struct Rv {
        hart: Arc<Hart>,
        space: Arc<AddressSpace>,
    }

    /// The `mstatus.FS` value meaning *"the unit is on and its registers are
    /// in their initial state"*.
    ///
    /// `csr::status` names `FS_OFF` and `FS_DIRTY` because those are the two a
    /// core's own logic needs; Initial is the one a *kernel* writes, and it is
    /// spelled here because writing it is this consumer's job.
    const FS_INITIAL: u64 = 1;

    /// A hart in the state a level-3 guest runs in: unprivileged, over
    /// `space`, with `ecall` and a fault leaving the core instead of
    /// vectoring, and with the floating-point unit **on**.
    ///
    /// That last one is the exact counterpart of AArch64's
    /// `CPACR_EL1.FPEN = 0b11` below, and it is here for the same reason: the
    /// architecture resets `mstatus.FS` to Off, Volume II makes *every* FP
    /// instruction — including `fsd`, which touches no arithmetic — illegal
    /// while it is, and level 3 has no guest kernel to take that trap and turn
    /// it on lazily the way Linux does. A real program found it: `musl`'s
    /// `hello` and `threads` never execute an FP instruction, and the first
    /// third-party guest that saved `fs0` across a call took an illegal
    /// instruction six syscalls in.
    fn hart(space: &Arc<AddressSpace>) -> Arc<Hart> {
        let hart = Arc::new(Hart::new(Config {
            pmp_count: 0,
            ..Config::rv64gc()
        }));
        hart.attach_space(Arc::clone(space));
        let mut csrs = hart.csrs();
        csrs.priv_mode = Priv::User;
        csrs.mstatus = (csrs.mstatus & !status::FS) | (FS_INITIAL << status::FS_SHIFT);
        hart.set_csrs(csrs);
        hart.set_exit_mask(ExitMask::USER);
        hart
    }

    impl Thread for Rv {
        fn core(&self) -> Arc<dyn ExitingCore> {
            Arc::clone(&self.hart) as Arc<dyn ExitingCore>
        }

        fn nr(&self) -> u64 {
            self.hart.x(17)
        }

        fn arg(&self, i: u32) -> u64 {
            self.hart.x(10 + i)
        }

        fn set_ret(&self, value: i64) {
            self.hart.set_x(10, value as u64);
        }

        fn set_sp(&self, sp: u64) {
            self.hart.set_x(2, sp);
        }

        fn set_tls(&self, tls: u64) {
            self.hart.set_x(4, tls);
        }

        fn pc(&self) -> u64 {
            self.hart.pc()
        }

        fn spawn(&self, sp: u64) -> Arc<dyn Thread> {
            let child = hart(&self.space);
            // `x0` is hardwired zero, so the copy starts at one.
            for i in 1..32 {
                child.set_x(i, self.hart.x(i));
            }
            for i in 0..32 {
                child.set_f(i, self.hart.f(i));
            }
            child.set_csrs(self.hart.csrs());
            child.set_pc(self.hart.pc());
            child.set_x(2, sp);
            child.set_x(10, 0);
            Arc::new(Rv {
                hart: child,
                space: Arc::clone(&self.space),
            })
        }
    }

    fn start(mem: &Arc<UserMemory>, entry: u64, sp: u64) -> Arc<dyn Thread> {
        let space = Arc::clone(mem.space());
        let hart = hart(&space);
        hart.set_pc(entry);
        hart.set_x(2, sp);
        Arc::new(Rv { hart, space })
    }

    pub(super) const ARCH: Arch = Arch {
        name: "riscv64",
        elf: Elf {
            class: Class::Elf64,
            data: Endian::Little,
            machine: super::EM_RISCV,
        },
        hwcap: HWCAP,
        uname: "riscv64",
        #[cfg(feature = "std")]
        suffix: "riscv64",
        start,
        asm: Asm {
            li,
            ld,
            st,
            reservation: Some(Reservation { lr, sc }),
            nop: &NOP,
            fpu,
            jr,
            syscall: &ECALL,
        },
        abi: Abi::ASM_GENERIC,
    };
}

/// AArch64: `x8` carries the number, `x0`..`x5` the arguments, `x0` the
/// result, and `TPIDR_EL0` is the thread pointer. The AArch64 psABI plus the
/// same `asm-generic` convention — which is the point: two architectures, one
/// syscall table, and the only difference is five register numbers.
#[cfg(feature = "cpu-arm-a64")]
mod a64 {
    use alloc::string::String;
    use alloc::sync::Arc;
    use alloc::vec::Vec;

    use rsemu_core::exec::{Access, Exit, ExitMask, ExitingCore};
    use rsemu_core::space::AddressSpace;
    use rsemu_cpu_arm::a64::sysreg::{El, cntkctl, ec, sctlr};
    use rsemu_cpu_arm::a64::{Config, Cpu};

    use super::{Abi, Arch, Asm, Class, Elf, Endian, Reservation, Thread, UserMemory, le32};

    /// The hardware register a role maps onto. The arguments already *are*
    /// `x0`..`x5`; the number is `x8` and a synthetic guest's scratch is `x9`.
    const fn reg(role: u32) -> u32 {
        match role {
            Asm::NR => 8,
            Asm::TMP => 9,
            n => n,
        }
    }

    /// `AT_HWCAP`: `HWCAP_FP` and `HWCAP_ASIMD`, which is exactly what
    /// [`Config::cortex_a53`] implements.
    ///
    /// **`HWCAP_ATOMICS` is deliberately absent**, and that is not a detail:
    /// compiler-rt's out-of-line atomics read this bit to decide between
    /// `FEAT_LSE`'s `casal` and an `ldaxr`/`stlxr` loop, and a part without
    /// `FEAT_LSE` that claimed the bit would take an `UNDEFINED` on the first
    /// atomic a threaded guest executes.
    const HWCAP: u64 = (1 << 0) | (1 << 1);

    /// `HWCAP_ATOMICS`, bit 8 of the same bitmap: this part implements
    /// `FEAT_LSE`.
    ///
    /// Set only for [`ARCH_LSE`], whose core is a [`Config::neoverse_n1`].
    /// Under-claiming a feature is always safe — the guest takes the older
    /// path — and over-claiming is the failure the comment on [`HWCAP`]
    /// describes, so the bit travels with the `Config` that earns it and not
    /// with the architecture.
    #[cfg(feature = "std")]
    const HWCAP_ATOMICS: u64 = 1 << 8;

    /// `svc #0`.
    const SVC: [u8; 4] = 0xd400_0001u32.to_le_bytes();

    /// A 64-bit constant, as `movz` plus three `movk` — always four
    /// instructions, whatever the constant, which is what lets a synthetic
    /// guest compute an address inside its own code.
    fn li(role: u32, value: u64) -> Vec<u8> {
        let rd = reg(role);
        let words: Vec<u32> = (0..4u32)
            .map(|hw| {
                let imm = ((value >> (hw * 16)) & 0xffff) as u32;
                // `movz` for the first halfword (it zeroes the rest), `movk`
                // for the others (they keep it).
                let op = if hw == 0 { 0xd280_0000 } else { 0xf280_0000 };
                op | (hw << 21) | (imm << 5) | rd
            })
            .collect();
        le32(&words)
    }

    /// `ldr xt, [xn]` — the unsigned-offset form with a zero offset.
    fn ld(dst: u32, base: u32) -> Vec<u8> {
        le32(&[0xf940_0000 | (reg(base) << 5) | reg(dst)])
    }

    /// `str xt, [xn]`, likewise.
    fn st(src: u32, base: u32) -> Vec<u8> {
        le32(&[0xf900_0000 | (reg(base) << 5) | reg(src)])
    }

    /// `ldxr xt, [xn]` — DDI 0487's Load/store exclusive, size `11`, `Rs` and
    /// `Rt2` both `0b11111` because this is the non-pair, non-acquire form.
    fn lr(dst: u32, base: u32) -> Vec<u8> {
        le32(&[0xc85f_7c00 | (reg(base) << 5) | reg(dst)])
    }

    /// `stxr ws, xt, [xn]` — the same encoding with `L` clear and `Rs` naming
    /// the 32-bit register the result lands in: zero if it stored.
    fn sc(status: u32, src: u32, base: u32) -> Vec<u8> {
        le32(&[0xc800_7c00 | (reg(status) << 16) | (reg(base) << 5) | reg(src)])
    }

    /// `br xn` — DDI 0487's unconditional branch to register.
    fn jr(to: u32) -> Vec<u8> {
        le32(&[0xd61f_0000 | (reg(to) << 5)])
    }

    /// `nop`.
    const NOP: [u8; 4] = 0xd503_201fu32.to_le_bytes();

    /// `scvtf d0, xn` then `fcvtzs xn, d0` — DDI 0487's "Conversion between
    /// floating-point and integer" scalar forms, `type = 01` (double) with
    /// `rmode`/`opcode` `00`/`010` and `11`/`000`.
    ///
    /// The *scalar* encodings, deliberately: the Advanced SIMD ones that do
    /// the same arithmetic are a different group and one of them is what a
    /// real Lua stopped on.
    fn fpu(role: u32) -> Vec<u8> {
        let r = reg(role);
        le32(&[0x9e62_0000 | (r << 5), 0x9e78_0000 | r])
    }

    /// One AArch64 guest thread.
    #[derive(Debug)]
    struct A64 {
        cpu: Arc<Cpu>,
        space: Arc<AddressSpace>,
        /// The part every thread of this process is. Carried rather than
        /// re-derived because [`Thread::spawn`] builds a *second* core, and a
        /// process whose threads were different parts is not a thing a machine
        /// can be.
        config: Config,
    }

    /// A core in the state a level-3 guest runs in.
    ///
    /// Three decisions, each of which a Linux kernel makes for a process it is
    /// about to enter:
    ///
    /// * **EL0**, because that is what unprivileged means here. It is also
    ///   what makes `SP` mean `SP_EL0` without a `PSTATE.SP` to get wrong.
    /// * **`CPACR_EL1.FPEN = 0b11`**, because the architecture resets it to
    ///   "trap", and a kernel that did not clear it would take an `UNDEFINED`
    ///   on the first `stp q0, q1` in a `memcpy`. Level 3 has no kernel to
    ///   take that trap, so the state is established up front.
    /// * **`SCTLR_EL1.M = 0`**: no MMU, so the map [`UserMemory`] builds is
    ///   the address space the guest sees. Level 3's whole memory model is
    ///   "there is no page table", and turning the MMU on would need one.
    ///
    /// * **[`USER_SCTLR`]** for the rest of `SCTLR_EL1`: the instructions and
    ///   registers the architecture leaves to EL1 to hand to EL0, handed over.
    /// * **[`USER_CNTKCTL`]** for `CNTKCTL_EL1`, and a counter rate on the
    ///   part ([`COUNTER_HZ`]): the virtual counter and its frequency, which
    ///   is the clock a process reads without making a system call.
    ///
    /// The *part* is a parameter because a level-3 process is entitled to be
    /// run on more than one: [`ARCH`] is a [`Config::cortex_a53`] and
    /// [`ARCH_LSE`] a [`Config::neoverse_n1`], and the pair is what turns
    /// `AT_HWCAP` from a number a test asserts into a number a guest acts on.
    fn cpu(space: &Arc<AddressSpace>, config: Config) -> Arc<Cpu> {
        let cpu = Arc::new(Cpu::new(config.with_counter(COUNTER_HZ, COUNTER_DIV)));
        cpu.attach_space(Arc::clone(space));
        let mut regs = cpu.sysregs();
        regs.el = El::El0;
        regs.cpacr = 0b11 << 20;
        regs.sctlr = USER_SCTLR;
        regs.cntkctl = USER_CNTKCTL;
        regs.daif = 0;
        cpu.set_sysregs(regs);
        cpu.set_exit_mask(ExitMask::USER);
        cpu
    }

    /// `SCTLR_EL1` as a process finds it: the EL0 enables a Linux process
    /// relies on set, everything else clear.
    ///
    /// DDI 0487 D1 "EL1 configurable controls" and the `SCTLR_EL1` register
    /// description give EL1 a handful of bits that decide what EL0 may do
    /// without trapping. A reset core has them clear, which is right for a
    /// kernel that has not started yet and wrong for a process: level 3 has
    /// no EL1 to take the trap and emulate the access, so each one would be
    /// a fault the host has to answer. The three a process depends on:
    ///
    /// * **`DZE`** (bit 14): `DC ZVA` executes at EL0, and `DCZID_EL0.DZP`
    ///   reads as zero there. A C library reads `DCZID_EL0` once and, finding
    ///   `DZP` clear, zeroes large blocks in `memset` with `DC ZVA`; told
    ///   `DZP = 1` it falls back to stores, so the bit decides which code a
    ///   guest runs rather than whether it runs.
    /// * **`UCT`** (bit 15): `MRS CTR_EL0` reads at EL0. It is how anything
    ///   that writes code — a JIT, a dynamic loader's `__clear_cache` — finds
    ///   the cache line size to step by.
    /// * **`UCI`** (bit 26): `DC CVAU`, `DC CVAC`, `DC CIVAC` and `IC IVAU`
    ///   execute at EL0, which is what that code then does with the line
    ///   size.
    ///
    /// And one that is not an enable but is part of what a process finds:
    ///
    /// * **`SA0`** (bit 4): a load or store whose base register is a stack
    ///   pointer that is not 16-byte aligned is an SP alignment fault at EL0
    ///   (`CheckSPAlignment()`), which a Linux process sees as `SIGBUS`. The
    ///   procedure call standard keeps `SP` aligned, so a correct guest
    ///   never notices, and one that would crash on hardware crashes here.
    ///
    /// What stays clear, each for a reason:
    ///
    /// * `M` (bit 0): no MMU, as [`cpu`] says.
    /// * `A` (bit 1): an unaligned load or store is not a fault. AArch64
    ///   Linux user code is compiled assuming so.
    /// * `E0E` (bit 24): EL0 data is little-endian, as [`ELF`] says.
    /// * `UMA` (bit 9): `MSR DAIF` at EL0 traps. A process does not get to
    ///   mask interrupts.
    /// * `nTWI` (bit 16): a `WFI` at EL0 that would wait is trapped rather
    ///   than parking a thread on an interrupt level 3 has no device to
    ///   raise. The trap is a `FAULT` exit at the instruction, exception
    ///   class 0x01, and [`answer`] says what a consumer does with it.
    /// * `EnIA`, `EnIB`, `EnDA`, `EnDB`: pointer authentication is off, and
    ///   [`HWCAP`] does not advertise it. The `HINT`-space forms a compiler
    ///   emits unconditionally are `NOP`s then.
    const USER_SCTLR: u64 = sctlr::DZE | sctlr::UCT | sctlr::UCI | sctlr::SA0;

    /// `CNTKCTL_EL1` as a process finds it: the virtual counter open to EL0,
    /// and with it the counter frequency.
    ///
    /// DDI 0487 D11.2 "The AArch64 view of the Generic Timer" and the
    /// `CNTKCTL_EL1` register description: an EL0 read of `CNTVCT_EL0` is
    /// trapped to EL1 unless `EL0VCTEN` (bit 1) is set, one of `CNTPCT_EL0`
    /// unless `EL0PCTEN` (bit 0) is, and one of `CNTFRQ_EL0` only when
    /// **both** are clear. The register resets to zero, so a core nobody
    /// configured traps all three with exception class 0x18 — and a C
    /// library's `clock_gettime`, which on AArch64 Linux is a vDSO routine
    /// that reads `CNTVCT_EL0` and scales it, would be a fault on its first
    /// call. Level 3 has no vDSO of its own, but a statically linked program
    /// that times itself with `mrs x0, cntvct_el0` is ordinary.
    ///
    /// * **`EL0VCTEN` set**: `MRS CNTVCT_EL0` and `MRS CNTFRQ_EL0` read at
    ///   EL0. This is the pair a Linux process has.
    /// * **`EL0PCTEN` clear**: `MRS CNTPCT_EL0` stays trapped. The virtual
    ///   counter is the one an operating system hands to processes — it is
    ///   the physical one less an offset a hypervisor owns, so it is the
    ///   count that stays meaningful under virtualisation — and Linux does
    ///   not open the physical counter beside it. A guest that reads it
    ///   anyway gets the same `FAULT` exit, which [`answer`] calls `SIGILL`.
    /// * **`EL0VTEN` and `EL0PTEN` clear**: the timer *control* registers
    ///   (`CNTV_CTL_EL0`, `CNTV_CVAL_EL0`, …) are the kernel's. A process
    ///   that could program a timer would be raising an interrupt level 3
    ///   has nobody to take.
    const USER_CNTKCTL: u64 = cntkctl::EL0VCTEN;

    /// What `CNTFRQ_EL0` reads: the rate of the [`GuestClock`](crate::GuestClock)
    /// a level-3 run keeps, one count per tick.
    ///
    /// The count itself is **not** a host clock. It is the core's own tick
    /// counter — one tick per bus access — divided by [`COUNTER_DIV`], so
    /// `CNTVCT_EL0` is a function of what the thread has executed and a
    /// replayed run reads the same numbers. Nothing is journalled, for the
    /// reason [`clock`](crate::clock) gives: there is nothing
    /// non-deterministic left to record.
    ///
    /// Two limits a consumer should know, both the core's:
    ///
    /// * `CNTFRQ_EL0` is a 32-bit field, so the reported rate is below
    ///   4.3 GHz; [`DEFAULT_HZ`](crate::DEFAULT_HZ) fits.
    /// * The count is **per core**, and a level-3 thread is a core
    ///   ([`Thread::spawn`]). A second thread's counter starts at zero and
    ///   advances only while that thread runs, so `CNTVCT_EL0` is monotonic
    ///   within a thread and is not one clock across threads, nor the
    ///   process-wide [`GuestClock`](crate::GuestClock). The A64 core has no
    ///   counterpart yet of the x86 core's `attach_tsc`, which is what would
    ///   close that; `gettime` through the syscall is the coherent clock
    ///   until it does.
    const COUNTER_HZ: u64 = crate::DEFAULT_HZ;

    /// Core ticks per count: one, so the counter and a single-threaded
    /// process's [`GuestClock`](crate::GuestClock) are the same number.
    const COUNTER_DIV: u64 = 1;

    /// What a consumer does with a `FAULT` exit that is not a memory fault.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Answer {
        /// `SIGILL`: an instruction the process may not execute.
        Ill,
        /// `SIGTRAP`: a breakpoint instruction nobody was debugging.
        Trap,
        /// `SIGBUS`: a misaligned stack pointer or program counter.
        Bus,
        /// `SIGSEGV`: an access the map refused. The host may instead map
        /// the page and restart the instruction; that is its policy.
        Segv,
        /// Not a signal: resume at the next instruction.
        StepOver,
    }

    impl Answer {
        /// The name a diagnostic prints.
        const fn name(self) -> &'static str {
            match self {
                Answer::Ill => "SIGILL",
                Answer::Trap => "SIGTRAP",
                Answer::Bus => "SIGBUS",
                Answer::Segv => "SIGSEGV",
                Answer::StepOver => "no signal",
            }
        }
    }

    /// Classify a `FAULT` exit the way a kernel classifies the exception it
    /// stands for.
    ///
    /// The exit's detail is `ESR_EL1` without the `IL` bit: the exception
    /// class in bits 31:26 and the syndrome below it (DDI 0487 D13.2.37,
    /// `ESR_EL1`). The core hands a consumer that takes faults **every**
    /// synchronous exception EL0 can raise, because there is no EL1 here for
    /// one to vector into, and `exit.pc` is the instruction that raised it —
    /// so a handler that emulates can read the encoding there and resume at
    /// `exit.pc + 4`.
    ///
    /// * **0x00**, unknown reason: an encoding the part does not implement.
    ///   `SIGILL`.
    /// * **0x01**, a trapped `WFI`: `SCTLR_EL1.nTWI` is clear
    ///   ([`USER_SCTLR`]). The instruction is a hint that the processor may
    ///   idle until an interrupt, and the architecture lets it complete at
    ///   any time, so stepping over it is always a correct emulation; a
    ///   scheduler-aware host yields the thread first. A stricter host is
    ///   free to say `SIGILL` instead — that is why this is a table in the
    ///   consumer and not a decision in the core.
    /// * **0x18**, a trapped `MRS`, `MSR` or system instruction: something
    ///   [`USER_SCTLR`] or [`USER_CNTKCTL`] did not open. The syndrome names
    ///   the register and the destination, which is what a kernel that
    ///   emulates the read needs; one that does not sends `SIGILL`.
    /// * **0x22** and **0x26**, a misaligned PC or SP: `SIGBUS`.
    /// * **0x3c**, `BRK`: `SIGTRAP`, with the 16-bit immediate in the
    ///   syndrome. A mask that names `BREAKPOINT` gets that exit instead.
    /// * **0x20**/**0x21**/**0x24**/**0x25**, the aborts: `SIGSEGV`, unless
    ///   the host resolves the fault.
    fn answer(exit: &Exit) -> Answer {
        match exit.detail >> 26 {
            ec::WF => Answer::StepOver,
            ec::BRK64 => Answer::Trap,
            ec::PC_ALIGN | ec::SP_ALIGN => Answer::Bus,
            ec::IABT_LOWER | ec::IABT_SAME | ec::DABT_LOWER | ec::DABT_SAME => Answer::Segv,
            // `UNKNOWN`, `SYSREG`, a failed pointer authentication, and any
            // class added later: refusing is the safe reading of an
            // exception nobody here has a handler for.
            _ => Answer::Ill,
        }
    }

    impl Thread for A64 {
        fn core(&self) -> Arc<dyn ExitingCore> {
            Arc::clone(&self.cpu) as Arc<dyn ExitingCore>
        }

        fn nr(&self) -> u64 {
            self.cpu.x(8)
        }

        fn arg(&self, i: u32) -> u64 {
            self.cpu.x(i)
        }

        fn set_ret(&self, value: i64) {
            self.cpu.set_x(0, value as u64);
        }

        fn set_sp(&self, sp: u64) {
            self.cpu.set_sp(sp);
        }

        fn set_tls(&self, tls: u64) {
            let mut regs = self.cpu.sysregs();
            regs.tpidr_el0 = tls;
            self.cpu.set_sysregs(regs);
        }

        fn pc(&self) -> u64 {
            self.cpu.pc()
        }

        fn refusal(&self, exit: &Exit) -> Option<String> {
            let class = exit.detail >> 26;
            // An unknown-reason exception is an encoding the part lacks, and
            // the generic report already prints the encoding.
            if exit.access != Access::None || class == ec::UNKNOWN {
                return None;
            }
            Some(alloc::format!(
                "raised exception class {class:#x} (syndrome {:#x}), which a kernel answers with {}",
                exit.detail & ((1 << 25) - 1),
                answer(exit).name()
            ))
        }

        fn spawn(&self, sp: u64) -> Arc<dyn Thread> {
            let child = cpu(&self.space, self.config);
            // `x31` is the zero register or the stack pointer depending on the
            // instruction, and is not part of the general file.
            for i in 0..31 {
                child.set_x(i, self.cpu.x(i));
            }
            for i in 0..32 {
                child.set_v(i, self.cpu.v(i));
            }
            // The system registers carry `TPIDR_EL0`, `NZCV`, `FPCR` and
            // `SP_EL0`, so this must happen before the stack is set.
            child.set_sysregs(self.cpu.sysregs());
            child.set_pc(self.cpu.pc());
            child.set_sp(sp);
            child.set_x(0, 0);
            Arc::new(A64 {
                cpu: child,
                space: Arc::clone(&self.space),
                config: self.config,
            })
        }
    }

    /// The first thread of a process, on `config`.
    fn start_on(mem: &Arc<UserMemory>, entry: u64, sp: u64, config: Config) -> Arc<dyn Thread> {
        let space = Arc::clone(mem.space());
        let cpu = cpu(&space, config);
        cpu.set_pc(entry);
        cpu.set_sp(sp);
        Arc::new(A64 { cpu, space, config })
    }

    fn start(mem: &Arc<UserMemory>, entry: u64, sp: u64) -> Arc<dyn Thread> {
        start_on(mem, entry, sp, Config::cortex_a53())
    }

    /// The same, on a part that has `FEAT_LSE`. Only a `std` build can read
    /// the guest that needs one off a disk, so only a `std` build has a use
    /// for the part.
    #[cfg(feature = "std")]
    fn start_lse(mem: &Arc<UserMemory>, entry: u64, sp: u64) -> Arc<dyn Thread> {
        start_on(mem, entry, sp, Config::neoverse_n1())
    }

    /// The instruction encodings every synthetic AArch64 guest is made of.
    /// Base Armv8.0-A, so they assemble the same for either part.
    const ASM: Asm = Asm {
        li,
        ld,
        st,
        reservation: Some(Reservation { lr, sc }),
        nop: &NOP,
        fpu,
        jr,
        syscall: &SVC,
    };

    /// `EM_AARCH64`, a 64-bit little-endian image.
    const ELF: Elf = Elf {
        class: Class::Elf64,
        data: Endian::Little,
        machine: 183,
    };

    pub(super) const ARCH: Arch = Arch {
        name: "aarch64",
        elf: ELF,
        hwcap: HWCAP,
        uname: "aarch64",
        #[cfg(feature = "std")]
        suffix: "aarch64",
        start,
        asm: ASM,
        abi: Abi::ASM_GENERIC,
    };

    /// The same architecture on a part that has `FEAT_LSE`, told so.
    ///
    /// Not in [`ARCHES`](super::ARCHES): it is the *same* architecture and the
    /// *same* guests, so putting it there would double every test above for no
    /// new statement. It is reached by name, by the three tests that are about
    /// the difference.
    ///
    /// `suffix` is `aarch64` for the same reason — a guest built for AArch64
    /// runs on both parts, which is the entire point. Only the guest that is
    /// compiled `-C target-feature=+lse` needs a file of its own, and it gets
    /// one by being a different `name`.
    #[cfg(feature = "std")]
    pub(super) const ARCH_LSE: Arch = Arch {
        name: "aarch64+lse",
        elf: ELF,
        hwcap: HWCAP | HWCAP_ATOMICS,
        uname: "aarch64",
        suffix: "aarch64",
        start: start_lse,
        asm: ASM,
        abi: Abi::ASM_GENERIC,
    };

    /// Where the tests below put their code and their data.
    const TEST_CODE: u64 = 0x0040_0000;
    const TEST_DATA: u64 = 0x1000_0000;

    /// A core as [`cpu`] leaves it, about to run `code` at EL0 over one page
    /// of data filled with `0xa5`.
    fn boot(code: &[u32]) -> (Arc<UserMemory>, Arc<Cpu>) {
        use super::{PAGE_SIZE, Prot};

        let mem = Arc::new(UserMemory::new(48));
        mem.map_at(TEST_CODE, PAGE_SIZE, Prot::RX, "text").unwrap();
        mem.init_bytes(TEST_CODE, &le32(code)).unwrap();
        mem.map_at(TEST_DATA, PAGE_SIZE, Prot::RW, "data").unwrap();
        mem.init_bytes(TEST_DATA, &[0xa5; PAGE_SIZE as usize])
            .unwrap();
        let cpu = cpu(mem.space(), Config::cortex_a53());
        cpu.set_pc(TEST_CODE);
        cpu.set_sp(TEST_DATA + 0x800);
        (mem, cpu)
    }

    /// Run to the first exit.
    fn first_exit(cpu: &Cpu) -> rsemu_core::exec::Exit {
        use rsemu_core::sched::Budget;

        for _ in 0..1_000 {
            if let Some(exit) = cpu.run_to_exit(Budget::of(1_000)).exit {
                return exit;
            }
        }
        panic!("the guest never left the core");
    }

    /// The exception class in a fault's detail: `ESR_EL1.EC`, bits 31:26.
    const fn ec(exit: &rsemu_core::exec::Exit) -> u64 {
        exit.detail >> 26
    }

    /// `mov x9, #0x10000000` then `add x9, x9, #0x148`: an address in the
    /// middle of the 64-byte block at `TEST_DATA + 0x140`.
    const X9_IN_BLOCK: [u32; 2] = [0xd2a2_0009, 0x9105_2129];

    /// `dc zva, x9` — `SYS #3, C7, C4, #1, x9` (DDI 0487 C5.3).
    const DC_ZVA_X9: u32 = 0xd50b_7429;
    /// `mrs x0, dczid_el0` — `op0` 3, `op1` 3, `CRn` 0, `CRm` 0, `op2` 7.
    const MRS_X0_DCZID: u32 = 0xd53b_00e0;
    /// `mrs x1, ctr_el0` — the same with `op2` 1.
    const MRS_X1_CTR: u32 = 0xd53b_0021;
    /// `svc #0`.
    const SVC_WORD: u32 = 0xd400_0001;

    #[test]
    fn a_process_may_zero_a_block_and_flush_the_caches() {
        use rsemu_core::exec::ExitReason;

        let (mem, cpu) = boot(&[
            MRS_X0_DCZID,   // 00: mrs x0, dczid_el0
            MRS_X1_CTR,     // 04: mrs x1, ctr_el0
            X9_IN_BLOCK[0], // 08: mov x9, #0x10000000
            X9_IN_BLOCK[1], // 0c: add x9, x9, #0x148
            DC_ZVA_X9,      // 10: dc  zva, x9
            0xd50b_7b29,    // 14: dc  cvau, x9
            0xd50b_7a29,    // 18: dc  cvac, x9
            0xd50b_7e29,    // 1c: dc  civac, x9
            0xd50b_7529,    // 20: ic  ivau, x9
            SVC_WORD,       // 24: svc #0
        ]);
        let exit = first_exit(&cpu);
        assert_eq!(exit.reason, ExitReason::SYSCALL, "{exit:#x?}");
        assert_eq!(exit.pc, TEST_CODE + 0x24);

        // `DCZID_EL0`: `DZP` (bit 4) clear — `DC ZVA` is permitted — and
        // `BS` (bits 3:0) the log2 of the block size in words, which for the
        // 64 bytes this core zeroes is 4.
        assert_eq!(cpu.x(0), 4);
        // `CTR_EL0` as the part reports it, rather than a trap.
        assert_eq!(cpu.x(1), Config::CTR);

        // The 64-byte block holding the address is zero, whichever byte of
        // it the register named, and nothing either side of it is.
        let mut held = [0u8; 0xc0];
        mem.read_bytes(TEST_DATA + 0x100, &mut held).unwrap();
        assert_eq!(held[..0x40], [0xa5; 0x40]);
        assert_eq!(held[0x40..0x80], [0; 0x40]);
        assert_eq!(held[0x80..], [0xa5; 0x40]);
    }

    #[test]
    fn what_a_process_is_not_given_stays_as_it_was() {
        use rsemu_core::exec::ExitReason;

        let space = Arc::clone(UserMemory::new(48).space());
        let regs = cpu(&space, Config::cortex_a53()).sysregs();
        assert_eq!(regs.el, El::El0);
        for (bit, name) in [
            (sctlr::M, "M"),
            (sctlr::A, "A"),
            (sctlr::UMA, "UMA"),
            (sctlr::NTWI, "nTWI"),
            (sctlr::E0E, "E0E"),
            (sctlr::EE, "EE"),
            (sctlr::WXN, "WXN"),
            (sctlr::EN_ALL, "EnIA/EnIB/EnDA/EnDB"),
        ] {
            assert_eq!(regs.sctlr & bit, 0, "SCTLR_EL1.{name}");
        }

        // `A` clear, acted on: a doubleword store and load at an odd
        // address are not faults.
        let (mem, cpu) = boot(&[
            X9_IN_BLOCK[0], // 00: mov  x9, #0x10000000
            0xf808_1129,    // 04: stur x9, [x9, #0x81]
            0xf848_112a,    // 08: ldur x10, [x9, #0x81]
            SVC_WORD,       // 0c: svc  #0
        ]);
        let exit = first_exit(&cpu);
        assert_eq!(exit.reason, ExitReason::SYSCALL, "{exit:#x?}");
        assert_eq!(cpu.x(10), TEST_DATA);
        let mut held = [0u8; 8];
        mem.read_bytes(TEST_DATA + 0x81, &mut held).unwrap();
        assert_eq!(u64::from_le_bytes(held), TEST_DATA);

        // `SA0` is the one alignment check a process does get, and it is
        // the stack pointer's alone: `sub sp, sp, #8` then `ldr x0, [sp]`
        // is an SP alignment fault, exception class 0x26.
        let (_mem, cpu) = boot(&[0xd100_23ff, 0xf940_03e0]);
        let exit = first_exit(&cpu);
        assert_eq!(exit.reason, ExitReason::FAULT, "{exit:#x?}");
        assert_eq!((exit.pc, ec(&exit)), (TEST_CODE + 4, 0x26));

        // `UMA` clear, acted on: `msr daifset, #2` (`op1` 3, `CRn` 4,
        // `op2` 6) is trapped — exception class 0x18, "trapped MSR, MRS or
        // system instruction" — and comes out as a fault at the instruction.
        let (_mem, cpu) = boot(&[0xd503_42df]);
        let exit = first_exit(&cpu);
        assert_eq!(exit.reason, ExitReason::FAULT, "{exit:#x?}");
        assert_eq!((exit.pc, ec(&exit)), (TEST_CODE, 0x18));
    }

    /// What [`USER_SCTLR`] is for, shown by taking it away: the state the
    /// proof ran in before it set the enables.
    #[test]
    fn without_the_enables_a_process_is_told_not_to_and_faults_if_it_does() {
        use rsemu_core::exec::ExitReason;

        let run = |code: &[u32]| {
            let (mem, cpu) = boot(code);
            let mut regs = cpu.sysregs();
            regs.sctlr = 0;
            cpu.set_sysregs(regs);
            let exit = first_exit(&cpu);
            (mem, cpu, exit)
        };

        // `DCZID_EL0` is readable either way, and says `DZP`.
        let (_, cpu, exit) = run(&[MRS_X0_DCZID, SVC_WORD]);
        assert_eq!(exit.reason, ExitReason::SYSCALL, "{exit:#x?}");
        assert_eq!(cpu.x(0), (1 << 4) | 4);

        // A guest that executes `DC ZVA` anyway traps, and so do a read of
        // `CTR_EL0` and a cache maintenance instruction.
        for word in [DC_ZVA_X9, MRS_X1_CTR, 0xd50b_7b29] {
            let (mem, _, exit) = run(&[X9_IN_BLOCK[0], X9_IN_BLOCK[1], word]);
            assert_eq!(exit.reason, ExitReason::FAULT, "{word:#x}: {exit:#x?}");
            assert_eq!((exit.pc, ec(&exit)), (TEST_CODE + 8, 0x18), "{word:#x}");
            let mut held = [0u8; 0x40];
            mem.read_bytes(TEST_DATA + 0x140, &mut held).unwrap();
            assert_eq!(held, [0xa5; 0x40], "{word:#x}");
        }
    }

    /// `mrs xt, cntfrq_el0` — `op0` 3, `op1` 3, `CRn` 14, `CRm` 0, `op2` 0
    /// (DDI 0487 D13.8, the Generic Timer registers).
    const fn mrs_cntfrq(rt: u32) -> u32 {
        0xd53b_e000 | rt
    }
    /// `mrs xt, cntpct_el0` — the same with `op2` 1.
    const fn mrs_cntpct(rt: u32) -> u32 {
        0xd53b_e020 | rt
    }
    /// `mrs xt, cntvct_el0` — the same with `op2` 2.
    const fn mrs_cntvct(rt: u32) -> u32 {
        0xd53b_e040 | rt
    }
    /// `nop`.
    const NOP_WORD: u32 = 0xd503_201f;
    /// `wfi` — `HINT #3` (DDI 0487 C6.2).
    const WFI: u32 = 0xd503_207f;
    /// `brk #imm16` (DDI 0487 C6.2): `1101 0100 001 imm16 000 00`.
    const fn brk(imm: u32) -> u32 {
        0xd420_0000 | (imm << 5)
    }

    /// The syndrome of a trapped `MRS` of an EL0 timer register into `xt`:
    /// DDI 0487's "ISS encoding for an exception from MSR, MRS, or System
    /// instruction execution in AArch64 state" — `Op0` at 21:20, `Op2` at
    /// 19:17, `Op1` at 16:14, `CRn` at 13:10, `Rt` at 9:5, `CRm` at 4:1 and
    /// the direction, 1 for a read, at bit 0.
    const fn timer_read_iss(op2: u64, rt: u64) -> u64 {
        (3 << 20) | (op2 << 17) | (3 << 14) | (14 << 10) | (rt << 5) | 1
    }

    /// The counter reads the tests below make: the frequency into `x0`, then
    /// the virtual count three times with work between the last two.
    const COUNTER_READS: [u32; 8] = [
        mrs_cntfrq(0),  // 00: mrs x0, cntfrq_el0
        mrs_cntvct(1),  // 04: mrs x1, cntvct_el0
        mrs_cntvct(2),  // 08: mrs x2, cntvct_el0
        X9_IN_BLOCK[0], // 0c: mov x9, #0x10000000
        0xf940_012a,    // 10: ldr x10, [x9]
        0xf900_012a,    // 14: str x10, [x9]
        mrs_cntvct(3),  // 18: mrs x3, cntvct_el0
        SVC_WORD,       // 1c: svc #0
    ];

    #[test]
    fn a_process_reads_the_virtual_counter_and_its_frequency() {
        use rsemu_core::exec::ExitReason;

        let (_mem, cpu) = boot(&COUNTER_READS);
        assert_eq!(cpu.sysregs().cntkctl, cntkctl::EL0VCTEN);
        let exit = first_exit(&cpu);
        assert_eq!(exit.reason, ExitReason::SYSCALL, "{exit:#x?}");
        assert_eq!(exit.pc, TEST_CODE + 0x1c);

        // The frequency is the guest clock's, so a guest that divides a
        // count by it gets seconds of virtual time.
        assert_eq!(cpu.x(0), COUNTER_HZ);
        assert_eq!(cpu.x(0), crate::DEFAULT_HZ);

        // Monotonic, and advancing with what was executed: one tick for the
        // fetch between the first two reads, and the fetches, the load and
        // the store between the last two.
        let (a, b, c) = (cpu.x(1), cpu.x(2), cpu.x(3));
        assert!(a < b && b < c, "{a} {b} {c}");
        assert_eq!(b - a, 1);
        assert_eq!(c - b, 6);
        // It is the core's tick counter and nothing else.
        assert!(c < cpu.cycles());
        assert_eq!(cpu.counter(), cpu.cycles() / COUNTER_DIV);
    }

    /// The counter is a function of the program: the same guest reads the
    /// same counts however the host slices its run, which is what keeps a
    /// replay identical without journalling a clock read.
    #[test]
    fn the_counter_does_not_depend_on_how_the_run_is_sliced() {
        use rsemu_core::exec::ExitReason;

        use crate::{GuestClock, ThreadSet};

        let run = |quantum: u64| {
            let (_mem, cpu) = boot(&COUNTER_READS);
            let clock = Arc::new(GuestClock::new());
            let threads = ThreadSet::new(Arc::clone(&clock));
            threads.set_quantum(quantum);
            threads.insert(Arc::clone(&cpu) as Arc<dyn ExitingCore>);
            let exit = loop {
                let stop = threads.run_next().expect("the guest is runnable");
                if let Some(exit) = stop.exit {
                    break exit;
                }
            };
            assert_eq!(exit.reason, ExitReason::SYSCALL, "{exit:#x?}");
            // With one thread the counter and the run's clock agree: the
            // last read is behind the clock by the `svc` fetch alone.
            assert_eq!(clock.ticks(), cpu.cycles());
            ([cpu.x(0), cpu.x(1), cpu.x(2), cpu.x(3)], clock.ticks())
        };

        let whole = run(1_000_000);
        for quantum in [1, 2, 3, 7] {
            assert_eq!(run(quantum), whole, "a quantum of {quantum}");
        }
        assert_eq!(run(1_000_000), whole);
    }

    /// What [`USER_CNTKCTL`] is for, shown by taking it away, and what it
    /// leaves closed.
    #[test]
    fn the_counter_is_a_trap_where_cntkctl_does_not_open_it() {
        use rsemu_core::exec::ExitReason;

        let run = |kctl: u64, word: u32| {
            let (_mem, cpu) = boot(&[NOP_WORD, word, SVC_WORD]);
            let mut regs = cpu.sysregs();
            regs.cntkctl = kctl;
            cpu.set_sysregs(regs);
            cpu.set_x(5, 0x5a5a);
            let exit = first_exit(&cpu);
            (cpu, exit)
        };
        let trapped = |kctl: u64, word: u32, op2: u64| {
            let (cpu, exit) = run(kctl, word);
            assert_eq!(exit.reason, ExitReason::FAULT, "{word:#x}: {exit:#x?}");
            assert_eq!(exit.access, Access::None, "{word:#x}");
            // At the instruction, which has not executed: the destination
            // is untouched and the syndrome names the register and `x5`.
            assert_eq!((exit.pc, cpu.pc()), (TEST_CODE + 4, TEST_CODE + 4));
            assert_eq!(
                exit.detail,
                (ec::SYSREG << 26) | timer_read_iss(op2, 5),
                "{word:#x}"
            );
            assert_eq!(cpu.x(5), 0x5a5a, "{word:#x}");
            assert_eq!(answer(&exit), Answer::Ill);
        };
        let read = |kctl: u64, word: u32| {
            let (cpu, exit) = run(kctl, word);
            assert_eq!(exit.reason, ExitReason::SYSCALL, "{word:#x}: {exit:#x?}");
            cpu.x(5)
        };

        // The register as the core resets it: nothing is open.
        trapped(0, mrs_cntfrq(5), 0);
        trapped(0, mrs_cntpct(5), 1);
        trapped(0, mrs_cntvct(5), 2);

        // As a process finds it: the virtual counter and the frequency read,
        // the physical counter is still the kernel's.
        assert_eq!(read(USER_CNTKCTL, mrs_cntfrq(5)), COUNTER_HZ);
        // Two ticks in: the `nop`'s fetch and the read's own.
        assert_eq!(read(USER_CNTKCTL, mrs_cntvct(5)), 2);
        trapped(USER_CNTKCTL, mrs_cntpct(5), 1);

        // The other bit alone is the mirror image, and opens the frequency
        // too: `CNTFRQ_EL0` traps only when both are clear.
        assert_eq!(read(cntkctl::EL0PCTEN, mrs_cntfrq(5)), COUNTER_HZ);
        assert_eq!(read(cntkctl::EL0PCTEN, mrs_cntpct(5)), 2);
        trapped(cntkctl::EL0PCTEN, mrs_cntvct(5), 2);
    }

    /// `WFI` and `BRK` at EL0 leave the core as faults at the instruction,
    /// seen here the way a consumer sees them — out of
    /// [`ThreadSet::run_next`](crate::ThreadSet::run_next) — and resumed the
    /// way a consumer that emulates resumes them.
    #[test]
    fn a_wfi_and_a_brk_are_faults_at_the_instruction() {
        use rsemu_core::exec::ExitReason;

        use crate::{GuestClock, ThreadSet};

        let (_mem, cpu) = boot(&[
            NOP_WORD,    // 00: nop
            WFI,         // 04: wfi
            0xd280_0540, // 08: mov x0, #42
            brk(0x3e8),  // 0c: brk #0x3e8
            SVC_WORD,    // 10: svc #0
        ]);
        let threads = ThreadSet::new(Arc::new(GuestClock::new()));
        threads.insert(Arc::clone(&cpu) as Arc<dyn ExitingCore>);
        let next = || loop {
            let stop = threads.run_next().expect("the guest is runnable");
            if let Some(exit) = stop.exit {
                break exit;
            }
        };

        // `WFI` with `nTWI` clear: exception class 0x01, and the syndrome
        // `AArch64.WFxTrap` builds — `CV` set, `COND` 0b1110, `TI` 0 for
        // `WFI` rather than `WFE`.
        let exit = next();
        assert_eq!(exit.reason, ExitReason::FAULT, "{exit:#x?}");
        assert_eq!(exit.access, Access::None);
        assert_eq!((exit.pc, exit.len), (TEST_CODE + 4, 4));
        assert_eq!(cpu.pc(), TEST_CODE + 4, "the core is at the instruction");
        assert_eq!(exit.detail, (ec::WF << 26) | (1 << 24) | (0b1110 << 20));
        assert!(!cpu.is_waiting(), "the thread is not parked");
        assert_eq!(answer(&exit), Answer::StepOver);
        cpu.set_pc(exit.pc + 4);

        // `BRK` with nobody debugging: exception class 0x3c and the
        // immediate, which is how a kernel tells one `brk` from another.
        let exit = next();
        assert_eq!(exit.reason, ExitReason::FAULT, "{exit:#x?}");
        assert_eq!(exit.access, Access::None);
        assert_eq!((exit.pc, exit.len), (TEST_CODE + 0xc, 4));
        assert_eq!(cpu.pc(), TEST_CODE + 0xc);
        assert_eq!(exit.detail, (ec::BRK64 << 26) | 0x3e8);
        assert_eq!(answer(&exit), Answer::Trap);
        assert_eq!(cpu.x(0), 42, "everything before it ran");
        cpu.set_pc(exit.pc + 4);

        // Stepped over twice, the guest reaches its system call.
        let exit = next();
        assert_eq!(exit.reason, ExitReason::SYSCALL, "{exit:#x?}");
        assert_eq!(exit.pc, TEST_CODE + 0x10);

        // A consumer that is a debugger names `BREAKPOINT` and gets that
        // exit for the same instruction instead.
        let (_mem, cpu) = boot(&[brk(7)]);
        cpu.set_exit_mask(ExitMask::USER.with(ExitReason::BREAKPOINT));
        let exit = first_exit(&cpu);
        assert_eq!(exit.reason, ExitReason::BREAKPOINT, "{exit:#x?}");
        assert_eq!(exit.pc, TEST_CODE);
    }

    /// The report [`run`](super::run) prints for these says which exception
    /// it was, and keeps its older wording for an encoding the part lacks.
    #[test]
    fn a_refused_instruction_is_reported_by_exception_class() {
        let said = |code: &[u32]| {
            let (mem, _) = boot(code);
            let thread = start(&mem, TEST_CODE, TEST_DATA + 0x800);
            let core = thread.core();
            let exit = (0..1_000)
                .find_map(|_| core.run_to_exit(rsemu_core::sched::Budget::of(1_000)).exit)
                .expect("the guest leaves the core");
            thread.refusal(&exit)
        };

        let wfi = said(&[WFI]).expect("a trapped WFI is not an unknown encoding");
        assert!(
            wfi.contains("class 0x1 ") && wfi.contains("no signal"),
            "{wfi}"
        );
        let brk = said(&[brk(1)]).expect("nor is a BRK");
        assert!(
            brk.contains("class 0x3c") && brk.contains("SIGTRAP"),
            "{brk}"
        );
        let cnt = said(&[mrs_cntpct(0)]).expect("nor is a trapped MRS");
        assert!(
            cnt.contains("class 0x18") && cnt.contains("SIGILL"),
            "{cnt}"
        );
        // `casal x0, x1, [x9]` needs `FEAT_LSE`, which a Cortex-A53 lacks.
        assert_eq!(said(&[0xc8e0_fd21]), None);
        // A memory fault has an access and is reported as one.
        assert_eq!(said(&[0xf940_0000]), None);
    }
}

/// `EM_X86_64`.
///
/// Named for the same reason as [`EM_RISCV`]: the syscall table has one entry
/// that is this architecture's alone — [`nr::X86_64_ARCH_PRCTL`].
const EM_X86_64: u16 = 62;

/// x86-64: `rax` carries the number, `rdi`, `rsi`, `rdx`, `r10`, `r8`, `r9`
/// the arguments, `rax` the result, and `FS.base` is the thread pointer. The
/// *System V AMD64 psABI*'s "Linux Kernel Conventions" (§A.2.1), and the
/// first architecture here that is **not** `asm-generic`: its own numbers,
/// its own `struct stat`, `clone`'s last two arguments the other way round,
/// and the calls `asm-generic` dropped (`open`, `stat`, `poll`, …) still
/// there and still used by `musl`. All of that is [`ABI`]; the table above
/// never learns which architecture asked.
///
/// The core is put where a Linux kernel leaves a process (*Intel SDM*
/// volume 3A §2.5 for `CR0`/`CR4`, §4.5 for the four-level walk, §5.2 for
/// the 64-bit descriptors; *AMD64 APM* volume 2 §1.3 for long mode): CPL 3 in
/// a 64-bit code segment, long mode active, SSE on, the x87 in its `FNINIT`
/// state. Unlike the other two architectures, long mode cannot run with
/// translation off, so there is a page table — see [`page_tables`].
#[cfg(feature = "cpu-x86")]
mod x86_64 {
    use alloc::sync::Arc;
    use alloc::vec;
    use alloc::vec::Vec;

    use rsemu_core::exec::{ExitMask, ExitingCore};
    use rsemu_core::space::AddressSpace;
    use rsemu_cpu_x86::isa::seg;
    use rsemu_cpu_x86::paging::pte;
    use rsemu_cpu_x86::prot::{SegReg, ar, cr0, cr4, efer};
    use rsemu_cpu_x86::{Config, Features, Reg, X86, flags};

    use super::{
        Abi, Arch, Asm, Class, EM_X86_64, Elf, Endian, PAGE_SIZE, Prot, Thread, UserMemory, nr,
    };

    /// The hardware register a role maps onto: the psABI's argument order,
    /// `rax` for the number, and `rbx` as a synthetic guest's scratch — not
    /// `rcx` or `r11`, which a real `SYSCALL` overwrites.
    const fn reg(role: u32) -> u8 {
        match role {
            0 => 7,  // rdi
            1 => 6,  // rsi
            2 => 2,  // rdx
            3 => 10, // r10
            4 => 8,  // r8
            5 => 9,  // r9
            Asm::NR => 0,
            Asm::TMP => 3, // rbx
            _ => panic!("no such role"),
        }
    }

    /// A `REX` prefix: `W` for a 64-bit operand, and the high bit of the
    /// ModRM `reg` and `rm` fields (*Intel SDM* volume 2 §2.2.1).
    const fn rex(w: bool, reg: u8, rm: u8) -> u8 {
        0x40 | ((w as u8) << 3) | ((reg >> 3) << 2) | (rm >> 3)
    }

    /// `opcode` with a ModRM naming `[base]` and register `r`, and whatever a
    /// zero displacement off `base` needs: `rm = 100` means "a SIB byte
    /// follows" and `mod = 00, rm = 101` means `RIP`-relative, so `rsp`/`r12`
    /// take a SIB and `rbp`/`r13` an explicit `disp8` of zero (volume 2
    /// §2.2.1.2, table 2-5).
    fn mem_op(opcode: u8, r: u8, base: u8) -> Vec<u8> {
        let mut c = vec![rex(true, r, base), opcode];
        match base & 7 {
            4 => c.extend([((r & 7) << 3) | 4, 0x24]),
            5 => c.extend([0x40 | ((r & 7) << 3) | 5, 0]),
            b => c.push(((r & 7) << 3) | b),
        }
        c
    }

    /// `mov r64, imm64` — `REX.W B8+r io`, always ten bytes.
    fn li(role: u32, value: u64) -> Vec<u8> {
        let r = reg(role);
        let mut c = vec![rex(true, 0, r), 0xb8 + (r & 7)];
        c.extend(value.to_le_bytes());
        c
    }

    /// `mov r64, [base]` — `REX.W 8B /r`.
    fn ld(dst: u32, base: u32) -> Vec<u8> {
        mem_op(0x8b, reg(dst), reg(base))
    }

    /// `mov [base], r64` — `REX.W 89 /r`.
    fn st(src: u32, base: u32) -> Vec<u8> {
        mem_op(0x89, reg(src), reg(base))
    }

    /// `jmp r64` — `FF /4` with a register operand. Near jumps are 64-bit in
    /// 64-bit mode without a `REX.W`, so the prefix is only for `r8`-`r15`.
    fn jr(to: u32) -> Vec<u8> {
        let r = reg(to);
        let modrm = 0xc0 | (4 << 3) | (r & 7);
        if r >= 8 {
            vec![rex(false, 0, r), 0xff, modrm]
        } else {
            vec![0xff, modrm]
        }
    }

    /// `cvtsi2sd xmm0, r64` then `cvttsd2si r64, xmm0` — `F2 REX.W 0F 2A /r`
    /// and `F2 REX.W 0F 2C /r`: an integer out through SSE2 and back,
    /// truncating, unchanged. `#UD` unless `CR0.EM` is clear and `CR4.OSFXSR`
    /// set, which is the question.
    fn fpu(role: u32) -> Vec<u8> {
        let r = reg(role);
        vec![
            0xf2,
            rex(true, 0, r),
            0x0f,
            0x2a,
            0xc0 | (r & 7),
            0xf2,
            rex(true, r, 0),
            0x0f,
            0x2c,
            0xc0 | ((r & 7) << 3),
        ]
    }

    /// `nop`.
    const NOP: [u8; 1] = [0x90];

    /// `syscall` — `0F 05`.
    const SYSCALL: [u8; 2] = [0x0f, 0x05];

    /// The part: the x86-64 baseline, which is what an
    /// `x86_64-unknown-linux-*` toolchain targets by default.
    const FEATURES: Features = Features::X86_64;

    /// `AT_HWCAP`, which on x86 is `CPUID.01H:EDX` verbatim, built from the
    /// same [`Features`] the core answers `CPUID` from — so the two cannot
    /// disagree. glibc and musl both ask `CPUID` directly and read none of
    /// it, but a guest that does is asking the same question.
    ///
    /// `APIC` (bit 9) is clear because no local interrupt controller is
    /// wired to a level-3 core, which is what the core's own `CPUID` says.
    const HWCAP: u64 = {
        let f = FEATURES;
        let mut edx = 0u64;
        if f.fpu {
            edx |= 1 << 0;
        }
        if f.pse {
            edx |= 1 << 3;
        }
        if f.msr {
            edx |= (1 << 4) | (1 << 5); // TSC, MSR
        }
        if f.pae {
            edx |= 1 << 6;
        }
        if f.cx8 {
            edx |= 1 << 8;
        }
        if f.mtrr {
            edx |= 1 << 12;
        }
        if f.pge {
            edx |= 1 << 13;
        }
        if f.cmov {
            edx |= 1 << 15;
        }
        if f.mmx {
            edx |= 1 << 23;
        }
        if f.fxsr {
            edx |= 1 << 24;
        }
        if f.sse {
            edx |= 1 << 25;
        }
        if f.sse2 {
            edx |= 1 << 26;
        }
        edx
    };

    /// Where the page tables live: the first physical page above the
    /// canonical lower half.
    ///
    /// The guest's *linear* addresses stop at `0x7fff_ffff_ffff` — one above
    /// is non-canonical and raises `#GP` before translation — so a physical
    /// page here is one no guest instruction can name. A Linux process cannot
    /// see its page tables either, and for the same reason: they are not in
    /// its address space. [`UserMemory`] is 48 bits wide, so the page is
    /// there to put them in, and mapping it through `UserMemory` rather than
    /// around it is what stops `mmap` placement from ever landing on it.
    const TABLES: u64 = 0x8000_0000_0000;

    /// The four-level page table a Linux process's user half amounts to, as
    /// far as a level-3 run can tell: **every** canonical lower-half address
    /// translates to itself, user-accessible and writable, in 1 GiB pages.
    ///
    /// Identity because [`UserMemory`]'s map *is* the address space a level-3
    /// guest has — that is the whole of its memory model — and permissions
    /// are already enforced there, per mapping, on every access the core
    /// makes (`core::space`'s `Perms`). Repeating them here would be a second
    /// copy to keep in step with every `mmap` and `mprotect`; leaving the
    /// tables wide open and letting the address space refuse is the same
    /// division the other two architectures have with their MMUs off. An
    /// unmapped address is a bus fault from the address space, not a
    /// not-present page, which is exactly what it is on RISC-V and AArch64
    /// here too.
    ///
    /// One `PML4` and 256 page-directory-pointer tables, 1 GiB pages at the
    /// second level (`PS` in a PDPTE — *Intel SDM* volume 3A §4.5, table
    /// 4-16): 257 pages, made once per process and shared by its threads
    /// through `CR3`.
    fn page_tables(mem: &UserMemory) -> u64 {
        const ENTRIES: u64 = 512;
        const LOWER_HALF: u64 = ENTRIES / 2;
        const LINK: u64 = pte::PRESENT | pte::WRITABLE | pte::USER;
        let len = (1 + LOWER_HALF) * PAGE_SIZE;
        let mut bytes = vec![0u8; len as usize];
        let mut entry = |table: u64, index: u64, value: u64| {
            let at = (table * PAGE_SIZE + index * 8) as usize;
            bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
        };
        for i in 0..LOWER_HALF {
            let pdpt = TABLES + (1 + i) * PAGE_SIZE;
            entry(0, i, pdpt | LINK);
            for j in 0..ENTRIES {
                let gib = (i * ENTRIES + j) << 30;
                entry(1 + i, j, gib | LINK | pte::PAGE_SIZE);
            }
        }
        mem.map_at(TABLES, len, Prot::RW, "[x86-64 page tables]")
            .expect("the page above the canonical lower half is free");
        mem.init_bytes(TABLES, &bytes)
            .expect("the page tables were just mapped");
        TABLES
    }

    /// A 64-bit ring-3 code segment as Linux's `__USER_CS` describes it:
    /// selector `0x33` (GDT entry 6, RPL 3), `L` set, `D` clear.
    const USER_CS: SegReg = SegReg {
        selector: 0x33,
        base: 0,
        limit: 0xffff_ffff,
        ar: ar::PRESENT
            | ar::S
            | ar::CODE
            | ar::RW
            | ar::ACCESSED
            | (3 << ar::DPL_SHIFT)
            | ar::L
            | ar::GRANULAR,
    };

    /// `__USER_DS`: selector `0x2b` (GDT entry 5, RPL 3), the stack segment.
    const USER_DS: SegReg = SegReg {
        selector: 0x2b,
        base: 0,
        limit: 0xffff_ffff,
        ar: ar::PRESENT
            | ar::S
            | ar::RW
            | ar::ACCESSED
            | (3 << ar::DPL_SHIFT)
            | ar::DB
            | ar::GRANULAR,
    };

    /// A core in the state a Linux kernel enters a 64-bit process in.
    ///
    /// * **Long mode with paging**: `CR0.PE`/`PG`, `CR4.PAE`, `EFER.LME`/`LMA`,
    ///   and `CR3` at [`page_tables`]. Unlike `SCTLR_EL1.M = 0` or `satp =
    ///   Bare` there is no "translation off" in long mode — `LMA` *is*
    ///   `PG` with `LME` — so the identity map is the nearest equivalent.
    /// * **CPL 3**: `CS` is a DPL-3 64-bit code segment and `SS` a DPL-3 data
    ///   segment. `DS`, `ES`, `FS` and `GS` are null, which is what Linux
    ///   loads and what 64-bit mode permits; `FS.base` is set separately, by
    ///   `arch_prctl`, as [`Thread::set_tls`].
    /// * **SSE on**: `CR0.EM` clear and `CR0.MP` set, `CR4.OSFXSR` and
    ///   `OSXMMEXCPT` set. The architecture resets `CR4` to zero, which makes
    ///   every SSE instruction `#UD` — the counterpart of `CPACR_EL1.FPEN` and
    ///   `mstatus.FS`, and the x86-64 psABI passes every `double` in an `xmm`
    ///   register, so nothing compiled for it would get far. `CR0.NE` is the
    ///   native x87 error reporting every 64-bit kernel selects. The x87 is in
    ///   its `FNINIT` state and `MXCSR` at `0x1f80`, which is what a new
    ///   process's `FXSAVE` image holds.
    /// * `CR0.WP` and `EFER.NXE`, because Linux sets both; neither can be
    ///   observed through a table with no read-only or no-execute entries.
    ///   `EFER.SCE` too, though a host exit does not consult it.
    /// * `RFLAGS.IF` set, as every user process runs; no interrupt reaches a
    ///   core no controller is wired to.
    fn cpu(space: &Arc<AddressSpace>, cr3: u64) -> Arc<X86> {
        let cpu = Arc::new(X86::new(Config::X86_64.with_features(FEATURES)));
        cpu.attach_space(Arc::clone(space));
        // The power-on reset is owed until the first step, and would replace
        // everything written below with the reset vector's state.
        cpu.complete_reset();
        let mut sys = cpu.sys();
        sys.cr0 = cr0::PE | cr0::MP | cr0::ET | cr0::NE | cr0::WP | cr0::PG;
        sys.cr4 = cr4::PAE | cr4::OSFXSR | cr4::OSXMMEXCPT;
        sys.efer = efer::SCE | efer::LME | efer::LMA | efer::NXE;
        sys.cr3 = cr3;
        *sys.seg_mut(seg::CS) = USER_CS;
        *sys.seg_mut(seg::SS) = USER_DS;
        for s in [seg::DS, seg::ES, seg::FS, seg::GS] {
            *sys.seg_mut(s) = SegReg::null();
        }
        cpu.set_sys(sys);
        let mut regs = cpu.regs();
        regs.cs = USER_CS.selector;
        regs.ss = USER_DS.selector;
        (regs.ds, regs.es, regs.fs, regs.gs) = (0, 0, 0, 0);
        regs.eflags = flags::IF;
        cpu.set_regs(regs);
        let mut x87 = cpu.x87();
        x87.init();
        cpu.set_x87(x87);
        cpu.set_exit_mask(ExitMask::USER);
        cpu
    }

    /// One x86-64 guest thread.
    #[derive(Debug)]
    struct X64 {
        cpu: Arc<X86>,
        space: Arc<AddressSpace>,
    }

    impl Thread for X64 {
        fn core(&self) -> Arc<dyn ExitingCore> {
            Arc::clone(&self.cpu) as Arc<dyn ExitingCore>
        }

        fn nr(&self) -> u64 {
            self.cpu.reg(Reg::Rax)
        }

        fn arg(&self, i: u32) -> u64 {
            let r = self.cpu.regs();
            match i {
                0 => r.rdi,
                1 => r.rsi,
                2 => r.rdx,
                3 => r.r[2],
                4 => r.r[0],
                5 => r.r[1],
                _ => panic!("x86-64 passes six syscall arguments"),
            }
        }

        fn set_ret(&self, value: i64) {
            self.cpu.set_reg(Reg::Rax, value as u64);
        }

        fn set_sp(&self, sp: u64) {
            self.cpu.set_sp(sp);
        }

        /// `FS.base`, which is what `arch_prctl(ARCH_SET_FS)` and `clone`'s
        /// `CLONE_SETTLS` both write on x86-64, and what `%fs:0` reads.
        fn set_tls(&self, tls: u64) {
            let mut sys = self.cpu.sys();
            sys.fs_base = tls;
            self.cpu.set_sys(sys);
        }

        fn pc(&self) -> u64 {
            self.cpu.pc()
        }

        fn spawn(&self, sp: u64) -> Arc<dyn Thread> {
            let child = cpu(&self.space, self.cpu.sys().cr3);
            // The system registers carry `FS.base`, the segment caches and
            // `CR3`; the register file `RIP` and the flags.
            child.set_sys(self.cpu.sys());
            let mut regs = self.cpu.regs();
            regs.rsp = sp;
            regs.rax = 0;
            child.set_regs(regs);
            child.set_x87(self.cpu.x87());
            child.set_sse(self.cpu.sse());
            Arc::new(X64 {
                cpu: child,
                space: Arc::clone(&self.space),
            })
        }
    }

    fn start(mem: &Arc<UserMemory>, entry: u64, sp: u64) -> Arc<dyn Thread> {
        let space = Arc::clone(mem.space());
        let cpu = cpu(&space, page_tables(mem));
        cpu.set_pc(entry);
        cpu.set_sp(sp);
        Arc::new(X64 { cpu, space })
    }

    /// `(asm-generic, x86-64)` for every call the table services.
    ///
    /// The x86-64 numbers are the kernel's user-space ABI
    /// (`asm/unistd_64.h`), which is a published interface and a fact about
    /// it, not anybody's implementation.
    const NUMBERS: &[(u64, u64)] = &[
        (nr::READ, 0),
        (nr::WRITE, 1),
        (nr::CLOSE, 3),
        (nr::FSTAT, 5),
        (nr::LSEEK, 8),
        (nr::MMAP, 9),
        (nr::MPROTECT, 10),
        (nr::MUNMAP, 11),
        (nr::BRK, 12),
        (nr::RT_SIGACTION, 13),
        (nr::RT_SIGPROCMASK, 14),
        (nr::IOCTL, 16),
        (nr::PREAD64, 17),
        (nr::READV, 19),
        (nr::WRITEV, 20),
        (nr::SCHED_YIELD, 24),
        (nr::MREMAP, 25),
        (nr::MADVISE, 28),
        (nr::NANOSLEEP, 35),
        (nr::GETPID, 39),
        (nr::CLONE, 56),
        (nr::EXIT, 60),
        (nr::UNAME, 63),
        (nr::FCNTL, 72),
        (nr::GETUID, 102),
        (nr::GETGID, 104),
        (nr::GETEUID, 107),
        (nr::GETEGID, 108),
        (nr::GETPPID, 110),
        (nr::SIGALTSTACK, 131),
        (nr::GETTID, 186),
        (nr::TKILL, 200),
        (nr::FUTEX, 202),
        (nr::SCHED_GETAFFINITY, 204),
        (nr::SET_TID_ADDRESS, 218),
        (nr::CLOCK_GETTIME, 228),
        (nr::CLOCK_GETRES, 229),
        (nr::CLOCK_NANOSLEEP, 230),
        (nr::EXIT_GROUP, 231),
        (nr::TGKILL, 234),
        (nr::OPENAT, 257),
        (nr::NEWFSTATAT, 262),
        (nr::READLINKAT, 267),
        (nr::FACCESSAT, 269),
        (nr::PPOLL, 271),
        (nr::SET_ROBUST_LIST, 273),
        (nr::PRLIMIT64, 302),
        (nr::GETRANDOM, 318),
        (nr::MEMBARRIER, 324),
        (nr::RSEQ, 334),
        (nr::CLONE3, 435),
    ];

    /// The x86-64 calls that predate `asm-generic` and have no number there.
    mod legacy {
        /// `open(path, flags, mode)`.
        pub(super) const OPEN: u64 = 2;
        /// `stat(path, buf)`.
        pub(super) const STAT: u64 = 4;
        /// `poll(fds, nfds, timeout_ms)`.
        pub(super) const POLL: u64 = 7;
        /// `lstat(path, buf)`.
        pub(super) const LSTAT: u64 = 6;
        /// `access(path, mode)`.
        pub(super) const ACCESS: u64 = 21;
        /// `readlink(path, buf, len)`.
        pub(super) const READLINK: u64 = 89;
        /// `arch_prctl(code, addr)`.
        pub(super) const ARCH_PRCTL: u64 = 158;
    }

    fn native(generic: u64) -> u64 {
        NUMBERS
            .iter()
            .find(|(g, _)| *g == generic)
            .map(|(_, n)| *n)
            .unwrap_or_else(|| panic!("x86-64 has no number for asm-generic call {generic}"))
    }

    /// x86-64's call as `asm-generic`'s.
    ///
    /// Three kinds of difference, each a fact about the ABI:
    ///
    /// * **The number.** [`NUMBERS`] maps it.
    /// * **`clone`'s argument order.** `asm-generic` (and so RISC-V and
    ///   AArch64) passes `flags, stack, parent_tid, tls, child_tid`; x86-64
    ///   passes `flags, stack, parent_tid, child_tid, tls` — `clone(2)`,
    ///   NOTES. Swapped here, so `clone_thread` reads one order.
    /// * **The path calls `asm-generic` dropped.** `open`, `stat`, `lstat`,
    ///   `access` and `readlink` are their `*at` forms with `AT_FDCWD`, and
    ///   `lstat` adds `AT_SYMLINK_NOFOLLOW`; `poll` is `ppoll` with no
    ///   timeout pointer, which is exact here because this table's `ppoll`
    ///   never waits.
    ///
    /// `arch_prctl` has no generic counterpart at all and comes back as
    /// [`nr::X86_64_ARCH_PRCTL`]; so does every number this does not know,
    /// as [`nr::NATIVE`]` | nr`, which the table refuses and reports.
    fn generic(nr: u64, a: [u64; 6]) -> (u64, [u64; 6]) {
        /// `AT_FDCWD`, as the register holds it.
        const AT_FDCWD: u64 = -100i64 as u64;
        /// `AT_SYMLINK_NOFOLLOW`.
        const NOFOLLOW: u64 = 0x100;
        /// `sizeof(sigset_t)` as `ppoll` is told it.
        const SIGSET: u64 = 8;
        match nr {
            legacy::OPEN => (super::nr::OPENAT, [AT_FDCWD, a[0], a[1], a[2], 0, 0]),
            legacy::STAT => (super::nr::NEWFSTATAT, [AT_FDCWD, a[0], a[1], 0, 0, 0]),
            legacy::LSTAT => (
                super::nr::NEWFSTATAT,
                [AT_FDCWD, a[0], a[1], NOFOLLOW, 0, 0],
            ),
            legacy::ACCESS => (super::nr::FACCESSAT, [AT_FDCWD, a[0], a[1], 0, 0, 0]),
            legacy::READLINK => (super::nr::READLINKAT, [AT_FDCWD, a[0], a[1], a[2], 0, 0]),
            legacy::POLL => (super::nr::PPOLL, [a[0], a[1], 0, 0, SIGSET, 0]),
            56 => (super::nr::CLONE, [a[0], a[1], a[2], a[4], a[3], a[5]]),
            legacy::ARCH_PRCTL => (super::nr::X86_64_ARCH_PRCTL, a),
            n => match NUMBERS.iter().find(|(_, native)| *native == n) {
                Some((g, _)) => (*g, a),
                None => (super::nr::NATIVE | n, a),
            },
        }
    }

    /// `struct stat` as x86-64 lays it out (`asm/stat.h`), 144 bytes, which
    /// is *not* `asm-generic`'s: `st_nlink` is a full word and comes before
    /// `st_mode`, and `st_blksize` is a word too. Writing the generic layout
    /// here would put the mode where `nlink`'s high half is.
    fn stat(mode: u32, size: u64, ino: u64) -> Vec<u8> {
        /// The same one device `asm-generic`'s `stat_bytes` reports.
        const ST_DEV: u64 = 1;
        let mut out = vec![0u8; 144];
        out[..8].copy_from_slice(&ST_DEV.to_le_bytes());
        out[8..16].copy_from_slice(&ino.to_le_bytes());
        out[16..24].copy_from_slice(&1u64.to_le_bytes()); // st_nlink
        out[24..28].copy_from_slice(&mode.to_le_bytes());
        out[48..56].copy_from_slice(&size.to_le_bytes());
        out[56..64].copy_from_slice(&PAGE_SIZE.to_le_bytes()); // st_blksize
        out[64..72].copy_from_slice(&size.div_ceil(512).to_le_bytes());
        out
    }

    /// x86-64's system-call interface.
    ///
    /// `struct sigaction` is 32 bytes here, not 24: x86-64 has
    /// `SA_RESTORER`, and the kernel's struct carries the restorer pointer
    /// between the flags and the mask.
    const ABI: Abi = Abi {
        native,
        generic,
        stat,
        sigaction: 32,
    };

    pub(super) const ARCH: Arch = Arch {
        name: "x86_64",
        elf: Elf {
            class: Class::Elf64,
            data: Endian::Little,
            machine: EM_X86_64,
        },
        hwcap: HWCAP,
        uname: "x86_64",
        #[cfg(feature = "std")]
        suffix: "x86_64",
        start,
        asm: Asm {
            li,
            ld,
            st,
            // No load-reserved / store-conditional: see `Asm::reservation`.
            reservation: None,
            nop: &NOP,
            fpu,
            jr,
            syscall: &SYSCALL,
        },
        abi: ABI,
    };

    #[test]
    fn the_encodings_are_the_manuals() {
        // Spot checks against *Intel SDM* volume 2's tables, for the forms a
        // wrong `REX` or `ModRM` would silently turn into another register.
        assert_eq!(li(0, 1)[..2], [0x48, 0xbf], "mov rdi, imm64");
        assert_eq!(li(3, 1)[..2], [0x49, 0xba], "mov r10, imm64");
        assert_eq!(li(Asm::NR, 60).len(), 10);
        assert_eq!(ld(0, Asm::TMP), [0x48, 0x8b, 0x3b], "mov rdi, [rbx]");
        assert_eq!(st(1, 3), [0x49, 0x89, 0x32], "mov [r10], rsi");
        assert_eq!(jr(Asm::TMP), [0xff, 0xe3], "jmp rbx");
        assert_eq!(jr(4), [0x41, 0xff, 0xe0], "jmp r8");
        assert_eq!(
            mem_op(0x8b, 0, 4),
            [0x48, 0x8b, 0x04, 0x24],
            "mov rax, [rsp]"
        );
        assert_eq!(
            mem_op(0x8b, 0, 13),
            [0x49, 0x8b, 0x45, 0x00],
            "mov rax, [r13+0]"
        );
        assert_eq!(
            fpu(0),
            [0xf2, 0x48, 0x0f, 0x2a, 0xc7, 0xf2, 0x48, 0x0f, 0x2c, 0xf8],
            "cvtsi2sd xmm0, rdi; cvttsd2si rdi, xmm0"
        );
    }

    #[test]
    fn a_call_translates_to_the_generic_one_that_means_the_same() {
        // Every number round-trips, and none of them alias.
        for &(g, n) in NUMBERS {
            assert_eq!(native(g), n);
            assert_eq!(generic(n, [0; 6]).0, g, "x86-64 {n}");
        }
        // `clone`'s last two arguments swap.
        let (nr, args) = generic(56, [1, 2, 3, 4, 5, 6]);
        assert_eq!((nr, args), (super::nr::CLONE, [1, 2, 3, 5, 4, 6]));
        // The path calls gain a directory.
        let (nr, args) = generic(legacy::OPEN, [0x1000, 0o2_000_000, 0, 0, 0, 0]);
        assert_eq!(nr, super::nr::OPENAT);
        assert_eq!(args[..3], [-100i64 as u64, 0x1000, 0o2_000_000]);
        assert_eq!(generic(legacy::LSTAT, [7, 8, 0, 0, 0, 0]).1[3], 0x100);
        // `arch_prctl` is the architecture's own, and an unknown call is
        // marked rather than mistaken for a generic one: x86-64's 258 is
        // `mkdirat`, and generic 258 is RISC-V's `hwprobe`.
        assert_eq!(
            generic(legacy::ARCH_PRCTL, [0; 6]).0,
            super::nr::X86_64_ARCH_PRCTL
        );
        assert_eq!(generic(258, [0; 6]).0, super::nr::NATIVE | 258);
    }
}

/// Where entropy comes from when the journal decides to actually ask.
///
/// A boxed closure rather than a call into `host/`, because the point of the
/// exercise is that **this** is the one place a level-3 run touches the
/// outside world, and a test can therefore replace it with something that
/// panics. See [`Kernel::replay_guard`].
type Entropy = alloc::boxed::Box<dyn FnMut(usize) -> Vec<u8> + Send>;

/// A counter-based entropy source, for the runs that are not measuring
/// entropy. Deterministic on purpose: a test that wants to prove the journal
/// is the only door uses [`Kernel::replay_guard`] instead.
fn counting_entropy() -> Entropy {
    let mut n: u8 = 0;
    alloc::boxed::Box::new(move |len| {
        (0..len)
            .map(|_| {
                n = n.wrapping_add(0x9d);
                n
            })
            .collect()
    })
}

/// An open descriptor above 2: a fixed byte string and a position in it.
///
/// The bytes are settled before the descriptor exists — either rendered from
/// the guest's own state, or handed to the run in its [`Stage`] — so a
/// descriptor is a *view of something that already existed*, never a handle
/// the guest can steer at the host.
#[derive(Debug)]
struct Vfile {
    bytes: Arc<Vec<u8>>,
    pos: u64,
    /// What the guest called it, so `/proc/self/maps` can name a mapping of it.
    path: String,
    /// Whether `st_size` is the length of `bytes`.
    ///
    /// False for the generated file, where zero is what procfs itself reports
    /// and what stops stdio sizing one buffer for the whole thing; true for a
    /// staged one, where a dynamic loader reads the size and believes it.
    sized: bool,
    /// `st_ino`, and it has to be real.
    ///
    /// **A dynamic loader identifies an object by `(st_dev, st_ino)`**, so
    /// that a library reached twice under two names is loaded once. Report
    /// zero for everything, as a `struct stat` filled with zeros does, and
    /// every library in the process is the same library: glibc's `ld.so`
    /// loaded `libgcc_s.so.1`, decided `libc.so.6` was the object it already
    /// had, and failed to find `memcpy` in it — with a message about version
    /// information that says nothing about the cause. A stat field nobody
    /// reads is a stat field until somebody does.
    ino: u64,
    /// `FD_CLOEXEC`, as the guest last set it.
    ///
    /// Level 3 has no `execve`, so nothing here can ever act on it — which is
    /// exactly the argument for *storing* it rather than returning zero from
    /// `F_GETFD`. `sigaltstack`, `rt_sigaction`, `rt_sigprocmask` and `st_ino`
    /// were each a field that "nothing reads" until a program read one back
    /// and believed the answer; this is the fifth, and `openat`'s flags are
    /// the sixth.
    cloexec: bool,
}

/// The files a level-3 process may open, and the whole of them.
///
/// A guest path to bytes, **fixed before the guest executes its first
/// instruction and never added to while it runs**. This is what a dynamic
/// loader needs and it is the smallest thing that provides it: `openat` is a
/// lookup in this map, `mmap` of a descriptor copies out of the same bytes,
/// and a miss is `-ENOENT`.
///
/// It is deliberately not a directory, a root, or a path prefix, because the
/// property worth keeping is not *"the guest cannot open files"* — a dynamic
/// loader has to — but **"the guest cannot name anything the harness did not
/// already name"**. A staged map holds that: the set of openable names is an
/// argument to the run, so it is as reviewable as the argv is, and it is the
/// same shape `/proc/self/maps` already had — a name whose bytes are a
/// function of something inside the machine.
///
/// The mechanical statement of the same property: **nothing that services a
/// syscall links `std`.** [`Kernel`] and everything it calls compiles in a
/// build where `std` does not exist, so there is no `open`, no path type and
/// no filesystem for a guest pointer to reach; the one place a host file is
/// read is [`guest_binary`], in the harness, before anything is running.
/// CI's feature-combination job builds it that way on every commit —
/// `cargo test --no-default-features --features ...,usermode` — which is more
/// than a comment saying so could do.
///
/// A `BTreeMap` rather than a hash because the *order of the keys* is
/// guest-visible: `st_ino` is a path's index in this map, a dynamic loader
/// identifies an object by its inode, and a hash would number the same stage
/// differently on a different run (CLAUDE.md, "Determinism").
#[derive(Debug, Default, Clone)]
struct Stage(BTreeMap<String, Arc<Vec<u8>>>);

impl Stage {
    /// Nothing staged: the policy the static guests ran under, and still the
    /// default.
    fn empty() -> Stage {
        Stage(BTreeMap::new())
    }

    /// Stage `bytes` under the guest path `path`.
    fn with(mut self, path: &str, bytes: Vec<u8>) -> Stage {
        self.0.insert(path.to_string(), Arc::new(bytes));
        self
    }

    /// The bytes staged under `path`, if any.
    fn get(&self, path: &str) -> Option<&Arc<Vec<u8>>> {
        self.0.get(path)
    }

    /// The bytes staged under `path` and the inode number it is known by.
    ///
    /// The inode is the path's position in the map, which is a function of
    /// the stage and of nothing else — no host inode is consulted, and two
    /// runs of the same stage number the same files the same way. It starts
    /// at one so that zero can mean "not a staged file".
    fn get_with_ino(&self, path: &str) -> Option<(&Arc<Vec<u8>>, u64)> {
        let ino = self.0.keys().position(|k| k == path)? as u64 + 1;
        Some((self.0.get(path)?, ino))
    }
}

/// Everything a level-3 run is handed from outside the guest.
///
/// Three things, and the list being this short is the whole of the sandbox
/// argument: the answers a non-deterministic question gets ([`Journal`]),
/// where entropy comes from when the journal decides to actually ask, and the
/// files that exist ([`Stage`]). All three are *data*, all three are fixed
/// before the first instruction, and nothing else crosses in.
struct World {
    journal: Arc<Journal>,
    entropy: Entropy,
    stage: Stage,
}

impl World {
    /// A world with a journal, an entropy source and no files at all.
    fn new(journal: Arc<Journal>, entropy: Entropy) -> World {
        World {
            journal,
            entropy,
            stage: Stage::empty(),
        }
    }
}

/// The one path a level-3 guest may open, and the reason it is not an
/// exception to the policy: it is a description of the guest's **own** address
/// space, produced from [`UserMemory::mappings`], and no host is consulted to
/// answer it.
///
/// `usermode::mem`'s own documentation names `/proc/self/maps` as the first of
/// the three reasons the mapping bookkeeping is a list rather than a bitmap, so
/// serving it here is what that list is *for*. The static `musl` guest below
/// never asks — it finds its stack from the auxiliary vector — but a threaded
/// one does: `pthread_getattr_np` locates the main thread's stack by looking
/// for the `[stack]` line, and a caller that is refused does not fail cleanly,
/// it proceeds with a stack base it made up.
///
/// The line this draws is the one worth stating precisely: **a level-3 guest
/// may be told about itself and may not be told about the host.** That
/// distinction is checkable — everything on the answer comes from `mem` — in a
/// way that "which paths are safe" never is.
const PROC_SELF_MAPS: &str = "/proc/self/maps";

/// Render the guest's map the way `fs/proc/task_mmu.c` prints it: sixteen hex
/// digits either side of a dash, `rwxp`, then a file offset, device, inode and
/// name that are all zero here because no mapping is file backed.
fn proc_self_maps(mem: &UserMemory) -> Vec<u8> {
    let mut out = String::new();
    for m in mem.mappings() {
        // `[heap]`, `[stack]`, and the path a file mapping was made from.
        // Everything else — `elf`, `[anon]`'s siblings — is this consumer's
        // own bookkeeping and procfs would print nothing there.
        let name = if m.name.starts_with('[') || m.name.starts_with('/') {
            &m.name
        } else {
            ""
        };
        out.push_str(&format!(
            "{:016x}-{:016x} {}p 00000000 00:00 0 {}\n",
            m.base,
            m.base + m.len,
            m.prot,
            name
        ));
    }
    out.into_bytes()
}

/// One live guest thread, as the *consumer* models it.
///
/// rsemu's [`ThreadSet`] deliberately knows only that a thread is an
/// [`ExitingCore`] and when it may run; a thread id, a `clear_child_tid` word
/// and the ABI knowledge are all on this side of §2.1's line. This struct is
/// the whole of what that turned out to be.
#[derive(Debug)]
struct Task {
    thread: Arc<dyn Thread>,
    /// `set_tid_address(2)`, and `clone`'s `CLONE_CHILD_CLEARTID`: the word to
    /// zero and the futex to wake when this thread exits. Zero for "nobody is
    /// waiting", which is also its initial value.
    ///
    /// This is how `pthread_join` works and there is no other mechanism: the
    /// joiner waits on the word, and the exiting thread clears it and wakes
    /// whoever is there. Forget the wake and a threaded guest hangs at exit
    /// with every thread blocked — which is exactly what happened here first.
    clear_child_tid: u64,
    /// The alternate signal stack this thread last installed, if any.
    ///
    /// **Per thread, and finding out that it had to be is the whole reason
    /// the native trace gets run.** Held process-wide it is not obviously
    /// wrong — nothing crashes, the output is byte-identical — but the second
    /// thread's query then reads back the *first* thread's stack, concludes
    /// one is already installed, and skips installing its own. Every thread
    /// but the first silently loses its stack-overflow handler, and the trace
    /// is short by two `sigaltstack`s, one `mmap`, one `mprotect` and one
    /// `munmap` per thread. That count is how it was noticed: 130 calls here
    /// against the same program's 148 under `strace`, with identical output.
    ///
    /// It is the same defect the single-threaded proof already found once, in
    /// the same place, for a different reason — which is an argument for the
    /// method rather than about `sigaltstack`.
    altstack: Option<(u64, u64)>,
    /// The blocked-signal mask.
    ///
    /// **Per thread**, where the dispositions are per process — `clone` with
    /// `CLONE_SIGHAND` shares the handlers and gives the child a *copy* of its
    /// parent's mask — and that asymmetry is the reason the two live in
    /// different structs here rather than one place labelled "signals".
    sigmask: u64,
}

/// `sizeof(struct sigaction)` as the kernel sees it on an `asm-generic`
/// architecture with no `SA_RESTORER`: a handler pointer, a flags word and a
/// 64-bit signal mask. RISC-V and AArch64 are both of those; an architecture
/// that is not says so in [`Abi::sigaction`].
#[cfg(any(feature = "cpu-riscv", feature = "cpu-arm-a64"))]
const K_SIGACTION: usize = 24;

/// One thread parked on a futex word.
#[derive(Debug, Clone, Copy)]
struct Waiter {
    /// Who is waiting.
    thread: ThreadId,
    /// Where in the trace that thread's `FUTEX_WAIT` was recorded, so a wake
    /// can correct it from the timeout it was preloaded with.
    at: usize,
}

/// The consumer's half: file descriptors, errno, a heap, threads, and a
/// syscall table.
///
/// Everything §2.1 says is nixvm's, written out here in the smallest form that
/// runs a real binary, so rsemu's half has something to be proven against.
struct Kernel {
    /// Which architecture this process is running on. Reaches exactly two
    /// answers — `uname` and `AT_HWCAP` — which is itself the finding.
    arch: &'static Arch,
    mem: Arc<UserMemory>,
    clock: Arc<GuestClock>,
    journal: Arc<Journal>,
    entropy: Entropy,
    /// rsemu's scheduler. `clone` inserts into it, `futex` blocks and wakes in
    /// it, and `exit` removes from it.
    threads: Arc<ThreadSet>,
    /// Every live thread, by the scheduler's id. The guest's thread id *is*
    /// that id: there is one process, so there is nothing to translate.
    tasks: BTreeMap<ThreadId, Task>,
    /// Whose call is being serviced.
    current: ThreadId,
    /// The signal dispositions, as the guest supplied them: process-wide,
    /// because a level-3 process shares them across every thread.
    ///
    /// Nothing here ever *delivers* a signal — there is nothing in a level-3
    /// run to raise one — so this is a register and no more. It still has to
    /// be a real one: see [`Kernel::rt_sigaction`].
    sigactions: BTreeMap<u32, Vec<u8>>,
    /// Threads waiting on a futex word, keyed by address and in arrival order.
    ///
    /// A `BTreeMap` of `Vec`s rather than a hash of sets, because a wake of
    /// *one* waiter has to pick the same one every run or the whole journal
    /// stops replaying (CLAUDE.md, "Determinism").
    waiters: BTreeMap<u64, Vec<Waiter>>,
    /// Everything the guest wrote to fd 1.
    stdout: Vec<u8>,
    /// Everything the guest wrote to fd 2.
    stderr: Vec<u8>,
    brk_base: u64,
    brk: u64,
    /// Descriptors above 2, each a view of bytes that existed before the
    /// descriptor did: the guest's own address space, or something the
    /// harness staged. Never a host file opened on the guest's say-so — see
    /// [`Stage`].
    files: Vec<Option<Vfile>>,
    /// The files this process may open, settled before it ran.
    stage: Stage,
    /// `(number, return value)` for every call serviced, in order. The
    /// discovery tool: *implement from a trace, not from a list*.
    trace: Vec<(u64, i64)>,
    /// Numbers this stand-in refused, deduplicated, in first-asked order.
    refused: Vec<u64>,
    /// How many threads this process ever had, which is the cheapest evidence
    /// that a threaded guest actually threaded.
    spawned: u64,
}

impl Kernel {
    /// A kernel over `mem` with one thread, and a heap starting at `brk_base`.
    fn new(
        arch: &'static Arch,
        mem: Arc<UserMemory>,
        clock: Arc<GuestClock>,
        world: World,
        brk_base: u64,
        main: Arc<dyn Thread>,
    ) -> Kernel {
        let World {
            journal,
            entropy,
            stage,
        } = world;
        let threads = Arc::new(ThreadSet::new(Arc::clone(&clock)));
        let id = threads.insert(main.core());
        let mut tasks = BTreeMap::new();
        tasks.insert(
            id,
            Task {
                thread: main,
                clear_child_tid: 0,
                altstack: None,
                sigmask: 0,
            },
        );
        Kernel {
            arch,
            mem,
            clock,
            journal,
            entropy,
            threads,
            tasks,
            current: id,
            sigactions: BTreeMap::new(),
            waiters: BTreeMap::new(),
            stdout: Vec::new(),
            stderr: Vec::new(),
            brk_base,
            brk: brk_base,
            files: Vec::new(),
            stage,
            trace: Vec::new(),
            refused: Vec::new(),
            spawned: 1,
        }
    }

    /// An entropy source that panics if it is ever called.
    ///
    /// What a [`JournalMode::Replay`] run is handed, so *"the closure never
    /// runs"* is a checked property of the run rather than a claim in a doc
    /// comment.
    fn replay_guard() -> Entropy {
        alloc::boxed::Box::new(|_| {
            panic!("a replayed run reached the host for entropy — the journal is not the only door")
        })
    }

    /// Ask for `len` bytes of entropy through the journal, at the current
    /// virtual instant, tagged with what wanted them.
    fn ask_entropy(&mut self, tag: Tag, len: usize) -> Vec<u8> {
        let at = self.clock.now();
        let source = &mut self.entropy;
        self.journal
            .ask(at, tag, || {
                let bytes = source(len);
                Answer::with_bytes(bytes.len() as u64, bytes)
            })
            .expect("the journal answered")
            .bytes
    }

    /// The sixteen bytes `AT_RANDOM` points at.
    ///
    /// Asked before the guest has executed an instruction, so at virtual
    /// instant zero, and tagged with a number no syscall has: the auxiliary
    /// vector is not a syscall, and a replay that found one where it expected
    /// the other should say so rather than hand over the wrong bytes.
    fn at_random(&mut self) -> Vec<u8> {
        self.ask_entropy(Tag(u32::MAX), 16)
    }

    /// Service the call the thread `id` has just exited on. `Some(status)`
    /// when the **process** is over — which is not the same as a thread
    /// exiting, and telling those apart is most of what `exit` versus
    /// `exit_group` means.
    ///
    /// The call is read in the architecture's terms — its number, its six
    /// argument registers — and translated to `asm-generic`'s by
    /// [`Abi::generic`] before anything looks at it, so the table below is
    /// one table for every architecture.
    fn service(&mut self, id: ThreadId) -> Option<i32> {
        self.current = id;
        let t = Arc::clone(&self.tasks.get(&id).expect("the thread that ran").thread);
        let native: [u64; 6] = ::core::array::from_fn(|i| t.arg(i as u32));
        let (nr, args) = (self.arch.abi.generic)(t.nr(), native);
        self.call(id, &t, nr, args).err().flatten()
    }

    /// Carry out `asm-generic` call `nr` for thread `t`, and write its result
    /// back.
    ///
    /// `Ok` with the result when the thread carries on; `Err` when it does
    /// not, holding the process's status if the process is over too.
    fn call(
        &mut self,
        id: ThreadId,
        t: &Arc<dyn Thread>,
        nr: u64,
        args: [u64; 6],
    ) -> Result<i64, Option<i32>> {
        let t = Arc::clone(t);
        let a = |i: u32| args[i as usize];
        let ret = match nr {
            // The whole process stops, however many threads are still in it.
            nr::EXIT_GROUP => {
                self.trace.push((nr, 0));
                return Err(Some(a(0) as i32));
            }
            // One thread stops. The process outlives it unless it was the
            // last, and `main` returning is exactly that case.
            nr::EXIT => {
                self.trace.push((nr, 0));
                return Err(self.exit_thread(id, a(0) as i32));
            }
            nr::WRITE => self.write(a(0), a(1), a(2)),
            nr::WRITEV => self.writev(a(0), a(1), a(2)),
            // fd 0 is at end of file, always: there is no host to read from.
            nr::READ if a(0) == 0 => 0,
            nr::READ => self.read(a(0), a(1), a(2)),
            nr::READV => self.readv(a(0), a(1), a(2)),
            nr::PREAD64 => self.pread(a(0), a(1), a(2), a(3)),
            nr::FCNTL => self.fcntl(a(0), a(1), a(2)),
            nr::CLOSE if a(0) <= 2 => 0,
            nr::CLOSE => self.close(a(0)),
            nr::LSEEK => self.lseek(a(0), a(1) as i64, a(2)),
            nr::OPENAT => self.openat(a(1), a(2)),
            nr::BRK => self.set_brk(a(0)),
            nr::MMAP => self.mmap(a(0), a(1), a(2), a(3), a(4) as i64, a(5)),
            nr::MUNMAP => match self.mem.unmap(page_down(a(0)), page_up(a(1))) {
                Ok(()) => 0,
                Err(_) => -errno::INVAL,
            },
            nr::MPROTECT => {
                let (base, end) = (page_down(a(0)), page_up(a(0) + a(1)));
                match self.mem.protect(base, end - base, prot_of(a(2))) {
                    Ok(()) => 0,
                    Err(_) => -errno::INVAL,
                }
            }
            // A `mremap` that cannot move is a `realloc` that falls back to
            // allocate, copy and free — correct, and slower.
            nr::MREMAP => -errno::NOMEM,
            nr::MADVISE => 0,
            nr::SET_TID_ADDRESS => {
                self.task_mut().clear_child_tid = a(0);
                i64::from(id.0)
            }
            nr::SET_ROBUST_LIST => 0,
            nr::CLONE => self.clone_thread(&t, a(0), a(1), a(2), a(3), a(4)),
            nr::CLONE3 => self.clone3(&t, a(0), a(1)),
            nr::FUTEX => self.futex(a(0), a(1), a(2), a(3)),
            // The quantum already ended somewhere; giving up the rest of it is
            // this scheduler's `run_next` coming round again.
            nr::SCHED_YIELD => 0,
            nr::NANOSLEEP => self.sleep_until(a(0), false),
            nr::CLOCK_NANOSLEEP => self.sleep_until(a(2), a(1) & 1 != 0),
            nr::CLOCK_GETTIME => self.clock_gettime(a(1)),
            nr::CLOCK_GETRES => self.clock_getres(a(1)),
            nr::GETRANDOM => self.getrandom(a(0), a(1)),
            nr::UNAME => self.uname(a(0)),
            nr::FSTAT => self.fstat(a(0), a(1)),
            // Every path is answered out of the stage, and a path that is
            // not in it does not exist. See [`Stage`]: the namespace is
            // whatever the harness put in it and nothing else, so a miss is
            // `-ENOENT` rather than a permission error that invites a retry.
            nr::FACCESSAT => self.faccessat(a(1)),
            nr::NEWFSTATAT => self.newfstatat(a(1), a(2)),
            // Nothing staged is a symbolic link, and `/proc/self/exe` is a
            // question about a host path this process does not have.
            nr::READLINKAT => -errno::NOENT,
            nr::IOCTL => -errno::NOTTY,
            // The standard descriptors exist and nothing is ready. The caller
            // supplied a zeroed `revents` array and it stays that way.
            nr::PPOLL => 0,
            nr::RT_SIGACTION => self.rt_sigaction(a(0), a(1), a(2)),
            nr::RT_SIGPROCMASK => self.rt_sigprocmask(a(0), a(1), a(2)),
            nr::SIGALTSTACK => self.sigaltstack(a(0), a(1)),
            nr::TGKILL | nr::TKILL => 0,
            nr::PRLIMIT64 => 0,
            nr::SCHED_GETAFFINITY => self.sched_getaffinity(a(1), a(2)),
            nr::MEMBARRIER => self.membarrier(),
            nr::GETPID => 1,
            // The guest's thread id **is** the scheduler's, because there is
            // one process and therefore nothing to translate. That is only
            // honest while ids are never reused, which `ThreadSet` promises.
            nr::GETTID => i64::from(id.0),
            nr::GETPPID => 0,
            nr::GETUID | nr::GETEUID | nr::GETGID | nr::GETEGID => 0,
            nr::RSEQ => -errno::NOSYS,
            // glibc's RISC-V `ld.so` asks the kernel which extensions the hart
            // has before it picks an ifunc for `memcpy` and its neighbours
            // (`Documentation/arch/riscv/hwprobe.rst`). `-ENOSYS` is what a
            // kernel older than 6.4 says and glibc falls back to `AT_HWCAP`,
            // which this consumer already answers honestly — so the fallback
            // is the *accurate* path here rather than a degraded one, and
            // implementing the call would mean inventing a second, richer
            // description of a core that already describes itself once.
            nr::RISCV_HWPROBE if self.arch.elf.machine == EM_RISCV => -errno::NOSYS,
            // x86-64 sets its thread pointer through the kernel, because
            // `FS.base` is a model-specific register user mode cannot write
            // (`WRFSBASE` exists, but only once a kernel has set
            // `CR4.FSGSBASE`, and neither libc assumes it). `ARCH_SET_FS` is
            // the whole of what musl and glibc start with; everything else —
            // `ARCH_GET_FS`, the CET and AMX queries newer glibc makes — gets
            // the `-EINVAL` a kernel without the feature gives, and both libcs
            // carry on.
            nr::X86_64_ARCH_PRCTL if self.arch.elf.machine == EM_X86_64 => {
                /// `ARCH_SET_FS`, from `asm/prctl.h`.
                const ARCH_SET_FS: u64 = 0x1002;
                if a(0) == ARCH_SET_FS {
                    t.set_tls(a(1));
                    0
                } else {
                    -errno::INVAL
                }
            }
            other => {
                if !self.refused.contains(&other) {
                    self.refused.push(other);
                }
                -errno::NOSYS
            }
        };
        self.trace.push((nr, ret));
        t.set_ret(ret);
        Ok(ret)
    }

    /// The current thread's bookkeeping.
    fn task_mut(&mut self) -> &mut Task {
        let id = self.current;
        self.tasks.get_mut(&id).expect("the thread that ran")
    }

    /// Ask for `nr` with `args` on behalf of the current thread, and report
    /// what it was told.
    ///
    /// The test-side spelling of an `ecall`, with no guest under it. `nr`
    /// and `args` are `asm-generic`'s whatever the architecture, because the
    /// question is about the table and not about [`Abi::generic`] — which
    /// has tests of its own.
    fn ask(&mut self, nr: u64, args: &[u64]) -> i64 {
        let id = self.current;
        let t = Arc::clone(&self.tasks[&id].thread);
        let mut all = [0u64; 6];
        all[..args.len()].copy_from_slice(args);
        self.call(id, &t, nr, all)
            .unwrap_or_else(|_| panic!("call {nr} ended the thread"))
    }

    /// The process's first thread, which is the only one that exists before
    /// the guest has run an instruction.
    fn main_thread(&self) -> Arc<dyn Thread> {
        Arc::clone(
            &self
                .tasks
                .values()
                .next()
                .expect("a process has a thread")
                .thread,
        )
    }

    /// The instruction word at `pc`, and where in the image it is.
    ///
    /// Both halves are needed and neither is enough: the encoding is what a
    /// CPU core's maintainer decodes, and the object plus offset is what a
    /// `objdump` of the guest is indexed by. RISC-V's compressed encodings are
    /// sixteen bits, so the halfword is reported too rather than leaving the
    /// reader to work out which half of the word to look at.
    fn encoding_at(&self, pc: u64) -> String {
        let mut word = [0u8; 4];
        if self.mem.read_bytes(pc, &mut word).is_err() {
            return "and nothing is mapped there".to_string();
        }
        let w = u32::from_le_bytes(word);
        format!(
            "encoded {w:#010x} (or {:#06x} compressed)",
            (w & 0xffff) as u16
        )
    }

    /// Everything worth knowing when a run stops for the wrong reason.
    ///
    /// A trace tail and the state of every thread. Both earn their place: the
    /// trace is how this module was written at all, and with more than one
    /// thread *"which one is stuck and on what"* is the first question and was
    /// unanswerable without it.
    fn diagnose(&self, what: &str) -> String {
        let mut out = format!(
            "{what}, on {} after {} syscall(s) and {} tick(s)",
            self.arch.name,
            self.trace.len(),
            self.clock.ticks()
        );
        for (id, task) in &self.tasks {
            let waiting = self
                .waiters
                .iter()
                .find(|(_, q)| q.iter().any(|w| w.thread == *id))
                .map(|(addr, _)| *addr);
            // Which mapping the thread is in, and how far into it. With a
            // dynamic loader in the process this is the first question and a
            // bare program counter cannot answer it: the code came from three
            // objects somebody else placed. It is one line because
            // `UserMemory::mapping_at` is already there.
            let pc = task.thread.pc();
            let object = self
                .mem
                .mapping_at(pc)
                .map(|m| format!(" in {} + {:#x}", m.name, pc - m.base))
                .unwrap_or_else(|| " in nothing mapped".to_string());
            out.push_str(&format!(
                "\n  thread {} at pc {pc:#x}{object}: {:?}{}",
                id.0,
                self.threads.state(*id).unwrap_or(ThreadState::Runnable),
                match waiting {
                    Some(addr) => format!(" on the futex at {addr:#x}"),
                    None => String::new(),
                }
            ));
        }
        out.push_str(&format!(
            "\n  last calls: {:?}",
            &self.trace[self.trace.len().saturating_sub(12)..]
        ));
        out
    }

    /// A thread exits.
    ///
    /// Returns the process's status only if this was the last thread, which is
    /// what makes `main` returning end the run without anything special being
    /// said about the main thread. It is not special: it is the one that has
    /// nobody left to outlive it.
    fn exit_thread(&mut self, id: ThreadId, status: i32) -> Option<i32> {
        // `CLONE_CHILD_CLEARTID` / `set_tid_address`: zero the word and wake
        // whoever is waiting on it. **This is the whole of `pthread_join`** —
        // the joiner is blocked on a futex over exactly this word — and it has
        // to happen before the thread leaves the set, or the joiner waits for
        // a thread that is already gone.
        let word = self.tasks.get(&id).map_or(0, |t| t.clear_child_tid);
        if word != 0 {
            let _ = self.mem.write_bytes(word, &0u32.to_le_bytes());
            self.wake(word, u64::from(u32::MAX));
        }
        self.tasks.remove(&id);
        self.threads.remove(id);
        self.forget_waiter(id);
        if self.tasks.is_empty() {
            Some(status)
        } else {
            None
        }
    }

    /// `clone(flags, stack, ptid, tls, ctid)` — a new thread of this process.
    ///
    /// **The argument order is the one an architecture selecting
    /// `CONFIG_CLONE_BACKWARDS` gets**, which RISC-V, AArch64 and x86-64 all
    /// do. It is not the order `clone(2)` documents for the libc wrapper, and
    /// swapping `tls` with `ctid` produces a guest that starts its first
    /// thread and faults inside its first thread-local access — a symptom
    /// several removes from the cause. The host `strace` of the same program
    /// prints the fields by name, which is how it was settled rather than
    /// guessed.
    fn clone_thread(
        &mut self,
        parent: &Arc<dyn Thread>,
        flags: u64,
        stack: u64,
        ptid: u64,
        tls: u64,
        ctid: u64,
    ) -> i64 {
        const THREAD: u64 = cl::VM | cl::THREAD | cl::SIGHAND;
        if flags & THREAD != THREAD || stack == 0 {
            // A `fork` makes a *process*, and this stand-in has one. rsemu's
            // half is already there — `UserMemory::duplicate` shares every
            // range copy-on-write and `resolve_write_fault` breaks it — so
            // what is missing is the process model, which §2.1 puts on this
            // side of the line and which nothing here has needed.
            return -errno::INVAL;
        }
        let inherited = self.tasks[&self.current].sigmask;
        let child = parent.spawn(stack);
        if flags & cl::SETTLS != 0 {
            child.set_tls(tls);
        }
        let id = self.threads.insert(child.core());
        let tid = id.0;
        if flags & cl::PARENT_SETTID != 0 && self.mem.write_bytes(ptid, &tid.to_le_bytes()).is_err()
        {
            self.threads.remove(id);
            return -errno::INVAL;
        }
        if flags & cl::CHILD_SETTID != 0 && self.mem.write_bytes(ctid, &tid.to_le_bytes()).is_err()
        {
            self.threads.remove(id);
            return -errno::INVAL;
        }
        self.tasks.insert(
            id,
            Task {
                thread: child,
                clear_child_tid: if flags & cl::CHILD_CLEARTID != 0 {
                    ctid
                } else {
                    0
                },
                // A new thread has no alternate signal stack. Linux does not
                // inherit one across `clone`, and a libc that was told it had
                // one would not install its own.
                altstack: None,
                // The mask, by contrast, *is* inherited — which is what
                // `pthread_create` relies on when it blocks everything around
                // the clone and the child unblocks in its own start routine.
                sigmask: inherited,
            },
        );
        self.spawned += 1;
        i64::from(tid)
    }

    /// `clone3(&clone_args, size)` — the same thread, described by a struct.
    ///
    /// glibc's `pthread_create` asks for this **first** and falls back to
    /// `clone` on `-ENOSYS`; musl never asks at all. That fallback is why a
    /// threaded glibc guest produced the right answer while this was refused,
    /// and why the refusal is the only thing that said so — the output was
    /// already correct. Implementing it keeps a glibc guest on the path it
    /// was built for instead of on its compatibility path, and leaves the
    /// legacy five-register form exercised by every musl guest.
    ///
    /// It is also the only call in this table whose **arguments are in guest
    /// memory** rather than in registers, so it is the only one where a
    /// level-3 kernel has to read a structure out of the address space it is
    /// servicing before it can act.
    ///
    /// `include/uapi/linux/sched.h`. `CLONE_ARGS_SIZE_VER0` is 64 bytes, the
    /// prefix through `tls`, and later kernels appended `set_tid`,
    /// `set_tid_size` and `cgroup` behind larger sizes. A shorter struct is
    /// `-EINVAL`; a longer one is read up to what is understood, which is what
    /// makes the field a version number rather than a length check.
    fn clone3(&mut self, parent: &Arc<dyn Thread>, uargs: u64, size: u64) -> i64 {
        /// `CLONE_ARGS_SIZE_VER0`, which is every field a *thread* needs.
        const VER0: usize = 64;
        if size < VER0 as u64 {
            return -errno::INVAL;
        }
        let mut buf = [0u8; VER0];
        if self.mem.read_bytes(uargs, &mut buf).is_err() {
            return -errno::FAULT;
        }
        let field = |i: usize| {
            let mut b = [0u8; 8];
            b.copy_from_slice(&buf[i * 8..i * 8 + 8]);
            u64::from_le_bytes(b)
        };
        let (flags, child_tid, parent_tid) = (field(0), field(2), field(3));
        let (stack, stack_size, tls) = (field(5), field(6), field(7));
        // `clone` is handed the stack's *top*; `clone3` is handed its bottom
        // and a length, because a struct can carry both and five registers
        // cannot. A sum that wraps is a caller error rather than a stack.
        let Some(top) = stack.checked_add(stack_size) else {
            return -errno::INVAL;
        };
        // `CLONE_CHILD_SETTID` and `CLONE_CHILD_CLEARTID` share one field here
        // exactly as they share one register there, so the flag test inside
        // `clone_thread` is the same test.
        self.clone_thread(parent, flags, top, parent_tid, tls, child_tid)
    }

    /// `futex(uaddr, op, val, timeout)`, the two operations a threaded libc
    /// actually uses.
    ///
    /// Every futex here is private, because a level-3 process is alone in its
    /// address space, so `FUTEX_PRIVATE_FLAG` is masked off rather than
    /// checked. `FUTEX_CLOCK_REALTIME` likewise: there is one clock and it is
    /// virtual.
    fn futex(&mut self, uaddr: u64, op: u64, val: u64, timeout: u64) -> i64 {
        match op & !(fx::PRIVATE_FLAG | fx::CLOCK_REALTIME) {
            fx::WAIT => self.futex_wait(uaddr, val as u32, timeout, false),
            fx::WAIT_BITSET => self.futex_wait(uaddr, val as u32, timeout, true),
            fx::WAKE | fx::WAKE_BITSET => self.wake(uaddr, val),
            other => {
                let refused = 0x1_0000 | other;
                if !self.refused.contains(&refused) {
                    self.refused.push(refused);
                }
                -errno::NOSYS
            }
        }
    }

    /// `FUTEX_WAIT`: sleep while the word still holds `val`.
    ///
    /// The compare and the block are one step here because nothing else runs
    /// in between — a level-3 run has one thread executing at a time — which
    /// is the property that makes the classic lost-wakeup race impossible in
    /// this scheduler rather than merely unlikely.
    fn futex_wait(&mut self, uaddr: u64, val: u32, timeout: u64, absolute: bool) -> i64 {
        let mut seen = [0u8; 4];
        if self.mem.read_bytes(uaddr, &mut seen).is_err() {
            return -errno::INVAL;
        }
        if u32::from_le_bytes(seen) != val {
            return -errno::AGAIN;
        }
        let deadline = if timeout == 0 {
            None
        } else {
            match self.timespec(timeout) {
                Some(nanos) if absolute => Some(GlobalTime::from_nanos(nanos)),
                Some(nanos) => Some(
                    self.clock
                        .now()
                        .saturating_add(GlobalTime::from_nanos(nanos)),
                ),
                None => return -errno::INVAL,
            }
        };
        let id = self.current;
        self.waiters.entry(uaddr).or_default().push(Waiter {
            thread: id,
            at: self.trace.len(),
        });
        self.threads.block(id, deadline);
        // Preload the answer a wait that is *never* woken gets. A [`wake`]
        // overwrites both this register and the trace entry; a deadline that
        // fires leaves them, and the thread resumes with `-ETIMEDOUT` already
        // in place. That is what lets the consumer stay out of rsemu's way:
        // `ThreadSet` does not have to say *why* a thread became runnable,
        // because the two answers were written at the two moments they became
        // true.
        if deadline.is_some() {
            -errno::TIMEDOUT
        } else {
            0
        }
    }

    /// `FUTEX_WAKE`: make up to `count` waiters on `uaddr` runnable.
    ///
    /// In arrival order, which is a choice and has to be one: waking "some"
    /// waiter is what the kernel promises, and a consumer that picked by hash
    /// order would have a replay that diverges the first time two threads
    /// wait on the same lock.
    fn wake(&mut self, uaddr: u64, count: u64) -> i64 {
        let mut woken = Vec::new();
        if let Some(queue) = self.waiters.get_mut(&uaddr) {
            let take = (count as usize).min(queue.len());
            woken.extend(queue.drain(..take));
            if queue.is_empty() {
                self.waiters.remove(&uaddr);
            }
        }
        for w in &woken {
            self.threads.wake(w.thread);
            if let Some(task) = self.tasks.get(&w.thread) {
                task.thread.set_ret(0);
            }
            // Correct the trace as well as the register. A trace that says a
            // wait timed out when it was woken is worse than no trace: it is
            // the artefact the whole method depends on. (There is no entry
            // when a test drove `futex` directly rather than through a
            // guest's `ecall`, which is why this is a `get_mut`.)
            if let Some(slot) = self.trace.get_mut(w.at) {
                *slot = (nr::FUTEX, 0);
            }
        }
        woken.len() as i64
    }

    /// Take a thread off every wait queue, because it has exited.
    fn forget_waiter(&mut self, id: ThreadId) {
        self.waiters.retain(|_, queue| {
            queue.retain(|w| w.thread != id);
            !queue.is_empty()
        });
    }

    /// `nanosleep` / `clock_nanosleep`: block until a virtual instant.
    ///
    /// No host sleeps: [`ThreadSet`] jumps virtual time to the earliest
    /// deadline when nothing is runnable, so a guest that sleeps a second
    /// costs nothing and lands on the same instruction every run.
    fn sleep_until(&mut self, ts: u64, absolute: bool) -> i64 {
        let Some(nanos) = self.timespec(ts) else {
            return -errno::INVAL;
        };
        let now = self.clock.now();
        let at = if absolute {
            GlobalTime::from_nanos(nanos)
        } else {
            now.saturating_add(GlobalTime::from_nanos(nanos))
        };
        if at <= now {
            return 0;
        }
        self.threads.block(self.current, Some(at));
        0
    }

    /// Read a `struct timespec` and report it in nanoseconds.
    fn timespec(&self, at: u64) -> Option<u64> {
        let mut buf = [0u8; 16];
        self.mem.read_bytes(at, &mut buf).ok()?;
        let secs = u64::from_le_bytes(buf[..8].try_into().unwrap());
        let nanos = u64::from_le_bytes(buf[8..].try_into().unwrap());
        if nanos >= 1_000_000_000 {
            return None;
        }
        secs.checked_mul(1_000_000_000)?.checked_add(nanos)
    }

    /// `membarrier(MEMBARRIER_CMD_QUERY, ...)` and every other command.
    ///
    /// Zero is the honest answer to the query — this build supports no
    /// command — and it is also the honest answer to an actual barrier: one
    /// guest thread executes at a time, so every store a thread made is
    /// visible to every other before either of them runs again.
    fn membarrier(&mut self) -> i64 {
        0
    }

    /// Read a NUL-terminated path out of guest memory, bounded.
    ///
    /// Bounded because the guest chose the pointer: a level-3 kernel that
    /// scans until it finds a zero is a level-3 kernel a guest can hang.
    fn path_at(&self, mut at: u64) -> Option<String> {
        let mut out = Vec::new();
        while out.len() < 4096 {
            let mut b = [0u8; 1];
            self.mem.read_bytes(at, &mut b).ok()?;
            if b[0] == 0 {
                return String::from_utf8(out).ok();
            }
            out.push(b[0]);
            at += 1;
        }
        None
    }

    /// The bytes behind a path, or nothing.
    ///
    /// The single place a name becomes content, so the policy is one function
    /// rather than a rule repeated at four call sites: the generated file,
    /// which is the guest's own map; the stage, which the harness fixed before
    /// the run; and otherwise there is no such file.
    fn resolve(&self, path: &str) -> Option<(Arc<Vec<u8>>, bool, u64)> {
        if path == PROC_SELF_MAPS {
            return Some((Arc::new(proc_self_maps(&self.mem)), false, 0));
        }
        self.stage
            .get_with_ino(path)
            .map(|(b, ino)| (Arc::clone(b), true, ino))
    }

    /// `openat(dirfd, path, flags, mode)`.
    ///
    /// **The flags are read**, and that is the defect shape this module keeps
    /// finding, one call along. They used to be ignored, so a guest that asked
    /// for `O_RDWR | O_CREAT` on a staged file was handed a read-only
    /// descriptor and told nothing — and would find out at its first `write`,
    /// with an `-EBADF` that says the descriptor is invalid rather than that
    /// the file cannot be written. SQLite opens a database read-write, falls
    /// back to read-only when that is refused, and its whole read-only mode
    /// hangs off which of the two answers it got. A `-EROFS` here is the
    /// namespace describing itself; a lie followed by `-EBADF` is not.
    fn openat(&mut self, path: u64, flags: u64) -> i64 {
        let Some(path) = self.path_at(path) else {
            return -errno::NOENT;
        };
        let Some((bytes, sized, ino)) = self.resolve(&path) else {
            return -errno::NOENT;
        };
        if flags & o::ACCMODE != 0 || flags & (o::CREAT | o::TRUNC) != 0 {
            return -errno::ROFS;
        }
        let file = Vfile {
            bytes,
            pos: 0,
            path,
            sized,
            ino,
            cloexec: flags & o::CLOEXEC != 0,
        };
        let slot = match self.files.iter().position(Option::is_none) {
            Some(i) => i,
            None => {
                self.files.push(None);
                self.files.len() - 1
            }
        };
        self.files[slot] = Some(file);
        slot as i64 + 3
    }

    /// `faccessat(dirfd, path, mode, flags)`: does it exist, and may it be
    /// read.
    ///
    /// Every staged file is readable and none is writable or executable, so
    /// the only question this can answer differently is existence — which is
    /// the only one a dynamic loader asks it.
    fn faccessat(&mut self, path: u64) -> i64 {
        match self.path_at(path).as_deref().and_then(|p| self.resolve(p)) {
            Some(_) => 0,
            None => -errno::NOENT,
        }
    }

    /// `newfstatat(dirfd, path, statbuf, flags)`.
    fn newfstatat(&mut self, path: u64, buf: u64) -> i64 {
        const S_IFREG: u32 = 0o100_000;
        let Some((bytes, sized, ino)) = self.path_at(path).as_deref().and_then(|p| self.resolve(p))
        else {
            return -errno::NOENT;
        };
        let size = if sized { bytes.len() as u64 } else { 0 };
        match self
            .mem
            .write_bytes(buf, &(self.arch.abi.stat)(S_IFREG | 0o444, size, ino))
        {
            Ok(()) => 0,
            Err(_) => -errno::INVAL,
        }
    }

    fn file(&mut self, fd: u64) -> Option<&mut Vfile> {
        let index = fd.checked_sub(3)? as usize;
        self.files.get_mut(index)?.as_mut()
    }

    fn read(&mut self, fd: u64, buf: u64, len: u64) -> i64 {
        let Some(file) = self.file(fd) else {
            return -errno::BADF;
        };
        let start = file.pos.min(file.bytes.len() as u64);
        let n = len.min(file.bytes.len() as u64 - start);
        let bytes = file.bytes[start as usize..(start + n) as usize].to_vec();
        match self.mem.write_bytes(buf, &bytes) {
            Ok(()) => {
                self.file(fd).expect("still open").pos = start + n;
                n as i64
            }
            Err(_) => -errno::INVAL,
        }
    }

    /// `pread64(fd, buf, len, offset)`: read at an absolute offset and **do
    /// not move the position**.
    ///
    /// That second half is the whole of why it is a separate call, and the
    /// whole of why implementing it as `lseek`-then-`read` would be wrong:
    /// SQLite issues a `pread` for a page while a `read`-based cursor is
    /// elsewhere in the same descriptor, and a `pread` that moved the position
    /// would corrupt the other one silently.
    fn pread(&mut self, fd: u64, buf: u64, len: u64, offset: u64) -> i64 {
        let Some(file) = self.file(fd) else {
            return -errno::BADF;
        };
        let start = offset.min(file.bytes.len() as u64);
        let n = len.min(file.bytes.len() as u64 - start);
        let bytes = file.bytes[start as usize..(start + n) as usize].to_vec();
        match self.mem.write_bytes(buf, &bytes) {
            Ok(()) => n as i64,
            Err(_) => -errno::INVAL,
        }
    }

    /// `readv(fd, iov, count)`, the mirror of [`writev`](Kernel::writev).
    ///
    /// **Every C program that reads a file through stdio needs this**, and no
    /// Rust guest did — `std::fs::File::read` is a plain `read`, while musl's
    /// `__stdio_read` fills the `FILE`'s own buffer and the caller's in one
    /// `readv`. That is why the first third-party C program to open a file
    /// found it and three Rust ones had not: the gap was in the half of the
    /// ABI our own guests happened not to use.
    ///
    /// A short read ends the scatter rather than continuing into the next
    /// buffer, because that is what the kernel does and what a caller that
    /// compares the total against the last `iov_len` is relying on.
    fn readv(&mut self, fd: u64, iov: u64, count: u64) -> i64 {
        let mut total = 0i64;
        for i in 0..count {
            let base = iov + i * 16;
            let (Ok(ptr), Ok(len)) = (self.mem.read_u64(base), self.mem.read_u64(base + 8)) else {
                return -errno::INVAL;
            };
            if len == 0 {
                continue;
            }
            // fd 0 is at end of file, always, exactly as `read` of it is.
            let n = if fd == 0 { 0 } else { self.read(fd, ptr, len) };
            if n < 0 {
                return if total > 0 { total } else { n };
            }
            total += n;
            if (n as u64) < len {
                break;
            }
        }
        total
    }

    /// `fcntl(fd, cmd, arg)`.
    ///
    /// Two groups, and they are here for different reasons.
    ///
    /// The **descriptor flags** are the `sigaltstack` lesson again: `F_SETFD`
    /// of `FD_CLOEXEC` is what every careful `open` does immediately
    /// afterwards, and a `F_GETFD` that answered zero would tell a caller its
    /// own `F_SETFD` had not taken. Level 3 has no `execve` for the flag to
    /// mean anything to, which is the argument for storing it rather than
    /// against.
    ///
    /// The **locks** are granted, and that is honest rather than lax: a
    /// level-3 process is alone — there is no second opener of a staged file
    /// and no host file underneath one — so no lock can conflict and
    /// `F_GETLK` genuinely has `F_UNLCK` to report. Refusing them instead cost
    /// a real program its whole run: SQLite takes a shared lock on a database
    /// before reading it and turns an `-ENOSYS` there into "disk I/O error".
    fn fcntl(&mut self, fd: u64, cmd: u64, arg: u64) -> i64 {
        /// `struct flock` on every 64-bit `asm-generic` architecture:
        /// `l_type`, `l_whence`, padding, `l_start`, `l_len`, `l_pid`.
        const FLOCK: usize = 32;
        match cmd {
            fc::GETFD => match fd {
                0..=2 => 0,
                _ => match self.file(fd) {
                    Some(f) => i64::from(f.cloexec) * fc::CLOEXEC as i64,
                    None => -errno::BADF,
                },
            },
            fc::SETFD => match fd {
                0..=2 => 0,
                _ => match self.file(fd) {
                    Some(f) => {
                        f.cloexec = arg & fc::CLOEXEC != 0;
                        0
                    }
                    None => -errno::BADF,
                },
            },
            // Everything openable here is read-only, so the access mode is the
            // one thing this can honestly report.
            fc::GETFL => match fd {
                0..=2 => 0,
                _ if self.file(fd).is_some() => 0,
                _ => -errno::BADF,
            },
            fc::SETFL => match fd {
                0..=2 => 0,
                _ if self.file(fd).is_some() => 0,
                _ => -errno::BADF,
            },
            fc::SETLK | fc::SETLKW => match fd {
                0..=2 => 0,
                _ if self.file(fd).is_some() => 0,
                _ => -errno::BADF,
            },
            fc::GETLK => {
                if fd > 2 && self.file(fd).is_none() {
                    return -errno::BADF;
                }
                let mut buf = [0u8; FLOCK];
                if self.mem.read_bytes(arg, &mut buf).is_err() {
                    return -errno::INVAL;
                }
                buf[..2].copy_from_slice(&fc::UNLCK.to_le_bytes());
                match self.mem.write_bytes(arg, &buf) {
                    Ok(()) => 0,
                    Err(_) => -errno::INVAL,
                }
            }
            // A command this stand-in does not know is *refused*, and it says
            // which one — the same shape `futex` uses for an operation it does
            // not have. A multiplexer that answered `-EINVAL` for everything
            // it had not implemented would hide the next gap behind a number
            // that is already in the table.
            other => {
                let refused = 0x2_0000 | other;
                if !self.refused.contains(&refused) {
                    self.refused.push(refused);
                }
                -errno::INVAL
            }
        }
    }

    fn lseek(&mut self, fd: u64, offset: i64, whence: u64) -> i64 {
        let Some(file) = self.file(fd) else {
            return -errno::BADF;
        };
        let end = file.bytes.len() as i64;
        let base = match whence {
            0 => 0,
            1 => file.pos as i64,
            2 => end,
            _ => return -errno::INVAL,
        };
        let Some(pos) = base.checked_add(offset).filter(|p| *p >= 0) else {
            return -errno::INVAL;
        };
        file.pos = pos as u64;
        pos
    }

    fn close(&mut self, fd: u64) -> i64 {
        match fd
            .checked_sub(3)
            .and_then(|i| self.files.get_mut(i as usize))
        {
            Some(slot @ Some(_)) => {
                *slot = None;
                0
            }
            _ => -errno::BADF,
        }
    }

    fn write(&mut self, fd: u64, buf: u64, len: u64) -> i64 {
        if !matches!(fd, 1 | 2) {
            return -errno::BADF;
        }
        let mut bytes = vec![0u8; len as usize];
        if self.mem.read_bytes(buf, &mut bytes).is_err() {
            return -errno::INVAL;
        }
        if fd == 1 {
            self.stdout.extend_from_slice(&bytes);
        } else {
            self.stderr.extend_from_slice(&bytes);
        }
        len as i64
    }

    fn writev(&mut self, fd: u64, iov: u64, count: u64) -> i64 {
        if !matches!(fd, 1 | 2) {
            return -errno::BADF;
        }
        let mut total = 0i64;
        for i in 0..count {
            let base = iov + i * 16;
            let (Ok(ptr), Ok(len)) = (self.mem.read_u64(base), self.mem.read_u64(base + 8)) else {
                return -errno::INVAL;
            };
            if len == 0 {
                continue;
            }
            let n = self.write(fd, ptr, len);
            if n < 0 {
                return if total > 0 { total } else { n };
            }
            total += n;
        }
        total
    }

    fn set_brk(&mut self, want: u64) -> i64 {
        if want < self.brk_base {
            return self.brk as i64;
        }
        let (have, need) = (page_up(self.brk), page_up(want));
        if need > have
            && self
                .mem
                .map_at(have, need - have, Prot::RW, "[heap]")
                .is_err()
        {
            return self.brk as i64;
        }
        if need < have {
            let _ = self.mem.unmap(need, have - need);
        }
        self.brk = want;
        want as i64
    }

    /// `mmap(addr, len, prot, flags, fd, offset)`.
    ///
    /// A file mapping is served out of the descriptor's own bytes — the same
    /// bytes `read` would return, which came from the [`Stage`] — by copying
    /// them into fresh anonymous pages. That is exactly `MAP_PRIVATE`'s
    /// meaning and there is nothing to be lazy about: every mapping here is
    /// private, so a copy-on-write that is never shared with anybody is a
    /// copy. `MAP_SHARED` of a file is refused, because a store to one has to
    /// go somewhere and there is nowhere for it to go.
    ///
    /// This is the syscall a dynamic loader spends its time in: it maps a
    /// library's whole span, then `MAP_FIXED`es each segment into it at the
    /// right protection. Both shapes come through here.
    fn mmap(&mut self, addr: u64, len: u64, prot: u64, flags: u64, fd: i64, offset: u64) -> i64 {
        let len = page_up(len);
        if len == 0 {
            return -errno::INVAL;
        }
        let want = prot_of(prot);
        let backing = if flags & mm::MAP_ANONYMOUS != 0 {
            None
        } else if flags & mm::MAP_SHARED != 0 {
            return -errno::NODEV;
        } else if fd < 0 {
            return -errno::BADF;
        } else if !offset.is_multiple_of(PAGE_SIZE) {
            // Linux refuses a file mapping whose offset is not page aligned,
            // and a loader that got one wrong would otherwise be handed a
            // library shifted by a few bytes and fault somewhere else.
            return -errno::INVAL;
        } else {
            match self.file(fd as u64) {
                Some(f) => Some((Arc::clone(&f.bytes), f.path.clone())),
                None => return -errno::BADF,
            }
        };
        // Filling needs the pages writable whatever the guest asked for; the
        // protection it asked for is applied afterwards. `init_bytes` is the
        // loader-shaped write for the same reason it is in `load`.
        let initial = match &backing {
            Some(_) => want.union(Prot::WRITE),
            None => want,
        };
        let name = match &backing {
            Some((_, path)) => path.as_str(),
            None => "[anon]",
        };
        let base = if flags & mm::MAP_FIXED != 0 && addr != 0 {
            let base = page_down(addr);
            if self.mem.map_at(base, len, initial, name).is_err() {
                return -errno::INVAL;
            }
            base
        } else {
            match self.mem.map(len, initial, name) {
                Ok(base) => base,
                Err(_) => return -errno::NOMEM,
            }
        };
        if let Some((bytes, _)) = backing {
            let from = (offset as usize).min(bytes.len());
            let take = ((len as usize).min(bytes.len() - from)) as u64;
            if take > 0
                && self
                    .mem
                    .init_bytes(base, &bytes[from..from + take as usize])
                    .is_err()
            {
                let _ = self.mem.unmap(base, len);
                return -errno::INVAL;
            }
            if initial != want && self.mem.protect(base, len, want).is_err() {
                let _ = self.mem.unmap(base, len);
                return -errno::INVAL;
            }
        }
        base as i64
    }

    fn clock_gettime(&mut self, ts: u64) -> i64 {
        // Virtual time, and therefore *not* a journal question — the whole
        // reason `usermode::clock` exists (`ROADMAP.md` §0, phase 5b).
        let nanos = self.clock.nanos();
        let mut buf = [0u8; 16];
        buf[..8].copy_from_slice(&(nanos / 1_000_000_000).to_le_bytes());
        buf[8..].copy_from_slice(&(nanos % 1_000_000_000).to_le_bytes());
        match self.mem.write_bytes(ts, &buf) {
            Ok(()) => 0,
            Err(_) => -errno::INVAL,
        }
    }

    /// `clock_getres`: one nanosecond, which is what [`GuestClock`]'s default
    /// rate actually resolves and therefore not a rounded-up claim.
    fn clock_getres(&mut self, ts: u64) -> i64 {
        let mut buf = [0u8; 16];
        buf[8..].copy_from_slice(&1u64.to_le_bytes());
        match self.mem.write_bytes(ts, &buf) {
            Ok(()) => 0,
            Err(_) => -errno::INVAL,
        }
    }

    fn getrandom(&mut self, buf: u64, len: u64) -> i64 {
        let bytes = self.ask_entropy(Tag(nr::GETRANDOM as u32), len as usize);
        match self.mem.write_bytes(buf, &bytes) {
            Ok(()) => bytes.len() as i64,
            Err(_) => -errno::INVAL,
        }
    }

    fn uname(&mut self, buf: u64) -> i64 {
        // Six 65-byte fields, as `struct utsname` has had since Linux 1.0.
        let mut out = vec![0u8; 6 * 65];
        let fields = [
            "Linux",
            "rsemu",
            "6.12.0-rsemu-usermode",
            "#1 rsemu level 3",
            self.arch.uname,
            "(none)",
        ];
        for (i, field) in fields.iter().enumerate() {
            out[i * 65..i * 65 + field.len()].copy_from_slice(field.as_bytes());
        }
        match self.mem.write_bytes(buf, &out) {
            Ok(()) => 0,
            Err(_) => -errno::INVAL,
        }
    }

    fn fstat(&mut self, fd: u64, buf: u64) -> i64 {
        const S_IFCHR: u32 = 0o020_000;
        const S_IFREG: u32 = 0o100_000;
        let (mode, size, ino) = if fd <= 2 {
            (S_IFCHR | 0o620, 0, 0)
        } else if let Some(f) = self.file(fd) {
            // Size zero for the generated file, exactly as procfs reports it:
            // a file whose contents are produced on the way out has no length
            // until it is read, and stdio must not try to allocate one buffer
            // for the whole thing. A staged file *does* have a length, and a
            // dynamic loader reads it and believes it.
            let size = if f.sized { f.bytes.len() as u64 } else { 0 };
            (S_IFREG | 0o444, size, f.ino)
        } else {
            return -errno::BADF;
        };
        match self
            .mem
            .write_bytes(buf, &(self.arch.abi.stat)(mode, size, ino))
        {
            Ok(()) => 0,
            Err(_) => -errno::INVAL,
        }
    }

    /// `rt_sigaction(sig, act, oldact)`, stored and reported back.
    ///
    /// Not a stub returning zero, and the reason is the one `sigaltstack`
    /// already taught: **`oldact` is a query**, and a query that leaves the
    /// caller's buffer alone is answered by whatever was in it. A libc or a
    /// runtime asks "is a handler already installed for this signal?" before
    /// installing its own, and gets an answer this kernel did not give.
    ///
    /// It cost one `rt_sigaction` in the emulated trace against the same
    /// program's native one — 4 against 5 — with byte-identical output, which
    /// is precisely the signature of this class of defect and precisely why
    /// the trace is compared rather than the output.
    ///
    /// `struct sigaction` is stored as the bytes the guest wrote, in the
    /// size its architecture's kernel reads ([`Abi::sigaction`]) — nothing
    /// here interprets one, because nothing here delivers a signal.
    fn rt_sigaction(&mut self, sig: u64, act: u64, old: u64) -> i64 {
        /// Signals 1..=64; `NSIG` is 64 on every `asm-generic` architecture.
        const NSIG: u64 = 64;
        if sig == 0 || sig > NSIG {
            return -errno::INVAL;
        }
        let size = self.arch.abi.sigaction;
        if old != 0 {
            let bytes = self
                .sigactions
                .get(&(sig as u32))
                .cloned()
                .unwrap_or_else(|| vec![0u8; size]);
            if self.mem.write_bytes(old, &bytes).is_err() {
                return -errno::INVAL;
            }
        }
        if act != 0 {
            let mut bytes = vec![0u8; size];
            if self.mem.read_bytes(act, &mut bytes).is_err() {
                return -errno::INVAL;
            }
            self.sigactions.insert(sig as u32, bytes);
        }
        0
    }

    /// `rt_sigprocmask(how, set, oldset)`, the same story one register along.
    ///
    /// `pthread_create` blocks every signal around the `clone` and the child
    /// restores the mask its parent saved, so a kernel that never wrote
    /// `oldset` would have the child restore a stack slot's leftovers. Nothing
    /// here delivers a signal, so nothing would visibly break — which is the
    /// argument for writing it down rather than against.
    fn rt_sigprocmask(&mut self, how: u64, set: u64, old: u64) -> i64 {
        /// `SIG_BLOCK`, `SIG_UNBLOCK`, `SIG_SETMASK`.
        const BLOCK: u64 = 0;
        const UNBLOCK: u64 = 1;
        const SETMASK: u64 = 2;
        let mask = self.tasks[&self.current].sigmask;
        if old != 0 && self.mem.write_bytes(old, &mask.to_le_bytes()).is_err() {
            return -errno::INVAL;
        }
        if set == 0 {
            return 0;
        }
        let mut bytes = [0u8; 8];
        if self.mem.read_bytes(set, &mut bytes).is_err() {
            return -errno::INVAL;
        }
        let arg = u64::from_le_bytes(bytes);
        self.task_mut().sigmask = match how {
            BLOCK => mask | arg,
            UNBLOCK => mask & !arg,
            SETMASK => arg,
            _ => return -errno::INVAL,
        };
        0
    }

    /// `sigaltstack(new, old)`, stored **per thread** and reported back.
    ///
    /// A stub that returned zero and wrote nothing was *worse than wrong*, and
    /// finding that out is what the native trace was for: a caller queries the
    /// current alternate stack first, and a query that leaves the guest's
    /// buffer untouched reads as `ss_flags == 0`, meaning "one is already
    /// installed". Rust's standard library then skips installing its own, so a
    /// stack-overflow handler that exists on Linux silently does not here.
    /// `SS_DISABLE` has to be *said*.
    ///
    /// `stack_t` is `{ void *ss_sp; int ss_flags; size_t ss_size; }` — 24
    /// bytes on every 64-bit `asm-generic` architecture.
    fn sigaltstack(&mut self, new: u64, old: u64) -> i64 {
        const SS_DISABLE: u32 = 2;
        if old != 0 {
            let mut out = [0u8; 24];
            match self.task_mut().altstack {
                Some((sp, size)) => {
                    out[..8].copy_from_slice(&sp.to_le_bytes());
                    out[16..24].copy_from_slice(&size.to_le_bytes());
                }
                None => out[8..12].copy_from_slice(&SS_DISABLE.to_le_bytes()),
            }
            if self.mem.write_bytes(old, &out).is_err() {
                return -errno::INVAL;
            }
        }
        if new != 0 {
            let mut buf = [0u8; 24];
            if self.mem.read_bytes(new, &mut buf).is_err() {
                return -errno::INVAL;
            }
            let sp = u64::from_le_bytes(buf[..8].try_into().unwrap());
            let flags = u32::from_le_bytes(buf[8..12].try_into().unwrap());
            let size = u64::from_le_bytes(buf[16..24].try_into().unwrap());
            self.task_mut().altstack = if flags & SS_DISABLE != 0 {
                None
            } else {
                Some((sp, size))
            };
        }
        0
    }

    fn sched_getaffinity(&mut self, len: u64, mask: u64) -> i64 {
        if len < 8 {
            return -errno::INVAL;
        }
        match self.mem.write_bytes(mask, &1u64.to_le_bytes()) {
            Ok(()) => 8,
            Err(_) => -errno::INVAL,
        }
    }
}

/// `struct stat` as `asm-generic/stat.h` lays it out: 128 bytes, of which
/// anything in a level-3 run looks at `st_mode`, `st_size` and `st_blksize`.
#[cfg(any(feature = "cpu-riscv", feature = "cpu-arm-a64"))]
fn stat_bytes(mode: u32, size: u64, ino: u64) -> Vec<u8> {
    /// One device for everything staged. It only has to be the same for two
    /// files that are the same file and different from nothing else, because
    /// there is exactly one namespace here.
    const ST_DEV: u64 = 1;
    let mut out = vec![0u8; 128];
    out[..8].copy_from_slice(&ST_DEV.to_le_bytes());
    out[8..16].copy_from_slice(&ino.to_le_bytes());
    out[16..20].copy_from_slice(&mode.to_le_bytes());
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    out[48..56].copy_from_slice(&size.to_le_bytes());
    out[56..60].copy_from_slice(&(PAGE_SIZE as u32).to_le_bytes());
    out[64..72].copy_from_slice(&size.div_ceil(512).to_le_bytes());
    out
}

fn prot_of(bits: u64) -> Prot {
    let mut p = Prot::NONE;
    if bits & mm::PROT_READ != 0 {
        p = p.union(Prot::READ);
    }
    if bits & mm::PROT_WRITE != 0 {
        p = p.union(Prot::WRITE);
    }
    if bits & mm::PROT_EXEC != 0 {
        p = p.union(Prot::EXEC);
    }
    p
}

// ---------------------------------------------------------------------------
// The harness: load, start, run to exit
// ---------------------------------------------------------------------------

/// Where the stack goes, and how big it is. Both are the consumer's policy.
const STACK_TOP: u64 = 0x7fff_0000_0000;
const STACK_SIZE: u64 = 8 * 1024 * 1024;

/// What a finished run produced.
#[derive(Debug)]
struct Outcome {
    /// The status the guest exited with.
    status: i32,
    /// Everything it wrote to fd 1.
    stdout: Vec<u8>,
    /// Everything it wrote to fd 2.
    stderr: Vec<u8>,
    /// Every syscall it made, as `(number, return value)`.
    trace: Vec<(u64, i64)>,
    /// Every number this stand-in had to refuse. A `futex` operation it
    /// refused appears as `0x10000 | op`, so a missing operation is not
    /// hidden behind a number that was implemented.
    refused: Vec<u64>,
    /// Virtual ticks consumed.
    ticks: u64,
    /// Where the auxiliary vector's `AT_RANDOM` pointed, and to what.
    random: Vec<u8>,
    /// The auxiliary vector the guest was started with, `(AT_*, value)`.
    auxv: Vec<(u64, u64)>,
    /// How many threads the process ever had, main included.
    threads: u64,
}

/// Load `file`, build its initial process image, and run it until its last
/// thread exits.
///
/// The whole consumer, end to end, through rsemu's public surface and nothing
/// else. `budget` caps virtual ticks so a guest that loops is a test failure
/// rather than a hung suite.
///
/// # Dynamic linking
///
/// Three things happen here and nowhere else, and between them they are the
/// whole of what an operating system owes a dynamically linked program:
///
/// * an `ET_DYN` executable is placed at [`PIE_BASE`] and every `p_vaddr` is
///   read relative to it;
/// * a `PT_INTERP` image has its interpreter loaded **as well**, at
///   [`INTERP_BASE`], and the process is entered at the *interpreter's* entry
///   point rather than the executable's; and
/// * the auxiliary vector describes the **executable** — `AT_PHDR`,
///   `AT_PHENT`, `AT_PHNUM`, `AT_ENTRY` — while `AT_BASE` describes the
///   interpreter, because that is the only way either of them can find the
///   other.
///
/// What does *not* happen here is relocation processing, and that is the
/// point rather than an omission: the interpreter does that, out of the
/// `DT_RELA` its own program headers lead it to. A dynamic loader that starts
/// and immediately faults is almost always a malformed auxiliary vector, and
/// that was true of the static case too.
fn run(
    arch: &'static Arch,
    file: &[u8],
    argv: &[&str],
    envp: &[&str],
    world: World,
    budget: u64,
) -> LoadResult<Outcome> {
    let mem = Arc::new(UserMemory::new(48));
    // Keep unplaced mappings — this consumer's `mmap` — below the stack, so
    // the two cannot collide however much the guest allocates.
    mem.set_placement(PAGE_SIZE, STACK_TOP - STACK_SIZE)
        .map_err(|e| e.to_string())?;
    let image = load(&mem, file, &arch.elf, PIE_BASE)?;
    // `PT_INTERP` names a file, and finding a file is the *policy's* job: it
    // is looked up in what the harness staged and nowhere else, so an image
    // asking for `/lib/ld-linux-aarch64.so.1` gets it only if this run was
    // handed one under that name.
    let interp = match &image.interp {
        Some(path) => {
            let bytes = world.stage.get(path).cloned().ok_or_else(|| {
                format!(
                    "ELF: PT_INTERP names {path}, which this run did not stage — \
                     a level-3 process's namespace is exactly what it was given"
                )
            })?;
            let img = load(&mem, &bytes, &arch.elf, INTERP_BASE)?;
            if let Some(deeper) = &img.interp {
                return Err(format!(
                    "ELF: the interpreter {path} asks for an interpreter of its \
                     own ({deeper}), and that recursion has no end"
                ));
            }
            Some(img)
        }
        None => None,
    };
    mem.map_at(STACK_TOP - STACK_SIZE, STACK_SIZE, Prot::RW, "[stack]")
        .map_err(|e| e.to_string())?;

    let clock = Arc::new(GuestClock::new());
    // The interpreter runs first when there is one. It is entered with the
    // executable's stack, not one of its own — the auxiliary vector is how it
    // is told which program it is there to link.
    let entry = interp.as_ref().map_or(image.entry, |i| i.entry);
    let main = (arch.start)(&mem, entry, STACK_TOP);
    let mut kernel = Kernel::new(
        arch,
        Arc::clone(&mem),
        Arc::clone(&clock),
        world,
        image.brk,
        main,
    );

    let random = kernel.at_random();
    let mut execfn = argv.first().unwrap_or(&"").as_bytes().to_vec();
    execfn.push(0);
    let (sp, auxv) = build_stack(
        &mem,
        &arch.elf,
        STACK_TOP,
        argv,
        envp,
        &[
            (auxv::PHDR, Aux::Num(image.phdr)),
            (auxv::PHENT, Aux::Num(image.phent)),
            (auxv::PHNUM, Aux::Num(image.phnum)),
            (auxv::PAGESZ, Aux::Num(PAGE_SIZE)),
            (auxv::BASE, Aux::Num(interp.as_ref().map_or(0, |i| i.base))),
            (auxv::FLAGS, Aux::Num(0)),
            (auxv::ENTRY, Aux::Num(image.entry)),
            (auxv::UID, Aux::Num(0)),
            (auxv::EUID, Aux::Num(0)),
            (auxv::GID, Aux::Num(0)),
            (auxv::EGID, Aux::Num(0)),
            (auxv::HWCAP, Aux::Num(arch.hwcap)),
            (auxv::CLKTCK, Aux::Num(100)),
            (auxv::SECURE, Aux::Num(0)),
            (auxv::RANDOM, Aux::Bytes(random.clone())),
            (auxv::EXECFN, Aux::Bytes(execfn)),
        ],
    )?;
    kernel.main_thread().set_sp(sp);

    let threads = Arc::clone(&kernel.threads);
    loop {
        if clock.ticks() > budget {
            return Err(kernel.diagnose(&format!("the guest ran past its {budget}-tick budget")));
        }
        let Some(stop) = threads.run_next() else {
            // Every thread blocked with no deadline, or none left at all. The
            // second cannot happen here — the process ends when its last
            // thread exits — so this is a deadlock, and saying so is the whole
            // reason `run_next` reports it rather than spinning.
            return Err(kernel.diagnose("every thread is blocked: the guest deadlocked"));
        };
        let Some(exit) = stop.exit else { continue };
        match exit.reason {
            ExitReason::SYSCALL => {
                if let Some(status) = kernel.service(stop.thread) {
                    return Ok(Outcome {
                        status,
                        stdout: kernel.stdout,
                        stderr: kernel.stderr,
                        trace: kernel.trace,
                        refused: kernel.refused,
                        ticks: clock.ticks(),
                        random,
                        auxv,
                        threads: kernel.spawned,
                    });
                }
            }
            ExitReason::FAULT => {
                // A fault with no *access* is not a memory fault: the core
                // reached an instruction and refused it. Saying so, and
                // printing the encoding, is the difference between a report a
                // CPU maintainer can act on and a bare address three of us
                // then disassemble by hand — which is exactly what running
                // third-party programs turned into until this line existed.
                let refusal = kernel
                    .tasks
                    .get(&stop.thread)
                    .and_then(|task| task.thread.refusal(&exit));
                let what = if let Some(refusal) = refusal {
                    format!("{refusal}, {}", kernel.encoding_at(exit.pc))
                } else if exit.access == Access::None {
                    format!(
                        "executed an instruction this core does not implement, {}",
                        kernel.encoding_at(exit.pc)
                    )
                } else {
                    format!(
                        "faulted: {:?} of {:#x} (cause {})",
                        exit.access, exit.address, exit.detail
                    )
                };
                return Err(kernel.diagnose(&format!(
                    "thread {} at pc {:#x} {what}",
                    stop.thread.0, exit.pc
                )));
            }
            other => return Err(format!("the guest exited for {other}")),
        }
    }
}

// ---------------------------------------------------------------------------
// Synthetic guests: a real ELF file, assembled here, with no toolchain
// ---------------------------------------------------------------------------
//
// The loader is a parser, and a parser that is only ever handed one file has
// not been tested. These build well-formed and malformed ELF64 images in
// memory so the loader is exercised on `cargo test`, with nothing fetched and
// nothing installed — and so the real-binary tests below are measuring the
// guest rather than the loader.
//
// They are assembled for **every architecture this build has**, out of the
// four encodings in [`Asm`]. One program text, two instruction sets: that is
// the cheapest possible statement of what a level-3 seam is supposed to be.

/// One segment of a synthetic image.
struct Seg {
    vaddr: u64,
    flags: u32,
    data: Vec<u8>,
    memsz: u64,
}

/// How a synthetic image is linked, and where the loader will put it.
///
/// The two are the same number for an `ET_EXEC`, which says where it goes,
/// and different for an `ET_DYN`, which does not: `vaddr` is what `p_vaddr`
/// says and `at` is where the bytes end up once the loader has applied its
/// bias. Keeping both is what lets one `assemble` write a program that names
/// an address inside itself for either type.
#[derive(Debug, Clone, Copy)]
struct Link {
    etype: u16,
    /// `p_vaddr` of the first segment.
    vaddr: u64,
    /// Where that segment is once loaded.
    at: u64,
}

impl Link {
    /// An executable, linked and loaded at [`BASE`].
    const EXEC: Link = Link {
        etype: ET_EXEC,
        vaddr: BASE,
        at: BASE,
    };
    /// A position-independent executable: linked at zero, loaded wherever the
    /// loader puts one.
    const PIE: Link = Link {
        etype: ET_DYN,
        vaddr: 0,
        at: PIE_BASE,
    };
    /// A program interpreter, which is a shared object like any other.
    const INTERP: Link = Link {
        etype: ET_DYN,
        vaddr: 0,
        at: INTERP_BASE,
    };
}

/// Assemble a real ELF file of `elf`'s class and byte order: a header, a
/// program header table inside the first segment (which is where a real
/// linker puts it, and what makes `AT_PHDR` derivable), and the segments'
/// bytes at page-congruent offsets.
///
/// `interp` adds a `PT_INTERP` naming it, placed immediately after the
/// program header table so it lands inside the first segment — which is where
/// a real linker puts `.interp` and for the same reason.
fn elf_file(elf: &Elf, entry: u64, etype: u16, segs: &[Seg], interp: Option<&str>) -> Vec<u8> {
    let elf = *elf;
    let (eh, f, w) = (elf.ehdr_fields(), elf.phdr_fields(), elf.word());
    let phoff = elf.ehdr_size();
    let phent = elf.phdr_size();
    let phnum = segs.len() as u64 + u64::from(interp.is_some());
    let mut file = vec![0u8; (phoff + phent * phnum) as usize];

    file[..4].copy_from_slice(b"\x7fELF");
    file[4] = elf.class_byte();
    file[5] = elf.data_byte();
    file[6] = 1; // EV_CURRENT
    elf.put(&mut file, 16, 2, u64::from(etype));
    elf.put(&mut file, 18, 2, u64::from(elf.machine));
    elf.put(&mut file, 20, 4, 1); // e_version
    elf.put(&mut file, eh.entry, w, entry);
    elf.put(&mut file, eh.phoff, w, phoff);
    elf.put(&mut file, eh.ehsize, 2, elf.ehdr_size());
    elf.put(&mut file, eh.phentsize, 2, phent);
    elf.put(&mut file, eh.phnum, 2, phnum);

    let phdr = |file: &mut Vec<u8>, i: u64, h: [u64; 8]| {
        let at = phoff + phent * i;
        let [kind, flags, offset, vaddr, filesz, memsz, align, _] = h;
        elf.put(file, at + f.kind, 4, kind);
        elf.put(file, at + f.flags, 4, flags);
        elf.put(file, at + f.offset, w, offset);
        elf.put(file, at + f.vaddr, w, vaddr);
        elf.put(file, at + f.paddr, w, vaddr);
        elf.put(file, at + f.filesz, w, filesz);
        elf.put(file, at + f.memsz, w, memsz);
        elf.put(file, at + f.align, w, align);
    };

    if let Some(path) = interp {
        let off = file.len() as u64;
        file.extend_from_slice(path.as_bytes());
        file.push(0);
        let len = path.len() as u64 + 1;
        // The code follows, and an instruction is four bytes on the
        // fixed-width architectures. A linker aligns `.text` for the same
        // reason; here it is the difference between running and an
        // unaligned-fetch trap that says nothing about why.
        while !file.len().is_multiple_of(4) {
            file.push(0);
        }
        let va = segs[0].vaddr + off;
        let i = segs.len() as u64;
        phdr(
            &mut file,
            i,
            [
                u64::from(PT_INTERP),
                u64::from(PF_R),
                off,
                va,
                len,
                len,
                1,
                0,
            ],
        );
    }

    for (i, seg) in segs.iter().enumerate() {
        // The first segment starts at file offset 0 so it carries the ELF
        // header and the program headers; the rest go at the next offset
        // congruent to their virtual address modulo the page size, which is
        // what `p_offset` and `p_vaddr` have to agree on for a real loader.
        let offset = if i == 0 {
            0
        } else {
            let want = seg.vaddr % PAGE_SIZE;
            let mut off = page_up(file.len() as u64) + want;
            if off < file.len() as u64 {
                off += PAGE_SIZE;
            }
            off
        };
        if i == 0 {
            file.extend_from_slice(&seg.data);
        } else {
            file.resize(offset as usize, 0);
            file.extend_from_slice(&seg.data);
        }
        let filesz = if i == 0 {
            file.len() as u64
        } else {
            seg.data.len() as u64
        };
        phdr(
            &mut file,
            i as u64,
            [
                u64::from(PT_LOAD),
                u64::from(seg.flags),
                offset,
                seg.vaddr,
                filesz,
                seg.memsz.max(filesz),
                PAGE_SIZE,
                0,
            ],
        );
    }
    file
}

/// The base every synthetic image is linked at.
const BASE: u64 = 0x1_0000;

/// Assemble a one-segment image whose code is written by `body`, which is
/// handed the address the code will end up at.
///
/// Two passes, because a program that names an address inside itself cannot
/// know it until the code is as long as it is going to be. Every
/// architecture's `li` emits a fixed number of bytes whatever the constant, so
/// the second pass is the same length as the first — and that is asserted
/// rather than assumed, because the day it stops being true is the day the
/// message address silently points into the middle of an instruction.
fn assemble(
    arch: &Arch,
    link: Link,
    interp: Option<&str>,
    body: impl Fn(u64) -> Vec<u8>,
    tail: &[u8],
) -> Vec<u8> {
    // The ELF header, the program header table — one entry, plus one more if
    // there is a `PT_INTERP` — and then the interpreter's path.
    let header = (arch.elf.headers(1 + interp.is_some() as u64)
        + interp.map_or(0, |s| s.len() as u64 + 1))
    .next_multiple_of(4);
    let first = body(0);
    // `body` is handed the address the code will be at once it is *loaded*,
    // which for a position-independent image is not the address `p_vaddr`
    // says. `e_entry` is the link-time one, because that is what the file
    // records and what the loader adds its bias to.
    let mut data = body(link.at + header + first.len() as u64);
    assert_eq!(
        data.len(),
        first.len(),
        "an address inside the code moved the code"
    );
    data.extend_from_slice(tail);
    elf_file(
        &arch.elf,
        link.vaddr + header,
        link.etype,
        &[Seg {
            vaddr: link.vaddr,
            flags: PF_R | PF_X,
            data,
            memsz: 0,
        }],
        interp,
    )
}

/// `write(1, msg, len)` then `exit_group(0)`, as a complete ELF file.
fn hello_elf(arch: &Arch, message: &[u8]) -> Vec<u8> {
    hello_linked(arch, Link::EXEC, None, message)
}

/// [`hello_elf`], linked however the caller says and optionally asking for an
/// interpreter.
fn hello_linked(arch: &Arch, link: Link, interp: Option<&str>, message: &[u8]) -> Vec<u8> {
    let asm = arch.asm;
    let len = message.len() as u64;
    assemble(
        arch,
        link,
        interp,
        move |msg_at| {
            let mut c = Vec::new();
            c.extend((asm.li)(0, 1)); // fd 1
            c.extend((asm.li)(1, msg_at));
            c.extend((asm.li)(2, len));
            c.extend(arch.sys(nr::WRITE));
            c.extend((asm.li)(0, 0));
            c.extend(arch.sys(nr::EXIT_GROUP));
            c
        },
        message,
    )
}

fn run_synthetic(arch: &'static Arch, file: &[u8]) -> LoadResult<Outcome> {
    run_staged(arch, file, Stage::empty())
}

/// [`run_synthetic`], with a set of files the guest may open.
fn run_staged(arch: &'static Arch, file: &[u8], stage: Stage) -> LoadResult<Outcome> {
    let mut world = World::new(Arc::new(Journal::new()), counting_entropy());
    world.stage = stage;
    run(arch, file, &["guest"], &[], world, 1_000_000)
}

#[test]
fn a_real_elf_file_loads_and_runs_with_no_toolchain() {
    for arch in ARCHES {
        let out = run_synthetic(arch, &hello_elf(arch, b"hello from a real ELF\n"))
            .unwrap_or_else(|e| panic!("{}: {e}", arch.name));
        assert_eq!(out.stdout, b"hello from a real ELF\n", "{}", arch.name);
        assert!(out.stderr.is_empty(), "fd 2 is a separate sink");
        assert_eq!(out.status, 0);
        assert!(out.refused.is_empty(), "refused {:?}", out.refused);
        assert_eq!(out.threads, 1, "one program, one thread");
    }
}

#[test]
fn a_guest_may_use_the_floating_point_unit_from_its_first_instruction() {
    // **The unit is off at reset on every architecture here**, and turning it
    // on is a decision a Linux kernel makes for a process it is about to enter
    // — `CPACR_EL1.FPEN` on AArch64, `mstatus.FS` on RISC-V, `CR0.EM` and
    // `CR4.OSFXSR` on x86. Level 3 has no
    // guest kernel to take the trap and enable it lazily, so this consumer
    // establishes it up front, and this is the test that says so.
    //
    // It is here because a real program found the RISC-V half missing: the
    // AArch64 one had been written when that core landed, `hello` and
    // `threads` never execute a floating-point instruction, and the first
    // third-party C guest took an illegal instruction on a `fsd` saving a
    // callee-saved register six syscalls into its startup. A hole that only
    // opens for software nobody here wrote is exactly the hole this section
    // of the module exists to find.
    for arch in ARCHES {
        let asm = arch.asm;
        let file = assemble(
            arch,
            Link::EXEC,
            None,
            move |_| {
                let mut c = (asm.li)(0, 42);
                c.extend((asm.fpu)(0));
                c.extend(arch.sys(nr::EXIT_GROUP));
                c
            },
            b"",
        );
        let out = run_synthetic(arch, &file).unwrap_or_else(|e| panic!("{}: {e}", arch.name));
        assert_eq!(
            out.status, 42,
            "{}: the value did not survive a round trip through the FPU",
            arch.name
        );
    }
}

#[test]
fn p_memsz_beyond_p_filesz_is_zeroed() {
    // Two segments: text, and a data segment whose `p_memsz` reaches a page
    // past its `p_filesz`. The guest exits with a word loaded out of that
    // gap, which must be zero — `.bss` is where a static binary keeps every
    // uninitialised global it has.
    let bss_base = 0x2_0000u64;
    for arch in ARCHES {
        let asm = arch.asm;
        let text = arch.elf.headers(2);
        let code = {
            let mut c = Vec::new();
            c.extend((asm.li)(Asm::TMP, bss_base + 0x800));
            c.extend((asm.ld)(0, Asm::TMP));
            c.extend(arch.sys(nr::EXIT_GROUP));
            c
        };
        let file = elf_file(
            &arch.elf,
            BASE + text,
            ET_EXEC,
            &[
                Seg {
                    vaddr: BASE,
                    flags: PF_R | PF_X,
                    data: code,
                    memsz: 0,
                },
                Seg {
                    vaddr: bss_base,
                    flags: PF_R | PF_W,
                    data: vec![0x5a; 8],
                    memsz: 0x1000,
                },
            ],
            None,
        );
        let out = run_synthetic(arch, &file).unwrap_or_else(|e| panic!("{}: {e}", arch.name));
        assert_eq!(out.status, 0, "{}: the bss word was not zero", arch.name);

        // And the *initialised* half of the same segment survived: the zeroing
        // covers `p_filesz..p_memsz` and not a byte below it.
        let mem = UserMemory::new(48);
        let image = load(&mem, &file, &arch.elf, PIE_BASE).unwrap();
        let mut buf = [0u8; 8];
        mem.read_bytes(bss_base, &mut buf).unwrap();
        assert_eq!(buf, [0x5a; 8]);
        assert_eq!(image.brk, page_up(bss_base + 0x1000));
    }
}

#[test]
fn segments_get_the_permissions_their_flags_asked_for() {
    for arch in ARCHES {
        let mem = UserMemory::new(48);
        let file = hello_elf(arch, b"x");
        load(&mem, &file, &arch.elf, PIE_BASE).unwrap();
        let maps = mem.mappings();
        assert_eq!(maps.len(), 1, "one segment, one range: {maps:?}");
        assert_eq!(maps[0].prot, Prot::RX);
        // A guest store into it is refused by the address space itself, with
        // no cooperation from the core — which is what makes `Prot` worth
        // carrying.
        assert!(mem.write_bytes(maps[0].base, b"!").is_err());
    }
}

#[test]
fn two_segments_sharing_a_page_get_the_union_of_their_permissions() {
    // A linker is allowed to end a read-only segment and start a writable one
    // inside the same page. Mapping each segment separately would make the
    // second erase the first; taking the union of their page ranges and of
    // their flags is what a page-granular map can actually express.
    for arch in ARCHES {
        let text = arch.elf.headers(2);
        let first = (arch.asm.li)(0, 0);
        let file = elf_file(
            &arch.elf,
            BASE + text,
            ET_EXEC,
            &[
                Seg {
                    vaddr: BASE,
                    flags: PF_R | PF_X,
                    data: first.clone(),
                    memsz: 0,
                },
                Seg {
                    vaddr: BASE + 0xf00,
                    flags: PF_R | PF_W,
                    data: vec![0x11; 16],
                    memsz: 0,
                },
            ],
            None,
        );
        let mem = UserMemory::new(48);
        load(&mem, &file, &arch.elf, PIE_BASE).unwrap();
        let maps = mem.mappings();
        assert_eq!(maps[0].base, BASE);
        assert_eq!(
            maps[0].prot,
            Prot::RWX,
            "the shared page permits what both segments asked for: {maps:?}"
        );
        // Both segments' bytes are there: neither mapping wiped the other.
        let mut buf = [0u8; 4];
        mem.read_bytes(BASE + text, &mut buf).unwrap();
        assert_eq!(buf[..], first[..4], "the first segment's code");
        mem.read_bytes(BASE + 0xf00, &mut buf).unwrap();
        assert_eq!(buf, [0x11; 4], "the second segment's data");
    }
}

/// **The ledger line this module used to carry, closed.** [`Prot::EXEC`] is
/// carried *and enforced*.
///
/// Two shapes, both of which a real Linux kills the process for, and both of
/// which are now refused here. The first is an image that never asked to be
/// executable — the same `hello` file as every test above with one flag word
/// changed. The second is the one a dynamic loader actually builds: a page
/// that *was* executable and is `mprotect`ed down, which is the last step of
/// `ld.so`'s RELRO sequence pointed at the wrong range.
///
/// This was a characterisation test of a gap, written to fail the day the gap
/// closed and to be the place that then says what the new behaviour is. What
/// closed it is not in this module: [`MemAttrs::purpose`] carries an
/// [`AccessPurpose`], each core's fetch path sets [`AccessPurpose::FETCH`],
/// and `FlatLeaf::read` asks for [`Perms::EXEC`] instead of [`Perms::READ`]
/// when it is set. This layer's half — that a `PROT_EXEC` survives `mmap`,
/// `mprotect`, `mappings()` and a snapshot — was already complete, and the
/// assertions on `mappings()` below are what keeps it that way.
///
/// The fault the guest takes is architectural, not an rsemu-shaped refusal: a
/// RISC-V instruction access fault, an AArch64 instruction abort. Level 3 has
/// no kernel to deliver a `SIGSEGV`, so the consumer sees the thread stop with
/// [`ExitReason::FAULT`] and reports it — which is what a `SIGSEGV` *is* one
/// layer up.
///
/// [`MemAttrs::purpose`]: rsemu_core::space::MemAttrs::purpose
/// [`AccessPurpose`]: rsemu_core::space::AccessPurpose
/// [`AccessPurpose::FETCH`]: rsemu_core::space::AccessPurpose::FETCH
/// [`Perms::EXEC`]: rsemu_core::space::Perms::EXEC
/// [`Perms::READ`]: rsemu_core::space::Perms::READ
/// [`ExitReason::FAULT`]: rsemu_core::exec::ExitReason::FAULT
#[test]
fn a_fetch_from_a_mapping_that_forbids_execution_is_refused() {
    for arch in ARCHES {
        // 1. An image whose only `PT_LOAD` is `rw-`.
        let message = b"ran out of a mapping that never asked to be executable";
        let mut file = hello_elf(arch, message);
        // `p_flags` of the first program header, which starts right after the
        // ELF header. One word: the whole difference between this file and
        // the one every test above runs.
        let flags = arch.elf.ehdr_size() + arch.elf.phdr_fields().flags;
        arch.elf.put(&mut file, flags, 4, u64::from(PF_R | PF_W));

        let mem = UserMemory::new(48);
        load(&mem, &file, &arch.elf, PIE_BASE).unwrap();
        let maps = mem.mappings();
        assert_eq!(
            maps[0].prot,
            Prot::RW,
            "{}: the map records what the flags asked for: {maps:?}",
            arch.name
        );
        // And the half of it that *is* enforced, on the same mapping, so the
        // asymmetry is visible in one place rather than inferred.
        assert!(
            mem.read_bytes(maps[0].base, &mut [0u8; 4]).is_ok(),
            "{}: it permits reads",
            arch.name
        );
        let err = run_synthetic(arch, &file)
            .expect_err("a fetch out of a non-executable mapping must be refused");
        assert!(
            err.contains("Execute of"),
            "{}: the fault has to be an *execute* fault at the entry point, not \
             something that merely went wrong: {err}",
            arch.name
        );
        assert!(
            err.contains("0 syscall(s)"),
            "{}: and it has to happen before the first instruction retires — a \
             `SIGSEGV` on entry, which is what Linux gives this image: {err}",
            arch.name
        );

        // 2. A page that was executable and is not any more: the guest drops
        //    `PROT_EXEC` from the page it is being fetched out of, and carries
        //    on being fetched out of it.
        let asm = arch.asm;
        let len = message.len() as u64;
        let file = assemble(
            arch,
            Link::EXEC,
            None,
            move |msg_at| {
                let mut c = Vec::new();
                c.extend((asm.li)(0, BASE));
                c.extend((asm.li)(1, PAGE_SIZE));
                c.extend((asm.li)(2, mm::PROT_READ));
                c.extend(arch.sys(nr::MPROTECT));
                // Everything from here is fetched out of a range that no
                // longer permits execution.
                c.extend((asm.li)(0, 1));
                c.extend((asm.li)(1, msg_at));
                c.extend((asm.li)(2, len));
                c.extend(arch.sys(nr::WRITE));
                c.extend((asm.li)(0, 0));
                c.extend(arch.sys(nr::EXIT_GROUP));
                c
            },
            message,
        );
        let err = run_synthetic(arch, &file).expect_err(
            "a page that loses `PROT_EXEC` under the program counter must stop \
             executing on the next instruction",
        );
        assert!(
            err.contains("Execute of"),
            "{}: an execute fault, on the instruction after the `mprotect`: {err}",
            arch.name
        );
        assert!(
            err.contains("1 syscall(s)"),
            "{}: the `mprotect` has to have succeeded for this to mean anything — \
             one syscall retired, then the fetch out of the range it narrowed: \
             {err}",
            arch.name
        );
        // And the counterpart to the `core::space` test that proves this is a
        // *fetch* check and not a read check: the retopology `protect` performs
        // is what drops any block a JIT lifted out of the page, so the fault
        // arrives whether the instruction was interpreted or translated.
    }
}

#[test]
fn at_phdr_points_at_the_program_headers_in_guest_memory() {
    for arch in ARCHES {
        let mem = UserMemory::new(48);
        let file = hello_elf(arch, b"x");
        let (eh, ph) = (arch.elf.ehdr_size(), arch.elf.phdr_size());
        let image = load(&mem, &file, &arch.elf, PIE_BASE).unwrap();
        assert_eq!(image.phdr, BASE + eh);
        assert_eq!(image.phent, ph);
        assert_eq!(image.phnum, 1);
        // The bytes at that guest address are the program header table itself
        // — the check that catches a malformed auxv before a guest faults.
        let table = |n: u64| eh as usize..(eh + n * ph) as usize;
        let mut buf = vec![0u8; ph as usize];
        mem.read_bytes(image.phdr, &mut buf).unwrap();
        assert_eq!(&buf[..], &file[table(1)]);

        // And the same for a position-independent image, where `AT_PHDR` has
        // to carry the bias too. A dynamic loader reaches its own
        // `DT_DYNAMIC` through this pointer, so an unbiased one faults inside
        // somebody else's code rather than the guest's.
        let mem = UserMemory::new(48);
        let file = hello_linked(arch, Link::PIE, Some(SYNTHETIC_INTERP), b"x");
        let image = load(&mem, &file, &arch.elf, PIE_BASE).unwrap();
        assert_eq!(image.phdr, PIE_BASE + eh);
        assert_eq!(image.phnum, 2, "one PT_LOAD and one PT_INTERP");
        let mut buf = vec![0u8; 2 * ph as usize];
        mem.read_bytes(image.phdr, &mut buf).unwrap();
        assert_eq!(&buf[..], &file[table(2)]);
    }
}

#[test]
fn a_hostile_or_wrong_image_is_refused_rather_than_mapped() {
    for arch in ARCHES {
        // The corruptions below are written at `Elf64_Ehdr` and `Elf64_Phdr`
        // offsets in little-endian. Said here rather than discovered: a
        // 32-bit or big-endian architecture needs its own table of them, and
        // without this line it would silently patch the wrong bytes.
        assert_eq!(
            (arch.elf.class, arch.elf.data),
            (Class::Elf64, Endian::Little),
            "{}: this test's offsets are ELF64 little-endian ones",
            arch.name
        );
        // `EM_386`, or `EM_X86_64` if the architecture under test is the 386.
        let somebody_else: u16 = if arch.elf.machine == 3 { 62 } else { 3 };
        let mem = || UserMemory::new(48);
        let ok = hello_elf(arch, b"x");

        let cases: &[(&str, Vec<u8>)] = &[
            ("bad magic", b"not an elf file at all".to_vec()),
            ("empty", Vec::new()),
            ("truncated header", ok[..32].to_vec()),
            ("class", {
                let mut f = ok.clone();
                f[4] = 1;
                f
            }),
            ("data encoding", {
                let mut f = ok.clone();
                f[5] = 2;
                f
            }),
            // `ET_EXEC` and `ET_DYN` are both loadable now; a core file is
            // not, and neither is anything else.
            ("e_type", {
                let mut f = ok.clone();
                f[16..18].copy_from_slice(&4u16.to_le_bytes());
                f
            }),
            ("e_machine", {
                let mut f = ok.clone();
                f[18..20].copy_from_slice(&somebody_else.to_le_bytes());
                f
            }),
            ("e_phentsize", {
                let mut f = ok.clone();
                f[54..56].copy_from_slice(&8u16.to_le_bytes());
                f
            }),
            ("e_phoff off the end", {
                let mut f = ok.clone();
                f[32..40].copy_from_slice(&u64::MAX.to_le_bytes());
                f
            }),
            ("p_filesz off the end", {
                let mut f = ok.clone();
                f[64 + 32..64 + 40].copy_from_slice(&(1u64 << 40).to_le_bytes());
                f
            }),
            ("p_filesz above p_memsz", {
                let mut f = ok.clone();
                f[64 + 40..64 + 48].copy_from_slice(&1u64.to_le_bytes());
                f
            }),
            ("p_vaddr wraps", {
                let mut f = ok.clone();
                f[64 + 16..64 + 24].copy_from_slice(&(u64::MAX - 8).to_le_bytes());
                f
            }),
            ("no program headers", {
                let mut f = ok.clone();
                f[56..58].copy_from_slice(&0u16.to_le_bytes());
                f
            }),
            // A `PT_INTERP` whose payload is the whole file: no NUL in the
            // first `p_filesz` bytes, so there is no path there.
            ("PT_INTERP with no terminator", {
                let mut f = ok.clone();
                f[64..68].copy_from_slice(&PT_INTERP.to_le_bytes());
                f[64 + 8..64 + 16].copy_from_slice(&64u64.to_le_bytes());
                f[64 + 32..64 + 40].copy_from_slice(&4u64.to_le_bytes());
                f
            }),
            ("PT_INTERP of nothing", {
                let mut f = ok.clone();
                f[64..68].copy_from_slice(&PT_INTERP.to_le_bytes());
                f[64 + 32..64 + 40].copy_from_slice(&0u64.to_le_bytes());
                f
            }),
            // `p_filesz` above `PATH_MAX`, which is a loader being told to
            // read as much as an image feels like handing it.
            ("PT_INTERP of a megabyte", {
                let mut f = ok.clone();
                f[64..68].copy_from_slice(&PT_INTERP.to_le_bytes());
                f[64 + 32..64 + 40].copy_from_slice(&(1u64 << 20).to_le_bytes());
                f
            }),
            // A position-independent segment whose `p_vaddr` plus the base
            // the loader chose leaves the address space. The static case
            // could not produce this one: there was no base to add.
            ("p_vaddr plus the load bias wraps", {
                let mut f = ok.clone();
                f[16..18].copy_from_slice(&ET_DYN.to_le_bytes());
                f[64 + 16..64 + 24].copy_from_slice(&(u64::MAX - 0xffff).to_le_bytes());
                f
            }),
        ];
        for (what, bytes) in cases {
            let m = mem();
            let err = load(&m, bytes, &arch.elf, PIE_BASE)
                .expect_err(&format!("{}: {what} should have been refused", arch.name));
            assert!(err.starts_with("ELF:"), "{what}: {err}");
        }
    }
}

// ---------------------------------------------------------------------------
// Dynamic linking: a load bias, an interpreter, and the auxv that joins them
// ---------------------------------------------------------------------------
//
// Two synthetic programs and no toolchain, on every architecture in the
// build. What is being tested is not "a dynamic loader works" — that is the
// loader's own business and the real-binary test below is where it is
// measured — but the three things an *operating system* owes one, which are
// the only three rsemu's consumer has to get right: put the executable
// somewhere and read its `p_vaddr`s relative to that; load the interpreter as
// well and enter it instead; and describe each to the other in the auxiliary
// vector.

/// The path the synthetic executables ask for their interpreter under.
///
/// Not a host path and not a plausible one, on purpose: the name is a key in
/// a [`Stage`] and nothing else, and a name that looked like a real file
/// would invite the reader to think something on the host was consulted.
const SYNTHETIC_INTERP: &str = "/lib/ld-rsemu-synthetic.so.1";

/// An interpreter that says so and hands control to the program it was loaded
/// for.
///
/// A real one would relocate first. This one does the *transfer*, which is the
/// half rsemu's consumer is responsible for: it was entered rather than the
/// executable, and the executable is where the loader put it.
fn interp_elf(arch: &Arch, exec_entry: u64) -> Vec<u8> {
    let asm = arch.asm;
    let msg = b"interp\n";
    assemble(
        arch,
        Link::INTERP,
        None,
        move |msg_at| {
            let mut c = Vec::new();
            c.extend((asm.li)(0, 1));
            c.extend((asm.li)(1, msg_at));
            c.extend((asm.li)(2, msg.len() as u64));
            c.extend(arch.sys(nr::WRITE));
            c.extend((asm.li)(Asm::TMP, exec_entry));
            c.extend((asm.jr)(Asm::TMP));
            c
        },
        msg,
    )
}

/// The address `load` will place `file`'s entry point at, without loading it
/// anywhere that matters.
fn entry_of(arch: &Arch, file: &[u8]) -> u64 {
    let scratch = UserMemory::new(48);
    load(&scratch, file, &arch.elf, PIE_BASE)
        .expect("a well-formed image")
        .entry
}

/// A position-independent executable and the interpreter it asks for, staged
/// under [`SYNTHETIC_INTERP`].
fn dynamic_pair(arch: &Arch) -> (Vec<u8>, Stage) {
    let exec = hello_linked(arch, Link::PIE, Some(SYNTHETIC_INTERP), b"exec\n");
    let interp = interp_elf(arch, entry_of(arch, &exec));
    let stage = Stage::empty().with(SYNTHETIC_INTERP, interp);
    (exec, stage)
}

#[test]
fn a_position_independent_executable_runs_at_the_base_the_loader_chose() {
    for arch in ARCHES {
        let file = hello_linked(arch, Link::PIE, None, b"pie\n");
        // Every `p_vaddr` in this image is zero-based, so a loader that
        // ignored the bias would map over the null page and run nothing.
        let mem = UserMemory::new(48);
        let image = load(&mem, &file, &arch.elf, PIE_BASE).unwrap();
        assert_eq!(image.base, PIE_BASE, "{}", arch.name);
        assert_eq!(
            image.phdr,
            PIE_BASE + arch.elf.ehdr_size(),
            "{}: AT_PHDR is biased too",
            arch.name
        );
        assert_eq!(mem.mappings()[0].base, PIE_BASE, "{}", arch.name);

        let out = run_synthetic(arch, &file).unwrap_or_else(|e| panic!("{}: {e}", arch.name));
        assert_eq!(out.stdout, b"pie\n", "{}", arch.name);
        assert_eq!(out.status, 0);
        assert!(out.refused.is_empty(), "refused {:?}", out.refused);
    }
}

#[test]
fn an_interpreter_is_loaded_too_and_is_what_the_process_enters() {
    for arch in ARCHES {
        let (exec, stage) = dynamic_pair(arch);
        let out = run_staged(arch, &exec, stage).unwrap_or_else(|e| panic!("{}: {e}", arch.name));
        // The interpreter ran *first* — the process was entered at its entry
        // point, not the executable's — and then transferred. Either half
        // missing changes this string.
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            "interp\nexec\n",
            "{}",
            arch.name
        );
        assert_eq!(out.status, 0);
    }
}

#[test]
fn the_auxiliary_vector_describes_the_program_and_the_interpreter_apart() {
    for arch in ARCHES {
        let (exec, stage) = dynamic_pair(arch);
        let exec_entry = entry_of(arch, &exec);
        let out = run_staged(arch, &exec, stage).unwrap_or_else(|e| panic!("{}: {e}", arch.name));
        let aux = |key: u64| {
            out.auxv
                .iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| *v)
                .unwrap_or_else(|| panic!("{}: no AT_{key} in {:?}", arch.name, out.auxv))
        };
        // `AT_BASE` is the interpreter's. Everything else is the
        // *executable's*, and that asymmetry is the whole of how the two
        // find each other: the interpreter is entered with no relocations
        // applied, so `AT_BASE` is the only address it knows, and `AT_PHDR`
        // is the only way it can find the program it is there to link.
        assert_eq!(aux(auxv::BASE), INTERP_BASE, "{}", arch.name);
        assert_eq!(aux(auxv::ENTRY), exec_entry, "{}", arch.name);
        assert_eq!(
            aux(auxv::PHDR),
            PIE_BASE + arch.elf.ehdr_size(),
            "{}",
            arch.name
        );
        assert_eq!(aux(auxv::PHENT), arch.elf.phdr_size(), "{}", arch.name);
        assert_eq!(aux(auxv::PHNUM), 2, "{}: PT_LOAD and PT_INTERP", arch.name);
        // That the bytes at `AT_PHDR` really are the program header table is
        // `at_phdr_points_at_the_program_headers_in_guest_memory` above,
        // which can still reach the map. What is asserted here is that a
        // *run* handed the guest the same numbers.
    }
}

#[test]
fn a_static_program_is_told_its_interpreter_base_is_zero() {
    // Linux emits `AT_BASE` whether or not there is an interpreter, and a
    // static binary's is zero. Saying nothing would be different: an absent
    // key and a zero one are the same to `getauxval`, but the auxiliary
    // vector is also walked by things that count entries.
    for arch in ARCHES {
        let out = run_synthetic(arch, &hello_elf(arch, b"x")).unwrap();
        assert_eq!(
            out.auxv.iter().find(|(k, _)| *k == auxv::BASE).map(|p| p.1),
            Some(0),
            "{}",
            arch.name
        );
    }
}

#[test]
fn a_hostile_interpreter_is_refused_rather_than_entered() {
    for arch in ARCHES {
        let (exec, _) = dynamic_pair(arch);
        // The header surgery below is at ELF64 little-endian offsets; see the
        // same assertion in `a_hostile_or_wrong_image_is_refused_rather_than_mapped`.
        assert_eq!(
            (arch.elf.class, arch.elf.data),
            (Class::Elf64, Endian::Little),
            "{}: this test's offsets are ELF64 little-endian ones",
            arch.name
        );
        // `EM_386`, or `EM_X86_64` if the architecture under test is the 386.
        let somebody_else: u16 = if arch.elf.machine == 3 { 62 } else { 3 };

        // The `PT_INTERP` phdr is the second one, so its fields are at
        // 64 + 56 + the `Elf64_Phdr` offsets.
        let ph = 64 + 56;
        let interp_of = |stage: Stage| run_staged(arch, &exec, stage);

        // Nothing staged under the name the image asked for. This is the
        // policy answering, not the loader: a level-3 process's namespace is
        // exactly what it was handed.
        let err = interp_of(Stage::empty())
            .expect_err(&format!("{}: an unstaged interpreter", arch.name));
        assert!(err.contains(SYNTHETIC_INTERP), "{err}");

        // An interpreter that is not an ELF file, one for another
        // architecture, and one that asks for an interpreter of its own.
        let cases: Vec<(&str, Vec<u8>)> = vec![
            ("not an ELF", b"#!/bin/sh\n".to_vec()),
            ("another architecture", {
                let mut f = interp_elf(arch, 0x1000);
                f[18..20].copy_from_slice(&somebody_else.to_le_bytes());
                f
            }),
            ("an interpreter of its own", {
                // The same interpreter, rebuilt asking for one.
                let asm = arch.asm;
                assemble(
                    arch,
                    Link::INTERP,
                    Some(SYNTHETIC_INTERP),
                    move |_| {
                        let mut c = (asm.li)(0, 0);
                        c.extend(arch.sys(nr::EXIT_GROUP));
                        c
                    },
                    b"",
                )
            }),
        ];
        for (what, bytes) in cases {
            let err = interp_of(Stage::empty().with(SYNTHETIC_INTERP, bytes))
                .expect_err(&format!("{}: {what} should have been refused", arch.name));
            assert!(err.starts_with("ELF:"), "{what}: {err}");
        }

        // And the executable's own `PT_INTERP` header, corrupted every way a
        // header can be. These are refused by `load`, before a name is even
        // looked up.
        let broken: Vec<(&str, Vec<u8>)> = vec![
            ("two of them", {
                let mut f = exec.clone();
                // Make the `PT_LOAD` a second `PT_INTERP`, pointing at the
                // same well-formed string.
                let (o, sz) = (
                    u64::from_le_bytes(f[ph + 8..ph + 16].try_into().unwrap()),
                    u64::from_le_bytes(f[ph + 32..ph + 40].try_into().unwrap()),
                );
                f[64..68].copy_from_slice(&PT_INTERP.to_le_bytes());
                f[64 + 8..64 + 16].copy_from_slice(&o.to_le_bytes());
                f[64 + 32..64 + 40].copy_from_slice(&sz.to_le_bytes());
                f
            }),
            ("a path that runs off the end", {
                let mut f = exec.clone();
                f[ph + 8..ph + 16].copy_from_slice(&u64::MAX.to_le_bytes());
                f
            }),
        ];
        for (what, bytes) in broken {
            let m = UserMemory::new(48);
            let err = load(&m, &bytes, &arch.elf, PIE_BASE)
                .expect_err(&format!("{}: {what} should have been refused", arch.name));
            assert!(err.starts_with("ELF:"), "{what}: {err}");
        }
    }
}

// ---------------------------------------------------------------------------
// The initial stack
// ---------------------------------------------------------------------------

#[test]
fn the_initial_stack_is_the_layout_every_start_walks() {
    let mem = UserMemory::new(48);
    let top = 0x1_0000_0000u64;
    mem.map_at(top - 0x10000, 0x10000, Prot::RW, "[stack]")
        .unwrap();
    let random: Vec<u8> = (0..16).collect();
    let elf = Elf {
        class: Class::Elf64,
        data: Endian::Little,
        machine: 0,
    };
    let (sp, pairs) = build_stack(
        &mem,
        &elf,
        top,
        &["prog", "one"],
        &["PATH=/", "HOME=/root"],
        &[
            (auxv::PAGESZ, Aux::Num(PAGE_SIZE)),
            (auxv::RANDOM, Aux::Bytes(random.clone())),
        ],
    )
    .unwrap();

    assert_eq!(sp % 16, 0, "the psABI requires a 16-byte aligned sp");
    let word = |i: u64| mem.read_u64(sp + i * 8).unwrap();
    let cstr = |mut at: u64| {
        let mut out = Vec::new();
        loop {
            let mut b = [0u8; 1];
            mem.read_bytes(at, &mut b).unwrap();
            if b[0] == 0 {
                return String::from_utf8(out).unwrap();
            }
            out.push(b[0]);
            at += 1;
        }
    };

    assert_eq!(word(0), 2, "argc");
    assert_eq!(cstr(word(1)), "prog");
    assert_eq!(cstr(word(2)), "one");
    assert_eq!(word(3), 0, "argv is NULL terminated");
    assert_eq!(cstr(word(4)), "PATH=/");
    assert_eq!(cstr(word(5)), "HOME=/root");
    assert_eq!(word(6), 0, "envp is NULL terminated");
    assert_eq!((word(7), word(8)), (auxv::PAGESZ, PAGE_SIZE));
    assert_eq!(word(9), auxv::RANDOM);
    let mut bytes = [0u8; 16];
    mem.read_bytes(word(10), &mut bytes).unwrap();
    assert_eq!(&bytes[..], &random[..], "AT_RANDOM points at the bytes");
    assert_eq!((word(11), word(12)), (auxv::NULL, 0));

    // The pairs reported back are the pairs on the stack, `Aux::Bytes`
    // resolved to where its bytes went. Everything that asserts on an
    // auxiliary vector below reads it from here rather than re-deriving it.
    assert_eq!(
        pairs,
        vec![(auxv::PAGESZ, PAGE_SIZE), (auxv::RANDOM, word(10))]
    );
}

#[test]
fn the_initial_stack_is_built_in_the_guests_word_size_and_byte_order() {
    // No core in this build is 32-bit or big-endian yet, and the stack is the
    // one structure the loader writes that a guest reads with ordinary loads,
    // so it is checked here against the format alone: a 32-bit big-endian
    // process — m68k, a big-endian MIPS — gets four-byte slots, most
    // significant byte first.
    let mem = UserMemory::new(32);
    let top = 0x8000_0000u64;
    mem.map_at(top - 0x10000, 0x10000, Prot::RW, "[stack]")
        .unwrap();
    let elf = Elf {
        class: Class::Elf32,
        data: Endian::Big,
        machine: 0,
    };
    let (sp, pairs) = build_stack(
        &mem,
        &elf,
        top,
        &["prog"],
        &["A=b"],
        &[(auxv::PAGESZ, Aux::Num(PAGE_SIZE))],
    )
    .unwrap();
    assert_eq!(sp % 16, 0);
    let word = |i: u64| {
        let mut b = [0u8; 4];
        mem.read_bytes(sp + i * 4, &mut b).unwrap();
        u64::from(u32::from_be_bytes(b))
    };
    assert_eq!(word(0), 1, "argc");
    let mut argv0 = [0u8; 5];
    mem.read_bytes(word(1), &mut argv0).unwrap();
    assert_eq!(&argv0, b"prog\0");
    assert_eq!(word(2), 0, "argv is NULL terminated");
    assert_ne!(word(3), 0, "envp[0]");
    assert_eq!(word(4), 0, "envp is NULL terminated");
    assert_eq!((word(5), word(6)), (auxv::PAGESZ, PAGE_SIZE));
    assert_eq!((word(7), word(8)), (auxv::NULL, 0));
    assert_eq!(pairs, vec![(auxv::PAGESZ, PAGE_SIZE)]);
}

#[test]
fn an_image_of_either_class_and_either_byte_order_loads() {
    // The loader reads whatever class and byte order the architecture
    // declares, and refuses the others. Every core in this table today is
    // ELF64 little-endian, so the other three combinations are checked
    // against the format alone — the same synthetic file, written by the same
    // builder, loaded by the same loader — which is what an architecture
    // that needs one of them will be standing on.
    for class in [Class::Elf32, Class::Elf64] {
        for data in [Endian::Little, Endian::Big] {
            let elf = Elf {
                class,
                data,
                machine: 0x1234,
            };
            let text = elf.headers(2);
            let file = elf_file(
                &elf,
                BASE + text,
                ET_EXEC,
                &[
                    Seg {
                        vaddr: BASE,
                        flags: PF_R | PF_X,
                        data: vec![0xc3; 16],
                        memsz: 0,
                    },
                    Seg {
                        vaddr: 0x2_0000,
                        flags: PF_R | PF_W,
                        data: vec![0x5a; 8],
                        memsz: 0x1800,
                    },
                ],
                None,
            );
            let what = format!("{class:?} {data:?}");
            let mem = UserMemory::new(48);
            let image = load(&mem, &file, &elf, PIE_BASE).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(image.entry, BASE + text, "{what}");
            assert_eq!(image.phdr, BASE + elf.ehdr_size(), "{what}");
            assert_eq!(image.phent, elf.phdr_size(), "{what}");
            assert_eq!(image.phnum, 2, "{what}");
            assert_eq!(image.brk, 0x2_2000, "{what}");
            let maps = mem.mappings();
            assert_eq!(maps.len(), 2, "{what}: {maps:?}");
            assert_eq!((maps[0].base, maps[0].prot), (BASE, Prot::RX), "{what}");
            assert_eq!((maps[1].base, maps[1].prot), (0x2_0000, Prot::RW), "{what}");
            let mut buf = [0u8; 8];
            mem.read_bytes(0x2_0000, &mut buf).unwrap();
            assert_eq!(buf, [0x5a; 8], "{what}");
            mem.read_bytes(0x2_0008, &mut buf).unwrap();
            assert_eq!(buf, [0; 8], "{what}: bss");

            // Every other class and byte order is somebody else's file.
            for (oc, od) in [
                (Class::Elf32, Endian::Little),
                (Class::Elf32, Endian::Big),
                (Class::Elf64, Endian::Little),
                (Class::Elf64, Endian::Big),
            ] {
                if (oc, od) == (class, data) {
                    continue;
                }
                let other = Elf {
                    class: oc,
                    data: od,
                    ..elf
                };
                let err = load(&UserMemory::new(48), &file, &other, PIE_BASE)
                    .expect_err(&format!("{what} read as {oc:?} {od:?}"));
                assert!(err.starts_with("ELF:"), "{err}");
            }
        }
    }

    // And an ELF32 segment that runs past 4 GiB wraps on the machine it was
    // built for, so it is refused even though a 64-bit sum would not wrap.
    let elf = Elf {
        class: Class::Elf32,
        data: Endian::Little,
        machine: 0x1234,
    };
    let mut file = elf_file(
        &elf,
        BASE + elf.headers(1),
        ET_EXEC,
        &[Seg {
            vaddr: BASE,
            flags: PF_R | PF_X,
            data: vec![0; 4],
            memsz: 0,
        }],
        None,
    );
    let memsz = elf.ehdr_size() + elf.phdr_fields().memsz;
    elf.put(&mut file, memsz, 4, 0xffff_0000);
    let err = load(&UserMemory::new(48), &file, &elf, PIE_BASE).expect_err("a wrapping segment");
    assert!(err.contains("wraps"), "{err}");
}

// ---------------------------------------------------------------------------
// The policy
// ---------------------------------------------------------------------------

/// A kernel over a scratch map with one thread, for the calls that need no
/// guest executing.
fn scratch_kernel(arch: &'static Arch) -> (Arc<UserMemory>, Kernel) {
    scratch_kernel_staged(arch, Stage::empty())
}

/// [`scratch_kernel`], with a namespace.
fn scratch_kernel_staged(arch: &'static Arch, stage: Stage) -> (Arc<UserMemory>, Kernel) {
    let mem = Arc::new(UserMemory::new(48));
    mem.map_at(0x1000, 0x1000, Prot::RW, "scratch").unwrap();
    let main = (arch.start)(&mem, 0, 0);
    let mut world = World::new(Arc::new(Journal::new()), counting_entropy());
    world.stage = stage;
    let kernel = Kernel::new(
        arch,
        Arc::clone(&mem),
        Arc::new(GuestClock::new()),
        world,
        0x10_0000,
        main,
    );
    (mem, kernel)
}

/// The first architecture this build has, for the tests that are about the
/// policy rather than about an instruction set.
fn any_arch() -> &'static Arch {
    ARCHES[0]
}

const ENOENT: i64 = -2;
const EBADF: i64 = -9;

#[test]
fn no_host_path_resolves_however_it_is_asked_for() {
    // The policy in one test: there is no host filesystem, so the answer does
    // not depend on the path, the directory fd, or the flags — and the paths
    // below are the ones a guest would try if it were looking.
    let (mem, mut kernel) = scratch_kernel(any_arch());
    for path in [
        "/etc/shadow",
        "/proc/self/exe",
        "/proc/self/mem",
        "../../../etc/passwd",
        "/dev/urandom",
        "/",
        "",
    ] {
        let mut bytes = path.as_bytes().to_vec();
        bytes.push(0);
        mem.write_bytes(0x1000, &bytes).unwrap();
        for nr in [nr::OPENAT, nr::FACCESSAT, nr::READLINKAT, nr::NEWFSTATAT] {
            assert_eq!(
                kernel.ask(nr, &[u64::MAX, 0x1000, 0, 0]),
                ENOENT,
                "{nr} on {path:?}"
            );
        }
    }
    // A path pointer the guest made up is refused rather than followed.
    assert_eq!(
        kernel.ask(nr::OPENAT, &[u64::MAX, 0xdead_0000, 0, 0]),
        ENOENT
    );
    assert!(kernel.files.iter().all(Option::is_none));
}

#[test]
fn the_one_openable_path_describes_the_guest_and_not_the_host() {
    // `/proc/self/maps`, served out of `UserMemory::mappings` — the reason
    // that method exists, and the whole of what a level-3 guest may be told.
    let (mem, mut kernel) = scratch_kernel(any_arch());
    mem.map_at(0x50_0000, 0x1000, Prot::RX, "elf").unwrap();
    mem.map_at(0x60_0000, 0x2000, Prot::RW, "[stack]").unwrap();
    mem.write_bytes(0x1000, b"/proc/self/maps\0").unwrap();

    let fd = kernel.ask(nr::OPENAT, &[u64::MAX, 0x1000, 0, 0]);
    assert_eq!(fd, 3, "the first descriptor above the standard three");
    let fd = fd as u64;

    // Read it the way stdio would, in pieces.
    let mut text = Vec::new();
    loop {
        let n = kernel.ask(nr::READ, &[fd, 0x1000, 64]);
        assert!(n >= 0, "read failed with {n}");
        if n == 0 {
            break;
        }
        let mut buf = alloc::vec![0u8; n as usize];
        mem.read_bytes(0x1000, &mut buf).unwrap();
        text.extend_from_slice(&buf);
    }
    let text = String::from_utf8(text).unwrap();
    assert!(
        text.contains("0000000000500000-0000000000501000 r-xp"),
        "{text}"
    );
    assert!(text.contains("[stack]"), "{text}");
    assert!(
        !text.contains("elf"),
        "only bracketed names are printed: {text}"
    );

    assert_eq!(kernel.ask(nr::CLOSE, &[fd]), 0);
    // And it is gone: a closed descriptor is not a descriptor.
    assert_eq!(kernel.ask(nr::READ, &[fd, 0x1000, 1]), EBADF);
}

#[test]
fn an_alternate_stack_query_says_there_is_none() {
    // The stub that returned zero and wrote nothing was worse than wrong: a
    // caller reads its own uninitialised buffer as "an alternate stack is
    // already installed" and skips installing one. Comparing the emulated
    // trace against the same program's native trace is what found it, and
    // this is the assertion that keeps it found.
    let (mem, mut kernel) = scratch_kernel(any_arch());
    mem.write_bytes(0x1000, &[0xff; 24]).unwrap();
    assert_eq!(kernel.ask(nr::SIGALTSTACK, &[0, 0x1000]), 0);
    let mut out = [0u8; 24];
    mem.read_bytes(0x1000, &mut out).unwrap();
    assert_eq!(u64::from_le_bytes(out[..8].try_into().unwrap()), 0);
    assert_eq!(
        u32::from_le_bytes(out[8..12].try_into().unwrap()),
        2,
        "SS_DISABLE"
    );

    // Install one, and it comes back.
    let mut new = [0u8; 24];
    new[..8].copy_from_slice(&0x4000u64.to_le_bytes());
    new[16..24].copy_from_slice(&0x2000u64.to_le_bytes());
    mem.write_bytes(0x1000, &new).unwrap();
    kernel.ask(nr::SIGALTSTACK, &[0x1000, 0]);
    kernel.ask(nr::SIGALTSTACK, &[0, 0x1000]);
    mem.read_bytes(0x1000, &mut out).unwrap();
    assert_eq!(u64::from_le_bytes(out[..8].try_into().unwrap()), 0x4000);
    assert_eq!(u64::from_le_bytes(out[16..24].try_into().unwrap()), 0x2000);
    assert_eq!(u32::from_le_bytes(out[8..12].try_into().unwrap()), 0);
}

#[test]
fn a_mapping_is_anonymous_or_it_is_a_staged_file() {
    const ENODEV: i64 = -19;
    const STAGED: &str = "/lib/libsomething.so";
    let arch = any_arch();
    let (mem, mut kernel) = scratch_kernel_staged(
        arch,
        Stage::empty().with(STAGED, (0..64u8).cycle().take(0x1800).collect()),
    );

    // Anonymous, with the -1 every libc passes, is granted.
    let base = kernel.ask(nr::MMAP, &[0, 0x2000, 3, 0x22, u64::MAX, 0]);
    assert!(base > 0, "mmap returned {base:#x}");
    assert_eq!(kernel.mem.mapping_at(base as u64).unwrap().prot, Prot::RW);

    // A descriptor that was never opened cannot be mapped, whatever it says.
    assert_eq!(kernel.ask(nr::MMAP, &[0, 0x1000, 3, 0x02, 3, 0]), EBADF);

    // A staged file can be, privately, and the bytes are the bytes `read`
    // would have returned. This is the call a dynamic loader lives in.
    mem.write_bytes(0x1000, STAGED.as_bytes()).unwrap();
    mem.write_bytes(0x1000 + STAGED.len() as u64, &[0]).unwrap();
    let fd = kernel.ask(nr::OPENAT, &[0, 0x1000, 0, 0]);
    assert_eq!(fd, 3, "the staged file opened");
    let at = kernel.ask(nr::MMAP, &[0, 0x1800, 3, 0x02, fd as u64, 0x1000]);
    assert!(at > 0, "mmap returned {at:#x}");
    let mut got = [0u8; 8];
    mem.read_bytes(at as u64, &mut got).unwrap();
    // The staged file holds `i % 64` at byte `i`, and the offset asked for is
    // a multiple of 64, so the mapping starts back at zero.
    let want: Vec<u8> = (0..64u8).cycle().take(8).collect();
    assert_eq!(
        &got[..],
        &want[..],
        "the mapping is the file's bytes at 0x1000"
    );
    // The mapping is a page multiple and the file ran out at 0x800, so the
    // rest is zero — not whatever the host had on its next page.
    let mut tail = [0xffu8; 8];
    mem.read_bytes(at as u64 + 0x800, &mut tail).unwrap();
    assert_eq!(tail, [0u8; 8]);

    // `MAP_SHARED` of a file would have to write back somewhere, and there is
    // nowhere: the stage is fixed and the guest cannot add to it.
    assert_eq!(
        kernel.ask(nr::MMAP, &[0, 0x1000, 3, 0x01, fd as u64, 0]),
        ENODEV
    );
    // An offset that is not page aligned is refused rather than rounded, so a
    // loader that got one wrong is told rather than handed a library shifted
    // by eight bytes and left to fault somewhere else.
    assert_eq!(
        kernel.ask(nr::MMAP, &[0, 0x1000, 3, 0x02, fd as u64, 8]),
        -22
    );
}

#[test]
fn a_guest_can_open_exactly_what_was_staged_and_nothing_beside_it() {
    const STAGED: &str = "/lib/libgreet.so";
    let arch = any_arch();
    let (mem, mut kernel) =
        scratch_kernel_staged(arch, Stage::empty().with(STAGED, b"ELF-ish bytes".to_vec()));
    let ask = |kernel: &mut Kernel, nr: u64, path: &str, extra: &[u64]| -> i64 {
        mem.write_bytes(0x1000, path.as_bytes()).unwrap();
        mem.write_bytes(0x1000 + path.len() as u64, &[0]).unwrap();
        let mut args = alloc::vec![0u64, 0x1000];
        args.extend_from_slice(extra);
        kernel.ask(nr, &args)
    };

    // The staged name resolves, through every call that takes a path.
    assert_eq!(ask(&mut kernel, nr::OPENAT, STAGED, &[0, 0]), 3);
    assert_eq!(ask(&mut kernel, nr::FACCESSAT, STAGED, &[4, 0]), 0);
    assert_eq!(ask(&mut kernel, nr::NEWFSTATAT, STAGED, &[0x1400, 0]), 0);

    // Nothing else does — including names one character away from it, names
    // that a host would resolve to the same file, and the host paths the
    // policy exists to refuse. There is no prefix, no root and no lookup
    // rule: there is a map, and a path is in it or it is not.
    for missing in [
        "/lib/libgreet.so.1",
        "/lib/libgreet.s",
        "/lib//libgreet.so",
        "/lib/../lib/libgreet.so",
        "libgreet.so",
        "/etc/shadow",
        "/proc/self/exe",
        "/",
    ] {
        assert_eq!(
            ask(&mut kernel, nr::OPENAT, missing, &[0, 0]),
            ENOENT,
            "{missing}"
        );
        assert_eq!(
            ask(&mut kernel, nr::FACCESSAT, missing, &[4, 0]),
            ENOENT,
            "{missing}"
        );
        assert_eq!(
            ask(&mut kernel, nr::NEWFSTATAT, missing, &[0x1400, 0]),
            ENOENT,
            "{missing}"
        );
    }

    // And the stage is read-only from inside, said **at the open**: a guest
    // that asks for write access, or to create or truncate, is told the
    // namespace is read-only rather than handed a descriptor that will refuse
    // its first `write`. A real program branches on which of the two it got —
    // SQLite opens a database read-write and falls back to read-only on
    // exactly this errno — so the lie is not harmless even though nothing can
    // be written either way.
    const EROFS: i64 = -30;
    assert_eq!(
        ask(&mut kernel, nr::OPENAT, STAGED, &[2, 0]),
        EROFS,
        "O_RDWR"
    );
    assert_eq!(
        ask(&mut kernel, nr::OPENAT, STAGED, &[0o101, 0]),
        EROFS,
        "O_WRONLY|O_CREAT"
    );
    // The read-only descriptor from the top of the test is still the only one.
    let mut buf = [0u8; 13];
    assert_eq!(kernel.ask(nr::READ, &[3, 0x1000, 13]), 13);
    mem.read_bytes(0x1000, &mut buf).unwrap();
    assert_eq!(&buf[..], b"ELF-ish bytes");
    assert_eq!(kernel.ask(nr::WRITE, &[3, 0x1000, 4]), EBADF);
}

#[test]
fn a_descriptor_reads_scattered_at_a_position_and_at_an_offset() {
    // The three calls a real C program that opens a file needs and three Rust
    // ones did not: **`readv`**, because musl's `__stdio_read` fills the
    // `FILE`'s buffer and the caller's in one call; **`pread64`**, because
    // SQLite reads a page at an absolute offset; and **`fcntl`**, because it
    // locks the file first and reads `-ENOSYS` as a disk error.
    const STAGED: &str = "/work/data";
    let arch = any_arch();
    let (mem, mut kernel) = scratch_kernel_staged(
        arch,
        Stage::empty().with(STAGED, (0..=255u8).collect::<Vec<u8>>()),
    );
    mem.write_bytes(0x1000, b"/work/data\0").unwrap();
    let fd = kernel.ask(nr::OPENAT, &[0, 0x1000, 0, 0]) as u64;
    assert_eq!(fd, 3);

    // A scatter read into two buffers, and the position moved by the total.
    let iov = 0x1100u64;
    mem.write_bytes(iov, &0x1200u64.to_le_bytes()).unwrap();
    mem.write_bytes(iov + 8, &4u64.to_le_bytes()).unwrap();
    mem.write_bytes(iov + 16, &0x1300u64.to_le_bytes()).unwrap();
    mem.write_bytes(iov + 24, &6u64.to_le_bytes()).unwrap();
    assert_eq!(kernel.ask(nr::READV, &[fd, iov, 2]), 10);
    let mut first = [0u8; 4];
    let mut second = [0u8; 6];
    mem.read_bytes(0x1200, &mut first).unwrap();
    mem.read_bytes(0x1300, &mut second).unwrap();
    assert_eq!(first, [0, 1, 2, 3], "the first iovec");
    assert_eq!(second, [4, 5, 6, 7, 8, 9], "and the second continues it");
    assert_eq!(kernel.ask(nr::LSEEK, &[fd, 0, 1]), 10, "the position moved");

    // `pread` reads where it was told and **leaves the position alone**. That
    // second half is the whole reason the call exists, and a `pread` written
    // as a seek and a read would pass every other assertion here.
    assert_eq!(kernel.ask(nr::PREAD64, &[fd, 0x1200, 4, 200]), 4);
    mem.read_bytes(0x1200, &mut first).unwrap();
    assert_eq!(first, [200, 201, 202, 203]);
    assert_eq!(
        kernel.ask(nr::LSEEK, &[fd, 0, 1]),
        10,
        "and did not move it"
    );
    // Past the end is a short read, not an error.
    assert_eq!(kernel.ask(nr::PREAD64, &[fd, 0x1200, 16, 250]), 6);
    assert_eq!(kernel.ask(nr::PREAD64, &[fd, 0x1200, 16, 4096]), 0);

    // `F_SETFD` is remembered, because `F_GETFD` is a query and a query that
    // answers zero tells a caller its own set did not take.
    assert_eq!(kernel.ask(nr::FCNTL, &[fd, fc::GETFD, 0]), 0);
    assert_eq!(kernel.ask(nr::FCNTL, &[fd, fc::SETFD, fc::CLOEXEC]), 0);
    assert_eq!(kernel.ask(nr::FCNTL, &[fd, fc::GETFD, 0]), 1);

    // A lock is granted — one process, no host file, nothing to conflict —
    // and `F_GETLK` says so in the guest's own `struct flock`.
    mem.write_bytes(0x1400, &[0xff; 32]).unwrap();
    assert_eq!(kernel.ask(nr::FCNTL, &[fd, fc::SETLK, 0x1400]), 0);
    assert_eq!(kernel.ask(nr::FCNTL, &[fd, fc::GETLK, 0x1400]), 0);
    let mut flock = [0u8; 2];
    mem.read_bytes(0x1400, &mut flock).unwrap();
    assert_eq!(u16::from_le_bytes(flock), fc::UNLCK, "F_UNLCK");

    // A descriptor that is not open is `-EBADF` through all three, and a
    // command this stand-in does not know is *refused* rather than answered.
    for nr in [nr::READV, nr::PREAD64] {
        assert_eq!(kernel.ask(nr, &[9, iov, 1, 0]), EBADF, "{nr}");
    }
    assert_eq!(kernel.ask(nr::FCNTL, &[9, fc::GETFD, 0]), EBADF);
    assert_eq!(kernel.ask(nr::FCNTL, &[fd, 0xbeef, 0]), -22);
    assert_eq!(
        kernel.refused,
        alloc::vec![0x2_0000 | 0xbeef],
        "an unknown fcntl command is named, not hidden behind -EINVAL"
    );
}

#[test]
fn only_the_three_standard_descriptors_exist() {
    let (mem, mut kernel) = scratch_kernel(any_arch());
    mem.write_bytes(0x1000, b"nope").unwrap();
    for fd in [3u64, 42, u64::MAX] {
        assert_eq!(kernel.ask(nr::WRITE, &[fd, 0x1000, 4]), EBADF, "fd {fd}");
    }
    // fd 0 is at end of file rather than an error: a program that reads
    // standard input gets a clean EOF, not a mystery.
    assert_eq!(kernel.ask(nr::READ, &[0, 0x1000, 4]), 0);
    assert!(kernel.stdout.is_empty() && kernel.stderr.is_empty());
}

#[test]
fn the_heap_grows_and_shrinks_through_brk() {
    let (mem, mut kernel) = scratch_kernel(any_arch());
    let base = 0x10_0000u64;
    assert_eq!(
        kernel.ask(nr::BRK, &[0]) as u64,
        base,
        "brk(0) reports where it is"
    );
    assert_eq!(kernel.ask(nr::BRK, &[base + 0x2800]) as u64, base + 0x2800);
    // The guest can now use every byte it asked for.
    mem.write_bytes(base + 0x27ff, b"!").unwrap();
    assert!(mem.write_bytes(base + 0x3000, b"!").is_err());
    // And giving it back unmaps the pages that are wholly above the new break.
    assert_eq!(kernel.ask(nr::BRK, &[base]) as u64, base);
    assert!(mem.write_bytes(base + 0x27ff, b"!").is_err());
}

#[test]
fn uname_reports_the_architecture_the_guest_is_actually_on() {
    // Not decoration: a `uname` that answered "riscv64" on an AArch64 guest is
    // the kind of thing that only surfaces three layers up, in a build script
    // that picks the wrong code path.
    for arch in ARCHES {
        let (mem, mut kernel) = scratch_kernel(arch);
        assert_eq!(kernel.ask(nr::UNAME, &[0x1000]), 0);
        let mut out = vec![0u8; 6 * 65];
        mem.read_bytes(0x1000, &mut out).unwrap();
        let field = |i: usize| {
            let f = &out[i * 65..(i + 1) * 65];
            String::from_utf8_lossy(&f[..f.iter().position(|b| *b == 0).unwrap()]).into_owned()
        };
        assert_eq!(field(0), "Linux");
        assert_eq!(field(4), arch.uname);
    }
}

// ---------------------------------------------------------------------------
// Threads
// ---------------------------------------------------------------------------

#[test]
fn a_clone_that_is_not_a_thread_is_refused_rather_than_half_done() {
    // `fork` needs a process model, and this stand-in has one process. The
    // refusal is explicit because the alternative — creating a thread that
    // shares an address space the caller asked *not* to share — is a guest
    // that corrupts itself much later.
    let (_mem, mut kernel) = scratch_kernel(any_arch());
    const EINVAL: i64 = -22;
    // No flags at all: a `fork`.
    assert_eq!(kernel.ask(nr::CLONE, &[0, 0x4000, 0, 0, 0]), EINVAL);
    // A thread with no stack of its own.
    let thread = cl::VM | cl::THREAD | cl::SIGHAND;
    assert_eq!(kernel.ask(nr::CLONE, &[thread, 0, 0, 0, 0]), EINVAL);
    assert_eq!(kernel.threads.len(), 1);
}

#[test]
fn clone3_reads_its_arguments_out_of_guest_memory() {
    // The only call in this table whose arguments are a *struct* rather than
    // registers, which gives it two failure modes `clone` does not have: the
    // field order, and the fact that it carries the stack's bottom and a
    // length where `clone` carries the top. Both are checked here rather than
    // only through a glibc guest, because the corpus is optional and this is
    // not.
    let (mem, mut kernel) = scratch_kernel(any_arch());
    const EINVAL: i64 = -22;
    const EFAULT: i64 = -14;
    let at = 0x1000u64;
    let thread = cl::VM | cl::THREAD | cl::SIGHAND;
    // `struct clone_args` through `tls`, which is `CLONE_ARGS_SIZE_VER0`.
    let args = |flags: u64, ptid: u64, stack: u64, len: u64| {
        let mut buf = [0u8; 64];
        for (i, v) in [flags, 0, 0, ptid, 0, stack, len, 0].iter().enumerate() {
            buf[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
        }
        buf
    };

    // Shorter than VER0 is not a `clone_args`, whatever it points at.
    mem.write_bytes(at, &args(thread, 0, 0, 0x4000)).unwrap();
    assert_eq!(kernel.ask(nr::CLONE3, &[at, 56]), EINVAL);
    // A pointer that does not resolve is `EFAULT` rather than `EINVAL`: a
    // caller can act on the difference.
    assert_eq!(kernel.ask(nr::CLONE3, &[0xdead_0000, 64]), EFAULT);
    // No stack at all is the same `fork`-shaped refusal `clone` gives.
    mem.write_bytes(at, &args(thread, 0, 0, 0)).unwrap();
    assert_eq!(kernel.ask(nr::CLONE3, &[at, 64]), EINVAL);
    assert_eq!(kernel.threads.len(), 1);

    // The *length* is what makes the top, so a base of zero and a length of
    // 16 KiB is a stack where the same base alone was not. A size larger than
    // VER0 is read as far as is understood — 88 is what glibc actually
    // passes, and refusing it would refuse every real caller.
    let ptid = 0x1800u64;
    mem.write_bytes(at, &args(thread | cl::PARENT_SETTID, ptid, 0, 0x4000))
        .unwrap();
    let tid = kernel.ask(nr::CLONE3, &[at, 88]);
    assert!(tid > 1, "a new thread rather than the caller: {tid}");
    assert_eq!(kernel.threads.len(), 2);
    let mut wrote = [0u8; 4];
    mem.read_bytes(ptid, &mut wrote).unwrap();
    assert_eq!(
        u32::from_le_bytes(wrote),
        tid as u32,
        "CLONE_PARENT_SETTID writes the child's id where the struct said"
    );
}

#[test]
fn a_futex_wait_blocks_and_a_wake_releases_exactly_who_it_said() {
    // The scheduler contract, driven directly: three threads park on one word
    // and a wake of two releases the first two, in arrival order. Arrival
    // order is a *choice* — the kernel promises only "some waiter" — and it
    // has to be one, or a replay diverges the first time two threads contend.
    let arch = any_arch();
    let (mem, mut kernel) = scratch_kernel(arch);
    let word = 0x1000u64;
    mem.write_bytes(word, &7u32.to_le_bytes()).unwrap();

    // Three siblings, each parked on the word.
    let mut ids = vec![kernel.current];
    for _ in 0..2 {
        let child = kernel.main_thread().spawn(0x2000);
        let id = kernel.threads.insert(child.core());
        kernel.tasks.insert(
            id,
            Task {
                thread: child,
                clear_child_tid: 0,
                altstack: None,
                sigmask: 0,
            },
        );
        ids.push(id);
    }
    for id in &ids {
        kernel.current = *id;
        assert_eq!(kernel.futex(word, fx::WAIT | fx::PRIVATE_FLAG, 7, 0), 0);
        assert_eq!(
            kernel.threads.state(*id),
            Some(ThreadState::Blocked { until: None })
        );
    }
    // Nothing is runnable, and rsemu says so rather than spinning.
    assert!(kernel.threads.run_next().is_none());

    assert_eq!(kernel.futex(word, fx::WAKE | fx::PRIVATE_FLAG, 2, 0), 2);
    assert_eq!(kernel.threads.state(ids[0]), Some(ThreadState::Runnable));
    assert_eq!(kernel.threads.state(ids[1]), Some(ThreadState::Runnable));
    assert_eq!(
        kernel.threads.state(ids[2]),
        Some(ThreadState::Blocked { until: None }),
        "a wake of two woke two"
    );
    // And a wait whose word has already moved on does not block at all.
    mem.write_bytes(word, &8u32.to_le_bytes()).unwrap();
    kernel.current = ids[0];
    assert_eq!(
        kernel.futex(word, fx::WAIT | fx::PRIVATE_FLAG, 7, 0),
        -errno::AGAIN
    );
}

#[test]
fn a_timed_futex_wait_reports_a_timeout_by_jumping_virtual_time() {
    // No host sleeps anywhere: the deadline is a virtual instant, `run_next`
    // jumps the clock to it because nothing else is runnable, and the thread
    // resumes with the answer that was preloaded when it blocked.
    let arch = any_arch();
    let (mem, mut kernel) = scratch_kernel(arch);
    let word = 0x1000u64;
    mem.write_bytes(word, &0u32.to_le_bytes()).unwrap();
    // A `timespec` of ten milliseconds, at a scratch address above the word.
    let ts = 0x1100u64;
    mem.write_bytes(ts, &0u64.to_le_bytes()).unwrap();
    mem.write_bytes(ts + 8, &10_000_000u64.to_le_bytes())
        .unwrap();

    let id = kernel.current;
    assert_eq!(
        kernel.futex(word, fx::WAIT | fx::PRIVATE_FLAG, 0, ts),
        -errno::TIMEDOUT,
        "the answer a wait that is never woken gets, written when it blocks"
    );
    let before = kernel.clock.ticks();
    assert!(matches!(
        kernel.threads.state(id),
        Some(ThreadState::Blocked { until: Some(_) })
    ));
    // The thread has no code under it, so it stops immediately — but virtual
    // time has moved to the deadline, which is the whole point.
    kernel.threads.run_next();
    assert!(
        kernel.clock.nanos() >= 10_000_000,
        "virtual time jumped to the deadline: {} ns from {before} ticks",
        kernel.clock.nanos()
    );
}

/// The reservation race, hand-assembled, with no toolchain and no guest
/// program: two threads, one word, one preemption in the wrong place.
///
/// What [`a_siblings_store_breaks_this_cores_reservation`] asserts, built here
/// rather than taken from the threaded guest because the guest only reaches
/// the sequence on one of the two architectures — `rustc` emits a
/// single-instruction `amoadd.d` on RISC-V and an `ldxr`/`stxr` loop on an
/// AArch64 part without `FEAT_LSE`. Neither compiler and neither instruction
/// set was ever the point: it was that **the exclusive monitor was per core**,
/// and level-3 threads are one core each over one map.
fn reservation_race(arch: &'static Arch, res: Reservation) -> (u64, u64, u64) {
    let asm = arch.asm;
    /// Where the contended word and the two status words live.
    const DATA: u64 = 0x2_0000;
    /// Long enough that the first thread's quantum ends inside it, and that
    /// the second thread has finished by the time the first gets back.
    const PAD: usize = 400;
    const A_WROTE: u64 = 0xaaaa;
    const B_WROTE: u64 = 0xbbbb;

    // The thread that reserves, is preempted, and stores anyway.
    let mut a = Vec::new();
    a.extend((asm.li)(Asm::TMP, DATA));
    a.extend((asm.li)(2, A_WROTE));
    a.extend((res.lr)(0, Asm::TMP));
    a.extend(asm.nop.repeat(PAD));
    a.extend((res.sc)(1, 2, Asm::TMP));
    a.extend((asm.li)(3, DATA + 8));
    a.extend((asm.st)(1, 3));
    a.extend((asm.li)(0, 0));
    a.extend(arch.sys(nr::EXIT_GROUP));

    // The thread that runs while it is preempted, and does its own complete
    // reserve-and-store on the same word.
    let mut b = Vec::new();
    b.extend((asm.li)(Asm::TMP, DATA));
    b.extend((asm.li)(2, B_WROTE));
    b.extend((res.lr)(0, Asm::TMP));
    b.extend((res.sc)(1, 2, Asm::TMP));
    b.extend((asm.li)(3, DATA + 16));
    b.extend((asm.st)(1, 3));
    b.extend((asm.li)(0, 0));
    b.extend(arch.sys(nr::EXIT_GROUP));

    let header = arch.elf.headers(2);
    let entry_a = BASE + header;
    let entry_b = entry_a + a.len() as u64;
    let mut text = a;
    text.extend_from_slice(&b);
    let file = elf_file(
        &arch.elf,
        entry_a,
        ET_EXEC,
        &[
            Seg {
                vaddr: BASE,
                flags: PF_R | PF_X,
                data: text,
                memsz: 0,
            },
            Seg {
                vaddr: DATA,
                flags: PF_R | PF_W,
                data: vec![0; 24],
                memsz: 0x1000,
            },
        ],
        None,
    );

    let mem = Arc::new(UserMemory::new(48));
    mem.set_placement(PAGE_SIZE, STACK_TOP - STACK_SIZE)
        .unwrap();
    load(&mem, &file, &arch.elf, PIE_BASE).unwrap();
    mem.map_at(STACK_TOP - STACK_SIZE, STACK_SIZE, Prot::RW, "[stack]")
        .unwrap();

    let clock = Arc::new(GuestClock::new());
    let first = (arch.start)(&mem, entry_a, STACK_TOP);
    let second = first.spawn(STACK_TOP - 0x10000);
    second.core().set_pc(entry_b);

    let threads = ThreadSet::new(Arc::clone(&clock));
    // Short enough that the first thread is preempted inside its pad, which is
    // the whole experiment. A real consumer's quantum is thousands of times
    // this and only makes the race rarer, never impossible.
    threads.set_quantum(8);
    threads.insert(first.core());
    threads.insert(second.core());

    let mut live = 2;
    while live > 0 {
        assert!(
            clock.ticks() < 1_000_000,
            "{}: the race never finished",
            arch.name
        );
        let Some(stop) = threads.run_next() else {
            panic!("{}: nothing is runnable", arch.name)
        };
        let Some(exit) = stop.exit else { continue };
        assert_eq!(
            exit.reason,
            ExitReason::SYSCALL,
            "{}: unexpected exit at {:#x}",
            arch.name,
            exit.pc
        );
        threads.remove(stop.thread);
        live -= 1;
    }

    (
        mem.read_u64(DATA).unwrap(),
        mem.read_u64(DATA + 8).unwrap(),
        mem.read_u64(DATA + 16).unwrap(),
    )
}

#[test]
fn a_siblings_store_breaks_this_cores_reservation() {
    // **The ledger entry, shrunk.**
    //
    // This test used to assert the defect. The exclusive monitor lived in the
    // core's own execution state — RISC-V's `reservation`, AArch64's
    // `State::exclusive` — and was broken only by a store *that core* made, so
    // a `sc`/`stxr` the architecture requires to fail succeeded instead and the
    // sibling's update was lost. Level-3 threads are one core each over one
    // `UserMemory`, which is how it was found.
    //
    // `core::space::ExclusiveMonitor` is the fix: a reservation table on the
    // address space, one slot per core, consulted by every store that reaches
    // `SpaceView::write_span`. That is AArch64's *global* monitor (DDI 0487
    // B2.9) and RISC-V's reservation set — the same object seen twice. The
    // core's own field stays as the local monitor, and a store-conditional now
    // needs both to agree.
    //
    // So the assertions are inverted, on both architectures: the first
    // thread's store-conditional must now *fail*, and the word must still hold
    // what the second thread put there.
    //
    // An architecture with no reservation pair is skipped, by name: x86 has
    // `LOCK CMPXCHG`, which compares a value rather than watching an address,
    // so there is no instruction sequence there that this question is about.
    for arch in ARCHES {
        let Some(res) = arch.asm.reservation else {
            #[cfg(feature = "std")]
            std::eprintln!(
                "usermode: {} has no load-reserved/store-conditional pair; \
                 the reservation race does not apply",
                arch.name
            );
            continue;
        };
        let (word, a_status, b_status) = reservation_race(arch, res);
        assert_eq!(
            b_status, 0,
            "{}: the second thread's own pair should store",
            arch.name
        );
        assert_ne!(
            a_status, 0,
            "{}: the first thread's store-conditional succeeded even though a \
             sibling wrote the reservation set in between — the global \
             exclusive monitor is not being consulted",
            arch.name
        );
        assert_eq!(
            word, 0xbbbb,
            "{}: the second thread's update survived, because the first \
             thread's conditional store did not happen",
            arch.name
        );
    }
}

// ---------------------------------------------------------------------------
// Determinism: the two doors entropy comes through
// ---------------------------------------------------------------------------

#[test]
fn at_random_and_getrandom_both_go_through_the_journal() {
    // A guest that asks for eight bytes and writes them to fd 1, so both
    // doors are visible in one run: `AT_RANDOM` while the stack is built, and
    // `getrandom` from the program.
    for arch in ARCHES {
        let asm = arch.asm;
        let buf = 0x2_0000u64;
        let text = arch.elf.headers(2);
        let code = {
            let mut c = Vec::new();
            c.extend((asm.li)(0, buf));
            c.extend((asm.li)(1, 8));
            c.extend((asm.li)(2, 0));
            c.extend(arch.sys(nr::GETRANDOM));
            c.extend((asm.li)(0, 1));
            c.extend((asm.li)(1, buf));
            c.extend((asm.li)(2, 8));
            c.extend(arch.sys(nr::WRITE));
            c.extend((asm.li)(0, 0));
            c.extend(arch.sys(nr::EXIT_GROUP));
            c
        };
        let file = elf_file(
            &arch.elf,
            BASE + text,
            ET_EXEC,
            &[
                Seg {
                    vaddr: BASE,
                    flags: PF_R | PF_X,
                    data: code,
                    memsz: 0,
                },
                Seg {
                    vaddr: buf,
                    flags: PF_R | PF_W,
                    data: vec![0; 8],
                    memsz: 0x1000,
                },
            ],
            None,
        );

        // Record, with an entropy source that is *not* a function of the
        // program.
        let recording = Arc::new(Journal::with_mode(JournalMode::Record));
        let mut counter = 0u8;
        let live = run(
            arch,
            &file,
            &["g"],
            &[],
            World::new(
                Arc::clone(&recording),
                alloc::boxed::Box::new(move |len| {
                    counter = counter.wrapping_add(1);
                    vec![counter; len]
                }),
            ),
            1_000_000,
        )
        .unwrap_or_else(|e| panic!("{}: {e}", arch.name));
        assert_eq!(live.stdout, vec![2u8; 8]);
        assert_eq!(live.random, vec![1u8; 16]);
        assert_eq!(recording.len(), 2, "AT_RANDOM and one getrandom");

        // Replay, with a source that panics. Nothing else in the run may reach
        // the host, and the output is identical.
        recording.set_mode(JournalMode::Replay);
        let replayed = run(
            arch,
            &file,
            &["g"],
            &[],
            World::new(Arc::clone(&recording), Kernel::replay_guard()),
            1_000_000,
        )
        .unwrap();
        assert_eq!(replayed.stdout, live.stdout);
        assert_eq!(replayed.random, live.random);
        assert_eq!(replayed.trace, live.trace);
        assert_eq!(replayed.ticks, live.ticks);
        assert_eq!(recording.remaining(), 0);

        // A recording survives the file format, which is what makes `rsemu
        // replay` on another host a thing rather than an aspiration.
        let bytes = recording.encode().unwrap();
        let decoded = Arc::new(Journal::decode(&bytes).unwrap());
        decoded.set_mode(JournalMode::Replay);
        let from_file = run(
            arch,
            &file,
            &["g"],
            &[],
            World::new(decoded, Kernel::replay_guard()),
            1_000_000,
        )
        .unwrap();
        assert_eq!(from_file.stdout, live.stdout);
    }
}

#[test]
fn a_run_is_a_function_of_the_program_alone() {
    // Two runs, two everythings, and the whole trace agrees — including the
    // virtual clock, which is what `clock_gettime` would have answered from.
    for arch in ARCHES {
        let file = hello_elf(arch, b"deterministic\n");
        let first = run_synthetic(arch, &file).unwrap();
        let second = run_synthetic(arch, &file).unwrap();
        assert_eq!(first.stdout, second.stdout);
        assert_eq!(first.trace, second.trace);
        assert_eq!(first.ticks, second.ticks);
        assert!(first.ticks > 0);
    }
}

// ---------------------------------------------------------------------------
// The milestone: real statically linked Linux binaries
// ---------------------------------------------------------------------------

/// Run the named built guest on every architecture this build has one for,
/// reporting what it did.
///
/// The corpus rule applies even though these are *built* rather than
/// downloaded (CLAUDE.md, Testing): a compiler's output is not a source file
/// and does not belong in the repository, so without the fixture the test says
/// what to run and passes. Everything above this line runs unconditionally.
#[cfg(feature = "std")]
fn run_built_guest(
    name: &str,
    argv: &[&str],
    envp: &[&str],
    budget: u64,
    check: impl Fn(&'static Arch, &Outcome),
) {
    run_built_guest_staged(name, argv, envp, budget, |_| Stage::empty(), check);
}

/// [`run_built_guest`], with a per-architecture set of staged files.
///
/// `stage` is called once per architecture, before anything runs, and what it
/// returns is the whole namespace that architecture's guest will see. It is a
/// closure rather than a value because the files a dynamically linked guest
/// needs are its own architecture's.
#[cfg(feature = "std")]
fn run_built_guest_staged(
    name: &str,
    argv: &[&str],
    envp: &[&str],
    budget: u64,
    stage: impl Fn(&'static Arch) -> Stage,
    check: impl Fn(&'static Arch, &Outcome),
) {
    let mut ran = 0;
    for arch in ARCHES {
        if run_built_guest_on(arch, name, argv, envp, budget, stage(arch), &check).is_some() {
            ran += 1;
        }
    }
    if ran == 0 {
        std::eprintln!(
            "usermode: no {name} guest for any architecture in this build. Build one with\n    \
             scripts/fetch-testdata.sh usermode-guests"
        );
    }
}

/// One built guest on one named architecture, recorded and then replayed with
/// the host unplugged. `None` if this checkout has not built that guest.
///
/// Split out of [`run_built_guest_staged`] because an architecture is not only
/// an entry in [`ARCHES`]: [`a64::ARCH_LSE`] is the same instruction set on a
/// *part* with `FEAT_LSE`, and the interesting statement about it is a
/// comparison against the same guest on the part without — which needs the
/// outcome back rather than only an assertion over it.
#[cfg(feature = "std")]
fn run_built_guest_on(
    arch: &'static Arch,
    name: &str,
    argv: &[&str],
    envp: &[&str],
    budget: u64,
    staged: Stage,
    check: impl Fn(&'static Arch, &Outcome),
) -> Option<Outcome> {
    {
        let bytes = guest_binary(&std::format!("{name}-{}", arch.suffix))?;
        let journal = Arc::new(Journal::with_mode(JournalMode::Record));
        let mut world = World::new(Arc::clone(&journal), counting_entropy());
        world.stage = staged.clone();
        let out = run(arch, &bytes, argv, envp, world, budget)
            .unwrap_or_else(|e| panic!("{}: {e}", arch.name));

        std::eprintln!(
            "usermode/{name} on {}: {} syscall(s), {} thread(s), {} tick(s); refused {:?}",
            arch.name,
            out.trace.len(),
            out.threads,
            out.ticks,
            out.refused
        );
        std::eprintln!(
            "usermode/{name} on {}: stdout {:?}",
            arch.name,
            String::from_utf8_lossy(&out.stdout)
        );
        // The trace is the discovery tool, and it is how this module was
        // written: run the same program natively under `strace` and compare
        // call for call. It is behind a variable only because a hundred and
        // thirty pairs are noise in a passing run.
        if std::env::var("RSEMU_USERMODE_TRACE").is_ok() {
            std::eprintln!("usermode/{name} on {}: TRACE {:?}", arch.name, out.trace);
        }
        if !out.stderr.is_empty() {
            std::eprintln!(
                "usermode/{name} on {}: stderr {:?}",
                arch.name,
                String::from_utf8_lossy(&out.stderr)
            );
        }
        check(arch, &out);

        // The whole run replays with the host unplugged.
        journal.set_mode(JournalMode::Replay);
        let mut world = World::new(Arc::clone(&journal), Kernel::replay_guard());
        world.stage = staged;
        let replayed = run(arch, &bytes, argv, envp, world, budget).expect("the guest replayed");
        assert_eq!(replayed.stdout, out.stdout);
        assert_eq!(replayed.trace, out.trace);
        assert_eq!(replayed.ticks, out.ticks);
        // The replay consumed the recording exactly. Together with the
        // entropy source that panics, that is *"the journal is the only
        // door"* stated in two directions — nothing reached the host, and
        // nothing the host said went unused. A dynamically linked guest adds
        // library placements and an open order to the things that have to be
        // a function of the program, and this is where a recorded one would
        // have shown up.
        assert_eq!(journal.remaining(), 0, "{}: {name}", arch.name);
        Some(out)
    }
}

#[cfg(feature = "std")]
#[test]
fn a_real_static_linux_binary_prints_and_exits_zero() {
    run_built_guest(
        "hello",
        &["hello"],
        &["RSEMU=1"],
        4_000_000_000,
        |_, out| {
            assert_eq!(out.status, 0, "the guest exited {}", out.status);
            assert!(out.stderr.is_empty(), "the guest wrote to fd 2");
            assert!(out.refused.is_empty(), "refused {:?}", out.refused);
            assert_eq!(
                String::from_utf8_lossy(&out.stdout),
                "hello from level 3\nargv = [\"hello\"]\nRSEMU = Some(\"1\")\n",
                "the guest read its own argv and environment off the stack the \
             loader built, so a stack that is subtly wrong fails here rather \
             than later"
            );
        },
    );
}

#[cfg(feature = "std")]
#[test]
fn a_real_threaded_binary_spawns_joins_and_agrees_on_the_answer() {
    /// Four threads, ten thousand increments each — `tests/usermode/threads.rs`.
    const TOTAL: u64 = 40_000;

    run_built_guest("threads", &["threads"], &[], 20_000_000_000, |arch, out| {
        assert_eq!(out.status, 0, "the guest exited {}", out.status);
        assert!(out.stderr.is_empty(), "the guest wrote to fd 2");
        assert!(out.refused.is_empty(), "refused {:?}", out.refused);
        assert_eq!(
            out.threads, 8,
            "one main thread, four workers and three sleepers"
        );

        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let lines: Vec<&str> = stdout.lines().collect();
        assert_eq!(
            lines.len(),
            3,
            "{}: the guest printed {stdout:?}",
            arch.name
        );
        // Every worker ran its closure and every `join` returned: that is
        // `clone`, the child's `clear_child_tid`, and the `futex` the joiner
        // was parked on, all three or none.
        assert_eq!(lines[0], "joined [0, 1, 2, 3]", "{}", arch.name);
        // Three threads blocked on a condition variable with no deadline and
        // one `FUTEX_WAKE` released them. A thread blocked with no deadline is
        // only ever runnable again because somebody woke it, so reaching this
        // line at all is the wake having worked.
        assert_eq!(lines[2], "rendezvous ok", "{}", arch.name);

        let counter: u64 = lines[1]
            .strip_prefix("counter = ")
            .and_then(|n| n.parse().ok())
            .unwrap_or_else(|| panic!("{}: {:?}", arch.name, lines[1]));
        // **No ledger line here any more, on either architecture.** This used
        // to accept any count on a target whose `fetch_add` is an `ldxr`/`stxr`
        // loop — `aarch64-unknown-linux-musl`'s baseline is Armv8.0 without
        // `FEAT_LSE`, so it is — because the exclusive monitor was core-local
        // and a preemption between the two let a sibling's increment be
        // overwritten. It landed 32038 of 40000. With
        // `core::space::ExclusiveMonitor` the sibling's store breaks the
        // reservation, the `stxr` fails, and the loop retries: one arithmetic
        // answer, whatever the compiler emitted for it.
        assert_eq!(
            counter, TOTAL,
            "{}: every increment must land — whether `fetch_add` is one \
             instruction or an `ldxr`/`stxr` loop is the compiler's business, \
             not the answer's",
            arch.name
        );
    });
}

/// What `tests/usermode/threads.rs` prints when every increment landed.
#[cfg(all(feature = "std", feature = "cpu-arm-a64"))]
const THREADS_TOTAL: &str = "counter = 40000";

/// The same threaded binary, on a part that has `FEAT_LSE` and says so.
///
/// This is `AT_HWCAP` doing what an auxiliary vector is *for*, measured rather
/// than asserted. `aarch64-unknown-linux-musl`'s baseline is Armv8.0, so
/// `threads-aarch64` cannot contain an inline `LDADD` — but it does contain
/// fourteen LSE words, in compiler-rt's out-of-line atomics, behind a runtime
/// branch on `__aarch64_have_lse_atomics`. That variable is initialised from
/// bit 8 of `AT_HWCAP`. On [`a64::ARCH`] the bit is clear, the branch goes to
/// the `ldxr`/`stxr` loop, and those fourteen words are never fetched; on
/// [`a64::ARCH_LSE`] the bit is set and they are every atomic the program does.
///
/// One binary, two parts, two instruction streams, one answer. That last
/// clause is the load-bearing one: a level-3 guest is *told about itself*, and
/// this is the first test here where what it was told changes what it runs.
///
/// The ticks are the evidence. They cannot be equal — an `LDADD` is one
/// instruction where the loop is five and retries under contention — so
/// asserting they differ is asserting the guest actually took the branch,
/// without this module having to know how to count LSE instructions.
#[cfg(all(feature = "std", feature = "cpu-arm-a64"))]
#[test]
fn an_lse_part_says_so_in_at_hwcap_and_the_guest_changes_what_it_executes() {
    let base = run_built_guest_on(
        &a64::ARCH,
        "threads",
        &["threads"],
        &[],
        20_000_000_000,
        Stage::empty(),
        |_, _| {},
    );
    let lse = run_built_guest_on(
        &a64::ARCH_LSE,
        "threads",
        &["threads"],
        &[],
        20_000_000_000,
        Stage::empty(),
        |_, _| {},
    );
    let (Some(base), Some(lse)) = (base, lse) else {
        std::eprintln!(
            "usermode: no threads-aarch64 guest in this build. Build one with\n    \
             scripts/fetch-testdata.sh usermode-guests"
        );
        return;
    };

    // The arithmetic is the program's and does not depend on the part.
    assert_eq!(lse.status, 0, "the guest exited {}", lse.status);
    assert!(lse.refused.is_empty(), "refused {:?}", lse.refused);
    assert_eq!(lse.stdout, base.stdout, "the same program, the same answer");
    assert!(
        String::from_utf8_lossy(&lse.stdout).contains(THREADS_TOTAL),
        "every increment landed through `LDADD` too: {:?}",
        String::from_utf8_lossy(&lse.stdout)
    );
    assert_eq!(lse.threads, base.threads, "the same threads either way");

    // And the execution is not the program's.
    assert_ne!(
        lse.ticks, base.ticks,
        "if these are equal the guest ignored `HWCAP_ATOMICS` and this test \
         is measuring nothing"
    );
    std::eprintln!(
        "usermode/threads: {} ticks without HWCAP_ATOMICS, {} with",
        base.ticks,
        lse.ticks
    );
}

/// The same, with a **whole glibc** in it rather than compiler-rt.
///
/// The point of running this one too is that glibc's AArch64 startup is the
/// largest piece of third-party code in this corpus that *reads* `AT_HWCAP`:
/// `init_cpu_features` keys its ifunc resolvers off it, so setting a bit is
/// not a local change to one dispatch variable but an input to a whole
/// library's idea of what part it is on. Four of the six defects this module
/// has found came from giving glibc something it had not been given before,
/// and this is the cheapest way to give it one more.
#[cfg(all(feature = "std", feature = "cpu-arm-a64"))]
#[test]
fn a_whole_glibc_is_told_about_lse_too_and_still_agrees_on_the_answer() {
    let stage = |arch: &'static Arch| guest_root(&std::format!("glibc-{}.root", arch.suffix));
    let base = run_built_guest_on(
        &a64::ARCH,
        "glibc-threads",
        &["glibc-threads"],
        &["LD_LIBRARY_PATH=/lib"],
        40_000_000_000,
        stage(&a64::ARCH),
        |_, _| {},
    );
    let lse = run_built_guest_on(
        &a64::ARCH_LSE,
        "glibc-threads",
        &["glibc-threads"],
        &["LD_LIBRARY_PATH=/lib"],
        40_000_000_000,
        stage(&a64::ARCH_LSE),
        |_, _| {},
    );
    let (Some(base), Some(lse)) = (base, lse) else {
        std::eprintln!(
            "usermode: no glibc-threads-aarch64 guest in this build. Build one with\n    \
             scripts/fetch-testdata.sh usermode-guests"
        );
        return;
    };
    assert_eq!(lse.status, 0, "the guest exited {}", lse.status);
    assert!(lse.refused.is_empty(), "refused {:?}", lse.refused);
    assert_eq!(lse.stdout, base.stdout, "the same program, the same answer");
    assert!(
        String::from_utf8_lossy(&lse.stdout).contains(THREADS_TOTAL),
        "every increment landed: {:?}",
        String::from_utf8_lossy(&lse.stdout)
    );
    std::eprintln!(
        "usermode/glibc-threads: {} ticks and {} calls without HWCAP_ATOMICS, \
         {} and {} with",
        base.ticks,
        base.trace.len(),
        lse.ticks,
        lse.trace.len()
    );
}

/// A guest **compiled** for `FEAT_LSE`, and the part that refuses it.
///
/// `threads-lse-aarch64` is the same source built `-C target-feature=+lse`, so
/// the atomics are inline in the guest's own text rather than behind
/// compiler-rt's dispatch: ninety-eight LSE words including the byte forms
/// (`casb`, `swpb`) that an Armv8.0 `.text` never contains at all.
///
/// Both directions are the test. On a Neoverse N1 it runs and agrees with the
/// answer every other build of this program gives. On a Cortex-A53 it must
/// **not** run — `FEAT_LSE`'s encodings are `UNDEFINED` on a part without it,
/// which is exactly how a guest probes for the feature, and a core that
/// decoded them anyway would make `Config::cortex_a53` a claim no test above
/// this one could catch.
#[cfg(all(feature = "std", feature = "cpu-arm-a64"))]
#[test]
fn a_guest_built_for_lse_runs_on_the_part_with_it_and_is_refused_by_the_one_without() {
    let Some(bytes) = guest_binary("threads-lse-aarch64") else {
        std::eprintln!(
            "usermode: no threads-lse-aarch64 guest in this build. Build one with\n    \
             scripts/fetch-testdata.sh usermode-guests"
        );
        return;
    };

    let out = run_built_guest_on(
        &a64::ARCH_LSE,
        "threads-lse",
        &["threads-lse"],
        &[],
        20_000_000_000,
        Stage::empty(),
        |_, out| {
            assert_eq!(out.status, 0, "the guest exited {}", out.status);
            assert!(out.stderr.is_empty(), "the guest wrote to fd 2");
            assert!(out.refused.is_empty(), "refused {:?}", out.refused);
        },
    )
    .expect("the guest is right here");
    assert!(
        String::from_utf8_lossy(&out.stdout).contains(THREADS_TOTAL),
        "forty thousand increments through inline LSE atomics: {:?}",
        String::from_utf8_lossy(&out.stdout)
    );

    // And the negative, which is the half that keeps the feature lattice
    // honest. The diagnostic is the one `run` prints for an encoding the core
    // declined, and it is matched on so that a future change failing here for
    // some *other* reason does not quietly pass.
    let world = World::new(Arc::new(Journal::new()), counting_entropy());
    let err = run(
        &a64::ARCH,
        &bytes,
        &["threads-lse"],
        &[],
        world,
        20_000_000_000,
    )
    .expect_err("a Cortex-A53 has no FEAT_LSE and must refuse its encodings");
    assert!(
        err.contains("does not implement"),
        "the Armv8.0 part refused it for the wrong reason: {err}"
    );
    std::eprintln!("usermode/threads-lse on aarch64 without FEAT_LSE: {err}");
}

/// A dynamically linked program, and a **real** dynamic loader.
///
/// `tests/usermode/dynamic/` is an `ET_DYN` executable with a `PT_INTERP`, one
/// `DT_NEEDED`, a data relocation and a function relocation — which is the
/// shape of essentially every program on a real system. Nothing here processes
/// a relocation: the loader the fetch script staged does that, and the string
/// on standard output lives in the shared object, so it is on screen only if
/// both relocations were resolved by somebody who is not this module.
///
/// What rsemu's consumer supplies is the three things §2.1 says an operating
/// system supplies and no more: the two images at bases it chose, an
/// auxiliary vector describing each to the other, and a namespace containing
/// exactly the files the harness staged.
#[cfg(feature = "std")]
#[test]
fn a_real_dynamically_linked_binary_finds_its_libraries_and_runs() {
    run_built_guest_staged(
        "dynamic",
        &["dynamic"],
        // The loader is told where to look, so the paths it opens are a
        // function of this list rather than of a search order compiled into
        // somebody else's libc. Everything it then asks for has to be in the
        // stage under the name it asks for, or it does not exist.
        &["LD_LIBRARY_PATH=/lib"],
        40_000_000_000,
        |arch| guest_root(&std::format!("dynamic-{}.root", arch.suffix)),
        |arch, out| {
            assert_eq!(out.status, 0, "the guest exited {}", out.status);
            assert!(out.stderr.is_empty(), "the loader complained");
            assert!(out.refused.is_empty(), "refused {:?}", out.refused);
            assert_eq!(
                String::from_utf8_lossy(&out.stdout),
                "hello from a shared obj\n",
                "{}: the string lives in the shared object",
                arch.name
            );
            let aux = |key: u64| out.auxv.iter().find(|(k, _)| *k == key).map(|(_, v)| *v);
            // Not zero, which is the one-line statement that an interpreter
            // ran at all: a static binary is told zero there.
            assert_eq!(aux(auxv::BASE), Some(INTERP_BASE), "{}", arch.name);
            assert_eq!(
                aux(auxv::PHDR),
                Some(PIE_BASE + arch.elf.ehdr_size()),
                "{}",
                arch.name
            );
        },
    );
}

/// The same experiment with a **whole C library** in it, which is the hardest
/// thing this module runs.
///
/// `tests/usermode/hello.rs` — the static milestone guest, unchanged — linked
/// against a real glibc instead of statically against musl, and run under that
/// glibc's own `ld.so`. Everything the shared-object test does happens here
/// too and then keeps going: the loader opens each library by path out of the
/// stage, maps its segments with a file-backed `mmap`, trims them to their
/// alignment with `munmap`, applies every relocation, resolves the ifuncs
/// glibc picks its `memcpy` and `strlen` with, transfers control, and runs a C
/// library's entire startup — `__libc_early_init`, TLS, the stack guard, the
/// standard streams — before the program's own first line.
///
/// It runs to completion on **both** architectures, and the two are not the
/// same shape, which is the point of running both:
///
/// | | AArch64 | RISC-V |
/// | --- | --- | --- |
/// | objects the loader places | 2 | 4 |
/// | syscalls | 59 | 62 |
///
/// The RISC-V guest is linked against a pre-2.34 glibc, so `libpthread`,
/// `libdl` and `librt` are still `DT_NEEDED`s of their own rather than having
/// been merged into `libc.so.6` — four images to place, relocate and order
/// instead of two, which is what a great deal of shipped software still looks
/// like.
///
/// **Ledgered on an instruction gap only.** This is the one guest whose
/// contents nobody here chose: it is whichever glibc the host had, so a
/// missing instruction in `src/cpu/` is reported and skipped rather than
/// failed — exactly as it is for the third-party corpus, and through the same
/// runner. That is not hypothetical history. Until the A64 core grew the
/// halving-narrow three-different group, this guest stopped at `strlen+0x68`
/// on `ADDHN v2.8b, v1.8h, v1.8h` after forty-two syscalls having refused
/// nothing, and the ledger entry said so. Every other failure — a refused
/// syscall, a segment that did not map, a wrong auxiliary vector — is this
/// module's and fails.
#[cfg(feature = "std")]
#[test]
fn a_whole_glibc_links_relocates_and_runs_to_completion() {
    run_third_party_staged(
        "glibc",
        &["glibc"],
        &["RSEMU=1", "LD_LIBRARY_PATH=/lib"],
        |arch| guest_root(&std::format!("glibc-{}.root", arch.suffix)),
        |arch, out| {
            // The guest *is* `hello.rs`, so its output is `hello.rs`'s. A C
            // library between the two changes the trace and nothing else,
            // which is the whole claim.
            assert_eq!(
                String::from_utf8_lossy(&out.stdout),
                "hello from level 3\nargv = [\"glibc\"]\nRSEMU = Some(\"1\")\n",
                "{}",
                arch.name
            );
        },
    );
}

/// The same C library with **four guest threads** in it.
///
/// `tests/usermode/threads.rs`, the threaded milestone guest, linked against
/// the same glibc and run in the same namespace as the guest above. Worth its
/// own entry because a libc's threading is the part of it least like any other
/// libc's: musl's `pthread_create` is one `clone` and a futex, and glibc's
/// registers a robust-list head and an `rseq` area per thread, sets the
/// guard page with an `mprotect` of its own, and unregisters both on the way
/// out. None of that is reachable from the static musl guest, and all of it
/// lands on [`ThreadSet`](crate::ThreadSet).
///
/// It agrees with the musl guest on the answer, which is the assertion that
/// matters: forty thousand increments contended between four threads, joined,
/// and then three more threads released off a condition variable.
#[cfg(feature = "std")]
#[test]
fn a_whole_glibc_spawns_threads_that_agree_on_the_answer() {
    run_third_party_staged(
        "glibc-threads",
        &["glibc-threads"],
        &["LD_LIBRARY_PATH=/lib"],
        |arch| guest_root(&std::format!("glibc-{}.root", arch.suffix)),
        |arch, out| {
            assert_eq!(
                String::from_utf8_lossy(&out.stdout),
                "joined [0, 1, 2, 3]\ncounter = 40000\nrendezvous ok\n",
                "{}",
                arch.name
            );
        },
    );
}

// ---------------------------------------------------------------------------
// Third-party software: programs whose authors never heard of this emulator
// ---------------------------------------------------------------------------
//
// `tests/usermode/*.rs` are ours, and a guest written in the same repository as
// the harness that runs it is a weak witness however carefully it was written:
// it can only ask for what somebody here thought to implement. §2.1 says the
// point of this exercise is to *"find every place that surface is not actually
// usable"*, and the only reliable way to do that is to run software that was
// never aimed at it.
//
// Three programs, chosen for what they ask of the ABI rather than for fame:
// **sqlite** opens files, seeks in them, reads pages at absolute offsets and
// locks them; **lua** is a runtime with floating point, a garbage collector and
// string pattern matching; **sbase** is coreutils, so the answers can be
// compared against the host's own `sha256sum` and `wc` byte for byte.
//
// What they found, in the order they found it, is the value of this section:
//
// | | |
// | --- | --- |
// | `mstatus.FS` was Off on RISC-V | a hart entered a level-3 process with the FP unit *disabled*, because `hello` and `threads` never execute an FP instruction and AArch64's counterpart (`CPACR_EL1.FPEN`) had been written years before there was anything to notice with |
// | no `readv` | musl's `__stdio_read` fills the `FILE` buffer and the caller's in one call, so **every** C program that reads a file through stdio needs it, and no Rust guest did |
// | no `pread64` | SQLite reads a database page at an absolute offset while a `read` cursor is elsewhere in the same descriptor |
// | no `fcntl` | SQLite takes a shared lock before reading, and turns `-ENOSYS` there into "disk I/O error" |
// | no `riscv_hwprobe` | glibc's RISC-V `ld.so` asks the kernel what the hart has before it picks an ifunc. It is the one number in `nr` that is **not** architecture-neutral: `asm-generic` reserves 244..259 for architecture-private calls and RISC-V spends two, so "implement the shared table" leaves a hole on exactly one of two architectures |
// | no `clone3` | glibc's `pthread_create` asks for it first and falls back to `clone` on `-ENOSYS`, so the *output was already right* and only the refusal list said anything. The arguments are a struct in guest memory rather than five registers, which is the only call here shaped that way |
//
// Each is a hole in *this* module, which is the consumer's half — none needed
// anything from rsemu and none needed the sandbox widened. The last two came
// from a real C library rather than from the three programs below; a glibc is
// third-party software too, and it is the one guest here whose contents nobody
// chose, because it is whatever the host had.

/// The namespace the third-party guests run in: the fixture database, the
/// script that queries it, a Lua program and a text file.
#[cfg(feature = "std")]
fn third_party_stage(arch: &'static Arch) -> Stage {
    guest_root(&std::format!("thirdparty-{}.root", arch.suffix))
}

/// Run a third-party guest on every architecture the corpus has one for, in
/// the shared fixture namespace.
#[cfg(feature = "std")]
fn run_third_party(
    name: &str,
    argv: &[&str],
    envp: &[&str],
    check: impl Fn(&'static Arch, &Outcome),
) {
    run_third_party_staged(name, argv, envp, third_party_stage, check);
}

/// [`run_third_party`], with a per-architecture namespace of its own.
///
/// Like [`run_built_guest_staged`] with one difference, and it is a ledger
/// rather than a loosening: a run that stops because **the core does not
/// implement an instruction** is reported and skipped rather than failed.
/// Every other failure — a refused syscall, a memory fault, a deadlock, a
/// budget overrun — is this module's and fails the test.
///
/// That distinction is the reason the fault message says which of the two it
/// was, and prints the encoding: an instruction gap belongs to `src/cpu/`,
/// and a report that names the word is a report somebody there can act on.
/// It matters more here than anywhere else in this file, because these are
/// the guests **nobody here chose the contents of** — the third-party corpus
/// is pinned but a host's own `glibc` is whatever that host installed.
#[cfg(feature = "std")]
fn run_third_party_staged(
    name: &str,
    argv: &[&str],
    envp: &[&str],
    stage_of: impl Fn(&'static Arch) -> Stage,
    check: impl Fn(&'static Arch, &Outcome),
) {
    /// Generous: `lua` runs a sieve to a hundred thousand, which is eighty
    /// million ticks, and the point of a budget is to catch a guest that has
    /// stopped making progress rather than to time one.
    const BUDGET: u64 = 40_000_000_000;

    let mut ran = 0;
    for arch in ARCHES {
        let Some(bytes) = guest_binary(&std::format!("{name}-{}", arch.suffix)) else {
            continue;
        };
        let stage = stage_of(arch);
        let journal = Arc::new(Journal::with_mode(JournalMode::Record));
        let mut world = World::new(Arc::clone(&journal), counting_entropy());
        world.stage = stage.clone();
        let out = match run(arch, &bytes, argv, envp, world, BUDGET) {
            Ok(out) => out,
            Err(why) if why.contains("does not implement") => {
                std::eprintln!("usermode/{name} on {}: ledgered — {why}", arch.name);
                continue;
            }
            Err(why) => panic!("{}: {why}", arch.name),
        };
        std::eprintln!(
            "usermode/{name} {argv:?} on {}: {} syscall(s), {} tick(s); refused {:?}",
            arch.name,
            out.trace.len(),
            out.ticks,
            out.refused
        );
        std::eprintln!(
            "usermode/{name} on {}: stdout {:?}",
            arch.name,
            String::from_utf8_lossy(&out.stdout)
        );
        if std::env::var("RSEMU_USERMODE_TRACE").is_ok() {
            std::eprintln!("usermode/{name} on {}: TRACE {:?}", arch.name, out.trace);
        }
        assert!(out.refused.is_empty(), "refused {:?}", out.refused);
        check(arch, &out);

        // And it replays with the host unplugged, exactly as our own guests
        // do. A third-party program is where a hidden non-determinism would
        // actually show up — it is the first thing here that opens files it
        // was not told about by name, orders them itself, and reads a clock.
        journal.set_mode(JournalMode::Replay);
        let mut world = World::new(Arc::clone(&journal), Kernel::replay_guard());
        world.stage = stage;
        let replayed = run(arch, &bytes, argv, envp, world, BUDGET).expect("the guest replayed");
        assert_eq!(replayed.stdout, out.stdout, "{}: {name}", arch.name);
        assert_eq!(replayed.trace, out.trace, "{}: {name}", arch.name);
        assert_eq!(replayed.ticks, out.ticks, "{}: {name}", arch.name);
        assert_eq!(journal.remaining(), 0, "{}: {name}", arch.name);
        ran += 1;
    }
    if ran == 0 {
        std::eprintln!(
            "usermode: no {name} guest for any architecture in this build. Build one with\n    \
             scripts/fetch-testdata.sh usermode-guests"
        );
    }
}

/// SQLite, opening a real database file out of the stage.
///
/// The whole shape of a program that uses a filesystem, in one guest:
/// `faccessat` to see whether the database is there, `openat` it, `fstat` it,
/// `fcntl` a shared lock over it, `pread64` its header and then its pages,
/// `newfstatat` the `-wal` and `-journal` names that are *not* there, and
/// `.read` a second staged file on a second descriptor while the first is
/// still open. Three of those calls did not exist here before this guest
/// asked for them.
///
/// `HOME` is set because without it SQLite goes looking for the user's home
/// directory in `/etc/passwd` — which is not staged, so it warns and carries
/// on. That is the sandbox answering correctly, and it is worth knowing that a
/// real program's response to the policy is a warning on `stderr` rather than
/// a failure.
#[cfg(feature = "std")]
#[test]
fn a_third_party_database_engine_opens_a_real_file_and_answers_a_query() {
    run_third_party(
        "sqlite",
        &["sqlite3", "/work/demo.db", ".read /work/query.sql"],
        &["HOME=/work"],
        |arch, out| {
            assert_eq!(out.status, 0, "{}: sqlite exited {}", arch.name, out.status);
            assert_eq!(
                String::from_utf8_lossy(&out.stdout),
                "osaka\nkyoto\nnara\n4509538\n2870\n",
                "{}: the rows come out of a real SQLite file the loader never \
                 touched, in the order the index gives them",
                arch.name
            );
            assert!(
                out.stderr.is_empty(),
                "{}: sqlite complained: {:?}",
                arch.name,
                String::from_utf8_lossy(&out.stderr)
            );
        },
    );
}

/// Lua, running a program out of the stage.
///
/// The complement of SQLite: almost no syscalls, and everything interesting
/// happening inside the core. A sieve, a coroutine, `string.gmatch`,
/// `table.sort` and a `%.6f` of `sqrt(2) * pi` — which between them are the
/// integer arithmetic, the pointer chasing, the double-precision arithmetic
/// and the `strtod`/`printf` rounding that no hand-written guest tests.
#[cfg(feature = "std")]
#[test]
fn a_third_party_interpreter_runs_a_staged_program() {
    run_third_party("lua", &["lua", "/work/bench.lua"], &[], |arch, out| {
        assert_eq!(out.status, 0, "{}: lua exited {}", arch.name, out.status);
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            "primes below 20000: 2262\n\
             squares: 1,4,9,16,25\n\
             words: BROWN DOG FOX JUMPS LAZY OVER QUICK THE THE\n\
             float: 4.442883\n\
             version: Lua 5.4\n",
            "{}",
            arch.name
        );
    });
}

/// sbase's coreutils, checked against the host's answers rather than against
/// this repository's expectations.
///
/// That is what makes this test different in kind from the two above: the
/// digest, the line count and the checksum below were produced by the *host's*
/// `sha256sum`, `wc` and `cksum` over the same file, so a core that computed
/// something plausible-looking would still fail. The stage is what makes it
/// possible — the guest and the host are reading the same bytes.
#[cfg(feature = "std")]
#[test]
fn a_third_party_coreutils_agrees_with_the_host_byte_for_byte() {
    /// `sha256sum tests/usermode/thirdparty/poem.txt` on the host.
    const DIGEST: &str = "5247febdfa80a88b0bbad97e0b370c8e97d954f8faa0eb75459e25cfad0febbb";

    let cases: Vec<(&[&str], String)> = vec![
        (
            &["sha256sum", "/work/poem.txt"],
            std::format!("{DIGEST}  /work/poem.txt\n"),
        ),
        (
            &["wc", "/work/poem.txt"],
            "7 16 78 /work/poem.txt\n".to_string(),
        ),
        (
            &["cksum", "/work/poem.txt"],
            "155279565 78 /work/poem.txt\n".to_string(),
        ),
        (
            &["sort", "/work/poem.txt"],
            "alpha\nand does it again\njumps over\nmike\nthe lazy dog\n\
             the quick brown fox\nzulu\n"
                .to_string(),
        ),
        (
            &["grep", "the", "/work/poem.txt"],
            "the quick brown fox\nthe lazy dog\n".to_string(),
        ),
    ];
    for (argv, want) in &cases {
        run_third_party("sbase", argv, &[], |arch, out| {
            assert_eq!(
                out.status, 0,
                "{}: {argv:?} exited {}",
                arch.name, out.status
            );
            assert_eq!(
                String::from_utf8_lossy(&out.stdout),
                *want,
                "{}: {argv:?}",
                arch.name
            );
            assert!(
                out.stderr.is_empty(),
                "{}: {argv:?} wrote to fd 2",
                arch.name
            );
        });
    }
}

/// Every file under `$RSEMU_TESTDATA/usermode/<name>`, staged at the guest
/// path its position in that directory implies.
///
/// The directory is walked **here**, in the harness, before anything is
/// running — the same place and the same moment [`guest_binary`] reads the
/// executable. What comes out is a [`Stage`]: a fixed map from guest path to
/// bytes, which is all the syscall kernel ever sees. A guest cannot reach a
/// host path through it because by the time a guest exists there is no host
/// path left to reach.
#[cfg(feature = "std")]
fn guest_root(name: &str) -> Stage {
    fn walk(dir: &std::path::Path, prefix: &str, into: &mut Stage) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        // Sorted, because the stage is guest-visible state and a directory
        // listing's order is the host's (CLAUDE.md, "Determinism"). It cannot
        // change what a lookup answers, but it can change which of two
        // identically named entries won, and that is not a thing to leave to
        // a filesystem.
        let mut names: Vec<_> = entries
            .filter_map(|e| e.ok())
            .map(|e| e.file_name())
            .collect();
        names.sort();
        for file in names {
            let path = dir.join(&file);
            let guest = std::format!("{prefix}/{}", file.to_string_lossy());
            if path.is_dir() {
                walk(&path, &guest, into);
            } else if let Ok(bytes) = std::fs::read(&path) {
                *into = ::core::mem::take(into).with(&guest, bytes);
            }
        }
    }
    let root = std::env::var("RSEMU_TESTDATA")
        .unwrap_or_else(|_| std::format!("{}/testdata", std::env!("CARGO_MANIFEST_DIR")));
    let mut stage = Stage::empty();
    walk(
        std::path::Path::new(&std::format!("{root}/usermode/{name}")),
        "",
        &mut stage,
    );
    stage
}

/// Read the named guest binary, or `None` if this checkout has not built one.
///
/// `RSEMU_USERMODE_GUEST` names a file directly; otherwise
/// `$RSEMU_TESTDATA/usermode/<name>` is where the fetch script puts it.
#[cfg(feature = "std")]
fn guest_binary(name: &str) -> Option<Vec<u8>> {
    if let Ok(path) = std::env::var("RSEMU_USERMODE_GUEST") {
        return std::fs::read(&path).ok();
    }
    let root = std::env::var("RSEMU_TESTDATA")
        .unwrap_or_else(|_| std::format!("{}/testdata", std::env!("CARGO_MANIFEST_DIR")));
    std::fs::read(std::format!("{root}/usermode/{name}")).ok()
}
