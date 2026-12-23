//! The access observer (`rsemu_core::exec::observe`, rsemu issue #326) on the
//! configuration a level-3 consumer actually runs: an x86 or A64 core over a
//! [`UserMemory`], scheduled by a [`ThreadSet`], with the host servicing
//! `SYSCALL` and `FAULT` exits in between.
//!
//! The CPU crates test the observer over a plain address space of RAM. What
//! differs here is everything a process's memory map adds: ranges that are
//! separate mappings, pages that do not exist until a fault handler maps
//! them, read-only ranges, and copy-on-write after a fork. Each of the four
//! worlds below — x86 in 16-bit protected mode with based segments, flat
//! 32-bit protected mode, 64-bit long mode, and A64 at EL0 — runs the same
//! small program and is held to the same expectations.
//!
//! # The guests
//!
//! Synthetic, and written for this file. Each was assembled with `llvm-mc`
//! (LLVM 22) and its bytes are below with the source line beside them; the
//! offsets are the ones `llvm-objdump -d` printed. All four do the same
//! things in the same order to a data area laid out as:
//!
//! | Offset | Mapping | Used for |
//! | --- | --- | --- |
//! | `0x0000` | `data`, read-write | the armed buffer at `0x100..0x120`, a scratch word at `0x900`, the stack below `0x800` |
//! | `0x1000` | `bss`, read-write, a **separate mapping** | the far half of a store that straddles two mappings |
//! | `0x2000` | nothing, until the fault handler maps it | the store that faults on a missing page |
//! | `0x3000` | `rodata`, read-only, until the handler `protect`s it | the store that faults on permissions |
//!
//! The syscall interface is this file's own: the number is in the
//! architecture's usual register, `0` exits and anything else is only noted.

#![cfg(feature = "usermode")]

use std::sync::{Arc, Mutex};

use rsemu_core::exec::observe::{
    AccessKinds, AccessLog, AccessObserver, AccessWatch, MemAccess, MemAccessKind, Verdict,
    WatchSet,
};
use rsemu_core::exec::{Access, ExitMask, ExitReason, ExitingCore};
use rsemu_core::sched::Budget;
use rsemu_usermode::{GuestClock, PAGE_SIZE, Prot, ThreadSet, UserMemory};

use MemAccessKind::{Load, Store};

/// The armed buffer, as an offset into the data area.
const BUF: u64 = 0x100;
/// How long the armed buffer is.
const BUF_LEN: u64 = 0x20;
/// The page that does not exist until the fault handler maps it.
const LATE: u64 = 0x2000;
/// The page that is read-only until the fault handler makes it writable.
const RO: u64 = 0x3000;
/// Where the stack starts, growing down.
const STACK_TOP: u64 = 0x800;

/// What a record says, without its physical address: the `(kind, pc, address,
/// width, value)` a store log is diffed on. The width is the length of
/// `bytes`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Rec {
    kind: MemAccessKind,
    pc: u64,
    address: u64,
    bytes: Vec<u8>,
}

impl Rec {
    fn of(access: &MemAccess) -> Rec {
        Rec {
            kind: access.kind(),
            pc: access.pc(),
            address: access.address(),
            bytes: access.bytes().to_vec(),
        }
    }

    /// Whether any byte of the access is in `first..first + len`.
    fn touches(&self, first: u64, len: u64) -> bool {
        self.address < first + len && first < self.address + self.bytes.len() as u64
    }
}

fn briefs(log: &[MemAccess]) -> Vec<Rec> {
    log.iter().map(Rec::of).collect()
}

/// One guest, ready to run from its first instruction.
struct World {
    mem: Arc<UserMemory>,
    core: Arc<dyn ExitingCore>,
    /// Reads the syscall number out of the stopped core.
    nr: Box<dyn Fn() -> u64>,
    /// The address of the data area as records report it: linear on x86,
    /// segment base included.
    data: u64,
    /// The program counter of the first instruction, as `Exit::pc` and
    /// `MemAccess::pc` report it: an offset in `CS` on x86.
    code: u64,
    /// Every load and store the program makes for its operands, in program
    /// order, written out by hand from the source.
    expected: Vec<Rec>,
    /// The instructions the stop test stops on: `(offset, next offset)` of
    /// the two stores of the same value to the head of the buffer, of a
    /// read-modify-write of it where the program has one, and of the store
    /// to the late page.
    stops: Vec<(u64, u64)>,
    /// The offsets of the stores that fault on the late and the read-only
    /// page.
    late_store: u64,
    ro_store: u64,
}

impl World {
    /// A record of an access of `width` bytes holding `value`, little-endian.
    fn rec(&self, kind: MemAccessKind, at: u64, offset: u64, width: usize, value: u64) -> Rec {
        self.wide(kind, at, offset, &value.to_le_bytes()[..width])
    }

    fn wide(&self, kind: MemAccessKind, at: u64, offset: u64, bytes: &[u8]) -> Rec {
        Rec {
            kind,
            pc: self.code + at,
            address: self.data + offset,
            bytes: bytes.to_vec(),
        }
    }

    fn expected_stores(&self) -> Vec<Rec> {
        let stores = self.expected.iter().filter(|r| r.kind == Store);
        stores.cloned().collect()
    }

    fn attach(&self, watch: AccessWatch) {
        assert!(
            self.core.set_access_watch(Some(watch)),
            "the core refused a watch it says it can honour"
        );
    }

    fn log_everything(&self, kinds: AccessKinds) -> Arc<AccessLog> {
        let log = Arc::new(AccessLog::new());
        self.attach(AccessWatch::everything(kinds, log.clone()));
        log
    }

    /// The four pages of the data area as the guest left them.
    fn data_bytes(&self, mem: &UserMemory) -> Vec<u8> {
        let mut bytes = vec![0u8; 4 * PAGE_SIZE as usize];
        for (page, chunk) in bytes.chunks_mut(PAGE_SIZE as usize).enumerate() {
            // A page nothing mapped reads as it was never written.
            let _ = mem.read_bytes(self.data + page as u64 * PAGE_SIZE, chunk);
        }
        bytes
    }
}

/// Map the data area every guest uses at `data`: two adjacent read-write
/// mappings, a hole, and a read-only page.
fn map_data(mem: &UserMemory, data: u64) {
    mem.map_at(data, PAGE_SIZE, Prot::RW, "data").unwrap();
    mem.map_at(data + 0x1000, PAGE_SIZE, Prot::RW, "bss")
        .unwrap();
    mem.map_at(data + RO, PAGE_SIZE, Prot::READ, "rodata")
        .unwrap();
    assert!(mem.mapping_at(data + LATE).is_none());
    let first = mem.mapping_at(data).unwrap();
    assert_eq!(first.len, PAGE_SIZE, "data and bss stay two mappings");
}

fn map_code(mem: &UserMemory, at: u64, code: &[u8]) {
    let page = at & !(PAGE_SIZE - 1);
    mem.map_at(page, PAGE_SIZE, Prot::RX, "text").unwrap();
    mem.init_bytes(at, code).unwrap();
}

// ---------------------------------------------------------------------------
// The host: the loop a level-3 consumer writes.
// ---------------------------------------------------------------------------

/// What the host's loop saw, with how many records the observer had been
/// shown by then — which is what says where an exit falls in the store log.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Event {
    Syscall {
        nr: u64,
        seen: usize,
    },
    Fault {
        pc: u64,
        address: u64,
        access: Access,
        seen: usize,
    },
    Watch {
        pc: u64,
        address: u64,
        access: Access,
        width: u64,
        /// Where the core will resume.
        resume: u64,
        seen: usize,
    },
}

/// Run `world` to its exit syscall the way a level-3 host does: pull stops
/// from a [`ThreadSet`], service each exit, go round again.
///
/// The fault handler is a small kernel's: a store into a range still shared
/// after a fork gets its private copy, a touch of the late page maps it, and
/// a store into the read-only page makes it writable. Anything else is a bug
/// in the test. `quantum` is the scheduler's tick quantum, or its default.
fn serve(world: &World, seen: &dyn Fn() -> usize, quantum: Option<u64>) -> Vec<Event> {
    let threads = ThreadSet::new(Arc::new(GuestClock::new()));
    if let Some(ticks) = quantum {
        threads.set_quantum(ticks);
    }
    let id = threads.insert(Arc::clone(&world.core));
    let mut events = Vec::new();
    let mut rounds = 0u32;
    while let Some(stop) = threads.run_next() {
        rounds += 1;
        assert!(rounds < 100_000, "the guest never exited: {events:#x?}");
        let Some(exit) = stop.exit else {
            continue; // the quantum ended
        };
        let seen = seen();
        match exit.reason {
            ExitReason::SYSCALL => {
                let nr = (world.nr)();
                events.push(Event::Syscall { nr, seen });
                if nr == 0 {
                    assert!(threads.remove(id));
                }
            }
            ExitReason::FAULT => {
                let event = Event::Fault {
                    pc: exit.pc,
                    address: exit.address,
                    access: exit.access,
                    seen,
                };
                let repeats = events.iter().filter(|e| **e == event).count();
                assert!(repeats < 2, "the same fault a third time: {event:#x?}");
                events.push(event);
                let page = exit.address & !(PAGE_SIZE - 1);
                if world.mem.resolve_write_fault(exit.address).unwrap() {
                    // Copy-on-write: the sharing is broken.
                } else if page == world.data + LATE {
                    world.mem.map_at(page, PAGE_SIZE, Prot::RW, "late").unwrap();
                } else if page == world.data + RO && exit.access == Access::Write {
                    world.mem.protect(page, PAGE_SIZE, Prot::RW).unwrap();
                } else {
                    panic!("a fault the host cannot resolve: {exit:#x?}");
                }
                // Restart the instruction.
                world.core.set_pc(exit.pc);
            }
            ExitReason::WATCH => events.push(Event::Watch {
                pc: exit.pc,
                address: exit.address,
                access: exit.access,
                width: exit.detail,
                resume: world.core.pc(),
                seen,
            }),
            other => panic!("an exit nobody asked for: {other:?} {exit:#x?}"),
        }
    }
    events
}

/// The syscall numbers in `events`, in order.
fn syscalls(events: &[Event]) -> Vec<u64> {
    let numbers = events.iter().filter_map(|e| match e {
        Event::Syscall { nr, .. } => Some(*nr),
        _ => None,
    });
    numbers.collect()
}

/// An observer that keeps everything it is shown and asks the core to stop
/// after a store that touches `stop`.
#[derive(Debug)]
struct StopOn {
    stop: WatchSet,
    seen: Mutex<Vec<MemAccess>>,
}

impl AccessObserver for StopOn {
    fn access(&self, access: &MemAccess) -> Verdict {
        self.seen.lock().unwrap().push(*access);
        let width = u64::from(access.width());
        if self.stop.hits(access.kind(), access.address(), width) {
            Verdict::Stop
        } else {
            Verdict::Continue
        }
    }
}

// ---------------------------------------------------------------------------
// The expectations, the same for every world.
// ---------------------------------------------------------------------------

/// An armed range gets the ordered `(address, width, value, pc)` log of the
/// stores into it and nothing else — a store of the value already there
/// included, and nothing for the stack, the scratch word or the other pages.
fn an_armed_range_logs_its_stores_in_order(world: World) {
    assert_eq!(world.core.observable_accesses(), AccessKinds::ALL);
    assert!(world.core.access_watch().is_none());

    let log = Arc::new(AccessLog::new());
    let mut set = WatchSet::new();
    let armed = world.data + BUF..world.data + BUF + BUF_LEN;
    set.watch(AccessKinds::STORE, armed.clone());
    world.attach(AccessWatch::new(set, log.clone()));
    assert!(world.core.access_watch().is_some());

    let events = serve(&world, &|| log.len(), None);
    assert_eq!(syscalls(&events), [1, 2, 0]);

    let got = briefs(&log.take());
    let want: Vec<Rec> = world
        .expected_stores()
        .into_iter()
        .filter(|r| r.touches(armed.start, BUF_LEN))
        .collect();
    assert_eq!(got, want);

    // The second store wrote the value the first one had: memory did not
    // change, and it is in the log all the same, from its own instruction.
    assert_eq!(got[0].address, got[1].address);
    assert_eq!(got[0].bytes, got[1].bytes);
    assert_ne!(got[0].pc, got[1].pc);
    // A sixteen-byte vector store is one record.
    let vector: Vec<&Rec> = got.iter().filter(|r| r.bytes.len() == 16).collect();
    assert_eq!(vector.len(), 1);
    assert_eq!(vector[0].address, world.data + BUF + 0x10);

    // What the host writes through the map is not the guest storing.
    world.mem.write_bytes(armed.start, &[0xff; 4]).unwrap();
    assert!(log.is_empty());
}

/// A watch on everything sees every store the program makes — the stack's
/// included — and replaying the log onto blank pages rebuilds the data area
/// byte for byte, which is what write coverage relies on.
fn always_on_coverage_sees_every_store(world: World) {
    let log = world.log_everything(AccessKinds::STORE);
    let events = serve(&world, &|| log.len(), None);
    assert_eq!(syscalls(&events), [1, 2, 0]);

    let got = briefs(&log.take());
    assert_eq!(got, world.expected_stores());
    let stack = world.data + STACK_TOP - 0x20;
    assert!(
        got.iter().any(|r| r.touches(stack, 0x20)),
        "no store to the stack in {got:#x?}"
    );

    let mut image = vec![0u8; 4 * PAGE_SIZE as usize];
    for store in &got {
        let at = (store.address - world.data) as usize;
        image[at..at + store.bytes.len()].copy_from_slice(&store.bytes);
    }
    assert!(
        image == world.data_bytes(&world.mem),
        "the store log does not account for what memory holds"
    );
}

/// A watch on loads sees every load and no store.
fn loads_are_reported(world: World) {
    let log = world.log_everything(AccessKinds::LOAD);
    let _ = serve(&world, &|| log.len(), None);
    let loads = world.expected.iter().filter(|r| r.kind == Load);
    let want: Vec<Rec> = loads.cloned().collect();
    assert_eq!(briefs(&log.take()), want);
}

/// Loads and stores together come in program order, and the order does not
/// depend on how the scheduler slices the run: a quantum of one tick, which
/// re-enters the core for every instruction, reports the same records.
fn the_log_does_not_depend_on_the_quantum(world: World, again: World) {
    let log = world.log_everything(AccessKinds::ALL);
    let _ = serve(&world, &|| log.len(), None);
    assert_eq!(briefs(&log.take()), world.expected);

    let log = again.log_everything(AccessKinds::ALL);
    let _ = serve(&again, &|| log.len(), Some(1));
    assert_eq!(briefs(&log.take()), again.expected);
}

/// A store into a page that is not there, or not writable, leaves as a
/// `FAULT` exit and reports nothing; once the host has mapped the page and
/// resumed, the store is reported exactly once.
fn a_faulting_store_is_reported_once_it_has_happened(world: World) {
    let log = world.log_everything(AccessKinds::STORE);
    let events = serve(&world, &|| log.len(), None);

    let stores = world.expected_stores();
    // Everything up to the store to the late page has been seen by the time
    // it faults; the two faulting stores are the last two records.
    let before = stores.len() - 2;
    let late = world.data + LATE;
    let ro = world.data + RO;
    assert_eq!(
        events,
        [
            Event::Syscall {
                nr: 1,
                seen: before
            },
            Event::Fault {
                pc: world.code + world.late_store,
                address: late,
                access: Access::Write,
                seen: before,
            },
            Event::Syscall {
                nr: 2,
                seen: before + 1
            },
            Event::Fault {
                pc: world.code + world.ro_store,
                address: ro,
                access: Access::Write,
                seen: before + 1,
            },
            Event::Syscall {
                nr: 0,
                seen: before + 2
            },
        ]
    );
    let got = briefs(&log.take());
    assert_eq!(got, stores);
    for page in [late, ro] {
        let hits = got.iter().filter(|r| r.touches(page, PAGE_SIZE)).count();
        assert_eq!(hits, 1, "stores reported into {page:#x}");
    }
}

/// An observer that answers `Stop` gets a `WATCH` exit out of the same
/// `ThreadSet::run_next` loop that delivers `SYSCALL` and `FAULT`, after the
/// instruction that stored and before anything later: in order with the
/// syscalls around it, with the record already in the log, and with the core
/// resuming at the next instruction.
fn a_stop_is_a_watch_exit_in_order_with_the_syscalls(world: World) {
    let mut stop = WatchSet::new();
    let head = world.data + BUF;
    let late = world.data + LATE;
    stop.watch(AccessKinds::STORE, head..head + 2);
    stop.watch(AccessKinds::STORE, late..late + PAGE_SIZE);
    let observer = Arc::new(StopOn {
        stop,
        seen: Mutex::new(Vec::new()),
    });
    world.attach(AccessWatch::everything(AccessKinds::ALL, observer.clone()));
    let events = serve(&world, &|| observer.seen.lock().unwrap().len(), None);

    // The log is the one an observer that never stops sees.
    let got = briefs(&observer.seen.lock().unwrap());
    assert_eq!(got, world.expected);

    // How many records the log holds once the instruction at `at` is done.
    let seen_after = |at: u64| {
        let last = world.expected.iter().rposition(|r| r.pc == world.code + at);
        last.expect("the instruction accesses memory") + 1
    };
    let width_of = |at: u64, address: u64| {
        let mut stores = world.expected.iter().filter(|r| r.kind == Store);
        let store = stores.find(|r| r.pc == world.code + at && r.address == address);
        store.expect("the instruction stores there").bytes.len() as u64
    };
    let watch = |&(at, next): &(u64, u64), address: u64| Event::Watch {
        pc: world.code + at,
        address,
        access: Access::Write,
        width: width_of(at, address),
        resume: world.code + next,
        seen: seen_after(at),
    };

    let (late_stop, head_stops) = world.stops.split_last().unwrap();
    let mut want: Vec<Event> = head_stops.iter().map(|s| watch(s, head)).collect();
    let before_late = seen_after(late_stop.0) - 1;
    want.extend([
        Event::Syscall {
            nr: 1,
            seen: before_late,
        },
        // The store that faults stops nothing: it did not happen.
        Event::Fault {
            pc: world.code + world.late_store,
            address: late,
            access: Access::Write,
            seen: before_late,
        },
        // Restarted on a page that exists now, it stores, and stops.
        watch(late_stop, late),
        Event::Syscall {
            nr: 2,
            seen: before_late + 1,
        },
        Event::Fault {
            pc: world.code + world.ro_store,
            address: world.data + RO,
            access: Access::Write,
            seen: before_late + 1,
        },
        Event::Syscall {
            nr: 0,
            seen: before_late + 2,
        },
    ]);
    assert_eq!(events, want);
}

/// What `MemAccess::physical` says over a `UserMemory`: the address itself.
///
/// A level-3 guest has no translation of its own — A64 runs with the MMU off,
/// x86 below long mode with paging off, and long mode under the identity
/// tables the host built because the mode cannot be entered without any — so
/// the physical address a core reports is the address in the `UserMemory`,
/// which is the linear (x86) or virtual (A64) address the record already
/// carries. It says nothing about which mapping or backing store the bytes
/// are in; `UserMemory::mapping_at(record.address())` answers that.
fn physical_is_the_address_in_the_user_memory(world: World) {
    let log = world.log_everything(AccessKinds::ALL);
    let _ = serve(&world, &|| log.len(), None);
    let log = log.take();
    assert_eq!(log.len(), world.expected.len());
    for access in &log {
        assert_eq!(access.physical(), Some(access.address()), "{access:?}");
    }
}

/// After a fork the parent's ranges are shared and read-only underneath, so
/// its first store into each one faults and the host breaks the sharing. The
/// store log is the one the unforked run has, and the child's pages are as
/// they were at the fork.
///
/// `partial` says whether the core reports the bytes a store wrote before it
/// faulted ([`a_store_that_runs_off_the_map`]): the program's store across
/// `data` and `bss` finds the first already private and the second still
/// shared.
fn a_copy_on_write_fault_does_not_disturb_the_log(world: World, partial: bool) {
    let child = world.mem.duplicate().unwrap();
    assert!(world.mem.is_shared(world.data));
    let before = world.data_bytes(&child);

    let log = world.log_everything(AccessKinds::STORE);
    let events = serve(&world, &|| log.len(), None);
    assert_eq!(syscalls(&events), [1, 2, 0]);
    assert!(!world.mem.is_shared(world.data));

    // The very first store faulted on the sharing, before any record.
    assert_eq!(
        events[0],
        Event::Fault {
            pc: world.expected[0].pc,
            address: world.expected[0].address,
            access: Access::Write,
            seen: 0,
        }
    );
    let bss = world.data + 0x1000;
    let mut want = Vec::new();
    for store in world.expected_stores() {
        if partial && store.address < bss && store.touches(bss, 1) {
            want.push(Rec {
                bytes: store.bytes[..(bss - store.address) as usize].to_vec(),
                ..store.clone()
            });
        }
        want.push(store);
    }
    assert_eq!(briefs(&log.take()), want);
    assert!(
        world.data_bytes(&child) == before,
        "the child saw the parent's stores"
    );
}

/// Detaching stops the reports and the guest runs on as it did.
fn detaching_stops_the_reports(world: World) {
    let log = world.log_everything(AccessKinds::ALL);
    assert!(world.core.set_access_watch(None));
    assert!(world.core.access_watch().is_none());
    let events = serve(&world, &|| log.len(), None);
    assert_eq!(syscalls(&events), [1, 2, 0]);
    assert!(log.is_empty());
}

// ---------------------------------------------------------------------------
// x86
// ---------------------------------------------------------------------------

mod x86 {
    use super::*;

    use rsemu_cpu_x86::isa::seg;
    use rsemu_cpu_x86::paging::pte;
    use rsemu_cpu_x86::prot::{SegReg, ar, cr0, cr4, efer};
    use rsemu_cpu_x86::{Config, Reg, VectorSet, X86, flags};

    /// A ring-3 segment's rights: present, a code or data segment, readable
    /// or writable, already accessed.
    const USER: u32 = ar::PRESENT | ar::S | ar::RW | ar::ACCESSED | (3 << ar::DPL_SHIFT);

    /// What differs between the three modes: the segments, and whether
    /// paging is on.
    struct Shape {
        cs: SegReg,
        data: SegReg,
        /// `CR3` for long mode; `None` leaves paging off.
        long: Option<u64>,
        vectors: VectorSet,
    }

    /// A core at CPL 3 in protected mode, SSE enabled, with `ds`, `es` and
    /// `ss` all the one data segment — the state a host standing in for an
    /// operating system enters a task in.
    fn core(mem: &UserMemory, shape: &Shape, ip: u64, sp: u64) -> Arc<X86> {
        let cpu = Arc::new(X86::new(Config::X86_64));
        cpu.attach_space(Arc::clone(mem.space()));
        // The power-on reset is owed until the first step, and would replace
        // everything written below.
        cpu.complete_reset();
        let mut sys = cpu.sys();
        sys.cr0 = cr0::PE | cr0::MP | cr0::ET | cr0::NE;
        sys.cr4 = cr4::OSFXSR | cr4::OSXMMEXCPT;
        if let Some(cr3) = shape.long {
            sys.cr0 |= cr0::PG | cr0::WP;
            sys.cr4 |= cr4::PAE;
            sys.efer = efer::LME | efer::LMA;
            sys.cr3 = cr3;
        }
        sys.segs[usize::from(seg::CS)] = shape.cs;
        for index in [seg::DS, seg::ES, seg::SS] {
            sys.segs[usize::from(index)] = shape.data;
        }
        for index in [seg::FS, seg::GS] {
            sys.segs[usize::from(index)] = SegReg::null();
        }
        cpu.set_sys(sys);
        let mut regs = cpu.regs();
        regs.cs = shape.cs.selector;
        (regs.ds, regs.es, regs.ss) = (
            shape.data.selector,
            shape.data.selector,
            shape.data.selector,
        );
        (regs.fs, regs.gs) = (0, 0);
        regs.eflags = flags::IF;
        regs.rip = ip;
        regs.rsp = sp;
        cpu.set_regs(regs);
        cpu.set_exit_mask(ExitMask::USER);
        cpu.set_syscall_vectors(shape.vectors);
        cpu
    }

    fn world(mem: Arc<UserMemory>, cpu: Arc<X86>, data: u64, code: u64) -> World {
        let nr = Arc::clone(&cpu);
        World {
            mem,
            core: cpu,
            nr: Box::new(move || nr.reg(Reg::Rax) & 0xffff_ffff),
            data,
            code,
            expected: Vec::new(),
            stops: Vec::new(),
            late_store: 0,
            ro_store: 0,
        }
    }

    // -- 16-bit protected mode, based segments: the shape of a Win16 task. --

    /// Where the 16-bit code segment starts, linearly.
    const CODE16: u64 = 0x0011_0000;
    /// Where the 16-bit data and stack segment starts.
    const DATA16: u64 = 0x0012_0000;
    /// The offset in the code segment the program is loaded at.
    const IP16: u64 = 0x100;

    fn shape16() -> Shape {
        Shape {
            cs: SegReg {
                selector: 0x1f,
                base: CODE16,
                limit: 0xffff,
                ar: USER | ar::CODE,
            },
            data: SegReg {
                selector: 0x27,
                base: DATA16,
                limit: 0xffff,
                ar: USER,
            },
            long: None,
            vectors: VectorSet::NONE.with(0x21),
        }
    }

    fn boot16_with(code: &[u8]) -> World {
        let mem = Arc::new(UserMemory::new(32));
        map_code(&mem, CODE16 + IP16, code);
        map_data(&mem, DATA16);
        let cpu = core(&mem, &shape16(), IP16, STACK_TOP);
        world(mem, cpu, DATA16, IP16)
    }

    /// `llvm-mc -triple=i386-unknown-none-code16`, Intel syntax.
    #[rustfmt::skip]
    const PROGRAM16: &[u8] = &[
        0xc7, 0x06, 0x00, 0x01, 0x34, 0x12,                   // 00: mov word ptr [0x100], 0x1234
        0xc7, 0x06, 0x00, 0x01, 0x34, 0x12,                   // 06: mov word ptr [0x100], 0x1234
        0xc6, 0x06, 0x05, 0x01, 0x56,                         // 0c: mov byte ptr [0x105], 0x56
        0x66, 0xc7, 0x06, 0x08, 0x01, 0xef, 0xcd, 0xab, 0x89, // 11: mov dword ptr [0x108], 0x89abcdef
        0xc7, 0x06, 0x00, 0x09, 0x77, 0x77,                   // 1a: mov word ptr [0x900], 0x7777
        0x83, 0x06, 0x00, 0x01, 0x01,                         // 20: add word ptr [0x100], 1
        0xa1, 0x00, 0x01,                                     // 25: mov ax, [0x100]
        0x50,                                                 // 28: push ax
        0xe8, 0x31, 0x00,                                     // 29: call f
        0x5b,                                                 // 2c: pop bx
        0xf3, 0x0f, 0x6f, 0x06, 0x00, 0x01,                   // 2d: movdqu xmm0, [0x100]
        0xf3, 0x0f, 0x7f, 0x06, 0x10, 0x01,                   // 33: movdqu [0x110], xmm0
        0x66, 0xc7, 0x06, 0xfe, 0x0f, 0x44, 0x33, 0x22, 0x11, // 39: mov dword ptr [0xffe], 0x11223344
        0xb8, 0x01, 0x00,                                     // 42: mov ax, 1
        0xcd, 0x21,                                           // 45: int 0x21
        0xc7, 0x06, 0x00, 0x20, 0x4c, 0x4c,                   // 47: mov word ptr [0x2000], 0x4c4c
        0xb8, 0x02, 0x00,                                     // 4d: mov ax, 2
        0xcd, 0x21,                                           // 50: int 0x21
        0xc7, 0x06, 0x00, 0x30, 0x52, 0x52,                   // 52: mov word ptr [0x3000], 0x5252
        0xb8, 0x00, 0x00,                                     // 58: mov ax, 0
        0xcd, 0x21,                                           // 5b: int 0x21
        0xc3,                                                 // 5d: f: ret
    ];

    pub(super) fn boot16() -> World {
        let mut w = boot16_with(PROGRAM16);
        // What `movdqu` loads from the buffer, and stores sixteen bytes on.
        let vector = [
            0x35, 0x12, 0, 0, 0, 0x56, 0, 0, 0xef, 0xcd, 0xab, 0x89, 0, 0, 0, 0,
        ];
        w.expected = vec![
            w.rec(Store, 0x00, 0x100, 2, 0x1234),
            w.rec(Store, 0x06, 0x100, 2, 0x1234),
            w.rec(Store, 0x0c, 0x105, 1, 0x56),
            w.rec(Store, 0x11, 0x108, 4, 0x89ab_cdef),
            w.rec(Store, 0x1a, 0x900, 2, 0x7777),
            w.rec(Load, 0x20, 0x100, 2, 0x1234),
            w.rec(Store, 0x20, 0x100, 2, 0x1235),
            w.rec(Load, 0x25, 0x100, 2, 0x1235),
            w.rec(Store, 0x28, 0x7fe, 2, 0x1235),      // push ax
            w.rec(Store, 0x29, 0x7fc, 2, IP16 + 0x2c), // the return address, an offset in CS
            w.rec(Load, 0x5d, 0x7fc, 2, IP16 + 0x2c),
            w.rec(Load, 0x2c, 0x7fe, 2, 0x1235), // pop bx
            w.wide(Load, 0x2d, 0x100, &vector),
            w.wide(Store, 0x33, 0x110, &vector),
            w.rec(Store, 0x39, 0xffe, 4, 0x1122_3344), // across `data` and `bss`
            w.rec(Store, 0x47, 0x2000, 2, 0x4c4c),
            w.rec(Store, 0x52, 0x3000, 2, 0x5252),
        ];
        w.stops = vec![(0x00, 0x06), (0x06, 0x0c), (0x20, 0x25), (0x47, 0x4d)];
        (w.late_store, w.ro_store) = (0x47, 0x52);
        w
    }

    /// A four-byte store with two bytes on the last mapped page and two on
    /// a page that is not there.
    #[rustfmt::skip]
    const SPLIT16: &[u8] = &[
        0x66, 0xc7, 0x06, 0xfe, 0x1f, 0x44, 0x33, 0x22, 0x11, // 00: mov dword ptr [0x1ffe], 0x11223344
        0xb8, 0x00, 0x00,                                     // 09: mov ax, 0
        0xcd, 0x21,                                           // 0c: int 0x21
    ];

    pub(super) fn split16() -> World {
        let mut w = boot16_with(SPLIT16);
        w.expected = vec![w.rec(Store, 0x00, 0x1ffe, 4, 0x1122_3344)];
        w
    }

    // -- Flat 32-bit protected mode: a Win32 or 32-bit Linux process. --

    /// Where the flat worlds' code is.
    const CODE: u64 = 0x0040_0000;
    /// Where the flat worlds' data area is.
    const DATA: u64 = 0x1000_0000;

    fn flat(code: bool, long: bool) -> SegReg {
        let mode = if long { ar::L } else { ar::DB };
        SegReg {
            selector: if code { 0x23 } else { 0x2b },
            base: 0,
            limit: 0xffff_ffff,
            ar: USER | ar::GRANULAR | if code { ar::CODE | mode } else { ar::DB },
        }
    }

    fn boot32_with(code: &[u8]) -> World {
        let mem = Arc::new(UserMemory::new(32));
        map_code(&mem, CODE, code);
        map_data(&mem, DATA);
        let shape = Shape {
            cs: flat(true, false),
            data: flat(false, false),
            long: None,
            vectors: VectorSet::NONE.with(0x80),
        };
        let cpu = core(&mem, &shape, CODE, DATA + STACK_TOP);
        world(mem, cpu, DATA, CODE)
    }

    /// `llvm-mc -triple=i386`, Intel syntax.
    #[rustfmt::skip]
    const PROGRAM32: &[u8] = &[
        0xc7, 0x05, 0x00, 0x01, 0x00, 0x10, 0x78, 0x56, 0x34, 0x12, // 00: mov dword ptr [0x10000100], 0x12345678
        0xc7, 0x05, 0x00, 0x01, 0x00, 0x10, 0x78, 0x56, 0x34, 0x12, // 0a: mov dword ptr [0x10000100], 0x12345678
        0xc6, 0x05, 0x05, 0x01, 0x00, 0x10, 0x56,                   // 14: mov byte ptr [0x10000105], 0x56
        0x66, 0xc7, 0x05, 0x08, 0x01, 0x00, 0x10, 0xef, 0xcd,       // 1b: mov word ptr [0x10000108], 0xcdef
        0xc7, 0x05, 0x00, 0x09, 0x00, 0x10, 0x77, 0x77, 0x77, 0x77, // 24: mov dword ptr [0x10000900], 0x77777777
        0x83, 0x05, 0x00, 0x01, 0x00, 0x10, 0x01,                   // 2e: add dword ptr [0x10000100], 1
        0xa1, 0x00, 0x01, 0x00, 0x10,                               // 35: mov eax, [0x10000100]
        0x50,                                                       // 3a: push eax
        0xe8, 0x44, 0x00, 0x00, 0x00,                               // 3b: call f
        0x5b,                                                       // 40: pop ebx
        0xf3, 0x0f, 0x6f, 0x05, 0x00, 0x01, 0x00, 0x10,             // 41: movdqu xmm0, [0x10000100]
        0xf3, 0x0f, 0x7f, 0x05, 0x10, 0x01, 0x00, 0x10,             // 49: movdqu [0x10000110], xmm0
        0xc7, 0x05, 0xfe, 0x0f, 0x00, 0x10, 0x44, 0x33, 0x22, 0x11, // 51: mov dword ptr [0x10000ffe], 0x11223344
        0xb8, 0x01, 0x00, 0x00, 0x00,                               // 5b: mov eax, 1
        0xcd, 0x80,                                                 // 60: int 0x80
        0xc7, 0x05, 0x00, 0x20, 0x00, 0x10, 0x4c, 0x4c, 0x4c, 0x4c, // 62: mov dword ptr [0x10002000], 0x4c4c4c4c
        0xb8, 0x02, 0x00, 0x00, 0x00,                               // 6c: mov eax, 2
        0xcd, 0x80,                                                 // 71: int 0x80
        0xc7, 0x05, 0x00, 0x30, 0x00, 0x10, 0x52, 0x52, 0x52, 0x52, // 73: mov dword ptr [0x10003000], 0x52525252
        0xb8, 0x00, 0x00, 0x00, 0x00,                               // 7d: mov eax, 0
        0xcd, 0x80,                                                 // 82: int 0x80
        0xc3,                                                       // 84: f: ret
    ];

    pub(super) fn boot32() -> World {
        let mut w = boot32_with(PROGRAM32);
        let vector = [
            0x79, 0x56, 0x34, 0x12, 0, 0x56, 0, 0, 0xef, 0xcd, 0, 0, 0, 0, 0, 0,
        ];
        w.expected = vec![
            w.rec(Store, 0x00, 0x100, 4, 0x1234_5678),
            w.rec(Store, 0x0a, 0x100, 4, 0x1234_5678),
            w.rec(Store, 0x14, 0x105, 1, 0x56),
            w.rec(Store, 0x1b, 0x108, 2, 0xcdef),
            w.rec(Store, 0x24, 0x900, 4, 0x7777_7777),
            w.rec(Load, 0x2e, 0x100, 4, 0x1234_5678),
            w.rec(Store, 0x2e, 0x100, 4, 0x1234_5679),
            w.rec(Load, 0x35, 0x100, 4, 0x1234_5679),
            w.rec(Store, 0x3a, 0x7fc, 4, 0x1234_5679), // push eax
            w.rec(Store, 0x3b, 0x7f8, 4, CODE + 0x40), // the return address
            w.rec(Load, 0x84, 0x7f8, 4, CODE + 0x40),
            w.rec(Load, 0x40, 0x7fc, 4, 0x1234_5679), // pop ebx
            w.wide(Load, 0x41, 0x100, &vector),
            w.wide(Store, 0x49, 0x110, &vector),
            w.rec(Store, 0x51, 0xffe, 4, 0x1122_3344), // across `data` and `bss`
            w.rec(Store, 0x62, 0x2000, 4, 0x4c4c_4c4c),
            w.rec(Store, 0x73, 0x3000, 4, 0x5252_5252),
        ];
        w.stops = vec![(0x00, 0x0a), (0x0a, 0x14), (0x2e, 0x35), (0x62, 0x6c)];
        (w.late_store, w.ro_store) = (0x62, 0x73);
        w
    }

    #[rustfmt::skip]
    const SPLIT32: &[u8] = &[
        0xc7, 0x05, 0xfe, 0x1f, 0x00, 0x10, 0x44, 0x33, 0x22, 0x11, // 00: mov dword ptr [0x10001ffe], 0x11223344
        0xb8, 0x00, 0x00, 0x00, 0x00,                               // 0a: mov eax, 0
        0xcd, 0x80,                                                 // 0f: int 0x80
    ];

    pub(super) fn split32() -> World {
        let mut w = boot32_with(SPLIT32);
        w.expected = vec![w.rec(Store, 0x00, 0x1ffe, 4, 0x1122_3344)];
        w
    }

    // -- 64-bit long mode: a 64-bit Linux process. --

    /// Where the page tables are: above the canonical lower half, where no
    /// guest instruction can name them and `UserMemory` placement never
    /// lands.
    const TABLES: u64 = 0x8000_0000_0000;

    /// Identity tables for the first 512 GiB, in 1 GiB pages: long mode
    /// cannot be entered without paging, so a level-3 host builds the
    /// translation that changes nothing and lets `UserMemory` do the
    /// refusing. Wide open — user, writable — for the same reason.
    ///
    /// **Accessed and dirty are set already**, so the processor's walk never
    /// has to write to a table. The tables are in the `UserMemory` like
    /// everything else, and after a fork they are shared and read-only
    /// underneath: a walk that had to set a bit would be refused, and the
    /// fault that comes out names the address being translated — the first
    /// instruction, as an execute fault — not the table, so no handler could
    /// resolve it.
    fn identity_tables(mem: &UserMemory) -> u64 {
        const LINK: u64 = pte::PRESENT | pte::WRITABLE | pte::USER | pte::ACCESSED | pte::DIRTY;
        let mut bytes = vec![0u8; 2 * PAGE_SIZE as usize];
        bytes[..8].copy_from_slice(&((TABLES + PAGE_SIZE) | LINK).to_le_bytes());
        for gib in 0..512u64 {
            let at = (PAGE_SIZE + gib * 8) as usize;
            let entry = (gib << 30) | LINK | pte::PAGE_SIZE;
            bytes[at..at + 8].copy_from_slice(&entry.to_le_bytes());
        }
        mem.map_at(TABLES, 2 * PAGE_SIZE, Prot::RW, "[page tables]")
            .unwrap();
        mem.init_bytes(TABLES, &bytes).unwrap();
        TABLES
    }

    fn boot64_with(code: &[u8]) -> World {
        let mem = Arc::new(UserMemory::new(48));
        map_code(&mem, CODE, code);
        map_data(&mem, DATA);
        let shape = Shape {
            cs: flat(true, true),
            data: flat(false, true),
            long: Some(identity_tables(&mem)),
            vectors: VectorSet::NONE,
        };
        let cpu = core(&mem, &shape, CODE, DATA + STACK_TOP);
        world(mem, cpu, DATA, CODE)
    }

    /// `llvm-mc -triple=x86_64`, Intel syntax.
    #[rustfmt::skip]
    const PROGRAM64: &[u8] = &[
        0xbb, 0x00, 0x00, 0x00, 0x10,                               // 00: mov ebx, 0x10000000
        0x48, 0xb8, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, // 05: mov rax, 0x1122334455667788
        0x48, 0x89, 0x83, 0x00, 0x01, 0x00, 0x00,                   // 0f: mov [rbx+0x100], rax
        0x48, 0x89, 0x83, 0x00, 0x01, 0x00, 0x00,                   // 16: mov [rbx+0x100], rax
        0xc6, 0x83, 0x05, 0x01, 0x00, 0x00, 0x56,                   // 1d: mov byte ptr [rbx+0x105], 0x56
        0xc7, 0x83, 0x08, 0x01, 0x00, 0x00, 0xef, 0xcd, 0xab, 0x89, // 24: mov dword ptr [rbx+0x108], 0x89abcdef
        0x66, 0xc7, 0x83, 0x00, 0x09, 0x00, 0x00, 0x77, 0x77,       // 2e: mov word ptr [rbx+0x900], 0x7777
        0x48, 0x83, 0x83, 0x00, 0x01, 0x00, 0x00, 0x01,             // 37: add qword ptr [rbx+0x100], 1
        0x48, 0x8b, 0x83, 0x00, 0x01, 0x00, 0x00,                   // 3f: mov rax, [rbx+0x100]
        0x50,                                                       // 46: push rax
        0xe8, 0x41, 0x00, 0x00, 0x00,                               // 47: call f
        0x59,                                                       // 4c: pop rcx
        0xf3, 0x0f, 0x6f, 0x83, 0x00, 0x01, 0x00, 0x00,             // 4d: movdqu xmm0, [rbx+0x100]
        0xf3, 0x0f, 0x7f, 0x83, 0x10, 0x01, 0x00, 0x00,             // 55: movdqu [rbx+0x110], xmm0
        0x48, 0x89, 0x83, 0xfc, 0x0f, 0x00, 0x00,                   // 5d: mov [rbx+0xffc], rax
        0xb8, 0x01, 0x00, 0x00, 0x00,                               // 64: mov eax, 1
        0x0f, 0x05,                                                 // 69: syscall
        0xc7, 0x83, 0x00, 0x20, 0x00, 0x00, 0x4c, 0x4c, 0x4c, 0x4c, // 6b: mov dword ptr [rbx+0x2000], 0x4c4c4c4c
        0xb8, 0x02, 0x00, 0x00, 0x00,                               // 75: mov eax, 2
        0x0f, 0x05,                                                 // 7a: syscall
        0xc7, 0x83, 0x00, 0x30, 0x00, 0x00, 0x52, 0x52, 0x52, 0x52, // 7c: mov dword ptr [rbx+0x3000], 0x52525252
        0xb8, 0x00, 0x00, 0x00, 0x00,                               // 86: mov eax, 0
        0x0f, 0x05,                                                 // 8b: syscall
        0xc3,                                                       // 8d: f: ret
    ];

    pub(super) fn boot64() -> World {
        let mut w = boot64_with(PROGRAM64);
        // The buffer's first eight bytes after the byte store, and after
        // the `add`.
        const PATCHED: u64 = 0x1122_5644_5566_7788;
        const SUMMED: u64 = PATCHED + 1;
        let mut vector = [0u8; 16];
        vector[..8].copy_from_slice(&SUMMED.to_le_bytes());
        vector[8..12].copy_from_slice(&0x89ab_cdefu32.to_le_bytes());
        w.expected = vec![
            w.rec(Store, 0x0f, 0x100, 8, 0x1122_3344_5566_7788),
            w.rec(Store, 0x16, 0x100, 8, 0x1122_3344_5566_7788),
            w.rec(Store, 0x1d, 0x105, 1, 0x56),
            w.rec(Store, 0x24, 0x108, 4, 0x89ab_cdef),
            w.rec(Store, 0x2e, 0x900, 2, 0x7777),
            w.rec(Load, 0x37, 0x100, 8, PATCHED),
            w.rec(Store, 0x37, 0x100, 8, SUMMED),
            w.rec(Load, 0x3f, 0x100, 8, SUMMED),
            w.rec(Store, 0x46, 0x7f8, 8, SUMMED), // push rax
            w.rec(Store, 0x47, 0x7f0, 8, CODE + 0x4c), // the return address
            w.rec(Load, 0x8d, 0x7f0, 8, CODE + 0x4c),
            w.rec(Load, 0x4c, 0x7f8, 8, SUMMED), // pop rcx
            w.wide(Load, 0x4d, 0x100, &vector),
            w.wide(Store, 0x55, 0x110, &vector),
            w.rec(Store, 0x5d, 0xffc, 8, SUMMED), // across `data` and `bss`
            w.rec(Store, 0x6b, 0x2000, 4, 0x4c4c_4c4c),
            w.rec(Store, 0x7c, 0x3000, 4, 0x5252_5252),
        ];
        w.stops = vec![(0x0f, 0x16), (0x16, 0x1d), (0x37, 0x3f), (0x6b, 0x75)];
        (w.late_store, w.ro_store) = (0x6b, 0x7c);
        w
    }

    #[rustfmt::skip]
    const SPLIT64: &[u8] = &[
        0xbb, 0x00, 0x00, 0x00, 0x10,                               // 00: mov ebx, 0x10000000
        0xc7, 0x83, 0xfe, 0x1f, 0x00, 0x00, 0x44, 0x33, 0x22, 0x11, // 05: mov dword ptr [rbx+0x1ffe], 0x11223344
        0xb8, 0x00, 0x00, 0x00, 0x00,                               // 0f: mov eax, 0
        0x0f, 0x05,                                                 // 14: syscall
    ];

    pub(super) fn split64() -> World {
        let mut w = boot64_with(SPLIT64);
        w.expected = vec![w.rec(Store, 0x05, 0x1ffe, 4, 0x1122_3344)];
        w
    }
}

// ---------------------------------------------------------------------------
// A64
// ---------------------------------------------------------------------------

mod a64 {
    use super::*;

    use rsemu_cpu_arm::a64::sysreg::{El, cntkctl, sctlr};
    use rsemu_cpu_arm::a64::{Config, Cpu};

    const CODE: u64 = 0x0040_0000;
    const DATA: u64 = 0x1000_0000;

    /// A core at EL0 with the MMU off, floating point enabled, and the
    /// `SCTLR_EL1` enables a process relies on set — `DZE` for `DC ZVA`,
    /// `UCT` for `CTR_EL0`, `UCI` for the cache maintenance instructions
    /// (DDI 0487 D1, "EL1 configurable controls") — and with `SA0`, the
    /// stack pointer alignment check at EL0 — and with `CNTKCTL_EL1.EL0VCTEN`,
    /// which opens the virtual counter and its frequency (DDI 0487 D11.2):
    /// what a level-3 host enters an AArch64 process in.
    fn boot_with(code: &[u32]) -> World {
        let mem = Arc::new(UserMemory::new(48));
        let bytes: Vec<u8> = code.iter().flat_map(|word| word.to_le_bytes()).collect();
        map_code(&mem, CODE, &bytes);
        map_data(&mem, DATA);
        let cpu = Arc::new(Cpu::new(Config::cortex_a53()));
        cpu.attach_space(Arc::clone(mem.space()));
        let mut regs = cpu.sysregs();
        regs.el = El::El0;
        regs.cpacr = 0b11 << 20;
        regs.sctlr = sctlr::DZE | sctlr::UCT | sctlr::UCI | sctlr::SA0;
        regs.cntkctl = cntkctl::EL0VCTEN;
        regs.daif = 0;
        cpu.set_sysregs(regs);
        cpu.set_exit_mask(ExitMask::USER);
        cpu.set_pc(CODE);
        cpu.set_sp(DATA + STACK_TOP);
        let nr = Arc::clone(&cpu);
        World {
            mem,
            core: cpu,
            nr: Box::new(move || nr.x(8)),
            data: DATA,
            code: CODE,
            expected: Vec::new(),
            stops: Vec::new(),
            late_store: 0,
            ro_store: 0,
        }
    }

    /// `llvm-mc -triple=aarch64`.
    #[rustfmt::skip]
    const PROGRAM: &[u32] = &[
        0xd2a2_0009, // 00: mov  x9, #0x10000000
        0xd28e_f10a, // 04: mov  x10, #0x7788
        0xf2aa_acca, // 08: movk x10, #0x5566, lsl #16
        0xf2c6_688a, // 0c: movk x10, #0x3344, lsl #32
        0xf2e2_244a, // 10: movk x10, #0x1122, lsl #48
        0xf900_812a, // 14: str  x10, [x9, #0x100]
        0xf900_812a, // 18: str  x10, [x9, #0x100]
        0x3904_152a, // 1c: strb w10, [x9, #0x105]
        0xb901_092a, // 20: str  w10, [x9, #0x108]
        0x7912_012a, // 24: strh w10, [x9, #0x900]
        0xf940_812b, // 28: ldr  x11, [x9, #0x100]
        0xa9bf_2fea, // 2c: stp  x10, x11, [sp, #-16]!
        0x9400_0010, // 30: bl   f
        0xa8c1_37ec, // 34: ldp  x12, x13, [sp], #16
        0x3dc0_4120, // 38: ldr  q0, [x9, #0x100]
        0x3d80_4520, // 3c: str  q0, [x9, #0x110]
        0x913f_f12e, // 40: add  x14, x9, #0xffc
        0xf900_01ca, // 44: str  x10, [x14]
        0xd280_0028, // 48: mov  x8, #1
        0xd400_0001, // 4c: svc  #0
        0x9140_092e, // 50: add  x14, x9, #0x2, lsl #12
        0xb900_01ca, // 54: str  w10, [x14]
        0xd280_0048, // 58: mov  x8, #2
        0xd400_0001, // 5c: svc  #0
        0x9140_0d2e, // 60: add  x14, x9, #0x3, lsl #12
        0xb900_01ca, // 64: str  w10, [x14]
        0xd280_0008, // 68: mov  x8, #0
        0xd400_0001, // 6c: svc  #0
        0xd65f_03c0, // 70: f: ret
    ];

    pub(super) fn boot() -> World {
        let mut w = boot_with(PROGRAM);
        const X10: u64 = 0x1122_3344_5566_7788;
        // The buffer's first eight bytes after the byte store.
        const PATCHED: u64 = 0x1122_8844_5566_7788;
        let mut vector = [0u8; 16];
        vector[..8].copy_from_slice(&PATCHED.to_le_bytes());
        vector[8..12].copy_from_slice(&0x5566_7788u32.to_le_bytes());
        w.expected = vec![
            w.rec(Store, 0x14, 0x100, 8, X10),
            w.rec(Store, 0x18, 0x100, 8, X10),
            w.rec(Store, 0x1c, 0x105, 1, 0x88),
            w.rec(Store, 0x20, 0x108, 4, 0x5566_7788),
            w.rec(Store, 0x24, 0x900, 2, 0x7788),
            w.rec(Load, 0x28, 0x100, 8, PATCHED),
            w.rec(Store, 0x2c, 0x7f0, 8, X10), // stp: a record a register
            w.rec(Store, 0x2c, 0x7f8, 8, PATCHED),
            w.rec(Load, 0x34, 0x7f0, 8, X10), // ldp, likewise
            w.rec(Load, 0x34, 0x7f8, 8, PATCHED),
            w.wide(Load, 0x38, 0x100, &vector),
            w.wide(Store, 0x3c, 0x110, &vector),
            w.rec(Store, 0x44, 0xffc, 8, X10), // across `data` and `bss`
            w.rec(Store, 0x54, 0x2000, 4, 0x5566_7788),
            w.rec(Store, 0x64, 0x3000, 4, 0x5566_7788),
        ];
        w.stops = vec![(0x14, 0x18), (0x18, 0x1c), (0x54, 0x58)];
        (w.late_store, w.ro_store) = (0x54, 0x64);
        w
    }

    #[rustfmt::skip]
    const SPLIT: &[u32] = &[
        0xd2a2_0009, // 00: mov  x9, #0x10000000
        0xd286_688a, // 04: mov  x10, #0x3344
        0xf2a2_244a, // 08: movk x10, #0x1122, lsl #16
        0x9140_052e, // 0c: add  x14, x9, #0x1, lsl #12
        0x913f_f9ce, // 10: add  x14, x14, #0xffe
        0xb900_01ca, // 14: str  w10, [x14]
        0xd280_0008, // 18: mov  x8, #0
        0xd400_0001, // 1c: svc  #0
    ];

    pub(super) fn split() -> World {
        let mut w = boot_with(SPLIT);
        w.expected = vec![w.rec(Store, 0x14, 0x1ffe, 4, 0x1122_3344)];
        w
    }

    /// `DC ZVA` on an address inside the armed buffer: the 64-byte block
    /// `0x100..0x140`, of which the buffer is the first half.
    #[rustfmt::skip]
    const ZVA: &[u32] = &[
        0xd2a2_0009, // 00: mov  x9, #0x10000000
        0x9104_8d29, // 04: add  x9, x9, #0x123
        0xd50b_7429, // 08: dc   zva, x9
        0xd280_0008, // 0c: mov  x8, #0
        0xd400_0001, // 10: svc  #0
    ];

    /// How many bytes `DC ZVA` zeroes on this core: `DCZID_EL0.BS` is 4.
    pub(super) const ZVA_BYTES: u64 = 64;

    /// The block and sixteen bytes either side of it start as `0xa5`, so
    /// that zero is something the guest did.
    pub(super) fn zva() -> World {
        let mut w = boot_with(ZVA);
        let fill = [0xa5; 0x10 + ZVA_BYTES as usize + 0x10];
        w.mem.write_bytes(DATA + BUF - 0x10, &fill).unwrap();
        // One instruction, and a block wider than a record: it is cut into
        // records of `MemAccess::MAX_WIDTH` bytes, lowest address first.
        w.expected = vec![
            w.wide(Store, 0x08, BUF, &[0; 32]),
            w.wide(Store, 0x08, BUF + 0x20, &[0; 32]),
        ];
        w
    }
}

// ---------------------------------------------------------------------------
// A block zeroed by `DC ZVA`
// ---------------------------------------------------------------------------

/// `DC ZVA` is a store, and the observer sees it as one: with `SCTLR_EL1.DZE`
/// set the instruction runs at EL0, the block is zero afterwards, and every
/// byte of it is in the log — so a watch armed on part of the block gets the
/// records that touch that part, and write coverage of a `memset` that zeroes
/// this way is as exact as one that stores.
#[test]
fn aarch64_a_block_zeroed_by_dc_zva_is_stored_and_reported() {
    let block = BUF..BUF + a64::ZVA_BYTES;
    let zeroed = |world: &World| {
        let bytes = world.data_bytes(&world.mem);
        let (start, end) = (block.start as usize, block.end as usize);
        assert_eq!(bytes[start - 0x10..start], [0xa5; 0x10], "below the block");
        assert!(bytes[start..end].iter().all(|b| *b == 0), "the block");
        assert_eq!(bytes[end..end + 0x10], [0xa5; 0x10], "above the block");
    };

    // Everything: the two halves of the block, from the one instruction.
    let world = a64::zva();
    let log = world.log_everything(AccessKinds::ALL);
    let events = serve(&world, &|| log.len(), None);
    assert_eq!(events, [Event::Syscall { nr: 0, seen: 2 }]);
    assert_eq!(briefs(&log.take()), world.expected);
    zeroed(&world);

    // Armed on the buffer, the first half of the block: the one record
    // that lands in it, and the other half zeroed all the same.
    let world = a64::zva();
    let log = Arc::new(AccessLog::new());
    let mut set = WatchSet::new();
    set.watch(
        AccessKinds::STORE,
        world.data + BUF..world.data + BUF + BUF_LEN,
    );
    world.attach(AccessWatch::new(set, log.clone()));
    let _ = serve(&world, &|| log.len(), None);
    assert_eq!(briefs(&log.take()), world.expected[..1]);
    zeroed(&world);

    // An observer that stops on the block's last byte gets its `WATCH`
    // exit once the instruction is done, the whole block reported, and the
    // exit names the record that touched the byte.
    let world = a64::zva();
    let mut stop = WatchSet::new();
    let last = world.data + block.end - 1;
    stop.watch(AccessKinds::STORE, last..last + 1);
    let observer = Arc::new(StopOn {
        stop,
        seen: Mutex::new(Vec::new()),
    });
    world.attach(AccessWatch::everything(
        AccessKinds::STORE,
        observer.clone(),
    ));
    let events = serve(&world, &|| observer.seen.lock().unwrap().len(), None);
    assert_eq!(
        events,
        [
            Event::Watch {
                pc: world.code + 0x08,
                address: world.data + BUF + 0x20,
                access: Access::Write,
                width: 32,
                resume: world.code + 0x0c,
                seen: 2,
            },
            Event::Syscall { nr: 0, seen: 2 },
        ]
    );
    zeroed(&world);
}

// ---------------------------------------------------------------------------
// A store that runs off the end of the map
// ---------------------------------------------------------------------------

/// The one place the two cores differ over a `UserMemory`: a store whose
/// first bytes land on a mapped page and whose last bytes fault.
///
/// `partial` is how many bytes the core has stored — and reported — when the
/// fault leaves it: none on x86, where the instruction has no effect until it
/// can complete, and the bytes below the page boundary on A64, where the
/// store is issued in pieces and the architecture leaves memory changed
/// (`rsemu-cpu-arm`'s `docs/cpu/arm.md`, "A store that faults part-way").
/// Either way the log is what memory holds, and the restarted store is
/// reported whole.
fn a_store_that_runs_off_the_map(world: World, partial: usize) {
    let log = world.log_everything(AccessKinds::STORE);
    let whole = &world.expected[0];
    let boundary = world.data + LATE;
    let at = whole.address;

    let events = serve(&world, &|| log.len(), None);
    let reported = usize::from(partial != 0);
    assert_eq!(
        events,
        [
            Event::Fault {
                pc: whole.pc,
                address: boundary,
                access: Access::Write,
                seen: reported,
            },
            Event::Syscall {
                nr: 0,
                seen: reported + 1
            },
        ]
    );

    let mut want = Vec::new();
    if partial != 0 {
        want.push(Rec {
            bytes: whole.bytes[..partial].to_vec(),
            ..whole.clone()
        });
    }
    want.push(whole.clone());
    assert_eq!(briefs(&log.take()), want);

    let mut held = [0u8; 4];
    world.mem.read_bytes(at, &mut held).unwrap();
    assert_eq!(held[..], whole.bytes[..]);
}

/// The same store, stopped at the fault: the log accounts for what memory
/// holds at that moment. A host that answers the fault with a signal rather
/// than a mapping never resumes the store, so write coverage is byte-exact
/// only if the bytes below the page boundary were either not written or
/// reported.
fn the_log_matches_memory_at_the_fault(world: World) {
    let log = world.log_everything(AccessKinds::STORE);
    let whole = &world.expected[0];
    let exit = loop {
        let run = world.core.run_to_exit(Budget::of(1_000));
        if let Some(exit) = run.exit {
            break exit;
        }
    };
    assert_eq!(exit.reason, ExitReason::FAULT);

    let mut held = [0u8; 2];
    world.mem.read_bytes(whole.address, &mut held).unwrap();
    let mut logged = [0u8; 2];
    for store in briefs(&log.take()) {
        assert_eq!(store.address, whole.address);
        logged[..store.bytes.len()].copy_from_slice(&store.bytes);
    }
    assert_eq!(
        held, logged,
        "memory below the boundary, and what the log says"
    );
}

// ---------------------------------------------------------------------------
// Every expectation in every world.
// ---------------------------------------------------------------------------

macro_rules! worlds {
    ($($name:ident: $boot:path;)*) => {$(
        mod $name {
            #[test]
            fn an_armed_range_logs_its_stores_in_order() {
                super::an_armed_range_logs_its_stores_in_order($boot());
            }

            #[test]
            fn always_on_coverage_sees_every_store() {
                super::always_on_coverage_sees_every_store($boot());
            }

            #[test]
            fn loads_are_reported() {
                super::loads_are_reported($boot());
            }

            #[test]
            fn the_log_does_not_depend_on_the_quantum() {
                super::the_log_does_not_depend_on_the_quantum($boot(), $boot());
            }

            #[test]
            fn a_faulting_store_is_reported_once_it_has_happened() {
                super::a_faulting_store_is_reported_once_it_has_happened($boot());
            }

            #[test]
            fn a_stop_is_a_watch_exit_in_order_with_the_syscalls() {
                super::a_stop_is_a_watch_exit_in_order_with_the_syscalls($boot());
            }

            #[test]
            fn physical_is_the_address_in_the_user_memory() {
                super::physical_is_the_address_in_the_user_memory($boot());
            }

            #[test]
            fn detaching_stops_the_reports() {
                super::detaching_stops_the_reports($boot());
            }
        }
    )*};
}

worlds! {
    x86_16_bit_protected: super::x86::boot16;
    x86_32_bit: super::x86::boot32;
    x86_64_bit: super::x86::boot64;
    aarch64: super::a64::boot;
}

// ---------------------------------------------------------------------------
// Where a store meets the edge of a mapping
// ---------------------------------------------------------------------------
//
// These were the reproducers for two defects in rsemu-cpu-x86 0.4.7, fixed in
// 0.4.8: with paging off a refused access that crossed a page boundary
// faulted at the address of its first byte, and a store refused part-way had
// already written the bytes before the boundary.

#[test]
fn x86_16_bit_protected_a_store_that_runs_off_the_map() {
    a_store_that_runs_off_the_map(x86::split16(), 0);
}

#[test]
fn x86_32_bit_a_store_that_runs_off_the_map() {
    a_store_that_runs_off_the_map(x86::split32(), 0);
}

#[test]
fn x86_64_bit_a_store_that_runs_off_the_map() {
    a_store_that_runs_off_the_map(x86::split64(), 0);
}

#[test]
fn aarch64_a_store_that_runs_off_the_map() {
    a_store_that_runs_off_the_map(a64::split(), 2);
}

#[test]
fn x86_16_bit_protected_the_log_matches_memory_at_the_fault() {
    the_log_matches_memory_at_the_fault(x86::split16());
}

#[test]
fn x86_32_bit_the_log_matches_memory_at_the_fault() {
    the_log_matches_memory_at_the_fault(x86::split32());
}

#[test]
fn x86_64_bit_the_log_matches_memory_at_the_fault() {
    the_log_matches_memory_at_the_fault(x86::split64());
}

#[test]
fn aarch64_the_log_matches_memory_at_the_fault() {
    the_log_matches_memory_at_the_fault(a64::split());
}

#[test]
fn x86_16_bit_protected_a_copy_on_write_fault_does_not_disturb_the_log() {
    a_copy_on_write_fault_does_not_disturb_the_log(x86::boot16(), false);
}

#[test]
fn x86_32_bit_a_copy_on_write_fault_does_not_disturb_the_log() {
    a_copy_on_write_fault_does_not_disturb_the_log(x86::boot32(), false);
}

#[test]
fn x86_64_bit_a_copy_on_write_fault_does_not_disturb_the_log() {
    a_copy_on_write_fault_does_not_disturb_the_log(x86::boot64(), false);
}

#[test]
fn aarch64_a_copy_on_write_fault_does_not_disturb_the_log() {
    a_copy_on_write_fault_does_not_disturb_the_log(a64::boot(), true);
}
