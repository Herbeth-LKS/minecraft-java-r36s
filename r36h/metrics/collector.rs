//! What the whole console does while the game runs, for tuning. No dependencies: rustc builds it.
//!
//! Usage: collector PID FOLDER [HZ] [REST_EVERY REST_FOR]
//!
//! Everything is dated by the monotonic clock, the one the game's own recording uses. It needs
//! root. Each source is on its own: one the kernel refuses is noted in collector.txt and left out.
//!
//! - cpu.bin: on each core, HZ times a second (250) of its busy time, where it is (thread, address,
//!   caller) and what the processor counted since the last time (cycles, instructions, cache
//!   misses, bus accesses, mispredicted branches); every stretch a thread ran on a core; every
//!   page read back from the card; the size of large copies caught halfway.
//! - gpu.bin: the Mali's own counters, every 50 ms.
//! - system.txt: five times a second, clocks, GPU and memory load, heat, the card, RAM, swap.
//! - memory.txt: the game's memory by mapping, seldom, as reading it makes the game wait.
//! - threads.txt, maps.txt, kallsyms.txt: names for what cpu.bin holds.
//!
//! Every REST_EVERY seconds the profiler and the GPU counters rest for REST_FOR seconds (100 and
//! 20): the frame rate then, beside the rest, is what the measuring itself costs.
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::os::fd::{AsRawFd, FromRawFd, RawFd};
use std::sync::atomic::{fence, AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

extern "C" {
    fn syscall(number: i64, ...) -> i64;
    fn mmap(at: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
    fn ioctl(fd: i32, request: u64, ...) -> i32;
    fn poll(fds: *mut PollFd, n: u64, timeout: i32) -> i32;
    fn clock_gettime(clock: i32, at: *mut [i64; 2]) -> i32;
    fn setpriority(which: i32, who: u32, nice: i32) -> i32;
}

#[repr(C)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

fn clock_ns(clock: i32) -> u64 {
    let mut at = [0i64; 2];
    unsafe { clock_gettime(clock, &mut at) };
    at[0] as u64 * 1_000_000_000 + at[1] as u64
}

/// The monotonic clock.
fn now_ns() -> u64 {
    clock_ns(1)
}

fn read(path: &str) -> String {
    // Lossy: thread names need not be UTF-8.
    fs::read(path).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default()
}

fn num(path: &str) -> u64 {
    read(path).split(|c: char| !c.is_ascii_digit()).next().and_then(|n| n.parse().ok()).unwrap_or(0)
}

/// The notes of the run (collector.txt), shared by the threads.
#[derive(Clone)]
struct Notes(Arc<Mutex<File>>);
impl Notes {
    fn say(&self, text: &str) {
        let mut file = self.0.lock().unwrap();
        let _ = writeln!(file, "{:.3} {text}", now_ns() as f64 / 1e9);
        let _ = file.flush();
    }
}

// ---------------------------------------------------------------------------------------------
// The processor: perf_event_open.

#[cfg(target_arch = "aarch64")]
const PERF_EVENT_OPEN: i64 = 241;
#[cfg(target_arch = "x86_64")]
const PERF_EVENT_OPEN: i64 = 298;

/// The first 112 bytes of `perf_event_attr` (PERF_ATTR_SIZE_VER5), all Linux 4.4 knows.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Attr {
    kind: u32,
    size: u32,
    config: u64,
    period_or_freq: u64,
    sample_type: u64,
    read_format: u64,
    flags: u64,
    wakeup: u32,
    bp_type: u32,
    config1: u64,
    config2: u64,
    branch_sample_type: u64,
    sample_regs_user: u64,
    sample_stack_user: u32,
    clockid: i32,
    sample_regs_intr: u64,
    aux_watermark: u32,
    reserved: u32,
}

const DISABLED: u64 = 1 << 0;
const FREQ: u64 = 1 << 10;
const WATERMARK: u64 = 1 << 14;
const SAMPLE_ID_ALL: u64 = 1 << 18;
const USE_CLOCKID: u64 = 1 << 25;
const CONTEXT_SWITCH: u64 = 1 << 26;

const S_IP: u64 = 1 << 0;
const S_TID: u64 = 1 << 1;
const S_TIME: u64 = 1 << 2;
const S_ADDR: u64 = 1 << 3;
const S_READ: u64 = 1 << 4;
const S_CPU: u64 = 1 << 7;
const S_REGS_USER: u64 = 1 << 12;

const FORMAT_GROUP: u64 = 1 << 3;
const IOC_ENABLE: u64 = 0x2400;
const IOC_DISABLE: u64 = 0x2401;
const IOC_FLAG_GROUP: u64 = 1;

/// What the processor counts beside its cycles: the Cortex-A35's own event numbers.
#[cfg(target_arch = "aarch64")]
const COUNTERS: [(&str, u32, u64); 6] = [
    ("instructions", 4, 0x08),
    ("l1d_misses", 4, 0x03),
    ("l2_misses", 4, 0x17),
    ("bus_accesses", 4, 0x19),
    ("l1i_misses", 4, 0x01),
    ("branch_misses", 4, 0x10),
];
/// On a PC, for testing: the generic events nearest to them.
#[cfg(not(target_arch = "aarch64"))]
const COUNTERS: [(&str, u32, u64); 6] = [
    ("instructions", 0, 1),
    ("l1d_misses", 3, 0x1_0000),
    ("l2_misses", 0, 3),
    ("bus_accesses", 0, 2),
    ("l1i_misses", 3, 0x1_0001),
    ("branch_misses", 0, 5),
];

/// The registers asked for with each sample, in order: x0, x4, x5 and x30 (the caller) in
/// aarch64. On a PC, for testing, four others.
#[cfg(target_arch = "aarch64")]
const REGS: u64 = 1 << 0 | 1 << 4 | 1 << 5 | 1 << 30;
#[cfg(not(target_arch = "aarch64"))]
const REGS: u64 = 1 << 0 | 1 << 4 | 1 << 5 | 1 << 6;

/// The loop of glibc 2.41's large forward memcpy (dArkOSen, aarch64), where x0 is the start of
/// the destination, x5 its end and x4 the end of the source.
const MEMCPY_FORWARD: std::ops::Range<u64> = 0xa3418..0xa3480;

fn open_event(attr: &Attr, cpu: i32, group: i32) -> std::io::Result<File> {
    const CLOEXEC: u64 = 8;
    let fd = unsafe { syscall(PERF_EVENT_OPEN, attr as *const Attr, -1i32, cpu, group, CLOEXEC) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(unsafe { File::from_raw_fd(fd as RawFd) })
}

/// A buffer the kernel fills with records.
struct Ring {
    base: *mut u8,
    size: u64,
}

impl Ring {
    fn new(event: &File, pages: usize) -> std::io::Result<Self> {
        let at = unsafe {
            mmap(std::ptr::null_mut(), (pages + 1) * 4096, 3, 1, event.as_raw_fd(), 0)
        };
        if at as isize == -1 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self { base: at.cast(), size: (pages * 4096) as u64 })
    }

    /// Hands every record waiting to `take`: its type, its misc bits and its body.
    fn drain(&mut self, buffer: &mut Vec<u8>, mut take: impl FnMut(u32, u16, &[u8])) {
        // `data_head` and `data_tail` of struct perf_event_mmap_page.
        let head_at = unsafe { self.base.add(1024).cast::<u64>() };
        let tail_at = unsafe { self.base.add(1032).cast::<u64>() };
        let head = unsafe { head_at.read_volatile() };
        fence(Ordering::Acquire);
        let mut tail = unsafe { tail_at.read_volatile() };
        let data = unsafe { self.base.add(4096) };
        let copy = |from: u64, len: usize, out: &mut Vec<u8>| {
            out.clear();
            let start = (from % self.size) as usize;
            let first = len.min(self.size as usize - start);
            unsafe {
                out.extend_from_slice(std::slice::from_raw_parts(data.add(start), first));
                out.extend_from_slice(std::slice::from_raw_parts(data, len - first));
            }
        };
        while tail < head {
            copy(tail, 8, buffer);
            let kind = u32::from_le_bytes(buffer[0..4].try_into().unwrap());
            let misc = u16::from_le_bytes(buffer[4..6].try_into().unwrap());
            let size = u16::from_le_bytes(buffer[6..8].try_into().unwrap()) as u64;
            if size < 8 || tail + size > head {
                break;
            }
            copy(tail + 8, size as usize - 8, buffer);
            take(kind, misc, buffer);
            tail += size;
        }
        fence(Ordering::Release);
        unsafe { tail_at.write_volatile(head) };
    }
}

struct Words<'a>(&'a [u8]);
impl Words<'_> {
    fn u64(&mut self) -> u64 {
        let Some((word, rest)) = self.0.split_first_chunk::<8>() else { return 0 };
        self.0 = rest;
        u64::from_le_bytes(*word)
    }
    fn u32(&mut self) -> u32 {
        let Some((word, rest)) = self.0.split_first_chunk::<4>() else { return 0 };
        self.0 = rest;
        u32::from_le_bytes(*word)
    }
}

struct Map {
    start: u64,
    end: u64,
    offset: u64,
    file: u16,
}

/// Names of threads and mapped files by number, written to threads.txt as they turn up.
struct Names {
    game: u32,
    out: File,
    threads: HashMap<u32, u16>,
    files: HashMap<String, u16>,
    maps: Vec<Map>,
    maps_read: u64,
}

const KERNEL: u16 = 0xffff;
const UNKNOWN: u16 = 0xfffe;
/// Code of another program than the game.
const OTHER: u16 = 0xfffd;

impl Names {
    /// The number of a thread; "game" or the program's own number beside its name.
    fn thread(&mut self, pid: u32, tid: u32) -> u16 {
        if let Some(&n) = self.threads.get(&tid) {
            return n;
        }
        let n = self.threads.len().min(65535) as u16;
        self.threads.insert(tid, n);
        self.name_thread(n, pid, tid);
        n
    }

    fn name_thread(&mut self, n: u16, pid: u32, tid: u32) {
        let name = if tid == 0 {
            "idle".into()
        } else {
            read(&format!("/proc/{pid}/task/{tid}/comm")).trim().replace('\t', " ")
        };
        let whose = if pid == self.game { "game".into() } else { pid.to_string() };
        let _ = writeln!(self.out, "thread\t{n}\t{whose}\t{tid}\t{name}");
    }

    /// A thread takes its name after it starts: they are read again now and then.
    fn rename(&mut self) {
        let known: Vec<(u32, u16)> = self.threads.iter().map(|(t, n)| (*t, *n)).collect();
        for (tid, n) in known {
            let game = self.game;
            if fs::metadata(format!("/proc/{game}/task/{tid}")).is_ok() {
                self.name_thread(n, game, tid);
            }
        }
    }

    fn read_maps(&mut self, now: u64) {
        self.maps_read = now;
        let text = read(&format!("/proc/{}/maps", self.game));
        if text.is_empty() {
            return;
        }
        self.maps.clear();
        for line in text.lines() {
            let f: Vec<&str> = line.split_whitespace().collect();
            let Some((start, end)) = f.first().and_then(|r| r.split_once('-')) else { continue };
            let hex = |s: &str| u64::from_str_radix(s, 16).unwrap_or(0);
            let name = f.get(5).copied().unwrap_or("[anon]");
            let next = self.files.len().min(OTHER as usize - 1) as u16;
            let file = *self.files.entry(name.to_string()).or_insert_with(|| {
                let _ = writeln!(self.out, "file\t{next}\t{name}");
                next
            });
            self.maps.push(Map {
                start: hex(start),
                end: hex(end),
                offset: f.get(2).map_or(0, |o| hex(o)),
                file,
            });
        }
    }

    fn place(&mut self, pid: u32, at: u64, now: u64) -> (u16, u64) {
        if at >> 48 == 0xffff {
            return (KERNEL, at & 0xffff_ffff);
        }
        if pid != self.game {
            return (OTHER, at);
        }
        for again in [false, true] {
            if again {
                // Mapped since: looked at once a second at most.
                if now < self.maps_read + 1_000_000_000 {
                    break;
                }
                self.read_maps(now);
            }
            let i = self.maps.partition_point(|m| m.end <= at);
            if let Some(m) = self.maps.get(i).filter(|m| at >= m.start) {
                return (m.file, at - m.start + m.offset);
            }
        }
        (UNKNOWN, at)
    }
}

#[derive(Default, Clone, Copy)]
struct Core {
    counts: [u64; 7],
    known: bool,
    /// Who runs on it, and since when.
    running: Option<(u32, u32, u64)>,
}

struct CpuProfiler {
    groups: Vec<Vec<File>>,
    samples: Vec<Ring>,
    switches: Vec<(File, Ring)>,
    faults: Vec<(File, Ring)>,
    counters: Vec<bool>,
}

fn cpus() -> Vec<i32> {
    (0..64).filter(|c| {
        fs::metadata(format!("/sys/devices/system/cpu/cpu{c}")).is_ok()
            && (*c == 0 || read(&format!("/sys/devices/system/cpu/cpu{c}/online")).trim() != "0")
    }).collect()
}

impl CpuProfiler {
    fn open(hz: u64, notes: &Notes) -> Option<Self> {
        let base = Attr {
            size: 112,
            clockid: 1,
            flags: DISABLED | USE_CLOCKID | SAMPLE_ID_ALL | WATERMARK,
            wakeup: 1 << 20,
            ..Attr::default()
        };
        let mut me = Self {
            groups: Vec::new(),
            samples: Vec::new(),
            switches: Vec::new(),
            faults: Vec::new(),
            counters: vec![true; COUNTERS.len()],
        };
        for cpu in cpus() {
            let leader = Attr {
                kind: 0,
                config: 0,
                period_or_freq: hz,
                flags: base.flags | FREQ,
                sample_type: S_IP | S_TID | S_TIME | S_CPU | S_READ | S_REGS_USER,
                read_format: FORMAT_GROUP,
                sample_regs_user: REGS,
                ..base
            };
            let event = match open_event(&leader, cpu, -1) {
                Ok(event) => event,
                Err(e) => {
                    notes.say(&format!("cpu {cpu}: no cycle counter ({e})"));
                    return None;
                }
            };
            let ring = match Ring::new(&event, 64) {
                Ok(ring) => ring,
                Err(e) => {
                    notes.say(&format!("cpu {cpu}: no buffer ({e})"));
                    return None;
                }
            };
            let group = event.as_raw_fd();
            let mut events = vec![event];
            for (i, (name, kind, config)) in COUNTERS.iter().enumerate() {
                if !me.counters[i] {
                    continue;
                }
                let attr = Attr {
                    size: 112,
                    kind: *kind,
                    config: *config,
                    read_format: FORMAT_GROUP,
                    // A group keeps one clock, or the kernel refuses it.
                    flags: USE_CLOCKID,
                    clockid: 1,
                    ..Attr::default()
                };
                match open_event(&attr, cpu, group) {
                    Ok(event) => events.push(event),
                    Err(e) => {
                        notes.say(&format!("cpu {cpu}: {name} is not counted ({e})"));
                        me.counters[i] = false;
                    }
                }
            }
            me.groups.push(events);
            me.samples.push(ring);
            // Software events: a "dummy" one that carries the switches, and the major faults.
            let id = S_TID | S_TIME | S_CPU;
            let switch = Attr { kind: 1, config: 9, sample_type: id, flags: base.flags | CONTEXT_SWITCH, ..base };
            let fault = Attr { kind: 1, config: 6, period_or_freq: 1, sample_type: id | S_IP | S_ADDR, ..base };
            for (what, attr, pages, list) in [
                ("thread switches", switch, 64, &mut me.switches),
                ("major faults", fault, 8, &mut me.faults),
            ] {
                match open_event(&attr, cpu, -1).and_then(|e| Ring::new(&e, pages).map(|r| (e, r))) {
                    Ok(pair) => list.push(pair),
                    Err(e) => notes.say(&format!("cpu {cpu}: {what} are not recorded ({e})")),
                }
            }
        }
        let names: Vec<&str> =
            COUNTERS.iter().zip(&me.counters).filter(|(_, on)| **on).map(|(c, _)| c.0).collect();
        notes.say(&format!(
            "cpu: {} cores at {hz} Hz; cycles {}; switches {}, faults {}",
            me.groups.len(), names.join(" "), !me.switches.is_empty(), !me.faults.is_empty()
        ));
        Some(me)
    }

    fn turn(&self, on: bool) {
        let request = if on { IOC_ENABLE } else { IOC_DISABLE };
        for group in &self.groups {
            unsafe { ioctl(group[0].as_raw_fd(), request, IOC_FLAG_GROUP) };
        }
        for (event, _) in self.switches.iter().chain(&self.faults) {
            unsafe { ioctl(event.as_raw_fd(), request, 0u64) };
        }
    }
}

/// cpu.bin: `HZCPU001`, the names of the counters (a line), then records, each a kind byte and:
/// 1 sample: time u64, core u8, thread u16, file u16, offset u64, caller file u16, offset u64,
///   7 counts since the last sample of the core, u32 each (0: not counted);
/// 2 stretch: core u8, thread u16, start u64, length u32 (µs);
/// 3 major fault: time u64, thread u16, file u16 and offset u64 of the code, the same of the page;
/// 4 large copy: time u64, thread u16, bytes u64, caller file u16, offset u64, destination's and
///   source's files u16;
/// 5 lost records: time u64, how many u64, core u8;
/// 6 rest: time u64, 1 when it begins, 0 when it ends, u8.
struct CpuFile(BufWriter<File>);
macro_rules! record {
    ($out:expr, $kind:expr, $($field:expr),*) => {{
        let _ = $out.0.write_all(&[$kind]);
        $(let _ = $out.0.write_all(&$field.to_le_bytes());)*
    }};
}

impl CpuProfiler {
    fn drain(&mut self, names: &mut Names, cores: &mut Vec<Core>, out: &mut CpuFile) {
        let mut buffer = Vec::new();
        let now = now_ns();
        cores.resize(self.samples.len(), Core::default());
        for (c, ring) in self.samples.iter_mut().enumerate() {
            let core = &mut cores[c];
            let counted = &self.counters;
            ring.drain(&mut buffer, |kind, misc, body| match kind {
                9 => {
                    let mut w = Words(body);
                    let ip = w.u64();
                    let (pid, tid) = (w.u32(), w.u32());
                    let time = w.u64();
                    w.u64(); // the core
                    let n = w.u64();
                    let mut counts = [0u64; 7];
                    counts[0] = w.u64();
                    let mut read = 1;
                    for (i, on) in counted.iter().enumerate() {
                        if *on && read < n {
                            counts[i + 1] = w.u64();
                            read += 1;
                        }
                    }
                    let abi = w.u64();
                    let regs = if abi == 0 { [0; 4] } else { [w.u64(), w.u64(), w.u64(), w.u64()] };
                    let since: Vec<u32> = counts.iter().zip(&core.counts)
                        .map(|(now, then)| if core.known { now.saturating_sub(*then).min(u32::MAX as u64) as u32 } else { 0 })
                        .collect();
                    (core.counts, core.known) = (counts, true);
                    let thread = names.thread(pid, tid);
                    let (file, offset) = names.place(pid, ip, now);
                    let (caller, caller_offset) =
                        if abi == 0 { (UNKNOWN, 0) } else { names.place(pid, regs[3], now) };
                    record!(out, 1u8, time, c as u8, thread, file, offset, caller, caller_offset,
                        since[0], since[1], since[2], since[3], since[4], since[5], since[6]);
                    // PERF_RECORD_MISC_USER: in the kernel the registers are of the call into it.
                    if misc & 7 == 2 && MEMCPY_FORWARD.contains(&offset) && pid == names.game
                        && names.files.iter().any(|(n, id)| *id == file && n.contains("libc.so"))
                    {
                        let size = regs[2].wrapping_sub(regs[0]);
                        if size > 0 && size < 1 << 30 {
                            let to = names.place(pid, regs[0], now).0;
                            let from = names.place(pid, regs[1].wrapping_sub(size), now).0;
                            record!(out, 4u8, time, thread, size, caller, caller_offset, to, from);
                        }
                    }
                }
                2 => {
                    let mut w = Words(body);
                    w.u64();
                    record!(out, 5u8, now, w.u64(), c as u8);
                    core.known = false;
                }
                _ => {}
            });
        }
        for (c, (_, ring)) in self.switches.iter_mut().enumerate() {
            let core = &mut cores[c];
            ring.drain(&mut buffer, |kind, misc, body| {
                // PERF_RECORD_SWITCH_CPU_WIDE: the other thread, then (sample_id_all) this one.
                if kind != 15 {
                    if kind == 2 {
                        core.running = None;
                    }
                    return;
                }
                let mut w = Words(body);
                w.u64();
                let (pid, tid) = (w.u32(), w.u32());
                let time = w.u64();
                const OUT: u16 = 1 << 13;
                if misc & OUT == 0 {
                    core.running = Some((pid, tid, time));
                } else if let Some((pid, tid, since)) = core.running.take().filter(|r| r.1 == tid && tid != 0) {
                    let thread = names.thread(pid, tid);
                    let us = (time.saturating_sub(since) / 1000).min(u32::MAX as u64) as u32;
                    record!(out, 2u8, c as u8, thread, since, us);
                }
            });
        }
        for (_, ring) in &mut self.faults {
            ring.drain(&mut buffer, |kind, _, body| {
                if kind != 9 {
                    return;
                }
                let mut w = Words(body);
                let ip = w.u64();
                let (pid, tid) = (w.u32(), w.u32());
                let (time, at) = (w.u64(), w.u64());
                let thread = names.thread(pid, tid);
                let (file, offset) = names.place(pid, ip, now);
                let (page, page_offset) = names.place(pid, at, now);
                record!(out, 3u8, time, thread, file, offset, page, page_offset);
            });
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The GPU: the Mali kernel driver's counter reader (r12p0's interface).

const fn ioc(dir: u64, kind: u64, number: u64, size: u64) -> u64 {
    dir << 30 | size << 16 | kind << 8 | number
}
const READ: u64 = 2;
const WRITE: u64 = 1;

struct Gpu {
    _device: File,
    reader: File,
    area: *const u8,
    dump: usize,
    count: usize,
    hardware: u32,
}
unsafe impl Send for Gpu {}

const DUMPS: u32 = 16;
const GPU_EVERY_NS: u32 = 50_000_000;

impl Gpu {
    fn open() -> Result<Self, String> {
        let device = fs::OpenOptions::new().read(true).write(true).open("/dev/mali0")
            .map_err(|e| format!("/dev/mali0: {e}"))?;
        let fd = device.as_raw_fd();
        let fail = |what: &str| format!("{what}: {}", std::io::Error::last_os_error());
        let mut version = [11u16, 7];
        if unsafe { ioctl(fd, ioc(READ | WRITE, 0x80, 0, 4), version.as_mut_ptr()) } < 0 {
            return Err(fail("version"));
        }
        // BASE_CONTEXT_SYSTEM_MONITOR_SUBMIT_DISABLED: a context that only looks.
        let flags = [2u32];
        if unsafe { ioctl(fd, ioc(WRITE, 0x80, 1, 4), flags.as_ptr()) } < 0 {
            return Err(fail("flags"));
        }
        let setup = [DUMPS, u32::MAX, u32::MAX, u32::MAX, u32::MAX];
        let reader = unsafe { ioctl(fd, ioc(WRITE, 0x80, 8, 20), setup.as_ptr()) };
        if reader < 0 {
            return Err(fail("counter reader"));
        }
        let reader = unsafe { File::from_raw_fd(reader) };
        let r = reader.as_raw_fd();
        let (mut size, mut hardware) = (0u32, 0u32);
        unsafe { ioctl(r, ioc(READ, 0xbe, 0, 4), &mut hardware) };
        if unsafe { ioctl(r, ioc(READ, 0xbe, 1, 4), &mut size) } < 0 || size == 0 {
            return Err(fail("size"));
        }
        let area = unsafe {
            mmap(std::ptr::null_mut(), size as usize * DUMPS as usize, 1, 1, r, 0)
        };
        if area as isize == -1 {
            return Err(fail("mapping"));
        }
        Ok(Self { _device: device, reader, area: area.cast(), dump: size as usize, count: 0, hardware })
    }

    fn every(&self, ns: u32) -> bool {
        unsafe { ioctl(self.reader.as_raw_fd(), ioc(WRITE, 0xbe, 0x30, 4), ns as u64) >= 0 }
    }

    /// Writes the dumps that are ready: time u64, then the counters since the last one.
    fn drain(&mut self, out: &mut BufWriter<File>) {
        let fd = self.reader.as_raw_fd();
        loop {
            let mut ready = PollFd { fd, events: 1, revents: 0 };
            if unsafe { poll(&mut ready, 1, 0) } <= 0 || ready.revents & 1 == 0 {
                return;
            }
            // struct kbase_hwcnt_reader_metadata: timestamp u64, event u32, buffer u32.
            let mut meta = [0u64; 2];
            if unsafe { ioctl(fd, ioc(READ, 0xbe, 0x20, 16), meta.as_mut_ptr()) } < 0 {
                return;
            }
            let buffer = (meta[1] >> 32) as usize;
            if buffer < DUMPS as usize {
                let data = unsafe {
                    std::slice::from_raw_parts(self.area.add(buffer * self.dump), self.dump)
                };
                // The driver dates them by the raw clock (4): moved to the monotonic one.
                let at = meta[0] as i64 + now_ns() as i64 - clock_ns(4) as i64;
                let _ = out.write_all(&at.to_le_bytes());
                let _ = out.write_all(data);
                self.count += 1;
            }
            if unsafe { ioctl(fd, ioc(WRITE, 0xbe, 0x21, 16), meta.as_ptr()) } < 0 {
                return;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The system: clocks, loads, heat, the card, memory.

struct System {
    out: BufWriter<File>,
    game: u32,
    gpu: String,
    mmc: Option<String>,
    zones: Vec<String>,
    battery: Option<String>,
    cores: usize,
}

const VMSTAT: [&str; 9] = [
    "pgfault", "pgmajfault", "pswpin", "pswpout", "pgpgin", "pgpgout", "pgscan", "pgsteal", "allocstall",
];
const MEMINFO: [&str; 9] = [
    "MemFree", "MemAvailable", "Cached", "SwapFree", "AnonPages", "Mapped", "Slab", "Dirty", "Writeback",
];

fn list(folder: &str) -> Vec<String> {
    let mut all: Vec<String> = fs::read_dir(folder).into_iter().flatten()
        .filter_map(|e| Some(e.ok()?.path().display().to_string())).collect();
    all.sort();
    all
}

impl System {
    fn new(folder: &str, game: u32) -> std::io::Result<Self> {
        let cores = cpus().len();
        let mut me = Self {
            out: BufWriter::new(File::create(format!("{folder}/system.txt"))?),
            game,
            gpu: list("/sys/class/devfreq").into_iter().find(|p| p.contains("gpu")).unwrap_or_default(),
            mmc: read("/proc/diskstats").lines().filter_map(|l| l.split_whitespace().nth(2))
                .find(|n| n.starts_with("mmcblk") && read("/proc/mounts").contains(&format!("/dev/{n}p")))
                .map(String::from),
            zones: list("/sys/class/thermal").into_iter().filter(|p| p.contains("thermal_zone")).collect(),
            battery: list("/sys/class/power_supply").into_iter().find(|p| fs::metadata(format!("{p}/current_now")).is_ok()),
            cores,
        };
        let mut head = vec!["time_s".to_string(), "resting".into(), "cpu_mhz".into(), "cpu_max_mhz".into(),
            "gpu_mhz".into(), "gpu_load".into(), "ddr_mhz".into(), "ddr_load".into()];
        head.extend((0..me.zones.len()).map(|z| format!("temp{z}_c")));
        head.extend(["battery_ma".into(), "battery_mv".into()]);
        for c in 0..cores {
            head.extend(["user", "nice", "system", "idle", "iowait", "irq", "softirq"].map(|k| format!("cpu{c}_{k}")));
        }
        head.extend(["interrupts", "switches"].map(String::from));
        head.extend(["reads", "read_sectors", "read_ms", "writes", "written_sectors", "write_ms", "in_flight", "busy_ms"].map(|k| format!("mmc_{k}")));
        head.extend(VMSTAT.map(String::from));
        head.extend(MEMINFO.map(|k| format!("{k}_kb")));
        head.extend(["zram_data_kb", "zram_used_kb", "gpu_pages", "game_rss_kb", "game_swap_kb", "game_threads", "game_minflt", "game_majflt", "game_utime", "game_stime"].map(String::from));
        writeln!(me.out, "{}", head.join(" "))?;
        Ok(me)
    }

    fn line(&mut self, resting: bool) {
        let mhz = |p: &str| num(p) / 1_000_000;
        let cpu = "/sys/devices/system/cpu/cpu0/cpufreq";
        let dmc = "/sys/class/devfreq/dmc";
        let mut o = vec![format!("{:.3}", now_ns() as f64 / 1e9), u8::from(resting).to_string()];
        o.extend([
            num(&format!("{cpu}/scaling_cur_freq")) / 1000,
            num(&format!("{cpu}/scaling_max_freq")) / 1000,
            mhz(&format!("{}/cur_freq", self.gpu)),
            num(&format!("{}/load", self.gpu)),
            mhz(&format!("{dmc}/cur_freq")),
            num(&format!("{dmc}/load")),
        ].map(|n| n.to_string()));
        for z in &self.zones {
            o.push(format!("{:.1}", num(&format!("{z}/temp")) as f64 / 1000.0));
        }
        match &self.battery {
            Some(b) => {
                let ua: i64 = read(&format!("{b}/current_now")).trim().parse().unwrap_or(0);
                o.push((ua / 1000).to_string());
                o.push((num(&format!("{b}/voltage_now")) / 1000).to_string());
            }
            None => o.extend(["0".into(), "0".into()]),
        }
        let stat = read("/proc/stat");
        let mut cores = stat.lines().filter(|l| l.starts_with("cpu") && !l.starts_with("cpu "));
        for _ in 0..self.cores {
            let v: Vec<&str> = cores.next().unwrap_or("").split_whitespace().skip(1).collect();
            o.extend((0..7).map(|i| v.get(i).copied().unwrap_or("0").to_string()));
        }
        for key in ["intr ", "ctxt "] {
            let v = stat.lines().find_map(|l| l.strip_prefix(key)).and_then(|l| l.split_whitespace().next());
            o.push(v.unwrap_or("0").into());
        }
        let disks = read("/proc/diskstats");
        let disk: Vec<&str> = disks.lines().map(|l| l.split_whitespace().collect::<Vec<_>>())
            .find(|f| f.get(2).copied() == self.mmc.as_deref() && f.len() > 12).unwrap_or_default();
        o.extend([3, 5, 6, 7, 9, 10, 11, 12].map(|i| disk.get(i).copied().unwrap_or("0").to_string()));
        let vm = read("/proc/vmstat");
        for key in VMSTAT {
            // The scans are counted by zone in this kernel: summed.
            let summed = matches!(key, "pgscan" | "pgsteal" | "allocstall");
            let total: u64 = vm.lines().filter_map(|l| l.split_once(' '))
                .filter(|(k, _)| if summed { k.starts_with(key) } else { *k == key })
                .filter_map(|(_, v)| v.trim().parse::<u64>().ok()).sum();
            o.push(total.to_string());
        }
        let mem = read("/proc/meminfo");
        for key in MEMINFO {
            let v = mem.lines().filter_map(|l| l.split_once(':')).find(|(k, _)| *k == key)
                .and_then(|(_, v)| v.split_whitespace().next());
            o.push(v.unwrap_or("0").into());
        }
        let zram = read("/sys/block/zram0/mm_stat");
        let zram: Vec<u64> = zram.split_whitespace().map(|v| v.parse().unwrap_or(0)).collect();
        o.push((zram.first().unwrap_or(&0) / 1024).to_string());
        o.push((zram.get(2).unwrap_or(&0) / 1024).to_string());
        // debugfs, "mali0  PAGES" on its first line.
        let gpu = read("/sys/kernel/debug/mali0/gpu_memory");
        o.push(gpu.lines().next().and_then(|l| l.split_whitespace().nth(1)).unwrap_or("0").into());
        let status = read(&format!("/proc/{}/status", self.game));
        for key in ["VmRSS:", "VmSwap:", "Threads:"] {
            let v = status.lines().find_map(|l| l.strip_prefix(key)).and_then(|l| l.split_whitespace().next());
            o.push(v.unwrap_or("0").into());
        }
        let own = read(&format!("/proc/{}/stat", self.game));
        let own: Vec<&str> = own.rsplit_once(')').map_or(vec![], |(_, r)| r.split_whitespace().collect());
        o.extend([7, 9, 11, 12].map(|i| own.get(i).copied().unwrap_or("0").to_string()));
        let _ = writeln!(self.out, "{}", o.join(" "));
    }
}

/// The game's memory by mapping: size held in RAM, in swap, and written to.
fn memory(game: u32) -> String {
    let mut by: HashMap<String, [u64; 4]> = HashMap::new();
    let mut name = String::new();
    for l in read(&format!("/proc/{game}/smaps")).lines() {
        let f: Vec<&str> = l.split_whitespace().collect();
        if f.first().is_some_and(|a| a.contains('-') && !a.ends_with(':')) {
            name = f.get(5).map_or("[anon]".into(), |s| s.to_string());
            continue;
        }
        let slot = match f.first().copied() {
            Some("Rss:") => 0,
            Some("Swap:") => 1,
            Some("Anonymous:") => 2,
            Some("Private_Dirty:") => 3,
            _ => continue,
        };
        by.entry(name.clone()).or_default()[slot] += f.get(1).and_then(|v| v.parse().ok()).unwrap_or(0);
    }
    let mut rows: Vec<_> = by.into_iter().collect();
    rows.sort_by_key(|(_, v)| std::cmp::Reverse(v[0] + v[1]));
    let mut out = format!("=== {:.3}\nrss_kb swap_kb anon_kb dirty_kb mapping\n", now_ns() as f64 / 1e9);
    for (n, v) in rows.iter().take(40) {
        out += &format!("{} {} {} {} {n}\n", v[0], v[1], v[2], v[3]);
    }
    out + "--- meminfo\n" + &read("/proc/meminfo") + "--- gpu_memory\n" + &read("/sys/kernel/debug/mali0/gpu_memory")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: collector PID FOLDER [HZ] [REST_EVERY REST_FOR]");
        std::process::exit(2);
    }
    let game: u32 = args[1].parse().expect("PID");
    let folder = args[2].clone();
    let arg = |i: usize, or: u64| args.get(i).and_then(|v| v.parse().ok()).unwrap_or(or);
    let hz = arg(3, 250).clamp(10, 2000);
    let (rest_every, rest_for) = (arg(4, 100), arg(5, 20));
    // The last to run: what is measured comes first. The buffers hold a second of it.
    unsafe { setpriority(0, 0, 5) };
    let notes = Notes(Arc::new(Mutex::new(File::create(format!("{folder}/collector.txt")).expect("collector.txt"))));
    let alive = move || {
        let stat = read(&format!("/proc/{game}/stat"));
        stat.rsplit_once(") ").is_some_and(|(_, s)| !s.starts_with('Z'))
    };
    let resting = Arc::new(AtomicBool::new(false));
    let ended = Arc::new(AtomicBool::new(false));

    // The system's thread: reading it all takes milliseconds, and must not delay the others.
    let system = {
        let (folder, resting, ended, notes) = (folder.clone(), resting.clone(), ended.clone(), notes.clone());
        std::thread::spawn(move || {
            let mut system = match System::new(&folder, game) {
                Ok(system) => system,
                Err(e) => return notes.say(&format!("system.txt: {e}")),
            };
            let mut memory_file = File::create(format!("{folder}/memory.txt")).ok();
            let mut turn = 0u64;
            while !ended.load(Ordering::Relaxed) {
                system.line(resting.load(Ordering::Relaxed));
                turn += 1;
                if turn % 25 == 0 {
                    let _ = system.out.flush();
                }
                // At 75 s, then every 3 minutes.
                if turn % 900 == 375 {
                    let begun = now_ns();
                    let text = memory(game);
                    notes.say(&format!("memory by mapping read in {} ms", (now_ns() - begun) / 1_000_000));
                    if let Some(f) = &mut memory_file {
                        let _ = f.write_all(text.as_bytes());
                    }
                }
                std::thread::sleep(Duration::from_millis(200));
            }
            let _ = system.out.flush();
        })
    };

    // The GPU's thread. A mark on the card while it starts: if the console freezes there, the
    // next run leaves it out.
    let gpu = {
        let (folder, resting, ended, notes) = (folder.clone(), resting.clone(), ended.clone(), notes.clone());
        std::thread::spawn(move || {
            let mark = std::env::var("GPU_COUNTERS_MARK").unwrap_or(format!("{folder}/gpu-counters-starting"));
            if fs::metadata(&mark).is_ok() {
                return notes.say("gpu: left out, as the last start with its counters never went through (delete gpu-counters-starting to try again)");
            }
            // After the loading, whose thousands of shaders are no use here.
            for _ in 0..300 {
                if ended.load(Ordering::Relaxed) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            if let Ok(f) = File::create(&mark) {
                let _ = f.sync_all();
            }
            let opened = Gpu::open();
            let mut gpu = match opened {
                Ok(gpu) => gpu,
                Err(e) => {
                    let _ = fs::remove_file(&mark);
                    return notes.say(&format!("gpu: its counters are not available: {e}"));
                }
            };
            let Ok(file) = File::create(format!("{folder}/gpu.bin")) else { return };
            let mut out = BufWriter::with_capacity(1 << 17, file);
            let _ = out.write_all(b"HZGPU001");
            let _ = out.write_all(&(gpu.dump as u32).to_le_bytes());
            notes.say(&format!("gpu: counters on (version {}), {} bytes each time", gpu.hardware, gpu.dump));
            let mut on = gpu.every(GPU_EVERY_NS);
            let mut turns = 0u32;
            while !ended.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(200));
                gpu.drain(&mut out);
                turns += 1;
                if turns == 50 {
                    let _ = fs::remove_file(&mark);
                    notes.say(&format!("gpu: {} readings in the first 10 s", gpu.count));
                }
                let wanted = !resting.load(Ordering::Relaxed);
                if wanted != on {
                    gpu.every(if wanted { GPU_EVERY_NS } else { 0 });
                    on = wanted;
                }
            }
            let _ = fs::remove_file(&mark);
            let _ = out.flush();
            notes.say(&format!("gpu: {} readings", gpu.count));
        })
    };

    let mut names = Names {
        game,
        out: File::create(format!("{folder}/threads.txt")).expect("threads.txt"),
        threads: HashMap::new(),
        files: HashMap::new(),
        maps: Vec::new(),
        maps_read: 0,
    };
    names.read_maps(now_ns());
    let _ = fs::write(format!("{folder}/kallsyms.txt"), read("/proc/kallsyms"));
    let mut out = CpuFile(BufWriter::with_capacity(1 << 18, File::create(format!("{folder}/cpu.bin")).expect("cpu.bin")));
    let counters: Vec<&str> = COUNTERS.iter().map(|c| c.0).collect();
    let _ = out.0.write_all(format!("HZCPU001cycles {}\n", counters.join(" ")).as_bytes());
    let mut profiler = CpuProfiler::open(hz, &notes);
    let mut cores = Vec::new();
    if let Some(p) = &profiler {
        p.turn(true);
    }
    let (begun, mut round) = (now_ns(), 0u64);
    while alive() {
        std::thread::sleep(Duration::from_millis(100));
        round += 1;
        if let Some(p) = &mut profiler {
            p.drain(&mut names, &mut cores, &mut out);
        }
        // Rests begin on the clock, not on rounds, which are late when the console is busy.
        let into = (now_ns() - begun) / 1_000_000_000;
        let rest = rest_for > 0 && into % (rest_every + rest_for) >= rest_every;
        if rest != resting.swap(rest, Ordering::Relaxed) {
            record!(out, 6u8, now_ns(), u8::from(rest));
            if let Some(p) = &profiler {
                p.turn(!rest);
            }
            // What ran when they stopped is not known when they start again.
            for core in &mut cores {
                *core = Core { counts: core.counts, ..Core::default() };
            }
        }
        if round % 100 == 0 {
            names.rename();
            let _ = out.0.flush();
        }
        if round % 300 == 50 {
            let _ = fs::write(format!("{folder}/maps.txt"), read(&format!("/proc/{game}/maps")));
        }
    }
    let _ = out.0.flush();
    ended.store(true, Ordering::Relaxed);
    let _ = gpu.join();
    let _ = system.join();
    notes.say("done");
}
