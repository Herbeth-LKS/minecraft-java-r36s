//! What the GL backend did and when, event by event, for a recording of the whole game
//! (`HORIZON_METRICS`, the R36H port). Off, each event is one relaxed load.
//!
//! `gl_stats` sums the same steps for the log; here each keeps its place in time, so that a late
//! frame can be laid beside what the CPU, the GPU and the display were doing.

use alloc::{borrow::Cow, vec::Vec};
use std::{
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Mutex,
    },
    time::Instant,
};

/// One step of the backend, or a moment (`dur_ns` 0) with a value.
#[derive(Clone, Debug)]
pub struct Event {
    pub name: Cow<'static, str>,
    /// Nanoseconds of the system's monotonic clock.
    pub start_ns: u64,
    pub dur_ns: u64,
    pub value: u64,
}

/// Kept while nobody takes them.
const KEPT: usize = 1 << 16;

static ON: AtomicBool = AtomicBool::new(false);
static EVENTS: Mutex<Vec<Event>> = Mutex::new(Vec::new());

/// What is counted in a frame, handed over as an event of each at its present.
#[derive(Clone, Copy)]
pub(super) enum Total {
    Draws,
    Vertices,
    TextureUploads,
    Commands,
    Skipped,
    BufferCopies,
    BufferCopyBytes,
    PassesJoined,
}

const TOTALS: [&str; 8] = [
    "n draws", "n vertices", "n texture uploads", "n commands", "n skipped", "n buffer copies",
    "n buffer copy bytes", "n passes joined",
];
static COUNTED: [AtomicU64; TOTALS.len()] = [const { AtomicU64::new(0) }; TOTALS.len()];

#[inline]
pub(super) fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// Starts keeping events, for [`take_metrics`].
pub fn record_metrics() {
    ON.store(true, Ordering::Relaxed);
}

/// The events since the last call.
pub fn take_metrics(out: &mut Vec<Event>) {
    out.append(&mut EVENTS.lock().unwrap_or_else(|e| e.into_inner()));
}

/// The system's monotonic clock now, in nanoseconds: the clock the kernel dates page flips and
/// profiles with, and the one behind `Instant` on Linux.
pub fn monotonic_ns() -> u64 {
    #[cfg(target_os = "linux")]
    {
        #[repr(C)]
        struct Timespec {
            sec: core::ffi::c_long,
            nsec: core::ffi::c_long,
        }
        extern "C" {
            fn clock_gettime(clock: core::ffi::c_int, at: *mut Timespec) -> core::ffi::c_int;
        }
        const CLOCK_MONOTONIC: core::ffi::c_int = 1;
        let mut at = Timespec { sec: 0, nsec: 0 };
        if unsafe { clock_gettime(CLOCK_MONOTONIC, &mut at) } == 0 {
            return at.sec as u64 * 1_000_000_000 + at.nsec as u64;
        }
    }
    0
}

fn push(event: Event) {
    let mut events = EVENTS.lock().unwrap_or_else(|e| e.into_inner());
    if events.len() < KEPT {
        events.push(event);
    }
}

/// A step that ran from `start` to `end`.
pub(super) fn step(name: impl Into<Cow<'static, str>>, start: Instant, end: Instant) {
    if on() {
        let ago = end.elapsed().as_nanos() as u64;
        let dur_ns = end.saturating_duration_since(start).as_nanos() as u64;
        push(Event {
            name: name.into(),
            start_ns: monotonic_ns().saturating_sub(ago + dur_ns),
            dur_ns,
            value: 0,
        });
    }
}

/// A moment dated by the kernel.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(super) fn moment(name: &'static str, at_ns: u64, value: u64) {
    if on() {
        push(Event {
            name: Cow::Borrowed(name),
            start_ns: at_ns,
            dur_ns: 0,
            value,
        });
    }
}

pub(super) fn count(what: Total, n: u64) {
    if on() {
        COUNTED[what as usize].fetch_add(n, Ordering::Relaxed);
    }
}

/// A frame was presented: its totals become events.
pub(super) fn frame() {
    if !on() {
        return;
    }
    let now = monotonic_ns();
    for (name, counted) in TOTALS.iter().zip(&COUNTED) {
        push(Event {
            name: Cow::Borrowed(name),
            start_ns: now,
            dur_ns: 0,
            value: counted.swap(0, Ordering::Relaxed),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_step_keeps_its_place_on_the_monotonic_clock() {
        record_metrics();
        let before = monotonic_ns();
        let start = Instant::now();
        std::thread::sleep(std::time::Duration::from_millis(5));
        step("a step of the test", start, Instant::now());
        count(Total::Vertices, 30);
        frame();
        let after = monotonic_ns();
        let mut events = Vec::new();
        take_metrics(&mut events);
        let step = events.iter().find(|e| e.name == "a step of the test").unwrap();
        if cfg!(target_os = "linux") {
            assert!(step.start_ns + 1_000_000 >= before && step.start_ns + step.dur_ns <= after);
        }
        assert!(step.dur_ns >= 5_000_000);
        assert!(events.iter().any(|e| e.name == "n vertices" && e.value >= 30));
    }
}
