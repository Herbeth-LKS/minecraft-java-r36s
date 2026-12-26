//! A recording of a whole run for tuning (`HORIZON_METRICS=FILE`, the R36H port): every frame's
//! numbers, the named steps of every thread and the GL backend's own, each at its place in time,
//! so they can be laid beside what a profiler outside the game saw (r36h/metrics).
//!
//! It must weigh little on the console it measures: threads only push to their buffers, and one
//! thread of low rank writes them out twice a second. Steps shorter than [`SHORT_US`] are summed
//! by name instead of written one by one.
//!
//! The file, little endian: `HZMETR01`, the monotonic clock (u64, ns) and the Unix time (f64, s)
//! at the origin; then records, each a kind byte and:
//!
//! 1. a name: id u16, length u16, UTF-8 (threads and steps share the ids);
//! 2. a step: thread u16, name u16, depth u8, start u64 (µs from the origin), length u32 (µs);
//! 3. short steps summed: thread u16, name u16, up to when u64 (µs), count u32, total u32 (µs),
//!    longest u32 (µs);
//! 4. a frame: start u64 (µs), then the fields of [`Frame`] after `begun`, f32 each;
//! 5. a GL step or moment: name u16, start u64 (monotonic ns), length u64 (ns), value u64.
use crate::spans::timeline;
use std::{
    collections::HashMap,
    fs::File,
    io::{BufWriter, Write},
    path::PathBuf,
    sync::{
        Mutex, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

/// Steps shorter than this are only summed.
const SHORT_US: u32 = 100;
const EVERY: Duration = Duration::from_millis(500);

static ON: AtomicBool = AtomicBool::new(false);
static FRAMES: Mutex<Vec<Frame>> = Mutex::new(Vec::new());

/// One presented frame, as the render thread saw it.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub begun: Instant,
    /// Since the last presented frame.
    pub interval_ms: f32,
    pub cpu_ms: f32,
    pub wait_ms: f32,
    pub update_ms: f32,
    pub tick_ms: f32,
    pub encode_ms: f32,
    pub drawn_sections: f32,
    pub chunks: f32,
    pub in_world: f32,
    pub playing: f32,
    pub fps_limit: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Frame {
    fn values(&self) -> [f32; 16] {
        [
            self.interval_ms,
            self.cpu_ms,
            self.wait_ms,
            self.update_ms,
            self.tick_ms,
            self.encode_ms,
            self.drawn_sections,
            self.chunks,
            self.in_world,
            self.playing,
            self.fps_limit,
            self.yaw,
            self.pitch,
            self.x,
            self.y,
            self.z,
        ]
    }
}

#[inline]
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

pub fn frame(frame: Frame) {
    if on() {
        FRAMES
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(frame);
    }
}

/// Starts the recording `HORIZON_METRICS` asks for, timed from `origin`. Call once, first thing.
pub fn init(origin: Instant) {
    let Some(path) = std::env::var_os("HORIZON_METRICS").filter(|p| !p.is_empty()) else {
        return;
    };
    start(PathBuf::from(path), origin);
}

#[cfg(any(target_os = "macos", target_family = "wasm"))]
fn start(_path: PathBuf, _origin: Instant) {}

#[cfg(not(any(target_os = "macos", target_family = "wasm")))]
fn start(path: PathBuf, origin: Instant) {
    use horizon_client_render::gfx;
    let file = match File::create(&path) {
        Ok(file) => file,
        Err(e) => {
            log::error!("Metrics: {}: {e}", path.display());
            return;
        }
    };
    if !timeline::start(origin) {
        return;
    }
    gfx::record_metrics();
    ON.store(true, Ordering::Relaxed);
    let started = std::thread::Builder::new()
        .name("Metrics writer".into())
        .spawn(move || {
            let mut out = Writer::new(BufWriter::with_capacity(1 << 18, file));
            let begun = out.header(origin);
            let mut gl = Vec::new();
            let mut step = || -> std::io::Result<()> {
                out.threads(timeline::drain(), origin)?;
                let frames =
                    std::mem::take(&mut *FRAMES.lock().unwrap_or_else(PoisonError::into_inner));
                for frame in &frames {
                    out.frame(frame, origin)?;
                }
                gfx::take_metrics(&mut gl);
                for event in gl.drain(..) {
                    out.gl(&event.name, event.start_ns, event.dur_ns, event.value)?;
                }
                out.to.flush()
            };
            let mut result = begun;
            while result.is_ok() {
                std::thread::sleep(EVERY);
                result = step();
            }
            // The card is full or gone: the game goes on without the recording.
            ON.store(false, Ordering::Relaxed);
            timeline::finish();
            log::error!("Metrics: the recording stopped: {result:?}");
        });
    if let Err(e) = started {
        ON.store(false, Ordering::Relaxed);
        timeline::finish();
        log::error!("Metrics: no thread to write them: {e}");
    }
}

struct Writer<W: Write> {
    to: W,
    names: HashMap<String, u16>,
}

impl<W: Write> Writer<W> {
    fn new(to: W) -> Self {
        Self {
            to,
            names: HashMap::new(),
        }
    }

    #[cfg(not(any(target_os = "macos", target_family = "wasm")))]
    fn header(&mut self, origin: Instant) -> std::io::Result<()> {
        let ago = origin.elapsed();
        let monotonic = horizon_client_render::gfx::monotonic_ns();
        let unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default();
        self.to.write_all(b"HZMETR01")?;
        let at = monotonic.saturating_sub(ago.as_nanos() as u64);
        self.to.write_all(&at.to_le_bytes())?;
        let unix = unix.saturating_sub(ago).as_secs_f64();
        self.to.write_all(&unix.to_le_bytes())
    }

    /// The id of a name, written out the first time. Past 65,535 names, the last id is shared.
    fn name(&mut self, name: &str) -> std::io::Result<u16> {
        if let Some(&id) = self.names.get(name) {
            return Ok(id);
        }
        let id = u16::try_from(self.names.len()).unwrap_or(u16::MAX);
        let bytes = &name.as_bytes()[..name.len().min(usize::from(u16::MAX))];
        self.to.write_all(&[1])?;
        self.to.write_all(&id.to_le_bytes())?;
        self.to.write_all(&(bytes.len() as u16).to_le_bytes())?;
        self.to.write_all(bytes)?;
        self.names.insert(name.to_owned(), id);
        Ok(id)
    }

    fn threads(
        &mut self,
        threads: Vec<timeline::ThreadEvents>,
        origin: Instant,
    ) -> std::io::Result<()> {
        let now = origin.elapsed().as_micros() as u64;
        for thread in threads {
            let id = self.name(&thread.thread)?;
            let mut short: HashMap<&'static str, (u32, u32, u32)> = HashMap::new();
            for event in thread.events {
                if event.dur_us < SHORT_US {
                    let (count, total, longest) = short.entry(event.name).or_default();
                    *count += 1;
                    *total = total.saturating_add(event.dur_us);
                    *longest = (*longest).max(event.dur_us);
                    continue;
                }
                let name = self.name(event.name)?;
                self.to.write_all(&[2])?;
                self.to.write_all(&id.to_le_bytes())?;
                self.to.write_all(&name.to_le_bytes())?;
                self.to.write_all(&[event.depth])?;
                self.to.write_all(&event.start_us.to_le_bytes())?;
                self.to.write_all(&event.dur_us.to_le_bytes())?;
            }
            for (name, (count, total, longest)) in short {
                let name = self.name(name)?;
                self.to.write_all(&[3])?;
                self.to.write_all(&id.to_le_bytes())?;
                self.to.write_all(&name.to_le_bytes())?;
                self.to.write_all(&now.to_le_bytes())?;
                for n in [count, total, longest] {
                    self.to.write_all(&n.to_le_bytes())?;
                }
            }
        }
        Ok(())
    }

    fn frame(&mut self, frame: &Frame, origin: Instant) -> std::io::Result<()> {
        let at = frame.begun.saturating_duration_since(origin).as_micros() as u64;
        self.to.write_all(&[4])?;
        self.to.write_all(&at.to_le_bytes())?;
        for value in frame.values() {
            self.to.write_all(&value.to_le_bytes())?;
        }
        Ok(())
    }

    fn gl(&mut self, name: &str, start_ns: u64, dur_ns: u64, value: u64) -> std::io::Result<()> {
        let name = self.name(name)?;
        self.to.write_all(&[5])?;
        self.to.write_all(&name.to_le_bytes())?;
        for n in [start_ns, dur_ns, value] {
            self.to.write_all(&n.to_le_bytes())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_steps_are_summed_and_names_written_once() {
        let mut out = Writer::new(Vec::new());
        let event = |start_us, dur_us| timeline::Event {
            name: "tick",
            start_us,
            dur_us,
            depth: 1,
        };
        let thread = timeline::ThreadEvents {
            thread: "Render".into(),
            events: vec![event(10, 40), event(60, 50), event(200, 5000)],
        };
        out.threads(vec![thread], Instant::now()).unwrap();
        // Two names, one step and one sum.
        let names = (5 + 6) + (5 + 4);
        assert_eq!(out.to.len(), names + 18 + 25);
        let sum = &out.to[names + 18..];
        assert_eq!(sum[0], 3);
        assert_eq!(sum[13..17], 2u32.to_le_bytes());
        assert_eq!(sum[17..21], 90u32.to_le_bytes());
        assert_eq!(sum[21..25], 50u32.to_le_bytes());
    }
}
