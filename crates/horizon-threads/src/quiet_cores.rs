//! R36H port: while a world is played, every thread but the two that make the picture (the main
//! one, which draws, and `Render submit`, which hands the frames to the GPU) keeps to the CPUs of
//! `HORIZON_QUIET_CORES` (`0,1` on the console's four), so loading the world never takes the
//! cores the picture is made on. Elsewhere (menus, loading screens, the first seconds of a
//! world) they run anywhere, and the loading has the whole machine.
//!
//! The pool's workers move themselves before each job ([`settle`]); a thread of its own moves the
//! rest, the driver's and the sound's among them, soon after they start. The two threads of the
//! picture are pinned by whoever starts the game (`r36h/Horizon.sh`).
//!
//! That one also raises the main thread's priority, and a thread starts with the priority of the
//! one that starts it: the server and the music would run ahead of the driver's own threads, and
//! the GPU would wait for them. So the main thread's children start at the usual one.
//!
//! `HORIZON_KEEP_DRIVER=1`: once a world is played, the GPU driver's code stays in memory.
//! Short of it, the kernel drops code it can read again, and a frame then waits for the card.
use crate::server_core;
use std::collections::HashSet;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// How long a world is played before the others leave the picture's cores.
const SETTLED: Duration = Duration::from_secs(5);
/// How often threads that started meanwhile are looked for.
const SWEEP: Duration = Duration::from_millis(1000);
/// The threads that keep the cores they have, by name; the main one is known by its number.
const PICTURE: &[&str] = &["Render submit"];

struct Cores {
    quiet: Vec<usize>,
    all: Vec<usize>,
}

/// Bumped as the CPUs change: even for all of them, odd for the quiet ones; 0 before the first.
static GENERATION: AtomicU64 = AtomicU64::new(0);
/// The first: all of them.
const ALL: u64 = 2;
static PLAYING: AtomicBool = AtomicBool::new(false);

/// `value` as the quiet CPUs of a machine with `all`: some of them, not all.
fn wanted(value: &str, all: &[usize]) -> Option<Vec<usize>> {
    let quiet = server_core::parse_cpu_list(value);
    let some = !quiet.is_empty() && quiet.len() < all.len();
    (some && quiet.iter().all(|c| all.contains(c))).then_some(quiet)
}

fn cores() -> Option<&'static Cores> {
    static CORES: OnceLock<Option<Cores>> = OnceLock::new();
    CORES
        .get_or_init(|| {
            let value = std::env::var("HORIZON_QUIET_CORES").ok()?;
            // Not this thread's own mask: it may be pinned already.
            let online = std::fs::read_to_string("/sys/devices/system/cpu/online").ok()?;
            let all = server_core::parse_cpu_list(&online);
            let quiet = wanted(&value, &all)?;
            eprintln!("Horizon: in play the background keeps to CPUs {quiet:?} of {all:?}");
            Some(Cores { quiet, all })
        })
        .as_ref()
}

fn cpus(cores: &Cores, generation: u64) -> &[usize] {
    if generation % 2 == 1 { &cores.quiet } else { &cores.all }
}

/// Starts looking after the threads, on every CPU until a world is played: those started by a
/// pinned thread have its CPU alone. Early in the process.
pub fn start() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        if cores().is_some() {
            if !own::children_start_plain() {
                eprintln!("Horizon: the main thread's priority goes to those it starts");
            }
            GENERATION.store(ALL, Ordering::Relaxed);
            let _ = std::thread::Builder::new()
                .name("quiet cores".into())
                .spawn(keep);
        }
    });
}

/// Told each frame whether a world is played.
pub fn playing(now: bool) {
    PLAYING.store(now, Ordering::Relaxed);
}

/// The calling pool worker goes to the CPUs the background has now, before a job.
pub fn settle() {
    thread_local! {
        static SEEN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }
    let generation = GENERATION.load(Ordering::Relaxed);
    if SEEN.get() != generation
        && let Some(cores) = cores()
    {
        SEEN.set(generation);
        server_core::set_thread_affinity(0, cpus(cores, generation));
    }
}

/// The threads of this process.
fn threads() -> Vec<i32> {
    let Ok(tasks) = std::fs::read_dir("/proc/self/task") else {
        return Vec::new();
    };
    tasks
        .flatten()
        .filter_map(|task| task.file_name().to_str()?.parse::<i32>().ok())
        .collect()
}

fn of_picture(tid: i32) -> bool {
    tid == std::process::id() as i32
        || std::fs::read_to_string(format!("/proc/self/task/{tid}/comm"))
            .is_ok_and(|name| PICTURE.contains(&name.trim()))
}

/// The address and length of the driver's code in `maps` (`/proc/self/maps`).
fn driver_code(maps: &str) -> Vec<(usize, usize)> {
    maps.lines()
        .filter(|line| line.contains("/libmali") && line.contains(" r-xp "))
        .filter_map(|line| {
            let (from, to) = line.split_once(' ')?.0.split_once('-')?;
            let from = usize::from_str_radix(from, 16).ok()?;
            let to = usize::from_str_radix(to, 16).ok()?;
            Some((from, to.checked_sub(from)?))
        })
        .collect()
}

fn keep_driver() {
    if !std::env::var("HORIZON_KEEP_DRIVER").is_ok_and(|v| v == "1") {
        return;
    }
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
    for (from, len) in driver_code(&maps) {
        match own::lock_as_used(from, len) {
            Ok(()) => eprintln!("Horizon: the GPU driver's code stays in memory"),
            Err(e) => eprintln!("Horizon: the GPU driver's code may leave memory: {e}"),
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod own {
    /// Threads the calling one starts from now on begin with the usual priority, not its own.
    pub fn children_start_plain() -> bool {
        // SAFETY: `sched_param` is a plain C struct, alive across the call; pid 0 is the calling
        // thread, whose policy and nice value stay as they are.
        unsafe {
            let param: libc::sched_param = std::mem::zeroed();
            let policy = libc::SCHED_OTHER | libc::SCHED_RESET_ON_FORK;
            libc::sched_setscheduler(0, policy, &param) == 0
        }
    }

    /// The pages of this mapping stay in memory: those there now, others once they are used.
    pub fn lock_as_used(from: usize, len: usize) -> std::io::Result<()> {
        // `MLOCK_ONFAULT`, Linux 4.4.
        const AS_USED: libc::c_long = 1;
        // SAFETY: mlock2 changes no memory's contents; a range not mapped is an error.
        let done = unsafe { libc::syscall(libc::SYS_mlock2, from, len, AS_USED) };
        if done == 0 { Ok(()) } else { Err(std::io::Error::last_os_error()) }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
mod own {
    pub fn children_start_plain() -> bool {
        false
    }
    pub fn lock_as_used(_: usize, _: usize) -> std::io::Result<()> {
        Err(std::io::ErrorKind::Unsupported.into())
    }
}

fn keep() {
    let Some(cores) = cores() else {
        return;
    };
    // A thread is named just after it starts: it is moved the second time it is met.
    let (mut met, mut done) = (HashSet::new(), HashSet::new());
    let mut since: Option<Instant> = None;
    let mut generation = ALL;
    let mut driver_kept = false;
    loop {
        let play = PLAYING.load(Ordering::Relaxed);
        since = play.then(|| since.unwrap_or_else(Instant::now));
        let quiet = since.is_some_and(|s| s.elapsed() >= SETTLED);
        if quiet != (generation % 2 == 1) {
            generation += 1;
            GENERATION.store(generation, Ordering::Relaxed);
            done.clear();
            if quiet && !std::mem::replace(&mut driver_kept, true) {
                keep_driver();
            }
        }
        let now: HashSet<i32> = threads().into_iter().collect();
        for &tid in now.intersection(&met) {
            if done.insert(tid) && !of_picture(tid) {
                server_core::set_thread_affinity(tid, cpus(cores, generation));
            }
        }
        done.retain(|tid| now.contains(tid));
        met = now;
        std::thread::sleep(SWEEP);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quiet_cpus_are_some_of_the_machines() {
        let all = [0, 1, 2, 3];
        assert_eq!(wanted("0,1", &all), Some(vec![0, 1]));
        assert_eq!(wanted("0-1", &all), Some(vec![0, 1]));
        for none in ["", "0", "0-3", "4", "x"] {
            let some = none == "0";
            assert_eq!(wanted(none, &all).is_some(), some, "{none:?}");
        }
        assert_eq!(wanted("0,1", &[0, 1]), None);
    }

    #[test]
    fn the_drivers_code_is_found() {
        let maps = "7f0d060000-7f0f5ad000 r-xp 00000000 00:10 1 /usr/lib/libmali-bifrost.so\n\
                    7f0f5bc000-7f0f769000 rw-p 0254c000 00:10 1 /usr/lib/libmali-bifrost.so\n\
                    557c981000-55860fc000 r-xp 00000000 b3:23 3 /roms/ports/horizon-official\n";
        assert_eq!(driver_code(maps), [(0x7f0d060000, 0x254d000)]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn children_of_a_raised_thread_start_plain() {
        let policy = |_: ()| {
            // SAFETY: reads the calling thread's own policy.
            unsafe { libc::sched_getscheduler(0) }
        };
        std::thread::spawn(move || {
            // A desktop may run a build as idle, which only the privileged can leave.
            if policy(()) != libc::SCHED_OTHER {
                println!("skipped: policy {}", policy(()));
                return;
            }
            assert!(own::children_start_plain());
            assert_eq!(policy(()), libc::SCHED_OTHER | libc::SCHED_RESET_ON_FORK);
            let nice = || {
                // SAFETY: reads the calling thread's own nice value.
                unsafe { libc::getpriority(libc::PRIO_PROCESS as _, 0) }
            };
            // SAFETY: sets the calling thread's own nice value. Only the privileged may raise it.
            let raised = unsafe { libc::setpriority(libc::PRIO_PROCESS as _, 0, -10) } == 0;
            let child = move || (policy(()), nice());
            let (child, its_nice) = std::thread::spawn(child).join().unwrap();
            assert_eq!(child, libc::SCHED_OTHER);
            assert!(!raised || (nice() == -10 && its_nice == 0), "{its_nice}");
            println!("raised: {raised}");
        })
        .join()
        .unwrap();
        let page = vec![1u8; 1 << 16];
        let from = (page.as_ptr() as usize).next_multiple_of(1 << 12);
        own::lock_as_used(from, 1 << 12).unwrap();
        assert!(own::lock_as_used(0, 1 << 12).is_err());
    }
}
