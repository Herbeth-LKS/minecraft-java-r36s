//! Music and records decoded while they play (`HORIZON_SOUND_PIECES=1`, the R36H port), a second
//! at a time with a few waiting, instead of whole before they start: a track is 30 to
//! 150 MB of samples, and on a console short of memory making room for them stalls the picture.
//!
//! A piece begins with the last [`OVERLAP`] frames of the one before, more than the mixer takes at
//! once. So it moves on to the next between two blocks, at the same place of the music, and
//! every block is mixed from one piece as from a whole sound.
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TryRecvError, sync_channel};

/// The frames two pieces share: a mixed block (1024 frames) at four times the speed.
pub(super) const OVERLAP: usize = 4096;
/// Pieces waiting behind the one that plays.
const WAITING: usize = 4;

type Piece = Arc<Vec<f32>>;

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("HORIZON_SOUND_PIECES").is_ok_and(|v| v == "1"))
}

/// The mixer's end: the pieces after the one that plays.
pub(super) struct Pieces {
    next: Receiver<Piece>,
    /// Those played, for the decoder to fill again: the mixer's thread seldom frees one.
    spent: SyncSender<Piece>,
    /// The frames from the start of a piece to the start of the next.
    hop: usize,
    late: Arc<AtomicUsize>,
}

/// The decoder's end.
pub(super) struct Feed {
    next: SyncSender<Piece>,
    spent: Receiver<Piece>,
    late: Arc<AtomicUsize>,
}

pub(super) fn channel(hop: usize) -> (Feed, Pieces) {
    let (next, taken) = sync_channel(WAITING);
    let (played, spent) = sync_channel(WAITING);
    let late = Arc::new(AtomicUsize::new(0));
    let feed = Feed {
        next,
        spent,
        late: late.clone(),
    };
    let pieces = Pieces {
        next: taken,
        spent: played,
        hop,
        late,
    };
    (feed, pieces)
}

impl Pieces {
    /// Before a block that takes `needed` frames: moves on to the next piece if this one ends in
    /// it. False if that one is not ready: the music waits.
    pub(super) fn advance(
        &self,
        samples: &mut Piece,
        channels: usize,
        position: &mut f64,
        needed: f64,
    ) -> bool {
        while *position + needed + 1.0 >= (samples.len() / channels.max(1)) as f64 {
            match self.next.try_recv() {
                Ok(next) => {
                    let _ = self.spent.try_send(std::mem::replace(samples, next));
                    *position = (*position - self.hop as f64).max(0.0);
                }
                Err(TryRecvError::Empty) => {
                    self.late.fetch_add(1, Ordering::Relaxed);
                    return false;
                }
                // This is the last one.
                Err(TryRecvError::Disconnected) => break,
            }
        }
        true
    }
}

impl Feed {
    /// Hands on the next piece, waiting until there is room; false once nobody listens.
    pub(super) fn send(&self, samples: &[f32]) -> bool {
        // A sound that fades out may still hold a spent one.
        let mut piece = self.spent.try_recv().unwrap_or_default();
        match Arc::get_mut(&mut piece) {
            Some(old) => {
                old.clear();
                old.reserve_exact(samples.len());
                old.extend_from_slice(samples);
            }
            None => piece = Arc::new(samples.to_vec()),
        }
        self.next.send(piece).is_ok()
    }

    /// How many blocks found the next piece not ready.
    pub(super) fn late(&self) -> usize {
        self.late.load(Ordering::Relaxed)
    }
}
