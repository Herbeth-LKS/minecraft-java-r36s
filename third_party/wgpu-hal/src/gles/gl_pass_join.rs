//! Consecutive passes on the screen's image drawn as one (`WGPU_GLES_JOIN_PASSES=1`, off by
//! default).
//!
//! The world's picture, the hand, the screen effects and the HUD are a pass each onto the same
//! image, loading what the one before stored. A tiled GPU like the Mali-G31 writes the whole
//! image to memory at the end of a pass and reads it back at the start of the next. Where the
//! next pass goes on with the same colour attachment, the framebuffer is left as it is, so the
//! driver keeps the tiles until the last of them.
//!
//! A depth buffer only a later pass uses is attached from the start of the first, cleared there
//! instead of where that pass begins (nothing before it writes depth), and its contents are
//! dropped at the end of the last pass rather than in between.
//!
//! Only passes onto one renderbuffer (a screen image: nothing can sample it) with no copy,
//! dispatch, query or resolve among them are joined.

use alloc::vec::Vec;

/// What a command is to this module.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Step {
    /// A pass begins.
    Begin,
    /// Its colour attachment in slot 0, a renderbuffer, by name.
    Color(u32),
    /// Its depth attachment: what it is, by name, level and layer.
    Depth([u32; 4]),
    Buffers(u8),
    ClearColor,
    ClearDepth(f32),
    Draw,
    /// At a pass's end: the depth buffer's contents are dropped.
    DropDepth,
    TimeBegin,
    TimeEnd,
    /// Passes on either side stay apart; within a pass, it joins none.
    Apart,
    Other,
}

/// What to do at a command instead of, or besides, running it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Act {
    Skip,
    /// A pass's beginning: the framebuffer stays; only the state starts over.
    GoOn,
    /// After it, attach the depth buffer the command at this place attaches.
    Attach(usize),
    /// After it, clear the depth buffer.
    Clear(f32),
    /// After it, drop the depth buffer's contents.
    Drop,
}

/// The acts, in command order, and the stretches of commands that share a framebuffer.
#[derive(Debug, Default, PartialEq)]
pub(super) struct Plan {
    pub acts: Vec<(usize, Act)>,
    pub joined: Vec<core::ops::Range<usize>>,
}

impl Plan {
    /// Whether the framebuffer must stay bound before command `at`.
    pub fn inside(&self, at: usize) -> bool {
        self.joined.iter().any(|r| r.start < at && at < r.end)
    }
}

/// `WGPU_GLES_JOIN_PASSES=1`.
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("WGPU_GLES_JOIN_PASSES").is_ok_and(|v| v == "1");
        if on {
            log::info!("GL: consecutive passes on the screen's image drawn as one");
        }
        on
    })
}

/// A pass, by the places of its commands.
#[derive(Clone, Default)]
struct Pass {
    begin: usize,
    color: Option<(usize, u32)>,
    depth: Option<(usize, [u32; 4])>,
    buffers: Option<(usize, u8)>,
    clears_color: Option<usize>,
    clears_depth: Option<(usize, f32)>,
    drops_depth: Option<usize>,
    time: (Option<usize>, Option<usize>),
    last_draw: usize,
    apart: bool,
}

/// Which of the submission's passes go on with the framebuffer of the one before.
pub(super) fn plan(steps: impl Iterator<Item = Step>) -> Plan {
    let mut passes: Vec<Pass> = Vec::new();
    let mut time_begin = None;
    for (i, step) in steps.enumerate() {
        match step {
            Step::Begin => passes.push(Pass {
                begin: i,
                last_draw: i,
                time: (time_begin.take(), None),
                ..Default::default()
            }),
            Step::TimeBegin => time_begin = Some(i),
            Step::Other => {}
            _ => {
                let Some(pass) = passes.last_mut() else {
                    continue;
                };
                match step {
                    Step::Color(name) if pass.color.is_none() => pass.color = Some((i, name)),
                    Step::Depth(key) if pass.depth.is_none() => pass.depth = Some((i, key)),
                    Step::Buffers(n) => pass.buffers = Some((i, n)),
                    Step::ClearColor => pass.clears_color = Some(i),
                    Step::ClearDepth(to) => pass.clears_depth = Some((i, to)),
                    Step::Draw => pass.last_draw = i,
                    Step::DropDepth => pass.drops_depth = Some(i),
                    Step::TimeEnd => pass.time.1 = Some(i),
                    _ => pass.apart = true,
                }
            }
        }
    }
    let mut plan = Plan::default();
    let mut first = 0;
    while first < passes.len() {
        let mut end = first + 1;
        let mut depth = passes[first].depth.map(|d| d.1);
        while end < passes.len() && goes_on(&passes[end - 1], &passes[end], &mut depth) {
            end += 1;
        }
        if end > first + 1 {
            join(&passes[first..end], &mut plan);
        }
        first = end;
    }
    plan.acts.sort_by_key(|a| a.0);
    plan
}

/// Whether `next` can go on in the framebuffer of `last`, whose group has this `depth` so far.
fn goes_on(last: &Pass, next: &Pass, depth: &mut Option<[u32; 4]>) -> bool {
    let (Some((_, color)), Some((_, next_color))) = (last.color, next.color) else {
        return false;
    };
    if color != next_color
        || last.apart
        || next.clears_color.is_some()
        || last.buffers.map(|b| b.1) != Some(1)
        || next.buffers.map(|b| b.1) != Some(1)
    {
        return false;
    }
    match (*depth, next.depth) {
        (_, None) => true,
        // Loading an earlier pass's depth isn't what a joined pass would see before its first
        // clear, so the first use of it must clear.
        (None, Some((_, key))) => {
            *depth = Some(key);
            next.clears_depth.is_some()
        }
        (Some(had), Some((_, key))) => had == key,
    }
}

fn join(passes: &[Pass], plan: &mut Plan) {
    let acts = &mut plan.acts;
    let (first, last) = (&passes[0], &passes[passes.len() - 1]);
    let mut attached = first.depth.is_some();
    for (n, pass) in passes.iter().enumerate() {
        if n > 0 {
            acts.push((pass.begin, Act::GoOn));
            acts.extend(pass.time.0.map(|i| (i, Act::Skip)));
            acts.extend(pass.color.map(|c| (c.0, Act::Skip)));
            acts.extend(pass.buffers.map(|b| (b.0, Act::Skip)));
            if let Some((at, _)) = pass.depth {
                acts.push((at, Act::Skip));
                if !attached {
                    attached = true;
                    let (color, buffers) = (first.color.unwrap().0, first.buffers.unwrap().0);
                    acts.push((color, Act::Attach(at)));
                    if let Some((clear, to)) = pass.clears_depth {
                        acts.push((first.clears_color.unwrap_or(buffers), Act::Clear(to)));
                        acts.push((clear, Act::Skip));
                    }
                }
            }
        }
        if n + 1 < passes.len() {
            acts.extend(pass.time.1.map(|i| (i, Act::Skip)));
            acts.extend(pass.drops_depth.map(|i| (i, Act::Skip)));
        }
    }
    // The last pass to use the depth buffer says whether its contents matter after.
    let user = passes.iter().rposition(|p| p.depth.is_some());
    if user.is_some_and(|u| u + 1 < passes.len() && passes[u].drops_depth.is_some()) {
        acts.push((last.last_draw, Act::Drop));
    }
    plan.joined.push(first.begin..last.last_draw.max(last.begin) + 1);
}

#[cfg(test)]
mod tests {
    use super::{Act, Plan, Step, plan};
    use Step::*;

    const D: [u32; 4] = [0, 9, 0, 0];

    fn run(steps: &[Step]) -> Plan {
        plan(steps.iter().copied())
    }

    /// The world's picture, the hand with depth, the HUD: one framebuffer, its depth attached
    /// and cleared at the start and dropped at the end.
    #[test]
    fn a_frame_joins() {
        #[rustfmt::skip]
        let steps = [
            TimeBegin, Begin, Color(5), Buffers(1), ClearColor, Draw, TimeEnd,       // 0..7
            TimeBegin, Begin, Color(5), Depth(D), Buffers(1), ClearDepth(0.0), Draw, // 7..14
            DropDepth, TimeEnd,                                                      // 14..16
            TimeBegin, Begin, Color(5), Buffers(1), Draw, Other, TimeEnd,            // 16..23
        ];
        let p = run(&steps);
        assert_eq!(p.joined, [1..21]);
        let has = |a| assert!(p.acts.contains(&a), "{a:?} in {:?}", p.acts);
        for skipped in [6, 7, 9, 10, 11, 12, 14, 15, 16, 18, 19] {
            has((skipped, Act::Skip));
        }
        has((8, Act::GoOn));
        has((17, Act::GoOn));
        has((2, Act::Attach(10)));
        has((4, Act::Clear(0.0)));
        has((20, Act::Drop));
        assert_eq!(p.acts.len(), 16);
        assert!(p.acts.windows(2).all(|w| w[0].0 <= w[1].0));
        assert!(p.inside(7) && p.inside(20) && !p.inside(1) && !p.inside(21));
    }

    /// Passes that must stay apart: another image, a clear, a copy between, no clear of a depth
    /// buffer that is new to the group, two depth buffers.
    #[test]
    fn others_stay_apart() {
        let first = [Begin, Color(5), Buffers(1), Draw];
        for next in [
            &[Begin, Color(6), Buffers(1), Draw][..],
            &[Begin, Color(5), Buffers(1), ClearColor, Draw],
            &[Apart, Begin, Color(5), Buffers(1), Draw],
            &[Begin, Color(5), Depth(D), Buffers(1), Draw],
            &[Begin, Apart, Buffers(1), Draw],
        ] {
            let steps: Vec<Step> = first.iter().chain(next).copied().collect();
            assert_eq!(run(&steps), Plan::default(), "{next:?}");
        }
        let other = [0, 8, 0, 0];
        let with = |d| [Begin, Color(5), Depth(d), Buffers(1), ClearDepth(0.0), Draw];
        let steps: Vec<Step> = with(D).into_iter().chain(with(other)).collect();
        assert_eq!(run(&steps), Plan::default());
        // The same one again: its second clear stays.
        let steps: Vec<Step> = with(D).into_iter().chain(with(D)).collect();
        assert!(!run(&steps).acts.contains(&(10, Act::Skip)));
        assert_eq!(run(&steps).joined, [0..12]);
    }
}
