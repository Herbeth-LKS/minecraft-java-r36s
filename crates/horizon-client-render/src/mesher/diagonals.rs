//! The plants' quads of a mesh, apart by the way they face (`HORIZON_TERRAIN_DIAGONALS=1`).
//!
//! Grass, flowers and saplings are two crossed planes at 45 degrees with a quad for each side.
//! They face no axis, so `sides` keeps them in the bucket drawn from everywhere, though the solid
//! pipeline culls half of them: in a meadow, most of the vertices the GPU shades for nothing.
//! Here that bucket's cutout quads are put in order again: those facing no diagonal, then those
//! facing each of the four, the outermost planes first. From any eye the first quads of a diagonal
//! are the ones turned away, as with the axis buckets' `cuts`.

use super::{QuadLook, TerrainSource, TerrainVertex};

/// The directions (x, z) of the four diagonals, each beside its neighbours, so that the two or
/// three an eye sees are usually one run.
const WAYS: [[f32; 2]; 4] = [[1.0, 1.0], [1.0, -1.0], [-1.0, -1.0], [-1.0, 1.0]];
/// A diagonal is cut at each eighth of its quads, the last being all of them.
const CUTS: usize = 8;
/// As `sides::MARGIN`.
const MARGIN: f32 = 1.0 / 16.0;
/// Fewer quads than this stay as they were.
const WORTH: usize = 16;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Diagonals {
    /// Where the quads facing no diagonal end, then each diagonal's; all 0 without any.
    ends: [u32; 5],
    /// Per diagonal: the quads before the number all lie at or beyond the plane.
    cuts: [[(u32, f32); CUTS]; 4],
}

pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("HORIZON_TERRAIN_DIAGONALS").is_ok_and(|v| v == "1");
        if on {
            log::info!("Horizon renderer: plants leave out the sides turned away");
        }
        on
    })
}

/// The diagonal a quad faces and how far along it its plane lies (its nearest corner), if it is
/// flat, upright and at 45 degrees.
fn way(quad: &[TerrainVertex; 4]) -> Option<(usize, f32)> {
    let p = quad.map(|v| glam::Vec3::from(v.pos));
    let first = (p[1] - p[0]).cross(p[2] - p[0]);
    let second = (p[2] - p[0]).cross(p[3] - p[0]);
    if first.dot(second) <= 0.0 {
        return None;
    }
    let normal = (first + second).normalize_or_zero();
    // Off by this much, the plane is a centimetre out at the end of the farthest view.
    let way = (WAYS.iter()).position(|w| {
        (glam::vec3(w[0], 0.0, w[1]) * std::f32::consts::FRAC_1_SQRT_2 - normal)
            .abs()
            .max_element()
            < 2e-5
    })?;
    let along = p.map(|p| p.x * WAYS[way][0] + p.z * WAYS[way][1]);
    let near = along.into_iter().fold(f32::INFINITY, f32::min);
    let far = along.into_iter().fold(f32::NEG_INFINITY, f32::max);
    (far - near < 1e-3).then_some((way, near))
}

impl Diagonals {
    /// Puts the quads `start..end` in order, with what goes with each.
    pub fn sort(
        [start, end]: [usize; 2],
        solid: &mut [TerrainVertex],
        tints: &mut [u32],
        sources: &mut [TerrainSource],
        looks: &mut [QuadLook],
    ) -> Self {
        if end - start < WORTH {
            return Self::default();
        }
        let quads = solid.as_chunks_mut::<4>().0;
        let count = quads.len();
        // The way, -1 for none; the plane; the quad.
        let mut order: Vec<(i8, f32, u32)> = (start..end)
            .map(|i| match way(&quads[i]) {
                Some((way, plane)) => (way as i8, plane, i as u32),
                None => (-1, 0.0, i as u32),
            })
            .collect();
        if order.iter().filter(|o| o.0 >= 0).count() < WORTH {
            return Self::default();
        }
        // Stable: quads in one plane keep the order they are drawn over each other in.
        order.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.total_cmp(&a.1)));
        fn arrange<T: Copy>(all: &mut [T], start: usize, order: &[(i8, f32, u32)]) {
            let moved: Vec<T> = order.iter().map(|o| all[o.2 as usize]).collect();
            all[start..start + moved.len()].copy_from_slice(&moved);
        }
        arrange(quads, start, &order);
        if tints.len() == count {
            arrange(tints, start, &order);
        }
        if sources.len() == count {
            arrange(sources, start, &order);
        }
        if looks.len() == count {
            arrange(looks, start, &order);
        }
        let mut out = Self::default();
        let mut at = order.partition_point(|o| o.0 < 0);
        out.ends[0] = (start + at) as u32;
        for way in 0..4 {
            let to = order.partition_point(|o| o.0 <= way as i8);
            for (i, cut) in out.cuts[way].iter_mut().enumerate() {
                let skipped = (to - at) * (i + 1) / CUTS;
                if skipped > 0 {
                    *cut = (skipped as u32, order[at + skipped - 1].1);
                }
            }
            at = to;
            out.ends[way + 1] = (start + to) as u32;
        }
        out
    }

    pub fn any(&self) -> bool {
        self.ends[4] > 0
    }

    /// Calls `seen(first, end)` for the stretches of the quads from `start` on an eye at `eye` may
    /// see the front of, in order.
    pub fn visible(&self, start: u32, eye: [f32; 3], mut seen: impl FnMut(u32, u32)) {
        seen(start, self.ends[0]);
        for (way, [x, z]) in WAYS.iter().enumerate() {
            let along = eye[0] * x + eye[2] * z;
            let away = (self.cuts[way].iter().rev())
                .find(|c| c.0 > 0 && along <= c.1 - MARGIN)
                .map_or(0, |c| c.0);
            seen(self.ends[way] + away, self.ends[way + 1]);
        }
    }
}
