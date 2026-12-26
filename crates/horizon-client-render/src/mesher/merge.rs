//! Merging a section's whole-block solid faces into larger quads (`HORIZON_TERRAIN_MERGE=1`).
//!
//! A run of faces that look the same (one sprite, colour, light and tint on every corner, the
//! same UV orientation) and lie side by side on one plane becomes one quad, its UVs counting
//! blocks from the corner: the terrain shaders take the sprite again per block (`tile_uv`), as
//! the separate faces did. The picture is the same; the GPU walks fewer vertices, the cost the
//! Mali-G31 pays most for on the R36H (memory traffic per vertex, not pixels).
//!
//! UVs past one block don't fit `UV_STEPS` fixed point, so a merged quad writes them as whole
//! blocks above it: `1` is `UV_STEPS` as before, `n >= 2` is `UV_STEPS - 1 + n` (`merged_uv`),
//! and `terrain.wgsl`'s `terrain_uv` reads them back. No other face has a UV past 1 (the
//! shaders would wrap it already).
//!
//! Faces a block high but narrower or off the grid (a bamboo stalk's sides, its leaves) merge
//! upwards only, into strips (`Strip`).
//!
//! Faces sharing their place on a plane with another turned the same way (a grass block's side
//! and its overlay) stay as they are: drawn over one another, merged pieces of the two would
//! round depth apart. The two sides of one plane (vines) never draw together and don't count.

use std::sync::OnceLock;

use super::{TerrainVertex, UV_STEPS};

/// Whether section meshes merge their faces (`HORIZON_TERRAIN_MERGE=1`).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("HORIZON_TERRAIN_MERGE").is_ok_and(|v| v == "1");
        if on {
            log::info!("Horizon mesher: whole-block faces merged into larger quads");
        }
        on
    })
}

/// Whether faces that aren't whole blocks merge upwards too, with stalks of one look all the way
/// up and no caps inside, and whether a plane's two sides merge apart (`HORIZON_TERRAIN_STRIPS=1`,
/// with `HORIZON_TERRAIN_MERGE=1`).
pub fn strips() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = enabled() && std::env::var("HORIZON_TERRAIN_STRIPS").is_ok_and(|v| v == "1");
        if on {
            log::info!("Horizon mesher: narrow faces merged upwards into strips");
        }
        on
    })
}

const ONE: u16 = UV_STEPS as u16;

/// The most blocks a merged quad spans each way. The fog and the fade in are worked out at a
/// quad's corners and interpolated between: over 8 blocks they stay within a step or two of a
/// face per block, while a flat run still draws with 1/64 of the vertices.
pub const MOST: u8 = 8;

/// A UV of `n` blocks as a merged quad writes it.
pub fn merged_uv(n: u32) -> u16 {
    match n {
        0 => 0,
        1 => ONE,
        n => (u32::from(ONE) - 1 + n).min(u32::from(u16::MAX)) as u16,
    }
}

/// A number equal keys share, to bring them together without comparing them field by field.
/// Two keys may share one too: what they group is compared in full.
fn mixed(parts: [u64; 4]) -> u64 {
    parts.into_iter().fold(0, |h: u64, part| {
        ((h ^ part).wrapping_mul(0x9e37_79b9_7f4a_7c15)).rotate_left(29)
    })
}

/// What faces must share to merge, and the shape of each: the plane, the look, and which
/// corner of the block's face each vertex is at, with its UV there.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Key {
    axis: u8,
    /// Whether it faces the axis's positive way.
    positive: bool,
    plane: u32,
    layer: u16,
    color: u32,
    light: u16,
    tint: u32,
    /// Bits `2k` and `2k + 1`: vertex `k`'s corner along the plane's first and second axes.
    corners: u8,
    /// Bits `2k` and `2k + 1`: vertex `k`'s UV, 0 or one sprite, in u and v.
    uvs: u8,
}

impl Key {
    fn mixed(&self) -> u64 {
        mixed([
            u64::from(self.plane) << 32 | u64::from(self.color),
            u64::from(self.tint) << 32 | u64::from(self.layer) << 16 | u64::from(self.light),
            u64::from(self.corners) << 8 | u64::from(self.uvs),
            u64::from(self.axis) << 1 | u64::from(self.positive),
        ])
    }
}

/// A face that may merge: its key and the block it covers on its plane.
struct Face {
    key: Key,
    a: u8,
    b: u8,
}

/// The plane axes after `axis`.
fn plane_axes(axis: usize) -> (usize, usize) {
    ((axis + 1) % 3, (axis + 2) % 3)
}

/// A plane across an axis, the way a quad on it faces, and a block's place on it, in one number
/// that sorts fast. Blocks 128 apart look the same, which only keeps such faces from merging.
type Place = u64;

/// Where `q` lies, if on a plane across an axis: the block its least corner is in.
fn cell(q: &[TerrainVertex], sided: bool) -> Option<Place> {
    let v0 = q[0];
    let axis = (0..3).find(|&i| q.iter().all(|v| v.pos[i] == v0.pos[i]))?;
    let (ia, ib) = plane_axes(axis);
    let min = |i: usize| q.iter().map(|v| v.pos[i]).fold(f32::INFINITY, f32::min);
    let block = |i: usize| (min(i).floor() as i32 & 127) as u64;
    Some(
        u64::from(v0.pos[axis].to_bits()) << 17
            | (axis as u64) << 15
            | u64::from(sided && positive(q, axis)) << 14
            | block(ia) << 7
            | block(ib),
    )
}

/// Whether `q`, on a plane across `axis`, winds counter-clockwise seen from its positive side.
fn positive(q: &[TerrainVertex], axis: usize) -> bool {
    let (ia, ib) = plane_axes(axis);
    let d = |k: usize, i: usize| q[k].pos[i] - q[0].pos[i];
    d(1, ia) * d(2, ib) - d(1, ib) * d(2, ia) > 0.0
}

/// Where `q` lies, if on a plane across an axis with a corner on the block grid: the axis,
/// the plane, and that corner (its least along the plane's two axes).
fn place(q: &[TerrainVertex]) -> Option<(u8, u32, u8, u8)> {
    let v0 = q[0];
    let axis = (0..3).find(|&i| q.iter().all(|v| v.pos[i] == v0.pos[i]))?;
    let (ia, ib) = plane_axes(axis);
    let min = |i: usize| q.iter().map(|v| v.pos[i]).fold(f32::INFINITY, f32::min);
    let (a0, b0) = (min(ia), min(ib));
    let on_grid = |c: f32| c.fract() == 0.0 && (0.0..16.0).contains(&c);
    (on_grid(a0) && on_grid(b0)).then_some((axis as u8, v0.pos[axis].to_bits(), a0 as u8, b0 as u8))
}

/// `q` as a face that may merge: a whole block's face, flat-lit, its UVs the whole sprite.
fn face(q: &[TerrainVertex], tint: u32) -> Option<Face> {
    let v0 = q[0];
    if q.iter().any(|v| v.layer != v0.layer || v.color != v0.color || v.light != v0.light) {
        return None;
    }
    let (axis, plane, a, b) = place(q)?;
    let axis = usize::from(axis);
    let (ia, ib) = plane_axes(axis);
    let (a0, b0) = (f32::from(a), f32::from(b));
    let (mut corners, mut uvs, mut seen) = (0u8, 0u8, 0u8);
    for (k, v) in q.iter().enumerate() {
        let da = v.pos[ia] - a0;
        let db = v.pos[ib] - b0;
        if !(da == 0.0 || da == 1.0) || !(db == 0.0 || db == 1.0) {
            return None;
        }
        let corner = u8::from(da == 1.0) | u8::from(db == 1.0) << 1;
        seen |= 1 << corner;
        corners |= corner << (2 * k);
        let bit = |uv: u16| match uv {
            0 => Some(0u8),
            ONE => Some(1),
            _ => None,
        };
        uvs |= (bit(v.uv[0])? | bit(v.uv[1])? << 1) << (2 * k);
    }
    if seen != 0b1111 {
        return None;
    }
    // Each UV must follow one plane axis (either way), the two UVs different ones: the
    // sprite laid once over the block, turned or mirrored.
    let follows = |uv: u8| {
        let value = |k: usize| uvs >> (2 * k + usize::from(uv)) & 1;
        let corner = |k: usize| corners >> (2 * k) & 3;
        (0..2).find(|&axis| {
            let along = |k: usize| corner(k) >> axis & 1;
            (0..4).all(|k| value(k) == along(k)) || (0..4).all(|k| value(k) != along(k))
        })
    };
    let (u, v) = (follows(0)?, follows(1)?);
    if u == v {
        return None;
    }
    Some(Face {
        key: Key {
            axis: axis as u8,
            positive: positive(q, axis),
            plane,
            layer: v0.layer,
            color: v0.color,
            light: v0.light,
            tint,
            corners,
            uvs,
        },
        a,
        b,
    })
}

/// The quad covering `w` by `h` blocks from `(a, b)` on `key`'s plane.
fn quad(key: &Key, a: u8, b: u8, w: u8, h: u8) -> [TerrainVertex; 4] {
    let axis = usize::from(key.axis);
    let (ia, ib) = plane_axes(axis);
    let plane = f32::from_bits(key.plane);
    // The UV along the axis it follows counts that axis's blocks.
    let corner = |k: usize| key.corners >> (2 * k) & 3;
    let extent = |uv: usize| {
        let value = |k: usize| key.uvs >> (2 * k + uv) & 1;
        let follows_a = (0..4).all(|k| value(k) == corner(k) & 1)
            || (0..4).all(|k| value(k) != corner(k) & 1);
        u32::from(if follows_a { w } else { h })
    };
    let (eu, ev) = (extent(0), extent(1));
    std::array::from_fn(|k| {
        let c = corner(k);
        let mut pos = [0.0; 3];
        pos[axis] = plane;
        pos[ia] = f32::from(a + (c & 1) * w);
        pos[ib] = f32::from(b + (c >> 1) * h);
        let uv = |i: usize, extent: u32| merged_uv(u32::from(key.uvs >> (2 * k + i) & 1) * extent);
        TerrainVertex {
            pos,
            uv: [uv(0, eu), uv(1, ev)],
            layer: key.layer,
            light: key.light,
            color: key.color,
        }
    })
}

/// What faces one block high share to merge upwards, whatever their width: the look, the plane,
/// where they lie across it, and each corner's place and UV.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Strip {
    axis: u8,
    positive: bool,
    plane: u32,
    /// Each vertex along the plane's other horizontal axis.
    across: [u32; 4],
    layer: u16,
    color: u32,
    light: u16,
    tint: u32,
    u: [u16; 4],
    /// Bit `k`: vertex `k` is at the top; bit `4 + k`: its V is a whole sprite, not 0.
    tops: u8,
}

impl Strip {
    fn mixed(&self) -> u64 {
        let [a, b, c, d] = self.across.map(u64::from);
        let [e, f, g, h] = self.u.map(u64::from);
        let look = u64::from(self.tint) << 32 | u64::from(self.layer) << 16 | u64::from(self.light);
        let place = mixed([a << 32 | b, c << 32 | d, e << 48 | f << 32 | g << 16 | h, look]);
        let sides = u64::from(self.axis) << 9
            | u64::from(self.positive) << 8
            | u64::from(self.tops);
        mixed([place, u64::from(self.plane) << 32 | u64::from(self.color), sides, 0])
    }
}

/// `q` as a face that may merge upwards, and the block it starts at.
fn strip(q: &[TerrainVertex], tint: u32) -> Option<(Strip, u8)> {
    let v0 = q[0];
    if q.iter().any(|v| v.layer != v0.layer || v.color != v0.color || v.light != v0.light) {
        return None;
    }
    let axis = [0, 2].into_iter().find(|&i| q.iter().all(|v| v.pos[i] == v0.pos[i]))?;
    let bottom = q.iter().map(|v| v.pos[1]).fold(f32::INFINITY, f32::min);
    if bottom.fract() != 0.0 || !(0.0..16.0).contains(&bottom) {
        return None;
    }
    let mut tops = 0u8;
    for (k, v) in q.iter().enumerate() {
        let (top, whole) = (v.pos[1] == bottom + 1.0, v.uv[1] == ONE);
        if !(top || v.pos[1] == bottom) || !(whole || v.uv[1] == 0) || v.uv[0] > ONE {
            return None;
        }
        tops |= u8::from(top) << k | u8::from(whole) << (4 + k);
    }
    // A rectangle whose V runs once over its height, either way up.
    let (high, whole) = (tops & 15, tops >> 4);
    if high.count_ones() != 2 || !(whole == high || whole == !high & 15) {
        return None;
    }
    let side = |bits: u8| {
        let mut at = (0..4).filter(|k| bits >> k & 1 == 1).map(|k| q[k].pos[2 - axis]);
        let (a, b) = (at.next()?, at.next()?);
        Some((a.min(b), a.max(b)))
    };
    if side(high)? != side(!high & 15)? {
        return None;
    }
    let key = Strip {
        axis: axis as u8,
        positive: positive(q, axis),
        plane: v0.pos[axis].to_bits(),
        across: std::array::from_fn(|k| q[k].pos[2 - axis].to_bits()),
        layer: v0.layer,
        color: v0.color,
        light: v0.light,
        tint,
        u: std::array::from_fn(|k| q[k].uv[0]),
        tops,
    };
    Some((key, bottom as u8))
}

/// `key`'s face from block `y` over `h` blocks.
fn strip_quad(key: &Strip, y: u8, h: u8) -> [TerrainVertex; 4] {
    let axis = usize::from(key.axis);
    std::array::from_fn(|k| {
        let mut pos = [0.0; 3];
        pos[axis] = f32::from_bits(key.plane);
        pos[2 - axis] = f32::from_bits(key.across[k]);
        pos[1] = f32::from(y + (key.tops >> k & 1) * h);
        TerrainVertex {
            pos,
            uv: [key.u[k], merged_uv(u32::from(key.tops >> (4 + k) & 1) * u32::from(h))],
            layer: key.layer,
            light: key.light,
            color: key.color,
        }
    })
}

/// Merges `solid`'s faces that can (see the module), keeping `tints` (one per quad, or empty)
/// in step; `strips_too`, as `strips` says. The faces that stay keep their order; merged ones follow.
pub fn merge_solid(solid: &mut Vec<TerrainVertex>, tints: &mut Vec<u32>, strips_too: bool) {
    let quads = solid.len() / 4;
    if quads < 2 {
        return;
    }
    if !tints.is_empty() {
        tints.resize(quads, super::packed::UNKNOWN_TINT);
    }
    let tinted = tints.len() == quads;
    let tint_of = |i: usize| if tinted { tints[i] } else { 0 };
    let mut faces: Vec<(Face, usize)> = Vec::new();
    let mut strips: Vec<(Strip, u8, usize)> = Vec::new();
    for (i, q) in solid.chunks_exact(4).enumerate() {
        if let Some(f) = face(q, tint_of(i)) {
            faces.push((f, i));
        } else if strips_too
            && let Some((key, y)) = strip(q, tint_of(i))
        {
            strips.push((key, y, i));
        }
    }
    if faces.len() < 2 && strips.len() < 2 {
        return;
    }
    // Faces sharing a block's place on a plane with another quad turned the same way (whatever
    // its look) stay.
    let mut places: Vec<(Place, u32)> = solid
        .chunks_exact(4)
        .enumerate()
        .filter_map(|(i, q)| Some((cell(q, strips_too)?, i as u32)))
        .collect();
    places.sort_unstable();
    let mut shared = vec![false; quads];
    for pair in places.windows(2).filter(|p| p[0].0 == p[1].0) {
        shared[pair[0].1 as usize] = true;
        shared[pair[1].1 as usize] = true;
    }
    // Together by key, the keys in any order (the sides are sorted after).
    let mut order: Vec<(u64, u32)> = faces
        .iter()
        .enumerate()
        .filter(|(_, (_, i))| !shared[*i])
        .map(|(n, (f, _))| (f.key.mixed(), n as u32))
        .collect();
    order.sort_unstable();
    let faces: Vec<&(Face, usize)> = order.iter().map(|&(_, n)| &faces[n as usize]).collect();
    let mut order: Vec<(u64, u8, u32)> = strips
        .iter()
        .enumerate()
        .filter(|(_, (_, _, i))| !shared[*i])
        .map(|(n, (key, y, _))| (key.mixed(), *y, n as u32))
        .collect();
    order.sort_unstable();
    let strips: Vec<&(Strip, u8, usize)> = order.iter().map(|&(_, _, n)| &strips[n as usize]).collect();
    let mut merged: Vec<[TerrainVertex; 4]> = Vec::new();
    let mut merged_tints: Vec<u32> = Vec::new();
    let mut gone = vec![false; quads];
    let mut start = 0;
    while start < faces.len() {
        let key = faces[start].0.key;
        let end = start + faces[start..].iter().take_while(|&&&(ref f, _)| f.key == key).count();
        if end - start >= 2 {
            let mut rows = [0u16; 16];
            for (f, i) in faces[start..end].iter().copied() {
                rows[usize::from(f.b)] |= 1 << f.a;
                gone[*i] = true;
            }
            for b in 0..16u8 {
                while rows[usize::from(b)] != 0 {
                    let row = rows[usize::from(b)];
                    let a = row.trailing_zeros() as u8;
                    let w = ((row >> a).trailing_ones() as u8).min(MOST);
                    let span = (((1u32 << w) - 1) << a) as u16;
                    let mut h = 1u8;
                    while h < MOST && b + h < 16 && rows[usize::from(b + h)] & span == span {
                        h += 1;
                    }
                    for r in b..b + h {
                        rows[usize::from(r)] &= !span;
                    }
                    merged.push(quad(&key, a, b, w, h));
                    merged_tints.push(key.tint);
                }
            }
        }
        start = end;
    }
    let mut start = 0;
    while start < strips.len() {
        let &(key, y, _) = strips[start];
        let run = strips[start..]
            .iter()
            .zip(0..MOST)
            .take_while(|&(&&(ref k, at, _), n)| *k == key && at == y + n)
            .count();
        if run >= 2 {
            for &&(_, _, i) in &strips[start..start + run] {
                gone[i] = true;
            }
            merged.push(strip_quad(&key, y, run as u8));
            merged_tints.push(key.tint);
        }
        start += run;
    }
    if merged.is_empty() {
        return;
    }
    let mut at = 0;
    let mut tint_at = 0;
    for i in 0..quads {
        if !gone[i] {
            solid.copy_within(i * 4..i * 4 + 4, at * 4);
            if tinted {
                tints[tint_at] = tints[i];
                tint_at += 1;
            }
            at += 1;
        }
    }
    solid.truncate(at * 4);
    solid.extend(merged.into_iter().flatten());
    if tinted {
        tints.truncate(tint_at);
        tints.extend(merged_tints);
    }
}
