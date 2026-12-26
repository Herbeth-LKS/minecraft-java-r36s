use super::TerrainVertex;
use super::merge::merge_solid;

const ONE: f32 = 32768.0;

/// A whole block's face on the plane across `axis` at `plane`, at `(a, b)` of the plane's
/// two other axes (`axis + 1`, `axis + 2`), facing up the axis or down it, its sprite turned
/// a quarter `turn` times (and mirrored when `mirror`).
#[allow(clippy::too_many_arguments)]
fn face(
    out: &mut Vec<TerrainVertex>,
    axis: usize,
    plane: f32,
    (a, b): (u8, u8),
    up: bool,
    (turn, mirror): (u8, bool),
    layer: u16,
    (color, light): (u32, u16),
) {
    let mut corners = [(0u8, 0u8), (1, 0), (1, 1), (0, 1)];
    if !up {
        corners.reverse();
    }
    for (da, db) in corners {
        let mut uv = (da, db);
        for _ in 0..turn {
            uv = (uv.1, 1 - uv.0);
        }
        if mirror {
            uv.0 = 1 - uv.0;
        }
        let mut pos = [0.0; 3];
        pos[axis] = plane;
        pos[(axis + 1) % 3] = f32::from(a + da);
        pos[(axis + 2) % 3] = f32::from(b + db);
        out.push(TerrainVertex {
            pos,
            uv: [u16::from(uv.0) * 32768, u16::from(uv.1) * 32768],
            layer,
            light,
            color,
        });
    }
}

/// `p`, a UV as the shaders read it back (`terrain_uv`) and take it per block (`tile_uv`).
fn sampled(p: f32) -> f32 {
    p - (p.ceil() - 1.0).max(0.0)
}
fn read(p: u16) -> f32 {
    if f32::from(p) <= ONE { f32::from(p) / ONE } else { f32::from(p) - 32767.0 }
}

/// What `quads` show at `pos` on `axis`'s plane: the facing, the look and the UV there, of
/// each quad covering it.
fn at(quads: &[TerrainVertex], axis: usize, pos: [f32; 3]) -> Vec<(bool, u16, u32, u16, [f32; 2])> {
    let (ia, ib) = ((axis + 1) % 3, (axis + 2) % 3);
    let mut out = Vec::new();
    for q in quads.chunks_exact(4) {
        if q.iter().any(|v| v.pos[axis] != pos[axis]) {
            continue;
        }
        let lo = |i: usize| q.iter().map(|v| v.pos[i]).fold(f32::INFINITY, f32::min);
        let hi = |i: usize| q.iter().map(|v| v.pos[i]).fold(f32::NEG_INFINITY, f32::max);
        let (a0, a1, b0, b1) = (lo(ia), hi(ia), lo(ib), hi(ib));
        if pos[ia] < a0 || pos[ia] > a1 || pos[ib] < b0 || pos[ib] > b1 {
            continue;
        }
        let corner = |a: f32, b: f32| q.iter().find(|v| v.pos[ia] == a && v.pos[ib] == b).unwrap();
        let (s, t) = ((pos[ia] - a0) / (a1 - a0), (pos[ib] - b0) / (b1 - b0));
        let uv = |k: usize| {
            let c = |a, b| read(corner(a, b).uv[k]);
            c(a0, b0) + (c(a1, b0) - c(a0, b0)) * s + (c(a0, b1) - c(a0, b0)) * t
        };
        // Facing: the winding's turn seen down the axis.
        let d = |i: usize, j: usize| q[i].pos[j] - q[0].pos[j];
        let turn = d(1, ia) * d(2, ib) - d(1, ib) * d(2, ia);
        out.push((turn > 0.0, q[0].layer, q[0].color, q[0].light, [sampled(uv(0)), sampled(uv(1))]));
    }
    out
}

/// Ground of patches, some turned or mirrored, a wall, a face over another on one plane and
/// faces of their own: the merged mesh shows the same at every point, with fewer quads.
#[test]
fn merged_faces_show_every_block_as_its_own_face_did() {
    let mut solid = Vec::new();
    let mut tints = Vec::new();
    for a in 0..16u8 {
        for b in 0..16u8 {
            let patch = u32::from(a / 5 + b / 3 * 4);
            let look = (0xff40_4040 + patch % 3 * 0x10, 0x40 + (patch % 2) as u16 * 0x30);
            let layer = 0x8000 | (patch % 4) as u16;
            let turn = ((patch % 4) as u8, patch % 5 == 0);
            face(&mut solid, 1, 7.0, (b, a), true, turn, layer, look);
            tints.push(patch % 3);
        }
    }
    for a in 3..9u8 {
        for b in 2..6u8 {
            face(&mut solid, 2, 4.0, (a, b), false, (0, false), 9, (0xff80_8080, 0xf0));
            tints.push(7);
        }
    }
    // A cutout face over the ground's on the same plane, and one of its own lit at a corner.
    face(&mut solid, 1, 7.0, (4, 4), true, (0, false), 12, (0xff10_8010, 0x40));
    tints.push(1);
    face(&mut solid, 1, 9.0, (2, 2), true, (0, false), 3, (0xff40_4040, 0x40));
    let last = solid.len() - 1;
    solid[last].light = 0x70;
    tints.push(0);
    let before = solid.clone();
    merge_solid(&mut solid, &mut tints, true);
    let quads = solid.len() / 4;
    assert_eq!(tints.len(), quads);
    assert!(quads * 4 < before.len() / 4, "{} quads from {}", quads, before.len() / 4);
    for q in before.chunks_exact(4) {
        let axis = (0..3).find(|&i| q.iter().all(|v| v.pos[i] == q[0].pos[i])).unwrap();
        let (ia, ib) = ((axis + 1) % 3, (axis + 2) % 3);
        let lo = |i: usize| q.iter().map(|v| v.pos[i]).fold(f32::INFINITY, f32::min);
        for (s, t) in [(0.1, 0.2), (0.5, 0.5), (0.85, 0.3), (0.25, 0.9)] {
            let mut pos = q[0].pos;
            pos[ia] = lo(ia) + s;
            pos[ib] = lo(ib) + t;
            let mut wanted = at(q, axis, pos);
            let mut shown: Vec<_> = at(&solid, axis, pos)
                .into_iter()
                .filter(|x| x.1 == wanted[0].1)
                .collect();
            assert_eq!(shown.len(), 1, "{pos:?}");
            let (w, d) = (wanted.remove(0), shown.remove(0));
            assert_eq!((w.0, w.1, w.2, w.3), (d.0, d.1, d.2, d.3), "{pos:?}");
            for k in 0..2 {
                assert!((w.4[k] - d.4[k]).abs() < 1e-4, "{pos:?}: {:?} shown as {:?}", w.4, d.4);
            }
        }
    }
}

/// A stalk's narrow sides off the grid, up a whole section with a change of light on the way,
/// and vines' two sides on one plane: strips that show the same at every point.
#[test]
fn narrow_faces_merge_upwards() {
    let mut solid = Vec::new();
    let strip = |out: &mut Vec<TerrainVertex>, axis: usize, plane: f32, from: f32, wide: f32, y: u8, up: bool, u: [u16; 2], light: u16| {
        let mut corners = [(0u8, 1u8), (0, 0), (1, 0), (1, 1)];
        if up {
            corners.reverse();
        }
        for (across, high) in corners {
            let mut pos = [0.0, f32::from(y + high), 0.0];
            pos[axis] = plane;
            pos[2 - axis] = from + f32::from(across) * wide;
            out.push(TerrainVertex {
                pos,
                uv: [u[usize::from(across)], u16::from(1 - high) * 32768],
                layer: 0x8005,
                light,
                color: 0xff80_8080,
            });
        }
    };
    for y in 0..16u8 {
        let light = if y < 5 { 0x40 } else { 0xf0 };
        for (axis, plane, up) in [(0, 3.3, false), (0, 3.4875, true), (2, 5.3, false), (2, 5.4875, true)] {
            let from = if axis == 0 { 5.3 } else { 3.3 };
            strip(&mut solid, axis, plane, from, 0.1875, y, up, [0, 6144], light);
        }
        // Vines: whole blocks wide, both ways on one plane.
        for up in [false, true] {
            strip(&mut solid, 2, 9.05, 4.0, 1.0, y, up, [0, 32768], 0x90);
        }
    }
    let before = solid.clone();
    merge_solid(&mut solid, &mut Vec::new(), true);
    // Four sides of 5 + 8 + 3 blocks, two of 8 + 8.
    assert_eq!(solid.len() / 4, 4 * 3 + 2 * 2);
    for q in before.chunks_exact(4) {
        let axis = [0, 2].into_iter().find(|&i| q.iter().all(|v| v.pos[i] == q[0].pos[i])).unwrap();
        let lo = |i: usize| q.iter().map(|v| v.pos[i]).fold(f32::INFINITY, f32::min);
        for (s, t) in [(0.05, 0.2), (0.1, 0.5), (0.15, 0.9)] {
            let mut pos = q[0].pos;
            pos[2 - axis] = lo(2 - axis) + s;
            pos[1] = lo(1) + t;
            let wanted = at(q, axis, pos)[0];
            let shown = at(&solid, axis, pos);
            let d = shown.iter().find(|x| x.0 == wanted.0).unwrap();
            assert_eq!(shown.iter().filter(|x| x.0 == wanted.0).count(), 1);
            assert_eq!((wanted.1, wanted.2, wanted.3), (d.1, d.2, d.3), "{pos:?}");
            for k in 0..2 {
                assert!((wanted.4[k] - d.4[k]).abs() < 1e-3, "{pos:?}: {wanted:?} shown as {d:?}");
            }
        }
    }
}
