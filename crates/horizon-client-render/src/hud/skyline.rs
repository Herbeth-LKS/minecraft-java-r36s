//! A tighter packing for an atlas the shelves of `HudAtlas::layout` don't fit in. A shelf is as
//! tall as its first image, and what is left above the shorter ones beside it is lost: with a
//! 900-row font sheet first, a fifth of a 4096x4096 atlas. Here each image goes where its bottom
//! ends highest up on the outline of those already placed, so the short ones pile up.

use super::PackedImage;

/// Placements of `images`, a texel apart, in an atlas `width` wide, and the first row below them.
/// Every image must be narrower than `width`.
pub(super) fn place(images: &[PackedImage], width: u32) -> (Vec<(u32, u32)>, u32) {
    // The outline from the left: where each step starts and its first free row. The last one
    // reaches `width`.
    let mut steps: Vec<(u32, u32)> = vec![(0, 0)];
    let mut placements = Vec::with_capacity(images.len());
    let mut bottom = 0;
    for (_, w, h, _) in images {
        // With the empty texel to its right and below it.
        let (w, h) = (w + 1, h + 1);
        let (mut best, mut at) = ((u32::MAX, u32::MAX), 0);
        for (i, &(x, _)) in steps.iter().enumerate() {
            if x + w > width {
                break;
            }
            let row = (steps[i..].iter().take_while(|s| s.0 < x + w))
                .map(|s| s.1)
                .max()
                .unwrap_or(0);
            if (row, x) < best {
                (best, at) = ((row, x), i);
            }
        }
        let (row, x) = best;
        placements.push((x, row));
        bottom = bottom.max(row + h);
        // The image's bottom takes the place of the steps under it; the last of them goes on
        // to its right.
        let end = at + steps[at..].iter().take_while(|s| s.0 < x + w).count();
        let after = steps[end - 1].1;
        let goes_on = x + w < steps.get(end).map_or(width, |s| s.0);
        let new = [(x, row + h), (x + w, after)];
        steps.splice(at..end, new.into_iter().take(1 + usize::from(goes_on)));
    }
    (placements, bottom.max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn images_stay_apart_and_inside_and_fill_what_shelves_leave() {
        let mut images: Vec<PackedImage> = vec![("tall".into(), 20, 200, Vec::new())];
        for i in 0..400u32 {
            images.push((format!("{i}"), 4 + i * 7 % 29, 4 + i * 11 % 37, Vec::new()));
        }
        images.sort_by(|a, b| b.2.cmp(&a.2).then(b.1.cmp(&a.1)));
        let width = 256;
        let (at, rows) = place(&images, width);
        let mut taken = vec![false; (width * rows) as usize];
        for ((_, w, h, _), (x, y)) in images.iter().zip(&at) {
            assert!(x + w < width && y + h < rows + 1);
            // The empty texels right and below count as the image's own.
            for row in *y..(y + h + 1).min(rows) {
                for column in *x..=x + w {
                    let texel = &mut taken[(row * width + column) as usize];
                    assert!(!*texel, "two images meet at {column},{row}");
                    *texel = true;
                }
            }
        }
        let (_, shelves) = super::super::HudAtlas::shelves(&images, width, true);
        assert!(rows < shelves, "{rows} rows, {shelves} with shelves");
    }
}
