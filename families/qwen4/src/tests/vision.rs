//! Images in prompts.

use std::sync::Arc;

use monopoly_runtime::{Image, ImageReader, Input, Model, Placed, Row};

use super::tiny::{FUSED, IMAGE_TOKEN, TinyFile, VOCAB};
use super::{GREEDY, close, noise, options, prompt};
use crate::engine::{Engine, Options};

fn picture(width: usize, height: usize, seed: u64) -> Image {
    let rgb = noise(3 * width * height, seed).iter().map(|v| (v * 80.0 + 128.0).clamp(0.0, 255.0) as u8).collect();
    Image { width, height, rgb }
}

/// `before`, the image, and `after`.
fn with_image(e: &Engine, before: &[u32], image: &Image, after: &[u32]) -> Input {
    let image = Arc::new(e.images().unwrap().prepare(image));
    let tokens = [before, &vec![IMAGE_TOKEN; image.tokens()], after].concat();
    Input { tokens, images: vec![Placed { first: before.len(), image }] }
}

fn answer(e: &mut Engine, row: Row, input: &Input, n: usize) -> (usize, Vec<u32>, Vec<f32>) {
    let begun = e.begin(row, input, true, &mut |_| true).unwrap().unwrap();
    let logits = e.logits().unwrap();
    let mut tokens = vec![begun.token];
    while tokens.len() < n {
        e.decode(&[Row { most: n - tokens.len(), ..row }], &mut |_, token| {
            tokens.push(token);
            true
        })
        .unwrap();
    }
    (begun.reused, tokens, logits)
}

#[test]
fn images_in_prompts() {
    let (file, encoder) = (TinyFile::new(FUSED), TinyFile::vision());
    let load = |chunk, streams, drafts| {
        let images = Some(encoder.path().to_owned());
        super::load(&file, Options { images, streams, drafts: Some(drafts), ..options(chunk) })
    };
    let mut e = load(64, 1, 0);
    let text = prompt(60);
    let one = picture(160, 96, 1);
    let reddish = |(i, v): (usize, &u8)| if i % 3 == 0 { 255 } else { v / 4 };
    let other = Image { rgb: one.rgb.iter().enumerate().map(reddish).collect(), ..one };
    let input = with_image(&e, &text[..30], &one, &text[30..]);
    assert_eq!((input.len(), input.images[0].image.columns), (75, 5));
    let (_, first, want) = answer(&mut e, GREEDY, &input, 12);

    // the image over several chunks, and with a copy of its state for the next prompt
    for chunk in [7, 16, 33] {
        let mut e = load(chunk, 1, 0);
        close(&format!("chunks of {chunk}"), &answer(&mut e, GREEDY, &input, 1).2, &want, 0.05);
    }
    // the same prompt again, the same image twice, and the same places with another image
    assert_eq!(answer(&mut e, GREEDY, &input, 12), (75, first.clone(), want.clone()));
    let mut longer = input.clone();
    longer.extend(first[..11].to_vec().into());
    longer.extend(with_image(&e, &text[..3], &other, &text[..9]));
    let (reused, _, after) = answer(&mut e, GREEDY, &longer, 1);
    // the prompt and all of the answer but its last token
    assert_eq!(reused, 75 + 11);
    close("a second image", &after, &answer(&mut load(64, 1, 0), GREEDY, &longer, 1).2, 0.05);
    let changed = with_image(&e, &text[..30], &other, &text[30..]);
    assert_eq!(e.reusable(0, &changed), 0);
    assert_eq!(answer(&mut e, GREEDY, &changed, 1).0, 0);
    let [a, b] = [&one, &other].map(|image| with_image(&e, &text[..30], image, &text[..1]));
    let [a, b] = [a, b].map(|input| answer(&mut e, GREEDY, &input, 1).2);
    let difference = super::error(&a, &b);
    assert!(difference > 0.05, "the image hardly matters: {difference}");
    // text alone, with the rope as if there had never been an image
    let plain: Input = text[..].into();
    let alone = answer(&mut super::engine(&file, 64), GREEDY, &plain, 1).2;
    assert_eq!(answer(&mut e, GREEDY, &plain, 1).2, alone);

    // streams with images of their own, and drafts
    let mut e = load(64, 2, 2);
    let rows = [0, 1].map(|stream| Row { stream, ..GREEDY });
    let mut got = [&input, &changed].map(|_| Vec::new());
    for (i, input) in [&input, &changed].into_iter().enumerate() {
        got[i].push(e.begin(rows[i], input, true, &mut |_| true).unwrap().unwrap().token);
    }
    while got.iter().any(|got| got.len() < 12) {
        e.decode(&rows, &mut |i, token| {
            got[i].push(token);
            true
        })
        .unwrap();
    }
    for (got, input) in got.iter().zip([&input, &changed]) {
        // read as one prompt, every token has to be a good choice after the ones before it
        let mut e = load(64, 1, 0);
        for n in [0, 5, 11] {
            let mut so_far = input.clone();
            so_far.extend(got[..n].into());
            let logits = answer(&mut e, GREEDY, &so_far, 1).2;
            let size = logits.iter().fold(0f32, |m, v| m.max(v.abs()));
            let best = logits.iter().copied().fold(f32::MIN, f32::max);
            assert!(best - logits[got[n] as usize] <= 0.05 * size, "token {n}");
        }
    }

    // places that do not fit
    let mut wrong = input.clone();
    wrong.images[0].first += 1;
    assert!(e.begin(GREEDY, &wrong, true, &mut |_| true).is_err());
    assert!(super::engine(&file, 64).begin(GREEDY, &input, true, &mut |_| true).is_err());
    assert!(VOCAB > IMAGE_TOKEN as usize);
}
