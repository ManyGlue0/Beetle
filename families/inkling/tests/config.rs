//! Reads the metadata of a real file: `INKLING_MODEL=file.gguf cargo test -p monopoly-inkling -- --ignored`.

use monopoly_core::Header;
use monopoly_inkling::Config;

#[test]
#[ignore = "needs a model"]
fn a_file() {
    let c = Config::from_gguf(&Header::read(std::env::var("INKLING_MODEL").unwrap()).unwrap()).unwrap();
    let visits = c.visits();
    println!("{c:?}");
    assert_eq!((c.n_layer, c.looped.clone(), c.passes, visits.len()), (24, 6..18, 3, 48));
    // every visit has a slot of its own
    let mut slots: Vec<usize> = visits.iter().map(|v| v.slot).collect();
    slots.sort();
    assert!(slots.into_iter().eq(0..48));
    // 8 of the 48 visits see everything
    assert_eq!(visits.iter().filter(|v| !c.sliding[v.layer]).count(), 8);
}
