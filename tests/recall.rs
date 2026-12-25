use penrose_memory::cut_and_project::CutAndProjectCompiler;
use penrose_memory::{compiler::compile_fleet_tiling, PenroseMemory};

#[test]
fn opposite_embeddings_are_different_places() {
    let mut pm = PenroseMemory::new(4);
    pm.store(&[1.0, 2.0, 3.0, 4.0], 1);
    pm.store(&[-1.0, -2.0, -3.0, -4.0], 2);
    assert_eq!(pm.recall(&[-1.0, -2.0, -3.0, -4.0], 5)[0].content, 2);
}

#[test]
fn recall_is_ordered_by_distance() {
    let mut pm = PenroseMemory::new(8);
    for i in 0..200u64 {
        let v: Vec<f64> = (0..8)
            .map(|j| ((i * 7 + j * 3) as f64).sin() * 5.0)
            .collect();
        pm.store(&v, i);
    }
    let results = pm.recall(&[1.0; 8], 5);
    assert!(results.windows(2).all(|w| w[0].distance <= w[1].distance));
}

#[test]
fn consolidate_leaves_retired_tiles_retired() {
    let mut pm = PenroseMemory::new(4);
    let gone = pm.store(&[1.0, 2.0, 3.0, 4.0], 0b01);
    pm.store(&[1.0, 2.0, 3.0, 4.001], 0b10);
    pm.retract_tile(gone);
    pm.consolidate();
    assert_eq!(pm.lifecycle_stats(), (1, 0, 1));
    let hits = pm.recall(&[1.0, 2.0, 3.0, 4.0], 0);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].content, 0b10, "retracted content was merged back");
}

#[test]
fn navigate_skips_retired_tiles() {
    let mut pm = PenroseMemory::new(4);
    let a = pm.store(&[1.0, 0.0, 0.0, 0.0], 1);
    let b = pm.store(&[1.0, 0.0, 0.0, 0.0], 2);
    pm.supersede_tile(b);
    assert_eq!(pm.navigate(a, 0.0, 0.0), vec![a]);
}

#[test]
#[should_panic(expected = "too many lattice points")]
fn fleet_tiling_refuses_high_dimensions() {
    let agents = vec![vec![0.5; 64]; 4];
    compile_fleet_tiling(&agents);
}

#[test]
#[should_panic(expected = "at least 2")]
fn fleet_tiling_rejects_one_dimension() {
    compile_fleet_tiling(&[vec![1.0]]);
}

#[test]
fn small_compiles_still_work() {
    let tiles = CutAndProjectCompiler::new(5, 2)
        .with_golden_projection()
        .compile(2);
    assert!(!tiles.is_empty());
}

/// The same table is asserted by the Python tests.
#[test]
fn lattice_labels_match_python() {
    let pm = PenroseMemory::new(4);
    for (x, y, bit, color) in [
        (7, -3, true, 0),
        (12345, 678, true, 2),
        (-40, -99, false, 2),
        (3, 1_000_000, true, 1),
    ] {
        assert_eq!((pm.get_tile_bit(x, y), pm.get_color(x, y)), (bit, color));
    }
}
