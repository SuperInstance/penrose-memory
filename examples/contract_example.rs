// Compile-verified copy of the CONTRACT.md example.
fn main() {
    use penrose_memory::PenroseMemory;
    let mut pm = PenroseMemory::new(4);
    pm.store(&[0.1, 0.2, 0.3, 0.4], 42);
    assert_eq!(pm.recall(&[0.1, 0.2, 0.3, 0.39], 5)[0].content, 42);
}
