# Penrose Memory

Aperiodic memory palace for AI agents. Navigate memories by **distance + direction** on a Penrose floor.

> **Read this before relying on recall.** Each embedding is reduced to two
> numbers, and `recall` searches those. For real embedding sizes it does **not**
> find the nearest embeddings. See [Measured recall](#measured-recall).

## How It Works

1. **Project**: each component of the embedding is laid along its own golden-angle direction, and the sum is a point in 2D
2. **Store**: the memory is placed on the floor at that point
3. **Recall**: active memories are returned nearest first, by distance on the floor
4. **Navigate**: walk from any tile by distance + heading
5. **Consolidate**: merge active memories that sit within φ of each other

Each lattice position also carries a golden-ratio hash bit (about 1/φ of them set) and a label in {0, 1, 2}. They are deterministic labels, not the matching rules or a graph colouring of a Penrose tiling: neighbours can share a label, and `recall` uses neither.

## Measured recall

`cargo run --release --example recall_benchmark`: 1,000 unit vectors, 200 queries, seed 42, ground truth by cosine similarity in the full space. "Clustered" is 20 clusters of 50.

| data | dim | recall@1 | recall@10 | true nearest is in the top 100 |
|------|----:|---------:|----------:|-------------------------------:|
| random | 2 | 100.0% | 99.8% | 100.0% |
| random | 8 | 1.0% | 6.9% | 68.5% |
| clustered | 8 | 0.0% | 12.2% | 83.0% |
| random | 64 | 0.5% | 1.7% | 18.5% |
| clustered | 64 | 0.5% | 6.2% | 46.0% |
| random | 384 | 0.0% | 1.4% | 15.0% |
| clustered | 384 | 1.5% | 6.2% | 46.5% |
| random | 1536 | 0.5% | 1.1% | 12.0% |
| clustered | 1536 | 1.0% | 7.5% | 53.0% |
| *chance* | | *0.1%* | *1.0%* | *10.0%* |

In short: on random vectors of 64 dimensions or more it is barely better than guessing. On clustered vectors it keeps some coarse grouping, but it still almost never returns the true nearest neighbour first. Two numbers cannot hold the neighbourhoods of a high-dimensional space. If you need nearest neighbours, search the full embeddings and use this floor only as a 2D map.

Versions up to 1.1.0 were worse: they dropped the sign of every component (so `v` and `-v` landed on the same spot) and ordered results partly by a hash, and scored at chance in every row, including dim 2.

## Install

```toml
[dependencies]
penrose-memory = "1.1.0"  # the fixes described here are 1.2.0, not yet on crates.io
```

To get 1.2.0 now:

```toml
[dependencies]
penrose-memory = { git = "https://github.com/SuperInstance/penrose-memory" }
```

Python (not on PyPI; install from the repository):
```bash
pip install git+https://github.com/SuperInstance/penrose-memory
```

## Quick Start (Rust)

```rust
use penrose_memory::PenroseMemory;

let mut pm = PenroseMemory::new(4);

// Store an embedding with content
let id = pm.store(&[0.1, 0.2, 0.3, 0.4], 42);

// Recall, nearest first on the floor (the second argument is ignored)
let results = pm.recall(&[0.1, 0.2, 0.3, 0.39], 5);
for r in &results {
    println!("id={} conf={:.3} dist={:.3}", r.tile_id, r.confidence, r.distance);
}

// Navigate from a tile
let nearby = pm.navigate(id, 2.5, std::f64::consts::FRAC_PI_4);

// Consolidate old memories
pm.consolidate();
```

## Quick Start (Python)

```python
from penrose_memory import PenroseMemory

pm = PenroseMemory(embedding_dim=4)

# Store text with embedding
tile_id = pm.store("hello world", [0.1, 0.2, 0.3, 0.4])

# Recall, nearest first on the floor
results = pm.recall([0.1, 0.2, 0.3, 0.39])
for r in results:
    print(r["text"], r["confidence"], r["distance"])

# Navigate from a tile
nearby = pm.navigate(tile_id, distance=2.5, heading=0.785)

# Consolidate
removed = pm.consolidate()
```

The Python package is a separate pure-Python port. It has no lifecycle, prediction or clock features; `consolidate` there joins texts with `" | "`.

## API

### Rust

| Method | Description |
|--------|-------------|
| `new(dim)` | Create with embedding dimension |
| `store(&[f64], u64) -> u64` | Store embedding + content, returns tile_id |
| `recall(&[f64], steps) -> Vec<RecallResult>` | All active memories, nearest first (`steps` ignored) |
| `navigate(id, dist, heading) -> Vec<u64>` | Navigate from tile |
| `consolidate()` | Merge nearby memories |
| `len() -> usize` | Tile count, including retired tiles |
| `supersede_tile(id)` / `retract_tile(id)` | Retire a memory; it leaves recall, navigation and consolidation |
| `predict_recall(query, clock)` / `confirm_prediction(..)` | Predict the first result and check it |

### Python

| Method | Description |
|--------|-------------|
| `__init__(embedding_dim=1536)` | Create with embedding dimension |
| `store(text, embedding) -> int` | Store text + embedding |
| `recall(query_embedding, max_steps=5) -> list` | All memories, nearest first (`max_steps` ignored) |
| `navigate(tile_id, distance, heading) -> list` | Navigate from tile |
| `consolidate() -> int` | Merge nearby memories |
| `__len__()` | Memory count |

## Also in the crate

`cut_and_project`, `compiler` and `tensor_tile` are experiments that `PenroseMemory` does not use. They scan a lattice cube, so their cost grows as `(2r+1)^dim` and they suit only a few dimensions. Their point sets are not the Penrose tiling.

## Tests

```bash
cargo test   # Rust
pytest       # Python
```

## The Penrose Tiling

A Penrose tiling is an aperiodic tiling: it covers the plane without ever repeating, using two tile shapes (kite and dart, or thick and thin rhombi) and matching rules that forbid periodic patterns. In the true tiling the ratio of the two tile counts is φ. That tiling is the inspiration here. This crate borrows the golden angle and the golden ratio, but it does not construct the tiling: `recall` works on continuous 2D points, and lattice positions are a square grid of spacing φ.

## Related Repos

- **[plato-core](https://github.com/SuperInstance/plato-core)** — Foundation types and mesh registry
- **[cocapn-plato](https://github.com/SuperInstance/cocapn-plato)** — PLATO integration for knowledge rooms
- **[constraint-instrument](https://github.com/SuperInstance/constraint-instrument)** — Constraint-based music generation
- **[tensor-spline](https://github.com/SuperInstance/tensor-spline)** — Compressed neural network layers

## License

MIT

## Install

```sh
cargo add penrose-memory
```

or in Cargo.toml:

```toml
[dependencies]
penrose-memory = "1.2.1"
```

Latest release: **1.2.1** — [docs.rs](https://docs.rs/penrose-memory) · [source](https://github.com/SuperInstance/penrose-memory) · [CHANGELOG](CHANGELOG.md)

## Version history

| Version | Released | What changed |
|---|---|---|
| 1.2.1 | 2026-12-25 | Released 2026-12-25. |
| 1.2.0 | 2026-12-25 | The 2D projection keeps the sign of each component. `v` and `-v` used to land on the same point. With the next item, this left recall at cha |
| 1.1.0 | 2026-05-23 | Released 2026-05-23. |
| 1.0.0 | 2026-05-13 | Released 2026-05-13. |
