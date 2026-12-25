# Changelog

## [1.2.2] - 2026-12-25

### Documentation

- README: one install section pointing at the current version, and a version history.

## [1.2.1] - 2026-12-25

### Documentation

- README: install instructions, the latest version, and a version history.

## 1.2.0 (unreleased; Python 0.2.0)

- The 2D projection keeps the sign of each component. `v` and `-v` used to land on the same point. With the next item, this left recall at chance. Stored coordinates differ from 1.1.0.
- `recall` orders results by distance. It used to multiply confidence by a hash-based "path confidence" and order by the product. `max_steps` is now ignored.
- `consolidate` no longer merges superseded or retracted tiles back into active ones, and `navigate` no longer returns them.
- Lattice compilation panics above 20 million points where it used to run for effectively forever; `compile_fleet_tiling` caps its range and checks its input.
- Python: a regular `pip install` now contains the module, and hash bits and labels match the Rust crate.
- Added measured recall to the README.
