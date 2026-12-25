//! How often does `recall` agree with brute-force nearest neighbour search?
//!
//! ```bash
//! cargo run --release --example recall_benchmark
//! ```
//!
//! 1,000 stored vectors, 200 queries, fixed seed. Ground truth is cosine
//! similarity in the full space.

use penrose_memory::PenroseMemory;
use rand::{rngs::StdRng, Rng, SeedableRng};

const STORED: usize = 1000;
const QUERIES: usize = 200;

fn gaussian(rng: &mut StdRng) -> f64 {
    // Box-Muller
    let (u, v): (f64, f64) = (rng.gen_range(f64::EPSILON..1.0), rng.gen());
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

fn unit(mut v: Vec<f64>) -> Vec<f64> {
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.iter_mut().for_each(|x| *x /= n);
    v
}

fn random(rng: &mut StdRng, dim: usize) -> Vec<f64> {
    unit((0..dim).map(|_| gaussian(rng)).collect())
}

/// A unit vector near `centre`; `spread` is the length of the noise added.
fn near(rng: &mut StdRng, centre: &[f64], spread: f64) -> Vec<f64> {
    let noise = random(rng, centre.len());
    unit(
        centre
            .iter()
            .zip(noise)
            .map(|(c, n)| c + spread * n)
            .collect(),
    )
}

fn top_k(stored: &[Vec<f64>], q: &[f64], k: usize) -> Vec<usize> {
    let mut scores: Vec<(f64, usize)> = stored
        .iter()
        .enumerate()
        .map(|(i, v)| (v.iter().zip(q).map(|(a, b)| a * b).sum(), i))
        .collect();
    scores.sort_by(|a, b| b.0.total_cmp(&a.0));
    scores.iter().take(k).map(|s| s.1).collect()
}

fn run(name: &str, dim: usize, stored: Vec<Vec<f64>>, queries: Vec<Vec<f64>>) {
    let mut pm = PenroseMemory::new(dim);
    for (i, v) in stored.iter().enumerate() {
        pm.store(v, i as u64);
    }
    let (mut at1, mut at10, mut in100) = (0, 0, 0);
    for q in &queries {
        let got: Vec<usize> = pm.recall(q, 5).iter().map(|r| r.content as usize).collect();
        let truth = top_k(&stored, q, 10);
        at1 += usize::from(got[0] == truth[0]);
        at10 += truth.iter().filter(|t| got[..10].contains(t)).count();
        in100 += usize::from(got[..100].contains(&truth[0]));
    }
    let pct = |hits: usize, of: usize| 100.0 * hits as f64 / of as f64;
    println!(
        "{name:<10} {dim:>5} {:>10.1}% {:>10.1}% {:>16.1}%",
        pct(at1, QUERIES),
        pct(at10, 10 * QUERIES),
        pct(in100, QUERIES)
    );
}

fn main() {
    println!(
        "{:<10} {:>5} {:>11} {:>11} {:>17}",
        "data", "dim", "recall@1", "recall@10", "nearest in top100"
    );
    for dim in [2, 8, 64, 384, 1536] {
        let mut rng = StdRng::seed_from_u64(42);
        let stored = (0..STORED).map(|_| random(&mut rng, dim)).collect();
        let queries = (0..QUERIES).map(|_| random(&mut rng, dim)).collect();
        run("random", dim, stored, queries);

        // 20 clusters of 50; each query is drawn from one of the clusters.
        let centres: Vec<_> = (0..20).map(|_| random(&mut rng, dim)).collect();
        let stored = (0..STORED)
            .map(|i| near(&mut rng, &centres[i % 20], 0.5))
            .collect();
        let queries = (0..QUERIES)
            .map(|i| near(&mut rng, &centres[i % 20], 0.5))
            .collect();
        run("clustered", dim, stored, queries);
    }
    println!("chance:           0.1%        1.0%             10.0%");
}
