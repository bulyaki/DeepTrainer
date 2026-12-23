use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;

const MAX_NODES: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PartitionError {
    InvalidNodes,
    NonPositiveSize,
    PrefixOverflow,
    InvalidCuts,
}

impl From<PartitionError> for PyErr {
    fn from(err: PartitionError) -> Self {
        match err {
            PartitionError::InvalidNodes => {
                PyValueError::new_err("nodes must be in 1..=8 and <= len(sizes)")
            }
            PartitionError::NonPositiveSize => {
                PyValueError::new_err("layer sizes must be positive integers")
            }
            PartitionError::PrefixOverflow => {
                PyOverflowError::new_err("layer size prefix sum overflows u64")
            }
            PartitionError::InvalidCuts => PyValueError::new_err("inconsistent placement cuts"),
        }
    }
}

fn checked_prefix(sizes: &[u64]) -> Result<Vec<u64>, PartitionError> {
    let mut prefix = Vec::with_capacity(sizes.len() + 1);
    let mut total = 0u64;
    prefix.push(0);
    for &size in sizes {
        if size == 0 {
            return Err(PartitionError::NonPositiveSize);
        }
        total = total
            .checked_add(size)
            .ok_or(PartitionError::PrefixOverflow)?;
        prefix.push(total);
    }
    Ok(prefix)
}

fn greedy_edges(prefix: &[u64], n: usize, nodes: usize, limit: u64, edges: &mut [usize]) -> usize {
    let mut prev = 0usize;
    edges[0] = 0;
    for i in 0..nodes {
        let target = prefix[prev].saturating_add(limit);
        let next = prefix.partition_point(|&v| v <= target) - 1;
        prev = next.min(n - nodes + i + 1);
        edges[i + 1] = prev;
    }
    prev
}

fn partition_core<E, F>(sizes: &[u64], nodes: usize, mut check: F) -> Result<Vec<usize>, E>
where
    F: FnMut() -> Result<(), E>,
    E: From<PartitionError>,
{
    let n = sizes.len();
    if !(1..=MAX_NODES).contains(&nodes) || nodes > n {
        return Err(PartitionError::InvalidNodes.into());
    }
    let prefix = checked_prefix(sizes)?;
    let mut low = sizes
        .iter()
        .copied()
        .max()
        .ok_or(PartitionError::InvalidNodes)?;
    let mut high = *prefix.last().ok_or(PartitionError::InvalidNodes)?;
    let mut edges = vec![0usize; nodes + 1];

    while low < high {
        check()?;
        let mid = low + (high - low) / 2;
        if greedy_edges(&prefix, n, nodes, mid, &mut edges) == n {
            high = mid;
        } else {
            low = mid + 1;
        }
    }

    greedy_edges(&prefix, n, nodes, low, &mut edges);
    for _ in 0..nodes {
        for i in 1..nodes {
            let left = edges[i - 1];
            let right = edges[i + 1];
            let center = u128::from(prefix[left]) + u128::from(prefix[right]);
            let half = center / 2;
            let j = left + 1 + prefix[left + 1..right].partition_point(|&v| u128::from(v) <= half);
            let lo = (left + 1).max(j - 1);
            let hi = right.min(j + 1);

            let mut best_k = lo;
            let mut best_dist = (2 * u128::from(prefix[lo])).abs_diff(center);
            for (k, &value) in prefix.iter().enumerate().take(hi).skip(lo + 1) {
                let dist = (2 * u128::from(value)).abs_diff(center);
                if dist < best_dist {
                    best_dist = dist;
                    best_k = k;
                }
            }
            edges[i] = best_k;
        }
    }

    Ok(edges[1..nodes].to_vec())
}

fn stages_core(sizes: &[u64], cuts: &[usize]) -> Result<Vec<(usize, usize, u64)>, PartitionError> {
    let n = sizes.len();
    let nodes = cuts
        .len()
        .checked_add(1)
        .ok_or(PartitionError::InvalidNodes)?;
    if !(1..=MAX_NODES).contains(&nodes) || nodes > n {
        return Err(PartitionError::InvalidNodes);
    }
    let prefix = checked_prefix(sizes)?;
    let count = u64::try_from(n).map_err(|_| PartitionError::InvalidCuts)?;

    let mut result = Vec::with_capacity(nodes);
    let mut start = 0usize;
    for &stop in cuts.iter().chain(std::iter::once(&n)) {
        let start_u64 = u64::try_from(start).map_err(|_| PartitionError::InvalidCuts)?;
        let stop_u64 = u64::try_from(stop).map_err(|_| PartitionError::InvalidCuts)?;
        if !crate::contracts::valid_span(start_u64, stop_u64, count) {
            return Err(PartitionError::InvalidCuts);
        }
        let bytes = prefix
            .get(stop)
            .and_then(|&end_sum| {
                prefix
                    .get(start)
                    .and_then(|&start_sum| end_sum.checked_sub(start_sum))
            })
            .ok_or(PartitionError::InvalidCuts)?;
        result.push((start, stop, bytes));
        start = stop;
    }
    Ok(result)
}

#[pyfunction]
#[pyo3(signature = (sizes, nodes, check = None))]
fn partition(
    sizes: Vec<u64>,
    nodes: usize,
    check: Option<Bound<'_, PyAny>>,
) -> PyResult<Vec<usize>> {
    if let Some(cb) = &check {
        if !cb.is_callable() {
            return Err(PyTypeError::new_err("check must be callable"));
        }
    }
    partition_core(&sizes, nodes, || {
        if let Some(cb) = &check {
            cb.call0()?;
        }
        Ok(())
    })
}

#[pyfunction]
#[pyo3(signature = (sizes, cuts))]
fn stages(sizes: Vec<u64>, cuts: Vec<usize>) -> PyResult<Vec<(usize, usize, u64)>> {
    stages_core(&sizes, &cuts).map_err(PyErr::from)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(partition, m)?)?;
    m.add_function(wrap_pyfunction!(stages, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_force_minimax(sizes: &[u64], nodes: usize) -> u64 {
        fn search(prefix: &[u64], start: usize, remaining: usize, current_peak: u64) -> u64 {
            let n = prefix.len() - 1;
            if remaining == 1 {
                return current_peak.max(prefix[n] - prefix[start]);
            }
            let mut best = u64::MAX;
            for stop in (start + 1)..=(n - remaining + 1) {
                let stage = prefix[stop] - prefix[start];
                let peak = search(prefix, stop, remaining - 1, current_peak.max(stage));
                if peak < best {
                    best = peak;
                }
            }
            best
        }

        let prefix = checked_prefix(sizes).expect("valid test sizes");
        search(&prefix, 0, nodes, 0)
    }

    #[test]
    fn exhaustive_tiny_vectors_match_brute_force() {
        for n in 1..=6 {
            let total_cases = 4usize.pow(n as u32);
            let mut sizes = vec![1u64; n];
            for case in 0..total_cases {
                let mut x = case;
                for slot in &mut sizes {
                    *slot = (x % 4) as u64 + 1;
                    x /= 4;
                }
                for nodes in 1..=n {
                    let cuts = partition_core(&sizes, nodes, || Ok::<(), PartitionError>(()))
                        .expect("valid partition");
                    assert_eq!(cuts.len(), nodes - 1);

                    let plan = stages_core(&sizes, &cuts).expect("valid stages");
                    assert_eq!(plan.len(), nodes);

                    let mut prev_stop = 0usize;
                    let mut peak = 0u64;
                    for &(start, stop, bytes) in &plan {
                        assert_eq!(start, prev_stop);
                        assert!(start < stop && stop <= n);
                        let expected_bytes: u64 = sizes[start..stop].iter().sum();
                        assert_eq!(bytes, expected_bytes);
                        peak = peak.max(bytes);
                        prev_stop = stop;
                    }
                    assert_eq!(prev_stop, n);
                    assert_eq!(peak, brute_force_minimax(&sizes, nodes));
                }
            }
        }
    }

    #[test]
    fn preserves_python_ties_and_u128_center() {
        let cuts = partition_core(&[10, 10, 10], 2, || Ok::<(), PartitionError>(())).unwrap();
        assert_eq!(cuts, vec![1]);

        let cuts =
            partition_core(&[100, 1, 1, 1, 100], 4, || Ok::<(), PartitionError>(())).unwrap();
        assert_eq!(cuts, vec![1, 2, 4]);

        let cuts =
            partition_core(&[1, 1, 1, 1, 1, 100], 4, || Ok::<(), PartitionError>(())).unwrap();
        assert_eq!(cuts, vec![1, 3, 5]);

        let half = u64::MAX / 2;
        let sizes = [half, 10, 10, 10];
        let cuts = partition_core(&sizes, 3, || Ok::<(), PartitionError>(())).unwrap();
        assert_eq!(cuts, vec![1, 2]);
        let plan = stages_core(&sizes, &cuts).unwrap();
        assert_eq!(plan, vec![(0, 1, half), (1, 2, 10), (2, 4, 20)]);

        let huge = [1, u64::MAX - 3, 1, 1];
        let cuts = partition_core(&huge, 3, || Ok::<(), PartitionError>(())).unwrap();
        assert_eq!(cuts, vec![1, 2]);
        let plan = stages_core(&huge, &cuts).unwrap();
        assert_eq!(plan, vec![(0, 1, 1), (1, 2, u64::MAX - 3), (2, 4, 2)]);
    }

    #[test]
    fn validates_inputs_overflow_and_cancellation() {
        assert_eq!(
            partition_core(&[], 1, || Ok::<(), PartitionError>(())),
            Err(PartitionError::InvalidNodes)
        );
        assert_eq!(
            partition_core(&[1, 2], 0, || Ok::<(), PartitionError>(())),
            Err(PartitionError::InvalidNodes)
        );
        assert_eq!(
            partition_core(&[1, 2], 3, || Ok::<(), PartitionError>(())),
            Err(PartitionError::InvalidNodes)
        );
        assert_eq!(
            partition_core(&[1; 9], 9, || Ok::<(), PartitionError>(())),
            Err(PartitionError::InvalidNodes)
        );
        assert_eq!(
            partition_core(&[1; 8], 8, || Ok::<(), PartitionError>(())).unwrap(),
            vec![1, 2, 3, 4, 5, 6, 7]
        );
        assert_eq!(
            partition_core(&[1, 0, 2], 2, || Ok::<(), PartitionError>(())),
            Err(PartitionError::NonPositiveSize)
        );
        assert_eq!(
            partition_core(&[u64::MAX, 1], 2, || Ok::<(), PartitionError>(())),
            Err(PartitionError::PrefixOverflow)
        );

        assert_eq!(stages_core(&[5, 6], &[]).unwrap(), vec![(0, 2, 11)]);
        assert_eq!(stages_core(&[5, 6], &[0]), Err(PartitionError::InvalidCuts));
        assert_eq!(stages_core(&[5, 6], &[2]), Err(PartitionError::InvalidCuts));
        assert_eq!(
            stages_core(&[5, 6, 7], &[1, 1]),
            Err(PartitionError::InvalidCuts)
        );
        assert_eq!(
            stages_core(&[5, 6, 7], &[2, 1]),
            Err(PartitionError::InvalidCuts)
        );
        assert_eq!(
            stages_core(&[1; 9], &[1, 2, 3, 4, 5, 6, 7, 8]),
            Err(PartitionError::InvalidNodes)
        );
        assert_eq!(
            stages_core(&[u64::MAX, 1], &[1]),
            Err(PartitionError::PrefixOverflow)
        );

        #[derive(Debug, PartialEq, Eq)]
        enum CheckErr {
            Partition(PartitionError),
            Cancelled,
        }
        impl From<PartitionError> for CheckErr {
            fn from(err: PartitionError) -> Self {
                Self::Partition(err)
            }
        }

        let mut calls = 0usize;
        let res = partition_core(&[10, 20, 30, 40], 2, || {
            calls += 1;
            if calls == 2 {
                Err(CheckErr::Cancelled)
            } else {
                Ok(())
            }
        });
        assert_eq!(res, Err(CheckErr::Cancelled));
        assert_eq!(calls, 2);
    }
}
