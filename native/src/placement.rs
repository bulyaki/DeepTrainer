//! Exact top-two placement for a controller-relayed, uncached decoder.
use pyo3::{exceptions::PyValueError, prelude::*};
use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap};

const MAX_HOSTS: usize = 8;
const MAX_LAYERS: usize = 4096;
type Profile = (u128, u128, f64, f64, f64); // memory, reserve, compute, latency, bandwidth
type Stage = (usize, usize, u128, u128, f64, f64, u128);
type Plan = (Vec<usize>, Vec<Stage>, f64);

#[derive(Clone, Copy, Default, PartialEq)]
struct Route {
    cost: f64,
    order: [u8; MAX_HOSTS],
    ends: [u16; MAX_HOSTS],
}

// Valid profiles give finite costs. Compare signed zeroes equally and use
// the same lexicographic tie break for the heap and both pruning steps.
impl Eq for Route {}
impl PartialOrd for Route {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Route {
    fn cmp(&self, other: &Self) -> Ordering {
        self.cost
            .partial_cmp(&other.cost)
            .expect("finite cost")
            .then_with(|| self.order.cmp(&other.order))
            .then_with(|| self.ends.cmp(&other.ends))
    }
}

#[derive(Default, Clone)]
struct Best([Option<Route>; 2]);
impl Best {
    fn insert(&mut self, route: Route) {
        if self.0[0].is_none_or(|first| route < first) {
            self.0[1] = self.0[0];
            self.0[0] = Some(route);
        } else if self.0[1].is_none_or(|second| route < second) {
            self.0[1] = Some(route);
        }
    }
}

struct Host {
    unit: f64,
    preflight: f64,
    capacity: [Option<u128>; 2],
    link: [f64; 4],
}

struct Problem {
    prefix: Vec<u128>,
    hosts: Vec<Host>,
    wire: [u128; 4],
    tied: u128,
}

impl Problem {
    fn new(
        sizes: &[u64],
        profiles: &[Profile],
        dims: (u64, u64, u64, u64),
        budgets: (u128, u128, u128),
    ) -> PyResult<Self> {
        let (width, vocab, tokens, steps) = dims;
        let (tied, scratch, final_scratch) = budgets;
        if !(1..=MAX_HOSTS).contains(&profiles.len())
            || !(1..=MAX_LAYERS).contains(&sizes.len())
            || sizes.contains(&0)
            || width == 0
            || vocab == 0
            || !(1..=128).contains(&tokens)
            || !(1..=129 - tokens).contains(&steps)
            || tied > sizes[0].min(sizes[sizes.len() - 1]) as u128
        {
            return Err(PyValueError::new_err("Invalid placement dimensions"));
        }
        // At most 4096 u64 layer sizes and 128 prefixes of length <= 128.
        // The widest wire term and prefix sum both fit comfortably in u128.
        let mut prefix = Vec::with_capacity(sizes.len() + 1);
        prefix.push(0);
        for &bytes in sizes {
            prefix.push(prefix[prefix.len() - 1] + bytes as u128);
        }
        let lengths = tokens..tokens + steps;
        let work = lengths.clone().sum::<u64>() as f64;
        let encoded = |elements: u128| 4 * (elements * 4).div_ceil(3);
        let hidden: u128 = lengths.map(|n| encoded(n as u128 * width as u128)).sum();
        let logits = steps as u128 * encoded(vocab as u128);
        // Indexed by 2 * first + final. The first stage receives token IDs.
        let wire = [hidden * 2, hidden + logits, hidden, logits];
        let mut hosts = Vec::with_capacity(profiles.len());
        for &(memory, reserve, speed, delay, mbps) in profiles {
            if !(0.0 < speed
                && speed < 1e25
                && 0.0 < mbps
                && mbps < 1e25
                && (0.0..1e25).contains(&delay))
            {
                return Err(PyValueError::new_err("Invalid placement profile"));
            }
            let capacity =
                [scratch, final_scratch].map(|s| memory.checked_sub(reserve)?.checked_sub(s));
            let preflight = (2 * steps) as f64 * delay;
            let link = wire.map(|bytes| preflight + 0.008 * bytes as f64 / mbps);
            if link.iter().any(|&v| v > f64::MAX / (MAX_HOSTS + 1) as f64) {
                return Err(PyValueError::new_err(
                    "Placement link cost exceeds numeric range",
                ));
            }
            hosts.push(Host {
                capacity,
                unit: speed * work,
                preflight,
                link,
            });
        }
        Ok(Self {
            prefix,
            hosts,
            wire,
            tied,
        })
    }

    fn describe(&self, path: Route, depth: usize) -> Plan {
        let mut stages = Vec::with_capacity(depth);
        let order: Vec<usize> = path.order[..depth].iter().map(|&i| i as usize).collect();
        let mut start = 0;
        let mut preflight = 0.0f64;
        for (index, &i) in order.iter().enumerate() {
            let host = &self.hosts[i];
            let end = path.ends[index] as usize;
            let last = usize::from(index + 1 == depth);
            let kind = 2 * usize::from(index == 0) + last;
            let size =
                self.prefix[end] - self.prefix[start] - if depth == 1 { self.tied } else { 0 };
            let free = host.capacity[last].expect("accepted capacity") - size;
            stages.push((
                start,
                end,
                size,
                free,
                host.unit * (end - start) as f64,
                host.link[kind],
                self.wire[kind],
            ));
            preflight = preflight.max(host.preflight);
            start = end;
        }
        (order, stages, preflight)
    }

    fn search(&self, check: Option<&Py<PyAny>>) -> PyResult<Vec<Plan>> {
        let n = self.prefix.len() - 1;
        let mut plans = Vec::new();
        // Future relay costs depend only on used hosts and layer stop.
        let mut seed = Best::default();
        seed.insert(Route::default());
        let mut previous = BTreeMap::from([(0usize, vec![seed])]);
        for depth in 1..=n.min(self.hosts.len()) {
            let mut current = BTreeMap::new();
            let mut completed = Best::default();
            for (mask, by_stop) in previous {
                if let Some(f) = check {
                    Python::attach(|py| f.call0(py).map(|_| ()))?;
                }
                for (i, host) in self.hosts.iter().enumerate() {
                    let next = mask | (1 << i);
                    if mask == next {
                        continue;
                    }
                    let first = depth == 1;
                    let kind = 2 * usize::from(first);
                    // Each edge from a to b costs (b-a)*unit + link. Rank
                    // predecessors by time-a*unit, expiring them once too big.
                    if let Some(cap) = host.capacity[0].filter(|_| depth < self.hosts.len()) {
                        let mut heap = BinaryHeap::new();
                        for b in depth..n {
                            if let Some(best) = by_stop.get(b - 1) {
                                for mut path in best.0.into_iter().flatten() {
                                    path.cost -= (b - 1) as f64 * host.unit;
                                    heap.push(Reverse((path, b - 1)));
                                }
                            }
                            let mut keep = [None; 2];
                            for slot in &mut keep {
                                while let Some(Reverse((mut path, a))) = heap.pop() {
                                    if self.prefix[b] - self.prefix[a] > cap {
                                        continue;
                                    }
                                    *slot = Some(Reverse((path, a)));
                                    path.cost += b as f64 * host.unit + host.link[kind];
                                    path.order[depth - 1] = i as u8;
                                    path.ends[depth - 1] = b as u16;
                                    let stops = current
                                        .entry(next)
                                        .or_insert_with(|| vec![Best::default(); n]);
                                    stops[b].insert(path);
                                    break;
                                }
                            }
                            heap.extend(keep.into_iter().flatten());
                        }
                    }
                    // The last stage has a different scratch requirement.
                    // Reconsider all starts, including expired heap entries.
                    let Some(cap) = host.capacity[1] else {
                        continue;
                    };
                    let discount = if first { self.tied } else { 0 };
                    let mut best = Best::default();
                    for (a, saved) in by_stop.iter().enumerate() {
                        if self.prefix[n] - self.prefix[a] - discount > cap {
                            continue;
                        }
                        for mut path in saved.0.into_iter().flatten() {
                            path.cost -= a as f64 * host.unit;
                            best.insert(path);
                        }
                    }
                    let preflight = self
                        .hosts
                        .iter()
                        .enumerate()
                        .filter(|(j, _)| next & (1 << j) != 0)
                        .map(|(_, h)| h.preflight)
                        .fold(0.0, f64::max);
                    for mut path in best.0.into_iter().flatten() {
                        path.cost += n as f64 * host.unit + host.link[kind + 1];
                        path.cost += preflight;
                        path.order[depth - 1] = i as u8;
                        path.ends[depth - 1] = n as u16;
                        completed.insert(path);
                    }
                }
            }
            for path in completed.0.into_iter().flatten() {
                plans.push(self.describe(path, depth));
            }
            if current.is_empty() {
                break;
            }
            previous = current;
        }
        Ok(plans)
    }
}

#[pyfunction]
fn placement_paths(
    py: Python<'_>,
    sizes: Vec<u64>,
    profiles: Vec<Profile>,
    dims: (u64, u64, u64, u64),
    budgets: (u128, u128, u128),
    check: Option<Py<PyAny>>,
) -> PyResult<Vec<Plan>> {
    let problem = Problem::new(&sizes, &profiles, dims, budgets)?;
    py.detach(|| problem.search(check.as_ref()))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(placement_paths, m)?)
}
