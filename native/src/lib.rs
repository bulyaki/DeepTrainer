#![forbid(unsafe_code)]
use pyo3::prelude::*;

mod access;
#[rustfmt::skip]
mod contracts;
mod discovery;
mod headers;
mod partition;
mod placement;
mod protocol;

#[pyfunction]
fn legal_cuts(cuts: Vec<u64>, count: u64) -> bool {
    contracts::ordered_cuts(&cuts, count)
}

#[pyfunction]
fn admits(used: u64, limit: u64) -> bool {
    contracts::fits(0, used, limit)
}

#[pymodule]
fn _deeptrainer_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ABI", 1)?;
    m.add("VERSION", env!("CARGO_PKG_VERSION"))?;
    m.add("ARCH", std::env::consts::ARCH)?;
    m.add("OS", std::env::consts::OS)?;
    m.add_function(wrap_pyfunction!(admits, m)?)?;
    m.add_function(wrap_pyfunction!(legal_cuts, m)?)?;
    access::register(m)?;
    discovery::register(m)?;
    partition::register(m)?;
    headers::register(m)?;
    placement::register(m)?;
    protocol::register(m)?;
    Ok(())
}
