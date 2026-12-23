//! Policy for a single host-owned session. No process-wide grants or mutable globals.
use crate::contracts::{disclose, dispatch};
use pyo3::exceptions::{PyPermissionError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PyList};

#[pyfunction]
fn grant_active(
    revoked: bool,
    now: f64,
    deadline: f64,
    same_project: bool,
    closed: bool,
    same_limits: bool,
) -> bool {
    !revoked && now < deadline && same_project && !closed && same_limits
}

fn unsigned(value: &Bound<'_, PyAny>) -> Option<u64> {
    // Python bool is a subclass of int. It cannot name a patch or a trial cap.
    value
        .is_exact_instance_of::<PyInt>()
        .then(|| value.extract().ok())
        .flatten()
}

fn valid_variation(changes: &Bound<'_, PyDict>) -> PyResult<bool> {
    for (key, value) in changes.iter() {
        match key.extract::<String>()?.as_str() {
            "masked" => {
                let Ok(mask) = value.cast::<PyList>() else {
                    return Ok(false);
                };
                if mask.len() > 1023 {
                    return Ok(false);
                }
                let mut used = [false; 1024];
                for item in mask.iter() {
                    let Some(id @ 0..=1023) = unsigned(&item) else {
                        return Ok(false);
                    };
                    if std::mem::replace(&mut used[id as usize], true) {
                        return Ok(false);
                    }
                }
            }
            "anchor" if matches!(unsigned(&value), Some(0..=1023)) => (),
            "clusters" if matches!(unsigned(&value), Some(2..=12)) => (),
            _ => return Ok(false),
        }
    }
    Ok(true)
}

/// Return the new use count only on success. The caller commits it immediately
/// before dispatch on the desktop thread, after the controller busy check.
#[pyfunction]
fn grant_dispatch(
    active: bool,
    identity: (String, String),
    policy: (u64, bool, bool),
    operation: &str,
    source: Option<(bool, String)>,
    variation: Option<&Bound<'_, PyDict>>,
) -> PyResult<u64> {
    let (remaining, bound, vary) = policy;
    let job_permitted = match &source {
        None => true,
        Some((worker, name)) => *worker || (operation == "studio_view" && name == "fleet.trace"),
    };
    let variation_permitted = match variation {
        None => true,
        Some(changes) => vary && operation == "jepa_analyze" && valid_variation(changes)?,
    };
    let allowed = active && identity.0 == identity.1 && job_permitted && variation_permitted;
    dispatch(remaining, bound, source.is_some(), allowed)
        .ok_or_else(|| PyPermissionError::new_err("Outside grant"))
}

#[pyfunction]
fn grant_read(
    active: bool,
    fields: Vec<String>,
    field: &str,
    state: &str,
    offset: u64,
    limit: u64,
    depth: usize,
) -> bool {
    let authorized = fields.iter().any(|item| item == field)
        && offset <= 1 << 30
        && (1..=65536).contains(&limit)
        && depth <= 24;
    disclose(active, authorized, state == "succeeded")
}

#[pyfunction]
fn grant_control(
    action: &str,
    worker: bool,
    running_service: bool,
    cancel: bool,
    resume: bool,
    mode: &str,
) -> bool {
    match action {
        "cancel" => cancel && (worker || running_service),
        "resume" => {
            resume
                && worker
                && matches!(
                    mode,
                    "resume" | "step" | "operation" | "block" | "head" | "token"
                )
        }
        "status" => true,
        _ => false,
    }
}

const LOCAL: &[&str] = &[
    "infer",
    "channel",
    "route",
    "compare_arrays",
    "train",
    "validate_design",
    "experiment",
];

#[pyfunction]
fn sdk_operations() -> Vec<&'static str> {
    LOCAL.to_vec()
}

#[pyfunction]
fn sdk_units(operation: &str, params: &Bound<'_, PyDict>) -> PyResult<u64> {
    let enabled = |key: &str| -> PyResult<bool> {
        Ok(match params.get_item(key)? {
            Some(value) => value.is_truthy()?,
            None => false,
        })
    };
    let cpu = match params.get_item("device")? {
        Some(value) => value.eq("cpu")?,
        None => true,
    };
    if !LOCAL.contains(&operation) || !cpu {
        return Err(PyValueError::new_err(
            "Only named local CPU commands may be approved",
        ));
    }
    for key in ["network", "paid", "remote", "provider"] {
        if enabled(key)? {
            return Err(PyValueError::new_err(
                "External actions are disabled on this connection",
            ));
        }
    }
    match operation {
        "experiment" => {
            let cap = params
                .get_item("trial_cap")?
                .and_then(|cap| unsigned(&cap))
                .unwrap_or_default();
            if cap == 0 || enabled("dataset")? || enabled("resume")? {
                return Err(PyValueError::new_err("Approve a bounded inline trial grid"));
            }
            Ok(cap)
        }
        "channel" => {
            let count = match params.get_item("prompts")? {
                Some(prompts) => prompts.len()?,
                None => 2,
            };
            if count == 0 {
                return Err(PyValueError::new_err("Empty prompt set"));
            }
            Ok(count as u64)
        }
        "train" if !enabled("max_steps")? || !enabled("max_seconds")? => Err(
            PyValueError::new_err("Training requires step and time caps"),
        ),
        _ => Ok(1),
    }
}

#[pyfunction]
fn sdk_consume(remaining: u64, units: u64, supplied: &str, approved: &str) -> PyResult<u64> {
    remaining
        .checked_sub(units)
        .filter(|_| units > 0 && supplied == approved)
        .ok_or_else(|| PyPermissionError::new_err("Resource or plan mismatch"))
}

#[pyfunction]
fn sdk_job(action: &str, owned: bool, readable: bool, cancel: bool) -> bool {
    match action {
        "read" => owned || readable,
        "status" => owned,
        "cancel" => owned && cancel,
        _ => false,
    }
}

#[pyfunction]
fn sdk_disclose(active: bool, owned: bool, readable: bool, state: &str) -> bool {
    disclose(active, owned || readable, state == "succeeded")
}

#[pyfunction]
fn provider_dispatch(
    calls: u64,
    connected: bool,
    affordable: bool,
    supplied: &str,
    approved: &str,
) -> PyResult<u64> {
    dispatch(
        calls,
        false,
        false,
        connected && affordable && supplied == approved,
    )
    .ok_or_else(|| PyPermissionError::new_err("Disclosure not approved"))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(grant_active, m)?)?;
    m.add_function(wrap_pyfunction!(grant_dispatch, m)?)?;
    m.add_function(wrap_pyfunction!(grant_read, m)?)?;
    m.add_function(wrap_pyfunction!(grant_control, m)?)?;
    m.add_function(wrap_pyfunction!(sdk_operations, m)?)?;
    m.add_function(wrap_pyfunction!(sdk_units, m)?)?;
    m.add_function(wrap_pyfunction!(sdk_consume, m)?)?;
    m.add_function(wrap_pyfunction!(sdk_job, m)?)?;
    m.add_function(wrap_pyfunction!(sdk_disclose, m)?)?;
    m.add_function(wrap_pyfunction!(provider_dispatch, m)?)?;
    Ok(())
}
