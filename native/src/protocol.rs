//! Decisions and FP32 framing shared by both ends of a DEEPTRAINER/1 relay.
use crate::contracts::{frame_size, stage_matches, valid_span};
use base64::{engine::general_purpose::STANDARD, Engine};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyInt};

const WIRE_LIMIT: u64 = 128 << 20;

fn overflow() -> PyErr {
    PyValueError::new_err("resource_exhausted: invalid dimensions or size overflow")
}

fn frame(rows: u64, cols: u64) -> PyResult<(u64, u64)> {
    let size = frame_size(rows, cols).ok_or_else(overflow)?;
    // Reject before allocating the destination or adding base64 padding.
    if size > WIRE_LIMIT / 4 * 3 {
        return Err(PyValueError::new_err("Stage payload exceeds 128 MiB"));
    }
    Ok((size, size.div_ceil(3) * 4))
}

#[pyfunction]
fn relay_frame(
    tokens: u64,
    max_positions: u64,
    width: u64,
    vocab: u64,
    last: bool,
    last_only: bool,
) -> PyResult<(u64, u64, u64, u64)> {
    if tokens == 0 || tokens > max_positions.min(128) {
        return Err(PyValueError::new_err(
            "Input exceeds the model context or 128-token limit",
        ));
    }
    let rows = if last && last_only { 1 } else { tokens };
    let cols = if last { vocab } else { width };
    let (size, encoded) = frame(rows, cols)?;
    Ok((rows, cols, size, encoded))
}

// A stage may send only the last logit row, but the decoder still evaluates
// the full prefix. Include every temporary, and never use a wrapping estimate.
#[pyfunction]
fn relay_reservation(
    tokens: u64,
    dimensions: (u64, u64, u64, u64, u64),
    weight_bytes: u64,
    last: bool,
    last_only: bool,
) -> PyResult<(u64, u64, u64)> {
    let (width, vocab, hidden, heads, max_positions) = dimensions;
    let (rows, cols, output, _) =
        relay_frame(tokens, max_positions, width, vocab, last, last_only)?;
    // tokens <= 128 and all dimensions are u64, so intermediates fit in u128.
    let n = u128::from(tokens);
    let scratch = 4
        * n
        * (32 * u128::from(width)
            + 4 * u128::from(hidden)
            + 4 * n * u128::from(heads)
            + if last { u128::from(vocab) } else { 0 });
    let need = u128::from(weight_bytes) + scratch + 8 * u128::from(output);
    let wire = output * 4 / 3 + 1024;
    if wire > WIRE_LIMIT {
        return Err(PyValueError::new_err(format!(
            "resource_exhausted: need {wire} bytes, budget {WIRE_LIMIT} bytes"
        )));
    }
    Ok((rows, cols, u64::try_from(need).map_err(|_| overflow())?))
}

fn finite(data: &[u8]) -> bool {
    // The shape check guarantees a multiple of four bytes.
    data.chunks_exact(4)
        .all(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]).is_finite())
}

#[pyfunction]
fn relay_decode<'py>(
    py: Python<'py>,
    payload: &str,
    rows: u64,
    cols: u64,
) -> PyResult<Bound<'py, PyByteArray>> {
    let (size, encoded) = frame(rows, cols)?;
    if payload.len() as u64 != encoded {
        return Err(PyValueError::new_err("Incorrect encoded tensor size"));
    }
    // This bytearray is owned by the caller. PyTorch can view it without
    // copying a second time or writing into immutable Python bytes.
    PyByteArray::new_with(py, size as usize, |buffer| {
        let written = STANDARD
            .decode_slice(payload, buffer)
            .map_err(|_| PyValueError::new_err("Invalid base64 tensor payload"))?;
        if written != buffer.len() {
            return Err(PyValueError::new_err("Incorrect decoded tensor size"));
        }
        if !finite(buffer) {
            return Err(PyValueError::new_err("Nonfinite tensor payload"));
        }
        Ok(())
    })
}

#[pyfunction]
fn relay_validate(raw: &[u8], rows: u64, cols: u64) -> PyResult<()> {
    if frame_size(rows, cols) != Some(raw.len() as u64) {
        return Err(PyValueError::new_err("Wrong pipeline output shape"));
    }
    if !finite(raw) {
        return Err(PyValueError::new_err("Nonfinite pipeline output"));
    }
    Ok(())
}

#[pyfunction]
fn relay_encode(py: Python<'_>, raw: &[u8], rows: u64, cols: u64) -> PyResult<String> {
    frame(rows, cols)?;
    py.detach(|| {
        relay_validate(raw, rows, cols)?;
        Ok(STANDARD.encode(raw))
    })
}

fn integer(value: &Bound<'_, PyAny>) -> Option<u64> {
    // bool subclasses int in Python. It must never stand for a wire index.
    if value.is_exact_instance_of::<PyInt>() {
        value.extract().ok()
    } else {
        None
    }
}

#[pyfunction]
fn relay_interval(
    index: &Bound<'_, PyAny>,
    count: &Bound<'_, PyAny>,
    start: &Bound<'_, PyAny>,
    stop: &Bound<'_, PyAny>,
    layers: u64,
) -> PyResult<()> {
    let (Some(i), Some(n), Some(a), Some(b)) = (
        integer(index),
        integer(count),
        integer(start),
        integer(stop),
    ) else {
        return Err(PyValueError::new_err("Invalid stage interval"));
    };
    if i >= n || n > 8 || !valid_span(a, b, layers) || (i == 0) != (a == 0) || a < i {
        return Err(PyValueError::new_err("Invalid stage interval"));
    }
    if (b == layers) != (i == n - 1) || layers - b < n - i - 1 {
        return Err(PyValueError::new_err("Invalid stage boundary"));
    }
    Ok(())
}

#[pyfunction]
fn relay_matches(index: u64, observed: &Bound<'_, PyAny>, same_deployment: bool) -> bool {
    integer(observed).is_some_and(|actual| stage_matches(index, actual, same_deployment))
}

// Auxiliary engine/probe commands are dispatched separately. Changes to the
// active model are serialized by the host lock around this decision and I/O.
#[pyfunction]
fn relay_action(
    path: &str,
    active: bool,
    recovering: bool,
    same_deployment: bool,
    index: u64,
    observed: &Bound<'_, PyAny>,
) -> PyResult<&'static str> {
    if path == "/v1/activate" {
        if active && recovering {
            return Err(PyValueError::new_err("Recovery requires an idle client"));
        }
        return Ok("activate");
    }
    if !active || !same_deployment {
        return Err(PyValueError::new_err("Deployment is not active"));
    }
    if path == "/v1/unload" {
        return Ok("unload");
    }
    if path != "/v1/forward" || !relay_matches(index, observed, same_deployment) {
        return Err(PyValueError::new_err("Wrong request or pipeline stage"));
    }
    Ok("forward")
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(relay_frame, m)?)?;
    m.add_function(wrap_pyfunction!(relay_reservation, m)?)?;
    m.add_function(wrap_pyfunction!(relay_validate, m)?)?;
    m.add_function(wrap_pyfunction!(relay_encode, m)?)?;
    m.add_function(wrap_pyfunction!(relay_decode, m)?)?;
    m.add_function(wrap_pyfunction!(relay_interval, m)?)?;
    m.add_function(wrap_pyfunction!(relay_matches, m)?)?;
    m.add_function(wrap_pyfunction!(relay_action, m)?)?;
    Ok(())
}
