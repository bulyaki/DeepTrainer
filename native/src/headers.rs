//! Read only the length prefix and bounded SafeTensors JSON from an open snapshot.
use crate::contracts::{product, valid_range};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value};
use std::fmt;

const LIMIT: u64 = i64::MAX as u64;
const MAX_HEADER: u64 = 32 << 20;

// Deserializing straight into Value would silently retain the last duplicate.
// Traverse nested objects too, including metadata and unrecognized extension fields.
struct Strict(Value);

impl<'de> Deserialize<'de> for Strict {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        d.deserialize_any(JsonVisitor)
    }
}

struct JsonVisitor;

impl<'de> Visitor<'de> for JsonVisitor {
    type Value = Strict;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a SafeTensors JSON value")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut source: A) -> Result<Strict, A::Error> {
        let mut map = Map::new();
        while let Some(key) = source.next_key::<String>()? {
            if map.contains_key(&key) {
                return Err(de::Error::custom(format!("duplicate key {key}")));
            }
            map.insert(key, source.next_value::<Strict>()?.0);
        }
        Ok(Strict(Value::Object(map)))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut source: A) -> Result<Strict, A::Error> {
        let mut items = Vec::new();
        while let Some(item) = source.next_element::<Strict>()? {
            items.push(item.0);
        }
        Ok(Strict(Value::Array(items)))
    }

    fn visit_str<E>(self, v: &str) -> Result<Strict, E> {
        Ok(Strict(v.into()))
    }

    fn visit_i64<E>(self, v: i64) -> Result<Strict, E> {
        Ok(Strict(v.into()))
    }

    fn visit_u64<E>(self, v: u64) -> Result<Strict, E> {
        Ok(Strict(v.into()))
    }

    fn visit_f64<E>(self, v: f64) -> Result<Strict, E> {
        Ok(Strict(v.into()))
    }

    fn visit_bool<E>(self, v: bool) -> Result<Strict, E> {
        Ok(Strict(v.into()))
    }

    fn visit_unit<E>(self) -> Result<Strict, E> {
        Ok(Strict(Value::Null))
    }
}

fn width(dtype: &str) -> Option<u64> {
    match dtype {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => Some(1),
        "I16" | "U16" | "F16" | "BF16" => Some(2),
        "U32" | "I32" | "F32" => Some(4),
        "U64" | "I64" | "F64" => Some(8),
        _ => None,
    }
}

#[pyfunction]
fn safetensors_header<'py>(
    stream: &Bound<'py, PyAny>,
    name: &str,
    size: u64,
    cap: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let py = stream.py();
    let error = |message: &str| PyValueError::new_err(format!("{name}: {message}"));
    let bad_length = || error("truncated or oversized SafeTensors header");
    let prefix = stream.call_method1("read", (8,))?;
    let bytes: [u8; 8] = prefix
        .cast::<PyBytes>()?
        .as_bytes()
        .try_into()
        .map_err(|_| bad_length())?;
    let length = u64::from_le_bytes(bytes);
    if length == 0 || length > cap.min(MAX_HEADER).min(size.saturating_sub(8)) {
        return Err(bad_length());
    }
    let raw = stream.call_method1("read", (length,))?;
    let header = raw.cast::<PyBytes>()?.as_bytes();
    if header.len() as u64 != length {
        return Err(bad_length());
    }
    let Strict(doc) = serde_json::from_slice(header).map_err(|e| error(&e.to_string()))?;
    let object = doc
        .as_object()
        .ok_or_else(|| error("expected JSON object"))?;
    if let Some(meta) = object.get("__metadata__") {
        if !meta
            .as_object()
            .is_some_and(|m| m.values().all(Value::is_string))
        {
            return Err(error("invalid metadata"));
        }
    }

    let start = 8 + length;
    let capacity = size - start;
    let entries = PyDict::new(py);
    let mut ranges = Vec::with_capacity(object.len());
    for (key, descriptor) in object {
        if key == "__metadata__" {
            continue;
        }
        let invalid = |msg: &str| error(&format!("{key}: {msg}"));
        if key.is_empty() || !descriptor.is_object() {
            return Err(invalid("invalid tensor descriptor"));
        }
        let dtype = descriptor["dtype"].as_str().unwrap_or("None");
        let item_size =
            width(dtype).ok_or_else(|| invalid(&format!("unsupported dtype {dtype}")))?;
        let dims = descriptor["shape"]
            .as_array()
            .filter(|a| a.len() <= 64)
            .ok_or_else(|| invalid("invalid dimensions"))?;
        let shape = dims
            .iter()
            .map(|x| x.as_u64().filter(|d| *d <= LIMIT))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| invalid("invalid dimensions"))?;
        // A zero axis cancels even a very large preceding product. Scalars have one element.
        let overflow = || invalid("dimension product overflow");
        let elements = if shape.contains(&0) {
            0
        } else {
            shape
                .iter()
                .copied()
                .try_fold(1, product)
                .ok_or_else(overflow)?
        };
        let byte_count = product(elements, item_size)
            .filter(|n| *n <= LIMIT)
            .ok_or_else(overflow)?;
        let offsets = descriptor["data_offsets"]
            .as_array()
            .filter(|v| v.len() == 2)
            .ok_or_else(|| invalid("invalid offsets"))?;
        let left = offsets[0]
            .as_u64()
            .ok_or_else(|| invalid("invalid offsets"))?;
        let right = offsets[1]
            .as_u64()
            .ok_or_else(|| invalid("invalid offsets"))?;
        if !valid_range(left, right, capacity, byte_count) {
            return Err(invalid("invalid byte range for shape and dtype"));
        }
        ranges.push((left, right, key));
        let record = PyDict::new(py);
        record.set_item("file", name)?;
        record.set_item("shape", shape)?;
        record.set_item("dtype", dtype)?;
        record.set_item("offset", start + left)?;
        record.set_item("bytes", byte_count)?;
        record.set_item("elements", elements)?;
        record.set_item("storage_id", key)?;
        entries.set_item(key, record)?;
    }

    // Sort a separate index so the returned inventory retains on-disk order.
    ranges.sort_unstable();
    let mut end = 0;
    for (left, right, key) in ranges {
        if left != end {
            return Err(error(&format!("{key} overlapping or discontinuous range")));
        }
        end = right;
    }
    if entries.is_empty() || end != capacity {
        return Err(error("empty or incomplete payload"));
    }
    Ok(entries)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(safetensors_header, m)?)
}
