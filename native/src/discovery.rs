//! Local multicast discovery protocol parsing, reply encoding, and host ordering.
//!
//! Host rows are represented as `(name, url, fingerprint)` tuples:
//! - `discovery_hosts` deduplicates by `fingerprint` (index `2`) with **first-seen wins**
//!   semantics, keeping the initial `(name, url, fingerprint)` entry for each unique
//!   fingerprint and preserving first-seen order prior to sorting.
//! - The deduplicated rows are then **stably** sorted by `(name, url)` (indices `0`, `1`).
//!   `fingerprint` is intentionally excluded from the sort key, so distinct fingerprints
//!   sharing an identical `(name, url)` preserve their first-seen relative order rather
//!   than being tie-broken by `fingerprint`.

use std::collections::HashSet;
use std::net::Ipv4Addr;

use pyo3::prelude::*;
use pyo3::types::PyBytes;

const QUERY: &[u8] = b"DEEPTRAINER/1 FIND ";
const REPLY: &[u8] = b"DEEPTRAINER/1 HERE ";
const MAX_REPLY_LEN: usize = 192;
const NONCE_LEN: usize = 32;
const PIN_LEN: usize = 64;
const MAX_NAME_LEN: usize = 64;

fn is_lower_hex(bytes: &[u8], expected_len: usize) -> bool {
    bytes.len() == expected_len && bytes.iter().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_valid_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= MAX_NAME_LEN
        && bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

fn is_valid_port_str(port: &str) -> bool {
    let bytes = port.as_bytes();
    if bytes.is_empty() || bytes.len() > 5 || !matches!(bytes[0], b'1'..=b'9') {
        return false;
    }
    if !bytes[1..].iter().all(u8::is_ascii_digit) {
        return false;
    }
    port.parse::<u16>().is_ok()
}

fn parse_ipv4_cidr(network: &str) -> Option<(u32, u32)> {
    let (addr_str, prefix_str) = network.split_once('/')?;
    if prefix_str.is_empty()
        || prefix_str.len() > 2
        || (prefix_str.len() > 1 && prefix_str.starts_with('0'))
        || !prefix_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let prefix: u32 = prefix_str.parse().ok()?;
    if prefix > 32 {
        return None;
    }
    let net_addr: Ipv4Addr = addr_str.parse().ok()?;
    let mask = if prefix == 0 {
        0u32
    } else {
        u32::MAX << (32 - prefix)
    };
    let net_bits = u32::from(net_addr);
    if (net_bits & !mask) != 0 {
        return None;
    }
    Some((net_bits, mask))
}

fn decode_reply(
    packet: &[u8],
    nonce: &[u8],
    address: &str,
    network: &str,
) -> Option<(String, String, String)> {
    if packet.len() > MAX_REPLY_LEN || nonce.is_empty() {
        return None;
    }
    let body = packet
        .strip_prefix(REPLY)?
        .strip_prefix(nonce)?
        .strip_prefix(b" ")?;
    let ip: Ipv4Addr = address.parse().ok()?;
    let (net_bits, mask) = parse_ipv4_cidr(network)?;
    if (u32::from(ip) & mask) != net_bits {
        return None;
    }
    if !body.is_ascii() {
        return None;
    }
    let body_str = std::str::from_utf8(body).ok()?;
    let mut parts = body_str.split(' ');
    let port = parts.next()?;
    let pin = parts.next()?;
    let name = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    if is_valid_name(name) && is_lower_hex(pin.as_bytes(), PIN_LEN) && is_valid_port_str(port) {
        Some((
            name.to_owned(),
            format!("https://{address}:{port}"),
            pin.to_owned(),
        ))
    } else {
        None
    }
}

fn encode_reply(packet: &[u8], port: u16, fingerprint: &str, name: &str) -> Option<Vec<u8>> {
    let nonce = packet.strip_prefix(QUERY)?;
    if port == 0
        || !is_lower_hex(nonce, NONCE_LEN)
        || !is_lower_hex(fingerprint.as_bytes(), PIN_LEN)
        || !is_valid_name(name)
    {
        return None;
    }
    let port_str = port.to_string();
    let total_len =
        REPLY.len() + nonce.len() + 1 + port_str.len() + 1 + fingerprint.len() + 1 + name.len();
    debug_assert!(total_len <= MAX_REPLY_LEN);
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(REPLY);
    out.extend_from_slice(nonce);
    out.push(b' ');
    out.extend_from_slice(port_str.as_bytes());
    out.push(b' ');
    out.extend_from_slice(fingerprint.as_bytes());
    out.push(b' ');
    out.extend_from_slice(name.as_bytes());
    Some(out)
}

fn dedup_and_sort_hosts(rows: Vec<(String, String, String)>) -> Vec<(String, String, String)> {
    let mut seen = HashSet::with_capacity(rows.len());
    let mut unique = Vec::with_capacity(rows.len());
    for row in rows {
        if seen.insert(row.2.clone()) {
            unique.push(row);
        }
    }
    unique.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
    unique
}

#[pyfunction]
fn parse_reply(
    packet: &[u8],
    nonce: &[u8],
    address: &str,
    network: &str,
) -> Option<(String, String, String)> {
    decode_reply(packet, nonce, address, network)
}

#[pyfunction]
fn discovery_reply<'py>(
    py: Python<'py>,
    packet: &[u8],
    port: u16,
    fingerprint: &str,
    name: &str,
) -> Option<Bound<'py, PyBytes>> {
    encode_reply(packet, port, fingerprint, name).map(|bytes| PyBytes::new(py, &bytes))
}

#[pyfunction]
fn discovery_hosts(rows: Vec<(String, String, String)>) -> Vec<(String, String, String)> {
    dedup_and_sort_hosts(rows)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(parse_reply, m)?)?;
    m.add_function(wrap_pyfunction!(discovery_reply, m)?)?;
    m.add_function(wrap_pyfunction!(discovery_hosts, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const VALID_NONCE: &[u8] = b"0123456789abcdef0123456789abcdef";
    const VALID_PIN: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    fn make_reply(nonce: &[u8], port: &str, pin: &str, name: &str) -> Vec<u8> {
        let mut pkt = Vec::new();
        pkt.extend_from_slice(REPLY);
        pkt.extend_from_slice(nonce);
        pkt.push(b' ');
        pkt.extend_from_slice(port.as_bytes());
        pkt.push(b' ');
        pkt.extend_from_slice(pin.as_bytes());
        pkt.push(b' ');
        pkt.extend_from_slice(name.as_bytes());
        pkt
    }

    #[test]
    fn parse_reply_valid_and_boundaries() {
        let pkt = make_reply(VALID_NONCE, "8443", VALID_PIN, "Workstation_01.local-a");
        assert_eq!(
            decode_reply(&pkt, VALID_NONCE, "192.168.1.42", "192.168.1.0/24"),
            Some((
                "Workstation_01.local-a".to_owned(),
                "https://192.168.1.42:8443".to_owned(),
                VALID_PIN.to_owned(),
            ))
        );

        let min_port = make_reply(VALID_NONCE, "1", VALID_PIN, "a");
        assert_eq!(
            decode_reply(&min_port, VALID_NONCE, "172.31.255.254", "172.16.0.0/12"),
            Some((
                "a".to_owned(),
                "https://172.31.255.254:1".to_owned(),
                VALID_PIN.to_owned(),
            ))
        );

        let max_name = "Z".repeat(64);
        let max_port = make_reply(VALID_NONCE, "65535", VALID_PIN, &max_name);
        assert_eq!(
            decode_reply(&max_port, VALID_NONCE, "10.0.0.5", "10.0.0.5/32"),
            Some((
                max_name.clone(),
                "https://10.0.0.5:65535".to_owned(),
                VALID_PIN.to_owned(),
            ))
        );

        // /0 matches any valid IPv4 address.
        assert!(decode_reply(&max_port, VALID_NONCE, "127.0.0.1", "0.0.0.0/0").is_some());

        // Exact 192-byte limit accepted; 193 bytes rejected.
        let overhead = make_reply(b"", "65535", VALID_PIN, &max_name).len();
        let nonce_at_limit = vec![b'a'; MAX_REPLY_LEN - overhead];
        let pkt_192 = make_reply(&nonce_at_limit, "65535", VALID_PIN, &max_name);
        assert_eq!(pkt_192.len(), 192);
        assert!(decode_reply(&pkt_192, &nonce_at_limit, "10.0.0.1", "10.0.0.0/8").is_some());

        let nonce_over_limit = vec![b'a'; nonce_at_limit.len() + 1];
        let pkt_193 = make_reply(&nonce_over_limit, "65535", VALID_PIN, &max_name);
        assert_eq!(pkt_193.len(), 193);
        assert!(decode_reply(&pkt_193, &nonce_over_limit, "10.0.0.1", "10.0.0.0/8").is_none());
    }

    #[test]
    fn parse_reply_rejections() {
        let valid = make_reply(VALID_NONCE, "8443", VALID_PIN, "node-1");

        // Wrong nonce / empty nonce / wrong header.
        let other_nonce = b"fedcba9876543210fedcba9876543210";
        assert!(decode_reply(&valid, other_nonce, "192.168.1.5", "192.168.1.0/24").is_none());
        assert!(decode_reply(&valid, b"", "192.168.1.5", "192.168.1.0/24").is_none());
        let empty_nonce_pkt = make_reply(b"", "8443", VALID_PIN, "node-1");
        assert!(decode_reply(&empty_nonce_pkt, b"", "192.168.1.5", "192.168.1.0/24").is_none());
        let bad_header = format!("DEEPTRAINER/1 FIND {} 8443 {} node-1", "0".repeat(32), VALID_PIN);
        assert!(decode_reply(
            bad_header.as_bytes(),
            &[b'0'; 32],
            "192.168.1.5",
            "192.168.1.0/24"
        )
        .is_none());

        // Subnet and address/CIDR rejections.
        assert!(decode_reply(&valid, VALID_NONCE, "192.168.2.5", "192.168.1.0/24").is_none());
        assert!(decode_reply(&valid, VALID_NONCE, "172.32.0.1", "172.16.0.0/12").is_none());
        assert!(decode_reply(&valid, VALID_NONCE, "not-an-ip", "192.168.1.0/24").is_none());
        assert!(decode_reply(&valid, VALID_NONCE, "192.168.1.05", "192.168.1.0/24").is_none());
        assert!(decode_reply(&valid, VALID_NONCE, "192.168.1.5", "192.168.1.0").is_none());
        assert!(decode_reply(&valid, VALID_NONCE, "192.168.1.5", "192.168.1.0/33").is_none());
        assert!(decode_reply(&valid, VALID_NONCE, "192.168.1.5", "192.168.1.0/08").is_none());
        assert!(decode_reply(&valid, VALID_NONCE, "192.168.1.5", "192.168.1.5/24").is_none());

        // Exact 3-field space-delimited body and ASCII requirement.
        let mut trailing_space = valid.clone();
        trailing_space.push(b' ');
        assert!(decode_reply(
            &trailing_space,
            VALID_NONCE,
            "192.168.1.5",
            "192.168.1.0/24"
        )
        .is_none());
        let extra_field = make_reply(VALID_NONCE, "8443", VALID_PIN, "node-1 extra");
        assert!(decode_reply(&extra_field, VALID_NONCE, "192.168.1.5", "192.168.1.0/24").is_none());
        let double_space = format!(
            "DEEPTRAINER/1 HERE {}  8443 {} node-1",
            "0".repeat(32),
            VALID_PIN
        );
        assert!(decode_reply(
            double_space.as_bytes(),
            &[b'0'; 32],
            "192.168.1.5",
            "192.168.1.0/24"
        )
        .is_none());
        let missing_name = format!("DEEPTRAINER/1 HERE {} 8443 {}", "0".repeat(32), VALID_PIN);
        assert!(decode_reply(
            missing_name.as_bytes(),
            &[b'0'; 32],
            "192.168.1.5",
            "192.168.1.0/24"
        )
        .is_none());
        let mut non_ascii = make_reply(VALID_NONCE, "8443", VALID_PIN, "node");
        non_ascii.push(0x80);
        assert!(decode_reply(&non_ascii, VALID_NONCE, "192.168.1.5", "192.168.1.0/24").is_none());

        // Port bounds and format.
        for bad_port in ["0", "0443", "65536", "100000", "-1", "+80", "abc", ""] {
            let pkt = make_reply(VALID_NONCE, bad_port, VALID_PIN, "node-1");
            assert!(
                decode_reply(&pkt, VALID_NONCE, "192.168.1.5", "192.168.1.0/24").is_none(),
                "expected port {bad_port:?} to be rejected"
            );
        }

        // PIN format (lowercase 64 hex only).
        let upper_pin = VALID_PIN.to_uppercase();
        let short_pin = &VALID_PIN[..63];
        let long_pin = format!("{VALID_PIN}0");
        let bad_char_pin = format!("g{}", &VALID_PIN[1..]);
        for bad_pin in [
            upper_pin.as_str(),
            short_pin,
            long_pin.as_str(),
            bad_char_pin.as_str(),
        ] {
            let pkt = make_reply(VALID_NONCE, "8443", bad_pin, "node-1");
            assert!(decode_reply(&pkt, VALID_NONCE, "192.168.1.5", "192.168.1.0/24").is_none());
        }

        // Name format ([a-zA-Z0-9_.-]{1,64}).
        let long_name = "a".repeat(65);
        for bad_name in ["", long_name.as_str(), "node\n", "node/1", "node:1", "höst"] {
            let pkt = make_reply(VALID_NONCE, "8443", VALID_PIN, bad_name);
            assert!(
                decode_reply(&pkt, VALID_NONCE, "192.168.1.5", "192.168.1.0/24").is_none(),
                "expected name {bad_name:?} to be rejected"
            );
        }
    }

    #[test]
    fn discovery_reply_encoding_roundtrip_and_rejections() {
        let mut query = Vec::new();
        query.extend_from_slice(QUERY);
        query.extend_from_slice(VALID_NONCE);

        let encoded = encode_reply(&query, 8752, VALID_PIN, "Studio-Mac_01.local")
            .expect("valid query should encode");
        assert_eq!(
            encoded,
            make_reply(VALID_NONCE, "8752", VALID_PIN, "Studio-Mac_01.local")
        );
        assert_eq!(
            decode_reply(&encoded, VALID_NONCE, "192.168.1.10", "192.168.1.0/24"),
            Some((
                "Studio-Mac_01.local".to_owned(),
                "https://192.168.1.10:8752".to_owned(),
                VALID_PIN.to_owned(),
            ))
        );

        // Invalid queries.
        assert!(encode_reply(
            b"DEEPTRAINER/1 HERE 0123456789abcdef0123456789abcdef",
            8752,
            VALID_PIN,
            "box"
        )
        .is_none());
        assert!(encode_reply(
            b"DEEPTRAINER/1 FIND 0123456789abcdef0123456789abcde",
            8752,
            VALID_PIN,
            "box"
        )
        .is_none());
        assert!(encode_reply(
            b"DEEPTRAINER/1 FIND 0123456789abcdef0123456789abcdef0",
            8752,
            VALID_PIN,
            "box"
        )
        .is_none());
        assert!(encode_reply(
            b"DEEPTRAINER/1 FIND 0123456789ABCDEF0123456789abcdef",
            8752,
            VALID_PIN,
            "box"
        )
        .is_none());
        let mut trailing_nl = query.clone();
        trailing_nl.push(b'\n');
        assert!(encode_reply(&trailing_nl, 8752, VALID_PIN, "box").is_none());

        // Invalid responder identity arguments.
        assert!(encode_reply(&query, 0, VALID_PIN, "box").is_none());
        assert!(encode_reply(&query, 8752, &VALID_PIN.to_uppercase(), "box").is_none());
        assert!(encode_reply(&query, 8752, &VALID_PIN[..63], "box").is_none());
        assert!(encode_reply(&query, 8752, VALID_PIN, "").is_none());
        assert!(encode_reply(&query, 8752, VALID_PIN, &"x".repeat(65)).is_none());
        assert!(encode_reply(&query, 8752, VALID_PIN, "bad name").is_none());
    }

    #[test]
    fn discovery_hosts_dedup_sort_and_tie_stability() {
        assert!(dedup_and_sort_hosts(Vec::new()).is_empty());

        let rows = vec![
            (
                "beta".to_owned(),
                "https://10.0.0.2:8443".to_owned(),
                "fp-dup".to_owned(),
            ),
            // Duplicate fingerprint with earlier (name, url) must be ignored (first-seen wins).
            (
                "aaa".to_owned(),
                "https://10.0.0.1:8443".to_owned(),
                "fp-dup".to_owned(),
            ),
            // Identical (name, url) with distinct fingerprints must keep first-seen order.
            (
                "alpha".to_owned(),
                "https://10.0.0.1:8443".to_owned(),
                "fp-z".to_owned(),
            ),
            (
                "alpha".to_owned(),
                "https://10.0.0.1:8443".to_owned(),
                "fp-a".to_owned(),
            ),
            (
                "alpha".to_owned(),
                "https://10.0.0.1:10000".to_owned(),
                "fp-port".to_owned(),
            ),
        ];

        let out = dedup_and_sort_hosts(rows);
        assert_eq!(
            out,
            vec![
                (
                    "alpha".to_owned(),
                    "https://10.0.0.1:10000".to_owned(),
                    "fp-port".to_owned(),
                ),
                (
                    "alpha".to_owned(),
                    "https://10.0.0.1:8443".to_owned(),
                    "fp-z".to_owned(),
                ),
                (
                    "alpha".to_owned(),
                    "https://10.0.0.1:8443".to_owned(),
                    "fp-a".to_owned(),
                ),
                (
                    "beta".to_owned(),
                    "https://10.0.0.2:8443".to_owned(),
                    "fp-dup".to_owned(),
                ),
            ]
        );
    }
}
