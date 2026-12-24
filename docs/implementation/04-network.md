# DT-04 · Network discovery and distribution

The same desktop can control a cluster or host an inference stage. A paired peer must be identifiable before weights leave the controller.

## Software requirements

**DT-04-R1** Use opt-in Bonjour discovery and manual addressing including IPv6. Retain the existing IPv4 discovery path for compatibility. Advertising must not disclose secrets.

**DT-04-R2** Require explicit peer trust, certificate pinning and authentication. Support pairing without manually typing a fingerprint and token. Show availability, memory, disk limits, network throughput and serving state.

**DT-04-R3** Use measured resources to plan and verify placement. Display transfers, stage progress, activation movement, failures, retry and unload. Do not treat aggregate memory as usable capacity. Quitting or stopping hosting must release the listener.

## Implementation order

1. Extend discovery and endpoint parsing. Wire the host dialog and controller to the same protocol. Keep secret-bearing invitations local and validate imported addresses.

2. Use existing probe, placement, stage transfer and inference jobs. Check feasibility before deployment, validate peers and stages and preserve failure information.

3. Test loopback and IPv6, malformed and stale invitations, stopped hosts and rejected authentication. Exercise controller and headless interoperability.

## Implementation details

**Trust and discovery.** Advertise the selected interface through `bonjour.py` where supported and keep manual pairing available. In `pairing.py`, require a literal unicast address, HTTPS, certificate pin, credential and ten-minute import window. Check expiry before saving a peer. Discovery metadata never grants control. Reset the identity to invalidate existing credentials.

**Placement and recovery.** Obtain resource and serving state from each authenticated host. Validate storage and memory during preflight in `placement.py`. Transfer only missing artifacts, activate stages in manifest order, pass residuals across boundaries and compare with the local result. When a peer loses its stage, stop the request and restore that stage before retry. Do not infer readiness from a discovery advertisement.

**Verification.** Run `tests/test_pairing.py`, `tests/test_fleet.py`, `tests/test_network_host.py`, `tests/test_distributed.py` and `tests/test_placement.py`. Record prediction error, transferred bytes and cleanup on two hosts. A tunneled execution verifies the protocol separately from multicast reachability.

## Acceptance

- Compare single-computer and multi-stage outputs for the same inputs. Show progress and failure recovery. Distinguish local sockets from physical network evidence.

- Verify no listener starts before consent, and stop prevents new requests.
