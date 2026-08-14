# Speculative Multi-Party Computation (MPC)

This repository contains a framework for evaluating **Speculative Multi-Party Computation**, exploring speculative execution techniques applied to secure MPC protocols to significantly reduce round latency.

## Background

Multi-Party Computation (MPC) allows multiple parties to jointly compute functions over their inputs while keeping those inputs private. Traditional MPC protocols, particularly those based on secret sharing (like BGW, GMW), suffer from high latency due to the round complexity required for non-linear operations like secure multiplication.

This project implements a speculative execution strategy. By predicting the intermediate values (e.g., the randomized broadcast values in Beaver triple multiplications), parties can proceed with computation paths speculatively, combining multiple sequential operations into a single network round trip. If predictions are correct, wall-clock time is vastly reduced.

## Protocol Implementation

The core cryptographic primitives are implemented in `src/mpc.py`:
- **Shamir's Secret Sharing**: Threshold secret sharing over a large prime field (P = 2**127 - 1) utilizing cryptographically secure randomness.
- **Secure Addition**: Zero-communication local addition of shared secrets.
- **Secure Multiplication (Beaver Triples)**: Multi-party multiplication requiring network communication.
- **Speculative Multiplication**: A variation that takes prediction values (`eps`, `delta`) to compute future state, rolling back if the true broadcast values mismatch.

## Security Model

- **Semi-Honest vs Malicious**: The base framework assumes a semi-honest (honest-but-curious) model where parties follow the protocol but try to learn information from the transcript.
- **Adversary Simulation**: We provide tools (`src/security_tools.py`) to inject malicious behavior (tampering with shares) to verify that such behavior either disrupts the protocol noticeably or can be detected with robust verification (like MACs).
- **Information Leakage**: The tools also include statistical checks (Chi-Square uniformity tests) to ensure that shared intermediate values are indistinguishable from random noise, confirming zero knowledge leakage.

## Setup

```bash
uv venv .venv && source .venv/bin/activate
uv pip install pytest hypothesis scipy
```

## Usage and Benchmarking

To test the security properties and correctness:
```bash
python -m pytest tests/test_mpc.py -v
```

To run performance benchmarks comparing the round complexity of Standard MPC vs Speculative MPC:
```bash
python -m src.benchmark
```

## Performance Characteristics

Speculative execution reduces the round complexity of sequential multiplications from `O(N)` to `O(1)` (where `N` is the depth of the multiplication circuit), at the cost of requiring accurate predictive models and handling potential rollbacks. The framework provides utilities to track communication overhead (bytes) and latency (rounds) across execution flows.
