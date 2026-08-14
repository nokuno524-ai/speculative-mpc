import pytest
from hypothesis import given, strategies as st
from src.mpc import P, share_secret, reconstruct_secret, Simulator
from src.security_tools import simulate_adversary, verify_detection

def test_shamir_secret_sharing():
    secret = 12345
    n = 5
    t = 3
    shares = share_secret(secret, n, t)
    assert len(shares) == n

    # Reconstruct with exactly t shares
    assert reconstruct_secret(shares[:t]) == secret
    # Reconstruct with all shares
    assert reconstruct_secret(shares) == secret
    # Reconstruct with different subset
    assert reconstruct_secret(shares[1:t+1]) == secret

def test_shamir_edge_cases():
    with pytest.raises(ValueError):
        share_secret(10, n=3, t=5)

    shares = share_secret(0, n=3, t=2) # Secret is 0
    assert reconstruct_secret(shares[:2]) == 0

@given(st.integers(min_value=0, max_value=P-1))
def test_shamir_property(secret):
    shares = share_secret(secret, n=5, t=3)
    assert reconstruct_secret(shares[:3]) == secret

def test_secure_add():
    sim = Simulator(3, 2)
    sim.distribute_shares("x", 10)
    sim.distribute_shares("y", 20)

    for party in sim.parties.values():
        party.secure_add("x", "y", "z")

    assert sim.reconstruct_from_parties("z") == 30

def test_secure_mult():
    sim = Simulator(3, 2)
    sim.distribute_shares("x", 5)
    sim.distribute_shares("y", 6)
    sim.distribute_beaver_triples("t1")

    for party in sim.parties.values():
        party.initiate_secure_mult("x", "y", "t1", "z")

    # Simulate network delivery and finalization
    for party in sim.parties.values():
        party.finalize_secure_mult("t1", "z")

    assert sim.reconstruct_from_parties("z") == 30

def test_speculative_mult():
    sim = Simulator(3, 2)
    x_val = 5
    y_val = 6
    sim.distribute_shares("x", x_val)
    sim.distribute_shares("y", y_val)
    sim.distribute_beaver_triples("t1")

    # We need to guess eps and delta perfectly to test success path easily,
    # or just let it fail and see fallback.
    # Let's test standard finalize path with arbitrary speculation values.
    for party in sim.parties.values():
        party.initiate_secure_mult("x", "y", "t1", "z", spec_eps=0, spec_delta=0)

    for party in sim.parties.values():
        party.finalize_secure_mult("t1", "z")

    assert sim.reconstruct_from_parties("z") == 30

    # Speculation likely failed (spec_success == 0) unless eps/delta were 0.
    for party in sim.parties.values():
        assert "z_spec_success" in party.shares

def test_secure_compare():
    sim = Simulator(3, 2)
    sim.distribute_shares("a", 10)
    sim.distribute_shares("b", 5)

    for party in sim.parties.values():
        party.secure_compare("a", "b", "res")

    assert sim.reconstruct_from_parties("res") == 1

def test_adversary_detection():
    sim = Simulator(5, 3)
    secret = 42
    sim.distribute_shares("secret", secret)

    # Tamper with Party 1's share
    simulate_adversary(sim, 1, "secret", lambda x: (x + 1) % P)

    # Reconstructing with all shares including the bad one should yield wrong result or fail
    detected = verify_detection(sim, "secret", secret)
    assert detected == True
