import time
import functools
from collections import Counter
from typing import List, Tuple, Callable, Any, Dict
from scipy.stats import chisquare # type: ignore
from src.mpc import P, Simulator, Party

def check_information_leakage(shares: List[int], expected_uniform: bool = True) -> Dict[str, Any]:
    """
    Performs statistical tests on a list of shares to detect information leakage.
    If expected_uniform is True, the shares should look like uniform noise.
    Uses a simple Chi-square test (bucketing values) for uniformity.
    """
    # For large fields, we bucket the values to perform the Chi-square test
    num_buckets = 10
    bucket_size = P // num_buckets

    buckets = [0] * num_buckets
    for share in shares:
        bucket_idx = min(share // bucket_size, num_buckets - 1)
        buckets[bucket_idx] += 1

    expected_freq = len(shares) / num_buckets
    expected = [expected_freq] * num_buckets

    # We only run the test if we have enough samples
    if len(shares) < num_buckets * 5:
        return {"error": "Not enough samples for a reliable test."}

    chi2_stat, p_value = chisquare(buckets, f_exp=expected)

    # Null hypothesis: data is uniformly distributed
    # If p_value < 0.05, we reject the null hypothesis (i.e., it might not be uniform)
    is_uniform = p_value >= 0.05

    return {
        "chi2_stat": chi2_stat,
        "p_value": p_value,
        "is_uniform": is_uniform,
        "leakage_detected": expected_uniform and not is_uniform
    }

def simulate_adversary(simulator: Simulator, malicious_party_id: int, target_var: str, tamper_func: Callable[[int], int]):
    """
    Simulates a malicious adversary by tampering with a specific party's share of a variable.
    """
    party = simulator.parties.get(malicious_party_id)
    if not party:
        raise ValueError(f"Party {malicious_party_id} not found.")

    if target_var in party.shares:
        original_share = party.shares[target_var]
        party.shares[target_var] = tamper_func(original_share)
        return True
    return False

def verify_detection(simulator: Simulator, target_var: str, expected_secret: int) -> bool:
    """
    Verifies if tampering is detected during reconstruction.
    In a threshold scheme (t-of-n), if all n shares are used and one is tampered with,
    reconstruction will either fail (if we use error detection like MACs or over-sampling)
    or produce the wrong result.
    Here we simply check if the reconstructed result deviates from the expected secret,
    which serves as a basic check for tampering impact.
    """
    try:
        # Try to reconstruct using all shares to see the effect of tampering
        all_shares = []
        for i, party in simulator.parties.items():
            if target_var in party.shares:
                all_shares.append((i, party.shares[target_var]))

        # If we use exactly threshold shares, we might miss the tampered one,
        # or if we include it, we get the wrong answer.
        from src.mpc import reconstruct_secret
        reconstructed = reconstruct_secret(all_shares[:simulator.threshold])
        return reconstructed != expected_secret
    except Exception:
        # Reconstruction failed, tampering detected
        return True

def profile_protocol(func: Callable) -> Callable:
    """
    Decorator to profile the execution of an MPC protocol function.
    Tracks execution time, rounds, and communication overhead.
    Assumes the first argument of the function is a Simulator object.
    """
    @functools.wraps(func)
    def wrapper(simulator: Simulator, *args, **kwargs):
        start_time = time.time()
        start_rounds = simulator.rounds
        start_comm = simulator.communication_overhead

        result = func(simulator, *args, **kwargs)

        end_time = time.time()
        end_rounds = simulator.rounds
        end_comm = simulator.communication_overhead

        metrics = {
            "execution_time_sec": end_time - start_time,
            "rounds_used": end_rounds - start_rounds,
            "communication_overhead_bytes": end_comm - start_comm
        }

        return result, metrics
    return wrapper
