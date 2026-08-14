from src.mpc import Simulator
from src.security_tools import profile_protocol
import time

@profile_protocol
def standard_mpc_workflow(simulator: Simulator, operations: int):
    """
    Simulates a standard MPC workflow with sequential secure multiplications.
    Each multiplication requires a round of communication.
    """
    simulator.distribute_shares("x", 5)

    for i in range(operations):
        simulator.distribute_shares(f"y_{i}", i+1)
        simulator.distribute_beaver_triples(f"t_{i}")

        # Initiate
        for party in simulator.parties.values():
            party.initiate_secure_mult("x", f"y_{i}", f"t_{i}", f"z_{i}")

        simulator.increment_round() # Network delivery round

        # Finalize
        for party in simulator.parties.values():
            party.finalize_secure_mult(f"t_{i}", f"z_{i}")

        # Use result in next operation
        for party in simulator.parties.values():
            party.shares["x"] = party.shares[f"z_{i}"]

    return simulator.reconstruct_from_parties("x")

@profile_protocol
def speculative_mpc_workflow(simulator: Simulator, operations: int):
    """
    Simulates a speculative MPC workflow where multiple operations are initiated
    in parallel by predicting intermediate results, saving round complexity.
    """
    simulator.distribute_shares("x", 5)

    # Predict all intermediate "x" values to initiate all mults at once
    # In a real scenario, these predictions would come from a model.
    # Here we just use dummy predictions for benchmarking the structural speedup.

    for i in range(operations):
        simulator.distribute_shares(f"y_{i}", i+1)
        simulator.distribute_beaver_triples(f"t_{i}")

        # Initiate all speculatively without waiting for previous finalizations
        for party in simulator.parties.values():
            party.initiate_secure_mult("x", f"y_{i}", f"t_{i}", f"z_{i}", spec_eps=0, spec_delta=0)

    simulator.increment_round() # A single network round for all operations!

    for i in range(operations):
        for party in simulator.parties.values():
            party.finalize_secure_mult(f"t_{i}", f"z_{i}")

    return simulator.reconstruct_from_parties(f"z_{operations-1}")

def run_benchmarks():
    print("--- Running Benchmarks ---")
    operations = 50
    num_parties = 3
    threshold = 2

    sim_std = Simulator(num_parties, threshold)
    _, metrics_std = standard_mpc_workflow(sim_std, operations)

    sim_spec = Simulator(num_parties, threshold)
    _, metrics_spec = speculative_mpc_workflow(sim_spec, operations)

    print("\n[Standard MPC]")
    print(f"Time (sec): {metrics_std['execution_time_sec']:.4f}")
    print(f"Rounds: {metrics_std['rounds_used']}")
    print(f"Comm Overhead (bytes approx): {metrics_std['communication_overhead_bytes']}")

    print("\n[Speculative MPC]")
    print(f"Time (sec): {metrics_spec['execution_time_sec']:.4f}")
    print(f"Rounds: {metrics_spec['rounds_used']}")
    print(f"Comm Overhead (bytes approx): {metrics_spec['communication_overhead_bytes']}")

    print("\n[Speedup]")
    if metrics_spec['execution_time_sec'] > 0:
        speedup = metrics_std['execution_time_sec'] / metrics_spec['execution_time_sec']
        print(f"Latency improvement factor: {speedup:.2f}x")
    print(f"Round complexity reduction: {metrics_std['rounds_used'] - metrics_spec['rounds_used']} rounds")

if __name__ == "__main__":
    run_benchmarks()
