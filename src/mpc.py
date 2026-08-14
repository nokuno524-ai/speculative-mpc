import secrets
from typing import List, Tuple, Dict, Any

P = 2**127 - 1

def generate_random_polynomial(secret: int, degree: int) -> List[int]:
    """Generates a random polynomial of given degree with the secret as the constant term."""
    coeffs = [secret]
    for _ in range(degree):
        coeffs.append(secrets.randbelow(P))
    return coeffs

def evaluate_polynomial(coeffs: List[int], x: int) -> int:
    """Evaluates the polynomial at a given point x over field P."""
    result = 0
    for i, coeff in enumerate(coeffs):
        result = (result + coeff * pow(x, i, P)) % P
    return result

def share_secret(secret: int, n: int, t: int) -> List[Tuple[int, int]]:
    """Shares a secret among n parties with threshold t over field P."""
    if t > n:
        raise ValueError("Threshold cannot be greater than the number of parties.")
    coeffs = generate_random_polynomial(secret, t - 1)
    shares = []
    for i in range(1, n + 1):
        shares.append((i, evaluate_polynomial(coeffs, i)))
    return shares

def extended_gcd(a: int, b: int) -> Tuple[int, int, int]:
    """Extended Euclidean Algorithm."""
    if a == 0:
        return b, 0, 1
    gcd, x1, y1 = extended_gcd(b % a, a)
    x = y1 - (b // a) * x1
    y = x1
    return gcd, x, y

def mod_inverse(a: int, m: int) -> int:
    """Modular inverse using Extended Euclidean Algorithm."""
    gcd, x, _ = extended_gcd(a, m)
    if gcd != 1:
        raise Exception('Modular inverse does not exist')
    return x % m

def reconstruct_secret(shares: List[Tuple[int, int]]) -> int:
    """Reconstructs the secret from shares using Lagrange interpolation over field P."""
    secret = 0
    for i, (x_i, y_i) in enumerate(shares):
        numerator = 1
        denominator = 1
        for j, (x_j, _) in enumerate(shares):
            if i != j:
                numerator = (numerator * (-x_j)) % P
                denominator = (denominator * (x_i - x_j)) % P
        lagrange_poly = (numerator * mod_inverse(denominator, P)) % P
        secret = (secret + y_i * lagrange_poly) % P
    return secret

class Party:
    """
    Represents a single party in the MPC protocol.
    Maintains local shares and interacts with the Simulator.
    """
    def __init__(self, party_id: int, simulator: 'Simulator'):
        self.party_id = party_id
        self.simulator = simulator
        self.shares: Dict[str, int] = {}
        self.beaver_triples: Dict[str, Tuple[int, int, int]] = {}
        self.message_buffer: Dict[str, List[Any]] = {}

    def receive_message(self, label: str, message: Any):
        """Receives a message from the network."""
        if label not in self.message_buffer:
            self.message_buffer[label] = []
        self.message_buffer[label].append(message)

    def secure_add(self, var1: str, var2: str, out_var: str):
        """Locally computes the addition of two shared secrets."""
        self.shares[out_var] = (self.shares[var1] + self.shares[var2]) % P

    def secure_add_constant(self, var1: str, constant: int, out_var: str):
        """Locally adds a constant to a shared secret."""
        self.shares[out_var] = (self.shares[var1] + constant) % P

    def secure_mult_constant(self, var1: str, constant: int, out_var: str):
        """Locally multiplies a shared secret by a constant."""
        self.shares[out_var] = (self.shares[var1] * constant) % P

    def initiate_secure_mult(self, var1: str, var2: str, triple_id: str, out_var: str, spec_eps: int = None, spec_delta: int = None):
        """
        Initiates a secure multiplication using a Beaver triple.
        If spec_eps and spec_delta are provided, it performs a speculative execution
        by predicting the broadcast values and proceeding without waiting for the round trip.
        """
        if triple_id not in self.beaver_triples:
            raise ValueError(f"Beaver triple {triple_id} not found.")
        a_i, b_i, c_i = self.beaver_triples[triple_id]
        x_i = self.shares[var1]
        y_i = self.shares[var2]

        eps_i = (x_i - a_i) % P
        delta_i = (y_i - b_i) % P

        # Broadcast eps_i and delta_i
        self.simulator.broadcast(self.party_id, f"eps_{out_var}", (self.party_id, eps_i))
        self.simulator.broadcast(self.party_id, f"delta_{out_var}", (self.party_id, delta_i))

        # Speculative Execution path
        if spec_eps is not None and spec_delta is not None:
            z_i = (c_i + spec_delta * a_i + spec_eps * b_i + spec_eps * spec_delta) % P
            self.shares[f"{out_var}_spec"] = z_i
            self.shares[f"{out_var}_spec_eps"] = spec_eps
            self.shares[f"{out_var}_spec_delta"] = spec_delta

    def finalize_secure_mult(self, triple_id: str, out_var: str):
        """Finalizes secure multiplication after receiving broadcasted shares."""
        eps_shares = self.message_buffer.get(f"eps_{out_var}", [])
        delta_shares = self.message_buffer.get(f"delta_{out_var}", [])

        if len(eps_shares) < self.simulator.threshold or len(delta_shares) < self.simulator.threshold:
            raise ValueError("Not enough shares received to finalize multiplication.")

        eps = reconstruct_secret(eps_shares[:self.simulator.threshold])
        delta = reconstruct_secret(delta_shares[:self.simulator.threshold])

        a_i, b_i, c_i = self.beaver_triples[triple_id]
        z_i = (c_i + delta * a_i + eps * b_i + eps * delta) % P
        self.shares[out_var] = z_i

        # Check speculation success and conflict resolution
        if f"{out_var}_spec" in self.shares:
            spec_eps = self.shares[f"{out_var}_spec_eps"]
            spec_delta = self.shares[f"{out_var}_spec_delta"]
            if spec_eps == eps and spec_delta == delta:
                self.shares[f"{out_var}_spec_success"] = 1
            else:
                self.shares[f"{out_var}_spec_success"] = 0
                # Rollback mechanism would be triggered here in a full runtime environment.

    def secure_compare(self, var1: str, var2: str, out_var: str):
        """
        Secure comparison (var1 > var2).
        For this framework, we simulate an ideal functionality for comparison
        to avoid the heavy round complexity of bit decomposition in tests,
        while tracking its theoretical cost.
        """
        self.simulator.request_ideal_compare(var1, var2, out_var)


class Simulator:
    """
    Simulates network communication and orchestrates MPC protocol rounds.
    Used for testing, benchmarking, and protocol execution simulation.
    """
    def __init__(self, num_parties: int, threshold: int):
        self.num_parties = num_parties
        self.threshold = threshold
        self.parties: Dict[int, Party] = {}
        for i in range(1, num_parties + 1):
            self.parties[i] = Party(i, self)
        self.communication_overhead = 0
        self.rounds = 0
        self._ideal_comparisons = {}

    def broadcast(self, sender_id: int, label: str, message: Any):
        """Broadcasts a message to all parties."""
        # Simple size approximation for communication overhead
        msg_size = len(str(message))
        for party_id, party in self.parties.items():
            party.receive_message(label, message)
            self.communication_overhead += msg_size

    def increment_round(self):
        """Advances the simulated protocol round."""
        self.rounds += 1

    def distribute_shares(self, var_name: str, secret: int):
        """Distributes shares of a secret to all parties."""
        shares = share_secret(secret, self.num_parties, self.threshold)
        for i, party in self.parties.items():
            party.shares[var_name] = shares[i-1][1]

    def distribute_beaver_triples(self, triple_id: str):
        """Trusted dealer distributes Beaver triples."""
        a = secrets.randbelow(P)
        b = secrets.randbelow(P)
        c = (a * b) % P

        a_shares = share_secret(a, self.num_parties, self.threshold)
        b_shares = share_secret(b, self.num_parties, self.threshold)
        c_shares = share_secret(c, self.num_parties, self.threshold)

        for i, party in self.parties.items():
            party.beaver_triples[triple_id] = (a_shares[i-1][1], b_shares[i-1][1], c_shares[i-1][1])

    def reconstruct_from_parties(self, var_name: str) -> int:
        """Reconstructs a variable from the parties' shares."""
        shares = []
        for i, party in self.parties.items():
            if var_name in party.shares:
                shares.append((i, party.shares[var_name]))
        if len(shares) < self.threshold:
            raise ValueError("Not enough shares to reconstruct.")
        return reconstruct_secret(shares[:self.threshold])

    def request_ideal_compare(self, var1: str, var2: str, out_var: str):
        """
        Ideal functionality for secure comparison.
        Collects inputs from all parties, computes comparison, and distributes result shares.
        """
        try:
            val1 = self.reconstruct_from_parties(var1)
            val2 = self.reconstruct_from_parties(var2)
        except ValueError:
            return  # Not enough shares yet

        # Prevent duplicate ideal execution
        if out_var in self._ideal_comparisons:
            return

        result = 1 if val1 > val2 else 0
        self._ideal_comparisons[out_var] = result

        # Distribute the result
        self.distribute_shares(out_var, result)
        # Add theoretical overhead of a bit-decomposition comparison
        self.communication_overhead += 1000 * self.num_parties
        self.rounds += 10
