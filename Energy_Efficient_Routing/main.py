import math
import random

import matplotlib.pyplot as plt


# Network configuration
NUM_NODES = 50
AREA_SIZE = 100
INITIAL_ENERGY = 0.5
BASE_STATION = (50, 120)
CLUSTER_PERCENT = 0.10
MAX_ROUNDS = 1000

# Energy parameters
E_ELEC = 50e-9
E_FS = 10e-12
E_MP = 0.0013e-12
E_DA = 5e-9
PACKET_SIZE = 4000


class SensorNode:
    def __init__(self, node_id, x, y):
        self.id = node_id
        self.x = x
        self.y = y
        self.energy = INITIAL_ENERGY
        self.cluster_head = False
        self.cluster = None

    def distance(self, other):
        return math.sqrt(
            (self.x - other[0]) ** 2 +
            (self.y - other[1]) ** 2
        )


def transmit_energy(distance, bits):
    threshold = math.sqrt(E_FS / E_MP)
    if distance < threshold:
        return bits * E_ELEC + bits * E_FS * distance ** 2
    return bits * E_ELEC + bits * E_MP * distance ** 4


def receive_energy(bits):
    return bits * E_ELEC


def create_nodes():
    nodes = []
    for i in range(NUM_NODES):
        x = random.uniform(0, AREA_SIZE)
        y = random.uniform(0, AREA_SIZE)
        nodes.append(SensorNode(i, x, y))
    return nodes


def create_clusters(nodes):
    alive = [node for node in nodes if node.energy > 0]

    for node in nodes:
        node.cluster_head = False
        node.cluster = None

    if not alive:
        return []

    number_of_heads = max(1, round(len(alive) * CLUSTER_PERCENT))
    heads = random.sample(alive, min(number_of_heads, len(alive)))

    for head in heads:
        head.cluster_head = True

    for node in alive:
        if node.cluster_head:
            continue
        nearest = min(
            heads,
            key=lambda head: node.distance((head.x, head.y))
        )
        node.cluster = nearest.id

    return heads


def simulate_round(nodes):
    heads = create_clusters(nodes)
    packets = 0

    # Member nodes transmit to their cluster heads.
    for node in nodes:
        if node.energy <= 0 or node.cluster_head:
            continue

        head = next(
            (candidate for candidate in heads
             if candidate.id == node.cluster),
            None
        )
        if head is None or head.energy <= 0:
            continue

        distance = node.distance((head.x, head.y))
        node.energy = max(
            0,
            node.energy - transmit_energy(distance, PACKET_SIZE)
        )

        if node.energy > 0 and head.energy > 0:
            head.energy = max(
                0,
                head.energy - receive_energy(PACKET_SIZE)
            )
            if head.energy > 0:
                head.energy = max(
                    0,
                    head.energy - E_DA * PACKET_SIZE
                )
                packets += 1

    # Cluster heads transmit aggregated data to the base station.
    for head in heads:
        if head.energy > 0:
            distance = head.distance(BASE_STATION)
            head.energy = max(
                0,
                head.energy - transmit_energy(distance, PACKET_SIZE)
            )

    return packets


def first_round_at_or_below(rounds, alive_history, node_count):
    for round_number, alive_count in zip(rounds, alive_history):
        if alive_count <= node_count:
            return round_number
    return None


def main():
    random.seed(42)
    nodes = create_nodes()

    rounds = []
    alive_history = []
    energy_history = []
    total_packets = 0

    print("ENERGY EFFICIENT CLUSTER BASED ROUTING")
    print("--------------------------------------")

    for round_number in range(1, MAX_ROUNDS + 1):
        alive_before = sum(node.energy > 0 for node in nodes)
        if alive_before == 0:
            break

        total_packets += simulate_round(nodes)
        alive = sum(node.energy > 0 for node in nodes)
        energy = sum(node.energy for node in nodes)

        rounds.append(round_number)
        alive_history.append(alive)
        energy_history.append(energy)

        if (round_number == 1 or round_number % 25 == 0
                or alive == 0):
            print(
                f"Round: {round_number:4d} | "
                f"Alive Nodes: {alive:3d} | "
                f"Energy: {energy:.4f} J"
            )

    print("\nSIMULATION RESULTS")
    print("------------------")
    print(
        "First node death:",
        first_round_at_or_below(rounds, alive_history, NUM_NODES - 1)
        or "Not reached"
    )
    print(
        "50% node death:",
        first_round_at_or_below(
            rounds, alive_history, math.ceil(NUM_NODES * 0.5)
        ) or "Not reached"
    )
    print(
        "Network death:",
        first_round_at_or_below(rounds, alive_history, 0)
        or "Not reached"
    )
    print("Total packets:", total_packets)
    print("Final alive nodes:", alive_history[-1])
    print("Final energy:", round(energy_history[-1], 6), "J")

    plt.figure(figsize=(8, 5))
    plt.plot(rounds, alive_history, linewidth=2)
    plt.title("Alive Sensor Nodes")
    plt.xlabel("Simulation Rounds")
    plt.ylabel("Alive Nodes")
    plt.grid(True)
    plt.tight_layout()

    plt.figure(figsize=(8, 5))
    plt.plot(rounds, energy_history, linewidth=2)
    plt.title("Remaining Network Energy")
    plt.xlabel("Simulation Rounds")
    plt.ylabel("Energy (Joules)")
    plt.grid(True)
    plt.tight_layout()

    plt.figure(figsize=(8, 7))
    alive_nodes = [node for node in nodes if node.energy > 0]
    dead_nodes = [node for node in nodes if node.energy <= 0]
    cluster_heads = [
        node for node in nodes
        if node.energy > 0 and node.cluster_head
    ]

    if alive_nodes:
        plt.scatter(
            [node.x for node in alive_nodes],
            [node.y for node in alive_nodes],
            label="Alive Nodes"
        )
    if dead_nodes:
        plt.scatter(
            [node.x for node in dead_nodes],
            [node.y for node in dead_nodes],
            marker="x",
            label="Dead Nodes"
        )
    if cluster_heads:
        plt.scatter(
            [node.x for node in cluster_heads],
            [node.y for node in cluster_heads],
            marker="D",
            s=100,
            label="Cluster Heads"
        )

    plt.scatter(
        BASE_STATION[0],
        BASE_STATION[1],
        marker="*",
        s=200,
        label="Base Station"
    )
    plt.title("Wireless Sensor Network")
    plt.xlabel("X Position")
    plt.ylabel("Y Position")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
