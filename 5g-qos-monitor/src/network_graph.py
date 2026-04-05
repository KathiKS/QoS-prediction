"""
network_graph.py
----------------
Models the 5G network as a dynamic weighted graph where:
  - Nodes  = gNodeBs (base stations)
  - Edges  = communication links with real-time utilization metrics
"""

import random
import time
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# ─────────────────────────────────────────────
# Data Structures
# ─────────────────────────────────────────────

@dataclass
class LinkMetrics:
    """Real-time metrics for a single network link."""
    utilization: float = 0.0        # 0.0 – 1.0  (fraction of capacity in use)
    latency_ms: float = 0.0         # end-to-end latency in milliseconds
    packet_loss: float = 0.0        # fraction of packets dropped  (0.0 – 1.0)
    throughput_mbps: float = 0.0    # current throughput in Mbit/s
    capacity_mbps: float = 1000.0   # maximum link capacity in Mbit/s
    timestamp: float = field(default_factory=time.time)

    @property
    def is_congested(self) -> bool:
        return self.utilization >= 0.80

    @property
    def is_critical(self) -> bool:
        return self.utilization >= 0.95

    def qos_score(self) -> float:
        """Composite QoS score: 1.0 = perfect, 0.0 = worst."""
        util_penalty    = self.utilization ** 2
        latency_penalty = min(self.latency_ms / 200.0, 1.0)
        loss_penalty    = self.packet_loss * 10.0
        score = 1.0 - (0.5 * util_penalty + 0.3 * latency_penalty + 0.2 * loss_penalty)
        return max(0.0, min(1.0, score))


@dataclass
class NodeInfo:
    """Attributes of a gNodeB node."""
    node_id: str
    label: str
    latitude: float
    longitude: float
    frequency_band: str  = "n78"     # NR band
    max_tx_power_dbm: float = 46.0
    connected_ues: int  = 0          # number of attached UEs
    cpu_load: float     = 0.0        # baseband unit CPU load  (0.0 – 1.0)
    status: str         = "active"   # active | degraded | offline


# ─────────────────────────────────────────────
# Core Graph Class
# ─────────────────────────────────────────────

class NetworkGraph:
    """
    Dynamic graph representation of the 5G RAN / core topology.

    Internally uses a dict-of-dicts adjacency structure so that edge
    attributes (LinkMetrics) are directly accessible in O(1).
    """

    CONGESTION_THRESHOLD = 0.80   # utilization fraction → alert
    CRITICAL_THRESHOLD   = 0.95   # utilization fraction → critical

    def __init__(self):
        self._nodes: Dict[str, NodeInfo]                    = {}
        self._edges: Dict[str, Dict[str, LinkMetrics]]      = defaultdict(dict)
        self._history: Dict[Tuple[str, str], List[float]]   = defaultdict(list)
        self._max_history = 100   # samples retained per link

    # ── Node operations ──────────────────────

    def add_node(self, info: NodeInfo) -> None:
        self._nodes[info.node_id] = info

    def remove_node(self, node_id: str) -> None:
        self._nodes.pop(node_id, None)
        self._edges.pop(node_id, None)
        for neighbours in self._edges.values():
            neighbours.pop(node_id, None)

    def get_node(self, node_id: str) -> Optional[NodeInfo]:
        return self._nodes.get(node_id)

    @property
    def nodes(self) -> Dict[str, NodeInfo]:
        return dict(self._nodes)

    # ── Edge operations ──────────────────────

    def add_edge(self, src: str, dst: str, metrics: Optional[LinkMetrics] = None) -> None:
        m = metrics or LinkMetrics()
        self._edges[src][dst] = m
        self._edges[dst][src] = m   # undirected

    def update_edge(self, src: str, dst: str, metrics: LinkMetrics) -> None:
        self._edges[src][dst] = metrics
        self._edges[dst][src] = metrics
        key = (min(src, dst), max(src, dst))
        self._history[key].append(metrics.utilization)
        if len(self._history[key]) > self._max_history:
            self._history[key].pop(0)

    def get_edge(self, src: str, dst: str) -> Optional[LinkMetrics]:
        return self._edges.get(src, {}).get(dst)

    def neighbours(self, node_id: str) -> Dict[str, LinkMetrics]:
        return dict(self._edges.get(node_id, {}))

    @property
    def edges(self):
        """Yield unique (src, dst, LinkMetrics) triples."""
        seen = set()
        for src, neighbours in self._edges.items():
            for dst, metrics in neighbours.items():
                key = (min(src, dst), max(src, dst))
                if key not in seen:
                    seen.add(key)
                    yield src, dst, metrics

    # ── Analytics ────────────────────────────

    def congested_links(self) -> List[Tuple[str, str, LinkMetrics]]:
        return [
            (s, d, m) for s, d, m in self.edges
            if m.utilization >= self.CONGESTION_THRESHOLD
        ]

    def critical_links(self) -> List[Tuple[str, str, LinkMetrics]]:
        return [
            (s, d, m) for s, d, m in self.edges
            if m.utilization >= self.CRITICAL_THRESHOLD
        ]

    def average_utilization(self) -> float:
        utils = [m.utilization for _, _, m in self.edges]
        return sum(utils) / len(utils) if utils else 0.0

    def network_health_score(self) -> float:
        """Mean QoS score across all links (1.0 = perfect)."""
        scores = [m.qos_score() for _, _, m in self.edges]
        return sum(scores) / len(scores) if scores else 1.0

    def utilization_history(self, src: str, dst: str) -> List[float]:
        key = (min(src, dst), max(src, dst))
        return list(self._history.get(key, []))

    def link_weight(self, src: str, dst: str) -> float:
        """
        Dijkstra-compatible weight for a link.
        Higher utilization → higher weight → path avoided.
        """
        m = self.get_edge(src, dst)
        if m is None:
            return math.inf
        util = max(m.utilization, 1e-6)
        return util + 0.1 * (m.latency_ms / 10.0) + 0.05 * (m.packet_loss * 100)


# ─────────────────────────────────────────────
# Simulation Helper
# ─────────────────────────────────────────────

class TrafficSimulator:
    """
    Generates synthetic real-time link-utilization data that mimics
    realistic 5G traffic patterns (diurnal variation + random spikes).
    """

    def __init__(self, graph: NetworkGraph, seed: int = 42):
        random.seed(seed)
        self._graph = graph
        self._base_utils: Dict[Tuple[str,str], float] = {}
        self._spike_prob  = 0.05   # probability a link gets a traffic spike
        self._spike_mag   = 0.3    # magnitude of spike added to utilization
        self._t = 0                # internal clock tick

        # Assign base utilization to every edge
        for s, d, _ in graph.edges:
            key = (min(s, d), max(s, d))
            self._base_utils[key] = random.uniform(0.2, 0.65)

    def _diurnal_factor(self) -> float:
        """Simulate busy-hour effect: peaks every 1 440 ticks."""
        angle = 2 * math.pi * (self._t % 1440) / 1440
        return 0.8 + 0.2 * math.sin(angle - math.pi / 2)

    def step(self) -> None:
        """Advance one simulation tick and update all link metrics."""
        self._t += 1
        factor = self._diurnal_factor()

        for s, d, _ in list(self._graph.edges):
            key = (min(s, d), max(s, d))
            base = self._base_utils.get(key, 0.4)

            # Random walk on base utilization
            base += random.gauss(0, 0.01)
            base  = max(0.05, min(0.90, base))
            self._base_utils[key] = base

            util = base * factor
            # Occasional traffic spike
            if random.random() < self._spike_prob:
                util = min(1.0, util + self._spike_mag * random.random())

            util = max(0.0, min(1.0, util))
            cap  = self._graph.get_edge(s, d).capacity_mbps

            metrics = LinkMetrics(
                utilization     = util,
                latency_ms      = 5.0 + util * 50.0 + random.gauss(0, 1.5),
                packet_loss     = max(0.0, (util - 0.7) * 0.1 + random.gauss(0, 0.002)),
                throughput_mbps = util * cap,
                capacity_mbps   = cap,
                timestamp       = time.time(),
            )
            self._graph.update_edge(s, d, metrics)
