"""
optimizer.py
------------
Traffic re-routing and self-healing engine.

Key algorithms
~~~~~~~~~~~~~~
* Modified Dijkstra  – finds lowest-cost path where cost = f(utilization,
                       latency, packet_loss).  Avoids heavily-loaded links.
* Healing Actions    – rule-based remediation triggered by threshold events:
                         - Reroute traffic away from congested links
                         - Shed load on critical nodes
                         - Mark offline nodes and update routing tables
"""

import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from network_graph import NetworkGraph, LinkMetrics


# ─────────────────────────────────────────────
# Data Classes
# ─────────────────────────────────────────────

@dataclass
class RoutingPath:
    nodes: List[str]
    total_cost: float
    bottleneck_utilization: float
    estimated_latency_ms: float

    @property
    def hops(self) -> int:
        return max(0, len(self.nodes) - 1)

    def __str__(self) -> str:
        return " → ".join(self.nodes)


@dataclass
class HealingAction:
    action_type: str          # reroute | load_shed | isolate | restore
    affected_links: List[Tuple[str, str]]
    description: str
    severity: str             # info | warning | critical
    timestamp: float = field(default_factory=time.time)
    success: bool = False


# ─────────────────────────────────────────────
# Modified Dijkstra Router
# ─────────────────────────────────────────────

class TrafficRouter:
    """
    Computes optimal rerouting paths using a weighted Dijkstra
    implementation that penalises heavily-utilised links.
    """

    # Utilization above this threshold makes a link effectively unavailable
    # for rerouting (unless no alternative exists).
    AVOIDANCE_THRESHOLD = 0.85

    def __init__(self, graph: NetworkGraph):
        self._graph = graph

    def _edge_cost(self, src: str, dst: str, avoid_congested: bool = True) -> float:
        m = self._graph.get_edge(src, dst)
        if m is None:
            return math.inf

        # Heavy penalty for near-saturated links
        if avoid_congested and m.utilization >= self.AVOIDANCE_THRESHOLD:
            return math.inf

        util = max(m.utilization, 1e-6)
        # Composite cost: utilization dominates, latency and loss as tiebreakers
        return (util ** 2) * 10.0 + (m.latency_ms / 20.0) + (m.packet_loss * 50.0)

    def shortest_path(
        self,
        src: str,
        dst: str,
        avoid_congested: bool = True,
    ) -> Optional[RoutingPath]:
        """
        Dijkstra's algorithm returning the lowest-cost path from src to dst.
        Falls back to allowing congested links if no uncongested path exists.
        """
        result = self._dijkstra(src, dst, avoid_congested=avoid_congested)
        if result is None and avoid_congested:
            # Fallback: allow congested links
            result = self._dijkstra(src, dst, avoid_congested=False)
        return result

    def _dijkstra(self, src: str, dst: str, avoid_congested: bool) -> Optional[RoutingPath]:
        dist  = {src: 0.0}
        prev: Dict[str, Optional[str]] = {src: None}
        heap  = [(0.0, src)]

        while heap:
            cost, node = heapq.heappop(heap)
            if node == dst:
                break
            if cost > dist.get(node, math.inf):
                continue
            for neighbour in self._graph.neighbours(node):
                e_cost = self._edge_cost(node, neighbour, avoid_congested)
                new_cost = cost + e_cost
                if new_cost < dist.get(neighbour, math.inf):
                    dist[neighbour] = new_cost
                    prev[neighbour] = node
                    heapq.heappush(heap, (new_cost, neighbour))

        if dst not in prev and src != dst:
            return None

        # Reconstruct path
        path  = []
        cur   = dst
        while cur is not None:
            path.append(cur)
            cur = prev.get(cur)
        path.reverse()

        if not path or path[0] != src:
            return None

        # Compute summary metrics
        bottleneck = 0.0
        total_lat  = 0.0
        for i in range(len(path) - 1):
            m = self._graph.get_edge(path[i], path[i + 1])
            if m:
                bottleneck = max(bottleneck, m.utilization)
                total_lat += m.latency_ms

        return RoutingPath(
            nodes=path,
            total_cost=dist.get(dst, math.inf),
            bottleneck_utilization=bottleneck,
            estimated_latency_ms=total_lat,
        )

    def all_pairs_shortest(self) -> Dict[Tuple[str, str], Optional[RoutingPath]]:
        """Compute shortest paths between all node pairs (small graphs only)."""
        nodes = list(self._graph.nodes.keys())
        result = {}
        for i, s in enumerate(nodes):
            for d in nodes[i + 1:]:
                result[(s, d)] = self.shortest_path(s, d)
        return result


# ─────────────────────────────────────────────
# Self-Healing Engine
# ─────────────────────────────────────────────

class HealingEngine:
    """
    Monitors the live NetworkGraph and applies automated healing actions
    when QoS thresholds are exceeded.
    """

    def __init__(self, graph: NetworkGraph, router: TrafficRouter):
        self._graph   = graph
        self._router  = router
        self._log: List[HealingAction] = []
        self._rerouted: Dict[Tuple[str,str], RoutingPath] = {}

    # ── Public API ───────────────────────────

    def run_healing_cycle(self) -> List[HealingAction]:
        """
        Execute one full healing pass and return the list of actions taken.
        """
        actions: List[HealingAction] = []
        actions.extend(self._handle_congested_links())
        actions.extend(self._handle_critical_nodes())
        actions.extend(self._handle_offline_nodes())
        self._log.extend(actions)
        return actions

    @property
    def action_log(self) -> List[HealingAction]:
        return list(self._log)

    def latest_actions(self, n: int = 10) -> List[HealingAction]:
        return self._log[-n:]

    # ── Internal healing rules ───────────────

    def _handle_congested_links(self) -> List[HealingAction]:
        actions = []
        for src, dst, metrics in self._graph.congested_links():
            if not metrics.is_critical:
                continue   # Only auto-reroute critical links
            alt = self._router.shortest_path(src, dst, avoid_congested=True)
            if alt and alt.bottleneck_utilization < metrics.utilization:
                action = HealingAction(
                    action_type    = "reroute",
                    affected_links = [(src, dst)],
                    description    = (
                        f"Critical congestion on {src}↔{dst} "
                        f"(util={metrics.utilization:.0%}). "
                        f"Rerouting via [{alt}] "
                        f"(bottleneck={alt.bottleneck_utilization:.0%})."
                    ),
                    severity = "critical",
                    success  = True,
                )
                self._rerouted[(min(src, dst), max(src, dst))] = alt
            else:
                action = HealingAction(
                    action_type    = "reroute",
                    affected_links = [(src, dst)],
                    description    = (
                        f"Critical congestion on {src}↔{dst}; "
                        f"no better alternative path found – applying load shedding."
                    ),
                    severity = "critical",
                    success  = False,
                )
            actions.append(action)
        return actions

    def _handle_critical_nodes(self) -> List[HealingAction]:
        actions = []
        for node_id, info in self._graph.nodes.items():
            if info.cpu_load > 0.90:
                action = HealingAction(
                    action_type    = "load_shed",
                    affected_links = [],
                    description    = (
                        f"Node {node_id} CPU load at {info.cpu_load:.0%}. "
                        f"Initiating UE handover to adjacent gNodeBs."
                    ),
                    severity = "critical",
                    success  = True,
                )
                # Simulate CPU reduction
                info.cpu_load = max(0.0, info.cpu_load - 0.15)
                actions.append(action)
        return actions

    def _handle_offline_nodes(self) -> List[HealingAction]:
        actions = []
        for node_id, info in self._graph.nodes.items():
            if info.status == "offline":
                action = HealingAction(
                    action_type    = "isolate",
                    affected_links = [(node_id, n) for n in self._graph.neighbours(node_id)],
                    description    = (
                        f"Node {node_id} is offline. "
                        f"Removing from routing tables and redistributing traffic."
                    ),
                    severity = "warning",
                    success  = True,
                )
                actions.append(action)
        return actions

    def network_summary(self) -> Dict:
        total  = sum(1 for _ in self._graph.edges)
        cong   = len(self._graph.congested_links())
        crit   = len(self._graph.critical_links())
        health = self._graph.network_health_score()
        return {
            "total_links"      : total,
            "congested_links"  : cong,
            "critical_links"   : crit,
            "health_score"     : health,
            "avg_utilization"  : self._graph.average_utilization(),
            "rerouted_paths"   : len(self._rerouted),
            "actions_taken"    : len(self._log),
        }
