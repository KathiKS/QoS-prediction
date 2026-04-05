"""
tests/test_core.py
------------------
Unit tests for network_graph, predictor, and optimizer modules.
Run with:  pytest tests/ -v
"""

import sys
import os
import math
import time

# Ensure src is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest

from network_graph import NetworkGraph, NodeInfo, LinkMetrics, TrafficSimulator
from predictor import QoSPredictor
from optimizer import TrafficRouter, HealingEngine
from topology import build_small_urban, build_medium_metro


# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────

@pytest.fixture
def simple_graph():
    """3-node linear graph: A — B — C."""
    g = NetworkGraph()
    g.add_node(NodeInfo("A", "Alpha", 0.0, 0.0))
    g.add_node(NodeInfo("B", "Beta",  0.0, 1.0))
    g.add_node(NodeInfo("C", "Gamma", 0.0, 2.0))
    g.add_edge("A", "B", LinkMetrics(utilization=0.3, latency_ms=5.0, capacity_mbps=1000.0))
    g.add_edge("B", "C", LinkMetrics(utilization=0.5, latency_ms=8.0, capacity_mbps=1000.0))
    return g


@pytest.fixture
def small_network():
    return build_small_urban(seed=0)


# ─────────────────────────────────────────────
# NetworkGraph tests
# ─────────────────────────────────────────────

class TestNetworkGraph:

    def test_add_and_get_node(self, simple_graph):
        n = simple_graph.get_node("A")
        assert n is not None
        assert n.label == "Alpha"

    def test_add_and_get_edge(self, simple_graph):
        m = simple_graph.get_edge("A", "B")
        assert m is not None
        assert abs(m.utilization - 0.3) < 1e-9

    def test_undirected_edge(self, simple_graph):
        m1 = simple_graph.get_edge("A", "B")
        m2 = simple_graph.get_edge("B", "A")
        assert m1 is m2

    def test_edge_count(self, simple_graph):
        count = sum(1 for _ in simple_graph.edges)
        assert count == 2

    def test_congested_links(self):
        g = NetworkGraph()
        g.add_node(NodeInfo("X", "X", 0, 0))
        g.add_node(NodeInfo("Y", "Y", 0, 1))
        g.add_edge("X", "Y", LinkMetrics(utilization=0.95))
        assert len(g.congested_links()) == 1

    def test_health_score_perfect(self):
        g = NetworkGraph()
        g.add_node(NodeInfo("P", "P", 0, 0))
        g.add_node(NodeInfo("Q", "Q", 0, 1))
        g.add_edge("P", "Q", LinkMetrics(utilization=0.0, latency_ms=1.0, packet_loss=0.0))
        assert g.network_health_score() > 0.9

    def test_history_accumulation(self, simple_graph):
        for _ in range(5):
            simple_graph.update_edge("A", "B", LinkMetrics(utilization=0.4))
        h = simple_graph.utilization_history("A", "B")
        assert len(h) == 5

    def test_remove_node(self, simple_graph):
        simple_graph.remove_node("B")
        assert simple_graph.get_node("B") is None
        assert simple_graph.get_edge("A", "B") is None

    def test_link_weight_increases_with_utilization(self, simple_graph):
        w_low  = simple_graph.link_weight("A", "B")   # util=0.3
        simple_graph.update_edge("A", "B", LinkMetrics(utilization=0.9))
        w_high = simple_graph.link_weight("A", "B")
        assert w_high > w_low

    def test_average_utilization(self, simple_graph):
        avg = simple_graph.average_utilization()
        assert 0.0 <= avg <= 1.0


# ─────────────────────────────────────────────
# LinkMetrics tests
# ─────────────────────────────────────────────

class TestLinkMetrics:

    def test_is_congested(self):
        m = LinkMetrics(utilization=0.82)
        assert m.is_congested is True

    def test_is_not_congested(self):
        m = LinkMetrics(utilization=0.79)
        assert m.is_congested is False

    def test_is_critical(self):
        m = LinkMetrics(utilization=0.96)
        assert m.is_critical is True

    def test_qos_score_range(self):
        for util in [0.0, 0.3, 0.6, 0.9, 1.0]:
            m = LinkMetrics(utilization=util, latency_ms=10.0, packet_loss=0.0)
            score = m.qos_score()
            assert 0.0 <= score <= 1.0


# ─────────────────────────────────────────────
# TrafficSimulator tests
# ─────────────────────────────────────────────

class TestTrafficSimulator:

    def test_step_updates_metrics(self, simple_graph):
        old_util = simple_graph.get_edge("A", "B").utilization
        sim = TrafficSimulator(simple_graph, seed=99)
        sim.step()
        new_util = simple_graph.get_edge("A", "B").utilization
        # Values may differ after a step
        assert 0.0 <= new_util <= 1.0

    def test_multiple_steps(self, small_network):
        sim = TrafficSimulator(small_network, seed=7)
        for _ in range(50):
            sim.step()
        avg = small_network.average_utilization()
        assert 0.0 < avg < 1.0


# ─────────────────────────────────────────────
# Predictor tests
# ─────────────────────────────────────────────

class TestQoSPredictor:

    def test_no_predictions_without_history(self, simple_graph):
        pred = QoSPredictor(simple_graph, min_samples=5)
        results = pred.predict_all()
        # No predictions yet (need ≥5 samples)
        assert results == []

    def test_predictions_after_warmup(self, small_network):
        sim  = TrafficSimulator(small_network, seed=1)
        pred = QoSPredictor(small_network, min_samples=5)
        for _ in range(20):
            sim.step()
        results = pred.predict_all()
        assert len(results) > 0

    def test_prediction_result_valid_ranges(self, small_network):
        sim  = TrafficSimulator(small_network, seed=2)
        pred = QoSPredictor(small_network)
        for _ in range(30):
            sim.step()
        for r in pred.predict_all():
            assert 0.0 <= r.predicted_utilization <= 1.0
            assert 0.0 <= r.breach_probability    <= 1.0
            assert r.alert_level in ("none", "warning", "critical")

    def test_top_alerts_ordering(self, small_network):
        sim  = TrafficSimulator(small_network, seed=3)
        pred = QoSPredictor(small_network)
        for _ in range(30):
            sim.step()
        alerts = pred.top_alerts(n=5)
        levels = [a.alert_level for a in alerts]
        assert all(l in ("warning", "critical") for l in levels)


# ─────────────────────────────────────────────
# Router tests
# ─────────────────────────────────────────────

class TestTrafficRouter:

    def test_shortest_path_exists(self, simple_graph):
        router = TrafficRouter(simple_graph)
        path   = router.shortest_path("A", "C")
        assert path is not None
        assert path.nodes[0]  == "A"
        assert path.nodes[-1] == "C"

    def test_shortest_path_no_route(self, simple_graph):
        router = TrafficRouter(simple_graph)
        path   = router.shortest_path("A", "X")   # X doesn't exist
        assert path is None

    def test_avoids_congested_links(self):
        """When A—B is saturated, router should prefer A—C—B."""
        g = NetworkGraph()
        for nid in ["A", "B", "C"]:
            g.add_node(NodeInfo(nid, nid, 0, 0))
        # A—B saturated
        g.add_edge("A", "B", LinkMetrics(utilization=0.98, latency_ms=1.0))
        # A—C—B lightly loaded
        g.add_edge("A", "C", LinkMetrics(utilization=0.10, latency_ms=2.0))
        g.add_edge("C", "B", LinkMetrics(utilization=0.10, latency_ms=2.0))

        router = TrafficRouter(g)
        path   = router.shortest_path("A", "B", avoid_congested=True)
        assert path is not None
        assert "C" in path.nodes

    def test_path_cost_is_non_negative(self, simple_graph):
        router = TrafficRouter(simple_graph)
        path   = router.shortest_path("A", "C")
        assert path.total_cost >= 0

    def test_bottleneck_utilization_is_valid(self, simple_graph):
        router = TrafficRouter(simple_graph)
        path   = router.shortest_path("A", "C")
        assert 0.0 <= path.bottleneck_utilization <= 1.0


# ─────────────────────────────────────────────
# HealingEngine tests
# ─────────────────────────────────────────────

class TestHealingEngine:

    def test_healing_cycle_runs(self, small_network):
        router = TrafficRouter(small_network)
        healer = HealingEngine(small_network, router)
        # No critical links yet → no actions expected
        actions = healer.run_healing_cycle()
        assert isinstance(actions, list)

    def test_healing_reduces_critical_count(self):
        g = NetworkGraph()
        for nid in ["A", "B", "C"]:
            g.add_node(NodeInfo(nid, nid, 0, 0))
        g.add_edge("A", "B", LinkMetrics(utilization=0.97, latency_ms=5.0, capacity_mbps=1000.0))
        g.add_edge("A", "C", LinkMetrics(utilization=0.20, latency_ms=3.0, capacity_mbps=1000.0))
        g.add_edge("C", "B", LinkMetrics(utilization=0.20, latency_ms=3.0, capacity_mbps=1000.0))

        router = TrafficRouter(g)
        healer = HealingEngine(g, router)
        actions = healer.run_healing_cycle()
        assert any(a.action_type == "reroute" for a in actions)

    def test_network_summary_keys(self, small_network):
        router  = TrafficRouter(small_network)
        healer  = HealingEngine(small_network, router)
        summary = healer.network_summary()
        required = {"total_links", "congested_links", "critical_links",
                    "health_score", "avg_utilization", "rerouted_paths", "actions_taken"}
        assert required.issubset(summary.keys())

    def test_high_cpu_load_triggers_shed(self):
        g = NetworkGraph()
        n = NodeInfo("X", "X", 0, 0)
        n.cpu_load = 0.95
        g.add_node(n)

        router  = TrafficRouter(g)
        healer  = HealingEngine(g, router)
        actions = healer.run_healing_cycle()
        assert any(a.action_type == "load_shed" for a in actions)
        # CPU load should have been reduced
        assert g.get_node("X").cpu_load < 0.95


# ─────────────────────────────────────────────
# Topology tests
# ─────────────────────────────────────────────

class TestTopologies:

    def test_small_urban_node_count(self):
        g = build_small_urban()
        assert len(g.nodes) == 8

    def test_medium_metro_node_count(self):
        g = build_medium_metro()
        assert len(g.nodes) == 16

    def test_topologies_have_edges(self):
        for builder in [build_small_urban, build_medium_metro]:
            g = builder()
            assert sum(1 for _ in g.edges) > 0

    def test_topology_nodes_have_valid_coords(self):
        g = build_small_urban()
        for n in g.nodes.values():
            assert -90  <= n.latitude  <= 90
            assert -180 <= n.longitude <= 180
