"""
topology.py
-----------
Factory functions that build representative 5G network topologies
for simulation and demonstration purposes.

Topology types
~~~~~~~~~~~~~~
* small_urban   –  8-node urban micro-cell cluster
* medium_metro  – 16-node metropolitan area network
* large_region  – 32-node regional multi-tier network
"""

import random
import math
from typing import Tuple

from network_graph import NetworkGraph, NodeInfo, LinkMetrics


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _distance_km(lat1, lon1, lat2, lon2) -> float:
    """Approximate great-circle distance using equirectangular projection."""
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2))
         * math.sin(dlon / 2) ** 2)
    return R * 2 * math.asin(math.sqrt(a))


def _make_link(capacity_mbps: float = 1000.0) -> LinkMetrics:
    return LinkMetrics(
        utilization     = random.uniform(0.10, 0.45),
        latency_ms      = random.uniform(2.0, 15.0),
        packet_loss     = random.uniform(0.0, 0.005),
        throughput_mbps = 0.0,
        capacity_mbps   = capacity_mbps,
    )


# ─────────────────────────────────────────────
# Topology Builders
# ─────────────────────────────────────────────

def build_small_urban(seed: int = 0) -> NetworkGraph:
    """
    8 gNodeBs arranged in a dense urban grid.
    NR band n78 (3.5 GHz), typical ISD ~200 m.
    """
    random.seed(seed)
    g = NetworkGraph()

    nodes = [
        NodeInfo("gNB-01", "CityCenter-N",  51.515,  -0.123, "n78", 46.0, random.randint(50, 200), random.uniform(0.3, 0.7)),
        NodeInfo("gNB-02", "CityCenter-S",  51.510,  -0.123, "n78", 46.0, random.randint(50, 200), random.uniform(0.3, 0.7)),
        NodeInfo("gNB-03", "CityCenter-E",  51.513,  -0.115, "n78", 46.0, random.randint(50, 200), random.uniform(0.3, 0.7)),
        NodeInfo("gNB-04", "CityCenter-W",  51.513,  -0.131, "n78", 46.0, random.randint(50, 200), random.uniform(0.3, 0.7)),
        NodeInfo("gNB-05", "Station-Hub",   51.505,  -0.119, "n78", 46.0, random.randint(80, 300), random.uniform(0.5, 0.9)),
        NodeInfo("gNB-06", "Park-East",     51.508,  -0.110, "n77", 43.0, random.randint(20, 100), random.uniform(0.1, 0.4)),
        NodeInfo("gNB-07", "Business-Dist", 51.518,  -0.108, "n78", 46.0, random.randint(100,350), random.uniform(0.6, 0.9)),
        NodeInfo("gNB-08", "Residential",   51.520,  -0.135, "n77", 43.0, random.randint(30, 120), random.uniform(0.2, 0.5)),
    ]
    for n in nodes:
        g.add_node(n)

    links = [
        ("gNB-01", "gNB-02"), ("gNB-01", "gNB-03"), ("gNB-01", "gNB-04"),
        ("gNB-02", "gNB-05"), ("gNB-02", "gNB-06"),
        ("gNB-03", "gNB-06"), ("gNB-03", "gNB-07"),
        ("gNB-04", "gNB-08"),
        ("gNB-05", "gNB-06"),
        ("gNB-06", "gNB-07"),
        ("gNB-07", "gNB-08"), ("gNB-07", "gNB-01"),
        ("gNB-08", "gNB-01"),
    ]
    for s, d in links:
        g.add_edge(s, d, _make_link(1000.0))

    return g


def build_medium_metro(seed: int = 1) -> NetworkGraph:
    """
    16 gNodeBs across a metropolitan area with macro + micro cells.
    Mix of n78 (sub-6 GHz) and n258 (mmWave) links.
    """
    random.seed(seed)
    g = NetworkGraph()

    # Base coordinates: roughly London area
    lats = [51.48, 51.49, 51.50, 51.51, 51.52, 51.53, 51.54, 51.515,
            51.495, 51.505, 51.525, 51.535, 51.508, 51.518, 51.498, 51.512]
    lons = [-0.16, -0.14, -0.12, -0.10, -0.08, -0.11, -0.13, -0.15,
            -0.09, -0.07, -0.09, -0.12, -0.17, -0.06, -0.18, -0.05]
    bands = ["n78"] * 10 + ["n258"] * 6

    for i in range(16):
        nid = f"gNB-{i+1:02d}"
        g.add_node(NodeInfo(
            node_id       = nid,
            label         = f"Metro-{nid}",
            latitude      = lats[i],
            longitude     = lons[i],
            frequency_band= bands[i],
            max_tx_power_dbm = 46.0 if bands[i] == "n78" else 33.0,
            connected_ues = random.randint(20, 400),
            cpu_load      = random.uniform(0.2, 0.8),
        ))

    # Build edges based on proximity (ISD < 3.5 km)
    node_ids = list(g.nodes.keys())
    node_list = list(g.nodes.values())
    for i, ni in enumerate(node_list):
        for j, nj in enumerate(node_list):
            if j <= i:
                continue
            d = _distance_km(ni.latitude, ni.longitude, nj.latitude, nj.longitude)
            if d < 3.5:
                cap = 10000.0 if "n258" in (ni.frequency_band, nj.frequency_band) else 1000.0
                g.add_edge(ni.node_id, nj.node_id, _make_link(cap))

    # Ensure connectivity: ring backbone
    ring = node_ids[:8]
    for i in range(len(ring)):
        s, d = ring[i], ring[(i + 1) % len(ring)]
        if g.get_edge(s, d) is None:
            g.add_edge(s, d, _make_link(1000.0))

    return g


def build_large_region(seed: int = 2) -> NetworkGraph:
    """
    32 gNodeBs over a regional area covering urban + suburban + rural cells.
    Three-tier: macro (n28), micro (n78), mmWave (n258) layers.
    """
    random.seed(seed)
    g = NetworkGraph()

    # Spread nodes over ~60 km × 40 km region
    centers: list[Tuple[float, float]] = []
    for _ in range(32):
        lat = 51.3 + random.uniform(0, 0.55)
        lon = -0.5 + random.uniform(0, 0.85)
        centers.append((lat, lon))

    freq_bands = ["n28"] * 8 + ["n78"] * 16 + ["n258"] * 8
    labels     = (["Macro"] * 8 + ["Micro"] * 16 + ["mmWave"] * 8)

    for i, (lat, lon) in enumerate(centers):
        nid = f"gNB-{i+1:02d}"
        g.add_node(NodeInfo(
            node_id          = nid,
            label            = f"{labels[i]}-{nid}",
            latitude         = lat,
            longitude        = lon,
            frequency_band   = freq_bands[i],
            max_tx_power_dbm = {"n28": 46.0, "n78": 46.0, "n258": 33.0}[freq_bands[i]],
            connected_ues    = random.randint(10, 500),
            cpu_load         = random.uniform(0.1, 0.85),
        ))

    node_list = list(g.nodes.values())
    isd_map   = {"n28": 15.0, "n78": 3.0, "n258": 0.5}

    for i, ni in enumerate(node_list):
        for j, nj in enumerate(node_list):
            if j <= i:
                continue
            d = _distance_km(ni.latitude, ni.longitude, nj.latitude, nj.longitude)
            threshold = max(isd_map.get(ni.frequency_band, 3.0),
                            isd_map.get(nj.frequency_band, 3.0))
            if d < threshold:
                cap = 100.0 if "n28" in (ni.frequency_band, nj.frequency_band) else (
                    10000.0 if "n258" in (ni.frequency_band, nj.frequency_band) else 1000.0
                )
                g.add_edge(ni.node_id, nj.node_id, _make_link(cap))

    return g


# ─────────────────────────────────────────────
# Convenience factory
# ─────────────────────────────────────────────

TOPOLOGIES = {
    "small_urban"  : build_small_urban,
    "medium_metro" : build_medium_metro,
    "large_region" : build_large_region,
}

def get_topology(name: str, seed: int = 0) -> NetworkGraph:
    builder = TOPOLOGIES.get(name)
    if builder is None:
        raise ValueError(f"Unknown topology '{name}'. Choose from: {list(TOPOLOGIES)}")
    return builder(seed=seed)
