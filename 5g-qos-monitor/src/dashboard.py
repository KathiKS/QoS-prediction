"""
dashboard.py
------------
Interactive Streamlit dashboard for the 5G QoS Monitor.

Run with:
    streamlit run src/dashboard.py

Features
~~~~~~~~
* Live network topology visualisation (Plotly)
* Real-time link-utilisation heat-map
* Predictive QoS alert panel
* Healing-action event log
* Per-link sparkline charts
* Topology selector + simulation controls
"""

import sys
import os
import time
import random
from pathlib import Path

# Make sibling modules importable when launched from project root
sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from network_graph import NetworkGraph, TrafficSimulator
from predictor import QoSPredictor
from optimizer import TrafficRouter, HealingEngine
from topology import get_topology, TOPOLOGIES

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="5G QoS Monitor",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Session-state initialisation
# ─────────────────────────────────────────────

def init_state(topology_name: str = "small_urban") -> None:
    graph   = get_topology(topology_name, seed=42)
    sim     = TrafficSimulator(graph)
    router  = TrafficRouter(graph)
    healer  = HealingEngine(graph, router)
    pred    = QoSPredictor(graph, horizon=10)

    # Warm up history so predictions are available immediately
    for _ in range(20):
        sim.step()

    st.session_state.graph     = graph
    st.session_state.sim       = sim
    st.session_state.router    = router
    st.session_state.healer    = healer
    st.session_state.pred      = pred
    st.session_state.tick      = 0
    st.session_state.alerts    = []
    st.session_state.actions   = []
    st.session_state.topology  = topology_name
    st.session_state.paused    = False


if "graph" not in st.session_state:
    init_state()

# ─────────────────────────────────────────────
# Sidebar – controls
# ─────────────────────────────────────────────

with st.sidebar:
    st.image("https://img.shields.io/badge/5G-QoS%20Monitor-blue?style=for-the-badge", use_column_width=True)
    st.title("⚙️ Controls")

    selected_topo = st.selectbox(
        "Network Topology",
        options=list(TOPOLOGIES.keys()),
        index=list(TOPOLOGIES.keys()).index(st.session_state.topology),
        format_func=lambda x: x.replace("_", " ").title(),
    )
    if selected_topo != st.session_state.topology:
        init_state(selected_topo)
        st.rerun()

    st.divider()

    steps_per_refresh = st.slider("Sim ticks per refresh", 1, 20, 5)
    auto_heal  = st.toggle("Auto-healing", value=True)
    show_pred  = st.toggle("Show predictions", value=True)

    st.divider()

    col1, col2 = st.columns(2)
    run_btn  = col1.button("▶ Step",  use_container_width=True)
    reset_btn= col2.button("↺ Reset", use_container_width=True)

    if reset_btn:
        init_state(st.session_state.topology)
        st.rerun()

    auto_refresh = st.toggle("Auto-refresh (3 s)", value=False)

    st.divider()
    st.markdown("**Legend**")
    st.markdown("🟢 Normal  🟡 Warning  🔴 Congested  ⬛ Critical")
    st.markdown("---")
    st.caption("5G QoS Monitor v1.0  •  Built with Streamlit + Plotly")

# ─────────────────────────────────────────────
# Simulation step
# ─────────────────────────────────────────────

if run_btn or auto_refresh:
    for _ in range(steps_per_refresh):
        st.session_state.sim.step()
        st.session_state.tick += 1

    if auto_heal:
        actions = st.session_state.healer.run_healing_cycle()
        st.session_state.actions.extend(actions)
        st.session_state.actions = st.session_state.actions[-50:]

    if show_pred:
        alerts = st.session_state.pred.top_alerts(n=10)
        st.session_state.alerts = alerts

if auto_refresh:
    time.sleep(3)
    st.rerun()

# ─────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────

def util_color(u: float) -> str:
    if u < 0.60:  return "#22c55e"   # green
    if u < 0.80:  return "#eab308"   # yellow
    if u < 0.95:  return "#ef4444"   # red
    return "#111111"                  # critical / black

def util_label(u: float) -> str:
    if u < 0.60:  return "Normal"
    if u < 0.80:  return "Warning"
    if u < 0.95:  return "Congested"
    return "Critical"


# ─────────────────────────────────────────────
# Main layout – header
# ─────────────────────────────────────────────

st.title("📡 5G QoS Intelligent Network Monitor")
st.caption(
    f"Topology: **{st.session_state.topology.replace('_',' ').title()}**  •  "
    f"Simulation tick: **{st.session_state.tick}**  •  "
    f"Nodes: **{len(st.session_state.graph.nodes)}**  •  "
    f"Links: **{sum(1 for _ in st.session_state.graph.edges)}**"
)

# ─────────────────────────────────────────────
# KPI row
# ─────────────────────────────────────────────

summary = st.session_state.healer.network_summary()
k1, k2, k3, k4, k5 = st.columns(5)

health_pct = summary["health_score"] * 100
health_color = "normal" if health_pct > 80 else ("off" if health_pct > 60 else "inverse")

k1.metric("🏥 Network Health",  f"{health_pct:.1f}%", delta=None)
k2.metric("📶 Avg Utilisation", f"{summary['avg_utilization']:.1%}")
k3.metric("⚠️ Congested Links", summary["congested_links"],
          delta=f"/{summary['total_links']} total", delta_color="inverse")
k4.metric("🔴 Critical Links",  summary["critical_links"],   delta_color="inverse")
k5.metric("🔧 Healing Actions", summary["actions_taken"])

st.divider()

# ─────────────────────────────────────────────
# Network topology map
# ─────────────────────────────────────────────

graph: NetworkGraph = st.session_state.graph

# Build edge traces
edge_traces = []
for src, dst, m in graph.edges:
    ni = graph.get_node(src)
    nj = graph.get_node(dst)
    if ni is None or nj is None:
        continue
    color = util_color(m.utilization)
    width = 1.5 + m.utilization * 4.0
    edge_traces.append(go.Scattergeo(
        lat=[ni.latitude, nj.latitude, None],
        lon=[ni.longitude, nj.longitude, None],
        mode="lines",
        line=dict(width=width, color=color),
        hoverinfo="none",
        showlegend=False,
    ))

# Build node trace
node_ids   = list(graph.nodes.keys())
node_lats  = [graph.get_node(n).latitude  for n in node_ids]
node_lons  = [graph.get_node(n).longitude for n in node_ids]
node_labels= [graph.get_node(n).label     for n in node_ids]
node_ues   = [graph.get_node(n).connected_ues for n in node_ids]
node_cpu   = [graph.get_node(n).cpu_load  for n in node_ids]
node_colors= [util_color(graph.get_node(n).cpu_load) for n in node_ids]

node_trace = go.Scattergeo(
    lat=node_lats,
    lon=node_lons,
    mode="markers+text",
    text=node_labels,
    textposition="top center",
    marker=dict(
        size=12,
        color=node_colors,
        symbol="circle",
        line=dict(width=1, color="white"),
    ),
    customdata=list(zip(node_ids, node_ues, [f"{c:.0%}" for c in node_cpu])),
    hovertemplate=(
        "<b>%{customdata[0]}</b><br>"
        "UEs: %{customdata[1]}<br>"
        "CPU: %{customdata[2]}<extra></extra>"
    ),
    showlegend=False,
)

fig_map = go.Figure(data=edge_traces + [node_trace])
lat_c = sum(node_lats) / len(node_lats)
lon_c = sum(node_lons) / len(node_lons)
fig_map.update_layout(
    title="Network Topology  (link colour = utilisation level)",
    height=500,
    margin=dict(l=0, r=0, t=40, b=0),
    geo=dict(
        projection_type="natural earth",
        showland=True,
        landcolor="#1a1a2e",
        showocean=True,
        oceancolor="#0d0d1a",
        showcountries=True,
        countrycolor="#333355",
        center=dict(lat=lat_c, lon=lon_c),
        projection_scale=400,
        bgcolor="#0a0a1a",
    ),
    paper_bgcolor="#0a0a1a",
    font_color="white",
)
st.plotly_chart(fig_map, use_container_width=True)

# ─────────────────────────────────────────────
# Link utilisation table + sparklines
# ─────────────────────────────────────────────

col_table, col_alerts = st.columns([3, 2])

with col_table:
    st.subheader("🔗 Link Utilisation")
    rows = []
    for src, dst, m in sorted(graph.edges, key=lambda x: -x[2].utilization):
        hist = graph.utilization_history(src, dst)
        rows.append({
            "Link"          : f"{src} ↔ {dst}",
            "Utilisation"   : m.utilization,
            "Latency (ms)"  : round(m.latency_ms, 1),
            "Loss (%)"      : round(m.packet_loss * 100, 3),
            "Throughput"    : f"{m.throughput_mbps:.0f} Mbps",
            "Status"        : util_label(m.utilization),
            "Trend"         : hist[-10:] if hist else [],
        })
    df = pd.DataFrame(rows)

    # Color-code status column
    def color_status(val):
        c = {"Normal": "#22c55e", "Warning": "#eab308",
             "Congested": "#ef4444", "Critical": "#111111"}.get(val, "white")
        return f"color: {c}; font-weight: bold"

    styled = (
        df[["Link", "Utilisation", "Latency (ms)", "Loss (%)", "Throughput", "Status"]]
        .style
        .format({"Utilisation": "{:.1%}"})
        .applymap(color_status, subset=["Status"])
        .background_gradient(subset=["Utilisation"], cmap="RdYlGn_r", vmin=0, vmax=1)
    )
    st.dataframe(styled, use_container_width=True, height=400)

# ─────────────────────────────────────────────
# Prediction alerts panel
# ─────────────────────────────────────────────

with col_alerts:
    st.subheader("🔮 QoS Predictions")
    alerts = st.session_state.alerts
    if not alerts:
        st.info("No violations predicted in the next 10 ticks.")
    else:
        for a in alerts:
            icon = "🔴" if a.alert_level == "critical" else "🟡"
            with st.expander(f"{icon} {a.link_id}  —  predicted {a.predicted_utilization:.0%}", expanded=False):
                st.write(f"**Current:** {a.current_utilization:.1%}")
                st.write(f"**Predicted:** {a.predicted_utilization:.1%} (+{a.horizon_ticks} ticks)")
                st.write(f"**Trend slope:** {a.trend_slope:+.4f} / tick")
                st.write(f"**Breach prob.:** {a.breach_probability:.0%}")

                hist = graph.utilization_history(a.src, a.dst)
                if hist:
                    fig_sp = go.Figure(go.Scatter(
                        y=hist[-30:],
                        mode="lines",
                        line=dict(color="#60a5fa", width=2),
                        fill="tozeroy",
                        fillcolor="rgba(96,165,250,0.15)",
                    ))
                    fig_sp.add_hline(y=0.80, line_dash="dash", line_color="#eab308", annotation_text="Warn")
                    fig_sp.add_hline(y=0.95, line_dash="dash", line_color="#ef4444", annotation_text="Crit")
                    fig_sp.update_layout(
                        height=120,
                        margin=dict(l=0, r=0, t=5, b=0),
                        xaxis=dict(showticklabels=False),
                        yaxis=dict(range=[0, 1], tickformat=".0%"),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font_color="white",
                    )
                    st.plotly_chart(fig_sp, use_container_width=True)

# ─────────────────────────────────────────────
# Utilisation distribution histogram
# ─────────────────────────────────────────────

st.divider()
col_hist, col_log = st.columns([2, 3])

with col_hist:
    st.subheader("📊 Utilisation Distribution")
    utils = [m.utilization for _, _, m in graph.edges]
    fig_hist = px.histogram(
        x=utils,
        nbins=20,
        range_x=[0, 1],
        color_discrete_sequence=["#60a5fa"],
        labels={"x": "Utilisation", "y": "Links"},
    )
    fig_hist.add_vline(x=0.80, line_dash="dash", line_color="#eab308", annotation_text="Warning")
    fig_hist.add_vline(x=0.95, line_dash="dash", line_color="#ef4444", annotation_text="Critical")
    fig_hist.update_layout(
        height=300,
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white",
    )
    st.plotly_chart(fig_hist, use_container_width=True)

# ─────────────────────────────────────────────
# Healing action log
# ─────────────────────────────────────────────

with col_log:
    st.subheader("🔧 Healing Action Log")
    actions = st.session_state.actions
    if not actions:
        st.info("No healing actions recorded yet.  Enable Auto-healing and run simulation steps.")
    else:
        log_rows = []
        for a in reversed(actions[-20:]):
            icon = {"reroute": "🔀", "load_shed": "⚡", "isolate": "🚧", "restore": "✅"}.get(a.action_type, "ℹ️")
            sev_color = {"critical": "🔴", "warning": "🟡", "info": "🟢"}.get(a.severity, "⚪")
            log_rows.append({
                "Type"       : f"{icon} {a.action_type.title()}",
                "Severity"   : f"{sev_color} {a.severity.title()}",
                "Description": a.description,
                "Success"    : "✅" if a.success else "❌",
            })
        st.dataframe(pd.DataFrame(log_rows), use_container_width=True, height=300)

# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────

st.divider()
st.caption(
    "5G QoS Intelligent Network Monitor  •  "
    "Predictive module: EWMA + OLS trend forecasting  •  "
    "Routing: Modified Dijkstra with congestion avoidance  •  "
    "Built with Python · Streamlit · Plotly"
)
