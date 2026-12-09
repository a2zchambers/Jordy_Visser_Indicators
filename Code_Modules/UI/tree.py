#!/usr/bin/env python3
"""
ui/tree.py — Graphviz decision tree for the Visser framework.
Pure rendering. No data loading, no logic.
"""

from __future__ import annotations

from pathlib import Path
import graphviz
import streamlit as st


NODE_STYLES: dict[str, dict[str, str]] = {
    "gate": dict(fillcolor="#1a237e", fontcolor="white", style="filled", shape="box", penwidth="2"),
    "cp": dict(fillcolor="#e3f2fd", fontcolor="#1a237e", style="filled,rounded", shape="box"),
    "green": dict(fillcolor="#c8e6c9", fontcolor="#1b5e20", style="filled,rounded", shape="box"),
    "red": dict(fillcolor="#ffcdd2", fontcolor="#b71c1c", style="filled,rounded", shape="box"),
    "stop": dict(fillcolor="#b71c1c", fontcolor="white", style="filled", shape="box", penwidth="2"),
    "go": dict(fillcolor="#1b5e20", fontcolor="white", style="filled", shape="box", penwidth="2"),
    "action": dict(fillcolor="#e8eaf6", fontcolor="#283593", style="filled,rounded", shape="box"),
    "score": dict(fillcolor="#f3e5f5", fontcolor="#4a148c", style="filled,rounded", shape="box"),
    "note": dict(fillcolor="white", fontcolor="#616161", style="dashed,rounded", shape="note"),
}


def build_tree() -> graphviz.Digraph:
    """Build the full Visser Decision Tree as a Graphviz Digraph."""
    dot = graphviz.Digraph("Visser_Decision_Tree", format="png")
    dot.attr(
        rankdir="TB",
        bgcolor="white",
        fontname="Helvetica",
        nodesep="0.35",
        ranksep="0.6",
        splines="ortho",
    )

    def add_node(nid: str, label: str, style_key: str, **kw) -> None:
        dot.node(nid, label, **NODE_STYLES[style_key], **kw)

    def add_edge(src: str, dst: str, label: str = "", color: str = "black", style: str = "solid") -> None:
        dot.edge(src, dst, label=label, color=color, style=style, fontsize="11")

    # ── START & GATE 0 ──
    add_node("start", "🕓 4:05 PM ET\nDaily Check", "go")
    add_node("g0", "GATE 0 — REGIME CHECK", "gate")
    add_edge("start", "g0")

    g0_checks = [
        "① Mag7+NVDA+AVGO > 50%?",
        "② Factor V regime?",
        "③ DXY direction",
        "④ Cu/Au ratio",
    ]
    for i, lbl in enumerate(g0_checks, 1):
        add_node(f"g0_{i}", lbl, "cp")
        add_edge("g0", f"g0_{i}")

    add_node("g0_fail", "⛔ STOP", "stop")
    add_edge("g0_1", "g0_fail", "No", "#b71c1c")
    add_edge("g0_2", "g0_fail", "No", "#b71c1c")

    # ── GATE 1: VETO (AND) ──
    add_node("g1", "GATE 1 — VETO (AND)", "gate")
    add_edge("g0_1", "g1", "Yes", "#1b5e20")
    add_edge("g0_2", "g1", "Yes", "#1b5e20")

    g1_checks = [
        "CP1: BAA > 600?",
        "CP2: Claims rising 3+wk?",
        "CP3: SPY YoY neg?",
        "CP4: Margins declining?",
    ]
    for i, lbl in enumerate(g1_checks, 1):
        add_node(f"g1_{i}", lbl, "cp")
        add_edge("g1", f"g1_{i}")

    add_node("g1_red", "⛔ STOP\nRe-check in 2 weeks", "stop")
    for i in range(1, 5):
        add_edge(f"g1_{i}", "g1_red", "🔴 RED", "#b71c1c")

    # ── GATE 2: SCORECARD ──
    add_node("g2", "GATE 2 — SCORECARD", "gate")
    for i in range(1, 5):
        add_edge(f"g1_{i}", "g2", "🟢 GREEN", "#1b5e20")

    g2_cps = [
        "CP5: QMJ Inverted?",
        "CP6: Breadth RSI < 25?",
        "CP7: Factor V falling?",
        "CP8: Lev Loans rising?",
        "CP9: VIX6M < 30?",
        "CP10: Mom RSI W+M > 70?",
    ]
    for i, lbl in enumerate(g2_cps, 5):
        add_node(f"g2_{i}", lbl, "cp")
        add_edge("g2", f"g2_{i}")

    add_node("g2_conf", "⚡ CONFLUENCE\n3+ flips in 48h?", "score")
    for i in range(5, 11):
        add_edge(f"g2_{i}", "g2_conf")

    add_node("g2_score", "SCORE → SIZE\n(0–100%)", "score")
    add_edge("g2_conf", "g2_score")

    # ── GATE 3: EXECUTION ──
    add_node("g3", "GATE 3 — EXECUTION", "gate")
    add_edge("g2_score", "g3", "≥ 25%", "#1b5e20")

    add_node("g3_entry", "Entry: 200d MA ± 2%", "action")
    add_edge("g3", "g3_entry")

    add_node("g3_buy", "BUY: AI compute, optical,\npower, networking", "green")
    add_node("g3_avoid", "AVOID: Hyperscalers,\nSaaS, heavy bonds", "red")
    add_edge("g3_entry", "g3_buy")
    add_edge("g3_entry", "g3_avoid")

    # ── GATE 4: MONITORING ──
    add_node("g4", "GATE 4 — MONITORING", "gate")
    add_edge("g3_entry", "g4")

    add_node("g4_1", "Days 1–14\nEntry phase\n(Gate 2 daily)", "action")
    add_node("g4_2", "Days 15–45\nRotation phase\n(Momentum + Factor V)", "action")
    add_node("g4_3", "Days 46+\nHold phase\n(Gate 1 only)", "action")
    add_edge("g4", "g4_1")
    add_edge("g4", "g4_2")
    add_edge("g4", "g4_3")

    # ── GATE 5: EXIT ──
    add_node("g5", "GATE 5 — EXIT", "gate")
    add_edge("g4_1", "g5")
    add_edge("g4_2", "g5")
    add_edge("g4_3", "g5")

    add_node("g5_1", "EXIT 1: Gate 1 RED\n3+ days → EXIT 24h", "red")
    add_node("g5_2", "EXIT 2: 20<50 & 200d↓\n→ EXIT 100%", "red")
    add_node("g5_3", "PARTIAL: 20<50 (200d up)\n→ REDUCE 50%", "red")
    add_node("g5_not", "NOT exits:\nBad Monday? Factor V high?\nBreadth <25? VIX spike?", "note")
    add_edge("g5", "g5_1")
    add_edge("g5", "g5_2")
    add_edge("g5", "g5_3")
    add_edge("g5", "g5_not")

    return dot


def build_tree_minimal() -> graphviz.Digraph:
    """Compact 2-level version for sidebar or quick reference."""
    dot = graphviz.Digraph(
        "Visser_Mini",
        format="png",
        node_attr={"fillcolor": "#1a237e", "fontcolor": "white", "style": "filled", "shape": "box"},
    )
    dot.attr(rankdir="TB", bgcolor="white", fontname="Helvetica", nodesep="0.2", ranksep="0.4")

    stop_style = {"fillcolor": "#b71c1c", "fontcolor": "white", "style": "filled", "shape": "box"}
    go_style = {"fillcolor": "#1b5e20", "fontcolor": "white", "style": "filled", "shape": "box"}

    for nid, lbl in [
        ("g0", "G0: Regime"),
        ("g1", "G1: Veto"),
        ("g2", "G2: Score"),
        ("g3", "G3: Execute"),
        ("g4", "G4: Monitor"),
        ("g5", "G5: Exit"),
    ]:
        dot.node(nid, lbl)

    dot.node("stop", "STOP", **stop_style)
    dot.node("buy", "BUY", **go_style)

    dot.edge("g0", "g1", "Pass")
    dot.edge("g0", "stop", "Fail", color="red")
    dot.edge("g1", "g2", "All green")
    dot.edge("g1", "stop", "Any red", color="red")
    dot.edge("g2", "g3", "≥25%")
    dot.edge("g2", "stop", "<25%", color="red")
    dot.edge("g3", "g4")
    dot.edge("g4", "g5")
    dot.edge("g5", "buy", "Hold")
    dot.edge("g5", "stop", "Exit", color="red")

    return dot


def render_decision_tree(
    scores: dict | None = None,
    signals: dict | None = None,
    fallback_image: str | None = None,
    **kwargs,
) -> None:
    """Render the full decision tree in Streamlit."""
    st.markdown("### 🗺️ Visser Framework Decision Tree")
    st.caption("Visual decision flow from Regime Check (Gate 0) through Execution and Monitoring.")

    try:
        dot = build_tree()
        st.graphviz_chart(dot)
    except Exception as exc:
        if fallback_image and Path(fallback_image).exists():
            st.image(fallback_image, width="stretch")
        else:
            st.warning(f"Unable to render Graphviz decision tree: {exc}")