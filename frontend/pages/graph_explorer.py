"""
Knowledge Graph Explorer — walk the Neo4j graph visually.

The backend's /graph/explore returns a bounded subgraph (APOC traversal,
depth-capped) as plain node/edge dicts; this page renders it with pyvis —
a vis.js HTML canvas embedded via st.iframe. Clicks stay in the
browser with this library, so expanding happens through the inspect panel:
pick a node, hit "Explore from here", and the graph re-centers on it.
"""

from __future__ import annotations

from html import escape

import streamlit as st
from pyvis.network import Network

import api_client
import tour
from api_client import ApiError
from freshness import refresh_control

DEFAULT_NODE = "EQUIFAX, INC."
PENDING_KEY = "graph_center_pending"
INPUT_KEY = "graph_node_input"

NODE_COLORS = {
    "Company": "#1565c0",
    "Product": "#2e7d32",
    "Issue": "#f9a825",
    "Regulation": "#c62828",
    "ResolutionPattern": "#6a1b9a",
}
LEGEND = "🔵 Company · 🟢 Product · 🟡 Issue · 🔴 Regulation · 🟣 Reported response category"
MAX_LABEL_CHARS = 28
# Above this, vis.js physics drags the browser — the dense issue web makes
# depth-2 company neighborhoods hit hundreds of nodes (EQUIFAX@2 ≈ 670).
PHYSICS_MAX_NODES = 300


def _display_name(node: dict) -> str:
    props = node.get("props", {})
    return str(props.get("name") or props.get("title") or node["id"])


# Apply the same limited display to older APIs during a rolling release.
def _display_props(node: dict) -> dict:
    allowed = {"id", "name", "title", "cfr_reference", "pattern_type", "total_complaints"}
    return {k: v for k, v in node.get("props", {}).items() if k in allowed}


def _hover_text(node: dict) -> str:
    lines = [", ".join(node.get("labels", []))]
    lines += [f"{k}: {v}" for k, v in _display_props(node).items()]
    return "\n".join(lines)


def _render_network(nodes: list[dict], edges: list[dict]) -> None:
    # PyVis embeds vis.js and serializes labels as JSON. Its tooltip titles
    # accept HTML, so treat graph properties and relationship names as text.
    net = Network(height="600px", width="100%", directed=True, cdn_resources="in_line")
    for node in nodes:
        label = _display_name(node)
        primary = (node.get("labels") or ["?"])[0]
        net.add_node(
            node["id"],
            label=label[:MAX_LABEL_CHARS] + ("…" if len(label) > MAX_LABEL_CHARS else ""),
            color=NODE_COLORS.get(primary, "#9e9e9e"),
            title=escape(_hover_text(node)),
        )
    for edge in edges:
        label = {
            "RESOLVED_WITH": "REPORTED_RESPONSE",
            "GOVERNED_BY": "REFERENCE_LINK",
            "APPLIES_TO": "REFERENCE_LINK",
            "ADDRESSES": "KEYWORD_MATCH",
        }.get(edge["type"], edge["type"])
        net.add_edge(edge["source"], edge["target"], title=escape(label))
    if len(nodes) > PHYSICS_MAX_NODES:
        net.toggle_physics(False)
        st.caption(
            f"{len(nodes)} nodes — physics layout disabled for performance; "
            "drop the depth for the animated view."
        )
    st.iframe(net.generate_html(notebook=False), height=620)


def _inspect_panel(nodes: list[dict], *, refresh: bool) -> None:
    by_id = {n["id"]: n for n in nodes}
    chosen_id = st.selectbox(
        "Inspect node",
        options=sorted(by_id, key=lambda i: _display_name(by_id[i]).lower()),
        format_func=lambda i: f"{_display_name(by_id[i])}  ({(by_id[i]['labels'] or ['?'])[0]})",
    )
    node = by_id[chosen_id]

    if "Company" in node.get("labels", []):
        try:
            if refresh:
                api_client.company_profile.clear(_display_name(node))
            profile = api_client.company_profile(_display_name(node))
        except ApiError:
            st.caption("No graph profile for this company.")
        else:
            if profile.get("snapshot_at"):
                st.caption(
                    f"Public CFPB snapshot from {profile['snapshot_at']}. Staff intake is excluded."
                )
            st.metric("Complaints", f"{profile['total_complaints']:,}")
            st.caption("Complaint counts alone cannot establish wrongdoing.")
    else:
        props = _display_props(node)
        if props:
            st.write(props)

    if st.button("🧭 Explore from here", width="stretch"):
        st.session_state[PENDING_KEY] = node["id"]
        st.rerun()


st.title("🕸️ Graph Explorer")
tour.render("graph_explorer")

# One-shot recenter handoff: must be applied before the text_input exists
# this run (a widget's key can't be written after it's instantiated).
pending = st.session_state.pop(PENDING_KEY, None)
if pending:
    st.session_state[INPUT_KEY] = pending
elif INPUT_KEY not in st.session_state:
    st.session_state[INPUT_KEY] = DEFAULT_NODE

search_col, depth_col = st.columns([3, 1])
with search_col:
    node_query = st.text_input(
        "Start node (company, product, issue, or regulation id)",
        key=INPUT_KEY,
    )
with depth_col:
    depth = st.slider("Depth", 1, 3, 1, help="Hops from the start node; capped server-side")

if not node_query.strip():
    st.info("Name a node to start exploring — try a company from the Triage Queue.")
    st.stop()

refresh = refresh_control("Refresh graph", "Graph results and company profiles")
if refresh:
    api_client.graph_explore.clear(node_query.strip(), depth=depth)

try:
    with st.spinner("Traversing the graph…"):
        neighborhood = api_client.graph_explore(node_query.strip(), depth=depth)
except ApiError as exc:
    if exc.status_code == 401:
        st.warning("Session expired — please sign in again.")
        st.rerun()
    if exc.status_code == 404:
        st.warning(f'No node named "{node_query.strip()}" in the graph.')
    else:
        st.error(f"Could not explore the graph: {exc.detail}")
    st.stop()

nodes = neighborhood["nodes"]
edges = [edge for edge in neighborhood["edges"] if edge["type"] != "VIOLATED"]
st.caption(
    "Reference links and response categories need human review. They cannot establish an outcome."
)
st.caption(f"{len(nodes)} nodes · {len(edges)} relationships · {LEGEND}")

canvas, panel = st.columns([3, 1])
with canvas:
    _render_network(nodes, edges)
with panel:
    _inspect_panel(nodes, refresh=refresh)
