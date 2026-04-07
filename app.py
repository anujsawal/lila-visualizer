import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image
import numpy as np
import os

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LILA BLACK — Level Design Tool",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
MINIMAP_PATHS = {
    "AmbroseValley": "minimaps/AmbroseValley_Minimap.png",
    "GrandRift":     "minimaps/GrandRift_Minimap.png",
    "Lockdown":      "minimaps/Lockdown_Minimap.jpg",
}

EVENT_STYLES = {
    "Position":      {"color": "#4FC3F7", "symbol": "circle",         "size": 4,  "label": "Movement (Human)"},
    "BotPosition":   {"color": "#B0BEC5", "symbol": "circle",         "size": 3,  "label": "Movement (Bot)"},
    "Kill":          {"color": "#FF1744", "symbol": "x",              "size": 10, "label": "Kill (Human)"},
    "Killed":        {"color": "#FF6D00", "symbol": "x-open",         "size": 10, "label": "Death (Human)"},
    "BotKill":       {"color": "#E040FB", "symbol": "x",              "size": 8,  "label": "Kill (Bot)"},
    "BotKilled":     {"color": "#CE93D8", "symbol": "x-open",         "size": 8,  "label": "Bot Death"},
    "KilledByStorm": {"color": "#00E5FF", "symbol": "diamond",        "size": 12, "label": "Storm Death"},
    "Loot":          {"color": "#FFEA00", "symbol": "star",           "size": 9,  "label": "Loot"},
}

# ── DATA LOADING ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_parquet("data/processed_data.parquet")
    df["ts_ms"] = pd.to_numeric(df["ts_ms"], errors="coerce")
    return df

@st.cache_data
def load_minimap(map_id):
    path = MINIMAP_PATHS.get(map_id)
    if path and os.path.exists(path):
        return Image.open(path).convert("RGB")
    return None

# ── BUILD FIGURE ──────────────────────────────────────────────────────────────
def build_figure(df_filtered, minimap_img, selected_events, show_paths, opacity):
    fig = go.Figure()

    # Background minimap
    if minimap_img:
        img_array = np.array(minimap_img)
        fig.add_layout_image(
            dict(
                source=minimap_img,
                xref="x", yref="y",
                x=0, y=0,
                sizex=1024, sizey=1024,
                sizing="stretch",
                opacity=1.0,
                layer="below"
            )
        )

    # Draw paths for each player (only Position events)
    if show_paths:
        path_df = df_filtered[df_filtered["event"].isin(["Position", "BotPosition"])]
        for uid, grp in path_df.groupby("user_id"):
            grp_sorted = grp.sort_values("ts_ms")
            is_bot = grp_sorted["is_bot"].iloc[0]
            color = "rgba(180,180,180,0.25)" if is_bot else "rgba(79,195,247,0.3)"
            fig.add_trace(go.Scatter(
                x=grp_sorted["px"],
                y=grp_sorted["py"],
                mode="lines",
                line=dict(color=color, width=1),
                showlegend=False,
                hoverinfo="skip",
            ))

    # Draw event markers
    for event_type in selected_events:
        ev_df = df_filtered[df_filtered["event"] == event_type]
        if ev_df.empty:
            continue
        style = EVENT_STYLES.get(event_type, {"color": "white", "symbol": "circle", "size": 6, "label": event_type})
        is_bot_event = ev_df["is_bot"].iloc[0] if not ev_df.empty else False

        hover_text = ev_df.apply(
            lambda r: f"<b>{event_type}</b><br>Player: {str(r['user_id'])[:8]}...<br>Pos: ({r['px']:.0f}, {r['py']:.0f})",
            axis=1
        )

        fig.add_trace(go.Scatter(
            x=ev_df["px"],
            y=ev_df["py"],
            mode="markers",
            name=style["label"],
            marker=dict(
                color=style["color"],
                symbol=style["symbol"],
                size=style["size"],
                opacity=opacity,
                line=dict(width=0.5, color="white")
            ),
            text=hover_text,
            hovertemplate="%{text}<extra></extra>",
        ))

    fig.update_layout(
        xaxis=dict(range=[0, 1024], showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(range=[1024, 0], showgrid=False, zeroline=False, showticklabels=False, scaleanchor="x"),
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        legend=dict(
            bgcolor="rgba(14,17,23,0.85)",
            bordercolor="#333",
            borderwidth=1,
            font=dict(color="white", size=11),
            x=0.01, y=0.99,
        ),
        height=700,
    )
    return fig


def build_heatmap(df_filtered, minimap_img, heatmap_type):
    # Filter events for each heatmap type
    event_map = {
        "Kill Zones":    ["Kill", "BotKill"],
        "Death Zones":   ["Killed", "BotKilled", "KilledByStorm"],
        "Traffic (Movement)": ["Position", "BotPosition"],
        "Loot Hotspots": ["Loot"],
    }
    events = event_map.get(heatmap_type, [])
    hm_df = df_filtered[df_filtered["event"].isin(events)]

    if hm_df.empty:
        st.warning(f"No data for heatmap type: {heatmap_type}")
        return None

    color_map = {
        "Kill Zones":    "Reds",
        "Death Zones":   "Oranges",
        "Traffic (Movement)": "Blues",
        "Loot Hotspots": "Yellows",
    }

    fig = go.Figure()

    if minimap_img:
        fig.add_layout_image(
            dict(
                source=minimap_img,
                xref="x", yref="y",
                x=0, y=0,
                sizex=1024, sizey=1024,
                sizing="stretch",
                opacity=1.0,
                layer="below"
            )
        )

    fig.add_trace(go.Histogram2dContour(
        x=hm_df["px"],
        y=hm_df["py"],
        colorscale=color_map.get(heatmap_type, "Hot"),
        reversescale=False,
        showscale=True,
        opacity=0.65,
        contours=dict(showlabels=False),
        ncontours=20,
        line=dict(width=0),
    ))

    fig.update_layout(
        xaxis=dict(range=[0, 1024], showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(range=[1024, 0], showgrid=False, zeroline=False, showticklabels=False, scaleanchor="x"),
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        height=700,
    )
    return fig


# ── TIMELINE ──────────────────────────────────────────────────────────────────
def build_timeline_frame(df_match, minimap_img, ts_cutoff):
    df_slice = df_match[df_match["ts_ms"] <= ts_cutoff]
    return build_figure(df_slice, minimap_img, list(EVENT_STYLES.keys()), show_paths=True, opacity=0.8)


# ── SIDEBAR ───────────────────────────────────────────────────────────────────
def render_sidebar(df):
    st.sidebar.image("minimaps/AmbroseValley_Minimap.png", use_container_width=True)
    st.sidebar.markdown("## 🎮 LILA BLACK\n### Level Design Tool")
    st.sidebar.markdown("---")

    # Map filter
    maps = sorted(df["map_id"].unique())
    selected_map = st.sidebar.selectbox("🗺️ Map", maps)

    # Date filter
    dates = ["All Dates"] + sorted(df["date"].unique())
    selected_date = st.sidebar.selectbox("📅 Date", dates)

    # Filter df by map/date
    df_map = df[df["map_id"] == selected_map]
    if selected_date != "All Dates":
        df_map = df_map[df_map["date"] == selected_date]

    # Match filter
    matches = sorted(df_map["match_id_clean"].unique())
    match_options = ["All Matches (Aggregate)"] + matches
    selected_match = st.sidebar.selectbox("🎯 Match", match_options)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🔍 Display Options")

    show_paths = st.sidebar.checkbox("Show Movement Paths", value=True)
    marker_opacity = st.sidebar.slider("Marker Opacity", 0.1, 1.0, 0.7, 0.05)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📌 Event Types")
    all_events = list(EVENT_STYLES.keys())
    selected_events = []
    for ev in all_events:
        style = EVENT_STYLES[ev]
        if st.sidebar.checkbox(f"{style['label']}", value=True, key=f"ev_{ev}"):
            selected_events.append(ev)

    return selected_map, selected_date, selected_match, df_map, show_paths, marker_opacity, selected_events


# ── STATS PANEL ───────────────────────────────────────────────────────────────
def render_stats(df_view):
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Events", f"{len(df_view):,}")
    c2.metric("Unique Players", df_view[~df_view["is_bot"]]["user_id"].nunique())
    c3.metric("Bots", df_view[df_view["is_bot"]]["user_id"].nunique())
    kills = len(df_view[df_view["event"].isin(["Kill", "BotKill"])])
    c4.metric("Total Kills", kills)
    storm = len(df_view[df_view["event"] == "KilledByStorm"])
    c5.metric("Storm Deaths", storm)


# ── MAIN APP ──────────────────────────────────────────────────────────────────
def main():
    # Load data
    with st.spinner("Loading data..."):
        df = load_data()

    # Sidebar
    selected_map, selected_date, selected_match, df_map, show_paths, marker_opacity, selected_events = render_sidebar(df)

    # Apply match filter
    if selected_match == "All Matches (Aggregate)":
        df_view = df_map
    else:
        df_view = df_map[df_map["match_id_clean"] == selected_match]

    # Load minimap
    minimap_img = load_minimap(selected_map)

    # ── TABS ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs(["🗺️  Map View", "🔥  Heatmaps", "⏱️  Timeline"])

    # ── TAB 1: MAP VIEW ───────────────────────────────────────────────────────
    with tab1:
        st.markdown(f"### {selected_map}  —  {selected_date}  —  {selected_match}")
        render_stats(df_view)
        st.markdown("---")

        if df_view.empty:
            st.warning("No data for this selection.")
        else:
            fig = build_figure(df_view, minimap_img, selected_events, show_paths, marker_opacity)
            st.plotly_chart(fig, use_container_width=True)

    # ── TAB 2: HEATMAPS ───────────────────────────────────────────────────────
    with tab2:
        st.markdown(f"### Heatmap — {selected_map}")
        heatmap_type = st.radio(
            "Heatmap Type",
            ["Kill Zones", "Death Zones", "Traffic (Movement)", "Loot Hotspots"],
            horizontal=True
        )
        if df_view.empty:
            st.warning("No data for this selection.")
        else:
            hfig = build_heatmap(df_view, minimap_img, heatmap_type)
            if hfig:
                st.plotly_chart(hfig, use_container_width=True)

    # ── TAB 3: TIMELINE ───────────────────────────────────────────────────────
    with tab3:
        st.markdown("### Match Timeline Playback")

        if selected_match == "All Matches (Aggregate)":
            st.info("👆 Select a specific match from the sidebar to use timeline playback.")
        elif df_view.empty:
            st.warning("No data for this match.")
        else:
            ts_min = int(df_view["ts_ms"].min())
            ts_max = int(df_view["ts_ms"].max())
            duration_s = (ts_max - ts_min) / 1000

            st.markdown(f"**Match duration:** {duration_s:.0f} seconds ({duration_s/60:.1f} min)")

            ts_cutoff = st.slider(
                "⏱️ Scrub through match time",
                min_value=ts_min,
                max_value=ts_max,
                value=ts_min + (ts_max - ts_min) // 2,
                step=max(1, (ts_max - ts_min) // 200),
                format="%d ms"
            )

            elapsed = (ts_cutoff - ts_min) / 1000
            st.markdown(f"**Showing events up to:** {elapsed:.0f}s into the match")

            tfig = build_timeline_frame(df_view, minimap_img, ts_cutoff)
            st.plotly_chart(tfig, use_container_width=True)

            # Event count over time chart
            st.markdown("#### Event Frequency Over Time")
            df_combat = df_view[df_view["event"].isin(["Kill", "Killed", "BotKill", "BotKilled", "KilledByStorm", "Loot"])]
            if not df_combat.empty:
                df_combat = df_combat.copy()
                df_combat["time_bin"] = ((df_combat["ts_ms"] - ts_min) / 10000).astype(int) * 10
                chart_df = df_combat.groupby(["time_bin", "event"]).size().reset_index(name="count")
                efig = px.line(chart_df, x="time_bin", y="count", color="event",
                               labels={"time_bin": "Time (seconds)", "count": "Events"},
                               color_discrete_map={
                                   "Kill": "#FF1744", "Killed": "#FF6D00",
                                   "BotKill": "#E040FB", "BotKilled": "#CE93D8",
                                   "KilledByStorm": "#00E5FF", "Loot": "#FFEA00"
                               })
                efig.update_layout(paper_bgcolor="#0e1117", plot_bgcolor="#1a1d23",
                                   font=dict(color="white"), height=250)
                st.plotly_chart(efig, use_container_width=True)


if __name__ == "__main__":
    main()
