"""
╔══════════════════════════════════════════════════════════════════════╗
║   core/visualizations.py                                             ║
║   Auto-selects and renders the right chart based on query intent     ║
║   Charts: map, depth profile, time series, heatmap, T-S diagram,    ║
║            scatter, bar, comparison                                  ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Colour palette (deep-sea bioluminescence) ─────────────────────────────────
TEAL       = "#00e5c8"
BLUE       = "#4ab8ff"
AMBER      = "#ffb347"
CORAL      = "#ff7070"
PURPLE     = "#b47aff"
BG         = "#030b17"
GRID       = "rgba(0,220,200,0.07)"
FONT_COLOR = "#b8c8e0"

PLOTLY_LAYOUT = dict(
    paper_bgcolor = BG,
    plot_bgcolor  = "rgba(4,15,28,0.8)",
    font          = dict(family="DM Mono, monospace", color=FONT_COLOR, size=11),
    margin        = dict(l=50, r=20, t=50, b=50),
    xaxis         = dict(gridcolor=GRID, zerolinecolor=GRID),
    yaxis         = dict(gridcolor=GRID, zerolinecolor=GRID),
    legend        = dict(bgcolor="rgba(3,11,23,0.8)", bordercolor=GRID, borderwidth=1),
    coloraxis_colorbar = dict(tickfont=dict(color=FONT_COLOR)),
)

TEMP_SCALE  = [[0,"#08084a"],[0.25,"#0a3a7a"],[0.5,"#0096a0"],[0.75,"#00e5c8"],[1,"#ff6030"]]
SAL_SCALE   = [[0,"#08084a"],[0.5,"#1a5a9a"],[1,"#e0f0ff"]]
DEPTH_SCALE = [[0,"#00e5c8"],[0.5,"#0060a0"],[1,"#020820"]]
OXY_SCALE   = [[0,"#8b0000"],[0.5,"#ff7f00"],[1,"#00e5c8"]]


def _layout(**kwargs):
    d = dict(PLOTLY_LAYOUT)
    d.update(kwargs)
    return d


def _has_cols(df, *cols):
    return all(c in df.columns for c in cols)


# ══════════════════════════════════════════════════════════════════════════════
# INDIVIDUAL CHART RENDERERS
# ══════════════════════════════════════════════════════════════════════════════

def chart_map(df: pd.DataFrame, st) -> bool:
    """Scatter map of float positions."""
    if not _has_cols(df, "latitude", "longitude"):
        return False

    color_col = None
    color_label = ""
    for c in ["temperature", "salinity", "oxygen", "chlorophyll"]:
        if c in df.columns:
            color_col = c
            color_label = c.capitalize()
            break

    scale = TEMP_SCALE if color_col == "temperature" else SAL_SCALE

    hover_data = {c: True for c in ["float_id","year","month","depth"] if c in df.columns}

    fig = px.scatter_mapbox(
        df.dropna(subset=["latitude","longitude"]),
        lat="latitude", lon="longitude",
        color=color_col,
        color_continuous_scale=scale if color_col else None,
        hover_data=hover_data,
        zoom=2,
        center={"lat": -10, "lon": 75},
        mapbox_style="carto-darkmatter",
        title=f"ARGO Float Positions — {color_label or 'Locations'}",
        labels={color_col: color_label} if color_col else {},
    )
    fig.update_layout(**_layout(height=520))
    st.plotly_chart(fig, use_container_width=True)
    return True


def chart_depth_profile(df: pd.DataFrame, st) -> bool:
    """Vertical depth profile — multiple parameters if available."""
    depth_col = None
    for c in ["depth", "pressure_adj"]:
        if c in df.columns:
            depth_col = c
            break
    if not depth_col:
        return False

    param_cols = [c for c in ["temperature","salinity","oxygen","chlorophyll","nitrate","ph"]
                  if c in df.columns]
    if not param_cols:
        return False

    # Sort by depth
    df_sorted = df.dropna(subset=[depth_col]).sort_values(depth_col)

    # If multiple params, make subplots
    n = len(param_cols)
    colors = [TEAL, BLUE, AMBER, CORAL, PURPLE, "#aaffaa"]

    fig = make_subplots(rows=1, cols=min(n, 3),
                        shared_yaxes=True,
                        subplot_titles=[c.capitalize() for c in param_cols[:3]])

    for i, (col, color) in enumerate(zip(param_cols[:3], colors[:3])):
        col_data = df_sorted.dropna(subset=[col])
        if col_data.empty:
            continue
        # Aggregate if too many points
        if len(col_data) > 500:
            col_data = col_data.groupby(
                col_data[depth_col].round(-1)
            )[col].mean().reset_index()
            col_data.columns = [depth_col, col]

        fig.add_trace(
            go.Scatter(
                x=col_data[col], y=col_data[depth_col],
                mode="lines+markers",
                line=dict(color=color, width=2),
                marker=dict(size=3, color=color),
                name=col.capitalize(),
            ),
            row=1, col=i+1
        )

    fig.update_yaxes(autorange="reversed", title_text="Depth (dbar)")
    fig.update_layout(**_layout(
        height=500,
        title="Depth Profile",
        showlegend=True,
    ))
    st.plotly_chart(fig, use_container_width=True)
    return True


def chart_timeseries(df: pd.DataFrame, st) -> bool:
    """Time series — annual or monthly trends."""
    if "year" not in df.columns:
        return False

    param_cols = [c for c in df.columns
                  if any(p in c for p in ["temp","sal","oxygen","chloro","nitrate","ph"])
                  and df[c].dtype in [np.float64, np.float32, float]]

    if not param_cols:
        # Try any numeric except lat/lon/depth
        param_cols = [c for c in df.select_dtypes(include="number").columns
                      if c not in ["latitude","longitude","depth","year","month",
                                   "pressure_qc","temperature_qc","salinity_qc"]]

    if not param_cols:
        return False

    colors = [TEAL, BLUE, AMBER, CORAL, PURPLE]

    # Build time axis
    if "month" in df.columns:
        df = df.copy()
        df["time"] = pd.to_datetime(
            df["year"].astype(str) + "-" + df["month"].astype(str).str.zfill(2),
            format="%Y-%m", errors="coerce"
        )
        x_col = "time"
        x_title = "Year-Month"
    else:
        x_col = "year"
        x_title = "Year"

    fig = go.Figure()
    for col, color in zip(param_cols[:4], colors):
        sub = df.dropna(subset=[x_col, col]).sort_values(x_col)
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(
            x=sub[x_col], y=sub[col],
            mode="lines+markers",
            name=col.replace("_", " ").title(),
            line=dict(color=color, width=2),
            marker=dict(size=4),
        ))

    fig.update_layout(**_layout(
        title="Time Series",
        xaxis_title=x_title,
        yaxis_title="Value",
        height=420,
    ))
    st.plotly_chart(fig, use_container_width=True)
    return True


def chart_heatmap(df: pd.DataFrame, st) -> bool:
    """Spatial heatmap — latitude/longitude grid."""
    lat_col = lon_col = val_col = None

    for c in df.columns:
        if "lat" in c.lower():  lat_col = c
        if "lon" in c.lower():  lon_col = c

    if not lat_col or not lon_col:
        return False

    for c in ["avg_temp","avg_temperature","temperature","avg_sal","avg_salinity","salinity"]:
        if c in df.columns:
            val_col = c
            break
    if not val_col:
        num_cols = [c for c in df.select_dtypes(include="number").columns
                    if c not in [lat_col, lon_col]]
        if num_cols:
            val_col = num_cols[0]

    if not val_col:
        return False

    scale = TEMP_SCALE if "temp" in val_col.lower() else SAL_SCALE
    label = val_col.replace("avg_","").replace("_"," ").title()

    fig = px.density_mapbox(
        df.dropna(subset=[lat_col, lon_col, val_col]),
        lat=lat_col, lon=lon_col, z=val_col,
        radius=15,
        zoom=2,
        center={"lat": -10, "lon": 75},
        mapbox_style="carto-darkmatter",
        color_continuous_scale=scale,
        title=f"Spatial Distribution — {label}",
        labels={val_col: label},
    )
    fig.update_layout(**_layout(height=520))
    st.plotly_chart(fig, use_container_width=True)
    return True


def chart_ts_diagram(df: pd.DataFrame, st) -> bool:
    """T-S (Temperature-Salinity) diagram."""
    if not _has_cols(df, "temperature", "salinity"):
        return False

    sub = df.dropna(subset=["temperature","salinity"])
    if len(sub) < 10:
        return False

    color_col = "depth" if "depth" in df.columns else None
    scale = DEPTH_SCALE

    fig = px.scatter(
        sub,
        x="salinity", y="temperature",
        color=color_col,
        color_continuous_scale=scale,
        opacity=0.6,
        title="T-S Diagram — Water Mass Analysis",
        labels={"salinity":"Salinity (PSU)", "temperature":"Temperature (°C)",
                "depth":"Depth (dbar)"},
        hover_data={c: True for c in ["float_id","year","depth","latitude","longitude"]
                    if c in df.columns},
    )
    fig.update_traces(marker=dict(size=3))
    fig.update_layout(**_layout(height=480))
    st.plotly_chart(fig, use_container_width=True)
    return True


def chart_bgc_profile(df: pd.DataFrame, st) -> bool:
    """BGC parameter profiles vs depth."""
    depth_col = "depth" if "depth" in df.columns else None
    if not depth_col:
        return False

    bgc_cols = [c for c in ["oxygen","chlorophyll","nitrate","ph","backscatter700"]
                if c in df.columns]
    if not bgc_cols:
        return False

    colors = [AMBER, TEAL, CORAL, PURPLE, BLUE]
    df_s = df.dropna(subset=[depth_col]).sort_values(depth_col)

    fig = go.Figure()
    for col, color in zip(bgc_cols, colors):
        sub = df_s.dropna(subset=[col])
        if sub.empty:
            continue
        if len(sub) > 300:
            sub = sub.groupby(sub[depth_col].round(-1))[col].mean().reset_index()
            sub.columns = [depth_col, col]
        fig.add_trace(go.Scatter(
            x=sub[col], y=sub[depth_col],
            mode="lines+markers",
            name=col.replace("_"," ").title(),
            line=dict(color=color, width=2),
            marker=dict(size=3),
        ))

    fig.update_yaxes(autorange="reversed", title_text="Depth (dbar)")
    fig.update_layout(**_layout(
        title="BGC Parameter Depth Profiles",
        xaxis_title="Value",
        height=480,
    ))
    st.plotly_chart(fig, use_container_width=True)
    return True


def chart_bar(df: pd.DataFrame, st) -> bool:
    """Bar chart for grouped / categorical data."""
    cat_cols = [c for c in ["year","month","float_id","region"] if c in df.columns]
    num_cols = [c for c in df.select_dtypes(include="number").columns
                if c not in ["latitude","longitude","year","month",
                             "temperature_qc","salinity_qc","pressure_qc"]]
    if not cat_cols or not num_cols:
        return False

    x = cat_cols[0]
    y = num_cols[0]
    sub = df[[x, y]].dropna()

    if len(sub) > 50:
        sub = sub.groupby(x)[y].mean().reset_index()

    fig = px.bar(
        sub, x=x, y=y,
        title=f"{y.replace('_',' ').title()} by {x.title()}",
        labels={y: y.replace("_"," ").title(), x: x.title()},
        color=y,
        color_continuous_scale=TEMP_SCALE,
    )
    fig.update_layout(**_layout(height=400))
    st.plotly_chart(fig, use_container_width=True)
    return True


def chart_comparison(df: pd.DataFrame, intent: dict, st) -> bool:
    """Side-by-side comparison chart."""
    if not intent.get("is_comparison"):
        return False

    num_cols = [c for c in df.select_dtypes(include="number").columns
                if c not in ["latitude","longitude","temperature_qc","salinity_qc",
                             "pressure_qc","oxygen_qc","position_qc"]]
    if not num_cols:
        return False

    group_col = None
    for c in ["year","month","float_id"]:
        if c in df.columns and df[c].ndim == 1:
            group_col = c
            break
    if not group_col:
        return False

    try:
        colors = [TEAL, BLUE, AMBER, CORAL]
        fig = go.Figure()
        for col, color in zip(num_cols[:3], colors):
            sub = df[[group_col, col]].copy()
            sub[group_col] = sub[group_col].astype(str)
            sub = sub.dropna()
            if sub.empty:
                continue
            agg = sub.groupby(group_col, as_index=False)[col].mean()
            fig.add_trace(go.Bar(
                x=agg[group_col],
                y=agg[col],
                name=col.replace("_"," ").title(),
                marker_color=color,
            ))
        fig.update_layout(**_layout(
            title="Comparison",
            barmode="group",
            xaxis_title=group_col.title(),
            height=420,
        ))
        st.plotly_chart(fig, use_container_width=True)
        return True
    except Exception:
        return False


# ══════════════════════════════════════════════════════════════════════════════
# MAIN DISPATCHER
# ══════════════════════════════════════════════════════════════════════════════

def render_all(df: pd.DataFrame, intent: dict, st) -> bool:
    """
    Auto-select and render the best visualizations for the given data + intent.
    Returns True if at least one chart was rendered.
    """
    if df is None or df.empty:
        return False

    rendered = False

    # Priority order based on intent flags
    if intent.get("is_ts_diagram"):
        rendered |= chart_ts_diagram(df, st)

    if intent.get("is_heatmap") and _has_cols(df, "latitude", "longitude"):
        rendered |= chart_heatmap(df, st)
    elif intent.get("is_map") and _has_cols(df, "latitude", "longitude"):
        rendered |= chart_map(df, st)

    if intent.get("is_profile"):
        rendered |= chart_depth_profile(df, st)

    if intent.get("is_bgc"):
        rendered |= chart_bgc_profile(df, st)

    if intent.get("is_timeseries"):
        rendered |= chart_timeseries(df, st)

    if intent.get("is_comparison"):
        rendered |= chart_comparison(df, intent, st)

    # Fallbacks — always try to show something useful
    if not rendered:
        # Try map
        if _has_cols(df, "latitude", "longitude"):
            rendered |= chart_map(df, st)

        # Try depth profile
        if not rendered and "depth" in df.columns:
            rendered |= chart_depth_profile(df, st)

        # Try time series
        if not rendered and "year" in df.columns:
            rendered |= chart_timeseries(df, st)

        # Try T-S
        if not rendered and _has_cols(df, "temperature", "salinity"):
            rendered |= chart_ts_diagram(df, st)

        # Try bar
        if not rendered:
            rendered |= chart_bar(df, st)

    return rendered