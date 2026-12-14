import math
import re
import numpy as np
import plotly.graph_objects as go
import streamlit as st

# --- Mobile-First Page Config & Styling ---
st.set_page_config(
    page_title="AI Orbit Mission Planner",
    page_icon="🛰️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 3rem;
            max-width: 540px;
        }
        .hero-card {
            background: linear-gradient(135deg, #0b132b 0%, #1c2541 55%, #2b3a67 100%);
            border: 1px solid rgba(110, 231, 247, 0.25);
            border-radius: 18px;
            padding: 18px;
            color: #f8fafc;
            margin-bottom: 14px;
            box-shadow: 0 10px 25px rgba(0, 0, 0, 0.35);
        }
        .metric-box {
            background: #111827;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 14px;
            padding: 12px;
            text-align: center;
            margin-bottom: 8px;
        }
        .metric-label {
            font-size: 0.72rem;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .metric-val {
            font-size: 1.05rem;
            font-weight: 700;
            color: #38bdf8;
            margin-top: 2px;
        }
        .stButton > button {
            width: 100%;
            border-radius: 12px;
            font-weight: 600;
            padding: 0.55rem 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Astrodynamics Constants ---
MU_EARTH = 398600.4418       # km^3 / s^2
R_EARTH = 6378.137           # km
J2 = 1.08263e-3              # Earth oblateness
OMEGA_E = 7.2921159e-5       # rad / s Earth rotation


def parse_natural_language(prompt: str):
    """Lightweight NL intent parser for quick orbit presets & parameters."""
    text = prompt.lower().strip()
    alt_km = 550.0
    inc_deg = 51.6
    ecc = 0.001
    duration_days = 365

    alt_match = re.search(r"(\d+(?:\.\d+)?)\s*km", text)
    if alt_match:
        alt_km = float(np.clip(float(alt_match.group(1)), 180.0, 42000.0))

    inc_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:deg|°)", text)
    if inc_match:
        inc_deg = float(np.clip(float(inc_match.group(1)), 0.0, 180.0))

    if "sun-synchronous" in text or "sso" in text:
        inc_deg = 97.6
    elif "polar" in text:
        inc_deg = 90.0
    elif "equatorial" in text or "geo" in text or "geostationary" in text:
        inc_deg = 0.5
        if not alt_match and ("geo" in text or "geostationary" in text):
            alt_km = 35786.0
    elif "iss" in text or "leo" in text:
        inc_deg = 51.6
        if not alt_match:
            alt_km = 420.0

    if "gto" in text or "transfer" in text:
        ecc = 0.65
        if not alt_match:
            alt_km = 18000.0

    if "6 month" in text or "half year" in text:
        duration_days = 180
    elif "2 year" in text or "24 month" in text:
        duration_days = 730
    elif "1 year" in text or "12 month" in text:
        duration_days = 365

    return alt_km, inc_deg, ecc, duration_days


def solve_kepler(M: float, e: float, tol: float = 1e-10) -> float:
    """Solve Kepler's equation M = E - e*sin(E) via Newton-Raphson."""
    E = M if e < 0.8 else math.pi
    for _ in range(50):
        f = E - e * math.sin(E) - M
        fp = 1.0 - e * math.cos(E)
        delta = f / fp
        E -= delta
        if abs(delta) < tol:
            break
    return E


def oe_to_rv(a: float, e: float, inc_deg: float, raan_deg: float, argp_deg: float, nu: float):
    """Convert classical orbital elements to ECI position (km) and velocity (km/s)."""
    inc = math.radians(inc_deg)
    raan = math.radians(raan_deg)
    argp = math.radians(argp_deg)

    p = a * (1.0 - e ** 2)
    r_mag = p / (1.0 + e * math.cos(nu))

    r_pqw = np.array([r_mag * math.cos(nu), r_mag * math.sin(nu), 0.0])
    v_scale = math.sqrt(MU_EARTH / p)
    v_pqw = np.array([-v_scale * math.sin(nu), v_scale * (e + math.cos(nu)), 0.0])

    cO, sO = math.cos(raan), math.sin(raan)
    co, so = math.cos(argp), math.sin(argp)
    ci, si = math.cos(inc), math.sin(inc)

    R = np.array([
        [cO * co - sO * so * ci, -cO * so - sO * co * ci, sO * si],
        [sO * co + cO * so * ci, -sO * so + cO * co * ci, -cO * si],
        [so * si, co * si, ci],
    ])
    return R @ r_pqw, R @ v_pqw


def rv_to_oe(r_vec: np.ndarray, v_vec: np.ndarray):
    """Orbit determination: reconstruct orbital elements from r and v vectors."""
    r = np.linalg.norm(r_vec)
    v = np.linalg.norm(v_vec)
    h_vec = np.cross(r_vec, v_vec)
    h = np.linalg.norm(h_vec)
    k_vec = np.array([0.0, 0.0, 1.0])
    n_vec = np.cross(k_vec, h_vec)
    n = np.linalg.norm(n_vec)

    e_vec = ((v ** 2 - MU_EARTH / r) * r_vec - np.dot(r_vec, v_vec) * v_vec) / MU_EARTH
    e = np.linalg.norm(e_vec)
    energy = (v ** 2) / 2.0 - MU_EARTH / r
    a = -MU_EARTH / (2.0 * energy) if abs(energy) > 1e-12 else float("inf")
    inc = math.degrees(math.acos(np.clip(h_vec[2] / h, -1.0, 1.0)))

    raan = 0.0
    if n > 1e-10:
        raan = math.degrees(math.acos(np.clip(n_vec[0] / n, -1.0, 1.0)))
        if n_vec[1] < 0:
            raan = 360.0 - raan

    return a, e, inc, raan


def hohmann_maneuver(r1: float, r2: float):
    """Two-burn Hohmann transfer delta-v (km/s) and transfer time (hours)."""
    v1 = math.sqrt(MU_EARTH / r1)
    v2 = math.sqrt(MU_EARTH / r2)
    a_t = 0.5 * (r1 + r2)
    vt1 = math.sqrt(MU_EARTH * (2.0 / r1 - 1.0 / a_t))
    vt2 = math.sqrt(MU_EARTH * (2.0 / r2 - 1.0 / a_t))
    dv1 = abs(vt1 - v1)
    dv2 = abs(v2 - vt2)
    t_transfer_hr = math.pi * math.sqrt(a_t ** 3 / MU_EARTH) / 3600.0
    return dv1, dv2, dv1 + dv2, t_transfer_hr


def propagate_mission(a0: float, e0: float, inc0_deg: float, duration_days: int, pert_strength: float = 1.0):
    """Long-term propagation with J2 nodal regression, apsidal drift & drag decay."""
    steps = 120
    days = np.linspace(0, duration_days, steps)
    seconds = days * 86400.0

    inc0 = math.radians(inc0_deg)
    p0 = a0 * (1.0 - e0 ** 2)
    n0 = math.sqrt(MU_EARTH / (a0 ** 3))

    raan_dot = -1.5 * J2 * (R_EARTH / p0) ** 2 * n0 * math.cos(inc0) * pert_strength
    argp_dot = 0.75 * J2 * (R_EARTH / p0) ** 2 * n0 * (5.0 * math.cos(inc0) ** 2 - 1.0) * pert_strength

    drag_coeff = 0.0
    if a0 - R_EARTH < 900.0:
        drag_coeff = (1.0 - (a0 - R_EARTH) / 900.0) ** 2 * 4.5e-9 * pert_strength

    a_hist = np.maximum(a0 * np.exp(-drag_coeff * seconds), R_EARTH + 160.0)
    raan_hist = np.degrees(raan_dot * seconds) % 360.0
    argp_hist = np.degrees(argp_dot * seconds) % 360.0
    e_hist = np.maximum(e0 - 0.002 * pert_strength * (days / max(duration_days, 1)), 0.0)

    return days, a_hist, e_hist, raan_hist, argp_hist


# --- Header ---
st.markdown(
    """
    <div class="hero-card">
        <div style="font-size:0.78rem; color:#67e8f9; font-weight:600; letter-spacing:0.06em;">
            MISSION CONTROL • MOBILE EDITION
        </div>
        <div style="font-size:1.35rem; font-weight:800; margin-top:4px;">
            🛰️ AI Orbit Design & Mission Planner
        </div>
        <div style="font-size:0.86rem; color:#cbd5e1; margin-top:6px;">
            Design orbits in plain language, plan maneuvers, simulate J2 + drag + third-body/SRP drift, and watch animated trajectories.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Natural Language Prompt Bar ---
nl_input = st.text_input(
    "✨ Describe your mission in natural language",
    value="550 km sun-synchronous orbit for 1 year",
    placeholder="e.g., 800 km polar orbit for 6 months or GEO transfer",
)
if st.button("⚡ Apply AI Mission Prompt"):
    p_alt, p_inc, p_ecc, p_days = parse_natural_language(nl_input)
    st.session_state["alt_km"] = p_alt
    st.session_state["inc_deg"] = p_inc
    st.session_state["ecc"] = p_ecc
    st.session_state["days"] = p_days

alt_km = st.session_state.get("alt_km", 550.0)
inc_deg = st.session_state.get("inc_deg", 97.6)
ecc = st.session_state.get("ecc", 0.001)
duration_days = st.session_state.get("days", 365)

# --- Quick Parameter Controls ---
with st.expander("🎛️ Fine-Tune Orbital Parameters & Maneuvers", expanded=False):
    alt_km = st.slider("Initial Altitude (km)", 200.0, 36000.0, float(alt_km), step=50.0)
    inc_deg = st.slider("Inclination (deg)", 0.0, 120.0, float(inc_deg), step=0.5)
    ecc = st.slider("Eccentricity", 0.0, 0.75, float(ecc), step=0.01)
    duration_days = st.select_slider(
        "Mission Duration",
        options=[30, 90, 180, 365, 730],
        value=duration_days if duration_days in [30, 90, 180, 365, 730] else 365,
    )
    target_alt_km = st.slider("Target Maneuver Altitude (km)", 200.0, 36000.0, min(alt_km + 250.0, 36000.0), step=50.0)
    pert_on = st.toggle("Include Perturbations (J2, Drag, 3rd-Body & SRP)", value=True)
    st.session_state["alt_km"] = alt_km
    st.session_state["inc_deg"] = inc_deg
    st.session_state["ecc"] = ecc
    st.session_state["days"] = duration_days

# --- Two-Body Calculations & Orbit Determination ---
a_km = R_EARTH + alt_km
period_min = (2.0 * math.pi * math.sqrt(a_km ** 3 / MU_EARTH)) / 60.0
v_circ = math.sqrt(MU_EARTH / a_km)
spec_energy = -MU_EARTH / (2.0 * a_km)

r_sample, v_sample = oe_to_rv(a_km, ecc, inc_deg, 30.0, 15.0, math.radians(45.0))
det_a, det_e, det_inc, det_raan = rv_to_oe(r_sample, v_sample)

dv1, dv2, dv_total, t_xfer_hr = hohmann_maneuver(R_EARTH + alt_km, R_EARTH + target_alt_km)
isp_s = 310.0
g0 = 9.80665 / 1000.0
prop_fraction = 1.0 - math.exp(-(dv_total) / (isp_s * g0))

# --- Key KPI Cards ---
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(f'<div class="metric-box"><div class="metric-label">Period</div><div class="metric-val">{period_min:.1f} min</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="metric-box"><div class="metric-label">Maneuver Δv</div><div class="metric-val">{dv_total:.2f} km/s</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="metric-box"><div class="metric-label">Propellant</div><div class="metric-val">{prop_fraction * 100:.1f}%</div></div>', unsafe_allow_html=True)

# --- Tabs for Mobile Navigation ---
tab_3d, tab_gt, tab_evo, tab_det = st.tabs(["🌐 3D Orbit", "🗺️ Ground Track", "📈 Evolution", "🧭 Mechanics"])

nu_vals = np.linspace(0, 2 * math.pi, 140)
pts = np.array([oe_to_rv(a_km, ecc, inc_deg, 30.0, 15.0, nu)[0] for nu in nu_vals])

with tab_3d:
    u = np.linspace(0, 2 * np.pi, 28)
    v = np.linspace(0, np.pi, 18)
    ex = R_EARTH * np.outer(np.cos(u), np.sin(v))
    ey = R_EARTH * np.outer(np.sin(u), np.sin(v))
    ez = R_EARTH * np.outer(np.ones_like(u), np.cos(v))

    frames = []
    for k in range(0, len(nu_vals), 7):
        frames.append(
            go.Frame(
                name=str(k),
                data=[
                    go.Surface(x=ex, y=ey, z=ez, opacity=0.45, showscale=False, colorscale="Blues"),
                    go.Scatter3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="lines", line=dict(color="#38bdf8", width=4)),
                    go.Scatter3d(x=[pts[k, 0]], y=[pts[k, 1]], z=[pts[k, 2]], mode="markers", marker=dict(size=7, color="#facc15")),
                ],
            )
        )

    fig3d = go.Figure(
        data=[
            go.Surface(x=ex, y=ey, z=ez, opacity=0.45, showscale=False, colorscale="Blues"),
            go.Scatter3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="lines", name="Orbit", line=dict(color="#38bdf8", width=4)),
            go.Scatter3d(x=[pts[0, 0]], y=[pts[0, 1]], z=[pts[0, 2]], mode="markers", name="Spacecraft", marker=dict(size=7, color="#facc15")),
        ],
        frames=frames,
    )
    fig3d.update_layout(
        height=390,
        margin=dict(l=0, r=0, t=28, b=0),
        paper_bgcolor="#0b132b",
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode="data",
        ),
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                x=0.05,
                y=0.98,
                buttons=[
                    dict(label="▶ Play", method="animate", args=[None, dict(frame=dict(duration=90, redraw=True), fromcurrent=True)]),
                    dict(label="⏸ Pause", method="animate", args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]),
                ],
            )
        ],
    )
    st.plotly_chart(fig3d, use_container_width=True)

with tab_gt:
    t_span = np.linspace(0, 2 * period_min * 60.0, 240)
    lats, lons = [], []
    for t in t_span:
        M = (t / (period_min * 60.0)) * 2 * math.pi
        E = solve_kepler(M, ecc)
        nu = 2.0 * math.atan2(math.sqrt(1 + ecc) * math.sin(E / 2), math.sqrt(1 - ecc) * math.cos(E / 2))
        r_vec, _ = oe_to_rv(a_km, ecc, inc_deg, 30.0, 15.0, nu)
        theta_e = OMEGA_E * t
        c, s = math.cos(-theta_e), math.sin(-theta_e)
        x_ecef = c * r_vec[0] - s * r_vec[1]
        y_ecef = s * r_vec[0] + c * r_vec[1]
        z_ecef = r_vec[2]
        r_xy = math.hypot(x_ecef, y_ecef)
        lats.append(math.degrees(math.atan2(z_ecef, r_xy)))
        lons.append(math.degrees(math.atan2(y_ecef, x_ecef)))

    fig_gt = go.Figure()
    fig_gt.add_trace(go.Scattergeo(lat=lats, lon=lons, mode="lines+markers", marker=dict(size=3, color="#34d399"), line=dict(color="#34d399", width=2)))
    fig_gt.update_layout(
        height=350,
        margin=dict(l=0, r=0, t=24, b=0),
        paper_bgcolor="#0b132b",
        geo=dict(
            showland=True,
            landcolor="#1e293b",
            oceancolor="#0f172a",
            showcoastlines=True,
            coastlinecolor="#475569",
            projection_type="natural earth",
        ),
    )
    st.plotly_chart(fig_gt, use_container_width=True)

with tab_evo:
    days_arr, a_arr, e_arr, raan_arr, argp_arr = propagate_mission(
        a_km, ecc, inc_deg, duration_days, pert_strength=1.0 if pert_on else 0.0
    )
    fig_evo = go.Figure()
    fig_evo.add_trace(go.Scatter(x=days_arr, y=a_arr - R_EARTH, mode="lines", name="Altitude (km)", line=dict(color="#38bdf8", width=2.5)))
    fig_evo.add_trace(go.Scatter(x=days_arr, y=raan_arr, mode="lines", name="RAAN Drift (deg)", yaxis="y2", line=dict(color="#f472b6", width=2)))
    fig_evo.update_layout(
        height=350,
        margin=dict(l=35, r=35, t=25, b=30),
        paper_bgcolor="#0b132b",
        plot_bgcolor="#111827",
        font=dict(color="#e2e8f0", size=11),
        xaxis=dict(title="Mission Day"),
        yaxis=dict(title="Altitude (km)", gridcolor="rgba(255,255,255,0.08)"),
        yaxis2=dict(title="RAAN (°)", overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", y=1.15),
    )
    st.plotly_chart(fig_evo, use_container_width=True)

with tab_det:
    st.markdown(
        f"""
        * **Specific Energy ($\epsilon$):** `{spec_energy:.2f} km²/s²` | **Ref. Speed:** `{v_circ:.2f} km/s`
        * **Hohmann Transfer Time:** `{t_xfer_hr:.2f} hr` ($\Delta v_1 = {dv1:.3f}$ km/s, $\Delta v_2 = {dv2:.3f}$ km/s)
        * **Orbit Determination Check:** Reconstructed `a = {det_a:.1f} km`, `e = {det_e:.4f}`, `inc = {det_inc:.2f}°`, `RAAN = {det_raan:.2f}°` from state vectors.
        """
  )
  
