import streamlit as st
import pandas as pd
import numpy as np
import math
import base64
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx
import os

# ==========================================
# 1. KONFIGURASI HALAMAN & CUSTOM CSS TEMA
# ==========================================
st.set_page_config(
    page_title="VRPBMTTW MACS-RVND",
    page_icon="🚚",
    layout="wide"
)

st.markdown("""
    <style>
        .stApp {
            background: linear-gradient(135deg, #f0fdf4 0%, #e8f5e9 100%);
            font-family: 'Inter', system-ui, -apple-system, sans-serif;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #1b5e20 0%, #0f3813 100%) !important;
        }
        [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3, 
        [data-testid="stSidebar"] p, [data-testid="stSidebar"] label {
            color: #ffffff !important;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label {
            background: rgba(255, 255, 255, 0.08);
            border-radius: 10px;
            padding: 10px 14px;
            margin-bottom: 6px;
            border: 1px solid rgba(255, 255, 255, 0.12);
            transition: all 0.2s ease-in-out;
            cursor: pointer;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            background: rgba(255, 255, 255, 0.2);
            transform: translateX(4px);
        }
        [data-testid="stSidebar"] button[kind="secondary"],
        [data-testid="stSidebar"] button,
        [data-testid="stSidebar"] .stButton > button {
            background-color: #dc2626 !important;
            background: #dc2626 !important;
            border: 1px solid #b91c1c !important;
            border-radius: 10px !important;
            box-shadow: 0 4px 12px rgba(220, 38, 38, 0.4) !important;
        }
        [data-testid="stSidebar"] button *,
        [data-testid="stSidebar"] button p,
        [data-testid="stSidebar"] button span,
        [data-testid="stSidebar"] .stButton > button * {
            color: #ffffff !important;
            font-weight: 700 !important;
        }
        div.stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #2e7d32 0%, #1b5e20 100%) !important;
            color: white !important;
            border-radius: 10px !important;
            border: none !important;
            font-weight: 700 !important;
            padding: 14px 28px !important;
            font-size: 16px !important;
            letter-spacing: 0.3px !important;
            box-shadow: 0 4px 14px rgba(27, 94, 32, 0.3) !important;
            transition: all 0.2s ease-in-out !important;
        }
        .log-box {
            background-color: #0f172a;
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 18px;
            font-family: 'Fira Code', 'Courier New', monospace;
            font-size: 13.5px;
            line-height: 1.7;
            color: #38bdf8;
            box-shadow: inset 0 2px 4px rgba(0, 0, 0, 0.3);
            max-height: 500px;
            overflow-y: auto;
        }
        .hero-banner {
            background: linear-gradient(135deg, #ffffff 0%, #f1f8e9 100%);
            border: 1px solid #c8e6c9;
            border-radius: 18px;
            padding: 30px 25px;
            text-align: center;
            box-shadow: 0 10px 25px -5px rgba(27, 94, 32, 0.08);
            margin-bottom: 25px;
        }
        .feature-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            padding: 20px;
            text-align: center;
            box-shadow: 0 4px 12px rgba(0,0,0,0.03);
            height: 100%;
            transition: transform 0.2s ease;
        }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 2. HELPER FUNCTIONS & ATURAN PEMBULATAN
# ==========================================

def custom_round_matrix(matrix):
    matrix = np.asarray(matrix, dtype=float)
    rounded = np.zeros_like(matrix, dtype=float)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            frac = round(val - np.floor(val), 5)
            if frac <= 0.5:
                rounded[i, j] = np.floor(val)
            else:
                rounded[i, j] = np.ceil(val)
    return rounded

def custom_round_val(val):
    val = float(val)
    scaled_1000 = round(val * 1000.0, 5)
    d3 = int(math.floor(scaled_1000)) % 10
    if d3 <= 5:
        return math.floor(round(val * 100.0, 5)) / 100.0
    else:
        return math.ceil(round(val * 100.0, 5)) / 100.0

def custom_round_time_matrix(matrix):
    matrix = np.asarray(matrix, dtype=float)
    rounded = np.zeros_like(matrix, dtype=float)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            rounded[i, j] = custom_round_val(matrix[i, j])
    return rounded

def calculate_matrices_from_coords(df, speed=60.0):
    num_nodes = len(df)
    coords = df[['X', 'Y']].values
    
    dist_matrix = np.zeros((num_nodes, num_nodes))
    for i in range(num_nodes):
        for j in range(num_nodes):
            dist_matrix[i, j] = np.sqrt((coords[i][0] - coords[j][0])**2 + (coords[i][1] - coords[j][1])**2)
            
    temp_dist = custom_round_matrix(dist_matrix)
    temp_time = custom_round_time_matrix(dist_matrix / float(speed))
    return temp_dist, temp_time

def clean_uploaded_data(df):
    df = df.copy()
    col_map = {}
    for col in df.columns:
        c_clean = str(col).strip().lower()
        if any(k in c_clean for k in ['tipe', 'type', 'jenis', 'kategori']):
            if 'Tipe' not in col_map.values():
                col_map[col] = 'Tipe'
        elif any(k in c_clean for k in ['demand', 'permintaan', 'beban', 'qty', 'quantity', 'kebutuhan']):
            if 'Demand' not in col_map.values():
                col_map[col] = 'Demand'
        elif any(k in c_clean for k in ['service', 'waktu_layanan', 'waktu layanan', 'servicetime', 'service_time']) or c_clean == 'st':
            if 'Service_Time' not in col_map.values():
                col_map[col] = 'Service_Time'
        elif c_clean in ['x', 'koordinat_x', 'koordinat x', 'lat', 'latitude', 'pos_x']:
            if 'X' not in col_map.values():
                col_map[col] = 'X'
        elif c_clean in ['y', 'koordinat_y', 'koordinat y', 'long', 'longitude', 'pos_y']:
            if 'Y' not in col_map.values():
                col_map[col] = 'Y'
        elif any(k in c_clean for k in ['customer', 'cust', 'node']) or c_clean == 'id' or c_clean.startswith('id'):
            if 'Customer_ID' not in col_map.values():
                col_map[col] = 'Customer_ID'

    df = df.rename(columns=col_map)
    
    if 'Customer_ID' in df.columns:
        s_cid = df['Customer_ID'].iloc[:, 0] if isinstance(df['Customer_ID'], pd.DataFrame) else df['Customer_ID']
        df = df[~s_cid.astype(str).str.upper().str.startswith('S')].copy()
        
    if 'Tipe' in df.columns:
        s_tipe = df['Tipe'].iloc[:, 0] if isinstance(df['Tipe'], pd.DataFrame) else df['Tipe']
        tipe_map = {
            'D': 0, 'DEPOT': 0, '0': 0, 0: 0,
            'L': 1, 'LINEHAUL': 1, 'DELIVERY': 1, '1': 1, 1: 1,
            'B': 2, 'BACKHAUL': 2, 'PICKUP': 2, '2': 2, 2: 2
        }
        df['Tipe'] = s_tipe.astype(str).str.upper().str.strip().map(tipe_map).fillna(1).astype(int)
    else:
        df['Tipe'] = [0] + [1] * (len(df) - 1)

    if 'Customer_ID' in df.columns:
        s_cid = df['Customer_ID'].iloc[:, 0] if isinstance(df['Customer_ID'], pd.DataFrame) else df['Customer_ID']
        s_cid_clean = s_cid.astype(str).str.replace(r'^[DCdc]', '', regex=True)
        s_cid_num = pd.to_numeric(s_cid_clean, errors='coerce')
        if s_cid_num.isna().any():
            df['Customer_ID'] = list(range(len(df)))
        else:
            df['Customer_ID'] = s_cid_num.astype(int)
    else:
        df['Customer_ID'] = list(range(len(df)))

    defaults = {'X': 0.0, 'Y': 0.0, 'Demand': 0.0, 'Service_Time': 0.0}
    for col, default_val in defaults.items():
        if col in df.columns:
            s = df[col].iloc[:, 0] if isinstance(df[col], pd.DataFrame) else df[col]
            df[col] = pd.to_numeric(s, errors='coerce').fillna(default_val)
        else:
            df[col] = default_val

    df['Demand'] = df['Demand'].abs()
    if (df['Service_Time'] > 1.0).any():
        df['Service_Time'] = df['Service_Time'] / 60.0
    df['Service_Time'] = df['Service_Time'].apply(custom_round_val)

    required_cols = ['Customer_ID', 'Tipe', 'X', 'Y', 'Demand', 'Service_Time']
    return df[required_cols].reset_index(drop=True)

def plot_initial_complete_graph(df):
    num_nodes = len(df)
    has_coords = ('X' in df.columns and 'Y' in df.columns and not ((df['X'] == 0).all() and (df['Y'] == 0).all()))
    if has_coords:
        pos = {i: (float(df.loc[i, 'X']), float(df.loc[i, 'Y'])) for i in range(num_nodes)}
    else:
        G_tmp = nx.complete_graph(num_nodes)
        pos = nx.circular_layout(G_tmp)

    fig, ax = plt.subplots(figsize=(13, 8.5), dpi=160)
    ax.set_facecolor('#f8fafc')
    ax.grid(True, linestyle='-', linewidth=0.6, color='#e2e8f0', zorder=0)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    for spine in ['left', 'bottom']:
        ax.spines[spine].set_color('#cbd5e1')
        ax.spines[spine].set_linewidth(0.9)
    ax.tick_params(colors='#64748b', labelsize=8.5)
    ax.set_xlabel("X", fontsize=9.5, fontweight='bold', color='#475569')
    ax.set_ylabel("Y", fontsize=9.5, fontweight='bold', color='#475569')

    edge_alpha = 0.45 if num_nodes <= 25 else (0.25 if num_nodes <= 60 else 0.15)
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            ax.plot(
                [pos[i][0], pos[j][0]],
                [pos[i][1], pos[j][1]],
                linestyle='--',
                linewidth=0.85,
                color='black',
                alpha=edge_alpha,
                zorder=1
            )

    y_vals = [p[1] for p in pos.values()]
    y_span = (max(y_vals) - min(y_vals)) if max(y_vals) != min(y_vals) else 10.0
    y_offset = y_span * 0.022

    depot_indices = [i for i in range(num_nodes) if df.loc[i, 'Tipe'] == 0]
    linehaul_indices = [i for i in range(num_nodes) if df.loc[i, 'Tipe'] == 1]
    backhaul_indices = [i for i in range(num_nodes) if df.loc[i, 'Tipe'] == 2]

    if linehaul_indices:
        ax.scatter(
            [pos[i][0] for i in linehaul_indices],
            [pos[i][1] for i in linehaul_indices],
            s=48, c='#2a9d8f', edgecolors='#1e293b', linewidths=0.7, zorder=4
        )
    if backhaul_indices:
        ax.scatter(
            [pos[i][0] for i in backhaul_indices],
            [pos[i][1] for i in backhaul_indices],
            s=48, c='#f4a261', edgecolors='#1e293b', linewidths=0.7, zorder=4
        )

    font_lbl = 8.0 if num_nodes <= 35 else (7.0 if num_nodes <= 70 else 6.5)
    for i in linehaul_indices + backhaul_indices:
        cid = int(df.loc[i, 'Customer_ID'])
        x, y = pos[i]
        ax.text(
            x, y - y_offset, f"{cid}",
            fontsize=font_lbl, fontweight='semibold', color='#1e293b',
            ha='center', va='top', zorder=5
        )

    for i in depot_indices:
        x, y = pos[i]
        ax.scatter(
            [x], [y], s=130, marker='o', c='#e63946',
            edgecolors='#1e293b', linewidths=1.2, zorder=6
        )
        ax.text(
            x, y - y_offset * 1.15, "D0",
            fontsize=8.5, fontweight='bold', color='#0f172a',
            ha='center', va='top', zorder=7
        )

    legend_handles = [
        Line2D([0], [0], marker='o', color='w', label='Depot (D0)',
               markerfacecolor='#e63946', markeredgecolor='#1e293b', markersize=9.5),
        Line2D([0], [0], marker='o', color='w', label='Customer Linehaul (L)',
               markerfacecolor='#2a9d8f', markeredgecolor='#1e293b', markersize=7),
        Line2D([0], [0], marker='o', color='w', label='Customer Backhaul (B)',
               markerfacecolor='#f4a261', markeredgecolor='#1e293b', markersize=7),
        Line2D([0], [0], color='#475569', lw=1.0, linestyle='--', alpha=0.6,
               label='Sisi Graf Lengkap (Complete Graph)')
    ]

    ax.set_title("Graf Awal (Graf Lengkap / Complete Graph)", fontsize=14, fontweight='bold', color='#0f172a', pad=14)
    ax.margins(0.07)
    ax.legend(
        handles=legend_handles,
        title="Keterangan",
        title_fontproperties={'weight': 'bold', 'size': 9.5},
        loc='upper center',
        bbox_to_anchor=(0.5, -0.09),
        ncol=4,
        frameon=True,
        facecolor='#ffffff',
        edgecolor='#cbd5e1',
        fontsize=8.5,
        columnspacing=1.6,
        handletextpad=0.6
    )

    plt.tight_layout()
    return fig

def plot_routes_graph(df, routes, title="Graf Rute Perjalanan", selected_route_idx=None):
    num_nodes = len(df)
    has_coords = ('X' in df.columns and 'Y' in df.columns and not ((df['X'] == 0).all() and (df['Y'] == 0).all()))
    if has_coords:
        pos = {i: (float(df.loc[i, 'X']), float(df.loc[i, 'Y'])) for i in range(num_nodes)}
    else:
        G_tmp = nx.complete_graph(num_nodes)
        pos = nx.circular_layout(G_tmp)

    fig, ax = plt.subplots(figsize=(13, 8.5), dpi=160)
    ax.set_facecolor('#f8fafc')
    ax.grid(True, linestyle='-', linewidth=0.6, color='#e2e8f0', zorder=0)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    for spine in ['left', 'bottom']:
        ax.spines[spine].set_color('#cbd5e1')
        ax.spines[spine].set_linewidth(0.9)
    ax.tick_params(colors='#64748b', labelsize=8.5)
    ax.set_xlabel("X", fontsize=9.5, fontweight='bold', color='#475569')
    ax.set_ylabel("Y", fontsize=9.5, fontweight='bold', color='#475569')

    palette = [
        '#2563eb', '#dc2626', '#16a34a', '#d97706', '#7c3aed',
        '#0891b2', '#db2777', '#4f46e5', '#65a30d', '#ea580c',
        '#0d9488', '#9333ea', '#be123c', '#0284c7', '#ca8a04'
    ]

    legend_handles = []
    for idx, r in enumerate(routes):
        r_color = palette[idx % len(palette)]
        r_num = r.get('route_num', idx + 1)
        legend_handles.append(
            Line2D([0], [0], color=r_color, lw=1.8, marker='o', markersize=5.5,
                   markerfacecolor=r_color, markeredgecolor='white', markeredgewidth=0.6,
                   label=f"Rute {r_num}")
        )

        if selected_route_idx is not None and idx != selected_route_idx:
            continue

        r_nodes = r['route_nodes']
        for k in range(len(r_nodes) - 1):
            u, v = r_nodes[k], r_nodes[k + 1]
            x1, y1 = pos[u]
            x2, y2 = pos[v]
            ax.annotate(
                "",
                xy=(x2, y2),
                xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.55,head_width=0.32",
                    color=r_color,
                    lw=1.45,
                    alpha=0.85,
                    shrinkA=4,
                    shrinkB=4
                ),
                zorder=2
            )

    y_vals = [p[1] for p in pos.values()]
    y_span = (max(y_vals) - min(y_vals)) if max(y_vals) != min(y_vals) else 10.0
    y_offset = y_span * 0.022

    depot_indices = [i for i in range(num_nodes) if df.loc[i, 'Tipe'] == 0]
    linehaul_indices = [i for i in range(num_nodes) if df.loc[i, 'Tipe'] == 1]
    backhaul_indices = [i for i in range(num_nodes) if df.loc[i, 'Tipe'] == 2]

    if linehaul_indices:
        ax.scatter(
            [pos[i][0] for i in linehaul_indices],
            [pos[i][1] for i in linehaul_indices],
            s=46, c='#2a9d8f', edgecolors='#1e293b', linewidths=0.7, zorder=4
        )
    if backhaul_indices:
        ax.scatter(
            [pos[i][0] for i in backhaul_indices],
            [pos[i][1] for i in backhaul_indices],
            s=46, c='#f4a261', edgecolors='#1e293b', linewidths=0.7, zorder=4
        )

    font_lbl = 8.0 if num_nodes <= 35 else (7.0 if num_nodes <= 70 else 6.5)
    for i in linehaul_indices + backhaul_indices:
        cid = int(df.loc[i, 'Customer_ID'])
        x, y = pos[i]
        ax.text(
            x, y - y_offset, f"{cid}",
            fontsize=font_lbl, fontweight='semibold', color='#1e293b',
            ha='center', va='top', zorder=5
        )

    for i in depot_indices:
        x, y = pos[i]
        ax.scatter(
            [x], [y], s=130, marker='o', c='#e63946',
            edgecolors='#1e293b', linewidths=1.2, zorder=6
        )
        ax.text(
            x, y - y_offset * 1.15, "D0",
            fontsize=8.5, fontweight='bold', color='#0f172a',
            ha='center', va='top', zorder=7
        )

    legend_handles.extend([
        Line2D([0], [0], marker='o', color='w', label='Depot (D0)',
               markerfacecolor='#e63946', markeredgecolor='#1e293b', markersize=9.5),
        Line2D([0], [0], marker='o', color='w', label='Customer Linehaul (L)',
               markerfacecolor='#2a9d8f', markeredgecolor='#1e293b', markersize=7),
        Line2D([0], [0], marker='o', color='w', label='Customer Backhaul (B)',
               markerfacecolor='#f4a261', markeredgecolor='#1e293b', markersize=7),
    ])

    ax.set_title(title, fontsize=14, fontweight='bold', color='#0f172a', pad=14)
    ax.margins(0.07)

    ncol_legend = 4 if len(legend_handles) >= 8 else min(4, max(2, len(legend_handles)))
    ax.legend(
        handles=legend_handles,
        title="Keterangan",
        title_fontproperties={'weight': 'bold', 'size': 9.5},
        loc='upper center',
        bbox_to_anchor=(0.5, -0.09),
        ncol=ncol_legend,
        frameon=True,
        facecolor='#ffffff',
        edgecolor='#cbd5e1',
        fontsize=8.5,
        columnspacing=1.6,
        handletextpad=0.6
    )

    plt.tight_layout()
    return fig

def generate_sample_data():
    return pd.DataFrame({
        'Customer_ID': list(range(11)),
        'Tipe': [0, 1, 2, 1, 1, 1, 2, 1, 1, 1, 2],
        'X': [35, 20, 10, 55, 30, 20, 50, 30, 15, 30, 10],
        'Y': [35, 50, 43, 60, 60, 65, 35, 25, 10, 5, 20],
        'Demand': [0, 5, 9, 16, 16, 12, 19, 23, 20, 8, 19],
        'Service_Time': [0.0] + [custom_round_val(0.1667)]*10
    })

def generate_sample_dist_matrix():
    return np.array([
        [0, 21, 26, 32, 25, 34, 15, 11, 32, 30, 29],
        [21, 0, 12, 36, 14, 15, 34, 27, 40, 46, 32],
        [26, 12, 0, 48, 26, 24, 41, 27, 33, 43, 23],
        [32, 36, 48, 0, 25, 35, 25, 43, 64, 60, 60],
        [25, 14, 26, 25, 0, 11, 32, 35, 52, 55, 45],
        [34, 15, 24, 35, 11, 0, 42, 41, 55, 61, 46],
        [15, 34, 41, 25, 32, 42, 0, 22, 43, 36, 43],
        [11, 27, 27, 43, 35, 41, 22, 0, 21, 20, 21],
        [32, 40, 33, 64, 52, 55, 43, 21, 0, 16, 11],
        [30, 46, 43, 60, 55, 61, 36, 20, 16, 0, 25],
        [29, 32, 23, 60, 45, 46, 43, 21, 11, 25, 0]
    ], dtype=float)

def generate_sample_time_matrix(speed=60.0):
    sample_df = generate_sample_data()
    _, sample_time = calculate_matrices_from_coords(sample_df, speed)
    return sample_time

# Inisialisasi Session State
if 'current_page' not in st.session_state:
    st.session_state.current_page = 1
if 'selected_input_method' not in st.session_state:
    st.session_state.selected_input_method = "Gunakan Data Sampel"
if 'vrp_data' not in st.session_state:
    st.session_state.vrp_data = None
if 'dist_matrix' not in st.session_state:
    st.session_state.dist_matrix = None
if 'time_matrix' not in st.session_state:
    st.session_state.time_matrix = None
if 'vehicle_speed' not in st.session_state:
    st.session_state.vehicle_speed = 60.0
if 'nn_solution' not in st.session_state:
    st.session_state.nn_solution = None
if 'nn_logs' not in st.session_state:
    st.session_state.nn_logs = None
if 'macs_only_solution' not in st.session_state:
    st.session_state.macs_only_solution = None
if 'macs_only_logs' not in st.session_state:
    st.session_state.macs_only_logs = None
if 'macs_only_tau' not in st.session_state:
    st.session_state.macs_only_tau = None
if 'macs_solution' not in st.session_state:
    st.session_state.macs_solution = None
if 'capacity' not in st.session_state:
    st.session_state.capacity = 500.0
if 'max_time' not in st.session_state:
    st.session_state.max_time = 15.0
if 'is_processed' not in st.session_state:
    st.session_state.is_processed = False

def render_header_logo():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    possible_files = [
        "logo_um.png", "logo_um.PNG", "Logo_UM.png", "LOGO_UM.png",
        "logo_um.png.png", "logo_um.jpg", "logo_um.jpeg", "logo.png", "logo.jpg"
    ]
    
    found_path = None
    for filename in possible_files:
        full_path = os.path.join(script_dir, filename)
        if os.path.exists(full_path):
            found_path = full_path
            break
            
    if found_path:
        try:
            with open(found_path, "rb") as img_f:
                encoded = base64.b64encode(img_f.read()).decode()
            ext = os.path.splitext(found_path)[1].lower().replace('.', '')
            if ext == 'jpg':
                ext = 'jpeg'
            col_empty, col_logo = st.columns([7, 3])
            with col_logo:
                st.markdown(
                    f'''
                    <div style="display: flex; justify-content: flex-end; align-items: center; margin-bottom: 10px;">
                        <img src="data:image/{ext};base64,{encoded}" style="width: 130px; height: auto; object-fit: contain;">
                    </div>
                    ''',
                    unsafe_allow_html=True
                )
        except Exception:
            found_path = None

    if not found_path:
        col_empty, col_logo = st.columns([7, 3])
        with col_logo:
            st.markdown(
                '''
                <div style="display: flex; justify-content: flex-end; align-items: center; margin-bottom: 10px;">
                    <div style="background-color: #1b5e20; color: white; padding: 6px 14px; border-radius: 20px; font-weight: bold; font-size: 13px; letter-spacing: 0.5px; box-shadow: 0 2px 5px rgba(0,0,0,0.1);">
                        🏛️ UNIVERSITAS NEGERI MALANG
                    </div>
                </div>
                ''',
                unsafe_allow_html=True
            )

def render_sidebar():
    if st.session_state.current_page == 1:
        st.markdown("""
            <style>
                [data-testid="stSidebar"] {
                    display: none;
                }
            </style>
        """, unsafe_allow_html=True)
    else:
        with st.sidebar:
            st.markdown("""
                <div style="text-align: center; padding: 10px 0 15px 0;">
                    <div style="font-size: 40px; margin-bottom: 5px;">🚚</div>
                    <h2 style="font-size: 20px; font-weight: 800; margin: 0; color: #ffffff;">VRPBMTTW System</h2>
                    <p style="font-size: 12px; color: #a7f3d0; margin-top: 4px; font-weight: 500;">MACS-RVND Optimization Framework</p>
                </div>
            """, unsafe_allow_html=True)
            
            st.markdown("<hr style='border: 0; border-top: 1px solid rgba(255,255,255,0.15); margin: 10px 0 18px 0;'>", unsafe_allow_html=True)
            
            page_options = {
                1: "🏠 Halaman Depan",
                2: "📥 Input Data VRPBMTTW",
                3: "📍 Proses Nearest Neighbor",
                4: "⚡ Optimasi MACS / MACS-RVND",
                5: "📊 Output & Hasil Final"
            }
            
            selected_page = st.radio(
                "NAVIGASI ALUR SISTEM", 
                options=list(page_options.keys()), 
                format_func=lambda x: page_options[x],
                index=st.session_state.current_page - 1
            )
            
            if selected_page != st.session_state.current_page:
                st.session_state.current_page = selected_page
                st.session_state.is_processed = False
                st.rerun()

            st.markdown("<hr style='border: 0; border-top: 1px solid rgba(255,255,255,0.15); margin: 25px 0 20px 0;'>", unsafe_allow_html=True)
            
            if st.button("🔄 Reset Data Aplikasi", use_container_width=True, help="Menghapus semua data input & hasil perhitungan"):
                for key in list(st.session_state.keys()):
                    del st.session_state[key]
                st.session_state.current_page = 2
                st.rerun()

# ==========================================
# 3. ALGORITMA NEAREST NEIGHBOR, MACS (INSERTION MOVE), RVND & MACS-RVND
# ==========================================

def run_nearest_neighbor(df, dist_matrix, time_matrix, capacity, max_time):
    depot_idx = 0
    
    linehaul_nodes = list(df[df['Tipe'] == 1].index)
    backhaul_nodes = list(df[df['Tipe'] == 2].index)
    
    unvisited_L = set(linehaul_nodes)
    unvisited_B = set(backhaul_nodes)
    
    routes = []
    logs = []
    
    route_num = 1
    step_num = 1
    
    logs.append("### **a. Inisialisasi pheromone awal (nearest neighbor)**")
    logs.append(f"Daftar customer linehaul : {{{', '.join(map(str, sorted(unvisited_L)))}}}")
    logs.append(f"Daftar customer backhaul : {{{', '.join(map(str, sorted(unvisited_B)))}}}")
    logs.append("")
    
    while unvisited_L or unvisited_B:
        current_route = [depot_idx]
        current_load_L = 0.0
        current_load_B = 0.0
        current_dist = 0.0
        current_time = 0.0
        curr_node = depot_idx
        
        # --- FASE LINEHAUL ---
        while True:
            candidates = []
            for node in unvisited_L:
                dist = dist_matrix[curr_node][node]
                candidates.append((dist, node))
            
            if not candidates:
                break
                
            candidates.sort(key=lambda x: x[0])
            best_dist, best_node = candidates[0]
            
            demand = df.loc[best_node, 'Demand']
            serv_t = custom_round_val(df.loc[best_node, 'Service_Time'])
            
            t_travel = custom_round_val(time_matrix[curr_node][best_node])
            b_k = custom_round_val(current_time + t_travel)
            w_i = 0.0
            t_next = custom_round_val(b_k + w_i + serv_t)
            t_return = custom_round_val(time_matrix[best_node][depot_idx])
            
            prev_label = "depot" if curr_node == 0 else f"customer {curr_node}"
            logs.append(f"**{step_num}. Pilih customer linehaul dengan jarak terdekat dari {prev_label}**")
            logs.append(f"Customer terpilih : Customer {best_node}")
            
            temp_tabu = " – ".join(map(str, current_route + [best_node]))
            logs.append(f"Tabulist : {temp_tabu}")
            logs.append(f"Jarak : {current_dist:.0f} + {best_dist:.0f} = {current_dist + best_dist:.0f}")
            
            is_cap_ok = (current_load_L + demand) <= capacity
            is_tw_ok = (t_next + t_return) <= max_time
            
            if is_cap_ok and is_tw_ok:
                logs.append(f"Kapasitas : {current_load_L:.0f} + {demand:.0f} = {current_load_L + demand:.0f} ≤ Q")
                logs.append(f"Waktu :")
                logs.append(f"   b_{best_node}^k = {current_time:.2f} + {t_travel:.2f} = {b_k:.2f}")
                logs.append(f"   w_{best_node} = max{{0; (e_{best_node} - {b_k:.2f})}} = 0")
                logs.append(f"   t_sekarang = {b_k:.2f} + 0 + {serv_t:.2f} = {t_next:.2f} ≤ Tw")
                
                current_route.append(best_node)
                unvisited_L.remove(best_node)
                current_load_L += demand
                current_dist += best_dist
                current_time = t_next
                curr_node = best_node
                
                logs.append(f"Customer linehaul yang belum dikunjungi: {{{', '.join(map(str, sorted(unvisited_L)))}}}")
                logs.append("")
                step_num += 1
            else:
                logs.append(f"Kapasitas : {current_load_L:.0f} + {demand:.0f} = {current_load_L + demand:.0f} " + ("≤ Q" if is_cap_ok else "≰ Q"))
                logs.append(f"Waktu : t_sekarang ({custom_round_val(t_next + t_return):.2f} jam incl. return) " + ("≤ Tw" if is_tw_ok else "≰ Tw"))
                logs.append("Kendaraan tidak dapat menambah customer linehaul ini karena melebihi batas " + 
                            ("kapasitas" if not is_cap_ok else "waktu operasional") + 
                            ". Lanjut ke penyisipan customer backhaul.")
                logs.append("")
                step_num += 1
                break
                
        # --- FASE BACKHAUL ---
        while True:
            candidates = []
            for node in unvisited_B:
                dist = dist_matrix[curr_node][node]
                candidates.append((dist, node))
            
            if not candidates:
                break
                
            candidates.sort(key=lambda x: x[0])
            best_dist, best_node = candidates[0]
            
            demand = df.loc[best_node, 'Demand']
            serv_t = custom_round_val(df.loc[best_node, 'Service_Time'])
            
            t_travel = custom_round_val(time_matrix[curr_node][best_node])
            b_k = custom_round_val(current_time + t_travel)
            w_i = 0.0
            t_next = custom_round_val(b_k + w_i + serv_t)
            t_return = custom_round_val(time_matrix[best_node][depot_idx])
            
            prev_label = f"customer {curr_node}"
            logs.append(f"**{step_num}. Pilih customer backhaul dengan jarak terdekat dari {prev_label}**")
            logs.append(f"Customer terpilih : Customer {best_node}")
            
            temp_tabu = " – ".join(map(str, current_route + [best_node]))
            logs.append(f"Tabulist : {temp_tabu}")
            logs.append(f"Jarak : {current_dist:.0f} + {best_dist:.0f} = {current_dist + best_dist:.0f}")
            
            is_cap_ok = (current_load_B + demand) <= capacity
            is_tw_ok = (t_next + t_return) <= max_time
            
            if is_cap_ok and is_tw_ok:
                logs.append(f"Kapasitas : {current_load_B:.0f} + {demand:.0f} = {current_load_B + demand:.0f} ≤ Q")
                logs.append(f"Waktu :")
                logs.append(f"   b_{best_node}^k = {current_time:.2f} + {t_travel:.2f} = {b_k:.2f}")
                logs.append(f"   w_{best_node} = max{{0; (e_{best_node} - {b_k:.2f})}} = 0")
                logs.append(f"   t_sekarang = {b_k:.2f} + 0 + {serv_t:.2f} = {t_next:.2f} ≤ Tw")
                
                current_route.append(best_node)
                unvisited_B.remove(best_node)
                current_load_B += demand
                current_dist += best_dist
                current_time = t_next
                curr_node = best_node
                
                logs.append(f"Customer backhaul yang belum dikunjungi: {{{', '.join(map(str, sorted(unvisited_B)))}}}")
                logs.append("")
                step_num += 1
            else:
                step_num += 1
                break

        if len(current_route) == 1:
            break
            
        current_route.append(depot_idx)
        return_dist = dist_matrix[curr_node][depot_idx]
        return_time = custom_round_val(time_matrix[curr_node][depot_idx])
        
        final_dist = current_dist + return_dist
        final_time = custom_round_val(current_time + return_time)
        
        logs.append("Total kapasitas untuk customer linehaul dan backhaul telah memenuhi rute ini, "
                    "sehingga kendaraan kembali ke depot. Maka diperoleh:")
        
        rute_str = " – ".join(map(str, current_route))
        logs.append(f"**Rute {route_num}** : {rute_str}")
        logs.append(f"**Jarak** : {current_dist:.0f} + {return_dist:.0f} = {final_dist:.0f} km")
        logs.append(f"**Waktu** : {current_time:.2f} + {return_time:.2f} = {final_time:.2f} jam")
        logs.append(f"Daftar customer linehaul: {{{', '.join(map(str, sorted(unvisited_L)))}}}")
        logs.append(f"Daftar customer backhaul: {{{', '.join(map(str, sorted(unvisited_B)))}}}")
        logs.append("")
        
        routes.append({
            'route_num': route_num,
            'route_nodes': current_route,
            'total_distance': final_dist,
            'total_time': final_time,
            'load_L': current_load_L,
            'load_B': current_load_B
        })
        route_num += 1
        
    return routes, unvisited_L, unvisited_B, logs


# --- EVALUASI KELAYAKAN SATU RUTE (VERSI CEPAT DENGAN ARRAY NUMPY & CACHE) ---
def check_and_eval_route_fast(route_nodes, tipe_arr, demand_arr, serv_arr, dist_matrix, time_matrix, capacity, max_time, eval_cache):
    key = tuple(route_nodes)
    cached = eval_cache.get(key)
    if cached is not None:
        return cached

    if len(route_nodes) <= 2:
        res = (True, 0.0, 0.0, 0.0, 0.0)
        eval_cache[key] = res
        return res

    seen_backhaul = False
    load_L = 0.0
    load_B = 0.0
    curr_time = 0.0
    curr_dist = 0.0

    for i in range(len(route_nodes) - 1):
        u = route_nodes[i]
        v = route_nodes[i + 1]

        if v != 0:
            t_type = tipe_arr[v]
            demand = demand_arr[v]
            serv_t = serv_arr[v]

            if t_type == 1:
                if seen_backhaul:
                    res = (False, 0.0, 0.0, 0.0, 0.0)
                    eval_cache[key] = res
                    return res
                load_L += demand
            elif t_type == 2:
                seen_backhaul = True
                load_B += demand

            if load_L > capacity or load_B > capacity:
                res = (False, 0.0, 0.0, 0.0, 0.0)
                eval_cache[key] = res
                return res
        else:
            serv_t = 0.0

        t_trv = time_matrix[u][v]
        curr_time = custom_round_val(curr_time + t_trv + serv_t)
        curr_dist += dist_matrix[u][v]

    if curr_time > max_time:
        res = (False, 0.0, 0.0, 0.0, 0.0)
        eval_cache[key] = res
        return res

    res = (True, curr_dist, curr_time, load_L, load_B)
    eval_cache[key] = res
    return res


def _split_combined_seq_to_routes(seq, tipe_arr, demand_arr, serv_arr, dist_matrix, t_mat, capacity, max_time, eval_cache):
    """Memecah urutan gabungan [0, ..., 0, ..., 0] menjadi list sub-rute dan mengecek seluruh kendala."""
    sub_routes = []
    curr = [0]
    for node in seq[1:]:
        curr.append(node)
        if node == 0:
            if len(curr) > 2:
                ok, d, t, lL, lB = check_and_eval_route_fast(curr, tipe_arr, demand_arr, serv_arr, dist_matrix, t_mat, capacity, max_time, eval_cache)
                if not ok:
                    return False, []
                sub_routes.append({
                    'route_nodes': list(curr),
                    'total_distance': d,
                    'total_time': t,
                    'load_L': lL,
                    'load_B': lB
                })
            curr = [0]
    if len(curr) > 1:
        return False, []
    return True, sub_routes


# --- TAHAP 2 REFERENSI PDF: LOCAL SEARCH INSERTION MOVE ---
def apply_insertion_move_pdf(ant_routes, tipe_arr, demand_arr, serv_arr, dist_matrix, t_mat, capacity, max_time, eval_cache, ant_idx=1, iter_idx=1, record_logs=False):
    logs = []
    seq = [0]
    for r in ant_routes:
        seq.extend(r['route_nodes'][1:])

    best_routes = [dict(r) for r in ant_routes]
    best_dist = sum(r['total_distance'] for r in best_routes)
    any_changed = False

    if record_logs:
        seq_str = "-".join([f"C{n}" for n in seq])
        logs.append(f"**Iterasi {iter_idx} — Semut ke-{ant_idx} (Metode Local Search Insertion Move)**")
        logs.append(f"Rute gabungan awal (Indeks 1..{len(seq)}): `{seq_str}` (Total Jarak: {best_dist:.0f} km)")

    improved = True
    while improved:
        improved = False
        n_seq = len(seq)
        for i in range(1, n_seq - 1):
            if seq[i] == 0:
                continue
            for j in range(i + 1, n_seq - 1):
                if seq[j] == 0:
                    continue

                u_prev, u_curr, u_next = seq[i - 1], seq[i], seq[i + 1]
                v_curr, v_next = seq[j], seq[j + 1]

                lhs = dist_matrix[u_prev][u_curr] + dist_matrix[u_curr][u_next] + dist_matrix[v_curr][v_next]
                rhs = dist_matrix[u_prev][u_next] + dist_matrix[v_curr][u_curr] + dist_matrix[u_curr][v_next]

                if record_logs:
                    logs.append(
                        f"• Indeks i={i+1} (C{u_curr}) & j={j+1} (C{v_curr}): "
                        f"c(C{u_prev},C{u_curr})+c(C{u_curr},C{u_next})+c(C{v_curr},C{v_next}) = {lhs:.0f} "
                        f"{'>' if lhs > rhs else '≤'} "
                        f"c(C{u_prev},C{u_next})+c(C{v_curr},C{u_curr})+c(C{u_curr},C{v_next}) = {rhs:.0f} "
                        f"({'memenuhi syarat jarak' if lhs > rhs else 'tidak memenuhi = tetap'})"
                    )

                if lhs > rhs + 1e-6:
                    # Pindahkan node pada indeks i agar berada setelah indeks j
                    cand_seq = seq[:i] + seq[i + 1:j + 1] + [u_curr] + seq[j + 1:]
                    ok, cand_routes = _split_combined_seq_to_routes(
                        cand_seq, tipe_arr, demand_arr, serv_arr, dist_matrix, t_mat, capacity, max_time, eval_cache
                    )
                    cand_dist = sum(r['total_distance'] for r in cand_routes) if ok else float('inf')

                    if ok and cand_dist < best_dist - 1e-6:
                        seq = cand_seq
                        best_routes = cand_routes
                        best_dist = cand_dist
                        improved = True
                        any_changed = True
                        if record_logs:
                            new_seq_str = "-".join([f"C{n}" for n in seq])
                            logs.append(f"  ✅ **DITERIMA!** Rute diperbarui menjadi `{new_seq_str}` (Total Jarak: {best_dist:.0f} km)")
                        break
                    else:
                        if record_logs:
                            reason = "melanggar kendala kapasitas/waktu/urutan Backhaul" if not ok else f"total jarak baru ({cand_dist:.0f} km) tidak lebih minimum dari {best_dist:.0f} km"
                            logs.append(f"  ⚠️ Cek kendala: {reason} → perubahan rute tidak dilakukan.")
            if improved:
                break

    if record_logs:
        if not any_changed:
            logs.append(f"Hasil Semut ke-{ant_idx}: Tidak ada perubahan letak titik yang memperkecil total jarak (solusi tetap {best_dist:.0f} km).")
        logs.append("")

    for idx, r in enumerate(best_routes, 1):
        r['route_num'] = idx
    return best_routes, logs


# --- ALGORITMA MACS (SESUAI REFERENSI PDF: KONSTRUKSI SEMUT -> INSERTION MOVE -> GLOBAL UPDATING) ---
def run_macs_insertion(df, dist_matrix, time_matrix, capacity, max_time, params, initial_routes, progress_callback=None):
    alpha = params['alpha']
    beta = params['beta']
    rho = params['rho']
    q0 = params['q0']
    num_ants = params['num_ants']
    max_iter = params['max_iter']
    num_nodes = len(df)
    num_cust = num_nodes - 1

    tipe_arr = df['Tipe'].to_numpy()
    demand_arr = df['Demand'].to_numpy(dtype=float)
    serv_arr = np.array([custom_round_val(x) for x in df['Service_Time']], dtype=float)
    t_mat = np.vectorize(custom_round_val)(time_matrix)
    eval_cache = {}

    with np.errstate(divide='ignore'):
        eta = np.where(dist_matrix == 0, 0.0, 1.0 / dist_matrix)

    total_nn_dist = sum(r['total_distance'] for r in initial_routes)
    tau0 = 1.0 / (num_cust * total_nn_dist) if (num_cust * total_nn_dist) > 0 else 0.0004
    tau = np.full((num_nodes, num_nodes), tau0)

    best_overall_routes = [dict(r) for r in initial_routes]
    for idx, r in enumerate(best_overall_routes, 1):
        r['route_num'] = idx
    best_overall_dist = total_nn_dist

    linehaul_base = set(np.where(tipe_arr == 1)[0])
    backhaul_base = set(np.where(tipe_arr == 2)[0])
    total_steps = max_iter * num_ants
    step_done = 0
    all_logs = []

    for it in range(max_iter):
        record_this_iter = (it == 0)
        if record_this_iter:
            all_logs.append(f"### **Tahap 1 & 2: Konstruksi Rute Semut & Local Search Insertion Move (Iterasi {it + 1})**")

        iter_best_routes = None
        iter_best_dist = float('inf')
        iter_best_ant = 1

        for ant in range(num_ants):
            if progress_callback is not None:
                progress_callback(step_done / total_steps, f"MACS (Insertion Move) — Iterasi {it + 1}/{max_iter}, Semut {ant + 1}/{num_ants}...")

            unvisited_L = set(linehaul_base)
            unvisited_B = set(backhaul_base)
            ant_routes = []
            tabu_list = [0]

            while unvisited_L or unvisited_B:
                curr_route = [0]
                curr_node = 0
                curr_load_L = 0.0
                curr_load_B = 0.0
                curr_time = 0.0
                curr_dist = 0.0

                while unvisited_L:
                    candidates = list(unvisited_L)
                    q = np.random.rand()

                    if q <= q0:
                        scores = [(c, (tau[curr_node][c] ** alpha) * (eta[curr_node][c] ** beta)) for c in candidates]
                        scores.sort(key=lambda x: x[1], reverse=True)
                        next_node = scores[0][0]
                    else:
                        probs = [(tau[curr_node][c] ** alpha) * (eta[curr_node][c] ** beta) for c in candidates]
                        sum_p = sum(probs)
                        probs = [p / sum_p for p in probs] if sum_p > 0 else [1.0 / len(candidates)] * len(candidates)
                        next_node = np.random.choice(candidates, p=probs)

                    demand = demand_arr[next_node]
                    serv_t = serv_arr[next_node]
                    t_trv = t_mat[curr_node][next_node]
                    t_nxt = custom_round_val(curr_time + t_trv + serv_t)
                    t_ret = t_mat[next_node][0]

                    if (curr_load_L + demand <= capacity) and (t_nxt + t_ret <= max_time):
                        segment_time = custom_round_val(t_trv + serv_t)
                        delta_tau_loc = 1.0 / (segment_time * num_cust) if (segment_time * num_cust) > 0 else 0.0
                        tau[curr_node][next_node] = (1.0 - rho) * tau[curr_node][next_node] + (rho * delta_tau_loc)

                        curr_route.append(next_node)
                        tabu_list.append(next_node)
                        unvisited_L.remove(next_node)
                        curr_load_L += demand
                        curr_dist += dist_matrix[curr_node][next_node]
                        curr_time = t_nxt
                        curr_node = next_node
                    else:
                        break

                while unvisited_B:
                    candidates = list(unvisited_B)
                    q = np.random.rand()

                    if q <= q0:
                        scores = [(c, (tau[curr_node][c] ** alpha) * (eta[curr_node][c] ** beta)) for c in candidates]
                        scores.sort(key=lambda x: x[1], reverse=True)
                        next_node = scores[0][0]
                    else:
                        probs = [(tau[curr_node][c] ** alpha) * (eta[curr_node][c] ** beta) for c in candidates]
                        sum_p = sum(probs)
                        probs = [p / sum_p for p in probs] if sum_p > 0 else [1.0 / len(candidates)] * len(candidates)
                        next_node = np.random.choice(candidates, p=probs)

                    demand = demand_arr[next_node]
                    serv_t = serv_arr[next_node]
                    t_trv = t_mat[curr_node][next_node]
                    t_nxt = custom_round_val(curr_time + t_trv + serv_t)
                    t_ret = t_mat[next_node][0]

                    if (curr_load_B + demand <= capacity) and (t_nxt + t_ret <= max_time):
                        segment_time = custom_round_val(t_trv + serv_t)
                        delta_tau_loc = 1.0 / (segment_time * num_cust) if (segment_time * num_cust) > 0 else 0.0
                        tau[curr_node][next_node] = (1.0 - rho) * tau[curr_node][next_node] + (rho * delta_tau_loc)

                        curr_route.append(next_node)
                        tabu_list.append(next_node)
                        unvisited_B.remove(next_node)
                        curr_load_B += demand
                        curr_dist += dist_matrix[curr_node][next_node]
                        curr_time = t_nxt
                        curr_node = next_node
                    else:
                        break

                if len(curr_route) > 1:
                    t_ret = t_mat[curr_node][0]
                    delta_tau_loc = 1.0 / (t_ret * num_cust) if (t_ret * num_cust) > 0 else 0.0
                    tau[curr_node][0] = (1.0 - rho) * tau[curr_node][0] + (rho * delta_tau_loc)

                    curr_route.append(0)
                    curr_dist += dist_matrix[curr_node][0]
                    curr_time = custom_round_val(curr_time + t_ret)

                    ant_routes.append({
                        'route_nodes': curr_route,
                        'total_distance': curr_dist,
                        'total_time': curr_time,
                        'load_L': curr_load_L,
                        'load_B': curr_load_B
                    })
                else:
                    break

            tabu_list.append(0)
            if len(ant_routes) > 0:
                if record_this_iter:
                    raw_d = sum(r['total_distance'] for r in ant_routes)
                    raw_t = custom_round_val(sum(r['total_time'] for r in ant_routes))
                    tabu_str = "-".join([f"C{n}" for n in tabu_list])
                    all_logs.append(f"• **Semut ke-{ant + 1}**: Tabu = `{tabu_str}` | Total Jarak Awal = {raw_d:.0f} km | Total Waktu = {raw_t:.2f} jam")

                ant_routes, ins_logs = apply_insertion_move_pdf(
                    ant_routes, tipe_arr, demand_arr, serv_arr, dist_matrix, t_mat,
                    capacity, max_time, eval_cache, ant_idx=ant + 1, iter_idx=it + 1, record_logs=record_this_iter
                )
                if record_this_iter:
                    all_logs.extend(ins_logs)

            ant_tot_dist = sum(r['total_distance'] for r in ant_routes)
            if ant_tot_dist < iter_best_dist and len(ant_routes) > 0:
                iter_best_dist = ant_tot_dist
                iter_best_routes = ant_routes
                iter_best_ant = ant + 1

            step_done += 1

        if iter_best_routes is not None and iter_best_dist < best_overall_dist:
            best_overall_dist = iter_best_dist
            best_overall_routes = [dict(r) for r in iter_best_routes]
            for idx, r in enumerate(best_overall_routes, 1):
                r['route_num'] = idx

        # Tahap 3: Global Updating Rule
        if best_overall_routes is not None and best_overall_dist > 0:
            best_total_time = custom_round_val(sum(r['total_time'] for r in best_overall_routes))
            delta_tau_glob = 1.0 / best_total_time if best_total_time > 0 else (1.0 / best_overall_dist)

            best_edges = set()
            for r in best_overall_routes:
                r_nodes = r['route_nodes']
                for k in range(len(r_nodes) - 1):
                    best_edges.add((r_nodes[k], r_nodes[k + 1]))

            for u in range(num_nodes):
                for v in range(num_nodes):
                    if u == v:
                        tau[u][v] = 0.0
                    elif (u, v) in best_edges:
                        tau[u][v] = (1.0 - alpha) * tau[u][v] + (alpha * delta_tau_glob)
                    else:
                        tau[u][v] = (1.0 - alpha) * tau[u][v]

            if record_this_iter:
                all_logs.append(f"### **Tahap 3: Global Updating Rule (Iterasi {it + 1})**")
                all_logs.append(f"• Rute terbaik dipilih dari Semut ke-{iter_best_ant} dengan total jarak = {best_overall_dist:.0f} km dan total waktu tempuh = {best_total_time:.2f} jam.")
                all_logs.append(f"• Δτ(i, j) = 1 / {best_total_time:.2f} = {delta_tau_glob:.4f}")
                all_logs.append("• Matriks pheromone τ(i, j) diperbarui untuk sisi rute terbaik maupun penguapan sisi non-terbaik.")
                all_logs.append("")

    if progress_callback is not None:
        progress_callback(1.0, "Optimasi MACS (Insertion Move) selesai!")

    return best_overall_routes, all_logs, tau


# --- ALGORITMA RVND (ALUR ASLI 100% + O(1) DISTANCE & CAPACITY PRUNING) ---
def apply_rvnd(routes, tipe_arr, demand_arr, serv_arr, dist_matrix, time_matrix, capacity, max_time, eval_cache):
    curr_sol = [list(r['route_nodes']) for r in routes if len(r['route_nodes']) > 2]

    route_dists = []
    route_load_L = []
    route_load_B = []
    for r in curr_sol:
        ok, d, t, lL, lB = check_and_eval_route_fast(r, tipe_arr, demand_arr, serv_arr, dist_matrix, time_matrix, capacity, max_time, eval_cache)
        if not ok:
            return routes
        route_dists.append(d)
        route_load_L.append(lL)
        route_load_B.append(lB)

    best_dist = sum(route_dists)
    is_sym = np.allclose(dist_matrix, dist_matrix.T)

    operators = [
        'Shift(1,0)', 'Shift(2,0)', 'Swap(1,1)', 'Swap(2,1)', 'Swap(2,2)', 'Cross',
        '2-Opt', 'Or-Opt', 'Reinsertion', 'Exchange'
    ]

    active_ops = list(operators)

    while len(active_ops) > 0:
        op = active_ops[np.random.randint(0, len(active_ops))]
        improved = False
        best_cand_sol = None
        best_cand_dist = best_dist

        if op == 'Reinsertion':
            for r_idx in range(len(curr_sol)):
                r = curr_sol[r_idx]
                n_r = len(r)
                if n_r <= 3: continue
                base_d = route_dists[r_idx]
                other_d = best_dist - base_d
                for i in range(1, n_r - 1):
                    x = r[i]
                    a, b = r[i - 1], r[i + 1]
                    rem_delta = dist_matrix[a][b] - dist_matrix[a][x] - dist_matrix[x][b]
                    rem_r = r[:i] + r[i + 1:]
                    for j in range(1, n_r - 1):
                        if i == j: continue
                        p, q = rem_r[j - 1], rem_r[j]
                        cand_d = base_d + rem_delta + dist_matrix[p][x] + dist_matrix[x][q] - dist_matrix[p][q]
                        if other_d + cand_d >= best_cand_dist - 1e-4:
                            continue
                        cand_r = rem_r[:j] + [x] + rem_r[j:]
                        ok, d, t, lL, lB = check_and_eval_route_fast(cand_r, tipe_arr, demand_arr, serv_arr, dist_matrix, time_matrix, capacity, max_time, eval_cache)
                        if ok and (other_d + d < best_cand_dist - 1e-4):
                            best_cand_dist = other_d + d
                            best_cand_sol = [list(rx) for idx_x, rx in enumerate(curr_sol) if idx_x != r_idx] + [cand_r]
                            improved = True

        elif op == 'Exchange':
            for r_idx in range(len(curr_sol)):
                r = curr_sol[r_idx]
                n_r = len(r)
                if n_r <= 3: continue
                base_d = route_dists[r_idx]
                other_d = best_dist - base_d
                for i in range(1, n_r - 1):
                    xi = r[i]
                    ai, bi = r[i - 1], r[i + 1]
                    for j in range(i + 1, n_r - 1):
                        xj = r[j]
                        aj, bj = r[j - 1], r[j + 1]
                        if j == i + 1:
                            cand_d = base_d - dist_matrix[ai][xi] - dist_matrix[xi][xj] - dist_matrix[xj][bj] + dist_matrix[ai][xj] + dist_matrix[xj][xi] + dist_matrix[xi][bj]
                        else:
                            cand_d = base_d - dist_matrix[ai][xi] - dist_matrix[xi][bi] - dist_matrix[aj][xj] - dist_matrix[xj][bj] + dist_matrix[ai][xj] + dist_matrix[xj][bi] + dist_matrix[aj][xi] + dist_matrix[xi][bj]
                        if other_d + cand_d >= best_cand_dist - 1e-4:
                            continue
                        cand_r = list(r)
                        cand_r[i], cand_r[j] = xj, xi
                        ok, d, t, lL, lB = check_and_eval_route_fast(cand_r, tipe_arr, demand_arr, serv_arr, dist_matrix, time_matrix, capacity, max_time, eval_cache)
                        if ok and (other_d + d < best_cand_dist - 1e-4):
                            best_cand_dist = other_d + d
                            best_cand_sol = [list(rx) for idx_x, rx in enumerate(curr_sol) if idx_x != r_idx] + [cand_r]
                            improved = True

        elif op == '2-Opt':
            for r_idx in range(len(curr_sol)):
                r = curr_sol[r_idx]
                n_r = len(r)
                if n_r <= 4: continue
                base_d = route_dists[r_idx]
                other_d = best_dist - base_d
                for i in range(1, n_r - 2):
                    ai, xi = r[i - 1], r[i]
                    for j in range(i + 1, n_r - 1):
                        xj, bj = r[j], r[j + 1]
                        if is_sym:
                            cand_d = base_d - dist_matrix[ai][xi] - dist_matrix[xj][bj] + dist_matrix[ai][xj] + dist_matrix[xi][bj]
                            if other_d + cand_d >= best_cand_dist - 1e-4:
                                continue
                        cand_r = r[:i] + list(reversed(r[i:j + 1])) + r[j + 1:]
                        ok, d, t, lL, lB = check_and_eval_route_fast(cand_r, tipe_arr, demand_arr, serv_arr, dist_matrix, time_matrix, capacity, max_time, eval_cache)
                        if ok and (other_d + d < best_cand_dist - 1e-4):
                            best_cand_dist = other_d + d
                            best_cand_sol = [list(rx) for idx_x, rx in enumerate(curr_sol) if idx_x != r_idx] + [cand_r]
                            improved = True

        elif op == 'Or-Opt':
            for r_idx in range(len(curr_sol)):
                r = curr_sol[r_idx]
                n_r = len(r)
                base_d = route_dists[r_idx]
                other_d = best_dist - base_d
                for seg_len in [2, 3]:
                    if n_r - 2 < seg_len + 1: continue
                    for i in range(1, n_r - seg_len):
                        s_first, s_last = r[i], r[i + seg_len - 1]
                        a, b = r[i - 1], r[i + seg_len]
                        rem_delta = dist_matrix[a][b] - dist_matrix[a][s_first] - dist_matrix[s_last][b]
                        rem_r = r[:i] + r[i + seg_len:]
                        segment = r[i:i + seg_len]
                        for j in range(1, len(rem_r)):
                            p, q = rem_r[j - 1], rem_r[j]
                            cand_d = base_d + rem_delta + dist_matrix[p][s_first] + dist_matrix[s_last][q] - dist_matrix[p][q]
                            if other_d + cand_d >= best_cand_dist - 1e-4:
                                continue
                            cand_r = rem_r[:j] + segment + rem_r[j:]
                            ok, d, t, lL, lB = check_and_eval_route_fast(cand_r, tipe_arr, demand_arr, serv_arr, dist_matrix, time_matrix, capacity, max_time, eval_cache)
                            if ok and (other_d + d < best_cand_dist - 1e-4):
                                best_cand_dist = other_d + d
                                best_cand_sol = [list(rx) for idx_x, rx in enumerate(curr_sol) if idx_x != r_idx] + [cand_r]
                                improved = True

        elif op == 'Shift(1,0)':
            for r1_idx in range(len(curr_sol)):
                r1 = curr_sol[r1_idx]
                if len(r1) <= 3: continue
                d_r1 = route_dists[r1_idx]
                for r2_idx in range(len(curr_sol)):
                    if r1_idx == r2_idx: continue
                    r2 = curr_sol[r2_idx]
                    d_r2 = route_dists[r2_idx]
                    other_d = best_dist - d_r1 - d_r2
                    lL2, lB2 = route_load_L[r2_idx], route_load_B[r2_idx]
                    for i in range(1, len(r1) - 1):
                        node = r1[i]
                        dem = demand_arr[node]
                        if tipe_arr[node] == 1:
                            if lL2 + dem > capacity: continue
                        else:
                            if lB2 + dem > capacity: continue
                        d1 = d_r1 - dist_matrix[r1[i - 1]][node] - dist_matrix[node][r1[i + 1]] + dist_matrix[r1[i - 1]][r1[i + 1]]
                        cand_r1 = None
                        for j in range(1, len(r2)):
                            d2 = d_r2 - dist_matrix[r2[j - 1]][r2[j]] + dist_matrix[r2[j - 1]][node] + dist_matrix[node][r2[j]]
                            if other_d + d1 + d2 >= best_cand_dist - 1e-4:
                                continue
                            if cand_r1 is None:
                                cand_r1 = r1[:i] + r1[i + 1:]
                                ok1, d1_val, _, _, _ = check_and_eval_route_fast(cand_r1, tipe_arr, demand_arr, serv_arr, dist_matrix, time_matrix, capacity, max_time, eval_cache)
                                if not ok1: break
                            cand_r2 = r2[:j] + [node] + r2[j:]
                            ok2, d2_val, _, _, _ = check_and_eval_route_fast(cand_r2, tipe_arr, demand_arr, serv_arr, dist_matrix, time_matrix, capacity, max_time, eval_cache)
                            if ok2 and (other_d + d1_val + d2_val < best_cand_dist - 1e-4):
                                best_cand_dist = other_d + d1_val + d2_val
                                best_cand_sol = [list(x) for k, x in enumerate(curr_sol) if k != r1_idx and k != r2_idx]
                                if len(cand_r1) > 2: best_cand_sol.append(cand_r1)
                                if len(cand_r2) > 2: best_cand_sol.append(cand_r2)
                                improved = True

        elif op == 'Shift(2,0)':
            for r1_idx in range(len(curr_sol)):
                r1 = curr_sol[r1_idx]
                if len(r1) <= 4: continue
                d_r1 = route_dists[r1_idx]
                for r2_idx in range(len(curr_sol)):
                    if r1_idx == r2_idx: continue
                    r2 = curr_sol[r2_idx]
                    d_r2 = route_dists[r2_idx]
                    other_d = best_dist - d_r1 - d_r2
                    lL2, lB2 = route_load_L[r2_idx], route_load_B[r2_idx]
                    for i in range(1, len(r1) - 2):
                        s1, s2 = r1[i], r1[i + 1]
                        add_L = (demand_arr[s1] if tipe_arr[s1] == 1 else 0.0) + (demand_arr[s2] if tipe_arr[s2] == 1 else 0.0)
                        add_B = (demand_arr[s1] if tipe_arr[s1] == 2 else 0.0) + (demand_arr[s2] if tipe_arr[s2] == 2 else 0.0)
                        if lL2 + add_L > capacity or lB2 + add_B > capacity:
                            continue
                        d1 = d_r1 - dist_matrix[r1[i - 1]][s1] - dist_matrix[s2][r1[i + 2]] + dist_matrix[r1[i - 1]][r1[i + 2]]
                        cand_r1 = None
                        for j in range(1, len(r2)):
                            d2 = d_r2 - dist_matrix[r2[j - 1]][r2[j]] + dist_matrix[r2[j - 1]][s1] + dist_matrix[s2][r2[j]]
                            if other_d + d1 + d2 >= best_cand_dist - 1e-4:
                                continue
                            if cand_r1 is None:
                                cand_r1 = r1[:i] + r1[i + 2:]
                                ok1, d1_val, _, _, _ = check_and_eval_route_fast(cand_r1, tipe_arr, demand_arr, serv_arr, dist_matrix, time_matrix, capacity, max_time, eval_cache)
                                if not ok1: break
                            cand_r2 = r2[:j] + [s1, s2] + r2[j:]
                            ok2, d2_val, _, _, _ = check_and_eval_route_fast(cand_r2, tipe_arr, demand_arr, serv_arr, dist_matrix, time_matrix, capacity, max_time, eval_cache)
                            if ok2 and (other_d + d1_val + d2_val < best_cand_dist - 1e-4):
                                best_cand_dist = other_d + d1_val + d2_val
                                best_cand_sol = [list(x) for k, x in enumerate(curr_sol) if k != r1_idx and k != r2_idx]
                                if len(cand_r1) > 2: best_cand_sol.append(cand_r1)
                                if len(cand_r2) > 2: best_cand_sol.append(cand_r2)
                                improved = True

        elif op == 'Swap(1,1)':
            for r1_idx in range(len(curr_sol)):
                r1 = curr_sol[r1_idx]
                d_r1 = route_dists[r1_idx]
                lL1, lB1 = route_load_L[r1_idx], route_load_B[r1_idx]
                for r2_idx in range(r1_idx + 1, len(curr_sol)):
                    r2 = curr_sol[r2_idx]
                    d_r2 = route_dists[r2_idx]
                    lL2, lB2 = route_load_L[r2_idx], route_load_B[r2_idx]
                    other_d = best_dist - d_r1 - d_r2
                    for i in range(1, len(r1) - 1):
                        x = r1[i]
                        tx, dx = tipe_arr[x], demand_arr[x]
                        base_d1 = d_r1 - dist_matrix[r1[i - 1]][x] - dist_matrix[x][r1[i + 1]]
                        for j in range(1, len(r2) - 1):
                            y = r2[j]
                            ty, dy = tipe_arr[y], demand_arr[y]
                            if tx == ty:
                                if tx == 1 and (lL1 - dx + dy > capacity or lL2 - dy + dx > capacity): continue
                                if tx == 2 and (lB1 - dx + dy > capacity or lB2 - dy + dx > capacity): continue
                            else:
                                if tx == 1 and (lB1 + dy > capacity or lL2 + dx > capacity): continue
                                if tx == 2 and (lL1 + dy > capacity or lB2 + dx > capacity): continue
                            d1 = base_d1 + dist_matrix[r1[i - 1]][y] + dist_matrix[y][r1[i + 1]]
                            d2 = d_r2 - dist_matrix[r2[j - 1]][y] - dist_matrix[y][r2[j + 1]] + dist_matrix[r2[j - 1]][x] + dist_matrix[x][r2[j + 1]]
                            if other_d + d1 + d2 >= best_cand_dist - 1e-4:
                                continue
                            cand_r1, cand_r2 = list(r1), list(r2)
                            cand_r1[i], cand_r2[j] = y, x
                            ok1, d1_val, _, _, _ = check_and_eval_route_fast(cand_r1, tipe_arr, demand_arr, serv_arr, dist_matrix, time_matrix, capacity, max_time, eval_cache)
                            if not ok1: continue
                            ok2, d2_val, _, _, _ = check_and_eval_route_fast(cand_r2, tipe_arr, demand_arr, serv_arr, dist_matrix, time_matrix, capacity, max_time, eval_cache)
                            if ok2 and (other_d + d1_val + d2_val < best_cand_dist - 1e-4):
                                best_cand_dist = other_d + d1_val + d2_val
                                best_cand_sol = [list(rx) for k, rx in enumerate(curr_sol) if k != r1_idx and k != r2_idx] + [cand_r1, cand_r2]
                                improved = True

        elif op == 'Swap(2,1)':
            for r1_idx in range(len(curr_sol)):
                r1 = curr_sol[r1_idx]
                if len(r1) <= 4: continue
                d_r1 = route_dists[r1_idx]
                for r2_idx in range(len(curr_sol)):
                    if r1_idx == r2_idx: continue
                    r2 = curr_sol[r2_idx]
                    d_r2 = route_dists[r2_idx]
                    other_d = best_dist - d_r1 - d_r2
                    for i in range(1, len(r1) - 2):
                        s1, s2 = r1[i], r1[i + 1]
                        base_d1 = d_r1 - dist_matrix[r1[i - 1]][s1] - dist_matrix[s2][r1[i + 2]]
                        for j in range(1, len(r2) - 1):
                            y = r2[j]
                            d1 = base_d1 + dist_matrix[r1[i - 1]][y] + dist_matrix[y][r1[i + 2]]
                            d2 = d_r2 - dist_matrix[r2[j - 1]][y] - dist_matrix[y][r2[j + 1]] + dist_matrix[r2[j - 1]][s1] + dist_matrix[s2][r2[j + 1]]
                            if other_d + d1 + d2 >= best_cand_dist - 1e-4:
                                continue
                            cand_r1 = r1[:i] + [y] + r1[i + 2:]
                            ok1, d1_val, _, _, _ = check_and_eval_route_fast(cand_r1, tipe_arr, demand_arr, serv_arr, dist_matrix, time_matrix, capacity, max_time, eval_cache)
                            if not ok1: continue
                            cand_r2 = r2[:j] + [s1, s2] + r2[j + 1:]
                            ok2, d2_val, _, _, _ = check_and_eval_route_fast(cand_r2, tipe_arr, demand_arr, serv_arr, dist_matrix, time_matrix, capacity, max_time, eval_cache)
                            if ok2 and (other_d + d1_val + d2_val < best_cand_dist - 1e-4):
                                best_cand_dist = other_d + d1_val + d2_val
                                best_cand_sol = [list(rx) for k, rx in enumerate(curr_sol) if k != r1_idx and k != r2_idx] + [cand_r1, cand_r2]
                                improved = True

        elif op == 'Swap(2,2)':
            for r1_idx in range(len(curr_sol)):
                r1 = curr_sol[r1_idx]
                if len(r1) <= 4: continue
                d_r1 = route_dists[r1_idx]
                for r2_idx in range(r1_idx + 1, len(curr_sol)):
                    r2 = curr_sol[r2_idx]
                    if len(r2) <= 4: continue
                    d_r2 = route_dists[r2_idx]
                    other_d = best_dist - d_r1 - d_r2
                    for i in range(1, len(r1) - 2):
                        s1, s2 = r1[i], r1[i + 1]
                        base_d1 = d_r1 - dist_matrix[r1[i - 1]][s1] - dist_matrix[s2][r1[i + 2]]
                        for j in range(1, len(r2) - 2):
                            t1, t2 = r2[j], r2[j + 1]
                            d1 = base_d1 + dist_matrix[r1[i - 1]][t1] + dist_matrix[t2][r1[i + 2]]
                            d2 = d_r2 - dist_matrix[r2[j - 1]][t1] - dist_matrix[t2][r2[j + 2]] + dist_matrix[r2[j - 1]][s1] + dist_matrix[s2][r2[j + 2]]
                            if other_d + d1 + d2 >= best_cand_dist - 1e-4:
                                continue
                            cand_r1 = r1[:i] + [t1, t2] + r1[i + 2:]
                            ok1, d1_val, _, _, _ = check_and_eval_route_fast(cand_r1, tipe_arr, demand_arr, serv_arr, dist_matrix, time_matrix, capacity, max_time, eval_cache)
                            if not ok1: continue
                            cand_r2 = r2[:j] + [s1, s2] + r2[j + 2:]
                            ok2, d2_val, _, _, _ = check_and_eval_route_fast(cand_r2, tipe_arr, demand_arr, serv_arr, dist_matrix, time_matrix, capacity, max_time, eval_cache)
                            if ok2 and (other_d + d1_val + d2_val < best_cand_dist - 1e-4):
                                best_cand_dist = other_d + d1_val + d2_val
                                best_cand_sol = [list(rx) for k, rx in enumerate(curr_sol) if k != r1_idx and k != r2_idx] + [cand_r1, cand_r2]
                                improved = True

        elif op == 'Cross':
            pref_dists = []
            for r in curr_sol:
                p = [0.0] * len(r)
                for m in range(len(r) - 1):
                    p[m + 1] = p[m] + dist_matrix[r[m]][r[m + 1]]
                pref_dists.append(p)

            for r1_idx in range(len(curr_sol)):
                r1, p1 = curr_sol[r1_idx], pref_dists[r1_idx]
                d_r1 = route_dists[r1_idx]
                for r2_idx in range(r1_idx + 1, len(curr_sol)):
                    r2, p2 = curr_sol[r2_idx], pref_dists[r2_idx]
                    d_r2 = route_dists[r2_idx]
                    other_d = best_dist - d_r1 - d_r2
                    for i in range(1, len(r1) - 1):
                        s1 = d_r1 - p1[i]
                        for j in range(1, len(r2) - 1):
                            s2 = d_r2 - p2[j]
                            d1 = p1[i - 1] + dist_matrix[r1[i - 1]][r2[j]] + s2
                            d2 = p2[j - 1] + dist_matrix[r2[j - 1]][r1[i]] + s1
                            if other_d + d1 + d2 >= best_cand_dist - 1e-4:
                                continue
                            cand_r1 = r1[:i] + r2[j:]
                            ok1, d1_val, _, _, _ = check_and_eval_route_fast(cand_r1, tipe_arr, demand_arr, serv_arr, dist_matrix, time_matrix, capacity, max_time, eval_cache)
                            if not ok1: continue
                            cand_r2 = r2[:j] + r1[i:]
                            ok2, d2_val, _, _, _ = check_and_eval_route_fast(cand_r2, tipe_arr, demand_arr, serv_arr, dist_matrix, time_matrix, capacity, max_time, eval_cache)
                            if ok2 and (other_d + d1_val + d2_val < best_cand_dist - 1e-4):
                                best_cand_dist = other_d + d1_val + d2_val
                                best_cand_sol = [list(rx) for k, rx in enumerate(curr_sol) if k != r1_idx and k != r2_idx]
                                if len(cand_r1) > 2: best_cand_sol.append(cand_r1)
                                if len(cand_r2) > 2: best_cand_sol.append(cand_r2)
                                improved = True

        if improved and best_cand_sol is not None:
            curr_sol = best_cand_sol
            route_dists, route_load_L, route_load_B = [], [], []
            for r in curr_sol:
                _, d, _, lL, lB = check_and_eval_route_fast(r, tipe_arr, demand_arr, serv_arr, dist_matrix, time_matrix, capacity, max_time, eval_cache)
                route_dists.append(d)
                route_load_L.append(lL)
                route_load_B.append(lB)
            best_dist = sum(route_dists)
            active_ops = list(operators)
        else:
            active_ops.remove(op)

    res_routes = []
    for r_idx, r_nodes in enumerate(curr_sol, 1):
        ok, d, t, lL, lB = check_and_eval_route_fast(r_nodes, tipe_arr, demand_arr, serv_arr, dist_matrix, time_matrix, capacity, max_time, eval_cache)
        if ok and len(r_nodes) > 2:
            res_routes.append({
                'route_num': r_idx,
                'route_nodes': r_nodes,
                'total_distance': d,
                'total_time': t,
                'load_L': lL,
                'load_B': lB
            })
    return res_routes if len(res_routes) > 0 else routes


# --- FUNGSI ALGORITMA MACS-RVND (DENGAN ARRAY NUMPY, CACHE & PROGRESS BAR) ---
def run_macs_rvnd(df, dist_matrix, time_matrix, capacity, max_time, params, initial_routes, progress_callback=None):
    alpha = params['alpha']
    beta = params['beta']
    rho = params['rho']
    q0 = params['q0']
    num_ants = params['num_ants']
    max_iter = params['max_iter']
    num_nodes = len(df)
    num_cust = num_nodes - 1

    tipe_arr = df['Tipe'].to_numpy()
    demand_arr = df['Demand'].to_numpy(dtype=float)
    serv_arr = np.array([custom_round_val(x) for x in df['Service_Time']], dtype=float)
    t_mat = np.vectorize(custom_round_val)(time_matrix)
    eval_cache = {}

    with np.errstate(divide='ignore'):
        eta = np.where(dist_matrix == 0, 0.0, 1.0 / dist_matrix)

    total_nn_dist = sum(r['total_distance'] for r in initial_routes)
    tau0 = 1.0 / (num_cust * total_nn_dist) if (num_cust * total_nn_dist) > 0 else 0.0004
    tau = np.full((num_nodes, num_nodes), tau0)

    best_overall_routes = initial_routes
    best_overall_dist = total_nn_dist

    linehaul_base = set(np.where(tipe_arr == 1)[0])
    backhaul_base = set(np.where(tipe_arr == 2)[0])
    total_steps = max_iter * num_ants
    step_done = 0

    for it in range(max_iter):
        iter_best_routes = None
        iter_best_dist = float('inf')

        for ant in range(num_ants):
            if progress_callback is not None:
                progress_callback(step_done / total_steps, f"MACS-RVND — Iterasi {it + 1}/{max_iter}, Semut {ant + 1}/{num_ants}...")

            unvisited_L = set(linehaul_base)
            unvisited_B = set(backhaul_base)
            ant_routes = []

            while unvisited_L or unvisited_B:
                curr_route = [0]
                curr_node = 0
                curr_load_L = 0.0
                curr_load_B = 0.0
                curr_time = 0.0
                curr_dist = 0.0

                while unvisited_L:
                    candidates = list(unvisited_L)
                    q = np.random.rand()

                    if q <= q0:
                        scores = [(c, (tau[curr_node][c] ** alpha) * (eta[curr_node][c] ** beta)) for c in candidates]
                        scores.sort(key=lambda x: x[1], reverse=True)
                        next_node = scores[0][0]
                    else:
                        probs = [(tau[curr_node][c] ** alpha) * (eta[curr_node][c] ** beta) for c in candidates]
                        sum_p = sum(probs)
                        probs = [p / sum_p for p in probs] if sum_p > 0 else [1.0 / len(candidates)] * len(candidates)
                        next_node = np.random.choice(candidates, p=probs)

                    demand = demand_arr[next_node]
                    serv_t = serv_arr[next_node]
                    t_trv = t_mat[curr_node][next_node]
                    t_nxt = custom_round_val(curr_time + t_trv + serv_t)
                    t_ret = t_mat[next_node][0]

                    if (curr_load_L + demand <= capacity) and (t_nxt + t_ret <= max_time):
                        segment_time = custom_round_val(t_trv + serv_t)
                        delta_tau_loc = 1.0 / (segment_time * num_cust) if (segment_time * num_cust) > 0 else 0.0
                        tau[curr_node][next_node] = (1.0 - rho) * tau[curr_node][next_node] + (rho * delta_tau_loc)

                        curr_route.append(next_node)
                        unvisited_L.remove(next_node)
                        curr_load_L += demand
                        curr_dist += dist_matrix[curr_node][next_node]
                        curr_time = t_nxt
                        curr_node = next_node
                    else:
                        break

                while unvisited_B:
                    candidates = list(unvisited_B)
                    q = np.random.rand()

                    if q <= q0:
                        scores = [(c, (tau[curr_node][c] ** alpha) * (eta[curr_node][c] ** beta)) for c in candidates]
                        scores.sort(key=lambda x: x[1], reverse=True)
                        next_node = scores[0][0]
                    else:
                        probs = [(tau[curr_node][c] ** alpha) * (eta[curr_node][c] ** beta) for c in candidates]
                        sum_p = sum(probs)
                        probs = [p / sum_p for p in probs] if sum_p > 0 else [1.0 / len(candidates)] * len(candidates)
                        next_node = np.random.choice(candidates, p=probs)

                    demand = demand_arr[next_node]
                    serv_t = serv_arr[next_node]
                    t_trv = t_mat[curr_node][next_node]
                    t_nxt = custom_round_val(curr_time + t_trv + serv_t)
                    t_ret = t_mat[next_node][0]

                    if (curr_load_B + demand <= capacity) and (t_nxt + t_ret <= max_time):
                        segment_time = custom_round_val(t_trv + serv_t)
                        delta_tau_loc = 1.0 / (segment_time * num_cust) if (segment_time * num_cust) > 0 else 0.0
                        tau[curr_node][next_node] = (1.0 - rho) * tau[curr_node][next_node] + (rho * delta_tau_loc)

                        curr_route.append(next_node)
                        unvisited_B.remove(next_node)
                        curr_load_B += demand
                        curr_dist += dist_matrix[curr_node][next_node]
                        curr_time = t_nxt
                        curr_node = next_node
                    else:
                        break

                if len(curr_route) > 1:
                    t_ret = t_mat[curr_node][0]
                    delta_tau_loc = 1.0 / (t_ret * num_cust) if (t_ret * num_cust) > 0 else 0.0
                    tau[curr_node][0] = (1.0 - rho) * tau[curr_node][0] + (rho * delta_tau_loc)

                    curr_route.append(0)
                    curr_dist += dist_matrix[curr_node][0]
                    curr_time = custom_round_val(curr_time + t_ret)

                    ant_routes.append({
                        'route_nodes': curr_route,
                        'total_distance': curr_dist,
                        'total_time': curr_time,
                        'load_L': curr_load_L,
                        'load_B': curr_load_B
                    })
                else:
                    break

            if len(ant_routes) > 0:
                ant_routes = apply_rvnd(ant_routes, tipe_arr, demand_arr, serv_arr, dist_matrix, t_mat, capacity, max_time, eval_cache)

            ant_tot_dist = sum(r['total_distance'] for r in ant_routes)
            if ant_tot_dist < iter_best_dist and len(ant_routes) > 0:
                iter_best_dist = ant_tot_dist
                iter_best_routes = ant_routes

            step_done += 1

        if iter_best_routes is not None and iter_best_dist < best_overall_dist:
            best_overall_dist = iter_best_dist
            best_overall_routes = iter_best_routes

        if best_overall_routes is not None and best_overall_dist > 0:
            delta_tau_glob = 1.0 / best_overall_dist
            for r in best_overall_routes:
                r_nodes = r['route_nodes']
                for k in range(len(r_nodes) - 1):
                    u, v = r_nodes[k], r_nodes[k + 1]
                    tau[u][v] = (1.0 - alpha) * delta_tau_glob + (alpha * tau[u][v])

    if progress_callback is not None:
        progress_callback(1.0, "Optimasi MACS-RVND selesai!")

    return best_overall_routes

def format_route_nodes_html(route_nodes, df):
    formatted_nodes = []
    for n in route_nodes:
        if n == 0 or df.loc[n, 'Tipe'] == 0:
            formatted_nodes.append('<span style="background-color: #e63946; color: white; padding: 3px 8px; border-radius: 4px; font-weight: bold; font-size: 13px;">D0</span>')
        else:
            cid = df.loc[n, 'Customer_ID']
            tipe = df.loc[n, 'Tipe']
            if tipe == 1:
                formatted_nodes.append(f'<span style="background-color: #2a9d8f; color: white; padding: 3px 8px; border-radius: 4px; font-weight: bold; font-size: 13px;">C{cid}</span>')
            else:
                formatted_nodes.append(f'<span style="background-color: #f4a261; color: white; padding: 3px 8px; border-radius: 4px; font-weight: bold; font-size: 13px;">C{cid}</span>')
    return ' <span style="color: #64748b; font-weight: bold;">➔</span> '.join(formatted_nodes)

def assign_routes_to_vehicles(routes, max_time):
    vehicles = []
    for r in routes:
        assigned = False
        for v in vehicles:
            v_total_time = sum(x['total_time'] for x in v)
            if v_total_time + r['total_time'] <= max_time:
                v.append(r)
                assigned = True
                break
        if not assigned:
            vehicles.append([r])
    return vehicles

def _resize_manual_table(existing_df, num_customers, include_coords=True):
    total_rows = 1 + int(num_customers)
    cols = ['Customer_ID', 'Tipe', 'X', 'Y', 'Demand', 'Service_Time'] if include_coords else ['Customer_ID', 'Tipe', 'Demand', 'Service_Time']
    
    base = existing_df.copy() if existing_df is not None else pd.DataFrame(columns=cols)
    rows = []
    for idx in range(total_rows):
        if idx < len(base):
            row = {}
            for c in cols:
                val = base.iloc[idx][c] if c in base.columns else (0 if c in ['Customer_ID', 'Tipe'] else 0.0)
                row[c] = val
            rows.append(row)
        else:
            if include_coords:
                rows.append({
                    'Customer_ID': idx,
                    'Tipe': 1,
                    'X': 0.0,
                    'Y': 0.0,
                    'Demand': 0.0,
                    'Service_Time': 0.17
                })
            else:
                rows.append({
                    'Customer_ID': idx,
                    'Tipe': 1,
                    'Demand': 0.0,
                    'Service_Time': 0.17
                })
    return pd.DataFrame(rows, columns=cols)

# ==========================================
# 4. HALAMAN 1: UTAMA / DEPAN
# ==========================================
def show_home_page():
    render_header_logo()
    
    st.markdown("""
        <div class="hero-banner">
            <div style="display: inline-block; background-color: #e8f5e9; color: #1b5e20; border: 1px solid #a5d6a7; padding: 6px 16px; border-radius: 20px; font-size: 13px; font-weight: 700; margin-bottom: 16px;">
                🚀 MACS-RVND OPTIMIZATION SYSTEM
            </div>
            <h1 style="font-size: 25px; font-weight: 800; color: #1e293b; line-height: 1.5; margin-bottom: 15px;">
                IMPLEMENTASI ALGORITMA MULTIPLE ANT COLONY SYSTEM - RANDOM VARIABLE NEIGHBORHOOD DESCENT (MACS-RVND)
            </h1>
            <p style="font-size: 16px; color: #475569; font-weight: 600; max-width: 850px; margin: 0 auto;">
                Vehicle Routing Problem with Backhauls, Multiple Trips and Time Windows (VRPBMTTW)
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
            <div class="feature-card">
                <div style="font-size: 36px; margin-bottom: 8px;">📦</div>
                <h4 style="font-size: 16px; font-weight: 700; color: #1e293b; margin-bottom: 6px;">Backhauls (VRPB)</h4>
                <p style="font-size: 12.5px; color: #64748b; line-height: 1.5;">Pengintegrasian layanan linehaul & backhaul dalam satu rute perjalanan.</p>
            </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
            <div class="feature-card">
                <div style="font-size: 36px; margin-bottom: 8px;">⏱️</div>
                <h4 style="font-size: 16px; font-weight: 700; color: #1e293b; margin-bottom: 6px;">Time Windows</h4>
                <p style="font-size: 12.5px; color: #64748b; line-height: 1.5;">Memperhitungkan jam batas layanan pelanggan serta durasi maksimal operasional.</p>
            </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
            <div class="feature-card">
                <div style="font-size: 36px; margin-bottom: 8px;">🔄</div>
                <h4 style="font-size: 16px; font-weight: 700; color: #1e293b; margin-bottom: 6px;">Multiple Trips</h4>
                <p style="font-size: 12.5px; color: #64748b; line-height: 1.5;">Kendaraan dapat melakukan lebih dari satu kali trip perjalanan selama jam kerja.</p>
            </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown("""
            <div class="feature-card">
                <div style="font-size: 36px; margin-bottom: 8px;">🐜</div>
                <h4 style="font-size: 16px; font-weight: 700; color: #1e293b; margin-bottom: 6px;">MACS-RVND</h4>
                <p style="font-size: 12.5px; color: #64748b; line-height: 1.5;">Kombinasi sistem koloni semut pintar (MACS) dan pencarian tetangga acak (RVND).</p>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    
    c_left, c_right = st.columns([1.5, 1])
    with c_left:
        with st.container(border=True):
            st.markdown("""
                <h4 style="font-size: 16px; font-weight: 700; color: #1b5e20; margin-bottom: 12px; display: flex; align-items: center; gap: 8px;">
                    🎯 Tahapan Alur Kerja Sistem
                </h4>
                <div style="display: flex; flex-direction: column; gap: 10px;">
                    <div style="display: flex; align-items: center; gap: 12px; background: #f8fafc; padding: 10px 14px; border-radius: 8px; border: 1px solid #e2e8f0;">
                        <span style="background: #2e7d32; color: white; border-radius: 50%; width: 26px; height: 26px; display: flex; align-items: center; justify-content: center; font-weight: bold; font-size: 12px;">1</span>
                        <span style="font-size: 13.5px; font-weight: 600; color: #334155;">Input data pelanggan</span>
                    </div>
                    <div style="display: flex; align-items: center; gap: 12px; background: #f8fafc; padding: 10px 14px; border-radius: 8px; border: 1px solid #e2e8f0;">
                        <span style="background: #2e7d32; color: white; border-radius: 50%; width: 26px; height: 26px; display: flex; align-items: center; justify-content: center; font-weight: bold; font-size: 12px;">2</span>
                        <span style="font-size: 13.5px; font-weight: 600; color: #334155;">Pembentukan solusi awal rute dengan Heuristik Nearest Neighbor.</span>
                    </div>
                    <div style="display: flex; align-items: center; gap: 12px; background: #f8fafc; padding: 10px 14px; border-radius: 8px; border: 1px solid #e2e8f0;">
                        <span style="background: #2e7d32; color: white; border-radius: 50%; width: 26px; height: 26px; display: flex; align-items: center; justify-content: center; font-weight: bold; font-size: 12px;">3</span>
                        <span style="font-size: 13.5px; font-weight: 600; color: #334155;">Optimasi rute menggunakan MACS (Insertion Move) dan/atau MACS-RVND.</span>
                    </div>
                    <div style="display: flex; align-items: center; gap: 12px; background: #f8fafc; padding: 10px 14px; border-radius: 8px; border: 1px solid #e2e8f0;">
                        <span style="background: #2e7d32; color: white; border-radius: 50%; width: 26px; height: 26px; display: flex; align-items: center; justify-content: center; font-weight: bold; font-size: 12px;">4</span>
                        <span style="font-size: 13.5px; font-weight: 600; color: #334155;">Visualisasi graf rute akhir & hasil perbandingan solusi.</span>
                    </div>
                </div>
            """, unsafe_allow_html=True)
            
    with c_right:
        with st.container(border=True):
            st.markdown("""
                <div style="display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; padding: 12px 10px; width: 100%;">
                    <div style="font-size: 44px; line-height: 1; margin-bottom: 8px; display: flex; justify-content: center; align-items: center; width: 100%;">
                        👩‍🎓
                    </div>
                    <div style="font-size: 18px; font-weight: 800; color: #1e293b; text-align: center; width: 100%; margin-bottom: 4px; letter-spacing: 0.2px;">
                        Rania Taufik
                    </div>
                    <div style="font-size: 13.5px; color: #15803d; font-weight: 700; text-align: center; width: 100%; margin-bottom: 12px;">
                        NIM: 230312601437
                    </div>
                    <hr style="width: 85%; border: 0; border-top: 1px solid #cbd5e1; margin: 4px auto 12px auto;">
                    <div style="font-size: 13px; color: #334155; font-weight: 600; text-align: center; width: 100%; margin-bottom: 3px;">
                        🏛️ <strong>Universitas Negeri Malang</strong>
                    </div>
                    <div style="font-size: 12px; color: #64748b; text-align: center; width: 100%;">
                        Fakultas Matematika dan Ilmu Pengetahuan Alam
                    </div>
                </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🚀 MULAI APLIKASI OPTIMASI", type="primary", use_container_width=True):
        st.session_state.current_page = 2
        st.rerun()

# ==========================================
# 5. HALAMAN 2: INPUT DATA VRPBMTTW
# ==========================================
def show_input_page():
    render_header_logo()
    st.title("Input Data VRPBMTTW")
    st.write("Silakan tentukan kecepatan rata-rata kendaraan dan pilih metode input data yang digunakan.")
    
    vehicle_speed = st.number_input(
        "🚀 Kecepatan Rata-Rata Kendaraan (v) [km/jam]:",
        min_value=1.0, value=60.0, step=5.0,
        help="Kecepatan ini digunakan untuk menentukan Matriks Waktu Perjalanan = Jarak / v"
    )
    st.session_state.vehicle_speed = vehicle_speed
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    input_method = st.radio(
        "Pilih Metode Input:",
        ["Input Manual (Edit Tabel)", "Upload File (CSV/Excel)", "Gunakan Data Sampel"],
        horizontal=True
    )
    st.session_state.selected_input_method = input_method
    
    data_format = None
    if input_method != "Gunakan Data Sampel":
        data_format = st.radio(
            "Format Data Lokasi:",
            ["Menggunakan Koordinat (X, Y)", "Menggunakan Matriks"],
            horizontal=True
        )
    
    st.divider()
    
    temp_df = None
    temp_dist = None
    temp_time = None
    
    # METODE 1: GUNAKAN DATA SAMPEL
    if input_method == "Gunakan Data Sampel":
        st.subheader("1. Data Customer Awal (VRPBMTTW)")
        temp_df = generate_sample_data()
        display_df = temp_df[['Customer_ID', 'Tipe', 'X', 'Y', 'Demand', 'Service_Time']].copy()
        display_df['Tipe_Keterangan'] = display_df['Tipe'].map({0: 'Depot', 1: 'Linehaul', 2: 'Backhaul'})
        st.dataframe(display_df, use_container_width=True)
        
        temp_dist = generate_sample_dist_matrix()
        temp_time = generate_sample_time_matrix(vehicle_speed)
        
        st.divider()
        if st.button("PROSES DATA", type="primary"):
            st.session_state.is_processed = True

    # METODE 2: INPUT MANUAL
    elif input_method == "Input Manual (Edit Tabel)":
        if data_format == "Menggunakan Koordinat (X, Y)":
            st.subheader("1. Tabel Input Data Customer (Manual)")
            st.caption("Keterangan Tipe: **0 = Depot**, **1 = Linehaul**, **2 = Backhaul**.")
            
            if 'manual_coord_df' not in st.session_state:
                st.session_state.manual_coord_df = pd.DataFrame({
                    'Customer_ID': [0, 1, 2, 3],
                    'Tipe': [0, 1, 1, 2],
                    'X': [35.0, 20.0, 10.0, 55.0],
                    'Y': [35.0, 50.0, 43.0, 60.0],
                    'Demand': [0.0, 5.0, 9.0, 16.0],
                    'Service_Time': [0.0, 0.17, 0.17, 0.17]
                })

            col_n_cust, col_btn_rows = st.columns([2, 1.5])
            with col_n_cust:
                target_cust_coord = st.number_input(
                    "Jumlah Customer (di luar Depot):",
                    min_value=1,
                    max_value=500,
                    value=max(1, len(st.session_state.manual_coord_df) - 1),
                    step=1,
                    key="num_cust_manual_coord"
                )
            with col_btn_rows:
                st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                if st.button("➕ Buat / Sesuaikan Baris Tabel", use_container_width=True, key="btn_resize_coord"):
                    st.session_state.manual_coord_df = _resize_manual_table(
                        st.session_state.manual_coord_df, target_cust_coord, include_coords=True
                    )
                    st.session_state.is_processed = False
                    st.rerun()
            
            temp_df = st.data_editor(
                st.session_state.manual_coord_df,
                num_rows="dynamic",
                use_container_width=True,
                key="editor_manual_coords"
            )
            
            st.divider()
            if st.button("PROSES DATA", type="primary"):
                st.session_state.manual_coord_df = clean_uploaded_data(temp_df)
                st.session_state.is_processed = True

            if st.session_state.is_processed:
                temp_df = st.session_state.manual_coord_df
                temp_dist, temp_time = calculate_matrices_from_coords(temp_df, vehicle_speed)

        elif data_format == "Menggunakan Matriks":
            st.subheader("1. Data Customer (Tanpa Koordinat)")
            if 'manual_nocoord_df' not in st.session_state:
                st.session_state.manual_nocoord_df = pd.DataFrame({
                    'Customer_ID': [0, 1, 2, 3],
                    'Tipe': [0, 1, 1, 2],
                    'Demand': [0.0, 5.0, 9.0, 16.0],
                    'Service_Time': [0.0, 0.17, 0.17, 0.17]
                })

            col_n_cust2, col_btn_rows2 = st.columns([2, 1.5])
            with col_n_cust2:
                target_cust_mat = st.number_input(
                    "Jumlah Customer (di luar Depot):",
                    min_value=1,
                    max_value=500,
                    value=max(1, len(st.session_state.manual_nocoord_df) - 1),
                    step=1,
                    key="num_cust_manual_mat"
                )
            with col_btn_rows2:
                st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                if st.button("➕ Buat / Sesuaikan Baris Tabel", use_container_width=True, key="btn_resize_mat"):
                    st.session_state.manual_nocoord_df = _resize_manual_table(
                        st.session_state.manual_nocoord_df, target_cust_mat, include_coords=False
                    )
                    st.session_state.is_processed = False
                    st.rerun()
            
            temp_df = st.data_editor(
                st.session_state.manual_nocoord_df,
                num_rows="dynamic",
                use_container_width=True,
                key="editor_manual_nocoords"
            )
            
            st.subheader("2. Matriks Jarak Antar Node (Edit Langsung)")
            n = len(temp_df)
            node_names = [f"Depot (0)" if t == 0 else f"Cust {i}" for i, t in zip(temp_df['Customer_ID'], temp_df['Tipe'])]
            
            if 'manual_dist_matrix_df' not in st.session_state or st.session_state.manual_dist_matrix_df.shape != (n, n):
                old_mat = st.session_state.get('manual_dist_matrix_df', None)
                new_mat = np.zeros((n, n))
                if old_mat is not None:
                    m = min(n, old_mat.shape[0])
                    new_mat[:m, :m] = old_mat.values[:m, :m]
                st.session_state.manual_dist_matrix_df = pd.DataFrame(new_mat, index=node_names, columns=node_names)
            
            edited_dist_df = st.data_editor(
                st.session_state.manual_dist_matrix_df,
                use_container_width=True,
                key="editor_manual_dist_matrix"
            )
            
            raw_dist = edited_dist_df.apply(pd.to_numeric, errors='coerce').fillna(0.0).values.astype(float)
            temp_dist = custom_round_matrix(raw_dist)
            temp_time = custom_round_time_matrix(temp_dist / float(vehicle_speed))

            st.subheader("3. Matriks Waktu Perjalanan (Jam)")
            st.caption(f"Matriks waktu perjalanan dihitung otomatis dari Matriks Jarak / {vehicle_speed} km/jam")
            st.dataframe(pd.DataFrame(temp_time, index=node_names, columns=node_names).style.format("{:.2f}"), use_container_width=True)
            
            st.divider()
            if st.button("PROSES DATA", type="primary"):
                st.session_state.manual_nocoord_df = clean_uploaded_data(temp_df)
                st.session_state.manual_dist_matrix_df = edited_dist_df
                st.session_state.is_processed = True

    # METODE 3: UPLOAD FILE
    elif input_method == "Upload File (CSV/Excel)":
        if data_format == "Menggunakan Koordinat (X, Y)":
            st.subheader("1. Upload File Dataset")
            uploaded_file = st.file_uploader("Upload CSV atau Excel (Memuat kolom X dan Y)", type=["csv", "xlsx"])
            if uploaded_file is not None:
                if uploaded_file.name.endswith('.csv'):
                    raw_df = pd.read_csv(uploaded_file)
                else:
                    raw_df = pd.read_excel(uploaded_file)
                
                temp_df = clean_uploaded_data(raw_df)
                
                st.success("File berhasil diunggah dan dibersihkan secara otomatis!")
                st.dataframe(temp_df, use_container_width=True)
                
                st.divider()
                if st.button("PROSES DATA", type="primary"):
                    st.session_state.uploaded_df = temp_df
                    st.session_state.is_processed = True

            if st.session_state.is_processed and 'uploaded_df' in st.session_state:
                temp_df = st.session_state.uploaded_df
                temp_dist, temp_time = calculate_matrices_from_coords(temp_df, vehicle_speed)

        elif data_format == "Menggunakan Matriks":
            st.subheader("1. Upload Data Customer & Matriks Jarak")
            uploaded_file = st.file_uploader("Upload File Excel (Sheet 1: Data Customer, Sheet 2: Matriks Jarak)", type=["xlsx"])
            if uploaded_file is not None:
                excel_file = pd.ExcelFile(uploaded_file)
                if len(excel_file.sheet_names) >= 2:
                    raw_df = pd.read_excel(excel_file, sheet_name=0)
                    dist_df = pd.read_excel(excel_file, sheet_name=1, index_col=0)
                    
                    temp_df = clean_uploaded_data(raw_df)
                    n_nodes = len(temp_df)
                    
                    raw_dist = dist_df.apply(pd.to_numeric, errors='coerce').fillna(0.0).values.astype(float)
                    rows, cols = raw_dist.shape
                    
                    if rows != cols:
                        st.error(f"⚠️ **FORMAT ISI FILE SALAH:** Matriks berukuran {rows}x{cols}. Matriks harus berbentuk persegi.")
                    elif rows != n_nodes:
                        st.error(f"⚠️ **JUMLAH DATA TIDAK COCOK:** Sheet 1 berisi {n_nodes} titik, sedangkan Sheet 2 berukuran {rows}x{cols}.")
                    else:
                        temp_dist = custom_round_matrix(raw_dist)
                        temp_time = custom_round_time_matrix(temp_dist / float(vehicle_speed))
                        
                        st.success("✅ Data Customer dan Matriks Jarak berhasil diunggah!")
                        st.dataframe(temp_df, use_container_width=True)
                        
                        st.divider()
                        if st.button("PROSES DATA", type="primary"):
                            st.session_state.uploaded_df = temp_df
                            st.session_state.uploaded_dist = temp_dist
                            st.session_state.uploaded_time = temp_time
                            st.session_state.is_processed = True
                else:
                    st.error("⚠️ **FILE SALAH:** File Excel harus memiliki minimal 2 Sheet.")

            if st.session_state.is_processed and 'uploaded_df' in st.session_state:
                temp_df = st.session_state.uploaded_df
                temp_dist = st.session_state.uploaded_dist
                temp_time = st.session_state.uploaded_time
                
    # HASIL PROSES: TAMPILKAN MATRIKS & GRAF AWAL
    if st.session_state.is_processed and temp_df is not None and temp_dist is not None:
        node_labels = [f"Depot (0)" if t == 0 else f"Cust {i} ({'L' if t==1 else 'B'})" for i, t in zip(temp_df['Customer_ID'], temp_df['Tipe'])]
        
        if input_method == "Input Manual (Edit Tabel)" and data_format == "Menggunakan Matriks":
            st.subheader("4. Graf Awal (Graf Lengkap / Complete Graph)")
            st.caption("Visualisasi hubungan antar seluruh titik lokasi awal sebelum optimasi.")
            fig = plot_initial_complete_graph(temp_df)
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.subheader("2. Matriks Jarak (km)")
            st.dataframe(pd.DataFrame(temp_dist, index=node_labels, columns=node_labels).style.format("{:.0f}"), use_container_width=True)
            
            st.subheader("3. Matriks Waktu Perjalanan (Jam)")
            st.caption(f"Dihitung berdasarkan kecepatan kendaraan v = {vehicle_speed} km/jam")
            st.dataframe(pd.DataFrame(temp_time, index=node_labels, columns=node_labels).style.format("{:.2f}"), use_container_width=True)
            
            st.subheader("4. Graf Awal (Graf Lengkap / Complete Graph)")
            st.caption("Visualisasi hubungan antar seluruh titik lokasi awal sebelum optimasi.")
            fig = plot_initial_complete_graph(temp_df)
            st.pyplot(fig)
            plt.close(fig)
        
        st.divider()
        if st.button("Simpan Data & Lanjut ke Nearest Neighbor", type="primary", use_container_width=True):
            if 'Service_Time' not in temp_df.columns:
                temp_df['Service_Time'] = 0.0
                
            temp_df['Service_Time'] = temp_df['Service_Time'].fillna(0.0).apply(custom_round_val)
            temp_df['Demand'] = temp_df['Demand'].fillna(0.0)
            
            st.session_state.vrp_data = temp_df
            st.session_state.dist_matrix = temp_dist
            st.session_state.time_matrix = temp_time
            st.session_state.current_page = 3
            st.session_state.is_processed = False
            st.success("Data berhasil disesuaikan dan disimpan!")
            st.rerun()

# ==========================================
# 6. HALAMAN 3: PROSES NEAREST NEIGHBOR (SOLUSI AWAL)
# ==========================================
def show_nn_page():
    render_header_logo()
    st.title("Proses Nearest Neighbor (Solusi Awal)")
    st.write("Pembentukan rute solusi awal menggunakan heuristik **Nearest Neighbor** berdasarkan batasan Kapasitas dan Batas Waktu Operasional Rute.")
    
    if st.session_state.vrp_data is None or st.session_state.dist_matrix is None:
        st.warning("⚠️ Data belum diinput. Silakan lengkapi Input Data VRPBMTTW terlebih dahulu.")
        if st.button("Kembali ke Input Data"):
            st.session_state.current_page = 2
            st.rerun()
        return

    df = st.session_state.vrp_data
    dist_matrix = st.session_state.dist_matrix
    time_matrix = st.session_state.time_matrix

    st.subheader("1. Parameter Pembatasan Rute (Nearest Neighbor)")
    col_cap, col_tw = st.columns(2)
    with col_cap:
        capacity = st.number_input("Kapasitas Maksimal Kendaraan (Q)", min_value=1.0, value=st.session_state.capacity, step=10.0)
    with col_tw:
        max_time = st.number_input("Batas Waktu Maksimal Operasional Rute (Tw) [Jam]", min_value=0.5, value=st.session_state.max_time, step=0.5)
        
    st.session_state.capacity = capacity
    st.session_state.max_time = max_time
    
    st.divider()
    
    if st.button("JALANKAN ALGORITMA NEAREST NEIGHBOR", type="primary", use_container_width=True):
        routes, unvisited_L, unvisited_B, logs = run_nearest_neighbor(df, dist_matrix, time_matrix, capacity, max_time)
        st.session_state.nn_solution = routes
        st.session_state.nn_logs = logs
        # Reset solusi optimasi sebelumnya jika NN dijalankan ulang dengan parameter baru
        st.session_state.macs_only_solution = None
        st.session_state.macs_solution = None
        
        if unvisited_L or unvisited_B:
            st.error(f"⚠️ Ada customer yang tidak dapat terlayani karena melebihi batasan Q={capacity} atau Tw={max_time} Jam. (Unvisited L: {list(unvisited_L)}, Unvisited B: {list(unvisited_B)})")

    if st.session_state.nn_solution is not None:
        routes = st.session_state.nn_solution
        logs = st.session_state.nn_logs
        
        vehicles = assign_routes_to_vehicles(routes, max_time)
        
        st.subheader("2. Hasil Ringkasan Solusi Awal Nearest Neighbor")
        
        total_all_dist = sum(r['total_distance'] for r in routes)
        total_all_time = custom_round_val(sum(r['total_time'] for r in routes))
        num_routes = len(routes)
        num_vehicles = len(vehicles)
        
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        col_m1.metric("Total Jarak Tempuh", f"{total_all_dist:.0f} km")
        col_m2.metric("Total Waktu Tempuh", f"{total_all_time:.2f} jam")
        col_m3.metric("Jumlah Rute Terbentuk", f"{num_routes} Trip")
        col_m4.metric("Jumlah Kendaraan Fisik", f"{num_vehicles} Unit")
        
        st.markdown("<br>", unsafe_allow_html=True)
        st.subheader("3. Rincian Alokasi Kendaraan & Perjalanan Rute")
        
        st.markdown("""
            <div style="background-color: #ffffff; padding: 12px 18px; border-radius: 8px; border: 1px solid #cbd5e1; margin-bottom: 18px; display: flex; gap: 20px; align-items: center; flex-wrap: wrap;">
                <span style="font-weight: bold; color: #1e293b;">Keterangan Kode & Warna Customer:</span>
                <span style="background-color: #e63946; color: white; padding: 4px 10px; border-radius: 4px; font-weight: bold; font-size: 13px;">D0 : Depot</span>
                <span style="background-color: #2a9d8f; color: white; padding: 4px 10px; border-radius: 4px; font-weight: bold; font-size: 13px;">C (Hijau Teal) : Customer Linehaul</span>
                <span style="background-color: #f4a261; color: white; padding: 4px 10px; border-radius: 4px; font-weight: bold; font-size: 13px;">C (Oranye) : Customer Backhaul</span>
            </div>
        """, unsafe_allow_html=True)
        
        for v_idx, v_routes in enumerate(vehicles, 1):
            v_total_time = custom_round_val(sum(r['total_time'] for r in v_routes))
            v_total_dist = sum(r['total_distance'] for r in v_routes)
            
            with st.expander(f"🚚 **KENDARAAN {v_idx}** — Total Waktu: {v_total_time:.2f} / {max_time:.2f} Jam | Total Jarak: {v_total_dist:.0f} km ({len(v_routes)} Trip)", expanded=True):
                for r_idx, r in enumerate(v_routes, 1):
                    node_html = format_route_nodes_html(r['route_nodes'], df)
                    st.markdown(f"##### **Trip {r_idx} (Rute {r.get('route_num', r_idx)})**")
                    st.markdown(f"• **Urutan Node:** {node_html}", unsafe_allow_html=True)
                    st.write(f"• **Muatan Linehaul:** {r['load_L']:.0f} / {capacity:.0f} | **Muatan Backhaul:** {r['load_B']:.0f} / {capacity:.0f}")
                    st.write(f"• **Jarak:** {r['total_distance']:.0f} km | **Durasi Trip:** {r['total_time']:.2f} jam")
                    if r_idx < len(v_routes):
                        st.divider()

        st.subheader("4. Visualisasi Graf Rute Hasil Nearest Neighbor")
        nn_filter_opts = ["Tampilkan Semua Rute"] + [f"Rute {r.get('route_num', i+1)}" for i, r in enumerate(routes)]
        nn_choice = st.selectbox("Filter Tampilan Rute (NN):", nn_filter_opts, key="filter_graf_nn")
        sel_nn_idx = None if nn_choice == "Tampilkan Semua Rute" else (nn_filter_opts.index(nn_choice) - 1)

        fig_nn = plot_routes_graph(df, routes, "Graf Rute Hasil Solusi Nearest Neighbor", selected_route_idx=sel_nn_idx)
        st.pyplot(fig_nn)
        plt.close(fig_nn)

        if st.session_state.selected_input_method == "Gunakan Data Sampel":
            st.divider()
            st.subheader("5. Langkah-Langkah Komputasi NN Secara Detail")
            st.caption("Berikut adalah Jejak Langkah (*Log Computations*) perhitungan Nearest Neighbor secara terperinci:")
            
            log_text = "\n".join(logs)
            log_html = log_text.replace("\n", "<br>")
            st.markdown(f'<div class="log-box">{log_html}</div>', unsafe_allow_html=True)
        
        st.divider()
        if st.button("Lanjut ke Optimasi MACS / MACS-RVND ➔", type="primary", use_container_width=True):
            st.session_state.current_page = 4
            st.rerun()

# ==========================================
# 7. HALAMAN 4: OPTIMASI MACS (INSERTION MOVE) & MACS-RVND
# ==========================================
def show_macs_rvnd_page():
    render_header_logo()
    st.title("Optimasi MACS & MACS-RVND")
    st.write("Pilih metode optimasi yang ingin dijalankan berdasarkan parameter algoritma di bawah ini. Anda dapat menjalankan **MACS (Insertion Move)**, **MACS-RVND**, atau **keduanya secara bergantian** tanpa mengulang input data.")
    
    if st.session_state.vrp_data is None or st.session_state.nn_solution is None:
        st.warning("⚠️ Solusi awal Nearest Neighbor belum terbentuk. Silakan jalankan proses Nearest Neighbor terlebih dahulu.")
        if st.button("Kembali ke Proses Nearest Neighbor"):
            st.session_state.current_page = 3
            st.rerun()
        return

    st.subheader("1. Parameter Algoritma")
    st.caption("Silakan atur nilai parameter komputasi algoritma di bawah ini:")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        alpha = st.number_input("Bobot Jejak Pheromone (α)", min_value=0.0, max_value=10.0, value=0.7, step=0.1)
        q0 = st.number_input("Parameter Eksploitasi vs Eksplorasi (q₀)", min_value=0.0, max_value=1.0, value=0.8, step=0.05)
    with col2:
        beta = st.number_input("Bobot Informasi Heuristik (β)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
        num_ants = st.number_input("Banyak Semut (m)", min_value=1, value=2, step=1)
    with col3:
        rho = st.number_input("Koefisien Penguapan Pheromone (ρ)", min_value=0.0, max_value=1.0, value=0.3, step=0.05)
        max_iter = st.number_input("Jumlah Iterasi (∑ iterasi)", min_value=1, value=2, step=1)
        
    st.divider()
    st.subheader("2. Eksekusi Metode Optimasi")

    params = {
        'alpha': alpha,
        'beta': beta,
        'rho': rho,
        'q0': q0,
        'num_ants': num_ants,
        'max_iter': max_iter
    }

    col_btn1, col_btn2 = st.columns(2)

    with col_btn1:
        st.info("**Metode 1: MACS (Local Search Insertion Move)**\n\nKonstruksi rute semut $\\rightarrow$ Optimalisasi *Insertion Move* $\\rightarrow$ *Global Updating Rule*.")
        if st.button("🐜 PROSES MACS (INSERTION MOVE)", type="primary", use_container_width=True):
            progress_bar = st.progress(0.0, text="Memulai komputasi MACS (Insertion Move)...")

            def update_prog_macs(pct, text):
                progress_bar.progress(min(max(pct, 0.0), 1.0), text=text)

            macs_only_routes, macs_only_logs, macs_only_tau = run_macs_insertion(
                df=st.session_state.vrp_data,
                dist_matrix=st.session_state.dist_matrix,
                time_matrix=st.session_state.time_matrix,
                capacity=st.session_state.capacity,
                max_time=st.session_state.max_time,
                params=params,
                initial_routes=st.session_state.nn_solution,
                progress_callback=update_prog_macs
            )

            progress_bar.empty()
            st.session_state.macs_params = params
            st.session_state.macs_only_solution = macs_only_routes
            st.session_state.macs_only_logs = macs_only_logs
            st.session_state.macs_only_tau = macs_only_tau
            st.success("✅ Algoritma MACS (Insertion Move) berhasil diproses!")

    with col_btn2:
        st.info("**Metode 2: MACS-RVND (Hybrid Local Search)**\n\nKonstruksi rute semut $\\rightarrow$ *Random Variable Neighborhood Descent* (10 operator) $\\rightarrow$ *Global Updating*.")
        if st.button("⚡ PROSES MACS-RVND", type="primary", use_container_width=True):
            progress_bar = st.progress(0.0, text="Memulai komputasi MACS-RVND...")

            def update_prog_rvnd(pct, text):
                progress_bar.progress(min(max(pct, 0.0), 1.0), text=text)

            macs_routes = run_macs_rvnd(
                df=st.session_state.vrp_data,
                dist_matrix=st.session_state.dist_matrix,
                time_matrix=st.session_state.time_matrix,
                capacity=st.session_state.capacity,
                max_time=st.session_state.max_time,
                params=params,
                initial_routes=st.session_state.nn_solution,
                progress_callback=update_prog_rvnd
            )

            progress_bar.empty()
            st.session_state.macs_params = params
            st.session_state.macs_solution = macs_routes
            st.success("✅ Algoritma MACS-RVND berhasil diproses!")

    # Ringkasan status eksekusi agar user tahu metode mana saja yang sudah siap dibandingkan
    has_macs_only = st.session_state.macs_only_solution is not None
    has_macs_rvnd = st.session_state.macs_solution is not None

    if has_macs_only or has_macs_rvnd:
        st.divider()
        st.subheader("3. Status Hasil Optimasi Tersimpan")
        c_stat1, c_stat2 = st.columns(2)
        with c_stat1:
            if has_macs_only:
                d_mo = sum(r['total_distance'] for r in st.session_state.macs_only_solution)
                t_mo = custom_round_val(sum(r['total_time'] for r in st.session_state.macs_only_solution))
                st.success(f"🐜 **MACS (Insertion Move):** Siap — Total Jarak **{d_mo:.0f} km** | Waktu **{t_mo:.2f} jam** ({len(st.session_state.macs_only_solution)} Trip)")
            else:
                st.warning("🐜 **MACS (Insertion Move):** Belum dijalankan")
        with c_stat2:
            if has_macs_rvnd:
                d_mr = sum(r['total_distance'] for r in st.session_state.macs_solution)
                t_mr = custom_round_val(sum(r['total_time'] for r in st.session_state.macs_solution))
                st.success(f"⚡ **MACS-RVND:** Siap — Total Jarak **{d_mr:.0f} km** | Waktu **{t_mr:.2f} jam** ({len(st.session_state.macs_solution)} Trip)")
            else:
                st.warning("⚡ **MACS-RVND:** Belum dijalankan")

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Lihat Output & Perbandingan Hasil Final ➔", type="primary", use_container_width=True):
            st.session_state.current_page = 5
            st.rerun()

# ==========================================
# 8. HALAMAN 5: OUTPUT & HASIL FINAL
# ==========================================
def show_output_page():
    render_header_logo()
    st.title("Output & Hasil Final Optimasi")
    st.write("Halaman ini menyajikan perbandingan kinerja, rincian rute kendaraan, matriks pheromone, dan visualisasi graf dari metode yang telah diproses.")
    
    if st.session_state.nn_solution is None:
        st.warning("⚠️ Solusi Rute belum tersedia. Silakan jalankan proses Nearest Neighbor terlebih dahulu.")
        if st.button("Kembali ke Nearest Neighbor"):
            st.session_state.current_page = 3
            st.rerun()
        return

    df = st.session_state.vrp_data
    max_time = st.session_state.max_time
    capacity = st.session_state.capacity
    
    nn_routes = st.session_state.nn_solution
    nn_vehicles = assign_routes_to_vehicles(nn_routes, max_time)
    nn_dist = sum(r['total_distance'] for r in nn_routes)
    nn_time = custom_round_val(sum(r['total_time'] for r in nn_routes))
    
    has_macs_only = st.session_state.macs_only_solution is not None
    has_macs_rvnd = st.session_state.macs_solution is not None

    st.subheader("1. Tabel Perbandingan Kinerja Solusi")
    compare_rows = [{
        "Metode / Tahap Algoritma": "1. Nearest Neighbor (Solusi Awal)",
        "Total Jarak (km)": f"{nn_dist:.0f}",
        "Penghematan Jarak vs NN": "0 km (0.0%)",
        "Total Waktu (Jam)": f"{nn_time:.2f}",
        "Jumlah Trip": len(nn_routes),
        "Jumlah Kendaraan": len(nn_vehicles)
    }]

    if has_macs_only:
        mo_routes = st.session_state.macs_only_solution
        mo_vehicles = assign_routes_to_vehicles(mo_routes, max_time)
        mo_dist = sum(r['total_distance'] for r in mo_routes)
        mo_time = custom_round_val(sum(r['total_time'] for r in mo_routes))
        diff_mo = nn_dist - mo_dist
        pct_mo = (diff_mo / nn_dist * 100) if nn_dist > 0 else 0.0
        compare_rows.append({
            "Metode / Tahap Algoritma": "2. MACS (Insertion Move)",
            "Total Jarak (km)": f"{mo_dist:.0f}",
            "Penghematan Jarak vs NN": f"-{diff_mo:.0f} km ({pct_mo:.1f}%)" if diff_mo >= 0 else f"+{abs(diff_mo):.0f} km",
            "Total Waktu (Jam)": f"{mo_time:.2f}",
            "Jumlah Trip": len(mo_routes),
            "Jumlah Kendaraan": len(mo_vehicles)
        })

    if has_macs_rvnd:
        mr_routes = st.session_state.macs_solution
        mr_vehicles = assign_routes_to_vehicles(mr_routes, max_time)
        mr_dist = sum(r['total_distance'] for r in mr_routes)
        mr_time = custom_round_val(sum(r['total_time'] for r in mr_routes))
        diff_mr = nn_dist - mr_dist
        pct_mr = (diff_mr / nn_dist * 100) if nn_dist > 0 else 0.0
        compare_rows.append({
            "Metode / Tahap Algoritma": "3. MACS-RVND (Final)",
            "Total Jarak (km)": f"{mr_dist:.0f}",
            "Penghematan Jarak vs NN": f"-{diff_mr:.0f} km ({pct_mr:.1f}%)" if diff_mr >= 0 else f"+{abs(diff_mr):.0f} km",
            "Total Waktu (Jam)": f"{mr_time:.2f}",
            "Jumlah Trip": len(mr_routes),
            "Jumlah Kendaraan": len(mr_vehicles)
        })

    st.dataframe(pd.DataFrame(compare_rows), use_container_width=True, hide_index=True)

    if not has_macs_only and not has_macs_rvnd:
        st.info("ℹ️ Belum ada hasil optimasi MACS maupun MACS-RVND yang dijalankan. Silakan kembali ke Halaman 4 untuk menjalankan optimasi.")
        return

    st.divider()

    # Tampilkan Tab sesuai metode yang telah dijalankan
    tab_titles = []
    if has_macs_only:
        tab_titles.append("🐜 Hasil MACS (Insertion Move)")
    if has_macs_rvnd:
        tab_titles.append("⚡ Hasil MACS-RVND")

    tabs = st.tabs(tab_titles)
    tab_idx = 0

    # --- TAB MACS (INSERTION MOVE) ---
    if has_macs_only:
        with tabs[tab_idx]:
            mo_routes = st.session_state.macs_only_solution
            mo_vehicles = assign_routes_to_vehicles(mo_routes, max_time)
            mo_dist = sum(r['total_distance'] for r in mo_routes)
            mo_time = custom_round_val(sum(r['total_time'] for r in mo_routes))

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Jarak Tempuh", f"{mo_dist:.0f} km")
            c2.metric("Total Waktu Tempuh", f"{mo_time:.2f} jam")
            c3.metric("Jumlah Rute / Trip", f"{len(mo_routes)} Trip")
            c4.metric("Jumlah Kendaraan", f"{len(mo_vehicles)} Unit")

            st.subheader("Tabel Ringkasan Hasil Rute (MACS - Insertion Move)")
            summary_table = []
            for idx_r, r in enumerate(mo_routes, 1):
                r_str = " - ".join([f"C{n}" for n in r['route_nodes']])
                summary_table.append({
                    "Rute / Trip": idx_r,
                    "Urutan Rute": r_str,
                    "Kapasitas Linehaul": f"{r['load_L']:.0f} / {capacity:.0f}",
                    "Kapasitas Backhaul": f"{r['load_B']:.0f} / {capacity:.0f}",
                    "Jarak (km)": f"{r['total_distance']:.0f}",
                    "Waktu Tempuh (Jam)": f"{r['total_time']:.2f}"
                })
            st.dataframe(pd.DataFrame(summary_table), use_container_width=True, hide_index=True)

            st.subheader("Visualisasi Graf Rute (MACS - Insertion Move)")
            mo_filter_opts = ["Tampilkan Semua Rute"] + [f"Rute {r.get('route_num', i+1)}" for i, r in enumerate(mo_routes)]
            mo_choice = st.selectbox("Filter Tampilan Rute (MACS):", mo_filter_opts, key="filter_graf_macs_only")
            sel_mo_idx = None if mo_choice == "Tampilkan Semua Rute" else (mo_filter_opts.index(mo_choice) - 1)

            fig_mo = plot_routes_graph(df, mo_routes, "Graf Rute Optimal (MACS - Insertion Move)", selected_route_idx=sel_mo_idx)
            st.pyplot(fig_mo)
            plt.close(fig_mo)

            st.subheader("Rincian Alokasi Kendaraan (MACS - Insertion Move)")
            for v_idx, v_routes in enumerate(mo_vehicles, 1):
                v_total_time = custom_round_val(sum(r['total_time'] for r in v_routes))
                v_total_dist = sum(r['total_distance'] for r in v_routes)
                with st.expander(f"🚚 **KENDARAAN {v_idx}** — Waktu: {v_total_time:.2f} / {max_time:.2f} Jam | Jarak: {v_total_dist:.0f} km ({len(v_routes)} Trip)", expanded=True):
                    for r_idx, r in enumerate(v_routes, 1):
                        node_html = format_route_nodes_html(r['route_nodes'], df)
                        st.markdown(f"##### **Trip {r_idx}**")
                        st.markdown(f"• **Urutan Node:** {node_html}", unsafe_allow_html=True)
                        st.write(f"• **Muatan Linehaul:** {r['load_L']:.0f} / {capacity:.0f} | **Muatan Backhaul:** {r['load_B']:.0f} / {capacity:.0f}")
                        st.write(f"• **Jarak:** {r['total_distance']:.0f} km | **Durasi Trip:** {r['total_time']:.2f} jam")
                        if r_idx < len(v_routes):
                            st.divider()

            if st.session_state.macs_only_tau is not None:
                st.subheader("Matriks Pheromone Akhir τ(i, j) — ACS TIME")
                node_lbls = [f"C{int(cid)}" for cid in df['Customer_ID']]
                df_tau = pd.DataFrame(st.session_state.macs_only_tau, index=node_lbls, columns=node_lbls)
                st.dataframe(df_tau.style.format("{:.6f}"), use_container_width=True)

            if st.session_state.macs_only_logs:
                with st.expander("📜 Lihat Log Perhitungan Insertion Move & Global Updating (Iterasi 1)", expanded=False):
                    log_html = "<br>".join(st.session_state.macs_only_logs)
                    st.markdown(f'<div class="log-box">{log_html}</div>', unsafe_allow_html=True)

        tab_idx += 1

    # --- TAB MACS-RVND ---
    if has_macs_rvnd:
        with tabs[tab_idx]:
            macs_routes = st.session_state.macs_solution
            macs_vehicles = assign_routes_to_vehicles(macs_routes, max_time)
            macs_dist = sum(r['total_distance'] for r in macs_routes)
            macs_time = custom_round_val(sum(r['total_time'] for r in macs_routes))

            col_c1, col_c2, col_c3 = st.columns(3)
            dist_diff = nn_dist - macs_dist
            dist_pct = (dist_diff / nn_dist * 100) if nn_dist > 0 else 0
            with col_c1:
                st.metric("Total Jarak (NN vs MACS-RVND)", f"{macs_dist:.0f} km", delta=f"-{dist_diff:.0f} km ({dist_pct:.1f}%)" if dist_diff >= 0 else f"+{abs(dist_diff):.0f} km")
                
            time_diff = nn_time - macs_time
            time_pct = (time_diff / nn_time * 100) if nn_time > 0 else 0
            with col_c2:
                st.metric("Total Waktu (NN vs MACS-RVND)", f"{macs_time:.2f} jam", delta=f"-{time_diff:.2f} jam ({time_pct:.1f}%)" if time_diff >= 0 else f"+{abs(time_diff):.2f} jam")
                
            veh_diff = len(nn_vehicles) - len(macs_vehicles)
            with col_c3:
                st.metric("Kebutuhan Kendaraan", f"{len(macs_vehicles)} Unit", delta=f"-{veh_diff} Unit" if veh_diff >= 0 else f"+{abs(veh_diff)} Unit")

            st.subheader("Visualisasi Graf Rute Final Optimasi MACS-RVND")
            macs_filter_opts = ["Tampilkan Semua Rute"] + [f"Rute {r.get('route_num', i+1)}" for i, r in enumerate(macs_routes)]
            macs_choice = st.selectbox("Filter Tampilan Rute (MACS-RVND):", macs_filter_opts, key="filter_graf_macs")
            sel_macs_idx = None if macs_choice == "Tampilkan Semua Rute" else (macs_filter_opts.index(macs_choice) - 1)

            fig_final = plot_routes_graph(df, macs_routes, "Graf Rute Optimal (MACS-RVND)", selected_route_idx=sel_macs_idx)
            st.pyplot(fig_final)
            plt.close(fig_final)

            st.subheader("Rincian Alokasi Rute Final Kendaraan (MACS-RVND)")
            for v_idx, v_routes in enumerate(macs_vehicles, 1):
                v_total_time = custom_round_val(sum(r['total_time'] for r in v_routes))
                v_total_dist = sum(r['total_distance'] for r in v_routes)
                
                with st.expander(f"🚚 **KENDARAAN {v_idx}** — Waktu: {v_total_time:.2f} / {max_time:.2f} Jam | Jarak: {v_total_dist:.0f} km ({len(v_routes)} Trip)", expanded=True):
                    for r_idx, r in enumerate(v_routes, 1):
                        node_html = format_route_nodes_html(r['route_nodes'], df)
                        st.markdown(f"##### **Trip {r_idx}**")
                        st.markdown(f"• **Urutan Node:** {node_html}", unsafe_allow_html=True)
                        st.write(f"• **Muatan Linehaul:** {r['load_L']:.0f} / {capacity:.0f} | **Muatan Backhaul:** {r['load_B']:.0f} / {capacity:.0f}")
                        st.write(f"• **Jarak:** {r['total_distance']:.0f} km | **Durasi Trip:** {r['total_time']:.2f} jam")
                        if r_idx < len(v_routes):
                            st.divider()

# ==========================================
# 9. MAIN ROUTER LOGIC
# ==========================================
render_sidebar()

if st.session_state.current_page == 1:
    show_home_page()
elif st.session_state.current_page == 2:
    show_input_page()
elif st.session_state.current_page == 3:
    show_nn_page()
elif st.session_state.current_page == 4:
    show_macs_rvnd_page()
elif st.session_state.current_page == 5:
    show_output_page()