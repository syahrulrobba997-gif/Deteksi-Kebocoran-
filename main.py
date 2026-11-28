# ================================================================
# PATCH 1 - pkg_resources (removed in Python 3.14)
# ================================================================
import sys, os, types, importlib.util
try:
    import pkg_resources
except ImportError:
    def _rf(pkg, res):
        name = str(pkg).split(".")[0]
        spec = importlib.util.find_spec(name)
        base = (list(spec.submodule_search_locations)[0]
                if spec and spec.submodule_search_locations
                else os.path.dirname(spec.origin) if spec and spec.origin else "")
        parts = str(pkg).split(".")
        d = base
        for p in parts[1:]:
            c = os.path.join(d, p)
            if os.path.isdir(c): d = c
        return os.path.join(d, res)
    _pm = types.ModuleType("pkg_resources")
    _pm.resource_filename = _rf
    _pm.require = lambda *a, **k: []
    _pm.get_distribution = lambda d: None
    sys.modules["pkg_resources"] = _pm

# ================================================================
# PATCH 2 - wntr.sim.aml._evaluator
# ================================================================
_em = types.ModuleType("wntr.sim.aml._evaluator")
class _DE:
    def __init__(self, *a, **k): raise RuntimeError("Use EpanetSimulator.")
_em.Evaluator = _DE
sys.modules["wntr.sim.aml._evaluator"] = _em

# ================================================================
# PATCH 3 - wntr.sim.network_isolation._network_isolation
# ================================================================
import struct as _st
_nm = types.ModuleType("wntr.sim.network_isolation._network_isolation")
_nm.check_for_isolated_junctions = lambda *a, **k: None
_nm.get_long_size = lambda: _st.calcsize("l") * 8
sys.modules["wntr.sim.network_isolation._network_isolation"] = _nm

# ================================================================
# IMPORTS
# ================================================================
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

import wntr
import wntr.graphics

INP_FILE     = 'PDAM SURYA SEMBADA fixx.inp'
THRESH_M     = 10.0      # Batas tekanan minimum standar PDAM (m)
PRV_SET_M    = 5.0       # Setting PRV downstream pressure (m)
# Demand nominal: 39 junction x 0.1 L/s (sesuai INP [OPTIONS] Units=LPS)
DEMAND_NOM   = 39 * 0.1  # L/s

# Diurnal pattern 24 jam (multiplier per jam, tipikal PDAM Indonesia)
DIURNAL = [0.40, 0.35, 0.30, 0.30, 0.45, 0.80,
           1.20, 1.50, 1.60, 1.40, 1.20, 1.10,
           1.00, 0.90, 0.85, 0.90, 1.00, 1.10,
           1.20, 1.15, 1.05, 0.90, 0.70, 0.50]

# ================================================================
# HELPER FUNCTIONS
# ================================================================
def run_sim(wn_model):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return wntr.sim.EpanetSimulator(wn_model).run_sim()

def calc_emitter_flow(wn_model, results):
    """Hitung debit bocor emitter (L/s) dari hasil simulasi."""
    p0 = results.node['pressure'].iloc[0]
    rows, total = [], 0.0
    for jname, junc in wn_model.junctions():
        ec = getattr(junc, 'emitter_coefficient', None)
        if ec and ec > 0:
            pj = max(float(p0.get(jname, 0.0)), 0.0)
            q  = ec * (pj ** 0.5) * 1000.0   # L/s
            total += q
            rows.append({'Node': jname, 'Emitter_Cd': ec,
                         'Tekanan_m': pj, 'Debit_Bocor_Lps': q})
    return total, pd.DataFrame(rows)

def make_wn(pdd=True):
    """Load jaringan bersih dari INP, set PDD, pressure threshold."""
    wn = wntr.network.WaterNetworkModel(INP_FILE)
    if pdd:
        wn.options.hydraulic.demand_model = 'PDD'
        for jname, junc in wn.junctions():
            junc.minimum_pressure  = 0.0
            junc.required_pressure = THRESH_M
    return wn

print("\n" + "="*65)
print("  ANALISIS JARINGAN DISTRIBUSI AIR - DMA Babatan Mukti")
print("  wntr {}  |  Python {}".format(wntr.__version__, sys.version.split()[0]))
print("="*65)

# ==============================================================
#  RM-1 : DIGITAL TWIN PDD - KONDISI EKSISTING (STEADY-STATE)
# ==============================================================
print("\n[RM-1] Digital Twin PDD - Kondisi Eksisting...")
wn1  = make_wn()
res1 = run_sim(wn1)
p_ss = res1.node['pressure'].iloc[0]   # Series
d_ss = res1.node['demand'].iloc[0] * 1000.0  # L/s

p_min_ss    = p_ss.min()
p_max_ss    = p_ss.max()
p_mean_ss   = p_ss.mean()
node_kritis = p_ss.idxmin()
node_max_ss = p_ss.idxmax()
nodes_kritis_ss = p_ss[p_ss < THRESH_M].sort_values()

bocor_total_tanpa, bocor_df_tanpa = calc_emitter_flow(wn1, res1)

print("    Node kritis (P terendah) : Node {} ({:.4f} m)".format(node_kritis, p_min_ss))
print("    Node P tertinggi         : Node {} ({:.4f} m)".format(node_max_ss, p_max_ss))
print("    Node P < {} m             : {}".format(THRESH_M, len(nodes_kritis_ss)))
print("    Total debit bocor emitter: {:.4f} L/s".format(bocor_total_tanpa))

# --- Peta tekanan PDD ---
fig1, ax1 = plt.subplots(figsize=(12, 9))
fig1.patch.set_facecolor('white')
ax1.set_facecolor('white')
wntr.graphics.plot_network(
    wn1, node_attribute=p_ss, node_size=50,
    node_cmap='jet', node_range=[p_ss.min(), p_ss.max()],
    link_width=1.5, ax=ax1, title=''
)
ax1.set_title('RM-1: Peta Distribusi Tekanan PDD - DMA Babatan Mukti\n(Kondisi Eksisting | Node Kritis = Node {})'.format(node_kritis),
               fontsize=12, fontweight='bold', pad=14)
ax1.tick_params(colors='black')
for sp in ax1.spines.values(): sp.set_edgecolor('black')

norm1 = Normalize(vmin=p_ss.min(), vmax=p_ss.max())
sm1 = ScalarMappable(cmap='jet', norm=norm1); sm1.set_array([])
cb1 = fig1.colorbar(sm1, ax=ax1, fraction=0.03, pad=0.04)
cb1.set_label('Tekanan (m)', color='black', fontsize=11)
cb1.ax.yaxis.set_tick_params(color='black')
plt.setp(cb1.ax.yaxis.get_ticklabels(), color='black')

coord_k = wn1.get_node(str(node_kritis)).coordinates
ax1.annotate('NODE {}\n{:.2f} m\n[KRITIS]'.format(node_kritis, p_min_ss),
             xy=coord_k, xytext=(coord_k[0]+400, coord_k[1]-600),
             fontsize=9, color='#ff4444', fontweight='bold',
             arrowprops=dict(arrowstyle='->', color='#ff4444', lw=1.5),
             bbox=dict(boxstyle='round,pad=0.3', facecolor='#1a0000', edgecolor='#ff4444'))
plt.tight_layout()
fig1.savefig('peta_tekanan_pdd.png', dpi=300, bbox_inches='tight')
plt.close(fig1)
print("    [OK] peta_tekanan_pdd.png")

# Ekspor pressure.csv (ringkasan per node)
df_sum = pd.DataFrame({
    'Tekanan_m' : p_ss,
    'Demand_Lps': d_ss,
    'Status'    : ['KRITIS' if v < THRESH_M else 'NORMAL' for v in p_ss],
}, index=p_ss.index)
df_sum.index.name = 'Node_ID'
df_sum.sort_values('Tekanan_m').to_csv('pressure.csv', float_format='%.4f')
print("    [OK] pressure.csv")

# ==============================================================
#  RM-2 : SIMULASI 24 JAM + FLUKTUASI DEMAND (DIURNAL PATTERN)
# ==============================================================
print("\n[RM-2] Simulasi Temporal 24 Jam - Fluktuasi Demand...")
wn2 = make_wn()

# Tambah dan terapkan diurnal pattern
wn2.add_pattern('diurnal', DIURNAL)
for jname, junc in wn2.junctions():
    for dem in junc.demand_timeseries_list:
        dem.pattern_name = 'diurnal'

wn2.options.time.duration            = 24 * 3600
wn2.options.time.hydraulic_timestep  = 3600
wn2.options.time.report_timestep     = 3600

res2  = run_sim(wn2)
p_24  = res2.node['pressure']          # DataFrame: N_steps x N_nodes
n_ts  = len(p_24)                      # EPANET returns 25 steps (0h..24h)
t_jam = np.arange(n_ts)               # 0..N-1

# Pilih node untuk ditampilkan di grafik
nd_plot = [str(node_kritis), '43', '51', '5']
nd_plot = [n for n in nd_plot if n in p_24.columns]

fig2, (ax2a, ax2b) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
fig2.patch.set_facecolor('#0d1117')
clrs = ['#e74c3c', '#3498db', '#2ecc71', '#f1c40f', '#9b59b6']

for i, nd in enumerate(nd_plot):
    lbl = 'Node {} {}'.format(nd, '(KRITIS)' if str(nd) == str(node_kritis) else '')
    ax2a.plot(t_jam, p_24[nd].values, color=clrs[i], lw=2, label=lbl, marker='o', ms=4)

ax2a.set_facecolor('#161b22')
ax2a.axhline(THRESH_M, color='#ff6b6b', lw=1.5, ls='--',
             label='Ambang Kritis ({} m)'.format(THRESH_M))
ax2a.fill_between(t_jam, p_24[str(node_kritis)].values, THRESH_M,
                  where=(p_24[str(node_kritis)].values < THRESH_M),
                  alpha=0.25, color='#e74c3c', label='Zona Defisit')
ax2a.set_ylabel('Tekanan (m)', color='white', fontsize=11)
ax2a.set_title('RM-2: Fluktuasi Tekanan 24 Jam - DMA Babatan Mukti\n(Mode PDD + Diurnal Pattern Demand)',
               color='white', fontsize=12, fontweight='bold')
ax2a.tick_params(colors='white')
ax2a.legend(fontsize=9, facecolor='#21262d', labelcolor='white', edgecolor='#444',
            loc='upper right', ncol=2)
ax2a.grid(color='#30363d', lw=0.5)
for sp in ax2a.spines.values(): sp.set_edgecolor('#30363d')

mult = [DIURNAL[int(t) % 24] for t in t_jam]
ax2b.bar(t_jam, mult, color='#3498db', alpha=0.7, width=0.8)
ax2b.plot(t_jam, mult, color='#f1c40f', lw=2, marker='o', ms=4, label='Multiplier Demand')
ax2b.set_facecolor('#161b22')
ax2b.set_xlabel('Waktu (jam ke-)', color='white', fontsize=11)
ax2b.set_ylabel('Multiplier Demand', color='white', fontsize=11)
ax2b.set_title('Pola Diurnal - Fluktuasi Kebutuhan Air per Jam',
               color='white', fontsize=11, fontweight='bold')
xtk = t_jam[::2]
ax2b.set_xticks(xtk)
ax2b.set_xticklabels(['{}:00'.format(int(t) % 24) for t in xtk],
                     rotation=45, fontsize=8, color='#adb5bd')
ax2b.tick_params(axis='y', colors='white')
ax2b.axhline(1.0, color='#adb5bd', lw=1, ls=':')
ax2b.legend(fontsize=9, facecolor='#21262d', labelcolor='white', edgecolor='#444')
ax2b.grid(color='#30363d', lw=0.5)
for sp in ax2b.spines.values(): sp.set_edgecolor('#30363d')

plt.tight_layout()
fig2.savefig('grafik_fluktuasi_24jam.png', dpi=300, bbox_inches='tight')
plt.close(fig2)
print("    [OK] grafik_fluktuasi_24jam.png")

# Simpan demand.csv = tekanan 24 jam semua node
p24_out = p_24.copy()
p24_out.index = t_jam
p24_out.index.name = 'Jam_ke'
p24_out.to_csv('demand.csv', float_format='%.4f')
print("    [OK] demand.csv (tekanan 24 jam, {} langkah x {} node)".format(n_ts, p_24.shape[1]))

# ==============================================================
#  RM-3 : SKENARIO TANPA PRV vs DENGAN PRV
#  Sumber tekanan sistem adalah Tank Node 5 (head = elev + init_level
#  = 3.16 + 2 = 5.16 m eksisting). PRV efektif hanya jika tekanan
#  upstream > setting PRV. Skenario hipotetis: naikkan init_level
#  Tank ke 20 m (kondisi setelah perbaikan/upgrade sistem), lalu
#  pasang PRV dengan setting 10 m untuk mengendalikan tekanan.
# ==============================================================
print("\n[RM-3] Skenario PRV - Perbandingan Sebelum & Sesudah...")
TANK_NODE     = '5'
TANK_LVL_HIP = 20.0   # init_level hipotetis (m) - kondisi setelah upgrade
PRV_SET_M     = 10.0  # PRV downstream pressure setting (m)

# --- Skenario A: Tanpa PRV (tank head ditingkatkan = kondisi setelah upgrade) ---
wn3a = make_wn()
tank_a = wn3a.get_node(TANK_NODE)
tank_a.init_level = TANK_LVL_HIP
tank_a.max_level  = TANK_LVL_HIP + 5.0   # pastikan tidak overflow
res3a = run_sim(wn3a)
bocor_total_tanpa_prv, _ = calc_emitter_flow(wn3a, res3a)
p_tanpa_prv = res3a.node['pressure'].iloc[0]

# --- Skenario B: Dengan PRV (tank head tinggi + PRV dipasang di pipe 12) ---
wn3b = make_wn()
tank_b = wn3b.get_node(TANK_NODE)
tank_b.init_level = TANK_LVL_HIP
tank_b.max_level  = TANK_LVL_HIP + 5.0

# Sisipkan PRV di pipa utama (pipe 12: Tank 5 -> Node 43)
PRV_PIPE = '12'
pipe12   = wn3b.get_link(PRV_PIPE)
nd_up    = pipe12.start_node_name   # '5' (Tank)
nd_dn    = pipe12.end_node_name     # '43'
x1, y1  = wn3b.get_node(nd_up).coordinates
x2, y2  = wn3b.get_node(nd_dn).coordinates
xm, ym  = (x1+x2)/2, (y1+y2)/2
wn3b.remove_link(PRV_PIPE)
wn3b.add_junction('PRV_nd', base_demand=0.0, elevation=3.0, coordinates=(xm, ym))
wn3b.add_pipe('p12_up', nd_up, 'PRV_nd', length=85.0, diameter=0.150, roughness=140)
wn3b.add_valve('PRV_1', 'PRV_nd', nd_dn,
               diameter=0.150, valve_type='PRV',
               minor_loss=0.0, initial_setting=PRV_SET_M)
res3b = run_sim(wn3b)
bocor_total_prv, bocor_df_prv = calc_emitter_flow(wn3b, res3b)
p_prv = res3b.node['pressure'].iloc[0]

reduksi_lps = bocor_total_tanpa_prv - bocor_total_prv
reduksi_pct = (reduksi_lps / bocor_total_tanpa_prv * 100) if bocor_total_tanpa_prv > 0 else 0.0

head_tank_hip = tank_b.elevation + TANK_LVL_HIP
print("    [Skenario: Tank head hipotetis = {:.1f} m | PRV setting = {} m]".format(
      head_tank_hip, PRV_SET_M))
print("    Kebocoran TANPA PRV  : {:.4f} L/s".format(bocor_total_tanpa_prv))
print("    Kebocoran DENGAN PRV : {:.4f} L/s".format(bocor_total_prv))
print("    Reduksi              : {:.4f} L/s  ({:.2f}%)".format(reduksi_lps, reduksi_pct))


# Data emitter nodes
EM_NODES = ['44', '64', '78']
def get_p(series, nd):
    return max(float(series.get(nd, 0.0)), 0.0)

p_t_list = [get_p(p_tanpa_prv, n) for n in EM_NODES]
p_d_list = [get_p(p_prv,       n) for n in EM_NODES]
q_t_list = [0.5 * (get_p(p_tanpa_prv, n) ** 0.5) * 1000 for n in EM_NODES]
q_d_list = [0.5 * (get_p(p_prv,       n) ** 0.5) * 1000 for n in EM_NODES]

x_pos = np.arange(len(EM_NODES))
bw    = 0.35

fig3 = plt.figure(figsize=(15, 7))
fig3.patch.set_facecolor('#0d1117')
gs3  = gridspec.GridSpec(1, 2, figure=fig3, wspace=0.35)

# Subplot kiri: perbandingan tekanan
ax3a = fig3.add_subplot(gs3[0])
ax3a.set_facecolor('#161b22')
bt = ax3a.bar(x_pos - bw/2, p_t_list, bw, label='Tanpa PRV', color='#e74c3c', edgecolor='none')
bd = ax3a.bar(x_pos + bw/2, p_d_list, bw, label='Dengan PRV ({}m)'.format(PRV_SET_M),
              color='#3498db', edgecolor='none')
ax3a.set_xticks(x_pos)
ax3a.set_xticklabels(['Node {}'.format(n) for n in EM_NODES], color='white', fontsize=11)
ax3a.set_ylabel('Tekanan (m)', color='white', fontsize=11)
ax3a.set_title('Tekanan di Titik Emitter\n(Tanpa PRV vs Dengan PRV)',
               color='white', fontsize=11, fontweight='bold')
ax3a.legend(fontsize=10, facecolor='#21262d', labelcolor='white', edgecolor='#444')
ax3a.tick_params(colors='white')
ax3a.grid(axis='y', color='#30363d', lw=0.5)
for sp in ax3a.spines.values(): sp.set_edgecolor('#30363d')
for bar in list(bt) + list(bd):
    h = bar.get_height()
    ax3a.text(bar.get_x() + bar.get_width()/2, h + 0.03,
              '{:.3f}'.format(h), ha='center', va='bottom', color='white', fontsize=9)

# Subplot kanan: perbandingan debit bocor
ax3b = fig3.add_subplot(gs3[1])
ax3b.set_facecolor('#161b22')
qt = ax3b.bar(x_pos - bw/2, q_t_list, bw, label='Tanpa PRV', color='#e74c3c', edgecolor='none')
qd = ax3b.bar(x_pos + bw/2, q_d_list, bw, label='Dengan PRV ({}m)'.format(PRV_SET_M),
              color='#3498db', edgecolor='none')
ax3b.set_xticks(x_pos)
ax3b.set_xticklabels(['Node {}'.format(n) for n in EM_NODES], color='white', fontsize=11)
ax3b.set_ylabel('Debit Bocor (L/s)', color='white', fontsize=11)
ax3b.set_title('Laju Kebocoran Emitter\n(Tanpa PRV vs Dengan PRV)',
               color='white', fontsize=11, fontweight='bold')
ax3b.legend(fontsize=10, facecolor='#21262d', labelcolor='white', edgecolor='#444')
ax3b.tick_params(colors='white')
ax3b.grid(axis='y', color='#30363d', lw=0.5)
for sp in ax3b.spines.values(): sp.set_edgecolor('#30363d')
for bar in list(qt) + list(qd):
    h = bar.get_height()
    ax3b.text(bar.get_x() + bar.get_width()/2, h + 0.0005,
              '{:.4f}'.format(h), ha='center', va='bottom', color='white', fontsize=9)

fig3.suptitle('RM-3: Dampak Pemasangan PRV - DMA Babatan Mukti\n'
              'Reduksi Kebocoran Total: {:.4f} L/s ({:.1f}%)'.format(reduksi_lps, reduksi_pct),
              color='white', fontsize=13, fontweight='bold')
plt.tight_layout()
fig3.savefig('grafik_perbandingan_prv.png', dpi=300, bbox_inches='tight')
plt.close(fig3)
print("    [OK] grafik_perbandingan_prv.png")

# Simpan ringkasan_tekanan.csv (perbandingan eksisting vs PRV)
all_nodes = list(p_ss.index)
df_ring = pd.DataFrame({
    'Tekanan_Eksisting_m': [float(p_ss.get(n, 0)) for n in all_nodes],
    'Tekanan_PRV_m'      : [float(p_prv.get(n, 0)) if n in p_prv.index else float('nan') for n in all_nodes],
    'Status_Eksisting'   : ['KRITIS' if float(p_ss.get(n,0)) < THRESH_M else 'NORMAL' for n in all_nodes],
}, index=all_nodes)
df_ring.index.name = 'Node_ID'
df_ring['Delta_Tekanan_m'] = df_ring['Tekanan_PRV_m'] - df_ring['Tekanan_Eksisting_m']
df_ring['Status_PRV'] = ['KRITIS' if float(df_ring.at[n,'Tekanan_PRV_m']) < THRESH_M else 'NORMAL' for n in all_nodes]
df_ring.sort_values('Tekanan_Eksisting_m').to_csv('ringkasan_tekanan.csv', float_format='%.4f')
print("    [OK] ringkasan_tekanan.csv")

# ==============================================================
#  RM-4 : ANALISIS NRW & REDUKSI MENUJU TARGET 25%
# ==============================================================
print("\n[RM-4] Analisis NRW & Penghematan Air...")

# NRW = Kebocoran / Total Inflow x 100%
# Total Inflow = Demand nominal + Kebocoran (volume yang masuk ke sistem)
vol_demand_m3h  = DEMAND_NOM * 3.6                          # m3/jam
vol_bocor_tanpa = bocor_total_tanpa_prv * 3.6               # m3/jam kebocoran tanpa PRV
vol_bocor_prv   = bocor_total_prv       * 3.6               # m3/jam kebocoran dengan PRV
vol_inflow_tanpa = vol_demand_m3h + vol_bocor_tanpa          # total inflow tanpa PRV
vol_inflow_prv   = vol_demand_m3h + vol_bocor_prv            # total inflow dengan PRV
nrw_tanpa_pct   = vol_bocor_tanpa / vol_inflow_tanpa * 100 if vol_inflow_tanpa > 0 else 0
nrw_prv_pct     = vol_bocor_prv   / vol_inflow_prv   * 100 if vol_inflow_prv   > 0 else 0
NRW_TARGET      = 25.0
vol_hemat_h     = vol_bocor_tanpa - vol_bocor_prv           # m3/jam penghematan
vol_hemat_24h   = vol_hemat_h * 24                          # m3/hari
delta_nrw       = nrw_tanpa_pct - nrw_prv_pct

print("    Demand nominal        : {:.3f} L/s = {:.3f} m3/jam".format(DEMAND_NOM, vol_demand_m3h))
print("    Bocor tanpa PRV       : {:.4f} L/s | Total inflow: {:.3f} m3/jam".format(
      bocor_total_tanpa_prv, vol_inflow_tanpa))
print("    NRW Sebelum PRV       : {:.2f}%  ({:.4f} m3/jam bocor)".format(nrw_tanpa_pct, vol_bocor_tanpa))
print("    Bocor dengan PRV      : {:.4f} L/s | Total inflow: {:.3f} m3/jam".format(
      bocor_total_prv, vol_inflow_prv))
print("    NRW Sesudah PRV       : {:.2f}%  ({:.4f} m3/jam bocor)".format(nrw_prv_pct, vol_bocor_prv))
print("    Reduksi NRW           : {:.2f} pp".format(delta_nrw))
print("    Penghematan           : {:.4f} m3/jam = {:.2f} m3/hari".format(vol_hemat_h, vol_hemat_24h))
print("    Target NRW <= {}%     : {}".format(NRW_TARGET,
      'TERCAPAI' if nrw_prv_pct <= NRW_TARGET else 'BELUM TERCAPAI'))


# --- Grafik NRW (donut chart sebelum & sesudah) ---
fig4, axes4 = plt.subplots(1, 2, figsize=(14, 6))
fig4.patch.set_facecolor('#0d1117')

def donut_nrw(ax, nrw_pct, bocor_m3h, title, c_nrw, c_ok):
    ax.set_facecolor('#0d1117')
    v  = [min(nrw_pct, 100), max(0.0, 100 - nrw_pct)]
    lb = ['NRW {:.2f}%\n({:.4f} m3/jam)'.format(nrw_pct, bocor_m3h),
          'Tersalurkan {:.2f}%'.format(max(0.0, 100 - nrw_pct))]
    cl = [c_nrw, c_ok]
    wp, tp, ap = ax.pie(
        v, labels=lb, colors=cl, autopct='%1.1f%%',
        startangle=90, pctdistance=0.78,
        wedgeprops={'edgecolor': '#0d1117', 'linewidth': 2, 'width': 0.55},
        textprops={'color': 'white', 'fontsize': 10}
    )
    for at in ap:
        at.set_fontweight('bold'); at.set_color('white')
    ax.set_title(title, color='white', fontsize=12, fontweight='bold')

donut_nrw(axes4[0], nrw_tanpa_pct, vol_bocor_tanpa,
          'NRW Sebelum PRV\n(Kondisi Eksisting)', '#e74c3c', '#3498db')
donut_nrw(axes4[1], nrw_prv_pct, vol_bocor_prv,
          'NRW Sesudah PRV (Setting {} m)\nTarget <= {}% : {}'.format(
              PRV_SET_M, NRW_TARGET,
              'TERCAPAI' if nrw_prv_pct <= NRW_TARGET else 'BELUM'),
          '#e67e22', '#2ecc71')

fig4.suptitle('RM-4: Analisis NRW & Penghematan Air - DMA Babatan Mukti\n'
              'Reduksi NRW: {:.2f} pp | Penghematan: {:.2f} m3/hari'.format(
              delta_nrw, vol_hemat_24h),
              color='white', fontsize=13, fontweight='bold')
plt.tight_layout()
fig4.savefig('grafik_debit_kebocoran.png', dpi=300, bbox_inches='tight')
plt.close(fig4)
print("    [OK] grafik_debit_kebocoran.png (Analisis NRW)")

# Ekspor ringkasan_analisis_nrw.csv
nrw_rows = [
    ('Demand Nominal (L/s)',               DEMAND_NOM,             DEMAND_NOM),
    ('Total Debit Bocor Emitter (L/s)',    bocor_total_tanpa_prv,  bocor_total_prv),
    ('Total Debit Bocor (m3/jam)',         vol_bocor_tanpa,        vol_bocor_prv),
    ('Total Inflow Sistem (m3/jam)',       vol_inflow_tanpa,       vol_inflow_prv),
    ('NRW (%)',                            nrw_tanpa_pct,          nrw_prv_pct),
    ('Reduksi NRW (pp)',                   0.0,                    delta_nrw),
    ('Penghematan (m3/jam)',              0.0,                    vol_hemat_h),
    ('Penghematan (m3/hari)',             0.0,                    vol_hemat_24h),
    ('Tank Head Hipotetis (m)',           tank_a.elevation + TANK_LVL_HIP, tank_b.elevation + TANK_LVL_HIP),
    ('Setting PRV (m)',                   'N/A',                  PRV_SET_M),
    ('Target NRW <= {}% Tercapai?'.format(NRW_TARGET),
     'TIDAK', 'YA' if nrw_prv_pct <= NRW_TARGET else 'BELUM'),
]
nrw_df = pd.DataFrame(nrw_rows, columns=['Parameter', 'Sebelum_PRV', 'Sesudah_PRV'])
nrw_df.set_index('Parameter').to_csv('ringkasan_analisis_nrw.csv')
print("    [OK] ringkasan_analisis_nrw.csv")

# --- Grafik profil tekanan bar chart ---
p0_sorted  = p_ss.sort_values()
bar_colors = ['#e74c3c' if v < THRESH_M else '#3498db' for v in p0_sorted.values]
fig5, ax5  = plt.subplots(figsize=(max(14, len(p0_sorted) * 0.35), 6))
fig5.patch.set_facecolor('#0d1117')
ax5.set_facecolor('#161b22')
ax5.bar(range(len(p0_sorted)), p0_sorted.values, color=bar_colors, edgecolor='none', width=0.7, zorder=3)
ax5.axhline(p_mean_ss, color='#f1c40f', lw=1.5, ls='--',
            label='Rata-rata: {:.3f} m'.format(p_mean_ss), zorder=4)
ax5.axhline(THRESH_M, color='#e74c3c', lw=1.5, ls=':',
            label='Batas Kritis: {} m'.format(THRESH_M), zorder=4)
ax5.set_xticks(range(len(p0_sorted)))
ax5.set_xticklabels(p0_sorted.index.astype(str), rotation=90, fontsize=7, color='#adb5bd')
ax5.set_xlabel('ID Node', color='white', fontsize=11)
ax5.set_ylabel('Tekanan (m)', color='white', fontsize=11)
ax5.set_title('Profil Penurunan Tekanan per Node - DMA Babatan Mukti\n(Merah = Kritis | Biru = Normal)',
              color='white', fontsize=12, fontweight='bold')
ax5.tick_params(axis='y', colors='white')
ax5.grid(axis='y', color='#30363d', lw=0.5, zorder=2)
ax5.legend(fontsize=10, facecolor='#21262d', labelcolor='white', edgecolor='#444', loc='upper left')
for sp in ax5.spines.values(): sp.set_edgecolor('#30363d')
plt.tight_layout()
fig5.savefig('grafik_profil_tekanan.png', dpi=300, bbox_inches='tight')
plt.close(fig5)
print("    [OK] grafik_profil_tekanan.png")

# ==============================================================
#  RINGKASAN AKHIR
# ==============================================================
print("\n" + "="*65)
print("  RINGKASAN HASIL ANALISIS BAB 4 - DMA Babatan Mukti")
print("="*65)

FILES = [
    ('peta_tekanan_pdd.png',         'RM-1: Peta tekanan PDD kondisi eksisting'),
    ('grafik_fluktuasi_24jam.png',   'RM-2: Fluktuasi tekanan 24 jam + diurnal'),
    ('grafik_perbandingan_prv.png',  'RM-3: Perbandingan tekanan & bocor PRV'),
    ('grafik_debit_kebocoran.png',   'RM-4: Analisis NRW donut sebelum/sesudah'),
    ('grafik_profil_tekanan.png',    'Profil tekanan bar chart per node'),
    ('pressure.csv',                 'Tekanan steady-state per node'),
    ('demand.csv',                   'Tekanan 24 jam per node'),
    ('ringkasan_tekanan.csv',        'Perbandingan tekanan eksisting vs PRV'),
    ('ringkasan_analisis_nrw.csv',   'Kalkulasi NRW & penghematan air'),
]
semua_ok = True
for fname, desc in FILES:
    ok = os.path.exists(fname)
    if not ok: semua_ok = False
    print("  {}  {:<38} {}".format('[OK]' if ok else '[!!]', fname, desc))

print("\n  RM-1 | Node Kritis           : Node {} ({:.4f} m)".format(node_kritis, p_min_ss))
print("  RM-1 | Node P < {} m          : {} dari {} node".format(
      THRESH_M, len(nodes_kritis_ss), wn1.num_junctions))
print("  RM-2 | Diurnal peak           : 1.6x @ 08:00 | timestep = {} langkah".format(n_ts))
print("  RM-3 | Debit bocor tanpa PRV  : {:.4f} L/s".format(bocor_total_tanpa))
print("  RM-3 | Debit bocor dengan PRV : {:.4f} L/s | Reduksi {:.2f}%".format(
      bocor_total_prv, reduksi_pct))
print("  RM-4 | NRW Sebelum PRV        : {:.2f}%".format(nrw_tanpa_pct))
print("  RM-4 | NRW Sesudah PRV        : {:.2f}% (Target <= {}%)".format(nrw_prv_pct, NRW_TARGET))
print("  RM-4 | Penghematan air        : {:.2f} m3/hari".format(vol_hemat_24h))
print("="*65)
print("  STATUS: {}".format("SELESAI - SEMUA FILE OK!" if semua_ok else "ADA FILE GAGAL"))
print("="*65 + "\n")
