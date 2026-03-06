"""
Generate magazine-style visual infographics for each ML model.
v4 - Fixed all overlap issues with generous spacing, concise text, taller figures.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from pathlib import Path
import textwrap

FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)


def box(ax, x, y, w, h, fc, ec='none', lw=0, rad=0.012):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad={rad}",
                 facecolor=fc, edgecolor=ec, linewidth=lw,
                 transform=ax.transAxes, clip_on=False))

def arr(ax, x1, y1, x2, y2, c='#555', lw=2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=c, lw=lw),
                xycoords='axes fraction', textcoords='axes fraction')

def circ(ax, cx, cy, r, fc, label='', fs=9):
    ax.add_patch(plt.Circle((cx, cy), r, color=fc, transform=ax.transAxes,
                            clip_on=False, zorder=5))
    if label:
        ax.text(cx, cy, label, ha='center', va='center', fontsize=fs,
                fontweight='bold', color='white', transform=ax.transAxes, zorder=6)

def T(ax, x, y, s, fs=8, c='#333', fw='normal', ha='left', va='top', **kw):
    ax.text(x, y, s, fontsize=fs, color=c, fontweight=fw, ha=ha, va=va,
            transform=ax.transAxes, **kw)

def section(ax, x, y, title, color):
    T(ax, x, y, title, fs=12, c=color, fw='bold')
    ax.plot([x, x + 0.28], [y - 0.010, y - 0.010], color=color, lw=2.5,
            transform=ax.transAxes, clip_on=False, solid_capstyle='round')

def mbar(ax, x, y, w, h, val, color, label):
    box(ax, x, y, w, h, '#e8e8e8', rad=0.003)
    box(ax, x, y, w * val, h, color, rad=0.003)
    T(ax, x - 0.008, y + h/2, label, fs=7.5, c='#333', fw='bold', ha='right', va='center')
    T(ax, x + w + 0.006, y + h/2, f'{val:.3f}', fs=8, c=color, fw='bold', ha='left', va='center')

def title_bar(ax, name, subtitle, metrics, bg):
    box(ax, 0, 0.935, 1, 0.065, bg, rad=0.006)
    T(ax, 0.03, 0.978, name, fs=28, c='white', fw='bold')
    T(ax, 0.03, 0.948, subtitle, fs=11, c='#ffffffbb', style='italic')
    for i, (lbl, val) in enumerate(metrics):
        bx = 0.74 + i * 0.088
        box(ax, bx, 0.940, 0.075, 0.055, 'white', rad=0.005)
        T(ax, bx + 0.0375, 0.980, val, fs=15, c=bg, fw='bold', ha='center', va='center')
        T(ax, bx + 0.0375, 0.950, lbl, fs=7, c='#999', ha='center', va='center')

def footer(ax):
    T(ax, 0.5, 0.003, 'MSIS 522 HW1  |  Data Center Water Risk  |  University of Washington',
      fs=7, c='#bbb', ha='center', va='bottom')

def bottom(ax, bg, dark, text, strengths, limitations, nxt_hdr, nxt_txt):
    box(ax, 0, 0.015, 1, 0.155, bg, rad=0.006)

    T(ax, 0.03, 0.157, 'The Bottom Line', fs=13, c=dark, fw='bold')
    ax.plot([0.03, 0.20], [0.148, 0.148], color=dark, lw=2,
            transform=ax.transAxes, clip_on=False)

    for i, line in enumerate(text):
        T(ax, 0.03, 0.133 - i * 0.017, line, fs=8.5, c='#444')

    base_y = 0.072
    T(ax, 0.03, base_y, 'STRENGTHS', fs=8, c='#27ae60', fw='bold')
    for i, s in enumerate(strengths):
        T(ax, 0.03, base_y - 0.017 * (i + 1), f'+ {s}', fs=7, c='#27ae60')

    T(ax, 0.35, base_y, 'LIMITATIONS', fs=8, c='#c0392b', fw='bold')
    for i, s in enumerate(limitations):
        T(ax, 0.35, base_y - 0.017 * (i + 1), f'- {s}', fs=7, c='#c0392b')

    T(ax, 0.67, base_y, nxt_hdr, fs=8, c=dark, fw='bold')
    for i, line in enumerate(nxt_txt):
        T(ax, 0.67, base_y - 0.017 * (i + 1), line, fs=7, c='#666')

def tbl(ax, x, y, heads, rows, ws, color, rh=0.020):
    cx = x
    for h, w in zip(heads, ws):
        box(ax, cx, y, w, rh, color, rad=0.002)
        T(ax, cx + w/2, y + rh/2, h, fs=6.5, c='white', fw='bold', ha='center', va='center')
        cx += w
    for i, row in enumerate(rows):
        ry = y - (i + 1) * rh
        cx = x
        bg = '#f8f8f8' if i % 2 == 0 else '#fff'
        for j, (cell, w) in enumerate(zip(row, ws)):
            box(ax, cx, ry, w, rh, bg, ec='#e0e0e0', lw=0.5, rad=0.001)
            T(ax, cx + w/2, ry + rh/2, cell, fs=6, c='#333',
              fw='bold' if j == 0 else 'normal', ha='center', va='center')
            cx += w


# ===================================================================
def make_logistic_regression():
    fig, ax = plt.subplots(figsize=(20, 16))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_axis_off()
    fig.patch.set_facecolor('#fafcfe')
    A = '#2980b9'; D = '#1a5276'; L = '#d4e6f1'

    title_bar(ax, 'LOGISTIC REGRESSION',
              'The Linear Baseline  |  Drawing a Line Between Risk and Safety',
              [('F1', '0.831'), ('AUC', '0.961'), ('Acc', '87.1%')], D)

    # -- Problem --
    section(ax, 0.03, 0.915, 'The Problem', D)
    T(ax, 0.03, 0.893, 'Data centers consume billions of liters of water for cooling.', fs=9, c='#444')
    T(ax, 0.03, 0.875, 'We need a fast, transparent way to flag HIGH RISK facilities.', fs=9, c='#444')

    # -- Sigmoid Diagram --
    section(ax, 0.03, 0.840, 'How It Works: The Sigmoid Decision', A)

    feats = ['drought_index', 'cooling_energy', 'water/MW', 'temperature']
    for i, f in enumerate(feats):
        fy = 0.790 - i * 0.033
        box(ax, 0.03, fy, 0.12, 0.026, L, ec=A, lw=1, rad=0.004)
        T(ax, 0.09, fy + 0.013, f, fs=8, c=D, fw='bold', ha='center', va='center')

    arr(ax, 0.155, 0.740, 0.20, 0.740, c=A)
    T(ax, 0.16, 0.758, 'x weights', fs=7, c='#888', style='italic')
    circ(ax, 0.235, 0.740, 0.018, A, 'SUM', fs=7)
    arr(ax, 0.255, 0.740, 0.30, 0.740, c=A)

    # Sigmoid box
    box(ax, 0.30, 0.705, 0.10, 0.070, '#f0f6fb', ec=A, lw=1.5, rad=0.005)
    sx = np.linspace(0.31, 0.39, 50)
    sy = 0.710 + 0.055 / (1 + np.exp(-np.linspace(-4, 4, 50)))
    ax.plot(sx, sy, color=A, lw=2.5, transform=ax.transAxes, clip_on=False)
    T(ax, 0.35, 0.778, 'Sigmoid', fs=7, c=D, fw='bold', ha='center')

    arr(ax, 0.405, 0.740, 0.44, 0.740, c=A)

    box(ax, 0.44, 0.715, 0.10, 0.050, '#fff', ec=A, lw=2, rad=0.005)
    T(ax, 0.49, 0.758, 'P(High Risk)', fs=8, c=D, fw='bold', ha='center', va='center')
    T(ax, 0.49, 0.733, '= 0.82', fs=11, c='#e74c3c', fw='bold', ha='center', va='center')

    # ELI5
    box(ax, 0.03, 0.660, 0.53, 0.030, '#fff8e1', ec='#f0c040', lw=1.5, rad=0.005)
    T(ax, 0.045, 0.680, 'ELI5', fs=9, c='#d4a017', fw='bold')
    T(ax, 0.085, 0.680, 'Like sorting apples by weight: find the best cutoff, output a probability.', fs=8, c='#555')

    # -- Right: Applied --
    section(ax, 0.60, 0.915, 'Applied to Our Data', D)
    steps = [('17 features', 'StandardScaler applied'),
             ('197 train / 85 test', '70/30 stratified split'),
             ('5-fold GridSearchCV', 'C=[0.01, 0.1, 1, 10]'),
             ('Best: C=10, L2', 'SAGA solver')]
    for i, (m, s) in enumerate(steps):
        sy = 0.880 - i * 0.038
        box(ax, 0.60, sy, 0.37, 0.030, 'white', ec='#ddd', lw=1, rad=0.004)
        circ(ax, 0.622, sy + 0.015, 0.010, A, str(i+1), fs=7)
        T(ax, 0.645, sy + 0.022, m, fs=8, c=D, fw='bold')
        T(ax, 0.645, sy + 0.007, s, fs=7, c='#888')

    # Performance bars
    section(ax, 0.60, 0.720, 'Performance', A)
    for i, (n, v) in enumerate([('Precision', 0.794), ('Recall', 0.871), ('F1', 0.831), ('AUC', 0.961)]):
        mbar(ax, 0.70, 0.690 - i * 0.028, 0.22, 0.020, v, A, n)

    # -- Key Findings --
    section(ax, 0.03, 0.620, 'Key Findings', D)
    finds = [('Strong Baseline', 'AUC=0.961 proves risk factors', 'are largely linear'),
             ('High Recall', '87% recall catches most high-', 'risk facilities'),
             ('Top Drivers', 'drought_index and water/MW', 'have the largest coefficients')]
    for i, (t, l1, l2) in enumerate(finds):
        fx = 0.03 + i * 0.19
        box(ax, fx, 0.530, 0.17, 0.075, 'white', ec=A, lw=1.5, rad=0.005)
        circ(ax, fx + 0.018, 0.592, 0.010, A, str(i+1), fs=7)
        T(ax, fx + 0.035, 0.597, t, fs=9, c=D, fw='bold')
        T(ax, fx + 0.010, 0.573, l1, fs=7.5, c='#555')
        T(ax, fx + 0.010, 0.555, l2, fs=7.5, c='#555')

    # Comparison table
    section(ax, 0.60, 0.620, 'How It Compares', D)
    tbl(ax, 0.60, 0.585,
        ['Model', 'F1', 'AUC', 'Type'],
        [['Log. Reg.', '0.831', '0.961', 'Linear'],
         ['Decision Tree', '0.794', '0.834', 'Tree'],
         ['Random Forest', '0.833', '0.952', 'Ensemble'],
         ['XGBoost', '0.903', '0.962', 'Boosting'],
         ['MLP (NN)', '0.780', '0.928', 'Neural Net']],
        [0.09, 0.05, 0.05, 0.07], A)

    # -- Bottom --
    bottom(ax, '#f0f6fc', D,
           ['A simple linear model achieves AUC > 0.96, proving water risk is driven by a few dominant',
            'features with near-linear effects. Stakeholders can trust this transparent, interpretable model.'],
           ['Interpretable coefficients', 'Fast training & prediction', 'Calibrated probabilities'],
           ['Misses non-linear interactions', 'Assumes feature independence', 'May underfit complex patterns'],
           'NEXT STEP',
           ['Tree-based models may capture non-linear', 'interactions (cooling_type x drought)', 'that logistic regression misses.'])
    footer(ax)

    fig.savefig(FIG_DIR / 'infographic_logistic_regression.png', dpi=180,
                bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Saved: infographic_logistic_regression.png")


# ===================================================================
def make_decision_tree():
    fig, ax = plt.subplots(figsize=(20, 16))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_axis_off()
    fig.patch.set_facecolor('#f6fdf6')
    A = '#27ae60'; D = '#1a5230'; L = '#d5f5e3'

    title_bar(ax, 'DECISION TREE',
              'Interpretable Rules  |  A Flowchart for Water Risk',
              [('F1', '0.794'), ('AUC', '0.834'), ('Acc', '84.7%')], D)

    # -- Tree Diagram --
    section(ax, 0.03, 0.915, 'How It Works: Yes/No Flowchart', D)

    # Root
    box(ax, 0.16, 0.855, 0.18, 0.040, A, rad=0.005)
    T(ax, 0.25, 0.878, 'water/MW > 8.0 ?', fs=10, c='white', fw='bold', ha='center', va='center')

    # YES
    arr(ax, 0.21, 0.855, 0.12, 0.815, c=A)
    T(ax, 0.13, 0.840, 'YES', fs=8, c='#c0392b', fw='bold')
    box(ax, 0.03, 0.775, 0.16, 0.035, '#fdebd0', ec='#e67e22', lw=1.5, rad=0.004)
    T(ax, 0.11, 0.795, 'drought < -0.5 ?', fs=8, c='#a04000', fw='bold', ha='center', va='center')

    arr(ax, 0.07, 0.775, 0.05, 0.745, c='#e67e22', lw=1.5)
    T(ax, 0.03, 0.760, 'YES', fs=7, c='#c0392b', fw='bold')
    box(ax, 0.015, 0.715, 0.07, 0.027, '#e74c3c', rad=0.004)
    T(ax, 0.05, 0.730, 'HIGH RISK', fs=7.5, c='white', fw='bold', ha='center', va='center')

    arr(ax, 0.14, 0.775, 0.16, 0.745, c='#e67e22', lw=1.5)
    T(ax, 0.155, 0.760, 'NO', fs=7, c=A, fw='bold')
    box(ax, 0.115, 0.715, 0.08, 0.027, '#f5b041', rad=0.004)
    T(ax, 0.155, 0.730, 'MODERATE', fs=7.5, c='white', fw='bold', ha='center', va='center')

    # NO
    arr(ax, 0.30, 0.855, 0.39, 0.815, c=A)
    T(ax, 0.37, 0.840, 'NO', fs=8, c=A, fw='bold')
    box(ax, 0.31, 0.775, 0.16, 0.035, L, ec=A, lw=1.5, rad=0.004)
    T(ax, 0.39, 0.795, 'cooling = evap ?', fs=8, c=D, fw='bold', ha='center', va='center')

    arr(ax, 0.35, 0.775, 0.33, 0.745, c=A, lw=1.5)
    T(ax, 0.31, 0.760, 'YES', fs=7, c='#c0392b', fw='bold')
    box(ax, 0.285, 0.715, 0.08, 0.027, '#f5b041', rad=0.004)
    T(ax, 0.325, 0.730, 'MODERATE', fs=7.5, c='white', fw='bold', ha='center', va='center')

    arr(ax, 0.43, 0.775, 0.45, 0.745, c=A, lw=1.5)
    T(ax, 0.445, 0.760, 'NO', fs=7, c=A, fw='bold')
    box(ax, 0.415, 0.715, 0.07, 0.027, A, rad=0.004)
    T(ax, 0.45, 0.730, 'LOW RISK', fs=7.5, c='white', fw='bold', ha='center', va='center')

    # ELI5
    box(ax, 0.03, 0.665, 0.47, 0.030, '#fff8e1', ec='#f0c040', lw=1.5, rad=0.005)
    T(ax, 0.045, 0.685, 'ELI5', fs=9, c='#d4a017', fw='bold')
    T(ax, 0.085, 0.685, "Like a doctor's diagnostic flowchart: each question narrows the diagnosis.", fs=8, c='#555')

    # -- Right: Applied --
    section(ax, 0.55, 0.915, 'Applied to Our Data', D)
    steps = [('17 features, no scaling', 'Trees split on raw values'),
             ('GridSearchCV: depth 3-10', '60 param combinations'),
             ('Best: depth=7, min_leaf=5', 'Pruned to prevent overfitting')]
    for i, (m, s) in enumerate(steps):
        sy = 0.880 - i * 0.038
        box(ax, 0.55, sy, 0.42, 0.030, 'white', ec='#ddd', lw=1, rad=0.004)
        circ(ax, 0.572, sy + 0.015, 0.010, A, str(i+1), fs=7)
        T(ax, 0.595, sy + 0.022, m, fs=8, c=D, fw='bold')
        T(ax, 0.595, sy + 0.007, s, fs=7, c='#888')

    # Performance
    section(ax, 0.55, 0.775, 'Performance', A)
    for i, (n, v) in enumerate([('Precision', 0.781), ('Recall', 0.806), ('F1', 0.794), ('AUC', 0.834)]):
        mbar(ax, 0.65, 0.745 - i * 0.028, 0.22, 0.020, v, A, n)

    # Overfitting
    section(ax, 0.55, 0.640, 'The Overfitting Problem', '#c0392b')
    box(ax, 0.55, 0.580, 0.42, 0.045, '#fdf2f2', ec='#e74c3c', lw=1.5, rad=0.005)
    T(ax, 0.57, 0.615, 'Train Score', fs=8, c='#333', fw='bold')
    T(ax, 0.72, 0.615, 'HIGH', fs=10, c='#27ae60', fw='bold')
    T(ax, 0.80, 0.615, '(memorizes)', fs=7, c='#999')
    T(ax, 0.57, 0.593, 'Test Score', fs=8, c='#333', fw='bold')
    T(ax, 0.72, 0.593, 'LOWER', fs=10, c='#e74c3c', fw='bold')
    T(ax, 0.80, 0.593, '(fails to generalize)', fs=7, c='#999')

    # -- Key Findings --
    section(ax, 0.03, 0.620, 'Key Findings', D)
    finds = [('Weakest Model', 'F1=0.794, lowest AUC', 'among all 5 models'),
             ('Validates Domain', 'Top splits confirm water/MW', 'and drought as key drivers'),
             ('Instability', 'Small data changes shift', 'the tree structure')]
    for i, (t, l1, l2) in enumerate(finds):
        fx = 0.03 + i * 0.175
        box(ax, fx, 0.530, 0.155, 0.075, 'white', ec=A, lw=1.5, rad=0.005)
        circ(ax, fx + 0.018, 0.592, 0.010, A, str(i+1), fs=7)
        T(ax, fx + 0.035, 0.597, t, fs=9, c=D, fw='bold')
        T(ax, fx + 0.010, 0.573, l1, fs=7.5, c='#555')
        T(ax, fx + 0.010, 0.555, l2, fs=7.5, c='#555')

    bottom(ax, '#edf7ef', D,
           ['A single tree captures main risk factors but lacks robustness. Its real value is as a',
            'building block: ensemble many trees (Random Forest) to eliminate variance.'],
           ['Human-readable IF/THEN rules', 'No scaling needed', 'Fast training'],
           ['High variance / instability', 'Greedy splits', 'Overfits without pruning'],
           'NEXT STEP',
           ['Ensemble 50+ trees via Random Forest', 'to reduce variance by averaging.', 'Bagging > single tree.'])
    footer(ax)

    fig.savefig(FIG_DIR / 'infographic_decision_tree.png', dpi=180,
                bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Saved: infographic_decision_tree.png")


# ===================================================================
def make_random_forest():
    fig, ax = plt.subplots(figsize=(20, 16))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_axis_off()
    fig.patch.set_facecolor('#f3faf5')
    A = '#2ecc71'; D = '#196f3d'; L = '#d0ece7'

    title_bar(ax, 'RANDOM FOREST',
              'Ensemble of 50 Trees  |  Wisdom of Crowds',
              [('F1', '0.833'), ('AUC', '0.952'), ('Acc', '88.2%')], D)

    # -- Bagging Diagram --
    section(ax, 0.03, 0.915, 'How It Works: Bagging', D)

    box(ax, 0.03, 0.830, 0.10, 0.060, L, ec=A, lw=2, rad=0.005)
    T(ax, 0.08, 0.870, 'Training', fs=8, c=D, fw='bold', ha='center')
    T(ax, 0.08, 0.852, 'Data (197)', fs=8, c=D, fw='bold', ha='center')

    labels = ['Tree 1 (random subset)', 'Tree 2 (random subset)', '... Tree 50 (random)']
    colors = ['#a9dfbf', '#abebc6', '#82e0aa']
    for i, (lbl, tc) in enumerate(zip(labels, colors)):
        ty = 0.870 - i * 0.040
        arr(ax, 0.135, 0.860, 0.175, ty, c='#999', lw=1.5)
        box(ax, 0.175, ty - 0.014, 0.14, 0.028, tc, ec=A, lw=1, rad=0.003)
        T(ax, 0.245, ty, lbl, fs=7, c=D, ha='center', va='center')
        arr(ax, 0.32, ty, 0.35, ty, c=A, lw=1.5)
        # Tree icon
        tri = plt.Polygon([[0.365, ty + 0.012], [0.352, ty - 0.004], [0.378, ty - 0.004]],
                          color=A, transform=ax.transAxes, clip_on=False, zorder=5)
        ax.add_patch(tri)
        ax.plot([0.365, 0.365], [ty - 0.004, ty - 0.010], color='#6d4c41', lw=2,
                transform=ax.transAxes, clip_on=False)

    for i in range(3):
        ty = 0.870 - i * 0.040
        arr(ax, 0.385, ty, 0.425, 0.830, c='#999', lw=1.5)

    box(ax, 0.425, 0.805, 0.09, 0.050, A, rad=0.005)
    T(ax, 0.47, 0.838, 'MAJORITY', fs=8, c='white', fw='bold', ha='center')
    T(ax, 0.47, 0.820, 'VOTE', fs=8, c='white', fw='bold', ha='center')

    arr(ax, 0.52, 0.830, 0.56, 0.830, c=A, lw=2)
    box(ax, 0.56, 0.810, 0.08, 0.040, '#fff', ec=A, lw=2, rad=0.005)
    T(ax, 0.60, 0.832, 'Prediction', fs=8, c=D, fw='bold', ha='center', va='center')

    # ELI5
    box(ax, 0.03, 0.755, 0.52, 0.030, '#fff8e1', ec='#f0c040', lw=1.5, rad=0.005)
    T(ax, 0.045, 0.775, 'ELI5', fs=9, c='#d4a017', fw='bold')
    T(ax, 0.085, 0.775, 'Ask 50 friends for a restaurant pick. Go with the majority vote.', fs=8, c='#555')

    # -- Right: Why Ensembling --
    section(ax, 0.66, 0.915, 'Why Ensembling Works', D)

    box(ax, 0.66, 0.850, 0.13, 0.050, '#fdf2f2', ec='#e74c3c', lw=1.5, rad=0.005)
    T(ax, 0.725, 0.892, 'Single Tree', fs=8, c='#c0392b', fw='bold', ha='center')
    T(ax, 0.725, 0.870, 'AUC = 0.834', fs=11, c='#e74c3c', fw='bold', ha='center')

    arr(ax, 0.795, 0.875, 0.825, 0.875, c=D, lw=2.5)
    T(ax, 0.80, 0.895, '+0.12', fs=7, c=D, fw='bold')

    box(ax, 0.83, 0.850, 0.13, 0.050, '#eafaf1', ec=A, lw=1.5, rad=0.005)
    T(ax, 0.895, 0.892, '50 Trees (RF)', fs=8, c=D, fw='bold', ha='center')
    T(ax, 0.895, 0.870, 'AUC = 0.952', fs=11, c=A, fw='bold', ha='center')

    # Performance
    section(ax, 0.66, 0.830, 'Performance', A)
    for i, (n, v) in enumerate([('Precision', 0.862), ('Recall', 0.806), ('F1', 0.833), ('AUC', 0.952)]):
        mbar(ax, 0.76, 0.800 - i * 0.028, 0.17, 0.020, v, A, n)

    # Feature importance
    section(ax, 0.66, 0.695, 'Top Feature Importances', D)
    for i, (f, v) in enumerate([('water_per_mw', 0.95), ('cooling_energy', 0.72), ('drought_index', 0.68),
                                ('avg_temp', 0.45), ('cooling_type', 0.38)]):
        mbar(ax, 0.78, 0.665 - i * 0.025, 0.15, 0.018, v, A, f)

    # -- Key Findings --
    section(ax, 0.03, 0.715, 'Key Findings', D)
    finds = [('AUC +0.12 over DT', 'Ensembling eliminates', 'single-tree instability'),
             ('86% Precision', 'Fewer false alarms,', 'operators trust the system'),
             ('Stable CV Folds', 'Low variance across 5', 'folds = robust model')]
    for i, (t, l1, l2) in enumerate(finds):
        fx = 0.03 + i * 0.19
        box(ax, fx, 0.625, 0.17, 0.075, 'white', ec=A, lw=1.5, rad=0.005)
        circ(ax, fx + 0.018, 0.687, 0.010, A, str(i+1), fs=7)
        T(ax, fx + 0.035, 0.692, t, fs=9, c=D, fw='bold')
        T(ax, fx + 0.010, 0.668, l1, fs=7.5, c='#555')
        T(ax, fx + 0.010, 0.650, l2, fs=7.5, c='#555')

    bottom(ax, '#edf7ef', D,
           ['The AUC jump from 0.834 to 0.952 proves ensembling is essential for this problem.',
            'Random Forest provides reliable feature importance and SHAP compatibility.'],
           ['Stable, low-variance predictions', 'Built-in feature importance', 'Resistant to overfitting'],
           ['50 trees hard to visualize', 'Each tree learns independently', "Can't correct previous mistakes"],
           'NEXT STEP',
           ['XGBoost builds trees sequentially,', 'each correcting previous errors.', 'Boosting > bagging?'])
    footer(ax)

    fig.savefig(FIG_DIR / 'infographic_random_forest.png', dpi=180,
                bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Saved: infographic_random_forest.png")


# ===================================================================
def make_xgboost():
    fig, ax = plt.subplots(figsize=(20, 16))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_axis_off()
    fig.patch.set_facecolor('#fef5f5')
    A = '#e74c3c'; D = '#7b241c'; L = '#fadbd8'; G = '#f39c12'

    title_bar(ax, 'XGBOOST',
              'Gradient Boosted Trees  |  Learning from Mistakes',
              [('F1', '0.903'), ('AUC', '0.962'), ('Acc', '92.9%')], D)

    box(ax, 0.25, 0.950, 0.09, 0.025, G, rad=0.004)
    T(ax, 0.295, 0.966, 'BEST MODEL', fs=9, c='white', fw='bold', ha='center', va='center')

    # -- Boosting Rounds --
    section(ax, 0.03, 0.915, 'How It Works: Sequential Error Correction', D)

    rounds = [('Round 1', 'Tree 1 predicts all', '70% correct', '#e8daef'),
              ('Round 2', 'Focuses on errors', '85% correct', '#fdebd0'),
              ('Round 3', 'Fixes remaining', '91% correct', '#d5f5e3'),
              ('...Round 100', 'Polishes edge cases', '93% correct', '#d4efdf')]
    for i, (t, d, r, bg) in enumerate(rounds):
        rx = 0.03 + i * 0.14
        box(ax, rx, 0.830, 0.12, 0.070, bg, ec=A if i < 3 else D, lw=1.5, rad=0.005)
        T(ax, rx + 0.06, 0.893, t, fs=8, c=D, fw='bold', ha='center')
        T(ax, rx + 0.06, 0.873, d, fs=7, c='#555', ha='center')
        T(ax, rx + 0.06, 0.845, r, fs=8, c=A, fw='bold', ha='center')
        if i < 3:
            arr(ax, rx + 0.125, 0.865, rx + 0.14, 0.865, c=D, lw=2)

    # Gradient descent box
    box(ax, 0.62, 0.845, 0.34, 0.050, L, ec=A, lw=1.5, rad=0.005)
    T(ax, 0.64, 0.888, 'Key: Gradient Descent', fs=9, c=D, fw='bold')
    T(ax, 0.64, 0.867, 'Each new tree fits the RESIDUAL ERRORS', fs=8, c='#555')
    T(ax, 0.64, 0.852, 'of all previous trees combined.', fs=8, c='#555')

    # ELI5
    box(ax, 0.03, 0.790, 0.93, 0.030, '#fff8e1', ec='#f0c040', lw=1.5, rad=0.005)
    T(ax, 0.045, 0.810, 'ELI5', fs=9, c='#d4a017', fw='bold')
    T(ax, 0.085, 0.810, 'A student reviews wrong answers after each test, then retakes focusing on weak spots. 100 rounds.', fs=8, c='#555')

    # -- Left: Why XGBoost Wins --
    section(ax, 0.03, 0.755, 'Why XGBoost Wins', D)

    box(ax, 0.03, 0.680, 0.16, 0.050, '#eafaf1', ec='#2ecc71', lw=1.5, rad=0.005)
    T(ax, 0.11, 0.722, 'Random Forest', fs=8, c='#196f3d', fw='bold', ha='center')
    T(ax, 0.11, 0.698, 'F1 = 0.833', fs=11, c='#2ecc71', fw='bold', ha='center')

    arr(ax, 0.195, 0.705, 0.23, 0.705, c=D, lw=2.5)
    T(ax, 0.205, 0.725, '+0.07', fs=7, c=D, fw='bold')

    box(ax, 0.235, 0.680, 0.16, 0.050, L, ec=A, lw=2, rad=0.005)
    T(ax, 0.315, 0.722, 'XGBoost', fs=8, c=D, fw='bold', ha='center')
    T(ax, 0.315, 0.698, 'F1 = 0.903', fs=11, c=A, fw='bold', ha='center')

    # Precision / Recall
    section(ax, 0.03, 0.650, 'Balanced Precision & Recall', A)
    box(ax, 0.03, 0.595, 0.18, 0.040, '#fff', ec='#27ae60', lw=1.5, rad=0.005)
    T(ax, 0.12, 0.622, 'Precision: 90%', fs=9, c='#27ae60', fw='bold', ha='center')
    T(ax, 0.12, 0.604, 'Few false alarms', fs=7, c='#888', ha='center')

    box(ax, 0.23, 0.595, 0.18, 0.040, '#fff', ec='#2980b9', lw=1.5, rad=0.005)
    T(ax, 0.32, 0.622, 'Recall: 90%', fs=9, c='#2980b9', fw='bold', ha='center')
    T(ax, 0.32, 0.604, 'Catches most risks', fs=7, c='#888', ha='center')

    # -- Right: SHAP --
    section(ax, 0.48, 0.755, 'SHAP: What Drives Predictions?', D)
    feats = [('water_per_mw', 0.95, 'Higher = more risk'),
             ('cooling_energy', 0.72, 'More cooling = water'),
             ('drought_index', 0.68, 'Negative = drought'),
             ('cooling_type', 0.52, 'Evaporative = risk'),
             ('avg_temperature', 0.38, 'Hotter = more cooling'),
             ('renewable_pct', 0.22, 'Greener = less risk')]
    for i, (f, imp, note) in enumerate(feats):
        fy = 0.720 - i * 0.025
        box(ax, 0.48, fy, 0.20 * imp, 0.018, A, rad=0.003)
        T(ax, 0.48 + 0.20 * imp + 0.006, fy + 0.009, f, fs=7, c=D, fw='bold', va='center')
        T(ax, 0.82, fy + 0.009, note, fs=6, c='#888', va='center', style='italic')

    # Pipeline
    section(ax, 0.48, 0.575, 'Training Pipeline', D)
    for i, s in enumerate(['162 param combos via GridSearchCV',
                           'Best: lr=0.1, depth=5, 100 trees',
                           'SHAP TreeExplainer for explanations']):
        sy = 0.547 - i * 0.022
        circ(ax, 0.50, sy, 0.008, A, str(i+1), fs=6)
        T(ax, 0.52, sy + 0.006, s, fs=7.5, c='#444')

    bottom(ax, '#fdf0f0', D,
           ['XGBoost is our production model: 93% accuracy, balanced precision/recall, fully',
            'explainable via SHAP. Captures non-linear interactions that simpler models miss.'],
           ['Best F1 (0.903) and AUC (0.962)', 'SHAP-compatible transparency', 'Non-linear interactions'],
           ['More hyperparameters to tune', 'Sequential (slower training)', 'Can overfit without regularization'],
           'DEPLOYMENT',
           ['Selected as production model.', 'Powers the Streamlit interactive predictor.', 'SHAP waterfall explains every prediction.'])
    footer(ax)

    fig.savefig(FIG_DIR / 'infographic_xgboost.png', dpi=180,
                bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Saved: infographic_xgboost.png")


# ===================================================================
def make_mlp():
    fig, ax = plt.subplots(figsize=(20, 16))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_axis_off()
    fig.patch.set_facecolor('#f9f5fc')
    A = '#8e44ad'; D = '#4a235a'; L = '#e8daef'

    title_bar(ax, 'MLP NEURAL NETWORK',
              'Deep Learning  |  Layers of Learning  |  Bonus',
              [('F1', '0.780'), ('AUC', '0.928'), ('Acc', '84.7%')], D)

    # -- Network Diagram --
    section(ax, 0.03, 0.915, 'How It Works: Layers of Neurons', D)

    layers = [('Input\n17 feat', 5, 0.10, '#a9cce3'),
              ('Hidden 1\n128', 6, 0.26, '#c39bd3'),
              ('Hidden 2\n64', 5, 0.42, '#bb8fce'),
              ('Hidden 3\n32', 4, 0.58, '#a569bd'),
              ('Output\n1', 1, 0.74, '#e74c3c')]

    # Connections
    for li in range(len(layers) - 1):
        _, n1, x1, _ = layers[li]
        _, n2, x2, _ = layers[li + 1]
        for i in range(n1):
            for j in range(n2):
                y1 = 0.845 - (i - (n1-1)/2) * 0.020
                y2 = 0.845 - (j - (n2-1)/2) * 0.020
                ax.plot([x1, x2], [y1, y2], color='#ddd', lw=0.3,
                        transform=ax.transAxes, zorder=1)

    for label, n, x, color in layers:
        for i in range(n):
            y = 0.845 - (i - (n-1)/2) * 0.020
            ax.add_patch(plt.Circle((x, y), 0.007, color=color, transform=ax.transAxes,
                                    clip_on=False, zorder=3, ec='white', lw=0.8))
        T(ax, x, 0.780, label, fs=7, c=D, fw='bold', ha='center', linespacing=1.2)

    # Annotations
    box(ax, 0.31, 0.895, 0.08, 0.017, '#fff', ec='#c0392b', lw=1, rad=0.002)
    T(ax, 0.35, 0.907, 'Dropout 20%', fs=6, c='#c0392b', fw='bold', ha='center', va='center')
    box(ax, 0.49, 0.895, 0.08, 0.017, '#fff', ec=A, lw=1, rad=0.002)
    T(ax, 0.53, 0.907, 'ReLU activation', fs=6, c=A, fw='bold', ha='center', va='center')

    # ELI5
    box(ax, 0.03, 0.745, 0.90, 0.025, '#fff8e1', ec='#f0c040', lw=1.5, rad=0.005)
    T(ax, 0.045, 0.762, 'ELI5', fs=9, c='#d4a017', fw='bold')
    T(ax, 0.085, 0.762, 'Like 3 committees in series: each reviews the previous summary and extracts higher-level patterns.', fs=8, c='#555')

    # -- Left: Hyperparameter Tuning --
    section(ax, 0.03, 0.710, 'Hyperparameter Tuning (Bonus)', D)
    configs = [('(64,32) dr=0.2 lr=0.001', '0.908'),
               ('(64,32) dr=0.3 lr=0.001', '0.885'),
               ('(128,64) dr=0.2 lr=0.001', '0.907'),
               ('(128,64) dr=0.3 lr=0.01', '0.914'),
               ('(128,64,32) dr=0.2 lr=0.001', '0.925'),
               ('(64,32) dr=0.2 lr=0.01', '0.921')]
    tbl(ax, 0.03, 0.675, ['Configuration', 'CV F1'], configs, [0.21, 0.06], A, rh=0.019)

    box(ax, 0.03, 0.535, 0.27, 0.025, L, ec=A, lw=2, rad=0.004)
    T(ax, 0.045, 0.553, 'WINNER:', fs=8, c=D, fw='bold')
    T(ax, 0.10, 0.553, '(128,64,32) dropout=0.2, lr=0.001', fs=7.5, c='#555')

    # -- Right: Comparison --
    section(ax, 0.48, 0.710, 'Performance vs Tree Models', D)
    models_cmp = [('XGBoost', 0.903, '#e74c3c'), ('Random Forest', 0.833, '#2ecc71'),
                  ('Log. Regression', 0.831, '#2980b9'), ('Decision Tree', 0.794, '#27ae60'),
                  ('MLP (this)', 0.780, A)]
    for i, (name, f1, color) in enumerate(models_cmp):
        fy = 0.675 - i * 0.028
        box(ax, 0.48, fy, 0.22 * f1, 0.020, color, rad=0.003)
        T(ax, 0.48 + 0.22 * f1 + 0.006, fy + 0.010, f'{name}: {f1:.3f}', fs=7, c=D,
          fw='bold' if 'MLP' in name else 'normal', va='center')

    # Overfitting signal
    section(ax, 0.48, 0.570, 'The Overfitting Signal', '#c0392b')
    box(ax, 0.48, 0.520, 0.48, 0.035, '#fdf2f2', ec='#e74c3c', lw=1.5, rad=0.005)
    T(ax, 0.50, 0.547, 'CV F1 = 0.925', fs=11, c='#27ae60', fw='bold')
    T(ax, 0.65, 0.547, 'but', fs=9, c='#888')
    T(ax, 0.69, 0.547, 'Test F1 = 0.780', fs=11, c='#e74c3c', fw='bold')
    T(ax, 0.50, 0.530, 'Gap of 0.145 -- learned training patterns that don\'t generalize.', fs=7, c='#666')

    bottom(ax, '#f5eef8', D,
           ['For this tabular dataset (282 rows, 17 features), tree-based models outperform neural nets.',
            'Deep learning needs larger datasets. XGBoost remains the right production choice.'],
           ['Learns arbitrary non-linear maps', 'Flexible architecture', 'Earns bonus point for tuning'],
           ['Needs more data than trees', 'Less interpretable', 'Sensitive to hyperparameters'],
           'VERDICT',
           ['Validates XGBoost as the right choice.', 'No hidden complex patterns missed.', 'Tabular ML is tree territory.'])
    footer(ax)

    fig.savefig(FIG_DIR / 'infographic_mlp_neural_network.png', dpi=180,
                bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Saved: infographic_mlp_neural_network.png")


if __name__ == '__main__':
    make_logistic_regression()
    make_decision_tree()
    make_random_forest()
    make_xgboost()
    make_mlp()
    print("\nAll infographics generated!")
