"""
Nature Energy figure style shared by make_nature_figures.py.

Follows the Nature Portfolio artwork guidelines: sans-serif (Arial) text at
5-7 pt, bold lower-case panel labels at 8 pt, figure widths of 89 mm (single
column) or 183 mm (double column), no titles inside the artwork (the caption
carries them), and editable vector PDFs (TrueType fonts embedded as text).
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'paper', 'figures', 'nature')

MM = 1 / 25.4
SINGLE, DOUBLE = 89 * MM, 183 * MM   # figure widths (inches)

INK, MUTED, GRID = '#1f1f1d', '#6b6a66', '#e4e3df'
# Year ramp (ordinal blue) and fixed categorical slots, as in the draft figures
YEAR_COLOR = {2025: '#86b6ef', 2030: '#3987e5', 2040: '#1c5cab', 2050: '#0d366b'}
SITE_COLOR = {'50Hertz': '#2a78d6', 'TenneT': '#1baf7a', 'CAISO': '#eb6834', 'NYISO': '#4a3aa7'}
C_BATTERY, C_EL, C_STORE, C_FC = '#2a78d6', '#eb6834', '#1baf7a', '#eda100'
C_SALE = '#1baf7a'
SITE_LABEL = {'50Hertz': 'Weesow-Willmersdorf (50Hertz)', 'TenneT': 'Schornhof (TenneT)',
              'CAISO': 'Solar Star (CAISO)', 'NYISO': 'Cider Solar Farm (NYISO)'}


def apply():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 6.5, 'axes.labelsize': 6.5, 'axes.titlesize': 6.5,
        'xtick.labelsize': 6, 'ytick.labelsize': 6, 'legend.fontsize': 6,
        'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.major.pad': 2, 'ytick.major.pad': 2,
        'lines.linewidth': 1.0, 'lines.markersize': 3.5, 'patch.linewidth': 0.5,
        'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
        'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False,
        'legend.frameon': False, 'legend.handlelength': 1.4, 'legend.columnspacing': 1.0,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'savefig.dpi': 300, 'figure.dpi': 150,
    })


def grid(ax, axis='y'):
    ax.grid(True, axis=axis, color=GRID, lw=0.4)
    ax.set_axisbelow(True)


def panel(ax, letter, x=-0.12, y=1.04):
    """Bold lower-case panel label, top-left outside the axes."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8, fontweight='bold',
            va='bottom', ha='left', color='black')


def save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path + '.pdf')
    fig.savefig(path + '.png', dpi=300)
    plt.close(fig)
    print(f'saved {path}.pdf / .png')
