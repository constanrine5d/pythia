"""Compose the PET docking figure using saved Vina results and a PyMOL render."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
from PIL import Image

from pythia.seqsearch import polymer_table
from pythia.data import load_metadata

ROOT = Path(__file__).resolve().parents[2]
INK = '#171717'
COLORS = {1: '#1f77b4', 0: '#ff7f0e'}

def ranking_auc(rows):
    # Lower docking energies rank first. Group exact score ties before integrating.
    ordered = sorted(rows, key=lambda r: float(r['aff_best']))
    energies = np.array([float(r['aff_best']) for r in ordered])
    labels = np.array([int(r['label']) for r in ordered])
    positives = labels.sum()
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    ends = np.r_[np.flatnonzero(np.diff(energies)), len(energies) - 1]
    tpr = np.r_[0, np.cumsum(labels)[ends] / positives]
    fpr = np.r_[0, np.cumsum(1 - labels)[ends] / negatives]
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))

def score_data():
    labels = polymer_table('pet').set_index('protein_id').label
    families = load_metadata().set_index('protein_id').cbm_family
    with (ROOT / 'data/docking/vina_scores.csv').open(newline='') as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        identifier = row['protein_id']
        row['label'] = int(labels.loc[identifier])
        row['family'] = families.loc[identifier]
        row['aff_best'] = min(float(row[f'aff_m{index}']) for index in range(1, 4))
    return rows, len(rows), ranking_auc(rows)


def draw_panel_a(ax):
    rows, n_target, auc = score_data()
    rows = sorted(rows, key=lambda row: row['protein_id'])
    rng = np.random.default_rng(1701)
    rows = [rows[i] for i in rng.permutation(len(rows))]
    # The horizontal coordinates are exact. Vertical jitter separates dots visually.
    ax.scatter([float(r['aff_best']) for r in rows], rng.uniform(-.83,.83,len(rows)),
               c=[COLORS[int(r['label'])] for r in rows],
               s=12, alpha=.65,
               linewidths=0, zorder=2)
    handles = [Line2D([],[],ls='',marker='o',markersize=4.8,color=COLORS[label],label=name)
               for label,name in [(1,'PET binding'),(0,'PET non-binding')]]
    ax.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,
              frameon=False,fontsize=7.2,handletextpad=.28,handlelength=1,columnspacing=1)
    annotation = f'AUC {auc:.3f}\n{n_target} CBMs'
    ax.text(.02,.97,annotation,fontsize=7.2,ha='left',va='top',transform=ax.transAxes,
            linespacing=1.25)
    ax.set(xlabel='Vina score (kcal/mol)',ylim=(-1.04,1.23),yticks=[])
    ax.spines['left'].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.margins(x=.08)
    return rows

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path,help='directory containing the APR314 PyMOL render')
    args=parser.parse_args()
    font = 'DejaVu Sans'
    mpl.rcParams.update({'font.family':font,'font.size':8,'text.color':INK,
                         'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
                         'axes.edgecolor':INK,'axes.linewidth':.65,'axes.spines.top':False,
                         'axes.spines.right':False,'xtick.major.size':3,'ytick.major.size':3,
                         'xtick.major.width':.65,'ytick.major.width':.65,
                         'svg.fonttype':'none','pdf.fonttype':42,'savefig.dpi':600})
    fig=plt.figure(figsize=(7,3.15),facecolor='white')
    ax=fig.add_axes([.083,.191,.315,.668])
    rows = draw_panel_a(ax)
    receptor, = (row for row in rows if row['protein_id']=='APR314')
    energy = float(receptor['aff_best'])
    family_scores = [float(row['aff_best']) for row in rows if row['family'] == 'CBM2']
    if receptor['family'] != 'CBM2' or int(receptor['label']) != 0 or sum(score < energy for score in family_scores) != 1:
        raise ValueError('APR314 must be PET non-binding with the second-lowest Vina score among CBM2s')
    fig.text(.46,.94,'APR314 (PET non-binding)',fontsize=7.2,ha='left',va='top')
    label = f'Vina score {energy:.3f} kcal/mol'.replace('-', '−')
    fig.text(.985,.94,label,color='#B94D0D',fontsize=7.2,ha='right',va='top')
    mol=fig.add_axes([.435,.052,.551,.851])
    rendered=Image.open(args.directory/'APR314_PyMOL.png').convert('RGBA')
    bounds=rendered.getbbox()
    if bounds:
        x0,y0,x1,y1=bounds
        crop=(max(x0-30,0),max(y0-30,0),min(x1+30,rendered.width),min(y1+30,rendered.height))
        rendered=rendered.crop(crop)
    mol.imshow(rendered,interpolation='none')
    mol.set_axis_off()
    for letter,x in [('A',.013),('B',.434)]:
        fig.text(x,.94,letter,fontsize=11,fontweight='bold',va='top')
    for ext in ['png','pdf','svg']:
        fig.savefig((args.directory/'figure4_pet_docking').with_suffix('.'+ext),facecolor='white')
    plt.close(fig)

if __name__=='__main__':
    main()
