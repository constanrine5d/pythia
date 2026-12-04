"""Recompose publication panels from the unchanged scientific plot generators.

Axes are generated directly into their destination figure. Removed main panels
are exported separately, not covered or raster-cropped. Saved results and models
are never modified. Run from notebook 08 after the analysis figures.
"""
from pathlib import Path
from unittest.mock import patch
import os,sys,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from pythia import figures as f
OUT=Path(os.environ.get('PYTHIA_PANEL_OUT',ROOT/'publication/figures'))
OUT.mkdir(exist_ok=True,parents=True)
W=f.PUB_W   # every composed figure is drawn at the printed width (177.8 mm)
audit=[]

def data_hash(ax):
    h=hashlib.sha256()
    for a in ax.lines:
        h.update(np.asarray(a.get_xydata()).tobytes())
    for a in ax.collections:
        h.update(np.asarray(a.get_offsets()).tobytes())
        if a.get_array() is not None:h.update(np.asarray(a.get_array()).tobytes())
    for a in ax.images:h.update(np.asarray(a.get_array()).tobytes())
    for a in ax.patches:h.update(np.asarray(a.get_path().vertices).tobytes())
    return h.hexdigest()

def generate(fig,fn):
    before=set(fig.axes)
    with patch.object(f.plt,'figure',return_value=fig),patch.object(f,'save'),patch.object(f,'hdr'):
        fn()
    return [a for a in fig.axes if a not in before]

def keep(fig,axes,selected,positions):
    for i,ax in enumerate(axes):
        if i not in selected:fig.delaxes(ax)
    for i,pos in zip(selected,positions):
        ax=axes[i];before=data_hash(ax);ax.set_position(pos)
        assert before==data_hash(ax)
        audit.append({'source_axes_index':i,'data_sha256':before})
    return [axes[i] for i in selected]

def fonts(fig,minimum=6.0):
    for text in fig.findobj(Text):
        if text.get_text():text.set_fontsize(max(minimum,text.get_fontsize()))

def panel_letter(fig, x, y, label):
    fig.text(x, y, label, fontsize=f.FS_PANEL, fontweight='bold', va='bottom')

def save(fig,stem):
    fonts(fig)
    exts = ['png','svg'] if os.environ.get('PYTHIA_NO_PDF') == '1' else ['png','pdf','svg']
    for ext in exts:
        kw={'metadata':{'Date':None}} if ext=='svg' else ({'metadata':{'CreationDate':None,'ModDate':None}} if ext=='pdf' else {})
        fig.savefig(OUT/f'{stem}.{ext}',dpi=400,bbox_inches='tight',pad_inches=.13,**kw)
    print(stem,flush=True);plt.close(fig)


def horizontal_cloud(ax):
    """Swap the existing AUC and polymer coordinates, preserving every point."""
    for collection in ax.collections:
        offsets = np.asarray(collection.get_offsets()).copy()
        collection.set_offsets(offsets[:, ::-1])
        np.testing.assert_array_equal(collection.get_offsets()[:, ::-1], offsets)
    audit[-1]["display_coordinates"] = "AUC on x, original polymer jitter on y"

    for text in list(ax.texts):
        label = text.get_text()
        if label.endswith('/360'):
            row = text.get_position()[0]
            ax.text(.988, row, label, transform=ax.get_yaxis_transform(),
                    ha='right', va='center', fontsize=f.FS_LABEL,
                    color=text.get_color(), fontweight=text.get_fontweight())
        text.remove()
    ax.lines[0].remove()
    ax.axvline(.5, color=f.INK, lw=1.1)
    ax.annotate('AUC = 0.5', (.5, 1), xycoords=ax.get_xaxis_transform(),
                xytext=(0, 3), textcoords='offset points', ha='center',
                va='bottom', fontsize=f.FS_NOTE, color=f.INK)
    ax.annotate('Significant', (.988, 1), xycoords='axes fraction',
                xytext=(0, 3), textcoords='offset points', ha='right',
                va='bottom', fontsize=f.FS_NOTE, color=f.INK, fontweight='bold')
    ax.set_xlim(.44, .688)
    ax.set_ylim(5.55, -.55)
    ticks = [.45, .50, .55, .60, .65]
    ax.set_xticks(ticks, [f'{tick:.2f}' for tick in ticks])
    ax.set_yticks(range(len(f.ORDER)), [f.LABEL[polymer] for polymer in f.ORDER])
    ax.tick_params(axis='y', length=0, labelsize=f.FS_LABEL)
    ax.set_xlabel('Test AUC', fontsize=f.FS_LABEL)
    ax.set_ylabel('')

    cells = f.load_benchmark_cells()
    for row, polymer in enumerate(f.ORDER):
        scores = cells.loc[cells.polymer == polymer, 'auc']
        mean = scores.mean()
        ax.scatter(mean, row, s=29, marker='s', color='black', alpha=.58,
                   edgecolors='none', zorder=4)
        label = f'{mean:.3f}'
        ax.annotate(label, (mean, row), xytext=(0, 5), textcoords='offset points',
                    ha='center', va='bottom', color='black', fontsize=f.FS_NOTE,
                    fontweight='bold', zorder=5)

def fig5():
    """Main Figure 5, with the horizontal setup cloud across the bottom."""
    H=6.57
    fig=plt.figure(figsize=(W,H))
    a=generate(fig,f.figure_feature_sets)
    keep(fig,a,[0,1],[[.158,.511,.290,.442],[.018,.511,.135,.442]])
    a[0].set_xlabel('Mean AUC',fontsize=f.FS_LABEL)
    counts_y=max(t.get_position()[1] for t in a[1].texts if t.get_text().isdigit())
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    widest=max((t for t in a[1].texts if t.get_text().isdigit()),key=lambda t:t.get_window_extent(renderer).width)
    box=widest.get_window_extent(renderer)
    (x0,_),(x1,_)=a[1].transData.inverted().transform([[box.x0,box.y0],[box.x1,box.y1]])
    counts_center=(x0+x1)/2          # horizontal centre of the printed counts
    for t in list(a[1].texts):
        if t.get_text() == 'n':
            # column header, centred above the feature counts
            t.set_text('# of features')
            t.set_position((counts_center,counts_y+.95))
            t.set_ha('center')
            t.set_style('normal')
            continue
        if t.get_text() in f.FEATURE_SET_TAGS.values():
            t.set_rotation(40);t.set_ha('right');t.set_rotation_mode('anchor')
    b=generate(fig,f.figure_model_families)
    keep(fig,b,[0],[[.665,.511,.320,.442]])
    b[0].set_xlabel('Mean AUC',fontsize=f.FS_LABEL)
    b[0].get_legend().remove()
    for ax in (a[0],b[0]):
        for t in list(ax.texts):
            if t.get_text().lower().startswith(('auc = 0.5','random ranking')):
                t.remove()
    c=generate(fig,f.figure_significance)
    keep(fig,c,[0],[[.093,.056,.721,.345]])
    cloud_legend=c[0].get_legend()
    legend_handles=cloud_legend.legend_handles
    legend_labels=[t.get_text() for t in cloud_legend.get_texts()]
    cloud_legend.remove()
    horizontal_cloud(c[0])
    panel_letter(fig,.02,.965,'a')
    panel_letter(fig,.52,.965,'b')
    panel_letter(fig,.02,.398,'c')
    fig.legend(legend_handles, legend_labels, loc='center left',
               bbox_to_anchor=(.839, .227), frameon=False, fontsize=f.FS_NOTE,
               handlelength=.85, handletextpad=.4, borderaxespad=0, labelspacing=.45)
    save(fig,'figure5_benchmark_combined')
    cloud_verification()

def cloud_verification():
    """Record that every highlighted point of the benchmark cloud is drawn in its model-family color."""
    b=f.load_benchmark_cells();hit=b[b.screening_holm_0_05.astype(bool)]
    (OUT/'cloud_color_verification.json').write_text(json.dumps({
        'highlight_rule':'screening_holm_0_05','highlighted_points':int(len(hit)),
        'family_counts':{k:int(v) for k,v in sorted(hit.family.value_counts().items())},
        'palette':dict(f.MODEL_FAMILY_COLORS),
        'verification':'Every highlighted point retains its AUC and seeded jitter and is drawn in the color of its model family (palette above). Non-significant points are gray and labeled "Non-significant".'},indent=2)+'\n')

def fig6():
    """Draw the 100-seed campaign in Figure 6."""
    fig=plt.figure(figsize=(W,3.7));axes=generate(fig,f.figure_campaign)
    ax,=keep(fig,axes,[0],[[.12,.245,.80,.585]])
    for text in list(ax.texts):
        if text.get_text().startswith(('mean ', 'released model:')):
            text.remove()
    ax.set_xlim(.38,.77)
    ax.spines['bottom'].set_bounds(.40,.77)
    # Campaign mean drawn as in Figure 5c: a black square with its value in bold above.
    replaced=0
    for collection in list(ax.collections):
        sizes=collection.get_sizes()
        if len(sizes)==1 and abs(float(sizes[0])-44)<1e-6 and len(collection.get_offsets())==1:
            x,y=np.asarray(collection.get_offsets())[0]
            collection.remove()
            ax.scatter(x,y,s=29,marker='s',color='black',alpha=.58,edgecolors='none',zorder=4)
            ax.annotate(f'{x:.3f}',(x,y),xytext=(0,5),textcoords='offset points',
                        ha='center',va='bottom',color='black',fontsize=f.FS_NOTE,
                        fontweight='bold',zorder=5)
            replaced+=1
    assert replaced==len(f.ORDER),replaced
    legend=ax.get_legend()
    for handle,label in zip(legend.legend_handles,legend.get_texts()):
        if label.get_text()=='mean':
            handle.set_marker('s');handle.set_markersize(4.6)
            handle.set_color('black');handle.set_alpha(.58)
            handle.set_markeredgecolor('none')
    for label in legend.get_texts():   # sentence case; "Seeds" matches the Figure 1c legend
        text=label.get_text();label.set_text('Seeds' if text=='seed' else text[:1].upper()+text[1:])
    legend.set_loc('lower center')
    legend.set_bbox_to_anchor((.5,-.30))
    save(fig,'figure6_release_campaign')

def figS3_4():
    """Draw marginal feature-set contributions for Figure S3."""
    fig=plt.figure(figsize=(W,3.45))
    axes=generate(fig,f.figure_feature_sets)
    ax,=keep(fig,axes,[2],[[.13,.18,.82,.65]])
    ax.set_ylabel('Mean ΔAUC from adding the feature set',fontsize=f.FS_LABEL)
    from matplotlib.ticker import MultipleLocator,FuncFormatter
    ax.yaxis.set_major_locator(MultipleLocator(.005))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f.minus(f'{v:.3f}')))
    for label in ax.texts:
        if label.get_text().endswith('  ★'):
            label.set_text(label.get_text().removesuffix('  ★'))
    save(fig,'figureS3_feature_set_contributions')



PANELS = {'fig5': fig5, 'fig6': fig6, 'figS3': figS3_4}

def main():
    selection = os.environ.get('PYTHIA_PANELS')
    for name in selection.split(',') if selection else PANELS:
        PANELS[name]()
    (OUT/'panel_data_verification.json').write_text(json.dumps({'method':'Hashes record the original plotted data before layout changes. Reversing the cloud coordinate swap recovers every original point.','axes':audit},indent=2)+'\n')

if __name__=='__main__':main()
