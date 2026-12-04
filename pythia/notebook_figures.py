"""Render the article figures from the notebooks that use them."""

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / 'figure-build'


def show_figure(filename, *commands, grouped_results=None):
    """Run the publication builders in fresh processes and display their PNG."""
    from IPython.display import Image, display

    FIGURES.mkdir(exist_ok=True)
    env = dict(os.environ, MPLBACKEND='Agg', PYTHIA_NO_PDF='1')
    env.pop('PYTHIA_EMBED_DOCX', None)
    if sys.platform == 'darwin':
        parent_lib = Path(sys.prefix).parent.parent / 'lib'
        if (parent_lib / 'libintl.8.dylib').is_file():
            previous = env.get('DYLD_FALLBACK_LIBRARY_PATH')
            env['DYLD_FALLBACK_LIBRARY_PATH'] = f'{parent_lib}:{previous}' if previous else str(parent_lib)
    for key in ('FIGURE', 'PANEL', 'FIG1', 'DATASET_SIGNAL', 'GA'):
        env[f'PYTHIA_{key}_OUT'] = str(FIGURES)
    if grouped_results is not None:
        env['PYTHIA_GROUPED_RESULTS'] = str(grouped_results)
    for args in commands:
        subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env,
                       check=True, stdout=subprocess.DEVNULL)
    display(Image(filename=str(FIGURES / filename), width=800))
