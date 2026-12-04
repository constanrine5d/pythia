"""Rerun the article's PET docking benchmark from the exact prepared inputs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import time

from pythia.seqsearch import polymer_table

HERE = Path(__file__).resolve().parents[1] / 'data/docking'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_poses(path, heavy_atoms):
    poses = []
    for line in path.read_text().splitlines():
        if line.startswith('MODEL'):
            poses.append({'mode': int(line.split()[1]), 'coords': []})
        elif line.startswith('REMARK VINA RESULT:'):
            poses[-1]['energy'] = float(line.split()[3])
        elif line.startswith(('ATOM', 'HETATM')) and line.split()[-1] not in {'H', 'HD', 'HS'}:
            poses[-1]['coords'].append([float(line[start:start + 8]) for start in (30, 38, 46)])
    if not poses or any(len(pose['coords']) != heavy_atoms or not math.isfinite(pose.get('energy', math.nan)) for pose in poses):
        raise ValueError(f'Incomplete Vina output: {path}')
    return poses


def focused_box(pose, padding):
    axes = list(zip(*pose['coords']))
    center = [sum(axis) / len(axis) for axis in axes]
    size = [2 * (max(abs(value - mean) for value in axis) + padding) for axis, mean in zip(axes, center)]
    return {'center': center, 'size': size}


def search(vina, receptor, folder, stage, box, settings, cfg):
    output = folder / f'{stage}.pdbqt'
    command = [str(vina), '--receptor', str(receptor), '--ligand', str(HERE / 'ligand.pdbqt'),
               '--scoring', cfg['scoring'], '--seed', str(settings['seed']),
               '--exhaustiveness', str(settings['exhaustiveness']), '--num_modes', str(cfg['num_modes']),
               '--energy_range', str(cfg['energy_range_kcal_mol']), '--cpu', str(cfg['cpu_per_search']),
               '--out', str(output)]
    for axis, center, size in zip('xyz', box['center'], box['size']):
        command.extend([f'--center_{axis}', str(center), f'--size_{axis}', str(size)])
    started = time.monotonic()
    with (folder / f'{stage}.log').open('w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True,
                       timeout=cfg['timeout_per_search_seconds'])
    poses = read_poses(output, cfg['ligand']['heavy_atoms'])
    return poses, {'command': command, 'box': box, 'seconds': time.monotonic() - started,
                   'best_energy': min(pose['energy'] for pose in poses), 'sha256': digest(output)}

def prepare_receptors(output, identifiers):
    archive_path = HERE / 'receptors.tar.gz'
    expected = json.loads((HERE / 'protocol.json').read_text())['receptors_sha256']
    if digest(archive_path) != expected:
        raise ValueError('Frozen PET receptor archive checksum mismatch')
    names = {f'receptors/{pid}/{item}' for pid in identifiers
             for item in ('box.json', 'receptor.pdbqt')}
    with tarfile.open(archive_path, 'r:gz') as archive:
        members = {member.name: member for member in archive}
        for name in sorted(names):
            member = members[name]
            content = archive.extractfile(member).read()
            path = output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)


def dock(pid, vina, cfg, output):
    folder = output / 'poses' / pid
    folder.mkdir(parents=True, exist_ok=True)
    receptor_dir = output / 'receptors' / pid
    receptor = receptor_dir / 'receptor.pdbqt'
    box = json.loads((receptor_dir / 'box.json').read_text())
    blind, _ = search(vina, receptor, folder, 'blind', box, cfg['blind'], cfg)
    modes = cfg['focused']['blind_modes']
    if [pose['mode'] for pose in blind[:modes]] != list(range(1, modes + 1)):
        raise ValueError(f'{pid} did not yield all three blind poses')
    scores = []
    for pose in blind[:modes]:
        box = focused_box(pose, cfg['focused']['box_padding_per_side_angstrom'])
        _, result = search(vina, receptor, folder, f"focused_m{pose['mode']}", box, cfg['focused'], cfg)
        scores.append(result['best_energy'])
    return pid, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vina', required=True, help='Path to AutoDock Vina 1.2.7')
    parser.add_argument('--output', type=Path, required=True, help='New directory for docking outputs')
    parser.add_argument('--protein', help='Run one CBM for a smoke test')
    opts = parser.parse_args()
    cfg = json.loads((HERE / 'protocol.json').read_text())
    vina = shutil.which(opts.vina)
    if vina is None:
        parser.error('AutoDock Vina executable not found')
    version = subprocess.check_output([vina, '--version'], text=True)
    if not re.search(r'\bv?' + re.escape(cfg['vina_version']) + r'\b', version):
        parser.error(f"Expected AutoDock Vina {cfg['vina_version']}, got {version.strip()}")
    binary = digest(Path(vina))
    if binary != cfg['vina_sha256']:
        print('This build differs from the frozen Linux executable. Scores may differ.')
    if digest(HERE / 'ligand.pdbqt') != cfg['ligand_sha256']:
        raise ValueError('Frozen PET ligand checksum mismatch')
    with (HERE / 'vina_scores.csv').open(newline='') as stream:
        saved = {row['protein_id']: row for row in csv.DictReader(stream)}
    labels = polymer_table('pet').set_index('protein_id').label
    if opts.protein and opts.protein not in saved:
        parser.error(f'Unknown CBM: {opts.protein}')
    identifiers = [opts.protein] if opts.protein else sorted(saved)
    opts.output.mkdir(parents=True, exist_ok=False)
    prepare_receptors(opts.output, identifiers)
    with ThreadPoolExecutor(max_workers=cfg['concurrent_receptors']) as pool:
        results = pool.map(lambda pid: dock(pid, vina, cfg, opts.output), identifiers)
        with (opts.output / 'scores.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(('protein_id', 'label', 'aff_m1', 'aff_m2', 'aff_m3', 'aff_best'))
            matches = 0
            for pid, scores in results:
                writer.writerow((pid, int(labels.loc[pid]), *scores, min(scores)))
                matches += scores == [float(saved[pid][f'aff_m{i}']) for i in range(1, 4)]
                print(f'{pid}: {min(scores):.3f} kcal/mol', flush=True)
    print(f'{matches}/{len(identifiers)} score triples match the saved run.')


if __name__ == '__main__':
    main()
