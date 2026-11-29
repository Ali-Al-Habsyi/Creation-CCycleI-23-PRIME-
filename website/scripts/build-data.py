"""Package the published PRIME evidence for the static research explorer."""
from argparse import ArgumentParser
from pathlib import Path
import json
import shutil
import subprocess


CASES = {
    'ring3': ('Ring', 'Directed cycle with one incoming message per node.'),
    'complete5': ('Complete', 'Complete directed topology with shared link weights.'),
    'sensor6': ('Sensor encoders', 'Ring coupling with convolution, GRU, and attention inputs.'),
    'mixed8': ('Nested aggregation', 'Clustered topology with mixed aggregation and two-layer links.'),
    'bidirectional12': ('Bidirectional', 'Reciprocal connections with gated aggregation and shared weights.'),
    'ring32': ('Shared ring', 'Large directed ring with shared interlink weights.'),
    'tetrahedron': ('Tetrahedron', 'Four connected roles across LEM1, LOOM, LAGIM, and LEM2.'),
}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def export(source, output):
    result = source / 'results'
    summary = read(result / 'benchmark/summary.json')
    verification = read(result / 'benchmark/verification.json')
    checkpoint = read(result / 'checkpoint-audit.json')
    studies = ('ablation', 'assembly', 'growth', 'identification', 'lift', 'local-episodes',
               'observations', 'packing', 'routes', 'sensing', 'switch', 'temporal',
               'tetrahedron', 'uncertainty')
    study_files = {key: 'identification.json' if key == 'identification' else 'summary.json' for key in studies}
    payload = {key: read(result / key / name) for key, name in study_files.items()}
    revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    models = {}
    runs = []
    for row in [*summary['records'], payload['tetrahedron']]:
        case, seed = row['case'], row['seed']
        folder = 'tetrahedron' if case == 'tetrahedron' else 'benchmark'
        detail = read(result / folder / f'runs/{case}-{seed}.json')
        topology = detail['topology']
        name, description = CASES[case]
        models[case] = {'name': name, 'description': description, 'nodes': topology['nodes'],
                        'edges': topology['edges'], 'q': row['contraction_bound']}
        if folder == 'benchmark':
            runs.append({**row, 'history': detail['training']['history'], 'solver': detail['solver']})
    payload['diagnostics'] = {path.stem: read(path) for path in sorted((result / 'diagnostics').glob('*.json'))}
    inventory = read(result / 'source-inventory.json')
    bundle = {
        'revision': revision, 'repository': 'Ali-Al-Habsyi/Creation-CCycleI-2-PRIME',
        'environment': {key: summary[key] for key in ('python', 'numpy', 'torch', 'torch_threads')},
        'benchmark': sorted(runs, key=lambda row: (row['data_nodes'], row['seed'])),
        'models': models, 'verification': verification,
        'audit': {key: value for key, value in checkpoint.items() if key != 'fits'},
        'inventory': {key: value for key, value in inventory.items() if key != 'source_files'},
        'studies': payload,
    }
    assets = output / 'assets'
    (assets / 'figures').mkdir(parents=True, exist_ok=True)
    (output / 'data').mkdir(parents=True, exist_ok=True)
    for image in sorted((source / 'report/figures').glob('*.png')):
        shutil.copyfile(image, assets / 'figures' / image.name)
    shutil.copyfile(source / 'report/Creation-Construction-Cycle-PRIME.pdf', assets / 'prime-report.pdf')
    shutil.copyfile(result / 'benchmark/test-errors.csv', output / 'data/scenario-errors.csv')
    (output / 'data/research.json').write_text(json.dumps(bundle, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('research_checkout', type=Path)
    parser.add_argument('--output', type=Path, default=Path('.'))
    options = parser.parse_args()
    export(options.research_checkout, options.output)
