"""Fetch the pinned inputs needed by reanalyse_proximity.py.

From the manuscript or released reanalysis directory:
  python -m pip install numpy scipy matplotlib pyyaml pillow
  python analysis/prepare_reanalysis.py
  python analysis/reanalyse_proximity.py

The supplied provenance JSON fixes source revisions and input hashes.
Existing matching files are reused; a mismatched local file raises an error.
"""
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def fetch(url, target, expected=None):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        temporary = target.with_suffix(target.suffix + '.download')
        try:
            with urllib.request.urlopen(url, timeout=120) as response, temporary.open('wb') as stream:
                for block in iter(lambda: response.read(1024 * 1024), b''):
                    stream.write(block)
            if expected and digest(temporary) != expected and target.suffix in {'.py', '.yaml', '.launch'}:
                # The recorded source hashes came from a Windows CRLF checkout.
                # Restore that exact representation only when its hash matches.
                crlf = temporary.read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
                if hashlib.sha256(crlf).hexdigest() == expected:
                    temporary.write_bytes(crlf)
            if expected and digest(temporary) != expected:
                raise ValueError('Downloaded input checksum mismatch: ' + str(target))
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    if expected and digest(target) != expected:
        raise ValueError('Existing input checksum mismatch: ' + str(target))


def main():
    p = json.loads((ROOT / 'analysis/outputs/proximity_flange_provenance.json').read_text(encoding='utf-8'))
    vision_url = 'https://raw.githubusercontent.com/bylsxy/elfin-citrus-harvest-vision/' + p['vision_commit'] + '/'
    sources = {
        'src/elfin_vision/__init__.py': None,
        'src/elfin_vision/approach_direction.py': p['vision_planner_sha256'],
        'src/elfin_vision/nbv_evaluation.py': p['vision_map_sha256'],
        'config/approach_direction.yaml': p['vision_config_sha256'],
        'config/harvest.yaml': p['vision_harvest_config_sha256'],
        'launch/citrus_system.launch': p['vision_launch_sha256'],
    }
    for name, expected in sources.items():
        fetch(vision_url + name, ROOT / 'analysis/vision_source' / name, expected)
    data_url = 'https://raw.githubusercontent.com/bylsxy/citrus-approach-direction/' + p['data_commit'] + '/'
    for name, item in p['calibration_and_archives'].items():
        fetch(data_url + p['source_archive_directory'] + item['original_archive_name'],
              ROOT / 'analysis/inputs' / (name + '.zip'), item['archive_sha256'])
    fetch(data_url + 'data/elfin_citrus_data/paper_results/probe_trials.csv',
          ROOT / 'analysis/inputs/probe_trials.csv', p['recorded_formal_entry_geometry']['sha256'])
    print('Verified pinned source files, 11 capture archives and formal probe CSV.')


if __name__ == '__main__':
    main()
