"""Replay the fixed vision ablation with recovered base-frame flange poses.

Prepare pinned inputs with: python analysis/prepare_reanalysis.py
Then run: python analysis/reanalyse_proximity.py
See the preparation script for Python dependencies. It fetches the eleven
original capture archives and matching fixed source files. This analysis
uses each archive's own hand-eye calibration and the recorded probe offset.
"""
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation
import matplotlib.tri as mtri
from matplotlib.lines import Line2D
import yaml

ROOT = Path(__file__).resolve().parents[1]
VISION = ROOT / 'analysis/vision_source'
sys.path.insert(0, str(VISION / 'src'))
from elfin_vision.approach_direction import discover_fruit_targets, plan_approach_direction
from elfin_vision.nbv_evaluation import SemanticVoxelMap, load_batch, project_view_to_world

DATA_COMMIT = '2a6c7b488fbcbd0228827c9281e1c5a88425b79d'
VISION_COMMIT = 'd0d56f942944b194f4bbf063a268e2d055c16542'
ARCHIVE_ROOT = 'data/elfin_citrus_data/pre_formal_probe_backup_20260811-221535/nbv_batches/'
WEIGHTS = (0., .2, .4, .6, .8)
INPUT = ROOT / 'analysis/inputs'
OUT = ROOT / 'analysis/outputs'
FIG = ROOT / 'figure_factory/outputs'
OPTICAL_QUAT = [-.5, .5, -.5, .5]  # launch/citrus_system.launch:162,200; zero translation
ARCHIVE_NAMES = {
    1: '20260805-033606', 2: '20260805-033752', 3: '20260805-133629',
    4: '20260805-140032', 5: '20260805-140738', 6: '20260806-005830',
    7: '20260806-012100', 8: '20260806-021957', 9: '20260806-025408',
    10: '20260806-034330', 11: '20260806-091310',
}
FIELDS = ('batch', 'weight', 'safe', 'sample_index', 'patch_index', 'eligible',
          'patch_count', 'target_radius_m', 'flange_x', 'flange_y', 'flange_z',
          'center_x', 'center_y', 'center_z', 'direction_x', 'direction_y',
          'direction_z', 'entry_x', 'entry_y', 'entry_z', 'entry_dist_m',
          'screen_dist_m', 'local_transmission', 'transmission', 'local_score',
          'patch_utility', 'unknown_fraction', 'selected_in_eligible_patch')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def transform(translation, quaternion):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
    result[:3, 3] = translation
    return result


def plot_tradeoff(rows, summary):
    good = [r for r in rows if r['safe']]
    labels = sorted({r['batch'] for r in good})
    pairs = {tag: {r['weight']: r for r in good if r['batch'] == tag} for tag in labels}
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.35), constrained_layout=True)
    ax = axes[0]
    for n, tag in enumerate(labels):
        a, b = pairs[tag][0.], pairs[tag][.6]
        ax.plot([n, n], [a['entry_dist_m'], b['entry_dist_m']], c='#a8aeb6', lw=1.3, zorder=1)
        ax.scatter([n], [a['entry_dist_m']], c='#28527a', s=34, zorder=2)
        ax.scatter([n], [b['entry_dist_m']], c='#cf5c38', s=34, zorder=2)
    ax.scatter([], [], c='#28527a', label='w = 0')
    ax.scatter([], [], c='#cf5c38', label='w = 0.6')
    ax.set_xticks(range(len(labels)), ['S%d' % int(t[1:]) for t in labels])
    ax.set_xlabel('Recorded capture')
    ax.set_ylabel('Flange-to-entry Euclidean distance (m)')
    ax.set_title('(a) Paired directions')
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis='y', alpha=.18)
    bx = axes[1]
    for tag in labels:
        samples = pairs[tag]
        bx.plot(WEIGHTS, [samples[w]['entry_dist_m'] for w in WEIGHTS], color='#a6b3c0', alpha=.72, lw=.85)
    means = [np.mean([pairs[t][w]['entry_dist_m'] for t in labels]) for w in WEIGHTS]
    bx.plot(WEIGHTS, means, marker='o', color='#214c75', lw=2, label='Mean distance')
    bx.set_xlabel('Proximity weight w')
    bx.set_ylabel('Flange-to-entry distance (m)', color='#214c75')
    bx.set_xticks(WEIGHTS)
    cx = bx.twinx()
    transmission = [np.mean([pairs[t][w]['local_transmission'] for t in labels]) for w in WEIGHTS]
    cx.plot(WEIGHTS, transmission, marker='s', ls='--', color='#cb623e', label='Mean local transmission')
    cx.set_ylabel('Local transmission', color='#cb623e')
    bx.set_title('(b) Distance and optical trade-off')
    bx.grid(axis='y', alpha=.18)
    lines = bx.get_lines()[-1:] + cx.get_lines()
    bx.legend(lines, [line.get_label() for line in lines], loc='best', frameon=False, fontsize=8)
    for extension in ('png', 'pdf'):
        fig.savefig(FIG / ('fig_proximity_reanalysis.' + extension), dpi=260)
    plt.close(fig)


def plot_patch(result0, result6):
    arrays = result0['_arrays']
    dirs = arrays['directions']
    az = np.degrees(np.arctan2(dirs[:, 1], dirs[:, 0]))
    el = np.degrees(np.arcsin(np.clip(dirs[:, 2], -1, 1)))
    tri = mtri.Triangulation(az, el)
    spans = np.ptp(az[tri.triangles], axis=1)
    tri.set_mask(spans > 40)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)
    for ax, field, name, cmap in zip(axes, ('local_light', 'local_score'),
                                     ('Local transmission', 'Local score'), ('YlOrBr', 'viridis')):
        sc = ax.scatter(az, el, c=arrays[field], cmap=cmap, s=9, edgecolors='none', rasterized=True)
        chosen = np.asarray(arrays['eligible'], bool)
        ax.tricontour(tri, chosen.astype(float), levels=[.5], colors=['#df384a'],
                      linewidths=1.15)
        for result, label, marker, color in [(result0, 'M1, w = 0', 'o', '#0b3255'),
                                              (result6, 'M2, w = 0.6', '*', '#e3393f')]:
            idx = result['best']['sample_index']
            ax.scatter([az[idx]], [el[idx]], c=color, marker=marker, s=125,
                       edgecolors='white', linewidths=.9, zorder=5, label=label)
        flange = np.asarray(result0['flange_direction'])
        fax, fel = np.degrees(np.arctan2(flange[1], flange[0])), np.degrees(np.arcsin(flange[2]))
        ax.scatter([fax], [fel], marker='X', c='#252525', s=85, edgecolors='white',
                   linewidths=.8, label='Current flange direction', zorder=5)
        ax.set(xlim=(-185, 185), ylim=(-95, 95), xlabel='Azimuth (deg)',
               ylabel='Elevation (deg)', title=name)
        ax.grid(alpha=.13)
        fig.colorbar(sc, ax=ax, shrink=.75, pad=.012)
    handles, labels = axes[1].get_legend_handles_labels()
    handles.insert(0, Line2D([], [], color='#df384a', lw=1.15))
    labels.insert(0, 'Eligible bright-patch boundary')
    axes[1].legend(handles, labels, fontsize=7.5, frameon=True, loc='lower right')
    fig.suptitle('Scene S5: ten-view map; sampled outward directions')
    for extension in ('png', 'pdf'):
        fig.savefig(FIG / ('fig_patch_selection_reanalysis.' + extension), dpi=260)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    config_path = VISION / 'config/approach_direction.yaml'
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    rec, plan = config['reconstruction'], config['planning']
    inputs, rows = {}, []
    fig3_results = {}
    for number, basename in ARCHIVE_NAMES.items():
        tag = 'g%04d' % number
        archive = INPUT / (tag + '.zip')
        if not archive.exists():
            raise FileNotFoundError(
                'Missing %s; run analysis/prepare_reanalysis.py first' % archive)
        with zipfile.ZipFile(archive) as z:
            meta = json.loads(z.read('session_metadata.json'))
            manifest = json.loads(z.read('manifest.json'))
            raw_cal = z.read('calibration/camera_to_robot.yaml')
            cal = yaml.safe_load(raw_cal)
            assert meta['pose_child_frame'] == 'camera_color_optical_frame'
            assert meta['pose_parent_frame'] == 'elfin_base_link'
            assert cal['parent_frame'] == 'elfin_end_link' and cal['child_frame'] == 'camera_link'
            assert manifest['view_count'] == 10
            recorded = {v['calibration']['sha256'] for v in manifest['views']}
            assert recorded == {hashlib.sha256(raw_cal).hexdigest()}, (tag, recorded)
        mount = transform(cal['translation_m'], cal['quaternion_xyzw'])
        optical = transform([0, 0, 0], OPTICAL_QUAT)
        batch = load_batch(str(archive), verify_checksums=False, strict_integrity=False)
        voxel_map = SemanticVoxelMap(resolution=float(rec['resolution_m']), max_voxels=int(rec['maximum_voxels']))
        last = None
        for view in batch['views']:
            geometry = project_view_to_world(view, voxel_size=voxel_map.resolution,
                stride=int(rec['sample_stride']), max_points=int(rec['maximum_points_per_view']),
                max_range_m=float(rec['maximum_range_m']))
            voxel_map.insert_geometry(geometry, include_semantics=True, raycast=True,
                                      max_rays=600, max_ray_voxels=320)
            last = np.asarray(view['pose_matrix'], float)
        flange_matrix = last @ np.linalg.inv(mount @ optical)
        flange = flange_matrix[:3, 3]
        assert np.allclose(flange_matrix @ mount @ optical, last, atol=1e-10)
        targets = discover_fruit_targets(voxel_map, fruit_ids=(1,),
            link_radius=float(plan['target_cluster_link_m']),
            minimum_radius=float(plan['fruit_radius_min_m']),
            maximum_radius=float(plan['fruit_radius_max_m']),
            minimum_voxels=int(plan['minimum_target_voxels']))
        inputs[tag] = {'archive': str(archive.relative_to(ROOT)), 'original_archive_name':
            'semantic_nbv_batch_%s_%s.zip' % (basename, tag),
            'archive_sha256': sha256(archive), 'calibration_sha256': hashlib.sha256(raw_cal).hexdigest(),
            'calibration_date': cal['calibration_date'], 'camera_serial': cal['camera_serial'],
            'pose_child_frame': meta['pose_child_frame'], 'last_camera_xyz': last[:3, 3].tolist(),
            'recovered_flange_xyz': flange.tolist(), 'target_count': len(targets)}
        if not targets:
            for w in WEIGHTS:
                rows.append({'batch': tag, 'weight': w, 'safe': False})
            continue
        center = np.asarray(targets[0]['center'])
        for w in WEIGHTS:
            cfg = copy.deepcopy(config)
            cfg['planning']['robot_proximity_weight'] = w
            result = plan_approach_direction(voxel_map, center, fruit_ids=(1,),
                                             config=cfg['planning'], robot_position=flange)
            best = result['best']
            direction = np.asarray(best['outward_direction'])
            radius = float(result['target_radius_m'])
            entry = center + (radius + .350) * direction
            eligible = result['_arrays']['eligible']
            row = dict(batch=tag, weight=w, safe=bool(result['safe']),
                sample_index=best['sample_index'], patch_index=best['patch_index'],
                eligible=result['eligible_direction_count'], patch_count=result['patch_count'],
                target_radius_m=radius, flange_x=flange[0], flange_y=flange[1], flange_z=flange[2],
                center_x=center[0], center_y=center[1], center_z=center[2],
                direction_x=direction[0], direction_y=direction[1], direction_z=direction[2],
                entry_x=entry[0], entry_y=entry[1], entry_z=entry[2],
                entry_dist_m=np.linalg.norm(entry-flange),
                screen_dist_m=np.linalg.norm(center + 1.60*direction-flange),
                local_transmission=best['local_light'], transmission=best['light_transmission'],
                local_score=best['utility'], patch_utility=best.get('patch_utility'),
                unknown_fraction=best['unknown_fraction'],
                selected_in_eligible_patch=bool(result['safe'] and eligible[best['sample_index']]))
            rows.append(row)
            if tag == 'g0005' and w in (0., .6):
                fig3_results[w] = result
        print(tag, 'target', len(targets), 'safe', rows[-1]['safe'], flush=True)
    with (OUT / 'proximity_flange_reanalysis.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    valid = sorted({r['batch'] for r in rows if r['safe']})
    paired = {tag: {r['weight']: r for r in rows if r['batch'] == tag} for tag in valid}
    assert all(len(paired[tag]) == 5 and all(paired[tag][w]['safe'] for w in WEIGHTS) for tag in valid)
    base = np.asarray([paired[t][0.]['entry_dist_m'] for t in valid])
    changed = np.asarray([paired[t][.6]['entry_dist_m'] for t in valid])
    diffs = changed-base
    trans0 = np.asarray([paired[t][0.]['local_transmission'] for t in valid])
    trans6 = np.asarray([paired[t][.6]['local_transmission'] for t in valid])
    summary = {'scene_count': len(inputs), 'safe_scene_count': len(valid), 'safe_scenes': valid,
        'target_scene_count': sum(item['target_count'] > 0 for item in inputs.values()),
        'target_extraction_failures': [tag for tag, item in inputs.items() if not item['target_count']],
        'missing_archives': [], 'baseline_mean_entry_distance_m': float(base.mean()),
        'weight_06_mean_entry_distance_m': float(changed.mean()),
        'mean_scene_relative_reduction_pct': float(np.mean((base-changed)/base)*100),
        'ratio_of_means_reduction_pct': float((1-changed.mean()/base.mean())*100),
        'scenes_distance_increased': [t for t, diff in zip(valid, diffs) if diff > 1e-9],
        'scenes_local_transmission_decreased': [t for t, a, b in zip(valid, trans0, trans6) if b < a-1e-9],
        'selected_all_in_eligible_patch': all(r['selected_in_eligible_patch'] for r in rows if r['safe']),
        'local_transmission_mean_w0': float(trans0.mean()),
        'local_transmission_mean_w06': float(trans6.mean()),
        'per_scene': {t: {'w0_entry_m': float(paired[t][0.]['entry_dist_m']),
            'w06_entry_m': float(paired[t][.6]['entry_dist_m']),
            'w0_sample': int(paired[t][0.]['sample_index']),
            'w06_sample': int(paired[t][.6]['sample_index'])} for t in valid}}
    provenance = {'vision_commit': VISION_COMMIT, 'data_commit': DATA_COMMIT,
        'source_archive_directory': ARCHIVE_ROOT, 'vision_config_sha256': sha256(config_path),
        'vision_planner_sha256': sha256(VISION / 'src/elfin_vision/approach_direction.py'),
        'vision_map_sha256': sha256(VISION / 'src/elfin_vision/nbv_evaluation.py'),
        'vision_launch_sha256': sha256(VISION / 'launch/citrus_system.launch'),
        'vision_harvest_config_sha256': sha256(VISION / 'config/harvest.yaml'),
        'historical_geometry_source': 'Recorded formal probe entry poses support the +0.350m offset. Current harvest.yaml defaults to a 0.200m stroke and cannot stand in for the recorded runtime profile.',
        'transform': 'T_base_flange = T_base_color_optical @ inverse(T_flange_camera_link @ T_camera_link_color_optical)',
        'optical_mount_translation_m': [0,0,0], 'optical_mount_quaternion_xyzw': OPTICAL_QUAT,
        'geometry': 'fruit_surface=center+target_radius*outward; flange_entry=fruit_surface+0.350*outward; flange_final=fruit_surface+0.200*outward; insertion=0.150m; selection_score_reference=center+1.60*outward',
        'source_selection': 'Same fixed-commit map fusion, target discovery and plan_approach_direction; pass config=cfg[planning] (the archived script passed nested cfg, which the planner ignored), and recover the true flange before selection. No change to the planner scoring function.',
        'offline_base_prior': 'P_k=1: preferred_outward is not supplied in the archived offline interface.',
        'archived_nested_config_replay': {
            'observed_with_unmodified_old_argument': 'Ten safe scenes; every one of five weights selected the same index per scene because the planner ignored nested planning keys.',
            'safe_scene_count': 10, 'w0_mean_flange_entry_distance_m': 0.3928662169459889,
            'w06_mean_flange_entry_distance_m': 0.3928662169459889,
            'mean_scene_reduction_pct': 0.0,
            'scope': 'Offline historical script only. The dashboard flattens planning settings and passes per-method weights to the live probe planner.'
        },
        'calibration_and_archives': inputs}
    probe_file = INPUT / 'probe_trials.csv'
    if probe_file.exists():
        with probe_file.open(newline='', encoding='utf-8') as f:
            formal = [r for r in csv.DictReader(f) if r['record_status'] == 'active'
                      and 1 <= int(r['layout_index']) <= 8 and r['entry_pose_x']]
        offsets, transverse = [], []
        for trial in formal:
            fruit = np.array([float(trial['target_center_' + axis]) for axis in 'xyz'])
            direction = np.array([float(trial['selected_outward_' + axis]) for axis in 'xyz'])
            entry = np.array([float(trial['entry_pose_' + axis]) for axis in 'xyz'])
            delta = entry - fruit
            offsets.append(float(np.dot(delta, direction) - float(trial['target_radius_m'])))
            transverse.append(float(np.linalg.norm(delta - np.dot(delta, direction) * direction)))
        provenance['recorded_formal_entry_geometry'] = {
            'file': str(probe_file.relative_to(ROOT)).replace('\\', '/'),
            'sha256': sha256(probe_file), 'rows': len(formal),
            'standoff_plus_stroke_m_min': min(offsets), 'standoff_plus_stroke_m_max': max(offsets),
            'transverse_residual_m_max': max(transverse)}
    for name, data in [('proximity_flange_summary.json', summary),
                       ('proximity_flange_provenance.json', provenance)]:
        (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    if len(valid) == 10:
        plot_tradeoff(rows, summary)
    if len(fig3_results) == 2:
        plot_patch(fig3_results[0.], fig3_results[.6])
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
