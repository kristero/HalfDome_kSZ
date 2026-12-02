"""Build a new fullsnap_production_v2 config from a base config plus overrides, validate it with the runner's own
code and report which identities change.

Usage:
  python -B tools/configure.py [--base CONFIG] [--set KEY.PATH=VALUE ...] [--overlay OVERLAY.json ...]
                               (--out NEW.json | --dry-run) [--report REPORT.json] [--force]
                               [--allow-same-output-root]

  --base      default: runner/fullsnap_production_v2/config.json of this package.
  --set       dotted key path = JSON value; a value that is not valid JSON is taken as a string
              (--set stacking.weights=mass_flat_hist, --set log_mass_min=12.0, --set 'scatter_covariance.shells=[0.1, 1.0]').
              Keys that contain dots (gas_grid.presets."1000.0") are matched against the existing keys.
  --overlay   a JSON object merged into the base (objects merge key by key, lists and scalars replace).
              Overlays are applied first, then every --set in the given order.
  --out       where to write the new config. Refused inside the runner directory (keep the runner copy byte-identical;
              every stage takes --config) and refused if it exists unless --force.

Rules:
  * Unknown keys are refused. A key path must exist in the base config, be one of the documented code-default keys
    (scatter_covariance.noise_cross_term, min_haloes_per_dimension, psd_floor_relative) or lie in a free map
    (gas_grid.presets, pilot_redshifts, snapshot_input_notes, _parameter_help). A JSON type change is refused unless
    the key allows it (scatter_covariance.shells: string or [x_low, x_high]; max_excluded_fraction: null or number).
  * Validation, in this order: the runner's pipeline.load_config (which also checks every frozen cut is a storage
    edge), postrules.stacking_options, postrules.covariance_options, gas_grid.preset for every preset, then pre-checks
    of rules that the runner applies only in a later stage (named in each message).
  * Report: every changed key with its level (tools/choices_catalog.py), whether the extraction identity, the gas-grid
    identity, the fitting-input basis, the prepare stage or the fit stage change, the config-part fingerprints and what
    has to be rerun. If the extraction identity changes and output_root is unchanged the tool stops (exit 2), because
    pipeline.catalogue refuses an output directory that belongs to another identity; pass a new output_root (or
    --allow-same-output-root to write the config anyway).

Exit codes: 0 written / dry run OK, 1 refused (unknown key, type, validation), 2 fresh output_root required.
Local use: 2 threads are enough; the runner modules are imported with bytecode writing off.
"""
import argparse
import copy
import json
import os
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
sys.path.insert(0, str(Path(__file__).resolve().parent))
import choices_catalog as K  # noqa: E402


class Refused(Exception):
    pass


# ---------------------------------------------------------------------------------------------- applying overrides
def parse_path(cfg, dotted):
    """Dotted path -> key tuple. Keys that contain dots ('1000.0') are matched against the existing keys (longest
    first); a new sub-key of a free map takes the rest of the path as one key."""
    segs = dotted.split('.')
    parts, node, i = [], cfg, 0
    while i < len(segs):
        if not isinstance(node, dict):
            raise Refused(f"unknown key '{dotted}': '{'.'.join(parts)}' is not an object")
        match = next((j for j in range(len(segs), i, -1) if '.'.join(segs[i:j]) in node), None)
        if match is None:
            if '.'.join(parts) in K.OPEN_MAPS:
                return tuple(parts + ['.'.join(segs[i:])])
            return tuple(parts + segs[i:])              # unknown or code-default key: set_value decides
        key = '.'.join(segs[i:match])
        parts.append(key)
        node = node[key]
        i = match
    return tuple(parts)


def dotted(parts):
    return '.'.join(parts)


def allowed_new(parts):
    if dotted(parts) in K.CODE_DEFAULT_KEYS:
        return True
    return len(parts) > 1 and K.is_open_map(dotted(parts[:-1]))


def set_value(cfg, parts, value, log):
    """Set one key. An object given for an existing object key is merged key by key (unknown sub-keys refused); a
    free map given as a whole is replaced; lists and scalars replace and must keep their JSON type."""
    path = dotted(parts)
    node = cfg
    for p in parts[:-1]:
        if not isinstance(node, dict) or p not in node:
            raise Refused(f"unknown key '{path}'")
        node = node[p]
    last = parts[-1]
    if not isinstance(node, dict):
        raise Refused(f"unknown key '{path}': parent is not an object")
    if last not in node:
        if not allowed_new(parts):
            raise Refused(f"unknown key '{path}' (not in the base config, not a documented code-default key, "
                          f"not inside {list(K.OPEN_MAPS)}); see CHOICES.md and tools/show_choices.py")
        node[last] = copy.deepcopy(value)
        log.append(parts)
        return
    old = node[last]
    if path in K.OPEN_MAPS:
        if not isinstance(value, dict):
            raise Refused(f"'{path}' is an object (a free map); got {K.json_kind(value)}")
        node[last] = copy.deepcopy(value)
        log.append(parts)
        return
    if isinstance(old, dict) and isinstance(value, dict):
        for k, v in value.items():
            set_value(cfg, parts + (k,), v, log)
        return
    ko, kn = K.json_kind(old), K.json_kind(value)
    allowed = K.POLYMORPHIC.get(path)
    if allowed:
        if kn not in allowed:
            raise Refused(f"'{path}' must be one of {allowed}, got {kn}")
    elif ko != kn:
        raise Refused(f"'{path}' is {ko} in the base config, got {kn} ({json.dumps(value)[:80]})")
    node[last] = copy.deepcopy(value)
    log.append(parts)


def parse_set(text):
    if '=' not in text:
        raise Refused(f"--set needs KEY.PATH=VALUE, got '{text}'")
    key, raw = text.split('=', 1)
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = raw
    return key.strip(), value


# ---------------------------------------------------------------------------------------------- validation
def runner_modules():
    sys.path.insert(0, str(K.RUNNER))
    import pipeline  # noqa: E402
    import postrules  # noqa: E402
    import truncation  # noqa: E402
    import gas_grid  # noqa: E402
    return pipeline, postrules, truncation, gas_grid


def is_increasing(values):
    return isinstance(values, list) and len(values) >= 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                                                for v in values) and \
        all(b > a for a, b in zip(values[:-1], values[1:]))


def validate(cfg):
    """Runner validation first (refusals are the runner's own messages), then pre-checks of later-stage rules."""
    pipeline, postrules, truncation, gas_grid = runner_modules()
    errors = []
    with tempfile.TemporaryDirectory(prefix='configure_') as tmp:
        path = Path(tmp)/'config.json'
        path.write_text(json.dumps(cfg, indent=2) + '\n')
        try:
            pipeline.load_config(path)
        except Exception as exc:                        # noqa: BLE001
            errors.append(f'pipeline.load_config: {exc}')
    for name in ('stacking_options', 'covariance_options'):
        try:
            getattr(postrules, name)(cfg)
        except Exception as exc:                        # noqa: BLE001
            errors.append(f'postrules.{name}: {exc}')
    for box in (cfg.get('gas_grid') or {}).get('presets', {}):
        try:
            gas_grid.preset(cfg['gas_grid'], float(box))
        except Exception as exc:                        # noqa: BLE001
            errors.append(f'gas_grid.preset (box {box}): {exc}')
    # Pre-checks of rules applied only by later stages (these would otherwise fail on the cluster hours later).
    se, fe, he = cfg.get('storage_edges'), cfg.get('fit_edges'), cfg.get('hsml_edges')
    if not is_increasing(se) or se[0] != 0:
        errors.append('storage_edges: strictly increasing numbers starting at 0 (pipeline.accumulate shell index)')
    if not is_increasing(fe) or fe[0] != 0:
        errors.append('fit_edges: strictly increasing numbers starting at 0')
    elif is_increasing(se) and not set(fe) <= set(se):
        errors.append('fit_edges must be a subset of storage_edges (physics.rebin_density, prepare and analyse)')
    if not is_increasing(he) or he[0] <= 0:
        errors.append('hsml_edges: strictly increasing positive numbers (pipeline.accumulate refuses overflow)')
    mb = cfg.get('mass_binning', {})
    steps = mb.get('merge_steps_dex', [])
    if not steps or any(not isinstance(w, (int, float)) or w <= 0 or abs(w/postrules.STEP - round(w/postrules.STEP)) > 1e-9
                        for w in steps):
        errors.append(f'mass_binning.merge_steps_dex: positive multiples of {postrules.STEP} dex '
                      '(prepare_inputs.rule_products)')
    elif list(steps) != sorted(steps):
        errors.append('mass_binning.merge_steps_dex: ascending order (postrules.adaptive_bins takes the first width that '
                      'passes and falls back to the last one)')
    if not set(mb.get('criterion_bands', [])) <= set(postrules.BANDS) or not mb.get('criterion_bands'):
        errors.append(f'mass_binning.criterion_bands: non-empty subset of {list(postrules.BANDS)} (postrules.passes)')
    t = mb.get('target_relative_error')
    if not isinstance(t, (int, float)) or not t > 0:
        errors.append('mass_binning.target_relative_error must be > 0')
    if mb.get('criterion_cut') != 'global_fixed':
        errors.append("mass_binning.criterion_cut: only 'global_fixed' is implemented (prepare_inputs.rule_products)")
    ie = cfg.get('inner_edge_rule', {})
    if not (isinstance(ie.get('max_empty_fraction'), (int, float)) and 0 <= ie['max_empty_fraction'] <= 1):
        errors.append('inner_edge_rule.max_empty_fraction must be in [0, 1]')
    if not (isinstance(ie.get('empty_below_particles'), (int, float)) and ie['empty_below_particles'] > 0):
        errors.append('inner_edge_rule.empty_below_particles must be > 0')
    if not (isinstance(ie.get('kmin'), int) and not isinstance(ie.get('kmin'), bool) and ie['kmin'] >= 0):
        errors.append('inner_edge_rule.kmin must be an integer >= 0')
    grids = ((cfg.get('stacking') or {}).get('products') or {}).get('grids', ['fit', 'storage'])
    if not set(grids) <= {'fit', 'storage'}:
        errors.append("stacking.products.grids: subset of ['fit', 'storage'] (prepare_inputs.stack_products)")
    snaps = cfg.get('snapshots', [])
    if not isinstance(snaps, list) or not snaps or not all(isinstance(s, int) and not isinstance(s, bool) for s in snaps):
        errors.append('snapshots: a non-empty list of integers')
    elif len(snaps) > 20:
        errors.append('snapshots: run_campaign.py refuses more than 20 snapshots per campaign')
    if cfg.get('active_truncation_scheme') not in truncation.FIXED + truncation.RECOMPUTED:
        errors.append(f'active_truncation_scheme: one of {list(truncation.FIXED + truncation.RECOMPUTED)} '
                      '(postprocess.analyse)')
    for key in ('pressure_fit_extent', 'electron_fit_extent'):
        v = cfg.get(key)
        ok = v in ('cut', 'B32')
        if not ok and isinstance(v, str) and v.endswith('R'):
            try:
                ok = float(v[:-1]) > 0
            except ValueError:
                ok = False
        if not ok:
            errors.append(f"{key}: 'cut', 'B32' or '<x>R' with x > 0 (postprocess.fit_bin)")
    if not (isinstance(cfg.get('minimum_validation_haloes'), int) and cfg['minimum_validation_haloes'] >= 1):
        errors.append('minimum_validation_haloes must be an integer >= 1')
    rf = cfg.get('resolution_fraction')
    if not (isinstance(rf, (int, float)) and 0 < rf <= 1):
        errors.append('resolution_fraction must lie in (0, 1] (postprocess.trusted_mask)')
    if cfg.get('objective') not in ('scatter', 'radial', 'volume'):
        errors.append("objective: 'scatter', 'radial' or 'volume' (physics.fit_profile)")
    if not str(cfg.get('scratch_root', '')).startswith(pipeline.SCRATCH_PREFIXES):
        errors.append(f'scratch_root must start with one of {pipeline.SCRATCH_PREFIXES} (pipeline.extract_file)')
    return errors


# ---------------------------------------------------------------------------------------------- report
def changed_paths(old, new, prefix=()):
    """Key tuples whose value differs (objects compared key by key; free maps, lists and scalars as a whole)."""
    out = []
    if isinstance(old, dict) and isinstance(new, dict) and not (prefix and dotted(prefix) in K.OPEN_MAPS):
        for k in list(old) + [k for k in new if k not in old]:
            if k not in old or k not in new:
                out.append(prefix + (k,))
            else:
                out += changed_paths(old[k], new[k], prefix + (k,))
    elif old != new:
        out.append(prefix)
    return out


def actions(levels, output_root_changed):
    a = []
    if K.EXTRACTION in levels:
        a.append('NEW EXTRACTION IDENTITY: run every stage again from catalogue on (particle pass), in a fresh '
                 'output_root: pipeline.catalogue refuses a directory whose catalogue.json has another identity.'
                 + ('' if output_root_changed else ' output_root is UNCHANGED.'))
    if K.GRID in levels:
        a.append('NEW GAS-GRID IDENTITY: the grid and grid_merge stages run again. gas_grid.py refuses old grid '
                 'checkpoints of another identity: use a fresh output_root, or move grid_files/, gas_grid.hdf5 and '
                 'gas_grid_verification.json of each 00SS directory aside (the halo products stay valid).')
    if K.BASIS in levels and K.EXTRACTION not in levels:
        a.append('BASIS CHANGE: prepare reuses an existing fitting_inputs.hdf5 after checking only the raw, catalogue '
                 'and prepare-code hashes, so this change is NOT detected. Move 00SS/fitting_inputs.hdf5 aside (or '
                 'work in a copy of the output directory), then rerun prepare and the fits. No particle reread.')
    if K.PREPARE in levels and not ({K.EXTRACTION, K.BASIS} & levels):
        a.append('PREPARE CHANGE: rerun `pipeline.py --stage prepare` (or the fast prepare_parallel). It rewrites '
                 'radius_comparison.json, stack_statistics.hdf5 and the weights/ and views/ groups of '
                 'fitting_inputs.hdf5 in place (its sha256 changes). Keep the baseline by working on a copy of the '
                 'output directory, or use the fast stack_statistics tool (stack products only, into a NEW file).')
    if K.ANALYSE in levels and not ({K.EXTRACTION, K.BASIS, K.PREPARE} & levels):
        a.append('FIT CHANGE: rerun `run_campaign.py --fit-only` (pipeline.py --stage analyse); prepared data are '
                 'reused, profiles_for_painting_<scheme>.json are rewritten.')
    elif {K.EXTRACTION, K.BASIS, K.PREPARE} & levels:
        a.append('Then rerun the fits (`run_campaign.py --fit-only`) if fitted profiles are needed.')
    if levels and levels <= {K.OPERATIONAL, K.DOC}:
        a.append('No product value changes (operational or documentation keys only).')
    if K.OPERATIONAL in levels and output_root_changed and K.EXTRACTION not in levels:
        a.append('output_root changed: the stages write a new tree there (everything runs again in it).')
    return a


def report(base, new, changed):
    """changed: key tuples. Levels come from the catalogue; the config-part fingerprints (code-derived key lists)
    are computed independently and must agree with them."""
    ids = K.code_identity()
    fb, fn = K.config_fingerprints(base, ids), K.config_fingerprints(new, ids)
    rows, levels = [], set()
    for parts in changed:
        p = dotted(parts)
        r = K.rule_for(p)
        lv = list(r[0]) if r else ['unknown']
        levels |= set(lv)
        try:
            ov = K.get_path(base, parts)
        except (KeyError, TypeError):
            ov = K.CODE_DEFAULT_KEYS.get(p, '(absent)')
        rows.append(dict(path=p, old=ov, new=K.get_path(new, parts), levels=lv, section=K.section_of(p),
                         old_is_code_default=p in K.CODE_DEFAULT_KEYS and ov == K.CODE_DEFAULT_KEYS.get(p)))
    ext_fp = fb['extraction_config_sha256'] != fn['extraction_config_sha256']
    grid_fp = fb['grid_config_sha256'] != fn['grid_config_sha256']
    via_provenance = any(dotted(c).startswith('xray.band_') for c in changed)   # grid identity via provenance only
    if ext_fp != (K.EXTRACTION in levels):
        raise RuntimeError('catalogue levels disagree with the code-derived extraction identity keys')
    if grid_fp != (K.GRID in levels) and not (via_provenance and K.GRID in levels):
        raise RuntimeError('catalogue levels disagree with the code-derived grid identity keys')
    oroot_changed = base.get('output_root') != new.get('output_root')
    ident = dict(
        extraction_identity_changes=K.EXTRACTION in levels, grid_identity_changes=K.GRID in levels,
        basis_changes=K.BASIS in levels, prepare_changes=K.PREPARE in levels, analyse_changes=K.ANALYSE in levels,
        operational_only=bool(levels) and levels <= {K.OPERATIONAL, K.DOC}, unknown='unknown' in levels,
        output_root_changed=oroot_changed, fresh_output_root_required=K.EXTRACTION in levels,
        fingerprints=dict(base=fb, new=fn),
        fingerprint_note='sha256 of the config part of each identity (key lists read from pipeline.identity and '
                         'gas_grid.grid_identity); the runner identities also hash the code files and the input '
                         'provenance, which is read on the cluster (xray.band_* reaches the grid identity that way)')
    return dict(changed=rows, identities=ident, actions=actions(levels, oroot_changed))


def print_report(rep):
    def short(v):
        t = json.dumps(v)
        return t if len(t) <= 60 else t[:57] + '...'
    print('changed keys:' if rep['changed'] else 'no key changed')
    for r in rep['changed']:
        tag = ''.join(K.LEVEL_TAGS.get(l, '?') for l in K.LEVELS if l in r['levels']) or '?'
        print(f"  [{tag}] {r['path']} ({r['section']}): {short(r['old'])} -> {short(r['new'])}")
    i = rep['identities']
    print(f"extraction identity changes: {'YES' if i['extraction_identity_changes'] else 'no'}"
          f"   gas-grid identity changes: {'YES' if i['grid_identity_changes'] else 'no'}"
          f"   basis: {'YES' if i['basis_changes'] else 'no'}   prepare: {'YES' if i['prepare_changes'] else 'no'}"
          f"   fit stage: {'YES' if i['analyse_changes'] else 'no'}")
    print(f"fresh output_root required: {'YES' if i['fresh_output_root_required'] else 'no'}"
          f"   (output_root changed: {'yes' if i['output_root_changed'] else 'no'})")
    fb, fn = i['fingerprints']['base'], i['fingerprints']['new']
    print(f"config-part fingerprints: extraction {fb['extraction_config_sha256'][:12]} -> {fn['extraction_config_sha256'][:12]},"
          f" grid {fb['grid_config_sha256'][:12]} -> {fn['grid_config_sha256'][:12]}")
    for a in rep['actions']:
        print(f'  - {a}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', type=Path, default=K.DEFAULT_CONFIG)
    ap.add_argument('--set', action='append', default=[], dest='sets', metavar='KEY.PATH=VALUE')
    ap.add_argument('--overlay', action='append', default=[], type=Path)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--dry-run', action='store_true', help='validate and report only; nothing is written except --report')
    ap.add_argument('--report', type=Path, help='also write the report as JSON')
    ap.add_argument('--force', action='store_true', help='overwrite an existing --out file')
    ap.add_argument('--allow-same-output-root', action='store_true',
                    help='write even if the extraction identity changes and output_root does not')
    a = ap.parse_args(argv)
    if not a.out and not a.dry_run:
        ap.error('give --out NEW.json or --dry-run')
    try:
        base = K.load_json(a.base)
        new = copy.deepcopy(base)
        log = []
        for path in a.overlay:
            ov = K.load_json(path)
            if not isinstance(ov, dict):
                raise Refused(f'overlay {path} is not a JSON object')
            for k, v in ov.items():
                set_value(new, (k,), v, log)
        for text in a.sets:
            key, value = parse_set(text)
            set_value(new, parse_path(new, key), value, log)
        errors = validate(new)
        if errors:
            raise Refused('validation failed:\n  ' + '\n  '.join(errors))
        if a.out:
            out = a.out.resolve()
            if out == K.RUNNER or K.RUNNER in out.parents:
                raise Refused(f'--out {out} is inside the runner directory {K.RUNNER}: keep the runner copy '
                              'byte-identical and pass the new file with --config to every stage')
            if out.exists() and not a.force:
                raise Refused(f'--out {out} exists (use --force to overwrite)')
    except Refused as exc:
        print(f'REFUSED: {exc}', file=sys.stderr)
        return 1
    rep = report(base, new, changed_paths(base, new))
    rep.update(base=str(a.base), out=str(a.out) if a.out else None, sets=a.sets, overlays=[str(p) for p in a.overlay])
    blocked = rep['identities']['fresh_output_root_required'] and not rep['identities']['output_root_changed'] \
        and not a.allow_same_output_root
    print_report(rep)
    if a.report:
        a.report.write_text(json.dumps(rep, indent=1, default=str) + '\n')
    sys.stdout.flush()
    if blocked:
        print('STOPPED: the extraction identity changes but output_root does not; add --set output_root=<new directory>'
              ' (or --allow-same-output-root to write anyway).', file=sys.stderr)
        return 2
    if a.out and not a.dry_run:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(new, indent=2) + '\n')
        print(f'written: {a.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
