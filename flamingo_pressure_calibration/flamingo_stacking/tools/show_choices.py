"""Print the analysis choices of a fullsnap_production_v2 config.json, grouped as in CHOICES.md.

Usage (laptop or cluster; reads one JSON file, imports the runner only with --validate):
  python -B tools/show_choices.py [CONFIG] [--level extraction|grid|basis|prepare|analyse|operational|documentation]
                                  [--json] [--validate]

CONFIG defaults to runner/fullsnap_production_v2/config.json of this package. Every key is printed with its level tags:
  E = extraction identity (new particle pass, fresh output_root)    G = gas-grid identity (rerun grid + grid_merge)
  B = fitting-input basis (rebuild fitting_inputs.hdf5)             P = post-processing, prepare stage
  A = post-processing, fit (analyse) stage                          O = operational only
  D = documentation only                                            [locked] = the runner refuses any other value
The extraction/grid key lists and the hashed code files are read from the runner source (choices_catalog.code_identity).
--validate also runs the runner's own pipeline.load_config on CONFIG (imports numpy, h5py, scipy, psutil).
"""
import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import choices_catalog as K  # noqa: E402


def short(value, width=70):
    if isinstance(value, list) and len(value) > 6 and all(isinstance(v, (int, float)) for v in value):
        return f'[{len(value)} numbers: {value[0]:.6g}, {value[1]:.6g}, ..., {value[-2]:.6g}, {value[-1]:.6g}]'
    text = json.dumps(value)
    return text if len(text) <= width else text[:width - 3] + '...'


def rows(cfg):
    """One row per leaf key of the config: (section id, path, value, levels, locked, present)."""
    out = []
    seen = set()
    for parts in K.leaf_paths(cfg):
        path = '.'.join(parts)
        seen.add(path)
        rule = K.rule_for(path)
        out.append(dict(section=K.section_of(path), path=path, value=K.get_path(cfg, parts),
                        levels=list(rule[0]) if rule else None, locked=bool(rule and rule[1]), present=True))
    for path, default in K.CODE_DEFAULT_KEYS.items():
        if path not in seen:
            rule = K.rule_for(path)
            out.append(dict(section=K.section_of(path), path=path, value=default, levels=list(rule[0]),
                            locked=bool(rule[1]), present=False))
    return out


def tags(levels, locked):
    t = ''.join(K.LEVEL_TAGS[l] for l in K.LEVELS if l in (levels or ()))
    return (t or '?') + (' [locked]' if locked else '')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config', nargs='?', type=Path, default=K.DEFAULT_CONFIG)
    ap.add_argument('--level', choices=K.LEVELS, help='only keys with this level')
    ap.add_argument('--json', action='store_true', help='machine-readable output')
    ap.add_argument('--validate', action='store_true', help="also run the runner's pipeline.load_config")
    a = ap.parse_args(argv)
    cfg = K.load_json(a.config)
    ids = K.code_identity()
    table = rows(cfg)
    if a.level:
        table = [r for r in table if r['levels'] and a.level in r['levels']]
    unknown = [r['path'] for r in table if r['levels'] is None]
    validation = None
    if a.validate:
        sys.path.insert(0, str(K.RUNNER))
        import pipeline  # noqa: E402  (runner copy; bytecode writing is off)
        try:
            pipeline.load_config(a.config)
            validation = 'pipeline.load_config: OK'
        except Exception as exc:              # noqa: BLE001
            validation = f'pipeline.load_config: REFUSED: {exc}'
    fp = K.config_fingerprints(cfg, ids)
    if a.json:
        print(json.dumps(dict(config=str(a.config), rows=table, unknown_keys=unknown, code_identity=ids,
                              fingerprints=fp, validation=validation), indent=1, default=str))
        return 1 if unknown or (validation and 'REFUSED' in validation) else 0
    print(f'config: {a.config}')
    print('levels: ' + '; '.join(f'{K.LEVEL_TAGS[l]} = {K.LEVEL_MEANING[l]}' for l in K.LEVELS))
    by_section = {}
    for r in table:
        by_section.setdefault(r['section'], []).append(r)
    for s in K.SECTIONS:
        items = by_section.get(s['id'], [])
        if not items and (a.level or not s.get('code')):
            continue
        print(f"\n{s['id']}  {s['title']}")
        for r in items:
            mark = '' if r['present'] else '   (absent from this config: code default)'
            print(f"  {tags(r['levels'], r['locked']):12s} {r['path']} = {short(r['value'])}{mark}")
        if not a.level:
            for c in s.get('code', []):
                print(f'  {"code":12s} {c}')
    if None in by_section:
        print('\nkeys outside every section:')
        for r in by_section[None]:
            print(f"  {tags(r['levels'], r['locked']):12s} {r['path']} = {short(r['value'])}")
    print('\nidentities read from the runner code:')
    e, g = ids['extraction'], ids['grid']
    print(f"  extraction ({e['source']}): config keys {e['keys']}; code {e['code_files']} + legacy {e['legacy_files']}"
          ' + input provenance (SOAP code/header/heating window, membership files, particle files, X-ray band, libraries)')
    print(f"  grid ({g['source']}): config keys {g['keys']} + {g['block']} without {g['block_excluded']}; "
          f"code {g['code_files']} + legacy {g['legacy_files']} + the same input provenance")
    print(f"  config-part fingerprints: extraction {fp['extraction_config_sha256'][:16]}..., "
          f"grid {fp['grid_config_sha256'][:16]}...")
    if validation:
        print(f'\n{validation}')
    if unknown:
        print(f'\nUNKNOWN keys (no rule in tools/choices_catalog.py; not checked by configure.py): {unknown}')
        return 1
    return 1 if validation and 'REFUSED' in validation else 0


if __name__ == '__main__':
    sys.exit(main())
