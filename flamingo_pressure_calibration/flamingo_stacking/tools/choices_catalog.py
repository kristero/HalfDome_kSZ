"""Catalogue of the analysis choices of the FLAMINGO stacking runner (fullsnap_production_v2, extraction schema 5).

Shared by show_choices.py and configure.py. Standard library only; the runner is never imported here.

Levels: what has to be recomputed when a key changes. The levels were read from the runner code and are re-derived
from it where possible: `code_identity()` parses the identity functions of the runner copy with `ast`, and
tests/test_tools.py checks this table against the parsed code.

  extraction     key enters pipeline.identity (the extraction identity). A change needs a new particle pass in a
                 fresh output_root: pipeline.catalogue refuses an existing catalogue.json with another identity.
  grid           key enters gas_grid.grid_identity (the gas-grid identity). A change needs the grid and grid_merge
                 stages again: gas_grid.py refuses old grid checkpoints with another identity.
  basis          key is used when prepare_inputs.make_basis builds fitting_inputs.hdf5. prepare reuses an existing
                 basis after checking only the raw, catalogue and prepare-code hashes, so a change is NOT detected:
                 move fitting_inputs.hdf5 aside first. No particle reread.
  prepare        key is read by the prepare stage (prepare_inputs.prepare: B32 measurements, adaptive bins, weights,
                 stack_statistics.hdf5, covariance). Post-processing only: rerun prepare.
  analyse        key is read by the fit stage (postprocess.analyse, `run_campaign.py --fit-only`). Post-processing only.
  operational    where and how the stages run (paths, workers, retention). No product value changes.
  documentation  not read by the stage chain (notes, help text, older pilot scripts, descriptive copies of constants).

`locked` keys: pipeline.load_config (or a later stage) refuses any other value; changing them means changing code.
"""
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
RUNNER = PACKAGE/'runner'/'fullsnap_production_v2'
DEFAULT_CONFIG = RUNNER/'config.json'

EXTRACTION, GRID, BASIS, PREPARE, ANALYSE, OPERATIONAL, DOC = (
    'extraction', 'grid', 'basis', 'prepare', 'analyse', 'operational', 'documentation')
LEVELS = (EXTRACTION, GRID, BASIS, PREPARE, ANALYSE, OPERATIONAL, DOC)
LEVEL_TAGS = {EXTRACTION: 'E', GRID: 'G', BASIS: 'B', PREPARE: 'P', ANALYSE: 'A', OPERATIONAL: 'O', DOC: 'D'}
LEVEL_MEANING = {
    EXTRACTION: 'extraction identity: new particle pass in a fresh output_root',
    GRID: 'gas-grid identity: rerun grid + grid_merge',
    BASIS: 'fitting-input basis: rebuild fitting_inputs.hdf5 (no particle reread)',
    PREPARE: 'post-processing, prepare stage',
    ANALYSE: 'post-processing, fit (analyse) stage',
    OPERATIONAL: 'operational only (paths, workers, retention)',
    DOC: 'documentation only (not read by the stage chain)',
}

# (key path, levels, locked). The longest matching path wins ('a.b' matches 'a.b' and 'a.b.c').
# Source of each level: the runner function named in the comment (runner/fullsnap_production_v2/).
RULES = [
    # pipeline.identity keys (and gas_grid.grid_identity for the first three)
    ('schema_version', (EXTRACTION, GRID), True),          # load_config: must be 5
    ('data_root', (EXTRACTION, GRID), False),
    ('run', (EXTRACTION, GRID), False),
    ('log_mass_min', (EXTRACTION,), False),
    ('paint_mass_min_Msun', (EXTRACTION,), False),
    ('seed', (EXTRACTION,), False),                         # pipeline.catalogue: fold permutation
    ('storage_edges', (EXTRACTION,), False),
    ('hsml_edges', (EXTRACTION,), False),
    ('agn_selection', (EXTRACTION,), True),                 # load_config: must be 'not_recent_AGN'
    ('xray', (EXTRACTION,), False),
    ('xray.band_column', (EXTRACTION, GRID), False),        # also in pipeline.provenance, hashed by grid_identity
    ('xray.band_keV', (EXTRACTION, GRID), False),
    ('xray.band_note', (EXTRACTION, GRID), False),
    ('xray.quantities', (EXTRACTION,), True),               # load_config: schema-5 list
    ('xray.hot_phase', (EXTRACTION,), True),                # load_config: sfr_max 0, temperature_min_K 1e5
    ('noise_sums', (EXTRACTION,), False),
    ('noise_sums.quantities', (EXTRACTION,), True),         # load_config: ['S2_y_Mpc4', 'S2_electrons']
    # gas_grid.grid_identity: gas_grid block without retain_file_meshes
    ('gas_grid', (GRID,), False),
    ('gas_grid.selections', (GRID,), True),                 # gas_grid.preset: ['not_recent_AGN']
    ('gas_grid.fields', (GRID,), True),                     # gas_grid.preset: ['y_Mpc2', 'sigmaT_Ne_Mpc2']
    ('gas_grid.retain_file_meshes', (OPERATIONAL,), False),
    # prepare_inputs.make_basis
    ('fit_edges', (BASIS, ANALYSE), False),                 # make_basis stores it; postprocess.analyse reads cfg
    ('radius_reference_file', (BASIS, PREPARE), False),     # truncation.references: measurement edges, frozen cuts
    # prepare_inputs.prepare (measurements, rule_products, weight_columns, stack_products)
    ('b32_crossing_rule', (PREPARE,), False),
    ('recompute_radii_for_pilot', (PREPARE,), False),
    ('inner_edge_rule', (PREPARE, ANALYSE), False),         # postrules.b24_edge, postprocess.trusted_mask
    ('mass_binning', (DOC,), False),                        # descriptive keys; the read ones follow
    ('mass_binning.use_for_fits', (PREPARE, ANALYSE), False),
    ('mass_binning.merge_steps_dex', (PREPARE,), False),
    ('mass_binning.target_relative_error', (PREPARE,), False),
    ('mass_binning.criterion_bands', (PREPARE,), False),
    ('mass_binning.criterion_mask', (PREPARE,), False),
    ('mass_binning.criterion_cut', (PREPARE,), True),       # rule_products: only 'global_fixed'
    ('strict_particle_min', (PREPARE, ANALYSE), False),     # postrules.mask_F2 / build_sums, postprocess.trusted_mask
    ('hsml_factor', (PREPARE, ANALYSE), False),
    ('softening_factor', (PREPARE, ANALYSE), False),
    ('x_min', (PREPARE, ANALYSE), False),
    ('lowmass_log10_upper', (PREPARE, ANALYSE), False),
    ('lowmass_stack_particles', (PREPARE, ANALYSE), False),
    ('stacking', (PREPARE,), False),
    ('stacking.weights', (PREPARE, ANALYSE), False),        # analyse refuses a weights mismatch with prepare
    ('stacking.mass_flat', (PREPARE, ANALYSE), False),
    ('stacking.statistic', (ANALYSE,), False),              # stack_statistics.hdf5 always holds all statistics
    ('stacking.products', (PREPARE,), False),
    ('scatter_covariance', (PREPARE,), False),
    ('scatter_covariance.empty_rule', (PREPARE,), True),    # postrules.covariance_options: 'complete_case'
    # postprocess.analyse / fit_bin
    ('physical_cut', (ANALYSE,), True),                     # load_config: 'B32_host_bound_over_all'
    ('pressure_fit_extent', (ANALYSE,), False),
    ('electron_fit_extent', (ANALYSE,), False),
    ('objective', (ANALYSE,), False),
    ('tolerance_percent', (ANALYSE,), False),
    ('minimum_validation_haloes', (ANALYSE,), False),
    ('resolution_fraction', (ANALYSE,), False),
    ('active_truncation_scheme', (ANALYSE,), False),
    # operational
    ('output_root', (OPERATIONAL,), False),
    ('scratch_root', (OPERATIONAL,), False),
    ('scratch_batch_GiB', (OPERATIONAL,), False),
    ('workers', (OPERATIONAL,), False),                     # load_config: 1..8
    ('snapshots', (OPERATIONAL,), False),                   # run_campaign: at most 20
    ('retain_file_checkpoints', (OPERATIONAL,), False),
    # documentation only
    ('pool_sparse_tail', (DOC,), True),                     # load_config: must be false; no stage reads it
    ('pilot_redshifts', (DOC,), False),                     # preflight report label, compare_snapshots.py
    ('snapshot_input_notes', (DOC,), False),
    ('truncation_schemes', (DOC,), False),                  # read only by the older execute_pilot.py / stage_z3.py
    ('diagnostic_truncation_schemes', (DOC,), False),
    ('radii_fixed_across_snapshots', (DOC,), False),
    ('_comments', (DOC,), False),
    ('_parameter_help', (DOC,), False),
]
RULE_INDEX = {path: (levels, locked) for path, levels, locked in RULES}

# Keys that may be added although the shipped config.json does not hold them: the runner reads them with a code
# default (postrules.COVARIANCE_DEFAULTS, BB C1_lau_covariance_fix).
CODE_DEFAULT_KEYS = {
    'scatter_covariance.noise_cross_term': True,
    'scatter_covariance.min_haloes_per_dimension': 3.0,
    'scatter_covariance.psd_floor_relative': 1e-6,
}
# Maps whose sub-keys are free (box sizes, snapshot numbers, help entries): new sub-keys are allowed there.
OPEN_MAPS = ('gas_grid.presets', 'pilot_redshifts', 'snapshot_input_notes', '_parameter_help')
# Keys whose JSON type may differ from the shipped value.
POLYMORPHIC = {
    'scatter_covariance.shells': ('str', 'list'),
    'scatter_covariance.max_excluded_fraction': ('null', 'number'),
    'pressure_fit_extent': ('str',),
    'electron_fit_extent': ('str',),
}

# Sections in the order of CHOICES.md. 'keys' lists config key paths (prefixes cover their sub-keys); 'code' names
# choices that have no config key (changing them means editing runner code: see CHOICES.md).
SECTIONS = [
    dict(id='C01', title='Simulation, run and snapshots', keys=['data_root', 'run', 'snapshots', 'pilot_redshifts',
                                                                  'snapshot_input_notes']),
    dict(id='C02', title='Runner contract (schema and fixed policy flags)',
         keys=['schema_version', 'physical_cut', 'pool_sparse_tail']),
    dict(id='C03', title='Halo catalogue and centre', keys=[],
         code=['SOAP-HBT centrals (InputHalos/IsCentral == 1), centre InputHalos/HaloCentre, '
               'M200c = SO/200_crit/TotalMass, R200c = SO/200_crit/SORadius (pipeline.catalogue, central_selection)']),
    dict(id='C04', title='Measured-halo mass floor', keys=['log_mass_min']),
    dict(id='C05', title='Ownership competitors (painted-neighbour census)', keys=['paint_mass_min_Msun']),
    dict(id='C06', title='Ownership rule (A2-ii) and binding classes', keys=[],
         code=['A2-ii kept/given-away split and own-host-bound / other-host-bound / unbound classes '
               '(pipeline.extract_file, pipeline.accumulate)']),
    dict(id='C07', title='Radial storage grid', keys=['storage_edges']),
    dict(id='C08', title='Fit grid', keys=['fit_edges']),
    dict(id='C09', title='Smoothing-length histogram grid', keys=['hsml_edges']),
    dict(id='C10', title='Gas selection: recently AGN-heated gas', keys=['agn_selection'],
         code=['heating window = SOAP Parameters/RecentlyHeatedGasFilter of the same snapshot (flamingo_io)']),
    dict(id='C11', title='Star-forming and cold gas', keys=[],
         code=['production sums keep every retained particle (no SFR or temperature cut); '
               'only the X-ray sums use a hot phase (xray.hot_phase)']),
    dict(id='C12', title='X-ray-weighted sums', keys=['xray']),
    dict(id='C13', title='Per-shell particle-noise sums', keys=['noise_sums']),
    dict(id='C14', title='Gas grid (meshes for the 2-halo term)', keys=['gas_grid']),
    dict(id='C15', title='Spatial blocks, folds and seed', keys=['seed'],
         code=['64 blocks = 4^3 cubes of box/4; fold = permutation(64)[block] % 8 (pipeline.catalogue)']),
    dict(id='C16', title='Mass binning (adaptive merged top bin)', keys=['mass_binning'],
         code=['0.05-dex sub-bins from 10^12.5, lowest fitted edge 10^12.7, tSZ band 0.5185-1.0 R200c '
               '(postrules GRID0, STEP, I127, TSZ)']),
    dict(id='C17', title='Stacking weights', keys=['stacking.weights', 'stacking.mass_flat']),
    dict(id='C18', title='Stack statistic', keys=['stacking.statistic']),
    dict(id='C19', title='Stack errors and stored stack products', keys=['stacking.products']),
    dict(id='C20', title='B32 truncation radius', keys=['b32_crossing_rule', 'radius_reference_file',
                                                        'active_truncation_scheme', 'recompute_radii_for_pilot',
                                                        'truncation_schemes', 'diagnostic_truncation_schemes',
                                                        'radii_fixed_across_snapshots'],
         code=['threshold 0.32 and search outside 0.3 R200c (truncation.measure)']),
    dict(id='C21', title='Inner edge of the trusted range', keys=['inner_edge_rule']),
    dict(id='C22', title='Resolution masks (merging criterion and legacy rule)',
         keys=['strict_particle_min', 'hsml_factor', 'softening_factor', 'x_min', 'lowmass_log10_upper',
               'lowmass_stack_particles', 'resolution_fraction']),
    dict(id='C23', title='Scatter and covariance (Lau+25)', keys=['scatter_covariance']),
    dict(id='C24', title='Profile fits downstream of the stacks',
         keys=['pressure_fit_extent', 'electron_fit_extent', 'objective', 'tolerance_percent',
               'minimum_validation_haloes']),
    dict(id='C25', title='Operational settings', keys=['output_root', 'scratch_root', 'scratch_batch_GiB', 'workers',
                                                       'retain_file_checkpoints', 'gas_grid.retain_file_meshes']),
    dict(id='C26', title='Documentation-only keys', keys=['_comments', '_parameter_help']),
]


def rule_for(path):
    """(levels, locked, matched rule path) of a dotted key path; None if no rule matches."""
    parts = path.split('.')
    for n in range(len(parts), 0, -1):
        prefix = '.'.join(parts[:n])
        if prefix in RULE_INDEX:
            levels, locked = RULE_INDEX[prefix]
            return levels, locked, prefix
    return None


def levels_for(path):
    r = rule_for(path)
    return r[0] if r else None


def is_open_map(path):
    return any(path == m or path.startswith(m + '.') for m in OPEN_MAPS)


def leaf_paths(node, prefix=()):
    """Key tuples of every leaf (non-dict value) of a nested config; open maps and empty dicts count as leaves."""
    out = []
    dotted = '.'.join(prefix)
    if isinstance(node, dict) and node and not (prefix and dotted in OPEN_MAPS):
        for k, v in node.items():
            out += leaf_paths(v, prefix + (k,))
    else:
        out.append(prefix)
    return out


def get_path(cfg, parts):
    node = cfg
    for p in parts:
        node = node[p]
    return node


def section_of(path):
    """Section id whose key list covers `path` (longest key match)."""
    best, best_len = None, -1
    for s in SECTIONS:
        for k in s['keys']:
            if (path == k or path.startswith(k + '.')) and len(k) > best_len:
                best, best_len = s['id'], len(k)
    return best


def json_kind(value):
    if value is None:
        return 'null'
    if isinstance(value, bool):
        return 'bool'
    if isinstance(value, (int, float)):
        return 'number'
    if isinstance(value, str):
        return 'str'
    if isinstance(value, list):
        return 'list'
    if isinstance(value, dict):
        return 'dict'
    return type(value).__name__


# ---------------------------------------------------------------------------------------------- read from the code
def _string_lists(func):
    """Every list literal of string constants inside a function, in source order."""
    lists = []
    for node in ast.walk(func):
        if isinstance(node, ast.List) and node.elts and all(isinstance(e, ast.Constant) and isinstance(e.value, str)
                                                             for e in node.elts):
            lists.append((node.lineno, node.col_offset, [e.value for e in node.elts]))
    return [l for _, _, l in sorted(lists)]


def _excluded_strings(func):
    """String constants compared with != inside a function (the grid identity drops 'retain_file_meshes')."""
    out = []
    for node in ast.walk(func):
        if isinstance(node, ast.Compare) and any(isinstance(op, ast.NotEq) for op in node.ops):
            for c in node.comparators:
                if isinstance(c, ast.Constant) and isinstance(c.value, str):
                    out.append(c.value)
    return out


def _function(path, name):
    tree = ast.parse(Path(path).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise LookupError(f'{name} not found in {path}')


def code_identity(runner=RUNNER):
    """Identity contents read from the runner source (no import): config keys and hashed code files.

    pipeline.identity: keys = [...] (extraction config), code files [...] and legacy files [...].
    gas_grid.grid_identity: keys = [...] + the cfg['gas_grid'] block without the excluded sub-keys, code files."""
    runner = Path(runner)
    f = _function(runner/'pipeline.py', 'identity')
    lists = _string_lists(f)
    g = _function(runner/'gas_grid.py', 'grid_identity')
    glists = _string_lists(g)
    gsrc = ast.get_source_segment((runner/'gas_grid.py').read_text(), g)
    return dict(
        extraction=dict(keys=lists[0], code_files=lists[1], legacy_files=lists[2] if len(lists) > 2 else [],
                        source='pipeline.py:identity'),
        grid=dict(keys=glists[0], block='gas_grid' if "cfg['gas_grid']" in gsrc else None,
                  block_excluded=_excluded_strings(g), code_files=glists[1],
                  legacy_files=glists[2] if len(glists) > 2 else [], source='gas_grid.py:grid_identity'),
    )


def config_fingerprints(cfg, ids=None):
    """sha256 of the CONFIG PART of the two identities. The runner's identities also hash code files and input
    provenance (SOAP/membership/particle metadata on the cluster), which cannot be computed off the cluster; equal
    fingerprints with unchanged code and data mean an unchanged identity."""
    ids = ids or code_identity()
    ext = {k: cfg.get(k) for k in ids['extraction']['keys']}
    grid = {k: cfg.get(k) for k in ids['grid']['keys']}
    if ids['grid']['block']:
        grid[ids['grid']['block']] = {k: v for k, v in (cfg.get(ids['grid']['block']) or {}).items()
                                      if k not in ids['grid']['block_excluded']}
    h = lambda d: hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
    return dict(extraction_config_sha256=h(ext), grid_config_sha256=h(grid))


def load_json(path):
    return json.loads(Path(path).read_text())
