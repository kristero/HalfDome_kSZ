"""VR1 cost-model inputs from the L1_m9 fiducial campaign on maas (read-only; run on leukermeer, production venv):
per output, the sums of files/file_*.json process_cpu_seconds (extraction) and grid_files/gas_grid_*.json
process_cpu_seconds (gas grid) and the chunk-17 records, from the stage-0 (hypernova, compressed chunks) and stage-1
(COSMA replicas: 0075, 0027, 0017) products in /net/schelde/.../fullsnap_v2_schema5."""
import glob, json, sys
R = '/net/schelde/data2/nagainis/HalfDome_runtime/fullsnap_v2_schema5'
out = dict(source_root=R, outputs={})
for s in ('0077', '0075', '0074', '0073', '0071', '0067', '0061', '0057', '0047', '0037', '0027', '0017'):
    fs = sorted(glob.glob(f'{R}/{s}/files/file_*.json')); gs = sorted(glob.glob(f'{R}/{s}/grid_files/gas_grid_*.json'))
    if not fs:
        continue
    e = {p: json.load(open(p)) for p in fs}; g = {p: json.load(open(p)) for p in gs}
    f17 = e.get(f'{R}/{s}/files/file_017.json', {}); g17 = g.get(f'{R}/{s}/grid_files/gas_grid_017.json', {})
    out['outputs'][s] = dict(route='COSMA replica (stage 1)' if s in ('0075', '0027', '0017') else 'hypernova compressed (stage 0)',
                             n_files=len(e), n_grid=len(g),
                             extract_cpu_s=sum(float(v.get('process_cpu_seconds') or 0) for v in e.values()),
                             grid_cpu_s=sum(float(v.get('process_cpu_seconds') or 0) for v in g.values()),
                             particles=sum(int(v.get('particles') or 0) for v in g.values()),
                             f17_extract_cpu_s=f17.get('process_cpu_seconds'), f17_particles=f17.get('particles_read'),
                             f17_n_halo_parts=f17.get('n_halo_parts'), f17_grid_cpu_s=g17.get('process_cpu_seconds'))
print(json.dumps(out, indent=1))
