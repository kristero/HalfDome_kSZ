"""VR1 cost model for the ten-output fgas-8sigma run on leukermeer with the 16-core / ~160 GB booking (laptop, light).

    python cost_model.py   -> out/cost_model.json (every number with its source file and field)

Definitions (all symbols):
  N_gas(s)        gas particles of output s. fgas-8sigma 0077: gate A cosma_setup header n_gas. Other outputs: the L1_m9
                  fiducial N_gas(s) from out/maas_reference.json (sum of gas_grid particles), scaled by
                  N_gas,fgas8(0077)/N_gas,fid(0077) (fiducial 0061 stands for 0062, 0074 for 0075 where needed).
  b               decoded bytes per gas particle of the ten v2 fields = gate B replica receipt cosma_bytes (minus its
                  window-check reads, i.e. transfer.bytes) / rows of chunk 17.
  C_x(s)          leukermeer CPU seconds of task x for output s = maas CPU(s) x k_x, where k_x = leukermeer/maas CPU ratio
                  for the same chunk (17) and the same route: k_ext,dec = A extract / maas 0077 f17 (decode route),
                  k_ext,rep = B extract / maas 0075 f17 (replica route), likewise for the grid. COSMA outputs without a
                  maas replica total use the decode-route total x (B extract / maas 0077 f17 decode) (conservative).
  C_verify        gate A/B verify task CPU (mean) x 64 chunks;  C_build = gate B build CPU x 64.
  R_cosma         aggregate COSMA rate of 2 concurrent 2-stream builds: low = 73.0 MB/s (one build, gate B) x
                  (G3a 4-stream / 2-stream aggregate), high = 2 x 73.0 MB/s.
  T_tail          tail wall per output (merge, prepare, conservation): maas stage-0 lane walls (V0/F1/SP receipts, quoted
                  below) as the upper bound, x the leukermeer/maas CPU ratio as the lower bound (unmeasured on leukermeer).
"""
import json
from pathlib import Path

V = Path(__file__).resolve().parents[2]
F = V/'out'/'fetched'
ref = json.loads((V/'out'/'maas_reference.json').read_text())['outputs']
plan = json.loads((V/'code'/'vr1_fgas8_production.json').read_text())


def task(g, name):
    d = json.loads((F/f'gate_{g}'/'state'/'tasks'/f'{name}.json').read_text())
    return d


def cpu(d):
    return (d.get('children_cpu_user_s') or 0) + (d.get('children_cpu_sys_s') or 0)


A_ext = json.loads((F/'A_out_0077'/'files'/'file_017.json').read_text())['process_cpu_seconds']
B_ext = json.loads((F/'B_out_0077'/'files'/'file_017.json').read_text())['process_cpu_seconds']
A_grid = json.loads((F/'A_out_0077'/'grid_files'/'gas_grid_017.json').read_text())['process_cpu_seconds']
B_grid = json.loads((F/'B_out_0077'/'grid_files'/'gas_grid_017.json').read_text())['process_cpu_seconds']
verify_cpu = (cpu(task('A', '0077_017_verify')) + cpu(task('B', '0077_017_verify')))/2
verify_rss = max(task(g, '0077_017_verify')['children_max_rss_GiB'] for g in 'AB')
build = json.loads((F/'gate_B'/'receipts'/'replica'/'0077_017.json').read_text())
build_cpu = cpu(task('B', '0077_017_build'))
rows17 = build['num_part_this_file']
b = build['transfer']['bytes']/rows17
setupA = json.loads((F/'gate_A'/'state'/'0077'/'cosma_setup.json').read_text()) if (F/'gate_A'/'state'/'0077'/'cosma_setup.json').exists() else None
n_gas_77 = json.loads((F/'A_out_0077'/'preflight.json').read_text())['n_gas']
memb = json.loads((F/'gate_A'/'receipts'/'membership'/'0077.json').read_text())
th = {n: json.loads((F/'g3'/f'throughput_{n}.json').read_text())['aggregate_MB_per_s'] for n in (1, 2, 4)}
one_build = build['transfer']['MB_per_s']
R_low, R_high = one_build*th[4]/th[2], 2*one_build

k = dict(ext_dec=A_ext/ref['0077']['f17_extract_cpu_s'], grid_dec=A_grid/ref['0077']['f17_grid_cpu_s'],
         ext_rep=B_ext/ref['0075']['f17_extract_cpu_s'], grid_rep=B_grid/ref['0075']['f17_grid_cpu_s'],
         ext_dec_to_rep=B_ext/ref['0077']['f17_extract_cpu_s'], grid_dec_to_rep=B_grid/ref['0077']['f17_grid_cpu_s'])
FID = {77: '0077', 75: '0075', 73: '0073', 71: '0071', 67: '0067', 62: '0061', 57: '0057', 47: '0047', 37: '0037', 17: '0017'}
scale_n = n_gas_77/ref['0077']['particles']
# SOAP / membership sizes from the COSMA listings (probe 1 for 0077/0073; plan outputs' SOAP listing in preconditions)
soap_cosma = {73: 39491051555, 71: 40252134383, 62: 45309695374}       # NOTES step1 (p1_cosma / p4 listings, bytes)
memb_bytes = {77: memb['total_bytes'], 73: 12218665306}                  # gate A receipt; p1_cosma listing total
rows = []
for s in plan['outputs']:
    pol = dict(plan['policy_default'], **(plan['policy'].get(str(s)) or {}))
    r = ref[FID[s]]
    n_gas = n_gas_77 if s == 77 else r['particles']*scale_n
    if pol['particles'] == 'hypernova':
        ext, grd, src = r['extract_cpu_s']*k['ext_dec'], r['grid_cpu_s']*k['grid_dec'], 'maas decode total x k_dec'
        cos_part = 0.0
    else:
        if r['route'].startswith('COSMA'):
            ext, grd, src = r['extract_cpu_s']*k['ext_rep'], r['grid_cpu_s']*k['grid_rep'], 'maas replica total x k_rep'
        else:
            ext, grd, src = r['extract_cpu_s']*k['ext_dec_to_rep'], r['grid_cpu_s']*k['grid_dec_to_rep'], 'maas decode total x (B/maas decode)'
        cos_part = n_gas*b
    mem = memb_bytes.get(s, 12.5e9)
    soap = soap_cosma.get(s, 0) if pol['soap'] == 'cosma' else 0
    cpu_h = (ext + grd + 64*verify_cpu + (64*build_cpu if pol['particles'] == 'cosma' else 0))/3600
    rows.append(dict(snap=s, policy=pol, n_gas=round(n_gas), cpu_source=src, extract_cpu_h=round(ext/3600, 2),
                     grid_cpu_h=round(grd/3600, 2), verify_cpu_h=round(64*verify_cpu/3600, 2),
                     build_cpu_h=round(64*build_cpu/3600, 2) if pol['particles'] == 'cosma' else 0.0,
                     chunk_phase_cpu_h=round(cpu_h, 2), cosma_particle_GB=round(cos_part/1e9, 1),
                     cosma_membership_GB=round(mem/1e9, 2), cosma_soap_GB=round(soap/1e9, 2),
                     cosma_total_GB=round((cos_part + mem + soap)/1e9, 1),
                     stream_h_low=round(cos_part/(R_high*1e6)/3600, 2), stream_h_high=round(cos_part/(R_low*1e6)/3600, 2)))
tot = {key: round(sum(r[key] for r in rows), 2) for key in ('extract_cpu_h', 'grid_cpu_h', 'verify_cpu_h', 'build_cpu_h',
                                                         'chunk_phase_cpu_h', 'cosma_particle_GB', 'cosma_membership_GB',
                                                         'cosma_soap_GB', 'cosma_total_GB', 'stream_h_low', 'stream_h_high')}
# tails (maas stage-0 walls, NOTES/RESULTS of V0, F1, SP as summarised in VR1 NOTES step0): merge (F1 fast, 4 procs)
# 2.3-3.2 h, prepare = basis fast4 0.8-1.1 h + SP rest 613-1131 s, conservation (standard) 3.0-3.7 h
tail_maas = (2.3 + 0.8 + 613/3600 + 3.0, 3.2 + 1.1 + 1131/3600 + 3.7)
kr = min(k['ext_dec'], k['grid_dec'])
tail = dict(maas_h=[round(x, 2) for x in tail_maas], leukermeer_cpu_scaled_h=[round(x*kr, 2) for x in tail_maas],
            note='not measured on leukermeer (needs a complete output); lower bound = maas wall x leukermeer/maas CPU ratio '
                 f'{kr:.3f} (CPU-bound), upper bound = maas wall (I/O-bound)')
# wall-time scenarios: chunk phase COSMA-bound (CPU need << 16 cores, see cpu_cores_needed); tails 2 at a time
chunk_wall = (tot['stream_h_low'] + 0.3, tot['stream_h_high'] + 0.6)    # + membership/SOAP staging sharing the slots
cores_needed = round(tot['chunk_phase_cpu_h']/chunk_wall[1], 1)
per_out_arrival = (chunk_wall[0]/9, chunk_wall[1]/9)
scen = {}
for name, t_tail in (('optimistic', tail['leukermeer_cpu_scaled_h'][0]), ('central', (tail['leukermeer_cpu_scaled_h'][1] + tail['maas_h'][0])/2),
                     ('pessimistic', tail['maas_h'][1])):
    # outputs leave the chunk phase in plan order: 0077 after ~0.7 h (CPU only), then one per arrival interval
    ready = [0.7] + [0.7 + i*per_out_arrival[1] for i in range(1, 10)]
    lanes = [0.0, 0.0]
    for t in ready:
        j = lanes.index(min(lanes))
        lanes[j] = max(lanes[j], t) + t_tail
    scen[name] = dict(tail_h=round(t_tail, 2), total_wall_h=round(max(lanes), 1))
res = dict(inputs=dict(
    k_leukermeer_over_maas=k, b_bytes_per_gas_particle=b, rows_chunk17=rows17, n_gas_0077=n_gas_77, scale_n_fgas8_over_fid=scale_n,
    verify_cpu_s_per_chunk=verify_cpu, verify_peak_rss_GiB=verify_rss, build_cpu_s_per_chunk=build_cpu,
    one_build_MB_s=one_build, g3a_aggregate_MB_s=th, R_cosma_MB_s=[round(R_low, 1), round(R_high, 1)],
    membership_MB_s_2streams=memb['this_call']['MB_per_s'],
    sources=dict(k='out/fetched/{A,B}_out_0077/files/file_017.json, grid_files/gas_grid_017.json:process_cpu_seconds; out/maas_reference.json',
                 b='out/fetched/gate_B/receipts/replica/0077_017.json:transfer.bytes,num_part_this_file',
                 verify='out/fetched/gate_{A,B}/state/tasks/0077_017_verify.json:children_cpu_*',
                 throughput='out/fetched/g3/throughput_{1,2,4}.json:aggregate_MB_per_s')),
    per_output=rows, totals=tot, tail=tail, chunk_phase_wall_h=[round(x, 1) for x in chunk_wall],
    chunk_phase_cores_needed_avg=cores_needed, scenarios=scen,
    disk=dict(products_per_output_GB=59.0, products_source='stage 0: 530.6 GB kept for 9 outputs (V0 RESULTS, VR1 NOTES step0)',
              runner_extract_admission_GiB=round(2*(142.8054 + 1661.7357) + 5, 0),
              runner_admission_source='out/fetched/A_out_0077/preflight.json:uncompressed_sums_GiB,uncompressed_histograms_GiB (2x(sums+hist)+5, pipeline/lane_driver rule)',
              staged_membership_max_GB=round(4*12.8, 0), staged_soap_max_GB=round(sum(soap_cosma.values())/1e9, 1),
              replicas_max_GB=round(plan['limits']['max_replicas']*rows17*b/1e9, 1),
              scratch_peak_per_extraction_GB=round(json.loads((F/'A_out_0077'/'files'/'file_017.json').read_text())['peak_scratch_bytes']/1e9, 2)))
(V/'out'/'cost_model.json').write_text(json.dumps(res, indent=1, default=str))
print(json.dumps(dict(k=k, b=b, R=res['inputs']['R_cosma_MB_s'], totals=tot, tail=tail, chunk_wall=res['chunk_phase_wall_h'],
                      cores=cores_needed, scen=scen), indent=0, default=str))
for r in rows:
    print(r['snap'], r['policy']['particles'][:4], r['policy']['soap'][:4], r['chunk_phase_cpu_h'], r['cosma_total_GB'], r['stream_h_low'], r['stream_h_high'])
