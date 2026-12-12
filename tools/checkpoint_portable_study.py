#!/usr/bin/env python3
"""Checkpoint translation and manuscript together; research stays local."""
import argparse
import datetime
import hashlib
import json
import subprocess
from pathlib import Path
from study_evidence import effective_config

parser = argparse.ArgumentParser()
parser.add_argument('--complete', action='store_true')
parser.add_argument('--roofline-active', action='store_true',
                    help='Checkpoint the active V100 profiling campaign separately from translation completion.')
parser.add_argument('--population',type=int,choices=[300,447,537],default=537 if (Path(__file__).resolve().parents[1]/'.porting-state/portable_julia/batch_537.json').exists() else 447 if (Path(__file__).resolve().parents[1]/'.porting-state/portable_julia/batch_447.json').exists() else 300)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
state = root / '.porting-state'
paper = root / '2026-PASC-Hecbench-Julia-paper'
local = state / 'portable_julia'

def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default

def git(path, *argv):
    return subprocess.check_output(['git', *argv], cwd=path, text=True).strip()

cohort_path = local / f'batch_{args.population}.json'
if not cohort_path.exists():
    cohort_path = local / 'batch_100.json'
cohort = read(cohort_path)
target = cohort['target_benchmarks']
selected = set(cohort['benchmarks'])
adjudications = read(paper / 'research/data/adjudications.json', {})
dispositions = read(paper / 'research/data/configuration_dispositions.json', {})
records = {}
for path in sorted((local / 'runs').glob('*/result.json')):
    d = read(path)
    if d['benchmark'] not in selected or adjudications.get(d['run_id'], {}).get('exclude_from_performance'):
        continue
    if not any(d.get('variant_verified', {}).values()):
        continue
    config = effective_config(path,read(path.with_name('config.json')))
    if d['benchmark'] in cohort.get('new_benchmarks',[]) and config.get('exclude_from_aggregate',False):
        continue  # Keep reviewed invalid prospective mappings out of accepted counts.
    cid = d.get('configuration_id') or config['configuration_id']
    records[(d['benchmark'], cid)] = {
        'benchmark': d['benchmark'], 'configuration_id': cid,
        'numerical_agreement_kind':config.get('numerical_agreement_kind','declared_numeric_artifact_contract'),
        'run_id': d['run_id'], 'variants': d['variant_verified'],
        'matched_performance_valid': d.get('matched_performance_valid', False),
        'native_reference_repaired': bool(config.get('native_reference_repaired')),
        'verification_contract_revised': bool(config.get('verification_contract_revised')),
        'native_behavior_known_scientific_defect': bool(config.get('native_behavior_known_scientific_defect')),
        'configuration_classification_adjudication': config.get('configuration_classification_adjudication'),
        'hardware_stratum': 'single_v100' if str(config.get('gpu',6))=='6' else 'multiple_or_other_devices',
        'untouched_single_gpu_aggregate_eligible': config.get('numerical_agreement_kind')!='no_numerical_outputs_execution_only' and str(config.get('gpu',6))=='6' and not config.get('native_reference_repaired') and not config.get('verification_contract_revised') and not config.get('exclude_from_aggregate',False) and not config.get('exclude_untouched_native_aggregates',False) and not config.get('exclude_from_scientific_fidelity_aggregates',False) and not config.get('native_behavior_known_scientific_defect',False),
        'role': dispositions.get(cid, {}).get('role', config.get('configuration_role','primary')),
        'references_agree': d.get('reference_agreement'),
        'result': str(path.relative_to(root)),
        'result_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'models': {k: {'source_hash': m.get('source_hash'),
                       'trials_seconds': [t.get('time_seconds') for t in m.get('trials', [])],
                       'trials_correct': [t.get('correct') for t in m.get('trials', [])],
                       'mean_last_four_seconds': m.get('mean_seconds')}
                   for k, m in d['models'].items()}}
execution_only_records = [r for r in records.values() if r['role'] in ['primary','corrected_reference_secondary'] and r['numerical_agreement_kind']=='no_numerical_outputs_execution_only']
accepted_records = [r for r in records.values() if r['role'] in ['primary','corrected_reference_secondary'] and r['numerical_agreement_kind']!='no_numerical_outputs_execution_only']
pairs = len({r['benchmark'] for r in accepted_records if r['matched_performance_valid']})
versions = {k: len({r['benchmark'] for r in accepted_records if r['variants'].get(k)})
            for k in ['ka', 'jacc']}
strata = {
    'revised_acceptance_contract_names': len({r['benchmark'] for r in accepted_records if r['matched_performance_valid'] and r['verification_contract_revised']}),
    'known_native_scientific_defect_names': len({r['benchmark'] for r in accepted_records if r['matched_performance_valid'] and r['native_behavior_known_scientific_defect']}),
    'corrected_native_reference_names': len({r['benchmark'] for r in accepted_records if r['matched_performance_valid'] and r['native_reference_repaired']}),
    'multiple_or_other_device_names': len({r['benchmark'] for r in accepted_records if r['matched_performance_valid'] and r['hardware_stratum']!='single_v100'}),
    'untouched_native_single_gpu_names': len({r['benchmark'] for r in accepted_records if r['matched_performance_valid'] and r['untouched_single_gpu_aggregate_eligible']})}
stratum_memberships = {
    'revised_acceptance_contract_names': {r['benchmark'] for r in accepted_records if r['matched_performance_valid'] and r['verification_contract_revised']},
    'known_native_scientific_defect_names': {r['benchmark'] for r in accepted_records if r['matched_performance_valid'] and r['native_behavior_known_scientific_defect']},
    'corrected_native_reference_names': {r['benchmark'] for r in accepted_records if r['matched_performance_valid'] and r['native_reference_repaired']},
    'multiple_or_other_device_names': {r['benchmark'] for r in accepted_records if r['matched_performance_valid'] and r['hardware_stratum']!='single_v100'},
    'untouched_native_single_gpu_names': {r['benchmark'] for r in accepted_records if r['matched_performance_valid'] and r['untouched_single_gpu_aggregate_eligible']}}
strata_overlaps = {b:[name for name,names in stratum_memberships.items() if b in names]
                   for b in sorted(set().union(*stratum_memberships.values()))
                   if sum(b in names for names in stratum_memberships.values())>1}
strata_interpretation = {'strata_counts_are_additive':not bool(strata_overlaps),
    'names_in_multiple_strata':strata_overlaps,
    'meaning':'A benchmark may have both an untouched base and a corrected configuration. These counts describe names with each kind of evidence; sum is not a disjoint benchmark census. Matched total is a distinct-name union.'}
# Preserve only activity marker identities and state, never cumulative counters or stream paths.
usage_segments=[]
for marker_file in sorted((local/'usage_boundaries_300').glob('*/*.jsonl')):
    events=[]
    for line in marker_file.read_text().splitlines():
        try: events.append(json.loads(line))
        except ValueError: continue  # A worker can be appending its final line.
    closed={e.get('begin_event_id') for e in events if e.get('boundary') in ['end','abandon']}
    for e in events:
        if e.get('boundary')=='begin' and e.get('event_id') not in closed:
            usage_segments.append({'benchmark':marker_file.parent.name,
                'agent':e.get('agent'),'implementation_model':e.get('implementation_model'),
                'phase':e.get('phase'),'event_id':e.get('event_id'),
                'source_identity_sha256':e.get('source_identity_sha256'),
                'recorded_at':e.get('recorded_at'),'path':str(marker_file.relative_to(root)),
                'resume_action':'Continue only within same registered stream identity; otherwise abandon with reason and unknown cost, then begin a new prospective segment.'})
heads = {k: git(p, 'rev-parse', 'HEAD') for k, p in [('source', root), ('paper', paper)]}
roofline_path = root/'ontology/studies/v100_roofline_537'
roofline_snapshot = None
if args.roofline_active:
    if args.population != 537:
        raise SystemExit('The active roofline campaign uses the explicit 537-name population.')
    roofline_snapshot = {
        'protocol': 'ontology/studies/v100_roofline_537/protocol.json',
        'protocol_sha256': hashlib.sha256((roofline_path/'protocol.json').read_bytes()).hexdigest(),
        'progress': read(roofline_path/'PROGRESS.json', {}),
        'active_work': read(local/'active_work_537.json', {}).get('roofline_campaign', {}),
        'resume': 'Inspect the active collector session/PID, device processes and lock before launching. Preserve finished raw profiles; summarize only finished attempts. Continue blocked-plan/ROI/precision review. Inventory and partial kernel samples do not complete the campaign.',
        'primary_timing_protocol': 'five_trials_last_four_v1_unchanged',
        'translation_completion_is_separate': True}
now = datetime.datetime.now(datetime.timezone.utc)
stamp = now.strftime('%Y%m%dT%H%M%S%fZ')
status = f'active_{target}_benchmark_expansion'
if args.complete:
    # Census completion includes evidence-backed unavailable outcomes; it never
    # converts these outcomes to passing ports or relaxes any verification check.
    registry=root/f'ontology/studies/julia_abstractions_{target}'
    passing={'conditionally_verified_revised_acceptance_contract','verified_named_configuration','conditionally_verified_native_reference_repaired','verified_native_behavior_known_scientific_defect','execution_only_verified'}
    unavailable={'hardware_blocked','environment_blocked','reference_blocked','feature_unsupported','failed'}
    unfinished=[]
    for b in sorted(selected):
        domain=read(registry/'domains'/(b+'.json'),{})
        if 'provisional' in domain.get('scientific_intent',{}).get('review_status','provisional'):
            unfinished.append(b+':scientific_intent')
        for model in ['cuda_jl','ka','jacc']:
            record=read(registry/'implementations'/b/(model+'.json'),{})
            outcome=record.get('status')
            explicit=read(local/'status_300'/b/(model+'.json'),{})
            if outcome in passing and record.get('configurations'):continue
            if outcome in unavailable and explicit.get('terminal_adjudication') is True and explicit.get('repair_or_limitation_review_completed') is True and explicit.get('evidence'):continue
            unfinished.append(b+':'+model+':'+str(outcome))
    if unfinished:raise SystemExit('Incomplete census assessments: '+', '.join(unfinished[:25]))
    audit = read(paper / ('research/data/numerical_contract_audit.json' if target==300 else f'research/data/numerical_contract_audit_{target}.json'))
    if audit['summary']['hard_issue_count'] or audit['summary']['audited_benchmarks']!=pairs:
        raise SystemExit('Refresh the full numerical evidence audit before completing the census.')
    if not (paper / 'build/main.pdf').is_file():raise SystemExit('Paper PDF missing.')
    status = f'complete_{target}_assessments_manuscript_review_ready'
if args.roofline_active:
    status = f'active_v100_roofline_{target}_translation_assessments_separate'
payload = {
    'created_at': now.isoformat(), 'status': status, 'heads': heads,
    'instruction_hashes': {n: hashlib.sha256((root/n).read_bytes()).hexdigest()
                           for n in ['agent_instruction/AGENT_INSTRUCTIONS_CODEX_Julia.md', 'agent_instruction/JULIA_CORRECTNESS_CHECK.md', 'agent_instruction/paper_writing.md']},
    'cohort': str(cohort_path.relative_to(root)), 'target_benchmarks': target,
    'frozen_baseline': str((local/f'baseline_{target}.json').relative_to(root)),
    'verified_matched_benchmarks': pairs, 'verified_portable_versions': versions,
    'accepted_all_four_named_contract_names': pairs + len({r['benchmark'] for r in execution_only_records if r['matched_performance_valid']}),
    'accepted_all_four_named_contract_scope': 'Includes numerical, property and execution-only names. Legacy matched/accepted counters exclude execution-only names and are separately explained.',
    'execution_only_portable_versions':{k:len({r['benchmark'] for r in execution_only_records if r['variants'].get(k)}) for k in ['ka','jacc']},
    'accepted_configuration_role_counts':{role:sum(r['role']==role for r in accepted_records) for role in ['primary','corrected_reference_secondary']},
    'verification_strata': strata, 'verification_strata_interpretation':strata_interpretation, 'matched_count_includes_conditional_and_multigpu': True,
    'execution_only_validated_names':sorted({r['benchmark'] for r in execution_only_records if r['matched_performance_valid']}),
    'explicit_property_equivalence_names':sorted({r['benchmark'] for r in accepted_records if r['matched_performance_valid'] and r['numerical_agreement_kind']=='property_equivalence_not_identical_raw_values'}),
    'matched_counter_meaning':'Four-model accepted named numerical/property contracts; property equivalence is not identical raw values. No-output execution-only cases excluded and listed separately.',
    'ownership': cohort.get('ownership', {}), 'all_configuration_evidence': list(records.values()),
    'active_work': read(local/f'active_work_{target}.json', {}),
    'active_work_path': str((local/f'active_work_{target}.json').relative_to(root)),
    'roofline_campaign': roofline_snapshot,
    'model_status_inventory': str((local/f'study_{target}_status.json').relative_to(root)),
    'open_prospective_usage_segments': usage_segments,
    'usage_meter_resume': 'Run tools/register_translation_usage.py for this session. Never subtract across stream identities or retrospectively allocate old counters.',
    'dirty_files': {k: git(p, 'status', '--short') for k,p in [('source',root),('paper',paper)]},
    'next_translation': ('Completed frozen cohort assessment: preserve matched/conditional/known-defect/unavailable outcomes; no automatic reruns.' if args.complete else f'Continue active{target}-name ownerqueues: native readiness, CUDAjl then KA/JACC for newnames; preserve frozen447. Root commits eachverifiedversion separately.'),
    'next_paper': ('Review-ready draft: supply author/publication metadata and perform final venue submission checks; consult active_work for the current artifact release and reproduction receipts.' if args.complete else 'Review scientific domains and per-model ontology/failures, update honest current counts and domain-scientist RQs. Build publication files when ready.'),
    'local_only_research': True,
    'paper_build_artifact': {'path':str((paper/'build/main.pdf').relative_to(root)),
        'sha256':hashlib.sha256((paper/'build/main.pdf').read_bytes()).hexdigest() if (paper/'build/main.pdf').exists() else None,
        'sources_newer_than_pdf':[str(p.relative_to(paper)) for p in [paper/'main.tex',paper/'references.bib',*paper.glob('sections/**/*.tex'),*paper.glob('figures/*.tex'),*paper.glob('figures/*.pdf')] if p.exists() and (not (paper/'build/main.pdf').exists() or p.stat().st_mtime>(paper/'build/main.pdf').stat().st_mtime)],
        'scope':'File hash and source freshness, not a submission or full build-quality certification.'},
    'resume_notes': [
        'Read the current authority at the TOP of all three guides, then this checkpoint. Completed100 stop notes are superseded.',
        'Preserve unrelated deleted AGENT_INSTRUCTIONS_CODEX.md and md5hash caches. Root alone stages source commits.',
        'GPU6 runs are serialized by /tmp/hecbench-julia-study-gpu.lock; discover active worker/model logs before launching.',
        'Five trials, all correctness checks retained; exclude trial1 time and average trials2–5. No preferred reruns.',
        'Historic300 PASS labels are not strengthened verification. Unknown costs and unreviewed scientific annotations stay unknown.',
        'Research data/scripts/checkpoints stay local and ignored. Paper GitHub/Overleaf contains publication files only.',
        'Interpret implementation models cuda_jl/ka/jacc separately from Julia language/package release identifiers.']}
if args.roofline_active:
    payload['next_translation'] = 'Preserve completed translation assessments and frozen correctness/timing evidence; current work is profiling, not port translation.'
    payload['next_paper'] = 'Continue the V100 campaign, source/ROI/precision review, per-version scientific ontology analysis and explicit missingness. Do not present partial samples as completed whole-benchmark analysis.'
folder = paper/'research/checkpoints'
folder.mkdir(parents=True, exist_ok=True)
out = folder/('checkpoint_'+stamp+'.md')
out.write_text('# Translation and scientific-paper checkpoint\n\n'
               f'{pairs}/{target} matched benchmark pairs. Status: {status}.\n\n'
               'This expansion supersedes historical complete100 checkpoints. No new success is implied by a target count.\n\n```json\n'
               + json.dumps(payload, indent=2)+'\n```\n')
latest = {'checkpoint_id': stamp, 'path': str(out.relative_to(root)),
          'created_at': now.isoformat(), 'status': status, 'verified_pairs': pairs,
          'accepted_contract_names':pairs,
          'accepted_all_four_named_contract_names':payload['accepted_all_four_named_contract_names'],
          'accepted_all_four_named_contract_scope':payload['accepted_all_four_named_contract_scope'],
          'matched_counter_meaning':payload['matched_counter_meaning'],
          'explicitly_tagged_property_equivalence_names':payload['explicit_property_equivalence_names'],
          'execution_only_validated_names':payload['execution_only_validated_names'],
          'verified_portable_versions': versions,
    'execution_only_portable_versions':{k:len({r['benchmark'] for r in execution_only_records if r['variants'].get(k)}) for k in ['ka','jacc']}, 'target_pairs': target,
          'verification_strata': strata, 'verification_strata_interpretation':strata_interpretation, 'matched_count_includes_conditional_and_multigpu': True,
          'performance_protocol': 'five_trials_last_four_v1',
          'source_head': heads['source'], 'paper_head': heads['paper']}
if args.roofline_active:
    latest['roofline_campaign'] = roofline_snapshot
tmp = folder/'LATEST.json.tmp'
tmp.write_text(json.dumps(latest, indent=2)+'\n')
tmp.replace(folder/'LATEST.json')
# A small tracked-source pointer can be committed without shipping research logs.
summary = (roofline_path/'CHECKPOINT.json' if args.roofline_active else
           root/f'ontology/studies/julia_abstractions_{target}/PROGRESS.json')
summary.parent.mkdir(parents=True, exist_ok=True)
summary.write_text(json.dumps(latest, indent=2)+'\n')
print(json.dumps(latest))
