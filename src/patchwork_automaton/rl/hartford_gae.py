"""Admission for the matched MC/GAE continuation of the completed diverse arm."""
import json
from pathlib import Path


PROFILES = {
    'gae-ab-v1': ('hartford-identity-gae-ab-v1', .95),
    'gae99-ab-v1': ('hartford-identity-gae99-ab-v1', .99),
}


def configure(config,args):
    from examples.train_hartford_ppo import checkpoint_hashes,checkpoint_bundle_sha256,sha256
    from .hartford_schedule import training_seed_bounds
    parent=args.fork_from.resolve()
    if args.continuation_profile not in PROFILES:
        raise ValueError('Unknown GAE continuation profile')
    experiment,lam=PROFILES[args.continuation_profile]
    estimator=args.advantage_estimator
    if args.resume:
        if args.output is None:
            raise ValueError('GAE resume requires --output to resolve the saved estimator')
        saved=json.loads((args.output/'manifest.json').read_text())['config']
        if (saved.get('continuation_profile')!=args.continuation_profile
                or saved.get('experiment')!=experiment or saved.get('gae_lambda')!=lam
                or saved.get('advantage_gamma')!=1. or saved.get('critic_target')!='terminal_outcome'):
            raise ValueError('GAE resume changed the saved continuation profile or credit assignment')
        if estimator is None:
            estimator=saved['advantage_estimator']
        elif estimator!=saved.get('advantage_estimator'):
            raise ValueError('GAE resume changed the saved advantage estimator')
    if (args.architecture!='compact-identity' or args.initialize_from is not None
            or args.initialize_from_sha256 or args.rounds!=50 or not args.skip_evaluations
            or args.opponent_recipe not in (None,'diverse') or estimator not in ('monte-carlo','gae')):
        raise ValueError('GAE comparison requires identity, diverse opponents, 50 rounds, no evaluations and an explicit estimator')
    if not args.fork_from_sha256 or checkpoint_bundle_sha256(parent)!=args.fork_from_sha256:
        raise ValueError('GAE parent checkpoint bundle hash mismatch')
    state=json.loads((parent/'state.json').read_text());previous=state['config']
    report_path=parent.parent.parent/'report.json';report=json.loads(report_path.read_text())
    if (report.get('status')!='complete' or report.get('completed_games')!=50000
            or report.get('lineage_checkpoint')!=150 or report.get('total_exposure_games')!=350000
            or report.get('checkpoints',{}).get('50')!=checkpoint_hashes(parent)
            or report.get('evaluation_games')!=0 or report.get('evaluations')
            or len(report.get('rounds',[]))!=50 or parent.name!='round-0050' or state.get('round')!=50
            or previous.get('architecture')!='compact-identity-standard-v2'
            or previous.get('opponent_recipe')!='diverse' or not previous.get('use_identity')
            or previous.get('use_rules') or not previous.get('skip_evaluations')
            or previous.get('advantage_estimator','monte-carlo')!='monte-carlo'
            or 'trainer_rng_state' not in state or not state.get('optimizer_steps')
            or not state.get('critic_optimizer_steps')):
        raise ValueError('GAE requires the completed diverse checkpoint 50 at lineage 150')
    unchanged=('learning_rate','value_learning_rate','train_batch','ppo_epochs','entropy_weight',
        'target_kl','max_state_kl','advantage_scale_floor','ppo_clip','value_max_steps',
        'critic_update_scope','critic_unroll','concurrent_updates','validation_fraction',
        'game_timeout','max_turns','max_decisions','compact_input_mib','training_decks',
        'workers','runners','inference_processes','opponent_inference_processes','playback')
    if any(config[k]!=previous[k] for k in unchanged):
        raise ValueError('GAE continuation changed another inherited training setting')
    low,high=training_seed_bounds(rounds=args.rounds,seed=args.seed)
    prior_low,prior_high=training_seed_bounds(rounds=previous['rounds'],seed=previous['seed'])
    if not (high<prior_low or low>prior_high):
        raise ValueError('GAE continuation reuses parent collection seeds')
    opponents=previous['fork']['external_opponents']
    if set(opponents)!={'1025','1050','1075'}:
        raise ValueError('GAE requires the unchanged identity 25/50/75 opponent bank')
    for version,opponent in opponents.items():
        path=Path(opponent['path']);old=json.loads((path/'state.json').read_text())
        if (checkpoint_hashes(path)!=opponent['hashes'] or old.get('round')!=int(version)-1000
                or old['config'].get('architecture')!='compact-identity-standard-v2'):
            raise ValueError('Pinned historical identity opponent changed')
    config.update(experiment=experiment,continuation_profile=args.continuation_profile,
        architecture='compact-identity-standard-v2',input_representation='sparse-identity-standard-v2',
        initialization='continue_full_identity_checkpoint',identity_width=16,use_identity=True,use_rules=False,
        weight_seed=previous['weight_seed'],opponent_recipe='diverse',opponent_mode='fork_diverse',
        advantage_estimator=estimator,gae_lambda=lam,advantage_gamma=1.,critic_target='terminal_outcome',
        fork=dict(parent_checkpoint=str(parent),parent_hashes=checkpoint_hashes(parent),
            parent_bundle_sha256=args.fork_from_sha256,parent_round=50,parent_lineage_checkpoint=150,
            parent_report=str(report_path),parent_report_sha256=sha256(report_path),
            parent_new_collection_games=50000,parent_total_exposure_games=350000,external_opponents=opponents))
    return config
