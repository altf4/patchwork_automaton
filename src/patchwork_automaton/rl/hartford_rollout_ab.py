"""Continue one compact checkpoint with 1K or 5K games per PPO round."""
import json
from pathlib import Path

from .hartford_ab import HISTORICAL_VERSIONS, training_schedule
from .hartford_schedule import training_seed_bounds


PROFILE = 'rollout-ab-v1'
ARM_SIZES = {'control': 1000, 'large': 5000}
GAMES_PER_ARM = 50000
PACKED_INPUT_MIB = 1024
PARENT_LINEAGE = 200
PARENT_EXPOSURE = 400000
PARENT_POLICY_SHA256 = 'de41ec2af6e6582d34a2e6cdc5f31557eee39910391dd48cd4e630a9025cadd5'


def rollout_schedule(deck_ids, config, round_id):
    """Group identical 1K schedule blocks under the round's frozen policy."""
    games = config['games_per_round']
    if (games not in ARM_SIZES.values() or config['rounds'] * games != GAMES_PER_ARM
            or not 1 <= round_id <= config['rounds'] or config['opponent_recipe'] != 'diverse'):
        raise ValueError('Invalid rollout comparison schedule')
    blocks_per_round = games // 1000
    first = (round_id - 1) * blocks_per_round + 1
    version = round_id - 1
    rows = []
    for block in range(first, first + blocks_per_round):
        block_rows = training_schedule(deck_ids, round_id=block, seed=config['seed'], recipe='diverse')
        for row in block_rows:
            row['behavior_version'] = version
            if row['opponent_version'] == block - 1:
                row['opponent_version'] = version
        rows.extend(block_rows)
    return rows


def configure(config, args):
    """Admit the selected completed control with its exact training state."""
    from examples.train_hartford_ppo import checkpoint_bundle_sha256, checkpoint_hashes, sha256

    size = args.games_per_round
    if (args.architecture != 'compact-identity' or args.initialize_from is not None
            or args.initialize_from_sha256 or size not in ARM_SIZES.values()
            or args.rounds * size != GAMES_PER_ARM or not args.skip_evaluations
            or args.opponent_recipe not in (None, 'diverse')
            or args.advantage_estimator not in (None, 'monte-carlo')
            or config['compact_input_mib'] != PACKED_INPUT_MIB):
        raise ValueError('Rollout A/B requires compact identity, MC, diverse opponents, 50K games and the shared input budget')

    parent = args.fork_from.resolve()
    hashes = checkpoint_hashes(parent)
    if (hashes['policy.keras'] != PARENT_POLICY_SHA256
            or not args.fork_from_sha256 or checkpoint_bundle_sha256(parent) != args.fork_from_sha256):
        raise ValueError('Rollout A/B parent policy or checkpoint bundle changed')
    state = json.loads((parent / 'state.json').read_text())
    previous = state['config']
    report_path = parent.parent.parent / 'report.json'
    report = json.loads(report_path.read_text())
    if (parent.name != 'round-0050' or state['round'] != 50 or report['status'] != 'complete'
            or report['completed_games'] != 50000 or len(report['rounds']) != 50
            or report['checkpoints']['50'] != hashes or report['rounds'][-1] != state['round_result']
            or report['config'] != previous or report['lineage_checkpoint'] != PARENT_LINEAGE
            or report['total_exposure_games'] != PARENT_EXPOSURE
            or previous.get('attention_arm') != 'control'
            or previous['architecture'] != 'compact-identity-standard-v2'
            or previous['opponent_recipe'] != 'diverse' or not previous['skip_evaluations']
            or previous['advantage_estimator'] != 'monte-carlo' or not previous['use_identity']
            or previous['use_rules'] or report['evaluation_games'] != 0 or report['evaluations']
            or not state.get('optimizer_steps') or not state.get('critic_optimizer_steps')
            or not state.get('trainer_rng_state')):
        raise ValueError('Rollout A/B requires the completed compact control at 400K exposure')

    unchanged = ('learning_rate', 'value_learning_rate', 'train_batch', 'ppo_epochs', 'entropy_weight',
                 'target_kl', 'max_state_kl', 'advantage_scale_floor', 'ppo_clip', 'value_max_steps',
                 'critic_update_scope', 'critic_unroll', 'concurrent_updates', 'validation_fraction',
                 'game_timeout', 'max_turns', 'max_decisions', 'training_decks', 'workers', 'runners',
                 'inference_processes', 'opponent_inference_processes', 'playback', 'update_timeout',
                 'action_selection', 'collection_mode')
    if any(config[key] != previous[key] for key in unchanged):
        raise ValueError('Rollout A/B changed another inherited training setting')
    low, high = training_seed_bounds(rounds=50, seed=config['seed'])
    old_low, old_high = training_seed_bounds(rounds=50, seed=previous['seed'])
    if max(low, old_low) <= min(high, old_high):
        raise ValueError('Rollout A/B collection overlaps the parent seed range')

    opponents = previous['fork']['external_opponents']
    if set(opponents) != set(map(str, HISTORICAL_VERSIONS)):
        raise ValueError('The pinned identity 25/50/75 opponent bank is required')
    for version, opponent in opponents.items():
        path = Path(opponent['path'])
        saved = json.loads((path / 'state.json').read_text())
        if (checkpoint_hashes(path) != opponent['hashes'] or saved['round'] != int(version) - 1000
                or saved['config']['architecture'] != previous['architecture']):
            raise ValueError(f'Historical identity opponent {version} changed')

    config.update(experiment='hartford-identity-rollout-ab-v1', continuation_profile=PROFILE,
                  architecture=previous['architecture'], input_representation=previous['input_representation'],
                  initialization='continue_full_identity_checkpoint', identity_width=previous['identity_width'],
                  use_identity=True, use_rules=False, weight_seed=previous['weight_seed'],
                  opponent_recipe='diverse', opponent_mode='fork_diverse', advantage_estimator='monte-carlo',
                  gae_lambda=previous['gae_lambda'], advantage_gamma=1., critic_target='terminal_outcome',
                  value_max_steps=previous['value_max_steps'] * (size // 1000),
                  fork=dict(parent_checkpoint=str(parent), parent_hashes=hashes,
                            parent_bundle_sha256=args.fork_from_sha256, parent_round=50,
                            parent_lineage_checkpoint=PARENT_LINEAGE, parent_report=str(report_path),
                            parent_report_sha256=sha256(report_path), parent_new_collection_games=50000,
                            parent_total_exposure_games=PARENT_EXPOSURE, external_opponents=opponents))
    return config
