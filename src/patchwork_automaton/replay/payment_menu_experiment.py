"""Menu treatment and audit for matched frozen-policy evaluation."""
import os


OPTIONAL_SPELL_DECISIONS = frozenset({
    'bargain', 'kicker', 'offspring', 'blight_intent', 'teamwork_intent', 'evidence_intent',
})


def configuration():
    arm = os.environ['PATCHWORK_PAYMENT_MENU_ARM']
    if arm not in ('legacy', 'native'):
        raise ValueError('Expected PATCHWORK_PAYMENT_MENU_ARM=legacy or native')
    if os.environ.get('AUTOTAP_ARM', 'on') != 'on':
        raise ValueError('Both menu arms use automatic spell payment')
    return {'arm': arm, 'proposal_affordability': arm == 'native', 'python_priority_filter': arm == 'legacy'}


def check_view(raw, enabled):
    if raw.get('proposal_affordability', False) is not enabled:
        raise RuntimeError('Native observation disagrees with the scheduled affordability setting')


def optional_paid(action):
    kind = action['kind']
    if kind in ('DeclareBargain', 'ChooseKicker', 'ChooseOffspring', 'ChooseBlight', 'ChooseTeamwork'):
        return action['pay']
    if kind == 'ChooseBargain':
        return action['sacrifice'] is not None
    if kind == 'ChooseCollectEvidence':
        return action['collect']
    return None


def record_optional_menu(raw, counts):
    decision = raw['decision']
    if decision not in OPTIONAL_SPELL_DECISIONS:
        return
    choices = {optional_paid(action) for action in raw['actions']}
    if False in choices:
        availability = 'paid_offered' if True in choices else 'decline_only'
        counts[f'{decision}.{availability}'] += 1
