"""Context shared by replay projection and live Hartford inference."""

SELECTION_DECISIONS = ('attackers', 'blockers', 'targets', 'spell_mode', 'target_counter_removal')
SELECTION_HINTS = ('minimum', 'maximum', 'selected_count', 'group_index')


def canonical_context(decision, context):
    """Exclude reply-specific hints that the live decision does not supply.

    Arena selection replies carried these values, whereas their submit replies
    did not. That missingness revealed the demonstrated response type. Use the
    same board and legal-action features for selecting and finishing instead.
    Numeric domain factorization is a separate, shared replay/runtime protocol;
    its range and prefix remain inputs to every digit choice.
    """
    result = dict(context or {})
    if decision in SELECTION_DECISIONS and not result.get('number_digit'):
        for name in SELECTION_HINTS:
            result.pop(name, None)
    return result
