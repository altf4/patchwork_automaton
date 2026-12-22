"""Context for live Hartford inference."""

SELECTION_DECISIONS = ('attackers', 'blockers', 'targets', 'spell_mode', 'target_counter_removal')
SELECTION_HINTS = ('minimum', 'maximum', 'selected_count', 'group_index')


def canonical_context(decision, context):
    """Keep selection and submit inputs consistent, preserving digit prefixes."""
    result = dict(context or {})
    if decision in SELECTION_DECISIONS and not result.get('number_digit'):
        for name in SELECTION_HINTS:
            result.pop(name, None)
    return result
