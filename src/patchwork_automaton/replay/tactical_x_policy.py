"""Supervise and score the deployed decimal decoder for a complete native X domain."""
import numpy as np

from .hartford_native_policy import factored_response
from .tactical_spells import MECHANICAL_ACTIONS


def x_factors(encoder, view, label):
    """Build the union of all optimal decoder paths, preserving shared prefixes."""
    options = [o for o in view.decision.options if o.kind != 'finite']
    domain = label['x_domain']
    if (len(options) != 1 or options[0].id != 'domain:x_choice'
            or domain != {'minimum': 0, 'maximum': 2**32 - 1}
            or list(options[0].constraints.get('intervals', ())) != [domain]
            or options[0].constraints.get('values')):
        raise ValueError('Unexpected factored X domain')
    accepted = label['accepted_actions']
    if not accepted or any(a.get('kind') != 'ChooseX' or type(a.get('value')) is not int
                           or not 0 <= a['value'] <= domain['maximum'] for a in accepted):
        raise ValueError('Invalid optimal X amount')
    nodes = {}

    class Teacher:
        allow_concede = encoder.allow_concede

        def encode(self, obs, *, choices, **extra):
            # Ask the actual production decoder for its digit menu and context.
            self.choices = choices
            self.context = extra.get('context_extra', {})
            return encoder.encode(obs, choices=choices, **extra)

    teacher = Teacher()
    for value in sorted({a['value'] for a in accepted}):
        path = ()

        def select(encoded):
            nonlocal path
            actions = [action for _, action in teacher.choices]
            context = teacher.context
            if context.get('number_digit'):
                digit = (value // 10 ** (context['remaining_digits'] - 1)) % 10
                chosen = next(i for i, a in enumerate(actions) if a['value'] == digit)
                eligible = np.ones(len(actions), bool)
            else:
                chosen = next(i for i, a in enumerate(actions) if a == {'kind': 'ChooseX', 'value': None})
                if any(a['kind'] != 'ChooseX' and a['kind'] not in MECHANICAL_ACTIONS for a in actions):
                    raise ValueError('Unverified finite alternative to factored X')
                eligible = np.array([a['kind'] == 'ChooseX' for a in actions], bool)
            if path not in nodes:
                nodes[path] = encoded.arrays['_compact'], np.zeros(len(actions), bool), eligible
            nodes[path][1][chosen] = True
            path += (chosen,)
            return chosen

        response = factored_response(teacher, view, select)
        if response.option != options[0].id or response.value != value:
            raise ValueError('Replayed decoder did not produce the exact accepted amount')
    return nodes


def joint_x_score(nodes):
    """Sum the exact probabilities of all accepted leaves in the prefix tree."""
    mass = {}
    for path in sorted(nodes, key=len, reverse=True):
        positive, probability, strategic = nodes[path]
        full_mass = strategic_mass = 0.
        greedy = int(np.argmax(probability))
        greedy_ok = False
        for choice in np.flatnonzero(positive):
            descendant = mass.get(path + (int(choice),), (1., 1., True))
            full_mass += probability[choice] * descendant[0]
            strategic_mass += strategic[choice] * descendant[1]
            greedy_ok |= choice == greedy and descendant[2]
        mass[path] = float(full_mass), float(strategic_mass), bool(greedy_ok)
    return mass[()]
