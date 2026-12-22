"""Offline test oracles from the unmodified, archived v6 policy and Keras joint reader.

No test-time dependence on the Python replay driver. The Rust verifier can replay
these private, synthetic-game fixtures without loading TensorFlow.
"""

import argparse
import asyncio
import json
import os
from pathlib import Path
from unittest.mock import patch
import numpy as np

from servo.belief.observer import RustMageObserver
from servo.belief.shared.api import JointSampler
from servo.belief.position import UnsupportedPosition
from servo.belief.sampler import check_position
from servo.belief.schema import digest

from export import ACTORS


def reference(sampler, p):
    fc = sampler.infer(p, allow_repair=False)
    if not fc.supported:
        return None
    _, shown, _ = check_position(p, len(sampler.names))
    if p.hidden or p.known_hand or p.known_library:
        return None
    ix, w = fc.deck._distribution
    return dict(
        events=p.events.tolist(),
        board=p.board.tolist(),
        exposed=shown,
        z=fc.output.z.numpy()[0].tolist(),
        index=ix.tolist(),
        weight=w.tolist(),
        hidden=fc.output.history.numpy()[0, -1].tolist(),
        samples=[
            dict(hand=[int(c) for c in r.hand], index=int(r.list_id))
            for r in fc.sample(4, np.random.default_rng(42))
        ]
        if p.events[-1, 5]
        else [],
    )


async def main(args):
    # Playback, including its environment variables, belongs to the archived
    # match-v6 project. Only the belief reader comes from this checkout.
    from patchwork_automaton.neural.batching import InferenceBatcher
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.replay.experiment_d_training import configure_workers
    from patchwork_automaton.replay.native_playback import (
        RustNativeEncoder,
        _direct_projection,
        _json_value,
    )
    from patchwork_automaton.rl.standard_imitation import play_standard_game
    from patchwork_automaton.rl import standard_imitation as driver

    def encode(value):
        return (
            json.dumps(
                value, default=_json_value, ensure_ascii=False, allow_nan=False, separators=(',', ':')
            )
            + '\n'
        )

    os.environ.update(
        AUTOTAP_ARM='on', PATCHWORK_PAYMENT_MENU_ARM='native', PATCHWORK_STANDARD_PLAYBACK='direct'
    )
    configure_workers(
        dict(family_deck_catalog=str(args.catalog), family_deck_catalog_sha256=digest(args.catalog))
    )
    actor_sha = digest(args.actor)
    if ACTORS.get(actor_sha) != digest(args.actor.with_suffix('.manifest.json')):
        raise ValueError('unexpected weights')
    model = StandardPolicy.load(args.actor).model
    service = InferenceBatcher(model, max_batch=1, wait_ms=0)
    await service.start()
    service.set_version(1)
    sam = JointSampler.load(args.belief)
    plan = json.loads(args.schedule.read_text())
    prepare = RustNativeEncoder.prepare
    predict = service.predict
    advance = driver.SpellPaymentController.advance
    observed = driver.learning_observation
    event = None
    count = 0
    args.out.mkdir(exist_ok=False)
    try:
        with (
            (args.out / 'policy.jsonl').open('w') as a,
            (args.out / 'belief.jsonl').open('w') as b,
            (args.out / 'trajectory.jsonl').open('w') as history,
        ):
            for i in range(args.games):
                row = dict(plan[i], opponent_version=1, opponent_checkpoint_sha256=actor_sha)
                viewer = f"P{row['learner_seat']}"
                observer = RustMageObserver(viewer, sam.names, decisions=True)
                last = -1

                def track(match, player):
                    nonlocal last
                    o = observed(match, player)
                    raw = o.native
                    # Policy transcript capture is independent of reader coverage.
                    if player == viewer:
                        history.write(encode(dict(game=i, raw=raw)))
                    if player == viewer and not observer.broken:
                        try:
                            pos = observer.observe(raw)
                            if pos is not None and raw['revision'] - last >= 25:
                                sample = reference(sam, pos)
                                if sample:
                                    last = raw['revision']
                                    b.write(encode(dict(game=i, rev=last, **sample)))
                        except UnsupportedPosition:
                            pass
                    return o

                def pay(controller, match, raw, remaining):
                    actions = advance(controller, match, raw, remaining)
                    if len(actions) > 1 and not observer.broken:
                        observer.atomic_payment(start=raw['revision'], steps=len(actions))
                    return actions

                def capture(self, obs, **kw):
                    nonlocal event
                    out = prepare(self, obs, **kw)
                    after, options, context, extra, semantics, audit, groups, unique = out
                    actions = [
                        dict(x, permission=None)
                        if x.get('kind') == 'AnnounceSneak' and 'permission' not in x
                        else x
                        for _, x in options
                    ]
                    if (
                        kw.get('choices') is None
                        or kw.get('context_extra')
                        or kw.get('local_extra')
                    ):
                        event = None
                    else:
                        event = dict(
                            game=i,
                            raw=obs.native,
                            actions=[x for _, x in kw['choices']],
                            request=dict(
                                actions=actions,
                                extras=extra,
                                context=context,
                                semantics=semantics,
                                audits=audit,
                                ability_groups=groups.tolist(),
                                ability_unique=unique.tolist(),
                                raw_projection=_direct_projection(obs.native, after.native),
                            ),
                        )
                    return out

                def score(*av, **kw):
                    nonlocal count
                    y = predict(*av, **kw)
                    if event is not None:
                        a.write(encode(dict(**event, logits=y['logits'][0].tolist())))
                        count += 1
                    return y

                with (
                    patch.object(driver, 'learning_observation', track),
                    patch.object(driver.SpellPaymentController, 'advance', pay),
                    patch.object(RustNativeEncoder, 'prepare', capture),
                    patch.object(service, 'predict', score),
                ):
                    result = await asyncio.to_thread(
                        play_standard_game,
                        row,
                        model=model,
                        learner_seat=row['learner_seat'],
                        batcher=service,
                        version=1,
                        opponent_model=model,
                        opponent_batcher=service,
                        opponent_version=1,
                        opponent_sha256=actor_sha,
                        temperature=0.5,
                        staged_failure_budget=5,
                        payment_reset_limit=3,
                        combat_declaration_guard=True,
                        game_timeout=600,
                    )
                if result['status'] == 'error':
                    raise RuntimeError(result['error'])
                print(i, result['status'], count, flush=True)
    finally:
        await service.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('actor', 'catalog', 'belief', 'schedule', 'out'):
        p.add_argument('--' + k, required=True, type=Path)
    p.add_argument('--games', type=int, default=4)
    asyncio.run(main(p.parse_args()))
