from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

from patchwork_automaton.replay.decklist_import import eligible_games

SHA = 'a' * 64


class DecklistReplayTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(match_id='m', game_number=1, seat=1, game_state_id=n, decision_cursor=[n*10,1], block_index=n*10+1,
                          quality=dict(state_id_matches=True, state_complete=True)) for n in (1, 4, 6, 8)]
        hand = lambda *objs: [dict(owner=owner, viewers=viewers, origin=origin, visible_ref=i, identity='Forest')
                              for i, owner, viewers, origin in objs]
        registration = dict(source_sha256=SHA, record='game-one deck submission', mainboard=[['Forest',4]])
        history = dict(source_sha256=SHA, from_opening=True, through_state_id=10, events=[])
        self.evidence = { (SHA,'m',1): dict(capture_sha256=SHA, registrations={'1':registration,'2':registration},
            histories={'1':dict(history, events=[
                dict(game_state_id=2, source_cursor=[20,1], objects=hand((1, 2, [2], 'starting_mainboard'))),
                dict(game_state_id=4, source_cursor=[40,1], objects=hand((3, 2, [1], 'starting_mainboard'),
                     (6, 1, [1], 'starting_mainboard'), (9, 2, [1], 'generated'))),
                dict(game_state_id=6, source_cursor=[60,1], objects=hand((15, 2, [1], 'starting_mainboard'))),
                dict(game_state_id=8, source_cursor=[80,1], objects=hand((7, 2, [1], 'starting_mainboard'),
                                                    (8, 2, [1], 'starting_mainboard')))]), '2':history})}
        self.encoder = Mock(cards=['Forest'], deck_identity_id=lambda name: int(name=='Forest'))

    def eligible(self, evidence):
        return eligible_games(evidence, {'sha256': SHA}, self.rows, self.encoder)

    def test_only_pre_decision_viewer_evidence_reaches_packing(self):
        games, counts = self.eligible(self.evidence)
        self.assertEqual(counts, {'decklist_games_eligible':1})
        game = games['m',1]
        self.assertEqual([game.view(row,'C')['opponent']['cards'] for row in self.rows],
                         [[], [('Forest',1)], [('Forest',1)], [('Forest',2)]])
        earlier = dict(self.rows[-1], decision_cursor=[80,0])
        self.assertEqual(game.view(earlier, 'C')['opponent']['cards'], [('Forest',1)])
        self.assertEqual(game.view(dict(self.rows[-1], seat=2),'C')['opponent']['cards'], [])
        self.assertEqual(game.view(self.rows[0],'B')['opponent']['cards'], [('Forest',4)])
        self.assertEqual(game.view(self.rows[-1],'Control')['own']['cards'], [])
        self.assertEqual(game.view(self.rows[-1],'A')['opponent']['cards'], [])

    def test_one_incomplete_history_excludes_whole_game_for_every_arm(self):
        for mutation in ('from_opening', 'through_state_id', 'source_sha256'):
            evidence = deepcopy(self.evidence)
            item = evidence[SHA,'m',1]['histories']['1']
            item[mutation] = {'from_opening': False, 'through_state_id': 2, 'source_sha256': ''}[mutation]
            games, counts = self.eligible(evidence)
            self.assertEqual(games,{})
            self.assertEqual(counts['decklist_games_excluded:invalid_registration_or_histories'],1)
        games, counts = self.eligible({})
        self.assertFalse(games)
        self.assertEqual(counts['decklist_games_excluded:missing_registration_or_histories'],1)

    def test_arena_captures_state_at_prompt_when_state_id_is_reused(self):
        from patchwork_automaton.replay.arena_native import extract_replay
        state = dict(gameInfo=dict(matchID='m',gameNumber=1), gameStateId=8, type='GameStateType_Full',
                     players=[dict(systemSeatNumber=1, lifeTotal=20)])
        room = dict(reservedPlayers=[dict(systemSeatId=1, userId='me')], matchId='m')
        messages = [dict(gameStateMessage=state), dict(gameStateId=8, msgId=19, systemSeatIds=[1]),
                    dict(gameStateMessage=dict(state,players=[dict(systemSeatNumber=1, lifeTotal=12)]))]
        blocks = [('MatchGameRoomStateChangedEvent', dict(matchGameRoomStateChangedEvent=dict(
                    gameRoomInfo=dict(gameRoomConfig=room)))),
                  ('GreToClientEvent', dict(greToClientEvent=dict(greToClientMessages=messages))),
                  ('ClientToGreMessage', dict(payload=dict(respId=19, gameStateId=8, type='ClientMessageType_GroupResp')))]
        log = ''.join('[UnityCrossThreadLogger] test: ' + name + '\n' + json.dumps(body) + '\n' for name,body in blocks)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'capture.json.gz'
            with gzip.open(path, 'wt') as f:
                json.dump(dict(log=log,playerId='me'), f)
            doc = extract_replay(path)
        row, = doc['responses']
        self.assertEqual(row['decision_cursor'], (1,1))
        self.assertEqual(doc['observations'][row['observation']]['players'][0]['lifeTotal'], 20)

    def test_reference_cache_admits_the_same_games_and_rechecks_packed_evidence(self):
        import numpy as np
        from patchwork_automaton.replay.cache_hartford_native import main
        from patchwork_automaton.replay.train_hartford_native import checked_dataset
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prompt = dict(declareAttackersReq=dict(qualifiedAttackers=[
                dict(attackerInstanceId=10, legalDamageRecipients=[dict(playerSystemSeatId=2)])]))
            typ = 'ClientMessageType_SubmitAttackersReq'
            sources, sidecar = [], []
            with (root/'arena-native-replays.jsonl.gz').open('wb') as archive:
                for i in range(3):
                    row = dict(self.rows[-1], match_id=str(i), index=0, response_type=typ,
                               response=dict(type=typ), observation=0, prompt=0)
                    next_game = dict(row, index=1, quality={}, game_state_id=99,
                                     response_type='ClientMessageType_SubmitDeckResp')
                    doc = dict(responses=[row,next_game], prompts=[prompt], observations=[{}])
                    blob = gzip.compress(json.dumps(doc).encode())
                    sources.append(dict(index=i, records=2, sha256=SHA, archive_offset=archive.tell(), archive_bytes=len(blob)))
                    archive.write(blob)
                    if i < 2:
                        sidecar.append(dict(self.evidence[SHA,'m',1], capture_sha256=SHA,
                                            match_id=str(i), game_number=1, version=1))
            with gzip.open(root/'captures.jsonl.gz','wt') as f:
                f.writelines(json.dumps(s) + '\n' for s in sources)
            with gzip.open(root/'arena-card-map.json.gz','wt') as f:
                json.dump({}, f)
            np.save(root/'capture_partitions.npy', np.array([0,1,0]))
            (root/'dataset.json').write_text(json.dumps({'decision_schema':'arena-native-replays-v2'}))
            evidence = root/'evidence.jsonl'
            evidence.write_text(''.join(json.dumps(e)+'\n' for e in sidecar))
            hashes = set()
            for arm in ('Control','C'):
                out = root/arm
                with patch.object(sys,'argv',['cache', str(root), str(out), '--visibility-mode', arm,
                        '--decklist-evidence', str(evidence), '--workers','1','--reserve-gib','0']):
                    main()
                data, encoder, shards = checked_dataset(out/'dataset.json')
                self.assertEqual(set(shards), {'training','validation'})
                self.assertEqual(encoder.visibility_mode, arm)
                self.assertEqual(data['counts']['status:outside_gameplay'],3)
                self.assertEqual(data['counts']['decklist_games_excluded:missing_registration_or_histories'],1)
                receipt = json.loads((out/'decklist-readiness.json').read_text())
                self.assertEqual(receipt['coverage']['decklist_games_eligible'],2)
                hashes.add(receipt['common_cohort_sha256'])
            self.assertEqual(len(hashes), 1)

    def test_paired_mulligan_objective_changes_with_visible_land_count(self):
        from examples.probe_decklist_policy import land_scores
        self.assertEqual(max(land_scores(22),key=land_scores(22).get),'Mulligan')
        self.assertEqual(max(land_scores(26),key=land_scores(26).get),'Keep')

    @unittest.skipUnless(os.getenv('PATCHWORK_DECKLIST_RUNTIME'), 'Set PATCHWORK_DECKLIST_RUNTIME to the visibility build')
    def test_two_deals_through_all_four_encoders(self):
        from examples.verify_decklist_visibility import run
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'replay'
            run(Path(os.environ['PATCHWORK_DECKLIST_RUNTIME']), output)
            self.assertEqual(len(list(output.glob('*.npz'))),40)
