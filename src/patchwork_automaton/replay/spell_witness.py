"""Correlate public cast-counter gains with the announced root's native spell object."""


def packet_key(packet):
    source = packet.get("source") or {}
    obj = source.get("object") or {}
    if obj.get("card") is None or obj.get("generation") is None:
        return None
    return packet["id"], obj["card"], obj["generation"]


class SpellCastWitness:
    def __init__(self, player, controller):
        self.player = player
        self.seat = int(player[1])
        self.controller = controller
        self.started = {}
        self.packet = {}
        self.witnessed = set()
        self.closed = set()
        self.recovering = set()
        self.previous_root = None
        self.turn = None
        self.turn_casts = 0
        self.total = 0
        self.revision = None
        self.report = dict(engine_casts=0, witnessed_spell_roots=0, witnessed_payment_roots=0,
                           witnessed_helper_paid_roots=0, completed_receipts_checked=0,
                           completed_with_cast_witness=0, completed_with_no_counter_gain=0,
                           completed_with_ambiguous_cast=0, completed_no_counter_after_recovery=0,
                           no_cast_examples=[])

    def observe(self, raw):
        if raw["revision"] == self.revision:
            return
        groups = self.controller.groups
        roots = self.controller.roots
        turn = raw["turn"]
        count = raw["players"][self.seat]["spells_cast_this_turn"]
        delta = count - (self.turn_casts if turn == self.turn else 0)
        if delta < 0:
            raise RuntimeError("Native spell-cast counter decreased")
        previous_total = self.total
        self.total += delta
        self.report["engine_casts"] = self.total
        self.turn, self.turn_casts = turn, count

        active, receipt = raw.get("attempt") or {}, raw.get("last_attempt_outcome") or {}
        active_id = active.get("attempt_id") if active.get("player") == self.player else None
        root = roots.get(active_id)
        closure = receipt.get("attempt_id") if receipt.get("player") == self.player else None
        if roots.get(closure) != closure or closure is None:
            closure = None
        if root is not None:
            self.started.setdefault(root, (previous_total, raw["revision"]))
            if active.get("stage") == "recover":
                self.recovering.add(root)
            announcing = raw.get("announcing") or {}
            if (active_id == root and announcing.get("kind") == "Spell" and not announcing.get("is_copy")
                    and announcing.get("id") == active.get("context") and announcing.get("controller") == self.player):
                self.packet[root] = packet_key(announcing)
        if closure is not None and self.revision is not None and closure == self.revision + 1:
            # Some direct casts first expose a spell root in the final receipt.
            self.started.setdefault(closure, (previous_total, self.revision))

        if delta:
            candidates = {r for r in (self.previous_root, root, closure) if r is not None and r not in self.witnessed and r not in self.closed}
            packets = [p for p in raw["stack"] if p.get("kind") == "Spell" and not p["is_copy"] and p["controller"] == self.player]
            matched_roots = {}
            for c in candidates:
                key = self.packet.get(c)
                if key is not None:
                    matching = [p for p in packets if packet_key(p) == key]
                elif closure == c and self.revision is not None and c == self.revision + 1:
                    origin = receipt.get("source") or {}
                    matching = [p for p in packets if packet_key(p) and packet_key(p)[1] == origin.get("card")
                                and packet_key(p)[2] > origin.get("generation", -1)]
                else:
                    matching = []
                if len(matching) != 1:
                    continue
                matched_roots[c] = matching[0]["id"]
            if len(matched_roots) > delta or len(set(matched_roots.values())) != len(matched_roots):
                matched_roots.clear()
            for c in matched_roots:
                self.witnessed.add(c)
                self.report["witnessed_spell_roots"] += 1
                self.report["witnessed_payment_roots"] += int(c in groups.get("payment_roots", ()))
                self.report["witnessed_helper_paid_roots"] += int(c in groups.get("helper_paid_spell_roots", ()))
        if closure is not None and receipt.get("outcome") == "completed" and closure not in self.closed:
            self.closed.add(closure)
            self.report["completed_receipts_checked"] += 1
            if closure in self.witnessed:
                self.report["completed_with_cast_witness"] += 1
            elif closure in self.started and self.total == self.started[closure][0]:
                self.report["completed_with_no_counter_gain"] += 1
                self.report["completed_no_counter_after_recovery"] += int(closure in self.recovering)
                if len(self.report["no_cast_examples"]) < 2:
                    self.report["no_cast_examples"].append(dict(root=closure, turn=turn,
                        start_observed_revision=self.started[closure][1], receipt_revision=raw["revision"],
                        cumulative_casts_at_start=self.started[closure][0], cumulative_casts_at_receipt=self.total,
                        saw_recovery=closure in self.recovering, source=receipt.get("source")))
            else:
                self.report["completed_with_ambiguous_cast"] += 1
        if self.report["witnessed_spell_roots"] > self.total:
            raise RuntimeError("More witnessed spell roots than engine cast increments")
        self.previous_root = root
        self.revision = raw["revision"]
