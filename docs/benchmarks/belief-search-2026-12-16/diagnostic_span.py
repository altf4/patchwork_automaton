"""Controller-side validation. Never expose the mana plan or a private menu."""

from dataclasses import dataclass

from patchwork_automaton.belief.position import UnsupportedPosition


@dataclass(frozen=True)
class PaymentSpan:
    start: int
    steps: int

    @classmethod
    def from_controller(cls, before, after_revision, count):
        """Only the already verified SpellPaymentController.advance path may call this.

        Its single-step automatic fallbacks naturally advance one revision.
        Multi-step results must originate at a native payment prompt. The
        driver validates the record before notifying either seat's observer.
        """
        start = before['revision']
        if (
            type(count) is not int
            or count <= 0
            or type(after_revision) is not int
            or after_revision != start + count
            or before['viewer'] != before['actor']
        ):
            raise UnsupportedPosition('Bad automatic payment span')
        if count == 1:
            return None
        attempt = before.get('attempt') or {}
        if (
            before.get('schema') != 227
            or before.get('decision') != 'pay_costs'
            or before.get('payment_request') is None
            or attempt.get('attempt_id') is None
            or attempt.get('locked_cost') is None
            or attempt.get('stage') not in ('generate_mana', 'pay_costs')
        ):
            raise UnsupportedPosition('Unrecognized aggregate payment')
        return cls(start, count)

    def deliver(self, reader):
        reader.atomic_payment(start=self.start, steps=self.steps)
