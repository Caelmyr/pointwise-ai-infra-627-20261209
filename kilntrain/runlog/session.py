from dataclasses import dataclass

from kilntrain.events import Commit, End, Event, InputError, Observation, Score, Setup
from kilntrain.training import Model, TrainingStep

from .receipts import Receipt, ReceiptBook


@dataclass(slots=True)
class Counts:
    rows: int = 0
    steps: int = 0
    scores: int = 0


class Shift:
    def __init__(self, setup: Setup, sequence: int, parcel_rows: int):
        self.setup = setup
        self.parcel_rows = parcel_rows
        self.model = Model.from_setup(setup)
        self.batch = TrainingStep(setup, self.model, parcel_rows)
        self.counts = Counts()
        self.book = ReceiptBook(setup.session, sequence)

    def append(self, row: Observation) -> None:
        self.batch.append(row)
        self.counts.rows += 1

    def commit(self, request: Commit) -> Receipt:
        step = self.batch.finish()
        if step.has_signal:
            self.model = self.model.advance(step.gradient, self.setup)
        self.batch = TrainingStep(self.setup, self.model, self.parcel_rows)
        self.counts.steps += 1
        return self.book.step(request.id, step, self.model)

    def score(self, request: Score) -> Receipt:
        receipt = self.book.score(request.id, request.features, request.threshold, self.model)
        self.counts.scores += 1
        return receipt

    def close(self) -> Receipt:
        if self.batch.rows:
            raise InputError('pending_rows', 'commit the pending observations before end')
        return self.book.close(self.model, self.counts.rows, self.counts.steps, self.counts.scores)


class Replay:
    def __init__(self, parcel_rows: int):
        if parcel_rows < 0:
            raise ValueError('parcel_rows must be nonnegative')
        self.parcel_rows = parcel_rows
        self.sequence = 0
        self.shift: Shift | None = None

    @property
    def width(self) -> int | None:
        return self.shift.setup.width if self.shift is not None else None

    def accept(self, event: Event) -> Receipt | None:
        if isinstance(event, Setup):
            if self.shift is not None:
                raise InputError('active_session', 'current session must end before begin')
            self.sequence += 1
            self.shift = Shift(event, self.sequence, self.parcel_rows)
            return self.shift.book.open(self.shift.model)
        shift = self.shift
        if shift is None:
            raise InputError('no_session', 'begin is required')
        if isinstance(event, Observation):
            shift.append(event)
            return None
        if isinstance(event, Commit):
            return shift.commit(event)
        if isinstance(event, Score):
            return shift.score(event)
        if isinstance(event, End):
            result = shift.close()
            self.shift = None
            return result
        raise TypeError(f'unsupported event type {type(event).__name__}')

    def finish(self) -> None:
        if self.shift is not None:
            raise InputError('incomplete_session', 'expected end before EOF')
