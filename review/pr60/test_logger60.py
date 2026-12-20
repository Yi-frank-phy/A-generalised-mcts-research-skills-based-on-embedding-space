"""Run from the PR checkout with PYTHONPATH=src:. and pytest."""
import logging
from dte_backend import adapter
from tests.helpers import completed_node

class BrokenSink(logging.Handler):
    def emit(self, record):
        raise OSError("advisory sink unavailable")

def test_broken_advisory_sink():
    parent=completed_node(node_id='p', claim='Which even squares are odd?')
    child=dict(node_id='c', parent_ids=['p'], claim='An even square is divisible by four.',
        rationale='The square of 2k is 4k squared.',
        retrospective_method='I squared the representation 2k.',
        epistemic_change_kind='new_understanding',
        epistemic_change='An even square is divisible by four.')
    assert adapter.validate_adapter_output(parent, 1, [child])[0].node_id=='c'
    sink=BrokenSink()
    old=adapter.logger.level
    adapter.logger.setLevel(logging.WARNING)
    adapter.logger.addHandler(sink)
    try:
        assert adapter.validate_adapter_output(parent, 1, [child])[0].node_id=='c'
    finally:
        adapter.logger.removeHandler(sink)
        adapter.logger.setLevel(old)

