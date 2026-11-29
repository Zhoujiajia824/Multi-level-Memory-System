"""Explicit no-memory evidence for the initial Bench2Drive A/B protocol.

No library paths are resolved, read or written. Reflection can still replan the
same source with current observations and original planner failure feedback.
"""
from copy import deepcopy

from nine_grid.contracts import RetrievalResult


def retrieval_record_evidence(result):
    if result.records:
        raise ValueError('Bench2Drive A/B must not provide memory records')
    return []


class ReflectionMemoryBank:
    def __init__(self, directory, *, enabled, inactive_reason=None, expected_identity=None):
        if enabled or directory is not None or expected_identity is not None:
            raise ValueError('Bench2Drive A/B does not enable a memory library')
        self.enabled = False
        self.snapshot_id = ''
        self.evidence = dict(enabled=False, configured=False, read_only=True,
            writing_enabled=False, fallback_library_used=False,
            reason='disabled_Bench2Drive_AB_protocol', directory=None,
            record_count=0, records=[], excluded_records=[])

    def query(self, representations, config):
        return RetrievalResult(representations.frame_id, time=representations.time,
            snapshot_id='', diagnostics=dict(reason=self.evidence['reason'], memory_scope='disabled'))

    def snapshot_evidence(self):
        return deepcopy(self.evidence)
