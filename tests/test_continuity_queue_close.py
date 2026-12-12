"""NEXT の繰り上がりで閉じる条件を、予定の間隔と比較する。"""
import pytest

from src.continuity_queue_close import ChainQueueClose

NEXT, DNEXT, NEW = (1, 2), (3, 4), (4, 5)


@pytest.mark.parametrize(('stride', 'index', 'expected'), [(1, 5, True), (2, 4, False)])
def test_close_only_after_skipped_frame(stride: int, index: int, expected: bool) -> None:
    closer = ChainQueueClose()
    closer.set_input_stride(stride)
    for frame in (0, stride):
        assert not closer.observe('2P', frame, 1.0, next_pair=NEXT, dnext_pair=DNEXT,
                                  moving=False, chain_state=True, new_step=False)
    assert not closer.observe('2P', index, 1.0, next_pair=DNEXT, dnext_pair=NEW,
                              moving=False, chain_state=True, new_step=False)
    assert closer.observe('2P', index + stride, 1.0, next_pair=DNEXT, dnext_pair=NEW,
                          moving=False, chain_state=True, new_step=False) is expected


@pytest.mark.parametrize('interrupting_event', ['slide', 'step', 'invalid', 'new_chain'])
def test_needs_two_static_reads_and_same_chain(interrupting_event: str) -> None:
    closer = ChainQueueClose()
    closer.set_input_stride(1)
    for frame in (0, 1):
        assert not closer.observe('1P', frame, 1.0, next_pair=NEXT, dnext_pair=DNEXT,
                                  moving=False, chain_state=True, new_step=False)
    assert not closer.observe('1P', 3, 1.0, next_pair=DNEXT, dnext_pair=NEW,
                              moving=False, chain_state=True, new_step=False)
    trigger = 2.0 if interrupting_event == 'new_chain' else 1.0
    next_pair = None if interrupting_event == 'invalid' else DNEXT
    assert not closer.observe('1P', 4, trigger, next_pair=next_pair, dnext_pair=NEW,
                              moving=interrupting_event == 'slide', chain_state=True,
                              new_step=interrupting_event == 'step')
