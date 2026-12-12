from dataclasses import dataclass
import json
from types import SimpleNamespace
import pytest

from src.phase_j.live_partial_score import partial_notice
from src.phase_j.live_bridge import RecognitionBridge
from src.phase_j.live_process import NoticeDeltaCodec
from src.phase_j.live_publish import initial_snapshot, result_snapshot
from src.phase_j.validator import validate_snapshot
from scripts.run_live_pipeline_20260928 import ResultSink

@dataclass
class Formula:
    valid: bool
    left: int | None
    right: int | None
    product: int | None

class Reader:
    def __init__(self, name: str, is_formula: bool) -> None:
        self.name = name
        self.is_formula = is_formula
        self._region_offsets = {name:(0,0)}

    def read_side_detail_at_offset(self, img, name, dx, dy):
        assert name==self.name and (dx,dy)==(-1,-2)
        return 2510, 1., (), ()

    def read_formula_side(self, img, name, digits, confidences):
        assert self._region_offsets[name]==(-1,-2)
        return Formula(True,40,1,40) if self.is_formula else Formula(False,None,None,None)

@pytest.mark.parametrize('idx,formula',[(0,True),(0,False),(1,True),(1,False)])
def test_partial_row_through_wire_store_and_display(idx: int, formula: bool) -> None:
    name=('1P','2P')[idx]
    source=SimpleNamespace(_scene_alignment=SimpleNamespace(ocr_offsets={name:(-1,-2)}))
    reader=Reader(name,formula)
    pipe=SimpleNamespace(_score_ocr=reader,source=SimpleNamespace(active_source=source))
    frame=SimpleNamespace(index=7,media_sec=.2,captured_at=1.,image=None,dropped_before=0,
                          visible_sides=(idx==0,idx==1))
    notice=partial_notice(pipe,frame)
    assert notice.ready_for_publication(SimpleNamespace(publishing_ready=False))
    received=NoticeDeltaCodec().decode(NoticeDeltaCodec().encode(notice))
    row,events,queues,_=received.b3
    sides=json.loads(json.dumps(row))['sides']
    assert sides[1-idx]['hold_reason'] and sides[1-idx]['score'] is None and not sides[1-idx]['formula']['valid']
    from src.phase_j.live_b3 import LiveB3
    LiveB3.submit_ex_early(object(),received)
    LiveB3.update(object(),received,None)
    assert not events and not queues
    assert sides[idx]['formula']['valid'] if formula else sides[idx]['score']==2510
    class Publisher:
        def offer(self,row):
            self.row=row
    sink=ResultSink(Publisher())
    bridge=SimpleNamespace(on_partial_score=sink.partial_score)
    sink.bridge=bridge
    assert not list(RecognitionBridge.timed_notice(bridge,received))
    stored=json.loads(json.dumps(sink.rows[-1]))['side_observations']
    assert stored==sides
    assets=dict.fromkeys(('app_build_id','recognition_model_hash','recognition_config_hash','prediction_model_hash','calibration_hash'),'test')
    snap=result_snapshot(initial_snapshot(assets),sink.publisher.row,2.,1,None)
    report=validate_snapshot(snap)
    assert report.is_valid,report
    row=sink.publisher.row
    waiting=dict(phase='calibrating',progress=60,at=0.)
    partial=result_snapshot(initial_snapshot(assets),dict(row,input_calibration=waiting),2.,2,None)
    assert partial.display['message']==snap.display['message']
    for phase,at in [('frozen',0.),('obs_stopped',0.),('calibrating',2.)]:
        blocked=result_snapshot(initial_snapshot(assets),dict(row,input_calibration=dict(waiting,phase=phase,at=at)),2.,3,None)
        assert blocked.display['message']!=snap.display['message']
    assert ('40×1' if formula else '2,510点') in snap.display['message']
    assert '枠を確認できず' in snap.display['message']


def test_partial_snapshot_and_spooled_row_survive_late_completion(tmp_path) -> None:
    import time
    from src.phase_j.live_publish import LivePublisher
    from src.phase_j.live_spool import DiskRows
    from scripts.run_live_pipeline_20260928 import save_json

    assets=dict.fromkeys(('app_build_id','recognition_model_hash','recognition_config_hash','prediction_model_hash','calibration_hash'),'test')
    publisher=LivePublisher(assets,'127.0.0.1',0,completion_driven=True)
    subscription=publisher.state.subscribe()
    sink=ResultSink(publisher)
    sink.rows=DiskRows(tmp_path/'partial.pickle')
    stamp=time.perf_counter()
    sides=({'side':'1P','score':None,'formula':None,'hold_reason':'scene_side_unconfirmed'},
           {'side':'2P','score':2510,'formula':None,'hold_reason':None})
    notice=SimpleNamespace(side_observations=sides,frame=10,t_sec=.3,captured_at=stamp,recognized_at=stamp)
    publisher.thread.start()
    try:
        sink.partial_score(notice)
        published=subscription.get(timeout=2.)
        assert '2,510点' in published['display']['message']
        public=published['display']['side_observations']
        assert public['1P']==dict(score=None,formula=None,hold_reason='scene_side_unconfirmed')
        assert public['2P']==dict(score=2510,formula=None,hold_reason=None)
        assert published['evaluations']['practical']['p1_win_probability'] is None
        publisher.offer(dict(publisher.latest,frame=9,captured_at=stamp-.1,side_observations=()))
        assert publisher.latest['frame']==10
        save_json(tmp_path/'evaluations.json',list(sink.rows))
        saved=json.loads((tmp_path/'evaluations.json').read_text('utf-8-sig'))
        assert saved[0]['score1'] is None and saved[0]['score2']==2510
        assert saved[0]['side_observations'][0]['hold_reason']=='scene_side_unconfirmed'
    finally:
        sink.rows.close()
        publisher.close()
