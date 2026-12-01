"""発火の取り違え、途中段の分割、旧経路の回帰を確認する。"""
from src.record_redesign_observer import RecordObserver
from src.record_fire_association import detach_inactive_origins
from types import SimpleNamespace


def side(state='CHAIN', trigger=0.0, step=None, formula=None):
    return dict(side='1P', state=state, chain=None if trigger is None else
                dict(trigger_sec=trigger, before_board=[[0]*6 for _ in range(13)]),
                formula_step=step, formula=formula, confirmed_board=[[0]*6 for _ in range(13)],
                tsumo_count=0, landing_diag=None, next_slide_motion=False, ledger_dropped=0)


def formula(left=40, right=1):
    return dict(valid=True, left=left, right=right, erased=left//10, multiplier=right, product=left*right)


def run(observer, t, value):
    return observer.update(dict(t_sec=t, frame=round(t*30), game_idx=0, sides=[value]))


def test_new_trigger_closes_old_association():
    observer = RecordObserver(enable_fire_association=True)
    run(observer, 32.4, side(trigger=32.4))
    events = run(observer, 46.8, side(trigger=44.6, step=formula(50,10)))
    assert [e['kind'] for e in events] == ['fire_censored', 'fire_start', 'formula_step']
    assert events[1]['trigger_sec'] == 44.6
    assert events[0]['steps'] == []


def test_visible_formula_keeps_one_fire_across_stable_and_later_trigger():
    observer = RecordObserver(enable_fire_association=True)
    run(observer, 0, side(step=formula()))
    run(observer, .2, side(state='STABLE', formula=formula()))
    events = run(observer, .4, side(trigger=.3, step=formula(40,8)))
    assert [e['kind'] for e in events] == ['formula_step']
    assert len(observer.sides['1P'].active['steps']) == 2


def test_orphan_formula_is_preserved_with_unknown_origin():
    observer = RecordObserver(enable_fire_association=True)
    events = run(observer, 1, side(state='MENU', trigger=None, step=formula()))
    assert events[0]['chain_before'] is None
    assert events[0]['origin_reason'] == 'formula_without_new_trigger'
    assert len(observer.sides['1P'].active['steps']) == 1


def test_menu_detaches_stale_origin_but_keeps_formula_and_original_notification():
    owner = SimpleNamespace()
    original = side(state='MENU', trigger=6.46, step=formula(50,18))
    result = detach_inactive_origins(owner,[original])[0]
    assert result['chain'] is None
    assert result['formula_step'] == original['formula_step']
    assert result['unassociated_chain'] == original['chain']
    assert original['chain'] is not None
    assert detach_inactive_origins(owner,[side(trigger=6.46)])[0]['chain'] is None
    assert detach_inactive_origins(owner,[side(trigger=55.93)])[0]['chain']['trigger_sec'] == 55.93


def test_menu_closes_previous_fire_and_keeps_orphan_formula_sequence():
    observer = RecordObserver(enable_fire_association=True)
    run(observer,6.46,side(trigger=6.46))
    events = run(observer,6.53,side(state='MENU',trigger=None))
    assert [event['kind'] for event in events] == ['fire_censored']
    assert events[0]['reason'] == 'menu_boundary'
    events = run(observer,43.43,side(state='MENU',trigger=None,step=formula(50,18)))
    assert events[0]['chain_before'] is None
    events = run(observer,44.53,side(state='MENU',trigger=None,step=formula(60,35)))
    assert [event['kind'] for event in events] == ['formula_step']
    assert len(observer.sides['1P'].active['steps']) == 2


def test_formula_silence_finishes_stable_fire():
    observer = RecordObserver(enable_fire_association=True)
    run(observer, 0, side(step=formula()))
    assert not run(observer, .5, side(state='STABLE'))
    assert run(observer, .6, side(state='STABLE'))[0]['kind'] == 'fire_complete'


def test_default_preserves_legacy_early_finish():
    observer = RecordObserver()
    run(observer, 0, side(step=formula()))
    events = run(observer, .2, side(state='STABLE', formula=formula()))
    assert events[0]['kind'] == 'fire_complete'


def test_closed_trigger_is_not_reused_as_origin():
    observer = RecordObserver(enable_fire_association=True)
    run(observer, 0, side(step=formula()))
    run(observer, 1, side(state='STABLE'))
    events = run(observer, 2, side(step=formula()))
    assert events[0]['chain_before'] is None
    assert events[0]['trigger_sec'] == 2
