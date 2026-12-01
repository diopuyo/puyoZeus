"""待機・決着・入力の案内・次の試合を製品 HTML に順に流す。"""
from playwright.sync_api import Browser, Page, expect

from scripts.render_overlay_design import new_page, snapshot
from tests.phase_j.test_overlay_browser import browser


def send(page: Page, phase: str, time_ms: int = 0, winner: bool = False,
         match: str = 'first', input_status: str = 'ready') -> None:
    data = snapshot(1. if winner else .43, time_ms)
    data['identity']['match_id'] = match
    data['display'].update(match_phase=phase, input_status=input_status, calibration_progress=35)
    if winner:
        data['evaluations']['practical']['source'] = 'confirmed_death'
    page.evaluate('renderSnapshot', data)


def test_idle_transitions(browser: Browser) -> None:
    page = new_page(browser, 'card&language=ja&idle_display=1')
    try:
        card = page.locator('#idle-card')
        expect(card).to_contain_text('次の試合を待っています')
        expect(page.locator('#idle-result')).to_be_hidden()
        send(page, 'playing', 1000)
        expect(card).to_be_hidden()
        send(page, 'playing', 2000, winner=True)
        send(page, 'between_matches')
        expect(page.locator('#idle-result')).to_have_text('前の試合 · 1P 勝利')
        path = page.locator('#idle-trace').get_attribute('d')
        assert path and 'L' in path
        for phase, message in [('calibrating', '画面調整中 35%'), ('obs_stopped', 'OBS の仮想カメラ'),
                               ('overlay_feedback', '表示の映り込み'), ('verifying', '入力確認中')]:
            send(page, 'between_matches', input_status=phase)
            expect(page.locator('#idle-message')).to_contain_text(message)
            expect(page.locator('#idle-result')).to_be_hidden()
        send(page, 'between_matches', input_status='no_puyo_screen')
        assert page.locator('#idle-trace').get_attribute('d') == path
        send(page, 'playing', 4000, match='second')
        expect(card).to_be_hidden()
        assert 'L' not in page.locator('#whole-trace').get_attribute('d')
        send(page, 'between_matches')
        expect(page.locator('#idle-result')).to_have_text('前の試合 · 勝敗未確定')
    finally:
        page.close()
