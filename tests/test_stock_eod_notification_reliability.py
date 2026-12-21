import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import requests

from core import notify

ROOT = Path(__file__).resolve().parents[1]


def runner():
    spec = importlib.util.spec_from_file_location('eod_reliability_runner', ROOT / '.github/scripts/run_stocks_eod_guarded.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mark_before_notification_and_isolate_failures(monkeypatch):
    mod = runner()
    events = []
    def guard(**kw):
        kw['fn']()
        events.append('mark')
        return True
    monkeypatch.setattr(mod, 'run_registry_guarded', guard)
    monkeypatch.setattr(mod, 'run_profile', lambda: events.append('data'))
    def send(combo, **kw):
        events.append(combo)
        if combo.endswith('shortlist'):
            raise notify.TelegramDeliveryError('ReadTimeout')
    monkeypatch.setattr(mod, 'notify_combo_signals', send)
    mod.main()
    assert events == ['data', 'mark', 'stocks_c_dwm_shortlist', 'stocks_c_dwm_all']


def test_skip_or_data_failure_never_notifies(monkeypatch):
    mod = runner()
    monkeypatch.setattr(mod, 'notify_after_success', lambda: pytest.fail('sent'))
    monkeypatch.setattr(mod, 'run_registry_guarded', lambda **kw: False)
    mod.main()
    def fail(**kw):
        raise RuntimeError('data')
    monkeypatch.setattr(mod, 'run_registry_guarded', fail)
    with pytest.raises(RuntimeError, match='data'):
        mod.main()


def test_plain_chunks_preserve_all_rows_and_bound_utf16():
    rows = [notify.SignalRow(f'S{i}_`*[😀', 'long', side='x_`*') for i in range(800)]
    chunks = notify.format_eod_signal_messages(combo_name='x', asof='today', rows=rows)
    text = ''.join(chunks)
    assert len(chunks) > 1
    assert all(len(c.encode('utf-16-le')) // 2 <= 3800 for c in chunks)
    assert all(f'- {row.symbol} (x_`*)' in text for row in rows)
    assert '…and' not in text


@pytest.mark.parametrize('body', [None, {}, {'ok': False}, {'ok': True, 'result': {}}, {'ok': True, 'result': {'message_id': True}}])
def test_application_response_must_confirm(monkeypatch, body):
    monkeypatch.setenv('TELEGRAM_BOT_TOKEN', 'private')
    monkeypatch.setattr(notify.requests, 'post', lambda *a, **kw: SimpleNamespace(ok=True, json=lambda: body))
    with pytest.raises(notify.TelegramDeliveryError) as e:
        notify.send_telegram_message('secret', chat_id='private')
    assert e.value.outcome == 'DELIVERY_UNCONFIRMED'
    assert 'secret' not in str(e.value)


def test_rejection_diagnostic_redacts_response(monkeypatch):
    monkeypatch.setenv('TELEGRAM_BOT_TOKEN', 'private')
    monkeypatch.setattr(notify.requests, 'post', lambda *a, **kw: SimpleNamespace(ok=False, status_code=400, json=lambda: {'description': "Bad Request: can't parse entities private"}))
    with pytest.raises(notify.TelegramDeliveryError) as e:
        notify.send_telegram_message('secret', chat_id='private')
    assert e.value.category == 'EntityParseError' and e.value.outcome == 'HTTP_REJECTED'
    assert 'private' not in str(e.value)


def test_uncertain_and_confirmed_chunks_are_not_resent(monkeypatch, tmp_path):
    monkeypatch.setattr(notify, 'DATA', tmp_path)
    monkeypatch.setenv('TELEGRAM_BOT_TOKEN', 'private')
    monkeypatch.setenv('TELEGRAM_CHAT_ID', 'private')
    path = tmp_path / 'combo_stocks_c_dwm_all.parquet'
    pd.DataFrame([{'symbol': f'S{i}', 'signal': 'long'} for i in range(900)]).to_parquet(path)
    calls = []
    def post(url, **kw):
        calls.append(kw['data']['text'])
        if len(calls) == 2:
            raise requests.ReadTimeout('private')
        return SimpleNamespace(ok=True, json=lambda: {'ok': True, 'result': {'message_id': 5}})
    monkeypatch.setattr(notify.requests, 'post', post)
    args = dict(combo_name='stocks_c_dwm_all', only_if_changed=False, route='stocks_eod')
    with pytest.raises(notify.TelegramDeliveryError):
        notify.notify_combo_signals(**args)
    notify.notify_combo_signals(**args)
    assert len(calls) == 2
