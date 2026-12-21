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


def test_plain_chunks_preserve_complete_rows_and_headers():
    rows = [notify.SignalRow(f'S{i}_`*[😀', ('long', 'short', 'watch', 'anti')[i % 4], side='x_`*') for i in range(800)]
    chunks = notify.format_eod_signal_messages(combo_name='demo', asof='2026-12-18', rows=rows)
    assert len(chunks) > 4
    assert all(notify._utf16_length(c) <= 3800 for c in chunks)
    for index, chunk in enumerate(chunks, 1):
        lines = chunk.splitlines()
        assert lines[0] == 'Signals — demo' and lines[1] == 'As-of: 2026-12-18'
        assert lines[2].startswith('Category: ') and lines[3] == f'Part {index}/{len(chunks)}'
        assert all(line.startswith('- ') for line in lines[4:])
    lines = [line for chunk in chunks for line in chunk.splitlines()[4:]]
    assert len(lines) == len(rows)
    assert set(lines) == {f'- {r.symbol} (x_`*)' for r in rows}


def test_oversized_row_fails_before_any_send(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(notify, 'DATA', tmp_path)
    pd.DataFrame([{'symbol': 'X' * 4000, 'signal': 'long'}]).to_parquet(tmp_path / 'combo_demo.parquet')
    monkeypatch.setattr(notify, 'send_eod_part', lambda *a, **kw: pytest.fail('sent'))
    notify.notify_combo_signals('demo', only_if_changed=False, route='stocks_eod')
    assert 'InvalidOrOversizedRow' in capsys.readouterr().out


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


def test_partial_delivery_repeated_execution_suppresses_uncertain(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(notify, 'DATA', tmp_path)
    monkeypatch.setenv('TELEGRAM_BOT_TOKEN', 'private')
    monkeypatch.setenv('TELEGRAM_CHAT_ID', 'private')
    pd.DataFrame([{'symbol': f'S{i}', 'signal': 'long'} for i in range(1500)]).to_parquet(tmp_path / 'combo_stocks_c_dwm_all.parquet')
    calls = []
    def post(url, **kw):
        calls.append(kw['data']['text'])
        if len(calls) == 2:
            raise requests.ReadTimeout('private')
        return SimpleNamespace(ok=True, json=lambda: {'ok': True, 'result': {'message_id': 5}})
    monkeypatch.setattr(notify.requests, 'post', post)
    args = dict(combo_name='stocks_c_dwm_all', only_if_changed=False, route='stocks_eod')
    notify.notify_combo_signals(**args)
    first = capsys.readouterr().out
    assert '"NEWLY_SENT": 1' in first and '"DELIVERY_UNCERTAIN": 1' in first
    notify.notify_combo_signals(**args)
    second = capsys.readouterr().out
    assert '"PREVIOUSLY_CONFIRMED": 1' in second and '"DELIVERY_UNCERTAIN": 1' in second
    assert 'sent alert' not in second and len(calls) == 2


@pytest.fixture
def attempt_store(monkeypatch, tmp_path):
    monkeypatch.setattr(notify, 'DATA', tmp_path)
    return tmp_path


def test_confirmed_repeat_is_distinct_and_never_resent(monkeypatch, attempt_store):
    calls = []
    monkeypatch.setattr(notify, 'send_telegram_message', lambda *a, **kw: calls.append(1) or 42)
    assert notify.send_eod_part('x', identity='id', chat_id='x').outcome == 'NEWLY_SENT'
    assert notify.send_eod_part('x', identity='id', chat_id='x').outcome == 'PREVIOUSLY_CONFIRMED'
    record = json.loads(notify._attempt_path('stocks_eod', 'combo_signal', 'id').read_text())
    assert record['state'] == 'CONFIRMED' and record['message_id'] == 42 and len(calls) == 1


@pytest.mark.parametrize('status, expected, state', [(400, 'HTTP_REJECTED', 'HTTP_REJECTED'), (None, 'DELIVERY_UNCERTAIN', 'DELIVERY_UNCONFIRMED')])
def test_failure_states_and_repeat_suppression(monkeypatch, attempt_store, status, expected, state):
    calls = []
    def fail(*a, **kw):
        calls.append(1)
        raise notify.TelegramDeliveryError('failure', status)
    monkeypatch.setattr(notify, 'send_telegram_message', fail)
    assert notify.send_eod_part('x', identity='id', chat_id='x').outcome == expected
    assert json.loads(notify._attempt_path('stocks_eod', 'combo_signal', 'id').read_text())['state'] == state
    assert notify.send_eod_part('x', identity='id', chat_id='x').outcome == expected
    assert len(calls) == 1


def test_attempt_store_failure_before_post_is_not_attempted(monkeypatch, attempt_store):
    monkeypatch.setattr(notify, '_attempt_write', lambda *a, **kw: (_ for _ in ()).throw(OSError('secret')))
    monkeypatch.setattr(notify, 'send_telegram_message', lambda *a, **kw: pytest.fail('sent'))
    result = notify.send_eod_part('x', identity='id', chat_id='x')
    assert result.outcome == 'NOT_ATTEMPTED' and result.category == 'AttemptStoreOSError'


def test_confirm_store_failure_is_explicit_and_recovery_does_not_resend(monkeypatch, attempt_store):
    transition = notify._transition_attempt
    def fail_confirm(path, record, revision, state, **kw):
        if state == 'CONFIRMED':
            raise OSError('secret')
        return transition(path, record, revision, state, **kw)
    monkeypatch.setattr(notify, '_transition_attempt', fail_confirm)
    calls = []
    monkeypatch.setattr(notify, 'send_telegram_message', lambda *a, **kw: calls.append(1) or 7)
    assert notify.send_eod_part('x', identity='id', chat_id='x').outcome == 'DELIVERY_CONFIRMED_RECORD_UNCERTAIN'
    assert notify.send_eod_part('x', identity='id', chat_id='x').outcome == 'DELIVERY_UNCERTAIN'
    assert len(calls) == 1


@pytest.mark.parametrize('crash_state,expected', [('INTENT_RECORDED', 'NOT_ATTEMPTED'), ('POST_STARTED', 'DELIVERY_UNCERTAIN')])
def test_crash_recovery_never_posts_unresolved_attempt(monkeypatch, attempt_store, crash_state, expected):
    original = notify._transition_attempt
    def crash(path, record, revision, state, **kwargs):
        if state == 'POST_STARTED' and crash_state == 'INTENT_RECORDED':
            raise KeyboardInterrupt()
        revision = original(path, record, revision, state, **kwargs)
        if state == 'POST_STARTED':
            raise KeyboardInterrupt()
        return revision
    monkeypatch.setattr(notify, '_transition_attempt', crash)
    monkeypatch.setattr(notify, 'send_telegram_message', lambda *a, **kw: pytest.fail('sent'))
    with pytest.raises(KeyboardInterrupt):
        notify.send_eod_part('x', identity='id', chat_id='x')
    monkeypatch.setattr(notify, '_transition_attempt', original)
    assert notify.send_eod_part('x', identity='id', chat_id='x').outcome == expected


def test_eod_s3_attempt_uses_conditional_create_and_transitions(monkeypatch, tmp_path):
    from botocore.exceptions import ClientError
    from io import BytesIO
    from core import storage
    monkeypatch.setattr(notify, 'DATA', tmp_path)
    monkeypatch.setattr(storage, 'DATA', tmp_path)
    monkeypatch.setattr(storage, '_DATA_BACKEND', 's3')
    monkeypatch.setenv('S3_BUCKET_DATA', 'example')
    monkeypatch.setenv('S3_PREFIX_DATA', 'data')
    objects, writes = {}, []
    class S3:
        def get_object(self, Bucket, Key):
            if Key not in objects:
                raise ClientError({'Error': {'Code': 'NoSuchKey'}, 'ResponseMetadata': {'HTTPStatusCode': 404}}, 'GetObject')
            body, etag = objects[Key]
            return {'Body': BytesIO(body), 'ETag': etag}
        def put_object(self, **kw):
            writes.append(kw)
            old = objects.get(kw['Key'])
            assert (kw.get('IfNoneMatch') == '*' and old is None) or (old and kw.get('IfMatch') == old[1])
            etag = f'"{len(writes)}"'
            objects[kw['Key']] = (kw['Body'], etag)
            return {'ETag': etag}
    monkeypatch.setattr(storage, '_s3_client', lambda: S3())
    monkeypatch.setattr(notify, 'send_telegram_message', lambda *a, **kw: 42)
    assert notify.send_eod_part('x', identity='id', chat_id='x').outcome == 'NEWLY_SENT'
    assert len(writes) == 3 and writes[0]['IfNoneMatch'] == '*'
    assert writes[1]['IfMatch'] == '"1"' and writes[2]['IfMatch'] == '"2"'
    assert all(w['Key'].startswith('data/_alerts/delivery_attempts_4h/stocks_eod/combo_signal/') for w in writes)
    assert [json.loads(w['Body'])['state'] for w in writes] == ['INTENT_RECORDED', 'POST_STARTED', 'CONFIRMED']
    assert notify.send_eod_part('x', identity='id', chat_id='x').outcome == 'PREVIOUSLY_CONFIRMED'
    assert len(writes) == 3


def test_unexpected_transport_error_is_uncertain_and_not_resent(monkeypatch, attempt_store):
    calls = []
    def fail(*a, **kw):
        calls.append(1)
        raise OSError('private')
    monkeypatch.setattr(notify, 'send_telegram_message', fail)
    assert notify.send_eod_part('x', identity='id', chat_id='x').outcome == 'DELIVERY_UNCERTAIN'
    assert notify.send_eod_part('x', identity='id', chat_id='x').outcome == 'DELIVERY_UNCERTAIN'
    assert len(calls) == 1
