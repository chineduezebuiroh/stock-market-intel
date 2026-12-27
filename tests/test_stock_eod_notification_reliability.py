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


@pytest.fixture(params=[False, True], ids=["unconditional", "change-filter"])
def eod_identity_context(monkeypatch, tmp_path, request):
    monkeypatch.setattr(notify, 'DATA', tmp_path)
    monkeypatch.setenv('TELEGRAM_CHAT_ID_STOCKS_EOD', 'private-recipient-a')
    monkeypatch.setenv('TELEGRAM_CHAT_ID', 'private-default')
    events = []
    monkeypatch.setattr(notify, 'send_telegram_message', lambda text, **kw: events.append((text, kw['chat_id'])) or 42)
    def write(score):
        pd.DataFrame([{'symbol': 'PRIVATE-TICKER', 'signal': 'long', 'mtf_long_score': score,
                       'lower_date': '2026-12-18'}]).to_parquet(tmp_path / 'combo_demo.parquet')
    def run():
        notify.notify_combo_signals('demo', only_if_changed=request.param, route='stocks_eod')
    write(1.0)
    return write, run, events


def test_eod_same_signals_changed_score_is_new_payload(eod_identity_context):
    write, run, events = eod_identity_context
    run()
    write(2.0)
    run()
    assert len(events) == 2 and 'LS:1' in events[0][0] and 'LS:2' in events[1][0]


def test_eod_recipient_change_is_new_destination(eod_identity_context, monkeypatch):
    _, run, events = eod_identity_context
    run()
    monkeypatch.setenv('TELEGRAM_CHAT_ID_STOCKS_EOD', 'private-recipient-b')
    run()
    assert [dest for _, dest in events] == ['private-recipient-a', 'private-recipient-b']


def test_eod_format_change_is_new_payload(eod_identity_context, monkeypatch):
    _, run, events = eod_identity_context
    run()
    original = notify.format_eod_signal_messages
    monkeypatch.setattr(notify, 'format_eod_signal_messages', lambda **kw: [part + '\nUpdated formatting' for part in original(**kw)])
    run()
    assert len(events) == 2 and events[1][0].endswith('Updated formatting')


def test_eod_identical_confirmed_is_suppressed_and_stores_no_payload(eod_identity_context, tmp_path, capsys):
    _, run, events = eod_identity_context
    run()
    run()
    assert len(events) == 1
    assert '"PREVIOUSLY_CONFIRMED": 1' in capsys.readouterr().out
    for path in tmp_path.rglob('*.json'):
        assert 'private-recipient-a' not in path.read_text()
        assert 'PRIVATE-TICKER' not in path.read_text()
        assert 'private-recipient-a' not in str(path)


def test_eod_identical_uncertain_is_never_automatically_retried(eod_identity_context, monkeypatch, capsys):
    _, run, events = eod_identity_context
    def fail(text, **kw):
        events.append((text, kw['chat_id']))
        raise notify.TelegramDeliveryError('ReadTimeout')
    monkeypatch.setattr(notify, 'send_telegram_message', fail)
    run()
    run()
    assert len(events) == 1
    assert '"DELIVERY_UNCERTAIN": 1' in capsys.readouterr().out


def test_eod_multipart_recovery_preserves_confirmed_and_unattempted_parts(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(notify, 'DATA', tmp_path)
    monkeypatch.setenv('TELEGRAM_CHAT_ID_STOCKS_EOD', 'private-recipient-a')
    df = pd.DataFrame([{'symbol': f'S{i}', 'signal': 'long', 'lower_date': '2026-12-18'} for i in range(1500)])
    df.to_parquet(tmp_path / 'combo_demo.parquet')
    messages = notify.format_eod_signal_messages(combo_name='demo', asof=notify._pick_asof(df), rows=notify.extract_signals_from_combo(df))
    assert len(messages) >= 3
    events = []
    def send(text, **kw):
        events.append(text)
        if len(events) == 2:
            raise notify.TelegramDeliveryError('HTTPError', 400)
        return 42
    monkeypatch.setattr(notify, 'send_telegram_message', send)
    def run():
        notify.notify_combo_signals('demo', only_if_changed=False, route='stocks_eod')
    run()
    run()
    assert events == messages[:2]
    output = capsys.readouterr().out
    assert '"PREVIOUSLY_CONFIRMED": 1' in output and '"HTTP_REJECTED": 1' in output
    assert f'"NOT_ATTEMPTED": {len(messages) - 2}' in output


def test_eod_multipart_recovery_after_store_failure_before_post(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(notify, 'DATA', tmp_path)
    monkeypatch.setenv('TELEGRAM_CHAT_ID_STOCKS_EOD', 'private-recipient-a')
    df = pd.DataFrame([{'symbol': f'S{i}', 'signal': 'long', 'lower_date': '2026-12-18'} for i in range(1500)])
    df.to_parquet(tmp_path / 'combo_demo.parquet')
    messages = notify.format_eod_signal_messages(combo_name='demo', asof=notify._pick_asof(df), rows=notify.extract_signals_from_combo(df))
    assert len(messages) >= 3
    posts = []
    monkeypatch.setattr(notify, 'send_telegram_message', lambda text, **kw: posts.append(text) or 42)
    original_write = notify._attempt_write
    failed = []
    def write(path, record, revision):
        if revision is None and len(posts) == 1 and not failed:
            failed.append(True)
            raise OSError('store unavailable')
        return original_write(path, record, revision)
    monkeypatch.setattr(notify, '_attempt_write', write)
    def run():
        notify.notify_combo_signals('demo', only_if_changed=False, route='stocks_eod')
    run()
    assert posts == messages[:1]
    run()
    assert posts == messages
    assert '"PREVIOUSLY_CONFIRMED": 1' in capsys.readouterr().out


def part_events(output):
    return [json.loads(line.split(' ', 1)[1]) for line in output.splitlines()
            if line.startswith('[NOTIFICATION_PART] ')]


def test_eod_correlation_is_logged_before_post_and_preserved_on_success_and_rerun(monkeypatch, attempt_store, capsys):
    def send(*args, **kwargs):
        events = part_events(capsys.readouterr().out)
        assert [event['outcome'] for event in events][-1] == 'POST_STARTED'
        assert events[-1]['part_index'] == 2 and events[-1]['part_total'] == 3
        assert events[-1]['intent'] == 'PRESENT' and events[-1]['attempt_id']
        send.before_post = events
        return 77
    monkeypatch.setattr(notify, 'send_telegram_message', send)
    args = dict(identity='secret-identity', chat_id='private-chat', combo='demo', part_index=2, part_total=3)
    first = notify.send_eod_part('private-message', **args)
    success_log = capsys.readouterr().out
    assert first.outcome == 'NEWLY_SENT' and first.intent == 'PRESENT'
    assert first.identity_digest == send.before_post[0]['identity_digest']
    assert first.attempt_id == send.before_post[-1]['attempt_id']
    second = notify.send_eod_part('private-message', **args)
    rerun = capsys.readouterr().out
    assert second.outcome == 'PREVIOUSLY_CONFIRMED' and second.attempt_id == first.attempt_id
    for secret in ('secret-identity', 'private-chat', 'private-message'):
        assert secret not in json.dumps(send.before_post) + success_log + rerun


@pytest.mark.parametrize('status,outcome', [(400, 'HTTP_REJECTED'), (None, 'DELIVERY_UNCERTAIN')])
def test_eod_failure_and_rerun_share_durable_correlation(monkeypatch, attempt_store, capsys, status, outcome):
    calls = []
    def fail(*args, **kwargs):
        calls.append(1)
        raise notify.TelegramDeliveryError('HTTPError' if status else 'ReadTimeout', status)
    monkeypatch.setattr(notify, 'send_telegram_message', fail)
    args = dict(identity='identity', chat_id='chat', combo='demo', part_index=2, part_total=4)
    first = notify.send_eod_part('message', **args)
    second = notify.send_eod_part('message', **args)
    assert first.outcome == second.outcome == outcome and len(calls) == 1
    assert first.identity_digest == second.identity_digest and first.attempt_id == second.attempt_id
    assert first.intent == second.intent == 'PRESENT'
    events = part_events(capsys.readouterr().out)
    assert all(event['identity_digest'] == first.identity_digest for event in events)
    assert events[-1]['part_index'] == 2 and events[-1]['part_total'] == 4


def test_failed_conditional_intent_create_does_not_claim_record_exists(monkeypatch, attempt_store, capsys):
    monkeypatch.setattr(notify, '_attempt_write', lambda *a, **kw: (_ for _ in ()).throw(notify.storage.StoragePreconditionFailed('private')))
    monkeypatch.setattr(notify, 'send_telegram_message', lambda *a, **kw: pytest.fail('posted'))
    result = notify.send_eod_part('message', identity='identity', chat_id='chat', part_index=1, part_total=2)
    assert result.outcome == 'NOT_ATTEMPTED' and result.intent == 'UNKNOWN'
    assert result.identity_digest and result.attempt_id
    events = part_events(capsys.readouterr().out)
    assert events[-1]['intent'] == 'UNKNOWN' and events[-1]['attempt_id'] == result.attempt_id
    assert not notify._attempt_path('stocks_eod', 'combo_signal', 'identity').exists()


def test_durable_intent_and_confirmation_write_failure_remain_correlated(monkeypatch, attempt_store, capsys):
    original = notify._transition_attempt
    def fail_confirmation(path, record, revision, state, **kw):
        if state == 'CONFIRMED':
            raise OSError('private')
        return original(path, record, revision, state, **kw)
    monkeypatch.setattr(notify, '_transition_attempt', fail_confirmation)
    monkeypatch.setattr(notify, 'send_telegram_message', lambda *a, **kw: 7)
    result = notify.send_eod_part('message', identity='identity', chat_id='chat')
    assert result.outcome == 'DELIVERY_CONFIRMED_RECORD_UNCERTAIN' and result.intent == 'PRESENT'
    events = part_events(capsys.readouterr().out)
    assert events[-1]['identity_digest'] == result.identity_digest and events[-1]['attempt_id'] == result.attempt_id
    assert json.loads(notify._attempt_path('stocks_eod', 'combo_signal', 'identity').read_text())['state'] == 'POST_STARTED'


def test_transition_failure_after_intent_is_present_and_never_posts(monkeypatch, attempt_store, capsys):
    monkeypatch.setattr(notify, '_transition_attempt', lambda *a, **kw: (_ for _ in ()).throw(OSError('private')))
    monkeypatch.setattr(notify, 'send_telegram_message', lambda *a, **kw: pytest.fail('posted'))
    result = notify.send_eod_part('message', identity='identity', chat_id='chat')
    assert result.outcome == 'NOT_ATTEMPTED' and result.intent == 'PRESENT'
    assert part_events(capsys.readouterr().out)[-1]['intent'] == 'PRESENT'
    assert json.loads(notify._attempt_path('stocks_eod', 'combo_signal', 'identity').read_text())['state'] == 'INTENT_RECORDED'


def test_existing_untrusted_attempt_metadata_is_not_logged(monkeypatch, attempt_store, capsys):
    import hashlib
    identity = 'identity'
    path = notify._attempt_path('stocks_eod', 'combo_signal', identity)
    digest = hashlib.sha256(identity.encode()).hexdigest()
    record = {'schema': 1, 'job': 'stocks_eod', 'notification_type': 'combo_signal',
              'identity_digest': digest, 'attempt_id': 'a' * 32, 'created_at': 'x', 'updated_at': 'x',
              'state': 'HTTP_REJECTED', 'category': 'private-recipient', 'http_status': 'private-message'}
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(record))
    monkeypatch.setattr(notify, 'send_telegram_message', lambda *a, **kw: pytest.fail('posted'))
    result = notify.send_eod_part('message', identity=identity, chat_id='chat')
    assert result.category == 'OtherRejection' and result.http_status is None
    assert 'private-' not in capsys.readouterr().out


def test_multipart_disposition_contains_safe_correlation_for_failed_and_unsent_parts(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(notify, 'DATA', tmp_path)
    monkeypatch.setenv('TELEGRAM_CHAT_ID_STOCKS_EOD', 'private-recipient')
    df = pd.DataFrame([{'symbol': f'PRIVATE{i}', 'signal': 'long', 'lower_date': '2026-12-18'} for i in range(1500)])
    df.to_parquet(tmp_path / 'combo_demo.parquet')
    calls = []
    def send(text, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise notify.TelegramDeliveryError('HTTPError', 400)
        return 5
    monkeypatch.setattr(notify, 'send_telegram_message', send)
    notify.notify_combo_signals('demo', only_if_changed=False, route='stocks_eod')
    output = capsys.readouterr().out
    dispositions = [json.loads(line.split(' ', 1)[1]) for line in output.splitlines()
                    if line.startswith('[NOTIFICATION_DISPOSITION] ')]
    parts = dispositions[-1]['part_details']
    assert len(parts) >= 3 and parts[0]['outcome'] == 'NEWLY_SENT'
    assert parts[1]['outcome'] == 'HTTP_REJECTED' and parts[1]['intent'] == 'PRESENT'
    assert parts[1]['attempt_id'] and len(parts[1]['identity_digest']) == 64
    assert all(part['outcome'] == 'NOT_ATTEMPTED' and part['intent'] == 'UNKNOWN' and
               len(part['identity_digest']) == 64 for part in parts[2:])
    assert 'private-recipient' not in output and 'PRIVATE0' not in output


def test_ambiguous_intent_creation_is_unknown_even_if_write_succeeded(monkeypatch, attempt_store, capsys):
    original = notify._attempt_write
    def write_then_timeout(path, record, revision):
        original(path, record, revision)
        raise OSError('timeout')
    monkeypatch.setattr(notify, '_attempt_write', write_then_timeout)
    monkeypatch.setattr(notify, 'send_telegram_message', lambda *a, **kw: pytest.fail('posted'))
    first = notify.send_eod_part('message', identity='identity', chat_id='chat')
    assert first.outcome == 'NOT_ATTEMPTED' and first.intent == 'UNKNOWN'
    assert notify._attempt_path('stocks_eod', 'combo_signal', 'identity').exists()
    monkeypatch.setattr(notify, '_attempt_write', original)
    second = notify.send_eod_part('message', identity='identity', chat_id='chat')
    assert second.outcome == 'NOT_ATTEMPTED' and second.intent == 'PRESENT'
    assert second.identity_digest == first.identity_digest and second.attempt_id == first.attempt_id
    assert 'timeout' not in capsys.readouterr().out


def test_unexpected_send_exception_preserves_digest_and_is_uncertain(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(notify, 'DATA', tmp_path)
    monkeypatch.setenv('TELEGRAM_CHAT_ID_STOCKS_EOD', 'private-recipient')
    pd.DataFrame([{'symbol': 'PRIVATE-TICKER', 'signal': 'long', 'lower_date': '2026-12-18'}]).to_parquet(tmp_path / 'combo_demo.parquet')
    observed = []
    def unexpected(message, *, identity, **kwargs):
        observed.append(hashlib.sha256(identity.encode('utf-8')).hexdigest())
        raise RuntimeError('private-message private-recipient')
    import hashlib
    monkeypatch.setattr(notify, 'send_eod_part', unexpected)
    notify.notify_combo_signals('demo', only_if_changed=False, route='stocks_eod')
    output = capsys.readouterr().out
    events = part_events(output)
    assert len(observed) == 1 and events[-1]['identity_digest'] == observed[0]
    assert events[-1]['outcome'] == 'DELIVERY_UNCERTAIN' and events[-1]['intent'] == 'UNKNOWN'
    disposition = next(json.loads(line.split(' ', 1)[1]) for line in output.splitlines()
                       if line.startswith('[NOTIFICATION_DISPOSITION] '))
    assert disposition['part_details'][0]['identity_digest'] == observed[0]
    assert 'private-message' not in output and 'private-recipient' not in output and 'PRIVATE-TICKER' not in output
