from __future__ import annotations

import importlib.util
from io import BytesIO
from pathlib import Path

from botocore.exceptions import ClientError

PATH = Path(__file__).resolve().parents[1] / '.github/scripts/preflight_stock_eod_s3_permissions.py'
spec = importlib.util.spec_from_file_location('eod_s3_preflight', PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def error(code, status):
    return ClientError({'Error': {'Code': code, 'Message': 'sensitive-secret'},
                        'ResponseMetadata': {'HTTPStatusCode': status}}, 'Operation')


class FakeSTS:
    def get_caller_identity(self):
        return {'Arn': 'arn:aws:iam::123456789012:user/sensitive-name'}


class FakeS3:
    def __init__(self):
        self.value = None
        self.etag = None
        self.writes = []
        self.forbid_missing_read = False
        self.accept_stale = False
        self.create_failure = None

    def get_object(self, **kwargs):
        if self.value is None:
            raise error('AccessDenied', 403) if self.forbid_missing_read else error('NoSuchKey', 404)
        return {'Body': BytesIO(self.value), 'ETag': self.etag, 'ServerSideEncryption': 'aws:kms'}

    def put_object(self, **kwargs):
        self.writes.append(kwargs)
        if self.create_failure and kwargs.get('IfNoneMatch'):
            raise self.create_failure
        if kwargs.get('IfNoneMatch') == '*' and self.value is not None:
            raise error('PreconditionFailed', 412)
        if kwargs.get('IfMatch') and kwargs['IfMatch'] != self.etag and not self.accept_stale:
            raise error('PreconditionFailed', 412)
        self.value = kwargs['Body']
        self.etag = f'"{len(self.writes)}"'
        return {'ETag': self.etag, 'ServerSideEncryption': 'aws:kms'}


def test_complete_protocol_with_conditionals_and_no_sensitive_result():
    s3 = FakeS3()
    key = module.PREFIX + 'a' * 64 + '.json'
    result = module.run(FakeSTS(), s3, key)
    assert all(item['result'] == 'PASS' for item in result['gates'].values())
    assert result['encryption'] == 'aws:kms'
    assert result['test_key'] == key
    assert 'sensitive-name' not in str(result) and '123456789012' not in str(result)
    assert len(s3.writes) == 3 and all(call['Key'] == key for call in s3.writes)
    assert s3.writes[0]['IfNoneMatch'] == '*'
    assert s3.writes[1]['IfMatch'] == s3.writes[2]['IfMatch'] == '"1"'
    assert s3.value == module.UPDATED


def test_missing_access_denied_prevents_all_writes():
    s3 = FakeS3()
    s3.forbid_missing_read = True
    result = module.run(FakeSTS(), s3, module.PREFIX + 'a' * 64 + '.json')
    assert result['gates']['missing_read'] == {'result': 'FAIL', 'category': 'ACCESS_DENIED'}
    assert not s3.writes and result['gates']['conditional_create']['result'] == 'SKIP'
    assert 'sensitive-secret' not in str(result)


def test_existing_key_is_never_overwritten():
    s3 = FakeS3()
    s3.value, s3.etag = b'existing', '"existing"'
    result = module.run(FakeSTS(), s3, module.PREFIX + 'a' * 64 + '.json')
    assert result['gates']['missing_read']['category'] == 'OBJECT_ALREADY_EXISTS'
    assert not s3.writes and s3.value == b'existing'


def test_race_collision_is_rejected_by_conditional_create():
    s3 = FakeS3()
    s3.create_failure = error('PreconditionFailed', 412)
    result = module.run(FakeSTS(), s3, module.PREFIX + 'a' * 64 + '.json')
    assert result['gates']['conditional_create'] == {'result': 'FAIL', 'category': 'PRECONDITION_FAILED'}
    assert len(s3.writes) == 1


def test_kms_failure_category_is_sanitized_and_stops_protocol():
    s3 = FakeS3()
    s3.create_failure = error('KMS.AccessDeniedException', 403)
    result = module.run(FakeSTS(), s3, module.PREFIX + 'a' * 64 + '.json')
    assert result['gates']['conditional_create']['category'] == 'KMS_ERROR'
    assert result['gates']['created_read']['result'] == 'SKIP'
    assert 'sensitive-secret' not in str(result)


def test_incorrectly_accepted_stale_write_fails_both_gates():
    s3 = FakeS3()
    s3.accept_stale = True
    result = module.run(FakeSTS(), s3, module.PREFIX + 'a' * 64 + '.json')
    assert result['gates']['stale_rejected'] == {'result': 'FAIL', 'category': 'STALE_WRITE_ACCEPTED'}
    assert result['gates']['unchanged_after_stale'] == {'result': 'FAIL', 'category': 'OBJECT_CHANGED'}


def test_main_uses_one_unique_sha_shaped_key_per_run(monkeypatch, capsys):
    import json
    import re
    monkeypatch.setenv('AWS_ACCESS_KEY_ID', 'fake-access-key')
    monkeypatch.setenv('AWS_SECRET_ACCESS_KEY', 'fake-secret-key')
    runs = []
    def client(service, **kwargs):
        assert kwargs['config'].retries['total_max_attempts'] == 1
        if service == 'sts':
            return FakeSTS()
        s3 = FakeS3()
        runs.append(s3)
        return s3
    monkeypatch.setattr(module.boto3, 'client', client)
    keys = []
    for _ in range(2):
        assert module.main() == 0
        lines = capsys.readouterr().out.splitlines()
        info, result = (json.loads(line) for line in lines)
        keys.append(info['test_key'])
        assert info['test_key'] == result['test_key']
        assert re.fullmatch(re.escape(module.PREFIX) + r'[0-9a-f]{64}\.json', info['test_key'])
        assert 'fake-access-key' not in ''.join(lines) and 'fake-secret-key' not in ''.join(lines)
    assert keys[0] != keys[1]
    assert all(len({write['Key'] for write in s3.writes}) == 1 for s3 in runs)


def test_main_missing_configured_credentials_never_calls_aws(monkeypatch, capsys):
    monkeypatch.delenv('AWS_ACCESS_KEY_ID', raising=False)
    monkeypatch.delenv('AWS_SECRET_ACCESS_KEY', raising=False)
    monkeypatch.setattr(module.boto3, 'client', lambda *a, **kw: (_ for _ in ()).throw(AssertionError('called AWS')))
    assert module.main() == 1
    assert 'MISSING_CONFIGURED_CREDENTIALS' in capsys.readouterr().out


def test_missing_object_get_classification_matches_production_storage(monkeypatch, tmp_path):
    """The preflight must agree with the PR #64 new-attempt read boundary."""
    import pytest
    from core import storage

    monkeypatch.setattr(storage, 'DATA', tmp_path)
    monkeypatch.setattr(storage, '_DATA_BACKEND', 's3')
    monkeypatch.setenv('S3_BUCKET_DATA', module.BUCKET)
    monkeypatch.setenv('S3_PREFIX_DATA', 'data')
    path = tmp_path / '_alerts/delivery_attempts_4h/stocks_eod/combo_signal' / ('a' * 64 + '.json')
    key = module.PREFIX + 'a' * 64 + '.json'

    for code, status, expected_missing in [
        ('NoSuchKey', 404, True), ('NotFound', 404, True), ('404', 404, True),
        ('AccessDenied', 403, False), ('403', 403, False), ('NoSuchBucket', 404, False),
    ]:
        class ErrorS3:
            def __init__(self):
                self.write_calls = 0
            def get_object(self, **kwargs):
                raise error(code, status)
            def put_object(self, **kwargs):
                self.write_calls += 1
                raise error('PreconditionFailed', 412)

        s3 = ErrorS3()
        monkeypatch.setattr(storage, '_s3_client', lambda: s3)
        if expected_missing:
            assert storage.read_bytes_with_revision(path).data is None
        else:
            with pytest.raises(ClientError):
                storage.read_bytes_with_revision(path)
        result = module.run(FakeSTS(), s3, key)
        assert (result['gates']['missing_read']['result'] == 'PASS') == expected_missing
        assert s3.write_calls == (1 if expected_missing else 0)
        if code in {'AccessDenied', '403'}:
            assert result['gates']['missing_read']['category'] == 'ACCESS_DENIED'
            assert result['gates']['conditional_create']['result'] == 'SKIP'
