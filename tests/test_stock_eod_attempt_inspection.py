import json
from io import BytesIO
from datetime import datetime, timezone

import pytest
from botocore.exceptions import ClientError
from diagnostics import inspect_stock_eod_attempt as inspector

DIGEST = 'a' * 64


def record(state='POST_STARTED'):
    now = datetime.now(timezone.utc).isoformat()
    return {'schema': 1, 'job': 'stocks_eod', 'notification_type': 'combo_signal',
            'identity_digest': DIGEST, 'attempt_id': 'b' * 32, 'state': state,
            'created_at': now, 'updated_at': now, 'message_id': 42,
            'arbitrary': 'private message recipient token'}


@pytest.mark.parametrize('state', sorted(inspector.STATES))
def test_inspect_reads_exact_key_and_reports_allowlisted_fields(state):
    class Fake:
        def get_object(self, **kwargs):
            assert kwargs == {'Bucket': inspector.BUCKET, 'Key': inspector.PREFIX + DIGEST + '.json'}
            return {'Body': BytesIO(json.dumps(record(state)).encode())}
    result = inspector.inspect(Fake(), DIGEST)
    assert result['result'] == 'FOUND' and result['state'] == state
    assert result['guidance'] == inspector.GUIDANCE[state]
    assert 'private' not in json.dumps(result)


def test_invalid_digest_never_accesses_s3():
    class Fake:
        def get_object(self, **kwargs):
            pytest.fail('S3 access')
    assert inspector.inspect(Fake(), '../key')['result'] == 'INVALID_DIGEST'


def test_not_found_and_denial_are_distinct_and_sanitized():
    class Fake:
        def __init__(self, code):
            self.code = code
        def get_object(self, **kwargs):
            raise ClientError({'Error': {'Code': self.code, 'Message': 'secret'}}, 'GetObject')
    missing = inspector.inspect(Fake('NoSuchKey'), DIGEST)
    assert missing['result'] == 'NOT_FOUND' and missing['guidance'] == 'UNKNOWN_DO_NOT_RETRY'
    denied = inspector.inspect(Fake('AccessDenied'), DIGEST)
    assert denied['result'] == 'ACCESS_OR_READ_ERROR' and denied['guidance'] == 'UNKNOWN_DO_NOT_RETRY' and 'secret' not in str(denied)


def test_mismatched_or_malicious_record_is_never_echoed():
    data = record()
    data['identity_digest'] = 'private'
    class Fake:
        def get_object(self, **kwargs):
            return {'Body': BytesIO(json.dumps(data).encode())}
    result = inspector.inspect(Fake(), DIGEST)
    assert result['result'] == 'INVALID_RECORD' and 'private' not in str(result)
