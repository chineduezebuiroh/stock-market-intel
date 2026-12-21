"""Read four known S3 objects and report aggregate evidence only; never send."""
import hashlib
from io import BytesIO
import json
import os
import sys
from collections import Counter
from pathlib import Path

import boto3
import pandas as pd

# Historical implementation, not the potentially changed PR checkout.
sys.path.insert(0, os.environ['HISTORICAL_CHECKOUT'])
from core.notify import extract_signals_from_combo, format_signal_message, _pick_asof

BUCKET = 'stock-intel-data-prod'
KEYS = {
    'history': 'data/combo_history/stocks/stocks_c_dwm_all/combo_stocks_c_dwm_all_asof=2026-12-19T06-14-17.parquet',
    'live': 'data/combo_stocks_c_dwm_all.parquet',
    'pointer': 'data/snapshots/stocks/eod/current.json',
    'registry': 'data/_runs/execution_registry.parquet',
}
s3 = boto3.client('s3', region_name='us-east-1')
objects = {name: s3.get_object(Bucket=BUCKET, Key=key)['Body'].read() for name, key in KEYS.items()}
historical = pd.read_parquet(BytesIO(objects['history']))
rows = extract_signals_from_combo(historical)
msg = format_signal_message(combo_name='stocks_c_dwm_all', asof=_pick_asof(historical), rows=rows)
# Only certify a restricted, unambiguous subset. Untrusted dynamic text can
# introduce entities even if delimiters happen to be balanced.
unsafe = sum(any(ch in (r.symbol + (r.side or '')) for ch in '*_`[\\') for r in rows)
registry = pd.read_parquet(BytesIO(objects['registry']))
registry = registry[registry['job'].astype(str).str.strip() == 'stocks_eod']
pointer = json.loads(objects['pointer'])
result = {
    'history_key': KEYS['history'],
    'sha256': {k: hashlib.sha256(v).hexdigest() for k, v in objects.items()},
    'history_matches_live_bytes': objects['history'] == objects['live'],
    'history_rows': len(historical),
    'signals': {k: Counter(r.signal for r in rows)[k] for k in ('long', 'short', 'watch', 'anti')},
    'raw_characters': len(msg), 'raw_utf8_bytes': len(msg.encode('utf-8')),
    'dynamic_rows_with_legacy_markdown_metacharacters': unsafe,
    # This is not a Telegram parser; parsed length is not claimed when unsafe.
    'parsed_characters_if_restricted_subset': (len(msg) - msg.count('*') - msg.count('`')) if not unsafe else None,
    'markdown_validity': 'unconfirmed: restricted delimiter count is not Telegram validation',
    'pointer': {k: pointer.get(k) for k in ('family_run_id', 'previous_family_run_id', 'committed_at_utc')},
    'registry': registry[['job', 'active', 'last_execution', 'check_window_hours']].astype(str).to_dict('records'),
}
print(json.dumps(result, sort_keys=True))
