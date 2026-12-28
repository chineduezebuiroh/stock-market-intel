from datetime import datetime, timedelta, timezone
import importlib.util
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('weekly_options_publication', ROOT / '.github/scripts/weekly_options_publication.py')
pub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pub)


@pytest.fixture(autouse=True)
def fake_artifact_identity(monkeypatch):
    monkeypatch.setattr(pub, 'artifact_identity', lambda run_id, attempt, token, **kwargs: {
        'name': f'weekly-options-candidate-{run_id}-{attempt}', 'id': int(run_id) * 100 + int(attempt)})


def call(*args, cwd):
    return subprocess.run(['git', *map(str, args)], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repository(tmp_path, monkeypatch):
    remote = tmp_path / 'remote.git'
    subprocess.run(['git', 'init', '--bare', '--initial-branch=main', str(remote)], check=True, capture_output=True)
    work = tmp_path / 'work'
    subprocess.run(['git', 'clone', str(remote), str(work)], check=True, capture_output=True)
    call('config', 'user.email', 'test@example.invalid', cwd=work)
    call('config', 'user.name', 'test', cwd=work)
    for p in pub.TARGETS:
        f = work / p
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text('symbol|name\nOLD|old\n' if p.endswith('.txt') else 'symbol,name\nOLD,old\n')
    (work / 'config').mkdir()
    (work / 'config' / 'policy.csv').write_text('symbol\nAAA\n')
    (work / 'README.md').write_text('initial\n')
    call('add', '.', cwd=work)
    call('commit', '-m', 'base', cwd=work)
    call('push', 'origin', 'main', cwd=work)
    monkeypatch.setattr(pub, 'ROOT', work)
    for p in pub.TARGETS:
        (work / p).write_text('symbol|name\nNEW|new\n' if p.endswith('.txt') else 'symbol,name\nNEW,new\n')
    candidate = tmp_path / 'artifact'
    manifest = pub.capture(candidate, '100', '1')
    manifest['generation_started_at'] = manifest['generated_at']
    return SimpleNamespace(root=work, remote=remote, candidate=candidate, manifest=manifest, tmp=tmp_path)


def advance(repo, *, path='README.md', text='concurrent\n'):
    other = repo.tmp / ('other-' + str(len(list(repo.tmp.glob('other-*')))))
    subprocess.run(['git', 'clone', str(repo.remote), str(other)], check=True, capture_output=True)
    call('config', 'user.email', 'other@example.invalid', cwd=other)
    call('config', 'user.name', 'other', cwd=other)
    (other / path).write_text(text)
    call('add', path, cwd=other)
    call('commit', '-m', 'concurrent change', cwd=other)
    sha = call('rev-parse', 'HEAD', cwd=other)
    call('push', 'origin', 'main', cwd=other)
    return sha


def test_manifest_captures_four_outputs_and_generation_context(repository):
    m = pub.read_candidate(repository.candidate)
    assert set(m['files']) == set(pub.TARGETS)
    assert all(entry['rows'] == 1 and entry['bytes'] > 0 for entry in m['files'].values())
    assert m['checkout_sha'] == call('rev-parse', 'HEAD', cwd=repository.root)
    assert m['run_id'] == '100' and m['run_attempt'] == '1' and m['input_tree_sha256']
    assert {'pandas', 'numpy', 'yfinance'} == set(m['runtime'])


@pytest.mark.parametrize('change', ['missing', 'corrupt', 'stale', 'future', 'missing_manifest'])
def test_invalid_candidate_fails_closed(repository, change):
    f = repository.candidate / pub.TARGETS[0]
    manifest_path = repository.candidate / 'manifest.json'
    if change == 'missing': f.unlink()
    elif change == 'corrupt': f.write_text('corrupted')
    elif change == 'missing_manifest': manifest_path.unlink()
    else:
        data = json.loads(manifest_path.read_text())
        data['generated_at'] = (datetime.now(timezone.utc) + (timedelta(days=1) if change == 'future' else -timedelta(days=8))).isoformat()
        manifest_path.write_text(json.dumps(data))
    with pytest.raises(pub.PublicationError):
        pub.read_candidate(repository.candidate)


def test_unrelated_main_change_is_preserved_and_retry_is_idempotent(repository):
    other = advance(repository)
    sha, status = pub.publish(repository.candidate, repository.manifest)
    assert status == 'PUBLISHED'
    assert call('merge-base', '--is-ancestor', other, sha, cwd=repository.root) == ''
    assert call('show', f'{sha}:README.md', cwd=repository.root) == 'concurrent'
    for path in pub.TARGETS:
        assert call('show', f'{sha}:{path}', cwd=repository.root) == (repository.candidate / path).read_text().strip()
    assert pub.publish(repository.candidate, repository.manifest) == (sha, 'ALREADY_PUBLISHED')


def test_conflicting_reference_change_fails_without_push(repository):
    other = advance(repository, path=pub.TARGETS[0], text='symbol|name\nOTHER|other\n')
    with pytest.raises(pub.PublicationError, match='reference files changed'):
        pub.publish(repository.candidate, repository.manifest)
    assert call('rev-parse', 'refs/heads/main', cwd=repository.remote) == other


def test_changed_generation_inputs_fail_closed(repository):
    advance(repository, path='config/policy.csv', text='symbol\nCHANGED\n')
    with pytest.raises(pub.PublicationError, match='generation inputs changed'):
        pub.publish(repository.candidate, repository.manifest)


def test_nonfastforward_race_refetches_and_preserves_change(repository, monkeypatch):
    original = pub.git
    race = []
    def wrapped(*args, **kwargs):
        if args[0] == 'push' and not race:
            race.append(advance(repository))
        return original(*args, **kwargs)
    monkeypatch.setattr(pub, 'git', wrapped)
    sha, status = pub.publish(repository.candidate, repository.manifest)
    assert status == 'PUBLISHED' and len(race) == 1
    call('merge-base', '--is-ancestor', race[0], sha, cwd=repository.root)
    assert call('show', f'{sha}:README.md', cwd=repository.root) == 'concurrent'


def test_failed_push_exhausts_bound_without_force_or_registry(repository, monkeypatch):
    original = pub.git
    pushes = []
    def wrapped(*args, **kwargs):
        if args[0] == 'push':
            pushes.append(args)
            assert not any('force' in str(a) or str(a).startswith('+') for a in args)
            return SimpleNamespace(returncode=1, stdout='', stderr='failed')
        return original(*args, **kwargs)
    monkeypatch.setattr(pub, 'git', wrapped)
    with pytest.raises(pub.PublicationError, match='publication failed'):
        pub.publish(repository.candidate, repository.manifest, max_attempts=2)
    assert len(pushes) == 2


def test_workflows_share_group_and_artifact_precedes_publish():
    build = yaml.load((ROOT / pub.WORKFLOW).read_text(), Loader=yaml.BaseLoader)
    recovery = yaml.load((ROOT / pub.RECOVER_WORKFLOW).read_text(), Loader=yaml.BaseLoader)
    assert list(build['on']) == ['schedule', 'workflow_dispatch']
    assert list(recovery['on']) == ['workflow_dispatch']
    assert build['concurrency']['group'] == recovery['concurrency']['group'] == 'options-universe'
    assert build['concurrency']['cancel-in-progress'] == recovery['concurrency']['cancel-in-progress'] == 'false'
    steps = build['jobs']['build-options-universe']['steps']
    names = [x.get('name') for x in steps]
    assert names.index(pub.STEP_BUILD) < names.index(pub.STEP_UPLOAD) < names.index(pub.STEP_PUBLISH)
    recovery_steps = str(recovery['jobs']['recover']['steps'])
    assert 'run_build_options_universe.py' not in recovery_steps
    assert 'run_weekly_build_options_universe.py' not in recovery_steps


def test_failed_publication_does_not_mark_registry(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(pub, 'refresh_main', lambda: None)
    monkeypatch.setattr(pub, 'read_candidate', lambda *a: {'run_id':'100','run_attempt':'1'})
    monkeypatch.setattr(pub, 'verify_source_and_supersession', lambda *a, **kw: {'id': 1})
    monkeypatch.setenv('SOURCE_ARTIFACT_ID','1')
    monkeypatch.setattr(pub, 'publish', lambda *a, **kw: (_ for _ in ()).throw(pub.PublicationError('failed')))
    monkeypatch.setattr(pub, 'mark_success', lambda *a: calls.append('marked'))
    monkeypatch.setenv('GH_TOKEN', 'test')
    monkeypatch.setenv('GITHUB_RUN_ID', '100')
    monkeypatch.setattr(pub.sys, 'argv', ['publish', 'publish', '--directory', str(tmp_path)])
    with pytest.raises(SystemExit): pub.main()
    assert calls == []


def fake_source(manifest):
    generated = datetime.fromisoformat(manifest['generated_at'])
    stamp = lambda dt: dt.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    return {'id': int(manifest['run_id']), 'path': pub.WORKFLOW, 'head_branch': 'main',
            'event': 'schedule', 'head_sha': manifest['checkout_sha'],
            'run_attempt': int(manifest['run_attempt']), 'repository': {'full_name': 'owner/repo'},
            'status': 'completed', 'updated_at': stamp(generated + timedelta(minutes=1))}, stamp(generated - timedelta(minutes=1))


def test_recovery_rejects_newer_generation_even_if_queued_earlier(repository, monkeypatch):
    source, start = fake_source(repository.manifest)
    later_start = (datetime.fromisoformat(repository.manifest['generated_at']) + timedelta(seconds=1)).strftime('%Y-%m-%dT%H:%M:%SZ')
    later = {'id': 101, 'run_attempt':1, 'head_branch':'main', 'event':'schedule', 'status':'completed',
             'updated_at':later_start, 'run_started_at':start, 'head_sha':repository.manifest['checkout_sha']}
    def api(endpoint, token):
        if endpoint == '/actions/runs/100/attempts/1': return source
        if '/runs?' in endpoint: return {'workflow_runs':[source | {'updated_at':later_start}, later]}
        raise AssertionError(endpoint)
    def jobs(run_id, token, attempt=None):
        if run_id == '100': return {pub.STEP_BUILD:{'conclusion':'success','started_at':start}, pub.STEP_UPLOAD:{'conclusion':'success'}}
        return {pub.STEP_BUILD:{'conclusion':'success','started_at':later_start}, pub.STEP_UPLOAD:{'conclusion':'success'}}
    monkeypatch.setenv('GITHUB_REPOSITORY','owner/repo')
    monkeypatch.setattr(pub, 'github_json', api)
    monkeypatch.setattr(pub, 'run_jobs', jobs)
    with pytest.raises(pub.PublicationError, match='newer acquisition'):
        pub.verify_source_and_supersession(repository.manifest, token='x', current_run='200', recovery=True)


def test_later_guard_skip_does_not_supersede_candidate(repository, monkeypatch):
    source, start = fake_source(repository.manifest)
    later_start = (datetime.fromisoformat(repository.manifest['generated_at']) + timedelta(seconds=1)).strftime('%Y-%m-%dT%H:%M:%SZ')
    later = {'id':101,'run_attempt':1,'head_branch':'main','event':'schedule','status':'completed','updated_at':later_start,
             'head_sha':repository.manifest['checkout_sha']}
    monkeypatch.setenv('GITHUB_REPOSITORY','owner/repo')
    monkeypatch.setattr(pub, 'github_json', lambda endpoint, token: source if endpoint == '/actions/runs/100/attempts/1' else {'workflow_runs':[source, later]})
    monkeypatch.setattr(pub, 'run_jobs', lambda run_id, token, attempt=None: ({pub.STEP_BUILD:{'conclusion':'success','started_at':start}, pub.STEP_UPLOAD:{'conclusion':'success'}} if run_id == '100' else {pub.STEP_BUILD:{'conclusion':'success','started_at':later_start}, pub.STEP_UPLOAD:{'conclusion':'skipped'}, pub.STEP_CAPTURE:{'conclusion':'skipped'}}))
    pub.verify_source_and_supersession(repository.manifest, token='x', current_run='200', recovery=True)


def test_source_run_provenance_and_attempt_mismatch_rejected(repository, monkeypatch):
    source, _ = fake_source(repository.manifest)
    source['run_attempt'] = 2
    monkeypatch.setenv('GITHUB_REPOSITORY','owner/repo')
    monkeypatch.setattr(pub, 'github_json', lambda *args: source)
    with pytest.raises(pub.PublicationError, match='source run does not match'):
        pub.verify_source_and_supersession(repository.manifest, token='x', current_run='200', recovery=True)


def test_pending_uploaded_candidate_blocks_scheduled_reacquisition(monkeypatch):
    now = datetime.now(timezone.utc)
    recent = (now - timedelta(hours=1)).isoformat()
    prior = {'id':100,'run_attempt':1,'head_branch':'main','event':'schedule','status':'completed','updated_at':recent}
    monkeypatch.setattr(pub, 'workflow_runs', lambda name, token: iter([prior] if name.startswith('weekly_build') else []))
    monkeypatch.setattr(pub, 'run_jobs', lambda run_id, token, attempt=None: {pub.STEP_UPLOAD:{'conclusion':'success'}, pub.STEP_PUBLISH:{'conclusion':'failure'}})
    with pytest.raises(pub.PublicationError, match='awaits publication'):
        pub.assert_no_pending_candidate(token='x', current_run='101', now=now)


def test_verified_recovery_clears_pending_candidate(monkeypatch):
    now = datetime.now(timezone.utc)
    prior = {'id':100,'run_attempt':1,'head_branch':'main','event':'schedule','status':'completed','updated_at':now.isoformat()}
    recovery = {'id':200,'head_branch':'main','event':'workflow_dispatch','status':'completed','conclusion':'success',
                'head_sha':'a'*40,'display_title':'Weekly options recovery 100:1:10001'}
    monkeypatch.setattr(pub, 'workflow_runs', lambda name, token: iter([prior] if name.startswith('weekly_build') else [recovery]))
    monkeypatch.setattr(pub, 'run_jobs', lambda run_id, token, attempt=None: ({pub.STEP_UPLOAD:{'conclusion':'success'}, pub.STEP_PUBLISH:{'conclusion':'failure'}} if run_id == '100' else {pub.STEP_RECOVER:{'conclusion':'success'}}))
    monkeypatch.setattr(pub, 'git', lambda *a, **k: SimpleNamespace(returncode=0))
    pub.assert_no_pending_candidate(token='x', current_run='101', now=now)


def test_registry_mark_only_after_verified_publish(monkeypatch, tmp_path):
    events = []
    monkeypatch.setattr(pub, 'refresh_main', lambda: events.append('fetched'))
    manifest={'run_id':'100','run_attempt':'1'}
    monkeypatch.setattr(pub, 'read_candidate', lambda *a: manifest)
    monkeypatch.setattr(pub, 'verify_source_and_supersession', lambda *a, **kw: (events.append('verified') or {'id': 1}))
    monkeypatch.setenv('SOURCE_ARTIFACT_ID','1')
    monkeypatch.setattr(pub, 'publish', lambda *a, **kw: (events.append('published') or ('a'*40, 'PUBLISHED')))
    monkeypatch.setattr(pub, 'write_receipt', lambda *a: events.append('receipt'))
    monkeypatch.setattr(pub, 'mark_success', lambda *a: events.append('marked'))
    monkeypatch.setenv('GH_TOKEN','test')
    monkeypatch.setenv('GITHUB_RUN_ID','100')
    monkeypatch.setattr(pub.sys, 'argv', ['publish','publish','--directory',str(tmp_path)])
    pub.main()
    assert events == ['fetched','verified','published','receipt','marked']


def test_ambiguous_push_response_rechecks_remote_without_duplicate_commit(repository, monkeypatch):
    original = pub.git
    pushes = []
    def wrapped(*args, **kwargs):
        if args[0] == 'push':
            pushes.append(args)
            result = original(*args, **kwargs)
            assert result.returncode == 0
            return SimpleNamespace(returncode=1, stdout='', stderr='response lost')
        return original(*args, **kwargs)
    monkeypatch.setattr(pub, 'git', wrapped)
    sha, disposition = pub.publish(repository.candidate, repository.manifest)
    assert disposition == 'ALREADY_PUBLISHED' and len(pushes) == 1
    assert call('rev-parse', 'refs/heads/main', cwd=repository.remote) == sha


def test_racing_reference_change_after_rejected_push_fails_closed(repository, monkeypatch):
    original = pub.git
    race = []
    def wrapped(*args, **kwargs):
        if args[0] == 'push' and not race:
            race.append(advance(repository, path=pub.TARGETS[0], text='symbol|name\nOTHER|other\n'))
        return original(*args, **kwargs)
    monkeypatch.setattr(pub, 'git', wrapped)
    with pytest.raises(pub.PublicationError, match='reference files changed'):
        pub.publish(repository.candidate, repository.manifest)
    assert call('rev-parse', 'refs/heads/main', cwd=repository.remote) == race[0]


def test_registry_conditional_retry_preserves_concurrent_job_update(monkeypatch, tmp_path):
    import pandas as pd
    from core import storage, guard
    p = tmp_path / 'registry.parquet'
    original = pd.DataFrame([{'job':'stocks_eod','active':'Yes','last_execution':'2026-01-01T00:00:00+00:00','check_window_hours':20},
                             {'job':'weekly_build_options_universe','active':'Yes','last_execution':'2026-01-01T00:00:00+00:00','check_window_hours':24}])
    original.to_parquet(p, index=False)
    monkeypatch.setattr(guard, '_execution_registry_path', lambda: p)
    real_write = storage.compare_and_swap_bytes
    calls = []
    def concurrent(path, revision, data, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            newer = pd.read_parquet(p)
            newer.loc[newer.job.eq('stocks_eod'), 'last_execution'] = '2026-01-02T00:00:00+00:00'
            newer.to_parquet(p, index=False)
            raise storage.StoragePreconditionFailed('revision changed')
        return real_write(path, revision, data, **kwargs)
    monkeypatch.setattr(storage, 'compare_and_swap_bytes', concurrent)
    pub.mark_success({'generated_at':'2026-01-03T00:00:00+00:00'})
    result = pd.read_parquet(p).set_index('job')
    assert len(calls) == 2
    assert result.loc['stocks_eod','last_execution'] == '2026-01-02T00:00:00+00:00'
    assert result.loc['weekly_build_options_universe','last_execution'] == '2026-01-03T00:00:00+00:00'


def test_registry_later_success_is_not_overwritten(monkeypatch, tmp_path):
    import pandas as pd
    from core import guard
    p = tmp_path / 'registry.parquet'
    pd.DataFrame([{'job':'weekly_build_options_universe','active':'Yes',
                   'last_execution':'2026-01-05T00:00:00+00:00','check_window_hours':24}]).to_parquet(p,index=False)
    monkeypatch.setattr(guard, '_execution_registry_path', lambda: p)
    with pytest.raises(pub.PublicationError, match='later execution'):
        pub.mark_success({'generated_at':'2026-01-03T00:00:00+00:00'})
    assert pd.read_parquet(p).iloc[0]['last_execution'] == '2026-01-05T00:00:00+00:00'


def test_artifact_identity_mismatch_does_not_publish(monkeypatch, tmp_path):
    monkeypatch.setattr(pub, 'read_candidate', lambda *a: {'run_id':'100','run_attempt':'1'})
    monkeypatch.setattr(pub, 'publish', lambda *a: pytest.fail('published'))
    monkeypatch.setenv('SOURCE_RUN_ID','101')
    monkeypatch.setenv('SOURCE_RUN_ATTEMPT','1')
    monkeypatch.setattr(pub.sys, 'argv', ['publish','publish','--recovery','--directory',str(tmp_path)])
    with pytest.raises(SystemExit): pub.main()


def test_unfinished_newer_acquisition_fails_closed(repository, monkeypatch):
    source, start = fake_source(repository.manifest)
    newer = {'id':101,'head_branch':'main','event':'schedule','status':'in_progress'}
    monkeypatch.setenv('GITHUB_REPOSITORY','owner/repo')
    monkeypatch.setattr(pub, 'github_json', lambda endpoint, token: source if endpoint == '/actions/runs/100/attempts/1' else {'workflow_runs':[newer]})
    monkeypatch.setattr(pub, 'run_jobs', lambda *args: {pub.STEP_BUILD:{'conclusion':'success','started_at':start},pub.STEP_UPLOAD:{'conclusion':'success'}})
    with pytest.raises(pub.PublicationError, match='active or ambiguous'):
        pub.verify_source_and_supersession(repository.manifest, token='x', current_run='200', recovery=True)


def test_unverified_later_run_or_missing_history_fails_closed(repository, monkeypatch):
    source, start = fake_source(repository.manifest)
    later = {'id':101,'run_attempt':1,'head_branch':'main','event':'schedule','status':'completed',
             'updated_at':(datetime.now(timezone.utc)+timedelta(minutes=1)).strftime('%Y-%m-%dT%H:%M:%SZ')}
    monkeypatch.setenv('GITHUB_REPOSITORY','owner/repo')
    monkeypatch.setattr(pub, 'github_json', lambda endpoint, token: source if endpoint == '/actions/runs/100/attempts/1' else {'workflow_runs':[later]})
    monkeypatch.setattr(pub, 'run_jobs', lambda run_id, token, attempt=None: ({pub.STEP_BUILD:{'conclusion':'success','started_at':start},pub.STEP_UPLOAD:{'conclusion':'success'}} if run_id == '100' else {}))
    with pytest.raises(pub.PublicationError, match='ordering'):
        pub.verify_source_and_supersession(repository.manifest, token='x', current_run='200', recovery=True)


def test_failed_registry_mark_leaves_publication_recoverable_without_claiming_success(monkeypatch, tmp_path, capsys):
    events=[]
    monkeypatch.setattr(pub, 'refresh_main', lambda: None)
    monkeypatch.setattr(pub, 'read_candidate', lambda *a: {'run_id':'100','run_attempt':'1'})
    monkeypatch.setattr(pub, 'verify_source_and_supersession', lambda *a, **kw: {'id': 1})
    monkeypatch.setenv('SOURCE_ARTIFACT_ID','1')
    monkeypatch.setattr(pub, 'publish', lambda *a, **kw: ('a'*40,'PUBLISHED'))
    monkeypatch.setattr(pub, 'write_receipt', lambda *a: None)
    monkeypatch.setattr(pub, 'mark_success', lambda *a: (_ for _ in ()).throw(pub.PublicationError('marker unconfirmed')))
    monkeypatch.setenv('GH_TOKEN','test');monkeypatch.setenv('GITHUB_RUN_ID','100')
    monkeypatch.setattr(pub.sys,'argv',['publish','publish','--directory',str(tmp_path)])
    with pytest.raises(SystemExit): pub.main()
    output=capsys.readouterr()
    assert '[PUBLISHED]' in output.out and '[REGISTRY]' not in output.out


def test_queued_same_group_acquisition_does_not_block_current_publish(repository, monkeypatch):
    source, start = fake_source(repository.manifest)
    queued = {'id':101,'head_branch':'main','event':'schedule','status':'queued'}
    monkeypatch.setenv('GITHUB_REPOSITORY','owner/repo')
    monkeypatch.setattr(pub, 'github_json', lambda endpoint, token: source if endpoint == '/actions/runs/100/attempts/1' else {'workflow_runs':[queued]})
    monkeypatch.setattr(pub, 'run_jobs', lambda run_id, token, attempt=None: {pub.STEP_BUILD:{'conclusion':'success','started_at':start}, pub.STEP_UPLOAD:{'conclusion':'success'}})
    pub.verify_source_and_supersession(repository.manifest, token='x', current_run='100', recovery=False)


def test_queued_same_group_acquisition_does_not_block_current_prebuild(monkeypatch):
    queued = {'id':101,'head_branch':'main','event':'schedule','status':'queued'}
    monkeypatch.setattr(pub, 'workflow_runs', lambda name, token: iter([queued]))
    monkeypatch.setattr(pub, 'run_jobs', lambda *args: pytest.fail('queued job has not run'))
    pub.assert_no_pending_candidate(token='x', current_run='100')


def test_symlinked_artifact_directory_fails_closed(repository):
    artifact_ref = repository.candidate / 'ref'
    moved = repository.tmp / 'moved-ref'
    artifact_ref.rename(moved)
    artifact_ref.symlink_to(moved, target_is_directory=True)
    with pytest.raises(pub.PublicationError, match='corrupt'):
        pub.read_candidate(repository.candidate)


def test_pending_candidate_is_not_cleared_by_failed_or_wrong_recovery(monkeypatch):
    now = datetime.now(timezone.utc)
    prior = {'id':100,'run_attempt':1,'head_branch':'main','event':'schedule','status':'completed','updated_at':now.isoformat()}
    wrong = {'id':200,'head_branch':'main','event':'workflow_dispatch','status':'completed','conclusion':'success',
             'head_sha':'a'*40,'display_title':'Weekly options recovery 100:2:10002'}
    monkeypatch.setattr(pub, 'workflow_runs', lambda name, token: iter([prior] if name.startswith('weekly_build') else [wrong]))
    monkeypatch.setattr(pub, 'run_jobs', lambda run_id, token, attempt=None: ({pub.STEP_UPLOAD:{'conclusion':'success'}, pub.STEP_PUBLISH:{'conclusion':'failure'}} if run_id == '100' else {pub.STEP_RECOVER:{'conclusion':'success'}}))
    monkeypatch.setattr(pub, 'git', lambda *a, **kw: SimpleNamespace(returncode=0))
    with pytest.raises(pub.PublicationError, match='awaits publication'):
        pub.assert_no_pending_candidate(token='x', current_run='101', now=now)


def test_insufficient_github_history_fails_closed(monkeypatch):
    monkeypatch.setattr(pub, 'github_json', lambda endpoint, token: {})
    with pytest.raises(pub.PublicationError, match='cannot verify prior candidates'):
        list(pub.workflow_runs('weekly_build_options_universe.yml', 'token'))


@pytest.mark.parametrize('later_conclusion', ['skipped', 'failure', 'success'])
def test_same_run_earlier_artifact_remains_pending_on_rerun(monkeypatch, later_conclusion):
    now = datetime.now(timezone.utc)
    run = {'id': 100, 'run_attempt': 2, 'head_branch': 'main', 'event': 'workflow_dispatch',
           'status': 'completed', 'updated_at': now.isoformat()}
    monkeypatch.setattr(pub, 'workflow_runs', lambda name, token: iter([run] if name.startswith('weekly_build') else []))
    def jobs(run_id, token, attempt=None):
        if attempt == '1':
            return {pub.STEP_UPLOAD: {'conclusion': 'success'}, pub.STEP_PUBLISH: {'conclusion': 'failure'}}
        return {pub.STEP_BUILD: {'conclusion': later_conclusion}, pub.STEP_UPLOAD: {'conclusion': 'skipped'}}
    monkeypatch.setattr(pub, 'run_jobs', jobs)
    with pytest.raises(pub.PublicationError, match='awaits publication'):
        pub.assert_no_pending_candidate(token='x', current_run='101', now=now)


def test_running_same_run_rerun_checks_earlier_attempt(monkeypatch):
    now = datetime.now(timezone.utc)
    run = {'id': 100, 'run_attempt': 2, 'head_branch': 'main', 'event': 'workflow_dispatch',
           'status': 'in_progress', 'updated_at': now.isoformat()}
    monkeypatch.setenv('GITHUB_RUN_ATTEMPT', '2')
    monkeypatch.setattr(pub, 'workflow_runs', lambda name, token: iter([run] if name.startswith('weekly_build') else []))
    def jobs(run_id, token, attempt=None):
        assert attempt == '1'
        return {pub.STEP_UPLOAD: {'conclusion': 'success'}, pub.STEP_PUBLISH: {'conclusion': 'failure'}}
    monkeypatch.setattr(pub, 'run_jobs', jobs)
    with pytest.raises(pub.PublicationError, match='awaits publication'):
        pub.assert_no_pending_candidate(token='x', current_run='100', now=now)


@pytest.mark.parametrize('later_conclusion', ['skipped', 'failure', 'success'])
def test_recover_earlier_attempt_after_non_generating_rerun(repository, monkeypatch, later_conclusion):
    source, start = fake_source(repository.manifest)
    later_start = (datetime.fromisoformat(repository.manifest['generated_at']) + timedelta(minutes=1)).strftime('%Y-%m-%dT%H:%M:%SZ')
    rerun = source | {'run_attempt': 2, 'updated_at': later_start}
    monkeypatch.setenv('GITHUB_REPOSITORY', 'owner/repo')
    monkeypatch.setattr(pub, 'github_json', lambda endpoint, token: source if '/attempts/1' in endpoint else {'workflow_runs': [rerun]})
    def jobs(run_id, token, attempt=None):
        if attempt == '1':
            return {pub.STEP_BUILD: {'conclusion': 'success', 'started_at': start}, pub.STEP_UPLOAD: {'conclusion': 'success'}}
        return {pub.STEP_BUILD: {'conclusion': later_conclusion, 'started_at': later_start}, pub.STEP_UPLOAD: {'conclusion': 'skipped'}, pub.STEP_CAPTURE: {'conclusion': 'skipped'}}
    monkeypatch.setattr(pub, 'run_jobs', jobs)
    assert pub.verify_source_and_supersession(repository.manifest, token='x', current_run='200', recovery=True)['id'] == 10001


def test_newer_attempt_candidate_supersedes_earlier(repository, monkeypatch):
    source, start = fake_source(repository.manifest)
    later_start = (datetime.fromisoformat(repository.manifest['generated_at']) + timedelta(minutes=1)).strftime('%Y-%m-%dT%H:%M:%SZ')
    rerun = source | {'run_attempt': 2, 'updated_at': later_start}
    monkeypatch.setenv('GITHUB_REPOSITORY', 'owner/repo')
    monkeypatch.setattr(pub, 'github_json', lambda endpoint, token: source if '/attempts/1' in endpoint else {'workflow_runs': [rerun]})
    monkeypatch.setattr(pub, 'run_jobs', lambda run_id, token, attempt=None: {
        pub.STEP_BUILD: {'conclusion': 'success', 'started_at': start if attempt == '1' else later_start},
        pub.STEP_UPLOAD: {'conclusion': 'success'}})
    with pytest.raises(pub.PublicationError, match='newer acquisition'):
        pub.verify_source_and_supersession(repository.manifest, token='x', current_run='200', recovery=True)


def test_receipt_prevents_reacquisition_even_if_shared_registry_loses_marker(repository, monkeypatch):
    from core import guard
    import pandas as pd
    receipt = repository.tmp / 'receipt.json'
    monkeypatch.setattr(pub, 'receipt_path', lambda: receipt)
    commit, _ = pub.publish(repository.candidate, repository.manifest)
    artifact = {'id': 10001, 'name': 'weekly-options-candidate-100-1'}
    pub.write_receipt(repository.manifest, artifact, commit)
    registry = repository.tmp / 'execution_registry.parquet'
    pd.DataFrame([{'job': 'weekly_build_options_universe', 'last_execution': '2000-01-01T00:00:00Z'}]).to_parquet(registry)
    monkeypatch.setattr(guard, '_execution_registry_path', lambda: registry)
    assert pub.recently_published()
    # A retry after an unrelated commit must retain the original receipt.
    advance(repository)
    second, status = pub.publish(repository.candidate, repository.manifest)
    assert status == 'ALREADY_PUBLISHED'
    original = receipt.read_bytes()
    pub.write_receipt(repository.manifest, artifact, second)
    assert receipt.read_bytes() == original
    assert pub.recently_published()


def test_receipt_requires_actual_current_files(repository, monkeypatch):
    monkeypatch.setattr(pub, 'receipt_path', lambda: repository.tmp / 'receipt.json')
    commit, _ = pub.publish(repository.candidate, repository.manifest)
    pub.write_receipt(repository.manifest, {'id': 10001, 'name': 'weekly-options-candidate-100-1'}, commit)
    advance(repository, path=pub.TARGETS[0], text='symbol|name\nOTHER|other\n')
    with pytest.raises(pub.PublicationError, match='does not match'):
        pub.recently_published()


def test_receipt_write_race_does_not_overwrite_newer_candidate(repository, monkeypatch):
    from core import storage
    path = repository.tmp / 'receipt.json'
    monkeypatch.setattr(pub, 'receipt_path', lambda: path)
    commit, _ = pub.publish(repository.candidate, repository.manifest)
    original = storage.compare_and_swap_bytes
    calls = []
    def race(path, revision, data, **kwargs):
        if not calls:
            calls.append(True)
            newer = json.loads(data)
            newer['generated_at'] = (datetime.fromisoformat(newer['generated_at']) + timedelta(minutes=1)).isoformat()
            path.write_text(json.dumps(newer))
            raise storage.StoragePreconditionFailed('race')
        return original(path, revision, data, **kwargs)
    monkeypatch.setattr(storage, 'compare_and_swap_bytes', race)
    with pytest.raises(pub.PublicationError, match='newer'):
        pub.write_receipt(repository.manifest, {'id': 10001, 'name': 'candidate'}, commit)
    assert len(calls) == 1


def test_receipt_failure_does_not_mark_registry(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(pub, 'refresh_main', lambda: None)
    monkeypatch.setattr(pub, 'read_candidate', lambda *a: {'run_id': '100', 'run_attempt': '1'})
    monkeypatch.setattr(pub, 'verify_source_and_supersession', lambda *a, **kw: {'id': 1})
    monkeypatch.setenv('SOURCE_ARTIFACT_ID','1')
    monkeypatch.setattr(pub, 'publish', lambda *a: ('a' * 40, 'PUBLISHED'))
    monkeypatch.setattr(pub, 'write_receipt', lambda *a: (_ for _ in ()).throw(pub.PublicationError('receipt failed')))
    monkeypatch.setattr(pub, 'mark_success', lambda *a: calls.append('marked'))
    monkeypatch.setenv('GH_TOKEN', 'test'); monkeypatch.setenv('GITHUB_RUN_ID', '100')
    monkeypatch.setattr(pub.sys, 'argv', ['publish', 'publish', '--directory', str(tmp_path)])
    with pytest.raises(SystemExit): pub.main()
    assert not calls


def test_artifact_api_paginates_and_uses_immutable_id(monkeypatch):
    # Undo the default fake to exercise the real API parsing without network calls.
    monkeypatch.undo()
    real = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(real)
    requested = []
    def api(endpoint, token):
        requested.append(endpoint)
        if endpoint.endswith('&page=1'):
            return {'artifacts': [{'name': f'other-{n}', 'id': n, 'expired': False} for n in range(100)]}
        return {'artifacts': [{'name': 'weekly-options-candidate-100-1', 'id': 12345, 'expired': False}]}
    monkeypatch.setattr(real, 'github_json', api)
    assert real.artifact_identity('100', '1', 'token')['id'] == 12345
    assert len(requested) == 2


def test_wrong_artifact_id_never_publishes(monkeypatch, tmp_path):
    monkeypatch.setattr(pub, 'refresh_main', lambda: None)
    monkeypatch.setattr(pub, 'read_candidate', lambda *a: {'run_id': '100', 'run_attempt': '1'})
    monkeypatch.setattr(pub, 'verify_source_and_supersession', lambda *a, **k: {'id': 123})
    monkeypatch.setattr(pub, 'publish', lambda *a: pytest.fail('must not publish'))
    monkeypatch.setenv('GH_TOKEN', 'test'); monkeypatch.setenv('GITHUB_RUN_ID', '100')
    monkeypatch.setenv('SOURCE_ARTIFACT_ID', '456')
    monkeypatch.setattr(pub.sys, 'argv', ['publish', 'publish', '--directory', str(tmp_path)])
    with pytest.raises(SystemExit): pub.main()


def test_publication_ci_executes_pytest():
    ci = yaml.load((ROOT / '.github/workflows/dev.yml').read_text(), Loader=yaml.BaseLoader)
    steps = ci['jobs']['ci']['steps']
    assert any('pytest' in step.get('run', '') and 'test_weekly_options_publication.py' in step.get('run', '') for step in steps)


def test_newer_successful_build_with_failed_capture_blocks_old_recovery(repository, monkeypatch):
    source, start = fake_source(repository.manifest)
    later_start = (datetime.fromisoformat(repository.manifest['generated_at']) + timedelta(minutes=1)).strftime('%Y-%m-%dT%H:%M:%SZ')
    later = source | {'id': 101, 'updated_at': later_start}
    monkeypatch.setenv('GITHUB_REPOSITORY', 'owner/repo')
    monkeypatch.setattr(pub, 'github_json', lambda endpoint, token: source if '/attempts/1' in endpoint else {'workflow_runs': [later]})
    def jobs(run_id, token, attempt=None):
        if run_id == '100':
            return {pub.STEP_BUILD: {'conclusion': 'success', 'started_at': start}, pub.STEP_UPLOAD: {'conclusion': 'success'}}
        return {pub.STEP_BUILD: {'conclusion': 'success', 'started_at': later_start},
                pub.STEP_CAPTURE: {'conclusion': 'failure'}, pub.STEP_UPLOAD: {'conclusion': 'skipped'}}
    monkeypatch.setattr(pub, 'run_jobs', jobs)
    with pytest.raises(pub.PublicationError, match='newer acquisition'):
        pub.verify_source_and_supersession(repository.manifest, token='x', current_run='200', recovery=True)


@pytest.mark.parametrize(('elapsed', 'protected'), [
    (timedelta(hours=25), True),
    (timedelta(days=3), True),
    (timedelta(days=7), False),
])
def test_receipt_cycle_survives_lost_registry_marker(repository, monkeypatch, elapsed, protected):
    from core import guard
    import pandas as pd
    receipt = repository.tmp / 'receipt.json'
    monkeypatch.setattr(pub, 'receipt_path', lambda: receipt)
    started = datetime(2026, 12, 27, 12, tzinfo=timezone.utc)  # Sunday in New York
    repository.manifest['generated_at'] = started.isoformat()
    repository.manifest['generation_started_at'] = started.isoformat()
    commit, _ = pub.publish(repository.candidate, repository.manifest)
    pub.write_receipt(repository.manifest, {'id': 10001, 'name': 'weekly-options-candidate-100-1'}, commit)
    registry = repository.tmp / 'registry.parquet'
    pd.DataFrame([{'job': 'weekly_build_options_universe', 'last_execution': '2000-01-01T00:00:00Z'}]).to_parquet(registry)
    monkeypatch.setattr(guard, '_execution_registry_path', lambda: registry)
    assert pub.recently_published(now=started + elapsed) is protected


def test_delayed_build_does_not_claim_the_following_week(repository, monkeypatch):
    monkeypatch.setattr(pub, 'receipt_path', lambda: repository.tmp / 'receipt.json')
    start = datetime(2026, 12, 26, 20, tzinfo=timezone.utc)  # Saturday NY
    generated = datetime(2026, 12, 27, 12, tzinfo=timezone.utc)  # Sunday NY
    repository.manifest['generation_started_at'] = start.isoformat()
    repository.manifest['generated_at'] = generated.isoformat()
    commit, _ = pub.publish(repository.candidate, repository.manifest)
    pub.write_receipt(repository.manifest, {'id': 10001, 'name': 'weekly-options-candidate-100-1'}, commit)
    assert not pub.recently_published(now=generated + timedelta(hours=1))


def test_same_cycle_changed_reference_fails_closed_after_three_days(repository, monkeypatch):
    monkeypatch.setattr(pub, 'receipt_path', lambda: repository.tmp / 'receipt.json')
    start = datetime(2026, 12, 27, 12, tzinfo=timezone.utc)
    repository.manifest['generation_started_at'] = repository.manifest['generated_at'] = start.isoformat()
    commit, _ = pub.publish(repository.candidate, repository.manifest)
    pub.write_receipt(repository.manifest, {'id': 10001, 'name': 'weekly-options-candidate-100-1'}, commit)
    advance(repository, path=pub.TARGETS[0], text='symbol|name\nOTHER|other\n')
    with pytest.raises(pub.PublicationError, match='does not match'):
        pub.recently_published(now=start + timedelta(days=3))
    assert not pub.recently_published(now=start + timedelta(days=7))


def test_new_york_cycle_respects_dst_and_sunday_boundary():
    assert str(pub.weekly_cycle(datetime(2026, 3, 8, 4, 59, tzinfo=timezone.utc))) == '2026-03-01'
    assert str(pub.weekly_cycle(datetime(2026, 3, 8, 5, 0, tzinfo=timezone.utc))) == '2026-03-08'
    assert str(pub.weekly_cycle(datetime(2026, 11, 1, 3, 59, tzinfo=timezone.utc))) == '2026-10-25'
    assert str(pub.weekly_cycle(datetime(2026, 11, 1, 4, 0, tzinfo=timezone.utc))) == '2026-11-01'


@pytest.mark.parametrize('failure', ['receipt', 'registry'])
def test_recovery_after_push_failure_boundaries_is_idempotent(repository, monkeypatch, failure):
    receipt = repository.tmp / 'receipt.json'
    monkeypatch.setattr(pub, 'receipt_path', lambda: receipt)
    monkeypatch.setattr(pub, 'read_candidate', lambda *a: repository.manifest)
    monkeypatch.setattr(pub, 'verify_source_and_supersession', lambda *a, **kw: {'id': 10001, 'name': 'weekly-options-candidate-100-1'})
    monkeypatch.setenv('GH_TOKEN', 'test'); monkeypatch.setenv('GITHUB_RUN_ID', '100')
    monkeypatch.setenv('SOURCE_ARTIFACT_ID', '10001')
    monkeypatch.setattr(pub.sys, 'argv', ['publish', 'publish', '--directory', str(repository.candidate)])
    real_receipt = pub.write_receipt
    calls = []
    def receipt_write(*args):
        calls.append('receipt')
        if failure == 'receipt' and calls.count('receipt') == 1:
            raise pub.PublicationError('receipt unavailable')
        return real_receipt(*args)
    def mark(*args):
        calls.append('registry')
        if failure == 'registry' and calls.count('registry') == 1:
            raise pub.PublicationError('registry unavailable')
    monkeypatch.setattr(pub, 'write_receipt', receipt_write)
    monkeypatch.setattr(pub, 'mark_success', mark)
    with pytest.raises(SystemExit): pub.main()
    committed = call('rev-parse', 'refs/heads/main', cwd=repository.remote)
    first_receipt = receipt.read_bytes() if receipt.exists() else None
    pub.main()
    assert call('rev-parse', 'refs/heads/main', cwd=repository.remote) == committed
    assert receipt.is_file() and (first_receipt is None or receipt.read_bytes() == first_receipt)
    assert calls[-1] == 'registry'


@pytest.mark.parametrize(('event', 'force', 'skip'), [
    ('workflow_dispatch', 'false', True),
    ('workflow_dispatch', 'true', False),
    ('schedule', 'true', True),
])
def test_explicit_manual_force_is_the_only_same_cycle_override(monkeypatch, tmp_path, event, force, skip):
    output = tmp_path / 'output'
    monkeypatch.setattr(pub, 'assert_no_pending_candidate', lambda **kwargs: None)
    monkeypatch.setattr(pub, 'recently_published', lambda: True)
    monkeypatch.setenv('GH_TOKEN', 'test'); monkeypatch.setenv('GITHUB_RUN_ID', '100')
    monkeypatch.setenv('GITHUB_EVENT_NAME', event); monkeypatch.setenv('FORCE_REFRESH', force)
    monkeypatch.setenv('GITHUB_OUTPUT', str(output))
    monkeypatch.setattr(pub.sys, 'argv', ['publication', 'prebuild'])
    pub.main()
    assert output.exists() is skip


def test_manual_force_does_not_bypass_pending_candidate(monkeypatch):
    monkeypatch.setattr(pub, 'assert_no_pending_candidate', lambda **kwargs: (_ for _ in ()).throw(pub.PublicationError('pending')))
    monkeypatch.setattr(pub, 'recently_published', lambda: pytest.fail('pending must be checked first'))
    monkeypatch.setenv('GH_TOKEN', 'test'); monkeypatch.setenv('GITHUB_RUN_ID', '100')
    monkeypatch.setenv('GITHUB_EVENT_NAME', 'workflow_dispatch'); monkeypatch.setenv('FORCE_REFRESH', 'true')
    monkeypatch.setattr(pub.sys, 'argv', ['publication', 'prebuild'])
    with pytest.raises(SystemExit): pub.main()


def test_failed_or_delayed_schedules_do_not_make_old_receipt_current(repository, monkeypatch):
    monkeypatch.setattr(pub, 'receipt_path', lambda: repository.tmp / 'receipt.json')
    start = datetime(2026, 12, 27, 12, tzinfo=timezone.utc)
    repository.manifest['generation_started_at'] = repository.manifest['generated_at'] = start.isoformat()
    commit, _ = pub.publish(repository.candidate, repository.manifest)
    pub.write_receipt(repository.manifest, {'id': 10001, 'name': 'weekly-options-candidate-100-1'}, commit)
    # A failed following Sunday creates no new receipt; delayed attempts that
    # week, and the following Sunday's schedule, still require a refresh.
    for elapsed in (timedelta(days=7, hours=2), timedelta(days=8), timedelta(days=14)):
        assert not pub.recently_published(now=start + elapsed)


def test_expired_unresolved_candidate_still_blocks_fresh_acquisition(monkeypatch):
    now = datetime.now(timezone.utc)
    run = {'id': 100, 'run_attempt': 1, 'head_branch': 'main', 'event': 'schedule',
           'status': 'completed', 'updated_at': (now - timedelta(days=30)).isoformat()}
    monkeypatch.setattr(pub, 'workflow_runs', lambda name, token: iter([run] if name.startswith('weekly_build') else []))
    monkeypatch.setattr(pub, 'run_jobs', lambda *a: {
        pub.STEP_UPLOAD: {'conclusion': 'success'}, pub.STEP_PUBLISH: {'conclusion': 'failure'}})
    with pytest.raises(pub.PublicationError, match='awaits publication'):
        pub.assert_no_pending_candidate(token='test', current_run='101', now=now)


def test_expired_artifact_metadata_is_only_allowed_for_pending_check(monkeypatch):
    monkeypatch.undo()
    real = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(real)
    monkeypatch.setattr(real, 'github_json', lambda endpoint, token: {
        'artifacts': [{'name': 'weekly-options-candidate-100-1', 'id': 12345, 'expired': True}]})
    assert real.artifact_identity('100', '1', 'token', allow_expired=True)['id'] == 12345
    with pytest.raises(real.PublicationError, match='expired'):
        real.artifact_identity('100', '1', 'token')
