"""v1.1 timeout escape + structured diagnostics tests (GPU-free).

Covers: bounded_wait success / timeout-raise / degraded-wait / disabled paths,
structured diagnostic JSON envelope (event/stage/elapsed/node_key/pid),
watchdog_wait for the async path (completion + exit-escape via subprocess),
and collect_error_diagnostic.

Run:  python tests/test_timeout_diag.py   (no GPU needed)
"""
import io
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from deep_ep import diagnostics as D  # noqa: E402

_REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')


class NeverWork:
    def is_completed(self):
        return False

    def wait(self):
        raise AssertionError('wait() must not be reached on the timeout path')


class DoneWork:
    def __init__(self):
        self.waited = False

    def is_completed(self):
        return True

    def wait(self):
        self.waited = True


class ExplodingWork:
    def __init__(self):
        self.waited = False

    def is_completed(self):
        raise RuntimeError('backend cannot report completion')

    def wait(self):
        self.waited = True


def _capture_stderr(fn):
    buf = io.StringIO()
    old = sys.stderr
    sys.stderr = buf
    try:
        fn()
    finally:
        sys.stderr = old
    return buf.getvalue()


def _parse_diags(text):
    return [json.loads(line[len('DEEP_EP_DIAG: '):])
            for line in text.splitlines() if line.startswith('DEEP_EP_DIAG: ')]


def test_bounded_wait_success():
    work = DoneWork()
    err = _capture_stderr(lambda: D.bounded_wait(work, 'ok.stage', budget_s=1.0))
    assert work.waited
    assert err == '', f'unexpected diagnostics on success path: {err}'
    print('[bounded_wait/success] OK')


def test_bounded_wait_timeout_raise():
    os.environ['DEEP_EP_ORCH_TIMEOUT_S'] = '0.3'
    os.environ['DEEP_EP_TRANSPORT_TIMEOUT_ACTION'] = 'raise'
    raised = []

    def run():
        try:
            D.bounded_wait(NeverWork(), 'test.timeout', budget_s=0.3,
                           context={'rank': 0, 'send_bytes': 123})
        except D.TransportTimeoutError as exc:
            raised.append(exc)

    err = _capture_stderr(run)
    assert len(raised) == 1, 'expected TransportTimeoutError'
    assert raised[0].stage == 'test.timeout'
    assert raised[0].budget_s == 0.3
    diags = _parse_diags(err)
    assert len(diags) == 1, diags
    rec = diags[0]
    assert rec['event'] == 'deep_ep.transport_timeout'
    assert rec['stage'] == 'test.timeout'
    assert rec['send_bytes'] == 123
    assert 'elapsed_s' in rec and 'budget_s' in rec
    assert 'pid' in rec and 'node_key' in rec  # identity envelope attached
    assert rec['elapsed_s'] >= 0.25  # actually waited ~the budget
    del os.environ['DEEP_EP_ORCH_TIMEOUT_S']
    del os.environ['DEEP_EP_TRANSPORT_TIMEOUT_ACTION']
    print('[bounded_wait/timeout-raise] OK')


def test_bounded_wait_degraded():
    work = ExplodingWork()
    err = _capture_stderr(lambda: D.bounded_wait(work, 'degraded.stage', budget_s=1.0))
    assert work.waited, 'degraded path must fall back to blocking wait'
    diags = _parse_diags(err)
    assert any(d['event'] == 'deep_ep.collective_wait_degraded' for d in diags), diags
    print('[bounded_wait/degraded] OK')


def test_bounded_wait_disabled():
    work = DoneWork()
    err = _capture_stderr(lambda: D.bounded_wait(work, 'unbounded.stage', budget_s=-1))
    assert work.waited
    assert err == ''
    print('[bounded_wait/disabled] OK')


def test_watchdog_completion():
    # async path: completed works => watchdog returns quietly
    work = DoneWork()
    err = _capture_stderr(lambda: D.watchdog_wait([work], 'wd.ok', budget_s=2.0))
    assert err == '', f'unexpected watchdog diagnostics: {err}'
    time.sleep(0.15)  # let the daemon thread observe completion and exit
    print('[watchdog/completion] OK')


def test_watchdog_exit_escape():
    # async path timeout: cross-thread raise is impossible => process escape
    # with exit code 97 + structured diagnostic (verified in a subprocess).
    script = (
        'import sys; sys.path.insert(0, %r)\n'
        'import time\n'
        'from deep_ep import diagnostics as D\n'
        'class N:\n'
        '    def is_completed(self): return False\n'
        '    def wait(self): pass\n'
        'D.watchdog_wait([N()], "wd.timeout", budget_s=0.4, context={"rank": 1})\n'
        'time.sleep(5)  # stay alive until the watchdog fires\n'
        'print("SHOULD_NOT_REACH")\n' % _REPO_ROOT)
    env = dict(os.environ, DEEP_EP_TRANSPORT_TIMEOUT_ACTION='exit')
    proc = subprocess.run([sys.executable, '-c', script], env=env,
                          capture_output=True, text=True, timeout=30)
    assert proc.returncode == 97, f'expected exit 97, got {proc.returncode}: {proc.stderr}'
    assert 'SHOULD_NOT_REACH' not in proc.stdout
    diags = _parse_diags(proc.stderr)
    assert any(d['event'] == 'deep_ep.transport_timeout' and d.get('async_path')
               for d in diags), diags
    print('[watchdog/exit-escape] OK (exit 97 + async diagnostic)')


def test_collect_error_diagnostic():
    err = _capture_stderr(lambda: D.collect_error_diagnostic(
        ValueError('bad counts'), 'some.stage', {'op': 'all_to_all'}))
    diags = _parse_diags(err)
    assert len(diags) == 1
    rec = diags[0]
    assert rec['event'] == 'deep_ep.collective_error'
    assert rec['stage'] == 'some.stage'
    assert rec['error_type'] == 'ValueError' and rec['op'] == 'all_to_all'
    print('[collect_error_diagnostic] OK')


if __name__ == '__main__':
    test_bounded_wait_success()
    test_bounded_wait_timeout_raise()
    test_bounded_wait_degraded()
    test_bounded_wait_disabled()
    test_watchdog_completion()
    test_watchdog_exit_escape()
    test_collect_error_diagnostic()
    print('[timeout-diag] ALL PASSED')
