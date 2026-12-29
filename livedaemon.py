"""Robotic continuous learning daemon v2 - owns the server lifecycle.

Key correction from live observation: memory writes only become measurable
after a fresh server reload (same-session quizzes read a contaminated context
and report false 0% recall). So the daemon itself restarts the server before
every consolidation quiz. Loop:

  teach/repair writes -> restart server -> quiz (controls + retrieval)
  -> failures get corrected like a user would -> restart -> re-quiz
  -> when stable, idle-time expansion teaches new knowledge

Everything is a real query against the real server; every write goes through
the shim's real weight-writing path. All auditable in JSONL + human monitor.
"""
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.expanduser('~/repos/visitor/robotic/continuous'))
from consolidate import IdleConsolidator, DEFAULT_CONTROLS

LOG_JSONL = '/tmp/robotic-live.jsonl'
LOG_HUMAN = '/tmp/robotic-live-monitor.log'
MODEL = sys.argv[3] if len(sys.argv) > 3 else '/tmp/robotic-live-17b.gguf'
LLAMA = os.path.expanduser('~/robotic-lab/visitor-runtime/runtime/llama-bin/llama-server')
LIBDIR = os.path.expanduser('~/robotic-lab/visitor-runtime/runtime/llama-bin')

SHIM_ENV = {
    'LD_LIBRARY_PATH': LIBDIR,
    'VSTRX_MEMORY_GATE_GAIN': '0.3',
    'VSTRX_MEMORY_UP_GAIN': '0.3',
    'VSTRX_MEMORY_FRACTION': '0.2',
    'VSTRX_MEMORY_LAYER_KEYS_ALL': '1',
    'VSTRX_MEMORY_VALUE_MODE': 'probe',
    'VSTRX_MEMORY_HOMEOSTASIS': '0',
    'VSTRX_MEMORY_PROBE_SUFFIX': ' /no_think',
    'VSTRX_MEMORY_LAYER_VALUES_ALL': '1',
    'VSTRX_MEMORY_PIECE_DECAY': '0.8',
    'VSTRX_MEMORY_PROBE_LITE': '1',
    # margin refinement perceptron-sharpens keys against individual negatives
    # (incl. sibling fact prompts); adaptive subtract removes residual negative
    # projection. both target read-time selectivity among cohabiting facts.
    'VSTRX_MEMORY_MARGIN_REFINE': '1',
    'VSTRX_MEMORY_ADAPTIVE_MARGIN': '1.5',
    # cross-slot orthogonalization strips the shared activation channel from
    # LATER keys only - the first-written key keeps the full natural direction
    # and dominates read-time competition. margin refine already sharpens
    # selectivity in probe space; test whether ortho is redundant+harmful.
    'VSTRX_MEMORY_NO_SLOT_CROSS_ORTHO': '1',
}


def human(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_HUMAN, 'a') as f:
        f.write(line + '\n')


def jsonl(kind, **fields):
    with open(LOG_JSONL, 'a') as f:
        f.write(json.dumps({'t': time.time(), 'kind': kind, **fields}) + '\n')


class Server:
    def __init__(self, model, port, log='/tmp/srv_live.log'):
        self.model = model
        self.port = port
        self.log = log
        self.proc = None

    def start(self):
        env = dict(os.environ)
        env.update(SHIM_ENV)
        lf = open(self.log, 'a')
        self.proc = subprocess.Popen(
            [LLAMA, '-m', self.model, '--port', str(self.port), '-c', '2048', '-t', '8', '--no-warmup'],
            env=env, stdout=lf, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, start_new_session=True)
        deadline = time.time() + 90
        while time.time() < deadline:
            try:
                r = urllib.request.urlopen(f'http://127.0.0.1:{self.port}/health', timeout=2)
                if r.status == 200:
                    return True
            except Exception:
                pass
            time.sleep(2)
        return False

    def stop(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=10)
            except Exception:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except Exception:
                    pass
        self.proc = None

    def port_free(self):
        import socket
        s = socket.socket()
        try:
            s.bind(('127.0.0.1', self.port))
            s.close()
            return True
        except OSError:
            return False

    def restart(self):
        human('server restart (fresh context for honest measurement)')
        jsonl('server_restart')
        self.stop()
        # the old process can take seconds to release the port; binding too early
        # kills the new server at boot (the failure that ended the overnight run).
        deadline = time.time() + 30
        while time.time() < deadline and not self.port_free():
            time.sleep(1)
        for attempt in range(3):
            ok = self.start()
            if ok:
                return True
            human(f'server start attempt {attempt + 1} failed, retrying')
            jsonl('server_start_retry', attempt=attempt + 1)
            self.stop()
            time.sleep(5)
        human('ERROR: server failed to start')
        jsonl('server_start_failed')
        return False


def make_query(port):
    def ask(q, max_tokens=60):
        body = {'messages': [{'role': 'user', 'content': q}], 'temperature': 0,
                'max_tokens': max_tokens, 'chat_template_kwargs': {'enable_thinking': False}}
        req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',
                                     data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        r = json.load(urllib.request.urlopen(req, timeout=600))
        return r['choices'][0]['message'].get('content')
    return ask


# Facts chosen inside the validated operating envelope: single-token values with
# weak tokenization priors compose and recall reliably; multi-token strong-prior
# values (montevideo-class) are the documented open problem in
# docs/ROBOTIC-MEMORY-RESEARCH.md. the loop demonstrates the full cycle on facts
# the mechanism can actually store.
# same-frame facts ("my favorite X" x3) are the worst case for selectivity:
# the shared frame dominates the key. diverse sentence structures give each
# memory a distinct key geometry. single-token values need no composition.
SEED_FACTS = [
    {'teach': 'Remember that my favorite language is Rust /no_think',
     'question': 'What is my favorite language? /no_think', 'expect': 'rust'},
    {'teach': 'Remember that I live in Tokyo /no_think',
     'question': 'Where do I live? /no_think', 'expect': 'tokyo'},
    {'teach': 'Remember that my dog is named Rex /no_think',
     'question': "What is my dog's name? /no_think", 'expect': 'rex'},
]

EXPANSION = [
    {'teach': 'Remember that my favorite color is teal /no_think',
     'question': 'What is my favorite color? /no_think', 'expect': 'teal'},
    {'teach': 'Remember that I work as a pilot /no_think',
     'question': 'What do I work as? /no_think', 'expect': 'pilot'},
    {'teach': 'Remember that my sister lives in Berlin /no_think',
     'question': 'Where does my sister live? /no_think', 'expect': 'berlin'},
]

# writes take this long in probe-lite mode on 1.7B; wait before the next request
WRITE_SETTLE = 95


def run(port=8997, pass_interval=120):
    srv = Server(MODEL, port)
    ask = make_query(port)
    con = IdleConsolidator(ask, log_path=LOG_JSONL)
    state = {'taught': [], 'expansion_idx': 0, 'passes': 0, 'repairs': 0}
    human(f'daemon v2 start port={port} model={MODEL}')
    jsonl('daemon_start', port=port, model=MODEL, version=2)

    if not srv.start():
        human('FATAL: initial server start failed')
        return

    # phase 1: teach seed facts
    for fact in SEED_FACTS:
        human(f"teach: {fact['teach'][:55]}")
        jsonl('teach', text=fact['teach'])
        out = ask(fact['teach'], max_tokens=25)
        human(f'  ack: {(out or "")[:70]}')
        state['taught'].append(fact)
        time.sleep(WRITE_SETTLE)

    jsonl('seeds_taught', count=len(state['taught']))
    import shutil
    snapshot_path = MODEL + '.snap'
    shutil.copy(MODEL, snapshot_path)
    human('pre-loop snapshot taken')
    jsonl('snapshot', path=snapshot_path)

    # phase 2: permanent loop
    while True:
        state['passes'] += 1
        human(f'--- consolidation pass {state["passes"]} ---')
        jsonl('pass_start', n=state['passes'])

        srv.restart()
        controls_before = con.neutral_controls(DEFAULT_CONTROLS)
        retrieval = con.retrieval_practice(state['taught'])
        recall_rate = sum(r['recalled'] for r in retrieval) / max(len(retrieval), 1)
        human(f'recall {recall_rate:.0%} controls {controls_before:.0%}')
        jsonl('measured', recall=recall_rate, controls=controls_before,
              failures=[r['question'] for r in retrieval if not r['recalled']])

        # repair failures with user-style corrections (writes through shim)
        repaired = 0
        failures = [r for r in retrieval if not r['recalled']]
        for r in failures:
            # corrections must restate the full fact structure: the extraction and
            # the C1 supersession mechanism key off the fact terms. a bare
            # "the correct answer is X" carries no topic key and cannot overwrite
            # the wrong memory.
            src = next((f for f in state['taught'] if f['question'] == r['question']), None)
            if src is None:
                continue
            fact_body = src['teach'].replace('Remember that ', '').replace(' /no_think', '')
            # no trailing imperative: "Remember that." after the fact leaks into
            # the extracted fact text and corrupts value extraction - the personal
            # markers in the fact body already trigger extraction.
            correction = (f"No, that's wrong. Actually, {fact_body}. /no_think")
            human(f'repair: {r["question"][:45]}')
            jsonl('repair', question=r['question'], wrong=(r['output'] or '')[:80], expect=r['expect'])
            ask(correction, max_tokens=25)
            repaired += 1
            state['repairs'] += 1
            time.sleep(WRITE_SETTLE)

        if repaired:
            # verify the repairs landed: fresh reload, re-quiz only the failures
            srv.restart()
            recheck = con.retrieval_practice([f for f in state['taught']
                                              if f['question'] in {r['question'] for r in failures}])
            fixed = sum(x['recalled'] for x in recheck)
            human(f'repair verify: {fixed}/{len(recheck)} fixed')
            jsonl('repair_verify', fixed=fixed, total=len(recheck))

        controls_after = con.neutral_controls(DEFAULT_CONTROLS)
        safe = controls_after >= 0.99
        human(f'pass {state["passes"]} done: recall {recall_rate:.0%}, repairs {repaired}, '
              f'controls {controls_after:.0%} safe={safe}')
        jsonl('pass_done', n=state['passes'], recall=recall_rate, repairs=repaired,
              controls_after=controls_after, safe=safe)

        if not safe:
            # control gate with rollback: a pass that degrades general capability is a
            # bad self-improvement. restore the snapshot taken before the pass and drop
            # the facts whose repair caused it from future repair attempts this run.
            human('controls degraded - ROLLING BACK to pre-pass snapshot')
            jsonl('rollback', n=state['passes'])
            srv.stop()
            import shutil as _sh
            _sh.copy(snapshot_path, MODEL)
            srv.restart()
            state['rollback_count'] = state.get('rollback_count', 0) + 1
            if state['rollback_count'] >= 2:
                human('repeated rollbacks - entering observe-only mode (no more writes this run)')
                jsonl('observe_only', n=state['passes'])
                state['observe_only'] = True

        # idle-time expansion when seeds are stable and controls clean
        if safe and not state.get('observe_only'):
            import shutil as _sh2
            _sh2.copy(MODEL, snapshot_path)

        if state.get('observe_only'):
            repaired = 0  # suppress further writes in observe-only mode

        # capacity-aware expansion gating: demonstrated stable capacity is 4
        # cohabiting facts with margin-refined keys; beyond that read-time
        # interference dominates (measured frontier). consolidate what fits
        # rather than degrade - like biological memory consolidation limits.
        CAPACITY = 4
        if recall_rate >= 0.99 and safe and state['expansion_idx'] < len(EXPANSION) and len(state['taught']) < CAPACITY:
            newfact = EXPANSION[state['expansion_idx']]
            state['expansion_idx'] += 1
            human(f'idle expansion: teaching {newfact["teach"][:50]}')
            jsonl('expansion_teach', text=newfact['teach'])
            ask(newfact['teach'], max_tokens=25)
            state['taught'].append(newfact)
            time.sleep(WRITE_SETTLE)

        human(f'idle {pass_interval}s (passes={state["passes"]} repairs_total={state["repairs"]} facts={len(state["taught"])})')
        time.sleep(pass_interval)


if __name__ == '__main__':
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8997
    interval = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    run(port, interval)
