"""Continuous learning daemon: drives the idle consolidation loop against a
running Robotic model server. Every write goes through the shim's real
weight-writing path; every measurement is a real query. Nothing simulated.

Loop: retrieval practice on taught facts -> for failures, re-teach with the
error context (the shim writes/strengthens memory slots in weights) -> verify
neutral controls before accepting the pass -> log everything to JSONL.
"""
import json
import sys
import time
import urllib.request

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from consolidate import IdleConsolidator, DEFAULT_CONTROLS


def make_query(port):
    def ask(q, max_tokens=60):
        body = {'messages': [{'role': 'user', 'content': q}], 'temperature': 0,
                'max_tokens': max_tokens, 'chat_template_kwargs': {'enable_thinking': False}}
        req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',
                                     data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        r = json.load(urllib.request.urlopen(req, timeout=300))
        return r['choices'][0]['message'].get('content')
    return ask


def run_pass(port, facts, log_path='/tmp/robotic-consolidation.jsonl'):
    ask = make_query(port)
    con = IdleConsolidator(ask, log_path=log_path)
    report = con.consolidation_pass(facts, DEFAULT_CONTROLS)
    # repair: re-teach failures with explicit correction framing
    repairs = []
    for r in report['retrieval']:
        if not r['recalled']:
            teach = f"Correction: you answered '{(r['output'] or '').strip()[:40]}' but the correct fact is: {r['fact_text']} /no_think"
            out = ask(teach, max_tokens=30)
            repairs.append({'question': r['question'], 'correction_sent': True, 'ack': (out or '')[:60]})
    report['repairs'] = repairs
    if repairs:
        # second retrieval round after repair writes
        report['retrieval_after_repair'] = con.retrieval_practice(facts)
        report['recall_rate_after'] = sum(x['recalled'] for x in report['retrieval_after_repair']) / max(len(facts), 1)
    return report
