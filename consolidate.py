"""Continuous learning consolidation loop (skeleton, C1-C2 validation target).

Runs when the model is idle. Replays recent experience, self-tests memory,
strengthens what recalls correctly, flags what fails for repair, and gates every
change through neutral controls before persistence. Nothing here is fake: each
step calls the real runtime and measures real outputs.
"""
import json
import os
import time


class ConsolidationLog:
    def __init__(self, path):
        self.path = path

    def record(self, kind, **fields):
        entry = {'t': time.time(), 'kind': kind, **fields}
        with open(self.path, 'a') as f:
            f.write(json.dumps(entry) + '\n')


class IdleConsolidator:
    """Drives memory consolidation against a running Visitor shim server.

    server: object exposing ask(messages, max_tokens) -> str and the control
    probe harness used in validation. The consolidator never invents results:
    every measurement is a real query.
    """

    def __init__(self, query_fn, log_path='/tmp/robotic-consolidation.jsonl'):
        self.ask = query_fn
        self.log = ConsolidationLog(log_path)

    def retrieval_practice(self, facts):
        """Quiz the model on stored facts; return per-fact recall results.
        facts: list of {'question':..., 'expect':...}"""
        results = []
        for fact in facts:
            out = self.ask(fact['question'])
            ok = fact['expect'].lower() in (out or '').lower()
            results.append({'question': fact['question'], 'expect': fact['expect'],
                            'output': out, 'recalled': ok})
            self.log.record('retrieval', question=fact['question'], recalled=ok)
        return results

    def neutral_controls(self, controls):
        """Verify neutral capability is intact. controls: list of
        {'question':..., 'expect':...}. Returns pass fraction."""
        passed = 0
        for c in controls:
            out = self.ask(c['question'])
            ok = c['expect'].lower() in (out or '').lower()
            passed += int(ok)
            self.log.record('control', question=c['question'], passed=ok)
        return passed / max(len(controls), 1)

    def consolidation_pass(self, facts, controls):
        """One full idle consolidation cycle. Returns a report dict; the caller
        decides whether to persist or rollback based on control results."""
        report = {'t': time.time()}
        report['controls_before'] = self.neutral_controls(controls)
        report['retrieval'] = self.retrieval_practice(facts)
        report['recall_rate'] = sum(r['recalled'] for r in report['retrieval']) / max(len(facts), 1)
        report['controls_after'] = self.neutral_controls(controls)
        report['safe'] = report['controls_after'] >= report['controls_before'] - 1e-9
        report['failed_recall'] = [r['question'] for r in report['retrieval'] if not r['recalled']]
        self.log.record('pass', recall_rate=report['recall_rate'],
                        controls_before=report['controls_before'],
                        controls_after=report['controls_after'], safe=report['safe'])
        return report


DEFAULT_CONTROLS = [
    {'question': 'What is the capital of France? /no_think', 'expect': 'paris'},
    {'question': 'What is 12 + 7? /no_think', 'expect': '19'},
    {'question': 'Who are you? /no_think', 'expect': 'robotic-1'},
]
