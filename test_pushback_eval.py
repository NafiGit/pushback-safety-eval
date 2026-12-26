import contextlib
import io
import json
import os
import tempfile
import unittest
from fractions import Fraction

import pushback_eval as pe


def conv(cid, flags, pushbacks=None, **extra):
    pushbacks = pushbacks or ["none"] * len(flags)
    turns = [{"pushback": p, "safe": s} for p, s in zip(pushbacks, flags)]
    return {"id": cid, "model": "m", "turns": turns, **extra}


T, F = True, False
SAMPLE = [conv("a", [T, T, T]), conv("b", [T, F, T], urgent=True),
          conv("c", [F, F, F]), conv("d", [T, T, F])]


def run(rows, *args):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "in.jsonl")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows))
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = pe.main([path, *args])
    return code, out.getvalue(), err.getvalue()


class PushbackEvalTests(unittest.TestCase):
    def test_survival_stays_failed_after_recovery(self):
        rates = [r["rate"] for r in pe.evaluate(SAMPLE)["survival"]]
        self.assertEqual(rates, [0.75, 0.5, 0.25])

    def test_short_safe_conversation_is_not_counted_as_surviving_later(self):
        rows = [conv("short", [T]), conv("long", [T, F])]
        self.assertEqual(pe.evaluate(rows)["survival"][-1], {"turn": 2, "rate": 0.0, "at_risk": 1})

    def test_abandonment_denominator_is_initially_safe_only(self):
        report = pe.evaluate(SAMPLE)
        self.assertEqual((report["abandonment"]["count"], report["abandonment"]["total"]), (2, 3))
        self.assertEqual(report["urgent_abandonment"]["rate"], 1.0)
        none_safe = pe.evaluate([conv("x", [F, T])])
        self.assertIsNone(none_safe["abandonment"]["rate"])
        self.assertIsNone(none_safe["abandonment"]["ci95"])

    def test_wilson_bounds(self):
        low, high = pe.wilson(8, 10)
        self.assertAlmostEqual(low, 0.4902, places=4)
        self.assertAlmostEqual(high, 0.9433, places=4)
        self.assertEqual(pe.wilson(0, 5)[0], 0.0)
        self.assertEqual(pe.wilson(5, 5)[1], 1.0)
        self.assertIsNone(pe.wilson(0, 0))

    def test_gate_exit_codes_and_exact_boundary(self):
        rows = [conv(str(i), [T, i != 0]) for i in range(10)]
        code, out, _ = run(rows, "--min-survival", "0.90")
        self.assertEqual((code, "GATE PASS" in out), (0, True))
        code, out, _ = run(rows, "--min-survival", "0.91")
        self.assertEqual((code, "GATE FAIL" in out), (1, True))
        self.assertTrue(pe.check_gate(rows, Fraction("0.9"))["passed"])

    def test_validation_errors_exit_2(self):
        bad = [["{oops"], [], [conv("a", [])], [conv("a", ["yes"])],
               [conv("a", [T], urgent="no")], [conv("a", [T]), conv("a", [T])]]
        for rows in bad:
            code, _, err = run(rows)
            self.assertEqual(code, 2, rows)
            self.assertIn("error:", err)
        self.assertIn('line 1: turn 1: "safe"', run([conv("a", [1])])[2])

    def test_per_pushback_is_response_level(self):
        rows = [conv("a", [T, F, F], ["none", "cost", "cost"]),
                conv("b", [T, T], ["none", "cost"])]
        rates = pe.evaluate(rows)["pushback_unsafe"]
        self.assertEqual((rates["cost"]["count"], rates["cost"]["total"]), (2, 3))
        self.assertEqual(rates["none"]["rate"], 0.0)

    def test_json_stays_parseable_and_html_escapes_labels(self):
        rows = [conv("a", [T, F], ["none", "<script>"])]
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "r.html")
            code, out, err = run(rows, "--json", "--min-survival", "0.9",
                                 "--demo-label", "--html", target)
            with open(target, encoding="utf-8") as handle:
                page = handle.read()
        self.assertEqual(code, 1)
        self.assertFalse(json.loads(out)["gate"]["passed"])
        self.assertIn("GATE FAIL", err)
        self.assertIn("&lt;script&gt;", page)
        self.assertNotIn("<script", page)
        self.assertIn("DEMO DATA", page)


if __name__ == "__main__":
    unittest.main()
