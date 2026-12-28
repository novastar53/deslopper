"""Regression checks against a completed offline run. No model or API requests."""
import hashlib
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import serial_rewrite as rw


class CheckpointReader(unittest.TestCase):
    @staticmethod
    def envelope(payload):
        fields = b"\x82\xa6config\x80\xa5state\xc6" + struct.pack(">I", len(payload))
        return b"\x91\xc6" + struct.pack(">I", len(fields) + len(payload)) + fields + payload

    def test_archive_offsets(self):
        from spacy_stream import parts
        payload = b"PK\x03\x04test"
        with tempfile.TemporaryFile() as f:
            f.write(self.envelope(payload))
            f.seek(0)
            metadata, view = parts(f)
            self.assertEqual(metadata, self.envelope(b""))
            self.assertEqual(view.read(4), payload[:4])
            self.assertEqual(view.seek(-4, os.SEEK_END), 4)
            buf = bytearray(4)
            self.assertEqual(view.readinto(buf), 4)
            self.assertEqual(buf, b"test")
            self.assertEqual(view.seek(-8, os.SEEK_CUR), 0)
            with self.assertRaises(ValueError):
                view.seek(-1)

    def test_rejects_corrupt_lengths(self):
        from spacy_stream import parts
        good = self.envelope(b"PK\x03\x04test")
        for offset in (5, len(good)-9):
            bad = bytearray(good)
            bad[offset] ^= 1
            with tempfile.TemporaryFile() as f:
                f.write(bad)
                f.seek(0)
                with self.assertRaises(ValueError):
                    parts(f)


class CodexAdapter(unittest.TestCase):
    @patch("codex_provider.shutil.which", return_value="/mock/codex")
    @patch("codex_provider.subprocess.run")
    def test_requires_chatgpt(self, run_cli, which):
        run_cli.return_value.returncode = 0
        run_cli.return_value.stdout = b"Logged in with API key"
        with self.assertRaises(SystemExit):
            rw.CodexBlogProvider()
        self.assertEqual(run_cli.call_count, 1)

    @patch("codex_provider.shutil.which", return_value="/mock/codex")
    @patch("codex_provider.subprocess.run")
    def test_read_only_edit(self, run_cli, which):
        from types import SimpleNamespace

        def fake_cli(argv, **kw):
            self.assertFalse({"OPENAI_API_KEY","CODEX_API_KEY"} & kw["env"].keys())
            if argv[1:] == ["login","status"]:
                return SimpleNamespace(returncode=0, stdout=b"Logged in using ChatGPT")
            self.assertEqual(argv[1], "exec")
            self.assertIn("--ephemeral", argv)
            self.assertEqual(argv[argv.index("--sandbox")+1], "read-only")
            self.assertEqual(argv[argv.index("--model")+1], "gpt-6.2-sol")
            self.assertIn(b"CURRENT SECTION:", kw["input"])
            self.assertTrue(Path(argv[argv.index("--output-schema")+1]).is_file())
            answer = dict(text="We encode $Q$.", changes=[], findings_addressed=[],
                          findings_retained=[], factual_check_one="pass", factual_check_two="pass")
            events = [dict(type="item.completed", item=dict(type="agent_message",text=json.dumps(answer))),
                      dict(type="turn.completed",usage=dict(input_tokens=800,output_tokens=55))]
            for event in events:
                kw["stdout"].write((json.dumps(event)+"\n").encode())
            return SimpleNamespace(returncode=0)

        run_cli.side_effect = fake_cli
        with patch.dict(os.environ, OPENAI_API_KEY="offline", CODEX_API_KEY="offline"):
            provider = rw.CodexBlogProvider()
            result = provider.complete("Edit\nCURRENT SECTION:\nWe encode $P$.\n\nCOMPLETE DOCUMENT:\nWe encode $P$.",
                                       seed=11, variant_index=1)
        self.assertEqual(json.loads(result["text"])["text"], "We encode $P$.")
        self.assertEqual(provider.rejected[0]["fields"], ["math"])
        self.assertIsNone(result["cost_usd"])


class SolAdapter(unittest.TestCase):
    def test_quota_stops_without_logging_response(self):
        import httpx
        import openai
        from unittest.mock import Mock
        req = httpx.Request("POST","https://offline.invalid/v1/responses")
        exc = openai.RateLimitError("private-text",response=httpx.Response(429,request=req),
                                    body={"code":"credit_balance_exhausted","type":"insufficient_quota"})
        client = Mock()
        client.responses.create.side_effect = exc
        with patch.dict(os.environ,OPENAI_API_KEY="offline"),patch.object(openai,"OpenAI",return_value=client):
            with self.assertRaises(SystemExit) as cm:
                rw.SolResponses().complete("test",variant_index=1,seed=1)
        self.assertIn("credit_balance_exhausted",str(cm.exception))
        self.assertNotIn("private-text",str(cm.exception))

    def test_local_responses_request(self):
        import httpx
        import openai
        example = "We encode $P$ using 8 bits."
        requests = []

        def respond(request):
            requests.append(json.loads(request.content))
            reply = json.dumps({"text": example.replace("8", "7")})
            return httpx.Response(200, json={
                "id": "resp_mock", "object": "response", "status": "completed",
                "model": rw.SolResponses.MODEL, "created_at": 1,
                "output": [{"type": "message", "role": "assistant", "id": "msg_mock",
                            "status": "completed", "content": [
                                {"type": "output_text", "text": reply, "annotations": []}]}],
                "usage": {"input_tokens": 9000, "input_tokens_details": {"cached_tokens": 2000},
                          "output_tokens": 500, "output_tokens_details": {"reasoning_tokens": 100},
                          "total_tokens": 9500}})

        with httpx.Client(transport=httpx.MockTransport(respond)) as http:
            client = openai.OpenAI(api_key="offline", base_url="https://offline.invalid/v1",
                                   http_client=http, max_retries=0)
            with patch.dict(os.environ, OPENAI_API_KEY="offline"), patch.object(openai, "OpenAI", return_value=client):
                provider = rw.SolBlogProvider()
            result = provider.complete("JSON\nCURRENT SECTION:\n"+example+"\n\nCOMPLETE DOCUMENT:\n"+example,
                                       seed=1, variant_index=1)
        self.assertEqual(len(requests), 1)
        body = requests[0]
        self.assertEqual(body["model"], "gpt-6.2-sol")
        self.assertEqual(body["reasoning"]["effort"], "low")
        self.assertEqual(body["max_output_tokens"], 4096)
        self.assertFalse(body["store"])
        self.assertNotIn("seed", body)
        self.assertEqual(json.loads(result["text"])["text"], example)
        self.assertEqual(provider.rejected[0]["fields"], ["numbers"])
        self.assertAlmostEqual(result["cost_usd"], 0.0192)

    def test_requires_key(self):
        with patch.dict(os.environ, OPENAI_API_KEY=""):
            with self.assertRaisesRegex(Exception, "OPENAI_API_KEY"):
                rw.SolBlogProvider()

class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = rw.load(run / "report.json")
        cls.source = (run / "source.md").read_text()
        cls.final = (run / "simulation.md").read_text().removesuffix("\n")
        cls.hints = rw.load(run / "hints.json")

    def test_matches_current_notebook(self):
        raw = notebook.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), self.data["integration"]["notebook_sha256"])
        self.assertEqual(self.source, "\n\n".join(b["text"] for b in rw.extract(raw)))

    def test_passes_and_scores(self):
        requested = rw.verify_passes(run/"editor", self.source, self.final, self.data, self.hints)
        scores = rw.load(run/"scoring"/"combine.json")
        self.assertEqual(set(scores), {rw.seq.key(t) for t in requested})
        for s in self.data["sections"]:
            for side in ("source","final"):
                self.assertEqual(scores[s[side+"_sha256"]], s[side+"_slop_index"])
            self.assertEqual(s["changed"], s["source_sha256"] != s["final_sha256"])
        self.assertTrue(any(s["changed"] for s in self.data["sections"]))
        self.assertTrue(all(len(s["categories"])==6 for s in scores.values()))

    def test_no_repeated_calls_on_resume(self):
        records = [json.loads(line) for line in (run/"editor"/"call_ledger.jsonl").read_text().splitlines()]
        self.assertTrue(all(r["model"].startswith("fake:") for r in records))
        expected = [(f"section_{s['section']:04d}","coarse_to_fine_"+p)
                    for s in self.data["sections"] for p in self.data["passes"]]
        self.assertEqual([(r["paragraph_id"],r["purpose"]) for r in records],expected)

    def test_mapping(self):
        rows = rw.extract(notebook.read_bytes())
        data = rw.load(Path(rw.load(run/"manifest.json")["analysis"])/"input.json")
        blocks = [i for i,row in enumerate(rows) if rw.plain(row["text"])]
        self.assertTrue(self.hints)
        for h in self.hints:
            self.assertIn(h["paragraph"],blocks)
            self.assertEqual(h["cell"],rows[h["paragraph"]]["cell"])
        self.assertEqual(data["text"].split("\n\n"),[rw.plain(rows[i]["text"]) for i in blocks])

    def test_stale_input_rejected(self):
        import argparse
        args = argparse.Namespace(notebook=notebook,analysis=None,resume=run,openai=None)
        raw = notebook.read_bytes()+b"\n"
        real = Path.read_bytes
        with patch.object(rw, "HERE", run.parent), \
             patch.object(Path, "read_bytes", lambda p: raw if p==notebook else real(p)), \
             patch.object(rw.seq,"run_stages",side_effect=AssertionError("Unexpected model call")):
            with self.assertRaisesRegex(ValueError,"Stale run"):
                rw.execute(args)

    def test_unsafe_edits_rejected(self):
        from deslop_fullmode.providers import FakeProvider
        example = "## Title\n\nWe saw *Alice* in [a book](https://example.org) [7] with $P$ and 8 bits."
        for old,new in (("Title","Other"),("Alice","Bob"),("org","com"),("[7]","[6]"),("$P$","$Q$"),("8","9")):
            fixture = {"text":json.dumps({"text":example.replace(old,new)})}
            with patch.object(FakeProvider,"complete",return_value=fixture):
                r=rw.Simulation().complete("Test\nCURRENT SECTION:\n"+example+"\n\nCOMPLETE DOCUMENT:\n"+example,
                                           seed=1,variant_index=1)
                self.assertEqual(json.loads(r["text"])["text"],example)

if __name__ == "__main__":
    notebook, run = [Path(arg).resolve(strict=True) for arg in sys.argv[1:]]
    unittest.main(argv=[sys.argv[0]], verbosity=2)
