"""Sequential Deslopper analysis, five-pass revision and batched section scoring."""
import argparse
import contextlib
import difflib
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from collections import Counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sequential as seq
from blog import (BlogProvider, PreserveExamples, Simulation, coarse_to_fine as editor, config,
                  editorial_hints, extract, plain, protected)
from deslop_fullmode.providers import OpenAIProvider
from codex_provider import CodexProvider


class CodexBlogProvider(PreserveExamples, CodexProvider):
    pass


class SolResponses(OpenAIProvider):
    """Standard short-context pricing in USD per million tokens."""
    MODEL = "gpt-6.2-sol"

    def __init__(self):
        super().__init__(model=self.MODEL, max_tokens=4096, temperature=None,
                         input_usd_per_million=2, cache_read_usd_per_million=0.10,
                         output_usd_per_million=10)
        self._ready()
        from openai import OpenAI
        self._client = OpenAI(base_url="https://api.openai.com/v1", max_retries=0)

    def complete(self, prompt, *, variant_index, seed):
        from openai import APIError
        try:
            result = self._client.responses.create(
                model=self.model, input=prompt, store=False, service_tier="default",
                reasoning={"effort": "low"}, max_output_tokens=self.max_tokens,
                text={"format": {"type": "json_object"}})
        except APIError as exc:
            if getattr(exc, "status_code", None) == 429:
                # The upstream loop otherwise continues through every remaining section.
                import re
                def safe(value):
                    value = str(value or "unknown")
                    return value if re.fullmatch(r"[a-zA-Z0-9._-]{1,64}", value) and not value.startswith("sk-") else "unknown"
                headers = exc.response.headers
                details = [safe(getattr(exc, "code", None)), safe(getattr(exc, "type", None))]
                for field in ("retry-after", "x-ratelimit-reset-tokens", "x-ratelimit-reset-requests",
                              "x-ratelimit-remaining-tokens", "x-ratelimit-remaining-requests"):
                    details.append(field + "=" + safe(headers.get(field)))
                raise SystemExit("HTTP 429 " + " ".join(details)) from None
            # Don't let an API error body containing credentials or prose enter the ledger.
            status = getattr(exc, "status_code", None)
            raise RuntimeError(f"OpenAI {type(exc).__name__} (HTTP {status})") from None
        u = result.usage
        cached = getattr(u.input_tokens_details, "cached_tokens", 0) or 0
        usage = {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                 "cache_read_tokens": cached}
        # The Deslopper ledger expects total input. Charge cached tokens only once.
        billed = dict(usage, input_tokens=u.input_tokens - cached)
        return {"text": result.output_text if result.status == "completed" else "",
                "usage": usage, "cost_usd": self._cost(billed)}


class SolBlogProvider(PreserveExamples, SolResponses):
    pass

NEURAL = {"coreference", "rst_discourse", "argument_relations", "sentence_roles",
          "discourse_relations"}


def check(value, message):
    if not value:
        raise ValueError(message)


def local_run(folder, prefix):
    path = folder.resolve(strict=True)
    check(path.parent == HERE and path.name.startswith(prefix) and path.is_dir()
          and path.stat().st_uid == os.getuid(), "Expected a trusted local "+prefix+" directory")
    return path


def load(path):
    return json.loads(path.read_bytes())


def match_analysis(data, result, rows):
    blocks = [(i, plain(row["text"])) for i, row in enumerate(rows) if plain(row["text"])]
    indices = [i for i,_ in blocks]
    paragraphs = [s for _,s in blocks]
    check(data["text"] == "\n\n".join(paragraphs) and data["cells"] == [rows[i]["cell"] for i in indices]
          and result["paragraphs"] == paragraphs, "Prose or cell alignment mismatch")
    check(not result["execution_failures"] and result["document_analysis"]
          and len(result["artifacts_loaded"]) == 20 and not result["parser_status"]["failed"]
          and len(result["scores"]) == len(blocks) == len(result["per_paragraph"])
          and all(p["status"] == "ok" for p in result["per_paragraph"]), "Incomplete analysis")
    eligible = {r["id"] for r in editorial_hints(result)}
    hints = []
    # Keep statistical diagnostics in the local report. Send actionable cues only.
    for row in result["findings"]:
        if row["status"] != "unresolved":
            continue
        if row["source"] not in NEURAL and row["id"] not in eligible:
            continue
        check(0 <= row["paragraph"] < len(indices), "Invalid prose index")
        i = indices[row["paragraph"]]
        hints.append(dict(paragraph=i, cell=rows[i]["cell"],
                          **{k:row[k] for k in ("id","source","key","text")}))
    return hints


def section_scores(folder, requested):
    passages = list(dict.fromkeys(requested))
    check(passages and max(map(len,passages)) <= 10000 and
          sum(map(len,passages)) <= 200000, "Section scoring input exceeds local bounds")
    folder.mkdir(exist_ok=True)
    data = {"passages":passages}
    if (folder/"input.json").exists():
        check(load(folder/"input.json") == data, "Score inputs changed")
    else:
        seq.write(folder/"input.json",data)
    seq.run_stages(folder,seq.SCORE_STAGES)
    scores = load(folder/"combine.json")
    check(set(scores) == {seq.key(t) for t in passages}, "Score cache coverage mismatch")
    for row in scores.values():
        check(row["reference_mode"] == "academic_ml" and len(row["categories"]) == 6 and
              all(math.isfinite(x) for x in [row["slop_index"],*row["categories"].values()]),
              "Invalid section score")
    return scores


def verify_passes(work, source, final, report, hints):
    parts = editor.split_sections(source)
    check(report["passes"] == [n for n,_ in editor.PASSES] and len(editor.PASSES) == 5,
          "Unexpected Deslopper workflow")
    check(not report["summary"]["problems"] and not report["summary"]["limit_reached"],
          "Incomplete revision or failed preservation check. Inspect editor/report.json")
    check(seq.key(source)==report["source_sha256"] and seq.key(final)==report["final_sha256"]
          and protected(source)==protected(final), "Changed protected content or stale draft")
    requested = []
    for part, row in zip(parts,report["sections"],strict=True):
        i = part["index"]
        folder = work/"sections"/f"section_{i:04d}"
        current = part["text"]
        check(row["section"]==i and
              row["source_sha256"]==seq.key(current),"Section hash mismatch")
        mapped = editor._section_findings({"findings":hints},part)
        check(load(folder/"findings.json")==mapped,"Wrong section findings")
        check(len(load(folder/"retrieval.json")) >= 3,"Missing reference examples")
        for j,name in enumerate(report["passes"],1):
            saved = load(folder/f"pass_{j:02d}_{name}.json")
            check(saved["pass"]==name and saved["section"]==i and saved["status"]=="complete"
                  and not saved["error"] and saved["before_sha256"]==seq.key(current)
                  and saved["text_sha256"]==seq.key(saved["text"])
                  and protected(current)==protected(saved["text"]), "Invalid pass checkpoint")
            current = saved["text"]
        check(seq.key(current)==row["final_sha256"] and row["preservation"]["decision"]=="accept",
              "Invalid final section")
        requested.extend([part["text"],current])
    check("\n\n".join(requested[1::2])==final, "Section join mismatch")
    return requested


def execute(args):
    if getattr(args, "codex", False):
        os.environ.pop("OPENAI_API_KEY", None)
        provider = CodexBlogProvider()
    elif args.openai == SolResponses.MODEL:
        provider = SolBlogProvider()
        os.environ.pop("OPENAI_API_KEY", None)  # Keep it out of local analysis workers.
    elif args.openai:
        provider = BlogProvider(model=args.openai,max_tokens=4096,temperature=None)
        check(not provider.check(),str(provider.check()))
    else:
        os.environ.pop("OPENAI_API_KEY", None)
        provider = Simulation()
    notebook = args.notebook.resolve(strict=True)
    check(notebook.suffix==".ipynb" and notebook.stat().st_size<=32*1024**2,"Invalid notebook")
    raw = notebook.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    rows = extract(raw)
    draft = "\n\n".join(r["text"] for r in rows)
    data = seq.prepare(notebook)
    check(data["notebook_sha256"]==digest,"Source changed during extraction")
    check(len(data["text"])<=31000 and max(map(len,seq.texts(data)))<=2000
          and len(draft)<=100000, "Outside sequential input bounds")
    cfg = config.load(required=True)
    check(cfg["reference_mode"]=="academic_ml","Expected academic_ml")
    corpus = config.reference_paths(cfg)[0]
    mode = "openai" if args.openai else ("codex" if getattr(args, "codex", False) else "simulation")
    tag = dict(notebook_sha256=digest, draft_sha256=seq.key(draft), mode=mode,
               model=provider.model if mode == "codex" else args.openai)
    if args.resume:
        run = local_run(args.resume,"rewrite-")
        manifest = load(run/"manifest.json")
        expected = dict(tag)
        if mode == "codex" and manifest["mode"] == "openai":
            expected["mode"] = "openai"  # Explicit one-way switch, same model and source.
        check(all(manifest[k]==v for k,v in expected.items()),"Stale run, model or mode mismatch")
        analysis = local_run(Path(manifest["analysis"]),"serial-")
    else:
        if args.analysis:
            analysis = local_run(args.analysis,"serial-")
            check(load(analysis/"input.json")==data, "Analysis is stale. Regenerate it for this notebook.")
        else:
            analysis = Path(tempfile.mkdtemp(prefix="serial-",dir=HERE))
            seq.write(analysis/"input.json",data)
        run = Path(tempfile.mkdtemp(prefix="rewrite-",dir=HERE))
        seq.write(run/"manifest.json",dict(tag,analysis=str(analysis)))
    print("Run:",run,flush=True)
    print("Analysis:",analysis,flush=True)
    check(load(analysis/"input.json")==data,"Source mismatch")
    seq.run_stages(analysis,seq.STAGES)
    result = load(analysis/"combine.json")
    hints = match_analysis(data,result,rows)
    del result
    work = run/"editor"
    seq.write(run/"hints.json",hints)
    (run/"source.md").write_text(draft,encoding="utf8")
    print(f"{len(data['cells'])} paragraphs, {len(hints)} editorial hints. Mode: {mode}", flush=True)
    # The stock callback is only invoked after a section's last pass. Queue
    # exact strings here and run the scoring backends once per batch below.
    requested = []
    def defer(text):
        requested.append(text)
        return {"deferred_sha256":seq.key(text)}
    check(notebook.read_bytes()==raw, "Source changed after analysis")
    try:
        with (run/"editor.log").open("a") as log, contextlib.redirect_stderr(log):
            final, report = editor.rewrite_document(draft,{"findings":hints},provider,
                                                     work,corpus,score_function=defer)
    finally:
        if provider.rejected:
            with (run/"rejections.jsonl").open("a") as stream:
                for entry in provider.rejected:
                    print(json.dumps(entry),file=stream)
    check(requested==verify_passes(work,draft,final,report,hints),"Wrong scoring order")
    rejected = run/"rejections.jsonl"
    rejects = [json.loads(s) for s in rejected.read_text().splitlines()] if rejected.exists() else []
    print("Passes verified. Scoring",len(set(requested)),"distinct section texts",flush=True)
    scores = section_scores(run/"scoring",requested)
    for row in report["sections"]:
        for side in ("source","final"):
            sha = row[side+"_sha256"]
            field = side+"_slop_index"
            check(row[field]=={"deferred_sha256":sha},"Score mapping error")
            row[field]=scores[sha]
    if mode=="simulation":
        check(report["summary"]["calls"]==len(report["sections"])*5,"Unexpected fixture call count")
        report["summary"]["spend_usd_estimate"]=0
    check(notebook.read_bytes()==raw,"Source changed during revision")
    output = "simulation.md" if mode == "simulation" else "draft-for-review.md"
    (run/output).write_text(final+"\n",encoding="utf8")
    diff = difflib.unified_diff(draft.splitlines(True),final.splitlines(True),"source.md",output)
    (run/"changes.diff").write_text("".join(diff),encoding="utf8")
    stats = {s:load(run/"scoring"/(s+".done.json")) for s in seq.SCORE_STAGES}
    summary = dict(tag,paragraphs=len(data["cells"]),artifacts=20,hints=dict(Counter(h["source"] for h in hints)),
                   protected_content_unchanged=True,notebook_unchanged=True,sections=len(report["sections"]),
                   passes_verified=len(report["sections"])*5,rejected_passes=rejects,
                   scores=len(requested),distinct_passages=len(scores),score_workers=stats,
                   editor_calls=report["summary"]["calls"],changed_sections=report["summary"]["sections_changed"],
                   network_calls=0 if mode=="simulation" else None)
    if mode == "codex":
        with (work/"call_ledger.jsonl").open() as ledger:
            summary["returned_by_model"] = dict(Counter(
                r["model"] for r in map(json.loads, ledger) if r["outcome"]=="returned"))
    report["integration"]=summary
    seq.write(run/"report.json",report)
    seq.write(run/"summary.json",summary)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("notebook",type=Path)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run",action="store_true",help="Offline simulation with real local scores")
    mode.add_argument("--codex",action="store_true",help="Use ChatGPT-signed-in Codex with GPT-6.2 Sol")
    mode.add_argument("--openai",metavar="MODEL",help="Send the full extracted draft to OpenAI (paid). Recommended: "+SolResponses.MODEL)
    source=parser.add_mutually_exclusive_group()
    source.add_argument("--analysis",type=Path,help="Reuse a completed serial-* directory")
    source.add_argument("--resume",type=Path,help="Resume the same rewrite-* run")
    execute(parser.parse_args())
