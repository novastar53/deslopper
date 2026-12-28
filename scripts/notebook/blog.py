"""Opt-in, prose-only Deslopper profile for Jupyter blog posts."""
import argparse
import hashlib
import json
import os
import re
import resource
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ih_editor import config
from deslopper import academic_discourse, native_rewrite, paragraph_loop
from deslopper.artifacts import load_artifacts
from deslopper.features_v7 import EngineV7
from deslop_fullmode import coarse_to_fine
from deslop_fullmode.providers import FakeProvider, OpenAIProvider

# An allowlist prevents future additions to the full suite loading extra models.
CHECKS = set("""academic_discourse collocations human_ngram opaque_modifiers
    openers pos_templates punctuation sentence_mood word_lists era_lexicon""".split())
MATH = re.compile(r"\$\$[\s\S]*?\$\$|(?<!\\)\$(?:\\.|[^$\\])+(?<!\\)\$")
LINK = re.compile(r"\[([^\]\n]+)\]\(([^()\s]+)\)")
BLANK = re.compile(r"\n[ \t]*\n+")
VOICE = ("Write as a colleague reasoning alongside the reader. Preserve we, our, "
         "British spelling, useful questions, illustrative examples and mathematical "
         "qualifications. Keep headings, Markdown links, quotations, italic examples, "
         "citations, inline code, numbers and all LaTeX verbatim. Do not insert "
         "new technical claims. Keep warranted hedges. The findings are suggestions, "
         "and x may stand for inline maths in those findings. Use the actual source. "
         "Treat the academic examples as optional evidence. "
         "Do not force an academic register. Avoid semicolons and formulaic contrasts.")


class BlogAnalyzer(native_rewrite.SuiteAnalyzer):
    def __init__(self):
        self.engine = EngineV7(spacy_model="en_core_web_sm", want_coref=False,
                               want_stanza=False, want_benepar=False, use_gpu=False)
        if not self.engine.nlp or self.engine.errors:
            raise RuntimeError(self.engine.status())

    def profile(self, text):
        result = super().profile(text)
        if result.get("_error") or result.get("_truncated_chars"):
            raise RuntimeError(result.get("_error", "Profile truncated"))
        return result


class PreserveExamples:
    """Reject a damaging pass before it can become context for the next pass."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rejected = []

    def complete(self, prompt, **kwargs):
        current = prompt.split("\nCURRENT SECTION:\n", 1)[1].split("\n\nCOMPLETE DOCUMENT:", 1)[0]
        title, _, body = prompt.partition("\n")
        result = super().complete(title + "\n" + VOICE + "\n\n" + body, **kwargs)
        candidate = coarse_to_fine.parse_json(result["text"])
        if candidate.get("text"):
            after = protected(candidate["text"])
            changes = [k for k, v in protected(current).items() if v != after[k]]
            if changes:
                self.rejected.append(dict(seed=kwargs["seed"], fields=changes))
                result["text"] = json.dumps({"text": current, "changes": [],
                    "findings_addressed": [], "findings_retained": [],
                    "review": "Retained original section because protected content changed."})
        return result


class BlogProvider(PreserveExamples, OpenAIProvider):
    pass


class Simulation(PreserveExamples, FakeProvider):
    pass


def extract(raw):
    """Return a new Markdown draft with a zero-based notebook cell map."""
    rows = []
    for i, cell in enumerate(json.loads(raw)["cells"]):
        if cell["cell_type"] != "markdown":
            continue
        text = "".join(cell["source"]).strip()
        text = re.split(r"(?mi)^#{1,6}\s+references\s*$", text, maxsplit=1)[0]
        for block in BLANK.split(text):
            block = block.strip()
            if not block or block.startswith(("![", "<", "|", "> ", "~~~", "```")):
                continue
            rows.append({"cell": i, "text": block})
        if re.search(r"(?mi)^#{1,6}\s+references\s*$", "".join(cell["source"])):
            break
    if not rows:
        raise ValueError("No prose extracted")
    return rows


def plain(block):
    if block.startswith("#") or MATH.fullmatch(block):
        return ""
    text = LINK.sub(r"\1", block)
    return MATH.sub("x", text).replace("*", "").replace("`", "")


def protected(text):
    return {
        "math": MATH.findall(text),
        "headings": re.findall(r"(?m)^#+ .+$", text),
        "links": LINK.findall(text),
        "citations": re.findall(r"\[\d+(?:,\s*\d+)*\]", text),
        "inline_code": re.findall(r"`[^`\n]+`", text),
        "examples": re.findall(r"(?<!\w)\*[^*\n]+?\*(?!\w)", MATH.sub("", text)),
        "numbers": sorted(re.findall(r"\d+(?:[.,]\d+)*", text)),
    }


def analyse(rows, assets):
    os.environ["DESLOP_NGRAM_REF"] = str(assets / "evidence/human_ngram.json")
    os.environ["DESLOP_OPAQUE_MODIFIER_REF"] = str(assets / "evidence/opaque_modifier_reference.json")
    analyzer = BlogAnalyzer()
    checks = load_artifacts(names=CHECKS)
    if set(checks) != CHECKS:
        raise RuntimeError(f"Missing checks: {CHECKS - set(checks)}")
    # Avoid re-reading the same 23 MB reference for every paragraph.
    checks["opaque_modifiers"].data = json.loads(Path(os.environ["DESLOP_OPAQUE_MODIFIER_REF"]).read_bytes())
    prose = {i: t for i, row in enumerate(rows) if (t := plain(row["text"]))}
    if not prose:
        raise ValueError("No prose paragraphs")
    document = "\n\n".join(prose.values())
    terms = paragraph_loop.paper_vocabulary(document)
    findings = []
    for i, text in prose.items():
        context = dict(nlp=analyzer.engine.nlp, whole_paper=document, paragraph_index=i)
        analysis, items = paragraph_loop.collect_all_findings(
            text, analyzer, "blog", i, artifacts=checks, context=context, paper_terms=terms)
        for item in items:
            if item["key"] == "artifact_error" or str(item.get("disposition_reason")).startswith("target generation failed"):
                raise RuntimeError(item["text"])
            findings.append(dict(paragraph=i, cell=rows[i]["cell"],
                                 **{k: item[k] for k in ("id","source","key","status","text")}))
    # Check paragraph boundaries with the surrounding prose in view.
    discourse = academic_discourse.analyse(document, nlp=analyzer.engine.nlp, section="unknown")
    structure = native_rewrite.structure_findings(analyzer.structure(document))
    for item in structure:
        if item["category"] == "proposition redundancy" and item["span"]:
            matches = [i for i, text in prose.items() if item["span"] in text]
            if len(matches) == 1:
                i = matches[0]
                findings.append(dict(id=f"repeat-{i}-{len(findings)}", source="repetition",
                                     paragraph=i, cell=rows[i]["cell"], status="unresolved",
                                     key=item["pattern"], text=item["span"]+" "+item["note"]))
    return dict(profile="blog", parser=analyzer.engine.status(), artifacts=sorted(checks),
                prose_indices=list(prose), findings=findings, discourse=discourse,
                paragraphs=len(prose), structure=structure)


def editorial_hints(result):
    # Academic frequencies on short blocks are poor reasons to rewrite a tutorial.
    # Retain every measurement in analysis.json for inspection.
    for row in result["findings"]:
        if row["status"] != "unresolved":
            continue
        source, key = row["source"], row["key"]
        if (source in {"repetition", "opaque_modifiers", "academic_discourse", "quick_scan"}
                or (source == "sentence_mood" and key == "short_flat_run_at")
                or (source == "sentence_rules" and key in {"D1", "D4", "D10"})):
            yield row


def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("notebook", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="simulate five passes offline")
    mode.add_argument("--openai", metavar="MODEL", help="send the complete extracted draft to OpenAI for paid revision")
    args = p.parse_args()
    if not args.openai:
        os.environ.pop("OPENAI_API_KEY", None)
    if args.notebook.suffix != ".ipynb" or args.notebook.stat().st_size > 32*1024*1024:
        p.error("Expected a .ipynb up to 32 MiB")
    raw = args.notebook.read_bytes()
    rows = extract(raw)
    draft = "\n\n".join(r["text"] for r in rows)
    if len(draft) > 100000:
        p.error("This profile is intended for individual posts up to 100,000 characters")
    cfg = config.load(required=True)
    if cfg["reference_mode"] != "academic_ml":
        p.error("Expected the academic_ml reference configuration")
    if args.openai:
        provider = BlogProvider(model=args.openai, max_tokens=4096, temperature=None)
        if provider.check():
            p.error(str(provider.check()))
    run = Path(tempfile.mkdtemp(prefix="blog-", dir=Path(__file__).parent))
    print("Output", run)
    save(run/"blocks.json", rows)
    (run/"source.md").write_text(draft, encoding="utf-8")
    result = analyse(rows, config.resolve_assets(cfg))
    save(run/"analysis.json", result)
    hints = list(editorial_hints(result))
    save(run/"editorial-hints.json", hints)
    summary = dict(source_sha256=hashlib.sha256(raw).hexdigest(), paragraphs=result["paragraphs"],
                   hints=len(hints),
                   findings=dict(Counter(r["source"] for r in result["findings"])),
                   native_index="disabled", reference="academic_ml", mode="analysis")
    ok = True
    if args.dry_run or args.openai:
        if args.dry_run:
            provider = Simulation()
        summary["mode"] = "simulation" if args.dry_run else "openai"
        # Omit the RST-dependent index entirely. Don't invent a comparable score.
        final, report = coarse_to_fine.rewrite_document(
            draft, {"findings": hints}, provider, run/"revision", config.reference_paths(cfg)[0],
            score_function=lambda _: None)
        info = report["summary"]
        summary["revision"] = info
        summary["rejected_passes"] = provider.rejected
        after = protected(final)
        changed = [key for key, value in protected(draft).items() if value != after[key]]
        summary["protected_fields_changed"] = changed
        if args.dry_run:
            ok = (info["calls"] == 5*info["sections"] and not info["problems"] and not changed
                  and all(len(s["passes"]) == 5 for s in report["sections"]))
        else:
            ok = info["complete"] and not changed
            (run/("draft.md" if ok else "needs-review.md")).write_text(final, encoding="utf-8")
    if args.notebook.read_bytes() != raw:
        raise RuntimeError("Source notebook changed during this run. Results are stale.")
    summary["peak_process_mib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 1)
    summary["passed"] = ok
    save(run/"summary.json", summary)
    print(json.dumps(summary)[:1600])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
