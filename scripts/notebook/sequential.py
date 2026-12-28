"""Offline, single-model stages for Deslopper 0.4.0rc2. Use run-sequential."""
import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
PROBE = ("Our method improves accuracy by 4.2 percentage points across three benchmarks. "
         "However, the gain does not hold for models below one billion parameters.")
STAGES = ("spacy", "benepar", "stanza", "coreference", "sentence_roles",
          "argument_relations", "explicit", "implicit", "rst", "combine")
# Deslopper's rewrite_document scorer uses SuiteAnalyzer(want_benepar=False)
# and the RST parser. The other classifiers feed the initial findings only.
SCORE_STAGES = ("spacy", "stanza", "coreference", "rst", "combine")


def write(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=path.name+".",
                                     suffix=".partial", delete=False, encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False)
    os.replace(f.name, path)


def read(name):
    return json.loads(Path(str(name) + ".json").read_bytes())


def key(text):
    return hashlib.sha256(text.encode()).hexdigest()


def prepare(notebook):
    if not notebook:
        return dict(text=PROBE, cells=[None], section="results")
    from blog import extract, plain
    raw = notebook.read_bytes()
    pairs = [(row["cell"], plain(row["text"])) for row in extract(raw)]
    cells, texts = zip(*[(i,t) for i,t in pairs if t])
    return dict(text="\n\n".join(texts), cells=list(cells), notebook_sha256=hashlib.sha256(raw).hexdigest(),
                section=None)


def texts(data):
    if "passages" in data:
        return data["passages"]
    return data["text"].split("\n\n")


def parser_inputs(data):
    if "passages" in data:
        return texts(data)
    return list(dict.fromkeys(texts(data) + [data["text"]]))


def spacy_stage(data):
    import gc
    import spacy
    from spacy.tokens import Doc
    lengths = {}
    inputs = list(parser_inputs(data))
    # The feature engine needs each original text and normalised individual
    # paragraphs. It never requests a single flattened copy of a whole section.
    parts = [p for t in inputs for p in re.split(r"\n\s*\n", t) if p.strip()]
    needed = dict.fromkeys(inputs + [" ".join(p.split()) for p in parts])
    if "passages" not in data:
        needed.update(dict.fromkeys(" ".join(t.split()) for t in inputs))
    vocab = spacy.blank("en").vocab
    pending = []
    for text in needed:
        name = key(text)
        path = Path(name+".doc")
        if path.exists():
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 8000000:
                raise ValueError("Unexpected document cache entry")
            cached = Doc(vocab).from_bytes(path.read_bytes())
            if cached.text != text or not cached.has_annotation("DEP") or not cached.has_annotation("TAG"):
                raise ValueError("Invalid document checkpoint")
            lengths[name] = len(cached)
        else:
            pending.append(text)
    print("Validated",len(lengths),"cached documents. Remaining:",len(pending),flush=True)
    if not pending:
        return lengths
    from spacy_stream import load_pipeline
    nlp = load_pipeline()
    for node in nlp.get_pipe("transformer").model.walk():
        if "stride" in node.attrs and "batch_size" in node.attrs:
            node.attrs["batch_size"] = 1
    for i,text in enumerate(pending):
        doc = nlp(text)
        if not doc.has_annotation("DEP") or not doc.has_annotation("TAG"):
            raise RuntimeError("Missing spaCy dependencies or tags")
        name = key(text)
        with tempfile.NamedTemporaryFile(dir=".",delete=False) as f:
            f.write(doc.to_bytes(exclude=["user_data", "tensor"]))
        os.replace(f.name,name+".doc")
        lengths[name] = len(doc)
        del doc
        if i % 4 == 0:
            gc.collect()
    return lengths


class Documents:
    def __init__(self):
        import spacy
        self.vocab = spacy.blank("en").vocab
        self.lengths = read("spacy")

    def __call__(self, text):
        from spacy.tokens import Doc
        doc = Doc(self.vocab).from_bytes(Path(key(text) + ".doc").read_bytes())
        if doc.text != text or len(doc) != self.lengths[key(text)]:
            raise ValueError("spaCy document mismatch")
        return doc

    def pipe(self, inputs, **kwargs):
        return map(self, inputs)


def benepar_stage(data):
    import benepar
    import spacy
    from deslopper.parser_features import Engine
    docs = Documents()
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    nlp.add_pipe("benepar", config={"model":"benepar_en3"})
    owner = NS(const_nlp=nlp)
    results = {}
    for text in parser_inputs(data):
        row = Engine._constituency(owner, docs(text))
        if not row.get("const_sentence_coverage"):
            raise RuntimeError("Benepar failed for " + key(text))
        results[key(text)] = row
    return results


def stanza_stage(data):
    import stanza
    pipe = stanza.Pipeline(lang="en", processors="tokenize,pos,lemma,depparse",
                           tokenize_num_workers=0, pos_batch_size=1, mwt_batch_size=8,
                           lemma_batch_size=8, depparse_batch_size=64,
                           use_gpu=False, download_method=None, verbose=False)
    pipe.processors["tokenize"].trainer.args["batch_size"] = 1
    outputs = {}
    for i,t in enumerate(parser_inputs(data)):
        # EngineV7 requests at most 20,000 characters per Stanza input.
        if i % 10 == 0 or t == data.get("text"):
            print("Stanza input",i,len(t[:20000]),flush=True)
        doc = pipe(t[:20000])
        outputs[key(t[:20000])] = [[dict(id=w.id, upos=w.upos, head=w.head, deprel=w.deprel)
                                     for w in s.words] for s in doc.sentences]
    return outputs


def coref_stage(data):
    from fastcoref import FCoref
    from fastcoref.utilities.util import mask_tensor
    import torch
    coref = FCoref(device="cpu", enable_progress_bar=False)
    # Retain all document-level candidates but avoid several simultaneous
    # sequence-length squared arrays in the mention classifier.
    model = coref.model
    original = model._calc_mention_logits
    def tiled(start, end):
        batch,n,_ = start.shape
        a = model.mention_start_classifier(start)
        b = model.mention_end_classifier(end).transpose(1,2)
        s = model.mention_s2e_classifier(start)
        cols = torch.arange(n)
        output = start.new_empty(batch,n,n)
        for i in range(0,n,128):
            rows = slice(i,min(i+128,n))
            score = s[:,rows] @ end.transpose(1,2) + a[:,rows] + b
            gap = cols[None,:] - cols[rows,None]
            output[:,rows] = mask_tensor(score,(gap >= 0) & (gap < model.max_span_length))
        return output
    def logits(start,end):
        if start.shape[1] <= 512:
            expected = original(start,end)
            torch.testing.assert_close(tiled(start,end),expected,rtol=1e-4,atol=1e-4)
            return expected
        return tiled(start,end)
    model._calc_mention_logits = logits
    out = {}
    for t in parser_inputs(data):
        pred = coref.predict(texts=[t])[0]
        out[key(t)] = [pred.get_clusters(as_strings=False), pred.get_clusters()]
    return out


def artifact_stage(data, name):
    from deslopper.artifacts import load_artifacts
    from deslopper.paragraph_loop import resolve_section
    model = load_artifacts(names=[name])[name]
    return [model.score(t, {"section":resolve_section(data["section"], t, i)[0]})
            for i,t in enumerate(texts(data))]


def relation_stage(data, name):
    from deslopper.artifacts.plugins.discourse_models import _EXPLICIT_CONN, sentences
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    repo = {"explicit":"murathankurfali/bert-large-uncased-pdtb2-explicit-four-way",
            "implicit":"sileod/roberta-base-discourse-marker-prediction"}[name]
    tok = AutoTokenizer.from_pretrained(repo, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(repo, local_files_only=True).eval()
    outputs = {}
    for text in texts(data):
        sents = sentences(text)
        for a,b in zip(sents,sents[1:]):
            if bool(_EXPLICIT_CONN.match(b)) == (name=="explicit"):
                encoded = tok(a,b,return_tensors="pt",truncation=True,max_length=128)
                outputs[key(a+"\0"+b)] = model(**encoded).logits.tolist()
    return dict(labels=model.config.id2label, logits=outputs)


def rst_stage(data):
    from rst_mapped import load_parser
    def branch(node):
        if node is None:
            return None
        if node.relation == "elementary":
            return dict(relation="elementary")
        return dict(relation=node.relation, left=branch(node.left), right=branch(node.right))
    parser = load_parser()
    return {key(t): branch(parser(t)["rst"][0]) for t in texts(data)}


def combine(data):
    from serial_combine import measure
    return measure(data, Documents(), read, key)


def worker(name):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    logging.disable(logging.INFO)
    data = read("input")
    fn = dict(spacy=spacy_stage, benepar=benepar_stage, stanza=stanza_stage,
              coreference=coref_stage, rst=rst_stage, combine=combine)
    with torch.no_grad():
        if name in fn:
            out = fn[name](data)
        elif name in ("explicit","implicit"):
            out = relation_stage(data,name)
        else:
            out = artifact_stage(data,name)
    write(Path(name+".json"),out)


def driver():
    p = argparse.ArgumentParser()
    p.add_argument("notebook", type=Path, nargs="?")
    p.add_argument("--resume", type=Path)
    args = p.parse_args()
    data = prepare(args.notebook)
    if len(data["text"]) > 31000 or max(map(len,texts(data)))>2000:
        p.error("Outside the tested input bounds")
    if args.resume:
        run = args.resume.resolve(strict=True)
        if run.parent != HERE or not run.name.startswith("serial-") or run.stat().st_uid != os.getuid():
            p.error("Expected an existing local serial-* run")
        os.chdir(run)
        if data != read("input"):
            p.error("Resume input differs")
    else:
        run=Path(tempfile.mkdtemp(prefix="serial-",dir=HERE))
        os.chdir(run)
        write(Path("input.json"),data)
    print(run, len(texts(data)), "paragraphs", flush=True)
    run_stages(run, STAGES)


def run_stages(run, stages):
    """Use the launcher's process group and wait for each worker to exit."""
    for name in stages:
        done=run/(name+".done.json")
        if done.exists():
            if not (run/(name+".json")).is_file():
                raise RuntimeError("Missing completed stage data")
            continue
        print("Starting", name, flush=True)
        started=time.monotonic()
        log_path=run/(name+".log")
        with log_path.open("a") as log:
            child=subprocess.run([sys.executable,"-IBu",str(HERE/"sequential.py"),"--stage",name],
                                 cwd=run,stdout=log,stderr=subprocess.STDOUT,
                                 env={k:v for k,v in os.environ.items() if k!="OPENAI_API_KEY"})
        if child.returncode:
            with log_path.open("rb") as f:
                f.seek(max(0,os.fstat(f.fileno()).st_size-1350))
                print(f.read().decode(errors="replace"))
            raise SystemExit(child.returncode)
        stats=dict(seconds=round(time.monotonic()-started,2),peak_mib=read(run/(name+".peak")))
        write(done,stats)
        print("Finished",name,stats,flush=True)


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--stage" and sys.argv[2] in STAGES:
        worker(sys.argv[2])
        write(Path(sys.argv[2]+".peak.json"),round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,1))
    else:
        driver()
