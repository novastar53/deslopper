"""Rejoin actual parser predictions, then run the installed Deslopper analysis."""
from collections import Counter
from functools import lru_cache
import json
import os
from types import SimpleNamespace as NS

import torch
from deslopper import native_rewrite
from deslopper.artifacts import load_artifacts
from deslopper.features_v7 import EngineV7
from deslop_fullmode.analysis import analyze_document, load_reference_register
from ih_editor import config, slop_index


class RelationScores:
    """Expose saved logits to the original explicit/implicit discourse rules."""
    def __init__(self, cache, key):
        self.outputs, self.key = cache["logits"], key
        self.config = NS(id2label={int(k):v for k,v in cache["labels"].items()})

    def lookup(self, a, b, **kwargs):
        return dict(pair=self.key(a+"\0"+b))

    def __call__(self, pair):
        return NS(logits=torch.tensor(self.outputs[pair]))


def measure(data, docs, read, key):
    conf = config.load(required=True)
    assert conf["reference_mode"] == "academic_ml"
    evidence = config.resolve_assets(conf)/"evidence"
    os.environ["DESLOP_NGRAM_REF"] = str(evidence/"human_ngram.json")
    os.environ["DESLOP_OPAQUE_MODIFIER_REF"] = str(evidence/"opaque_modifier_reference.json")
    scoring = "passages" in data
    trees, dependencies, clusters = [read(n) for n in ("rst", "stanza", "coreference")]
    if not scoring:
        constituencies = read("benepar")

    def tree(d):
        return NS(relation=d["relation"], left=tree(d.get("left")), right=tree(d.get("right"))) if d else None

    def rst(t):
        return dict(rst=[tree(trees[key(t)])])

    def stanza(t):
        return NS(sentences=[NS(words=[NS(**w) for w in sent]) for sent in dependencies[key(t)]])

    class Coref:
        def predict(self, texts):
            def lookup(t):
                row = clusters[key(t)]
                return NS(get_clusters=lambda as_strings=True: row[int(as_strings)])
            return [lookup(t) for t in texts]

    class Analyzer(native_rewrite.SuiteAnalyzer):
        def __init__(self):
            # Bypass spaCy model loading here. All parses came from en_core_web_trf.
            from unittest.mock import patch
            with patch("spacy.load",return_value=docs):
                self.engine = EngineV7(want_coref=False, want_stanza=False,
                                       want_benepar=False, use_gpu=False)
            if self.engine.errors:
                raise RuntimeError(self.engine.status())
            self.engine.stanza_pipe = stanza
            self.engine.coref = Coref()
            if not scoring:
                self.engine._constituency = lambda doc: constituencies[key(doc.text)]
                self.engine.backends["benepar"] = "benepar_en3"
            self.engine.backends.update(stanza="English", coref="biu-nlp/f-coref")

        @lru_cache(maxsize=256)
        def profile(self, t):
            row = super().profile(t)
            if row.get("_error") or row.get("_truncated_chars"):
                raise RuntimeError(str(row)[:300])
            required = ["stanza_clauses_per_sentence","coref_chains_per100"]
            if not scoring:
                required.append("const_sentence_coverage")
            for name in required:
                if row.get(name) is None:
                    raise ValueError(f"Missing {name} on {key(t)}")
            return row

    a = Analyzer()
    if scoring:
        coefficients = slop_index.load_coefficients()
        scores = {}
        for t in data["passages"]:
            values = slop_index.extract_features(t, coefficients, a, rst)
            scores[key(t)] = slop_index.score_features(
                values["features"], values["words"], coefficients, None, "academic_ml")
            scores[key(t)]["missing"] = values["missing"]
        return scores
    artifacts = load_artifacts()
    assert len(artifacts) == 20
    artifacts["opaque_modifiers"].data = json.loads((evidence/"opaque_modifier_reference.json").read_bytes())
    artifacts["coreference"]._model = lambda: a.engine.coref
    artifacts["rst_discourse"]._parser = lambda: rst
    for name in ("sentence_roles","argument_relations"):
        rows = read(name)
        artifacts[name].score = lambda t,ctx,rows=rows: rows[ctx["paragraph_index"]]
    ex, im = [RelationScores(read(n),key) for n in ("explicit","implicit")]
    artifacts["discourse_relations"]._models = lambda: (torch,ex.lookup,ex,im.lookup,im)

    ref,reg = load_reference_register()
    result = analyze_document(data["text"],paper_id="sequential",analyzer=a,artifacts=artifacts,
                              reference=ref,register=reg,section=data["section"])
    if result["execution_failures"]:
        raise RuntimeError(str(result["execution_failures"][:2]))
    if not result["document_analysis"] or len(result["paragraphs"]) != len(data["cells"]):
        raise ValueError("Document coverage mismatch")
    coefficients = slop_index.load_coefficients()
    scores = []
    for i,t in enumerate(result["paragraphs"]):
        values = slop_index.extract_features(t,coefficients,a,rst)
        s = slop_index.score_features(values["features"],values["words"],coefficients,None,"academic_ml")
        scores.append(dict(cell=data["cells"][i],paragraph=i,words=values["words"],
                           categories=s["categories"],index=s["slop_index"],missing=values["missing"]))
    result.update(scores=scores,parser_status=a.engine.status(),column_count=len(coefficients["columns"]),
                  source_counts=dict(Counter(r["source"] for r in result["findings"])))
    return result
