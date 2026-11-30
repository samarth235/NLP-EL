"""Claim decomposer: response text -> atomic claims with character spans.

v1: spaCy sentence split + clause split on coordinated verbs / contrastive clauses.
v2: pronoun resolution. Uses FastCoref when available and working, otherwise a
    rule-based resolver (most recent non-pronoun subject / ORG entity).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache

import config

log = logging.getLogger(__name__)

SPLIT_MARKS = {"while", "whereas", "although", "though", "but"}
SUBJ_DEPS = {"nsubj", "nsubjpass", "csubj", "expl"}
PRONOUNS = {"it", "they", "he", "she", "this", "that"}
POSS_PRONOUNS = {"its": "'s", "their": "'s"}


@dataclass
class Claim:
    text: str
    start: int          # char offset in the original response
    end: int
    sentence: str
    resolved: bool = False  # text was rewritten by coreference resolution
    meta: dict = field(default_factory=dict)


@lru_cache(maxsize=1)
def _nlp():
    import spacy

    return spacy.load(config.SPACY_MODEL, disable=["lemmatizer"])


def _subtree_ids(tok) -> set[int]:
    return {t.i for t in tok.subtree}


def _clause_heads(sent):
    """Root verb plus verbs coordinated with it (conj) and contrastive adverbial clauses."""
    root = sent.root
    heads = [root]
    frontier = [root]
    while frontier:
        h = frontier.pop()
        for ch in h.children:
            if ch.dep_ == "conj" and ch.pos_ in ("VERB", "AUX") and ch not in heads:
                heads.append(ch)
                frontier.append(ch)
            elif ch.dep_ == "advcl" and any(m.lower_ in SPLIT_MARKS for m in ch.children if m.dep_ == "mark"):
                heads.append(ch)
                frontier.append(ch)
    return heads


def _subject_text(head) -> str | None:
    for ch in head.children:
        if ch.dep_ in SUBJ_DEPS:
            toks = sorted(ch.subtree, key=lambda t: t.i)
            return "".join(t.text_with_ws for t in toks).strip()
    return None


def _split_sentence(sent) -> list[tuple[str, int, int]]:
    heads = _clause_heads(sent)
    if len(heads) == 1:
        return [(sent.text.strip(), sent.start_char, sent.end_char)]
    head_ids = {h.i for h in heads}
    root_subj = _subject_text(heads[0])
    out = []
    for h in heads:
        own = _subtree_ids(h)
        for other in heads:
            if other is not h and other.i in own:
                own -= _subtree_ids(other)
        toks = [t for t in sent if t.i in own]
        # strip connective tokens and punctuation at clause edges
        while toks and (toks[0].dep_ in ("cc", "punct", "mark") or toks[0].lower_ in SPLIT_MARKS):
            toks = toks[1:]
        while toks and (toks[-1].dep_ in ("cc", "punct") or toks[-1].lower_ in SPLIT_MARKS):
            toks = toks[:-1]
        if not toks or not any(t.i in head_ids for t in toks):
            continue
        text = "".join(t.text_with_ws for t in toks).strip()
        start, end = toks[0].idx, toks[-1].idx + len(toks[-1].text)
        if _subject_text(h) is None and root_subj and h is not heads[0]:
            text = f"{root_subj} {text}"
        if not text.endswith("."):
            text += "."
        text = text[0].upper() + text[1:]
        out.append((text, start, end))
    return out or [(sent.text.strip(), sent.start_char, sent.end_char)]


class RuleCoref:
    """Replace subject pronouns / possessives with the most recent non-pronoun subject,
    preferring ORG entities. Cheap and deterministic; handles the common financial case
    "Apple reported X. It also ...", "... and its margin ..."."""

    def __init__(self):
        self.antecedent: str | None = None

    def update(self, sent):
        orgs = [e.text for e in sent.ents if e.label_ == "ORG"]
        if orgs:
            self.antecedent = orgs[0]
            return
        subj = _subject_text(sent.root)
        if subj and subj.lower() not in PRONOUNS and subj.lower() not in POSS_PRONOUNS:
            self.antecedent = subj

    def resolve(self, text: str) -> tuple[str, bool]:
        if not self.antecedent:
            return text, False
        ante = self.antecedent
        ante_l = ante[0].lower() + ante[1:] if not ante.isupper() and not ante[:1].isupper() else ante
        changed = False

        def sub_subject(m):
            nonlocal changed
            changed = True
            return ante[0].upper() + ante[1:]

        new = re.sub(r"^(It|They)\b", sub_subject, text)

        def sub_poss(m):
            nonlocal changed
            changed = True
            return f"{ante_l}'s"

        new = re.sub(r"\b(its|their)\b", sub_poss, new)
        if new.startswith(("Its ", "Their ")):
            new = re.sub(r"^(Its|Their)\b", lambda m: f"{ante[0].upper() + ante[1:]}'s", new)
            changed = True
        return new, changed


class Decomposer:
    def __init__(self, coref: str = "rule"):
        """coref: 'none' | 'rule' | 'fastcoref' (falls back to 'rule' if unavailable)."""
        self.coref = coref
        self._fc = None
        if coref == "fastcoref":
            try:
                from fastcoref import FCoref

                self._fc = FCoref(device="cpu")
            except Exception as e:  # noqa: BLE001
                log.warning("FastCoref unavailable (%s); falling back to rule-based coref", e)
                self.coref = "rule"

    def _fastcoref_text(self, text: str) -> str:
        """Rewrite pronoun mentions with the first mention of their cluster."""
        pred = self._fc.predict(texts=[text])[0]
        repl = []
        for cluster in pred.get_clusters(as_strings=False):
            first = text[cluster[0][0]: cluster[0][1]]
            for s, e in cluster[1:]:
                m = text[s:e]
                if m.lower() in PRONOUNS:
                    repl.append((s, e, first))
                elif m.lower() in POSS_PRONOUNS:
                    repl.append((s, e, first + "'s"))
        for s, e, r in sorted(repl, reverse=True):
            text = text[:s] + r + text[e:]
        return text

    def decompose(self, text: str) -> list[Claim]:
        nlp = _nlp()
        doc = nlp(text)
        claims: list[Claim] = []
        rc = RuleCoref() if self.coref == "rule" else None
        for sent in doc.sents:
            if not sent.text.strip():
                continue
            for ctext, s, e in _split_sentence(sent):
                if len(re.findall(r"[A-Za-z]", ctext)) < 3:
                    continue
                resolved = False
                if rc is not None:
                    ctext, resolved = rc.resolve(ctext)
                elif self._fc is not None:
                    new = self._fastcoref_text(ctext)
                    resolved, ctext = new != ctext, new
                claims.append(Claim(ctext, s, e, sent.text.strip(), resolved))
            if rc is not None:
                rc.update(sent)
        return claims


def decompose(text: str, coref: str = "rule") -> list[Claim]:
    return Decomposer(coref).decompose(text)
