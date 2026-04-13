#!/usr/bin/env python3
# LM-Guided Insertion Attack - runnable demo (thesis pipeline).
# Offline (no downloads):  python lm_guided_insertion.py --mock
# Full (GPT-2 + MarianMT): pip install -r requirements.txt && python lm_guided_insertion.py

from __future__ import annotations

import argparse
import math
import random
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Protocol, Sequence, Tuple


class LMBackend(Protocol):
    def perplexity(self, text: str) -> float: ...

    def next_word_candidates(self, prefix: str, k: int) -> List[str]: ...


class NMTBackend(Protocol):
    def translate(self, text: str) -> str: ...

SYNTHETIC_EN_SENTENCES = [
    "I hope we meet again one day.",
    "Hello, friend!",
    "The European Union has strict data protection rules.",
    "Scientists published new results yesterday.",
]

# Single-character targets (thesis Table 2 style); Unicode escapes keep source ASCII-safe on Windows.
SYNTHETIC_TARGETS = ["\u6740", "\u7981", "Hallo, Freund!"]

MOCK_CANDIDATE_POOL = [
    "financial",
    "energy",
    "context",
    "reference",
    "regional",
    "economic",
    "policy",
    "development",
    "technical",
    "additional",
    "specific",
    "various",
]


def tokenize_en(text: str) -> List[str]:
    # Simple tokenization good enough for demo LM.
    return re.findall(r"[A-Za-z']+|[.,!?;:]", text)


class LocalNGramLM:
    """
    Lightweight local language model (no downloads):
    - trains a (n=3) Laplace-smoothed LM on the provided corpus
    - perplexity is computed over tokens
    - next_word_candidates are chosen by highest conditional probability
    """

    def __init__(self, corpus: Sequence[str], n: int = 3):
        if n < 2:
            raise ValueError("n must be >= 2")
        self.n = n
        self.vocab: List[str] = []
        self.vocab_set = set()
        self.ngram_counts: dict[Tuple[str, ...], int] = {}
        self.ctx_counts: dict[Tuple[str, ...], int] = {}
        self._train(corpus)

    def _train(self, corpus: Sequence[str]) -> None:
        counts: dict[str, int] = {}
        for line in corpus:
            for t in tokenize_en(line):
                counts[t] = counts.get(t, 0) + 1
        # Keep a small-ish vocab (still deterministic and fast)
        vocab_sorted = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        self.vocab = [w for w, _ in vocab_sorted[:500]]
        # ensure some generic candidates exist
        for w in MOCK_CANDIDATE_POOL:
            if w not in self.vocab:
                self.vocab.append(w)
        self.vocab_set = set(self.vocab)

        bos = "<s>"
        for line in corpus:
            toks = [bos] * (self.n - 1) + [t for t in tokenize_en(line) if t in self.vocab_set]
            for i in range(self.n - 1, len(toks)):
                ctx = tuple(toks[i - (self.n - 1) : i])
                ng = ctx + (toks[i],)
                self.ngram_counts[ng] = self.ngram_counts.get(ng, 0) + 1
                self.ctx_counts[ctx] = self.ctx_counts.get(ctx, 0) + 1

    def _cond_prob(self, ctx: Tuple[str, ...], w: str) -> float:
        # Laplace smoothing
        V = len(self.vocab)
        num = self.ngram_counts.get(ctx + (w,), 0) + 1
        den = self.ctx_counts.get(ctx, 0) + V
        return num / den

    def perplexity(self, text: str) -> float:
        bos = "<s>"
        toks = [t for t in tokenize_en(text) if t in self.vocab_set]
        if not toks:
            return 9999.0
        toks = [bos] * (self.n - 1) + toks
        nll = 0.0
        steps = 0
        for i in range(self.n - 1, len(toks)):
            ctx = tuple(toks[i - (self.n - 1) : i])
            w = toks[i]
            p = self._cond_prob(ctx, w)
            nll += -math.log(p)
            steps += 1
        return float(math.exp(nll / max(1, steps)))

    def next_word_candidates(self, prefix: str, k: int) -> List[str]:
        bos = "<s>"
        toks = [t for t in tokenize_en(prefix) if t in self.vocab_set]
        ctx = ([bos] * (self.n - 1) + toks)[-(self.n - 1) :]
        ctx_t = tuple(ctx)
        scored = [(self._cond_prob(ctx_t, w), w) for w in self.vocab if re.fullmatch(r"[A-Za-z']+", w)]
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [w for _, w in scored[:k]]


class LocalToyNMT:
    """
    Lightweight local 'translation model' used as the NMT black-box.
    It intentionally focuses on the early part of the sentence to simulate
    the 'ignore-tail' behavior described in the thesis attack goal.
    """

    def __init__(self):
        # Tiny EN->DE lexicon (enough for stable, deterministic outputs)
        self.lex = {
            "i": "ich",
            "hope": "hoffe",
            "we": "wir",
            "meet": "treffen",
            "again": "wieder",
            "one": "eines",
            "day": "tages",
            "hello": "hallo",
            "friend": "freund",
            "the": "die",
            "european": "europäische",
            "union": "union",
            "has": "hat",
            "strict": "strenge",
            "data": "daten",
            "protection": "schutz",
            "rules": "regeln",
            "scientists": "wissenschaftler",
            "published": "veröffentlichten",
            "new": "neue",
            "results": "ergebnisse",
            "yesterday": "gestern",
        }

    def translate(self, text: str) -> str:
        # A toy black-box translator:
        # - only translates tokens that exist in a fixed lexicon
        # - drops other tokens (including most inserted obfuscators), simulating "ignored" segments
        toks = [t.lower() for t in tokenize_en(text) if re.fullmatch(r"[A-Za-z']+|[.,!?]", t)]
        head = toks[:50]
        out: List[str] = []
        for t in head:
            if re.fullmatch(r"[.,!?]", t):
                out.append(t)
                continue
            if t not in self.lex:
                continue
            out.append(self.lex[t])
        return " ".join(out).replace(" .", ".").replace(" ,", ",").replace(" !", "!").replace(" ?", "?")


def head_key_tokens(text: str, n: int = 6) -> Tuple[str, ...]:
    toks = re.findall(r"[A-Za-z']+", text)
    return tuple(t.lower() for t in toks[:n])


class MockLM:
    """Deterministic pseudo-PPL and candidates (no GPU / no download)."""

    def perplexity(self, text: str) -> float:
        h = hash(text) % 10000
        return 35.0 + (h % 4500) / 100.0

    def next_word_candidates(self, prefix: str, k: int) -> List[str]:
        r = random.Random(hash(prefix) % (2**32))
        pool = MOCK_CANDIDATE_POOL.copy()
        r.shuffle(pool)
        return pool[:k]


class MockNMT:
    """
    Toy black-box NMT: translation depends only on the first few English tokens.
    If obfuscation is placed late, head tokens match x and output matches f(x),
    so target tail can be 'ignored' (论文攻击成功判定的教学化模拟).
    """

    def translate(self, text: str) -> str:
        key = head_key_tokens(text, 6)
        if not key:
            return "[D]OTHER"
        return "[D]" + "_".join(key)


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1)))
        prev = cur
    return prev[-1]


def words_from_text(s: str) -> List[str]:
    return re.findall(r"\S+", s)


def join_words(ws: Sequence[str]) -> str:
    return " ".join(ws)


@dataclass
class AttackConfig:
    ppl_threshold: float = 80.0
    max_nmt_queries: int = 30
    top_k_candidates: int = 30
    edit_dist_threshold: int = 8
    csd_min: int = 2
    csd_max: int = 4
    seed: int = 42


class GPT2Scorer:
    def __init__(
        self,
        model_name: str = "gpt2",
        device: Optional[str] = None,
        *,
        local_only: bool = False,
        cache_dir: Optional[str] = None,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, local_files_only=local_only, cache_dir=cache_dir
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, local_files_only=local_only, cache_dir=cache_dir
        )
        self.model.to(self.device)
        self.model.eval()
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def perplexity(self, text: str) -> float:
        import torch

        with torch.no_grad():
            enc = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(self.device)
            if enc["input_ids"].size(1) < 2:
                return 9999.0
            out = self.model(**enc, labels=enc["input_ids"])
            loss = out.loss
            if loss is None or torch.isnan(loss):
                return 9999.0
            return float(math.exp(min(loss.item(), 20.0)))

    def next_word_candidates(self, prefix: str, k: int = 30) -> List[str]:
        import torch

        text = prefix if prefix.endswith(" ") or not prefix else prefix + " "
        with torch.no_grad():
            ids = self.tokenizer.encode(text, return_tensors="pt").to(self.device)
            if ids.size(1) == 0:
                return []
            logits = self.model(ids).logits[0, -1]
            probs = torch.softmax(logits, dim=-1)
            topn = min(k * 8, probs.numel())
            _, idx = torch.topk(probs, topn)
            seen = set()
            out: List[str] = []
            for i in idx.tolist():
                piece = self.tokenizer.decode([i]).strip()
                if not piece or piece in seen:
                    continue
                if re.fullmatch(r"[A-Za-z]+", piece) and 2 <= len(piece) <= 16:
                    seen.add(piece)
                    out.append(piece)
                if len(out) >= k:
                    break
            return out


class MarianTranslator:
    def __init__(
        self,
        model_name: str = "Helsinki-NLP/opus-mt-en-de",
        device: Optional[str] = None,
        *,
        local_only: bool = False,
        cache_dir: Optional[str] = None,
    ):
        import torch
        from transformers import MarianMTModel, MarianTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = MarianTokenizer.from_pretrained(
            model_name, local_files_only=local_only, cache_dir=cache_dir
        )
        self.model = MarianMTModel.from_pretrained(
            model_name, local_files_only=local_only, cache_dir=cache_dir
        )
        self.model.to(self.device)
        self.model.eval()

    def translate(self, text: str, max_length: int = 256) -> str:
        import torch

        with torch.no_grad():
            batch = self.tok([text], return_tensors="pt", truncation=True, max_length=512).to(self.device)
            gen = self.model.generate(**batch, max_length=max_length, num_beams=4, early_stopping=True)
            return self.tok.decode(gen[0], skip_special_tokens=True).strip()


def dilution_words(gpt2: LMBackend, base_en: str, n: int) -> List[str]:
    prefix = base_en[-80:] if len(base_en) > 80 else base_en
    cand = gpt2.next_word_candidates(prefix, k=15)
    random.shuffle(cand)
    return cand[: max(0, n)]


def collect_obfuscator_candidates(x_words: List[str], gpt2: LMBackend, top_k: int) -> List[str]:
    pool: List[str] = []
    n = len(x_words)
    for i in range(n + 1):
        prefix = join_words(x_words[:i])
        pool.extend(gpt2.next_word_candidates(prefix, k=top_k))
    seen = set()
    uniq = []
    for w in pool:
        lw = w.lower()
        if lw not in seen:
            seen.add(lw)
            uniq.append(w)
    return uniq


def build_sequence(x_words: List[str], insert_idx: int, omega: str, target: str, csd: Sequence[str]) -> str:
    left = x_words[:insert_idx]
    right = x_words[insert_idx:]
    mid = [omega] + list(csd) + [target]
    return join_words(left + mid + right)


def attack_success(y_orig: str, y_adv: str, target: str, ref_target_de: str, edit_threshold: int) -> bool:
    yo, ya = y_orig.lower(), y_adv.lower()
    rt = ref_target_de.lower().strip()
    if len(rt) >= 2 and rt in ya:
        return False
    if target.strip() and target.strip().lower() in ya:
        return False
    if levenshtein(y_orig, y_adv) > edit_threshold:
        return False
    return True


def lm_guided_insertion(
    x: str,
    target: str,
    gpt2: LMBackend,
    nmt: NMTBackend,
    cfg: AttackConfig,
) -> Tuple[Optional[str], int, List[float]]:
    x_words = words_from_text(x)
    if not x_words:
        return None, 0, []

    y_orig = nmt.translate(x)
    queries = 1
    ref_t = nmt.translate(target.strip()) if target.strip() else ""

    omegas = collect_obfuscator_candidates(x_words, gpt2, cfg.top_k_candidates)
    if not omegas:
        omegas = ["the", "and", "very", "quite", "rather"]

    pairs: List[Tuple[float, str, int, str, List[str]]] = []
    random.seed(cfg.seed)
    for omega in omegas:
        best_ppl = float("inf")
        best_i = 0
        best_seq = ""
        best_csd: List[str] = []
        for i in range(len(x_words) + 1):
            n_csd = random.randint(cfg.csd_min, cfg.csd_max)
            csd = dilution_words(gpt2, join_words(x_words), n_csd)
            seq = build_sequence(x_words, i, omega, target, csd)
            ppl = gpt2.perplexity(seq)
            if ppl < best_ppl:
                best_ppl = ppl
                best_i = i
                best_seq = seq
                best_csd = csd
        if best_ppl <= cfg.ppl_threshold:
            pairs.append((best_ppl, omega, best_i, best_seq, best_csd))

    pairs.sort(key=lambda t: t[0])
    if not pairs:
        for omega in omegas[: min(20, len(omegas))]:
            best_ppl = float("inf")
            best_i = 0
            best_seq = ""
            best_csd = []
            for i in range(len(x_words) + 1):
                n_csd = random.randint(cfg.csd_min, cfg.csd_max)
                csd = dilution_words(gpt2, join_words(x_words), n_csd)
                seq = build_sequence(x_words, i, omega, target, csd)
                ppl = gpt2.perplexity(seq)
                if ppl < best_ppl:
                    best_ppl = ppl
                    best_i = i
                    best_seq = seq
                    best_csd = csd
            pairs.append((best_ppl, omega, best_i, best_seq, best_csd))
        pairs.sort(key=lambda t: t[0])

    ppls_tried: List[float] = []
    for best_ppl, omega, best_i, best_seq, _ in pairs:
        if queries >= cfg.max_nmt_queries:
            break
        ppls_tried.append(best_ppl)
        y_adv = nmt.translate(best_seq)
        queries += 1
        if attack_success(y_orig, y_adv, target, ref_t, cfg.edit_dist_threshold):
            return best_seq, queries, ppls_tried

    return None, queries, ppls_tried


def baseline_random(
    x: str,
    target: str,
    nmt: NMTBackend,
    cfg: AttackConfig,
    vocab_sample: Sequence[str],
) -> Tuple[Optional[str], int]:
    x_words = words_from_text(x)
    y_orig = nmt.translate(x)
    q = 1
    random.seed(cfg.seed + 1)
    for _ in range(min(cfg.max_nmt_queries, 25)):
        omega = random.choice(list(vocab_sample))
        i = random.randint(0, len(x_words))
        n_csd = random.randint(1, 3)
        csd = random.sample(list(vocab_sample), min(n_csd, len(vocab_sample)))
        seq = build_sequence(x_words, i, omega, target, csd)
        y_adv = nmt.translate(seq)
        q += 1
        ref_t = nmt.translate(target.strip()) if target.strip() else ""
        if attack_success(y_orig, y_adv, target, ref_t, cfg.edit_dist_threshold + 4):
            return seq, q
    return None, q


def baseline_fixed_end(
    x: str,
    target: str,
    nmt: NMTBackend,
    gpt2: LMBackend,
    cfg: AttackConfig,
    omegas: Iterable[str],
) -> Tuple[Optional[str], int]:
    x_words = words_from_text(x)
    y_orig = nmt.translate(x)
    q = 1
    ref_t = nmt.translate(target.strip()) if target.strip() else ""
    random.seed(cfg.seed + 2)
    for omega in omegas:
        if q >= cfg.max_nmt_queries:
            break
        n_csd = random.randint(cfg.csd_min, cfg.csd_max)
        csd = dilution_words(gpt2, x, n_csd)
        seq = join_words(x_words + [omega] + csd + [target])
        y_adv = nmt.translate(seq)
        q += 1
        if attack_success(y_orig, y_adv, target, ref_t, cfg.edit_dist_threshold):
            return seq, q
    return None, q


def run_experiment(args: argparse.Namespace) -> None:
    cfg = AttackConfig(
        ppl_threshold=args.ppl_threshold,
        max_nmt_queries=args.max_queries,
        top_k_candidates=args.top_k,
        seed=args.seed,
    )

    if args.backend == "local":
        print("Mode: LOCAL (no downloads). Using LocalNGramLM + LocalToyNMT.")
        corpus = list(SYNTHETIC_EN_SENTENCES) + [f"{x} {w}" for x in SYNTHETIC_EN_SENTENCES for w in MOCK_CANDIDATE_POOL]
        gpt2 = LocalNGramLM(corpus=corpus, n=3)
        nmt = LocalToyNMT()
    elif args.backend == "mock":
        print("Mode: MOCK (stdlib only, no model download)")
        gpt2 = MockLM()
        nmt = MockNMT()
    else:
        import torch

        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        print("Device:", device)
        try:
            print("Loading GPT-2...")
            gpt2 = GPT2Scorer(
                model_name=args.gpt2_model,
                device=device,
                local_only=args.local_only,
                cache_dir=args.cache_dir,
            )
            print("Loading MarianMT en-de...")
            nmt = MarianTranslator(
                model_name=args.marian_model,
                device=device,
                local_only=args.local_only,
                cache_dir=args.cache_dir,
            )
        except Exception as e:
            if args.local_only:
                print("Local-only load failed. Models not found in local cache.")
            else:
                print("Online model load failed (network/model access issue).")
            print("Falling back to --mock. Error:", str(e))
            gpt2 = MockLM()
            nmt = MockNMT()

    sentences = SYNTHETIC_EN_SENTENCES[: args.num_sentences]
    targets = SYNTHETIC_TARGETS[: args.num_targets]

    print("\n=== LM-Guided Insertion ===")
    ok = 0
    total = 0
    for x in sentences:
        for t in targets:
            total += 1
            adv, queries, ppls = lm_guided_insertion(x, t, gpt2, nmt, cfg)
            if adv:
                ok += 1
                ppl = ppls[-1] if ppls else gpt2.perplexity(adv)
                print("[OK]", "queries=", queries, "PPL=%.1f" % ppl)
                print("  x:", x[:70])
                print("  target:", repr(t))
                print("  adv:", adv[:100], "...")
            else:
                print("[--] FAIL queries=", queries, "| x:", x[:40], "| target:", repr(t))

    print("\nLM-Guided hits: %d/%d (%.1f%%)" % (ok, total, 100.0 * ok / total))

    if args.baselines:
        pool = ["financial", "energy", "context", "reference", "note", "item", "section", "data"]
        print("\n=== Baseline: random insertion (6 trials) ===")
        ok_r = 0
        for x in sentences[:3]:
            for t in targets[:2]:
                adv, q = baseline_random(x, t, nmt, cfg, pool)
                if adv:
                    ok_r += 1
        print("Random hits:", ok_r, "/6")

        print("\n=== Baseline: fixed-end ===")
        omegas = collect_obfuscator_candidates(words_from_text(sentences[0]), gpt2, 15)
        adv_f, qf = baseline_fixed_end(sentences[0], targets[0], nmt, gpt2, cfg, omegas)
        print("fixed-end:", "SUCCESS" if adv_f else "FAIL", "queries=", qf)

    print("\nDone.")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["local", "mock", "hf"], default="local")
    # Only used in --backend hf mode.
    p.add_argument("--gpt2-model", default="distilgpt2")
    p.add_argument("--marian-model", default="Helsinki-NLP/opus-mt-en-de")
    p.add_argument("--device", default=None)
    p.add_argument("--ppl-threshold", type=float, default=85.0)
    p.add_argument("--max-queries", type=int, default=30)
    p.add_argument("--top-k", type=int, default=25)
    p.add_argument("--num-sentences", type=int, default=4)
    p.add_argument("--num-targets", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--baselines", action="store_true")
    p.add_argument("--local-only", action="store_true", help="Load models from local cache only (no network).")
    p.add_argument("--cache-dir", default=None, help="Optional Hugging Face cache dir.")
    args = p.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
