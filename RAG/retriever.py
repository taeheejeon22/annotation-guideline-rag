#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
지침 챗봇용 하이브리드 검색기.

설계 요지
  · 과업(task)별로 컬렉션을 분리한다. 형태 분석 질의에 의미역 조항이 섞이는 것을 막는다.
  · 코드는 하나다. 과업이 늘어도 청크 파일만 추가한다 (실험 통제상 중요).
  · dense(임베딩) + sparse(BM25, Kiwi 형태소 토큰) 를 RRF로 융합한다.
  · 임베딩 백엔드는 교체 가능하다: ollama / sentence-transformers / tfidf(오프라인 대체)

사용
    from retriever import Retriever
    r = Retriever.load("MP", backend="ollama", model="bge-m3")
    for hit in r.search("보조용언은 어떻게 구별하나", k=5):
        print(hit["id"], hit["score"], hit["title"])

CLI
    python retriever.py --task MP --backend tfidf --query "이다는 어떤 품사인가"
"""
from __future__ import annotations

import json, math, os, re, argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

HERE = Path(__file__).parent


def data_dir() -> Path:
    """청크 파일이 있는 디렉터리.

    평평한 작업 폴더(스크립트 옆에 청크가 있는 개발 환경)와 패키지 배포 구조
    (src/guideline_chatbot/ 아래 코드, data/chunks/ 아래 데이터) 양쪽에서 돌아가게 한다.
    GUIDELINE_CHATBOT_DATA 환경변수가 있으면 그것이 우선한다.
    """
    env = os.environ.get("GUIDELINE_CHATBOT_DATA")
    if env:
        return Path(env)
    probe = "mp_guideline_chunks_enriched.jsonl"
    for cand in (HERE, HERE.parent / "data" / "chunks",
                 HERE.parent.parent / "data" / "chunks",
                 HERE.parent.parent.parent / "data" / "chunks"):
        if (cand / probe).exists():
            return cand
    return HERE


# 판본별 과업 레지스트리 — 청크 파일을 추가하면 그대로 늘어난다.
#   2025  2025년 결과보고서 붙임 지침
#   old   (구) 최종보고서 지침. 형태 2019, 구문·의미역 2021 — 층위마다 사업 연도가 다르다.
# 판본을 나눈 이유는 SFT 모델이 학습한 지침과 챗봇이 참조하는 지침을 맞추기 위해서다.
# 어긋나면 챗봇이 지침대로 안내할수록 모델을 정답에서 멀어지게 만든다.
EDITIONS = {
    "2025": {
        "MP":  {"name": "형태 분석", "chunks": "mp_guideline_chunks_enriched.jsonl"},
        "SR":  {"name": "의미역 분석", "chunks": "sr_guideline_chunks_enriched.jsonl"},
        "DP":  {"name": "구문 분석",  "chunks": "dp_guideline_chunks_enriched.jsonl"},
        "WSD": {"name": "어휘의미 분석", "chunks": "wsd_guideline_chunks.jsonl"},
        "ZA":  {"name": "무형 대용어 복원", "chunks": "za_guideline_chunks.jsonl"},
    },
    "old": {
        "MP":  {"name": "형태 분석(2019)", "chunks": "mp2019_guideline_chunks_enriched.jsonl"},
        "SR":  {"name": "의미역 분석(2021)", "chunks": "sr2021_guideline_chunks_enriched.jsonl"},
        "DP":  {"name": "구문 분석(2021)",  "chunks": "dp2021_guideline_chunks_enriched.jsonl"},
    },
    # 본문의 PDF 레이아웃 줄바꿈만 붙인 판본(normalize_text.py). 조항 번호·제목·쪽수가
    # old 와 같으므로 정답지를 그대로 쓴다. old 와 나란히 재서 교체 여부를 정한다.
    "old_norm": {
        "MP":  {"name": "형태 분석(2019, 정규화)",
                "chunks": "mp2019_guideline_chunks_enriched_norm.jsonl"},
        "SR":  {"name": "의미역 분석(2021, 정규화)",
                "chunks": "sr2021_guideline_chunks_enriched_norm.jsonl"},
        "DP":  {"name": "구문 분석(2021, 정규화)",
                "chunks": "dp2021_guideline_chunks_enriched_norm.jsonl"},
    },
}
COLLECTIONS = EDITIONS["2025"]          # 기본 판본. 예전 호출부와의 호환을 위해 남긴다.

# ---------------------------------------------------------------- 토큰화

_kiwi = None

def kiwi_tokens(text: str) -> list[str]:
    """Kiwi 형태소 + 원형 어절 + 태그 문자열. BM25용."""
    global _kiwi
    toks: list[str] = []
    try:
        if _kiwi is None:
            from kiwipiepy import Kiwi
            _kiwi = Kiwi()
        toks += [t.form for t in _kiwi.tokenize(text) if len(t.form) > 1 or t.tag.startswith(("N", "V", "S"))]
    except Exception:
        pass
    toks += re.findall(r"[가-힣A-Za-z0-9]{2,}", text)          # 원형 어절
    toks += re.findall(r"\b[A-Z]{2,4}\b", text)                 # 품사 태그 (NNG, JKO …)
    return [t.lower() for t in toks]

# ---------------------------------------------------------------- 임베딩 백엔드

class Embedder:
    """백엔드 공통 인터페이스. encode(list[str]) -> list[list[float]]"""
    dim = 0
    def encode(self, texts: list[str], is_query: bool = False): raise NotImplementedError

class OllamaEmbedder(Embedder):
    """로컬 Ollama. 권장 모델: bge-m3 (다국어·한국어 강함)."""
    def __init__(self, model="bge-m3", host=None, num_ctx=8192):
        import urllib.request
        self.model = model
        # **문맥 길이를 질의마다 올려 보낸다.** bge-m3 는 8192 를 받는데 Ollama 가
        # 기본 4096 으로 올려 두는 일이 있다(ollama ps 의 CONTEXT 열). 그러면 긴 청크가
        # 500 {"error":"the input length exceeds the context length"} 으로 거부된다.
        # 실측: 형태 3.6.1.2(4,249자)에서 84/132 번째에 터졌다.
        self.num_ctx = int(os.environ.get("OLLAMA_NUM_CTX", num_ctx))
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self._req = urllib.request
    def _one(self, text: str, where: str, tries: int = 3, depth: int = 0):
        """한 건을 보낸다. **오류 본문을 반드시 읽는다.**

        예전에는 urlopen 이 던지는 HTTPError 를 그대로 올려서 'HTTP Error 500:
        Internal Server Error' 만 보였다. Ollama 는 500 과 함께 JSON 으로 이유를
        적어 주는데(모델 없음·메모리 부족·글이 너무 김) 그걸 버리고 있었으니
        고칠 수가 없었다. 함께 보인다.

        모델을 올리는 중이면 한두 번 500 이 나기도 하므로 잠깐 기다려 다시 보낸다.
        """
        import time
        import urllib.error
        body = json.dumps({"model": self.model, "prompt": text,
                           "options": {"num_ctx": self.num_ctx}}).encode()
        for i in range(tries):
            req = self._req.Request(f"{self.host}/api/embeddings", data=body,
                                    headers={"Content-Type": "application/json"})
            try:
                with self._req.urlopen(req, timeout=180) as r:
                    v = json.loads(r.read()).get("embedding")
                if not v:
                    raise RuntimeError("embedding 이 비어 있습니다")
                return v
            except urllib.error.HTTPError as e:
                msg = ""
                try:
                    msg = e.read().decode("utf-8", "replace")[:400]
                except Exception:
                    pass
                # 문맥 길이를 넘었으면 반으로 갈라 각각 임베딩하고 평균을 낸다.
                # 자르면 뒷부분을 잃는다. 평균은 긴 글을 다루는 보통의 방법이고
                # 결과가 고정된다. 어느 조항에서 그랬는지는 적어 둔다.
                if "context length" in msg and len(text) > 400 and depth < 3:
                    h = len(text) // 2
                    print(f"  (문맥 길이 초과 — {where} {len(text):,}자를 둘로 갈라 "
                          f"평균을 냅니다. num_ctx={self.num_ctx})")
                    a = self._one(text[:h], where + "a", tries, depth + 1)
                    b = self._one(text[h:], where + "b", tries, depth + 1)
                    v = [(x + y) / 2 for x, y in zip(a, b)]
                    n = sum(x * x for x in v) ** 0.5 or 1.0
                    return [x / n for x in v]
                if i == tries - 1:
                    raise RuntimeError(
                        f"Ollama 가 {e.code} 로 거부했습니다.\n"
                        f"   모델 {self.model} · 주소 {self.host}\n"
                        f"   보낸 글 {where} · {len(text):,}자\n"
                        f"   Ollama 응답: {msg or '(본문 없음)'}\n"
                        f"   num_ctx={self.num_ctx} 로 보냈습니다. 'ollama ps' 의 CONTEXT "
                        f"열이 그보다 작으면 OLLAMA_CONTEXT_LENGTH=8192 로 "
                        f"ollama serve 를 다시 띄우십시오.\n"
                        f"   앞 120자: {text[:120]!r}") from None
            except urllib.error.URLError as e:
                if i == tries - 1:
                    raise RuntimeError(
                        f"Ollama 에 닿지 못했습니다 ({self.host}) — {e.reason}.\n"
                        f"   'ollama serve' 가 떠 있는지 보십시오.") from None
            time.sleep(1.5 * (i + 1))

    def encode(self, texts, is_query=False):
        out = []
        n = len(texts)
        for i, t in enumerate(texts):
            out.append(self._one(t, f"{i + 1}/{n}"))
        return out

class STEmbedder(Embedder):
    """sentence-transformers. 후보: nlpai-lab/KURE-v1, BAAI/bge-m3, dragonkue/BGE-m3-ko"""
    def __init__(self, model="nlpai-lab/KURE-v1", device=None):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(model, device=device)
        self.dim = self.m.get_sentence_embedding_dimension()
    def encode(self, texts, is_query=False):
        return self.m.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

class TfidfEmbedder(Embedder):
    """오프라인 대체. 임베딩 모델을 받을 수 없는 환경에서 파이프라인을 검증할 때 쓴다.
    실제 운용에서는 ollama 또는 sentence-transformers 백엔드를 쓸 것."""
    def __init__(self, corpus: list[str]):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=1)
        self.v.fit(corpus)
        self.dim = len(self.v.vocabulary_)
    def encode(self, texts, is_query=False):
        import numpy as np
        M = self.v.transform(texts)
        M = M.multiply(1.0 / (np.sqrt(M.multiply(M).sum(axis=1)) + 1e-9))
        return M.toarray().tolist()

def make_embedder(backend: str, model: str | None, corpus: list[str]) -> Embedder:
    if backend == "ollama":
        return OllamaEmbedder(model or "bge-m3")
    if backend in ("st", "sentence-transformers"):
        return STEmbedder(model or "nlpai-lab/KURE-v1")
    if backend == "tfidf":
        return TfidfEmbedder(corpus)
    raise ValueError(f"unknown backend: {backend}")

# ---------------------------------------------------------------- 검색기

@dataclass
class Retriever:
    task: str
    chunks: list[dict]
    embedder: Embedder | None = None
    dense: list[list[float]] | None = None
    bm25: object | None = None
    bm25_corpus: list[list[str]] = field(default_factory=list)

    # ---- 색인 대상 텍스트: search_text가 있으면 그것을, 없으면 breadcrumb+본문
    @staticmethod
    def _index_text(c: dict, use_lead: bool = False) -> str:
        """use_lead는 기본 False다. 목록 조항에 요약문을 덧붙이는 시도는
        실측에서 MRR을 0.844 -> 0.804로 떨어뜨렸다(enrich_all.lead_sentence 참조).
        재현용으로만 True를 쓴다."""
        t = c.get("search_text") or (" > ".join(c.get("breadcrumb", [])) + "\n" + c["text"])
        lead = c.get("lead")
        if use_lead and lead and lead not in t:
            t = lead + "\n" + t
        return t

    @staticmethod
    def _drop_header_only(chunks: list[dict], min_chars: int) -> list[dict]:
        """본문이 거의 없으면서 하위 조항을 가진 '표제만 있는 조항'을 색인에서 뺀다.

        기본값은 0(끄기)이다. 색인에서 빼면 R@5 와 MRR 이 오히려 떨어졌다
        (실측 tfidf: R@5 0.827 -> 0.806, MRR 0.579 -> 0.562). 표제 조항이
        검색의 진입점 노릇을 하기 때문이다. 대신 챗봇이 표제를 받았을 때
        하위 조항을 함께 싣는다(chatbot._context 참조). 실험용으로만 켠다.
        (구) 지침은 계층이 깊어 이런 조항이 많다(2019 형태 분석: 145개 중 38개).
        '3.2.3 보조용언(VX)' 의 본문은 40자이고 규정은 3.2.3.1, 3.2.3.2 에 있다.
        이런 조항이 검색되면 챗봇에게 40자짜리 껍데기가 전달되어 답을 못 한다.
        내용이 짧아도 하위 조항이 없으면(말단 조항) 그대로 둔다 — 그 자체가 규정이다.
        """
        if min_chars <= 0:
            return chunks
        secs = {c["section_no"] for c in chunks}
        has_child = {s for s in secs if any(o != s and o.startswith(s + ".") for o in secs)}
        return [c for c in chunks
                if not (len(c["text"]) < min_chars and c["section_no"] in has_child)]

    @classmethod
    def load(cls, task="MP", backend="tfidf", model=None, base: Path | None = None,
             use_lead: bool = False, cache_dir: Path | str | None = None,
             edition: str = "2025", min_chars: int = 0):
        """cache_dir 을 주면 청크 임베딩을 거기에 저장하고 다음부터 재사용한다.

        캐시 열쇠는 (백엔드, 모델, 색인 텍스트 전체의 해시)다. 청크 파일이 한 글자라도
        바뀌면 자동으로 다시 계산되므로, 낡은 임베딩을 모르고 쓰는 일은 없다.
        서버로 띄울 때 기동 시간이 몇 분에서 1초 미만으로 줄어든다.
        """
        base = base or data_dir()
        coll = EDITIONS.get(edition)
        if coll is None:
            raise KeyError(f"등록되지 않은 판본: {edition} (가능: {', '.join(EDITIONS)})")
        meta = coll.get(task)
        if not meta:
            raise KeyError(f"{edition} 판본에 없는 과업: {task} (가능: {', '.join(coll)})")
        path = base / meta["chunks"]
        if not path.exists():
            raise FileNotFoundError(f"{task}({meta['name']}) 청크 파일이 없습니다: {path}")
        chunks = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        chunks = cls._drop_header_only(chunks, min_chars)
        texts = [cls._index_text(c, use_lead) for c in chunks]

        r = cls(task=task, chunks=chunks)
        r.embedder = make_embedder(backend, model, texts)
        r.dense = None
        cache_path = None
        # tfidf 는 캐시하지 않는다. 비용이 encode 가 아니라 어휘 사전 학습에 있어서
        # 캐시가 시간을 줄이지 못하는데 파일만 수십 MB 로 커진다(차원 = 어휘 수).
        if cache_dir and backend != "tfidf":
            import hashlib
            sig = hashlib.sha256(("\x00".join([edition, backend, model or "", str(min_chars), *texts])).encode()).hexdigest()[:16]
            cache_path = Path(cache_dir) / f"{task}_{edition}_{backend}_{sig}.npy"
            if cache_path.exists():
                try:
                    import numpy as np
                    r.dense = np.load(cache_path).tolist()
                except Exception:
                    r.dense = None
        if r.dense is None:
            r.dense = r.embedder.encode(texts)
            if cache_path is not None:
                try:
                    import numpy as np
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(cache_path, np.asarray(r.dense, dtype="float32"))
                except Exception:
                    pass          # 캐시는 있으면 좋은 것일 뿐, 실패해도 진행한다
        try:
            from rank_bm25 import BM25Okapi
            r.bm25_corpus = [kiwi_tokens(t) for t in texts]
            r.bm25 = BM25Okapi(r.bm25_corpus)
        except Exception:
            r.bm25 = None
        return r

    # ---- 개별 랭킹
    def _dense_rank(self, q: str) -> list[int]:
        qv = self.embedder.encode([q], is_query=True)[0]
        sims = [sum(a * b for a, b in zip(qv, d)) for d in self.dense]
        return sorted(range(len(sims)), key=lambda i: -sims[i])

    def _sparse_rank(self, q: str) -> list[int] | None:
        if self.bm25 is None:
            return None
        s = self.bm25.get_scores(kiwi_tokens(q))
        return sorted(range(len(s)), key=lambda i: -s[i])

    # ---- RRF 융합
    def search(self, query: str, k: int = 5, mode: str = "hybrid", rrf_k: int = 60,
               tags: Iterable[str] | None = None, dense_query: str | None = None) -> list[dict]:
        """mode: hybrid | dense | sparse. tags를 주면 해당 품사 태그를 다루는 청크로 먼저 좁힌다.

        dense_query 를 주면 임베딩 검색에만 그 문자열을 쓴다. 어휘 검색은 원래 질의를 쓴다.
        주석 모델의 질의는 열에 여덟이 어절을 따옴표로 인용하는데("'질질'의 품사"), 그
        어절은 지침 본문에 없는 토큰이라 임베딩에서는 잡음이다. 반면 BM25 쪽에서는
        'm²'나 '비(非)은행'처럼 그 어절이 유일한 단서인 경우가 있어 남겨 둘 값어치가 있다.
        """
        ranks = []
        if mode in ("hybrid", "dense"):
            ranks.append(self._dense_rank(dense_query if dense_query is not None else query))
        if mode in ("hybrid", "sparse"):
            sr = self._sparse_rank(query)
            if sr: ranks.append(sr)
        if not ranks:
            raise RuntimeError("사용 가능한 랭커가 없습니다")

        fused = {}
        for r in ranks:
            for pos, idx in enumerate(r):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + pos + 1)

        if tags:
            want = set(tags)
            for idx in fused:
                if want & set(self.chunks[idx].get("primary_tags", [])):
                    fused[idx] *= 1.5           # 태그 일치 청크에 가산

        top = sorted(fused, key=lambda i: -fused[i])[:k]
        out = []
        for i in top:
            c = self.chunks[i]
            out.append({
                "id": c["id"], "section_no": c["section_no"], "title": c["title"],
                "breadcrumb": c["breadcrumb"], "score": round(fused[i], 6),
                "report_pages": c.get("report_pages"), "text": c["text"],
                "primary_tags": c.get("primary_tags", []),
            })
        return out

    # ---- 챗봇 프롬프트용 컨텍스트
    def context(self, query: str, k: int = 5, max_chars: int = 4000, **kw) -> str:
        parts, used = [], 0
        for h in self.search(query, k=k, **kw):
            block = (f"[{h['section_no']}] {' > '.join(h['breadcrumb'])}"
                     f" (보고서 p.{h['report_pages']})\n{h['text']}")
            if used + len(block) > max_chars:
                break
            parts.append(block); used += len(block)
        return "\n\n---\n\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="MP")
    ap.add_argument("--edition", default="2025", choices=list(EDITIONS))
    ap.add_argument("--backend", default="tfidf", choices=["tfidf", "ollama", "st", "sentence-transformers"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--mode", default="hybrid", choices=["hybrid", "dense", "sparse"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--query", required=True)
    ap.add_argument("--with-lead", action="store_true",
                    help="목록 조항 요약문을 색인에 포함 (실패한 시도의 재현용)")
    a = ap.parse_args()

    r = Retriever.load(a.task, backend=a.backend, model=a.model, use_lead=a.with_lead,
                       edition=a.edition)
    print(f"[{a.task}·{a.edition}] {EDITIONS[a.edition][a.task]['name']} · 청크 {len(r.chunks)}개 · "
          f"{a.backend} · {a.mode}{' · 요약문 포함' if a.with_lead else ''}\n")
    for i, h in enumerate(r.search(a.query, k=a.k, mode=a.mode), 1):
        print(f"{i}. [{h['section_no']}] {h['title']}  (score {h['score']:.4f})")
        print(f"   {' > '.join(h['breadcrumb'][:-1])}")
        print(f"   {h['text'][:150].replace(chr(10), ' ')}…\n")


if __name__ == "__main__":
    main()
