#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
지침 가이드 챗봇.

retriever.py 위에 얹는 얇은 층이다. 검색은 검색기가 하고, 챗봇은 찾아온 조항을
'이 사례에 어떻게 적용되는가'로 바꿔 준다.

개입 수준(level) — 실험의 독립변수로 쓴다.
    L1  조항 원문만 반환. LLM을 쓰지 않는다. 사실상 RAG 검색기.
    L2  조항 + 이 사례에 적용되는 원칙 설명. 구체적 분석값은 제시하지 않는다.  ← 권장
    L3  조항 + 구체적 분석 권고(형태소열·표지까지). 사실상 대리 주석.

L3는 챗봇이 대신 주석해 주는 것에 가까워, '챗봇 가이드의 효과'가 아니라
'강한 모델의 주석 능력'을 재게 된다. 조건으로 넣되 주 조건으로는 두지 말 것.

질의 두 가지 경로
    ask(text)                     사람이 자유롭게 묻는 경우
    consult(word, sentence, ...)  오케스트레이터가 만든 구조화 질의 (LLM-LLM)

    python chatbot.py --task MP --level L2 --backend ollama --model gemma4:12b \
        --ask "업로드(upload)하다의 하다는 분리하나요"
"""
from __future__ import annotations
import argparse, json, os, re, urllib.request
from dataclasses import dataclass

try:                                   # 패키지로 설치된 경우
    from .retriever import Retriever, COLLECTIONS, EDITIONS
except ImportError:                    # 평평한 작업 폴더에서 스크립트로 실행한 경우
    from retriever import Retriever, COLLECTIONS, EDITIONS

LEVELS = ("L1", "L2", "L3")

SYSTEM = """당신은 국립국어원 {task_name} 말뭉치 구축 지침의 해설자입니다.

규칙:
1. 아래에 제시된 지침 조항에 근거해서만 답합니다.
2. 답변 첫 줄에 근거 조항 번호를 [3.6.2.3] 형식으로 반드시 표시합니다.
   아래에 제시된 번호를 그대로 씁니다. 조항 안의 하위 항목을 가리킬 때도
   번호 뒤에 숫자를 덧붙이지 마십시오(3.2.4 의 (4)항은 [3.2.4] 입니다).
3. "지침에 규정되어 있지 않습니다"라고 답하기 전에, 제시된 조항의 하위 항목·
   예시·표를 끝까지 확인하십시오. 질문의 표현과 조항의 표현이 다를 수 있습니다
   (예: '지다' ↔ '-어지다', '하다' ↔ '-하-', '만들어지고' ↔ '동그래졌다').
   해당 규정이 정말 없을 때만 그렇게 답합니다.
4. 같은 내용을 다른 문장으로 반복하지 않습니다. 5문장 이내로 씁니다.
5. 추측하지 않습니다. 조항이 모호하면 어느 지점이 모호한지 밝힙니다.
{extra}"""

EXTRA = {
    "L2": "6. 구체적인 형태소열이나 표지 값을 직접 제시하지 마십시오. "
          "적용할 원칙과 판단 기준만 설명합니다.",
    "L3": "6. 근거 조항을 밝힌 뒤, 해당 어절의 구체적인 분석 결과를 "
          "'형태소/표지+형태소/표지' 형식으로 반드시 제시하십시오.",
}

USER_FREE = """[지침 조항]
{context}

[질문]
{question}"""

USER_CONSULT = """[지침 조항]
{context}

[검토 대상]
문장: {sentence}
어절: {word}
현재 분석: {current}
질의 사유: {reason}

이 어절을 지침에 따라 어떻게 처리해야 하는지 알려 주십시오."""


# ---------------------------------------------------------------- LLM 백엔드

class LLM:
    def __init__(self): self.meta = {}
    def chat(self, system: str, user: str) -> str: raise NotImplementedError

class OllamaLLM(LLM):
    """로컬 Ollama.

    think 는 기본 False 다. 이유가 둘이다.
      · 실측(gemma4:12b, RTX 5070): 추론을 켜면 짧은 질의도 13.0초/599토큰,
        끄면 1.5초/80토큰이다. 지침 3,000자를 얹으면 추론이 num_ctx(8192)를
        다 먹고 잘려서 content 가 빈 채로 돌아온다. 실제로 그 증상을 봤다.
      · 설계상 독립변수는 '지침 개입 수준'이지 '모델의 추론 능력'이 아니다.
        추론을 켜면 지침이 아니라 모델의 배경 문법지식으로 답하는 경로가 열린다.
    비교 조건으로 켜 볼 때만 think=True 를 쓴다.
    """
    def __init__(self, model="gemma4:12b", host=None, num_ctx=8192, temperature=0.0,
                 think=False):
        super().__init__()
        self.model = model
        self.think = think
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.opts = {"num_ctx": num_ctx, "temperature": temperature}
    def chat(self, system, user):
        body = json.dumps({"model": self.model, "stream": False, "options": self.opts,
                           "think": self.think,
                           "messages": [{"role": "system", "content": system},
                                        {"role": "user", "content": user}]}).encode()
        req = urllib.request.Request(f"{self.host}/api/chat", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            d = json.loads(r.read())
        msg = d.get("message", {}) or {}
        content = (msg.get("content") or "").strip()
        thinking = (msg.get("thinking") or "").strip()
        self.meta = {"done_reason": d.get("done_reason"),
                     "prompt_tokens": d.get("prompt_eval_count"),
                     "gen_tokens": d.get("eval_count"),
                     "seconds": round(d.get("total_duration", 0) / 1e9, 1),
                     "thinking_chars": len(thinking)}
        if not content:
            # 추론만 하다 잘린 경우를 조용히 넘기지 않는다. 실험 로그에 남아야 한다.
            self.meta["warning"] = (
                f"content 가 비었습니다 (done_reason={d.get('done_reason')}, "
                f"thinking {len(thinking)}자). num_ctx 를 늘리거나 think 를 끄십시오.")
        return content

class OpenAILLM(LLM):
    """OpenAI 호환 엔드포인트(vLLM, OpenAI API 등)."""
    def __init__(self, model, base_url=None, api_key=None, temperature=0.0):
        super().__init__()
        self.model, self.temperature = model, temperature
        self.base = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.key = api_key or os.environ.get("OPENAI_API_KEY", "")
    def chat(self, system, user):
        body = json.dumps({"model": self.model, "temperature": self.temperature,
                           "messages": [{"role": "system", "content": system},
                                        {"role": "user", "content": user}]}).encode()
        req = urllib.request.Request(f"{self.base}/chat/completions", data=body,
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"].strip()

class TemplateLLM(LLM):
    """LLM 없이 조항만 돌려준다. L1 전용이자 오프라인 점검용."""
    def chat(self, system, user):
        m = re.search(r"\[지침 조항\]\n(.*?)\n\n\[", user, re.S)
        return m.group(1).strip() if m else ""


def make_llm(backend, model, think=False):
    if backend == "ollama":   return OllamaLLM(model or "gemma4:12b", think=think)
    if backend == "openai":   return OpenAILLM(model or "gpt-5.6-terra")
    if backend == "template": return TemplateLLM()
    raise ValueError(f"unknown backend: {backend}")


# ---------------------------------------------------------------- 챗봇

@dataclass
class GuideChatbot:
    task: str
    retriever: Retriever
    llm: LLM
    level: str = "L2"
    edition: str = "2025"
    k: int = 5
    router: object = None          # TagRouter. 없으면 늘 검색기로 간다
    # 표지가 질의에 없을 때 쓰는 두 번째 직통. 따옴표 안 어절을 형태 분석해서 품사
    # 표지를 만들어 내고 그 조항으로 보낸다(형태 과업만). 실제 질의 81건에서
    # R@3 33.3% → 46.9% (tfidf). 검색 결과를 지우지 않고 앞에 끼운다.
    morph_router: object = None
    # 지침에 예시로 실린 어절 → 조항. 실제 질의 88개 어절 중 0개가 걸렸다 —
    # 시험대 A 는 100%가 되지만 그건 시험대가 예시 어절로 만들어졌기 때문이다.
    # 손해가 없어 켜 두지만 실전 몫은 거의 없다.
    example_router: object = None
    # L1 에서 answer 에 무엇을 담을지. harness 는 answer 와 evidence 를 모두 주석 모델
    # 프롬프트에 넣으므로(annotation_harness/chatbot.py:as_dict), 둘 다 조항 원문을
    # 담으면 같은 글이 두 번 들어간다. 실측: XSV+VV 질의에서 6,200자 중 절반이 중복.
    #   "index"  answer 는 조항 번호·제목만. 본문은 evidence 에만.  ← 기본
    #   "full"   예전처럼 answer 에도 본문을 담는다.
    l1_answer: str = "index"
    # 재순위화기. None 이면 검색 순서를 그대로 쓴다. 표지 직통 질의는 거치지 않는다.
    reranker: object = None
    cand: int = 20                 # 재순위화 후보 조항 수
    # num_ctx=8192 에 3천 자(약 2천 토큰)만 쓰고 있어 여유가 있다. 6천 자로 올린다.
    max_context: int = 6000
    # 의미역 논항 구조 조회표. 지침에는 서술어별 격틀이 없으므로(설명과 예시 네 개뿐)
    # 말뭉치에서 뽑은 표로 메운다. 질의에 서술어가 적혀 있을 때만 발동한다.
    # 떼어 놓고 잰 표지 정확도 79.7% — 논항이 주어졌을 때 표지를 맞히는 값이다.
    sr_lookup: object = None
    # 우리말샘 표제어 조회. (구) 형태 지침 1.3 이 "본분석은 <우리말샘>의 표제어를
    # 기준으로 한다" 이고 133조항 중 34개가 등재 여부를 요구한다(구문 3 · 의미역 4).
    # 지침은 규정만 적어 두었고 데이터는 없다 — 의미역 논항 구조 조회표와 같은 자리다.
    # 질의에 따옴표로 인용된 어절이 있을 때만 발동한다. 실제 질의 81건에서 64건(79%).
    urimal: object = None

    @classmethod
    def load(cls, task="MP", level="L2", llm_backend="template", llm_model=None,
             emb_backend="tfidf", emb_model=None, k=5, think=False, cache_dir=None,
             edition="2025", route=True, rerank_model=None, cand=20):
        if level not in LEVELS:
            raise ValueError(f"level은 {LEVELS} 중 하나여야 합니다")
        r = Retriever.load(task, backend=emb_backend, model=emb_model, cache_dir=cache_dir,
                           edition=edition)
        router = None
        morph_router = example_router = None
        if route and edition in ("old", "old_norm"):   # 직통표는 (구) 조항 번호 기준
            try:
                from tag_route import TagRouter
            except ImportError:
                from .tag_route import TagRouter
            router = TagRouter.load(task)
            try:
                try:
                    from morph_route import MorphRouter
                    from example_route import ExampleRouter
                except ImportError:
                    from .morph_route import MorphRouter
                    from .example_route import ExampleRouter
                morph_router = MorphRouter.load(task)
                example_router = ExampleRouter.load(task)
            except Exception as e:
                print(f"  (두 번째 직통표를 못 읽었습니다: {e})")
        srlk = None
        if task == "SR" and edition in ("old", "old_norm"):
            try:
                try:
                    from sr_lookup import SRLookup
                except ImportError:
                    from .sr_lookup import SRLookup
                srlk = SRLookup.load()
            except Exception as e:      # 표 파일이 없으면 조용히 지나간다
                print(f"  (의미역 조회표를 못 읽었습니다: {e})")
        urimal = None
        try:
            try:
                from urimal_lookup import UrimalLookup
            except ImportError:
                from .urimal_lookup import UrimalLookup
            # 형태 과업만 켠다. 지침이 사전을 부르는 몫이 크게 다르다 —
            #   형태 34조항 · 122회 (1.3 분석원칙이 "우리말샘의 표제어를 기준으로 한다")
            #   구문  3조항 ·   4회
            #   의미역 4조항 ·   4회
            # 의미역은 논항 구조 블록만으로 이미 예산을 다 쓰므로, 값어치가 가장 작은
            # 곳에 가장 큰 비용을 치르게 된다. 필요하면 이 조건만 풀면 된다.
            if task == "MP":
                urimal = UrimalLookup.load()   # 표가 없으면 None 을 돌려준다
        except Exception as e:
            print(f"  (우리말샘 조회표를 못 읽었습니다: {e})")
        reranker = None
        if rerank_model:
            try:
                from rerank import make_reranker
            except ImportError:
                from .rerank import make_reranker
            reranker = make_reranker("llm", rerank_model)
        return cls(task=task, retriever=r, router=router, sr_lookup=srlk, urimal=urimal,
                   morph_router=morph_router, example_router=example_router,
                   reranker=reranker, cand=cand,
                   llm=make_llm("template" if level == "L1" else llm_backend,
                                llm_model, think=think),
                   level=level, k=k, edition=edition)

    # ---- 내부
    def _route_context(self, query, secs=None):
        """표지가 박힌 질의를 검색 없이 조항으로 보낸다. 표지가 없으면 None.

        템플릿 query에서는 표지가 하네스가 채워 넣는 값이므로
        '닮은 조항'을 고를 이유가 없다. 조회로 끝난다.
        """
        if secs is None:
            if self.router is None:
                return None
            secs, kind = self.router.route(query, limit=self.k)
            # 한국어 범주 이름으로 맞춘 것은 검색을 지우지 않는다. 조항 제목·본문의
            # 일상어와 겹쳐 틀릴 수 있다 — _second_route 로 넘겨 앞에 끼운다.
            if kind == "name":
                return None
        if not secs:
            return None
        cap = int(self.max_context * 0.5)
        blocks, picked, used = [], [], 0
        for sec in secs:
            hs = [c for c in self.retriever.chunks if c["section_no"] == sec]
            if not hs:
                continue
            hs.sort(key=lambda c: c["id"])
            # 직통표가 가리키는 조항은 범주의 표제 조항이다. 규정은 거의 늘 하위에 있다.
            #   고유명사(NNP) 654자(정의) + 하위 9개 9,190자(인명·지명·회사명 …)
            # 그래서 길이를 보지 않고 항상 하위를 붙인다. 넘치면 cap 이 자른다.
            body = self._body(sec, hs, cap, always_children=True)
            head = (f"[{sec}] {' > '.join(hs[0]['breadcrumb'])} "
                    f"(보고서 p.{hs[0]['report_pages']})\n")
            if used + len(head) + len(body) > self.max_context:
                continue
            used += len(head) + len(body)
            picked.extend(hs)
            blocks.append({"section_no": sec, "title": hs[0]["title"],
                           "breadcrumb": hs[0]["breadcrumb"],
                           "report_pages": hs[0]["report_pages"],
                           "head": head, "text": body})
        if not blocks:
            return None
        return "\n\n---\n\n".join(b["head"] + b["text"] for b in blocks), picked, blocks

    # 표제만 있는 조항의 기준. (구) 지침은 계층이 깊어 상위 조항이 정의 한두 줄만 갖고
    # 규정은 하위에 있다. 표지 직통표가 가리키는 조항이 특히 그렇다.
    #   의존명사(NNB) 132자 · 일반명사(NNG) 126자 · 보조용언(VX) 40자 · 수사(NR) 31자
    # 120자로 잡아 두었더니 위 넷이 전부 기준을 넘겨 껍데기만 실렸다. 600자로 올린다.
    THIN = 600

    def _body(self, sec: str, hs: list[dict], cap: int, always_children=False) -> str:
        """조항 본문. 얇으면(또는 always_children 이면) 하위를 붙이고, cap 을 넘으면 자른다."""
        body = "\n".join(c["text"] for c in hs)
        if always_children or len(body) < self.THIN:
            kids = self._children_text(sec, cap - len(body))
            if kids:
                body += "\n" + kids
        if len(body) > cap:
            body = body[:cap - 8] + "\n…(이하 생략)"
        return body

    def _context(self, query, tags=None):
        """조항(section_no) 단위로 k를 채운다.

        긴 조항은 여러 청크로 쪼개져 있어서, 청크를 그대로 k개 뽑으면 한 조항이
        자리를 다 차지한다(실측: k=5 중 3자리가 3.2.4 한 조항이었다).
        그래서 넉넉히 검색한 뒤 조항별로 묶고, 서로 다른 조항 k개를 고른다.
        같은 조항의 청크들은 원문 순서로 이어 붙여 내용이 끊기지 않게 한다.

        다만 한 조항이 예산을 독식하면 다시 조항 1개로 돌아간다(실측: 3.2.4
        한 조항이 2,644자를 먹고 거기서 끊겼다). 그래서 조항당 상한을 두고,
        예산을 넘는 조항은 건너뛰되 뒤의 짧은 조항은 계속 채운다.
        """
        # 재순위화를 켜면 후보를 넓게 뽑는다. 검색기는 정답을 못 찾는 게 아니라 위로
        # 못 올린다 — 실제 질의 정답지 실측: 조항 5개 안 63%, 20개 안 87%.
        want = self.cand if self.reranker else self.k
        hits = self.retriever.search(query, k=want * 3, tags=tags)
        groups: dict[str, list[dict]] = {}
        for h in hits:                       # dict는 삽입 순서 = 검색 순위
            groups.setdefault(h["section_no"], []).append(h)

        order = list(groups)[:want]
        if self.reranker and len(order) > self.k:
            # 조항 대표 청크만 넘긴다. 실패하면 원래 순서를 그대로 쓰므로,
            # 재순위화가 망가져도 기존 성능 아래로는 내려가지 않는다.
            reps = [dict(groups[sec][0], text=self._body(sec, sorted(groups[sec],
                    key=lambda x: x["id"]), 400)) for sec in order]
            order = [h["section_no"] for h in self.reranker.rerank(query, reps, self.k)]

        cap = int(self.max_context * 0.5)    # 한 조항이 절반을 넘지 못하게
        blocks, picked, used = [], [], 0
        for sec in order[:self.k]:
            hs = groups[sec]
            hs = sorted(hs, key=lambda x: x["id"])
            body = self._body(sec, hs, cap)
            head = f"[{sec}] {' > '.join(hs[0]['breadcrumb'])} (보고서 p.{hs[0]['report_pages']})\n"
            if used + len(head) + len(body) > self.max_context:
                continue                     # break 가 아니다 — 짧은 뒤 조항을 살린다
            used += len(head) + len(body); picked.extend(hs)
            blocks.append({"section_no": sec, "title": hs[0]["title"],
                           "breadcrumb": hs[0]["breadcrumb"],
                           "report_pages": hs[0]["report_pages"],
                           "head": head, "text": body})
        return "\n\n---\n\n".join(b["head"] + b["text"] for b in blocks), picked, blocks

    def _children_text(self, sec: str, budget: int) -> str:
        """조항 sec 의 하위 조항 본문을 번호 순서대로 이어 붙인다."""
        kids = [c for c in self.retriever.chunks
                if c["section_no"].startswith(sec + ".") and c["text"].strip()]
        kids.sort(key=lambda c: ([int(x) if x.isdigit() else 0
                                  for x in c["section_no"].split(".")], c["id"]))
        out, used = [], 0
        for c in kids:
            block = f"  [{c['section_no']}] {c['title']}\n{c['text']}"
            if used + len(block) > max(budget, 0):
                break
            out.append(block); used += len(block)
        return "\n".join(out)

    def _budget(self, blocks):
        """앞에 끼운 조회 블록까지 넣어 예산을 다시 맞춘다.

        조회 블록(논항구조·우리말샘)은 ctx 에 그냥 덧붙이고 있었다. 그래서 의미역
        질의가 우리말샘 없이도 6,479자로 상한 6,000자를 넘었다. 문맥 길이가 학습 때의
        max_length 를 넘으면 성능이 떨어질 수 있으므로 넘겨 두면 안 된다.

        **조회 블록은 남기고 지침 조항을 뒤에서 덜어낸다.** 조회 블록은 짧고 그 질의에
        대해 가장 구체적인 사실이고, 지침 조항은 순위가 있어 뒤쪽이 덜 중요하다.
        """
        keep, used = [], 0
        for b in blocks:
            n = len(b.get("head", "")) + len(b["text"])
            if used + n > self.max_context and keep:
                continue
            used += n
            keep.append(b)
        ctx = "\n\n---\n\n".join(b.get("head", "") + b["text"] for b in keep)
        return ctx, keep

    def _join(self, blocks):
        """예산 안에서 블록을 이어 붙인다. 넘치는 블록은 버린다."""
        out, used = [], 0
        for b in blocks:
            n = len(b["head"]) + len(b["text"])
            if used + n > self.max_context:
                continue
            used += n
            out.append(b)
        return "\n\n---\n\n".join(b["head"] + b["text"] for b in out), out

    # 범주 이름이 곁말로 섞인 질의. 이름 직통을 걸면 검색이 이미 1위로 찾아 둔
    # 정답을 밀어낸다. 실측(E 템플릿 135건): 1위가 정답 73.3% → 84.4%,
    # 맞음 99.3% → 100.0%. '모문과 내포문의 주어가 다르고, 서술어가 동일한 경우는
    # 어떻게 처리하나요' 에서 '주어' 를 보고 주어 표지 조항을 1번에 끼운 것이
    # 18건이었다. 가리는 잣대는 두 조건의 곱이다.
    #   · 범주를 한 번 이하만 부름 (두 번 이상이면 '주어와 목적어의 구분' 꼴이다)
    #   · 따옴표로 인용한 어절이 없음 (있으면 그 어절이 질의의 주제다)
    # 이름 매칭을 아예 끄는 것이 아니다. 이 꼴에서만 검색에 맡긴다.
    _QUOTE = re.compile(r"['\u2018\u2019\"]")

    def _phenomenon(self, query):
        if self._QUOTE.search(query):
            return False
        try:
            return len(self.router.spans(query)) <= 1
        except Exception:
            return False

    def _second_route(self, query):
        """표지가 없을 때. 형태 분석으로 만든 표지 → 조항, 다음으로 예시 어절 → 조항."""
        # 표지 이름으로 맞춘 것이 먼저다. 그다음 예시 직통 — 어절이 지침에 글자 그대로
        # 실려 있으면 그게 정답이고 형태 분석으로 만든 표지보다 정확하다. 형태 직통은
        # 자리를 둘만 쓴다 — 셋을 쓰면 검색 결과를 밀어내 형태 A 가 61.2% → 51.0% 로
        # 떨어졌다.
        if self.router is not None:
            try:
                secs, kind = self.router.route(query, limit=3)
            except Exception:
                secs, kind = None, None
            if kind == "name" and secs and not self._phenomenon(query):
                return secs, "이름직통"
        for r, limit, nm in ((self.example_router, 3, "예시직통"),
                             (self.morph_router, 2, "형태직통")):
            if r is None:
                continue
            try:
                secs = r.sections(query, limit=limit)
            except Exception:
                secs = None
            if secs:
                return secs, nm
        return None, None

    def _trustworthy(self, query, nm):
        """검색 꼬리를 줄여도 되는 직통인가.

        · 예시직통  — 어절이 지침 예시 목록에 글자 그대로 있다. 가장 확실하다.
        · 이름직통  — 범주를 두 번 이상 부른 질의만. 한 번만 부른 것은 곁말일 수 있어
                      _phenomenon 에서 이미 걸러지지만, 남은 것도 꼬리를 넉넉히 둔다.
        형태직통은 뺀다 — Kiwi 로 만들어 낸 표지라 어절 분석이 틀리면 함께 틀린다.
        """
        if nm == "예시직통":
            return True
        if nm != "이름직통" or self.router is None:
            return False
        try:
            return len(self.router.spans(query)) >= 2
        except Exception:
            return False

    def _answer(self, user_tmpl, query, tags=None, **kw):
        routed = self._route_context(query)
        how = "표지직통" if routed else "검색"
        if routed is None:
            pre, nm = self._second_route(query)
            rc = self._route_context(query, secs=pre) if pre else None
            if rc:
                got = self._context(query, tags=tags)
                seen = {b["section_no"] for b in rc[2]}
                tail = [b for b in got[2] if b["section_no"] not in seen]
                # 직통이 믿을 만할 때는 검색 꼬리를 **하나만** 남긴다. 주석 모델에게
                # 다섯 덩어리를 주면 1번이 이미 정답인데도 고를 여지를 만든다.
                # 실측(1,276건): 분량 중앙 2,282자 → 1,402자, 맞음 100.0% 그대로.
                #   A 3,093→1,602 · M 3,260→1,758 · N 3,498→2,207자
                # 꼬리를 아예 떼면 1,198자까지 줄지만 1건을 잃는다
                # ('의존명사와 일반명사의 구분에 대한 지침' — 전용 구분 조항 3.1.1.4.1 을
                #  이름 직통은 모르고 검색이 찾아낸다). 그 1건을 지키려고 하나를 남긴다.
                if nm in ("이름직통", "예시직통") and self._trustworthy(query, nm):
                    tail = tail[:1]
                merged = rc[2] + tail
                ctx2, kept = self._join(merged[:self.k])
                picked = [c for b in kept for c in []] or (rc[1] + got[1])
                routed = (ctx2, picked, kept)
                how = f"{nm}+검색"
        ctx, hits, blocks = routed if routed else self._context(query, tags=tags)

        # 의미역 논항 구조 조회. 지침 조항과 성격이 다른 근거이므로 따로 싣는다.
        sr_block = None
        if self.sr_lookup is not None:
            try:
                a = self.sr_lookup.answer(query)
                if a and (a["exact"] or a["partial"] or a["all"] or
                          any(s["label"] for s in a["slots"])):
                    # 서버가 evidence 를 만들 때 쓰는 키를 모두 갖춰야 한다.
                    # source_id 를 지침과 달리 붙인다. 주석 모델이 '규정'과 '관찰'을
                    # 구분해야 하므로 guideline- 접두사를 쓰면 안 된다.
                    sr_block = {"section_no": a["predicate"], "report_pages": None,
                                "source": f"argstruct-{a['predicate']}",
                                "title": f"논항 구조 — 서술어 '{a['predicate']}'",
                                "text": self.sr_lookup.render(a), "score": None}
                    blocks = [sr_block] + list(blocks)
                    how = how + "+논항구조"
            except Exception as e:
                print(f"  (논항 구조 조회 실패: {e})")

        # 우리말샘 조회. 지침 조항과 성격이 다른 근거이므로 따로 싣는다.
        if self.urimal is not None:
            try:
                rows = self.urimal.answer(query)
                if rows:
                    txt = self.urimal.render(rows)
                    ub = {"section_no": "우리말샘", "report_pages": None,
                          "source": "urimal-" + rows[0]["word"],
                          "title": "우리말샘 표제어 조회",
                          "text": txt, "score": None}
                    blocks = [ub] + list(blocks)
                    how = how + "+우리말샘"
            except Exception as e:
                print(f"  (우리말샘 조회 실패: {e})")

        # 조회 블록까지 넣어 예산을 다시 맞춘다. 넘치면 지침 조항을 뒤에서 덜어낸다.
        ctx, blocks = self._budget(blocks)

        if self.level == "L1":
            if self.l1_answer == "index" and blocks:
                text = ("근거 조항은 다음과 같습니다. 본문은 evidence 에 있습니다.\n"
                        + "\n".join(f"[{b['section_no']}] {b['title']}" for b in blocks))
            else:
                text = ctx
        else:
            # 판본을 프롬프트에 박는다. "2025년"을 하드코딩해 두면 (구) 판본으로
            # 띄웠을 때 모델이 없는 조항을 떠올릴 여지가 생긴다.
            name = EDITIONS[self.edition][self.task]["name"]
            label = "2025년 " if self.edition == "2025" else ""
            sys = SYSTEM.format(task_name=label + name,
                                extra=EXTRA.get(self.level, ""))
            text = self.llm.chat(sys, user_tmpl.format(context=ctx, **kw))
        retrieved = [{"id": h["id"], "section_no": h["section_no"],
                      "title": h["title"], "pages": h["report_pages"]} for h in hits]
        # 보고서 쪽수 표기 "(보고서 p.[162])"는 조항 인용이 아니므로 제외한다
        cited = sorted(set(re.findall(r"(?<!p\.)\[(\d+(?:\.\d+)*)\]", text)))
        given = {h["section_no"] for h in hits}

        # 인용을 세 갈래로 나눈다. 섞으면 지표가 뭉개진다.
        #   exact     준 조항을 그대로 인용        — 정상
        #   extended  준 조항의 하위 번호를 만듦   — 내용은 맞고 번호만 틀린 경우가 많다
        #             (실측: 3.2.4 의 (4)항을 '3.2.4.4' 로 인용)
        #   fabricated 관계없는 번호              — 진짜 지어내기
        exact = [c for c in cited if c in given]
        extended = [c for c in cited if c not in given
                    and any(c.startswith(g + ".") for g in given)]
        fabricated = [c for c in cited if c not in exact and c not in extended]

        return {
            "task": self.task, "level": self.level, "edition": self.edition,
            "query": query, "answer": text, "route": how,
            "route_tags": self.router.find(query) if self.router else [],
            "route_morph": (self.morph_router.tags(query)
                            if self.morph_router else []),
            "cited": cited, "cited_exact": exact, "cited_extended": extended,
            "hallucinated": fabricated,
            "sections": sorted(given),
            "retrieved": retrieved,
            # 근거로 실제 실은 본문. L1 에서는 이것이 곧 산출물이라, 서버가 청크를
            # 다시 읽어 쓰면 하위 조항을 붙인 것이 사라진다(실제로 그랬다).
            "blocks": blocks,
            "context_chars": len(ctx),
            "llm": dict(getattr(self.llm, "meta", {}) or {}),
        }

    # ---- 사람이 자유롭게 묻는 경로
    def ask(self, question: str, tags=None) -> dict:
        return self._answer(USER_FREE, question, tags=tags, question=question)

    # ---- 오케스트레이터가 만든 구조화 질의 (LLM-LLM)
    def consult(self, word: str, sentence: str, current: str = "", reason: str = "",
                tags=None) -> dict:
        query = f"{word} {current} {reason}".strip()
        out = self._answer(USER_CONSULT, query, tags=tags,
                           sentence=sentence, word=word,
                           current=current or "(없음)", reason=reason or "(미상)")
        out["word"], out["sentence"], out["current"] = word, sentence, current
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="MP", choices=sorted(set().union(*EDITIONS.values())))
    ap.add_argument("--edition", default="2025", choices=list(EDITIONS),
                    help="2025 = 2025년 붙임 지침, old = (구) 보고서 2019·2021 지침")
    ap.add_argument("--level", default="L2", choices=list(LEVELS))
    ap.add_argument("--backend", default="template", choices=["template", "ollama", "openai"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--emb-backend", default="tfidf", choices=["tfidf", "ollama", "st"])
    ap.add_argument("--emb-model", default=None)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--think", action="store_true",
                    help="모델의 추론 모드를 켠다. 느리고, 지침 대신 배경지식으로 "
                         "답할 여지가 생긴다. 비교 조건으로만 쓸 것.")
    ap.add_argument("--json", action="store_true", help="결과를 JSON 한 줄로 출력")
    ap.add_argument("--ask")
    ap.add_argument("--word"); ap.add_argument("--sentence")
    ap.add_argument("--current", default=""); ap.add_argument("--reason", default="")
    a = ap.parse_args()

    bot = GuideChatbot.load(a.task, a.level, a.backend, a.model, a.emb_backend,
                            a.emb_model, a.k, think=a.think, edition=a.edition)
    out = bot.ask(a.ask) if a.ask else bot.consult(a.word, a.sentence, a.current, a.reason)

    if a.json:
        print(json.dumps(out, ensure_ascii=False)); return

    m = out.get("llm") or {}
    print(f"[{out['task']}·{out['edition']} · {out['level']}] 조항 {len(out['sections'])}개 / "
          f"청크 {len(out['retrieved'])}개 / 컨텍스트 {out['context_chars']}자"
          + (f" / {m['seconds']}초 · 생성 {m.get('gen_tokens')}토큰" if m.get("seconds") else ""))
    print("검색된 조항:", ", ".join(out["sections"]))
    if out["cited_exact"]:
        print("인용한 조항:", ", ".join(out["cited_exact"]))
    if out["cited_extended"]:
        print("~  하위 번호를 지어냄:", ", ".join(out["cited_extended"]),
              "(내용은 상위 조항에 있을 수 있음)")
    if out["hallucinated"]:
        print("!! 없는 조항을 인용:", ", ".join(out["hallucinated"]))
    if m.get("thinking_chars"):
        print(f"추론 {m['thinking_chars']}자")
    if m.get("warning"):
        print("!!", m["warning"])
    print("-" * 60)
    print(out["answer"][:1500] or "(빈 응답)")


if __name__ == "__main__":
    main()
