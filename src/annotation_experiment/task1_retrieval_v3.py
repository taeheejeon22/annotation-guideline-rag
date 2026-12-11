"""Frozen chatbot-based retrieval for the Task 1 RAG conditions (v3).

Uses the guideline chatbot code in RAG/ at level L1: it only returns
guideline clause text and runs no LLM. That chatbot answers one question at a time, and
its strong path is the template-A query ('{어절}'의 형태 분석 규칙). The flow for each
query is: Kiwi analyzes the quoted eojeol, the morph route maps the resulting tag
directly to its clause, and the chatbot attaches the subclauses.

One frozen item is one whole sentence, so this module adds the sentence-level layer:

    eojeol ──template A──▶ chatbot.ask ──▶ blocks (first = routed clause)
    all eojeols ──select_sections──▶ ranked clauses ──format_evidence──▶ one evidence block

This module holds only deterministic, model-free logic. The chatbot is loaded
lazily by load_chatbot, so tests and the inference engine never import RAG code.
Gold annotations are never an input: queries are built from gold-free eojeols only.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

from annotation_experiment.task1_data_v3 import DATA_DIR
from annotation_experiment.task1_morphology_v2 import read_jsonl

ROOT = Path(__file__).resolve().parents[2]
RAG_DIR = ROOT / "RAG"

# --- Frozen retrieval protocol ----------------------------------------------
# Every key is hashed into RETRIEVAL_SHA256. Changing any value means a new
# condition: give it a new RETRIEVAL_CONFIG_ID and rebuild the evidence.
#
#   edition "old_norm"   (구) 2019 형태 지침의 줄바꿈 정규화 판. 챗봇의 직통표가 이
#                        판본의 조항 번호로 만들어져 있어 직통이 켜지는 유일한 판이다.
#   query_template       템플릿 A. 형태 과업에서는 어절만으로 품사가 정해지므로 A가 전제를 걸지 않는다.
#   emb_backend "tfidf"  어절마다 첫 블록은 거의 늘 직통이라 검색기는 꼬리만 정한다.
#                        tfidf는 결정적이고 서비스가 필요 없다. 예비 측정에서 표지가 든 질의에
#                        bge-m3보다 tfidf가 나았다.
#   blocks_per_eojeol    어절마다 챗봇이 낸 지침 블록 중 앞 몇 개를 후보로 쓸지.
#                        1이면 직통 조항만 쓴다(예비 측정: 템플릿 A의 1번 블록 정답률 99.3%).
#   include_urimal       우리말샘 블록(사전 사실, 규정 아님)을 넣을지. 어절마다 200자 이상이라
#                        문장 단위 예산 2,400자를 혼자 다 쓴다. 기본은 끈다.
#   example_notation     지침 예시의 "먹/VV+었/EP" 표기를 출력 형식 "먹/VV 었/EP"로 바꾼다.
#                        예비 실행에서 vanilla_rag 응답 23/30이 "+" 표기를 따라 써서 형식이
#                        깨졌다. 규정 내용은 그대로다.
#   max_*                문항당·조항당 상한. RAFT·SFT + RAG에 쓴 v4 증거는 상한만 올린 판이다
#                        (scripts/build_task1_evidence_sft.py).
RETRIEVAL: dict[str, Any] = {
    "task": "MP",
    "level": "L1",
    "chatbot_bundle": "2026-10-07",
    "edition": "old_norm",
    "emb_backend": "tfidf",
    "k": 5,
    "query_template": "'{eojeol}'의 형태 분석 규칙",
    "blocks_per_eojeol": 1,
    "include_urimal": False,
    "section_order": "morph_rank,count,first_seen",
    "example_notation": "space",
    # 직통의 품사 판정이 Kiwi에 달려 있으므로 판 번호도 동결 대상이다.
    "kiwipiepy_version": "0.23.2",
    "evidence_header": "# 참고 지침",
    "max_chars_per_clause": 700,
    "max_evidence_chars": 2400,
}
RETRIEVAL_CONFIG_ID = "rag-v3b-chatbot1007-L1-oldnorm-eojeolA-tfidf-b1-spacenote"
RETRIEVAL_SHA256 = hashlib.sha256(
    json.dumps(RETRIEVAL, sort_keys=True, ensure_ascii=False).encode("utf-8")
).hexdigest()

# The chatbot code and tables it reads for MP. Their hash (bundle_sha256) goes into
# every evidence record, so a silently edited RAG file cannot reuse an old config ID.
BUNDLE_FILES = (
    "chatbot.py", "retriever.py", "tag_route.py", "morph_route.py", "example_route.py",
    "urimal_lookup.py",
    "mp2019_guideline_chunks_enriched_norm.jsonl", "mp2019_tag_routes.json",
    "mp2019_example_routes.json", "mp2019_tagset.json",
)
CHUNK_FILE = RAG_DIR / "mp2019_guideline_chunks_enriched_norm.jsonl"
EVIDENCE_DIR = DATA_DIR / "evidence"

# Lower is harder, so it comes first. This copies morph_route.RANK: the morph router
# already ranks the tags of one eojeol this way. Here the same ranking orders the
# clauses of the whole sentence. Sections that are not reached through a tag route
# (example route, search tail) get UNROUTED_RANK.
MORPH_RANK = {"NNB": 0, "XSV": 0, "XSA": 0, "XSN": 0, "XPN": 0, "XR": 0,
              "EP": 1, "EF": 1, "EC": 1, "ETM": 1, "ETN": 1,
              "JKS": 2, "JKC": 2, "JKG": 2, "JKO": 2, "JKB": 2, "JKV": 2, "JKQ": 2,
              "JX": 2, "JC": 2,
              "VX": 1, "VCP": 1, "VCN": 1, "MAJ": 3, "MAG": 3, "MM": 3,
              "NP": 3, "NR": 3, "SN": 4, "SL": 4, "SH": 4, "NNP": 4, "NNG": 5, "VV": 5,
              "VA": 5}
DEFAULT_TAG_RANK = 6
UNROUTED_RANK = 7


def evidence_path(retrieval_config_id: str = RETRIEVAL_CONFIG_ID) -> Path:
    """Path of the frozen per-item test evidence file for one retrieval config."""
    return EVIDENCE_DIR / f"{retrieval_config_id}.jsonl"


def manifest_path(retrieval_config_id: str = RETRIEVAL_CONFIG_ID) -> Path:
    """Path of the deterministic manifest that describes one frozen evidence file."""
    return EVIDENCE_DIR / f"{retrieval_config_id}.manifest.json"


def build_log_path(retrieval_config_id: str = RETRIEVAL_CONFIG_ID) -> Path:
    """Path of the append-only log of every evidence build, with UTC timings."""
    return EVIDENCE_DIR / f"{retrieval_config_id}.build_log.jsonl"


def corpus_version(chunk_file: Path = CHUNK_FILE) -> str:
    """Identify the guideline chunk file by content."""
    digest = hashlib.sha256(chunk_file.read_bytes()).hexdigest()[:8]
    return f"nikl-mp2019-norm-{digest}"


def bundle_sha256(rag_dir: Path = RAG_DIR) -> str:
    """Hash the chatbot code and tables that determine the MP evidence."""
    digest = hashlib.sha256()
    # 파일 이름과 내용을 순서대로 넣어 파일 교체·이름 변경을 모두 잡는다.
    for name in BUNDLE_FILES:
        digest.update(name.encode("utf-8") + b"\0")
        digest.update((rag_dir / name).read_bytes())
    return digest.hexdigest()


def make_eojeol_query(eojeol: str) -> str:
    """Fill template A for one gold-free eojeol."""
    if not isinstance(eojeol, str) or not eojeol.strip():
        raise ValueError("eojeol must be a nonempty string")
    return str(RETRIEVAL["query_template"]).format(eojeol=eojeol)


def section_ranks(tag_routes: dict[str, dict[str, Any]]) -> dict[str, int]:
    """Map each routed section to the hardest (lowest) rank of the tags pointing at it."""
    ranks: dict[str, int] = {}
    # 한 조항을 여러 표지가 가리키면(VCP/VCN -> 3.2.4) 가장 어려운 쪽 순위를 쓴다.
    for tag, route in tag_routes.items():
        rank = MORPH_RANK.get(tag, DEFAULT_TAG_RANK)
        section = str(route["section"])
        ranks[section] = min(rank, ranks.get(section, rank))
    return ranks


def is_guideline_block(block: dict[str, Any]) -> bool:
    """True for guideline clauses; False for urimal/argstruct lookup blocks."""
    return "source" not in block


def select_sections(per_eojeol_blocks: list[list[dict[str, Any]]],
                    ranks: dict[str, int],
                    blocks_per_eojeol: int) -> list[dict[str, Any]]:
    """Merge the chatbot blocks of all eojeols into one ranked, deduplicated list.

    Each eojeol contributes its first blocks_per_eojeol guideline blocks. A section
    is ranked by (morph rank, -number of eojeols that asked for it, first position).
    That puts endings, particles and affixes before generic noun and verb clauses,
    and ties go to the clause the sentence needs most often.
    """
    first_seen: dict[str, int] = {}
    counts: dict[str, int] = {}
    chosen: dict[str, dict[str, Any]] = {}
    order = 0
    # 어절 순서대로 앞 블록을 모은다. 같은 조항은 처음 나온 본문을 쓴다.
    for blocks in per_eojeol_blocks:
        guideline = [block for block in blocks if is_guideline_block(block)]
        for block in guideline[:blocks_per_eojeol]:
            section = str(block["section_no"])
            counts[section] = counts.get(section, 0) + 1
            if section not in chosen:
                chosen[section] = block
                first_seen[section] = order
                order += 1
    ranked = sorted(chosen, key=lambda sec: (ranks.get(sec, UNROUTED_RANK),
                                             -counts[sec], first_seen[sec]))
    return [{**chosen[sec], "rank": ranks.get(sec, UNROUTED_RANK), "count": counts[sec]}
            for sec in ranked]


# 표지 바로 뒤의 "+" 만 바꾼다. "+/SW"(형태가 '+' 인 기호)는 앞이 표지가 아니라 그대로 남는다.
PLUS_AFTER_TAG = re.compile(r"(/[A-Z]{2,3})\s*\+\s*")


def to_output_notation(text: str) -> str:
    """Rewrite guideline example notation "먹/VV+었/EP" as the output format "먹/VV 었/EP"."""
    if RETRIEVAL["example_notation"] != "space":
        return text
    return PLUS_AFTER_TAG.sub(r"\1 ", text)


def _clause_block(block: dict[str, Any]) -> str:
    """Render one clause, truncated to the per-clause budget with a visible cut mark."""
    text = to_output_notation(str(block["text"]).strip())
    limit = int(RETRIEVAL["max_chars_per_clause"])
    if len(text) > limit:
        text = text[:limit].rstrip() + " …"
    return f"[{block['section_no']}] {block['title']}\n{text}"


def format_evidence(blocks: list[dict[str, Any]],
                    lookup_blocks: list[dict[str, Any]] | None = None) -> tuple[str, list[dict[str, Any]]]:
    """Render ranked clauses into one evidence string under max_evidence_chars.

    Rank order is kept rather than re-sorted by section number. The order
    is already deterministic and puts the hardest clause first. Clauses that do not
    fit are skipped, so a later short clause can still enter. Returns the text and
    the blocks actually used.
    """
    if not blocks:
        raise ValueError("A RAG item must carry at least one guideline clause")
    header = str(RETRIEVAL["evidence_header"])
    budget = int(RETRIEVAL["max_evidence_chars"])
    rendered: list[str] = []
    used_blocks: list[dict[str, Any]] = []
    used = len(header) + 1
    # 사전 조회 블록(켜져 있을 때)은 지침 조항 앞에 둔다. 챗봇이 그렇게 싣는다.
    candidates = [(block, str(block["text"]).strip()) for block in (lookup_blocks or [])]
    candidates += [(block, _clause_block(block)) for block in blocks]
    # 예산에 들어가는 블록만 순서대로 싣는다. 넘치는 블록은 건너뛰고 다음을 본다.
    for block, text in candidates:
        cost = len(text) + (2 if rendered else 0)
        if used + cost > budget:
            continue
        rendered.append(text)
        used_blocks.append(block)
        used += cost
    if not any(is_guideline_block(block) for block in used_blocks):
        raise ValueError("max_evidence_chars is too small to hold a single clause")
    return header + "\n" + "\n\n".join(rendered), used_blocks


def evidence_sha256(evidence_text: str) -> str:
    """Hash the exact evidence string that goes into one item's prompt."""
    return hashlib.sha256(evidence_text.encode("utf-8")).hexdigest()


def load_chatbot():
    """Load the L1 MP chatbot from RAG/ and refuse a silently degraded one.

    The chatbot swallows missing kiwipiepy or route tables and keeps running. If that
    happened here, the morph route would go quiet and we would freeze search-only
    evidence under this config ID.
    """
    import kiwipiepy

    expected = str(RETRIEVAL["kiwipiepy_version"])
    if kiwipiepy.__version__ != expected:
        raise RuntimeError(f"kiwipiepy {kiwipiepy.__version__} found, frozen config requires {expected}")
    if str(RAG_DIR) not in sys.path:
        sys.path.insert(0, str(RAG_DIR))
    from chatbot import GuideChatbot

    bot = GuideChatbot.load(task=str(RETRIEVAL["task"]), level=str(RETRIEVAL["level"]),
                            edition=str(RETRIEVAL["edition"]),
                            emb_backend=str(RETRIEVAL["emb_backend"]), k=int(RETRIEVAL["k"]))
    # 직통 세 가지가 모두 붙었는지 확인한다. 하나라도 없으면 다른 실험이 된다.
    missing = [name for name in ("router", "morph_router", "example_router")
               if getattr(bot, name) is None]
    if missing:
        raise RuntimeError(f"chatbot routes failed to load: {missing}")
    if RETRIEVAL["include_urimal"] and bot.urimal is None:
        raise RuntimeError("include_urimal is set but urimal_index.db did not load")
    return bot


def build_record(bot, item_id: str, eojeols: list[str], ranks: dict[str, int],
                 bundle: str) -> dict[str, Any]:
    """Ask the chatbot once per eojeol and freeze one sentence-level evidence record."""
    if not eojeols:
        raise ValueError(f"{item_id}: no eojeols")
    per_eojeol = []
    lookups: list[dict[str, Any]] = []
    # 어절마다 템플릿 A 질의 하나. 챗봇 출력의 경로와 블록 목록을 감사용으로 남긴다.
    for eojeol in eojeols:
        out = bot.ask(make_eojeol_query(eojeol))
        per_eojeol.append({"eojeol": eojeol, "route": out["route"],
                           "route_morph": out["route_morph"], "blocks": out["blocks"]})
        lookups += [block for block in out["blocks"]
                    if str(block.get("source", "")).startswith("urimal-")]
    selected = select_sections([entry["blocks"] for entry in per_eojeol], ranks,
                               int(RETRIEVAL["blocks_per_eojeol"]))
    evidence_text, used = format_evidence(
        selected, lookups if RETRIEVAL["include_urimal"] else None)
    return {
        "item_id": item_id,
        "retrieval_config_id": RETRIEVAL_CONFIG_ID,
        "retrieval_sha256": RETRIEVAL_SHA256,
        "bundle_sha256": bundle,
        "evidence_text": evidence_text,
        "evidence_sha256": evidence_sha256(evidence_text),
        "evidence_chars": len(evidence_text),
        # engine.retrieval_fields 는 hits[].section_no 를 읽는다.
        "hits": [{"section_no": block["section_no"], "title": block["title"],
                  "rank": block.get("rank"), "count": block.get("count"),
                  "source": block.get("source", "guideline")} for block in used],
        "candidates": [{"section_no": block["section_no"], "rank": block["rank"],
                        "count": block["count"]} for block in selected],
        "eojeol_routes": [{"eojeol": entry["eojeol"], "route": entry["route"],
                           "route_morph": entry["route_morph"],
                           "sections": [str(block["section_no"]) for block in entry["blocks"]]}
                          for entry in per_eojeol],
    }


def load_evidence(item_ids: set[str], path: Path | None = None,
                  check_bundle: bool = True) -> dict[str, dict[str, Any]]:
    """Load frozen v3 evidence covering exactly item_ids under the current settings.

    With check_bundle, the RAG/ code and tables on disk must still hash to the value
    recorded at build time; otherwise the provenance of the evidence is unknown.
    """
    path = path or evidence_path()
    if not path.exists():
        raise FileNotFoundError(f"No frozen evidence for {RETRIEVAL_CONFIG_ID}: {path}. "
                                "Run scripts/build_task1_evidence_v3.py first.")
    rows = read_jsonl(path)
    by_id = {row["item_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError(f"Duplicate evidence records: {path}")
    missing, extra = item_ids - set(by_id), set(by_id) - item_ids
    if missing or extra:
        raise ValueError(f"Evidence does not cover the item set: {len(missing)} missing, "
                         f"{len(extra)} unexpected. {path}")
    stale = [row["item_id"] for row in rows if row.get("retrieval_sha256") != RETRIEVAL_SHA256]
    if stale:
        raise ValueError(f"{len(stale)} records were built under other settings. {path}")
    if check_bundle:
        bundles = {row.get("bundle_sha256") for row in rows}
        if bundles != {bundle_sha256()}:
            raise ValueError(f"RAG/ bundle changed since the evidence was built: {bundles}. {path}")
    return by_id
