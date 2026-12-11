#!/usr/bin/env python3
"""Write the full prompts of every task and condition to prompts/task*.md, from the code that builds them.

The system prompt is the PROMPT of src/annotation_experiment/task*_prompt.py (task1_prompt for Task 1).
The user message is built by the same functions the runs use:
    Tasks 1-2, Vanilla / SFT / Vanilla+RAG / SFT+RAG / frontier   make_messages(eojeols, evidence)
    Tasks 1-2, RAFT / RAFT+RAG                                    esft_messages in scripts/train_evidence_sft.py
    Task 3, all conditions                                        task3_prompt.make_messages(eojeols, evidence)
The input is an invented sentence and the guideline block is a placeholder rendered in the real layout
(guideline_rag.render), so the files hold no corpus or guideline text.

    PYTHONPATH=src python prompts/export_prompts.py
"""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from annotation_experiment import task2_prompt, task3_prompt  # noqa: E402
from annotation_experiment import task1_prompt  # noqa: E402
from annotation_experiment.guideline_rag import render  # noqa: E402
from annotation_experiment.task1_engine_v2 import make_messages as task1_messages  # noqa: E402

EOJEOLS = ["민수가", "도서관에서", "책", "3권을", "읽었다."]
EVIDENCE = render([("조항 번호", "조항 제목", "조항 본문"), ("조항 번호", "조항 제목", "조항 본문")]) + "\n\n…"


def raft_builder(make_messages):
    """esft_messages of scripts/train_evidence_sft.py, bound to a task's make_messages (the script itself
    parses command-line arguments on import, so only the function and its header constant are taken)."""
    tree = ast.parse((ROOT / "scripts/train_evidence_sft.py").read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name == "esft_messages")
             or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "INPUT_HEADER" for t in n.targets))]
    assert len(nodes) == 2, "esft_messages or INPUT_HEADER not found"
    namespace = {"make_messages": make_messages, "__annotations__": {}}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "train_evidence_sft.py", "exec"), namespace)
    return namespace["esft_messages"]


def block(text: str) -> list[str]:
    return ["```", text, "```", ""]


def write(path: Path, title: str, prompt: str, sha: str, cases: list[tuple[str, str, str]], notes: list[str]) -> None:
    lines = [f"# {title}", "", "코드에서 생성한 파일이다(`prompts/export_prompts.py`). 입력 문장은 가상 예문이고, "
             "지침 자리는 실제 배치대로 그린 자리표시(`[조항 번호] 조항 제목` + 본문, 조항 사이 빈 줄)이다.", "",
             f"시스템 프롬프트 SHA-256(실행 기록의 `prompt_sha256`): `{sha}`", "",
             "## 시스템 메시지 (모든 조건 같음)", "", *block(prompt)]
    for heading, explain, user in cases:
        lines += [f"## 사용자 메시지: {heading}", "", explain, "", *block(user)]
    lines += ["## 비고", "", *[f"- {n}" for n in notes], ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", path.relative_to(ROOT))


def main() -> None:
    out = ROOT / "prompts"
    common = ["모델 답은 assistant 메시지로 생성한다(greedy). 점수는 문항의 첫 출력으로 매긴다. 과제 1·2의 SFT·RAFT 평가 스크립트는 형식 실패 때 오류 안내를 덧붙여 한 번 더 묻지만, 그 답은 점수에 쓰지 않는다.",
              "SFT 학습 입력은 Vanilla 사용자 메시지 + 정답 assistant 메시지다. 학습 토큰열은 추론 때의 프롬프트 토큰과 같다(`sft_tokenize.py`).",
              "RAFT 학습 입력은 RAFT 배치에 고정한 제시 조항을 넣은 것이다. 학습 문장의 80%는 자기 조항, 10%는 다른 문장의 조항, 10%는 조항 없음(맨 위 지침 블록이 빠짐).",
              "문장별로 실제 넣은 조항 번호와 지침 글의 해시는 `lists/clauses_*.tsv`에 있다."]
    for number, name, prompt_module, make in (("1", "형태 분석", task1_prompt, task1_messages),
                                              ("2", "구문 분석", task2_prompt, task2_prompt.make_messages)):
        raft = raft_builder(make)
        cases = [("Vanilla, SFT", "지침 없음. 입력 어절 배열만 준다.", make(EOJEOLS)[1]["content"]),
                 ("Vanilla+RAG, SFT+RAG, 프론티어 Vanilla+RAG", "고정한 제시 조항을 입력 위에 둔다(조건 사이에 같은 조항).",
                  make(EOJEOLS, EVIDENCE)[1]["content"]),
                 ("RAFT", "지침 없이 평가할 때. 입력 앞에 `# 입력 문장` 머리말이 있다(학습 배치와 같게).",
                  raft(EOJEOLS, None)[1]["content"]),
                 ("RAFT+RAG", "고정한 제시 조항 + `# 입력 문장` 머리말 + 입력.", raft(EOJEOLS, EVIDENCE)[1]["content"])]
        assert make(EOJEOLS)[0]["content"] == prompt_module.PROMPT
        sha = hashlib.sha256(prompt_module.PROMPT.encode("utf-8")).hexdigest()
        stem = {"1": "task1_morphology", "2": "task2_dependency"}[number]
        write(out / f"{stem}.md", f"과제 {number} {name} 프롬프트", prompt_module.PROMPT, sha, cases, common)
    make3 = task3_prompt.make_messages
    cases = [("Vanilla, SFT, RAFT", "지침 없음. `# 입력 문장` 머리말 + 번호 붙은 어절 배열.", make3(EOJEOLS)[1]["content"]),
             ("Vanilla+RAG, SFT+RAG, RAFT+RAG, 프론티어 Vanilla+RAG", "고정한 제시 조항을 머리말 위에 둔다. 과제 3은 모든 조건이 이 한 배치를 쓴다.",
              make3(EOJEOLS, EVIDENCE)[1]["content"])]
    sha = hashlib.sha256(task3_prompt.PROMPT.encode("utf-8")).hexdigest()
    write(out / "task3_ner.md", "과제 3 개체명 분석 프롬프트", task3_prompt.PROMPT, sha, cases, common)


if __name__ == "__main__":
    main()
