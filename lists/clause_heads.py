"""Clause numbers of a presented guideline text (shared by build_id_clause_lists.py and check_evidence.py)."""
import re

HEAD = re.compile(r"^\[(\d+(?:\.\d+)*)\] ")
SUB_HEAD = re.compile(r"^  \[(\d+(?:\.\d+)*)\] ")


def presented_sections(text):
    """Clause blocks and all clause numbers, in the order they appear in the presented guideline text.

    Every clause block is rendered as "[number] title" on the line after the "# 참고 지침" header or
    after a blank line (guideline_rag.render, task1_retrieval_v3, task3_rag, build_random_evidence).
    Task 1 adds sub-clauses inside a block as "  [number] title" lines (RAG/chatbot.py, _children_text).
    No guideline body line has either form. The logged `sections` field is not used for the list:
    it holds the blocks only, Task 2 logs them in selection order (the text is in document order),
    and the random condition of Task 3 logs the drawn units, whose text also carries their sub-clauses.
    A sub-clause that is also presented as a block of its own appears twice in `numbers`.
    Returns (blocks, numbers): blocks for the check against the log, numbers for the list."""
    blocks, numbers, prev = [], [], ""
    for i, line in enumerate(text.split("\n")):
        m = HEAD.match(line)
        if m and (i == 1 or prev == ""):
            blocks.append(m.group(1))
            numbers.append(m.group(1))
        else:
            m = SUB_HEAD.match(line)
            if m:
                assert blocks and m.group(1).startswith(blocks[-1] + "."), ("sub-clause outside its block", m.group(1))
                numbers.append(m.group(1))
        prev = line
    # 블록 번호는 겹치지 않는다. 하위 조항이 다른 블록으로 한 번 더 제시된 경우(과제 1 dev 2문항)는 두 번 다 적는다.
    assert len(blocks) == len(set(blocks)), "a clause block appears twice"
    for n in set(numbers):
        assert numbers.count(n) == 1 or (numbers.count(n) == 2 and n in blocks), ("clause header repeated", n)
    return blocks, numbers
