"""Task 1 (NIKL morphological analysis) minimal prompt.

The prompt carries only the task description, the tag set, the output format and
one plain format example. Guideline rules (allomorph distinction, contraction
restoration) and rule-revealing examples are deliberately left out: in v2 the
guideline reaches the model through RAG only. The same PROMPT serves Vanilla
inference and SFT training, so PROMPT_SHA256 identifies both.
"""

from __future__ import annotations

import hashlib

# Recorded in every log event and adapter metadata next to PROMPT_SHA256, so a
# reader sees which prompt design produced a run without comparing hashes.
PROMPT_VERSION = "v2-minimal"

PROMPT = """너는 한국어 형태소 분석 전문가다. 입력 어절들을 형태/품사로 분석하라.

# 작업 설명
입력은 문장 어절을 원래 순서대로 담은 JSON 문자열 배열이다.
출력도 JSON 문자열 배열로 작성한다.
출력 배열은 입력 배열과 길이 및 순서가 반드시 같아야 한다.
입력의 각 어절 하나를 출력의 같은 위치에 있는 문자열 하나로 분석한다.
각 출력 문자열 안에서는 형태/품사 토큰을 공백으로 구분한다.
문장부호는 원래 포함된 어절의 분석 문자열에 넣는다.
JSON 배열 외의 설명이나 코드 블록은 출력하지 않는다.

# 태그 세트
[체언] NNG 일반명사 | NNP 고유명사 | NNB 의존명사 | NP 대명사 | NR 수사
[용언] VV 동사 | VA 형용사 | VX 보조용언 | VCP 긍정지정사 | VCN 부정지정사
[수식언] MMA 성상관형사 | MMD 지시관형사 | MMN 수관형사 | MAG 일반부사 | MAJ 접속부사
[독립언] IC 감탄사
[관계언] JKS 주격 | JKC 보격 | JKG 관형격 | JKO 목적격 | JKB 부사격 | JKV 호격 | JKQ 인용격 | JX 보조사 | JC 접속조사
[의존형태] EP 선어말어미 | EF 종결어미 | EC 연결어미 | ETN 명사형전성어미 | ETM 관형형전성어미 | XPN 체언접두사 | XSN 명사파생접미사 | XSV 동사파생접미사 | XSA 형용사파생접미사 | XR 어근
[기호] SF 마침표/물음표/느낌표 | SP 쉼표류 | SS 따옴표/괄호 | SE 줄임표 | SO 붙임표 | SW 기타기호
[기타] SL 외국어 | SH 한자 | SN 숫자 | NA 분석불능 | NF 명사추정 | NV 용언추정

# 출력 형식 예
입력: ["철수가", "책을", "읽었다."]
출력: ["철수/NNP 가/JKS", "책/NNG 을/JKO", "읽/VV 었/EP 다/EF ./SF"]"""
PROMPT_SHA256 = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()
