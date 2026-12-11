#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""지침원본_개체분석.md → el2022_tagset.json · el2022_tag_routes.json

표지 직통표(tag_routes)는 세부분류 개체명 150개가 각각 자기 조항을 하나씩 갖기
때문에 1:1 로 떨어진다. 형태 47·구문 30·의미역 18 과 달리 닮은 형제를 고를 일이
없다 — 검색기를 거치지 않고 조회로 끝난다.
"""
from __future__ import annotations
import re, json
from pathlib import Path

HERE = Path(__file__).parent
MD = HERE / '지침원본_개체분석.md'
OUT_TS = HERE / 'el2022_tagset.json'
OUT_TR = HERE / 'el2022_tag_routes.json'

MAJOR_KO = {
    'PERSON': '인명', 'STUDY_FIELD': '학문 분야 및 학파', 'THEORY': '이론',
    'ARTIFACTS': '인공물', 'ORGANIZATION': '기관 및 조직', 'LOCATION': '지명',
    'CIVILIZATION': '문명 및 문화', 'DATE': '날짜', 'TIME': '시간',
    'QUANTITY': '수량', 'EVENT': '사건 및 사고', 'ANIMAL': '동물',
    'PLANT': '식물', 'MATERIAL': '물질', 'TERM': '용어',
}

HEAD = re.compile(r'^(#{1,6})\s+(\d+(?:\.\d+)*)\s+(\S.*?)\s*$')
COMMENT = re.compile(r'<!--.*?-->', re.S)
TAGLIKE = re.compile(r'^[A-Z][A-Z_]*$')
DEFROW = re.compile(r'^\s*\|\s*(\d+(?:\.\d+)+)\.?\s*([A-Z][A-Z_]*)\s*\|\s*(.*?)\s*\|\s*$')


def sections(md: str):
    """[(번호, 제목, 본문)] — 주석은 걷어낸 뒤 자른다."""
    md = COMMENT.sub('', md)
    rows, cur = [], None
    for line in md.split('\n'):
        m = HEAD.match(line)
        if m:
            cur = {'no': m.group(2), 'title': m.group(3), 'lines': []}
            rows.append(cur)
        elif cur is not None:
            cur['lines'].append(line)
    for r in rows:
        r['text'] = '\n'.join(r['lines']).strip()
        del r['lines']
    return rows


def main():
    secs = sections(MD.read_text(encoding='utf-8'))
    by_no = {s['no']: s for s in secs}

    # 대분류 : 6.N  CATEGORY(CODE)
    major = {}
    for s in secs:
        m = re.match(r'^6\.(\d+)$', s['no'])
        if not m:
            continue
        mm = re.match(r'^([A-Z_]+)\((\w+)\)$', s['title'])
        if mm:
            major[s['no']] = {'name': mm.group(1), 'code': mm.group(2)}

    # 소분류 정의 : 각 대분류 본문의 '| 1.1. PS_NAME | - … |' 표에서 긁는다
    defs = {}
    for no in major:
        for line in by_no[no]['text'].split('\n'):
            d = DEFROW.match(line)
            if d:
                txt = re.sub(r'<br\s*/?>', ' / ', d.group(3))
                txt = re.sub(r'\s+', ' ', txt).strip(' -·')
                defs[d.group(2)] = txt

    # 최말단 표지 : 세부분류(6.N.M.K)가 있으면 그것, 없으면 소분류(6.N.M)
    minor = [s for s in secs if re.match(r'^6\.\d+\.\d+$', s['no']) and TAGLIKE.match(s['title'])]
    sub = [s for s in secs if re.match(r'^6\.\d+\.\d+\.\d+$', s['no']) and TAGLIKE.match(s['title'])]
    sub_parent = {s['no'].rsplit('.', 1)[0] for s in sub}
    leaf = [s for s in minor if s['no'] not in sub_parent] + sub

    def subtree_chars(no: str) -> int:
        return sum(len(s['text']) for s in secs if s['no'] == no or s['no'].startswith(no + '.'))

    tags, routes = [], {}
    for s in sorted(leaf, key=lambda s: [int(x) for x in s['no'].split('.')]):
        tag = s['title']
        mj = major['6.' + s['no'].split('.')[1]]
        kind = '세분류' if s['no'].count('.') == 3 else '소분류'
        definition = defs.get(tag, '')
        # 별칭을 비운다. 정의 글('길이,거리,높이 …')을 별칭으로 쓰면 tag_route 의
        # 이름 매칭이 문장 아무 데나 걸린다. EL 의 표지는 코드로만 찾게 한다.
        aliases: list[str] = []
        tags.append({'tag': tag, 'ko': definition[:60], 'kind': f'{kind} 개체명',
                     'major': f"{mj['name']}({mj['code']})", 'section': s['no'],
                     'definition': definition, 'aliases': aliases})
        routes[tag] = {
            'section': s['no'], 'how': '조항 제목', 'ko': definition[:60],
            'aliases': aliases, 'title': tag,
            'chars': len(s['text']), 'subtree_chars': subtree_chars(s['no']),
            'note': f"{mj['name']}({mj['code']}) {kind}. 전용 조항 1:1",
        }

    # 대분류도 직통 대상에 넣는다 — 'OGG_*' 가 아니라 'ORGANIZATION' 으로 물어올 수 있다
    for no, mj in sorted(major.items(), key=lambda kv: int(kv[0].split('.')[1])):
        tag = mj['name']
        ko = MAJOR_KO.get(tag, '')
        tags.append({'tag': tag, 'ko': ko, 'kind': '대분류', 'major': f"{tag}({mj['code']})",
                     'section': no, 'definition': ko, 'aliases': [ko, mj['code']] if ko else [mj['code']]})
        routes[tag] = {'section': no, 'how': '조항 제목', 'ko': ko,
                       'aliases': [], 'title': by_no[no]['title'],
                       'chars': len(by_no[no]['text']), 'subtree_chars': subtree_chars(no),
                       'note': '대분류. 하위 소분류 전체의 머리 조항'}

    meta = {
        'name': '2022년 개체명 분석 및 개체 연결 지침 표지 집합',
        'task': 'EL', 'edition': '2022',
        'source': '국립국어원(2022) 「말뭉치 개체명 분석 및 개체 연결」 용역 보고서 v7.0 '
                  '부록 1 개체명 분석 지침(ver. 2.5) 바. 세부분류 개체명 정의',
        'n_major': len(major), 'n_minor': len(minor), 'n_sub': len(sub), 'n_leaf': len(leaf),
        'note': '대분류 15, 소분류 145, 세분류 7. 최말단 표지는 150개(소분류 143 + 세분류 7). '
                'AF_ART_WORKS·AF_WARES 만 세분류를 가지며 그 둘은 최말단이 아니다.',
    }
    OUT_TS.write_text(json.dumps({'meta': meta, 'tags': tags, 'combinations': [],
                                  'removed_in_2025': []}, ensure_ascii=False, indent=1),
                      encoding='utf-8')
    OUT_TR.write_text(json.dumps(routes, ensure_ascii=False, indent=1), encoding='utf-8')

    print(f'대분류 {len(major)} · 소분류 {len(minor)} · 세분류 {len(sub)} · 최말단 {len(leaf)}')
    print(f'tagset {len(tags)}개 항목 · tag_routes {len(routes)}개')
    nodef = [t['tag'] for t in tags if t['kind'] != '대분류' and not t['definition']]
    print(f'정의 못 찾은 표지 {len(nodef)}개' + (f': {nodef[:12]}' if nodef else ''))


if __name__ == '__main__':
    main()
