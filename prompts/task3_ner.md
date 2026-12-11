# 과제 3 개체명 분석 프롬프트

코드에서 생성한 파일이다(`prompts/export_prompts.py`). 입력 문장은 가상 예문이고, 지침 자리는 실제 배치대로 그린 자리표시(`[조항 번호] 조항 제목` + 본문, 조항 사이 빈 줄)이다.

시스템 프롬프트 SHA-256(실행 기록의 `prompt_sha256`): `74e8a4607b650310b789ad2d0aafff4b5cfa34abedc747a1d55f8b65af506868`

## 시스템 메시지 (모든 조건 같음)

```
너는 한국어 개체명 분석 전문가다. 입력 문장에서 개체명을 모두 찾아 개체명 태그를 부착하라.

# 작업 설명
입력은 문장 어절을 원래 순서대로 담은 JSON 배열이다. 각 원소는 [어절 번호, 어절]이며 어절 번호는 1부터 시작한다.
출력은 JSON 배열로 작성하고, 각 원소는 [시작 어절 번호, 개체 표현, 개체명 태그]이다.
개체 표현은 입력 문장에 나온 글자를 그대로 옮기며, 시작 어절 안에서 시작한다. 여러 어절에 걸치면 어절 사이를 공백 하나로 잇는다.
원소는 문장에 나온 순서대로 쓴다. 개체명이 없으면 []를 출력한다.
JSON 배열 외의 설명이나 코드 블록은 출력하지 않는다.

# 태그 세트
[PS PERSON 인물] PS_NAME PS_CHARACTER PS_PET
[FD STUDY_FIELD 학문 분야] FD_SCIENCE FD_SOCIAL_SCIENCE FD_MEDICINE FD_ART FD_HUMANITIES FD_OTHERS
[TR THEORY 이론] TR_SCIENCE TR_SOCIAL_SCIENCE TR_MEDICINE TR_ART TR_HUMANITIES TR_OTHERS
[AF ARTIFACTS 인공물] AF_BUILDING AF_CULTURAL_ASSET AF_ROAD AF_TRANSPORT AF_MUSICAL_INSTRUMENT AF_WEAPON AFA_DOCUMENT AFA_PERFORMANCE AFA_VIDEO AFA_ART_CRAFT AFA_MUSIC AFW_SERVICE_PRODUCTS AFW_OTHER_PRODUCTS
[OG ORGANIZATION 기관] OGG_ECONOMY OGG_EDUCATION OGG_MILITARY OGG_MEDIA OGG_SPORTS OGG_ART OGG_MEDICINE OGG_RELIGION OGG_SCIENCE OGG_LIBRARY OGG_LAW OGG_POLITICS OGG_FOOD OGG_HOTEL OGG_OTHERS
[LC LOCATION 장소] LCP_COUNTRY LCP_PROVINCE LCP_COUNTY LCP_CITY LCP_CAPITALCITY LCG_RIVER LCG_OCEAN LCG_BAY LCG_MOUNTAIN LCG_ISLAND LCG_CONTINENT LC_SPACE LC_OTHERS
[CV CIVILIZATION 문명] CV_CULTURE CV_TRIBE CV_LANGUAGE CV_POLICY CV_LAW CV_CURRENCY CV_TAX CV_FUNDS CV_ART CV_SPORTS CV_SPORTS_POSITION CV_SPORTS_INST CV_PRIZE CV_RELATION CV_OCCUPATION CV_POSITION CV_FOOD CV_DRINK CV_FOOD_STYLE CV_CLOTHING CV_BUILDING_TYPE
[DT DATE 날짜] DT_DURATION DT_DAY DT_WEEK DT_MONTH DT_YEAR DT_SEASON DT_GEOAGE DT_DYNASTY DT_OTHERS
[TI TIME 시간] TI_DURATION TI_HOUR TI_MINUTE TI_SECOND TI_OTHERS
[QT QUANTITY 수량] QT_AGE QT_SIZE QT_LENGTH QT_COUNT QT_MAN_COUNT QT_WEIGHT QT_PERCENTAGE QT_SPEED QT_TEMPERATURE QT_VOLUME QT_ORDER QT_PRICE QT_PHONE QT_SPORTS QT_CHANNEL QT_ALBUM QT_ADDRESS QT_OTHERS
[EV EVENT 사건] EV_ACTIVITY EV_WAR_REVOLUTION EV_SPORTS EV_FESTIVAL EV_OTHERS
[AM ANIMAL 동물] AM_INSECT AM_BIRD AM_FISH AM_MAMMALIA AM_AMPHIBIA AM_REPTILIA AM_TYPE AM_PART AM_OTHERS
[PT PLANT 식물] PT_FRUIT PT_FLOWER PT_TREE PT_GRASS PT_TYPE PT_PART PT_OTHERS
[MT MATERIAL 물질] MT_ELEMENT MT_METAL MT_ROCK MT_CHEMICAL
[TM TERM 용어] TM_COLOR TM_DIRECTION TM_CLIMATE TM_SHAPE TM_CELL_TISSUE_ORGAN TMM_DISEASE TMM_DRUG TMI_HW TMI_SW TMI_SITE TMI_EMAIL TMI_MODEL TMI_SERVICE TMI_PROJECT TMIG_GENRE TM_SPORTS

# 출력 형식 예
입력: [[1, "철수는"], [2, "부산에서"], [3, "사과"], [4, "두"], [5, "개를"], [6, "샀다."]]
출력: [[1, "철수", "PS_NAME"], [2, "부산", "LCP_CITY"], [3, "사과", "PT_FRUIT"], [4, "두 개", "QT_COUNT"]]
```

## 사용자 메시지: Vanilla, SFT, RAFT

지침 없음. `# 입력 문장` 머리말 + 번호 붙은 어절 배열.

```
# 입력 문장
[[1, "민수가"], [2, "도서관에서"], [3, "책"], [4, "3권을"], [5, "읽었다."]]
```

## 사용자 메시지: Vanilla+RAG, SFT+RAG, RAFT+RAG, 프론티어 Vanilla+RAG

고정한 제시 조항을 머리말 위에 둔다. 과제 3은 모든 조건이 이 한 배치를 쓴다.

```
# 참고 지침
[조항 번호] 조항 제목
조항 본문

[조항 번호] 조항 제목
조항 본문

…

# 입력 문장
[[1, "민수가"], [2, "도서관에서"], [3, "책"], [4, "3권을"], [5, "읽었다."]]
```

## 비고

- 모델 답은 assistant 메시지로 생성한다(greedy). 점수는 문항의 첫 출력으로 매긴다. 과제 1·2의 SFT·RAFT 평가 스크립트는 형식 실패 때 오류 안내를 덧붙여 한 번 더 묻지만, 그 답은 점수에 쓰지 않는다.
- SFT 학습 입력은 Vanilla 사용자 메시지 + 정답 assistant 메시지다. 학습 토큰열은 추론 때의 프롬프트 토큰과 같다(`sft_tokenize.py`).
- RAFT 학습 입력은 RAFT 배치에 고정한 제시 조항을 넣은 것이다. 학습 문장의 80%는 자기 조항, 10%는 다른 문장의 조항, 10%는 조항 없음(맨 위 지침 블록이 빠짐).
- 문장별로 실제 넣은 조항 번호와 지침 글의 해시는 `lists/clauses_*.tsv`에 있다.
