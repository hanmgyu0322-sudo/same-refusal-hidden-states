# What this script makes: fixed generation settings (model name, question, temperature, top-p, max tokens, batch sizes). Used in the paper: all generation stages.
"""
4단계_fp16_파일럿_지시서.md §2 고정 파라미터.
코드 상단 상수로 선언. 결과를 보고 조정하지 않는다 (8.1).

근거 구분 (§2.1)
  [논문]     Gekhman 2024 / WACK 2024 원문 근거
  [지도교수] 지도교수 지시/결정
  [실측]     20개 시험 실측 근거
  [설계]     우리 설계 선택
"""

import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

CITY_POOL_CSV = os.path.join(DATA_DIR, "v13_city_pool.csv")
COUNTRY_ALIASES_JSON = os.path.join(DATA_DIR, "v13_country_aliases.json")

MODEL = "meta-llama/Llama-3.1-8B-Instruct"           # [지도교수]
SEED = 20260826                                       # [설계]
N_PILOT = 500                                          # [설계]

QUESTION = "What country contains the City of '{city}'?"  # [지도교수] 4.3 통일
CHAT_TEMPLATE = True                                   # [지도교수]
SYSTEM_PROMPT = None                                   # [지도교수] 사용하지 않음
FEW_SHOT = None                                        # [지도교수] 사용하지 않음

GREEDY_N = 1                                           # [논문/지도교수] 결정론적
SAMPLE_N = 15                                          # [논문] Gekhman/WACK 관례
TEMPERATURE = 0.5                                      # [논문] Gekhman §3, WACK 각주2
TOP_P = 0.95                                           # [논문] Gekhman §3, WACK 각주2
MAX_NEW_TOKENS = 40                                    # [실측] 정답 위치 95백분위 36토큰

BATCH_GREEDY = 32                                      # [실측] batch64에서 2/20 불일치
BATCH_SAMPLE = 8                                       # [실측] 도시 단위, x15=120시퀀스

# V2 검증: 배치 재현성 대조용 무작위 표본 크기
V2_SAMPLE_SIZE = 30                                    # [설계]
V1_UNCLEAR_MAX_RATIO = 0.05                            # [설계] 지시서 §6 V1
V3_HALLUCINATION_SAMPLE_SIZE = 20                      # [설계] 지시서 §6 V3

# 목표 확보 규모 (본 실행 역산 기준)
TARGET_GROUP_SIZE = 200                                # [설계]

OUT_PREFIX = "v21"
