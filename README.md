# Dollar Imbalance Meta-Labeling (Main Project)

이 프로젝트는 **메인 프로젝트**입니다.
긴 구간 프로젝트에서 대부분의 하이퍼파라미터를 확정한 뒤,
**최근 레짐(2년 IS)** 을 기준으로 최종 모델을 완성하는 것이 목적입니다.

긴 구간에서 이미 생성·검증된 달러 바와 라벨을 재사용하며,
아직 확정되지 않은 하이퍼파라미터만 이 프로젝트의 짧은 IS에서 CPCV로 확정합니다.

---

## 1. 핵심 원칙

- 이 프로젝트가 **메인**이다. 긴 구간 작업은 하이퍼파라미터 대부분을 확정하기 위한 기반이었다.
- 달러 바는 새로 생성하지 않는다. 긴 구간에서 만든 `*_bars.csv`를 날짜로 슬라이싱하여 재사용한다.
- 학습과 튜닝은 **이 프로젝트의 IS 구간 안에서만** 수행한다.
- CPCV (N=6, k=2) + Purge + Embargo를 반드시 적용한다.
- OOS는 학습·튜닝에 사용하지 않는다. 최종 성능 확인용으로만 사용한다.
- 긴 구간에서 이미 확정된 파라미터는 **Locked**로 고정하고,
  아직 임시값인 파라미터만 **Tunable**로 이 프로젝트에서 확정한다.

---

## 2. 확정된 시간 구간

| 구간 | 기간 | 일수 | 비고 |
| --- | --- | --- | --- |
| Warmup | 2023-08-01 ~ 2024-01-31 | 184일 | 약 6개월 |
| **IS** | 2024-02-01 ~ 2026-01-31 | 731일 | **정확히 2년** (메인 학습 구간, 윤일 포함) |
| OOS | 2026-02-01 ~ 2026-08-13 | 194일 | 약 6.4개월 (학습 금지) |

일수는 UTC 달력 **양끝 포함**이다. IS 731일은 2024 윤일을 포함한다.

> 현재 2025–2026 바가 아직 준비되지 않아, 진행 중인 실험은 IS의 `2024-02-01 ~ 2024-12-31` 부분만 사용 중이다.
> 이 결과는 진단용이며, 전체 2년 IS가 준비되면 재확인 후 최종 락한다.

---

## 3. 하이퍼파라미터 정책

### 3.1 Locked (긴 구간에서 확정 → 변경 금지)

| 항목 | 값 |
| --- | --- |
| symbol | BTCUSDT (aggTrades) |
| bar_type | dollar (dollar imbalance) |
| divisor | 650 |
| lookback | 1일 |
| T$ clip | [0.5D, 2D] |
| init_b | 0.5 |
| event | every_bar |
| primary | sign(θ) |
| require_strong_imbalance | False |
| flow_strength | \|θ\| / bar quote |
| y 라벨 규칙 | 서로 다른 바에서 pt만 먼저 → 1 / 그 외 → 0 |
| 경로 판단 | 바 high/low |
| CPCV 구조 | N=6, k=2 |
| 채점 | log-loss |
| OOS 사용 | 학습·튜닝 금지 |
| Purge + Embargo | 사용 (길이는 Tunable) |
| Meta 모델 계열 | Random Forest |

### 3.2 Tunable (이 프로젝트 IS에서 확정)

| 우선순위 | 항목 | 현재 상태 |
| --- | --- | --- |
| 1 | pt, sl, τ | **실험 중** (16칸 joint grid) |
| 2 | RF 하이퍼파라미터 | 임시값 고정 중 |
| 3 | sigma (정의 + 길이) | 임시값 |
| - | purge·embargo 길이 | 현재 1τ |

> T$ EWMA 길이, max_ticks, init_T 등은 바 재생성이 필요하므로 이 프로젝트 범위에서 제외한다.

---

## 4. 현재 상태

### 완료

- 프로젝트 구조 및 `config_short.py`
- 날짜 슬라이싱 + Purge/Embargo 검증
- 단위 테스트

### 진행 중

`scripts/compare_pt_sl_tau.py`

- 격자: pt=sl ∈ {1.0, 1.5, 2.0, 3.0} × τ ∈ {10, 20, 40, 80} (16칸)
- 대상: 현재 가용 IS (`2024-02-01` ~ `2024-12-31`)
- RF는 임시값 고정
- OOS 미사용

**종료 조건**

- `=== summary ===` 출력
- `best_cell` 포함 전체 요약
- `results/pt_sl_tau_cpcv.json` 저장
- 정상 종료

> 부분 IS 결과이므로 아직 락하지 않는다.

---

## 5. 다음 단계

1. 현재 pt/sl/τ 실험 완료 및 결과 분석
2. 2025–2026 바 준비 후 → 상위 조합 위주로 전체 2년 IS에서 재확인 후 락
3. RF 하이퍼파라미터 실험
4. sigma 관련 실험
5. 최종 모델 확정 및 OOS 평가

---

**이 문서가 메인 프로젝트의 기준 문서이다.**
실험 단계가 바뀔 때마다 업데이트한다.

## 실행

```bash
pip install -r requirements.txt
python -m pytest
python scripts/verify_slice_purge.py
python scripts/compare_pt_sl_tau.py
```

긴 구간 바 경로 (환경변수로 변경 가능):

`AFML_LONG_ROOT` / `AFML_LONG_RUN_ROOT`

기본값: `../code/data/runs/learning_dollar_lb1_2017-08-17_2024-12-31`
