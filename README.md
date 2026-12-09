# Dollar Imbalance Trading

바이낸스 `BTCUSDT` 틱 데이터로 달러 바를 만들고, 달러 불균형 방향으로 베팅한 뒤 트리플 베리어 메타 라벨로 거를 거래를 고르는 연구 프로젝트입니다.

| 폴더 | 내용 |
|---|---|
| [`long-period/`](long-period/) | 긴 구간(2017-08 ~ 2024-12)에서 달러 바를 만들고 하이퍼파라미터 대부분을 확정한 본 프로젝트 |
| [`recent-regime/`](recent-regime/) | 긴 구간의 바와 확정값을 가져와 최근 2년 IS 기준으로 남은 값을 정하고 최종 모델을 완성하는 후속 프로젝트 |

두 폴더는 각각 독립된 Python 프로젝트입니다. 실행과 테스트는 해당 폴더 안에서 합니다.

```bash
cd long-period   # 또는 recent-regime
pip install -r requirements.txt
python -m pytest
```

`recent-regime`은 기본적으로 `../long-period/data/runs/...`에 있는 달러 바를 읽습니다. 다른 위치를 쓰려면 `AFML_LONG_ROOT` / `AFML_LONG_RUN_ROOT` 환경변수를 지정하세요.

> `recent-regime/`은 원래 별도 저장소(`Code2`)였고, `git subtree`로 커밋 이력째 가져왔습니다.
