# Kronos-KR: 한국 주식 시장 K-line 몬테카를로 확률 밴드 엔진

칭화대 연구진이 공개한 금융 K-line(캔들) 전용 오픈소스 파운데이션 모델 **[Kronos (`NeoQuasar/Kronos-base`, 102.3M)](https://github.com/shiyu-coder/Kronos)** 를 로컬 GPU(RTX 3080 CUDA)에서 구동해 한국 시장(KOSPI·KOSDAQ 대표 지수 및 시가총액 상위 대표주)의 향후 20거래일 **몬테카를로 시나리오 확률 밴드(`p10~p90`, `p25~p75`, `중앙값 p50`) 및 변동성 레짐**을 산출하고 `https://sonamudev.com` 대시보드용 정적 JSON으로 발행하는 엔진입니다.

## 핵심 특징

- **개별 몬테카를로 경로 보존 및 분위수 밴드 추출**: 원본 `KronosPredictor.predict()`가 다중 샘플을 단순 평균(`np.mean`)해 버리는 한계를 보완하여, 개별 샘플 경로 `(N, T, 6)` 전체를 보존한 뒤 `p10`(하단 지지), `p25`, `p50`(중앙 궤적), `p75`, `p90`(상단 저항) 및 대표 경로를 정밀 추출합니다.
- **잔여 VRAM 안전 Chunked 추론**: 과거 컨텍스트 토큰 인코딩을 1회만 수행하고 샘플링 배치를 `chunk_size`(기본 10) 단위로 분할 실행하여, 다른 GPU 작업이 떠 있어 가용 VRAM이 1.5~2GB 수준인 환경에서도 `Kronos-base` 30~50개 시나리오를 OOM 없이 생성합니다.
- **한국 시장 일봉 자동 수집 및 KRX 영업일 캘린더**: 네이버 금융 KRX 일봉 차트 API(1차)와 `FinanceDataReader`(2차 백업) 이중 수집기로 KOSPI/KOSDAQ 지수 및 시총 상위 대표주 데이터를 수집하고, 한국 공휴일·대체공휴일·연말 휴장일을 반영한 미래 영업일 타임스탬프를 생성합니다.
- **변동성 레짐(확장/보합/수렴) 정량화**: 직전 20거래일 실현 변동 폭 대비 향후 20거래일 예측 밴드 코리더(`p90 - p10`) 비율을 계산해 변동성 폭발·수렴 구간을 식별합니다.

## 클라우드 무서버 자동 실행 (GitHub Actions)

- `.github/workflows/daily-forecast.yml`: 매주 **월~금 16:10 KST**(`07:10 UTC`, 정규장 마감 후)에 GitHub Actions(`ubuntu-latest` CPU 러너)가 자동으로 깨어나 최신 일봉을 수집하고 `Kronos-base` 몬테카를로 추론을 수행합니다.
- 외부 저장소 인증 토큰이나 시크릿을 단 하나도 저장하지 않는 **Zero-Secret 구조**로, 검증된 `forecasts.json`을 `forecast-data` 브랜치에 단일 스냅샷으로 발행하며 `https://sonamudev.com` 대시보드가 이를 실시간 로드(실패 시 로컬 내장 `/data/forecasts.json` 폴백)합니다.

## 로컬 빠른 실행

```powershell
# 1. 가상환경 동기화 (PyTorch CUDA 12.8 포함)
uv sync

# 2. 단위 테스트 실행
uv run pytest

# 3. 한국 시장 추론 실행 (output/forecasts.json 생성)
uv run kronos-kr --config config/universe.json --output output/forecasts.json

# 4. sonamudev-website 로컬 클론에 데이터 동기화 및 자동 Git 배포
.\run_publish.ps1 -PushSite
```

## 분석 대상 종목 추가/변경

`config/universe.json`의 `assets` 배열에 원하는 한국 주식 6자리 종목코드(예: `"034020"` 두산에너빌리티 등)를 추가하면 다음 실행부터 대시보드에 자동 반영됩니다.

## 라이선스 및 주의사항

- 내부 포함 아키텍처(`src/kronos_kr/kronos_arch/`)는 `shiyu-coder/Kronos` (MIT License)를 기반으로 합니다.
- Kronos는 과거 가격·거래량(OHLCV) 패턴의 통계적 관성만 학습한 모델이며 실적·공시·거시경제 뉴스 등 외부 재료를 반영하지 않습니다. 본 출력물은 기술적 변동성 참고 지표이며 투자 권유가 아닙니다.
