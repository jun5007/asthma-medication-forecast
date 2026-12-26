from __future__ import annotations

from datetime import datetime
from urllib.parse import quote
from zoneinfo import ZoneInfo

from api_test_utils import (
    ApiResult,
    load_environment,
    normalize_key,
    print_api_result,
    redact,
    safe_get,
)


KMA_STATION_URL = "https://apihub.kma.go.kr/api/typ01/url/stn_inf.php"
KMA_ASOS_DAILY_RANGE_URL = (
    "https://apihub.kma.go.kr/api/typ01/url/kma_sfcdd3.php"
)

# Official field order through RN_DAY for ASOS 1.4 daily range responses.
KMA_DAILY_FIELDS = (
    "TM",
    "STN",
    "WS_AVG",
    "WR_DAY",
    "WD_MAX",
    "WS_MAX",
    "WS_MAX_TM",
    "WD_INS",
    "WS_INS",
    "WS_INS_TM",
    "TA_AVG",
    "TA_MAX",
    "TA_MAX_TM",
    "TA_MIN",
    "TA_MIN_TM",
    "TD_AVG",
    "TS_AVG",
    "TG_MIN",
    "HM_AVG",
    "HM_MIN",
    "HM_MIN_TM",
    "PV_AVG",
    "EV_S",
    "EV_L",
    "FG_DUR",
    "PA_AVG",
    "PS_AVG",
    "PS_MAX",
    "PS_MAX_TM",
    "PS_MIN",
    "PS_MIN_TM",
    "CA_TOT",
    "SS_DAY",
    "SS_DUR",
    "SS_CMB",
    "SI_DAY",
    "SI_60M_MAX",
    "SI_60M_MAX_TM",
    "RN_DAY",
)
REQUIRED_DAILY_FIELDS = {
    "TM",
    "STN",
    "TA_AVG",
    "TA_MIN",
    "TA_MAX",
    "HM_AVG",
    "RN_DAY",
}


def _redact_response_text(
    text: str,
    raw_key: str,
    normalized_key: str,
) -> str:
    cleaned = text
    for secret in {
        raw_key,
        normalized_key,
        quote(normalized_key, safe=""),
    }:
        if secret:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


def _server_reason(response, raw_key: str, normalized_key: str) -> str:
    try:
        payload = response.json()
    except ValueError:
        return ""

    pending = [payload]
    while pending:
        current = pending.pop()
        if isinstance(current, dict):
            for key, value in current.items():
                if (
                    key.lower() in {"message", "msg", "reason", "errormessage"}
                    and not isinstance(value, (dict, list))
                ):
                    return redact(str(value), raw_key, normalized_key)
                if isinstance(value, (dict, list)):
                    pending.append(value)
        elif isinstance(current, list):
            pending.extend(current)
    return ""


def _kma_http_failure(
    name: str,
    response,
    raw_key: str,
    normalized_key: str,
) -> ApiResult | None:
    if response.status_code == 200:
        return None

    reason = _server_reason(response, raw_key, normalized_key)
    if response.status_code == 403:
        return ApiResult(
            name=name,
            success=False,
            http_status=response.status_code,
            error_code="KMA_ACCESS_DENIED",
            message=reason or "해당 KMA API의 활용신청 또는 승인 상태를 확인하세요.",
        )
    return ApiResult(
        name=name,
        success=False,
        http_status=response.status_code,
        error_code=f"HTTP_{response.status_code}",
        message=reason or "기상청 API허브가 정상 HTTP 응답을 반환하지 않았습니다.",
    )


def _kma_result(
    name: str,
    response,
    raw_key: str,
    normalized_key: str,
) -> ApiResult:
    http_failure = _kma_http_failure(
        name, response, raw_key, normalized_key
    )
    if http_failure:
        return http_failure

    text = _redact_response_text(
        response.text, raw_key, normalized_key
    )
    lower = text.lower()
    data_lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]

    if any(
        token in lower
        for token in ("error", "invalid", "unauthorized", "forbidden")
    ):
        return ApiResult(
            name=name,
            success=False,
            http_status=response.status_code,
            error_code="KMA_API_ERROR",
            message="기상청 API허브가 인증 또는 요청 오류를 반환했습니다.",
        )
    if not data_lines or text.lstrip().startswith("<!DOCTYPE"):
        return ApiResult(
            name=name,
            success=False,
            http_status=response.status_code,
            error_code="EMPTY_OR_UNEXPECTED_RESPONSE",
            message="정상 관측자료를 응답에서 확인하지 못했습니다.",
        )
    return ApiResult(
        name=name,
        success=True,
        http_status=response.status_code,
        message="정상 응답",
    )


def _kma_daily_range_result(
    response,
    raw_key: str,
    normalized_key: str,
) -> ApiResult:
    name = "KMA ASOS"
    http_failure = _kma_http_failure(
        name, response, raw_key, normalized_key
    )
    if http_failure:
        return http_failure

    text = _redact_response_text(
        response.text, raw_key, normalized_key
    )
    lower = text.lower()
    if any(
        token in lower
        for token in ("error", "invalid", "unauthorized", "forbidden")
    ):
        return ApiResult(
            name=name,
            success=False,
            http_status=response.status_code,
            error_code="KMA_API_ERROR",
            message="기상청 API허브가 인증 또는 요청 오류를 반환했습니다.",
        )

    records = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        values = stripped.split()
        if len(values) < len(KMA_DAILY_FIELDS):
            continue
        record = dict(zip(KMA_DAILY_FIELDS, values))
        if all(record.get(field, "") for field in REQUIRED_DAILY_FIELDS):
            records.append(record)

    if not records:
        return ApiResult(
            name=name,
            success=False,
            http_status=response.status_code,
            error_code="MISSING_REQUIRED_FIELDS",
            message=(
                "일자료 응답에서 TM, STN, TA_AVG, TA_MIN, TA_MAX, "
                "HM_AVG, RN_DAY 필드를 확인하지 못했습니다."
            ),
        )

    return ApiResult(
        name=name,
        success=True,
        http_status=response.status_code,
        message=str(len(records)),
    )


def _missing(name: str) -> ApiResult:
    return ApiResult(
        name=name,
        success=False,
        error_code="MISSING_KEY",
        message="KMA_API_KEY가 없습니다.",
    )


def test_kma_station(*, emit: bool = True) -> ApiResult:
    raw_key = load_environment()["KMA_API_KEY"]
    if not raw_key:
        result = _missing("KMA Station")
    else:
        now = datetime.now(ZoneInfo("Asia/Seoul"))
        key = normalize_key(raw_key)
        response, request_error = safe_get(
            "KMA Station",
            KMA_STATION_URL,
            {
                "inf": "SFC",
                "stn": "108",
                "tm": now.strftime("%Y%m%d%H%M"),
                "help": "0",
                "authKey": key,
            },
        )
        result = request_error or _kma_result(
            "KMA Station", response, raw_key, key
        )

    if emit:
        print_api_result("KMA Station", result)
    return result


def test_kma_asos_daily_range(*, emit: bool = True) -> ApiResult:
    raw_key = load_environment()["KMA_API_KEY"]
    if not raw_key:
        result = _missing("KMA ASOS")
    else:
        key = normalize_key(raw_key)
        response, request_error = safe_get(
            "KMA ASOS",
            KMA_ASOS_DAILY_RANGE_URL,
            {
                "tm1": "20250101",
                "tm2": "20250103",
                "stn": "108",
                "help": "1",
                "mode": "0",
                "authKey": key,
            },
        )
        result = request_error or _kma_daily_range_result(
            response, raw_key, key
        )

    if emit:
        print("[KMA ASOS Daily Range]")
        if result.success:
            if result.http_status is not None:
                print(f"HTTP: {result.http_status}")
            print("API connection: SUCCESS")
            print(f"Records received: {result.message}")
        else:
            print("API connection: FAILED")
            if result.http_status is not None:
                print(f"HTTP: {result.http_status}")
            print(f"Reason: {result.error_code} - {result.message}")
    return result


def test_kma_asos(*, emit: bool = True) -> ApiResult:
    return test_kma_asos_daily_range(emit=emit)


def test_kma(*, emit: bool = True) -> tuple[ApiResult, ApiResult]:
    station = test_kma_station(emit=emit)
    if emit:
        print()
    asos = test_kma_asos_daily_range(emit=emit)
    return station, asos


if __name__ == "__main__":
    outcomes = test_kma()
    raise SystemExit(0 if all(item.success for item in outcomes) else 1)