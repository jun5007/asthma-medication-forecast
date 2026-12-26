from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from api_test_utils import (
    ApiResult,
    load_environment,
    normalize_key,
    print_api_result,
    public_data_result,
    safe_get,
)


AIRKOREA_URL = (
    "https://apis.data.go.kr/B552584/"
    "ArpltnStatsSvc/getMsrstnAcctoRDyrg"
)


def test_airkorea(*, emit: bool = True) -> ApiResult:
    raw_key = load_environment()["DATA_GO_KR_API_KEY"]
    if not raw_key:
        result = ApiResult(
            name="AirKorea",
            success=False,
            error_code="MISSING_KEY",
            message="DATA_GO_KR_API_KEY가 없습니다.",
        )
    else:
        query_date = (
            datetime.now(ZoneInfo("Asia/Seoul")).date() - timedelta(days=1)
        ).strftime("%Y%m%d")
        key = normalize_key(raw_key)
        response, request_error = safe_get(
            "AirKorea",
            AIRKOREA_URL,
            {
                "serviceKey": key,
                "returnType": "json",
                "numOfRows": 1,
                "pageNo": 1,
                "inqBginDt": query_date,
                "inqEndDt": query_date,
            },
        )
        result = request_error or public_data_result(
            "AirKorea", response, raw_key, key
        )

    if emit:
        print_api_result("AirKorea", result)
    return result


if __name__ == "__main__":
    outcome = test_airkorea()
    raise SystemExit(0 if outcome.success else 1)