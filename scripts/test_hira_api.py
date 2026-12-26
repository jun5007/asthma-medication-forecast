from __future__ import annotations

from api_test_utils import (
    ApiResult,
    load_environment,
    normalize_key,
    print_api_result,
    public_data_result,
    safe_get,
)


HIRA_URL = (
    "https://apis.data.go.kr/B551182/"
    "msupUserInfoService1.2/getAtcStp4AreaList1.2"
)


def test_hira(*, emit: bool = True) -> ApiResult:
    raw_key = load_environment()["DATA_GO_KR_API_KEY"]
    if not raw_key:
        result = ApiResult(
            name="HIRA",
            success=False,
            error_code="MISSING_KEY",
            message="DATA_GO_KR_API_KEY가 없습니다.",
        )
    else:
        key = normalize_key(raw_key)
        response, request_error = safe_get(
            "HIRA",
            HIRA_URL,
            {
                "ServiceKey": key,
                "numOfRows": 1,
                "pageNo": 1,
                "diagYm": "202401",
                "atcStep4Cd": "N06D",
                "insupTp": "0",
                "cpmdPrscTp": "01",
                "sidoCd": "110000",
                "sgguCd": "110001",
            },
        )
        result = request_error or public_data_result(
            "HIRA", response, raw_key, key
        )

    if emit:
        print_api_result("HIRA", result)
    return result


if __name__ == "__main__":
    outcome = test_hira()
    raise SystemExit(0 if outcome.success else 1)