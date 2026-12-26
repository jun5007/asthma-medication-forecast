from __future__ import annotations

from test_airkorea_api import test_airkorea
from test_env import check_environment
from test_hira_api import test_hira
from test_kma_api import test_kma_asos_daily_range, test_kma_station


def main() -> int:
    env_status = check_environment(emit=False)
    hira = test_hira(emit=False)
    airkorea = test_airkorea(emit=False)
    kma_station = test_kma_station(emit=False)
    kma_asos = test_kma_asos_daily_range(emit=False)

    api_results = (hira, airkorea, kma_station, kma_asos)
    connected = sum(result.success for result in api_results)

    print("=" * 32)
    print("공공데이터 API 연결 테스트")
    print("=" * 32)
    print()
    print("ENV")
    print(
        f"DATA_GO_KR_API_KEY : "
        f"{'OK' if env_status['DATA_GO_KR_API_KEY'] else 'MISSING'}"
    )
    print(
        f"KMA_API_KEY        : "
        f"{'OK' if env_status['KMA_API_KEY'] else 'MISSING'}"
    )
    print()
    for label, result in (
        ("HIRA", hira),
        ("AirKorea", airkorea),
        ("KMA Station", kma_station),
        ("KMA ASOS", kma_asos),
    ):
        state = "SUCCESS" if result.success else "FAILED"
        print(f"{label:<11} : {state}")
        if not result.success:
            print(
                f"{'':<11}   {result.error_code} - {result.message}"
            )
    print()
    print(f"{connected} / 4 APIs connected successfully.")

    env_ok = all(env_status.values())
    return 0 if env_ok and connected == 4 else 1


if __name__ == "__main__":
    raise SystemExit(main())