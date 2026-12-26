from __future__ import annotations

from api_test_utils import load_environment


def check_environment(*, emit: bool = True) -> dict[str, bool]:
    keys = load_environment()
    status = {name: bool(value) for name, value in keys.items()}
    if emit:
        for name in ("DATA_GO_KR_API_KEY", "KMA_API_KEY"):
            print(f"{name}: {'OK' if status[name] else 'MISSING'}")
    return status


if __name__ == "__main__":
    result = check_environment()
    raise SystemExit(0 if all(result.values()) else 1)