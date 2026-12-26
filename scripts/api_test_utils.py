from __future__ import annotations

import os
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

import requests
from dotenv import load_dotenv


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"
SUCCESS_CODES = {"0", "00", "0000", "NORMAL_SERVICE", "NORMAL SERVICE"}


@dataclass(frozen=True)
class ApiResult:
    name: str
    success: bool
    http_status: int | None = None
    error_code: str = ""
    message: str = ""


def load_environment() -> dict[str, str]:
    load_dotenv(dotenv_path=ENV_PATH, override=False)
    return {
        "DATA_GO_KR_API_KEY": os.getenv("DATA_GO_KR_API_KEY", "").strip(),
        "KMA_API_KEY": os.getenv("KMA_API_KEY", "").strip(),
    }


def normalize_key(value: str) -> str:
    # requests encodes query parameters. Decode a portal-provided encoded key once
    # so that percent signs are not encoded a second time.
    return unquote(value) if "%" in value else value


def redact(text: str, *secrets: str, preserve_lines: bool = False) -> str:
    cleaned = text or ""
    for secret in secrets:
        if not secret:
            continue
        variants = {
            secret,
            unquote(secret),
            quote(unquote(secret), safe=""),
        }
        for variant in variants:
            if variant:
                cleaned = cleaned.replace(variant, "[REDACTED]")
    cleaned = re.sub(
        r"(?i)((?:serviceKey|authKey)\s*[=:]\s*)[^\s&]+",
        r"\1[REDACTED]",
        cleaned,
    )
    return cleaned[:4096] if preserve_lines else " ".join(cleaned.split())[:240]


def safe_get(
    name: str,
    url: str,
    params: dict[str, Any],
    *,
    timeout: int = 20,
) -> tuple[requests.Response | None, ApiResult | None]:
    try:
        response = requests.get(url, params=params, timeout=timeout)
        return response, None
    except requests.Timeout:
        return None, ApiResult(
            name=name,
            success=False,
            error_code="TIMEOUT",
            message="서버 응답 시간이 초과되었습니다.",
        )
    except requests.ConnectionError:
        return None, ApiResult(
            name=name,
            success=False,
            error_code="CONNECTION_ERROR",
            message="서버에 연결할 수 없습니다.",
        )
    except requests.RequestException:
        return None, ApiResult(
            name=name,
            success=False,
            error_code="REQUEST_ERROR",
            message="요청 처리 중 네트워크 오류가 발생했습니다.",
        )


def _json_header(payload: Any) -> tuple[str, str]:
    if not isinstance(payload, dict):
        return "", ""
    response = payload.get("response", payload)
    if not isinstance(response, dict):
        return "", ""
    header = response.get("header", response)
    if not isinstance(header, dict):
        return "", ""
    code = str(
        header.get("resultCode")
        or header.get("returnReasonCode")
        or header.get("errorCode")
        or ""
    ).strip()
    message = str(
        header.get("resultMsg")
        or header.get("returnAuthMsg")
        or header.get("errMsg")
        or header.get("errorMessage")
        or ""
    ).strip()
    return code, message


def _xml_header(text: str) -> tuple[str, str]:
    root = ET.fromstring(text)
    code = (
        root.findtext(".//resultCode")
        or root.findtext(".//returnReasonCode")
        or root.findtext(".//errorCode")
        or ""
    ).strip()
    message = (
        root.findtext(".//resultMsg")
        or root.findtext(".//returnAuthMsg")
        or root.findtext(".//errMsg")
        or root.findtext(".//errorMessage")
        or ""
    ).strip()
    return code, message


def public_data_result(
    name: str,
    response: requests.Response,
    *secrets: str,
) -> ApiResult:
    if response.status_code != 200:
        return ApiResult(
            name=name,
            success=False,
            http_status=response.status_code,
            error_code=f"HTTP_{response.status_code}",
            message="공공데이터 서버가 정상 HTTP 응답을 반환하지 않았습니다.",
        )

    code = ""
    message = ""
    try:
        code, message = _json_header(response.json())
    except (ValueError, TypeError):
        try:
            code, message = _xml_header(response.text)
        except ET.ParseError:
            return ApiResult(
                name=name,
                success=False,
                http_status=response.status_code,
                error_code="INVALID_RESPONSE",
                message="응답을 JSON 또는 XML로 해석할 수 없습니다.",
            )

    safe_message = redact(message, *secrets)
    if code.upper() in SUCCESS_CODES:
        return ApiResult(
            name=name,
            success=True,
            http_status=response.status_code,
            error_code=code,
            message=safe_message or "정상 응답",
        )

    return ApiResult(
        name=name,
        success=False,
        http_status=response.status_code,
        error_code=code or "UNKNOWN_API_ERROR",
        message=safe_message or "API가 오류 응답을 반환했습니다.",
    )


def print_api_result(label: str, result: ApiResult) -> None:
    print(f"[{label}]")
    if result.http_status is not None:
        print(f"HTTP: {result.http_status}")
    print(f"API connection: {'SUCCESS' if result.success else 'FAILED'}")
    if not result.success:
        print(f"Error: {result.error_code} - {result.message}")