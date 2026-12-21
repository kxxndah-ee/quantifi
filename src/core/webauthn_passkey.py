"""
WebAuthn / Passkey (iPhone Face ID & Touch ID) cryptographic verification and storage.
Implements pure-Python NIST P-256 (secp256r1) ES256 ECDSA signature verification with
zero external crypto dependencies, supporting both local SQLite persistence and
Streamlit Cloud `st.secrets["PASSKEY_CREDENTIALS"]` persistence across redeploys.
"""

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from src.database.models import get_db_connection, get_now_kst, init_db

AUTH_SESSION_TTL_HOURS = 9
AUTH_SESSION_TTL_SECONDS = AUTH_SESSION_TTL_HOURS * 3600
AUTH_COOKIE_NAME = "quantifi_auth_session"


def get_server_boot_id() -> str:
    """
    Returns a cryptographically random ID scoped strictly to the current server OS process.
    Survives normal page refreshes/WebSocket reconnects, but resets on every server reboot/restart
    so rebooting the app immediately invalidates all prior session cookies/tokens.
    """
    boot_id = os.environ.get("_QUANTIFI_SERVER_BOOT_ID")
    if not boot_id:
        boot_id = secrets.token_hex(16)
        os.environ["_QUANTIFI_SERVER_BOOT_ID"] = boot_id
    return boot_id

# NIST P-256 (secp256r1) domain parameters (FIPS 186-4)
_P256_P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
_P256_A = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFC
_P256_B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
_P256_N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
_P256_GX = 0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296
_P256_GY = 0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5

_P256_SPKI_PREFIX = bytes.fromhex(
    "3059301306072a8648ce3d020106082a8648ce3d030107034200"
)


def b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def b64url_decode(text: str) -> bytes:
    s = str(text or "").strip()
    pad = "=" * ((4 - len(s) % 4) % 4)
    return base64.urlsafe_b64decode(s + pad)


def generate_challenge(num_bytes: int = 32) -> str:
    return b64url_encode(secrets.token_bytes(num_bytes))


def is_on_p256_curve(x: int, y: int) -> bool:
    if not (0 < x < _P256_P and 0 < y < _P256_P):
        return False
    lhs = (y * y) % _P256_P
    rhs = (pow(x, 3, _P256_P) + (_P256_A * x) + _P256_B) % _P256_P
    return lhs == rhs


def _point_add(
    p1: Optional[Tuple[int, int]],
    p2: Optional[Tuple[int, int]],
) -> Optional[Tuple[int, int]]:
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % _P256_P == 0:
            return None
        lam = ((3 * x1 * x1 + _P256_A) * pow((2 * y1) % _P256_P, -1, _P256_P)) % _P256_P
    else:
        lam = ((y2 - y1) * pow((x2 - x1) % _P256_P, -1, _P256_P)) % _P256_P
    x3 = (lam * lam - x1 - x2) % _P256_P
    y3 = (lam * (x1 - x3) - y1) % _P256_P
    return (x3, y3)


def _scalar_mult(k: int, point: Tuple[int, int]) -> Optional[Tuple[int, int]]:
    k = k % _P256_N
    if k == 0:
        return None
    result: Optional[Tuple[int, int]] = None
    addend: Optional[Tuple[int, int]] = point
    while k > 0:
        if k & 1:
            result = _point_add(result, addend)
        addend = _point_add(addend, addend)
        k >>= 1
    return result


def parse_spki_p256_public_key(spki_bytes: bytes) -> Tuple[int, int]:
    """
    Parses a browser WebAuthn `response.getPublicKey()` SubjectPublicKeyInfo (DER)
    or raw 65-byte uncompressed SEC1 point into validated P-256 coordinates `(x, y)`.
    """
    raw_point: Optional[bytes] = None
    if len(spki_bytes) == 91 and spki_bytes.startswith(_P256_SPKI_PREFIX):
        raw_point = spki_bytes[len(_P256_SPKI_PREFIX):]
    elif len(spki_bytes) == 65 and spki_bytes[0] == 0x04:
        raw_point = spki_bytes
    else:
        # Locate BIT STRING (0x03, 0x42, 0x00, 0x04) inside DER SPKI
        marker = b"\x03\x42\x00\x04"
        idx = spki_bytes.find(marker)
        if idx != -1 and idx + 3 + 65 <= len(spki_bytes):
            raw_point = spki_bytes[idx + 3: idx + 3 + 65]

    if raw_point is None or len(raw_point) != 65 or raw_point[0] != 0x04:
        raise ValueError("Unsupported or invalid P-256 public key format.")

    x = int.from_bytes(raw_point[1:33], "big")
    y = int.from_bytes(raw_point[33:65], "big")
    if not is_on_p256_curve(x, y):
        raise ValueError("Public key point is not on the NIST P-256 curve.")
    return x, y


def parse_der_ecdsa_signature(der_sig: bytes) -> Tuple[int, int]:
    """Parses an ASN.1 DER encoded ECDSA signature into `(r, s)` integers."""
    if len(der_sig) < 8 or der_sig[0] != 0x30:
        raise ValueError("Invalid DER signature header.")

    pos = 1
    seq_len = der_sig[pos]
    pos += 1
    if seq_len & 0x80:
        n_len_bytes = seq_len & 0x7F
        if n_len_bytes == 0 or pos + n_len_bytes > len(der_sig):
            raise ValueError("Invalid DER sequence length.")
        seq_len = int.from_bytes(der_sig[pos:pos + n_len_bytes], "big")
        pos += n_len_bytes

    if pos + seq_len > len(der_sig):
        raise ValueError("Truncated DER signature.")

    if der_sig[pos] != 0x02:
        raise ValueError("Missing DER integer tag for r.")
    pos += 1
    r_len = der_sig[pos]
    pos += 1
    r_bytes = der_sig[pos:pos + r_len]
    pos += r_len

    if pos >= len(der_sig) or der_sig[pos] != 0x02:
        raise ValueError("Missing DER integer tag for s.")
    pos += 1
    s_len = der_sig[pos]
    pos += 1
    s_bytes = der_sig[pos:pos + s_len]

    r = int.from_bytes(r_bytes, "big")
    s = int.from_bytes(s_bytes, "big")
    if not (1 <= r < _P256_N and 1 <= s < _P256_N):
        raise ValueError("Signature integers out of P-256 range.")
    return r, s


def verify_es256_signature(
    x: int,
    y: int,
    message: bytes,
    der_signature: bytes,
) -> bool:
    """Verifies an ES256 (ECDSA-SHA256 on NIST P-256) signature."""
    if not is_on_p256_curve(x, y):
        return False
    try:
        r, s = parse_der_ecdsa_signature(der_signature)
    except ValueError:
        return False

    digest = hashlib.sha256(message).digest()
    z = int.from_bytes(digest, "big")
    w = pow(s, -1, _P256_N)
    u1 = (z * w) % _P256_N
    u2 = (r * w) % _P256_N

    p1 = _scalar_mult(u1, (_P256_GX, _P256_GY))
    p2 = _scalar_mult(u2, (x, y))
    pt = _point_add(p1, p2)
    if pt is None:
        return False
    return (pt[0] % _P256_N) == r


def _extract_origin_hostname(origin: str) -> str:
    parsed = urlparse(str(origin or "").strip())
    if parsed.scheme not in ("https", "http"):
        return ""
    host = (parsed.hostname or "").strip().lower()
    if parsed.scheme == "http" and host not in ("localhost", "127.0.0.1"):
        return ""
    return host


def verify_registration_payload(
    payload: Dict[str, Any],
    expected_challenge: str,
) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Validates a browser WebAuthn registration response and extracts the P-256 credential."""
    if not expected_challenge:
        return False, None, "등록 챌린지가 만료되었습니다. 다시 시도해 주세요."

    try:
        cred_id = str(payload.get("credential_id") or "").strip()
        spki_b64 = str(payload.get("public_key_spki") or "").strip()
        client_data_b64 = str(payload.get("client_data_json") or "").strip()
        label = str(payload.get("label") or "iPhone Face ID").strip()[:60]

        if not cred_id or not spki_b64 or not client_data_b64:
            return False, None, "Face ID 공개키 데이터가 불완전합니다."

        client_data_raw = b64url_decode(client_data_b64)
        client_data = json.loads(client_data_raw.decode("utf-8"))

        if client_data.get("type") != "webauthn.create":
            return False, None, "잘못된 WebAuthn 등록 유형입니다."
        if client_data.get("challenge") != expected_challenge:
            return False, None, "등록 보안 챌린지가 일치하지 않습니다."

        rp_id = _extract_origin_hostname(client_data.get("origin", ""))
        if not rp_id:
            return False, None, "유효하지 않은 보안 도메인(HTTPS)입니다."

        spki_bytes = b64url_decode(spki_b64)
        x, y = parse_spki_p256_public_key(spki_bytes)

        cred_record = {
            "credential_id": cred_id,
            "x_hex": f"{x:064x}",
            "y_hex": f"{y:064x}",
            "rp_id": rp_id,
            "label": label,
            "created_at": get_now_kst().strftime("%Y-%m-%d %H:%M:%S"),
        }
        return True, cred_record, "Face ID 기기 등록 검증 성공"
    except Exception as e:
        return False, None, f"Face ID 등록 검증 실패: {e}"


def verify_authentication_payload(
    payload: Dict[str, Any],
    expected_challenge: str,
    registered_credentials: List[Dict[str, Any]],
) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Cryptographically verifies a WebAuthn assertion (Face ID login) against stored P-256 keys."""
    if not expected_challenge:
        return False, None, "인증 챌린지가 만료되었습니다. 다시 시도해 주세요."
    if not registered_credentials:
        return False, None, "등록된 Face ID 기기가 없습니다. 비밀번호로 로그인 후 기기를 먼저 등록해 주세요."

    try:
        cred_id = str(payload.get("credential_id") or "").strip()
        client_data_b64 = str(payload.get("client_data_json") or "").strip()
        auth_data_b64 = str(payload.get("authenticator_data") or "").strip()
        sig_b64 = str(payload.get("signature") or "").strip()

        if not (cred_id and client_data_b64 and auth_data_b64 and sig_b64):
            return False, None, "Face ID 인증 응답 데이터가 누락되었습니다."

        matched_cred = next(
            (c for c in registered_credentials if str(c.get("credential_id", "")).strip() == cred_id),
            None,
        )
        if matched_cred is None:
            return False, None, "이 서버에 등록되지 않은 Face ID 기기입니다."

        client_data_raw = b64url_decode(client_data_b64)
        client_data = json.loads(client_data_raw.decode("utf-8"))

        if client_data.get("type") != "webauthn.get":
            return False, None, "잘못된 WebAuthn 인증 유형입니다."
        if client_data.get("challenge") != expected_challenge:
            return False, None, "보안 챌린지가 일치하지 않습니다. 다시 시도해 주세요."

        origin_host = _extract_origin_hostname(client_data.get("origin", ""))
        if not origin_host:
            return False, None, "허용되지 않은 Origin입니다."

        auth_data = b64url_decode(auth_data_b64)
        if len(auth_data) < 37:
            return False, None, "authenticatorData 길이가 올바르지 않습니다."

        rp_id_hash = auth_data[:32]
        expected_rp_id = str(matched_cred.get("rp_id") or origin_host).strip().lower()
        valid_rp_hashes = {
            hashlib.sha256(origin_host.encode("utf-8")).digest(),
            hashlib.sha256(expected_rp_id.encode("utf-8")).digest(),
        }
        if rp_id_hash not in valid_rp_hashes:
            return False, None, "도메인(rpId) 검증에 실패했습니다."

        flags = auth_data[32]
        user_present = bool(flags & 0x01)
        user_verified = bool(flags & 0x04)
        if not (user_present and user_verified):
            return False, None, "생체 인증(Face ID) 확인 플래그가 충족되지 않았습니다."

        client_data_hash = hashlib.sha256(client_data_raw).digest()
        signed_data = auth_data + client_data_hash

        x = int(str(matched_cred["x_hex"]), 16)
        y = int(str(matched_cred["y_hex"]), 16)
        sig_bytes = b64url_decode(sig_b64)

        if not verify_es256_signature(x, y, signed_data, sig_bytes):
            return False, None, "Face ID 전자서명 검증에 실패했습니다."

        return True, matched_cred, "Face ID 인증 성공"
    except Exception as e:
        return False, None, f"Face ID 인증 검증 오류: {e}"


def _parse_credentials_json(raw_val: Any) -> List[Dict[str, Any]]:
    if not raw_val:
        return []
    try:
        parsed = json.loads(raw_val) if isinstance(raw_val, str) else raw_val
        if isinstance(parsed, dict):
            parsed = [parsed]
        if not isinstance(parsed, list):
            return []
        valid: List[Dict[str, Any]] = []
        for item in parsed:
            if isinstance(item, dict) and item.get("credential_id") and item.get("x_hex") and item.get("y_hex"):
                valid.append({
                    "credential_id": str(item["credential_id"]).strip(),
                    "x_hex": str(item["x_hex"]).strip(),
                    "y_hex": str(item["y_hex"]).strip(),
                    "rp_id": str(item.get("rp_id") or "").strip(),
                    "label": str(item.get("label") or "Face ID 기기").strip(),
                    "created_at": str(item.get("created_at") or "").strip(),
                    "source": "secrets",
                })
        return valid
    except Exception:
        return []


def load_registered_credentials(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Loads registered Passkey credentials from both Streamlit Secrets (`PASSKEY_CREDENTIALS`)
    and local SQLite (`webauthn_credentials`), deduplicated by `credential_id`.
    """
    merged: Dict[str, Dict[str, Any]] = {}

    # 1. Streamlit Secrets / Environment Variable (survives Streamlit Cloud redeploys)
    env_raw = os.environ.get("PASSKEY_CREDENTIALS")
    if env_raw:
        for c in _parse_credentials_json(env_raw):
            merged[c["credential_id"]] = c

    try:
        import streamlit as st
        if hasattr(st, "secrets") and "PASSKEY_CREDENTIALS" in st.secrets:
            for c in _parse_credentials_json(st.secrets["PASSKEY_CREDENTIALS"]):
                merged[c["credential_id"]] = c
    except Exception:
        pass

    # 2. Local SQLite table
    conn = None
    try:
        conn = get_db_connection(db_path) if db_path else get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT credential_id, x_hex, y_hex, rp_id, label, created_at
            FROM webauthn_credentials
            ORDER BY created_at DESC
            """
        )
        for r in cursor.fetchall():
            cid = str(r["credential_id"]).strip()
            if cid and cid not in merged:
                merged[cid] = {
                    "credential_id": cid,
                    "x_hex": str(r["x_hex"]).strip(),
                    "y_hex": str(r["y_hex"]).strip(),
                    "rp_id": str(r["rp_id"] or "").strip(),
                    "label": str(r["label"] or "Face ID 기기").strip(),
                    "created_at": str(r["created_at"] or "").strip(),
                    "source": "sqlite",
                }
    except Exception:
        pass
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    return list(merged.values())


def save_registered_credential(cred: Dict[str, Any], db_path: Optional[str] = None) -> None:
    """Persists a verified WebAuthn credential into local SQLite."""
    if db_path:
        init_db(db_path)
        conn = get_db_connection(db_path)
    else:
        init_db()
        conn = get_db_connection()

    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT OR REPLACE INTO webauthn_credentials
                (credential_id, x_hex, y_hex, rp_id, label, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                str(cred["credential_id"]).strip(),
                str(cred["x_hex"]).strip(),
                str(cred["y_hex"]).strip(),
                str(cred.get("rp_id") or "").strip(),
                str(cred.get("label") or "iPhone Face ID").strip(),
                str(cred.get("created_at") or get_now_kst().strftime("%Y-%m-%d %H:%M:%S")),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def delete_registered_credentials(db_path: Optional[str] = None) -> int:
    """Deletes all locally stored SQLite WebAuthn credentials."""
    conn = None
    try:
        conn = get_db_connection(db_path) if db_path else get_db_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM webauthn_credentials")
        deleted = cursor.rowcount
        conn.commit()
        return int(deleted or 0)
    except Exception:
        return 0
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def format_secrets_toml_snippet(creds: List[Dict[str, Any]]) -> str:
    """Formats credentials as a single-line TOML entry for Streamlit Cloud Settings > Secrets."""
    compact = [
        {
            "credential_id": c["credential_id"],
            "x_hex": c["x_hex"],
            "y_hex": c["y_hex"],
            "rp_id": c.get("rp_id", ""),
            "label": c.get("label", "iPhone Face ID"),
            "created_at": c.get("created_at", ""),
        }
        for c in creds
    ]
    raw_json = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
    escaped = raw_json.replace("\\", "\\\\").replace("'", "\\'")
    return f"PASSKEY_CREDENTIALS = '{escaped}'"


def _derive_session_signing_key(secret_password: str, boot_id: Optional[str] = None) -> bytes:
    eff_boot = str(boot_id if boot_id is not None else get_server_boot_id()).strip()
    return hashlib.sha256(
        f"quantifi-session-v2:{str(secret_password or '').strip()}:{eff_boot}".encode("utf-8")
    ).digest()


def create_auth_session_token(
    secret_password: str,
    ttl_seconds: int = AUTH_SESSION_TTL_SECONDS,
    now_ts: Optional[int] = None,
    boot_id: Optional[str] = None,
) -> Tuple[str, int]:
    """
    Creates an HMAC-SHA256 signed session token valid for `ttl_seconds` (default: 9 hours).
    Bound to both `secret_password` and the current server process `boot_id`, so changing
    APP_PASSWORD or rebooting the server immediately invalidates all existing sessions.
    """
    iat = int(now_ts if now_ts is not None else time.time())
    exp = iat + max(60, int(ttl_seconds))
    body = f"v2.{iat}.{exp}"
    key = _derive_session_signing_key(secret_password, boot_id=boot_id)
    sig = hmac.new(key, body.encode("ascii"), hashlib.sha256).digest()
    token = f"{body}.{b64url_encode(sig)}"
    return token, exp


def verify_auth_session_token(
    token: Optional[str],
    secret_password: str,
    now_ts: Optional[int] = None,
    max_ttl_seconds: int = AUTH_SESSION_TTL_SECONDS,
    boot_id: Optional[str] = None,
) -> Tuple[bool, Optional[int]]:
    """
    Verifies an HMAC-SHA256 signed session token bound to the current server boot ID
    and enforces strict 9-hour expiration.
    Returns `(is_valid, exp_timestamp)`.
    """
    if not token or not isinstance(token, str):
        return False, None
    parts = token.strip().split(".")
    if len(parts) != 4 or parts[0] != "v2":
        return False, None
    try:
        iat = int(parts[1])
        exp = int(parts[2])
        provided_sig = parts[3]
    except ValueError:
        return False, None

    now = int(now_ts if now_ts is not None else time.time())
    if exp <= now:
        return False, None
    if iat > now + 60:
        return False, None
    if (exp - iat) > (int(max_ttl_seconds) + 60):
        return False, None

    body = f"v2.{iat}.{exp}"
    key = _derive_session_signing_key(secret_password, boot_id=boot_id)
    expected_sig = b64url_encode(hmac.new(key, body.encode("ascii"), hashlib.sha256).digest())
    if not hmac.compare_digest(provided_sig, expected_sig):
        return False, None
    return True, exp
