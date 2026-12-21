import hashlib
import json
import os
import secrets
import tempfile
import unittest
from unittest.mock import patch

from src.core.webauthn_passkey import (
    _P256_GX,
    _P256_GY,
    _P256_N,
    _P256_SPKI_PREFIX,
    _scalar_mult,
    b64url_encode,
    delete_registered_credentials,
    format_secrets_toml_snippet,
    generate_challenge,
    is_on_p256_curve,
    load_registered_credentials,
    parse_spki_p256_public_key,
    save_registered_credential,
    verify_authentication_payload,
    verify_es256_signature,
    verify_registration_payload,
)


def _encode_der_int(val: int) -> bytes:
    raw = val.to_bytes((val.bit_length() + 7) // 8 or 1, "big")
    if raw[0] & 0x80:
        raw = b"\x00" + raw
    return bytes([0x02, len(raw)]) + raw


def _sign_es256_for_test(priv_d: int, message: bytes) -> bytes:
    z = int.from_bytes(hashlib.sha256(message).digest(), "big")
    while True:
        k = secrets.randbelow(_P256_N - 1) + 1
        pt = _scalar_mult(k, (_P256_GX, _P256_GY))
        if pt is None:
            continue
        r = pt[0] % _P256_N
        if r == 0:
            continue
        s = (pow(k, -1, _P256_N) * (z + r * priv_d)) % _P256_N
        if s == 0:
            continue
        body = _encode_der_int(r) + _encode_der_int(s)
        return bytes([0x30, len(body)]) + body


def _make_test_p256_keypair():
    priv_d = secrets.randbelow(_P256_N - 1) + 1
    pub_x, pub_y = _scalar_mult(priv_d, (_P256_GX, _P256_GY))
    spki = _P256_SPKI_PREFIX + b"\x04" + pub_x.to_bytes(32, "big") + pub_y.to_bytes(32, "big")
    return priv_d, pub_x, pub_y, spki


class TestFaceIDWebAuthnPasskey(unittest.TestCase):
    def test_p256_es256_sign_and_verify(self):
        priv_d, pub_x, pub_y, spki = _make_test_p256_keypair()
        self.assertTrue(is_on_p256_curve(pub_x, pub_y))
        px, py = parse_spki_p256_public_key(spki)
        self.assertEqual((px, py), (pub_x, pub_y))

        msg = b"quantifi-faceid-test-message"
        sig = _sign_es256_for_test(priv_d, msg)
        self.assertTrue(verify_es256_signature(pub_x, pub_y, msg, sig))
        self.assertFalse(verify_es256_signature(pub_x, pub_y, msg + b"x", sig))

    def test_registration_and_authentication_end_to_end(self):
        priv_d, pub_x, pub_y, spki = _make_test_p256_keypair()
        cred_id = b64url_encode(b"iphone-faceid-cred-001")
        origin = "https://quantifi.streamlit.app"
        rp_id = "quantifi.streamlit.app"

        # 1. Registration
        reg_ch = generate_challenge()
        reg_client_data = json.dumps({
            "type": "webauthn.create",
            "challenge": reg_ch,
            "origin": origin,
        }).encode("utf-8")
        ok_reg, cred_rec, _ = verify_registration_payload(
            {
                "credential_id": cred_id,
                "public_key_spki": b64url_encode(spki),
                "client_data_json": b64url_encode(reg_client_data),
                "label": "iPhone Face ID",
            },
            expected_challenge=reg_ch,
        )
        self.assertTrue(ok_reg)
        self.assertIsNotNone(cred_rec)
        self.assertEqual(cred_rec["rp_id"], rp_id)

        # Wrong registration challenge rejected
        ok_bad_reg, _, _ = verify_registration_payload(
            {
                "credential_id": cred_id,
                "public_key_spki": b64url_encode(spki),
                "client_data_json": b64url_encode(reg_client_data),
            },
            expected_challenge=generate_challenge(),
        )
        self.assertFalse(ok_bad_reg)

        # 2. Authentication (Face ID assertion)
        auth_ch = generate_challenge()
        auth_client_data = json.dumps({
            "type": "webauthn.get",
            "challenge": auth_ch,
            "origin": origin,
        }).encode("utf-8")
        rp_hash = hashlib.sha256(rp_id.encode("utf-8")).digest()
        flags_up_uv = bytes([0x05])  # UP (0x01) + UV (0x04)
        sign_count = (1).to_bytes(4, "big")
        auth_data = rp_hash + flags_up_uv + sign_count
        signed_bytes = auth_data + hashlib.sha256(auth_client_data).digest()
        sig = _sign_es256_for_test(priv_d, signed_bytes)

        auth_payload = {
            "credential_id": cred_id,
            "client_data_json": b64url_encode(auth_client_data),
            "authenticator_data": b64url_encode(auth_data),
            "signature": b64url_encode(sig),
        }
        ok_auth, matched, _ = verify_authentication_payload(auth_payload, auth_ch, [cred_rec])
        self.assertTrue(ok_auth)
        self.assertEqual(matched["credential_id"], cred_id)

        # Replay with rotated challenge rejected
        ok_replay, _, _ = verify_authentication_payload(auth_payload, generate_challenge(), [cred_rec])
        self.assertFalse(ok_replay)

        # Missing UV flag (not biometrically verified) rejected
        auth_data_no_uv = rp_hash + bytes([0x01]) + sign_count
        sig_no_uv = _sign_es256_for_test(priv_d, auth_data_no_uv + hashlib.sha256(auth_client_data).digest())
        ok_no_uv, _, _ = verify_authentication_payload(
            {
                "credential_id": cred_id,
                "client_data_json": b64url_encode(auth_client_data),
                "authenticator_data": b64url_encode(auth_data_no_uv),
                "signature": b64url_encode(sig_no_uv),
            },
            auth_ch,
            [cred_rec],
        )
        self.assertFalse(ok_no_uv)

        # Wrong RP ID hash rejected
        bad_rp_data = hashlib.sha256(b"evil.example.com").digest() + flags_up_uv + sign_count
        sig_bad_rp = _sign_es256_for_test(priv_d, bad_rp_data + hashlib.sha256(auth_client_data).digest())
        ok_bad_rp, _, _ = verify_authentication_payload(
            {
                "credential_id": cred_id,
                "client_data_json": b64url_encode(auth_client_data),
                "authenticator_data": b64url_encode(bad_rp_data),
                "signature": b64url_encode(sig_bad_rp),
            },
            auth_ch,
            [cred_rec],
        )
        self.assertFalse(ok_bad_rp)

    def test_sqlite_and_secrets_credential_storage(self):
        _, pub_x, pub_y, _ = _make_test_p256_keypair()
        cred = {
            "credential_id": "cred_local_123",
            "x_hex": f"{pub_x:064x}",
            "y_hex": f"{pub_y:064x}",
            "rp_id": "quantifi.streamlit.app",
            "label": "iPhone Face ID",
            "created_at": "2026-12-16 11:59:00",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = os.path.join(tmpdir, "test_webauthn.db")
            save_registered_credential(cred, db_path=db_file)
            loaded = load_registered_credentials(db_path=db_file)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["credential_id"], "cred_local_123")

            snippet = format_secrets_toml_snippet(loaded)
            self.assertTrue(snippet.startswith("PASSKEY_CREDENTIALS = '"))
            self.assertIn("cred_local_123", snippet)

            # Verify env/secrets loader merges without duplicate
            raw_json = json.dumps([cred])
            with patch.dict(os.environ, {"PASSKEY_CREDENTIALS": raw_json}):
                merged = load_registered_credentials(db_path=db_file)
                self.assertEqual(len(merged), 1)
                self.assertEqual(merged[0]["source"], "secrets")

            deleted = delete_registered_credentials(db_path=db_file)
            self.assertEqual(deleted, 1)

    def test_faceid_ui_and_app_wiring(self):
        root = os.path.dirname(os.path.dirname(__file__))
        ui_path = os.path.join(root, "src", "ui", "faceid_auth.py")
        with open(ui_path, "r", encoding="utf-8") as f:
            ui_txt = f.read()
        self.assertIn("isolate_styles=False", ui_txt)
        self.assertIn('autocomplete = "username"', ui_txt)
        self.assertIn('autocomplete = "current-password"', ui_txt)
        self.assertIn("navigator.credentials.get", ui_txt)
        self.assertIn("navigator.credentials.create", ui_txt)

        app_path = os.path.join(root, "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            app_txt = f.read()
        self.assertIn("render_faceid_login_gate", app_txt)
        self.assertIn("render_faceid_register_widget", app_txt)
        self.assertIn("verify_authentication_payload", app_txt)
        self.assertIn("Face ID / 생체인증 설정", app_txt)
        self.assertIn("AUTH_SESSION_TTL_SECONDS", app_txt)
        self.assertIn("sync_auth_session_cookie", app_txt)

    def test_nine_hour_auth_session_token_and_reboot_invalidation(self):
        from src.core.webauthn_passkey import (
            AUTH_SESSION_TTL_HOURS,
            AUTH_SESSION_TTL_SECONDS,
            create_auth_session_token,
            verify_auth_session_token,
        )

        self.assertEqual(AUTH_SESSION_TTL_HOURS, 9)
        self.assertEqual(AUTH_SESSION_TTL_SECONDS, 32400)

        t0 = 1_700_000_000
        tok, exp = create_auth_session_token("my_secret_pw", now_ts=t0, boot_id="boot_A")
        self.assertEqual(exp, t0 + 32400)
        self.assertTrue(tok.startswith("v2."))

        # Valid within 9 hours on the SAME server boot (e.g., 8h 59m 59s later)
        ok_before, parsed_exp = verify_auth_session_token(tok, "my_secret_pw", now_ts=t0 + 32399, boot_id="boot_A")
        self.assertTrue(ok_before)
        self.assertEqual(parsed_exp, exp)

        # Expired at exactly 9 hours (auto-logout)
        ok_at_9h, _ = verify_auth_session_token(tok, "my_secret_pw", now_ts=t0 + 32400, boot_id="boot_A")
        self.assertFalse(ok_at_9h)

        # Server reboot changes boot_id -> immediately logs out even 1 second after login
        ok_after_reboot, _ = verify_auth_session_token(tok, "my_secret_pw", now_ts=t0 + 1, boot_id="boot_B")
        self.assertFalse(ok_after_reboot)

        # Wrong password invalidates old tokens immediately
        ok_wrong_pw, _ = verify_auth_session_token(tok, "changed_pw", now_ts=t0 + 100, boot_id="boot_A")
        self.assertFalse(ok_wrong_pw)

        # Tampered expiry timestamp fails HMAC verification
        parts = tok.split(".")
        tampered = f"v2.{parts[1]}.{int(parts[2]) + 3600}.{parts[3]}"
        ok_tampered, _ = verify_auth_session_token(tampered, "my_secret_pw", now_ts=t0 + 100, boot_id="boot_A")
        self.assertFalse(ok_tampered)


if __name__ == "__main__":
    unittest.main()
