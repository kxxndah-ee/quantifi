"""
iPhone Face ID & iOS iCloud Keychain AutoFill Login Component (Streamlit Components v2).
Mounts directly in Light DOM (`isolate_styles=False`) so:
1. iOS Safari / Chrome natively triggers iCloud Keychain + Face ID AutoFill via a real
   `<form>` with `autocomplete="username"` + `autocomplete="current-password"`.
2. Direct 1-tap iPhone Face ID Passkey (WebAuthn `PublicKeyCredential`) registration and
   authentication run natively within the user tap gesture.
"""

from typing import Any, Dict, List, Optional, Tuple
import streamlit as st

_LOGIN_HTML = '<div id="qf-auth-root" class="qf-auth-root"></div>'

_LOGIN_CSS = """
.qf-auth-root {
    width: 100%;
    max-width: 580px;
    margin: 56px auto 16px auto;
    box-sizing: border-box;
    font-family: -apple-system, BlinkMacSystemFont, "Apple SD Gothic Neo", "Malgun Gothic", "Segoe UI", sans-serif;
}
.qf-auth-card {
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-radius: 10px;
    padding: 26px 20px 20px 20px;
    box-shadow: none;
    box-sizing: border-box;
}
.qf-auth-title {
    text-align: center;
    font-size: 1.7rem;
    font-weight: 800;
    color: #0F172A;
    letter-spacing: -0.02em;
    margin: 2px 0 22px 0;
}
.qf-auth-sr-user {
    position: fixed;
    left: -9999px;
    top: 0;
    width: 1px;
    height: 1px;
    padding: 0;
    margin: 0;
    overflow: hidden;
    border: 0;
    opacity: 0;
    pointer-events: none;
}
.qf-auth-pw-wrap {
    position: relative;
    display: flex;
    align-items: center;
    margin-bottom: 16px;
}
.qf-auth-input {
    width: 100%;
    height: 44px;
    box-sizing: border-box;
    padding: 0 42px 0 14px;
    font-size: 16px;
    line-height: 42px;
    color: #0F172A;
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    outline: none;
    -webkit-appearance: none;
}
.qf-auth-input:focus {
    background: #FFFFFF;
    border-color: #1B4F72;
    box-shadow: 0 0 0 2px rgba(27, 79, 114, 0.14);
}
.qf-auth-eye-btn {
    position: absolute;
    right: 10px;
    top: 50%;
    transform: translateY(-50%);
    width: 28px;
    height: 28px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: transparent;
    border: none;
    color: #1E293B;
    cursor: pointer;
    padding: 0;
    border-radius: 4px;
}
.qf-auth-eye-btn:hover {
    color: #1B4F72;
}
.qf-auth-btn-primary {
    width: 100%;
    height: 44px;
    padding: 0 14px;
    font-size: 0.95rem;
    font-weight: 600;
    color: #FFFFFF;
    background: #1B4F72;
    border: 1px solid #1B4F72;
    border-radius: 8px;
    cursor: pointer;
    transition: background 0.15s ease, border-color 0.15s ease;
}
.qf-auth-btn-primary:hover {
    background: #154360;
    border-color: #154360;
}
.qf-auth-btn-primary:disabled {
    opacity: 0.65;
    cursor: wait;
}
.qf-auth-divider {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 14px 0 12px 0;
    color: #94A3B8;
    font-size: 0.76rem;
}
.qf-auth-divider::before,
.qf-auth-divider::after {
    content: "";
    flex: 1;
    height: 1px;
    background: #E2E8F0;
}
.qf-auth-btn-faceid {
    width: 100%;
    height: 42px;
    padding: 0 14px;
    font-size: 0.90rem;
    font-weight: 600;
    color: #1B4F72;
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    transition: background 0.15s ease, border-color 0.15s ease;
}
.qf-auth-btn-faceid:hover {
    background: #F1F5F9;
    border-color: #1B4F72;
}
.qf-auth-btn-faceid:disabled {
    opacity: 0.65;
    cursor: wait;
}
.qf-auth-msg {
    margin-top: 10px;
    padding: 9px 11px;
    border-radius: 6px;
    font-size: 0.82rem;
    line-height: 1.45;
    word-break: keep-all;
}
.qf-auth-msg.err {
    background: #FEF2F2;
    border: 1px solid #FECACA;
    color: #B91C1C;
}
.qf-auth-msg.info {
    background: #F0F9FF;
    border: 1px solid #BAE6FD;
    color: #0369A1;
}
.qf-auth-sink {
    display: none;
    width: 0;
    height: 0;
    border: 0;
}
"""

_LOGIN_JS = """
export default function(component) {
    const { data, setStateValue, parentElement } = component;
    const root = parentElement.querySelector("#qf-auth-root");
    if (!root || !data) return;

    function b64urlToBytes(str) {
        const clean = String(str || "").replace(/-/g, "+").replace(/_/g, "/");
        const pad = "=".repeat((4 - (clean.length % 4)) % 4);
        const bin = atob(clean + pad);
        const out = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
        return out;
    }

    function bytesToB64url(buf) {
        const bytes = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
        let bin = "";
        for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
        return btoa(bin).replace(/\\+/g, "-").replace(/\\//g, "_").replace(/=+$/g, "");
    }

    const challenge = String(data.challenge || "");
    const credIds = Array.isArray(data.credential_ids) ? data.credential_ids : [];
    const serverError = String(data.error_msg || "");
    const cookieName = String(data.cookie_name || "quantifi_auth_session");
    const clearStored = Boolean(data.clear_stored_token);
    const skipRestore = Boolean(data.skip_storage_restore);
    const supportsWebAuthn = Boolean(
        window.PublicKeyCredential && navigator.credentials && typeof navigator.credentials.get === "function"
    );

    if (clearStored) {
        try {
            const sec = window.location.protocol === "https:" ? "; Secure" : "";
            document.cookie = cookieName + "=; Path=/; Max-Age=0; SameSite=Lax" + sec;
        } catch (e) {}
        try {
            window.localStorage.removeItem(cookieName);
        } catch (e) {}
    } else if (!skipRestore && !root.__qfRestoreAttempted) {
        root.__qfRestoreAttempted = true;
        try {
            const savedTok = window.localStorage.getItem(cookieName);
            if (savedTok && savedTok.startsWith("v1.")) {
                setStateValue("auth_event", {
                    action: "restore_token",
                    token: savedTok,
                    nonce: "restore_" + String(Date.now()) + "_" + Math.random().toString(36).slice(2, 8),
                });
            }
        } catch (e) {}
    }

    // Preserve currently typed value across minor Streamlit rerenders
    const prevPwEl = root.querySelector("#qf-auth-pw");
    const prevPwVal = prevPwEl ? prevPwEl.value : "";

    root.innerHTML = "";

    const sink = document.createElement("iframe");
    sink.name = "qf-auth-sink";
    sink.className = "qf-auth-sink";
    sink.src = "about:blank";
    root.appendChild(sink);

    const card = document.createElement("div");
    card.className = "qf-auth-card";

    const title = document.createElement("div");
    title.className = "qf-auth-title";
    title.textContent = "Quantifi";
    card.appendChild(title);

    const form = document.createElement("form");
    form.id = "qf-auth-form";
    form.method = "post";
    form.action = "about:blank";
    form.target = "qf-auth-sink";
    form.autocomplete = "on";

    // Visually hidden username input paired with current-password for iOS Safari iCloud Keychain AutoFill
    const userInput = document.createElement("input");
    userInput.type = "text";
    userInput.name = "username";
    userInput.id = "qf-auth-user";
    userInput.value = "Quantifi";
    userInput.autocomplete = "username";
    userInput.readOnly = true;
    userInput.tabIndex = -1;
    userInput.setAttribute("aria-hidden", "true");
    userInput.className = "qf-auth-sr-user";
    form.appendChild(userInput);

    const pwWrap = document.createElement("div");
    pwWrap.className = "qf-auth-pw-wrap";

    const pwInput = document.createElement("input");
    pwInput.type = "password";
    pwInput.name = "password";
    pwInput.id = "qf-auth-pw";
    pwInput.className = "qf-auth-input";
    pwInput.autocomplete = "current-password";
    pwInput.setAttribute("aria-label", "접속 비밀번호");
    pwInput.placeholder = "";
    pwInput.enterKeyHint = "go";
    pwInput.required = true;
    if (prevPwVal) pwInput.value = prevPwVal;
    pwWrap.appendChild(pwInput);

    const eyeSvgShow = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M1 12s4-7 11-7 11 7 11 7-4 7-11 7-11-7-11-7z"></path><circle cx="12" cy="12" r="3"></circle></svg>';
    const eyeSvgHide = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-11-8-11-8a18.45 18.45 0 0 1 5.06-5.94M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19m-6.72-1.07a3 3 0 1 1-4.24-4.24"></path><line x1="1" y1="1" x2="23" y2="23"></line></svg>';
    const eyeBtn = document.createElement("button");
    eyeBtn.type = "button";
    eyeBtn.className = "qf-auth-eye-btn";
    eyeBtn.setAttribute("aria-label", "비밀번호 표시 전환");
    eyeBtn.innerHTML = eyeSvgShow;
    eyeBtn.onclick = () => {
        const isHidden = pwInput.type === "password";
        pwInput.type = isHidden ? "text" : "password";
        eyeBtn.innerHTML = isHidden ? eyeSvgHide : eyeSvgShow;
    };
    pwWrap.appendChild(eyeBtn);
    form.appendChild(pwWrap);

    const submitBtn = document.createElement("button");
    submitBtn.type = "submit";
    submitBtn.className = "qf-auth-btn-primary";
    submitBtn.textContent = "접속하기";
    form.appendChild(submitBtn);

    const msgSlot = document.createElement("div");

    function showMsg(text, kind) {
        msgSlot.innerHTML = "";
        if (!text) return;
        const box = document.createElement("div");
        box.className = "qf-auth-msg " + (kind || "info");
        box.textContent = text;
        msgSlot.appendChild(box);
    }

    if (serverError) {
        showMsg(serverError, "err");
    }

    form.onsubmit = () => {
        const val = String(pwInput.value || "").trim();
        if (!val) {
            showMsg("비밀번호를 입력해 주세요.", "err");
            return false;
        }
        submitBtn.disabled = true;
        submitBtn.textContent = "인증 확인 중...";
        setStateValue("auth_event", {
            action: "password",
            password: val,
            nonce: String(Date.now()) + "_" + Math.random().toString(36).slice(2, 8),
        });
        // Allow native form submit to hidden sink iframe so iOS Safari prompts '암호 저장'
        return true;
    };

    card.appendChild(form);

    // Direct 1-Tap Face ID Passkey login button (when registered on server)
    if (supportsWebAuthn && credIds.length > 0 && challenge) {
        const div = document.createElement("div");
        div.className = "qf-auth-divider";
        div.textContent = "또는";
        card.appendChild(div);

        const faceBtn = document.createElement("button");
        faceBtn.type = "button";
        faceBtn.className = "qf-auth-btn-faceid";
        faceBtn.textContent = "Face ID로 바로 로그인";
        faceBtn.onclick = async () => {
            faceBtn.disabled = true;
            faceBtn.textContent = "Face ID 확인 중...";
            showMsg("", "info");
            try {
                const allowCredentials = credIds.map((cid) => ({
                    type: "public-key",
                    id: b64urlToBytes(cid),
                    transports: ["internal", "hybrid"],
                }));
                const assertion = await navigator.credentials.get({
                    publicKey: {
                        challenge: b64urlToBytes(challenge),
                        rpId: window.location.hostname,
                        allowCredentials: allowCredentials,
                        userVerification: "required",
                        timeout: 60000,
                    },
                });
                if (!assertion || !assertion.response) {
                    throw new Error("Face ID 응답이 취소되었습니다.");
                }
                setStateValue("auth_event", {
                    action: "passkey_auth",
                    nonce: String(Date.now()) + "_" + Math.random().toString(36).slice(2, 8),
                    credential_id: bytesToB64url(assertion.rawId),
                    client_data_json: bytesToB64url(assertion.response.clientDataJSON),
                    authenticator_data: bytesToB64url(assertion.response.authenticatorData),
                    signature: bytesToB64url(assertion.response.signature),
                });
            } catch (err) {
                faceBtn.disabled = false;
                faceBtn.textContent = "Face ID로 바로 로그인";
                const errName = err && err.name ? err.name : "";
                if (errName === "NotAllowedError") {
                    showMsg("Face ID 인증이 취소되었거나 브라우저 보안 정책으로 제한되었습니다. 위 비밀번호 입력창을 탭해 iCloud 키체인 Face ID 자동완성을 사용하세요.", "info");
                } else {
                    showMsg("Face ID 인증 오류: " + (err && err.message ? err.message : String(err)), "err");
                }
            }
        };
        card.appendChild(faceBtn);
    }

    card.appendChild(msgSlot);

    root.appendChild(card);
}
"""

_REG_HTML = '<div id="qf-faceid-reg-root"></div>'

_REG_CSS = """
#qf-faceid-reg-root {
    width: 100%;
    box-sizing: border-box;
    font-family: -apple-system, BlinkMacSystemFont, "Apple SD Gothic Neo", "Malgun Gothic", "Segoe UI", sans-serif;
}
.qf-reg-btn {
    width: 100%;
    padding: 9px 12px;
    font-size: 0.85rem;
    font-weight: 700;
    color: #FFFFFF;
    background: #334155;
    border: 1px solid #334155;
    border-radius: 7px;
    cursor: pointer;
}
.qf-reg-btn:hover {
    background: #1E293B;
}
.qf-reg-btn:disabled {
    opacity: 0.65;
    cursor: wait;
}
.qf-reg-msg {
    margin-top: 8px;
    padding: 7px 9px;
    border-radius: 6px;
    font-size: 0.76rem;
    line-height: 1.45;
    word-break: keep-all;
}
.qf-reg-msg.err {
    background: #FEF2F2;
    border: 1px solid #FECACA;
    color: #B91C1C;
}
.qf-reg-msg.info {
    background: #F0F9FF;
    border: 1px solid #BAE6FD;
    color: #0369A1;
}
"""

_REG_JS = """
export default function(component) {
    const { data, setStateValue, parentElement } = component;
    const root = parentElement.querySelector("#qf-faceid-reg-root");
    if (!root || !data) return;

    function b64urlToBytes(str) {
        const clean = String(str || "").replace(/-/g, "+").replace(/_/g, "/");
        const pad = "=".repeat((4 - (clean.length % 4)) % 4);
        const bin = atob(clean + pad);
        const out = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
        return out;
    }

    function bytesToB64url(buf) {
        const bytes = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
        let bin = "";
        for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
        return btoa(bin).replace(/\\+/g, "-").replace(/\\//g, "_").replace(/=+$/g, "");
    }

    const challenge = String(data.challenge || "");
    const existingIds = Array.isArray(data.credential_ids) ? data.credential_ids : [];
    const supportsWebAuthn = Boolean(
        window.PublicKeyCredential && navigator.credentials && typeof navigator.credentials.create === "function"
    );

    root.innerHTML = "";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "qf-reg-btn";
    btn.textContent = "이 기기 Face ID 등록";

    const msgBox = document.createElement("div");
    function setMsg(text, kind) {
        msgBox.innerHTML = "";
        if (!text) return;
        const d = document.createElement("div");
        d.className = "qf-reg-msg " + (kind || "info");
        d.textContent = text;
        msgBox.appendChild(d);
    }

    if (!supportsWebAuthn) {
        btn.disabled = true;
        btn.textContent = "이 브라우저는 Passkey 미지원";
        setMsg("iPhone Safari 또는 최신 Chrome에서 이용해 주세요.", "info");
    }

    btn.onclick = async () => {
        if (!challenge) {
            setMsg("등록 챌린지가 준비되지 않았습니다. 새로고침 후 다시 시도해 주세요.", "err");
            return;
        }
        btn.disabled = true;
        btn.textContent = "Face ID 스캔 대기 중...";
        setMsg("", "info");
        try {
            const userIdBytes = new TextEncoder().encode("quantifi-owner-v1");
            const excludeCredentials = existingIds.map((cid) => ({
                type: "public-key",
                id: b64urlToBytes(cid),
                transports: ["internal"],
            }));
            const cred = await navigator.credentials.create({
                publicKey: {
                    challenge: b64urlToBytes(challenge),
                    rp: {
                        name: "Quantifi",
                        id: window.location.hostname,
                    },
                    user: {
                        id: userIdBytes,
                        name: "quantifi-owner",
                        displayName: "Quantifi",
                    },
                    pubKeyCredParams: [
                        { type: "public-key", alg: -7 },
                    ],
                    authenticatorSelection: {
                        authenticatorAttachment: "platform",
                        residentKey: "preferred",
                        userVerification: "required",
                    },
                    excludeCredentials: excludeCredentials,
                    timeout: 60000,
                    attestation: "none",
                },
            });
            if (!cred || !cred.response || typeof cred.response.getPublicKey !== "function") {
                throw new Error("브라우저가 공개키 추출(getPublicKey)을 지원하지 않습니다.");
            }
            const spki = cred.response.getPublicKey();
            if (!spki) {
                throw new Error("Face ID 공개키를 추출할 수 없습니다.");
            }
            const ua = navigator.userAgent || "";
            const deviceLabel = /iPhone/i.test(ua)
                ? "iPhone Face ID"
                : (/iPad/i.test(ua) ? "iPad Face ID" : (/Mac/i.test(ua) ? "Mac Touch ID" : "Passkey 기기"));
            setStateValue("reg_event", {
                action: "passkey_register",
                nonce: String(Date.now()) + "_" + Math.random().toString(36).slice(2, 8),
                credential_id: bytesToB64url(cred.rawId),
                public_key_spki: bytesToB64url(spki),
                client_data_json: bytesToB64url(cred.response.clientDataJSON),
                label: deviceLabel,
            });
        } catch (err) {
            btn.disabled = false;
            btn.textContent = "이 기기 Face ID 등록";
            const errName = err && err.name ? err.name : "";
            if (errName === "InvalidStateError") {
                setMsg("이미 이 기기의 Face ID가 등록되어 있습니다.", "info");
            } else if (errName === "NotAllowedError") {
                setMsg("Face ID 등록이 취소되었거나 현재 환경에서 Passkey 생성이 제한됩니다. 로그인 화면의 iCloud 키체인 Face ID 자동완성은 별도 등록 없이 바로 사용 가능합니다.", "info");
            } else {
                setMsg("Face ID 등록 오류: " + (err && err.message ? err.message : String(err)), "err");
            }
        }
    };

    root.appendChild(btn);
    root.appendChild(msgBox);
}
"""

_COOKIE_HTML = '<div id="qf-cookie-sync-root" style="display:none;height:0;overflow:hidden;"></div>'

_COOKIE_CSS = """
#qf-cookie-sync-root {
    display: none;
    height: 0;
    margin: 0;
    padding: 0;
    overflow: hidden;
}
"""

_COOKIE_JS = """
export default function(component) {
    const { data } = component;
    if (!data) return;
    const action = String(data.action || "");
    const name = String(data.cookie_name || "quantifi_auth_session");
    const token = String(data.token || "");
    const maxAge = Number(data.max_age) || 28800;
    const sec = window.location.protocol === "https:" ? "; Secure" : "";
    if (action === "set" && token) {
        try {
            document.cookie = name + "=" + encodeURIComponent(token) + "; Path=/; Max-Age=" + Math.max(60, Math.floor(maxAge)) + "; SameSite=Lax" + sec;
        } catch (e) {}
        try {
            window.localStorage.setItem(name, token);
        } catch (e) {}
    } else if (action === "clear") {
        try {
            document.cookie = name + "=; Path=/; Max-Age=0; SameSite=Lax" + sec;
        } catch (e) {}
        try {
            window.localStorage.removeItem(name);
        } catch (e) {}
    }
}
"""

_LOGIN_COMPONENT = None
_REG_COMPONENT = None
_COOKIE_COMPONENT = None
try:
    if hasattr(st, "components") and hasattr(st.components, "v2"):
        _LOGIN_COMPONENT = st.components.v2.component(
            "quantifi_faceid_login_gate",
            html=_LOGIN_HTML,
            css=_LOGIN_CSS,
            js=_LOGIN_JS,
            isolate_styles=False,
        )
        _REG_COMPONENT = st.components.v2.component(
            "quantifi_faceid_register_btn",
            html=_REG_HTML,
            css=_REG_CSS,
            js=_REG_JS,
            isolate_styles=False,
        )
        _COOKIE_COMPONENT = st.components.v2.component(
            "quantifi_auth_cookie_sync",
            html=_COOKIE_HTML,
            css=_COOKIE_CSS,
            js=_COOKIE_JS,
            isolate_styles=False,
        )
except Exception:
    _LOGIN_COMPONENT = None
    _REG_COMPONENT = None
    _COOKIE_COMPONENT = None


def sync_auth_session_cookie(
    *,
    action: str,
    token: str = "",
    max_age: int = 28800,
    cookie_name: str = "quantifi_auth_session",
    key: str = "quantifi_auth_cookie_sync_v2",
) -> bool:
    """Writes or clears the 8-hour signed session cookie & localStorage via Light DOM component."""
    if _COOKIE_COMPONENT is None:
        return False
    try:
        if hasattr(st, "runtime") and hasattr(st.runtime, "exists") and not st.runtime.exists():
            return False
        _COOKIE_COMPONENT(
            data={
                "action": str(action or ""),
                "token": str(token or ""),
                "max_age": int(max_age),
                "cookie_name": str(cookie_name or "quantifi_auth_session"),
            },
            key=key,
            width="stretch",
            height="content",
        )
        return True
    except Exception:
        return False


def render_faceid_login_gate(
    *,
    challenge: str,
    credential_ids: List[str],
    error_msg: str = "",
    clear_stored_token: bool = False,
    skip_storage_restore: bool = False,
    cookie_name: str = "quantifi_auth_session",
    key: str = "quantifi_faceid_login_v2",
) -> Tuple[Optional[Dict[str, Any]], bool]:
    """
    Renders the Light DOM Face ID + iOS Keychain AutoFill login gate.
    Returns `(auth_event_dict, used_v2_component)`.
    """
    if _LOGIN_COMPONENT is None:
        return None, False
    try:
        if hasattr(st, "runtime") and hasattr(st.runtime, "exists") and not st.runtime.exists():
            return None, False
        res = _LOGIN_COMPONENT(
            data={
                "challenge": str(challenge or ""),
                "credential_ids": list(credential_ids or []),
                "error_msg": str(error_msg or ""),
                "clear_stored_token": bool(clear_stored_token),
                "skip_storage_restore": bool(skip_storage_restore),
                "cookie_name": str(cookie_name or "quantifi_auth_session"),
            },
            key=key,
            default={"auth_event": None},
            width="stretch",
            height="content",
            on_auth_event_change=lambda: None,
        )
        ev = getattr(res, "auth_event", None)
        if ev is None and isinstance(res, dict):
            ev = res.get("auth_event")
        return (ev if isinstance(ev, dict) else None), True
    except Exception:
        return None, False


def render_faceid_register_widget(
    *,
    challenge: str,
    credential_ids: List[str],
    key: str = "quantifi_faceid_reg_v2",
) -> Tuple[Optional[Dict[str, Any]], bool]:
    """
    Renders the '이 기기 Face ID 등록' WebAuthn Passkey registration button in the Sidebar.
    Returns `(reg_event_dict, used_v2_component)`.
    """
    if _REG_COMPONENT is None:
        return None, False
    try:
        if hasattr(st, "runtime") and hasattr(st.runtime, "exists") and not st.runtime.exists():
            return None, False
        res = _REG_COMPONENT(
            data={
                "challenge": str(challenge or ""),
                "credential_ids": list(credential_ids or []),
            },
            key=key,
            default={"reg_event": None},
            width="stretch",
            height="content",
            on_reg_event_change=lambda: None,
        )
        ev = getattr(res, "reg_event", None)
        if ev is None and isinstance(res, dict):
            ev = res.get("reg_event")
        return (ev if isinstance(ev, dict) else None), True
    except Exception:
        return None, False
