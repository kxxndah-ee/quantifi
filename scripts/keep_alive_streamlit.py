"""
Keep-alive & auto-wake script for Quantifi on Streamlit Community Cloud.
Uses headless Chromium (Playwright) to establish a real WebSocket session so
Streamlit Community Cloud does not hibernate the app, and clicks the
"Yes, get this app back up!" wake button if the app is currently asleep.
Stops strictly at the login screen without touching authentication.
"""

import os
import sys
import time
from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError

DEFAULT_URL = "https://quantifi-kr.streamlit.app/"


def _find_and_click_wake_button(page) -> bool:
    selectors = [
        'button:has-text("Yes, get this app back up!")',
        'button:has-text("get this app back up")',
        'button[data-testid="wakeup-button-viewer"]',
        'button[data-testid="wakeup-button-owner"]',
    ]
    for frame in [page.main_frame, *page.frames]:
        for sel in selectors:
            try:
                loc = frame.locator(sel).first
                if loc.is_visible(timeout=500):
                    loc.click(timeout=5000)
                    print(f"[keep-alive] Clicked wake button via selector: {sel}")
                    return True
            except Exception:
                continue
    return False


def _is_app_live(page) -> bool:
    live_selectors = [
        "#qf-auth-root",
        'input[type="password"]',
        '[data-testid="stAppViewContainer"]',
        '[data-testid="stMain"]',
    ]
    for frame in [page.main_frame, *page.frames]:
        for sel in live_selectors:
            try:
                loc = frame.locator(sel).first
                if loc.is_visible(timeout=500):
                    return True
            except Exception:
                continue
    return False


def keep_alive(url: str = DEFAULT_URL) -> int:
    print(f"[keep-alive] Opening {url}")
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 800})
        page = context.new_page()
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=60000)
        except PlaywrightTimeoutError:
            print("[keep-alive] Initial page load timed out; inspecting current DOM...")

        woke_up = False
        app_ready = False
        deadline = time.time() + 150.0

        while time.time() < deadline:
            if _is_app_live(page):
                app_ready = True
                print("[keep-alive] App is awake and login screen is live.")
                break

            if not woke_up and _find_and_click_wake_button(page):
                woke_up = True
                print("[keep-alive] Waiting for Streamlit Cloud container to finish waking up...")
                time.sleep(5.0)
                continue

            time.sleep(2.5)

        if app_ready:
            # Keep the WebSocket session open briefly so inactivity timer resets cleanly
            time.sleep(10.0)
            print("[keep-alive] Heartbeat completed successfully.")
            browser.close()
            return 0

        print(f"[keep-alive] Warning: app did not reach ready state within timeout (title={page.title()!r}).")
        browser.close()
        return 1


if __name__ == "__main__":
    target_url = os.environ.get("STREAMLIT_APP_URL", DEFAULT_URL).strip() or DEFAULT_URL
    sys.exit(keep_alive(target_url))
