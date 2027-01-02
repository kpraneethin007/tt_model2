"""Check the responsive dashboard without sending video to a server."""
from pathlib import Path
import shutil
from urllib.parse import urlparse

import pytest


def test_dashboard_modes_and_navigation():
    chromium = shutil.which("chromium")
    if not chromium:
        pytest.skip("Requires Chromium")
    playwright = pytest.importorskip("playwright.sync_api")
    static = Path(__file__).resolve().parents[1] / "app" / "static"

    def respond(route):
        path = urlparse(route.request.url).path
        if path == "/api/health":
            route.fulfill(json={"status": "ok"})
        elif path.startswith("/static/") or path == "/":
            route.fulfill(path=static / (Path(path).name or "index.html"))
        else:
            route.abort()

    with playwright.sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=chromium, args=["--no-sandbox"])
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.route("**/*", respond)
        page.goto("http://dashboard.test/")
        for width in (1280, 375):
            page.set_viewport_size({"width": width, "height": 900})
            assert page.locator(".mode input:checked").input_value() == "false"
            assert not page.locator("[name=ball_color]").is_visible()
            page.get_by_text("Technique", exact=True).click()
            assert page.locator("[name=camera_view]").is_visible()
            page.locator("#advanced summary").click()
            assert not page.locator("[name=ball_color]").is_visible()
            page.get_by_text("Match", exact=True).click()
            assert page.locator("[name=ball_color]").is_visible()
            page.locator("#advanced summary").click()
            page.locator("#manualCalibration summary").click()
            assert page.locator("#corners").is_visible()
            page.locator("#manualCalibration summary").click()
            for name in ("progress", "motion", "sim", "analysis"):
                page.locator(f'nav a[href="#{name}"]').click()
                page.locator("#" + name).wait_for(state="visible")
                assert page.evaluate("document.body.scrollWidth <= innerWidth"), name
        assert not errors
        browser.close()
