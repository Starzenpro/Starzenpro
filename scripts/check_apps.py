"""Read-only smoke tests for the public app links in the portfolio."""
import asyncio
from datetime import datetime, timezone
import json
import os
import re
import time
from pathlib import Path

from playwright.async_api import async_playwright, Error

CHECKS = {
    "cargo": "Extract fields",
    "payops": "Reconcile batch",
    "models": "Setosa",
    "telecom": "255.00",
    "fraud": "90.3%",
    "banking": "Run Spark pipeline",
}
WAKE = re.compile(r"Yes, get this app back up!?|Wake (?:up )?(?:this |the )?app", re.I)


async def visit(browser, url, expected):
    page = await browser.new_page()
    try:
        await page.goto(url, wait_until="domcontentloaded", timeout=45000)
        deadline = time.monotonic() + 120
        woke = False
        while time.monotonic() < deadline:
            for frame in page.frames:
                if not frame.url.startswith(url):
                    continue
                try:
                    if await frame.get_by_text(expected, exact=True).first.is_visible():
                        return "Ready after wake" if woke else "Ready"
                    wake = frame.get_by_role("button", name=WAKE).first
                    if not woke and await wake.is_visible():
                        await wake.click(timeout=5000)
                        woke = True
                except Error:
                    # Streamlit replaces its app iframe during startup.
                    continue
            await asyncio.sleep(2)
        raise TimeoutError(f"Did not see {expected!r}")
    finally:
        await page.close()


async def main():
    source = Path("docs/app.js").read_text()
    urls = json.loads(re.search(r"const servers=(.*?);", source).group(1))
    assert set(urls) == set(CHECKS)
    assert all(re.fullmatch(r"https://starzenpro-[a-z-]+\.streamlit\.app/", u) for u in urls.values())
    slots = asyncio.Semaphore(3)
    async with async_playwright() as pw:
        browser = await pw.chromium.launch()

        async def check(key):
            async with slots:
                start = time.monotonic()
                try:
                    status = await visit(browser, urls[key], CHECKS[key])
                except Exception as exc:
                    status = "Failed"
                    print(key, type(exc).__name__, str(exc)[:200], flush=True)
                if status == "Failed":
                    await asyncio.sleep(10)
                    try:
                        await visit(browser, urls[key], CHECKS[key])
                        status = "Ready on retry"
                    except Exception as exc:
                        print(key, type(exc).__name__, str(exc)[:200], flush=True)
                elapsed = round(time.monotonic()-start, 1)
                line = f"| [{key}]({urls[key]}) | {status} | {elapsed:.1f}s |"
                print(line, flush=True)
                return line, status, elapsed

        results = await asyncio.gather(*(check(k) for k in CHECKS))
        await browser.close()
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            print("| Portfolio app | Status | Load time |\n|---|---|---|", file=f)
            for line, _, _ in results:
                print(line, file=f)
    report = {
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": os.getenv("GITHUB_RUN_ID"),
        "apps": {key: {"url": urls[key], "status": status, "seconds": elapsed}
                 for key, (_, status, elapsed) in zip(CHECKS, results)},
    }
    Path("health.json").write_text(json.dumps(report, indent=2) + "\n")
    if any(status == "Failed" for _, status, _ in results):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
