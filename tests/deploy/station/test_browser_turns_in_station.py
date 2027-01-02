import json
import re
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import BrowserContext, Page, WebSocketRoute, expect

from waiting import Waiting

EXPECT_TIMEOUT_S = 5.0  # how long a poll looks for its value: as long as Playwright's assertions wait by default
POLL_S = 0.1  # between two looks of a poll
SCROLL_TOP_SCRIPT = "(el) => el.scrollTop"  # where a scrolled element shows its content from

pytestmark = pytest.mark.usefixtures("station_login")


def test_streamed_cards_preserve_expansion_scroll_context_usage_and_stable_numbering(
    page: Page, context: BrowserContext, tmp_path: Path
) -> None:
    snapshot = context.request.get("/api/state").json()
    socket: WebSocketRoute | None = None
    event_id = 0
    task = {
        "id": "a" * 32,
        "instruction": "Observe the workspace and keep both arms still",
        "created": 1700000000,
        "model": "demo",
    }
    state = {
        **snapshot,
        "task": task,
        "busy": True,
        "phase": "Thinking",
        "active_turn": {"attempt": "a260"},
        "turn_number": 260,
    }

    def serve_live(ws: WebSocketRoute) -> None:
        nonlocal socket
        socket = ws
        ws.send(json.dumps({"type": "state", "data": state}))

    page.route_web_socket("**/api/live*", serve_live)

    def send(type: str, data: dict[str, Any]) -> None:
        nonlocal event_id
        event_id += 1
        socket.send(
            json.dumps(
                {
                    "id": event_id,
                    "task_id": task["id"],
                    "type": type,
                    "data": {"attempt": "a260", "turn_number": 260, "started_at": 1700000300, **data},
                }
            )
        )

    page.goto("/")
    expect(page.get_by_text("Connected", exact=True)).to_be_visible()
    send("turn_started", {"phase": "Thinking"})
    card = page.locator('[data-turn-number="260"]')
    details = card.locator(".details-toggle")
    expect(card.locator(".turn-head")).to_contain_text("Turn 260")
    expect(details).to_have_count(0)

    send("observation", {"images": {}, "state": {"left_arm": {"gripper": 0.25}}})
    expect(details).to_have_text("Observation & State")
    expect(card.locator(".turn-details")).to_have_count(0)
    details.click()
    expect(card.locator(".turn-details .turn-json")).to_contain_text('"gripper": 0.25')
    details.click()
    expect(card.locator(".turn-details")).to_have_count(0)

    send("reasoning_delta", {"text": "Reviewing the measured state. "})
    expect(card.locator(".thought-toggle")).to_have_attribute("aria-expanded", "false")
    card.locator(".thought-toggle").click()
    send("reasoning_delta", {"text": "Checking both wrists."})
    expect(card.locator(".thought-toggle")).to_have_attribute("aria-expanded", "true")
    expect(card.locator(".thought")).to_contain_text("Checking both wrists.")
    expect(card.locator(".thought-toggle")).to_have_text("Reasoning")

    context_usage = page.locator(".control-panel .performance > div", has_text="Context usage").locator("strong")
    expect(context_usage).to_have_text("Not provided")
    send("capacity", {"input": 1898, "context_limit": 260096})
    send("usage", {"input": 1898, "output": 202})
    expect(context_usage).to_have_text("1,898 / 260,096")
    expect(card.locator(".thought-toggle")).to_have_text("Reasoning · 202 tokens")

    send("answer_delta", {"text": "Keep both arms steady.\n" + "Long output " * 300})
    expect(card.locator(".turn-text")).to_be_visible()
    page.locator(".conversation-scroll").evaluate(
        "(el) => { el.scrollTop = 0; el.dispatchEvent(new Event('scroll')); }"
    )
    expect(page.get_by_role("button", name="Latest", exact=True)).to_be_visible()
    before = page.locator(".conversation-scroll").evaluate(SCROLL_TOP_SCRIPT)
    send("answer_delta", {"text": "\nMore text arrives."})
    Waiting.until(
        lambda: page.locator(".conversation-scroll").evaluate(SCROLL_TOP_SCRIPT) == before, EXPECT_TIMEOUT_S, POLL_S
    )
    assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")

    page.get_by_role("button", name="Latest", exact=True).click()
    send("turn_started", {"attempt": "a261", "turn_number": 261, "phase": "Thinking"})
    send("capacity", {"attempt": "a261", "turn_number": 261, "input": 2400, "context_limit": 260096})
    next = page.locator('[data-turn-number="261"]')
    # The panel shows the latest request's context, never a sum over turns.
    expect(context_usage).to_have_text("2,400 / 260,096")
    expect(next).to_have_class(re.compile("turn-active"))
    socket.send(
        json.dumps({"type": "state", "data": {**state, "active_turn": {"attempt": "a261"}, "turn_number": 261}})
    )
    page.screenshot(path=tmp_path / "pear-station-turn-cards.png", full_page=True)


def test_opening_another_history_task_ignores_delayed_earlier_events(page: Page) -> None:
    task_a_id = "a" * 32
    task_b_id = "b" * 32
    tasks = [
        {
            "id": task_a_id,
            "instruction": "Task Alpha",
            "created": 1_700_000_001,
            "model": "demo",
            "backend": "fake",
            "tags": [],
        },
        {
            "id": task_b_id,
            "instruction": "Task Beta",
            "created": 1_700_000_002,
            "model": "demo",
            "backend": "fake",
            "tags": [],
        },
    ]
    events_by_task = {
        task_a_id: [
            {
                "id": 1,
                "task_id": task_a_id,
                "type": "turn_started",
                "time": 1_700_000_001,
                "data": {"attempt": "a1", "turn_number": 1, "phase": "Done"},
            },
            {
                "id": 2,
                "task_id": task_a_id,
                "type": "answer",
                "time": 1_700_000_001,
                "data": {"attempt": "a1", "turn_number": 1, "text": "answer A"},
            },
        ],
        task_b_id: [
            {
                "id": 3,
                "task_id": task_b_id,
                "type": "turn_started",
                "time": 1_700_000_002,
                "data": {"attempt": "b1", "turn_number": 1, "phase": "Done"},
            },
            {
                "id": 4,
                "task_id": task_b_id,
                "type": "answer",
                "time": 1_700_000_002,
                "data": {"attempt": "b1", "turn_number": 1, "text": "answer B"},
            },
        ],
    }

    page.add_init_script(
        f"""
        const origFetch = window.fetch.bind(window);
        window.__taskAAborted = false;
        window.fetch = async (input, init) => {{
            const url = typeof input === 'string' ? input : input.url;
            if (url.includes('/api/history/{task_a_id}/events') && !window.__taskAHeld) {{
                window.__taskAHeld = true;
                init?.signal?.addEventListener('abort', () => {{
                    window.__taskAAborted = true;
                }}, {{ once: true }});
                const responsePromise = origFetch(input, {{ ...init, signal: undefined }});
                await new Promise((resolve) => {{
                    window.__releaseTaskA = resolve;
                }});
                return responsePromise;
            }}
            return origFetch(input, init);
        }};
        """
    )
    page.route("**/api/history", lambda route: route.fulfill(json=tasks))
    page.route(
        f"**/api/history/{task_a_id}/events*",
        lambda route: route.fulfill(json=events_by_task[task_a_id]),
    )
    page.route(
        f"**/api/history/{task_b_id}/events*",
        lambda route: route.fulfill(json=events_by_task[task_b_id]),
    )
    page.route("**/api/history/*/annotations", lambda route: route.fulfill(json={"tags": []}))

    page.goto("/")
    page.get_by_role("button", name="History", exact=True).click()
    page.get_by_role("button", name=re.compile("Task Alpha")).click()
    page.wait_for_function("() => Boolean(window.__releaseTaskA)")

    page.get_by_role("button", name="History", exact=True).click()
    page.get_by_role("button", name=re.compile("Task Beta")).click()
    expect(page.locator(".conversation-panel")).to_contain_text("answer B")
    assert page.evaluate("() => window.__taskAAborted") is True

    # Even if an un-aborted late response for Task Alpha resolves now, Task Beta keeps its turns.
    page.evaluate("() => window.__releaseTaskA()")
    expect(page.locator(".turn-card")).to_have_count(1)
    expect(page.locator(".conversation-panel")).to_contain_text("answer B")
    expect(page.locator(".conversation-panel")).not_to_contain_text("answer A")
