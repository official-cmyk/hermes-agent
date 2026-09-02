"""
Tests for Slack Socket Mode teardown (issue #46990).

slack_sdk's SocketModeClient.connect() is an unconditional retry loop that
swallows connection errors and never checks the client's ``closed`` flag. If a
task is still inside that loop when the client's shared aiohttp session is
closed, it keeps retrying forever and logs
``Failed to connect (error: Session is closed); Retrying...`` against a session
that can never work again.

These tests pin the ordering and cleanup that keep old-client background work
from outliving a teardown.
"""

import asyncio
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Mock the slack-bolt package if it's not installed
# ---------------------------------------------------------------------------


def _ensure_slack_mock():
    """Install mock slack modules so SlackAdapter can be imported."""
    if "slack_bolt" in sys.modules and hasattr(sys.modules["slack_bolt"], "__file__"):
        return  # Real library installed

    slack_bolt = MagicMock()
    slack_bolt.async_app.AsyncApp = MagicMock
    slack_bolt.adapter.socket_mode.async_handler.AsyncSocketModeHandler = MagicMock

    slack_sdk = MagicMock()
    slack_sdk.web.async_client.AsyncWebClient = MagicMock

    for name, mod in [
        ("slack_bolt", slack_bolt),
        ("slack_bolt.async_app", slack_bolt.async_app),
        ("slack_bolt.adapter", slack_bolt.adapter),
        ("slack_bolt.adapter.socket_mode", slack_bolt.adapter.socket_mode),
        (
            "slack_bolt.adapter.socket_mode.async_handler",
            slack_bolt.adapter.socket_mode.async_handler,
        ),
        ("slack_sdk", slack_sdk),
        ("slack_sdk.web", slack_sdk.web),
        ("slack_sdk.web.async_client", slack_sdk.web.async_client),
    ]:
        sys.modules.setdefault(name, mod)

    sys.modules.setdefault("aiohttp", MagicMock())


_ensure_slack_mock()

import plugins.platforms.slack.adapter as _slack_mod  # noqa: E402

_slack_mod.SLACK_AVAILABLE = True

from plugins.platforms.slack.adapter import SlackAdapter  # noqa: E402
from gateway.config import PlatformConfig  # noqa: E402


# ---------------------------------------------------------------------------
# Minimal stand-ins for the slack_sdk objects involved in teardown
# ---------------------------------------------------------------------------


class _FakeSession:
    """Stands in for the ``aiohttp.ClientSession`` SocketModeClient holds."""

    def __init__(self, client=None) -> None:
        self.closed = False
        self.reachable = False
        self.ws_connect_after_close = 0
        self._client = client
        self.live_tasks_at_close: list = []

    async def ws_connect(self):
        if self.closed:
            # This is the exact failure recorded in #46990.
            self.ws_connect_after_close += 1
            raise RuntimeError("Session is closed")
        if not self.reachable:
            raise ConnectionError("connection refused")
        return object()

    async def close(self) -> None:
        # Record which client tasks were still alive at the instant the shared
        # session went away. Anything listed here could be inside connect().
        if self._client is not None:
            self.live_tasks_at_close = self._client.live_task_names()
        self.closed = True
        # Closing a real session performs I/O and yields control back to the
        # loop, which is what gives a surviving retry task a chance to run.
        await asyncio.sleep(0.01)


class _FakeSocketModeClient:
    """Mirrors the parts of SocketModeClient that matter during teardown."""

    _TASK_ATTRS = ("message_processor", "current_session_monitor", "message_receiver")

    def __init__(self) -> None:
        self.aiohttp_client_session = _FakeSession(self)
        self.closed = False
        self.close_should_raise = False
        self.message_processor = None
        self.current_session_monitor = None
        self.message_receiver = None

    def live_task_names(self) -> list:
        return [
            attr
            for attr in self._TASK_ATTRS
            if getattr(self, attr) is not None and not getattr(self, attr).done()
        ]

    async def connect_to_new_endpoint(self) -> None:
        # monitor_current_session() (on staleness) and receive_messages() (on a
        # CLOSE frame) both reach connect() through here, independently.
        await self.connect()

    async def monitor_current_session(self) -> None:
        while not self.closed:
            await asyncio.sleep(0.001)
            await self.connect_to_new_endpoint()

    async def connect(self) -> None:
        # Mirrors SocketModeClient.connect(): ``while True`` with a broad
        # ``except Exception``, so neither the closed flag nor a closed session
        # ends the loop.
        while True:
            try:
                await self.aiohttp_client_session.ws_connect()
                return
            except Exception:
                await asyncio.sleep(0.001)

    async def close(self) -> None:
        self.closed = True
        if self.close_should_raise:
            # SocketModeClient.close() calls disconnect() before it cancels its
            # background tasks. A broken session makes disconnect() raise, so
            # the SDK never reaches those cancel() calls at all.
            raise RuntimeError("Session is closed")
        for task in (
            self.message_processor,
            self.current_session_monitor,
            self.message_receiver,
        ):
            if task is not None:
                # The SDK requests cancellation but never awaits it.
                task.cancel()
        await self.aiohttp_client_session.close()


class _FakeHandler:
    """Stands in for AsyncSocketModeHandler."""

    def __init__(self) -> None:
        self.client = _FakeSocketModeClient()

    async def start_async(self) -> None:
        await self.client.connect()
        await asyncio.sleep(float("inf"))

    async def close_async(self) -> None:
        await self.client.close()


async def _spin() -> None:
    while True:
        await asyncio.sleep(0.001)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def adapter():
    config = PlatformConfig(enabled=True, token="xoxb-fake-token")
    a = SlackAdapter(config)
    a._app = MagicMock()
    a._app_token = "xapp-fake"
    a._proxy_url = None
    a._running = True
    a.handle_message = AsyncMock()
    return a


def _attach(adapter, handler):
    """Wire a handler into the adapter the way _start_socket_mode_handler does."""
    adapter._handler = handler
    _slack_mod._instrument_socket_client_connect(handler.client)
    task = asyncio.create_task(handler.start_async())
    adapter._socket_mode_task = task
    return task


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSocketModeTeardown:
    @pytest.mark.asyncio
    async def test_socket_task_stops_before_session_is_closed(self, adapter):
        """The socket task must be stopped before close_async() kills the session.

        The task is parked in the SDK's connect() retry loop, which is the state
        #46990 describes. If teardown closes the shared session first, that loop
        wakes up and retries against a session that is already gone.
        """
        handler = _FakeHandler()
        task = _attach(adapter, handler)
        # Let the task settle into the retry loop.
        await asyncio.sleep(0.01)

        await adapter._stop_socket_mode_handler()
        # Give anything that survived a chance to make itself known.
        await asyncio.sleep(0.03)

        session = handler.client.aiohttp_client_session
        assert session.ws_connect_after_close == 0, (
            "the old socket task retried against a closed session "
            f"{session.ws_connect_after_close} time(s) after close_async()"
        )
        assert task.done(), "the old socket task outlived teardown"


    @pytest.mark.asyncio
    async def test_client_tasks_are_dead_before_the_session_closes(self, adapter):
        """Nothing may still be inside connect() when the shared session closes.

        monitor_current_session() and receive_messages() each reach
        connect_to_new_endpoint() on their own, and connect() rebinds
        current_session_monitor and message_receiver to fresh tasks on success.
        The live task set therefore changes across the awaits inside
        SocketModeClient.close(), so cancelling from a snapshot taken partway
        through races a moving target. Everything has to be stopped before the
        session is closed. See slackapi/python-slack-sdk#1913.
        """
        handler = _FakeHandler()
        client = handler.client
        client.message_processor = asyncio.create_task(_spin())
        client.current_session_monitor = asyncio.create_task(
            client.monitor_current_session()
        )
        client.message_receiver = asyncio.create_task(client.monitor_current_session())

        _attach(adapter, handler)
        # Let both reconnect loops settle inside connect().
        await asyncio.sleep(0.01)

        await adapter._stop_socket_mode_handler()
        await asyncio.sleep(0.03)

        session = client.aiohttp_client_session
        assert session.live_tasks_at_close == [], (
            "client tasks were still running when the shared session was closed: "
            f"{session.live_tasks_at_close}"
        )
        assert session.ws_connect_after_close == 0, (
            "a client task retried against a closed session "
            f"{session.ws_connect_after_close} time(s)"
        )

    @pytest.mark.asyncio
    async def test_detached_connect_task_is_stopped_before_session_closes(self, adapter):
        """A reconnect task must remain owned after the SDK drops its reference."""
        handler = _FakeHandler()
        client = handler.client
        _attach(adapter, handler)

        detached = asyncio.create_task(
            client.connect(), name="slack-detached-reconnect"
        )
        client.current_session_monitor = detached
        await asyncio.sleep(0.01)
        # The SDK replaces these attributes while reconnecting.  Teardown must
        # still own the previous task after its only public reference is gone.
        client.current_session_monitor = None

        try:
            await adapter._stop_socket_mode_handler()
            await asyncio.sleep(0.03)

            assert detached.done(), "a detached reconnect task outlived teardown"
            assert client.aiohttp_client_session.ws_connect_after_close == 0
        finally:
            if not detached.done():
                detached.cancel()
                await asyncio.gather(detached, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_client_is_quiesced_before_cancellation_can_rebind_tasks(self, adapter):
        """A cancellation callback must not be able to start a new reconnect.

        The real SDK replaces its monitor/receiver task attributes from inside
        connect().  This stand-in models a task that reacts to cancellation by
        rebinding itself unless the client has already been marked closed.
        """
        handler = _FakeHandler()
        client = handler.client

        async def _rebind_on_cancel() -> None:
            try:
                await asyncio.sleep(float("inf"))
            except asyncio.CancelledError:
                if not client.closed:
                    client.current_session_monitor = asyncio.create_task(client.connect())
                raise

        rebound_candidate = asyncio.create_task(_rebind_on_cancel())
        client.current_session_monitor = rebound_candidate
        adapter._handler = handler
        adapter._socket_mode_task = asyncio.create_task(_spin())

        await adapter._stop_socket_mode_handler()
        await asyncio.sleep(0.03)

        assert client.closed is True
        assert client.auto_reconnect_enabled is False
        assert client.current_session_monitor is rebound_candidate
        assert rebound_candidate.done()
        assert handler.client.aiohttp_client_session.ws_connect_after_close == 0

    @pytest.mark.asyncio
    async def test_twenty_reconnect_teardowns_leave_no_reconnect_tasks(self, adapter):
        """Twenty cancellation races must leave no reconnect task behind."""
        baseline = set(asyncio.all_tasks())
        sessions = []

        for cycle in range(20):
            handler = _FakeHandler()
            client = handler.client
            loop = asyncio.get_running_loop()

            def _spawn_reconnect(client=client, cycle=cycle) -> None:
                client.current_session_monitor = asyncio.create_task(
                    client.connect(), name=f"slack-reconnect-cycle-{cycle}"
                )

            async def _schedule_rebind_on_cancel(
                client=client, loop=loop, spawn_reconnect=_spawn_reconnect
            ) -> None:
                try:
                    await asyncio.sleep(float("inf"))
                except asyncio.CancelledError:
                    if not client.closed:
                        loop.call_later(0.02, spawn_reconnect)
                    raise

            candidate = asyncio.create_task(
                _schedule_rebind_on_cancel(),
                name=f"slack-rebind-candidate-{cycle}",
            )
            client.current_session_monitor = candidate
            adapter._handler = handler
            adapter._socket_mode_task = asyncio.create_task(
                _spin(), name=f"slack-socket-cycle-{cycle}"
            )

            # Let the cancellation candidate enter its await so teardown
            # exercises its cancellation callback instead of cancelling it
            # before the coroutine starts.
            await asyncio.sleep(0)
            await adapter._stop_socket_mode_handler()
            sessions.append(client.aiohttp_client_session)

        await asyncio.sleep(0.08)
        reconnect_tasks = [
            task
            for task in asyncio.all_tasks() - baseline
            if not task.done() and task.get_name().startswith("slack-reconnect-cycle-")
        ]
        attempts_after_close = sum(session.ws_connect_after_close for session in sessions)

        for task in reconnect_tasks:
            task.cancel()
        if reconnect_tasks:
            await asyncio.gather(*reconnect_tasks, return_exceptions=True)

        assert reconnect_tasks == []
        assert attempts_after_close == 0


class TestSocketModeRestart:


    @pytest.mark.asyncio
    async def test_watchdog_restarts_when_transport_disconnected(self, adapter):
        """A transport that reports itself down still triggers a reconnect."""
        live_task = MagicMock()
        live_task.done.return_value = False
        adapter._socket_mode_task = live_task
        adapter._handler = MagicMock()

        reasons: list[str] = []

        async def _fake_restart(reason: str) -> None:
            reasons.append(reason)
            adapter._running = False

        adapter._restart_socket_mode = _fake_restart
        adapter._socket_transport_connected = AsyncMock(return_value=False)
        adapter._socket_watchdog_interval_s = 0.01

        await adapter._socket_watchdog_loop()

        assert reasons == ["transport disconnected"]
