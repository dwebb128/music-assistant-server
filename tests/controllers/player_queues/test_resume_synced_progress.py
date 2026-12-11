"""
Tests for resuming a paused audiobook from progress made in another app.

A book paused in Music Assistant may be played on elsewhere (another Plex app, for example)
before the queue is resumed, so resuming asks the music source for the book's progress.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, Mock

from music_assistant_models.enums import PlaybackState
from music_assistant_models.media_items import Audiobook, Track
from music_assistant_models.player_queue import PlayerQueue
from music_assistant_models.queue_item import QueueItem

from music_assistant.controllers.player_queues import PlayerQueuesController
from music_assistant.controllers.player_queues.state import PlayerQueueData

QUEUE_ID = "q1"


def _controller(media_item: Audiobook | Track) -> PlayerQueuesController:
    """Build a bare controller with a queue paused 74 seconds into the given item."""
    ctrl = PlayerQueuesController.__new__(PlayerQueuesController)
    queue = PlayerQueue(queue_id=QUEUE_ID, active=True, display_name="Q1", available=True, items=1)
    item = QueueItem(
        queue_id=QUEUE_ID,
        queue_item_id="book",
        name="book",
        duration=100000,
        media_item=media_item,
    )
    queue.current_item = item
    queue.state = PlaybackState.PAUSED
    queue.resume_pos = 74
    queue_data = PlayerQueueData(queue=queue)
    queue_data.items = [item]
    ctrl._queue_data = {QUEUE_ID: queue_data}
    ctrl._check_player_permission = Mock()  # type: ignore[method-assign]
    ctrl.play_index = AsyncMock()  # type: ignore[method-assign]
    ctrl.mass = MagicMock()
    ctrl.mass.players.get_player = Mock(
        return_value=MagicMock(playback_state=PlaybackState.PAUSED, offline_by_power_control=False)
    )
    ctrl.signal_update = Mock()  # type: ignore[method-assign]
    ctrl.on_player_update = Mock()  # type: ignore[method-assign]
    ctrl.logger = MagicMock()
    return ctrl


def _book() -> Audiobook:
    """Return a library audiobook."""
    return Audiobook(item_id="49", provider="library", name="Book", provider_mappings=set())


def _resumed_at(ctrl: PlayerQueuesController) -> int:
    """Return the position play_index was asked to start at."""
    return int(ctrl.play_index.await_args.args[2])  # type: ignore[attr-defined]


async def test_resume_uses_newer_progress_from_the_music_source() -> None:
    """A book played on in another app resumes where that app left it."""
    ctrl = _controller(_book())
    ctrl.mass.music.get_resume_position = AsyncMock(return_value=(False, 52_402_618))

    await ctrl.resume(QUEUE_ID)

    assert _resumed_at(ctrl) == 52_402


async def test_resume_keeps_queue_position_when_source_fails() -> None:
    """A music source that can not be reached does not stop the book from resuming."""
    ctrl = _controller(_book())
    ctrl.mass.music.get_resume_position = AsyncMock(side_effect=RuntimeError("unreachable"))

    await ctrl.resume(QUEUE_ID)

    assert _resumed_at(ctrl) == 74


async def test_resume_keeps_queue_position_for_a_finished_book() -> None:
    """A book reported as finished resumes where the queue paused it."""
    ctrl = _controller(_book())
    ctrl.mass.music.get_resume_position = AsyncMock(return_value=(True, 100_000_000))

    await ctrl.resume(QUEUE_ID)

    assert _resumed_at(ctrl) == 74


async def test_resume_of_a_track_does_not_ask_for_progress() -> None:
    """Only audiobooks and episodes carry progress kept by their music source."""
    track = Track(item_id="1", provider="library", name="Song", provider_mappings=set())
    ctrl = _controller(track)
    ctrl.mass.music.get_resume_position = AsyncMock()

    await ctrl.resume(QUEUE_ID)

    assert _resumed_at(ctrl) == 74
    ctrl.mass.music.get_resume_position.assert_not_awaited()
