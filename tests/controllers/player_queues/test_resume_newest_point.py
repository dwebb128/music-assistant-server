"""Tests for resuming an audiobook or podcast episode at a resume point another app set."""

from __future__ import annotations

import time
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from music_assistant_models.enums import MediaType, PlaybackState
from music_assistant_models.errors import ProviderUnavailableError
from music_assistant_models.media_items import Audiobook
from music_assistant_models.player_queue import PlayerQueue
from music_assistant_models.queue_item import QueueItem

from music_assistant.constants import ATTR_ANNOUNCEMENT_IN_PROGRESS
from music_assistant.controllers.player_queues import PlayerQueuesController
from music_assistant.controllers.player_queues.state import PlayerQueueData
from tests.common import bare_queue_controller

QUEUE_ID = "player_1"
ITEM_ID = "item-1"
# where the queue left the book, in seconds
QUEUE_POSITION = 39900


def _audiobook() -> Audiobook:
    """Return a library audiobook."""
    return Audiobook(item_id="1", provider="library", name="Book", provider_mappings=set())


def _parked_controller(
    media_item: Any, state: PlaybackState = PlaybackState.PAUSED
) -> PlayerQueuesController:
    """
    Build a controller whose queue holds one item, left at QUEUE_POSITION.

    :param media_item: The media item of the queue item.
    :param state: The playback state of the queue.
    """
    ctrl = bare_queue_controller()
    queue = PlayerQueue(
        queue_id=QUEUE_ID, active=True, display_name="Player 1", available=True, items=1
    )
    item = QueueItem(
        queue_id=QUEUE_ID,
        queue_item_id=ITEM_ID,
        name="Book",
        duration=50000,
        media_item=media_item,
    )
    queue.current_item = item
    queue.current_index = 0
    queue.state = state
    queue.resume_pos = QUEUE_POSITION
    queue.elapsed_time = QUEUE_POSITION
    queue.elapsed_time_last_updated = time.time()
    queue_data = PlayerQueueData(queue=queue)
    queue_data.items = [item]
    ctrl._queue_data = {QUEUE_ID: queue_data}
    ctrl.signal_update = Mock()  # type: ignore[method-assign]
    ctrl.on_player_update = Mock()  # type: ignore[method-assign]
    ctrl._check_player_permission = Mock()  # type: ignore[method-assign]
    ctrl.play_index = AsyncMock()  # type: ignore[method-assign]
    ctrl.get_item = Mock(return_value=item)  # type: ignore[method-assign]
    ctrl.mass = MagicMock()
    ctrl.mass.music.get_resume_position = AsyncMock()
    player = MagicMock()
    player.offline_by_power_control = False
    player.playback_state = (
        PlaybackState.PLAYING if state == PlaybackState.PLAYING else PlaybackState.IDLE
    )
    player.extra_data = {ATTR_ANNOUNCEMENT_IN_PROGRESS: False}
    ctrl.mass.players.get_player = Mock(return_value=player)
    ctrl.logger = MagicMock()
    return ctrl


def _resumed_at(ctrl: PlayerQueuesController) -> int:
    """Return the position the queue resumed at."""
    return cast("int", ctrl.play_index.await_args.args[2])  # type: ignore[attr-defined]


@pytest.mark.parametrize("state", [PlaybackState.PAUSED, PlaybackState.IDLE])
async def test_an_audiobook_resumes_where_another_app_left_it(state: PlaybackState) -> None:
    """A paused or stopped audiobook goes on from a newer resume point another app set."""
    ctrl = _parked_controller(_audiobook(), state)
    ctrl.mass.music.get_resume_position.return_value = (False, 45520556)  # type: ignore[attr-defined]

    await ctrl.resume(QUEUE_ID)

    assert _resumed_at(ctrl) == 45520
    assert ctrl._queue_data[QUEUE_ID].queue.current_item.media_item.resume_position_ms == 45520556  # type: ignore[union-attr]


async def test_an_audiobook_resumed_in_the_same_app_stays_put() -> None:
    """A resume point a few seconds from where the queue left the book does not move it."""
    ctrl = _parked_controller(_audiobook())
    ctrl.mass.music.get_resume_position.return_value = (False, (QUEUE_POSITION + 2) * 1000)  # type: ignore[attr-defined]

    await ctrl.resume(QUEUE_ID)

    assert _resumed_at(ctrl) == QUEUE_POSITION


async def test_an_unreadable_resume_point_resumes_where_the_queue_left_it() -> None:
    """A music source that can not be reached does not keep the book from resuming."""
    ctrl = _parked_controller(_audiobook())
    ctrl.mass.music.get_resume_position.side_effect = ProviderUnavailableError("offline")  # type: ignore[attr-defined]

    await ctrl.resume(QUEUE_ID)

    assert _resumed_at(ctrl) == QUEUE_POSITION


async def test_a_finished_book_elsewhere_resumes_where_the_queue_left_it() -> None:
    """A book another app finished resumes at the queue's own position, not from its start."""
    ctrl = _parked_controller(_audiobook())
    ctrl.mass.music.get_resume_position.return_value = (True, 0)  # type: ignore[attr-defined]

    await ctrl.resume(QUEUE_ID)

    assert _resumed_at(ctrl) == QUEUE_POSITION


async def test_a_playing_audiobook_does_not_look_up_its_resume_point() -> None:
    """A resume while the book plays keeps its position without asking its music source."""
    ctrl = _parked_controller(_audiobook(), PlaybackState.PLAYING)

    await ctrl.resume(QUEUE_ID)

    ctrl.mass.music.get_resume_position.assert_not_awaited()  # type: ignore[attr-defined]


async def test_a_track_does_not_look_up_a_resume_point() -> None:
    """Only audiobooks and podcast episodes have a resume point to look up."""
    track = MagicMock(media_type=MediaType.TRACK)
    ctrl = _parked_controller(track)

    await ctrl.resume(QUEUE_ID)

    ctrl.mass.music.get_resume_position.assert_not_awaited()  # type: ignore[attr-defined]
    assert _resumed_at(ctrl) == QUEUE_POSITION
