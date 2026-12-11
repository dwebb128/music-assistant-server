"""
Tests that an audiobook only counts as finished when it really played into its last minute.

Marking a book finished also drops its resume point at its music source (Plex marks it
played), so a miscounted position or a failed stream must never do it.
"""

from __future__ import annotations

from music_assistant_models.enums import MediaType
from music_assistant_models.media_items import Audiobook, AudioFormat
from music_assistant_models.queue_item import QueueItem
from music_assistant_models.streamdetails import StreamDetails

from music_assistant.controllers.player_queues import PlayerQueuesController

QUEUE_ID = "q1"
BOOK_LENGTH = 103238


def _book_item(stream_duration: int | None = BOOK_LENGTH, stream_error: bool = False) -> QueueItem:
    """Return a queue item of a long audiobook, with its stream resolved."""
    queue_item = QueueItem.from_media_item(
        QUEUE_ID,
        Audiobook(
            item_id="49",
            provider="library",
            name="Book",
            duration=BOOK_LENGTH,
            provider_mappings=set(),
        ),
    )
    queue_item.streamdetails = StreamDetails(
        provider="plex--1",
        item_id="audiobook:/library/metadata/48032",
        audio_format=AudioFormat(),
        media_type=MediaType.AUDIOBOOK,
        duration=stream_duration,
    )
    queue_item.streamdetails.stream_error = stream_error
    return queue_item


def test_last_minute_counts_as_finished() -> None:
    """A book played into its last minute is finished."""
    assert PlayerQueuesController._reached_end_of_book(_book_item(), BOOK_LENGTH - 30)


def test_position_far_past_the_end_is_not_finished() -> None:
    """A position counted twice after a seek runs far past the end and is not the end."""
    assert not PlayerQueuesController._reached_end_of_book(_book_item(), 2 * 65940)


def test_short_stream_length_does_not_end_the_book() -> None:
    """A stream length shorter than the book's own length does not count as its end."""
    item = _book_item(stream_duration=3 * 3600)
    assert not PlayerQueuesController._reached_end_of_book(item, 64212)


def test_failed_stream_is_not_finished() -> None:
    """A book whose stream failed is not finished, whatever position was reported."""
    item = _book_item(stream_error=True)
    assert not PlayerQueuesController._reached_end_of_book(item, BOOK_LENGTH - 5)
