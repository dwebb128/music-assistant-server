"""Unit tests for Plex provider audiobook and podcast methods."""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime
from typing import Any
from unittest import mock
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import parse_qs, urlparse

import plexapi.exceptions
import pytest
from music_assistant_models.enums import ContentType, MediaType, ProviderFeature, StreamType
from music_assistant_models.errors import MediaNotFoundError
from music_assistant_models.media_items import Artist, ItemMapping, ProviderMapping

from music_assistant.providers.plex import PlexProvider
from music_assistant.providers.plex.constants import (
    CONF_STREAM_QUALITY,
    FAKE_ARTIST_PREFIX,
    STREAM_QUALITY_128,
    STREAM_QUALITY_ORIGINAL,
)
from music_assistant.providers.plex.helpers import SUPPORTED_FEATURES

LIBRARY_TYPE_AUDIOBOOKS = "audiobooks"
LIBRARY_TYPE_MUSIC = "music"
LIBRARY_TYPE_PODCASTS = "podcasts"


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _make_provider(
    library_type: str = LIBRARY_TYPE_MUSIC,
    stream_quality: str = STREAM_QUALITY_ORIGINAL,
) -> Any:
    """Create a minimal PlexProvider instance for testing."""
    mock_mass = MagicMock()
    mock_mass.cache = MagicMock()
    mock_mass.streams.audio_analysis.set_track_loudness = AsyncMock()
    mock_mass.create_task = asyncio.create_task

    mock_config = MagicMock()
    mock_config.instance_id = "plex_instance_1"

    mock_config_values: dict[str, Any] = {
        "library_type": library_type,
        "log_level": "INFO",
        CONF_STREAM_QUALITY: stream_quality,
        "token": "local_auth",
    }

    class MockValue:
        """Simple wrapper for mock config values."""

        def __init__(self, val: Any) -> None:
            self.value = val

    mock_config.values = {k: MockValue(v) for k, v in mock_config_values.items()}
    mock_config.get_value = lambda key: mock_config_values.get(key)

    # the auth token + library type are read via get_setup_value (setup_data store)
    setup_data = {"library_type": library_type, "token": "local_auth"}
    mock_mass.config.get = lambda key, default=None: (
        setup_data if str(key).endswith("/setup_data") else default
    )
    mock_mass.config.get_raw_provider_config_value = lambda _instance_id, _key: None
    mock_mass.config.decrypt_string = lambda value: value

    mock_manifest = MagicMock()
    mock_manifest.type = "music"
    mock_manifest.domain = "plex"

    provider = PlexProvider(mock_mass, mock_manifest, mock_config, SUPPORTED_FEATURES)
    provider._baseurl = "http://localhost:32400"
    provider._plex_server = MagicMock()
    provider._plex_library = MagicMock()
    provider._myplex_account = MagicMock()

    return provider


class FakePlexTrack:
    """Minimal PlexTrack stub for testing."""

    def __init__(  # noqa: D107
        self,
        key: str = "/library/metadata/1",
        title: str = "Track 1",
        duration: int = 1000,
        has_media: bool = True,
        has_parts: bool = True,
        parent_index: int | None = 1,
        track_number: int | None = 1,
        container: str | None = "mp3",
        view_offset: int = 0,
        parent_key: str = "/library/metadata/100",
    ) -> None:
        self.key = key
        self.ratingKey = key
        self.title = title
        self.duration = duration
        self.parentIndex = parent_index
        self.trackNumber = track_number
        self.parentKey = parent_key
        self.viewOffset = view_offset
        self.viewCount = 0
        self.summary = ""
        self.chapters: list[Any] = []
        if has_media:
            media = MagicMock()
            media.container = container
            media_part = MagicMock()
            media_part.key = f"{key}/part"
            media_part.audioStreams.return_value = [MagicMock()]
            media.parts = [media_part] if has_parts else []
            self.media = [media]
        else:
            self.media = []

    def getWebURL(self, baseurl: str) -> str:  # noqa: N802, D102
        return f"{baseurl}/web/index.html#!/server/item/{self.key}"

    def firstAttr(self, *attrs: str) -> str | None:  # noqa: N802, D102
        return None

    def updateTimeline(self, offset_ms: int, *, state: str, duration: int | None = None) -> None:  # noqa: N802, D102
        pass

    def markUnplayed(self) -> None:  # noqa: N802, D102
        pass


class FakePlexAlbum:
    """Minimal PlexAlbum stub for testing."""

    def __init__(  # noqa: D107
        self,
        tracks: list[Any],
        title: str = "Test Album",
        key: str = "/library/metadata/100",
        view_count: int = 0,
        last_viewed_at: datetime | None = None,
        album_duration: int = 0,
    ) -> None:
        self._tracks = tracks
        self.title = title
        self.key = key
        self.summary = ""
        self.year = None
        self.studio = None
        self.parentTitle = None
        self.viewCount = view_count
        self.lastViewedAt = last_viewed_at
        self.duration = album_duration

    def tracks(self) -> list[Any]:  # noqa: D102
        return self._tracks

    def getWebURL(self, baseurl: str) -> str:  # noqa: N802, D102
        return f"{baseurl}/web/index.html#!/server/item/{self.key}"

    def firstAttr(self, *attrs: str) -> str | None:  # noqa: N802, D102
        return None

    def markPlayed(self) -> None:  # noqa: D102, N802
        pass

    def markUnplayed(self) -> None:  # noqa: D102, N802
        pass

    def reload(self) -> None:  # noqa: D102
        pass


@pytest.fixture
def audiobook_provider() -> Any:
    """Provide an audiobook-configured PlexProvider."""
    return _make_provider(LIBRARY_TYPE_AUDIOBOOKS)


@pytest.fixture
def podcast_provider() -> Any:
    """Provide a podcast-configured PlexProvider."""
    return _make_provider(LIBRARY_TYPE_PODCASTS)


@pytest.fixture
def music_provider() -> Any:
    """Provide a music-configured PlexProvider."""
    return _make_provider(LIBRARY_TYPE_MUSIC)


def _make_tracks(*specs: dict[str, Any]) -> list[FakePlexTrack]:
    """Build a list of FakePlexTrack from dict specs."""
    return [FakePlexTrack(**s) for s in specs]


def _make_album(tracks: list[Any], **kwargs: Any) -> FakePlexAlbum:
    """Build a FakePlexAlbum with the given tracks."""
    return FakePlexAlbum(tracks, **kwargs)


def _marker(start: int | None, end: int | None, tag: str | None = None) -> MagicMock:
    """Build a Plex chapter marker stub (offsets in milliseconds)."""
    return MagicMock(start=start, end=end, tag=tag, title=tag)


def _make_audiobook_album(provider: Any, *specs: dict[str, Any]) -> FakePlexAlbum:
    """
    Build an audiobook album whose children listing carries no chapter markers.

    Only the full metadata request the provider makes returns the tracks with their markers,
    like a real Plex server.

    :param provider: Provider whose full metadata request should return the tracks.
    :param specs: FakePlexTrack specs, in album order.
    """
    track_specs = [{k: v for k, v in spec.items() if k != "chapters"} for spec in specs]
    full_tracks: dict[str, FakePlexTrack] = {}
    for spec, track in zip(specs, _make_tracks(*track_specs), strict=True):
        track.chapters = spec.get("chapters", [])
        full_tracks[track.ratingKey] = track
    provider._plex_library.fetchItems = MagicMock(
        side_effect=lambda keys, **_kwargs: [full_tracks[key] for key in keys]
    )
    return _make_album(_make_tracks(*track_specs))


def _make_stream_track(container: str = "flac", has_audio_streams: bool = True) -> MagicMock:
    """Build a Plex track mock with one playable media part."""
    plex_track = MagicMock()
    plex_track.key = "/library/metadata/1"
    plex_track.duration = 123000

    audio_stream = MagicMock()
    audio_stream.samplingRate = 44100
    audio_stream.bitDepth = 16

    media_part = MagicMock()
    media_part.key = "/library/parts/1/file.flac"
    media_part.audioStreams.return_value = [audio_stream] if has_audio_streams else []

    media = MagicMock()
    media.container = container
    media.audioChannels = 2
    media.parts = [media_part]

    plex_track.media = [media]
    return plex_track


# ---------------------------------------------------------------------------
# Audiobook and podcast parsing
# ---------------------------------------------------------------------------


class TestParseAlbumWithoutArtist:
    """A Plex album has no grandparentTitle, so a missing album artist must not fall back to it."""

    @pytest.mark.asyncio
    async def test_audiobook_without_album_artist(self, audiobook_provider: Any) -> None:
        """An audiobook album without an album artist should parse without authors."""
        audiobook = await audiobook_provider._parse_audiobook(_make_album([]))

        assert audiobook.name == "Test Album"
        assert not audiobook.authors

    @pytest.mark.asyncio
    async def test_audiobook_author_from_album_artist(self, audiobook_provider: Any) -> None:
        """The album artist should become the audiobook author."""
        album = _make_album([])
        album.parentTitle = "Some Author"
        audiobook = await audiobook_provider._parse_audiobook(album)

        assert list(audiobook.authors) == ["Some Author"]

    @pytest.mark.asyncio
    async def test_podcast_without_studio_or_album_artist(self, podcast_provider: Any) -> None:
        """A podcast album without studio or album artist should parse without a publisher."""
        album = _make_album([], title="Test Podcast")
        album.genres = []
        podcast = await podcast_provider._parse_podcast(album)

        assert podcast.name == "Test Podcast"
        assert not podcast.publisher


# ---------------------------------------------------------------------------
# Audiobook chapters
# ---------------------------------------------------------------------------


class TestBuildAudiobookChapters:
    """Tests for _build_audiobook_chapters numbering behavior."""

    @pytest.mark.asyncio
    async def test_chapters_numbered_sequentially(self, audiobook_provider: Any) -> None:
        """Chapters should have sequential positions starting from 1."""
        tracks = _make_tracks(
            {"key": "/1", "title": "Intro", "duration": 3000},
            {"key": "/2", "title": "Chapter 1", "duration": 5000},
            {"key": "/3", "title": "Outro", "duration": 2000},
        )
        chapters = await audiobook_provider._build_audiobook_chapters(_make_album(tracks))

        assert len(chapters) == 3
        assert chapters[0].position == 1
        assert chapters[1].position == 2
        assert chapters[2].position == 3
        assert chapters[0].name == "Intro"
        assert chapters[1].name == "Chapter 1"
        assert chapters[2].name == "Outro"

    @pytest.mark.asyncio
    async def test_chapters_skip_tracks_without_media(self, audiobook_provider: Any) -> None:
        """Tracks without media should be skipped without creating gaps in numbering."""
        tracks = _make_tracks(
            {"key": "/1", "title": "Valid Track 1", "duration": 3000},
            {"key": "/2", "title": "No Media", "duration": 5000, "has_media": False},
            {"key": "/3", "title": "Valid Track 2", "duration": 2000},
        )
        chapters = await audiobook_provider._build_audiobook_chapters(_make_album(tracks))

        assert len(chapters) == 2
        assert chapters[0].position == 1
        assert chapters[1].position == 2
        assert chapters[0].name == "Valid Track 1"
        assert chapters[1].name == "Valid Track 2"

    @pytest.mark.asyncio
    async def test_chapters_skip_tracks_without_parts(self, audiobook_provider: Any) -> None:
        """Tracks with media but no parts should be skipped without gaps."""
        tracks = _make_tracks(
            {"key": "/1", "title": "Valid", "duration": 3000},
            {"key": "/2", "title": "No Parts", "duration": 5000, "has_parts": False},
            {"key": "/3", "title": "Another Valid", "duration": 2000},
        )
        chapters = await audiobook_provider._build_audiobook_chapters(_make_album(tracks))

        assert len(chapters) == 2
        assert chapters[0].position == 1
        assert chapters[1].position == 2

    @pytest.mark.asyncio
    async def test_chapters_cumulative_times(self, audiobook_provider: Any) -> None:
        """Chapter start/end times should be cumulative across valid tracks."""
        tracks = _make_tracks(
            {"key": "/1", "title": "First", "duration": 1000},
            {"key": "/2", "title": "Second", "duration": 2000},
            {"key": "/3", "title": "Third", "duration": 3000},
        )
        chapters = await audiobook_provider._build_audiobook_chapters(_make_album(tracks))

        assert chapters[0].start == 0.0
        assert chapters[0].end == 1.0
        assert chapters[1].start == 1.0
        assert chapters[1].end == 3.0
        assert chapters[2].start == 3.0
        assert chapters[2].end == 6.0

    @pytest.mark.asyncio
    async def test_single_file_with_embedded_chapters(self, audiobook_provider: Any) -> None:
        """A single-file book gets one chapter per marker embedded in the file."""
        album = _make_audiobook_album(
            audiobook_provider,
            {
                "key": "/1",
                "title": "Book",
                "duration": 3_600_000,
                "container": "m4b",
                "chapters": [
                    _marker(0, 600_000, "Opening Credits"),
                    _marker(600_000, 2_000_000, "One"),
                    _marker(2_000_000, 3_590_000, None),
                ],
            },
        )
        chapters = await audiobook_provider._build_audiobook_chapters(album)

        assert [(c.position, c.name, c.start, c.end) for c in chapters] == [
            (1, "Opening Credits", 0.0, 600.0),
            (2, "One", 600.0, 2000.0),
            # an unnamed marker gets the default name, the last one runs to the end of the file
            (3, "Chapter 3", 2000.0, 3600.0),
        ]
        fetch = audiobook_provider._plex_library.fetchItems
        assert fetch.call_count == 1
        assert fetch.call_args.kwargs["params"] == {"includeChapters": 1}

    @pytest.mark.asyncio
    async def test_multi_file_without_embedded_chapters(self, audiobook_provider: Any) -> None:
        """Files without markers keep making up one chapter each, in one extra request."""
        album = _make_audiobook_album(
            audiobook_provider,
            *[
                {"key": f"/{i}", "title": f"Part {i}", "duration": 60_000, "track_number": i}
                for i in range(1, 121)
            ],
        )
        chapters = await audiobook_provider._build_audiobook_chapters(album)

        assert len(chapters) == 120
        assert [c.name for c in chapters[:2]] == ["Part 1", "Part 2"]
        assert (chapters[-1].position, chapters[-1].start, chapters[-1].end) == (
            120,
            7140.0,
            7200.0,
        )
        assert audiobook_provider._plex_library.fetchItems.call_count == 1

    @pytest.mark.asyncio
    async def test_mixed_files_offset_embedded_chapters(self, audiobook_provider: Any) -> None:
        """Embedded markers are shifted by their file's offset within the book."""
        album = _make_audiobook_album(
            audiobook_provider,
            {"key": "/1", "title": "Intro", "duration": 100_000, "track_number": 1},
            {
                "key": "/2",
                "title": "Part 1",
                "duration": 1_000_000,
                "track_number": 2,
                "chapters": [
                    _marker(0, 400_000, "Chapter A"),
                    # zero-length and backwards markers are skipped
                    _marker(400_000, 400_000, "Empty"),
                    _marker(500_000, 450_000, "Backwards"),
                    _marker(400_000, 1_200_000, "Chapter B"),
                ],
            },
            # a single marker adds nothing over the track itself
            {
                "key": "/3",
                "title": "Outro",
                "duration": 50_000,
                "track_number": 3,
                "chapters": [_marker(0, 50_000, "Only")],
            },
        )
        chapters = await audiobook_provider._build_audiobook_chapters(album)

        assert [(c.position, c.name, c.start, c.end) for c in chapters] == [
            (1, "Intro", 0.0, 100.0),
            (2, "Chapter A", 100.0, 500.0),
            (3, "Chapter B", 500.0, 1100.0),
            (4, "Outro", 1100.0, 1150.0),
        ]

    @pytest.mark.asyncio
    async def test_start_only_markers_run_to_next_marker(self, audiobook_provider: Any) -> None:
        """Markers without an end run up to the next marker instead of to the end of the file."""
        album = _make_audiobook_album(
            audiobook_provider,
            {
                "key": "/1",
                "title": "Book",
                "duration": 3_600_000,
                "chapters": [
                    _marker(0, None, "One"),
                    _marker(600_000, None, "Two"),
                    _marker(2_000_000, None, "Three"),
                ],
            },
        )
        chapters = await audiobook_provider._build_audiobook_chapters(album)

        assert [(c.name, c.start, c.end) for c in chapters] == [
            ("One", 0.0, 600.0),
            ("Two", 600.0, 2000.0),
            ("Three", 2000.0, 3600.0),
        ]

    @pytest.mark.asyncio
    async def test_overlapping_markers_do_not_overlap(self, audiobook_provider: Any) -> None:
        """Chapters never overlap or leave a gap, whatever the markers' own offsets say."""
        album = _make_audiobook_album(
            audiobook_provider,
            {
                "key": "/1",
                "title": "Book",
                "duration": 1_000_000,
                "chapters": [
                    # the first marker starts after the beginning of the file
                    _marker(5_000, 500_000, "One"),
                    _marker(300_000, 800_000, "Two"),
                    # same start as the previous marker
                    _marker(300_000, 400_000, "Duplicate"),
                    # starts past the end of the file
                    _marker(1_200_000, None, "Beyond"),
                ],
            },
        )
        chapters = await audiobook_provider._build_audiobook_chapters(album)

        assert [(c.name, c.start, c.end) for c in chapters] == [
            ("One", 0.0, 300.0),
            ("Two", 300.0, 1000.0),
        ]

    @pytest.mark.asyncio
    async def test_markers_offset_next_track_without_duration(
        self, audiobook_provider: Any
    ) -> None:
        """A file without a duration still pushes the next file back by its chapters' length."""
        album = _make_audiobook_album(
            audiobook_provider,
            {
                "key": "/1",
                "title": "Part 1",
                "duration": None,
                "track_number": 1,
                "chapters": [_marker(0, 1_000_000, "A"), _marker(1_000_000, 3_000_000, "B")],
            },
            {"key": "/2", "title": "Part 2", "duration": 60_000, "track_number": 2},
        )
        chapters = await audiobook_provider._build_audiobook_chapters(album)

        assert [(c.name, c.start, c.end) for c in chapters] == [
            ("A", 0.0, 1000.0),
            ("B", 1000.0, 3000.0),
            ("Part 2", 3000.0, 3060.0),
        ]

    @pytest.mark.asyncio
    async def test_chapters_fall_back_when_markers_fail(self, audiobook_provider: Any) -> None:
        """When the markers cannot be loaded, each track becomes one chapter as before."""
        tracks = _make_tracks({"key": "/1", "title": "Book", "duration": 3_600_000})
        audiobook_provider._plex_library.fetchItems = MagicMock(
            side_effect=plexapi.exceptions.BadRequest("boom")
        )
        chapters = await audiobook_provider._build_audiobook_chapters(_make_album(tracks))

        assert [(c.position, c.name, c.start, c.end) for c in chapters] == [
            (1, "Book", 0.0, 3600.0)
        ]


class TestBuildPodcastEpisodes:
    """Tests for _build_podcast_episodes numbering behavior."""

    @pytest.mark.asyncio
    async def test_episodes_numbered_sequentially(self, podcast_provider: Any) -> None:
        """Episodes should have sequential positions starting from 1."""
        tracks = _make_tracks(
            {"key": "/1", "title": "Intro"},
            {"key": "/2", "title": "Main Episode"},
            {"key": "/3", "title": "Outro"},
        )
        episodes = await podcast_provider._build_podcast_episodes(
            _make_album(tracks, title="Test Podcast")
        )

        assert len(episodes) == 3
        assert episodes[0].position == 1
        assert episodes[1].position == 2
        assert episodes[2].position == 3
        assert episodes[0].name == "Intro"
        assert episodes[1].name == "Main Episode"
        assert episodes[2].name == "Outro"

    @pytest.mark.asyncio
    async def test_episodes_skip_tracks_without_media(self, podcast_provider: Any) -> None:
        """Tracks without media should be skipped without creating gaps."""
        tracks = _make_tracks(
            {"key": "/1", "title": "Valid Ep 1"},
            {"key": "/2", "title": "No Media", "has_media": False},
            {"key": "/3", "title": "Valid Ep 2"},
        )
        episodes = await podcast_provider._build_podcast_episodes(
            _make_album(tracks, title="Test Podcast")
        )

        assert len(episodes) == 2
        assert episodes[0].position == 1
        assert episodes[1].position == 2
        assert episodes[0].name == "Valid Ep 1"
        assert episodes[1].name == "Valid Ep 2"

    @pytest.mark.asyncio
    async def test_episode_default_name(self, podcast_provider: Any) -> None:
        """Tracks without titles should use default episode name with correct number."""
        tracks = _make_tracks(
            {"key": "/1", "title": ""},
            {"key": "/2", "title": "Has Title"},
            {"key": "/3", "title": ""},
        )
        episodes = await podcast_provider._build_podcast_episodes(
            _make_album(tracks, title="Test Podcast")
        )

        assert episodes[0].name == "Episode 1"
        assert episodes[1].name == "Has Title"
        assert episodes[2].name == "Episode 3"

    @pytest.mark.asyncio
    async def test_episode_podcast_reference(self, podcast_provider: Any) -> None:
        """Each episode should reference the parent podcast correctly."""
        tracks = _make_tracks({"key": "/1", "title": "Ep 1"})
        episodes = await podcast_provider._build_podcast_episodes(
            _make_album(tracks, title="My Podcast", key="/library/metadata/100")
        )

        assert len(episodes) == 1
        assert episodes[0].podcast.name == "My Podcast"
        assert episodes[0].podcast.item_id == "podcast:/library/metadata/100"


class TestStreamDetailsGuards:
    """Tests for library type guards in stream detail methods."""

    @pytest.mark.asyncio
    async def test_music_stream_original_uses_direct_download(self, music_provider: Any) -> None:
        """Original quality should preserve the direct Plex media part URL."""
        plex_track = _make_stream_track()
        music_provider._get_data = AsyncMock(return_value=plex_track)
        music_provider._plex_server.url.return_value = "http://plex.local/file.flac?download=1"

        result = await music_provider.get_stream_details("/library/metadata/1", MediaType.TRACK)

        assert result.stream_type == StreamType.HTTP
        assert result.path == "http://plex.local/file.flac?download=1"
        assert result.audio_format.content_type == ContentType.FLAC
        assert result.audio_format.channels == 2
        assert result.audio_format.sample_rate == 44100
        assert result.audio_format.bit_depth == 16
        plex_track.getStreamURL.assert_not_called()

    @pytest.mark.asyncio
    async def test_music_stream_uses_and_persists_plex_loudness(self, music_provider: Any) -> None:
        """Plex loudness measurements should replace dynamic normalization immediately."""
        plex_track = _make_stream_track()
        audio_stream = plex_track.media[0].parts[0].audioStreams.return_value[0]
        audio_stream.loudness = -4.43
        audio_stream.albumGain = -10.0
        music_provider._get_data = AsyncMock(return_value=plex_track)
        music_provider._plex_server.url.return_value = "http://plex.local/file.flac?download=1"

        result = await music_provider.get_stream_details("/library/metadata/1", MediaType.TRACK)
        await asyncio.sleep(0)

        assert result.loudness == -4.43
        assert result.loudness_album == -8.0
        music_provider.mass.streams.audio_analysis.set_track_loudness.assert_awaited_once_with(
            item_id="/library/metadata/1",
            provider_instance_id_or_domain="plex_instance_1",
            loudness=-4.43,
            loudness_album=-8.0,
        )

    @pytest.mark.asyncio
    async def test_music_stream_ignores_invalid_plex_loudness(self, music_provider: Any) -> None:
        """Invalid Plex measurements must not produce unsafe gain corrections."""
        plex_track = _make_stream_track()
        plex_track.media[0].parts[0].audioStreams.return_value[0].loudness = "-inf"
        music_provider._get_data = AsyncMock(return_value=plex_track)
        music_provider._plex_server.url.return_value = "http://plex.local/file.flac?download=1"

        result = await music_provider.get_stream_details("/library/metadata/1", MediaType.TRACK)

        assert result.loudness is None
        assert result.loudness_album is None
        music_provider.mass.streams.audio_analysis.set_track_loudness.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_music_stream_without_media_parts_raises_not_found(
        self, music_provider: Any
    ) -> None:
        """Tracks without playable media parts should raise MediaNotFoundError."""
        plex_track = _make_stream_track()
        plex_track.media[0].parts = []
        music_provider._get_data = AsyncMock(return_value=plex_track)

        with pytest.raises(MediaNotFoundError, match="has no playable media parts"):
            await music_provider.get_stream_details("/library/metadata/1", MediaType.TRACK)

    @pytest.mark.asyncio
    async def test_music_stream_transcoded_uses_plex_hls(self) -> None:
        """Configured bitrate should request Plex HLS transcoding for music tracks."""
        provider = _make_provider(stream_quality=STREAM_QUALITY_128)
        plex_track = _make_stream_track()
        provider._get_data = AsyncMock(return_value=plex_track)
        provider._plex_server.url.side_effect = lambda path, _include_token: (
            f"http://plex.local{path}&X-Plex-Token=token"
        )

        result = await provider.get_stream_details("/library/metadata/1", MediaType.TRACK)
        parsed = urlparse(result.path)
        query = parse_qs(parsed.query)

        assert result.stream_type == StreamType.HLS
        assert parsed.path == "/music/:/transcode/universal/start.m3u8"
        assert query["path"] == ["/library/metadata/1"]
        assert query["protocol"] == ["hls"]
        assert query["minAudioBitrate"] == ["128"]
        assert query["maxAudioBitrate"] == ["128"]
        assert query["musicBitrate"] == ["128"]
        assert query["directStreamAudio"] == ["0"]
        assert query["X-Plex-Platform"] == ["Chrome"]
        profile_extra = query["X-Plex-Client-Profile-Extra"][0]
        assert "add-transcode-target(type=musicProfile" in profile_extra
        assert "audioCodec=opus" in profile_extra
        assert "type=upperBound&name=audio.bitrate&value=128" in profile_extra
        assert "type=lowerBound&name=audio.bitrate&value=128" in profile_extra
        assert result.audio_format.content_type == ContentType.OPUS
        assert result.audio_format.channels == 2
        assert result.audio_format.bit_rate == 128

    @pytest.mark.asyncio
    async def test_music_stream_transcode_without_audio_streams_uses_download(self) -> None:
        """Unanalyzed Plex tracks should keep the direct download fallback."""
        provider = _make_provider(stream_quality=STREAM_QUALITY_128)
        plex_track = _make_stream_track(has_audio_streams=False)
        provider._get_data = AsyncMock(return_value=plex_track)
        provider._plex_server.url.return_value = "http://plex.local/file.flac?download=1"
        provider._verify_ssl = False

        result = await provider.get_stream_details("/library/metadata/1", MediaType.TRACK)

        assert result.stream_type == StreamType.HTTP
        assert result.path == "http://plex.local/file.flac?download=1"
        assert result.audio_format.content_type == ContentType.FLAC
        assert result.audio_format.bit_rate is None
        assert result.verify_ssl is False

    @pytest.mark.asyncio
    async def test_music_stream_transcode_without_size_uses_download(self) -> None:
        """Tracks without an analyzed size should keep the direct download fallback."""
        provider = _make_provider(stream_quality=STREAM_QUALITY_128)
        plex_track = _make_stream_track()
        plex_track.media[0].parts[0].size = None
        provider._get_data = AsyncMock(return_value=plex_track)
        provider._plex_server.url.return_value = "http://plex.local/file.flac?download=1"

        result = await provider.get_stream_details("/library/metadata/1", MediaType.TRACK)

        assert result.stream_type == StreamType.HTTP
        assert result.path == "http://plex.local/file.flac?download=1"
        assert result.audio_format.content_type == ContentType.FLAC
        assert result.audio_format.bit_rate is None
        provider._plex_server.url.assert_called_once_with(
            "/library/parts/1/file.flac?download=1", True
        )

    @pytest.mark.asyncio
    async def test_podcast_episode_stream_transcoded_uses_plex_hls(self) -> None:
        """Configured bitrate should request Plex HLS transcoding for podcast episodes."""
        provider = _make_provider(LIBRARY_TYPE_PODCASTS, stream_quality=STREAM_QUALITY_128)
        plex_track = _make_stream_track()
        provider._plex_library.fetchItem = MagicMock(return_value=plex_track)
        provider._run_async = AsyncMock(
            side_effect=lambda call, *args, **kwargs: call(*args, **kwargs)
        )
        provider._plex_server.url.side_effect = lambda path, _include_token: (
            f"http://plex.local{path}&X-Plex-Token=token"
        )

        result = await provider.get_stream_details(
            "podcast_episode:/library/metadata/1", MediaType.PODCAST_EPISODE
        )
        parsed = urlparse(result.path)
        query = parse_qs(parsed.query)

        assert result.stream_type == StreamType.HLS
        assert parsed.path == "/music/:/transcode/universal/start.m3u8"
        assert query["path"] == ["/library/metadata/1"]
        assert query["maxAudioBitrate"] == ["128"]
        assert result.audio_format.content_type == ContentType.OPUS
        assert result.audio_format.bit_rate == 128
        assert result.duration == 123

    @pytest.mark.asyncio
    async def test_podcast_episode_stream_transcode_without_audio_streams_uses_download(
        self,
    ) -> None:
        """Unanalyzed podcast episodes should keep the direct download fallback."""
        provider = _make_provider(LIBRARY_TYPE_PODCASTS, stream_quality=STREAM_QUALITY_128)
        plex_track = _make_stream_track(has_audio_streams=False)
        provider._plex_library.fetchItem = MagicMock(return_value=plex_track)
        provider._run_async = AsyncMock(
            side_effect=lambda call, *args, **kwargs: call(*args, **kwargs)
        )
        provider._plex_server.url.return_value = "http://plex.local/file.flac?download=1"

        result = await provider.get_stream_details(
            "podcast_episode:/library/metadata/1", MediaType.PODCAST_EPISODE
        )

        assert result.stream_type == StreamType.HTTP
        assert result.path == "http://plex.local/file.flac?download=1"
        assert result.audio_format.content_type == ContentType.FLAC
        assert result.audio_format.bit_rate is None
        assert result.duration == 123

    @pytest.mark.asyncio
    async def test_podcast_episode_stream_transcode_without_size_uses_download(self) -> None:
        """Podcast episodes without an analyzed size should use the download fallback."""
        provider = _make_provider(LIBRARY_TYPE_PODCASTS, stream_quality=STREAM_QUALITY_128)
        plex_track = _make_stream_track()
        plex_track.media[0].parts[0].size = None
        provider._plex_library.fetchItem = MagicMock(return_value=plex_track)
        provider._run_async = AsyncMock(
            side_effect=lambda call, *args, **kwargs: call(*args, **kwargs)
        )
        provider._plex_server.url.return_value = "http://plex.local/file.flac?download=1"

        result = await provider.get_stream_details(
            "podcast_episode:/library/metadata/1", MediaType.PODCAST_EPISODE
        )

        assert result.stream_type == StreamType.HTTP
        assert result.path == "http://plex.local/file.flac?download=1"
        assert result.audio_format.content_type == ContentType.FLAC
        assert result.audio_format.bit_rate is None
        provider._plex_server.url.assert_called_once_with(
            "/library/parts/1/file.flac?download=1", True
        )

    @pytest.mark.asyncio
    async def test_single_part_audiobook_stream_transcoded_uses_plex_hls(self) -> None:
        """Configured bitrate should request Plex HLS transcoding for single-part audiobooks."""
        provider = _make_provider(LIBRARY_TYPE_AUDIOBOOKS, stream_quality=STREAM_QUALITY_128)
        album = _make_album(_make_tracks({"key": "/library/metadata/1", "duration": 123000}))
        provider._plex_library.fetchItem = MagicMock(return_value=album)
        provider._run_async = AsyncMock(
            side_effect=lambda call, *args, **kwargs: call(*args, **kwargs)
        )
        provider._plex_server.url.side_effect = lambda path, _include_token: (
            f"http://plex.local{path}&X-Plex-Token=token"
        )

        result = await provider.get_stream_details(
            "audiobook:/library/metadata/100", MediaType.AUDIOBOOK
        )
        parsed = urlparse(result.path)
        query = parse_qs(parsed.query)

        assert result.stream_type == StreamType.HLS
        assert parsed.path == "/music/:/transcode/universal/start.m3u8"
        assert query["path"] == ["/library/metadata/1"]
        assert query["maxAudioBitrate"] == ["128"]
        assert result.audio_format.content_type == ContentType.OPUS
        assert result.audio_format.bit_rate == 128

    @pytest.mark.asyncio
    async def test_single_part_audiobook_without_audio_streams_uses_download(self) -> None:
        """Unanalyzed single-part audiobooks should keep the direct download fallback."""
        provider = _make_provider(LIBRARY_TYPE_AUDIOBOOKS, stream_quality=STREAM_QUALITY_128)
        tracks = _make_tracks({"key": "/library/metadata/1", "duration": 123000})
        tracks[0].media[0].parts[0].audioStreams.return_value = []
        album = _make_album(tracks)
        provider._plex_library.fetchItem = MagicMock(return_value=album)
        provider._run_async = AsyncMock(
            side_effect=lambda call, *args, **kwargs: call(*args, **kwargs)
        )
        provider._plex_server.url.return_value = "http://plex.local/file.mp3?download=1"

        result = await provider.get_stream_details(
            "audiobook:/library/metadata/100", MediaType.AUDIOBOOK
        )

        assert result.stream_type == StreamType.HTTP
        assert result.path == "http://plex.local/file.mp3?download=1"
        assert result.audio_format.content_type == ContentType.MP3
        assert result.audio_format.bit_rate is None
        assert result.duration == 123

    @pytest.mark.asyncio
    async def test_single_part_audiobook_without_size_uses_download(self) -> None:
        """Single-part audiobooks without an analyzed size should use the download fallback."""
        provider = _make_provider(LIBRARY_TYPE_AUDIOBOOKS, stream_quality=STREAM_QUALITY_128)
        tracks = _make_tracks({"key": "/library/metadata/1", "duration": 123000})
        tracks[0].media[0].parts[0].size = None
        album = _make_album(tracks)
        provider._plex_library.fetchItem = MagicMock(return_value=album)
        provider._run_async = AsyncMock(
            side_effect=lambda call, *args, **kwargs: call(*args, **kwargs)
        )
        provider._plex_server.url.return_value = "http://plex.local/file.mp3?download=1"

        result = await provider.get_stream_details(
            "audiobook:/library/metadata/100", MediaType.AUDIOBOOK
        )

        assert result.stream_type == StreamType.HTTP
        assert result.path == "http://plex.local/file.mp3?download=1"
        assert result.audio_format.content_type == ContentType.MP3
        assert result.audio_format.bit_rate is None
        assert result.duration == 123
        provider._plex_server.url.assert_called_once_with(
            "/library/metadata/1/part?download=1", True
        )

    @pytest.mark.asyncio
    async def test_music_stream_invalid_quality_falls_back_to_original(self) -> None:
        """Invalid stored quality values should not prevent playback."""
        provider = _make_provider(stream_quality="invalid")
        plex_track = _make_stream_track()
        provider._get_data = AsyncMock(return_value=plex_track)
        provider._plex_server.url.return_value = "http://plex.local/file.flac?download=1"

        result = await provider.get_stream_details("/library/metadata/1", MediaType.TRACK)

        assert result.stream_type == StreamType.HTTP
        assert result.path == "http://plex.local/file.flac?download=1"
        plex_track.getStreamURL.assert_not_called()

    @pytest.mark.asyncio
    async def test_run_async_refreshes_myplex_token(self, music_provider: Any) -> None:
        """Plex API calls should refresh the authenticated account token."""
        music_provider.get_setup_value = MagicMock(return_value="auth_token")

        result = await music_provider._run_async(lambda: "ok")

        assert result == "ok"
        music_provider._myplex_account.ping.assert_called_once_with()

    @pytest.mark.asyncio
    async def test_audiobook_stream_rejects_music_library(self, music_provider: Any) -> None:
        """_get_audiobook_stream_details should raise when library type is music."""
        with pytest.raises(MediaNotFoundError, match="not configured for audiobooks"):
            await music_provider._get_audiobook_stream_details("audiobook:/library/metadata/1")

    @pytest.mark.asyncio
    async def test_audiobook_stream_rejects_podcast_library(self, podcast_provider: Any) -> None:
        """_get_audiobook_stream_details should raise when library type is podcasts."""
        with pytest.raises(MediaNotFoundError, match="not configured for audiobooks"):
            await podcast_provider._get_audiobook_stream_details("audiobook:/library/metadata/1")

    @pytest.mark.asyncio
    async def test_podcast_stream_rejects_music_library(self, music_provider: Any) -> None:
        """_get_podcast_episode_stream_details should raise when library type is music."""
        with pytest.raises(MediaNotFoundError, match="not configured for podcasts"):
            await music_provider._get_podcast_episode_stream_details(
                "podcast_episode:/library/metadata/1"
            )

    @pytest.mark.asyncio
    async def test_podcast_stream_rejects_audiobook_library(self, audiobook_provider: Any) -> None:
        """_get_podcast_episode_stream_details should raise when library type is audiobooks."""
        with pytest.raises(MediaNotFoundError, match="not configured for podcasts"):
            await audiobook_provider._get_podcast_episode_stream_details(
                "podcast_episode:/library/metadata/1"
            )


class TestSupportedFeaturesProperty:
    """The supported_features property reflects the configured library type."""

    def test_music_returns_all_music_features(self) -> None:
        """A music library exposes the full music feature set."""
        result = _make_provider(LIBRARY_TYPE_MUSIC).supported_features

        assert ProviderFeature.LIBRARY_ARTISTS in result
        assert ProviderFeature.LIBRARY_ALBUMS in result
        assert ProviderFeature.LIBRARY_TRACKS in result
        assert ProviderFeature.LIBRARY_PLAYLISTS in result
        assert ProviderFeature.PLAYLIST_TRACKS_EDIT in result
        assert ProviderFeature.PLAYLIST_TRACKS_MOVE in result
        assert ProviderFeature.LIBRARY_AUDIOBOOKS not in result
        assert ProviderFeature.LIBRARY_PODCASTS not in result

    def test_audiobooks_returns_only_audiobook_features(self) -> None:
        """An audiobooks library narrows the feature set to audiobooks."""
        result = _make_provider(LIBRARY_TYPE_AUDIOBOOKS).supported_features

        assert ProviderFeature.LIBRARY_AUDIOBOOKS in result
        assert ProviderFeature.BROWSE in result
        assert ProviderFeature.SEARCH in result
        assert ProviderFeature.LIBRARY_ARTISTS not in result
        assert ProviderFeature.LIBRARY_ALBUMS not in result
        assert ProviderFeature.LIBRARY_TRACKS not in result
        assert ProviderFeature.LIBRARY_PLAYLISTS not in result
        assert ProviderFeature.PLAYLIST_TRACKS_EDIT not in result
        assert ProviderFeature.PLAYLIST_TRACKS_MOVE not in result
        assert ProviderFeature.LIBRARY_PODCASTS not in result

    def test_podcasts_returns_only_podcast_features(self) -> None:
        """A podcasts library narrows the feature set to podcasts."""
        result = _make_provider(LIBRARY_TYPE_PODCASTS).supported_features

        assert ProviderFeature.LIBRARY_PODCASTS in result
        assert ProviderFeature.BROWSE in result
        assert ProviderFeature.SEARCH in result
        assert ProviderFeature.LIBRARY_ARTISTS not in result
        assert ProviderFeature.LIBRARY_ALBUMS not in result
        assert ProviderFeature.LIBRARY_TRACKS not in result
        assert ProviderFeature.LIBRARY_PLAYLISTS not in result
        assert ProviderFeature.PLAYLIST_TRACKS_EDIT not in result
        assert ProviderFeature.PLAYLIST_TRACKS_MOVE not in result
        assert ProviderFeature.LIBRARY_AUDIOBOOKS not in result


# ---------------------------------------------------------------------------
# Resume / progress system tests
# ---------------------------------------------------------------------------


class TestCalcResumePosition:
    """Tests for _calc_resume_position_ms."""

    @pytest.mark.asyncio
    async def test_no_progress_returns_zero(self, audiobook_provider: Any) -> None:
        """When no track has a viewOffset, resume position is zero."""
        tracks = _make_tracks(
            {"duration": 10000, "view_offset": 0},
            {"duration": 20000, "view_offset": 0},
        )
        result = await audiobook_provider._calc_resume_position_ms(
            _make_album(tracks), fully_played=False
        )
        assert result == 0

    @pytest.mark.asyncio
    async def test_last_offset_determines_position(self, audiobook_provider: Any) -> None:
        """The last track with a non-zero viewOffset sets the resume point."""
        tracks = _make_tracks(
            {"duration": 10000, "view_offset": 5000},
            {"duration": 20000, "view_offset": 12000},
        )
        result = await audiobook_provider._calc_resume_position_ms(
            _make_album(tracks), fully_played=False
        )
        assert result == 10000 + 12000

    @pytest.mark.asyncio
    async def test_fully_played_with_no_offset_uses_album_duration(
        self, audiobook_provider: Any
    ) -> None:
        """When fully played and no offsets, return album duration."""
        tracks = _make_tracks(
            {"duration": 10000, "view_offset": 0},
            {"duration": 20000, "view_offset": 0},
        )
        result = await audiobook_provider._calc_resume_position_ms(
            _make_album(tracks, album_duration=30000), fully_played=True
        )
        assert result == 30000

    @pytest.mark.asyncio
    async def test_mixed_offsets_with_gap(self, audiobook_provider: Any) -> None:
        """Only the last offset matters; gaps are ignored."""
        tracks = _make_tracks(
            {"duration": 10000, "view_offset": 8000},
            {"duration": 20000, "view_offset": 0},
            {"duration": 15000, "view_offset": 5000},
        )
        result = await audiobook_provider._calc_resume_position_ms(
            _make_album(tracks), fully_played=False
        )
        assert result == 30000 + 5000


class TestFindTrackForPosition:
    """Tests for _find_track_for_position."""

    @pytest.mark.asyncio
    async def test_position_in_first_track(self, audiobook_provider: Any) -> None:
        """Position inside the first track returns it with correct offset."""
        tracks = _make_tracks(
            {"key": "/1", "duration": 10000},
            {"key": "/2", "duration": 20000},
        )
        track, offset = await audiobook_provider._find_track_for_position(
            _make_album(tracks), position=5
        )
        assert track is not None
        assert track.key == "/1"
        assert offset == 5000  # 5 seconds = 5000 ms

    @pytest.mark.asyncio
    async def test_position_in_second_track(self, audiobook_provider: Any) -> None:
        """Position inside second track returns it with offset relative to track start."""
        tracks = _make_tracks(
            {"key": "/1", "duration": 10000},
            {"key": "/2", "duration": 20000},
        )
        track, offset = await audiobook_provider._find_track_for_position(
            _make_album(tracks), position=12
        )
        assert track is not None
        assert track.key == "/2"
        assert offset == 2000

    @pytest.mark.asyncio
    async def test_position_past_end_clamps_to_last_track(self, audiobook_provider: Any) -> None:
        """Position beyond all tracks clamps to the end of the last track."""
        tracks = _make_tracks(
            {"key": "/1", "duration": 10000},
            {"key": "/2", "duration": 20000},
        )
        track, offset = await audiobook_provider._find_track_for_position(
            _make_album(tracks), position=40
        )
        assert track is not None
        assert track.key == "/2"
        assert offset == 20000  # full duration of last track

    @pytest.mark.asyncio
    async def test_empty_album_returns_none(self, audiobook_provider: Any) -> None:
        """An album with no tracks returns (None, 0)."""
        track, offset = await audiobook_provider._find_track_for_position(
            _make_album([]), position=5
        )
        assert track is None
        assert offset == 0


class TestOnPlayed:
    """Tests for on_played progress sync."""

    @staticmethod
    def _setup_call_log(provider: Any, album: Any) -> list[Any]:
        """Attach run_async logger and fetchItem mock to a provider."""
        provider._plex_library.fetchItem = MagicMock(return_value=album)
        call_log: list[Any] = []

        async def _run_async(call: Any, *args: Any, **kwargs: Any) -> Any:
            call_log.append((call, args, kwargs))
            return call(*args, **kwargs)

        provider._run_async = _run_async
        return call_log

    @pytest.mark.asyncio
    async def test_fully_played_calls_mark_played(self, audiobook_provider: Any) -> None:
        """When fully_played=True, markPlayed is called on the album."""
        album = _make_album(
            _make_tracks({"key": "/1", "duration": 10000}),
            key="/library/metadata/100",
        )
        call_log = self._setup_call_log(audiobook_provider, album)

        await audiobook_provider.on_played(
            MediaType.AUDIOBOOK,
            "audiobook:/library/metadata/100",
            fully_played=True,
            position=0,
            media_item=MagicMock(),
        )

        assert any(call_info[0] == album.markPlayed for call_info in call_log)

    @pytest.mark.asyncio
    async def test_zero_position_calls_mark_unplayed(self, audiobook_provider: Any) -> None:
        """When position is 0, markUnplayed is called on the album."""
        album = _make_album(
            _make_tracks({"key": "/1", "duration": 10000}),
            key="/library/metadata/100",
        )
        call_log = self._setup_call_log(audiobook_provider, album)

        await audiobook_provider.on_played(
            MediaType.AUDIOBOOK,
            "audiobook:/library/metadata/100",
            fully_played=False,
            position=0,
            media_item=MagicMock(),
        )

        assert any(call_info[0] == album.markUnplayed for call_info in call_log)

    @pytest.mark.asyncio
    async def test_mid_position_updates_timeline(self, audiobook_provider: Any) -> None:
        """When position is in the middle, updateTimeline is called on the correct track."""
        track = FakePlexTrack(key="/1", duration=30000)
        album = _make_album([track], key="/library/metadata/100")
        call_log = self._setup_call_log(audiobook_provider, album)

        await audiobook_provider.on_played(
            MediaType.AUDIOBOOK,
            "audiobook:/library/metadata/100",
            fully_played=False,
            position=10,
            media_item=MagicMock(),
            is_playing=True,
        )

        assert any(
            call_info[0] == track.updateTimeline and call_info[2].get("state") == "playing"
            for call_info in call_log
        )

    @pytest.mark.asyncio
    async def test_skip_back_clears_later_track_progress(self, audiobook_provider: Any) -> None:
        """Later tracks holding a position are unscrobbled, earlier ones are left alone."""
        first = FakePlexTrack(key="/1", duration=10000, track_number=1, view_offset=9000)
        second = FakePlexTrack(key="/2", duration=10000, track_number=2)
        third = FakePlexTrack(key="/3", duration=10000, track_number=3, view_offset=5000)
        fourth = FakePlexTrack(key="/4", duration=10000, track_number=4)
        album = _make_album([first, second, third, fourth], key="/library/metadata/100")
        call_log = self._setup_call_log(audiobook_provider, album)

        await audiobook_provider.on_played(
            MediaType.AUDIOBOOK,
            "audiobook:/library/metadata/100",
            fully_played=False,
            position=15,
            media_item=MagicMock(),
        )

        unplayed = [
            call_info[0]
            for call_info in call_log
            if getattr(call_info[0], "__name__", None) == "markUnplayed"
        ]
        assert unplayed == [third.markUnplayed]
        assert third.viewOffset == 0
        assert first.viewOffset == 9000
        # the resume position now comes from the track just written, not the stale later one
        second.viewOffset = 5000
        assert await audiobook_provider._calc_resume_position_ms(album, False) == 15000

    @pytest.mark.asyncio
    async def test_no_stale_progress_writes_nothing_extra(self, audiobook_provider: Any) -> None:
        """Without a position on a later track, only the timeline is updated."""
        tracks = [
            FakePlexTrack(key="/1", duration=10000, track_number=1),
            FakePlexTrack(key="/2", duration=10000, track_number=2),
        ]
        album = _make_album(tracks, key="/library/metadata/100")
        call_log = self._setup_call_log(audiobook_provider, album)

        await audiobook_provider.on_played(
            MediaType.AUDIOBOOK,
            "audiobook:/library/metadata/100",
            fully_played=False,
            position=5,
            media_item=MagicMock(),
        )

        assert not any(
            getattr(call_info[0], "__name__", None) == "markUnplayed" for call_info in call_log
        )

    @pytest.mark.asyncio
    async def test_podcast_episode_keeps_other_episodes_progress(
        self, podcast_provider: Any
    ) -> None:
        """Podcast episodes are separate items, so other episodes keep their positions."""
        first = FakePlexTrack(key="/1", duration=10000, track_number=1)
        second = FakePlexTrack(key="/2", duration=10000, track_number=2, view_offset=5000)
        album = _make_album([first, second], key="/library/metadata/100")
        call_log = self._setup_call_log(podcast_provider, album)

        await podcast_provider.on_played(
            MediaType.PODCAST,
            "podcast:/library/metadata/100",
            fully_played=False,
            position=5,
            media_item=MagicMock(),
        )

        assert not any(
            getattr(call_info[0], "__name__", None) == "markUnplayed" for call_info in call_log
        )
        assert second.viewOffset == 5000


class TestGetResumePosition:
    """Tests for get_resume_position."""

    @pytest.mark.asyncio
    async def test_audiobook_with_progress(self, audiobook_provider: Any) -> None:
        """Returns correct resume position for an audiobook with track offsets."""
        tracks = _make_tracks(
            {"duration": 10000, "view_offset": 0},
            {"duration": 20000, "view_offset": 15000},
        )
        viewed_at = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)
        album = _make_album(tracks, key="/library/metadata/100", last_viewed_at=viewed_at)

        audiobook_provider._plex_library.fetchItem = MagicMock(return_value=album)

        fully_played, position_ms, timestamp = await audiobook_provider.get_resume_position(
            "audiobook:/library/metadata/100", MediaType.AUDIOBOOK
        )

        assert fully_played is False
        assert position_ms == 10000 + 15000
        assert timestamp == viewed_at

    @pytest.mark.asyncio
    async def test_fully_played_audiobook(self, audiobook_provider: Any) -> None:
        """When fully played, returns album duration as resume position."""
        tracks = _make_tracks({"duration": 30000, "view_offset": 0})
        album = _make_album(tracks, key="/library/metadata/100", view_count=1, album_duration=30000)

        audiobook_provider._plex_library.fetchItem = MagicMock(return_value=album)

        fully_played, position_ms, _ = await audiobook_provider.get_resume_position(
            "audiobook:/library/metadata/100", MediaType.AUDIOBOOK
        )

        assert fully_played is True
        assert position_ms == 30000

    @pytest.mark.asyncio
    async def test_track_progress_time_beats_older_album_time(
        self, audiobook_provider: Any
    ) -> None:
        """Progress reported on a track by another app dates the resume point."""
        tracks = _make_tracks({"duration": 100000, "view_offset": 52000})
        album_viewed_at = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)
        track_viewed_at = datetime(2024, 1, 2, 12, 0, 0)  # noqa: DTZ001 - plexapi returns naive times
        tracks[0].lastViewedAt = track_viewed_at
        album = _make_album(tracks, key="/library/metadata/100", last_viewed_at=album_viewed_at)

        audiobook_provider._plex_library.fetchItem = MagicMock(return_value=album)

        _, position_ms, timestamp = await audiobook_provider.get_resume_position(
            "audiobook:/library/metadata/100", MediaType.AUDIOBOOK
        )

        assert position_ms == 52000
        assert timestamp == track_viewed_at.astimezone(UTC)

    @pytest.mark.asyncio
    async def test_naive_plex_time_is_read_as_local_time(
        self, audiobook_provider: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A naive time from plexapi is local time, so it converts to UTC with the zone offset."""
        monkeypatch.setenv("TZ", "America/New_York")
        time.tzset()
        try:
            # plexapi turns Plex's epoch seconds into naive local time like this
            viewed_at = datetime.fromtimestamp(1797025873)  # noqa: DTZ006
            tracks = _make_tracks({"duration": 100000, "view_offset": 52000})
            tracks[0].lastViewedAt = viewed_at
            album = _make_album(tracks, key="/library/metadata/100")
            audiobook_provider._plex_library.fetchItem = MagicMock(return_value=album)

            _, _, timestamp = await audiobook_provider.get_resume_position(
                "audiobook:/library/metadata/100", MediaType.AUDIOBOOK
            )
        finally:
            monkeypatch.delenv("TZ")
            time.tzset()

        assert timestamp == datetime.fromtimestamp(1797025873, tz=UTC)

    @pytest.mark.asyncio
    async def test_finished_book_listened_again_is_not_fully_played(
        self, audiobook_provider: Any
    ) -> None:
        """A book played before but holding a track position resumes at that position."""
        tracks = _make_tracks({"duration": 100000, "view_offset": 52000})
        album = _make_album(tracks, key="/library/metadata/100", view_count=1)

        audiobook_provider._plex_library.fetchItem = MagicMock(return_value=album)

        fully_played, position_ms, _ = await audiobook_provider.get_resume_position(
            "audiobook:/library/metadata/100", MediaType.AUDIOBOOK
        )

        assert fully_played is False
        assert position_ms == 52000

    @pytest.mark.asyncio
    async def test_podcast_episode_reads_own_view_offset(self, podcast_provider: Any) -> None:
        """Podcast episode reads its own track-level viewOffset for resume position."""
        episode_track = FakePlexTrack(
            key="/library/metadata/200",
            duration=15000,
            view_offset=12000,
            parent_key="/library/metadata/100",
        )

        podcast_provider._plex_library.fetchItem = MagicMock(return_value=episode_track)

        fully_played, position_ms, _ = await podcast_provider.get_resume_position(
            "podcast_episode:/library/metadata/200", MediaType.PODCAST_EPISODE
        )

        assert fully_played is False
        assert position_ms == 12000
        # Verify we did NOT fetch the parent album
        assert podcast_provider._plex_library.fetchItem.call_count == 1

    @pytest.mark.asyncio
    async def test_podcast_episode_reads_own_fully_played(self, podcast_provider: Any) -> None:
        """Podcast episode reads its own viewCount to determine fully_played."""
        episode_track = FakePlexTrack(
            key="/library/metadata/200",
            duration=15000,
            view_offset=0,
            parent_key="/library/metadata/100",
        )

        podcast_provider._plex_library.fetchItem = MagicMock(return_value=episode_track)

        # Simulate viewCount by overriding the viewCount attribute
        episode_track.viewCount = 1

        fully_played, position_ms, _ = await podcast_provider.get_resume_position(
            "podcast_episode:/library/metadata/200", MediaType.PODCAST_EPISODE
        )

        assert fully_played is True
        assert position_ms == 0

    @pytest.mark.asyncio
    async def test_not_found_raises_media_not_found(self, audiobook_provider: Any) -> None:
        """If the Plex item is missing, MediaNotFoundError is raised."""
        audiobook_provider._run_async = AsyncMock(
            side_effect=plexapi.exceptions.NotFound("Item not found")
        )

        with pytest.raises(MediaNotFoundError):
            await audiobook_provider.get_resume_position(
                "audiobook:/library/metadata/999", MediaType.AUDIOBOOK
            )


# ---------------------------------------------------------------------------
# stale library-mapping cleanup (idempotent, runs on load)
# ---------------------------------------------------------------------------


class TestCleanupStaleLibraryMappings:
    """Tests for _cleanup_stale_library_mappings removing entries not matching the type."""

    @staticmethod
    def _setup_mocks(provider: Any, query_result: list[dict[str, Any]] | None = None) -> Any:
        """Wire standard mocks onto provider.mass for the cleanup tests."""
        provider.mass.music.database = MagicMock()
        provider.mass.music.database.get_rows_from_query = AsyncMock(
            return_value=query_result or []
        )
        provider.mass.music.get_controller = MagicMock()
        mock_ctrl = MagicMock()
        mock_ctrl.remove_provider_mappings = AsyncMock()
        provider.mass.music.get_controller.return_value = mock_ctrl
        return mock_ctrl

    @pytest.mark.asyncio
    async def test_music_library_cleans_non_music_types(self) -> None:
        """A music library removes mappings for the 3 non-music media types."""
        provider = _make_provider(LIBRARY_TYPE_MUSIC)
        mock_ctrl = self._setup_mocks(provider, query_result=[{"item_id": 10}])

        await provider._cleanup_stale_library_mappings()

        # stale for music = audiobook, podcast, podcast_episode
        assert provider.mass.music.get_controller.call_count == 3
        mock_ctrl.remove_provider_mappings.assert_has_awaits(
            [mock.call(10, "plex_instance_1")] * 3, any_order=True
        )

    @pytest.mark.asyncio
    async def test_audiobooks_library_cleans_all_other_types(self) -> None:
        """An audiobooks library removes mappings for the 6 non-audiobook media types."""
        provider = _make_provider(LIBRARY_TYPE_AUDIOBOOKS)
        mock_ctrl = self._setup_mocks(provider, query_result=[{"item_id": 1}])

        await provider._cleanup_stale_library_mappings()

        # stale for audiobooks = artist, album, track, playlist, podcast, podcast_episode
        assert provider.mass.music.get_controller.call_count == 6
        assert mock_ctrl.remove_provider_mappings.await_count == 6

    @pytest.mark.asyncio
    async def test_no_stale_rows_removes_nothing(self) -> None:
        """With no stale mappings present, no removals are performed."""
        provider = _make_provider(LIBRARY_TYPE_MUSIC)
        mock_ctrl = self._setup_mocks(provider, query_result=[])

        await provider._cleanup_stale_library_mappings()

        mock_ctrl.remove_provider_mappings.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_missing_database_returns_early(self) -> None:
        """Cleanup is a no-op when the music database is not available."""
        provider = _make_provider(LIBRARY_TYPE_MUSIC)
        provider.mass.music.database = None
        provider.mass.music.get_controller = MagicMock()

        await provider._cleanup_stale_library_mappings()

        provider.mass.music.get_controller.assert_not_called()


# ---------------------------------------------------------------------------
# artist lookup / fake artist creation
# ---------------------------------------------------------------------------


class TestGetOrCreateArtistByName:
    """Tests for _get_or_create_artist_by_name matching."""

    @pytest.mark.asyncio
    async def test_substring_match_returns_fake_artist(self) -> None:
        """When query returns a substring match (e.g. 'Air Supply' for 'Air'), create a fake Artist."""
        provider = _make_provider()
        partial_match_artist = Artist(
            item_id="102",
            provider="plex_instance_1",
            name="Air Supply",
            provider_mappings={
                ProviderMapping(
                    item_id="102",
                    provider_domain="plex",
                    provider_instance="plex_instance_1",
                )
            },
        )
        provider.mass.music.artists.get_library_items_by_query = AsyncMock(
            return_value=[partial_match_artist]
        )

        result = await provider._get_or_create_artist_by_name("Air")

        assert isinstance(result, Artist)
        assert result.name == "Air"
        assert result.item_id == f"{FAKE_ARTIST_PREFIX}Air"

    @pytest.mark.asyncio
    async def test_capitalization_difference_returns_existing_artist_mapping(self) -> None:
        """A capitalization-only difference (e.g. 'Air' vs 'AIR') reuses the library artist."""
        provider = _make_provider()
        existing_artist = Artist(
            item_id="101",
            provider="plex_instance_1",
            name="Air",
            provider_mappings={
                ProviderMapping(
                    item_id="101",
                    provider_domain="plex",
                    provider_instance="plex_instance_1",
                )
            },
        )
        provider.mass.music.artists.get_library_items_by_query = AsyncMock(
            return_value=[existing_artist]
        )

        result = await provider._get_or_create_artist_by_name("AIR")

        assert isinstance(result, ItemMapping)
        assert result.name == "Air"
        assert result.item_id == "101"


@pytest.mark.parametrize(
    "path", ["/library/metadata/42/thumb/1700000001", "/library/metadata/7/thumb/1"]
)
def test_accepts_stored_image_path_thumbnails(music_provider: Any, path: str) -> None:
    """Thumbnails of Plex library items are accepted as stored image paths."""
    assert music_provider.accepts_stored_image_path(path)


@pytest.mark.parametrize(
    "path",
    [
        "",
        "@evil.com/x",
        "//evil.com/x",
        "http://evil/x",
        "library/metadata/42/thumb/1",
        "/library/metadata/42/thumb/1?X-Plex-Token=x",
        "/library/metadata/42/thumb/1#x",
        "/library/metadata/42/thumb/1/../../../sections/1/refresh",
        "/library/metadata/42/thumb/1\n",
        "/library/metadata/42\\thumb/1",
        "/library/sections/1/refresh",
        "/:/scrobble?key=42&identifier=com.plexapp.plugins.library",
        "/playlists/42/composite/1700000000",
    ],
)
def test_accepts_stored_image_path_refuses_paths(music_provider: Any, path: str) -> None:
    """Anything but a library item thumbnail is refused."""
    assert not music_provider.accepts_stored_image_path(path)


@pytest.mark.parametrize(
    "path",
    [
        "/library/metadata/42/thumb/1700000001",
        "/library/collections/9/composite/1700000002",
        "/playlists/42/composite/1700000000",
    ],
)
async def test_resolve_image_signs_plex_artwork(music_provider: Any, path: str) -> None:
    """Artwork paths the provider stores are resolved with the Plex token."""
    music_provider._plex_server.url.return_value = f"http://plex.local{path}?X-Plex-Token=t"

    assert await music_provider.resolve_image(path) == f"http://plex.local{path}?X-Plex-Token=t"
    music_provider._plex_server.url.assert_called_once_with(path, True)


@pytest.mark.parametrize(
    "path",
    [
        "@evil.com/x.jpg",
        "/library/sections/1/refresh",
        "/library/metadata/42/thumb/1/../../../sections/1/refresh",
        "/library/metadata/42",
        "https://elsewhere.example/cover.jpg",
    ],
)
async def test_resolve_image_refuses_other_paths(music_provider: Any, path: str) -> None:
    """Any other path resolves to no image and is never signed."""
    assert await music_provider.resolve_image(path) is None
    music_provider._plex_server.url.assert_not_called()


class TestOnPlayedEndOfBook:
    """Tests that a progress report at the very end of an unfinished audiobook is not synced."""

    @pytest.mark.asyncio
    async def test_position_at_the_end_is_not_written(self, audiobook_provider: Any) -> None:
        """A book that is not finished keeps its Plex position when MA reports its end."""
        tracks = _make_tracks({"duration": 103238100, "view_offset": 66000000})
        tracks[0].updateTimeline = MagicMock()
        album = _make_album(tracks, key="/library/metadata/100")
        audiobook_provider._plex_library.fetchItem = MagicMock(return_value=album)

        await audiobook_provider.on_played(
            MediaType.AUDIOBOOK,
            "audiobook:/library/metadata/100",
            fully_played=False,
            position=103238,
            media_item=MagicMock(),
        )

        tracks[0].updateTimeline.assert_not_called()

    @pytest.mark.asyncio
    async def test_position_before_the_end_is_written(self, audiobook_provider: Any) -> None:
        """A position inside the book is still synced."""
        tracks = _make_tracks({"duration": 103238100, "view_offset": 0})
        tracks[0].updateTimeline = MagicMock()
        album = _make_album(tracks, key="/library/metadata/100")
        audiobook_provider._plex_library.fetchItem = MagicMock(return_value=album)

        await audiobook_provider.on_played(
            MediaType.AUDIOBOOK,
            "audiobook:/library/metadata/100",
            fully_played=False,
            position=66000,
            media_item=MagicMock(),
        )

        tracks[0].updateTimeline.assert_called_once()
