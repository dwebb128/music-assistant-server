# ruff: noqa: INP001, T201
"""
Add the newest resume point lookup to the player queue controller of a nightly image.

Run with the image's own Python, with the path of its music_assistant package. Every change is
made at an exact place in the code: when the nightly changed there, this fails instead of
mixing versions.
"""

import sys
from pathlib import Path

package = Path(sys.argv[1])
controller = package / "controllers" / "player_queues" / "controller.py"
constants = package / "controllers" / "player_queues" / "constants.py"

HELPER = '    async def _newest_resume_position(self, queue_item: QueueItem, queue_position: float) -> float:\n        """\n        Return where a resumed audiobook or podcast episode goes on: its newest resume point.\n\n        Another app that plays it from the same music source can have moved it on since this\n        queue played it. Any other item, or one whose resume point can not be read, resumes at\n        the position the queue left it at.\n\n        :param queue_item: The item the queue resumes.\n        :param queue_position: The position the queue left the item at, in seconds.\n        """\n        media_item = queue_item.media_item\n        if not isinstance(media_item, Audiobook | PodcastEpisode):\n            return queue_position\n        try:\n            fully_played, position_ms = await self.mass.music.get_resume_position(\n                media_item, userid=queue_item.userid\n            )\n        except (MusicAssistantError, aiohttp.ClientError, OSError, TimeoutError) as err:\n            # a music source that can not be reached must not keep the queue from resuming\n            self.logger.debug(\n                "Could not read the resume point of %s, resuming where the queue left it: %s",\n                queue_item.name,\n                err,\n            )\n            return queue_position\n        newest_position = max(0.0, (position_ms - 500) / 1000)\n        if (\n            fully_played\n            or not position_ms\n            or abs(newest_position - queue_position) < NEWER_RESUME_POINT_MIN_SECONDS\n        ):\n            return queue_position\n        self.logger.info(\n            "Resuming %s at %ds, where it was last played, instead of at %ds",\n            queue_item.name,\n            newest_position,\n            queue_position,\n        )\n        media_item.resume_position_ms = position_ms\n        return newest_position\n\n'

CONSTANT = "# An audiobook or podcast episode resumes at a resume point another app set only when it lies at\n# least this many seconds from where the queue left it, so a resume within one app stays put.\nNEWER_RESUME_POINT_MIN_SECONDS = 5\n"

RESUME_OLD = (
    "        else:\n"
    "            resume_pos = queue.resume_pos or self._last_played_position(queue)\n"
    "\n"
    "        if queue.ended and len(queue_items) > 0:"
)
RESUME_NEW = (
    "        else:\n"
    "            resume_pos = queue.resume_pos or self._last_played_position(queue)\n"
    "            if resume_item is not None and not queue.ended:\n"
    "                resume_pos = await self._newest_resume_position(resume_item, resume_pos)\n"
    "\n"
    "        if queue.ended and len(queue_items) > 0:"
)
ANCHOR = "    async def _seek_in_file(\n"
CONSTANTS_IMPORT = "from music_assistant.controllers.player_queues.constants import (\n"


def replace_once(text: str, old: str, new: str, what: str) -> str:
    """Replace the one occurrence of old, or stop the build."""
    if text.count(old) != 1:
        sys.exit(f"patch failed: {what} not found exactly once in the nightly's code")
    return text.replace(old, new)


code = controller.read_text()
if "_newest_resume_position" in code:
    sys.exit("patch failed: the nightly already has _newest_resume_position")
for needed in ("Audiobook", "PodcastEpisode", "MusicAssistantError"):
    if needed not in code:
        sys.exit(f"patch failed: the nightly's controller no longer imports {needed}")
code = replace_once(code, RESUME_OLD, RESUME_NEW, "the resume position of resume()")
code = replace_once(code, ANCHOR, HELPER + ANCHOR, "_seek_in_file()")
if "\nimport aiohttp\n" not in code:
    code = replace_once(
        code, "\nimport asyncio\n", "\nimport asyncio\n\nimport aiohttp\n", "the import of asyncio"
    )
code = replace_once(
    code,
    CONSTANTS_IMPORT,
    CONSTANTS_IMPORT + "    NEWER_RESUME_POINT_MIN_SECONDS,\n",
    "the import of the queue constants",
)
controller.write_text(code)
if "NEWER_RESUME_POINT_MIN_SECONDS" not in constants.read_text():
    constants.write_text(constants.read_text().rstrip("\n") + "\n" + CONSTANT)
print("patched the resume position of the player queue controller")
