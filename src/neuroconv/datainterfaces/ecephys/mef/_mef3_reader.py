"""
Reader for MEF 3.0 sessions (Multiscale Electrophysiology Format, Mayo Systems Electrophysiology Lab).

A session is a ``.mefd`` directory holding one ``.timd`` directory per time series channel, each holding one
``.segd`` directory per segment, each holding three files:

* ``.tmet``, the segment's metadata: a 16 kB file of fields at fixed offsets.
* ``.tidx``, the block index: one 56-byte entry per block, giving its position in the data file, its start
  time and its number of samples.
* ``.tdat``, the samples, as RED-compressed blocks (see :mod:`._red`).

Records (notes, seizure marks, stimulation events, ...) may sit beside them at any of the three levels, as a
``.ridx`` index and ``.rdat`` data file.

Every offset here is meflib's (``meflib.h`` and ``mefrec.h`` in pymef 1.4.8, the reference implementation),
not the MEF 3.0 specification's prose. pymef itself is not used: it is a test oracle only, and ships wheels
for x86_64 alone.

Only what is needed to place the samples on the timeline and scale them is read. In particular the subject
name and ID fields of section 3 are never read, so they cannot reach the NWB file.

A session whose metadata is encrypted is read with its password (see :mod:`._mef3_crypto`). Section 2 is
decrypted whole. Of section 3 only its first two AES blocks are decrypted, which hold the recording time offset,
the daylight saving times and the GMT offset, and the four bytes of ``subject_name_1`` that share the second
block are dropped at once; the rest of section 3 stays encrypted. Encrypted RED data blocks are not supported.

A session's channels may be sampled at different rates, or recorded over different stretches of time (a
continuous telemetry channel beside channels with gaps). They are grouped by rate and runs, each group being
what one ElectricalSeries can hold; see :class:`MEF3ChannelGroup`. A segment that holds no block (no data
after its data file's header, and no index entry) is left out, as is, with a warning, one that holds data but is missing its metadata, index or data
file: its samples cannot be read (see :func:`incomplete_segments`). A channel left with no samples is refused,
to be left out with ``channels_to_skip`` (see :func:`unreadable_channel_names`).

Times in MEF are microseconds since the Unix epoch (µUTC). A writer may store them offset by the session's
recording time offset, marking such a time by making it negative; it is undone here as meflib undoes it on
input (``remove_recording_time_offset``). A record file whose writer offset its times by the session's start
instead is read from that start (see ``_records_clock``).
"""

import os
import warnings
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from ._mef3_crypto import (
    AES_BLOCK_BYTES,
    MEF3Passwords,
    aes_ecb_decrypt,
    level_1_validation_is_unset,
    level_2_validation_is_unset,
)
from ._red import MEF3_RED_LAYOUT, decode_red_blocks
from .._channel_ids import _stacklevel_outside_neuroconv

UNIVERSAL_HEADER_BYTES = 1024
METADATA_FILE_BYTES = 16384
TIME_SERIES_INDEX_BYTES = 56
RED_BLOCK_FIXED_HEADER_BYTES = 48  # the header fields before the symbol statistics
RECORD_HEADER_BYTES = 24
RECORD_INDEX_BYTES = 24

# METADATA_SECTION_2_OFFSET and METADATA_SECTION_3_OFFSET; section 2 ends where section 3 starts.
_SECTION_2_START = 2560
_SECTION_3_START = 13312
# The fields read from section 3 are in its first 28 bytes: METADATA_RECORDING_TIME_OFFSET_OFFSET (13312, si8),
# DST start and end times (13320, 13328; not read) and METADATA_GMT_OFFSET_OFFSET (13336, si4). They span two
# AES blocks; subject_name_1 starts at 13340.
_SECTION_3_TIMES_BYTES = 28
_SECTION_3_TIMES_BLOCKS = 2

# UUTC_NO_ENTRY, which is also METADATA_RECORDING_TIME_OFFSET_NO_ENTRY.
UUTC_NO_ENTRY = -(2**63)
GMT_OFFSET_NO_ENTRY = -86401
MEF_LITTLE_ENDIAN = 1

# RED_LEVEL_1_ENCRYPTION_MASK | RED_LEVEL_2_ENCRYPTION_MASK, in a block's flags.
_RED_ENCRYPTION_MASK = 0x06
# RED_DISCONTINUITY_MASK: the block does not continue the one before it.
_RED_DISCONTINUITY_MASK = 0x01
# An unflagged block whose start time is this far from where the samples before it end is taken to follow a gap.
_UNFLAGGED_GAP_MICROSECONDS = 1_000_000

# The fields of a .tidx entry (TIME_SERIES_INDEX_*_OFFSET).
_TIME_SERIES_INDEX_DTYPE = np.dtype(
    {
        "names": ["file_offset", "start_time", "start_sample", "number_of_samples", "block_bytes", "flags"],
        "formats": ["<i8", "<i8", "<i8", "<u4", "<u4", "u1"],
        "offsets": [0, 8, 16, 24, 28, 44],
        "itemsize": TIME_SERIES_INDEX_BYTES,
    }
)
# The fixed fields of a RED block header (RED_BLOCK_*_OFFSET).
_RED_BLOCK_HEADER_DTYPE = np.dtype(
    {
        "names": [
            "flags",
            "detrend_slope",
            "detrend_intercept",
            "scale_factor",
            "difference_bytes",
            "number_of_samples",
            "block_bytes",
            "start_time",
        ],
        "formats": ["u1", "<f4", "<f4", "<f4", "<u4", "<u4", "<u4", "<i8"],
        "offsets": [4, 16, 20, 24, 28, 32, 36, 40],
        "itemsize": RED_BLOCK_FIXED_HEADER_BYTES,
    }
)
_RECORD_INDEX_DTYPE = np.dtype(
    {
        "names": ["type", "encryption", "file_offset", "time"],
        "formats": ["S4", "i1", "<i8", "<i8"],
        "offsets": [0, 7, 8, 16],
        "itemsize": RECORD_INDEX_BYTES,
    }
)


@dataclass
class MEF3Channel:
    """One time series channel of a session: its metadata and the index of every block in every segment."""

    name: str
    directory: Path
    sampling_frequency: float
    units_conversion_factor: float
    units_description: str
    acquisition_channel_number: int
    reference_description: str
    data_paths: list[Path]
    # One entry per block with samples, in time order across segments: the segment it is in (an index into
    # data_paths), where it is in that segment's data file, its true start time in µUTC, and the fields of
    # its RED header the decoder needs.
    blocks: np.ndarray = field(repr=False)
    # The channel's own runs of blocks. Every channel shares the session's runs in time and samples, but not
    # necessarily its block boundaries.
    runs: list["MEF3Run"] = field(default_factory=list, repr=False)

    @property
    def number_of_samples(self) -> int:
        return int(self.blocks["number_of_samples"].sum())

    def read_blocks(self, first_block: int, number_of_blocks: int) -> np.ndarray:
        """Decode ``number_of_blocks`` consecutive blocks into one int32 array, one contiguous read per data file."""
        blocks = self.blocks[first_block : first_block + number_of_blocks]
        decoded = []
        for segment in np.unique(blocks["segment"]):
            in_segment = blocks[blocks["segment"] == segment]
            first_byte = int(in_segment["file_offset"][0])
            last_byte = int(in_segment["file_offset"][-1] + in_segment["block_bytes"][-1])
            with open(self.data_paths[segment], "rb") as file:
                file.seek(first_byte)
                buffer = np.frombuffer(file.read(last_byte - first_byte), dtype=np.uint8)
            if buffer.size != last_byte - first_byte:
                raise ValueError(
                    f"The MEF 3 data file '{self.data_paths[segment]}' ends before the blocks its index lists."
                )
            decoded.append(
                decode_red_blocks(
                    buffer,
                    block_starts=in_segment["file_offset"] - first_byte,
                    block_bytes=in_segment["block_bytes"],
                    difference_counts=in_segment["difference_bytes"],
                    sample_counts=in_segment["number_of_samples"],
                    scale_factors=in_segment["scale_factor"],
                    detrend_slopes=in_segment["detrend_slope"],
                    detrend_intercepts=in_segment["detrend_intercept"],
                    layout=MEF3_RED_LAYOUT,
                )
            )
        return np.concatenate(decoded) if len(decoded) > 1 else decoded[0]


@dataclass(frozen=True)
class MEF3Run:
    """One uninterrupted run of a channel's blocks. Every channel's runs agree in start time and samples."""

    first_block: int
    number_of_blocks: int
    number_of_samples: int
    start_time: int  # µUTC


@dataclass
class MEF3Record:
    """One MEF record (``Note``, ``Seiz``, ``ESti``, ...), as the rows of the records table need it."""

    time: int  # µUTC
    record_type: str
    label: str
    details: str
    duration: int  # µs, 0 for a record without one
    channel: str  # empty for a session-level record
    # The times the record's body states besides its own (a seizure's earliest onset, a cursor's trace time), by
    # name, as true µUTC. They are kept out of ``details`` so that a writer can place them on its own timeline.
    times: dict[str, int] = field(default_factory=dict)


@dataclass
class MEF3ChannelGroup:
    """
    Channels of a session that one ElectricalSeries can hold: sampled at one rate and recorded over the same
    runs, in start time and samples.
    """

    channels: list[MEF3Channel]
    runs: list[MEF3Run]
    sampling_frequency: float
    # Set for a group merged from groups whose runs differ (merge_channel_groups): per channel, the index in the
    # group's samples (its runs back to back) at which each of the channel's own runs starts. The group's runs
    # are then the stretches where any of its channels has a sample, and a channel holds no sample over the
    # rest. None for a group whose channels share its runs exactly, each channel's run k being the group's.
    channel_run_positions: list[np.ndarray] | None = field(default=None, repr=False)

    @property
    def number_of_samples(self) -> int:
        return sum(run.number_of_samples for run in self.runs)

    def missing_samples(self, position: int) -> int:
        """How many of the group's samples the channel at ``position`` has no sample for (0 unless merged)."""
        if self.channel_run_positions is None:
            return 0
        return self.number_of_samples - self.channels[position].number_of_samples

    def describe(self) -> str:
        names = ", ".join(channel.name for channel in self.channels[:5])
        if len(self.channels) > 5:
            names += f", ... ({len(self.channels)} channels)"
        samples = [run.number_of_samples for run in self.runs[:5]]
        return f"{self.sampling_frequency:g} Hz, {len(self.runs)} runs of {samples} samples: {names}"


@dataclass
class MEF3Session:
    """
    A MEF 3.0 session, as far as reading its samples needs.

    Its channels fall into one or more :class:`MEF3ChannelGroup`, each of which one ElectricalSeries can
    hold. :attr:`runs` and :attr:`sampling_frequency` are those of the only group, and raise when there are
    several; :meth:`select_group` gives a session of one group.
    """

    path: Path
    channels: list[MEF3Channel]
    # The largest group first (most channels, then the highest rate), then in the order of their first channels.
    channel_groups: list[MEF3ChannelGroup]
    gmt_offset: int | None  # seconds east of UTC, when the metadata gives one
    records: list[MEF3Record]
    lossy_blocks: dict[str, int]  # channel name to its number of scaled or detrended blocks
    largest_scale_factor: float
    # The session's start, in µUTC: the earliest first block of any of its channels, kept or skipped, so every
    # reader of one session over complementary channels_to_skip puts its series on one timeline.
    start_time: int
    # Every sampling rate in the session, skipped channels' included.
    session_sampling_frequencies: tuple[float, ...]

    def _only_group(self) -> MEF3ChannelGroup:
        if len(self.channel_groups) == 1:
            return self.channel_groups[0]
        described = "; ".join(f"({group.describe()})" for group in self.channel_groups)
        raise ValueError(
            f"The channels of the MEF 3 session '{self.path.name}' fall into {len(self.channel_groups)} groups "
            f"that are sampled at different rates or were not recorded over the same stretches of time: "
            f"{described}. An ElectricalSeries holds one group: MEF3RecordingInterface writes each as its own "
            "series, or keep one with channels_to_skip."
        )

    @property
    def runs(self) -> list[MEF3Run]:
        """The runs of the session's only channel group."""
        return self._only_group().runs

    @property
    def sampling_frequency(self) -> float:
        """The sampling frequency of the session's only channel group."""
        return self._only_group().sampling_frequency

    def select_group(self, index: int) -> "MEF3Session":
        """
        The session as one of its channel groups: its channels, runs and lossy blocks, with the session's start
        time, time zone and records.
        """
        group = self.channel_groups[index]
        names = {channel.name for channel in group.channels}
        lossy_blocks = {name: count for name, count in self.lossy_blocks.items() if name in names}
        largest_scale_factor = max(
            [1.0]
            + [
                float(channel.blocks["scale_factor"].max())
                for channel in group.channels
                if channel.name in lossy_blocks
            ]
        )
        return replace(
            self,
            channels=list(group.channels),
            channel_groups=[group],
            lossy_blocks=lossy_blocks,
            largest_scale_factor=largest_scale_factor,
        )

    @property
    def start_datetime(self) -> datetime:
        """:attr:`start_time` as a datetime, in the session's own time zone when its metadata gives one."""
        start = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(microseconds=self.start_time)
        if self.gmt_offset is not None:
            start = start.astimezone(timezone(timedelta(seconds=self.gmt_offset)))
        return start


def _text(raw: bytes) -> str:
    """A NUL-terminated UTF-8 field."""
    return raw.split(b"\0", 1)[0].decode("utf-8", errors="replace").strip()


def _number(raw: bytes, offset: int, dtype: str):
    return np.frombuffer(raw, dtype=dtype, count=1, offset=offset)[0].item()


def _read_exactly(path: Path, number_of_bytes: int | None = None) -> bytes:
    with open(path, "rb") as file:
        raw = file.read() if number_of_bytes is None else file.read(number_of_bytes)
    if number_of_bytes is not None and len(raw) < number_of_bytes:
        raise ValueError(
            f"'{path}' holds {len(raw)} bytes, fewer than the {number_of_bytes} a MEF 3 file of its kind has."
        )
    return raw


def _check_universal_header(raw: bytes, path: Path, file_type: str):
    """Check the universal header (UNIVERSAL_HEADER_*_OFFSET) says this is a little-endian MEF 3 file of the expected type."""
    if len(raw) < UNIVERSAL_HEADER_BYTES:
        raise ValueError(f"'{path}' is shorter than a MEF universal header, so it is not a MEF 3 file.")
    stated_type = raw[8:12].decode("ascii", errors="replace")
    if stated_type != file_type:
        raise ValueError(f"'{path}' declares the MEF file type {stated_type!r}, not {file_type!r}.")
    major, minor, byte_order = raw[13], raw[14], raw[15]
    if major != 3:
        raise ValueError(f"'{path}' is a MEF {major}.{minor} file; only MEF 3 is supported here.")
    if byte_order != MEF_LITTLE_ENDIAN:
        raise ValueError(f"'{path}' is a big-endian MEF file, which is not supported.")


def _true_time(stored_time: int, recording_time_offset: int) -> int:
    """
    ``remove_recording_time_offset``: a negative stored time has the recording time offset applied.
    ``UUTC_NO_ENTRY`` states no time and is returned as it is, as meflib returns it.

    Works on scalars and on int64 arrays alike.
    """
    if recording_time_offset == UUTC_NO_ENTRY:
        recording_time_offset = 0
    stored_time = np.asarray(stored_time, dtype=np.int64)
    offset = (stored_time < 0) & (stored_time != UUTC_NO_ENTRY)
    true_time = np.where(offset, -np.where(offset, stored_time, 0) + recording_time_offset, stored_time)
    return true_time if true_time.ndim else int(true_time)


def _segment_directories(channel_directory: Path) -> list[Path]:
    """The ``.segd`` directories of a channel, in segment order (the six-digit number in their names)."""

    def segment_number(directory: Path) -> int:
        number = directory.stem.rsplit("-", 1)[-1]
        if not number.isdigit():
            raise ValueError(f"The MEF 3 segment directory '{directory}' is not named '<channel>-<number>.segd'.")
        return int(number)

    return sorted((path for path in channel_directory.glob("*.segd") if path.is_dir()), key=segment_number)


_SEGMENT_FILE_SUFFIXES = (".tmet", ".tidx", ".tdat")


def _scan_segment(segment_directory: Path) -> dict[str, list[Path]]:
    """
    A segment directory's metadata, index and data files (``.tmet``, ``.tidx``, ``.tdat``), by suffix, in name
    order: one listing of the directory, which every question about the segment is then answered from.
    """
    found = {suffix: [] for suffix in _SEGMENT_FILE_SUFFIXES}
    with os.scandir(segment_directory) as entries:
        for entry in entries:
            for suffix in _SEGMENT_FILE_SUFFIXES:
                # Any entry, as a glob would: one that is not a file is refused when it is read, not overlooked.
                if entry.name.endswith(suffix):
                    found[suffix].append(Path(entry.path))
    for files in found.values():
        files.sort()
    return found


def _holds_no_block(files: dict[str, list[Path]]) -> bool:
    """
    Whether a segment's files hold no block: no data file, or one with nothing after its universal header, and
    no index file, or one that lists no block. A segment a writer opened and never wrote a block to.
    """
    data, index = files[".tdat"], files[".tidx"]
    no_data = not data or (len(data) == 1 and data[0].stat().st_size <= UNIVERSAL_HEADER_BYTES)
    no_index_entry = not index or (
        len(index) == 1 and index[0].stat().st_size < UNIVERSAL_HEADER_BYTES + TIME_SERIES_INDEX_BYTES
    )
    return no_data and no_index_entry


_LEAVE_EMPTY_CHANNELS_OUT = (
    "Leave it out with channels_to_skip; MEF3RecordingInterface.get_empty_channel_ids lists every channel of "
    "the session that holds no samples."
)
_LEAVE_UNREADABLE_CHANNELS_OUT = (
    "Leave it out with channels_to_skip; MEF3RecordingInterface.get_unreadable_channel_ids lists every channel "
    "of the session whose samples are all in segments that are missing a file."
)


@dataclass
class _ChannelSegments:
    """A channel's segment directories, in segment order, by what they hold, with the files each holds."""

    every: list[Path]  # every segment directory
    # Holds one metadata, index and data file, or two or more of one kind, which reading refuses (see only()).
    data: list[Path]
    empty: list[Path]  # holds no block (_holds_no_block)
    # Holds a block, but none of one of its three files: by directory, the suffixes it holds none of. Its samples
    # cannot be read, and it is left out. A segment with two files of one kind is never here, whatever else it
    # lacks: it is ambiguous rather than incomplete, and refused.
    incomplete: dict[Path, list[str]]
    files: dict[Path, dict[str, list[Path]]]  # by directory, its files by suffix (_scan_segment)

    def only(self, segment_directory: Path, suffix: str) -> Path:
        """
        The one file of a kind a segment holds; none, or two or more, is refused. Two or more of any kind are
        refused first, whichever file is asked for: the segment is ambiguous, whatever else it lacks.
        """
        for kind, kind_matches in self.files[segment_directory].items():
            if len(kind_matches) > 1:
                raise ValueError(
                    f"The MEF 3 segment directory '{segment_directory}' holds {len(kind_matches)} {kind} files, not one."
                )
        matches = self.files[segment_directory][suffix]
        if len(matches) != 1:
            raise ValueError(
                f"The MEF 3 segment directory '{segment_directory}' holds {len(matches)} {suffix} files, not one."
            )
        return matches[0]

    def describe_incomplete(self, limit: int = 5) -> str:
        described = [
            f"{directory.name} (no {' or '.join(missing)} file)"
            for directory, missing in list(self.incomplete.items())[:limit]
        ]
        if len(self.incomplete) > limit:
            described.append(f"... ({len(self.incomplete)} segments)")
        return ", ".join(described)


def _channel_directories(path: Path) -> list[Path]:
    """A session's ``.timd`` channel directories, in name order; a path that is not a session is refused."""
    if not path.is_dir():
        raise ValueError(f"'{path}' is not a directory. A MEF 3 session is a .mefd directory.")
    channel_directories = sorted(directory for directory in path.glob("*.timd") if directory.is_dir())
    if not channel_directories:
        raise ValueError(f"'{path}' holds no .timd channel directories, so it is not a MEF 3 session.")
    return channel_directories


def _metadata_segment_directory(segments: _ChannelSegments) -> Path | None:
    """
    The segment whose metadata file describes a channel: its first segment that holds data and every file,
    else the first of its other segments that holds a metadata file, for a channel whose segments are all
    empty or incomplete. None for a channel with no segment, or none that holds a metadata file.
    """
    if segments.data:
        return segments.data[0]
    return next((directory for directory in segments.every if segments.files[directory][".tmet"]), None)


def _channel_segments(channel_directory: Path) -> _ChannelSegments:
    """
    A channel's segment directories in segment order, as those that hold data, are empty, or are incomplete,
    from one listing of each.

    Two or more files of one kind make a segment ambiguous, not incomplete or empty, whatever else it lacks: it
    is counted with those that hold data, and reading it is refused (:meth:`_ChannelSegments.only`).
    """
    every, data, empty, incomplete, files = _segment_directories(channel_directory), [], [], {}, {}
    for segment_directory in every:
        found = files[segment_directory] = _scan_segment(segment_directory)
        if any(len(matches) > 1 for matches in found.values()):
            data.append(segment_directory)
        elif _holds_no_block(found):
            empty.append(segment_directory)
        elif missing := [suffix for suffix in _SEGMENT_FILE_SUFFIXES if not found[suffix]]:
            incomplete[segment_directory] = missing
        else:
            data.append(segment_directory)
    return _ChannelSegments(every=every, data=data, empty=empty, incomplete=incomplete, files=files)


def _no_metadata_file(channel_directory: Path) -> str:
    return (
        f"No segment of the MEF 3 channel '{channel_directory.name}' holds a .tmet metadata file, so its sampling "
        f"frequency cannot be read. {_LEAVE_UNREADABLE_CHANNELS_OUT}"
    )


def _metadata_section_encryption(raw: bytes) -> tuple[int, int]:
    """
    A metadata file's section 2 and section 3 on-disk encryption levels, from its encryption-level bytes
    (``METADATA_SECTION_2_ENCRYPTION_OFFSET`` and ``_3_``, at 1024 and 1025). A positive level is encrypted on
    disk; 0 is never encrypted, and a negative level was decrypted before it was written. ``raw`` need only reach
    the two bytes (:func:`_read_segment_metadata` reads the whole file; :func:`_segment_encryption_unopenable`
    reads just the header and these two bytes).
    """
    return tuple(int(level) for level in np.frombuffer(raw, dtype="i1", count=2, offset=1024))


def _read_segment_metadata(path: Path, passwords: MEF3Passwords | None = None) -> dict:
    raw = _read_exactly(path, METADATA_FILE_BYTES)
    _check_universal_header(raw, path, "tmet")
    section_2_encryption, section_3_encryption = _metadata_section_encryption(raw)
    section_2 = raw[_SECTION_2_START:_SECTION_3_START]
    section_3_times = raw[_SECTION_3_START : _SECTION_3_START + _SECTION_3_TIMES_BYTES]
    if section_2_encryption > 0 or section_3_encryption > 0:
        if passwords is None:
            raise ValueError(
                f"The MEF 3 metadata file '{path}' is encrypted (section 2 at level {section_2_encryption}, section 3 "
                f"at level {section_3_encryption}). Give the session's password to read it."
            )
        levels = {level for level in (section_2_encryption, section_3_encryption) if level > 0}
        if not levels <= {1, 2}:
            raise ValueError(f"The MEF 3 metadata file '{path}' gives an encryption level other than 1 or 2.")
        keys = passwords.keys(raw[:UNIVERSAL_HEADER_BYTES], path, levels)
        if section_2_encryption > 0:
            section_2 = aes_ecb_decrypt(keys[section_2_encryption], section_2)
        if section_3_encryption > 0:
            # Only the blocks that hold the times, and of those only the times are kept.
            encrypted_times = raw[_SECTION_3_START : _SECTION_3_START + _SECTION_3_TIMES_BLOCKS * AES_BLOCK_BYTES]
            section_3_times = aes_ecb_decrypt(keys[section_3_encryption], encrypted_times)[:_SECTION_3_TIMES_BYTES]

    def section_2_text(start: int, stop: int) -> str:
        return _text(section_2[start - _SECTION_2_START : stop - _SECTION_2_START])

    def section_2_number(offset: int, dtype: str):
        return _number(section_2, offset - _SECTION_2_START, dtype)

    # The daylight saving fields (13320, 13328) are not read. Some writers fill them with 0x0000800000000000,
    # a misplaced "no entry" that reads as 1974-06-17.
    gmt_offset = _number(section_3_times, 13336 - _SECTION_3_START, "<i4")
    return dict(
        channel_name=_text(raw[52:308]),
        reference_description=section_2_text(6664, 8712),
        acquisition_channel_number=section_2_number(8712, "<i8"),
        sampling_frequency=section_2_number(8720, "<f8"),
        units_conversion_factor=section_2_number(8760, "<f8"),
        units_description=section_2_text(8768, 8896),
        recording_time_offset=_number(section_3_times, 0, "<i8"),
        gmt_offset=None if gmt_offset == GMT_OFFSET_NO_ENTRY or abs(gmt_offset) > 86400 else gmt_offset,
    )


def _read_time_series_index(index_path: Path) -> np.ndarray:
    """The entries of a segment's .tidx, as stored (start times not yet made true)."""
    raw = _read_exactly(index_path)
    _check_universal_header(raw, index_path, "tidx")
    body = raw[UNIVERSAL_HEADER_BYTES:]
    if len(body) % TIME_SERIES_INDEX_BYTES:
        raise ValueError(f"The MEF 3 index '{index_path}' is truncated mid-entry.")
    return np.frombuffer(body, dtype=_TIME_SERIES_INDEX_DTYPE)


def _read_block_index(index_path: Path, data_path: Path, recording_time_offset: int) -> np.ndarray:
    """
    The blocks of one segment, with the fields of their RED headers.

    The headers are read from the data file one at a time: 48 bytes per block, a few thousand reads for a
    long channel, which keeps every read a byte range rather than a whole-file load.
    """
    index = _read_time_series_index(index_path)

    headers = np.empty(len(index), dtype=_RED_BLOCK_HEADER_DTYPE)
    with open(data_path, "rb") as file:
        _check_universal_header(file.read(UNIVERSAL_HEADER_BYTES), data_path, "tdat")
        for position, offset in enumerate(index["file_offset"]):
            file.seek(int(offset))
            header = file.read(RED_BLOCK_FIXED_HEADER_BYTES)
            if len(header) < RED_BLOCK_FIXED_HEADER_BYTES:
                raise ValueError(
                    f"The MEF 3 data file '{data_path}' ends before block {position} that its index lists."
                )
            headers[position] = np.frombuffer(header, dtype=_RED_BLOCK_HEADER_DTYPE)[0]

    mismatched = np.flatnonzero(
        (headers["number_of_samples"] != index["number_of_samples"]) | (headers["block_bytes"] != index["block_bytes"])
    )
    if mismatched.size:
        raise ValueError(
            f"Block {mismatched[0]} of '{data_path}' does not have the size or number of samples its index "
            f"'{index_path.name}' gives it ({mismatched.size} such blocks). The session is corrupt."
        )
    encrypted = np.flatnonzero((headers["flags"] | index["flags"]) & _RED_ENCRYPTION_MASK)
    if encrypted.size:
        raise ValueError(
            f"{encrypted.size} blocks of '{data_path}' are encrypted. Encrypted MEF 3 data blocks are not supported, "
            "with or without a password (encrypted metadata is); decrypt the session with the MEF tools first."
        )

    blocks = np.empty(
        len(index),
        dtype=[
            ("segment", "i8"),
            ("file_offset", "i8"),
            ("start_time", "i8"),
            ("number_of_samples", "i8"),
            ("block_bytes", "i8"),
            ("difference_bytes", "i8"),
            ("scale_factor", "f8"),
            ("detrend_slope", "f8"),
            ("detrend_intercept", "f8"),
            ("discontinuity", "?"),
        ],
    )
    blocks["file_offset"] = index["file_offset"]
    blocks["start_time"] = _true_time(index["start_time"], recording_time_offset)
    blocks["number_of_samples"] = index["number_of_samples"]
    blocks["block_bytes"] = index["block_bytes"]
    blocks["difference_bytes"] = headers["difference_bytes"]
    blocks["scale_factor"] = headers["scale_factor"]
    blocks["detrend_slope"] = headers["detrend_slope"]
    blocks["detrend_intercept"] = headers["detrend_intercept"]
    blocks["discontinuity"] = ((headers["flags"] | index["flags"]) & _RED_DISCONTINUITY_MASK).astype(bool)
    return blocks


def _read_channel(
    channel_directory: Path, passwords: MEF3Passwords | None = None
) -> tuple[MEF3Channel, int, int | None]:
    """
    A channel, its recording time offset and its GMT offset.

    Empty segments, which hold no block (see :func:`_holds_no_block`), are left out with a warning, as are incomplete
    segments, which hold data but are missing their metadata, index or data file, so their samples cannot be
    read. A channel left with no segment that holds data, or none with a block of samples, is refused.
    """
    segments = _channel_segments(channel_directory)
    segment_directories, empty_segments = segments.data, segments.empty
    if not segments.every:
        raise ValueError(f"The MEF 3 channel directory '{channel_directory}' holds no .segd segment directories.")
    if not segment_directories and segments.incomplete:
        raise ValueError(
            f"Every segment of the MEF 3 channel '{channel_directory.name}' that holds data is missing a file, so "
            f"none of its samples can be read: {segments.describe_incomplete()}. {_LEAVE_UNREADABLE_CHANNELS_OUT}"
        )
    if not segment_directories:
        raise ValueError(
            f"Every segment of the MEF 3 channel '{channel_directory.name}' is empty, holding no block, so the "
            f"channel holds no samples. {_LEAVE_EMPTY_CHANNELS_OUT}"
        )
    if segments.incomplete:
        warnings.warn(
            f"{len(segments.incomplete)} segments of the MEF 3 channel '{channel_directory.name}' are missing a "
            f"file, so their samples cannot be read, and are left out: {segments.describe_incomplete()}.",
            UserWarning,
            stacklevel=_stacklevel_outside_neuroconv(),
        )
    if empty_segments:
        warnings.warn(
            f"{len(empty_segments)} segments of the MEF 3 channel '{channel_directory.name}' hold no block, and "
            f"are left out: {', '.join(path.name for path in empty_segments[:5])}.",
            UserWarning,
            stacklevel=_stacklevel_outside_neuroconv(),
        )

    channel_metadata = None
    data_paths, all_blocks = [], []
    for segment, segment_directory in enumerate(segment_directories):
        metadata = _read_segment_metadata(segments.only(segment_directory, ".tmet"), passwords)
        if channel_metadata is None:
            channel_metadata = metadata
        elif metadata["sampling_frequency"] != channel_metadata["sampling_frequency"]:
            raise ValueError(
                f"The segments of the MEF 3 channel '{channel_directory.name}' are sampled at different rates "
                f"({channel_metadata['sampling_frequency']} and {metadata['sampling_frequency']} Hz)."
            )
        elif metadata["units_conversion_factor"] != channel_metadata["units_conversion_factor"]:
            raise ValueError(
                f"The segments of the MEF 3 channel '{channel_directory.name}' have different units conversion "
                f"factors ({channel_metadata['units_conversion_factor']} and {metadata['units_conversion_factor']})."
            )
        data_path = segments.only(segment_directory, ".tdat")
        blocks = _read_block_index(
            segments.only(segment_directory, ".tidx"), data_path, metadata["recording_time_offset"]
        )
        blocks["segment"] = segment
        data_paths.append(data_path)
        all_blocks.append(blocks)

    blocks = np.concatenate(all_blocks)
    blocks = blocks[blocks["number_of_samples"] > 0]
    if not len(blocks):
        # Listed by unreadable_channel_names when a segment of it was left out for missing a file, which may be
        # where its samples were; by empty_channel_names otherwise.
        hint = _LEAVE_UNREADABLE_CHANNELS_OUT if segments.incomplete else _LEAVE_EMPTY_CHANNELS_OUT
        raise ValueError(
            f"The MEF 3 channel '{channel_directory.name[: -len('.timd')]}' of '{channel_directory.parent.name}' "
            f"holds no samples. {hint}"
        )
    sampling_frequency = channel_metadata["sampling_frequency"]
    if not (np.isfinite(sampling_frequency) and sampling_frequency > 0):
        raise ValueError(
            f"The MEF 3 channel '{channel_directory.name}' gives a sampling frequency of {sampling_frequency}."
        )
    channel = MEF3Channel(
        # The directory names the channel, so names are unique within a session.
        name=channel_directory.name[: -len(".timd")],
        directory=channel_directory,
        sampling_frequency=sampling_frequency,
        units_conversion_factor=channel_metadata["units_conversion_factor"],
        units_description=channel_metadata["units_description"],
        acquisition_channel_number=channel_metadata["acquisition_channel_number"],
        reference_description=channel_metadata["reference_description"],
        data_paths=data_paths,
        blocks=blocks,
    )
    return channel, channel_metadata["recording_time_offset"], channel_metadata["gmt_offset"]


def group_blocks_into_runs(
    blocks: np.ndarray, sampling_frequency: float, *, backward_jumps_break: bool = True
) -> tuple[list[MEF3Run], np.ndarray]:
    """
    Group consecutive blocks into uninterrupted runs, and say where unflagged gaps were found.

    A run breaks at a block flagged as a discontinuity, which is how meflib, and pymef's table of contents
    and time-based reads built on it, define one. Timestamps alone cannot: a recording's clock drifts
    against its nominal rate, and writers cut blocks on a fixed grid of times regardless. ds004696's blocks
    sit exactly 5 s apart but hold 10239 to 10263 samples, so comparing start times with sample counts,
    even in whole samples, splits a continuous recording into overlapping pieces.

    Two exceptions, both decided in whole samples (the distance between start times, rounded to the
    nearest sample, against the previous block's number of samples):

    * A flagged block that starts exactly where the previous one ended continues the run. Writers flag the
      first block of every segment whether or not anything is missing.
    * An unflagged block whose start time is more than a second from where the previous block ended starts a
      new run, since no clock drifts that far in one block; the writer left a gap unflagged.

    The MEF 2 reader shares this rule with ``backward_jumps_break=False``: there an unflagged block that starts
    more than a second *before* the previous one ended continues the run. MEF 2 writers re-synchronise block
    times to the wall clock in steps, which can go back by a second while the samples run on without a break.

    Returns
    -------
    runs : list of MEF3Run
    unflagged_jumps : numpy.ndarray of int
        Indices of the unflagged blocks that start more than a second from where the previous block ended.
        Each starts a run, except a backward one when ``backward_jumps_break`` is False.
    """
    if len(blocks) == 0:
        return [], np.array([], dtype=np.int64)
    start_times = blocks["start_time"]
    counts = blocks["number_of_samples"]
    elapsed = np.diff(start_times)
    expected = counts[:-1] * (1e6 / sampling_frequency)
    contiguous = np.rint(elapsed * (sampling_frequency / 1e6)).astype(np.int64) == counts[:-1]
    flagged = blocks["discontinuity"][1:]
    unflagged_jump = ~flagged & (np.abs(elapsed - expected) > _UNFLAGGED_GAP_MICROSECONDS)
    unflagged_break = unflagged_jump if backward_jumps_break else unflagged_jump & (elapsed > expected)
    breaks = np.flatnonzero((flagged & ~contiguous) | unflagged_break) + 1
    edges = np.concatenate([[0], breaks, [len(blocks)]])
    runs = [
        MEF3Run(
            first_block=int(first),
            number_of_blocks=int(last - first),
            number_of_samples=int(counts[first:last].sum()),
            start_time=int(start_times[first]),
        )
        for first, last in zip(edges[:-1], edges[1:])
    ]
    return runs, np.flatnonzero(unflagged_jump) + 1


def _warn_about_unflagged_gaps(channel: MEF3Channel, unflagged_gaps: np.ndarray, session_path: Path):
    if not unflagged_gaps.size:
        return
    blocks, sampling_frequency = channel.blocks, channel.sampling_frequency
    jumps = [
        (blocks["start_time"][index] - blocks["start_time"][index - 1]) / 1e6
        - blocks["number_of_samples"][index - 1] / sampling_frequency
        for index in unflagged_gaps[:3]
    ]
    shown = ", ".join(f"block {index} ({jump:+.3f} s)" for index, jump in zip(unflagged_gaps, jumps))
    warnings.warn(
        f"The timestamps of the MEF 3 channel '{channel.name}' of '{session_path.name}' jump by more than a "
        f"second at {unflagged_gaps.size} blocks that are not flagged as discontinuities: {shown}. Each is "
        "taken as a gap and starts a new ElectricalSeries.",
        UserWarning,
        stacklevel=_stacklevel_outside_neuroconv(),
    )


def _same_runs(ours: list[MEF3Run], theirs: list[MEF3Run], sampling_frequency: float) -> bool:
    """Whether two channels at one rate were recorded over the same runs: the same samples, starting within half a sample."""
    half_sample = 0.5e6 / sampling_frequency
    return len(ours) == len(theirs) and all(
        mine.number_of_samples == other.number_of_samples and abs(mine.start_time - other.start_time) < half_sample
        for mine, other in zip(ours, theirs)
    )


def _group_channels(channels: list[MEF3Channel], session_path: Path) -> list[MEF3ChannelGroup]:
    """
    Group channels, in their order, by sampling rate and runs: each group is what one ElectricalSeries can hold.

    Each channel's runs are found with :func:`group_blocks_into_runs`; a channel joins the first group at its
    rate whose runs it shares, else starts its own. Unflagged gaps are warned about for each group's first
    channel. Channels at one rate that fall into several groups are warned about too: they were recorded over
    different stretches of time, which is how a session holds both a continuous channel and one with gaps.
    """
    groups: list[MEF3ChannelGroup] = []
    for channel in channels:
        runs, unflagged_gaps = group_blocks_into_runs(channel.blocks, channel.sampling_frequency)
        channel.runs = runs
        for group in groups:
            if group.sampling_frequency == channel.sampling_frequency and _same_runs(
                group.runs, runs, channel.sampling_frequency
            ):
                group.channels.append(channel)
                break
        else:
            _warn_about_unflagged_gaps(channel, unflagged_gaps, session_path)
            groups.append(
                MEF3ChannelGroup(channels=[channel], runs=runs, sampling_frequency=channel.sampling_frequency)
            )
    return _sorted_groups(groups, channels)


def _sorted_groups(groups: list[MEF3ChannelGroup], channels: list[MEF3Channel]) -> list[MEF3ChannelGroup]:
    """The largest group first (most channels, then the highest rate), then in the order of their first channels."""
    position = {channel.name: index for index, channel in enumerate(channels)}
    return sorted(
        groups,
        key=lambda group: (-len(group.channels), -group.sampling_frequency, position[group.channels[0].name]),
    )


def _warn_about_groups(groups: list[MEF3ChannelGroup], session_path: Path):
    """Warn about channels at one rate that are read as several groups, each written as its own series."""
    by_rate = {}
    for group in groups:
        by_rate.setdefault(group.sampling_frequency, []).append(group)
    for rate, groups_at_rate in by_rate.items():
        if len(groups_at_rate) > 1:
            described = "; ".join(f"({group.describe()})" for group in groups_at_rate)
            warnings.warn(
                f"The MEF 3 channels of '{session_path.name}' sampled at {rate:g} Hz were not all recorded over the "
                f"same stretches of time, so they are read as {len(groups_at_rate)} groups, each written as its own "
                f"series: {described}.",
                UserWarning,
                stacklevel=_stacklevel_outside_neuroconv(),
            )


# How far, in samples, a run's start may be from a whole number of samples after the rate's earliest start for its
# group to be merged with others at that rate (merge_channel_groups): the channels must share one sample clock.
_GRID_TOLERANCE_SAMPLES = 0.25


def _grid_runs(group: MEF3ChannelGroup, reference: int) -> np.ndarray | None:
    """
    The group's runs as ``[start, end)`` intervals in whole samples after ``reference`` (µUTC), on the grid of its
    rate; None when a run starts off that grid, or a run starts before the previous one ends on it.
    """
    rate = group.sampling_frequency
    starts = (np.array([run.start_time for run in group.runs], dtype=np.int64) - reference) * (rate / 1e6)
    grid = np.rint(starts)
    if np.any(np.abs(starts - grid) > _GRID_TOLERANCE_SAMPLES):
        return None
    grid = grid.astype(np.int64)
    ends = grid + np.array([run.number_of_samples for run in group.runs], dtype=np.int64)
    if np.any(grid[1:] < ends[:-1]):
        return None
    return np.stack([grid, ends], axis=1)


def _union(intervals: list[np.ndarray]) -> np.ndarray:
    """The union of sets of ``[start, end)`` intervals, as sorted, disjoint, non-adjacent intervals."""
    every = np.concatenate(intervals)
    every = every[np.argsort(every[:, 0], kind="stable")]
    starts, ends = every[:, 0], every[:, 1]
    # An interval starts a new one unless it starts at or before the furthest end so far.
    new = np.concatenate([[True], starts[1:] > np.maximum.accumulate(ends)[:-1]])
    firsts = np.flatnonzero(new)
    return np.stack([starts[firsts], np.maximum.reduceat(ends, firsts)], axis=1).astype(np.int64)


def merge_channel_groups(
    groups: list[MEF3ChannelGroup], max_fill: float, channels: list[MEF3Channel], session_path: Path
) -> list[MEF3ChannelGroup]:
    """
    Merge groups at one rate whose channels share one sample clock into one group, where no channel of it then has
    no sample for more than ``max_fill`` of the group's samples.

    A recorder can drop a few samples on each channel independently: the channels then share nearly every sample
    time, but not their runs, and are read as a group each. Merged, their runs are the stretches where any of them
    has a sample, and a channel with no sample at some of those times is written there as 0 by the extractor and
    listed by the interface. Groups are taken largest first and each joins the first merged group at its rate that
    keeps every member within ``max_fill``, else starts its own: a continuous channel beside channels with long gaps
    stays apart, since those channels would be missing too much of its time.

    Each merged group has its own sample grid, from its first member's first run: a group joins it only when every
    one of its runs starts a whole number of samples (within a quarter of one) from that, so one channel off the
    clock is left apart without keeping the others from merging. A group whose runs overlap on a grid, or do not
    start a whole number of samples apart among themselves, is never merged.
    """
    result = []
    for rate in sorted({group.sampling_frequency for group in groups}, reverse=True):
        at_rate = [group for group in groups if group.sampling_frequency == rate]
        if len(at_rate) < 2:
            result += at_rate
            continue
        clusters = []  # [groups, intervals of each on the cluster's grid, union, the grid's reference]
        samples = {id(group): group.number_of_samples for group in at_rate}
        for group in at_rate:
            for cluster in clusters:
                intervals = _grid_runs(group, cluster[3])
                if intervals is None:
                    continue
                union = _union([cluster[2], intervals])
                total = int((union[:, 1] - union[:, 0]).sum())
                members = cluster[0] + [group]
                if all(samples[id(member)] >= (1.0 - max_fill) * total for member in members):
                    cluster[0].append(group)
                    cluster[1].append(intervals)
                    cluster[2] = union
                    break
            else:
                reference = group.runs[0].start_time
                intervals = _grid_runs(group, reference)
                if intervals is None:
                    result.append(group)
                else:
                    clusters.append([[group], [intervals], intervals, reference])
        for members, member_intervals, union, reference in clusters:
            if len(members) == 1:
                result.append(members[0])
                continue
            result.append(_merged_group(members, member_intervals, union, reference, rate, channels))
    merged = [group for group in result if group.channel_run_positions is not None]
    for group in merged:
        missing = [group.missing_samples(position) for position in range(len(group.channels))]
        short = sum(1 for count in missing if count)
        warnings.warn(
            f"{len(group.channels)} MEF 3 channels of '{session_path.name}' at {group.sampling_frequency:g} Hz, recorded "
            f"over slightly different stretches of time, are written as one series of {group.number_of_samples} "
            f"samples in {len(group.runs)} runs. {short} of them have no sample at some of its times "
            f"({sum(missing)} samples in all, at most {max(missing)} in one channel, "
            f"{100 * max(missing) / group.number_of_samples:.3g} % of the series), written as 0 and listed in the "
            "file's invalid_times table.",
            UserWarning,
            stacklevel=_stacklevel_outside_neuroconv(),
        )
    return _sorted_groups(result, channels)


def _merged_group(members, member_intervals, union, reference: int, rate: float, channels) -> MEF3ChannelGroup:
    """One group of ``members``' channels whose runs are ``union``; see :attr:`MEF3ChannelGroup.channel_run_positions`."""
    lengths = union[:, 1] - union[:, 0]
    first_samples = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    # A union run starts where one of its members' runs does: take that run's own start time.
    start_of = {}
    for member, intervals in zip(members, member_intervals):
        for run, grid_start in zip(member.runs, intervals[:, 0]):
            start_of[int(grid_start)] = min(start_of.get(int(grid_start), run.start_time), run.start_time)
    runs = [
        MEF3Run(first_block=-1, number_of_blocks=0, number_of_samples=int(length), start_time=start_of[int(start)])
        for start, length in zip(union[:, 0], lengths)
    ]
    order = {channel.name: index for index, channel in enumerate(channels)}
    by_channel = []
    for member, intervals in zip(members, member_intervals):
        run_of = np.searchsorted(union[:, 0], intervals[:, 0], side="right") - 1
        positions = first_samples[run_of] + (intervals[:, 0] - union[run_of, 0])
        for channel in member.channels:
            by_channel.append((order[channel.name], channel, positions.astype(np.int64)))
    by_channel.sort(key=lambda item: item[0])
    return MEF3ChannelGroup(
        channels=[channel for _, channel, _ in by_channel],
        runs=runs,
        sampling_frequency=rate,
        channel_run_positions=[positions for _, _, positions in by_channel],
    )


def _record_body_fields(record_type: str, body: bytes) -> tuple[str, str, int, dict[str, int]]:
    """
    The label, details, duration (µs) and body times of a record, from its body (``mefrec.h``, version 1.0 of
    each type).

    The body times are the µUTC times the body states (``Seiz`` ``earliest_onset`` and ``latest_offset``,
    ``Curs`` ``trace_timestamp``), as stored: a time the recording time offset was applied to is negative, as
    in every MEF 3 time field. They are returned apart from ``details``, which holds the other fields, so the
    caller can recover their true value and place them on a timeline. A time stored as ``UUTC_NO_ENTRY`` or as
    0 (a body its writer left zero-filled) is left out: it states no time.

    Types this does not know are kept with their type alone.
    """

    def text(start: int, length: int | None = None) -> str:
        return _text(body[start : None if length is None else start + length])

    def integer(start: int, dtype: str = "<i8"):
        size = np.dtype(dtype).itemsize
        return _number(body, start, dtype) if len(body) >= start + size else 0

    def join(**fields) -> str:
        return "; ".join(f"{name}={value}" for name, value in fields.items() if value not in ("", None))

    def times(**fields) -> dict[str, int]:
        return {name: value for name, value in fields.items() if value not in (UUTC_NO_ENTRY, 0)}

    if record_type in ("Note", "SyLg"):
        return text(0), "", 0, {}
    if record_type == "EDFA":
        return text(8), "", max(integer(0), 0), {}
    if record_type == "Seiz":
        body_times = times(earliest_onset=integer(0), latest_offset=integer(8))
        details = join(
            number_of_channels=integer(24, "<i4"),
            onset_code=integer(28, "<i4"),
            marker_name_1=text(32, 128),
            marker_name_2=text(160, 128),
        )
        return text(288, 1024), details, max(integer(16), 0), body_times
    if record_type == "CSti":
        details = join(task_type=text(0, 64), patient_response=text(136, 64))
        return text(72, 64), details, max(integer(64), 0), {}
    if record_type == "ESti":
        amplitude_units = {1: "mA", 2: "V"}.get(integer(24, "<i4"), "")
        mode = {1: "current", 2: "voltage"}.get(integer(28, "<i4"), "")
        details = join(
            amplitude=f"{integer(0, '<f8')} {amplitude_units}".strip(),
            frequency_hz=integer(8, "<f8"),
            pulse_width_us=integer(16),
            mode=mode,
            anode=text(160, 128),
            cathode=text(288, 128),
        )
        return text(32, 128), details, 0, {}
    if record_type == "Curs":
        details = join(id_number=integer(0), latency=integer(16), value=integer(24, "<f8"))
        return text(32, 128), details, 0, times(trace_timestamp=integer(8))
    if record_type == "Epoc":
        details = join(id_number=integer(0), epoch_type=text(32, 32))
        return text(64, 128), details, max(integer(24), 0), {}
    if record_type == "LNTP":
        return "", join(template_length=integer(0)), 0, {}
    return "", "", 0, {}


# How far past the session's last sample a record read from the session's start may fall (see _records_clock).
_SESSION_CLOCK_TOLERANCE = 1_000_000  # µs


def _records_clock(stored_times: np.ndarray, recording_time_offset: int, session_span: tuple[int, int] | None):
    """
    The time a record file's offset times count from: the recording time offset, as MEF 3 has it, or the
    session's start, for a writer that stored its records offset by the session's start instead.

    Read with a recording time offset far from the start, such records all fall far outside the session,
    decades before it; read from the session's start, every one falls within it. The start is taken only when
    the two readings cannot be confused: every time in the file is stored offset (negative, or 0 at the start
    itself), every one read with the recording time offset falls outside the session by more than the
    session's own length, and every one read from the start falls within the session. An offset near the
    start, as most writers set it, therefore never moves a file. ``UUTC_NO_ENTRY`` states no time and is left
    out of the decision.

    The format leaves two cases ambiguous, and both keep the file as stored: a record that such a writer placed
    before the session's start is stored positive, as meflib stores any time before the offset; and a record
    more than ``_SESSION_CLOCK_TOLERANCE`` past the session's last sample (a late "recording stopped" note)
    does not fit the session from its start.
    """
    stored_times = np.asarray(stored_times, dtype=np.int64)
    stored_times = stored_times[stored_times != UUTC_NO_ENTRY]
    if session_span is None or len(stored_times) == 0 or np.any(stored_times > 0):
        return recording_time_offset
    start, end = session_span
    length = end - start
    # A time stored as 0 is the recording time offset itself (_records_true_times), so an offset near the start
    # keeps a file of zeros as stored.
    as_stated = _records_true_times(stored_times, recording_time_offset)
    from_start = -stored_times + start
    apart = (as_stated < start - length) | (as_stated > end + length + _SESSION_CLOCK_TOLERANCE)
    if np.all(apart) and np.all(from_start <= end + _SESSION_CLOCK_TOLERANCE):
        return start
    return recording_time_offset


def _records_true_times(stored_times, clock: int):
    """
    The true µUTC times of a record file's stored times, read with ``clock``: the recording time offset, or the
    session's start (see :func:`_records_clock`). A time stored as 0 is the clock itself: meflib's
    ``apply_recording_time_offset`` stores a time ``t`` as ``-(t - offset)``, so a record written at the offset
    is stored as 0, which its ``remove_recording_time_offset`` would read as the epoch. Works on scalars and on
    int64 arrays alike.
    """
    true_times = _true_time(stored_times, clock)
    stored = np.asarray(stored_times, dtype=np.int64)
    true_times = np.where(stored == 0, 0 if clock == UUTC_NO_ENTRY else clock, true_times)
    return true_times if true_times.ndim else int(true_times)


def _read_records(
    directory: Path, channel: str, recording_time_offset: int, session_span: tuple[int, int] | None = None
) -> tuple[list[MEF3Record], int, int]:
    """
    The records of one level of the session, how many were left out for being encrypted, and how many were read
    from the session's start rather than with the recording time offset (see :func:`_records_clock`).

    ``session_span`` is the session's first and last µUTC time, from the samples of every channel, kept or
    skipped, so the records do not depend on which channels are kept.
    """
    records, encrypted, records_from_start = [], 0, 0
    for index_path in sorted(directory.glob("*.ridx")):
        data_path = index_path.with_suffix(".rdat")
        if not data_path.is_file():
            warnings.warn(
                f"The MEF 3 record index '{index_path}' has no .rdat beside it, so its records are left out.",
                UserWarning,
                stacklevel=_stacklevel_outside_neuroconv(),
            )
            continue
        raw_index = _read_exactly(index_path)
        _check_universal_header(raw_index, index_path, "ridx")
        body = raw_index[UNIVERSAL_HEADER_BYTES:]
        entries = np.frombuffer(body[: len(body) - len(body) % RECORD_INDEX_BYTES], dtype=_RECORD_INDEX_DTYPE)
        raw_data = _read_exactly(data_path)
        _check_universal_header(raw_data, data_path, "rdat")
        readable = []
        for entry in entries:
            offset = int(entry["file_offset"])
            header = raw_data[offset : offset + RECORD_HEADER_BYTES]
            if len(header) < RECORD_HEADER_BYTES:
                continue
            # RECORD_HEADER_ENCRYPTION_OFFSET; positive is encrypted on disk.
            if np.frombuffer(header, dtype="i1", count=1, offset=11)[0] > 0:
                encrypted += 1
                continue
            readable.append((offset, header))
        stored_times = np.array([_number(header, 16, "<i8") for _, header in readable], dtype=np.int64)
        clock = _records_clock(stored_times, recording_time_offset, session_span)
        if clock != recording_time_offset:
            records_from_start += len(readable)
        true_times = _records_true_times(stored_times, clock)

        for (offset, header), true_time in zip(readable, true_times):
            record_type = header[4:8].decode("ascii", errors="replace")
            body_bytes = _number(header, 12, "<u4")
            record_body = raw_data[offset + RECORD_HEADER_BYTES : offset + RECORD_HEADER_BYTES + body_bytes]
            label, details, duration, body_times = _record_body_fields(record_type, record_body)
            records.append(
                MEF3Record(
                    time=int(true_time),
                    record_type=record_type,
                    label=label,
                    details=details,
                    duration=duration,
                    channel=channel,
                    times={name: _records_true_times(value, clock) for name, value in body_times.items()},
                )
            )
    return records, encrypted, records_from_start


def _skipped_channel(directory: Path, passwords: MEF3Passwords | None, session_name: str) -> dict | None:
    """
    What a skipped channel adds to its session without its samples being read: its rate, the true start time
    of its first block with samples, the true end of its last one, and its recording time offset. Read from its
    first metadata file and its indices only.

    None, with a warning, when they cannot be read: a channel may be skipped because it is unreadable.
    """
    try:
        segments = _channel_segments(directory)
        # A channel whose segments are all empty, one skipped because it holds no samples, still has metadata
        # and records; its first segment's metadata file gives its rate and recording time offset. So may one
        # skipped because its segments are incomplete; only its complete segments' indices are read.
        metadata_directory = _metadata_segment_directory(segments)
        if metadata_directory is None:
            raise ValueError(
                "it holds no .segd segment directory" if not segments.every else "no segment of it holds a .tmet file"
            )
        metadata = _read_segment_metadata(segments.only(metadata_directory, ".tmet"), passwords)
        # As _read_channel checks it: meflib's "no entry" is -1.0, and a dead channel is one a user skips.
        if not (np.isfinite(metadata["sampling_frequency"]) and metadata["sampling_frequency"] > 0):
            raise ValueError(f"it gives a sampling frequency of {metadata['sampling_frequency']}")
        first_block_start = last_block_end = None
        for segment_directory in segments.data:
            index = _read_time_series_index(segments.only(segment_directory, ".tidx"))
            with_samples = index[index["number_of_samples"] > 0]
            if not len(with_samples):
                continue
            starts = _true_time(with_samples["start_time"].astype(np.int64), metadata["recording_time_offset"])
            ends = starts + np.round(with_samples["number_of_samples"] * 1e6 / metadata["sampling_frequency"])
            if first_block_start is None:
                first_block_start = int(starts[0])
            segment_end = int(ends.max())
            last_block_end = segment_end if last_block_end is None else max(last_block_end, segment_end)
    except (ValueError, OSError) as error:
        warnings.warn(
            f"The skipped MEF 3 channel '{directory.name[: -len('.timd')]}' of '{session_name}' cannot be read "
            f"({error}), so its start and records are not taken into account.",
            UserWarning,
            stacklevel=_stacklevel_outside_neuroconv(),
        )
        return None
    return dict(
        sampling_frequency=metadata["sampling_frequency"],
        first_block_start=first_block_start,
        last_block_end=last_block_end,
        recording_time_offset=metadata["recording_time_offset"],
    )


def read_mef3_session(
    folder_path,
    channels_to_skip: list | None = None,
    passwords: MEF3Passwords | None = None,
    merge_groups_max_fill: float | None = None,
) -> MEF3Session:
    """
    Read the metadata and block indices of a MEF 3.0 session, without decoding any samples.

    Parameters
    ----------
    folder_path : str or Path
        The session's ``.mefd`` directory.
    channels_to_skip : list of str, optional
        Names of channels to leave out. Their samples and data files are not read. Their first metadata file
        and their indices are still read, and their records kept, so the
        session's start time and records are the same whichever channels are skipped: readers of one session
        over complementary channels_to_skip (one per sampling rate, say) share one timeline and one set of
        records.
    passwords : MEF3Passwords, optional
        The session's password, needed when its metadata is encrypted, and ignored when it is not.
    merge_groups_max_fill : float, optional
        Merge groups at one rate that share one sample clock, where no channel then has no sample for more than
        this fraction of the merged group's samples (see :func:`merge_channel_groups`). None merges nothing.

    Returns
    -------
    MEF3Session
        Channels are in acquisition channel order when every channel gives a distinct one, else by name. They
        are grouped by sampling rate and runs into :attr:`MEF3Session.channel_groups`, each of which one
        ElectricalSeries can hold; a session recorded at several rates, or whose channels were recorded over
        different stretches of time, has several.
    """
    if merge_groups_max_fill is not None and not 0.0 <= merge_groups_max_fill < 1.0:
        raise ValueError(
            f"merge_groups_max_fill is a fraction, at least 0 and below 1 (0.01 for 1 %), not {merge_groups_max_fill}."
        )
    path = Path(folder_path)
    channel_directories = _channel_directories(path)
    names = [directory.name[: -len(".timd")] for directory in channel_directories]
    to_skip = _checked_channels_to_skip(channels_to_skip, names)
    skipped_directories = [directory for directory, name in zip(channel_directories, names) if name in to_skip]
    channel_directories = [directory for directory, name in zip(channel_directories, names) if name not in to_skip]
    if not channel_directories:
        raise ValueError("channels_to_skip leaves no channels in the session.")

    channels, recording_time_offsets, gmt_offsets = [], [], []
    for directory in channel_directories:
        channel, recording_time_offset, gmt_offset = _read_channel(directory, passwords)
        channels.append(channel)
        recording_time_offsets.append(recording_time_offset)
        gmt_offsets.append(gmt_offset)

    order = _channel_order(
        [channel.name for channel in channels], [channel.acquisition_channel_number for channel in channels]
    )
    channels = [channels[index] for index in order]
    recording_time_offsets = [recording_time_offsets[index] for index in order]
    gmt_offsets = [gmt_offsets[index] for index in order]
    channel_groups = _group_channels(channels, path)
    if merge_groups_max_fill is not None:
        channel_groups = merge_channel_groups(channel_groups, merge_groups_max_fill, channels, path)
    _warn_about_groups(channel_groups, path)

    skipped = {
        directory: summary
        for directory in skipped_directories
        if (summary := _skipped_channel(directory, passwords, path.name)) is not None
    }
    start_time = min(
        [group.runs[0].start_time for group in channel_groups]
        + [summary["first_block_start"] for summary in skipped.values() if summary["first_block_start"] is not None]
    )
    session_sampling_frequencies = tuple(
        sorted(
            {
                *(group.sampling_frequency for group in channel_groups),
                *(summary["sampling_frequency"] for summary in skipped.values()),
            }
        )
    )

    # The session-level records use the recording time offset the channels share; MEF 3 writers give every
    # segment the session's.
    session_recording_time_offset = recording_time_offsets[0]
    # The span's end, like its start, is taken over every channel, kept or skipped, so that complementary
    # channels_to_skip read the same records (see _records_clock).
    session_span = (
        start_time,
        max(
            [
                run.start_time + round(run.number_of_samples * 1e6 / group.sampling_frequency)
                for group in channel_groups
                for run in group.runs
            ]
            + [summary["last_block_end"] for summary in skipped.values() if summary["last_block_end"] is not None]
        ),
    )
    records, encrypted, records_from_start = _read_records(
        path, channel="", recording_time_offset=session_recording_time_offset, session_span=session_span
    )
    record_sources = [
        (channel.directory, channel.name, recording_time_offset)
        for channel, recording_time_offset in zip(channels, recording_time_offsets)
    ] + [
        (directory, directory.name[: -len(".timd")], summary["recording_time_offset"])
        for directory, summary in skipped.items()
    ]
    for directory, name, recording_time_offset in record_sources:
        for level_directory in [directory, *_segment_directories(directory)]:
            level_records, level_encrypted, level_from_start = _read_records(
                level_directory, name, recording_time_offset, session_span
            )
            records += level_records
            encrypted += level_encrypted
            records_from_start += level_from_start
    if records_from_start:
        warnings.warn(
            f"{records_from_start} records of the MEF 3 session '{path.name}' are stored offset by the session's start "
            "rather than by its recording time offset: read with that offset none of them falls within the "
            "session, and read from its start every one does. They are placed from the session's start.",
            UserWarning,
            stacklevel=_stacklevel_outside_neuroconv(),
        )
    if encrypted:
        warnings.warn(
            f"{encrypted} records of the MEF 3 session '{path.name}' are encrypted and are left out.",
            UserWarning,
            stacklevel=_stacklevel_outside_neuroconv(),
        )
    # Time first; the rest only orders records at the same instant the same way whichever channels are skipped.
    records.sort(key=lambda record: (record.time, record.channel, record.record_type, record.label, record.details))

    lossy_blocks, largest_scale_factor = {}, 1.0
    for channel in channels:
        blocks = channel.blocks
        lossy = (blocks["scale_factor"] > 1.0) | (blocks["detrend_slope"] != 0.0) | (blocks["detrend_intercept"] != 0.0)
        if lossy.any():
            lossy_blocks[channel.name] = int(lossy.sum())
            largest_scale_factor = max(largest_scale_factor, float(blocks["scale_factor"].max()))

    return MEF3Session(
        path=path,
        channels=channels,
        channel_groups=channel_groups,
        gmt_offset=gmt_offsets[0],
        records=records,
        lossy_blocks=lossy_blocks,
        largest_scale_factor=largest_scale_factor,
        start_time=start_time,
        session_sampling_frequencies=session_sampling_frequencies,
    )


def _checked_channels_to_skip(channels_to_skip: list | None, names: list[str]) -> set:
    """``channels_to_skip`` as a set; a name that is not one of the session's channels is refused, typo or not."""
    to_skip = set(channels_to_skip or [])
    unknown = sorted(to_skip - set(names))
    if unknown:
        raise ValueError(f"channels_to_skip names channels that are not in the session: {unknown}. Available: {names}.")
    return to_skip


def _channel_order(names: list[str], acquisition_channel_numbers: list[int]) -> list[int]:
    """Positions in acquisition channel order when every channel gives a distinct number, else in name order."""
    numbers = list(acquisition_channel_numbers)
    if all(number >= 0 for number in numbers) and len(set(numbers)) == len(numbers):
        return [int(index) for index in np.argsort(numbers, kind="stable")]
    return sorted(range(len(names)), key=lambda index: names[index])


def channel_sampling_frequencies(
    folder_path, passwords: MEF3Passwords | None = None, channels_to_skip: list | None = None
) -> dict[str, float]:
    """
    Each time series channel's sampling frequency, in Hz, in the order :func:`read_mef3_session` gives them.

    Only the first metadata file of each channel is read, of its first segment that holds data and every file
    (else of its first segment that holds a metadata file); ``passwords`` as for :func:`read_mef3_session`.
    This says which channels are sampled at which rate without reading any index, to choose channels to leave
    out with ``channels_to_skip``. Channels named in ``channels_to_skip`` are left out here too and not read: a
    channel with no metadata file at all (see :func:`unreadable_channel_names`) has no rate to give. A name in
    ``channels_to_skip`` that is not one of the session's channels is refused, as by :func:`read_mef3_session`.
    """
    channel_directories = _channel_directories(Path(folder_path))
    to_skip = _checked_channels_to_skip(
        channels_to_skip, [directory.name[: -len(".timd")] for directory in channel_directories]
    )
    names, numbers, rates = [], [], []
    for directory in channel_directories:
        if directory.name[: -len(".timd")] in to_skip:
            continue
        segments = _channel_segments(directory)
        if not segments.every:
            raise ValueError(f"The MEF 3 channel directory '{directory}' holds no .segd segment directories.")
        metadata_directory = _metadata_segment_directory(segments)
        if metadata_directory is None:
            raise ValueError(_no_metadata_file(directory))
        metadata = _read_segment_metadata(segments.only(metadata_directory, ".tmet"), passwords)
        names.append(directory.name[: -len(".timd")])
        numbers.append(metadata["acquisition_channel_number"])
        rates.append(metadata["sampling_frequency"])
    return {names[index]: rates[index] for index in _channel_order(names, numbers)}


def _lists_samples(segments: _ChannelSegments) -> bool:
    """
    Whether the index of one of a channel's complete segments lists a block with samples. Read up to the first
    that does; an index that cannot be read raises.
    """
    return any(
        (_read_time_series_index(segments.only(segment_directory, ".tidx"))["number_of_samples"] > 0).any()
        for segment_directory in segments.data
    )


def channel_survey(folder_path, lists=("empty", "unreadable", "incomplete_segments")) -> dict:
    """
    What keeps a session's channels from being read, from one listing of each segment directory: ``empty`` and
    ``unreadable``, the channels :func:`empty_channel_names` and :func:`unreadable_channel_names` list, and
    ``incomplete_segments``, as :func:`incomplete_segments` gives them. Pass ``empty`` and ``unreadable`` to
    ``channels_to_skip`` to read the rest.

    ``lists`` names the ones wanted; only those are given, and only the indices they need are read: ``empty``
    reads the indices of the channels with no incomplete segment, ``unreadable`` those of the channels with one,
    each up to the first that lists a block with samples, and ``incomplete_segments`` none, the directories
    alone. MEF 3 never encrypts an index, so no password is needed. An index that is read and cannot be read
    raises, and so does a segment with two or more files of one kind. A path that is not a session is refused,
    as by :func:`read_mef3_session`.
    """
    unknown = sorted(set(lists) - {"empty", "unreadable", "incomplete_segments"})
    if unknown:
        raise ValueError(f"channel_survey lists empty, unreadable and incomplete_segments, not {unknown}.")
    empty, unreadable, incomplete = [], [], {}
    for directory in _channel_directories(Path(folder_path)):
        name = directory.name[: -len(".timd")]
        segments = _channel_segments(directory)
        if segments.incomplete:
            incomplete[name] = {segment.name: list(missing) for segment, missing in segments.incomplete.items()}
        # A channel with no segment directory is in neither list: the reader refuses it as it is. One with an
        # incomplete segment may have held its samples there, so it is unreadable rather than empty.
        found = unreadable if segments.incomplete else empty
        wanted = "unreadable" if segments.incomplete else "empty"
        if wanted in lists and segments.every and not _lists_samples(segments):
            found.append(name)
    survey = {"empty": empty, "unreadable": unreadable, "incomplete_segments": incomplete}
    return {key: value for key, value in survey.items() if key in lists}


def empty_channel_names(folder_path) -> list[str]:
    """
    The names of a session's time series channels that hold no samples, in name order: each has segments, none
    of them incomplete, and none of whose indices lists a block with samples.

    A writer may create a channel and never write a block with samples to it. :func:`read_mef3_session` refuses
    such a channel unless it is in ``channels_to_skip``; this lists them, to leave them out. Only the block
    indices are read, which MEF 3 never encrypts, so no password is needed. A channel whose index cannot be read
    is not listed: reading its index raises. A path that is not a session is refused, as by
    :func:`read_mef3_session`. See :func:`channel_survey` for this and the channels that cannot be read at once.
    """
    return channel_survey(folder_path, lists=("empty",))["empty"]


def incomplete_segments(folder_path) -> dict[str, dict[str, list[str]]]:
    """
    The segments of a session's time series channels that hold data but are missing a file, by channel name in
    name order: for each, by segment directory name in segment order, the suffixes (``.tmet``, ``.tidx``,
    ``.tdat``) of the files it holds none of.

    :func:`read_mef3_session` leaves such a segment out, with a warning, since its samples cannot be read
    without its metadata, index and data file. A channel left with no samples is refused; see
    :func:`unreadable_channel_names`. A segment with two or more files of one kind is not incomplete but
    ambiguous, and refused. Only the directories are listed, so no password is needed and no index is read. A
    path that is not a session is refused, as by :func:`read_mef3_session`.
    """
    return channel_survey(folder_path, lists=("incomplete_segments",))["incomplete_segments"]


def unreadable_channel_names(folder_path) -> list[str]:
    """
    The names of a session's time series channels that hold no samples once their incomplete segments are left
    out, in name order: each has a segment that holds data but is missing a file (see
    :func:`incomplete_segments`), and none of its complete segments' indices lists a block with samples.

    :func:`read_mef3_session` refuses such a channel unless it is in ``channels_to_skip``; this lists them, to
    leave them out. It is disjoint from :func:`empty_channel_names`, which lists the channels that hold no
    samples with every segment complete or empty. Only the directories, and the block indices of the complete
    segments of channels with an incomplete one, are read, which MEF 3 never encrypts, so no password is
    needed. An index that cannot be read raises.
    """
    return channel_survey(folder_path, lists=("unreadable",))["unreadable"]


def _segment_encryption_unopenable(metadata_path: Path) -> bool:
    """
    Whether a metadata file declares an encryption that no password can open.

    This is so when the file is flagged encrypted at level 1 or 2 while a validation field it needs is all zero,
    which no password can match (a SHA-256 digest is never all zero); meflib leaves a field zero when a section
    is flagged encrypted but no password was set for that level. Both opening paths validate against the level 1
    field, so a zero level 1 field is unopenable at either level (:func:`level_1_validation_is_unset`). A section
    declared at level 2 also needs the level 2 field: with it zero, opening would need a SHA-256 preimage of the
    level 1 key, which nobody has (:func:`level_2_validation_is_unset`), so that too is unopenable.

    Only the file's universal header and its two encryption-level bytes are read; no password is needed, no
    sample is read, and no section is decrypted. A file that declares no encryption, one flagged at a level other
    than 1 or 2 (left to :func:`_read_segment_metadata` to refuse), and one each of whose declared levels has a
    non-zero validation field (a password was set, which the right password opens) are all reported openable
    here, not undecryptable.
    """
    raw = _read_exactly(metadata_path, UNIVERSAL_HEADER_BYTES + 2)
    _check_universal_header(raw, metadata_path, "tmet")
    levels = {level for level in _metadata_section_encryption(raw) if level > 0}
    if not levels or not levels <= {1, 2}:
        return False
    header = raw[:UNIVERSAL_HEADER_BYTES]
    if level_1_validation_is_unset(header):
        return True
    return 2 in levels and level_2_validation_is_unset(header)


def undecryptable_channel_names(folder_path) -> list[str]:
    """
    The names of a session's time series channels whose declared metadata encryption no password can open, in
    name order: a channel is listed when a metadata file the reader would open for it is flagged encrypted at
    level 1 or 2 while a password validation field it needs is all zero -- the level 1 field (unopenable at
    either level), or the level 2 field of a section declared at level 2 (:func:`_segment_encryption_unopenable`).

    No password validates against a zero field, so such a channel cannot be opened by anyone; meflib leaves a
    field zero when a section is flagged encrypted but no password was set for that level. This is told apart
    from a channel that is genuinely encrypted with a password we lack (its fields set): that one is *not*
    listed, so the reader still raises on it unless a matching password is given, and a wrong or missing password
    is never mistaken for a channel to leave out. Each MEF 3 segment carries its own universal header and
    validation fields, and :func:`read_mef3_session` opens the metadata file of every data segment of a channel
    (:func:`_read_channel`), so a channel is listed when *any* of them is unopenable: the universal header and
    encryption-level bytes of each of a channel's data segments' metadata files are read (its one metadata file
    when it has no data segment), no password needed, no sample read and no section decrypted.

    A listed channel cannot be read: :func:`read_mef3_session` raises on it (an error naming the file and the
    level) unless it is in ``channels_to_skip``; this lists them, to leave the rest readable, its records kept as
    any skipped channel's are. A channel with no metadata file at all (see :func:`unreadable_channel_names`) has
    nothing to check and is not listed here. A path that is not a session is refused, as by
    :func:`read_mef3_session`. No password is taken: a zero validation field is unopenable whatever the password.

    This is the encrypted-metadata counterpart of :func:`empty_channel_names` and
    :func:`unreadable_channel_names`, which hold no samples; a channel listed here holds samples it declares it
    cannot hand over.
    """
    undecryptable = []
    for directory in _channel_directories(Path(folder_path)):
        segments = _channel_segments(directory)
        metadata_directory = _metadata_segment_directory(segments)
        if metadata_directory is None:
            # No metadata file to read its encryption from: an unreadable channel, not an encryption case.
            continue
        # The reader opens every data segment's metadata file; a channel with no data segment is read, if it is
        # skipped, from its one metadata segment (_skipped_channel).
        to_check = segments.data or [metadata_directory]
        if any(_segment_encryption_unopenable(segments.only(directory_, ".tmet")) for directory_ in to_check):
            undecryptable.append(directory.name[: -len(".timd")])
    return undecryptable


def available_channel_names(folder_path, passwords: MEF3Passwords | None = None) -> list[str]:
    """
    The names of a session's time series channels, in the order :func:`read_mef3_session` gives them.

    One metadata file of each channel is read, for its acquisition channel number: that of its first segment that
    holds data and every file, else of its first segment that holds a metadata file. ``passwords`` as for
    :func:`read_mef3_session`. A channel with no metadata file at all (see :func:`unreadable_channel_names`), or
    no segment, is still listed, after the others, in name order: the reader cannot read it, so it is read with
    those channels skipped, and gives the others in the order that leaves them (acquisition channel order when
    each gives a distinct number, else name order).
    """
    names, numbers, unnumbered = [], [], []
    for directory in _channel_directories(Path(folder_path)):
        name = directory.name[: -len(".timd")]
        segments = _channel_segments(directory)
        metadata_directory = _metadata_segment_directory(segments)
        if metadata_directory is None:
            unnumbered.append(name)
            continue
        metadata = _read_segment_metadata(segments.only(metadata_directory, ".tmet"), passwords)
        names.append(name)
        numbers.append(metadata["acquisition_channel_number"])
    return [names[index] for index in _channel_order(names, numbers)] + unnumbered
