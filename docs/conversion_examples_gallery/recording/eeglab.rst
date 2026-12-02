EEGLAB data conversion
----------------------

Install NeuroConv with the additional dependencies necessary for reading EEGLAB data.

.. code-block:: bash

    pip install "neuroconv[eeglab]"

Convert EEGLAB EEG data (``.set`` / ``.fdt``) to NWB using
:py:class:`~neuroconv.datainterfaces.ecephys.eeglab.eeglabdatainterface.EEGLABRecordingInterface`.

EEGLAB datasets come in two layouts, both handled transparently by pointing at the ``.set`` file:

* a self-contained ``.set`` file that stores the data inline, or
* a ``.set`` file paired with an external ``.fdt`` binary (the ``.fdt`` must be kept next to the ``.set``).

The signal is written as an ``ElectricalSeries`` with channel names and locations in the electrodes
table, and the ``EEG.event`` markers are written to a ``TimeIntervals`` table named ``"events"``.
When several EEGLAB datasets are written into one NWB file, as through a ``ConverterPipe``, they share
the ``events`` table, and the ``epochs`` table of epoched datasets (below), and a ``source_file`` column
names the ``.set`` file each row came from.

.. code-block:: python

    from datetime import datetime
    from zoneinfo import ZoneInfo
    from pathlib import Path
    from neuroconv.datainterfaces import EEGLABRecordingInterface

    file_path = f"{ECEPHY_DATA_PATH}/eeglab/eeglab_data.set"

    # Point at the .set file; an external .fdt next to it (if present) is read automatically
    interface = EEGLABRecordingInterface(file_path=file_path)

    # Extract what metadata we can from the source files
    metadata = interface.get_metadata()
    # EEGLAB files often do not store a recording date, so set the session start time explicitly
    session_start_time = datetime(2020, 1, 1, 0, 0, tzinfo=ZoneInfo("US/Pacific"))
    metadata["NWBFile"].update(session_start_time=session_start_time)
    # Add subject information (required for DANDI upload)
    metadata["Subject"] = dict(subject_id="subject1", species="Homo sapiens", sex="M", age="P30Y")

    # Choose a path for saving the nwb file and run the conversion
    nwbfile_path = f"{path_to_save_nwbfile}"
    interface.run_conversion(nwbfile_path=nwbfile_path, metadata=metadata, overwrite=True)

``subject_id`` is read from ``EEG.subject`` automatically. To also import subject demographics
(sex, age) from an in-struct ``EEG.BIDS.pInfo`` (present when the ``.set`` came through
``pop_importbids``), construct the interface with ``import_bids_subject_metadata=True``. It is off by
default because many BIDS datasets store no demographics there; the canonical source is the
dataset-root ``participants.tsv``.

To skip writing the event markers, pass ``write_events=False`` as a conversion option:

.. code-block:: python

    interface.run_conversion(
        nwbfile_path=nwbfile_path, metadata=metadata, overwrite=True, write_events=False
    )

Epoched datasets
^^^^^^^^^^^^^^^^

Epoched EEGLAB datasets (``EEG.trials > 1``) are handled automatically by ``run_conversion``: each epoch
is written as its own ``ElectricalSeries`` (named ``ElectricalSeriesEpoch{index}``) into the **same** NWB
file, all sharing a single electrodes table. The per-epoch boundaries and time-locking event types are
written to the NWB ``epochs`` table. The epochs, their series and the ``"events"`` table share one timeline,
which the epochs table's ``time_basis`` column names:

* ``"recording"``: each series is placed at the epoch's time in the recording it was cut from, and the
  unique ``EEG.urevent`` events are written at their times in that recording. The epochs' times come from
  the ``EEG.event`` -> ``EEG.urevent`` pointers or, for epochs whose pointers a pipeline dropped, from
  matching each such epoch's events to ``EEG.urevent`` by type and spacing, around the epochs the pointers
  place, when only one match is possible.
* ``"laid out"``: the file does not say where its epochs were in the recording (no ``EEG.urevent``, or one
  the epochs cannot be matched to unambiguously). The epochs are then laid out end to end from 0 s in
  epoch order, 1 s apart, with each epoch's ``EEG.event`` events inside it; the series description says
  that these times are not recording times.

.. code-block:: python

    interface = EEGLABRecordingInterface(file_path=f"{ECEPHY_DATA_PATH}/eeglab/eeglab_data_epochs.set")

    metadata = interface.get_metadata()
    metadata["NWBFile"].update(session_start_time=datetime(2020, 1, 1, 0, 0, tzinfo=ZoneInfo("US/Pacific")))
    metadata["Subject"] = dict(subject_id="subject1", species="Homo sapiens", sex="M", age="P30Y")

    # Writes one NWB file with one ElectricalSeries per epoch plus an epochs table
    interface.run_conversion(nwbfile_path=f"{path_to_save_nwbfile}", metadata=metadata, overwrite=True)

Pass ``write_epochs=False`` to skip the epochs table.
