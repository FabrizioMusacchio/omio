Overview
========

.. figure:: _static/figures/OMIO_figures.png
   :alt: MotilA pipeline overview
   :align: center
   :figwidth: 100%

OMIO (Open Microscopy Image I/O) is a policy driven Python library for reading,
organizing, merging, visualizing, and exporting multidimensional microscopy image
data under explicit OME compliant axis and metadata semantics.

OMIO is designed as an infrastructure layer between heterogeneous microscopy file
formats and downstream analysis or visualization workflows. It provides a unified
I/O interface that enforces consistent axis ordering, metadata normalization, and
memory aware data handling across NumPy, Zarr, Dask, napari, and OME TIFF.

The project is under active development. While the core concepts are stable, the
public API and feature set may evolve over time.


Motivation and problem statement
--------------------------------

Modern microscopy workflows face a recurring and largely unsolved problem. While
image acquisition formats are diverse and vendor specific, downstream analysis
and visualization pipelines implicitly assume consistent data semantics.

In practice, this leads to:

* ambiguous or undocumented axis conventions
* silent shape mismatches across files
* inconsistent or partially missing physical metadata
* ad hoc merge scripts that fail for large data
* format specific reader logic leaking into analysis code
* brittle visualization workflows for large volumetric or time series data

OME TIFF and OME XML define a powerful metadata standard, but most real world
microscopy data do not arrive in a clean OME conform form. Instead, users are left
to bridge the gap manually, often repeatedly and inconsistently.

OMIO addresses this gap by acting as a semantic I/O layer rather than a simple
format converter.


Design principles
-----------------

Explicit axis semantics
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

All image data handled by OMIO carry an explicit axis string, with the default
internal convention being ``TZCYX``. Axis order is never implicit and never guessed
silently.

OME aware, but not OME exclusive
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

OME semantics serve as the internal reference model for OMIO, but the library is
not restricted to OME TIFF input or output. OME TIFF is treated as one well defined
sink among several possible representations.

Policy driven behavior
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Operations such as merging, padding, and metadata reconciliation are governed by
explicit and documented policies rather than hidden heuristics.

Memory aware by construction
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Large datasets can be processed via :doc:`Zarr and Dask <usage_large_files>` 
without loading entire volumes
into memory. Chunk aligned copying, cache based workflows, and memory mapped
access are first class concepts and allow both out of core processing and
interactive visualization in napari.

Separation of concerns
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Reading, merging, visualization, and writing are treated as distinct stages that
can be composed flexibly but are not entangled.


Core functionality
------------------

Unified image reading
^^^^^^^^^^^^^^^^^^^^^^^^^^

OMIO provides a single entry point for reading microscopy image data from files or
folders. Supported formats include common TIFF based formats, Zeiss LSM and CZI,
and Thorlabs RAW files.

All readers return:

* an image object, either a NumPy array or a Zarr array
* a normalized metadata dictionary
* an explicit axis specification

Metadata normalization and enforcement
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

OMIO normalizes a core set of metadata so downstream tools can read, process,
and save images without interpreting vendor-specific metadata at every step.
We found, that even within the same file format, different acquisitions or export workflows
can populate different fields. The core set was chosen to support common
microscopy workflows, with an initial focus on in vivo imaging.

**What OMIO returns** 

The metadata dictionary describes the canonical
``TZCYX`` layout through ``axes``, ``shape``, and ``SizeT``, ``SizeZ``,
``SizeC``, ``SizeY``, and ``SizeX``. It contains spatial calibration
(``PhysicalSizeX/Y/Z`` and units) and source-file provenance. Temporal
calibration (``TimeIncrement`` and ``TimeIncrementUnit``) depends on the
reader. Calibration values may be defaults or user overrides rather than
values measured during acquisition.

**What depends on the input format** 

For CZI, OMIO extracts spatial calibration from the source metadata but does not 
currently import channel names or time increments, even when present. For OME-TIFF,
OMIO reads selected OME fields and collects existing ``MapAnnotation`` key-value 
entries in ``metadata["Annotations"]``. The ImageJ TIFF and LSM readers can also 
retain additional fields from their respective metadata dictionaries.

**What OMIO writes**

Non-core fields already collected by a reader, such as
source-file provenance, can be stored in ``metadata["Annotations"]``.
When writing OME-TIFF, OMIO creates new OME-XML with image dimensions,
spatial calibration, and a time increment if provided. It writes the
``Annotations`` entries as OME ``MapAnnotation`` key-value pairs. This is not
a lossless metadata round trip, as fields that were not imported are not carried
over, and annotations do not reproduce the original metadata structure. Keep
the source files if your analysis needs acquisition details beyond this set.

.. note::

   OMIO is actively developed. We welcome requests for additional metadata
   fields, representative example files, and code contributions. If a field is
   missing from your workflow, see :doc:`how to contribute <contributing>`.
   We also continuously update the library to improve metadata handling 
   and support new formats.

Controlled merging along semantic axes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

OMIO supports concatenation and merging along semantic axes such as time, depth,
and channel. Merge behavior is configurable and can enforce strict compatibility
or allow zero padding of non merge axes to maximal extents. All merges propagate
provenance information into metadata annotations.

Folder based and BIDS like workflows
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

OMIO supports 
:doc:`structured folder traversal for large projects <usage_folder_reading>`,
including reading all files in a folder, merging multiple files within a 
folder, merging structured folder stacks, and 
:doc:`batch processing of BIDS like directory hierarchies <usage_batch_conversion>`.
These workflows reflect how microscopy data are commonly organized in practice.

OME TIFF export
^^^^^^^^^^^^^^^^^^^^^

OMIO can write OME TIFF files with correct axis order, physical and temporal
metadata, optional BigTIFF handling for large datasets, and embedded
MapAnnotations for provenance and custom metadata.

Napari integration
^^^^^^^^^^^^^^^^^^^^^^^^

OMIO integrates directly with napari, supporting NumPy based visualization for
small data, Zarr backed visualization for large data, and correct spatial scaling
and channel handling. Axis squeezing and cache generation are performed explicitly
and transparently.

Creating metadata and image templates
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

OMIO provides utility functions to create empty metadata and image templates
that can be populated programmatically or used as blueprints for new datasets.


Typical usage patterns
----------------------

OMIO exposes a small set of core functions that cover most workflows:

* ``imread()`` for reading images from files or folders
* ``imconvert()`` for converting images to OME TIFF
* ``imwrite()`` for writing images to OME TIFF
* ``bids_batch_process()`` for batch processing of BIDS like projects
* ``open_in_napari()`` for interactive visualization
* utility functions for metadata and image template handling

These functions are designed to be composable and to keep I/O concerns separate
from downstream analysis logic.


Scope and non-goals
-------------------

OMIO intentionally does not perform image processing or analysis, does not infer
or guess missing metadata silently, and does not replace domain specific analysis
pipelines.

Its purpose is to provide a reliable, explicit, and reproducible I/O layer on
which such pipelines can be built.

.. note::

   **What about Bio-Formats?**

   Bio-Formats is an excellent and very broad microscopy file format ecosystem.
   OMIO deliberately does not depend on Bio-Formats by default, though, because
   Bio-Formats is a Java library and the common Python routes access it through
   a Java/JVM layer. One of OMIO's goals is to remain lightweight and easy to
   install across platforms, avoiding a mandatory Java dependency and the
   additional packaging or runtime complexity that can come with it.

   This is a scope decision, not a dismissal of Bio-Formats. OMIO is
   extensible: When support for another format is 
   :doc:`requested <contributing>` and a dedicated
   pure-Python reader exists or can reasonably be implemented, format support
   can be added directly.


.. _license:

License
-------

OMIO is distributed under the terms of the `GNU General Public License v3.0 (GPL-3.0) <https://github.com/FabrizioMusacchio/omio?tab=GPL-3.0-1-ov-file>`_.

In summary, users are permitted to

* **use** the software for any purpose  
* **modify** the source code and adapt it to their needs
* **redistribute** the original or modified code

Under the following conditions:

* **Copyleft** applies. Modifications must be released under the same GPL-3.0 license.  
* The **original copyright notice and license** must be preserved.

Not permitted:

* Use of OMIO in **proprietary or closed-source** applications  
* Redistribution of modified versions under more restrictive terms  

OMIO is provided **without any warranty**, including implied warranties of merchantability
or fitness for a particular purpose.

For full license terms, see the ``LICENSE`` file in the `repository <https://github.com/FabrizioMusacchio/omio?tab=GPL-3.0-1-ov-file>`_ or  
`https://www.gnu.org/licenses/gpl-3.0.html <https://www.gnu.org/licenses/gpl-3.0.html>`_.


Citation
--------

If you use OMIO in scientific work, please cite it as:

   Fabrizio Musacchio, Henrike Antony, Arush Baijal, Sophie Crux, Falko Fuhrmann, 
   Nala Gockel, Denise Marie Hoffmann, Dilek Mercan, Felix Christopher Nebeling, 
   Katharina Wolff, Martin Fuhrmann, *OMIO: A policy-driven Python library for 
   reproducible microscopy image I/O*, bioRxiv 2026.06.09.731118; doi: 
   `10.64898/2026.06.09.731118 <https://doi.org/10.64898/2026.06.09.731118>`_

Additionally, you can also cite the software archive on Zenodo:

   Fabrizio Musacchio. (2025). OMIO: A policy-driven Python library for 
   reproducible microscopy image I/O. Zenodo. 
   `https://doi.org/10.5281/zenodo.18030883 <https://doi.org/10.5281/zenodo.18030883>`_

On Zenodo, you can select other citation formats as needed as well as a DOI 
for dedicated OMIO software versions.



.. insert a horizontal line here -- IGNORE --
.. raw:: html

   <hr>


For questions, suggestions or bug reports, please refer to the
`GitHub issue tracker <https://github.com/FabrizioMusacchio/OMIO/issues>`_ of 
the `OMIO repository <https://github.com/FabrizioMusacchio/OMIO>`_ or contact the maintainer 
directly:

| **Fabrizio Musacchio**: `Email <mailto:fabrizio.musacchio@dzne.de>`_ | `GitHub <https://github.com/FabrizioMusacchio>`_ | `Website <https://www.fabriziomusacchio.com>`_
