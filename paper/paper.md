---
title: 'OMIO: A policy-driven Python library for reproducible microscopy image I/O'
tags:
  - Python
  - microscopy
  - bioimaging
  - image-io
  - OME-TIFF
  - metadata
  - Zarr
  - napari
  - reproducibility
authors:
  - name: Fabrizio Musacchio
    orcid: 0000-0002-9043-3349
    corresponding: true
    affiliation: 1
  - name: Henrike Antony
    orcid: 0009-0005-2955-7368
    affiliation: 1
  - name: Arush Baijal
    orcid: 0009-0005-7475-7086
    affiliation: 1
  - name: Sophie Crux
    orcid: 0000-0003-0270-4768
    affiliation: 1
  - name: Falko Fuhrmann
    affiliation: 1
  - name: Nala Gockel
    orcid: 0009-0004-9464-0224
    affiliation: 1
  - name: Denise Marie Hoffmann
    affiliation: 1
  - name: Dilek Mercan
    orcid: 0000-0001-9978-3655
    affiliation: 1
  - name: Felix Christopher Nebeling
    orcid: 0000-0002-2749-7163
    affiliation: 1
  - name: Katharina Wolff
    orcid: 0009-0009-9180-3549
    affiliation: 1
  - name: Martin Fuhrmann
    orcid: 0000-0001-7672-2913
    affiliation: 1
affiliations:
 - name: German Center for Neurodegenerative Diseases (DZNE), Bonn, Germany
   index: 1
date: 20 August 2026
bibliography: paper.bib
---

<!-- to copmile locally with pandoc:
pandoc paper.md --citeproc --bibliography=paper.bib --pdf-engine=xelatex -o paper.pdf
 -->

## Summary
OMIO (*Open Microscopy Image I/O*) is an open-source Python library that provides a semantic I/O layer for multidimensional microscopy data. It turns heterogeneous microscope outputs into a consistent, analysis-ready representation by enforcing canonical OME-compatible axes (`TZCYX`), preserving dimensionality, normalizing metadata, and writing deterministic OME-TIFF outputs. OMIO also supports large- and remote-file workflows through Zarr-backed lazy access, reusable disk caches, and memory-aware writing. By standardizing image data at the I/O boundary, OMIO supports FAIR-aligned data sharing and reproducible microscopy analysis, facilitates the development of interoperable community tools, and addresses the growing demand for scalable image-data handling in neuroscience and beyond.

## Statement of need
Microscopy image analysis depends on correct interpretation of axes, voxel sizes, time increments, and provenance [@huisman2021]. These quantities are encoded differently across vendor formats and reader libraries, and errors can be silent: arrays may remain numerically plausible while channels, time points, or spatial axes are semantically wrong. OME and OME-TIFF address this at the format level [@Goldberg2005;@Linkert2010], and open bioimage informatics has long emphasized interoperable image data access [@Swedlow2009]. However, practical Python workflows often still require custom metadata heuristics and format-specific handling before image data can be analyzed reproducibly. Although OME defines a standardized metadata model, the availability and representation of acquisition metadata vary across file formats and even between acquisition and export workflows within the same format. OMIO addresses this problem by establishing a consistent subset of metadata required for common microscopy analysis workflows, rather than introducing a new metadata standard or aiming to preserve the entire acquisition metadata record. OMIO targets microscopy researchers and tool developers who need heterogeneous image inputs to become standardized, OME-compatible, analysis-ready data without reimplementing these decisions in every downstream pipeline.

## State of the field
Existing Python tools provide important but different layers of microscopy I/O functionality. `tifffile` [@tifffile2025] and `czifile` [@czifile2019] provide format-specific access, while Bio-Formats [@bioformats2019] covers a broad range of microscopy formats. BioIO [@bioio], the successor to AICSImageIO [@aicsimageio2021], provides a common interface through format-specific plugins, exposes images in a standard five-axis `TCZYX` layout, supports lazy access with Dask, and can write OME-TIFF with a plugin. OMIO's contribution is complementary rather than duplicative. It builds on available readers where appropriate, but adds a lightweight, pure-Python semantic policy layer that enforces canonical axes, metadata normalization, explicit fallbacks, and deterministic OME-TIFF output. This design choice reflects OMIO's aim to standardize the interface between microscopy file access and reproducible downstream analysis rather than to replace existing reader libraries. Table 1 summarizes this scope across selected Python microscopy I/O packages.

**Table 1.** Comparison of selected Python microscopy I/O packages and capabilities.

| Capability | tifffile | czifile | BioIO | Bio-Formats | OMIO |
|------------|----------|---------|-------------|-------------|------|
| TIFF / OME-TIFF input | yes | no | plugin | yes | yes |
| CZI input | no | yes | plugin | yes | yes |
| LSM input | yes | no | Bio-Formats plugin | yes | yes |
| Thorlabs RAW input | no | no | not listed | no | yes |
| Default 5D array layout | varies | varies | `TCZYX` | varies | `TZCYX` |
| Voxel-size units | partial | partial | source metadata | yes | yes |
| Zarr / lazy workflows | partial | no | Zarr / Dask | partial | yes |
| OME-TIFF output | yes | no | plugin | yes | yes |
| BIDS-like batch processing | no | no | not listed | partial | yes |

## Software design
OMIO implements a constrained read-normalize-write pipeline exposed through a compact public API:

- `imread` for input normalization,
- `imwrite` for deterministic OME-TIFF output,
- `imconvert` for one-step conversion,
- `open_in_napari` for visualization, and
- `bids_batch_process` for project-level batch workflows.

Format-specific backends extract pixel data and available metadata, but semantic decisions are centralized: axes are completed and reordered to `TZCYX`, singleton dimensions are preserved, physical calibration fields are normalized, and provenance is stored in a structured metadata dictionary. The same policy is used for single files, folders, and multi-file OME-TIFF series [@Linkert2010], and extends to folder stacks and BIDS-like project trees [@Gorgolewski2016;@Musacchio2026OMIOPreprint].

The normalized metadata model focuses on dimensional sizes, spatial calibration and units, temporal sampling where supported by the reader, and source-file provenance. Additional metadata retained in the annotation dictionary are written as OME MapAnnotations upon export. Metadata preservation is therefore format-dependent. For example, OMIO's current CZI reader extracts spatial calibration from the source metadata but does not yet transfer channel names or time increments. Variations in how these fields are represented across and within file formats led us to prioritize consistent metadata handling over more comprehensive metadata extraction. OME-TIFF export reconstructs metadata from this normalized representation rather than preserving the complete original metadata record.


![OMIO architecture. Format-specific readers perform low-level extraction, while OMIO enforces axis normalization, metadata standardization, fallback handling, and deterministic OME-TIFF output. Optional Zarr-backed caching supports memory-aware processing of large or remote files.](figures/OMIO_architecture_figure_1.pdf)


For large datasets, OMIO can return Zarr arrays [@zarrPython2025] instead of dense NumPy arrays [@harris2020]. Disk-backed caches can be reused after validation, and Zarr-backed inputs can be written plane-wise to OME-TIFF to avoid full-store materialization. Beyond reading and writing, OMIO integrates with Napari [@Napari2025] for interactive image inspection, with optional Dask-backed [@dask2016;@rocklin2015] preparation for large or remote files.
 

![BIDS-like batch processing in OMIO. Microscopy projects organized by subjects, experiments, or acquisition folders can be processed in one batch run, while each discovered image is converted through the same OMIO read-normalize-write pipeline.](figures/OMIO_architecture_figure_2.pdf)

## Research impact statement
OMIO is intended for reproducible microscopy I/O in Python workflows, especially when heterogeneous inputs must become analysis-ready OME-TIFF with consistent axes and metadata. By making axis semantics, calibration metadata, provenance, software versions, and example data explicit, OMIO supports FAIR-aligned reuse of microscopy data and workflows [@Wilkinson2016;@Poldrack2017]. Downstream processing and analysis pipelines can rely on OMIO's standardized axis order and metadata schema instead of guessing dimensions or reimplementing format-specific handling. This provides an auditable foundation for tools that need predictable image semantics across formats, software versions, and project layouts.

Pre-release and current OMIO workflows have supported published and preprint microscopy studies, datasets, and analysis tools [@Gockel2025;@Musacchio2025;@Crux2024;@FFuhrmann2024;@Nebeling2026;@Gockel2025b]. OMIO is also used as an I/O layer in related open-source packages, including ZenReg, spectral-unmixing, and CellColoc [@ZenReg2026;@SpectralUnmixing2026;@CellColoc2026].

## Extensibility
OMIO is modularized into focused reader, writer, cache, viewer, conversion, and batch-processing components. This structure makes it straightforward to add new format backends when pure-Python readers become available or community use cases arise. Contributions are welcome, especially additional readers, representative example files, metadata edge cases, and documentation improvements.

## Availability
OMIO is released under GPL-3.0. Source code, documentation, tutorials, and issue tracking are available at [https://github.com/FabrizioMusacchio/OMIO](https://github.com/FabrizioMusacchio/OMIO). The package is distributed via PyPI, documented on Read the Docs ([https://omio.readthedocs.io](https://omio.readthedocs.io)), and archived on Zenodo together with example datasets [@omio2025;@Musacchio2025ZenodoData].

## AI usage disclosure
The authors used OpenAI ChatGPT (GPT-5) to assist with language editing and wording refinement. GitHub Copilot was used for code autocompletion and commit-message assistance. All AI-assisted text and code outputs were reviewed, verified, and edited by the authors, who take full responsibility for the accuracy, integrity, and content of the submitted manuscript and code.

## Acknowledgements
We thank the open-source scientific Python and bioimaging communities, especially the maintainers of NumPy [@harris2020], Zarr [@zarrPython2025], tifffile [@tifffile2025], czifile [@czifile2019], napari [@Napari2025], and Dask [@dask2016;@rocklin2015]. We also acknowledge the creators of openly licensed example datasets used during OMIO development and testing [@Musacchio2025ZenodoData]. This work was supported by the DZNE and grants to MF from the ERC (MicroSynCom 865618) and the DFG (SFB1089 C01, B06; SPP2395). 


## References
