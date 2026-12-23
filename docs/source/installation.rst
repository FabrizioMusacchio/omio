Installation
====================

OMIO targets Python 3.12 and higher and builds on the standard scientific Python stack
commonly used in microscopy and large scale image processing workflows. Core
dependencies include NumPy, tifffile, zarr, dask, napari, and related libraries
for metadata handling and image I/O.

Recommended installation method
--------------------------------- 

The recommended way to install OMIO for end users is via 
the `Python Package Index (PyPI) <https://pypi.org/project/omio-microscopy/>`_:

.. code-block:: python

   conda create -n omio python=3.12 -y
   conda activate omio
   pip install omio-microscopy

Alternatively, `uv <https://docs.astral.sh/uv/getting-started/installation/>`_
can manage both Python and the virtual environment without Conda. In a fresh
terminal, run:

.. code-block:: bash

   uv venv --python 3.12
   uv pip install --python .venv omio-microscopy

Activate ``.venv`` using ``source .venv/bin/activate`` on macOS/Linux or
``.venv\Scripts\Activate.ps1`` in Windows PowerShell to use OMIO in that
environment.


For developers
----------------

For development work or reproducible analysis pipelines, it is often convenient
to install OMIO from source:

.. code-block:: python

   git clone https://github.com/FabrizioMusacchio/OMIO.git
   cd OMIO
   pip install .

Alternatively, OMIO can be installed directly from `GitHub <https://github.com/FabrizioMusacchio/OMIO>`_ 
without cloning the repository:

.. code-block:: python

   pip install git+https://github.com/FabrizioMusacchio/OMIO.git

If you plan to modify the code, use an editable installation:

.. code-block:: python

   pip install -e .

or, to include development dependencies such as testing and documentation tools:

.. code-block:: python

   pip install -e .[dev]

Avoid mixing local source folders and installed packages with the same name in
the same working directory, as this can lead to confusing import behavior and
unexpected imports during development.

Reproducible installation from source
-------------------------------------

The minimum dependency versions in ``pyproject.toml`` define a conservative
supported baseline. They are not exact version pins. Ordinary installations
via pip continue to resolve compatible versions independently.

For a reproducible environment, OMIO includes ``uv.lock`` in the repository.
It records resolved versions of direct and transitive dependencies, including
platform-specific alternatives where applicable. From a repository checkout,
create the environment and run the test suite as follows:

.. code-block:: bash

   git clone https://github.com/FabrizioMusacchio/OMIO.git
   cd OMIO
   uv sync --locked --python 3.12 --extra dev
   uv run --locked --extra dev pytest

The ``--locked`` option prevents automatic changes to the lockfile. Omit
``--extra dev`` from the sync command if you do not need development tools.
Use the lockfile from the specific release or commit you want to reproduce.
Use a recent version of uv (the lockfile was generated and tested with
uv 0.14.0). Both the locked environment and the declared direct dependency
minimum versions were tested on macOS (Apple Silicon) with Python 3.12.
The lockfile does not replace system-level requirements (for example, OS and
graphics support for napari), and is not required for normal PyPI or Conda
based installations.

Upgrading OMIO
--------------

To upgrade OMIO to the latest version from PyPI, use:

.. code-block:: python

   pip install --upgrade omio-microscopy

In case you have installed OMIO from source, you can upgrade to 
the latest version from GitHub with:

.. code-block:: python

   pip install --upgrade git+https://github.com/FabrizioMusacchio/OMIO.git

or, if you have downloaded the source code, by running the following command 
in the source directory:

.. code-block:: python

   pip install --upgrade .[dev]
