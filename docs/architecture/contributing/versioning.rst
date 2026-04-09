Versioning and Releases
=======================

disTensor uses `Commitizen <https://commitizen-tools.github.io/commitizen/>`_
for programmatic version bumping, changelog generation, and conventional commit
enforcement. Versions are never edited manually.

Version Sources of Truth
------------------------

The version string lives in two files that **must stay in sync**:

* ``pyproject.toml`` — ``[project] version``
* ``distensor/version.py`` — ``__version__``

Commitizen updates both atomically on every bump. The configuration that links
them lives in ``[tool.commitizen]`` of ``pyproject.toml``:

.. code-block:: toml

   [tool.commitizen]
   name = "cz_conventional_commits"
   version = "0.1.0"
   version_files = [
       "pyproject.toml:^version",
       "distensor/version.py:^__version__",
   ]
   tag_format = "v$version"
   changelog_file = "CHANGELOG.md"
   update_changelog_on_bump = true
   major_version_zero = true
   annotated_tag = true

Bumping Versions
----------------

Use the Makefile targets — they wrap ``cz bump`` with non-interactive flags:

.. code-block:: bash

   make bump-patch     # X.Y.Z   → X.Y.(Z+1)
   make bump-minor     # X.Y.Z   → X.(Y+1).0
   make bump-major     # X.Y.Z   → (X+1).0.0
   make bump-pre       # X.Y.Z   → X.Y.(Z+1)a0  (alpha pre-release)

Each bump performs the following steps atomically:

1. Updates the version string in ``pyproject.toml`` and ``distensor/version.py``
2. Generates / updates ``CHANGELOG.md`` from commits since the last tag, grouped
   by conventional commit type (``feat``, ``fix``, ``refactor``, ...)
3. Creates a git commit with the new version and changelog
4. Creates an **annotated** git tag (e.g. ``v0.2.0``)

To regenerate the changelog without bumping (e.g. after editing commit history):

.. code-block:: bash

   make changelog

Conventional Commits
--------------------

All commits must follow the
`Conventional Commits <https://www.conventionalcommits.org/>`_ specification.
This is **enforced by a commit-msg pre-commit hook** so non-conforming commits
are rejected locally.

After cloning the repo, install the hook once:

.. code-block:: bash

   make hooks-install

The hook is configured in ``.pre-commit-config.yaml`` and runs Commitizen's
validator on every commit message.

Format
~~~~~~

::

   <type>(<optional scope>): <description>

   [optional body]

   [optional footer(s)]

Common types and how they map to version bumps:

.. list-table::
   :header-rows: 1
   :widths: 15 50 20

   * - Type
     - Use for
     - Bump impact
   * - ``feat``
     - New feature
     - MINOR
   * - ``fix``
     - Bug fix
     - PATCH
   * - ``refactor``
     - Code change that neither fixes a bug nor adds a feature
     - PATCH
   * - ``perf``
     - Performance improvement
     - PATCH
   * - ``docs``
     - Documentation only
     - none
   * - ``test``
     - Test additions/changes
     - none
   * - ``chore``
     - Build, tooling, dependencies
     - none
   * - ``BREAKING CHANGE`` (footer) or ``!`` after type
     - Backwards-incompatible change
     - MAJOR

Examples
~~~~~~~~

.. code-block:: text

   feat(sync): add ring allreduce for tensor parallel
   fix(node): handle timeout during shard loading
   refactor(training): simplify pipeline scheduler
   docs(architecture): document versioning workflow
   feat(api)!: rename TensorParallelSpec to ShardingSpec

   BREAKING CHANGE: TensorParallelSpec has been renamed to ShardingSpec.
   All references in user code must be updated.

Protocol Version vs. Package Version
------------------------------------

Note that ``distensor/version.py`` also defines a separate ``PROTOCOL_VERSION``
used for hub/client compatibility checks. The protocol version is **not**
managed by Commitizen — it is bumped manually when wire-format changes occur.
See :doc:`/architecture/control-plane/hub` for the compatibility rules.
