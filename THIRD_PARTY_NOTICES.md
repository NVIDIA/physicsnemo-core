# Third-Party Notices

`physicsnemo-core` is licensed under the Apache License 2.0 (see
[LICENSE](LICENSE)). Some files in this repository contain code copied or
adapted from third-party open-source projects. Those files keep the upstream
copyright and license notice in their file header, and that notice governs the
third-party portions. This file lists them in one place.

The upstream version or commit each file was taken from was not recorded when
the code was added, so it is not listed here.

## Code distributed in the `physicsnemo` package

### Solar zenith angle (climt)

* Upstream: climt, as named in the file headers
* Copyright (c) 2016, Rodrigo Caballero
* License: BSD-3-Clause (full text in the file headers)
* Files:
  * `src/physicsnemo/utils/zenith_angle.py`
  * `test/utils/test_zenith_angle.py` (not in the package)

## Dependencies

`physicsnemo-core`'s runtime and optional dependencies are not included in this
repository or in its packages. They are installed separately and remain under
their own licenses. They are listed in [pyproject.toml](pyproject.toml).
