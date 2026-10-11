"""Physical units of parameter fields, as dataclass field metadata.

``unit("s", 0.06)`` is ``field(default=0.06, metadata={"units": "s"})``. Units are
"s", "Hz", "m", "traces", "samples", "deg", "octave", or None (dimensionless:
ratios, relative weights, counts, indices); a list whose elements differ takes a
tuple, one entry per element (e.g. ("traces", "samples")). Read with
:func:`units_of`.
"""

from __future__ import annotations

import dataclasses


def unit(units, default=dataclasses.MISSING, *, default_factory=dataclasses.MISSING):
    return dataclasses.field(default=default, default_factory=default_factory,
                             metadata={"units": units})


def units_of(cls) -> dict:
    """{field name: units} of the fields of ``cls`` that declare them."""
    return {f.name: f.metadata["units"] for f in dataclasses.fields(cls) if "units" in f.metadata}
