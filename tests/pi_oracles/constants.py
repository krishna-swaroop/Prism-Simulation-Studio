"""Physical constants shared by the oracles (SI units).

``MU0`` is the pre-2019 exact value ``4 pi 1e-7`` H/m.
It differs from the CODATA 2018 value by about 5.5e-10 relative, far below any
tolerance. ``EPS0`` is the CODATA 2018 value. ``C0`` is exact.
"""

from __future__ import annotations

import math

MU0 = 4e-7 * math.pi
EPS0 = 8.8541878128e-12
C0 = 299_792_458.0
