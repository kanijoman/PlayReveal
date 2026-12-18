"""parse_hsv always yields [H, S, V]: a stored colour with fewer values must not break GET /teams."""

from __future__ import annotations

import pytest

from playreveal.utils.serialization import parse_hsv

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("[10, 200, 180]", [10.0, 200.0, 180.0]),
        ('{"h": 1, "s": 2, "v": 3}', [1.0, 2.0, 3.0]),
        ("[10]", [10.0, 0.0, 0.0]),
        ("[10, 20]", [10.0, 20.0, 0.0]),
        ("[]", [0.0, 0.0, 0.0]),
        (None, [0.0, 0.0, 0.0]),
        ("not json", [0.0, 0.0, 0.0]),
        ("[1, 2, 3, 4]", [1.0, 2.0, 3.0]),
    ],
)
def test_always_three_components(raw: str | None, expected: list[float]) -> None:
    assert parse_hsv(raw) == expected
