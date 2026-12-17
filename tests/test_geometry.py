import math

import pytest

from sitecv import geometry as g


def test_area_and_degenerate_box():
    assert g.area((0, 0, 10, 5)) == 50
    assert g.area((5, 5, 1, 1)) == 0


def test_iou_cases():
    assert g.iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert g.iou((0, 0, 1, 1), (2, 2, 3, 3)) == 0
    assert g.iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_overlap_ratio():
    assert g.overlap_ratio((2, 2, 4, 4), (0, 0, 10, 10)) == 1.0
    assert g.overlap_ratio((8, 0, 12, 2), (0, 0, 10, 10)) == pytest.approx(0.5)
    assert g.overlap_ratio((1, 1, 1, 1), (0, 0, 10, 10)) == 0.0


def test_band_head_and_torso():
    person = (0, 0, 10, 100)
    assert g.band(person, 0.0, 0.25) == (0, 0, 10, 25)
    assert g.band(person, 0.2, 0.7) == (0, 20, 10, 70)


def test_center_and_foot_point():
    assert g.center((0, 0, 10, 20)) == (5, 10)
    assert g.foot_point((0, 0, 10, 100)) == (5, 100)


@pytest.mark.parametrize("pt,inside", [((5, 5), True), ((15, 5), False), ((0, 5), True), ((10, 10), True)])
def test_point_in_square(pt, inside):
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert g.point_in_polygon(pt, square) is inside


def test_point_in_concave_polygon():
    l_shape = [(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)]
    assert g.point_in_polygon((2, 8), l_shape)
    assert not g.point_in_polygon((8, 8), l_shape)


def test_polygon_needs_three_points():
    assert not g.point_in_polygon((0, 0), [(0, 0), (1, 1)])


def test_gap():
    assert g.gap((0, 0, 10, 10), (5, 5, 15, 15)) == 0
    assert g.gap((0, 0, 10, 10), (15, 0, 20, 10)) == 5
    assert g.gap((0, 0, 1, 1), (4, 5, 6, 6)) == pytest.approx(5)


def test_relative_gap_is_in_person_heights():
    person = (0, 0, 10, 100)
    assert g.relative_gap(person, (150, 0, 160, 10)) == pytest.approx(1.4)
    assert g.relative_gap((0, 0, 10, 0), (20, 0, 30, 10)) == math.inf


def test_is_below_load():
    load = (40, 0, 60, 20)
    assert g.is_below((45, 50, 55, 90), load)
    assert not g.is_below((100, 50, 110, 90), load)
    assert not g.is_below((62, 50, 66, 90), load)
    assert g.is_below((62, 50, 66, 90), load, side_margin=0.25)
