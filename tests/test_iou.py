"""Tests for IoU computation."""

import math

import pytest

from tracker_bench.evaluation.sot_metrics import center_error, compute_iou


def test_iou_perfect_overlap():
    """Perfect overlap gives IoU = 1.0."""
    assert compute_iou([10, 20, 100, 50], [10, 20, 100, 50]) == pytest.approx(1.0)


def test_iou_no_overlap():
    """No overlap gives IoU = 0.0."""
    assert compute_iou([0, 0, 10, 10], [100, 100, 10, 10]) == pytest.approx(0.0)


def test_iou_partial_overlap():
    """Partial overlap gives correct IoU."""
    # Two boxes: [0,0,10,10] and [5,0,10,10]
    # Intersection: [5,0,5,10] = 50
    # Union: 100 + 100 - 50 = 150
    assert compute_iou([0, 0, 10, 10], [5, 0, 10, 10]) == pytest.approx(50.0 / 150.0)


def test_iou_zero_area():
    """Zero area box gives IoU = 0.0."""
    assert compute_iou([10, 10, 0, 0], [10, 10, 50, 50]) == pytest.approx(0.0)


def test_iou_contained():
    """One box contained in other."""
    # [0,0,100,100] contains [25,25,50,50]
    # Intersection = 50*50 = 2500, Union = 10000+2500-2500 = 10000
    assert compute_iou([0, 0, 100, 100], [25, 25, 50, 50]) == pytest.approx(2500 / 10000)


def test_iou_symmetric():
    """IoU is symmetric."""
    a = [10, 20, 30, 40]
    b = [15, 25, 35, 45]
    assert compute_iou(a, b) == pytest.approx(compute_iou(b, a))


def test_center_error_zero():
    """Same bbox gives zero center error."""
    assert center_error([10, 20, 100, 50], [10, 20, 100, 50]) == pytest.approx(0.0)


def test_center_error_known():
    """Known center error computation."""
    # Center of [0,0,10,10] = (5,5)
    # Center of [10,0,10,10] = (15,5)
    # Distance = 10.0
    assert center_error([0, 0, 10, 10], [10, 0, 10, 10]) == pytest.approx(10.0)


def test_center_error_diagonal():
    """Diagonal center error."""
    # Center of [0,0,10,10] = (5,5)
    # Center of [10,10,10,10] = (15,15)
    # Distance = sqrt(200) = 14.142...
    expected = math.sqrt(200)
    assert center_error([0, 0, 10, 10], [10, 10, 10, 10]) == pytest.approx(expected)
