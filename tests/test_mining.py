import random

import numpy as np
import pytest

from sitecv.mining import (Evidence, MiningLimiter, band, disagreement_reasons, fuse, group_near_duplicates,
                           hamming, mismatch_ratio, needs_video_check, phash)


def scene(kind):
    y, x = np.mgrid[0:120, 0:160].astype(float)
    if kind == "a":
        img = x * 1.5
        img[20:60, 20:70] = 250
    else:
        img = y * 2.0
        img[(x - 110) ** 2 + (y - 80) ** 2 < 400] = 10
    return img


def test_fuse_leaves_out_missing_sources():
    assert fuse(Evidence(0.8, 0.6, None, 0.5)) == pytest.approx(0.55 / 0.8)
    assert fuse(Evidence(0.8, 0.6, 0.9, 0.5)) == pytest.approx(0.73)


@pytest.mark.parametrize("score,expected", [(0.75, "stable"), (0.9, "stable"), (0.6, "uncertain"),
                                            (0.45, "uncertain"), (0.44, "low")])
def test_band(score, expected):
    assert band(score) == expected


def test_only_uncertain_windows_pay_for_the_video_model():
    assert needs_video_check(0.5) and not needs_video_check(0.8) and not needs_video_check(0.3)


def test_easy_frame_is_not_hard():
    assert disagreement_reasons(Evidence(0.9, 0.9, 0.9, 0.9)) == []


def test_models_disagree_and_possible_miss():
    reasons = disagreement_reasons(Evidence(detector=0.4, mask_quality=0.2, concept=0.9, temporal=0.2))
    assert reasons == ["models_disagree", "possible_miss", "poor_contour"]


def test_image_quality_reasons():
    dark = np.full((10, 10), 20.0)
    assert disagreement_reasons(Evidence(0.9, 0.9), gray=dark) == ["too_dark", "low_contrast"]
    bright = np.where(np.indices((10, 10)).sum(0) % 2, 255.0, 200.0)
    assert disagreement_reasons(Evidence(0.9, 0.9), gray=bright) == ["too_bright"]


def test_teacher_student_and_tiny_target():
    teacher = np.array([[0, 0, 10, 10, 0.9, 0], [20, 20, 30, 30, 0.9, 1]], dtype=float)
    reasons = disagreement_reasons(Evidence(0.9, 0.9), teacher=teacher, student=np.zeros((0, 6)),
                                   target_height_ratio=0.01)
    assert reasons == ["teacher_student_mismatch", "tiny_target"]


def test_mismatch_ratio():
    t = np.array([[0, 0, 10, 10, 0.9, 0]], dtype=float)
    assert mismatch_ratio(t, t) == 0.0
    assert mismatch_ratio(t, np.zeros((0, 6))) == 1.0
    assert mismatch_ratio(np.zeros((0, 6)), np.zeros((0, 6))) == 0.0


def test_phash_is_stable_under_noise_and_separates_scenes():
    rng = np.random.default_rng(0)
    a, b = scene("a"), scene("b")
    noisy = np.clip(a + rng.normal(0, 3, a.shape), 0, 255)
    assert hamming(phash(a), phash(a)) == 0
    assert hamming(phash(a), phash(noisy)) <= 6
    assert hamming(phash(a), phash(b)) > 12
    assert phash(np.dstack([a, a, a])) == phash(a)


def test_phash_handles_tiny_images():
    assert isinstance(phash(np.arange(100, dtype=float).reshape(10, 10)), int)


def test_limiter_drops_near_duplicates_and_enforces_segment_quota():
    rnd = random.Random(0)
    lim = MiningLimiter()
    h = rnd.getrandbits(64)
    assert lim.offer(h, "seg1", 0) == (True, "accepted")
    assert lim.offer(h ^ 0b111, "seg1", 1) == (False, "near_duplicate")
    assert [lim.offer(rnd.getrandbits(64), "seg1", 2 + i)[1] for i in range(3)] == ["accepted", "accepted",
                                                                                     "segment_quota"]


def test_limiter_hour_and_day_quotas():
    rnd = random.Random(1)
    lim = MiningLimiter(per_segment=100)
    offer = lambda t: lim.offer(rnd.getrandbits(64), "s", t)[1]  # noqa: E731
    assert [offer(i) for i in range(21)][-2:] == ["accepted", "hour_quota"]
    assert offer(3600.0) == "accepted"  # the first hour has rolled out of the window
    for hour in (2, 3):
        for i in range(20):
            offer(hour * 3600.0 + i)
    assert offer(4 * 3600.0) == "day_quota"
    assert offer(86400.0 + 30) == "accepted"


def test_group_near_duplicates_is_transitive():
    a, b, c, far = 0, 0b111111, 0b111111111111, (1 << 64) - 1
    assert group_near_duplicates([a, b, c, far]) == [[0, 1, 2], [3]]
    assert group_near_duplicates([]) == []
