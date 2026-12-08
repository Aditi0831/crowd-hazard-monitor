import numpy as np
import pytest

from crowd_hazard.config import Calibration
from crowd_hazard.physics import differential, direction_stats, homography, pressure, project, world_velocity


def test_pressure_is_density_times_vector_variance():
    v = np.array([[1., 0.], [-1., 0.], [1., 0.], [-1., 0.]])
    assert pressure(3.5, v) == pytest.approx(3.5)
    assert pressure(3.5, v[:1]) == 0
    assert pressure(1, v[:0]) == 0


def test_divergence_and_curl_on_skewed_coordinates():
    x, y = np.meshgrid(np.linspace(0, 3, 7), np.linspace(0, 2, 5))
    x = x - .3 * y
    xy = np.stack((x, y), axis=-1)
    velocity = np.stack((2 * x - 3 * y, 4 * x + 5 * y), axis=-1)
    div, curl = differential(velocity, xy)
    np.testing.assert_allclose(div, 7)
    np.testing.assert_allclose(curl, 7)


def test_entropy_and_opposition():
    v = np.column_stack([np.cos(np.arange(8) * np.pi / 4), np.sin(np.arange(8) * np.pi / 4)])
    assert direction_stats(v, .1) == pytest.approx((1., 1.))
    assert direction_stats(np.repeat(v[:1], 8, axis=0), .1) == (0., 0.)


def test_homography_ground_points_and_motion():
    image = [(0., 0.), (1., 0.), (1., 1.), (0., 1.)]
    ground = [(0., 0.), (20., 0.), (20., 10.), (0., 10.)]
    matrix = homography(Calibration(image=image, ground_m=ground))
    np.testing.assert_allclose(project(np.array(image), matrix), ground)
    np.testing.assert_allclose(world_velocity(np.array([[.5, .5]]), np.array([[.1, .2]]), matrix),
                               [[2, 2]], atol=1e-8)
    with pytest.raises(ValueError, match="invertible"):
        homography(Calibration(image=image, ground_m=[(0, 0)] * 4))
