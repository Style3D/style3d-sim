"""Impact regressions for the example configurations, independent of remote assets."""

from types import SimpleNamespace

import numpy as np
import pytest

newton = pytest.importorskip("newton")
wp = pytest.importorskip("warp")

from examples.example_basic_urdf import Example as Quadruped  # noqa: E402
from examples.example_robot_cloth_trampoline import Example as Trampoline  # noqa: E402


@pytest.mark.skipif(not wp.is_cuda_available(), reason="The example captures a CUDA graph")
@pytest.mark.parametrize("solver", [None, "xpbd", "vbd"], ids=["synreal", "xpbd", "vbd"])
def test_replicated_quadrupeds_settle_after_impact(monkeypatch, solver):
    # The example selects the coordinate layout globally. Restore the caller's setting afterwards.
    monkeypatch.setattr(newton, "use_coord_layout_targets", True)
    options = [] if solver is None else ["--solver", solver]
    args = Quadruped.create_parser().parse_args(["--world-count", "4", "--viewer", "null", "--test", *options])
    viewer = newton.viewer.ViewerNull(num_frames=100)
    try:
        with wp.ScopedDevice("cuda:0"):
            example = Quadruped(viewer, args)
            for _ in range(100):
                example.step()
                # The old setup landed normally before launching back above the initial height.
                roots = example.state_0.body_q.numpy().reshape(args.world_count, -1, 7)[:, 0]
                assert np.all((roots[:, 2] > 0.4) & (roots[:, 2] < 0.71))
            example.test_final()
    finally:
        viewer.close()


@pytest.fixture
def trampoline():
    # Exercise the example's contact diagnostic without a USD download. Vertex 0 belongs
    # to the mat, vertex 1 is an affine proxy and only shapes 2 and 3 are soles.
    scene = Trampoline.__new__(Trampoline)
    scene.sim_time = 1.0
    scene.sim_dt = 1.0 / 240
    scene.trampoline = scene.rim = slice(0, 1)
    scene.pelvis = 0
    scene.sole_shapes = [2, 3]
    scene._lowest_contact_height = np.inf
    scene._rebounded = False
    with wp.ScopedDevice("cpu"):
        scene.state_0 = SimpleNamespace(
            body_q=wp.array([[0, 0, 1.75, 0, 0, 0, 1]], dtype=wp.transform),
            body_qd=wp.zeros(1, dtype=wp.spatial_vector),
            particle_q=wp.array([[0, 0, 1], [0, 0, -1]], dtype=wp.vec3),
            particle_qd=wp.zeros(2, dtype=wp.vec3),
        )
        scene.model = SimpleNamespace(particle_q=wp.clone(scene.state_0.particle_q))
        scene.contacts = SimpleNamespace(
            soft_contact_count=wp.array([2], dtype=wp.int32),
            soft_contact_max=2,
            soft_contact_particle=wp.array([1, 0], dtype=wp.int32),
            soft_contact_shape=wp.array([2, 1], dtype=wp.int32),
        )
    return scene


def test_trampoline_rejects_finite_angular_blowup(trampoline):
    trampoline.state_0.body_qd.numpy()[0, 4] = 490.0
    with pytest.raises(AssertionError, match="angular step"):
        trampoline.test_post_step()


def test_trampoline_requires_sole_contact_with_cloth_then_lift_off(trampoline):
    pose = trampoline.state_0.body_q.numpy()[0]
    trampoline.test_post_step()
    pose[2] += 0.1
    trampoline.test_post_step()
    with pytest.raises(AssertionError, match="rebound"):
        trampoline.test_final()

    trampoline.contacts.soft_contact_shape.numpy()[1] = 3
    trampoline.test_post_step()
    pose[2] += 0.1
    trampoline.test_post_step()
    with pytest.raises(AssertionError, match="rebound"):
        trampoline.test_final()

    trampoline.contacts.soft_contact_count.numpy()[0] = 0
    trampoline.test_post_step()
    trampoline.test_final()
