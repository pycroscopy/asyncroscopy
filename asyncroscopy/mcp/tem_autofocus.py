"""TEM autofocus by eucentric focus and stage Z search.

Set the objective to eucentric focus, then move stage Z up and down to find the
height where the image contrast is lowest (thin specimen at Gaussian focus).
"""
import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "tem_autofocus", "task": "tem_autofocus", "instrument": "TEM",
         "description": "Eucentric focus, then focus with stage Z by the image-contrast minimum.",
         "parameters": {"span_um": 4.0, "steps": 9, "rounds": 3}}


def _contrast(m):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.2).data.astype(float)
    im = im[64:-64, 64:-64]
    return im.std() / max(im.mean(), 1e-9)


def _move_z(m, z):
    m.specimen.stage.absolute_move(StagePosition(z=float(z)))


def run(m, span_um=4.0, steps=9, rounds=3):
    m.optics.focusing.tem.defocus = 0.0
    centre, span = m.specimen.stage.position.z, span_um * 1e-6
    for _ in range(rounds):
        zs = centre + np.linspace(-span / 2, span / 2, steps)
        cs = []
        for z in zs:
            _move_z(m, z)
            cs.append(_contrast(m))
        i = int(np.argmin(cs))
        centre = float(zs[i])
        if 0 < i < steps - 1:
            y0, y1, y2 = cs[i - 1], cs[i], cs[i + 1]
            den = y0 - 2 * y1 + y2
            if den > 0:
                centre += 0.5 * (y0 - y2) / den * (zs[1] - zs[0])
        span /= 4
    _move_z(m, centre)
    return {"z_m": centre}
