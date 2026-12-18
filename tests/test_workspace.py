import numpy as np
import pytest

from r2st.types import AxisAlignedBox, VerticalCylinder, Workspace

BOX = {"type": "box", "min_x_m": 0, "max_x_m": 1, "min_y_m": 0, "max_y_m": 1, "min_z_m": 0, "max_z_m": 1}
CYLINDER = {"type": "vertical_cylinder", "x_m": 1, "y_m": 1, "radius_m": 0.2, "min_z_m": -1, "max_z_m": 2}


def test_workspace_additive_and_subtractive():
    ws = Workspace.from_dict({"additive": [BOX, {**BOX, "min_x_m": 2, "max_x_m": 3}], "subtractive": [CYLINDER]})
    assert isinstance(ws.additive[0], AxisAlignedBox) and isinstance(ws.subtractive[0], VerticalCylinder)
    points = np.array(
        [
            [0.5, 0.5, 0.5],  # in the first box
            [2.5, 0.5, 0.5],  # in the second box
            [1.5, 0.5, 0.5],  # between the boxes
            [0.95, 0.95, 0.5],  # in the first box, inside the subtracted cylinder
            [0.5, 0.5, 1.5],  # above the boxes
        ]
    )
    assert ws.contains(points).tolist() == [True, True, False, False, False]


def test_workspace_rejects_bad_input():
    with pytest.raises(AssertionError):
        Workspace.from_dict({"additive": [BOX]})
    with pytest.raises(AssertionError):
        Workspace.from_dict({"additive": [{**BOX, "type": "sphere"}], "subtractive": []})
    with pytest.raises(AssertionError):
        Workspace.from_dict({"additive": [], "subtractive": []})
