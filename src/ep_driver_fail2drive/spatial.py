"""Small validated 3-D rigid transforms, with no simulator dependency.

Keep CARLA's complete transform, including pitch/roll, until the final planar
projection. Matrix columns are the actor axes in its CARLA world frame.
"""
from __future__ import annotations

import math
from .contracts import ContractError, finite


def vector3(value, name="vector3"):
    try:
        values = tuple(finite(x, name) for x in value)
    except TypeError as exc:
        raise ContractError(f"{name} must have three numeric components") from exc
    if len(values) != 3:
        raise ContractError(f"{name} must have three numeric components")
    return values


def rigid_matrix(matrix):
    try:
        rows = tuple(tuple(finite(x, "transform") for x in row) for row in matrix)
    except TypeError as exc:
        raise ContractError("transform must be a numeric 4x4 matrix") from exc
    if len(rows) != 4 or any(len(row) != 4 for row in rows):
        raise ContractError("transform must be a numeric 4x4 matrix")
    if any(abs(rows[3][i] - (1. if i == 3 else 0.)) > 1e-9 for i in range(4)):
        raise ContractError("transform must have homogeneous last row [0,0,0,1]")
    for i in range(3):
        for j in range(3):
            dot = sum(rows[k][i] * rows[k][j] for k in range(3))
            if abs(dot - (1. if i == j else 0.)) > 1e-6:
                raise ContractError("transform rotation must be orthonormal")
    a, b, c = (row[:3] for row in rows[:3])
    determinant = (a[0]*(b[1]*c[2]-b[2]*c[1]) - a[1]*(b[0]*c[2]-b[2]*c[0])
                   + a[2]*(b[0]*c[1]-b[1]*c[0]))
    if not math.isclose(determinant, 1., rel_tol=0, abs_tol=1e-6):
        raise ContractError("transform rotation must be proper, without reflection or scaling")
    return rows


def transform_point(matrix, xyz):
    rows = rigid_matrix(matrix)
    point = vector3(xyz, "point")
    return vector3(tuple(sum(rows[i][j] * point[j] for j in range(3)) + rows[i][3] for i in range(3)),
                   "transformed_point")


def inverse_transform_point(matrix, xyz):
    rows = rigid_matrix(matrix)
    point = vector3(xyz, "point")
    offset = tuple(point[i] - rows[i][3] for i in range(3))
    return vector3(tuple(sum(rows[j][i] * offset[j] for j in range(3)) for i in range(3)),
                   "inverse_transformed_point")
