import numpy as np
from scipy.spatial import KDTree


def cosine_distances(point, other_points):
    # compute the cosine distance between the point and the other points
    V = np.dot(point, other_points.T)
    V = np.clip(V, -1, 1)
    angles = np.arccos(V)
    return angles


def spherical_interpolation(values, points, dims, k_nearest=3):
    """ interpolate values at points on a sphere  to a regular grid on the sphere
    :param values: values at the points on the sphere
    :param points: points on the sphere
    :param grid_points: grid points on the sphere
    :param k-nearest: number of nearest neighbors to consider for interpolation

    :type values: ndarray
    :type points: ndarray
    :type grid_points: int or tuple
    :type k_nearest: int

    :return: interpolated values and the grid points as 2D arrays (R. Theta, Phi), radial signal, elevaiton adn azimuthal angles
    :rtype: ndarray
    """
    # get the dimesnions
    nx, ny = dims if isinstance(dims, tuple) else (dims, dims)

    # create grid
    theta, phi = np.linspace(0, np.pi, nx), np.linspace(0, 2 * np.pi, ny)
    Theta, Phi = np.meshgrid(theta, phi)
    # grid point are caterisan
    grid_points = [np.sin(Theta) * np.cos(Phi), np.sin(Theta) * np.sin(Phi), np.cos(Theta)]
    grid_points = np.stack(grid_points, axis=-1)

    # build tree
    tree = KDTree(points)

    # interpolation is done point by point searching for the k-nearest neighbors and then interpolating using SLERP
    interpolated_values = np.zeros((nx, ny))
    for i in range(nx):
        for j in range(ny):
            # get the point from the gdfir
            point = grid_points[i, j]
            point = point / np.linalg.norm(point)  # enrure in the sphere
            # get the k-nearest neighbors
            dist, idx = tree.query(point, k=k_nearest)
            # check if the point is in the grid
            if dist[0] < 1e-6:
                interpolated_values[i, j] = values[idx[0]]
                continue
            # interpolate
            # dist = cosine_distances(point, points[idx])
            # w = np.sin(dist)
            # w = w / np.sum(w)
            # dist
            w = 1.0 / np.maximum(dist, 1e-6)
            w = w / np.sum(w)
            interpolated_values[i, j] = np.sum(w * values[idx])

    return interpolated_values, Theta, Phi
