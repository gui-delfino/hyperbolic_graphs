"""Verified point-group orbits for zero-field source averages on a vertex ball.

The fitted predictor depends on angular chord and site radius. Every verified
origin-preserving symmetry preserves both, the zero-field Hessian, and any
target set consisting of complete radial levels. Consequently, the entire
set of source-specific sufficient statistics is constant on a source orbit.
"""
from itertools import permutations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def _generators(directions):
    """Generate the full icosahedral group on the twelve center neighbors."""
    # A triangle with independent vertex vectors is a basis. Enumerating all
    # images having the same Gram matrix gives every candidate isometry.
    faces = [t for t in permutations(range(12), 3)
             if np.min(directions[list(t)] @ directions[list(t)].T) > .4]
    if len(faces) != 120:
        raise ValueError("Unexpected icosahedron around the ball center")
    basis = directions[list(faces[0])]
    neighbor_tree = cKDTree(directions)
    generators = []
    subgroup = {tuple(range(12))}
    generator_perms = []
    for triple in faces:
        transform = np.linalg.solve(basis, directions[list(triple)])
        dist, perm = neighbor_tree.query(directions @ transform)
        if dist.max() > 1e-10 or len(np.unique(perm)) != 12:
            raise ValueError("Center-neighbor isometry failed")
        key = tuple(perm)
        if key in subgroup:
            continue
        np.testing.assert_allclose(transform.T @ transform, np.eye(3), rtol=0, atol=1e-12)
        generators.append(transform)
        generator_perms.append(perm)
        frontier = list(subgroup)
        while frontier:
            q = np.asarray(frontier.pop())
            for g in generator_perms:
                image = tuple(g[q])
                if image not in subgroup:
                    subgroup.add(image)
                    frontier.append(image)
        if len(subgroup) == 120:
            break
    if len(subgroup) != 120:
        raise ValueError("Incomplete point group")
    return generators


def orbit_labels(cx):
    """Return contiguous component labels; equivalent sources share a label."""
    xyz = np.asarray(cx['X'][:, 1:])
    rho = np.arccosh(np.maximum(1., cx['X'][:, 0]))
    tree = cKDTree(xyz)
    A = cx['A'].tocsr()
    center = int(np.argmin(rho))
    adjacent = A.indices[A.indptr[center]:A.indptr[center + 1]]
    if rho[center] > 1e-10 or len(adjacent) != 12:
        raise ValueError("Expected a single interior origin with 12 neighbors")
    directions = xyz[adjacent] / np.linalg.norm(xyz[adjacent], axis=1)[:, None]
    vertex = np.arange(len(xyz))
    permutations_verified = []
    for transform in _generators(directions):
        distance, mapped = tree.query(xyz @ transform)
        if distance.max() > 1e-7 or not np.array_equal(np.sort(mapped), vertex):
            raise ValueError("A point group generator does not permute the saved coordinates")
        if (A != A[mapped][:, mapped]).nnz:
            raise ValueError("A point group generator does not preserve the saved graph")
        if not np.array_equal(np.round(rho[mapped], 7), np.round(rho, 7)):
            raise ValueError("A point group generator splits a radial level")
        permutations_verified.append(mapped)
    indices = np.concatenate(permutations_verified)
    rows = np.tile(vertex, len(permutations_verified))
    generators_graph = csr_matrix((np.ones(len(rows), np.uint8), (rows, indices)), shape=A.shape)
    _, labels = connected_components(generators_graph, directed=False)
    if np.any(120 % np.bincount(labels)):
        raise AssertionError("Orbit sizes must divide the point group order")
    return labels
