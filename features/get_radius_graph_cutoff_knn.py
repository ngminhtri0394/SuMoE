"""
Graph construction for Cross-Family Mixture of Expert Tc Prediction.

Defines the periodic graph within a cutoff radius using k-nearest neighbors.
"""

import numpy as np
import torch
from pymatgen.analysis.local_env import CrystalNN, MinimumDistanceNN


def get_radius_graph_knn(structure, cutoff, max_neighbors):
    """
    Construct a radius graph with k-nearest neighbors for a crystal structure.
    
    This function builds a graph representation of a crystal structure where:
    - Nodes represent atoms
    - Edges connect atoms within a cutoff radius
    - Maximum neighbors limits the graph density
    
    Args:
        structure: pymatgen Structure object
        cutoff: Maximum distance for edge connections (Angstroms)
        max_neighbors: Maximum number of neighbors per atom
        
    Returns:
        edge_src: Source node indices for edges
        edge_dest: Destination node indices for edges  
        edge_vec: Edge vectors (direction from dest to src)
        distances: Edge distances
    """
    MNN = MinimumDistanceNN(cutoff=cutoff, get_all_sites=True)
    edge_src, edge_dest, edge_vec, distance = [], [], [], []
    
    for i in range(len(structure.sites)):
        start = i
        center_site = np.array(structure[i].coords)
        mdnn = MNN.get_nn_info(structure, i)
        
        # Get maximum atomic radius for center atom
        atom_radius_i = []
        for elem_i, occu_i in structure[i].species.items():
            atom_radius_i.append(elem_i.atomic_radius)
        center_max_radius = max(atom_radius_i) if atom_radius_i else 0
        
        for atom in mdnn:
            end = atom['site_index']
            end_coords = np.array(atom['site'].coords, dtype=object)
            
            # Get maximum atomic radius for neighbor atom
            atom_radius_j = []
            for elem_j, occu_j in atom['site'].species.items():
                atom_radius_j.append(elem_j.atomic_radius)
            neigh_max_radius = max(atom_radius_j) if atom_radius_j else 0
            
            try:
                radius = center_max_radius + neigh_max_radius
            except:
                radius = 0
                
            # Skip if distance is less than sum of atomic radii (overlapping)
            if np.array(atom['site'], dtype=object)[1] < radius:
                continue
                
            edge_src.append(start)
            edge_dest.append(end)
            edge_vec_t = np.array(center_site) - np.array(end_coords)
            edge_vec.append(edge_vec_t)
            distance.append(np.array(atom['site'], dtype=object)[1])
    
    edge_src = np.array(edge_src)
    edge_dest = np.array(edge_dest)
    edge_vec = np.array(edge_vec)
    edge_distances = np.array(distance)
    
    # Apply KNN filtering
    max_neigh_index = np.array([])
    for i in range(len(structure.sites)):
        idx_i = (edge_src == i).nonzero()[0]
        distance_sorted = np.sort(edge_distances[idx_i])
        
        if len(distance_sorted) != 0:
            try:
                max_dist = distance_sorted[max_neighbors - 1]
            except:
                max_dist = distance_sorted[-1]
                
            max_dist_index = np.where(edge_distances[idx_i] <= max_dist + 0.001)
            max_dist_index = np.array(max_dist_index).flatten()

            max_neigh_index_t = [idx_i[j] for j in max_dist_index]
            max_neigh_index_t = np.array(max_neigh_index_t)
            max_neigh_index = np.append(max_neigh_index, max_neigh_index_t)

    max_neigh_index = max_neigh_index.flatten().astype(int)
    max_neigh_index = [max_neigh_index[i] for i in range(len(max_neigh_index))]

    edge_src = edge_src[max_neigh_index]
    edge_dest = edge_dest[max_neigh_index]
    edge_vec = edge_vec[max_neigh_index]
    distances = edge_distances[max_neigh_index]
    
    return edge_src, edge_dest, edge_vec, distances
