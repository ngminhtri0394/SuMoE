"""
SuperConductor Dataset for Cross-Family Mixture of Expert Tc Prediction.

This module provides a PyTorch Geometric dataset class for loading
superconductor crystal structures with their critical temperatures
and family labels for cross-family mixture of expert learning.
"""

import numpy as np
import json
import os
import os.path as osp
import torch
import math

from io import StringIO
from pymatgen.core.structure import Structure
from features.get_radius_graph_cutoff_knn import get_radius_graph_knn
from features.atom_feat import AtomCustomJSONInitializer
from torch_geometric.data import Data, InMemoryDataset, download_url
from tqdm import tqdm 


class SC(InMemoryDataset):
    """
    SuperConductor Dataset for Cross-Family Mixture of Expert Tc Prediction.
    
    This dataset loads crystal structures from CIF files and prepares
    graph representations for the GNN model. Each sample includes:
    - Atom features (from JSON embedding)
    - Graph connectivity (radius graph with KNN)
    - Target Tc value (log-transformed)
    - Family label for cross-family mixture of expert
    
    Args:
        root: Root directory containing the dataset
        split: One of 'train', 'valid', or 'test'
        fold_data: List of CIF file paths for this split
        fold_id: Current fold identifier
        feature_type: Type of atom features ('crystalnet')
        fixed_size_split: Whether to use fixed size splits
    """

    def __init__(self, root, split, fold_data, fold_id, feature_type="crystalnet", fixed_size_split=True):
        assert feature_type in ["crystalnet"], "Please use valid features"
        assert split in ["train", "valid", "test"]
    
        self.split = split
        self.fold_data = fold_data
        self.fold_id = fold_id
        self.root = osp.abspath(root)
        self.feature_type = feature_type
        self.fixed_size_split = fixed_size_split

        super().__init__(self.root)
        self.data, self.slices = torch.load(self.processed_paths[0])

    def calc_stats(self, target):
        """Calculate mean and MAD for target values."""
        y = torch.cat([self.get(i).y for i in range(len(self))], dim=0)
        y = y[:, target]
        mean = float(torch.mean(y))
        mad = float(torch.mean(torch.abs(y - mean)))  # median absolute deviation
        return mean, mad

    def mean(self, target: int) -> float:
        """Calculate mean of target values."""
        y = torch.cat([self.get(i).y for i in range(len(self))], dim=0)
        return float(y[:, target].mean())

    def std(self, target: int) -> float:
        """Calculate standard deviation of target values."""
        y = torch.cat([self.get(i).y for i in range(len(self))], dim=0)
        return float(y[:, target].std())

    @property
    def processed_file_names(self) -> str:
        return "_".join([self.split, self.feature_type]) + '_' + str(self.fold_id) + '.pt'

    def process(self):
        """Process CIF files into graph data objects."""
        data_path = './conf'
        ari = AtomCustomJSONInitializer(f'{data_path}/atom_embedding.json')
        r_cut = 8
        max_neighbors = 32
        data_list = []
        
        # Build family label mapping from the CSV
        family_label_map = {}
        with open('datasets/SuperCon/df_all_data1202.csv', 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) >= 3:
                    fam = parts[2]
                    if fam not in family_label_map:
                        family_label_map[fam] = len(family_label_map)
        
        print(f"Found {len(family_label_map)} superconductor families for cross-family transfer")
        
        for i, cif_name in enumerate(tqdm(self.fold_data, desc=f"Processing {self.split} data")):
            file_name = cif_name.split('/')[-1]
            
            # Read Tc and family information
            target = None
            family_target = None
            with open('datasets/SuperCon/df_all_data1202.csv', 'r') as all_data:
                tc_data = all_data.readlines()
                for x in tc_data:
                    parts = x.strip().split(',')
                    if len(parts) >= 3:
                        cif_id = parts[0]
                        tc = parts[1]
                        family = parts[2]
                        if cif_id == file_name:
                            target = [math.log(float(tc))]
                            family_target = [family_label_map.get(family, 0)]
                            break
            
            if target is None:
                print(f"Warning: No Tc data found for {file_name}")
                continue
                
            y = torch.tensor(target)
            y = y.unsqueeze(0)
            family = torch.tensor(family_target)
         
            # Load and process crystal structure
            crystal = Structure.from_file(cif_name)
            crystal = crystal.get_reduced_structure()
            crystal = crystal.get_primitive_structure()

            num_nodes = len(crystal.sites)

            # Compute atom features with occupancy weighting
            atom_features = []
            occu_crystal = []
            for j in range(len(crystal.sites)):
                emb = 0
                total = 0
                for ele, occup in crystal[j].species.items():
                    num = ele.number
                    feature = np.vstack(ari.get_atom_features(num))
                    emb += feature * occup
                    total += occup
                atom_features.append(emb)
                occu_crystal.append(total)

            x = torch.tensor(atom_features).reshape((int(num_nodes), -1))
            
            # Build graph connectivity
            edge_src, edge_dst, edge_vec, distances = get_radius_graph_knn(crystal, r_cut, max_neighbors)
            
            # Compute edge occupancies
            edge_occu = []
            for src, dst in zip(edge_src, edge_dst):
                occu = occu_crystal[src] * occu_crystal[dst]
                edge_occu.append(occu)
            
            distances = np.array(distances)
            name = file_name

            # Build graph data object
            edge_num = len(edge_src)
            edge_num = torch.tensor(edge_num, dtype=torch.long)
            edge_src = torch.tensor(edge_src, dtype=torch.long)
            edge_dst = torch.tensor(edge_dst, dtype=torch.long)
            edge_occu = torch.tensor(edge_occu, dtype=torch.float)
            
            edge_vec = torch.tensor(edge_vec.astype(float), dtype=torch.float)
            edge_attr = torch.tensor(distances, dtype=torch.float)
            
            data = Data(
                x=x,
                edge_occu=edge_occu,
                edge_src=edge_src, 
                edge_dst=edge_dst, 
                edge_attr=edge_attr,
                y=y, 
                name=name, 
                index=i,
                edge_vec=edge_vec, 
                edge_num=edge_num, 
                family=family
            )
            data_list.append(data)

        torch.save(self.collate(data_list), self.processed_paths[0])
        print(f"Processed {len(data_list)} samples for {self.split} set")


def get_family_distribution(dataset):
    """
    Analyze the family distribution in a dataset.
    
    Args:
        dataset: SC dataset instance
        
    Returns:
        dict: Family index to count mapping
    """
    from collections import Counter
    
    families = []
    for i in range(len(dataset)):
        data = dataset.get(i)
        if hasattr(data, 'family'):
            families.append(int(data.family[0]))
    
    return dict(Counter(families))


def get_tc_statistics_by_family(dataset, target=0):
    """
    Compute Tc statistics per family.
    
    Args:
        dataset: SC dataset instance
        target: Target column index
        
    Returns:
        dict: Family index to (mean, std, count) mapping
    """
    from collections import defaultdict
    import math
    
    family_tc = defaultdict(list)
    
    for i in range(len(dataset)):
        data = dataset.get(i)
        tc = math.exp(float(data.y[0, target]))  # Convert from log scale
        family = int(data.family[0]) if hasattr(data, 'family') else 0
        family_tc[family].append(tc)
    
    stats = {}
    for family, tcs in family_tc.items():
        tcs = np.array(tcs)
        stats[family] = {
            'mean': float(np.mean(tcs)),
            'std': float(np.std(tcs)),
            'min': float(np.min(tcs)),
            'max': float(np.max(tcs)),
            'count': len(tcs)
        }
    
    return stats
