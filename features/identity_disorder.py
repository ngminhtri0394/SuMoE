"""
Order/Disorder classification for crystal structures.

Identifies whether a crystal structure is ordered, site-disordered (SD),
or positionally-disordered (PD). This is important for cross-family
mixture of expert as different superconductor families may have
different disorder characteristics.
"""

import sys
sys.path.append(r"./")
import os
from pymatgen.core.structure import Structure


def identity_type(cif):
    """
    Identify the disorder type of a crystal structure.
    
    Args:
        cif: Path to CIF file
        
    Returns:
        str: One of 'order', 'sd' (site disorder), or 'pd' (positional disorder)
    """
    crystal = Structure.from_file(cif)
    crystal = crystal.get_reduced_structure()
    crystal = crystal.get_primitive_structure()
    
    site_num = []
    all_occu = []
    struc_type = "order"
    
    if not crystal.is_ordered:
        for i in range(len(crystal.sites)):
            for el, occu in crystal[i].species.items():
                all_occu.append(occu)
            site_num.append(len(crystal[i].species))

        # Site disorder: multiple elements at same site
        if max(site_num) > 1:
            struc_type = 'sd'
        # Positional disorder: partial occupancy
        else:
            struc_type = 'pd'
            
    return struc_type


def classify(dataset):
    """
    Classify a dataset of crystal structures into ordered and disordered.
    
    This is useful for analyzing cross-family transfer between ordered
    and disordered superconductor families.
    
    Args:
        dataset: List of CIF file paths
        
    Returns:
        tuple: (ordered_data, disordered_data) lists of file paths
    """
    order_data = []
    dis_data = []
    
    for cif_file in dataset:
        stu_type = identity_type(cif_file)
        if stu_type == "order":
            order_data.append(cif_file)
        elif stu_type == "sd" or stu_type == "pd":
            dis_data.append(cif_file)
            
    return order_data, dis_data


def get_disorder_statistics(dataset):
    """
    Get detailed disorder statistics for a dataset.
    
    Args:
        dataset: List of CIF file paths
        
    Returns:
        dict: Statistics including counts and percentages
    """
    order_count = 0
    sd_count = 0
    pd_count = 0
    
    for cif_file in dataset:
        stu_type = identity_type(cif_file)
        if stu_type == "order":
            order_count += 1
        elif stu_type == "sd":
            sd_count += 1
        elif stu_type == "pd":
            pd_count += 1
    
    total = len(dataset)
    return {
        'total': total,
        'ordered': order_count,
        'site_disordered': sd_count,
        'positionally_disordered': pd_count,
        'ordered_pct': 100 * order_count / total if total > 0 else 0,
        'disordered_pct': 100 * (sd_count + pd_count) / total if total > 0 else 0
    }
