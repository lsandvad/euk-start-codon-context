from numpy import log as ln
from scipy.stats import gmean
from scipy.spatial import distance
import pandas as pd


def perform_clr_transformation(species_list,
                               freq_matrices_corrected_dir,
                               freq_matrices_uncorrected_dir,
                               positions_upstream=10,
                               positions_downstream=13,
                               frequencies_corrected=True):
    """
    Perform CLR transformation at every position for each species.

    Args:
        species_list (list): Species names.
        freq_matrices_corrected_dir (Path): Directory with background-corrected frequency matrices.
        freq_matrices_uncorrected_dir (Path): Directory with uncorrected frequency matrices.
        positions_upstream (int): Positions upstream of ATG to include.
        positions_downstream (int): Positions downstream of ATG (including ATG) to include.
        frequencies_corrected (bool): Whether to use corrected frequencies.

    Returns:
        dict: species -> {position -> list of 4 CLR-transformed values}
    """
    clr_dict = {}

    for species in species_list:
        if frequencies_corrected:
            frequency_matrix = pd.read_csv(freq_matrices_corrected_dir / f"{species}_freq_matrix.csv")
        else:
            frequency_matrix = pd.read_csv(freq_matrices_uncorrected_dir / f"{species}_freq_matrix.csv")

        frequency_matrix = frequency_matrix.set_index(frequency_matrix.columns[0])
        positions_no = len(frequency_matrix.columns)

        clr_dict[species] = {}

        atg_start_pos = None
        for pos in range(positions_no):
            if list(frequency_matrix[str(pos)]) == [1.0, 0.0, 0.0, 0.0]:
                atg_start_pos = pos
                break

        if atg_start_pos is None:
            print(f"Warning: No ATG pattern found in {species}")
            continue

        for position in range(atg_start_pos - positions_upstream, atg_start_pos + positions_downstream):
            freqs_position = list(frequency_matrix[str(position)])
            geometric_mean_position = gmean(freqs_position)

            if any(f == 1.0 for f in freqs_position):
                clr_dict[species][position] = [0, 0, 0, 0]
            else:
                clr_dict[species][position] = [
                    ln(f / geometric_mean_position) for f in freqs_position
                ]

            assert int(sum(clr_dict[species][position])) == 0
            assert len(clr_dict[species][position]) == 4

    return clr_dict
