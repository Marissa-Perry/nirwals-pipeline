# __init__.py
name = "ifu"
# Specific imports to expose only needed methods publically:
from .saltifu import find_fibres
from .saltifu import set_fibre_traces
from .saltifu import trace_fibres
from .saltifu import realign_fibre_identities
from .saltifu import extract_fibres
from .saltifu import get_plot_dir
from .saltifu import plot_flat_fielding
from .saltifu import set_fibre
from .saltifu import set_fibre_array