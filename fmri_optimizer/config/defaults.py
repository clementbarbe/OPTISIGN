"""Default configuration values."""

DEFAULT_CONFIG = {
    "scanner": {
        "field_strength": 3.0,
        "tr": 2.0,
        "n_volumes": 300,
        "oversampling": 0.1,
    },
    "hrf": {
        "model": "canonical",
        "t_window": 32.0,
        "prestim": 2.0,
        "include_temporal_derivative": False,
        "include_dispersion_derivative": False,
    },
    "optimization": {
        "strategy": "random",
        "n_iterations": 10000,
        "population_size": 60,
        "n_keep": 5,
        "weights": {"detection": 0.5, "estimation": 0.5},
        "seed": None,
    },
    "visualization": {
        "dpi": 150,
        "figure_format": "png",
        "colormap": "Set2",
    },
    "polyfit_order": 2,
}