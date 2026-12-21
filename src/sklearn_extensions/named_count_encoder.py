"""Count encoder that keeps column names, so explanations can name the original column."""
import numpy as np
from category_encoders import CountEncoder


class NamedCountEncoder(CountEncoder):
    """
    CountEncoder that keeps the names of its input columns. After an imputer the encoder receives an array, so
    the original names its outputs '0', '1', ...: SHAP reasons and feature-selection reports could not say
    which column a feature comes from.
    """

    def get_feature_names_out(self, input_features=None):
        """Keeps the input column names, so each encoded feature can be traced back to its column."""
        if input_features is None:
            return super().get_feature_names_out()
        return np.asarray(input_features, dtype=object)
