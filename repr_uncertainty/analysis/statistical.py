import numpy as np
from sklearn.model_selection import KFold
import statsmodels.api as sm
from scipy import stats
from scipy.stats import pearsonr, norm
from typing import Dict, List, Tuple, Optional
from ..config import AnalysisConfig, _data_dir
import pickle
from tqdm import tqdm

class StatisticalAnalyzer:
    """Class to handle statistical analysis of trajectory data."""
    
    def __init__(self, config: AnalysisConfig):
        self.data_path = config.data_path or _data_dir()
        self.config = config
    
    def get_num_layers(self, model_name: str) -> int:
        # Check which measure has layers (predictor or response)
        predictor_data = self.load_data(model_name, self.config.data_name, self.config.predictor_measure)
        response_data = self.load_data(model_name, self.config.data_name, self.config.response_measure)
        
        # Use predictor data if it has layers, otherwise use response data
        if isinstance(predictor_data[0], (list, np.ndarray)) and len(predictor_data[0]) > 0 and isinstance(predictor_data[0][0], (list, np.ndarray)):
            num_layers = len(predictor_data[0])
        else:
            num_layers = 1
        return num_layers
    
    def load_data(self, model_name: str, data_name: str, measure: str) -> List[np.ndarray]:
        """Load and process data for a specific model and measure.
        
        Args:
            model_name: Name of the model
            data_name: Name of the dataset
            measure: Type of measurement to load
            
        Returns:
            List of processed numpy arrays
        """
        # Map measure names to file names
        if measure in ["post_entropies", "pre_entropies", "entropy_sum", "entropy_reduction"]:
            measure_name = "entropies"
        elif measure in ["curvature_difference"]:
            measure_name = "curvatures"
        elif measure.startswith("subspace_curvatures_"):
            measure_name = measure
        else:
            measure_name = measure
        
        # Load raw data
        path = f"{self.data_path}/{data_name}/{model_name}_{measure_name}.pkl"
        with open(path, "rb") as f:
            data = pickle.load(f)
            
        # Process data based on measure type
        if measure == "curvatures":
            data = [np.array(sample) for sample in data]

        elif measure == "curvature_difference":
            data = [np.array(sample)[:, 1:] - np.array(sample)[:, :-1] for sample in data]
            data = [
                np.insert(sample, 0, 0, axis=1)  # insert a zero-column at col‐index 0
                for sample in data
            ]
            
        elif measure.startswith("subspace_curvatures_"):
            data = [np.array(sample) for sample in data]

        elif measure == "distances":
            data = [np.array(sample)[:, :-1] for sample in data]
            
        elif measure == "means" or measure == "magnitudes":
            data = [np.array(mean)[:, 1:-1] for mean in data]
            
        elif measure == "entropies" or measure == "marginal_probs" or measure == "token_entropies":
            data = [np.array(sample)[1:-1] for sample in data]
        
        elif measure == "bigram_probs":
            data = [np.array(sample)[:-1] for sample in data]
            
        elif measure == "pre_entropy":
            data = [np.array(sample)[:-2] for sample in data]
            
        elif measure == "post_entropy":
            data = [np.array(sample)[2:] for sample in data]
            
        elif measure == "entropy_reduction":
            data = [
                (np.array(sample)[:-1] - np.array(sample)[1:])[:-1]
                for sample in data
            ]
    
        elif measure == "entropy_sum":
            data = [
                (np.array(sample)[:-1] + np.array(sample)[1:])[:-1]
                for sample in data
            ]
        
        elif "shuffled" in measure or "continuation_entropy" in measure:
            data = data
            
        return data
    
    def cross_val(self, parameters, response_values):
        n_folds = 10
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

        r_folds = []
        coefs_folds = []
        pvalues_folds = []

        y = np.asarray(response_values, float)
        X = np.asarray(parameters, float)

        # Filter out samples with NaN/Inf in either y or X
        y_finite = np.isfinite(y)
        if X.ndim == 1:
            X_finite = np.isfinite(X)
        else:
            X_finite = np.isfinite(X).all(axis=1)
        finite_mask = y_finite & X_finite
        n_dropped = (~finite_mask).sum()
        if n_dropped > 0:
            n_y_bad = (~y_finite).sum()
            n_X_bad = (~X_finite).sum()
            print(f"  [cross_val] Dropped {n_dropped}/{len(y)} non-finite samples "
                  f"({n_dropped/len(y)*100:.1f}%) — "
                  f"y has {n_y_bad} bad, X has {n_X_bad} bad")
        y = y[finite_mask]
        X = X[finite_mask]

        if len(y) < n_folds:
            print(f"  [cross_val] Only {len(y)} samples remaining after filtering — "
                  f"need at least {n_folds} for {n_folds}-fold CV. Returning NaN.")
            return {
                "r": float('nan'), "r_ci": (float('nan'), float('nan')),
                "conf_int": float('nan'), "se_z": float('nan'),
                "std_z": float('nan'), "coefs": np.array([]),
                "r_pooled": float('nan'), "r_folds": np.array([]),
            }, np.array([])

        # For pooled CV metric over all held-out predictions
        yhat_all = np.empty_like(y, dtype=float)

        for train_idx, test_idx in kf.split(y):
            y_train, y_test = y[train_idx], y[test_idx]
            X_train, X_test = X[train_idx], X[test_idx]

            # Optional NaN handling on train:
            # mask = (~np.isnan(y_train)) & (~np.isnan(X_train).any(axis=1))
            # y_train, X_train = y_train[mask], X_train[mask]

            X_train = sm.add_constant(X_train, has_constant='add')
            X_test  = sm.add_constant(X_test,  has_constant='add')

            model = sm.OLS(y_train, X_train).fit()
            y_pred = model.predict(X_test)

            # store pooled predictions
            yhat_all[test_idx] = y_pred

            corr = pearsonr(y_test, y_pred)[0]
            r_folds.append(corr)
            coefs_folds.append(model.params)
            pvalues_folds.append(model.pvalues)

        # Final model on all data for descriptive coefficients (not CV)
        full_model = sm.OLS(y, sm.add_constant(X, has_constant='add')).fit()
        coefs = full_model.params

        # ---------- Fisher-z pooling over folds ----------
        r_folds = np.asarray(r_folds, float)
        # clip to avoid infinities at ±1
        z_folds = np.arctanh(np.clip(r_folds, -0.999999, 0.999999))

        mean_z = z_folds.mean()
        sd_z   = z_folds.std(ddof=1)
        se_z   = sd_z / np.sqrt(n_folds)
        t_crit = stats.t.ppf(0.975, df=n_folds-1)  # 95% CI

        lo_z, hi_z = mean_z - t_crit*se_z, mean_z + t_crit*se_z
        mean_r = np.tanh(mean_z)
        ci_r   = (np.tanh(lo_z), np.tanh(hi_z))

        # Also provide the old-style half-width if you were using it downstream
        conf_int_halfwidth_r = (ci_r[1] - ci_r[0]) / 2.0

        # ---------- Pooled CV correlation over all held-out items ----------
        r_pooled = pearsonr(y, yhat_all)[0]

        return {
            "r": float(mean_r),                 # Fisher-z pooled mean r
            "r_ci": (float(ci_r[0]), float(ci_r[1])),
            "conf_int": float(conf_int_halfwidth_r),  # half-width on r scale (for backward compatibility)
            "se_z": float(se_z),               # SE in z-space (reporting for transparency)
            "std_z": float(sd_z),              # SD of fold z's
            "coefs": coefs,                    # in-sample descriptive coefficients
            "r_pooled": float(r_pooled),       # single CV r over all held-out predictions
            "r_folds": r_folds,                # raw per-fold r's (useful for plotting)
        }, r_folds

    # def cross_val(self, parameters, response_values):
    #     n_folds = 10
    #     kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

    #     # Initialize arrays to store results from each fold
    #     r_folds = []
    #     coefs_folds = []
    #     pvalues_folds = []

    #     for train_idx, test_idx in kf.split(response_values):
    #         y_train, y_test = response_values[train_idx], response_values[test_idx]

    #         X_train = sm.add_constant(parameters[train_idx])
    #         X_test = sm.add_constant(parameters[test_idx])

    #         #remove any nan values in any of the arrays from the other arrays
    #         # mask = ~np.isnan(y_train)
    #         # mask &= ~np.isnan(X_train[:, 1:]).any(axis=1)
    #         # y_train = y_train[mask]
    #         # X_train = X_train[mask, :]

    #         model = sm.OLS(y_train, X_train).fit()
    #         y_pred = model.predict(X_test)

    #         corr, _ = pearsonr(y_test, y_pred)
    #         r_folds.append(corr)
    #         coefs_folds.append(model.params)
    #         pvalues_folds.append(model.pvalues)
        
    #     #full model to get coefficients
    #     model = sm.OLS(response_values, sm.add_constant(parameters)).fit()
    #     coefs = model.params

    #     # Calculate mean R² values
    #     mean_r = np.mean(r_folds)
        
    #     # Calculate standard error of the mean for cross-validation results
    #     std = np.std(r_folds, ddof=1)
    #     se = std / np.sqrt(n_folds)
        
    #     # Calculate 95% confidence intervals using t-distribution
    #     # (appropriate for small sample sizes like n_folds)
    #     t_critical = stats.t.ppf(0.975, n_folds-1)  # 95% CI, two-tailed
        
    #     ci = t_critical * se

    #     return {
    #         "r": mean_r,
    #         "conf_int": ci,
    #         "se": se,
    #         "std": std,
    #         "coefs": coefs,
    #     }, r_folds

    def fisher_z_ci(self, r, n, alpha=0.05):
        """
        Compute the Fisher z-transform confidence interval for a Pearson correlation.

        Parameters:
        - r: float
            Pearson correlation coefficient.
        - n: int
            Sample size (number of paired observations).
        - alpha: float
            Significance level (default=0.05 for 95% CI).

        Returns:
        - (lower, upper): tuple of floats
            The lower and upper bounds of the confidence interval for r.
        """
        # Fisher's z-transform
        z = np.arctanh(r)
        # Standard error on z
        se_z = 1 / np.sqrt(n - 3)
        # Critical value from the normal distribution
        z_crit = norm.ppf(1 - alpha / 2)
        # Confidence interval in z-space
        lo_z, hi_z = z - z_crit * se_z, z + z_crit * se_z
        # Back-transform to r-space
        lo_r, hi_r = np.tanh(lo_z), np.tanh(hi_z)
        oneside_ci = (hi_z - lo_z) / 2
        return oneside_ci
    
    def partial_correlation(self, x, y, controls):
        """
        Compute the partial correlation between x and y, controlling for controls.

        Parameters:
        - x: 1D numpy array of shape (n_samples,)
        - y: 1D numpy array of shape (n_samples,)
        - controls: array-like
            Either a 2D numpy array of shape (n_samples, n_controls),
            or a list/tuple of 1D numpy arrays each of length n_samples.

        Returns:
        - corr: float
            The partial correlation between x and y given controls.
        - p_value: float
            Two-tailed p-value for testing non-correlation.
        """
        # Ensure inputs are float64 for linear algebra compatibility
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        C = controls
        
        #remove any nan values in any of the arrays from the other arrays
        # Create a mask for all non-NaN values across all arrays
        mask = ~np.isnan(x)
        mask &= ~np.isnan(y)
        
        # For the control variables, check each column
        if C.ndim > 1:
            for i in range(C.shape[1]):
                mask &= ~np.isnan(C[:, i])
        else:
            mask &= ~np.isnan(C)
        
        # Apply the mask to all arrays
        x = x[mask]
        y = y[mask]
        C = C[mask] if C.ndim == 1 else C[mask, :]

        #scale data
        x = (x - np.mean(x)) / np.std(x)
        y = (y - np.mean(y)) / np.std(y)
        C = (C - np.mean(C, axis=0)) / np.std(C, axis=0)

        n = x.shape[0]
        # Add intercept
        X = np.column_stack([np.ones(n), C])

        condition_number = np.linalg.cond(X)
        if condition_number > 1e10:  # High condition number indicates ill-conditioning
            print("Warning: Matrix is ill-conditioned")

        # Regress x on controls
        beta_x, *_ = np.linalg.lstsq(X, x, rcond=1e-10)
        resid_x = x - X.dot(beta_x)

        # Regress y on controls
        beta_y, *_ = np.linalg.lstsq(X, y, rcond=1e-10)
        resid_y = y - X.dot(beta_y)

        # Correlate residuals
        corr, p_value = pearsonr(resid_x, resid_y)
        ci = self.fisher_z_ci(corr, n)

        return corr, p_value, ci

    def collect_data_helper(self, layer_idx, data, start_offset, end_offset=None, aggregate=False):
        buffer = self.config.buffer

        values = []

        for sample_idx in range(len(data)):
            # Check if trajectory_data[sample_idx] is a nested structure (list/array of lists/arrays)
            if isinstance(data[sample_idx], (list, np.ndarray)) and len(data[sample_idx]) > 0 and isinstance(data[sample_idx][0], (list, np.ndarray)):
                sample = data[sample_idx][layer_idx]
            else:
                sample = data[sample_idx]
            
            for token_idx in range(buffer, len(sample)):
                # Check bounds to avoid negative indices
                if end_offset is not None:
                    start_idx = token_idx - start_offset
                    end_idx = token_idx - end_offset + 1
                    # Skip if indices are out of bounds or invalid
                    if start_idx < 0 or end_idx <= start_idx or end_idx > len(sample):
                        continue
                    if aggregate:
                        slice_data = sample[start_idx:end_idx]
                        if len(slice_data) > 0:
                            values.append(np.mean(slice_data))
                    else:
                        values.append(sample[start_idx:end_idx])
                else:
                    idx = token_idx - start_offset
                    # Skip if index is out of bounds
                    if idx < 0 or idx >= len(sample):
                        continue
                    values.append(sample[idx])
                            
        return np.array(values)
    
    def collect_single_token_data(self, layer_idx, data, start_offset, end_offset=None):
        
        if isinstance(data[0], int) or isinstance(data[0], float):
            return np.array(data)
        
        values = []
        for sample_idx in range(len(data)):
            # Check if trajectory_data[sample_idx] is a nested structure (list/array of lists/arrays)
            if isinstance(data[sample_idx], (list, np.ndarray)) and len(data[sample_idx]) > 0 and isinstance(data[sample_idx][0], (list, np.ndarray)):
                sample = data[sample_idx][layer_idx]
            else:
                sample = data[sample_idx]
            
            if len(sample) < self.config.buffer:
                continue
            
            if end_offset is not None:
                values.append(np.mean(sample[self.config.target_token-start_offset:self.config.target_token-end_offset+1]))
            else:
                values.append(sample[self.config.target_token-start_offset])
                            
        return np.array(values)
    

    def collect_data(self, model_name, layer_idx, predictor_offsets, response_offsets, aggregate=False):
        if self.config.target_token is not None:
            self.collect_data_helper = self.collect_single_token_data

        predictor_data = self.load_data(model_name, self.config.data_name, self.config.predictor_measure)
        response_data = self.load_data(model_name, self.config.data_name, self.config.response_measure)
        
        pd = []
        rd = []
        for i in range(len(response_data)):
            # Skip empty samples
            if len(predictor_data[i]) == 0 or len(response_data[i]) == 0:
                continue
            
            if not isinstance(predictor_data[i][0], (list, np.ndarray)):
                length = len(predictor_data[i])
            else:
                length = len(predictor_data[i][0])
            if len(response_data[i]) == length:
                pd.append(predictor_data[i])
                rd.append(response_data[i])
        predictor_data = pd
        response_data = rd
        
        # Check if we have any data after filtering
        if len(predictor_data) == 0 or len(response_data) == 0:
            # Return empty arrays with appropriate shape
            return np.array([]), np.array([]), None

        main_predictor_values = self.collect_data_helper(layer_idx, predictor_data, predictor_offsets[0], predictor_offsets[1], aggregate)
        response_values = self.collect_data_helper(layer_idx, response_data, response_offsets[0], response_offsets[1])
        min_samples = min(len(main_predictor_values), len(response_values))
        main_predictor_values = main_predictor_values[:min_samples]
        response_values = response_values[:min_samples]

        # Early diagnostic: report non-finite values right after collection (only on first layer to avoid spam)
        if layer_idx == 0:
            pred_arr = np.asarray(main_predictor_values, dtype=float)
            resp_arr = np.asarray(response_values, dtype=float)
            n_pred_bad = (~np.isfinite(pred_arr)).sum()
            n_resp_bad = (~np.isfinite(resp_arr)).sum()
            if n_pred_bad > 0 or n_resp_bad > 0:
                print(f"  [collect_data] {model_name} layer {layer_idx}: "
                      f"predictor has {n_pred_bad}/{pred_arr.size} non-finite, "
                      f"response has {n_resp_bad}/{resp_arr.size} non-finite")

        control_measures = self.config.control_measures
        if control_measures is not None:
            control_values = []
            for control_measure, (start_offset, end_offset) in control_measures:
                if "layer_curvature" in control_measure:
                    control_layer_idx = int(control_measure.split("_")[-1])
                    control_data = self.load_data(model_name, self.config.data_name, "curvatures")
                    control_data = self.collect_data_helper(control_layer_idx, control_data, start_offset, end_offset, aggregate)
                    control_data = control_data[:min_samples]
                    control_values.append(control_data)
                else:
                    control_data = self.load_data(model_name, self.config.data_name, control_measure)
                    control_data = self.collect_data_helper(layer_idx, control_data, start_offset, end_offset, aggregate)
                    control_data = control_data[:min_samples]
                    control_values.append(control_data)
                    
            control_values = np.array(control_values).T 
        else:
            control_values = None
        
        return main_predictor_values, response_values, control_values
    
    def calculate_difference_stats(self, full_rs, partial_rs):
        n_folds = len(full_rs)
        diff_rs = np.array(full_rs) - np.array(partial_rs)
        # Calculate standard error of the mean for cross-validation results
        std = np.std(diff_rs, ddof=1)
        se = std / np.sqrt(n_folds)
        
        # Calculate 95% confidence intervals using t-distribution
        # (appropriate for small sample sizes like n_folds)
        t_critical = stats.t.ppf(0.975, n_folds-1)  # 95% CI, two-tailed
        
        ci = t_critical * se

        return np.mean(diff_rs), ci


    def predict(self, predictor_offsets, response_offsets=(0, None), aggregate=False):
        results = {}
        for model_name in self.config.model_names:
            print(f"Predicting for model: {model_name}")
            results[model_name] = []
            num_layers = self.get_num_layers(model_name)
            for layer_idx in tqdm(range(num_layers)):
                main_predictor_values, response_values, control_values = self.collect_data(model_name, layer_idx, predictor_offsets, response_offsets, aggregate)
                if control_values is not None:
                    full_parameters = np.column_stack((control_values, main_predictor_values))
                    full_results, full_rs = self.cross_val(full_parameters, response_values)
                    partial_results, partial_rs = self.cross_val(control_values, response_values)
                    diff_mean, diff_ci = self.calculate_difference_stats(full_rs, partial_rs)
                else:
                    full_results, full_rs = self.cross_val(main_predictor_values, response_values)
                    partial_results = None
                    diff_mean, diff_ci = None, None

                results[model_name].append({
                    "full": full_results,
                    "partial": partial_results,
                    "diff": {
                        "mean": diff_mean,
                        "conf_int": diff_ci
                    }
                })

        return results
    
    def correlate(self, predictor_offsets, response_offsets=(0, None)):
        results = {}
        for model_name in self.config.model_names:
            results[model_name] = []
            num_layers = self.get_num_layers(model_name)
            for layer_idx in range(num_layers):
                main_predictor_values, response_values, control_values = self.collect_data(model_name, layer_idx, predictor_offsets, response_offsets)
                if control_values is not None:
                    corr, p_value, ci = self.partial_correlation(main_predictor_values, response_values, control_values)
                else:
                    corr, p_value, ci = pearsonr(main_predictor_values, response_values)

                results[model_name].append({
                    "corr": corr,
                    "p_value": p_value,
                    "ci": ci
                })

        return results
    
    def calculate_mean_trajectory(self,trajectory_data):
        """
        Calculate mean trajectory measure across layers.
        
        Args:
            trajectory_data (list): List of trajectory data for each sample
            
        Returns:
            tuple: (mean_trajectory, min_trajectory_layer)
        """
        layer_count = trajectory_data[0].shape[0]
        mean_trajectory = np.zeros(layer_count)
        
        for layer in range(layer_count):
            layer_values = []
            for sample in trajectory_data:
                layer_values.extend(sample[layer])
            mean_trajectory[layer] = np.mean(np.array(layer_values)) * 180/np.pi
        
        min_trajectory_layer = np.argmin(mean_trajectory)
        
        return mean_trajectory, min_trajectory_layer
    
    def get_trajectories(self):
        trajectories = {}
        for model_name in self.config.model_names:
            trajectories[model_name] = {}
            trajectory = self.load_data(model_name, self.config.data_name, self.config.trajectory_measure)
            mean_trajectory, min_trajectory_layer = self.calculate_mean_trajectory(trajectory)
            trajectories[model_name] = {
                "mean": mean_trajectory,
                "min_layer": min_trajectory_layer
            }
        return trajectories