import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os
import numpy as np
from typing import Dict, List, Tuple, Optional
from ..config import AnalysisConfig

class Visualizer:
    """Class to handle visualization of trajectory analysis results."""
    
    def __init__(self, config: AnalysisConfig):
        self.config = config
        plt.rcParams['ps.useafm'] = True
        plt.rcParams['pdf.use14corefonts'] = True
        plt.rcParams['text.usetex'] = False
        
    def plot_row(self, ax, correlations, global_y_min, global_y_max):
        """
        Plot correlation results on a given axis.
        
        Args:
            ax: Matplotlib axis to plot on
            correlations: List of correlation results
        """
        # Extract full and partial R² values
        layers = np.arange(0, len(correlations))    
        full_r = [corr['full']['r'] for corr in correlations]
        partial_r = [corr['partial']['r'] for corr in correlations if corr['partial'] is not None]
        diff_r = [corr['diff']['mean'] for corr in correlations]
        main_predictor_coefs = [corr['full']['coefs'][-1] for corr in correlations]
        full_conf_int = np.array([(corr['full']['conf_int']) for corr in correlations])
        partial_conf_int = np.array([corr['partial']['conf_int'] for corr in correlations if corr['partial'] is not None])
        diff_conf_int = np.array([corr['diff']['conf_int'] for corr in correlations])

        if self.config.plot_diff:
            ax.plot(layers, diff_r, color='steelblue', linewidth=1)
            if self.config.color_by_coeff:
                colors = ['green' if c >= 0 else 'red' for c in main_predictor_coefs]
                ax.scatter(layers, diff_r, c=colors, s=20, alpha=1, label=f'Full Model')
            else:
                ax.scatter(layers, diff_r, c="steelblue", s=20, alpha=1, label=f'Full Model')
            if self.config.plot_CI:
                ax.errorbar(layers, diff_r, yerr=diff_conf_int, fmt='none', ecolor='red', capsize=3, label="95% CI")
            
            if self.config.mark_max_r:
                max_r_layer = np.argmax(diff_r)
                ax.scatter(max_r_layer+1, diff_r[max_r_layer], color='red', s=20, zorder=5, label="Max r")

        else:

            # Plot full R² as a line
            ax.plot(layers, full_r, color='steelblue', linewidth=1)
            # Plot all points at once with their respective colors
            if self.config.color_by_coeff:
                colors = ['green' if c >= 0 else 'red' for c in main_predictor_coefs]
                ax.scatter(layers, full_r, c=colors, s=20, alpha=1, label=f'Full Model')
            else:
                ax.scatter(layers, full_r, c="steelblue", s=20, alpha=1, label=f'Full Model')

            if self.config.plot_CI:
                #add error bars on points
                ax.errorbar(layers, full_r, yerr=full_conf_int, fmt='none', ecolor='red', capsize=3, label="95% CI")
            
            if self.config.mark_max_r:
                max_r_layer = np.argmax(full_r)
                ax.scatter(max_r_layer+1, full_r[max_r_layer], color='red', s=20, zorder=5, label="Max r")
                
            if partial_r:
                # Plot partial R² as points
                ax.scatter(layers, partial_r, color='#555555', s=15, alpha=0.75, linewidth=0.75, label=self.config.base_label)
                ax.plot(layers, partial_r, color='#555555', linewidth=1)

                if self.config.plot_CI:
                    #add error bars on points
                    ax.errorbar(layers, partial_r, yerr=partial_conf_int, fmt='none', ecolor='red', capsize=3)
        
        

        # # Find the layer with maximum contribution
        # max_contrib_layer = np.argmax(r2_diff) + 1
        # max_contrib_value = r2_diff[max_contrib_layer - 1]
        
        # # Highlight the max contribution
        # ax.annotate(f"Max: {max_contrib_value:.3f}", 
        #             (max_contrib_layer, full_r2[max_contrib_layer - 1]),
        #             xytext=(0, 10), textcoords='offset points',
        #             ha='center', va='bottom', fontsize=9,
        #             arrowprops=dict(arrowstyle='->', lw=1.5))
        
        ax.set_xlabel(self.config.xlabel)
        ax.set_ylabel(self.config.ylabel)
        
        # Set y-axis limits
        if self.config.scaleyxaxis:
            diff = (global_y_max - global_y_min) * 0.1
            ax.set_ylim(global_y_min - diff, global_y_max + diff)  # Add 10% padding at the top
                        
        # Add legend if requested
        if self.config.show_legend:
            ax.legend(loc='upper left', fontsize=9)
    
    @staticmethod
    def _filter_finite(values, label=""):
        """Filter out NaN/Inf values and report how many were dropped."""
        original_len = len(values)
        filtered = [v for v in values if np.isfinite(v)]
        dropped = original_len - len(filtered)
        if dropped > 0:
            print(f"  [get_min_max] Dropped {dropped}/{original_len} non-finite values from {label}")
        return filtered

    def get_min_max_helper(self, correlations, min_y, max_y):
        if self.config.plot_diff:
            diff_r = [corr['diff']['mean'] for corr in correlations]
            if self.config.plot_CI:
                diff_r_plus_ci = [corr['diff']['mean']+corr['diff']['conf_int'] for corr in correlations]
                diff_r_minus_ci = [corr['diff']['mean']-corr['diff']['conf_int'] for corr in correlations]
                diff_r = diff_r_plus_ci + diff_r_minus_ci
            diff_r = self._filter_finite(diff_r, "diff_r")
            if diff_r:
                min_y = min(min_y, min(diff_r))
                max_y = max(max_y, max(diff_r))
        else:
            full_r = [corr['full']['r'] for corr in correlations]
            partial_r = [corr['partial']['r'] for corr in correlations if corr['partial'] is not None]

            if self.config.plot_CI:
                full_r_plus_ci = [corr['full']['r']+corr['full']['conf_int'] for corr in correlations]
                partial_r_plus_ci = [corr['partial']['r']+corr['partial']['conf_int'] for corr in correlations if corr['partial'] is not None]
                full_r_minus_ci = [corr['full']['r']-corr['full']['conf_int'] for corr in correlations]
                partial_r_minus_ci = [corr['partial']['r']-corr['partial']['conf_int'] for corr in correlations if corr['partial'] is not None]
                full_r = full_r_plus_ci + full_r_minus_ci
                partial_r = partial_r_plus_ci + partial_r_minus_ci

            full_r = self._filter_finite(full_r, "full_r")
            partial_r = self._filter_finite(partial_r, "partial_r")

            if partial_r and full_r:
                min_y = min(min_y, min(full_r), min(partial_r))
                max_y = max(max_y, max(full_r), max(partial_r))
            elif full_r:
                min_y = min(min_y, min(full_r))
                max_y = max(max_y, max(full_r))

        return min_y, max_y
        
    def get_min_max_y(self, results):
        min_y = float('inf')
        max_y = float('-inf')
        for offset in results.keys():
            try:
                for model_name in results[offset].keys():
                    min_y, max_y = self.get_min_max_helper(results[offset][model_name], min_y, max_y)
            except Exception as e:
                print(f"Error in get_min_max_y: {e}")
                min_y, max_y = self.get_min_max_helper(results[offset], min_y, max_y)
        # Fallback if all values were non-finite
        if not np.isfinite(min_y) or not np.isfinite(max_y):
            print(f"  [get_min_max_y] Warning: all values non-finite, using defaults (0, 1)")
            min_y, max_y = 0.0, 1.0
        return min_y, max_y
    
    def get_min_max_y_curve(self, trajectories):
        min_y = float('inf')
        max_y = float('-inf')
        for model_name in trajectories.keys():
            mean_trajectory = trajectories[model_name]['mean']
            min_y = min(min_y, min(mean_trajectory))
            max_y = max(max_y, max(mean_trajectory))
        return min_y, max_y

    def plot_trajectories(self, trajectories, save=True):
        """
        Plot trajectory curves side by side for different models.
        
        Args:
            trajectories: Dictionary with model_name as keys and trajectory data as values
        """
        model_names = self.config.model_names
        num_models = len(model_names)
        
        # Create figure and axes
        fig, axs = plt.subplots(1, num_models, figsize=(max(15, num_models * 4), 6), squeeze=False)
        
        fig.suptitle(f"Trajectory Analysis: {self.config.trajectory_measure.capitalize()}", fontsize=16, y=0.98)
        
        # Get global y-limits for consistent scaling
        global_curve_y_min, global_curve_y_max = self.get_min_max_y_curve(trajectories)
        
        # Plot trajectories for each model
        for model_idx, model_name in enumerate(model_names):
            ax = axs[0, model_idx]
            
            if model_name in trajectories:
                mean_trajectory = trajectories[model_name]['mean']
                min_trajectory_layer = trajectories[model_name]['min_layer']
                
                layers = np.arange(len(mean_trajectory))
                ax.plot(layers, mean_trajectory, color="steelblue", linewidth=2)
                ax.scatter(layers, mean_trajectory, color="steelblue", s=20, alpha=1)
                ax.scatter(min_trajectory_layer, mean_trajectory[min_trajectory_layer], 
                        color='red', s=20, zorder=5, label="Min curvature layer")
                
                if self.config.scaleyxaxis:
                    diff = (global_curve_y_max - global_curve_y_min) * 0.1
                    ax.set_ylim(global_curve_y_min - diff, global_curve_y_max + diff)
                
                ax.set_title(f"{model_name}")
                ax.set_xlabel("Layer")
                ax.set_ylabel(f"{self.config.trajectory_measure.capitalize()} (degrees)")
                
                # Add legend for this subplot
                if self.config.show_legend:
                    ax.legend(loc='upper right', fontsize=9)
            else:
                ax.text(0.5, 0.5, f"No curve data for {model_name}", 
                    ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f"{model_name}")
                ax.axis('off')
        
        # Adjust layout
        plt.tight_layout()
        
        # Save the plot
        save_name = f"{self.config.base_path}/plots/{self.config.data_name}/{self.config.trajectory_measure}/trajectory_value_over_layers"

        if save:
            # Make folder if it doesn't exist
            os.makedirs(os.path.dirname(save_name), exist_ok=True)
            plt.savefig(f"{save_name}.eps")
        plt.show()
        plt.close()

    def plot_prediction_results(self, all_results, trajectories=None, save=True):
        """
        Plot correlations between trajectory measures and response measures across different models.
        Full correlations are shown as lines, partial correlations as points.

        all_results:
            offset: model_name: [{full: {r: float, conf_int: float}, partial: {r: float, conf_int: float}}]
        """
        curve_graph_rows = 1 if trajectories is not None else 0
        num_rows = len(all_results) + curve_graph_rows
        
        # Create figure and axes
        model_names = self.config.model_names
        num_models = len(model_names)
        fig, axs = plt.subplots(num_rows, num_models, figsize=(max(15, num_models * 4), num_rows * 6), squeeze=False)
        
        fig.suptitle(self.config.title, fontsize=16, y=0.98)

        global_y_min, global_y_max = self.get_min_max_y(all_results)

        # Now plot the results
        for model_idx, model_name in enumerate(model_names):            
            # Plot mean trajectory curve if requested
            row_idx = 0
            for i, offset in enumerate(all_results.keys()):
                ax = axs[row_idx + i, model_idx]
                last_row_idx = row_idx + i
                correlations = all_results[offset][model_name]

                ax.set_title(f"{model_name}") #\nOffset {offset}")
                
                self.plot_row(ax,
                    correlations,
                    global_y_min,
                    global_y_max
                )
            
            global_curve_y_min, global_curve_y_max = self.get_min_max_y_curve(trajectories) if trajectories else (0, 1)

            if trajectories is not None:
                ax = axs[last_row_idx+1, model_idx]
                if model_name in trajectories:
                    mean_trajectory = trajectories[model_name]['mean']
                    min_trajectory_layer = trajectories[model_name]['min_layer']
                    
                    layers = np.arange(len(mean_trajectory))
                    ax.plot(layers, mean_trajectory, color="steelblue", linewidth=2)
                    ax.scatter(layers, mean_trajectory, color="steelblue", s=20, alpha=1)
                    ax.scatter(min_trajectory_layer, mean_trajectory[min_trajectory_layer], 
                            color='red', s=20, zorder=5, label="Min curvature layer")
                    
                    if self.config.scaleyxaxis:
                        diff = (global_curve_y_max - global_curve_y_min) * 0.1
                        ax.set_ylim(global_curve_y_min - diff, global_curve_y_max + diff)
                    
                    ax.set_title(f"Mean {self.config.trajectory_measure.capitalize()}")
                    ax.set_xlabel("Layer")
                    ax.set_ylabel(f"{self.config.trajectory_measure.capitalize()} (degrees)")
                else:
                    ax.text(0.5, 0.5, f"No curve data for {model_name}", 
                        ha='center', va='center', transform=ax.transAxes)
                    ax.set_title(f"{model_name}")
                    ax.axis('off')
            
        # Add a common legend for the entire figure
        handles, labels = axs[row_idx, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=12, bbox_to_anchor=(0.5, 0.01))
        
        # Adjust layout to make room for the common legend
        # plt.tight_layout(rect=[0, 0.075, 1, 0.98])

        save_name = f"{self.config.base_path}/plots/{self.config.data_name}/{self.config.predictor_measure}/{self.config.file_title}_{self.config.response_measure}"

        # if self.config.plot_diff:
        #     save_name = save_name + "_diff"
        
        # if self.config.target_token is not None:
        #     save_name = save_name + f"_target_token_{self.config.target_token}"

        #make folder if it doesn't exist
        os.makedirs(os.path.dirname(save_name), exist_ok=True)
        if save:
            plt.savefig(f"{save_name}z.eps")
        
        # return fig, all_results, (global_y_min, global_y_max)

    def compare_predictor_results(self, all_results, layer_dict):
        """
        Compare the results of different predictor models.

        all_results: dictionary with predictor: results_dict
        """
        # Prepare data for plotting
        model_names = list(all_results[list(all_results.keys())[0]].keys())
        predictors = list(all_results.keys())
        
        # Collect data for each model and predictor
        plot_data = {}
        for model_name in model_names:
            plot_data[model_name] = {}
            for predictor in predictors:
                model_results = all_results[predictor][model_name]
                if self.config.plot_diff:
                    max_correlation = model_results[layer_dict[model_name]]['diff']['mean']
                    max_conf_int = model_results[layer_dict[model_name]]['diff']['conf_int']
                else:
                    max_correlation = model_results[layer_dict[model_name]]['full']['r']
                    max_conf_int = model_results[layer_dict[model_name]]['full']['conf_int']
                
                plot_data[model_name][predictor] = {
                    'correlation': max_correlation,
                    'conf_int': max_conf_int
                }
        
        # Create the bar plot
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Set up bar positions
        x = np.arange(len(model_names))
        width = 0.8 / len(predictors)  # Adjust bar width based on number of predictors
        
        # Plot bars for each predictor
        for i, predictor in enumerate(predictors):
            correlations = [plot_data[model][predictor]['correlation'] for model in model_names]
            conf_ints = [plot_data[model][predictor]['conf_int'] for model in model_names]
            
            bar_positions = x + i * width - (len(predictors) - 1) * width / 2
            bars = ax.bar(bar_positions, correlations, width, label=predictor, alpha=0.8)
            
            # Add error bars
            ax.errorbar(bar_positions, correlations, yerr=conf_ints, fmt='none', 
                       ecolor='black', capsize=3, capthick=1)
        
        # Customize the plot
        ax.set_xlabel('Model')
        ax.set_ylabel('Correlation' if not self.config.plot_diff else 'Difference in Correlation')
        ax.set_title('Comparison of Predictor Results Across Models')
        ax.set_xticks(x)
        ax.set_xticklabels([model_name + "_layer_" + str(layer_dict[model_name]) for model_name in model_names])
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Adjust layout and save
        plt.tight_layout()
        save_name = f"{self.config.base_path}/plots/{self.config.data_name}/predictor_comparison_{self.config.file_title}"
        os.makedirs(os.path.dirname(save_name), exist_ok=True)
        plt.savefig(f"{save_name}.eps")
        plt.show()
        plt.close()


    def plot_correlation_results(self, correlations):
        for predictor_offsets in correlations.keys():
            correlation_results = correlations[predictor_offsets]
            fig, axs = plt.subplots(1, len(self.config.model_names), figsize=(12, 4))
            for i, model_name in enumerate(self.config.model_names):
                corr_values = []
                p_values = []
                ci = []
                for corr in correlation_results[model_name]:
                    corr_values.append(corr['corr'])
                    p_values.append(corr['p_value'])
                    ci.append(corr['ci'])

                axs[i].plot(corr_values, color="steelblue")
                axs[i].scatter(np.arange(len(corr_values)), corr_values, color="steelblue")

                if self.config.plot_CI:
                    axs[i].errorbar(np.arange(len(corr_values)), corr_values, yerr=ci, fmt='none', ecolor='red', capsize=3)

                #Don't use p-value coloring
                # #color the points based on the p-value
                # scatter = axs[i].scatter(np.arange(len(corr_values)), corr_values, color=["#CD5C5C" if p < 0.05 else "steelblue" for p in p_values])
                # # Add legend for p-value coloring
                # legend_elements = [
                #     plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#CD5C5C', markersize=8, label='p < 0.05'),
                #     plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='steelblue', markersize=8, label='p ≥ 0.05')
                # ]
                # axs[i].legend(handles=legend_elements, loc='upper right')

                axs[i].set_xlabel("Layer")
                axs[i].set_ylabel("Pearson's r")
                axs[i].set_title(model_name)

            # plt.tight_layout()
            plt.savefig(f"{self.config.base_path}/plots/{self.config.title}_correlation_on_{self.config.data_name}.eps")


    def plot_model_over_training(self, all_results, trajectories, steps, log=False):
        """
        Plot correlations between trajectory and response measures across models.

        Top row: single line plot of each model's max diff_r value.
        Bottom row: full vs. partial correlations over layers for each model.
        """
        model_names = self.config.model_names

        num_models = len(model_names)
        # Create figure with gridspec
        fig = plt.figure(figsize=(max(30, num_models * 5), 22), dpi=300)

        gs = gridspec.GridSpec(4, num_models, height_ratios=[1, 1, 1, 1], hspace=0.2)
        min_corr_ax = fig.add_subplot(gs[0, :])
        corr_ax = [fig.add_subplot(gs[1, i]) for i in range(num_models)]
        min_curve_ax = fig.add_subplot(gs[2, :])
        curve_ax = [fig.add_subplot(gs[3, i]) for i in range(num_models)]

        fig.suptitle(self.config.title, fontsize=16, y=0.98)
            
        # Determine global y-limits
        global_y_min, global_y_max = self.get_min_max_y(all_results)
        global_curve_y_min, global_curve_y_max = self.get_min_max_y_curve(trajectories)

        # Compute max diff per model
        rs = []
        
        # Plot bottom subplots for each model
        min_trajectories = []
        for idx, model_name in enumerate(model_names):
            ax = corr_ax[idx]
            self.plot_row(
                ax=ax,
                correlations=all_results[model_name],
                global_y_min=global_y_min,
                global_y_max=global_y_max,
            )

            #remoce the x label from the middle plot
            ax.set_xlabel("")
            ax = curve_ax[idx]
            mean_trajectory = trajectories[model_name]['mean']
            min_trajectory_layer = trajectories[model_name]['min_layer']
            
            layers = np.arange(len(mean_trajectory))
            ax.plot(layers, mean_trajectory, color="steelblue", linewidth=2)
            ax.scatter(layers, mean_trajectory, color="steelblue", linewidth=2)
            # ax.scatter(min_trajectory_layer, mean_trajectory[min_trajectory_layer], 
            #             color='red', s=20, zorder=5)
            
            if self.config.scaleyxaxis:
                diff = (global_curve_y_max - global_curve_y_min) * 0.1
                ax.set_ylim(global_curve_y_min - diff, global_curve_y_max + diff)
            ax.set_title(f"Step {steps[idx]}")
            ax.set_xlabel("Layer")
            ax.set_ylabel(f"{self.config.trajectory_measure.capitalize()} (degrees)")

            min_layer = np.argmin(mean_trajectory)
            min_trajectories.append(mean_trajectory[min_layer])
            rs.append(all_results[model_name][min_layer]['full']['r'])
        
        # Plot max diffs line on top axis
        min_corr_ax.plot(
            # [step+1 for step in steps],
            np.arange(len(steps)),
            rs,
            marker='o',
            linewidth=2,
        )
        # if log:
        #     min_corr_ax.set_xscale('log')
        min_corr_ax.set_title('Max Correlation Over Training', fontsize=16)
        # min_corr_ax.set_xticks(range(1, num_models + 1))
        min_corr_ax.set_xticklabels([f"Step {step}" for step in steps], fontsize=12)
        min_corr_ax.set_ylabel('Max r', fontsize=12)

        #range(1, num_models + 1)
        min_curve_ax.plot([step+1 for step in steps], min_trajectories, color='steelblue', linewidth=2, marker='o')
        if log:
            min_curve_ax.set_xscale('log')
        min_curve_ax.set_title(f"Min {self.config.trajectory_measure.capitalize()} Over Training", fontsize=16)
        # min_curve_ax.set_xticks(steps)
        min_curve_ax.set_xticklabels([f"Step {step}" for step in steps], fontsize=12)
        min_curve_ax.set_ylabel(f"Min {self.config.trajectory_measure.capitalize()} (degrees)")

        # Common legend including top and bottom
        # Get handles and labels from both curve_ax and min_curve_ax
        handles_curve, labels_curve = corr_ax[0].get_legend_handles_labels()
        
        # Create a more visible legend
        fig.legend(handles_curve, labels_curve, loc='lower center', ncol=3, 
                fontsize=12, bbox_to_anchor=(0.5, 0.05), 
                frameon=True, fancybox=True, shadow=True)
        
        # Adjust figure layout to make room for the legend
        # plt.tight_layout()
        plt.subplots_adjust(bottom=0.15)  # Add space at the bottom for the legend

        save_name = f"{self.config.base_path}/plots/training_curves_with_log_x/{self.config.data_name}/{self.config.predictor_measure}/{self.config.file_title}_{self.config.response_measure}"
        os.makedirs(os.path.dirname(save_name), exist_ok=True)
        print(save_name)
        plt.savefig(f"{save_name}.eps")
        # return fig, all_results, (global_y_min, global_y_max)


# ============================================================================
# Perturbation-specific plotting (standalone functions)
# ============================================================================

PERTURBATION_COLORS = {
    "rand": "#e41a1c",
    "rand_space": "#377eb8",
    "act_space": "#4daf4a",
    "traj_space": "#984ea3",
    "prev": "#ff7f00",
    "prev_traj_space": "#ff1493",
}

PERTURBATION_ALPHAS = {
    "rand": 0.4, "rand_space": 0.4, "act_space": 0.4,
    "traj_space": 0.6, "prev": 0.6, "prev_traj_space": 1.0,
}


def plot_reweighted_correlation(result_dict, mode="unweighted", types=None, title=None):
    """Plot correlation by layer and perturbation type from get_reweighted_correlation output."""
    results = result_dict["results"]
    layers = sorted(results.keys())

    if types is None:
        types_set = set()
        for layer in layers:
            types_set.update(results[layer].keys())
        types = sorted(types_set)

    data = {ptype: {"layers": [], "r": [], "r_lo": [], "r_hi": []} for ptype in types}
    for layer in layers:
        for ptype in types:
            entry = results.get(layer, {}).get(ptype, None)
            if entry is None:
                continue
            info = entry.get(mode, None)
            if info is None:
                continue
            r = info["mean_r"]
            r_lo, r_hi = info["ci"]
            if r is not None and not np.isnan(r):
                data[ptype]["layers"].append(layer)
                data[ptype]["r"].append(r)
                data[ptype]["r_lo"].append(r_lo)
                data[ptype]["r_hi"].append(r_hi)

    fig, ax = plt.subplots(figsize=(14, 6))
    n_types = len(types)
    dodge_width = 0.6
    offsets = {ptype: -dodge_width / 2 + i * dodge_width / max(n_types - 1, 1)
               for i, ptype in enumerate(types)}

    for ptype in types:
        if not data[ptype]["layers"]:
            continue
        layers_arr = np.array(data[ptype]["layers"]) + offsets[ptype]
        r_arr = np.array(data[ptype]["r"])
        r_lo_arr = np.array(data[ptype]["r_lo"])
        r_hi_arr = np.array(data[ptype]["r_hi"])
        yerr = [r_arr - r_lo_arr, r_hi_arr - r_arr]
        ax.errorbar(layers_arr, r_arr, yerr=yerr, fmt='o',
                    color=PERTURBATION_COLORS.get(ptype, "gray"),
                    label=ptype, capsize=3, markersize=4,
                    alpha=PERTURBATION_ALPHAS.get(ptype, 0.7))

    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    for l in range(1, max(layers)):
        ax.axvline(x=l - 0.5, color='lightgray', linestyle='-', alpha=0.4, linewidth=0.5)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Correlation (r)")
    ax.set_title(title or f"{mode.capitalize()} Correlation by Layer and Perturbation Type")
    ax.legend(loc='best')
    plt.tight_layout()
    plt.show()
    return fig


def plot_eff_n_frac(result_dict, types=None, title=None):
    """Plot effective sample fraction by layer and perturbation type."""
    results = result_dict["results"]
    layers = sorted(results.keys())

    if types is None:
        types_set = set()
        for layer in layers:
            types_set.update(results[layer].keys())
        types = sorted(types_set)

    data = {ptype: {"layers": [], "eff_n_frac": []} for ptype in types}
    for layer in layers:
        for ptype in types:
            entry = results.get(layer, {}).get(ptype, None)
            if entry is None:
                continue
            ws = entry.get("weight_stats", None)
            if ws is None:
                continue
            val = ws.get("eff_n_frac", None)
            if val is not None and not np.isnan(val):
                data[ptype]["layers"].append(layer)
                data[ptype]["eff_n_frac"].append(val)

    fig, ax = plt.subplots(figsize=(14, 6))
    n_types = len(types)
    dodge_width = 0.6
    offsets = {ptype: -dodge_width / 2 + i * dodge_width / max(n_types - 1, 1)
               for i, ptype in enumerate(types)}

    for ptype in types:
        if not data[ptype]["layers"]:
            continue
        layers_arr = np.array(data[ptype]["layers"]) + offsets[ptype]
        vals = np.array(data[ptype]["eff_n_frac"])
        ax.plot(layers_arr, vals, 'o',
                color=PERTURBATION_COLORS.get(ptype, "gray"),
                label=ptype, markersize=4,
                alpha=PERTURBATION_ALPHAS.get(ptype, 0.7))

    for l in range(1, max(layers)):
        ax.axvline(x=l - 0.5, color='lightgray', linestyle='-', alpha=0.4, linewidth=0.5)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Effective Sample Fraction")
    ax.set_title(title or "Effective Sample Fraction by Layer and Perturbation Type")
    ax.set_ylim(0, 1.05)
    ax.legend(loc='best')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()
    return fig
