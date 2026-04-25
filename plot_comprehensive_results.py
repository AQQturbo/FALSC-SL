import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# Set journal style
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12

# Set color scheme
model_colors = {
    'xgb': '#1f77b4',  # blue
    'rf': '#ff7f0e',   # orange
    'knn': '#2ca02c',  # green
    'svr': '#d62728'   # red
}

model_names = {
    'xgb': 'XGBoost',
    'rf': 'Random Forest',
    'knn': 'KNN',
    'svr': 'SVR'
}


def load_model_results():
    """Load all model prediction results"""
    models_dir = "D:/E/Atomic_Force_Microscope/code/results/11_12/models"
    figures_dir = "D:/E/Atomic_Force_Microscope/code/results/11_12/figures"

    # Load data to get true values
    data_f = pd.read_csv('D:/E/Atomic_Force_Microscope/f1_f2_f3.csv')
    data = pd.DataFrame()
    data['η(Pa.s)'] = data_f['yita']
    data['ρ(kg/m^3)'] = data_f['rou']
    data['f1'] = data_f['f1_value']
    data['f2'] = data_f['f2_value']
    data['f3'] = data_f['f3_value']

    X = data[['f1', 'f2', 'f3']]
    y_rho = data['ρ(kg/m^3)']
    y_eta = data['η(Pa.s)']

    # Load scaler
    scaler = joblib.load(os.path.join(models_dir, 'scaler.pkl'))
    X_scaled = scaler.transform(X)

    # Simulate test set split (consistent with training)
    from sklearn.model_selection import train_test_split
    def split_data(X, y, test_size=0.3, val_size=0.5, random_state=42):
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=val_size, random_state=random_state
        )
        return X_test, y_test

    X_test_rho, y_test_rho = split_data(X_scaled, y_rho)
    X_test_eta, y_test_eta = split_data(X_scaled, y_eta)

    # Load all models and generate predictions
    all_results = {}
    models = ['xgb', 'rf', 'knn', 'svr']

    for model_name in models:
        try:
            # Load density prediction model
            rho_model = joblib.load(os.path.join(models_dir, f'{model_name}_rho_model.pkl'))
            y_pred_rho = rho_model.predict(X_test_rho)

            # Load viscosity prediction model
            eta_model = joblib.load(os.path.join(models_dir, f'{model_name}_eta_model.pkl'))
            y_pred_eta = eta_model.predict(X_test_eta)

            all_results[model_name] = {
                'rho': {
                    'y_true': y_test_rho,
                    'y_pred': y_pred_rho,
                    'model': rho_model,
                    'r2': r2_score(y_test_rho, y_pred_rho)  # Add R² score for ranking
                },
                'eta': {
                    'y_true': y_test_eta,
                    'y_pred': y_pred_eta,
                    'model': eta_model,
                    'r2': r2_score(y_test_eta, y_pred_eta)  # Add R² score for ranking
                }
            }
            print(f"Successfully loaded {model_name} model")
        except Exception as e:
            print(f"Failed to load {model_name} model: {e}")

    return all_results, data


def plot_performance_comparison(all_results):
    """1. Model Performance Comparison Plot"""
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))

    metrics_data_rho = []
    metrics_data_eta = []

    for model_name, results in all_results.items():
        # Density prediction metrics
        y_true_rho = results['rho']['y_true']
        y_pred_rho = results['rho']['y_pred']

        r2_rho = r2_score(y_true_rho, y_pred_rho)
        mse_rho = mean_squared_error(y_true_rho, y_pred_rho)
        rmse_rho = np.sqrt(mse_rho)
        mae_rho = mean_absolute_error(y_true_rho, y_pred_rho)

        metrics_data_rho.append({
            'Model': model_names[model_name],
            'R²': r2_rho,
            'MSE': mse_rho,
            'RMSE': rmse_rho,
            'MAE': mae_rho
        })

        # Viscosity prediction metrics
        y_true_eta = results['eta']['y_true']
        y_pred_eta = results['eta']['y_pred']

        r2_eta = r2_score(y_true_eta, y_pred_eta)
        mse_eta = mean_squared_error(y_true_eta, y_pred_eta)
        rmse_eta = np.sqrt(mse_eta)
        mae_eta = mean_absolute_error(y_true_eta, y_pred_eta)

        metrics_data_eta.append({
            'Model': model_names[model_name],
            'R²': r2_eta,
            'MSE': mse_eta,
            'RMSE': rmse_eta,
            'MAE': mae_eta
        })

    df_rho = pd.DataFrame(metrics_data_rho)
    df_eta = pd.DataFrame(metrics_data_eta)

    # Define metrics and their properties
    metrics = ['R²', 'MSE', 'RMSE', 'MAE']
    metric_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    metric_labels = ['R²', 'MSE', 'RMSE', 'MAE']

    # Plot density prediction performance
    x = np.arange(len(df_rho))
    width = 0.2

    for i, metric in enumerate(metrics):
        # Create separate y-axis scales for each metric to handle different ranges
        axes[0, i].bar(x + (i - 1.5) * width, df_rho[metric], width,
                       label=metric_labels[i], color=metric_colors[i], alpha=0.8)
        axes[0, i].set_xlabel('Models')
        axes[0, i].set_ylabel(f'{metric} Value')
        axes[0, i].set_title(f'Density - {metric}')
        axes[0, i].set_xticks(x)
        axes[0, i].set_xticklabels(df_rho['Model'], rotation=45)
        axes[0, i].legend()
        axes[0, i].grid(True, alpha=0.3)

        # Add value labels on bars
        for j, value in enumerate(df_rho[metric]):
            axes[0, i].text(j + (i - 1.5) * width, value, f'{value:.4f}',
                            ha='center', va='bottom', fontsize=9, rotation=90)

    # Plot viscosity prediction performance
    for i, metric in enumerate(metrics):
        # Create separate y-axis scales for each metric to handle different ranges
        axes[1, i].bar(x + (i - 1.5) * width, df_eta[metric], width,
                       label=metric_labels[i], color=metric_colors[i], alpha=0.8)
        axes[1, i].set_xlabel('Models')
        axes[1, i].set_ylabel(f'{metric} Value')
        axes[1, i].set_title(f'Viscosity - {metric}')
        axes[1, i].set_xticks(x)
        axes[1, i].set_xticklabels(df_eta['Model'], rotation=45)
        axes[1, i].legend()
        axes[1, i].grid(True, alpha=0.3)

        # Add value labels on bars
        for j, value in enumerate(df_eta[metric]):
            axes[1, i].text(j + (i - 1.5) * width, value, f'{value:.6f}',
                            ha='center', va='bottom', fontsize=9, rotation=90)

    plt.tight_layout()
    plt.savefig('D:/E/Atomic_Force_Microscope/code/results/11_12/figures/performance_comparison.png', dpi=300,
                bbox_inches='tight')
    plt.show()

    # Also create a summary table for better readability
    print("\nDensity Prediction Performance Summary:")
    print("-" * 80)
    print(f"{'Model':<15} {'R²':<10} {'MSE':<12} {'RMSE':<12} {'MAE':<12}")
    print("-" * 80)
    for _, row in df_rho.iterrows():
        print(f"{row['Model']:<15} {row['R²']:<10.4f} {row['MSE']:<12.4f} {row['RMSE']:<12.4f} {row['MAE']:<12.4f}")

    print("\nViscosity Prediction Performance Summary:")
    print("-" * 80)
    print(f"{'Model':<15} {'R²':<10} {'MSE':<12} {'RMSE':<12} {'MAE':<12}")
    print("-" * 80)
    for _, row in df_eta.iterrows():
        print(f"{row['Model']:<15} {row['R²']:<10.4f} {row['MSE']:<12.6f} {row['RMSE']:<12.6f} {row['MAE']:<12.6f}")


def plot_prediction_vs_actual(all_results):
    """2. Prediction vs Actual Scatter Plot Matrix"""
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))

    for idx, (model_name, results) in enumerate(all_results.items()):
        # Density prediction
        y_true_rho = results['rho']['y_true']
        y_pred_rho = results['rho']['y_pred']

        axes[0, idx].scatter(y_true_rho, y_pred_rho, alpha=0.6, color=model_colors[model_name])
        min_val_rho = min(y_true_rho.min(), y_pred_rho.min())
        max_val_rho = max(y_true_rho.max(), y_pred_rho.max())
        axes[0, idx].plot([min_val_rho, max_val_rho], [min_val_rho, max_val_rho], 'k--', alpha=0.8)
        axes[0, idx].set_xlabel('True ρ(kg/m³)')
        axes[0, idx].set_ylabel('Predicted ρ(kg/m³)')
        axes[0, idx].set_title(f'{model_names[model_name]} - Density')
        axes[0, idx].grid(True, alpha=0.3)

        r2_rho = r2_score(y_true_rho, y_pred_rho)
        axes[0, idx].text(0.05, 0.90, f'R² = {r2_rho:.3f}', transform=axes[0, idx].transAxes,
                          bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

        # Viscosity prediction
        y_true_eta = results['eta']['y_true']
        y_pred_eta = results['eta']['y_pred']

        axes[1, idx].scatter(y_true_eta, y_pred_eta, alpha=0.6, color=model_colors[model_name])
        min_val_eta = min(y_true_eta.min(), y_pred_eta.min())
        max_val_eta = max(y_true_eta.max(), y_pred_eta.max())
        axes[1, idx].plot([min_val_eta, max_val_eta], [min_val_eta, max_val_eta], 'k--', alpha=0.8)
        axes[1, idx].set_xlabel('True η(Pa.s)')
        axes[1, idx].set_ylabel('Predicted η(Pa.s)')
        axes[1, idx].set_title(f'{model_names[model_name]} - Viscosity')
        axes[1, idx].grid(True, alpha=0.3)

        r2_eta = r2_score(y_true_eta, y_pred_eta)
        axes[1, idx].text(0.05, 0.90, f'R² = {r2_eta:.3f}', transform=axes[1, idx].transAxes,
                          bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    plt.tight_layout()
    plt.savefig('D:/E/Atomic_Force_Microscope/code/results/11_12/figures/prediction_vs_actual.png', dpi=300,
                bbox_inches='tight')
    plt.show()

def plot_feature_importance(all_results, data):
    """3. Feature Importance Analysis Plot (Combined Density & Viscosity)"""
    tree_models = ['xgb', 'rf']  # Only tree models have feature importance

    if not any(model in all_results for model in tree_models):
        print("No tree models available for feature importance analysis")
        return

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    feature_names = ['f1', 'f2', 'f3']
    bar_width = 0.35
    x_pos = np.arange(len(feature_names))

    for idx, model_name in enumerate(tree_models):
        if model_name in all_results:
            # Get feature importances for both targets
            if (hasattr(all_results[model_name]['rho']['model'], 'feature_importances_') and
                    hasattr(all_results[model_name]['eta']['model'], 'feature_importances_')):

                importances_rho = all_results[model_name]['rho']['model'].feature_importances_
                importances_eta = all_results[model_name]['eta']['model'].feature_importances_

                # Create grouped bar chart
                bars1 = axes[idx].bar(x_pos - bar_width / 2, importances_rho, bar_width,
                                      color='skyblue', alpha=0.8, label='Density', edgecolor='black')
                bars2 = axes[idx].bar(x_pos + bar_width / 2, importances_eta, bar_width,
                                      color='lightcoral', alpha=0.8, label='Viscosity', edgecolor='black')

                axes[idx].set_title(f'{model_names[model_name]} - Feature Importance\n(Density vs Viscosity)')
                axes[idx].set_xlabel('Features')
                axes[idx].set_ylabel('Importance Score')
                axes[idx].set_xticks(x_pos)
                axes[idx].set_xticklabels(feature_names)
                axes[idx].legend()
                axes[idx].grid(True, alpha=0.3)

                # Add value labels on bars
                for bar in bars1:
                    height = bar.get_height()
                    axes[idx].text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                                   f'{height:.3f}', ha='center', va='bottom', fontsize=9)

                for bar in bars2:
                    height = bar.get_height()
                    axes[idx].text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                                   f'{height:.3f}', ha='center', va='bottom', fontsize=9)

                # Set y-axis limit to accommodate labels
                max_importance = max(max(importances_rho), max(importances_eta))
                axes[idx].set_ylim(0, max_importance * 1.15)

    # Hide empty subplots
    for i in range(2):
        if i >= len(tree_models) or tree_models[i] not in all_results:
            axes[i].set_visible(False)

    plt.tight_layout()
    plt.savefig('D:/E/Atomic_Force_Microscope/code/results/11_12/figures/feature_importance.png', dpi=300,
                bbox_inches='tight')
    plt.show()

    # 打印特征重要性表格
    print("\nFeature Importance Table:")
    print("-" * 60)
    for model_name in tree_models:
        if model_name in all_results:
            print(f"\n{model_names[model_name]} - Density:")
            importances_rho = all_results[model_name]['rho']['model'].feature_importances_
            for i, feature in enumerate(['f1', 'f2', 'f3']):
                print(f"  {feature}: {importances_rho[i]:.4f}")

            print(f"{model_names[model_name]} - Viscosity:")
            importances_eta = all_results[model_name]['eta']['model'].feature_importances_
            for i, feature in enumerate(['f1', 'f2', 'f3']):
                print(f"  {feature}: {importances_eta[i]:.4f}")

def plot_residual_analysis(all_results):
    """4. Residual Analysis Plot"""
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))

    for idx, (model_name, results) in enumerate(all_results.items()):
        # Density prediction residuals
        y_true_rho = results['rho']['y_true']
        y_pred_rho = results['rho']['y_pred']
        residuals_rho = y_true_rho - y_pred_rho

        axes[0, idx].scatter(y_pred_rho, residuals_rho, alpha=0.6, color=model_colors[model_name])
        axes[0, idx].axhline(y=0, color='red', linestyle='--', alpha=0.8)
        axes[0, idx].set_xlabel('Predicted ρ(kg/m³)')
        axes[0, idx].set_ylabel('Residuals')
        axes[0, idx].set_title(f'{model_names[model_name]} - Density Residuals')
        axes[0, idx].grid(True, alpha=0.3)

        # Viscosity prediction residuals
        y_true_eta = results['eta']['y_true']
        y_pred_eta = results['eta']['y_pred']
        residuals_eta = y_true_eta - y_pred_eta

        axes[1, idx].scatter(y_pred_eta, residuals_eta, alpha=0.6, color=model_colors[model_name])
        axes[1, idx].axhline(y=0, color='red', linestyle='--', alpha=0.8)
        axes[1, idx].set_xlabel('Predicted η(Pa.s)')
        axes[1, idx].set_ylabel('Residuals')
        axes[1, idx].set_title(f'{model_names[model_name]} - Viscosity Residuals')
        axes[1, idx].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('D:/E/Atomic_Force_Microscope/code/results/11_12/figures/residual_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_error_distribution(all_results):
    """5. Prediction Error Distribution Histogram"""
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))

    for idx, (model_name, results) in enumerate(all_results.items()):
        # Density prediction errors
        y_true_rho = results['rho']['y_true']
        y_pred_rho = results['rho']['y_pred']
        errors_rho = y_true_rho - y_pred_rho

        axes[0, idx].hist(errors_rho, bins=20, alpha=0.7, color=model_colors[model_name], edgecolor='black')
        axes[0, idx].axvline(x=0, color='red', linestyle='--', alpha=0.8)
        axes[0, idx].set_xlabel('Prediction Error')
        axes[0, idx].set_ylabel('Frequency')
        axes[0, idx].set_title(f'{model_names[model_name]} - Density Residual Distribution')
        axes[0, idx].grid(True, alpha=0.3)

        # Add statistics
        mean_error = np.mean(errors_rho)
        std_error = np.std(errors_rho)
        axes[0, idx].text(0.05, 0.90, f'Mean: {mean_error:.3f}\nStd: {std_error:.3f}',
                          transform=axes[0, idx].transAxes,
                          bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

        # Viscosity prediction errors
        y_true_eta = results['eta']['y_true']
        y_pred_eta = results['eta']['y_pred']
        errors_eta = y_true_eta - y_pred_eta

        axes[1, idx].hist(errors_eta, bins=20, alpha=0.7, color=model_colors[model_name], edgecolor='black')
        axes[1, idx].axvline(x=0, color='red', linestyle='--', alpha=0.8)
        axes[1, idx].set_xlabel('Prediction Error')
        axes[1, idx].set_ylabel('Frequency')
        axes[1, idx].set_title(f'{model_names[model_name]} - Viscosity Residual Distribution')
        axes[1, idx].grid(True, alpha=0.3)

        # Add statistics
        mean_error = np.mean(errors_eta)
        std_error = np.std(errors_eta)
        axes[1, idx].text(0.05, 0.90, f'Mean: {mean_error:.3f}\nStd: {std_error:.3f}',
                          transform=axes[1, idx].transAxes,
                          bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    plt.tight_layout()
    plt.savefig('D:/E/Atomic_Force_Microscope/code/results/11_12/figures/error_distribution.png', dpi=300,
                bbox_inches='tight')
    plt.show()


def main():
    """Main function: Generate all comprehensive plots"""
    print("Starting to load model results...")
    all_results, data = load_model_results()

    print("Generating performance comparison plot...")
    plot_performance_comparison(all_results)

    print("Generating prediction vs actual plot...")
    plot_prediction_vs_actual(all_results)

    print("Generating feature importance plot...")
    plot_feature_importance(all_results, data)

    print("Generating residual analysis plot...")
    plot_residual_analysis(all_results)

    print("Generating error distribution plot...")
    plot_error_distribution(all_results)

    print("All plots have been saved to: D:/E/Atomic_Force_Microscope/code/results/11_12/figures/")


if __name__ == "__main__":
    main()