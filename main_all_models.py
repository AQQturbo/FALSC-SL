import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib
import os
import sys
from datetime import datetime
from scipy import stats
import warnings

warnings.filterwarnings('ignore')

# 设置中文字体和期刊风格
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# 创建保存结果的文件夹
results_dir = ""#change
figures_dir = os.path.join(results_dir, "figures")
models_dir = os.path.join(results_dir, "models")

for directory in [results_dir, figures_dir, models_dir]:
    if not os.path.exists(directory):
        os.makedirs(directory)


# 重定向输出到文件
class Logger(object):
    def __init__(self, filename="output.log"):
        self.terminal = sys.stdout
        self.log = open(os.path.join(results_dir, filename), "a", encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        pass


sys.stdout = Logger(f"output_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")


def load_and_preprocess_data():
    """加载并预处理数据"""
    print("正在加载数据...")
    data_f = pd.read_csv('D:/E/Atomic_Force_Microscope/f1_f2_f3.csv')

    # 创建新DataFrame并重命名列
    data = pd.DataFrame()
    data['η(Pa.s)'] = data_f['yita']
    data['ρ(kg/m^3)'] = data_f['rou']
    data['f1'] = data_f['f1_value']
    data['f2'] = data_f['f2_value']
    data['f3'] = data_f['f3_value']

    print("数据前五行:")
    print(data.head())
    print("\n数据描述统计:")
    print(data.describe())

    return data


def split_data(X, y, test_size=0.3, val_size=0.5, random_state=42):
    """
    划分数据为训练集、验证集和测试集
    70% : 15% : 15%
    """
    # 首先分出训练集 (70%) 和临时集 (30%)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # 将临时集分为验证集和测试集 (各50%，即整体的15%)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=val_size, random_state=random_state
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def train_xgboost():
    """训练XGBoost模型"""
    print("\n" + "=" * 50)
    print("训练XGBoost模型")
    print("=" * 50)

    data = load_and_preprocess_data()

    # 划分特征和目标变量
    X = data[['f1', 'f2', 'f3']]
    y_rho = data['ρ(kg/m^3)']
    y_eta = data['η(Pa.s)']

    # 数据标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 划分数据集
    X_train_rho, X_val_rho, X_test_rho, y_train_rho, y_val_rho, y_test_rho = split_data(
        X_scaled, y_rho
    )
    X_train_eta, X_val_eta, X_test_eta, y_train_eta, y_val_eta, y_test_eta = split_data(
        X_scaled, y_eta
    )

    # 保存标准化器
    joblib.dump(scaler, os.path.join(models_dir, 'scaler.pkl'))

    results = {}

    # 训练密度预测模型
    print("\n训练密度预测模型...")
    xgb_rho = XGBRegressor(random_state=42, n_jobs=-1)

    param_grid_xgb = {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 6, 9],
        'learning_rate': [0.01, 0.1, 0.2],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0]
    }

    grid_search_xgb_rho = GridSearchCV(
        xgb_rho, param_grid_xgb, cv=5, scoring='neg_mean_squared_error', n_jobs=-1
    )
    grid_search_xgb_rho.fit(X_train_rho, y_train_rho)

    best_xgb_rho = grid_search_xgb_rho.best_estimator_
    print(f"最佳参数(密度预测): {grid_search_xgb_rho.best_params_}")

    # 在验证集上评估
    y_val_pred_rho = best_xgb_rho.predict(X_val_rho)
    r2_val_rho = r2_score(y_val_rho, y_val_pred_rho)
    print(f"验证集R²分数(密度): {r2_val_rho:.4f}")

    # 在测试集上最终评估
    y_test_pred_rho = best_xgb_rho.predict(X_test_rho)
    r2_test_rho = r2_score(y_test_rho, y_test_pred_rho)
    print(f"测试集R²分数(密度): {r2_test_rho:.4f}")
    mse_rho = mean_squared_error(y_test_rho, y_test_pred_rho)
    rmse_rho = np.sqrt(mse_rho)
    mae_rho = mean_absolute_error(y_test_rho, y_test_pred_rho)
    print(f"测试集R²分数(密度): {r2_test_rho:.4f}")
    print(f"测试集MSE(密度): {mse_rho:.4f}")
    print(f"测试集RMSE(密度): {rmse_rho:.4f}")
    print(f"测试集MAE(密度): {mae_rho:.4f}")

    # 训练黏度预测模型
    print("\n训练黏度预测模型...")
    xgb_eta = XGBRegressor(random_state=42, n_jobs=-1)

    grid_search_xgb_eta = GridSearchCV(
        xgb_eta, param_grid_xgb, cv=5, scoring='neg_mean_squared_error', n_jobs=-1
    )
    grid_search_xgb_eta.fit(X_train_eta, y_train_eta)

    best_xgb_eta = grid_search_xgb_eta.best_estimator_
    print(f"最佳参数(黏度预测): {grid_search_xgb_eta.best_params_}")

    # 在验证集上评估
    y_val_pred_eta = best_xgb_eta.predict(X_val_eta)
    r2_val_eta = r2_score(y_val_eta, y_val_pred_eta)
    print(f"验证集R²分数(黏度): {r2_val_eta:.4f}")

    # 在测试集上最终评估
    y_test_pred_eta = best_xgb_eta.predict(X_test_eta)
    r2_test_eta = r2_score(y_test_eta, y_test_pred_eta)
    print(f"测试集R²分数(黏度): {r2_test_eta:.4f}")
    mse_eta = mean_squared_error(y_test_eta, y_test_pred_eta)
    rmse_eta = np.sqrt(mse_eta)
    mae_eta = mean_absolute_error(y_test_eta, y_test_pred_eta)
    print(f"测试集R²分数(黏度): {r2_test_eta:.4f}")
    print(f"测试集MSE(黏度): {mse_eta:.4f}")
    print(f"测试集RMSE(黏度): {rmse_eta:.4f}")
    print(f"测试集MAE(黏度): {mae_eta:.4f}")

    # 保存结果
    results['xgb'] = {
        'rho': {
            'model': best_xgb_rho,
            'y_true': y_test_rho,
            'y_pred': y_test_pred_rho,
            'r2': r2_test_rho
        },
        'eta': {
            'model': best_xgb_eta,
            'y_true': y_test_eta,
            'y_pred': y_test_pred_eta,
            'r2': r2_test_eta
        }
    }

    # 保存模型
    joblib.dump(best_xgb_rho, os.path.join(models_dir, 'xgb_rho_model.pkl'))
    joblib.dump(best_xgb_eta, os.path.join(models_dir, 'xgb_eta_model.pkl'))

    return results


def train_random_forest():
    """训练随机森林模型"""
    print("\n" + "=" * 50)
    print("训练随机森林模型")
    print("=" * 50)

    data = load_and_preprocess_data()

    X = data[['f1', 'f2', 'f3']]
    y_rho = data['ρ(kg/m^3)']
    y_eta = data['η(Pa.s)']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 划分数据集
    X_train_rho, X_val_rho, X_test_rho, y_train_rho, y_val_rho, y_test_rho = split_data(
        X_scaled, y_rho
    )
    X_train_eta, X_val_eta, X_test_eta, y_train_eta, y_val_eta, y_test_eta = split_data(
        X_scaled, y_eta
    )

    results = {}

    # 随机森林参数网格
    param_grid_rf = {
        'n_estimators': [100, 200, 300],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10]
    }

    # 训练密度预测模型
    print("\n训练密度预测模型...")
    rf_rho = RandomForestRegressor(random_state=42, n_jobs=-1)

    grid_search_rf_rho = GridSearchCV(
        rf_rho, param_grid_rf, cv=5, scoring='neg_mean_squared_error', n_jobs=-1
    )
    grid_search_rf_rho.fit(X_train_rho, y_train_rho)

    best_rf_rho = grid_search_rf_rho.best_estimator_
    print(f"最佳参数(密度预测): {grid_search_rf_rho.best_params_}")

    y_test_pred_rho = best_rf_rho.predict(X_test_rho)
    r2_test_rho = r2_score(y_test_rho, y_test_pred_rho)
    print(f"测试集R²分数(密度): {r2_test_rho:.4f}")
    mse_rho = mean_squared_error(y_test_rho, y_test_pred_rho)
    rmse_rho = np.sqrt(mse_rho)
    mae_rho = mean_absolute_error(y_test_rho, y_test_pred_rho)
    print(f"测试集R²分数(密度): {r2_test_rho:.4f}")
    print(f"测试集MSE(密度): {mse_rho:.4f}")
    print(f"测试集RMSE(密度): {rmse_rho:.4f}")
    print(f"测试集MAE(密度): {mae_rho:.4f}")

    # 训练黏度预测模型
    print("\n训练黏度预测模型...")
    rf_eta = RandomForestRegressor(random_state=42, n_jobs=-1)

    grid_search_rf_eta = GridSearchCV(
        rf_eta, param_grid_rf, cv=5, scoring='neg_mean_squared_error', n_jobs=-1
    )
    grid_search_rf_eta.fit(X_train_eta, y_train_eta)

    best_rf_eta = grid_search_rf_eta.best_estimator_
    print(f"最佳参数(黏度预测): {grid_search_rf_eta.best_params_}")

    y_test_pred_eta = best_rf_eta.predict(X_test_eta)
    r2_test_eta = r2_score(y_test_eta, y_test_pred_eta)
    print(f"测试集R²分数(黏度): {r2_test_eta:.4f}")
    mse_eta = mean_squared_error(y_test_eta, y_test_pred_eta)
    rmse_eta = np.sqrt(mse_eta)
    mae_eta = mean_absolute_error(y_test_eta, y_test_pred_eta)
    print(f"测试集R²分数(黏度): {r2_test_eta:.4f}")
    print(f"测试集MSE(黏度): {mse_eta:.4f}")
    print(f"测试集RMSE(黏度): {rmse_eta:.4f}")
    print(f"测试集MAE(黏度): {mae_eta:.4f}")

    # 保存结果
    results['rf'] = {
        'rho': {
            'model': best_rf_rho,
            'y_true': y_test_rho,
            'y_pred': y_test_pred_rho,
            'r2': r2_test_rho
        },
        'eta': {
            'model': best_rf_eta,
            'y_true': y_test_eta,
            'y_pred': y_test_pred_eta,
            'r2': r2_test_eta
        }
    }

    # 保存模型
    joblib.dump(best_rf_rho, os.path.join(models_dir, 'rf_rho_model.pkl'))
    joblib.dump(best_rf_eta, os.path.join(models_dir, 'rf_eta_model.pkl'))

    return results


def train_knn():
    """训练KNN模型"""
    print("\n" + "=" * 50)
    print("训练KNN模型")
    print("=" * 50)

    data = load_and_preprocess_data()

    X = data[['f1', 'f2', 'f3']]
    y_rho = data['ρ(kg/m^3)']
    y_eta = data['η(Pa.s)']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 划分数据集
    X_train_rho, X_val_rho, X_test_rho, y_train_rho, y_val_rho, y_test_rho = split_data(
        X_scaled, y_rho
    )
    X_train_eta, X_val_eta, X_test_eta, y_train_eta, y_val_eta, y_test_eta = split_data(
        X_scaled, y_eta
    )

    results = {}

    # KNN参数网格
    param_grid_knn = {
        'n_neighbors': [3, 5, 7, 9, 11],
        'weights': ['uniform', 'distance'],
        'p': [1, 2]
    }

    # 训练密度预测模型
    print("\n训练密度预测模型...")
    knn_rho = KNeighborsRegressor(n_jobs=-1)

    grid_search_knn_rho = GridSearchCV(
        knn_rho, param_grid_knn, cv=5, scoring='neg_mean_squared_error', n_jobs=-1
    )
    grid_search_knn_rho.fit(X_train_rho, y_train_rho)

    best_knn_rho = grid_search_knn_rho.best_estimator_
    print(f"最佳参数(密度预测): {grid_search_knn_rho.best_params_}")

    y_test_pred_rho = best_knn_rho.predict(X_test_rho)
    r2_test_rho = r2_score(y_test_rho, y_test_pred_rho)
    print(f"测试集R²分数(密度): {r2_test_rho:.4f}")
    mse_rho = mean_squared_error(y_test_rho, y_test_pred_rho)
    rmse_rho = np.sqrt(mse_rho)
    mae_rho = mean_absolute_error(y_test_rho, y_test_pred_rho)
    print(f"测试集R²分数(密度): {r2_test_rho:.4f}")
    print(f"测试集MSE(密度): {mse_rho:.4f}")
    print(f"测试集RMSE(密度): {rmse_rho:.4f}")
    print(f"测试集MAE(密度): {mae_rho:.4f}")

    # 训练黏度预测模型
    print("\n训练黏度预测模型...")
    knn_eta = KNeighborsRegressor(n_jobs=-1)

    grid_search_knn_eta = GridSearchCV(
        knn_eta, param_grid_knn, cv=5, scoring='neg_mean_squared_error', n_jobs=-1
    )
    grid_search_knn_eta.fit(X_train_eta, y_train_eta)

    best_knn_eta = grid_search_knn_eta.best_estimator_
    print(f"最佳参数(黏度预测): {grid_search_knn_eta.best_params_}")

    y_test_pred_eta = best_knn_eta.predict(X_test_eta)
    r2_test_eta = r2_score(y_test_eta, y_test_pred_eta)
    print(f"测试集R²分数(黏度): {r2_test_eta:.4f}")
    mse_eta = mean_squared_error(y_test_eta, y_test_pred_eta)
    rmse_eta = np.sqrt(mse_eta)
    mae_eta = mean_absolute_error(y_test_eta, y_test_pred_eta)
    print(f"测试集R²分数(黏度): {r2_test_eta:.4f}")
    print(f"测试集MSE(黏度): {mse_eta:.4f}")
    print(f"测试集RMSE(黏度): {rmse_eta:.4f}")
    print(f"测试集MAE(黏度): {mae_eta:.4f}")

    # 保存结果
    results['knn'] = {
        'rho': {
            'model': best_knn_rho,
            'y_true': y_test_rho,
            'y_pred': y_test_pred_rho,
            'r2': r2_test_rho
        },
        'eta': {
            'model': best_knn_eta,
            'y_true': y_test_eta,
            'y_pred': y_test_pred_eta,
            'r2': r2_test_eta
        }
    }

    # 保存模型
    joblib.dump(best_knn_rho, os.path.join(models_dir, 'knn_rho_model.pkl'))
    joblib.dump(best_knn_eta, os.path.join(models_dir, 'knn_eta_model.pkl'))

    return results




def train_svr():
    """训练SVR模型"""
    print("\n" + "=" * 50)
    print("训练SVR模型")
    print("=" * 50)

    data = load_and_preprocess_data()

    X = data[['f1', 'f2', 'f3']]
    y_rho = data['ρ(kg/m^3)']
    y_eta = data['η(Pa.s)']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 划分数据集
    X_train_rho, X_val_rho, X_test_rho, y_train_rho, y_val_rho, y_test_rho = split_data(
        X_scaled, y_rho
    )
    X_train_eta, X_val_eta, X_test_eta, y_train_eta, y_val_eta, y_test_eta = split_data(
        X_scaled, y_eta
    )

    print(f"\n数据集划分信息:")
    print(
        f"  密度预测 - 训练集: {X_train_rho.shape[0]} 样本, 验证集: {X_val_rho.shape[0]} 样本, 测试集: {X_test_rho.shape[0]} 样本")
    print(
        f"  黏度预测 - 训练集: {X_train_eta.shape[0]} 样本, 验证集: {X_val_eta.shape[0]} 样本, 测试集: {X_test_eta.shape[0]} 样本")

    results = {}

    # SVR参数网格
    '''param_grid_svr = {
        'C': [0.01, 0.1, 1, 10, 100],
        'gamma': [0.01, 0.1, 1, 10, 'scale', 'auto'],
        'kernel': ['rbf', 'linear', 'poly'],
        'epsilon': [0.1, 0.2]  # 添加epsilon参数
    }'''
    # SVR参数网格
    param_grid_svr = {
        'C': [100],
        'gamma': [0.1],
        'kernel': ['rbf'],
        'epsilon': [0.0001],  # 添加epsilon参数
        'tol':[1e-6,1e-5, 1e-4, 1e-3],
        'degree': [2, 3],  # 多项式核的阶数
        'cache_size':[1000]
    }

    # 添加参数网格信息输出
    print(f"\n参数网格搜索空间:")
    print(f"  C值: {param_grid_svr['C']}")
    print(f"  gamma值: {param_grid_svr['gamma']}")
    print(f"  核函数: {param_grid_svr['kernel']}")
    print(f"  epsilon值: {param_grid_svr['epsilon']}")
    total_combinations = len(param_grid_svr['C']) * len(param_grid_svr['gamma']) * len(param_grid_svr['kernel']) * len(
        param_grid_svr['epsilon'])
    print(f"  总参数组合数: {total_combinations}")
    print(f"  总训练轮数 (5折交叉验证): {total_combinations * 5}")

    # 训练密度预测模型
    print("\n训练密度预测模型...")

    svr_rho = SVR()


    grid_search_svr_rho = GridSearchCV(
        svr_rho, param_grid_svr, cv=5, scoring='neg_mean_squared_error', n_jobs=-1,verbose=2,
    )
    print("开始网格搜索...")
    grid_search_svr_rho.fit(X_train_rho, y_train_rho)

    best_svr_rho = grid_search_svr_rho.best_estimator_
    print(f"最佳参数(密度预测): {grid_search_svr_rho.best_params_}")

    y_test_pred_rho = best_svr_rho.predict(X_test_rho)
    r2_test_rho = r2_score(y_test_rho, y_test_pred_rho)
    print(f"测试集R²分数(密度): {r2_test_rho:.4f}")
    mse_rho = mean_squared_error(y_test_rho, y_test_pred_rho)
    rmse_rho = np.sqrt(mse_rho)
    mae_rho = mean_absolute_error(y_test_rho, y_test_pred_rho)
    print(f"测试集R²分数(密度): {r2_test_rho:.4f}")
    print(f"测试集MSE(密度): {mse_rho:.4f}")
    print(f"测试集RMSE(密度): {rmse_rho:.4f}")
    print(f"测试集MAE(密度): {mae_rho:.4f}")

    # 训练黏度预测模型
    print("\n训练黏度预测模型...")
    svr_eta = SVR()

    grid_search_svr_eta = GridSearchCV(
        svr_eta, param_grid_svr, cv=5, scoring='neg_mean_squared_error', n_jobs=-1
    )
    grid_search_svr_eta.fit(X_train_eta, y_train_eta)

    best_svr_eta = grid_search_svr_eta.best_estimator_
    print(f"最佳参数(黏度预测): {grid_search_svr_eta.best_params_}")

    y_test_pred_eta = best_svr_eta.predict(X_test_eta)
    r2_test_eta = r2_score(y_test_eta, y_test_pred_eta)
    print(f"测试集R²分数(黏度): {r2_test_eta:.4f}")
    y_test_pred_eta = best_svr_eta.predict(X_test_eta)
    r2_test_eta = r2_score(y_test_eta, y_test_pred_eta)
    # 添加以下指标计算
    mse_eta = mean_squared_error(y_test_eta, y_test_pred_eta)
    rmse_eta = np.sqrt(mse_eta)
    mae_eta = mean_absolute_error(y_test_eta, y_test_pred_eta)
    print(f"测试集R²分数(黏度): {r2_test_eta:.4f}")
    print(f"测试集MSE(黏度): {mse_eta:.4f}")
    print(f"测试集RMSE(黏度): {rmse_eta:.4f}")
    print(f"测试集MAE(黏度): {mae_eta:.4f}")

    # 保存结果
    results['svr'] = {
        'rho': {
            'model': best_svr_rho,
            'y_true': y_test_rho,
            'y_pred': y_test_pred_rho,
            'r2': r2_test_rho
        },
        'eta': {
            'model': best_svr_eta,
            'y_true': y_test_eta,
            'y_pred': y_test_pred_eta,
            'r2': r2_test_eta
        }
    }

    # 保存模型
    joblib.dump(best_svr_rho, os.path.join(models_dir, 'svr_rho_model.pkl'))
    joblib.dump(best_svr_eta, os.path.join(models_dir, 'svr_eta_model.pkl'))

    return results


def statistical_significance_test(all_results):
    """
    模型显著性差异检验
    使用配对t检验比较模型性能
    """
    print("\n" + "=" * 50)
    print("模型显著性差异检验")
    print("=" * 50)

    # 由于我们只有一个测试集，使用重采样方法（自助法）来估计性能分布
    n_bootstrap = 1000
    alpha = 0.05

    models = list(all_results.keys())
    n_models = len(models)

    # 为每个模型和目标变量创建性能存储
    bootstrap_scores_rho = {model: [] for model in models}
    bootstrap_scores_eta = {model: [] for model in models}

    for model in models:
        y_true_rho = all_results[model]['rho']['y_true']
        y_pred_rho = all_results[model]['rho']['y_pred']
        y_true_eta = all_results[model]['eta']['y_true']
        y_pred_eta = all_results[model]['eta']['y_pred']

        n_samples = len(y_true_rho)

        # 自助法重采样
        for _ in range(n_bootstrap):
            indices = np.random.choice(n_samples, n_samples, replace=True)
            y_true_bootstrap_rho = y_true_rho.iloc[indices] if hasattr(y_true_rho, 'iloc') else y_true_rho[indices]
            y_pred_bootstrap_rho = y_pred_rho[indices]
            y_true_bootstrap_eta = y_true_eta.iloc[indices] if hasattr(y_true_eta, 'iloc') else y_true_eta[indices]
            y_pred_bootstrap_eta = y_pred_eta[indices]

            r2_rho = r2_score(y_true_bootstrap_rho, y_pred_bootstrap_rho)
            r2_eta = r2_score(y_true_bootstrap_eta, y_pred_bootstrap_eta)

            bootstrap_scores_rho[model].append(r2_rho)
            bootstrap_scores_eta[model].append(r2_eta)

    # 执行配对t检验
    print("\n密度预测模型显著性检验 (配对t检验):")
    print("-" * 40)
    for i in range(n_models):
        for j in range(i + 1, n_models):
            model1, model2 = models[i], models[j]
            t_stat_rho, p_val_rho = stats.ttest_rel(
                bootstrap_scores_rho[model1], bootstrap_scores_rho[model2]
            )

            significance = "显著" if p_val_rho < alpha else "不显著"
            print(f"{model1} vs {model2}: t={t_stat_rho:.3f}, p={p_val_rho:.4f} ({significance})")

    print("\n黏度预测模型显著性检验 (配对t检验):")
    print("-" * 40)
    for i in range(n_models):
        for j in range(i + 1, n_models):
            model1, model2 = models[i], models[j]
            t_stat_eta, p_val_eta = stats.ttest_rel(
                bootstrap_scores_eta[model1], bootstrap_scores_eta[model2]
            )

            significance = "显著" if p_val_eta < alpha else "不显著"
            print(f"{model1} vs {model2}: t={t_stat_eta:.3f}, p={p_val_eta:.4f} ({significance})")

    return bootstrap_scores_rho, bootstrap_scores_eta


if __name__ == "__main__":
    # 训练所有模型
    all_results = {}

    all_results.update(train_xgboost())
    all_results.update(train_random_forest())
    all_results.update(train_knn())
    all_results.update(train_svr())

    # 执行显著性检验（可以注释掉）
    bootstrap_scores_rho, bootstrap_scores_eta = statistical_significance_test(all_results)

    # 恢复标准输出
    sys.stdout.log.close()
    sys.stdout = sys.stdout.terminal
    print("所有模型训练完成！结果已保存到指定文件夹")