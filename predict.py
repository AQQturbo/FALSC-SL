import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import StandardScaler


def load_models_and_predict():
    """加载训练好的模型并进行预测"""
    # 定义路径
    model_path = r""#change
    data_file = r""#change

    # 1. 加载数据
    print("正在加载数据...")
    try:
        df = pd.read_excel(data_file)
        print(f"数据加载成功，形状: {df.shape}")
        print(f"列名: {df.columns.tolist()}")
    except Exception as e:
        print(f"数据加载失败: {e}")
        return None

    # 2. 提取前三列数据作为输入特征
    if len(df.columns) < 3:
        print("数据列数不足3列")
        return None

    #前三列是频率特征 f1, f2, f3
    X_input = df.iloc[:, :3].values
    print(f"输入数据形状: {X_input.shape}")
    print(f"输入数据统计:")
    print(f"  f1: [{X_input[:, 0].min():.3f}, {X_input[:, 0].max():.3f}]")
    print(f"  f2: [{X_input[:, 1].min():.3f}, {X_input[:, 1].max():.3f}]")
    print(f"  f3: [{X_input[:, 2].min():.3f}, {X_input[:, 2].max():.3f}]")

    # 3. 加载标准化器
    print("\n正在加载数据标准化器...")
    try:
        scaler = joblib.load(os.path.join(model_path, 'scaler.pkl'))
        X_scaled = scaler.transform(X_input)
        print("数据标准化完成")
    except Exception as e:
        print(f"标准化器加载失败: {e}")
        # 如果标准化器加载失败，使用简单标准化
        print("使用基于当前数据的简单标准化...")
        X_scaled = (X_input - X_input.mean(axis=0)) / (X_input.std(axis=0) + 1e-8)

    # 4. 定义要加载的模型
    models_to_load = {
        'xgb_eta': 'xgb_eta_model.pkl',
        'xgb_rho': 'xgb_rho_model.pkl',
        'rf_eta': 'rf_eta_model.pkl',
        'rf_rho': 'rf_rho_model.pkl',
        'svr_eta': 'svr_eta_model.pkl',
        'svr_rho': 'svr_rho_model.pkl',
        'knn_eta': 'knn_eta_model.pkl',
        'knn_rho': 'knn_rho_model.pkl'
    }

    # 5. 加载模型并进行预测
    print("\n开始加载模型并进行预测...")
    predictions = {}

    for model_name, model_file in models_to_load.items():
        model_path_full = os.path.join(model_path, model_file)
        if not os.path.exists(model_path_full):
            print(f"模型文件不存在: {model_file}")
            continue

        try:
            # 加载模型
            model = joblib.load(model_path_full)

            # 进行预测
            y_pred = model.predict(X_scaled)
            predictions[model_name] = y_pred

            # 打印预测结果统计
            if 'eta' in model_name:
                print(f"{model_name}: η预测范围 [{y_pred.min():.6f}, {y_pred.max():.6f}]")
            else:
                print(f"{model_name}: ρ预测范围 [{y_pred.min():.3f}, {y_pred.max():.3f}]")

        except Exception as e:
            print(f"{model_name} 加载或预测失败: {e}")
            continue

    if not predictions:
        print("所有模型加载都失败了！")
        return None

    # 6. 将预测结果添加到DataFrame
    print("\n将预测结果添加到数据表中...")

    # 添加单个模型的预测结果
    for model_name, pred_values in predictions.items():
        col_name = f"pred_{model_name}"
        df[col_name] = pred_values
        print(f"已添加列: {col_name}")

    # 7. 计算集成预测结果（多个模型的平均值）
    print("\n计算集成预测结果...")

    # η的集成预测
    eta_models = [k for k in predictions.keys() if 'eta' in k]
    if len(eta_models) >= 2:
        eta_predictions = [predictions[model] for model in eta_models]
        df['pred_eta_ensemble'] = np.mean(eta_predictions, axis=0)
        print(f"已添加η集成预测 (基于{len(eta_models)}个模型)")

        # 计算各个模型预测的标准差，评估预测一致性
        df['pred_eta_std'] = np.std(eta_predictions, axis=0)
        print("已添加η预测标准差")

    # ρ的集成预测
    rho_models = [k for k in predictions.keys() if 'rho' in k]
    if len(rho_models) >= 2:
        rho_predictions = [predictions[model] for model in rho_models]
        df['pred_rho_ensemble'] = np.mean(rho_predictions, axis=0)
        print(f"已添加ρ集成预测 (基于{len(rho_models)}个模型)")

        # 计算各个模型预测的标准差
        df['pred_rho_std'] = np.std(rho_predictions, axis=0)
        print("已添加ρ预测标准差")

    # 8. 保存结果
    output_file = r"D:\E\Atomic_Force_Microscope\code\first\code\3D_with_predictions.xlsx"
    try:
        df.to_excel(output_file, index=False)
        print(f"\n预测完成！结果已保存到: {output_file}")
        print(f"最终数据表形状: {df.shape}")

        # 显示新增的预测列
        new_cols = [col for col in df.columns if col.startswith('pred_')]
        print(f"新增的预测列 ({len(new_cols)}个):")
        for col in new_cols:
            print(f"  - {col}")

    except Exception as e:
        print(f"保存结果失败: {e}")
        # 即使保存失败，也返回结果
        return df

    return df


def analyze_predictions(df):
    """分析预测结果的统计信息"""
    if df is None:
        return

    print("\n" + "=" * 60)
    print("预测结果详细分析")
    print("=" * 60)

    # 获取所有预测列
    pred_cols = [col for col in df.columns if col.startswith('pred_')]

    # 分析η预测
    eta_cols = [col for col in pred_cols if 'eta' in col and 'std' not in col]
    if eta_cols:
        print("\nη(Pa.s) 预测结果统计:")
        print("-" * 50)
        for col in eta_cols:
            values = df[col]
            print(f"{col:<20}: [{values.min():.6f}, {values.max():.6f}] 均值: {values.mean():.6f}")

    # 分析ρ预测
    rho_cols = [col for col in pred_cols if 'rho' in col and 'std' not in col]
    if rho_cols:
        print("\nρ(kg/m³) 预测结果统计:")
        print("-" * 50)
        for col in rho_cols:
            values = df[col]
            print(f"{col:<20}: [{values.min():.3f}, {values.max():.3f}] 均值: {values.mean():.3f}")

    # 分析预测一致性（标准差）
    std_cols = [col for col in pred_cols if 'std' in col]
    if std_cols:
        print("\n预测一致性分析 (标准差越小表示模型间预测越一致):")
        print("-" * 50)
        for col in std_cols:
            std_values = df[col]
            print(f"{col:<15}: 平均标准差 {std_values.mean():.6f}")


def create_summary_report(df):
    """创建预测结果摘要报告"""
    if df is None:
        return

    # 创建摘要DataFrame
    summary_data = []

    # 收集所有预测列的信息
    pred_cols = [col for col in df.columns if col.startswith('pred_') and 'std' not in col]

    for col in pred_cols:
        values = df[col]
        if 'eta' in col:
            unit = 'Pa.s'
        else:
            unit = 'kg/m³'

        summary_data.append({
            '预测模型': col.replace('pred_', ''),
            '参数': 'η' if 'eta' in col else 'ρ',
            '单位': unit,
            '最小值': values.min(),
            '最大值': values.max(),
            '平均值': values.mean(),
            '标准差': values.std()
        })

    summary_df = pd.DataFrame(summary_data)

    # 保存摘要报告
    summary_file = r"D:\E\Atomic_Force_Microscope\code\first\code\prediction_summary.xlsx"
    summary_df.to_excel(summary_file, index=False)
    print(f"\n预测摘要报告已保存到: {summary_file}")

    return summary_df


# 执行主函数
if __name__ == "__main__":
    print("开始模型预测流程...")
    print("=" * 60)

    # 执行预测
    result_df = load_models_and_predict()

    if result_df is not None:
        # 分析预测结果
        analyze_predictions(result_df)

        # 创建摘要报告
        summary = create_summary_report(result_df)

        # 显示前几行结果
        print("\n前5行预测结果预览:")
        print("=" * 60)
        pred_cols = [col for col in result_df.columns if col.startswith('pred_')]
        if pred_cols:
            # 显示原始前三列和预测结果
            display_cols = list(result_df.columns[:3]) + pred_cols
            print(result_df[display_cols].head())
        else:
            print("没有找到预测列")

        print("\n预测流程完成！")
    else:
        print("预测过程失败，请检查模型文件和数据文件")