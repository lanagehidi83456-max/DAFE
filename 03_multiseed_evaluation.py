#!/usr/bin/env python3
"""
多种子稳健评估 - 所有数据增强方法
使用多个随机种子确保结果稳定
"""

import pandas as pd
import numpy as np
import os
import warnings
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

warnings.filterwarnings('ignore')

# 基础路径
BASE_PATH = '.'
TEST_DATA_PATH = os.path.join(BASE_PATH, 'smote/data/test.csv')

# 数据增强方法及其训练数据路径
DATA_METHODS = {
    'Smote': os.path.join(BASE_PATH, 'smote/data/combined_train.csv'),
    'CtGan': os.path.join(BASE_PATH, 'CTGAN/balanced_avoid_data.csv'),
    'AdaSyn': os.path.join(BASE_PATH, 'adasyn/data/combined_train.csv'),
    'TabDiff': os.path.join(BASE_PATH, 'TabDiff/tabdiff/result/avoid/learnable_schedule/1988/samples.csv')
}

# 随机种子列表
RANDOM_SEEDS = [42, 123, 456, 789, 1024]

def load_and_prepare_data(train_path, test_path):
    """加载并准备数据"""
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    target_col = train_df.columns[-1]

    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col]

    # 编码分类特征
    for col in X_train.columns:
        if X_train[col].dtype == 'object':
            le = LabelEncoder()
            combined = pd.concat([X_train[col], X_test[col]]).astype(str)
            le.fit(combined)
            X_train[col] = le.transform(X_train[col].astype(str))
            X_test[col] = le.transform(X_test[col].astype(str))

    # 编码目标变量
    target_le = LabelEncoder()
    combined_y = pd.concat([y_train, y_test]).astype(str)
    target_le.fit(combined_y)
    y_train = target_le.transform(y_train.astype(str))
    y_test = target_le.transform(y_test.astype(str))

    return X_train.values, y_train, X_test.values, y_test

def get_models(seed):
    """使用贝叶斯优化后的最优参数创建模型"""
    return {
        'LR': LogisticRegression(random_state=seed, max_iter=3231, solver='liblinear',
                                  C=0.0945, penalty='l2', class_weight=None),
        'DT': DecisionTreeClassifier(random_state=seed, max_depth=16, min_samples_split=16,
                                      min_samples_leaf=9, max_features='log2',
                                      class_weight='balanced', criterion='gini'),
        'RF': RandomForestClassifier(n_estimators=237, random_state=seed, max_depth=14,
                                      min_samples_split=11, min_samples_leaf=1,
                                      max_features='sqrt', class_weight='balanced', n_jobs=-1),
        'XGB': XGBClassifier(n_estimators=148, random_state=seed, max_depth=10,
                              learning_rate=0.0353, min_child_weight=5, subsample=0.824,
                              colsample_bytree=0.780, gamma=0.095, reg_alpha=0.591,
                              reg_lambda=0.549, eval_metric='mlogloss'),
        'SVM': SVC(kernel='rbf', random_state=seed, probability=True, gamma='scale',
                   C=0.986, class_weight=None, max_iter=10000)
    }

def evaluate_method(method_name, train_path, test_path, seeds=RANDOM_SEEDS):
    """评估单个数据增强方法"""
    X_train, y_train, X_test, y_test = load_and_prepare_data(train_path, test_path)
    n_classes = len(np.unique(y_train))

    results = {model: {'auc': [], 'acc': [], 'f1': []} for model in ['LR', 'DT', 'RF', 'XGB', 'SVM']}

    for seed in seeds:
        models = get_models(seed)
        for model_name, model in models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)

            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='weighted')
            try:
                auc = roc_auc_score(y_test, y_proba, multi_class='ovr')
            except:
                auc = acc

            results[model_name]['auc'].append(auc)
            results[model_name]['acc'].append(acc)
            results[model_name]['f1'].append(f1)

    # 计算均值和标准差
    summary = {}
    for model_name, metrics in results.items():
        summary[model_name] = {
            'auc_mean': np.mean(metrics['auc']),
            'auc_std': np.std(metrics['auc']),
            'acc_mean': np.mean(metrics['acc']),
            'acc_std': np.std(metrics['acc']),
            'f1_mean': np.mean(metrics['f1']),
            'f1_std': np.std(metrics['f1'])
        }

    return summary

def main():
    print("=" * 80)
    print("多种子稳健评估 - 所有数据增强方法（5个随机种子）")
    print("=" * 80 + "\n")

    all_results = {}

    for method_name, train_path in DATA_METHODS.items():
        print(f"\n{'='*40}")
        print(f"评估: {method_name}")
        print(f"数据路径: {train_path}")
        print(f"{'='*40}")

        summary = evaluate_method(method_name, train_path, TEST_DATA_PATH)
        all_results[method_name] = summary

        for model_name, metrics in summary.items():
            print(f"  {model_name}: AUC={metrics['auc_mean']:.4f}±{metrics['auc_std']:.4f}, "
                  f"Acc={metrics['acc_mean']:.4f}±{metrics['acc_std']:.4f}, "
                  f"F1={metrics['f1_mean']:.4f}±{metrics['f1_std']:.4f}")

    # 汇总比较
    print("\n" + "=" * 80)
    print("最终比较汇总（按最佳模型 AUC）")
    print("=" * 80)

    comparison = []
    for method_name, summary in all_results.items():
        best_model = max(summary.items(), key=lambda x: x[1]['auc_mean'])
        comparison.append({
            'Method': method_name,
            'Best_Model': best_model[0],
            'AUC_Mean': best_model[1]['auc_mean'],
            'AUC_Std': best_model[1]['auc_std'],
            'Acc_Mean': best_model[1]['acc_mean'],
            'F1_Mean': best_model[1]['f1_mean']
        })

    comparison_df = pd.DataFrame(comparison)
    comparison_df = comparison_df.sort_values('AUC_Mean', ascending=False)
    print(comparison_df.to_string(index=False))

    # 保存详细结果
    detailed_rows = []
    for method_name, summary in all_results.items():
        for model_name, metrics in summary.items():
            detailed_rows.append({
                'Method': method_name,
                'Model': model_name,
                'AUC_Mean': metrics['auc_mean'],
                'AUC_Std': metrics['auc_std'],
                'Accuracy_Mean': metrics['acc_mean'],
                'Accuracy_Std': metrics['acc_std'],
                'F1_Mean': metrics['f1_mean'],
                'F1_Std': metrics['f1_std']
            })

    detailed_df = pd.DataFrame(detailed_rows)
    output_path = os.path.join(BASE_PATH, 'results_reproduced/robust_comparison.csv')
    detailed_df.to_csv(output_path, index=False)
    print(f"\n详细结果已保存至: {output_path}")

    # 创建模型对比表
    print("\n" + "=" * 80)
    print("各模型 AUC 对比表")
    print("=" * 80)
    models = ['LR', 'DT', 'RF', 'XGB', 'SVM']
    print(f"{'Method':<10}", end='')
    for m in models:
        print(f"{m:>15}", end='')
    print()
    print("-" * 85)
    for method in ['Smote', 'AdaSyn', 'CtGan', 'TabDiff']:
        print(f"{method:<10}", end='')
        for m in models:
            auc = all_results[method][m]['auc_mean']
            std = all_results[method][m]['auc_std']
            print(f"{auc:.4f}±{std:.3f}".rjust(15), end='')
        print()

if __name__ == '__main__':
    main()
