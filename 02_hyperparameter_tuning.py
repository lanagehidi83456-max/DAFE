"""
超参数优化脚本
使用 sklearn 的 RandomizedSearchCV 进行调优（无需安装额外包）
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from scipy.stats import uniform, randint, loguniform
import json
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')


def load_training_data():
    """加载训练数据（使用最优 TabDiff 样本）"""
    # 读取最优 TabDiff 样本信息
    best_info_path = Path("optimization_results/best_tabdiff_sample.json")
    if best_info_path.exists():
        with open(best_info_path) as f:
            best_info = json.load(f)
        tabdiff_path = best_info['full_path']
        print(f"使用最优 TabDiff 样本: {best_info['best_file']}")
    else:
        tabdiff_path = "TabDiff/tabdiff/result/avoid/learnable_schedule/1988/samples.csv"
        print(f"使用默认 TabDiff 样本: 1988/samples.csv")

    # 加载数据
    syn_df = pd.read_csv(tabdiff_path)
    test_df = pd.read_csv("data/split_data/split_data/test.csv")

    target_column = "Highest Injury Severity"

    X_syn = syn_df.drop(columns=[target_column]).copy()
    y_syn = syn_df[target_column].copy()
    X_test = test_df.drop(columns=[target_column]).copy()

    # 编码分类特征
    categorical_cols = X_syn.select_dtypes(include=['object', 'category']).columns
    for col in categorical_cols:
        le = LabelEncoder()
        all_values = sorted(pd.concat([X_syn[col], X_test[col]]).astype(str).unique())
        le.fit(all_values)
        X_syn[col] = le.transform(X_syn[col].astype(str))

    # 编码目标变量
    le_target = LabelEncoder()
    y_test = test_df[target_column]
    all_target = sorted(pd.concat([y_syn, y_test]).astype(str).unique())
    le_target.fit(all_target)
    y_syn_encoded = le_target.transform(y_syn.astype(str))

    # 70% 作为训练集
    train_size = int(len(X_syn) * 0.7)
    X_train = X_syn.iloc[:train_size]
    y_train = y_syn_encoded[:train_size]

    # 标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    print(f"训练集大小: {X_train.shape}")

    return X_train, y_train, X_train_scaled


def optimize_models(X_train, y_train, X_train_scaled, n_iter=50):
    """优化所有模型"""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_params = {}
    best_scores = {}

    # 1. Logistic Regression
    print("\n优化 LR...")
    lr_params = {
        'C': loguniform(0.01, 10),
        'penalty': ['l1', 'l2'],
        'max_iter': randint(500, 5000),
        'class_weight': [None, 'balanced']
    }
    lr = LogisticRegression(solver='liblinear', random_state=42)
    lr_search = RandomizedSearchCV(lr, lr_params, n_iter=n_iter, cv=cv,
                                   scoring='f1_weighted', random_state=42, n_jobs=-1)
    lr_search.fit(X_train_scaled, y_train)
    best_params['LR'] = lr_search.best_params_
    best_scores['LR'] = lr_search.best_score_
    print(f"  最优 F1: {lr_search.best_score_:.4f}")

    # 2. Decision Tree
    print("\n优化 DT...")
    dt_params = {
        'max_depth': randint(3, 50),
        'min_samples_split': randint(2, 30),
        'min_samples_leaf': randint(1, 20),
        'criterion': ['gini', 'entropy'],
        'max_features': [None, 'sqrt', 'log2'],
        'class_weight': [None, 'balanced']
    }
    dt = DecisionTreeClassifier(random_state=42)
    dt_search = RandomizedSearchCV(dt, dt_params, n_iter=n_iter, cv=cv,
                                   scoring='f1_weighted', random_state=42, n_jobs=-1)
    dt_search.fit(X_train, y_train)
    best_params['DT'] = dt_search.best_params_
    best_scores['DT'] = dt_search.best_score_
    print(f"  最优 F1: {dt_search.best_score_:.4f}")

    # 3. Random Forest
    print("\n优化 RF...")
    rf_params = {
        'n_estimators': randint(50, 500),
        'max_depth': randint(3, 30),
        'min_samples_split': randint(2, 20),
        'min_samples_leaf': randint(1, 15),
        'max_features': ['sqrt', 'log2', None],
        'class_weight': [None, 'balanced']
    }
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)
    rf_search = RandomizedSearchCV(rf, rf_params, n_iter=n_iter, cv=cv,
                                   scoring='f1_weighted', random_state=42, n_jobs=-1)
    rf_search.fit(X_train, y_train)
    best_params['RF'] = rf_search.best_params_
    best_scores['RF'] = rf_search.best_score_
    print(f"  最优 F1: {rf_search.best_score_:.4f}")

    # 4. XGBoost
    print("\n优化 XGB...")
    xgb_params = {
        'n_estimators': randint(50, 500),
        'max_depth': randint(3, 15),
        'learning_rate': loguniform(0.01, 0.3),
        'min_child_weight': randint(1, 20),
        'subsample': uniform(0.6, 0.4),
        'colsample_bytree': uniform(0.6, 0.4),
        'gamma': uniform(0, 1),
        'reg_alpha': uniform(0, 1),
        'reg_lambda': uniform(0, 2)
    }
    xgb = XGBClassifier(random_state=42, eval_metric='mlogloss', use_label_encoder=False)
    xgb_search = RandomizedSearchCV(xgb, xgb_params, n_iter=n_iter, cv=cv,
                                    scoring='f1_weighted', random_state=42, n_jobs=-1)
    xgb_search.fit(X_train, y_train)
    best_params['XGB'] = xgb_search.best_params_
    best_scores['XGB'] = xgb_search.best_score_
    print(f"  最优 F1: {xgb_search.best_score_:.4f}")

    # 5. SVM
    print("\n优化 SVM...")
    svm_params = {
        'C': loguniform(0.1, 20),
        'gamma': ['scale', 'auto'],
        'class_weight': [None, 'balanced']
    }
    svm = SVC(kernel='rbf', probability=True, random_state=42, max_iter=10000)
    svm_search = RandomizedSearchCV(svm, svm_params, n_iter=min(n_iter, 20), cv=cv,
                                    scoring='f1_weighted', random_state=42, n_jobs=-1)
    svm_search.fit(X_train_scaled, y_train)
    best_params['SVM'] = svm_search.best_params_
    best_scores['SVM'] = svm_search.best_score_
    print(f"  最优 F1: {svm_search.best_score_:.4f}")

    return best_params, best_scores


def main():
    print("=" * 80)
    print("超参数优化")
    print(f"运行时间: {datetime.now().isoformat()}")
    print("=" * 80)

    # 加载数据
    X_train, y_train, X_train_scaled = load_training_data()

    # 运行优化
    best_params, best_scores = optimize_models(X_train, y_train, X_train_scaled, n_iter=50)

    # 保存结果
    output_dir = Path("optimization_results")
    output_dir.mkdir(exist_ok=True)

    # 转换参数为可序列化格式
    serializable_params = {}
    for model_name, params in best_params.items():
        serializable_params[model_name] = {}
        for key, value in params.items():
            if isinstance(value, (np.integer, np.floating)):
                serializable_params[model_name][key] = float(value) if isinstance(value, np.floating) else int(value)
            else:
                serializable_params[model_name][key] = value

    params_output = {
        'timestamp': datetime.now().isoformat(),
        'n_iter': 50,
        'cv_folds': 5,
        'optimization_target': 'f1_weighted',
        'models': {}
    }

    for name in best_params.keys():
        params_output['models'][name] = {
            'params': serializable_params[name],
            'best_cv_score': float(best_scores[name])
        }

    with open(output_dir / "best_params.json", 'w') as f:
        json.dump(params_output, f, indent=2)

    print()
    print("=" * 80)
    print("优化完成！")
    print(f"最优参数保存在: {output_dir / 'best_params.json'}")
    print("=" * 80)

    # 打印汇总
    print("\n=== 优化结果汇总 ===")
    for name, score in best_scores.items():
        print(f"{name}: CV F1 = {score:.4f}")


if __name__ == "__main__":
    main()
