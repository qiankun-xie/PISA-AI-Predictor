import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import os
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem import Descriptors
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ================= 配置区域 =================
INPUT_PATH = 'data/processed/pisa_training_data.csv'
MODEL_PATH = 'models/pisa_xgboost.pkl'
REPORT_PATH = 'reports/confusion_matrix.png'
FP_BITS = 1024 
# ===========================================

def get_molecular_features(smiles, n_bits=1024):
    """
    同时提取 [分子指纹] 和 [明确的物理化学描述符]
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            # 如果解析失败，返回全0向量 (指纹+5个描述符)
            return np.zeros(n_bits + 5)
            
        # 1. 计算 Morgan 指纹 (微观结构)
        mfgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
        fp = mfgen.GetFingerprintAsNumPy(mol)
        
        # 2. 计算关键物理化学描述符 (宏观性质 - PISA 理论核心)
        # MolLogP: 辛醇-水分配系数，衡量亲疏水性 (直接关联 Packing Parameter v)
        # TPSA: 拓扑极性表面积 (关联亲水头基面积 a)
        # NumHDonors/Acceptors: 氢键供受体数 (影响溶剂化作用)
        # NumRotatableBonds: 可旋转键数 (影响链柔顺性)
        descriptors = np.array([
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.NumRotatableBonds(mol)
        ])
        
        # 3. 拼接: [描述符 (5)] + [指纹 (1024)]
        # 注意：描述符放在前面，方便后续分析特征重要性
        return np.hstack([descriptors, fp])
        
    except Exception as e:
        return np.zeros(n_bits + 5)

def load_and_featurize_data():
    print("Step 1: 正在加载数据并进行深层特征工程...")
    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(f"找不到数据文件: {INPUT_PATH}，请先运行 make_dataset.py")

    df = pd.read_csv(INPUT_PATH)
    
    # 1. 提取实验条件特征 (Process Parameters)
    # [DP, Solid_Content, Solvent_Epsilon, Solvent_LogP]
    # 确保列名与 make_dataset.py 输出一致
    phys_cols = ['DP_Core', 'Solid_Content', 'Solvent_Epsilon', 'Solvent_LogP']
    # 容错检查：如果溶剂列不存在（旧数据），则填默认值
    for col in ['Solvent_Epsilon', 'Solvent_LogP']:
        if col not in df.columns:
            df[col] = 0.0 # 或者其他默认值
            
    X_process = df[phys_cols].values
    
    # 2. 提取分子特征 (Molecular Features)
    # 这会返回 [N_samples, 1029] 的矩阵
    print("  正在计算 LogP, TPSA 及分子指纹...")
    X_molecular = np.array([get_molecular_features(s, FP_BITS) for s in df['SMILES']])
    
    # 3. 全局拼接
    # 最终特征: [实验条件(4)] + [理化性质(5)] + [指纹(1024)] = 1033 维
    X = np.hstack([X_process, X_molecular])
    y = df['Morphology_Label'].values
    
    print(f"    特征矩阵构建完成: {X.shape}")
    print(f"    - 实验参数: 4 (DP, SolidContent, Solvent...)")
    print(f"    - 理化性质: 5 (LogP, TPSA...)")
    print(f"    - 分子指纹: {FP_BITS}")
    
    return X, y

def train_industrial_model():
    # 1. 准备数据
    X, y = load_and_featurize_data()
    
    # 2. 划分数据集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 3. 初始化模型
    model = xgb.XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='mlogloss',
        random_state=42
    )
    
    # 4. 交叉验证
    print("Step 2: 正在进行 5折交叉验证...")
    cv = StratifiedKFold(n_splits=5)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
    print(f"    交叉验证平均准确率: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
    
    # 5. 训练
    print("Step 3: 训练最终模型...")
    model.fit(X_train, y_train)
    
    # 6. 评估
    y_pred = model.predict(X_test)
    acc = np.mean(y_pred == y_test)
    print(f"\n====== 最终评估结果 ======")
    print(f"测试集准确率: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=['Sphere', 'Worm', 'Vesicle']))
    
    # 7. 保存混淆矩阵
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Sphere', 'Worm', 'Vesicle'],
                yticklabels=['Sphere', 'Worm', 'Vesicle'])
    plt.title('PISA Morphology Prediction (with PhysChem Features)')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig(REPORT_PATH)
    print(f"    混淆矩阵已保存至: {REPORT_PATH}")
    
    # 8. 保存模型
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Step 4: 模型已保存至: {MODEL_PATH}")

if __name__ == "__main__":
    train_industrial_model()