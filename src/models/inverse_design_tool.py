import numpy as np
import joblib
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, Descriptors
from skopt import gp_minimize
from skopt.space import Integer, Real
from skopt.utils import use_named_args
import warnings

warnings.filterwarnings("ignore")

# ================= 配置 =================
MODEL_PATH = 'models/pisa_xgboost.pkl'
FP_BITS = 1024
# 默认溶剂环境: 水 (Water)
# 如果你想设计乙醇里的PISA，修改这里: Epsilon=24.5, LogP=-0.31
CURRENT_SOLVENT = {'Epsilon': 78.4, 'LogP': -0.46} 
# ========================================

print("正在加载模型...")
try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    print(f"错误: 找不到模型文件 {MODEL_PATH}")
    exit()

def get_molecular_features_vector(smiles, n_bits=1024):
    """
    计算单体的理化描述符+指纹，与训练时保持完全一致
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None: return np.zeros(n_bits + 5)
        
        # 1. 物理化学描述符 (5个)
        descriptors = np.array([
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.NumRotatableBonds(mol)
        ])
        
        # 2. 分子指纹
        mfgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
        fp = mfgen.GetFingerprintAsNumPy(mol)
        
        return np.hstack([descriptors, fp])
    except:
        return np.zeros(n_bits + 5)

def recommend_conditions(target_monomer_smiles, target_morphology='Vesicle'):
    # 映射形貌目标
    morph_map = {'Sphere': 0, 'Worm': 1, 'Vesicle': 2}
    target_class = morph_map.get(target_morphology, 2)
    
    print(f"\n====== AI 逆向设计任务 (v2.0) ======")
    print(f"目标单体: {target_monomer_smiles}")
    print(f"目标形貌: {target_morphology}")
    print(f"溶剂环境: Epsilon={CURRENT_SOLVENT['Epsilon']}, LogP={CURRENT_SOLVENT['LogP']}")

    # 1. 预计算单体的静态特征 (理化性质 + 指纹)
    # 这些在调节 DP 和 固含量 时是不会变的
    mol_features = get_molecular_features_vector(target_monomer_smiles, FP_BITS)
    
    # 2. 定义搜索空间
    space = [
        Integer(20, 500, name='DP_Core'),
        Real(5.0, 40.0, name='Solid_Content')
    ]

    # 3. 目标函数
    @use_named_args(space)
    def objective(**params):
        # 构造完整的 1033 维输入向量
        # 顺序必须严格对应: [DP, Solid, Solv_Eps, Solv_LogP, Mol_LogP...RotBonds, FP...]
        
        # A. 动态工艺参数
        process_feats = [
            params['DP_Core'], 
            params['Solid_Content'],
            CURRENT_SOLVENT['Epsilon'],
            CURRENT_SOLVENT['LogP']
        ]
        
        # B. 拼接所有特征
        full_features = np.hstack([process_feats, mol_features]).reshape(1, -1)
        
        # C. 预测
        probs = model.predict_proba(full_features)
        target_prob = probs[0][target_class]
        
        return -target_prob # 负号用于最小化

    # 4. 执行优化
    print("AI 正在搜索最佳合成路径...")
    res = gp_minimize(objective, space, n_calls=50, random_state=42)

    # 5. 输出
    print(f"\n====== 推荐结果 ======")
    print(f"最大成功概率: {-res.fun*100:.2f}%")
    print(f"建议条件:")
    print(f"  --> DP_Core: {res.x[0]}")
    print(f"  --> 固含量: {res.x[1]:.2f} wt%")

if __name__ == "__main__":
    # HPMA 示例
    target_smiles = "CC(=C)C(=O)OCC(C)O" 
    recommend_conditions(target_smiles, target_morphology='Vesicle')