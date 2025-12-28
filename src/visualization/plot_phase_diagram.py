import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import joblib
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, Descriptors

# ================= 配置 =================
MODEL_PATH = 'models/pisa_xgboost.pkl'
TARGET_SMILES = "CC(=C)C(=O)OCC(C)O" # HPMA
FP_BITS = 1024
CURRENT_SOLVENT = {'Epsilon': 78.4, 'LogP': -0.46} # 水
# ========================================

def get_molecular_features_vector(smiles, n_bits=1024):
    """同 train_forward_model.py 中的逻辑"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None: return np.zeros(n_bits + 5)
    
    descriptors = np.array([
        Descriptors.MolLogP(mol),
        Descriptors.TPSA(mol),
        Descriptors.NumHDonors(mol),
        Descriptors.NumHAcceptors(mol),
        Descriptors.NumRotatableBonds(mol)
    ])
    
    mfgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
    fp = mfgen.GetFingerprintAsNumPy(mol)
    
    return np.hstack([descriptors, fp])

def plot_phase_diagram():
    model = joblib.load(MODEL_PATH)
    
    # 1. 准备网格
    dps = np.linspace(20, 500, 50)
    solids = np.linspace(5, 40, 50)
    xx, yy = np.meshgrid(dps, solids)
    
    # 2. 准备静态特征 (单体 + 溶剂)
    mol_feats = get_molecular_features_vector(TARGET_SMILES, FP_BITS)
    solv_eps = CURRENT_SOLVENT['Epsilon']
    solv_logp = CURRENT_SOLVENT['LogP']
    
    # 3. 预测循环
    Z = np.zeros_like(xx)
    for i in range(xx.shape[0]):
        for j in range(xx.shape[1]):
            dp_val = xx[i, j]
            sc_val = yy[i, j]
            
            # 构造 1033 维向量
            # [DP, Solid, Solv_Eps, Solv_LogP, ...Mol_Feats...]
            process_feats = [dp_val, sc_val, solv_eps, solv_logp]
            features = np.hstack([process_feats, mol_feats]).reshape(1, -1)
            
            Z[i, j] = model.predict(features)[0]

    # 4. 绘图
    plt.figure(figsize=(10, 8))
    cmap = mpl.colormaps['viridis'].resampled(3)
    plt.contourf(xx, yy, Z, alpha=0.8, cmap=cmap)
    
    cbar = plt.colorbar(ticks=[0.33, 1, 1.66])
    cbar.ax.set_yticklabels(['Sphere', 'Worm', 'Vesicle'])
    plt.xlabel('Degree of Polymerization (DP)')
    plt.ylabel('Solid Content (wt%)')
    plt.title(f'AI Phase Diagram (v2.0) - HPMA in Water')
    
    save_path = 'reports/hpma_phase_diagram_v2.png'
    plt.savefig(save_path)
    print(f"相图已生成: {save_path}")

if __name__ == "__main__":
    plot_phase_diagram()