# src/features/chem_utils.py
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors

def get_molecular_features(smiles_code):
    """
    输入: SMILES 字符串 (例如 'CC(=O)O')
    输出: 字典，包含 LogP, 分子量, 以及 2048位 分子指纹
    """
    try:
        mol = Chem.MolFromSmiles(smiles_code)
        if not mol:
            return None
            
        # 1. 基础物理化学性质 (保留原计划中的 LogP)
        logp = Descriptors.MolLogP(mol)
        mw = Descriptors.MolWt(mol)
        tpsa = Descriptors.TPSA(mol) # 拓扑极性表面积，对自组装影响很大
        
        # 2. 高级特征: Morgan Fingerprints (ECFP4)
        # 半径=2，位数=2048，这是制药和材料领域的标准配置
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        fp_array = np.array(fp)
        
        features = {
            'LogP': logp,
            'MW': mw,
            'TPSA': tpsa,
            'Fingerprint': fp_array # 这是一个长度2048的数组
        }
        return features
        
    except Exception as e:
        print(f"Error processing {smiles_code}: {e}")
        return None

if __name__ == "__main__":
    # 测试升级版特征提取
    test_monomer = "CC(=C)C(=O)OCCN(C)C" # DMAEMA (常见PISA单体)
    feats = get_molecular_features(test_monomer)
    
    print(f"单体: DMAEMA")
    print(f"LogP: {feats['LogP']:.3f}")
    print(f"TPSA: {feats['TPSA']:.3f}")
    print(f"指纹向量长度: {len(feats['Fingerprint'])}")
    print(f"指纹前10位: {feats['Fingerprint'][:10]}")