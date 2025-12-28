import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import matplotlib as mpl
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, Descriptors
from skopt import gp_minimize
from skopt.space import Integer, Real
from skopt.utils import use_named_args
import warnings

# 忽略 skopt 的版本警告
warnings.filterwarnings("ignore")

# ================= 配置 =================
st.set_page_config(page_title="PISA AI Pilot", layout="wide")
MODEL_PATH = 'models/pisa_xgboost.pkl'
FP_BITS = 1024

# ================= 后端函数 =================
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

def get_molecular_features(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None: return None
        
        descriptors = np.array([
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.NumRotatableBonds(mol)
        ])
        mfgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS)
        fp = mfgen.GetFingerprintAsNumPy(mol)
        return np.hstack([descriptors, fp])
    except:
        return None

# ================= 界面布局 =================
st.title("🧪 AI-Driven PISA Morphology Predictor")
st.markdown("吉林大学安泽胜课题组 | 工业级机器学习平台 v2.2")

# 侧边栏
with st.sidebar:
    st.header("1. 实验设定")
    monomer_smiles = st.text_input("单体 SMILES", value="CC(=C)C(=O)OCC(C)O", help="默认为 HPMA")
    
    st.subheader("溶剂环境")
    solvent_eps = st.number_input("介电常数 (Epsilon)", value=78.4, help="水=78.4, 乙醇=24.5")
    solvent_logp = st.number_input("溶剂 LogP", value=-0.46, help="水=-0.46, 乙醇=-0.31")
    
    st.header("2. 模式选择")
    app_mode = st.radio("选择功能", ["正向预测 (Forward)", "逆向设计 (Inverse)", "相图生成 (Phase Map)"])

model = load_model()
mol_feat = get_molecular_features(monomer_smiles)

if mol_feat is None:
    st.error("无法解析 SMILES，请检查输入！")
    st.stop()

# --- 模式 1: 正向预测 ---
if app_mode == "正向预测 (Forward)":
    col1, col2 = st.columns(2)
    with col1:
        dp = st.slider("核心聚合度 (DP)", 20, 500, 333)
    with col2:
        solid = st.slider("固含量 (wt%)", 5.0, 40.0, 18.0)
    
    if st.button("开始预测", use_container_width=True):
        process = [dp, solid, solvent_eps, solvent_logp]
        features = np.hstack([process, mol_feat]).reshape(1, -1)
        
        pred_class = model.predict(features)[0]
        probs = model.predict_proba(features)[0]
        
        morph_map = {0: 'Sphere (球形)', 1: 'Worm (蠕虫)', 2: 'Vesicle (囊泡)'}
        result = morph_map.get(pred_class, "Unknown")
        
        st.success(f"### 预测形貌: {result}")
        st.write("置信度分析:")
        st.progress(float(probs[0]), text=f"Sphere: {probs[0]*100:.1f}%")
        st.progress(float(probs[1]), text=f"Worm: {probs[1]*100:.1f}%")
        st.progress(float(probs[2]), text=f"Vesicle: {probs[2]*100:.1f}%")

# --- 模式 2: 逆向设计 (关键修复区) ---
elif app_mode == "逆向设计 (Inverse)":
    target_morph = st.selectbox("目标形貌", ["Vesicle", "Worm", "Sphere"])
    
    if st.button("启动贝叶斯优化", type="primary"):
        with st.spinner("AI 正在进行虚拟实验搜索..."):
            morph_map = {'Sphere': 0, 'Worm': 1, 'Vesicle': 2}
            target_idx = morph_map[target_morph]
            
            # 【修复点 1】必须加上 name='...' 参数！
            space = [
                Integer(20, 500, name='DP_Core'),
                Real(5.0, 40.0, name='Solid_Content')
            ]
            
            @use_named_args(space)
            def objective(**params):
                # 【修复点 2】必须用 params['名字'] 来获取变量
                proc = [
                    params['DP_Core'], 
                    params['Solid_Content'], 
                    solvent_eps, 
                    solvent_logp
                ]
                feats = np.hstack([proc, mol_feat]).reshape(1, -1)
                return -model.predict_proba(feats)[0][target_idx]

            res = gp_minimize(objective, space, n_calls=30, random_state=42)
            
            st.balloons()
            st.markdown(f"### 💡 AI 推荐方案 (置信度 {-res.fun*100:.2f}%)")
            c1, c2 = st.columns(2)
            c1.metric("最佳 DP", f"{res.x[0]}")
            c2.metric("最佳 固含量", f"{res.x[1]:.2f} wt%")

# --- 模式 3: 相图生成 ---
elif app_mode == "相图生成 (Phase Map)":
    if st.button("生成实时相图"):
        with st.spinner("正在逐点扫描相图 (分辨率 40x40)..."):
            dps = np.linspace(20, 500, 40)
            solids = np.linspace(5, 40, 40)
            xx, yy = np.meshgrid(dps, solids)
            Z = np.zeros_like(xx)
            
            for i in range(40):
                for j in range(40):
                    proc = [xx[i,j], yy[i,j], solvent_eps, solvent_logp]
                    feats = np.hstack([proc, mol_feat]).reshape(1, -1)
                    Z[i,j] = model.predict(feats)[0]
            
            fig, ax = plt.subplots()
            # 修复颜色映射警告
            cmap = mpl.colormaps['viridis'].resampled(3)
            c = ax.contourf(xx, yy, Z, alpha=0.8, cmap=cmap)
            ax.set_xlabel("DP Core")
            ax.set_ylabel("Solid Content %")
            ax.set_title(f"AI Phase Diagram (Eps={solvent_eps})")
            st.pyplot(fig)