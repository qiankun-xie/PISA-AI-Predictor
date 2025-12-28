import pandas as pd
import numpy as np
import os
import glob

# ================= 配置路径 =================
RAW_DATA_DIR = 'data/raw/'  # 会递归搜索该目录下所有子文件夹
EXTERNAL_DIR = 'data/external/'
OUTPUT_PATH = 'data/processed/pisa_training_data.csv'

def load_knowledge_base():
    """加载外部化学数据库 (Monomer & Solvent)"""
    print("正在加载化学知识库...")
    
    # 1. 加载单体库
    monomer_df = pd.read_csv(os.path.join(EXTERNAL_DIR, 'monomer_db.csv'))
    # 转化为字典: {'HPMA': 'CC...', ...}
    # strip() 防止 Excel 里不小心多了空格
    monomer_map = dict(zip(monomer_df['Monomer_Name'].str.strip(), monomer_df['SMILES'].str.strip()))
    
    # 2. 加载溶剂库
    solvent_df = pd.read_csv(os.path.join(EXTERNAL_DIR, 'solvent_db.csv'))
    # 转化为字典: {'Water': {'Epsilon': 78.4, ...}, ...}
    solvent_map = {}
    for _, row in solvent_df.iterrows():
        solvent_map[row['Solvent_Name'].strip()] = {
            'Epsilon': row['Epsilon'],
            'Solvent_LogP': row['Solvent_LogP']
        }
    
    return monomer_map, solvent_map

def standardize_columns(df, filename):
    """
    列名标准化映射。
    目的是让不同来源的 Excel (有的写 Core DP, 有的写 DP) 都能被识别。
    """
    # 你的 pisa_experiments.csv 里的列名 -> 标准列名
    rename_map = {
        'Core Monomer': 'Monomer',
        'Core DP': 'DP',
        'Concentration (wt%)': 'SolidContent',
        # 如果新数据里本身就叫 DP，那就不变
    }
    df = df.rename(columns=rename_map)
    
    # 检查必要列是否存在
    required_cols = ['Monomer', 'DP', 'SolidContent']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        print(f"⚠️  警告: 文件 {filename} 缺少关键列 {missing}，将被跳过。")
        return None
    
    return df

def get_morphology_label(row):
    """
    统一处理形貌标签。
    支持读取原始 CSV 的 'Pure sphere?' 列，也支持读取直接写了 '0/1/2' 的列。
    """
    # 情况 A: 原始文献数据的 One-hot 格式
    if 'Pure sphere?' in row.index:
        if row['Pure sphere?'] == 1: return 0
        if row['Pure worm?'] == 1: return 1
        if row['Pure vesicle?'] == 1: return 2
        return 3 # Mixed
    
    # 情况 B: 你自己记录的数据，直接写了 Morphology (0,1,2 或 S,W,V)
    if 'Morphology' in row.index:
        val = str(row['Morphology']).strip().lower()
        if val in ['0', 'sphere', 's']: return 0
        if val in ['1', 'worm', 'w']: return 1
        if val in ['2', 'vesicle', 'v']: return 2
        return 3
        
    return 3

def main():
    monomer_map, solvent_map = load_knowledge_base()
    all_data = []
    
    # 递归查找 data/raw 下所有的 .csv 和 .xlsx 文件
    files = glob.glob(os.path.join(RAW_DATA_DIR, '**', '*.csv'), recursive=True) + \
            glob.glob(os.path.join(RAW_DATA_DIR, '**', '*.xlsx'), recursive=True)
    
    print(f"发现 {len(files)} 个数据文件，开始处理...")
    
    for f in files:
        try:
            if f.endswith('.csv'):
                df = pd.read_csv(f)
            else:
                df = pd.read_excel(f)
            
            # 1. 标准化列名
            df = standardize_columns(df, os.path.basename(f))
            if df is None: continue
            
            # 2. 映射 SMILES
            df['SMILES'] = df['Monomer'].str.strip().map(monomer_map)
            
            # 记录那些找不到 SMILES 的单体，方便你debug
            unknown_monomers = df[df['SMILES'].isna()]['Monomer'].unique()
            if len(unknown_monomers) > 0:
                print(f"  在 {os.path.basename(f)} 中发现未知单体: {unknown_monomers} -> 请更新 monomer_db.csv")
                df = df.dropna(subset=['SMILES'])
            
            # 3. 映射溶剂参数
            if 'Solvent' not in df.columns:
                df['Solvent'] = 'Water' # 默认缺省为水
            
            # 定义一个辅助函数来安全获取溶剂属性
            def get_sol_props(name):
                # 如果找不到，默认用水的参数，并打印警告可选
                return solvent_map.get(name.strip(), solvent_map['Water'])
            
            sol_props = df['Solvent'].apply(lambda x: get_sol_props(str(x)))
            df['Solvent_Epsilon'] = sol_props.apply(lambda x: x['Epsilon'])
            df['Solvent_LogP'] = sol_props.apply(lambda x: x['Solvent_LogP'])
            
            # 4. 处理标签
            df['Morphology_Label'] = df.apply(get_morphology_label, axis=1)
            df = df[df['Morphology_Label'] != 3] # 只保留纯相
            
            # 5. 选出最终列
            final_cols = df[[
                'SMILES', 'DP', 'SolidContent', 
                'Solvent_Epsilon', 'Solvent_LogP', 'Morphology_Label'
            ]]
            # 统一改名为模型需要的名字
            final_cols = final_cols.rename(columns={
                'DP': 'DP_Core', 
                'SolidContent': 'Solid_Content'
            })
            
            all_data.append(final_cols)
            print(f"  ✓ 成功处理 {os.path.basename(f)}: 提取 {len(final_cols)} 条数据")
            
        except Exception as e:
            print(f"  ❌ 处理 {os.path.basename(f)} 失败: {e}")

    # 合并保存
    if all_data:
        merged_df = pd.concat(all_data, ignore_index=True)
        # 去重 (防止同一实验记录了两遍)
        merged_df = merged_df.drop_duplicates()
        
        os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
        merged_df.to_csv(OUTPUT_PATH, index=False)
        print(f"\n====== 处理完成 ======")
        print(f"总计有效数据: {len(merged_df)} 条")
        print(f"文件已保存至: {OUTPUT_PATH}")
    else:
        print("未提取到任何有效数据，请检查输入文件格式。")

if __name__ == "__main__":
    main()