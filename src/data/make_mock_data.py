import pandas as pd
import numpy as np
import os

def generate_mock_pisa_data(n_samples=200):
    """
    生成模拟的 RAFT-PISA 实验数据用于测试模型流程。
    假设规律：
    - 疏水段聚合度 (DP_Core) 越高，越倾向于生成 囊泡 (Vesicle)
    - 固含量 (Solid_Content) 越高，越倾向于高阶组装体
    """
    np.random.seed(42)
    
    # 1. 随机生成特征 (Features)
    # 假设 DP_Core 范围在 20 - 200 之间
    dp_core = np.random.randint(20, 200, n_samples)
    # 假设 固含量 范围在 10% - 30% 之间
    solid_content = np.random.uniform(10, 30, n_samples)
    # 假设 LogP (疏水性) 固定或小幅波动 (模拟同一类单体)
    log_p = np.random.normal(0.5, 0.1, n_samples) 

    # 2. 定义简单的物理规则生成标签 (Labels)
    # 这是一个简化的相图逻辑，仅用于测试代码
    morphology = []
    for dp, sc in zip(dp_core, solid_content):
        score = dp * 0.5 + sc * 2  # 假想的“组装驱动力”公式
        
        if score < 50:
            morphology.append(0) # Sphere (球形)
        elif 50 <= score < 90:
            morphology.append(1) # Worm (蠕虫)
        else:
            morphology.append(2) # Vesicle (囊泡)
            
    # 3. 构建 DataFrame
    df = pd.DataFrame({
        'DP_Core': dp_core,
        'Solid_Content': solid_content,
        'LogP_Monomer': log_p,
        'Morphology': morphology
    })
    
    # 映射数字标签为文本 (可选，方便阅读)
    # df['Morphology_Label'] = df['Morphology'].map({0: 'Sphere', 1: 'Worm', 2: 'Vesicle'})
    
    return df

if __name__ == "__main__":
    # 确保保存目录存在
    os.makedirs('data/processed', exist_ok=True)
    
    # 生成并保存
    df = generate_mock_pisa_data()
    save_path = 'data/processed/pisa_mock_data.csv'
    df.to_csv(save_path, index=False)
    print(f"模拟数据已生成并保存至: {save_path}")
    print(df.head())