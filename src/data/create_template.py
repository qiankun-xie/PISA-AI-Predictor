import pandas as pd
import os

# ================= 配置区域 =================
OUTPUT_DIR = 'data/raw/lab_records/'
FILE_NAME = 'PISA_Lab_Data_Template_v1.xlsx'

# 定义下拉菜单选项 (与你的数据库保持一致)
VALID_MONOMERS = ['HPMA', 'BzMA', 'DAAM', 'TFEMA', 'HBMA', 'GlyMA']
VALID_SOLVENTS = ['Water', 'Ethanol', 'Methanol', 'DMF', 'DMSO']
VALID_MORPHOLOGIES = ['0 (Sphere)', '1 (Worm)', '2 (Vesicle)', '3 (Mixed)']

def create_excel_template():
    # 确保目录存在
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    file_path = os.path.join(OUTPUT_DIR, FILE_NAME)

    # 创建 Excel Writer
    writer = pd.ExcelWriter(file_path, engine='xlsxwriter')
    workbook = writer.book

    # ================= Sheet 1: 数据录入表 (Data_Entry) =================
    columns = [
        'Experiment_ID', 'Date', 'Operator', 
        'Monomer', 'DP', 'SolidContent', 
        'Solvent', 'Morphology', 'Notes'
    ]
    
    # 创建一个空的 DataFrame 作为表头
    df_template = pd.DataFrame(columns=columns)
    df_template.to_excel(writer, sheet_name='Data_Entry', index=False)
    
    worksheet = writer.sheets['Data_Entry']
    
    # --- 设置格式 ---
    # 表头格式: 粗体, 蓝色背景, 居中
    header_format = workbook.add_format({
        'bold': True, 'text_wrap': True, 'valign': 'vcenter', 
        'fg_color': '#D7E4BC', 'border': 1, 'align': 'center'
    })
    
    # 设置列宽
    worksheet.set_column('A:A', 15) # ID
    worksheet.set_column('B:C', 12) # Date, Operator
    worksheet.set_column('D:D', 10) # Monomer
    worksheet.set_column('E:F', 12) # DP, Solid
    worksheet.set_column('G:H', 12) # Solvent, Morph
    worksheet.set_column('I:I', 25) # Notes
    
    # 重写表头应用格式
    for col_num, value in enumerate(columns):
        worksheet.write(0, col_num, value, header_format)

    # --- 添加数据验证 (下拉菜单) ---
    # Monomer 列 (D列)
    worksheet.data_validation('D2:D1000', {'validate': 'list', 'source': VALID_MONOMERS})
    # Solvent 列 (G列)
    worksheet.data_validation('G2:G1000', {'validate': 'list', 'source': VALID_SOLVENTS})
    # Morphology 列 (H列)
    worksheet.data_validation('H2:H1000', {'validate': 'list', 'source': VALID_MORPHOLOGIES})
    
    # 添加批注 (Help Text)
    worksheet.write_comment('D1', '必须是 monomer_db.csv 中已存在的缩写')
    worksheet.write_comment('H1', '0=球, 1=虫, 2=泡。以TEM结果为准')

    # ================= Sheet 2: 填写说明 (User_Guide) =================
    guide_text = [
        ["字段名称", "填写说明", "示例"],
        ["Experiment_ID", "实验记录本编号，确保唯一性", "AZS-2025-001"],
        ["Date", "实验日期 (YYYY-MM-DD)", "2025-12-28"],
        ["Operator", "实验操作人拼音/英文", "Xie QK"],
        ["Monomer", "【关键】单体缩写，请从下拉菜单选择。如需新单体请联系管理员更新数据库。", "HPMA"],
        ["DP", "【关键】疏水段聚合度 (整数)", "300"],
        ["SolidContent", "【关键】固含量 (wt%)，只填数字", "20.0"],
        ["Solvent", "【关键】溶剂类型，从下拉菜单选择", "Water"],
        ["Morphology", "【关键】最终形貌分类：0=球, 1=虫, 2=泡", "2 (Vesicle)"],
        ["Notes", "备注信息 (如：沉淀、PDI过大等)", "略微泛蓝"],
        ["", "", ""],
        ["重要提示", "请勿修改表头名称！数据录入完毕后，请将文件发给管理员汇总。", ""]
    ]
    
    guide_df = pd.DataFrame(guide_text[1:], columns=guide_text[0])
    guide_df.to_excel(writer, sheet_name='User_Guide', index=False)
    
    # 格式化指南页
    worksheet_guide = writer.sheets['User_Guide']
    worksheet_guide.set_column('A:A', 15)
    worksheet_guide.set_column('B:B', 60) # 说明列宽一点
    worksheet_guide.set_column('C:C', 20)
    
    # 保存
    writer.close()
    print(f"✅ 标准 Excel 模板已生成: {file_path}")
    print("包含了下拉菜单验证和详细的使用说明。")

if __name__ == "__main__":
    create_excel_template()