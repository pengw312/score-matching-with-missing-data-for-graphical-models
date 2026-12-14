import torch
import pandas as pd
import os


def pth_to_excel(pth_path, excel_path):
    try:
        # 1. 加载数据
        # 使用 map_location='cpu' 增加兼容性
        data = torch.load(pth_path, map_location='cpu')

        # 2. 将数据转换为 DataFrame
        # 情况 A: 数据已经是字典且值是简单列表/数组
        if isinstance(data, dict):
            # 处理张量：Pandas 不直接支持 GPU 张量，需转为 NumPy
            processed_data = {}
            for k, v in data.items():
                if torch.is_tensor(v):
                    processed_data[k] = v.detach().numpy().flatten()  # 展开为一维
                else:
                    processed_data[k] = v

            # 尝试创建 DataFrame
            # 如果各列长度不一，这里可能会报错，建议根据具体结构微调
            df = pd.DataFrame.from_dict(processed_data, orient='index').transpose()

        # 情况 B: 数据本身就是一个大张量 (矩阵)
        elif torch.is_tensor(data):
            df = pd.DataFrame(data.detach().numpy())

        else:
            print(f"未知的数据格式: {type(data)}，请先检查数据结构。")
            return

        # 3. 保存为 Excel
        df.to_excel(excel_path, index=False)
        print(f"成功！文件已保存至: {excel_path}")

    except Exception as e:
        print(f"转换失败: {e}")


# --- 你的路径设置 ---
ROOT = os.path.dirname(os.path.abspath(__file__))
UP = os.path.abspath(os.path.join(ROOT, os.path.pardir, os.path.pardir))
save_path = os.path.join(UP, "simulated_data", "SQR", "ParameterRecovery","fixedintial", "iwLogNormal_varyn_n=200.pt")

# 定义输出的 Excel 路径
excel_output = save_path.replace(".pt", ".xlsx")

# 执行转换
pth_to_excel(save_path, excel_output)