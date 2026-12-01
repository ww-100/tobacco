from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT.parent / 'v2_qvpo_project'
CHECKPOINT = 'outputs/causal_upgrade/experiments/runs/seed_42/correlation/model.pt'
OUTPUT = PROJECT / 'outputs/tobacco_smoke'
STAGES = ['真空回潮', '一润', '二润', '打叶去梗', '叶片复烤']
FIXED = [f'5_{i}' for i in range(23, 28)]
LABEL = '功能测试推荐结果——使用当前批次未来实测条件'
STATE_LAYOUT = {'stage': 5, 'raw_material': 8, 'reference_inputs': 40,
                'executed_inputs': 40, 'predicted_quality': 33,
                'completed': 5, 'quality_bounds': 66}
