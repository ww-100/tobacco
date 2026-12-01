"""Read-only numerical comparison of independently produced run artifacts."""
# 在项目根目录运行 python -m examples.verify_artifacts。
# 读取已有运行产物进行精确比较，并写入验证报告；不会启动训练或修改检查点。
import json
from pathlib import Path
import numpy as np
import torch


def equal(a,b):
    # 按嵌套结构递归比较检查点；张量和数组要求精确相等，不使用浮点容差。
    if isinstance(a,torch.Tensor):
        return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,np.ndarray):
        return np.array_equal(a,b)
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


if __name__=='__main__':
    # 需预先生成 toy_cpu、resume_cpu、toy_cuda 及 inference_cpu/cuda.log。
    root=Path('outputs')
    comparison={}
    for name in ('checkpoint.pt','trainer.pt'):
        # 连续训练与断点续训的最终状态应相同；统一加载到 CPU 后比较。
        # weights_only=False 用于含 RNG 等对象的检查点，仅加载可信产物。
        left=torch.load(root/'toy_cpu'/name,map_location='cpu',weights_only=False)
        right=torch.load(root/'resume_cpu'/name,map_location='cpu',weights_only=False)
        comparison[name+'_exact']=equal(left,right)
    # 同时检查完整指标文本，验证续训是否延续了逐步训练轨迹。
    comparison['metrics_exact']=(root/'toy_cpu/metrics.jsonl').read_text()==(root/'resume_cpu/metrics.jsonl').read_text()
    for device in ('cpu','cuda'):
        # 分别核对每个设备的训练内评估与独立推理；并非比较 CPU 与 CUDA 相等。
        run=json.loads((root/f'toy_{device}/result.json').read_text())
        inference=json.loads((root/f'inference_{device}.log').read_text(encoding='utf-8-sig'))
        comparison[f'{device}_independent_inference_exact']=run['evaluation_action']==inference['action']
    # 任一项不一致就报出完整比较结果；全部通过后写入 JSON 报告。
    assert all(comparison.values()),comparison
    (root/'artifact_verification.json').write_text(json.dumps(comparison,indent=2))
    print(json.dumps(comparison))
