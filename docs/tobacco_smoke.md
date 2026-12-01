# 离线回放集成

更新：默认环境、训练和推荐已因未来实测输入依赖关闭。下列旧流程只有显式添加 `--historical-diagnostic` 才可运行，仍有泄漏。最新输入审计与搜索限制见 `tobacco_input_redesign.md` 和 `outputs/tobacco_audit/audit_report.md`。旧smoke通过结果只证明历史流程可执行，不代表当前无泄漏验收通过。

新增代码位于 `src/tobacco`，不修改 `src/qvpo` 或外部模型源码。
5_23至5_27使用当前历史批次实测值，因此这是带未来信息的功能测试，不能解释为在线推荐效果。

使用专用 qvpo 环境（PyTorch 2.5.1），推理还需要 pandas、openpyxl、scipy、scikit-learn、torch-geometric。
Windows 中文路径需启用 UTF-8。原项目导入时需要其数据目录，包装器会暂时切换工作目录后恢复；沙箱运行建议直接以外部项目为工作目录。

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONPATH='E:\A大论文\DataTestExperiment\QVPO\src'
Set-Location 'E:\A大论文\DataTestExperiment\v2_qvpo_project'
D:\Anaconda\envs\qvpo\python.exe -m tobacco.smoke_test
D:\Anaconda\envs\qvpo\python.exe -m tobacco.train_smoke
D:\Anaconda\envs\qvpo\python.exe -m tobacco.recommend
D:\Anaconda\envs\qvpo\python.exe -m pytest 'E:\A大论文\DataTestExperiment\QVPO\tests\test_tobacco.py' -q
```

各入口支持 `--source`、`--output`、`--device`。训练入口固定20个episode，并强制先执行预测一致性和两次完整环境检查；训练产物验收测试要求先运行训练入口。
默认输出在当前 QVPO 项目的 `outputs/tobacco_smoke`。图构建使用107条训练集合（包含原模型的11条验证数据），环境仅采样其96条训练子集。测试27条不参与。

原数据无批次编号，以零基行号和文件指纹标识。字段表的数值边界用于模拟动作合法化；“实际频率/温度”不等同于已完成真实设备设定值映射。
参考参数越界会裁剪，裁剪情况写入环境日志。网络外推可能产生负数或超过100%的质量，不进行隐藏裁剪、OOD惩罚或额外训练；这些输出只验证链路可执行。
