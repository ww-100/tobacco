def write_report(output, proxy, region, summaries, rejected):
    table = '\n'.join(f"|{g['group']}|{g['count']}|{g['severe_sample_rate']:.1%}|{g['physical_violation_sample_rate']:.1%}|{g['support_acceptance_rate']:.1%}|" for g in summaries)
    report = f'''# 输入泄漏与代理支持区域审计

## 默认推荐已关闭

现有checkpoint依赖未来实测值。默认环境reset、训练和推荐拒绝执行，显式 --historical-diagnostic 仅用于复查带泄漏历史结果，不代表无泄漏推荐。旧checkpoint与推荐保留为历史证据。

用户确认只有历史实测表，无下发设定值、事前计划或测量时间记录。81列逐项审查见input_availability.csv。8项原料需要初始测量证明；35项候选动作大量是实际响应；5_23/5_24最早可能在第五阶段入口获得；5_25/5_26/5_27属于动作后状态；33项质量仅用于训练目标/离线评价。把本批次未来历史执行值命名为“参考计划”也缺乏事前可用性证据。

## 实际诊断

|条件|样本数|严重偏离比例|物理筛查异常比例|经验支持通过比例|
|---|---:|---:|---:|---:|
{table}

严重偏离指任一预测超出96条训练质量[min-3std,max+3std]，不是已知反事实误差；物理筛查只检查负数及百分比/水分超过100。27条测试样本的逐指标误差见holdout_errors.csv。全部诊断使用完整历史输入，因此只能评价条件预测性能，不能认证无泄漏或因果推荐。

QVPO方案来自保存的100步经验，20个episode；同批次比较随机、逐项范围裁剪、联合支持限制。参数分布见parameter_distributions.csv；完整组合、逐样本异常与33项输出分别见parameter_combinations.csv、sample_diagnostics.csv、quality_diagnostics.csv。

最严重5个QVPO方案逐字段恢复历史值，结果见restoration_sensitivity.csv。它定位模型敏感输入，不能作为真实工艺因果归因。此项使用固定完整方案重新自回归，区别于逐阶段保持前序预测的交互模拟。

主要敏感字段是4_78：历史仅约37.997–38.000 Hz，原策略却搜索20–50 Hz。检查最严重5个方案，将此字段单独恢复历史值后，最大训练标准化质量距离从约886–898降至约4–15。它解释了大量数值爆炸，不能证明其余输入组合已经可靠。

联合限制后的残余物理筛查异常是5_output_6（粗梗）的小负数，约-0.004至-0.095；不是仍有原先数百量级的爆炸。严格筛查仍拒绝这些候选，不把负数剪成零。sample_diagnostics.csv的diagnostic_candidate_accepted必须同时通过输入支持、物理筛查和严重偏离检查；通过也仅表示可继续离线研究，生产可用性仍为false。

## 已实现的搜索限制

单项范围取训练min/max与设备边界交集。将8项原料与35项候选参数按训练std归一化，最近邻RMS距离不超过训练留一最近邻距离95%分位：{region.radius:.6f}。限制只用96条训练子集的输入，不使用质量、5项未来测量或验证/测试数据。

每步只沿当前方案向当前阶段候选动作回退，比例1、1/2、1/4、1/8、1/16、1/32、0；过去和未来阶段不变。基线不被支持时拒绝，本次拒绝{len(rejected)}个基线。限制已经应用于诊断对照；生产推荐仍然关闭。经验支持不等于已验证可信区域，尤其没有干预质量真值时不能作出保证。

来源：{proxy.path}。权重SHA256：{proxy.sha256}；数据SHA256：{proxy.data.sha256}。输入重设计要求见项目docs/tobacco_input_redesign.md，旧smoke产物未覆盖。
'''
    (output / 'audit_report.md').write_text(report, encoding='utf-8')
