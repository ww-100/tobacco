"""Adapter over original modules, not a replacement predictive model."""
import sys
import os
from pathlib import Path
import numpy as np
import torch
from .config import SOURCE, CHECKPOINT
from .data_loader import HistoricalData, fingerprint
from .process_schema import ProcessSchema


class QualityProxy:
    def __init__(self, root=SOURCE, device='cpu'):
        self.root, self.device = Path(root), torch.device(device)
        self.path = self.root / CHECKPOINT
        sys.path.insert(0, str(self.root))
        # Legacy import resolves its default CSV relative to cwd.
        previous_cwd = Path.cwd()
        try:
            os.chdir(self.root)
            import run_sample_context_hgt_hmea as original
        finally:
            os.chdir(previous_cwd)
        self.original = original
        c = torch.load(self.path, map_location='cpu', weights_only=False)
        self.checkpoint = c
        if not c['params'].get('sample_context'):
            raise ValueError('Expected dynamic-context checkpoint')
        self.schema = ProcessSchema(self.root, c)
        self.data = HistoricalData(self.root, c)
        self.mean = np.asarray(c['scaler_mean'])
        self.scale = np.asarray(c['scaler_scale'])
        if not np.isfinite([self.mean, self.scale]).all() or (self.scale <= 0).any():
            raise ValueError('Invalid scaler')
        p = c['params']
        graph = original.build_hetero_graph(self.data.graph_scaled, c['stage_configs'], c['all_columns'],
            d_stage_emb=p['d_stage_emb'], d_task_emb=p['d_task_emb'], random_state=42,
            graph_mode='correlation').to(self.device)
        self.batcher = original.SampleGraphBatcher(graph)
        self.param_indices, self.output_indices = original.get_column_indices(c['stage_configs'], c['all_columns'])
        prior = original.build_stage_std_prior(self.data.graph_scaled, self.param_indices, c['max_param_dim'])
        torch.testing.assert_close(prior, c['stage_std_prior'], rtol=1e-6, atol=1e-7)
        self.prior = c['stage_std_prior'].to(self.device)
        self.max_param_dim = c['max_param_dim']
        self.hgt = original.HGTModel(d_stage_feat=graph['stage'].x.shape[1],
            d_task_feat=graph['task'].x.shape[1], d_hidden=p['d_hgt_hidden'],
            n_heads=p['n_hgt_heads'], n_layers=p['n_hgt_layers'], dropout=p['hgt_dropout']).to(self.device)
        self.hmea = original.HMEA(input_dims=c['input_dims'], output_dims=c['output_dims'],
            d_embed=p['d_embed'], d_expert=p['d_expert'], m=p['m'], k_sub_experts=p['k_sub_experts'],
            dropout=p['dropout'], d_graph_context=p['d_hgt_hidden'], use_graph_context=True,
            expert_mode=p.get('expert_mode', 'both')).to(self.device)
        for model, key in [(self.hgt, 'hgt_state'), (self.hmea, 'hmea_state')]:
            model.load_state_dict(c[key], strict=True)
            model.eval()
            model.requires_grad_(False)
        self.sha256 = fingerprint(self.path)
        self.consistency = self.verify_consistency()

    def standardize(self, values, columns):
        idx = [self.schema.columns.index(c) for c in columns]
        return ((np.asarray(values) - self.mean[idx]) / self.scale[idx]).astype(np.float32)

    @torch.no_grad()
    def predict_stage(self, stage_idx, raw, process_params, previous_quality):
        s = self.schema
        if stage_idx not in range(5) or len(previous_quality) != stage_idx:
            raise ValueError('Invalid stage/history')
        if np.shape(raw) != (8,) or np.shape(process_params) != (40,):
            raise ValueError('Invalid input dimensions')
        if not np.isfinite(raw).all() or not np.isfinite(process_params).all():
            raise ValueError('Nonfinite input')
        values = dict(zip(s.raw_cols, raw)) | dict(zip(s.process_cols, process_params))
        params = [torch.as_tensor(self.standardize([values[c] for c in cfg['param_cols']], cfg['param_cols']),
                                 device=self.device).unsqueeze(0) for cfg in s.stages]
        context = self.original.compute_sample_graph_context(self.hgt, self.batcher, params, self.prior, self.max_param_dim)
        embeds = []
        for k in range(stage_idx + 1):
            x = params[k]
            if k:
                prev = np.asarray(previous_quality[k - 1])
                if prev.shape != (len(s.outputs[k - 1]),) or not np.isfinite(prev).all():
                    raise ValueError('Invalid predicted history')
                prev = torch.as_tensor(self.standardize(prev, s.outputs[k - 1]), device=self.device).unsqueeze(0)
                x = torch.cat([prev, x], 1)
            embed = self.hmea.encoders[k](x)
            embeds.append(self.hmea.context_fusion[k](torch.cat([embed, context], 1)))
        h = self.hmea.causal_projectors[stage_idx](torch.cat(embeds, 1))
        pred = self.hmea.towers[stage_idx](self.hmea.mix_experts(stage_idx, embeds[-1], h))
        idx = self.output_indices[stage_idx]
        # Keep physical history in float64 to avoid lossy FP32 inverse/forward
        # scaling between stages; the predictive network still runs FP32.
        result = pred.squeeze(0).cpu().numpy().astype(np.float64) * self.scale[idx] + self.mean[idx]
        if result.shape != (len(idx),) or not np.isfinite(result).all():
            raise ValueError('Invalid proxy output')
        return result

    def verify_consistency(self):
        row = self.data.episodes.iloc[0]
        scaled = ((row.to_numpy(float) - self.mean) / self.scale)[None, :]
        expected_std = []
        handles = [tower.register_forward_hook(lambda module, args, out: expected_std.append(out.detach().cpu().numpy()[0].copy()))
                   for tower in self.hmea.towers]
        try:
            expected = self.original.predict_autoregressive_sample_context(self.hmea, self.hgt, self.batcher,
                scaled, self.schema.stages, self.schema.columns, self.mean, self.scale, self.device,
                self.prior, self.max_param_dim)
        finally:
            for handle in handles:
                handle.remove()
        history, errors = [], []
        for k in range(5):
            actual = self.predict_stage(k, row[self.schema.raw_cols].to_numpy(float),
                                        row[self.schema.process_cols].to_numpy(float), history)
            a = self.standardize(actual, self.schema.outputs[k])
            b = expected_std[k]
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(actual, expected[k][0], rtol=1e-5, atol=1e-6)
            errors.append(float(np.max(np.abs(a - b))))
            history.append(actual)
        return dict(passed=True, max_standardized_errors=errors, rtol=1e-5, atol=1e-6)
