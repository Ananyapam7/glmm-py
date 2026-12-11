"""Patch scanpy rank_genes_groups to build stats DataFrame in one shot (avoids PerformanceWarning)."""
_applied = False

def apply_rank_genes_stats_patch():
    global _applied
    if _applied:
        return
    try:
        from scanpy.tools import _rank_genes_groups as _rgg
        import numpy as np
        import pandas as pd
        _RankGenes = _rgg._RankGenes
        _select_top_n = _rgg._select_top_n

        def compute_statistics_fixed(self, method, *, corr_method="benjamini-hochberg", n_genes_user=None, rankby_abs=False, tie_correct=False, **kwds):
            if method in {"t-test", "t-test_overestim_var"}:
                gen = self.t_test(method)
            elif method == "wilcoxon":
                gen = self.wilcoxon(tie_correct=tie_correct)
            elif method == "logreg":
                gen = self.logreg(**kwds)
            else:
                raise ValueError("method not implemented")
            n_genes = self.X.shape[1]
            columns = {}
            for group_index, scores, pvals in gen:
                group_name = str(self.groups_order[group_index])
                if n_genes_user is not None:
                    scores_sort = np.abs(scores) if rankby_abs else scores
                    global_indices = _select_top_n(scores_sort, n_genes_user)
                    columns[(group_name, "names")] = self.var_names[global_indices]
                else:
                    global_indices = slice(None)
                columns[(group_name, "scores")] = np.asarray(scores[global_indices])
                if pvals is not None:
                    columns[(group_name, "pvals")] = np.asarray(pvals[global_indices])
                    pvals = np.asarray(pvals, dtype=np.float64)
                    pvals[np.isnan(pvals)] = 1
                    if corr_method == "benjamini-hochberg":
                        from statsmodels.stats.multitest import multipletests
                        _, pvals_adj, _, _ = multipletests(pvals, alpha=0.05, method="fdr_bh")
                        columns[(group_name, "pvals_adj")] = pvals_adj[global_indices]
                    elif corr_method == "bonferroni":
                        columns[(group_name, "pvals_adj")] = np.minimum(pvals * n_genes, 1.0)[global_indices]
                if self.means is not None:
                    mean_group = self.means[group_index]
                    mean_rest = self.means_rest[group_index] if self.ireference is None else self.means[self.ireference]
                    foldchanges = (self.expm1_func(mean_group) + 1e-9) / (self.expm1_func(mean_rest) + 1e-9)
                    columns[(group_name, "logfoldchanges")] = np.log2(foldchanges[global_indices])
            self.stats = pd.DataFrame(columns)
            if n_genes_user is None:
                self.stats.index = self.var_names

        _RankGenes.compute_statistics = compute_statistics_fixed
        _applied = True
    except Exception:
        pass
