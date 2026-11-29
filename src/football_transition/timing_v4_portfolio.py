"""Stable import path for separately versioned timing research portfolios."""
from .timing_v4_models import ConditionalTimingKernel


class TimingPortfolio(ConditionalTimingKernel):
    def sample(self, context, n=1, seed=None, rng=None):
        results=super().sample(context,n=n,seed=seed,rng=rng)
        for result in results:
            result['source_role']='physical mechanism and unvalidated timestamp proxy only; timing draw has separate provenance'
            result['timing_model_provenance']={**self.provenance,'value_origin':
                'rule' if result['game_clock_seconds_kind']=='rule_zero_try' else
                ('conditional_distribution' if result['game_clock_seconds'] is not None else 'unavailable')}
        return results

