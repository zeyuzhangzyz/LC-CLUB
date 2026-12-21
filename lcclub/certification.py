import math


def count_radius(effective_count, parameters):
    n, p = float(effective_count), parameters
    if not math.isfinite(n) or n < 0:
        raise ValueError('effective count must be finite and nonnegative')
    return (p['coefficient'] * p['noise_bound']
            * math.sqrt(p['d'] / p['lambda_proxy'] * (1 + math.log1p(n)) / (1 + n))
            + p['ridge'] * p['norm_bound'] / (p['ridge'] + n * p['lambda_proxy']))


def empirical_schedule(parameters, prefix_policy, arms, gamma):
    if prefix_policy not in (0, 1):
        raise ValueError('prefix policy must be uniform (0) or LinUCB (1)')
    if arms < 2 and prefix_policy == 1:
        raise ValueError('LinUCB certification counting requires K >= 2')
    positive = ('coefficient', 'd', 'lambda_proxy', 'ridge', 'norm_bound')
    if any(not math.isfinite(parameters[k]) or parameters[k] <= 0 for k in positive):
        raise ValueError('invalid empirical radius parameters')
    if not math.isfinite(parameters['noise_bound']) or parameters['noise_bound'] < 0:
        raise ValueError('noise bound must be finite and nonnegative')
    if not math.isfinite(gamma) or gamma <= 0:
        raise ValueError('gap must be finite and positive')
    scale = math.log(arms) if prefix_policy else 1.
    cutoff = gamma / 4
    
    lower, upper = 0, 1
    while count_radius(upper / scale, parameters) >= cutoff:
        lower, upper = upper, upper * 2
        if upper > 2**52:
            raise ValueError('empirical crossing exceeds exactly representable counts')
    while lower + 1 < upper:
        middle = (lower + upper) // 2
        if count_radius(middle / scale, parameters) < cutoff:
            upper = middle
        else:
            lower = middle
    return dict(certification_rule='empirical_radius_inverse_log_k' if prefix_policy
                else 'empirical_radius_uniform_unit',
                certification_increment=1. / scale, admission_own_count=upper,
                radius_parameters=dict(parameters), radius_cutoff=cutoff,
                radius_at_admission=count_radius(upper / scale, parameters),
                radius_before_admission=count_radius((upper - 1) / scale, parameters))
