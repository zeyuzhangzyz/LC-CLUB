import math
import hashlib
import numpy as np
from lcclub.baselines.readable.environment import (
    smoothed_menus,
    problem as bounded_problem,
)
from lcclub.baselines.readable.common import validate_probabilities
from .arrivals import ArrivalSchedule
from .randomness import RNG_PROTOCOL, STREAM_IDS, stream_seed

BOUNDED_SPACES = ('constructed_h2a4b4', 'augmented_unit_sphere')
# Gaussian-perturbed contexts: centers on the unit sphere of H2+A4 (coordinates 0-5),
# on which all clusters agree, plus N(0, context_variance I) on all ten coordinates.
PERTURBED_SPACES = ('perturbed_h2a4',)
# The arms of a main-text space (same menu stream) plus N(0, context_variance I) on all ten coordinates,
# from the context_noise stream; rewards must be Gaussian, since means leave [0, 1].
NOISY_SPACES = {'perturbed_unit_sphere': 'unit_sphere', 'perturbed_constructed': 'constructed_h2a4b4'}
TEN_DIM_SPACES = (*BOUNDED_SPACES, 'unit_sphere', *PERTURBED_SPACES, *NOISY_SPACES)


def problem(users=50, clusters=5, d=5, gap=.8):
    if clusters != d or users % clusters or not 0 < gap < math.sqrt(2):
        raise ValueError("cluster construction requires d=m, equal clusters and 0<gap<sqrt(2)")
    
    contrast = (gap / math.sqrt(2)) * (np.eye(d) - np.ones((d, d)) / d)
    common = math.sqrt(1 - gap**2 / 2 * (1 - 1 / d)) * np.ones(d) / math.sqrt(d)
    labels = np.repeat(np.arange(clusters), users // clusters)
    return np.ascontiguousarray((contrast + common)[labels]), labels


def context_envelope(config, delta=.05):
    if config.get('arm_space') in (*BOUNDED_SPACES, 'unit_sphere', 'pllm'):
        return 1.
    
    return config['center_norm'] + math.sqrt(config['context_variance']) * (
        math.sqrt(config['d']) + math.sqrt(2 * math.log(config['rounds'] * config['arms'] / delta)))


class Source:
    def __init__(self, config, alpha, seed, generate_users=True):
        if config.get('rng_protocol', RNG_PROTOCOL) != RNG_PROTOCOL:
            raise ValueError(f'unsupported rng_protocol; expected {RNG_PROTOCOL}')
        self.config, self.alpha, self.seed = config, alpha, seed
        self.n, self.d, self.k = config['users'], config['d'], config['arms']
        self.arm_space = config.get('arm_space', 'smoothed_sphere')
        self.theta_protocol = config.get('theta_protocol', 'fixed')
        if self.theta_protocol not in ('fixed', 'b4_orthogonal'):
            raise ValueError(f'unknown theta_protocol: {self.theta_protocol!r}')
        self.catalog = None
        if (self.theta_protocol == 'b4_orthogonal'
                and self.arm_space not in TEN_DIM_SPACES):
            raise ValueError('theta_protocol b4_orthogonal requires a ten-dimensional H2/A4/B4 problem')
        if self.arm_space == 'pllm':
            # PersonalLLM catalog: contexts are the 8 responses of a uniformly drawn prompt, each
            # described by its whitened reward-model scores; persona j scores by reward model j.
            from pathlib import Path
            catalog = np.load(Path(__file__).resolve().parents[1] / config['pllm_catalog'])
            self.catalog = np.ascontiguousarray(catalog['X'])
            centers = np.asarray(catalog['centers'], dtype=np.float64)
            m = config['clusters']
            if (self.theta_protocol != 'fixed' or self.catalog.shape[1:] != (self.k, self.d)
                    or centers.shape != (m, self.d) or self.n % m):
                raise ValueError('pllm requires theta_protocol fixed, K=8, d=10 and m=10 personas')
            self.labels = np.repeat(np.arange(m), self.n // m)
            mode = config.get('persona_mode', 'exact')
            if mode == 'exact':
                self.theta = np.ascontiguousarray(centers[self.labels])
            elif mode == 'dirichlet':
                # Dirichlet(alpha) weights conditioned on the nominal persona carrying the largest
                # weight: by exchangeability, swap the largest weight into the nominal coordinate.
                rng = np.random.default_rng(stream_seed(seed, 'theta_rotation'))
                weights = rng.dirichlet(config['persona_alpha'] * np.ones(m), size=self.n)
                top = weights.argmax(1)
                rows = np.arange(self.n)
                weights[rows, top], weights[rows, self.labels] = (weights[rows, self.labels].copy(),
                                                                  weights[rows, top].copy())
                assert (weights.argmax(1) == self.labels).all()
                self.theta = np.ascontiguousarray(weights @ centers)
            else:
                raise ValueError(f'unknown persona_mode {mode!r}')
            self.gamma = float(catalog['gap'])
            if not math.isclose(config['gap'], self.gamma, rel_tol=0., abs_tol=1e-12):
                raise ValueError('configured gap differs from the catalog persona gap')
            self.lambda_x = float(catalog['lambda_x'])
        elif self.arm_space in TEN_DIM_SPACES:
            if self.arm_space in PERTURBED_SPACES:
                if (self.d != 10 or not config['context_variance'] > 0.
                        or not config['center_norm'] > 0.):
                    raise ValueError('perturbed arm spaces require d=10 and positive center norm/variance')
            elif self.arm_space in NOISY_SPACES:
                if self.d != 10 or not config['context_variance'] > 0. or config['center_norm'] != 1.:
                    raise ValueError('noisy main-text spaces require d=10, unit centers and positive variance')
            elif self.d != 10 or config['context_variance'] != 0. or config['center_norm'] != 1.:
                raise ValueError('bounded arm spaces require d=10, no smoothing, unit norm')
            if 'preference_centers' in config:
                centers = np.asarray(config['preference_centers'], dtype=np.float64)
                clusters = config['clusters']
                if (centers.shape != (clusters, self.d) or not np.isfinite(centers).all()
                        or clusters < 2 or self.n % clusters):
                    raise ValueError('invalid supplied preference centers')
                distances = np.linalg.norm(centers[:, None] - centers[None, :], axis=-1)
                actual_gap = distances[np.triu_indices(clusters, 1)].min()
                if (not math.isclose(actual_gap, config['gap'], rel_tol=0., abs_tol=1e-10)
                        or np.linalg.norm(centers, axis=1).max() > 1 + 1e-12):
                    raise ValueError('supplied centers do not match the configured gap/norm')
                self.labels = np.repeat(np.arange(clusters), self.n // clusters)
                self.theta = np.ascontiguousarray(centers[self.labels])
                self.gamma = config['gap']
            else:
                self.theta, self.labels, self.gamma = bounded_problem(
                    n_users=self.n, n_clusters=config['clusters'])
            if not math.isclose(config['gap'], self.gamma, rel_tol=0., abs_tol=1e-12):
                raise ValueError('configured gap differs from the existing preference construction')
            if self.arm_space in PERTURBED_SPACES:
                # E[xx^T] = center_norm^2/6 + variance on H2+A4 and variance on B4.
                self.lambda_x = float(config['context_variance'])
            elif self.arm_space in NOISY_SPACES:
                # Independent noise adds its variance to every eigenvalue of the base second moment.
                base_lambda = 1. / self.d if NOISY_SPACES[self.arm_space] == 'unit_sphere' else 1. / 18.
                self.lambda_x = base_lambda + float(config['context_variance'])
            else:
                self.lambda_x = 1. / self.d if self.arm_space == 'unit_sphere' else 1. / 18.
        elif self.arm_space == 'smoothed_sphere':
            self.theta, self.labels = problem(self.n, config['clusters'], self.d, config['gap'])
            self.gamma = config['gap']
            self.lambda_x = config['context_variance'] + config['center_norm']**2 / self.d
        else:
            raise ValueError(f'unknown arm space: {self.arm_space}')
        if 'preference_centers' in config and self.arm_space not in TEN_DIM_SPACES:
            raise ValueError('supplied centers require an existing ten-dimensional arm space')
        _, center_indices = np.unique(self.labels, return_index=True)
        base_centers = self.theta[center_indices].copy()
        self.theta_base_centers_sha256 = hashlib.sha256(base_centers.astype('<f8').tobytes()).hexdigest()
        self.theta_rotation = None
        if self.theta_protocol == 'b4_orthogonal':
            rng = np.random.default_rng(stream_seed(seed, 'theta_rotation'))
            rotation, triangular = np.linalg.qr(rng.normal(size=(4, 4)))
            
            
            rotation *= np.where(np.diag(triangular) < 0., -1., 1.)
            centers = base_centers.copy()
            centers[:, 6:] = base_centers[:, 6:] @ rotation
            self.theta = np.ascontiguousarray(centers[self.labels])
            self.theta_rotation = rotation
        self.theta_centers_sha256 = hashlib.sha256(
            self.theta[center_indices].astype('<f8').tobytes()).hexdigest()
        self.reward_model = config.get('reward_model', 'gaussian')
        if self.reward_model not in ('gaussian', 'bernoulli', 'centered_bernoulli'):
            raise ValueError(f'unknown reward model: {self.reward_model}')
        if self.reward_model == 'bernoulli' and self.arm_space not in BOUNDED_SPACES:
            raise ValueError('Bernoulli feedback requires one of the existing bounded spaces')
        if (self.reward_model == 'centered_bernoulli') != (self.arm_space == 'pllm'):
            raise ValueError('pllm uses centred binary feedback, and only pllm does')
        self.reward_mode = {'gaussian': 0, 'bernoulli': 1, 'centered_bernoulli': 2}[self.reward_model]
        self.arrival = ArrivalSchedule(self.labels, config['rounds'], alpha, seed, config.get('arrival'))
        self.users = self.arrival.generate() if generate_users else None
        self.probabilities = self.arrival.probabilities

    def arrival_metadata(self):
        return self.arrival.metadata()

    def seed_lineage(self):
        result = dict(experiment_seed=self.seed, rng='numpy.default_rng/PCG64',
                    rng_protocol=RNG_PROTOCOL,
                    seed_sequence='entropy=experiment_seed; spawn_key=(2, stream_id, block_start)',
                    stream_ids=STREAM_IDS,
                    block_start='zero-based context block start; zero for non-context streams',
                    reward_draw_seed=stream_seed(self.seed, 'rewards').state,
                    uniform_arm_seed=stream_seed(self.seed, 'uniform_arms').state,
                    block=self.config['block'],
                    theta_generation=('fixed H2/A4/B4 preferences; rotation seed=123, common seed=999; '
                                      'independent of experiment_seed'
                                      if self.arm_space != 'smoothed_sphere'
                                      else 'deterministic simplex; independent of experiment_seed'))
        if 'preference_centers' in self.config:
            result['theta_generation'] = 'supplied fixed preference centers; independent of experiment_seed'
        result.update(theta_protocol=self.theta_protocol,
                      theta_base_centers_sha256=self.theta_base_centers_sha256,
                      theta_centers_sha256=self.theta_centers_sha256)
        if self.theta_rotation is not None:
            result['theta_base_generation'] = result['theta_generation']
            result['theta_generation'] = 'one experiment-seeded common B4 orthogonal transform; fixed throughout run'
            result['theta_rotation_seed'] = stream_seed(self.seed, 'theta_rotation').state
            result['theta_rotation_matrix'] = self.theta_rotation.tolist()
            result['theta_rotation_convention'] = 'row centers[:, 6:10] @ Q; coordinates 0:6 unchanged'
        if self.arrival.model == 'zipf':
            result.update(arrivals_rank_seed=self.arrival.order_seed.state,
                          arrivals_sample_seed=self.arrival.sample_seed.state)
        else:
            result['arrival'] = self.arrival_metadata()
        return result

    def batches(self):
        cfg = self.config
        if self.users is None:
            raise RuntimeError('this Source was prepared without generating arrivals')
        noise_rng = np.random.default_rng(stream_seed(self.seed, 'rewards'))
        choice_rng = np.random.default_rng(stream_seed(self.seed, 'uniform_arms'))
        for start in range(0, cfg['rounds'], cfg['block']):
            users = self.users[start:start + cfg['block']]
            menu_seed = stream_seed(self.seed, 'contexts', start)
            if self.arm_space == 'unit_sphere':
                
                
                X = smoothed_menus(len(users), self.k, self.d, 'gaussian_sphere',
                                   menu_seed, noise_variance=0.)
            elif self.arm_space in BOUNDED_SPACES:
                X = smoothed_menus(len(users), self.k, self.d, self.arm_space,
                                   menu_seed, noise_variance=0.)
            elif self.arm_space == 'pllm':
                X = self.catalog[np.random.default_rng(menu_seed).integers(len(self.catalog), size=len(users))]
            elif self.arm_space in NOISY_SPACES:
                base = NOISY_SPACES[self.arm_space]
                X = smoothed_menus(len(users), self.k, self.d, 'gaussian_sphere' if base == 'unit_sphere' else base,
                                   menu_seed, noise_variance=0.)
                X = X + np.random.default_rng(stream_seed(self.seed, 'context_noise', start)).normal(
                    0., math.sqrt(cfg['context_variance']), X.shape)
            elif self.arm_space in PERTURBED_SPACES:
                X = np.zeros((len(users), self.k, self.d))
                X[:, :, :6] = cfg['center_norm'] * smoothed_menus(
                    len(users), self.k, 6, 'gaussian_sphere', menu_seed, noise_variance=0.)
                X += np.random.default_rng(stream_seed(self.seed, 'context_noise', start)).normal(
                    0., math.sqrt(cfg['context_variance']), X.shape)
            else:
                
                centers = cfg['center_norm'] * smoothed_menus(
                    len(users), self.k, self.d, 'gaussian_sphere', menu_seed, noise_variance=0.)
                X = centers + np.random.default_rng(stream_seed(self.seed, 'context_noise', start)).normal(
                    0., math.sqrt(cfg['context_variance']), centers.shape)
            means = np.einsum('tkd,td->tk', X, self.theta[users])
            if self.reward_mode == 2:
                # 1% of (arm, persona) means exceed +-1/2 by construction of the catalog; clip them.
                means = np.clip(means, -.5, .5)
                validate_probabilities(means + .5)
                noise = noise_rng.random(len(users))
            elif self.reward_mode:
                validate_probabilities(means)
                noise = noise_rng.random(len(users))
            else:
                noise = noise_rng.normal(0., cfg['reward_sd'], len(users))
            choices = choice_rng.integers(self.k, size=len(users))
            yield start, (X, means, noise, choices, users)
