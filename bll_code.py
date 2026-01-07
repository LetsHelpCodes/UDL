"""
Bayesian Last-Layer Active Learning Baseline
"""

import random
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm.auto import tqdm
import matplotlib.pyplot as plt


# 0) Setup
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_CLASSES = 10
NUM_FEATURES = 128

INITIAL_LABELS_PER_CLASS = 2
VALIDATION_SET_SIZE = 100

ACQUISITION_BATCH_SIZE = 10
NUM_ACQUISITION_STEPS = 100
NUM_REPETITIONS = 3

BATCH_SIZE = 64
EPOCHS = 50

LEARNING_RATE = 1.0
WEIGHT_DECAY_GRID = [1e-5, 1e-4, 3e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3]

# Bayesian last-layer hyperparameters
PRIOR_VARIANCE = 1.0 # Scalar (isotropic prior over weights)
NOISE_VARIANCE = 0.01 # Scalar (isotropic noise, shared across all outputs)

# Feature normalisation inside backbone
USE_FEATURE_NORMALISATION = False

# MFVI coordinate-ascent iterations (only used when learning noise variance)
MFVI_ITERATIONS = 10

PLOT_X_MIN = 0
PLOT_X_MAX = 1000
PLOT_Y_MIN_RMSE = 0.0
PLOT_Y_MAX_RMSE = 0.30

SEED_PLAN = {
    "split_seed_base": 1238,
    "weight_decay_seed_base": 200008,
    "train_seed_base": 300008,
    "acquisition_seed_base": 600008,
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_torch_generator(seed):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


# 1) Model (Backbone + Linear Head)
class CNNBackbone(nn.Module):
    # CNN feature extractor returning features in R^K
    def __init__(self, num_features, dropout_after_pool, dropout_after_dense, use_normalisation):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=4)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=32, kernel_size=4)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout(p=dropout_after_pool)
        self.fc1 = nn.Linear(in_features=32 * 11 * 11, out_features=num_features)
        self.dropout2 = nn.Dropout(p=dropout_after_dense)
        self.use_normalisation = use_normalisation

    def forward(self, x):
        x = self.conv1(x)
        x = torch.relu(x)
        x = self.conv2(x)
        x = torch.relu(x)
        x = self.pool(x)
        x = self.dropout1(x)
        x = torch.flatten(x, start_dim=1)
        x = self.fc1(x)
        x = torch.relu(x)
        x = self.dropout2(x)
        if self.use_normalisation:
            x = F.normalize(x, p=2, dim=1, eps=1e-8)
        return x


class LinearHead(nn.Module):
    # Linear last layer
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)

    def forward(self, phi):
        return self.linear(phi)


class FullModel(nn.Module):
    # Standard CNN for point-estimate pretraining
    def __init__(self, num_features, num_outputs, use_normalisation):
        super().__init__()
        self.backbone = CNNBackbone(
            num_features=num_features,
            dropout_after_pool=0.25,
            dropout_after_dense=0.5,
            use_normalisation=use_normalisation,
        )
        self.head = LinearHead(num_features, num_outputs)

    def forward(self, x):
        phi = self.backbone(x)
        return self.head(phi)


# 2) Data
def load_mnist():
    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST("./data", train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST("./data", train=False, download=True, transform=transform)
    return train_dataset, test_dataset


def one_hot(labels, num_classes):
    return F.one_hot(labels, num_classes).float()


def choose_balanced_initial_indices(train_dataset, labels_per_class, seed):
    set_seed(seed)
    targets = train_dataset.targets.cpu().numpy()
    chosen_indices = []
    for class_id in range(NUM_CLASSES):
        class_member_indices = np.where(targets == class_id)[0]
        sampled_indices = np.random.choice(class_member_indices, size=labels_per_class, replace=False)
        chosen_indices.extend(sampled_indices.tolist())
    return chosen_indices


def choose_validation_indices(train_dataset, excluded_indices, validation_size, seed):
    set_seed(seed)
    excluded_set = set(excluded_indices)
    candidate_indices = [i for i in range(len(train_dataset)) if i not in excluded_set]
    sampled_validation_indices = np.random.choice(candidate_indices, size=validation_size, replace=False)
    return sampled_validation_indices.tolist()


def make_mnist_split(train_dataset, split_seed):
    labelled_indices = choose_balanced_initial_indices(
        train_dataset=train_dataset,
        labels_per_class=INITIAL_LABELS_PER_CLASS,
        seed=split_seed,
    )
    validation_seed = split_seed + 1
    validation_indices = choose_validation_indices(
        train_dataset=train_dataset,
        excluded_indices=labelled_indices,
        validation_size=VALIDATION_SET_SIZE,
        seed=validation_seed,
    )
    labelled_set = set(labelled_indices)
    validation_set = set(validation_indices)

    pool_indices = [i for i in range(len(train_dataset)) if (i not in labelled_set) and (i not in validation_set)]
    pool_indices.sort()
    return labelled_indices, validation_indices, pool_indices


# 3) Training + evaluation
def train_backbone_model(model, data_loader, weight_decay):
    # Adadelta optimisation on MSE targets
    model.train()  # Dropout is active during pretraining
    optimizer = optim.Adadelta(
        model.parameters(),
        lr=LEARNING_RATE,
        rho=0.95,
        eps=1e-8,
        weight_decay=weight_decay,
    )
    loss_fn = nn.MSELoss()

    for _epoch in range(EPOCHS):
        for batch_images, batch_labels in data_loader:
            batch_images = batch_images.to(DEVICE)
            batch_labels = batch_labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(batch_images)
            targets = one_hot(batch_labels, NUM_CLASSES)
            loss = loss_fn(outputs, targets)
            loss.backward()
            optimizer.step()


def pretrain_backbone(train_dataset, labelled_indices, weight_decay, seed):
    set_seed(seed)
    train_generator = make_torch_generator(seed)

    labelled_subset = Subset(train_dataset, labelled_indices)
    train_loader = DataLoader(
        labelled_subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=train_generator,
    )

    model = FullModel(
        num_features=NUM_FEATURES,
        num_outputs=NUM_CLASSES,
        use_normalisation=USE_FEATURE_NORMALISATION,
    ).to(DEVICE)

    train_backbone_model(model, train_loader, weight_decay=weight_decay)

    backbone = model.backbone
    backbone.eval() # Freeze and disable dropout for Bayesian stage
    return backbone


@torch.no_grad()
def evaluate_rmse_full_model(model, data_loader):
    # Used only for weight-decay tuning
    model.eval()
    predictions_list = []
    targets_list = []

    for batch_images, batch_labels in data_loader:
        batch_images = batch_images.to(DEVICE)
        batch_labels = batch_labels.to(DEVICE)

        outputs = model(batch_images)
        predictions_list.append(outputs.cpu())
        targets_list.append(one_hot(batch_labels, NUM_CLASSES).cpu())

    predictions = torch.cat(predictions_list, dim=0)
    targets = torch.cat(targets_list, dim=0)
    rmse = torch.sqrt(((predictions - targets) ** 2).mean()).item()
    return rmse


@torch.no_grad()
def evaluate_rmse(backbone, bayesian_layer, data_loader):
    backbone.eval()
    predictions_list = []
    targets_list = []

    for batch_images, batch_labels in data_loader:
        batch_images = batch_images.to(DEVICE)
        batch_labels = batch_labels.to(DEVICE)

        phi_batch = backbone(batch_images)
        predictive_mean, _predictive_variance = bayesian_layer.predict(phi_batch)

        predictions_list.append(predictive_mean.cpu())
        targets_list.append(one_hot(batch_labels, NUM_CLASSES).cpu())

    predictions = torch.cat(predictions_list, dim=0)
    targets = torch.cat(targets_list, dim=0)
    rmse = torch.sqrt(((predictions - targets) ** 2).mean()).item()
    return rmse


# 4) Weight decay tuning (done once per repetition)
def tune_weight_decay(train_dataset, labelled_indices, validation_indices, seed):
    set_seed(seed)

    validation_subset = Subset(train_dataset, validation_indices)
    validation_loader = DataLoader(validation_subset, batch_size=BATCH_SIZE, shuffle=False)

    best_weight_decay = WEIGHT_DECAY_GRID[0]
    best_validation_rmse = float("inf")

    for candidate_weight_decay in tqdm(WEIGHT_DECAY_GRID, desc="Tune weight decay", leave=False):
        set_seed(seed)
        train_generator = make_torch_generator(seed)

        labelled_subset = Subset(train_dataset, labelled_indices)
        train_loader = DataLoader(
            labelled_subset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=train_generator,
        )

        model = FullModel(
            num_features=NUM_FEATURES,
            num_outputs=NUM_CLASSES,
            use_normalisation=USE_FEATURE_NORMALISATION,
        ).to(DEVICE)

        train_backbone_model(model, train_loader, weight_decay=candidate_weight_decay)

        validation_rmse = evaluate_rmse_full_model(model, validation_loader)
        if validation_rmse < best_validation_rmse:
            best_validation_rmse = validation_rmse
            best_weight_decay = candidate_weight_decay

    return best_weight_decay


# 5) Bayesian last layer with analytic posterior (full KxK covariance over features)
class AnalyticBayesianLastLayer:
    def __init__(self, prior_variance, noise_variance):
        self.prior_variance = float(prior_variance)
        self.noise_variance = float(noise_variance)
        self.posterior_covariance = None
        self.posterior_mean = None
        self.num_outputs = None

    def fit(self, Phi, Y):
        self.num_outputs = Y.shape[1]
        num_features = Phi.shape[1]
        identity = torch.eye(num_features, device=Phi.device, dtype=Phi.dtype)

        PhiT_Phi = Phi.T @ Phi
        precision = PhiT_Phi / self.noise_variance + identity / self.prior_variance

        # Compute posterior covariance and mean
        self.posterior_covariance = torch.linalg.solve(precision, identity)
        self.posterior_mean = torch.linalg.solve(precision, (Phi.T @ Y) / self.noise_variance)

    @torch.no_grad()
    def predict(self, phi_batch):
        # Predictive mean
        predictive_mean = phi_batch @ self.posterior_mean

        # Epistemic variance (scalar per point)
        weighted_phi = phi_batch @ self.posterior_covariance
        epistemic_scalar = (weighted_phi * phi_batch).sum(dim=1)

        # Total variance (scalar per point, broadcast to D outputs)
        total_scalar = self.noise_variance + epistemic_scalar
        predictive_variance = total_scalar.unsqueeze(1).expand(-1, self.num_outputs)
        return predictive_mean, predictive_variance

    @torch.no_grad()
    def acquisition_score(self, phi_batch):
        # Trace of epistemic covariance (Full Matrix Case)
        weighted_phi = phi_batch @ self.posterior_covariance
        epistemic_scalar = (weighted_phi * phi_batch).sum(dim=1)
        # Total trace is sum across D outputs
        return epistemic_scalar * self.num_outputs


# 6) Bayesian last layer with MFVI (diagonal, shared variance across outputs)
class MFVIBayesianLastLayer:
    def __init__(self, prior_variance, noise_variance, num_iterations, learn_noise, min_noise_variance):
        self.prior_variance = float(prior_variance)
        self.noise_variance = float(noise_variance)
        self.num_iterations = int(num_iterations)
        self.learn_noise = bool(learn_noise)
        self.min_noise_variance = float(min_noise_variance)

        self.posterior_mean = None
        self.posterior_variance = None

    def fit(self, Phi, Y):
        num_samples, num_features = Phi.shape
        num_outputs = Y.shape[1]
        device = Phi.device
        dtype = Phi.dtype

        identity = torch.eye(num_features, device=device, dtype=dtype)
        PhiT_Phi = Phi.T @ Phi
        PhiT_Y = Phi.T @ Y
        diag_PhiT_Phi = torch.diag(PhiT_Phi)

        noise_var = torch.tensor(self.noise_variance, device=device, dtype=dtype)

        iterations = self.num_iterations if self.learn_noise else 1

        for iteration in range(iterations):
            # 1) Mean update (same linear system as analytic)
            precision = PhiT_Phi / noise_var + identity / self.prior_variance
            posterior_mean = torch.linalg.solve(precision, PhiT_Y / noise_var)

            # 2) Variance update (diagonal approximation)
            precision_diag = diag_PhiT_Phi / noise_var + (1.0 / self.prior_variance)
            var_per_feature = 1.0 / precision_diag
            posterior_variance = var_per_feature.unsqueeze(1).expand(num_features, num_outputs).clone()

            # 3) Optional noise update (coordinate ascent)
            if self.learn_noise:
                residual = Y - Phi @ posterior_mean
                squared_residual_sum = (residual ** 2).sum()
                variance_contribution = (diag_PhiT_Phi * var_per_feature).sum() * num_outputs

                noise_var = (squared_residual_sum + variance_contribution) / (num_samples * num_outputs)
                noise_var = torch.clamp(noise_var, min=self.min_noise_variance)

        self.posterior_mean = posterior_mean.detach()
        self.posterior_variance = posterior_variance.detach()
        self.noise_variance = float(noise_var.detach().cpu().item())

    @torch.no_grad()
    def predict(self, phi_batch):
        predictive_mean = phi_batch @ self.posterior_mean
        epistemic = (phi_batch ** 2) @ self.posterior_variance
        total_variance = self.noise_variance + epistemic
        return predictive_mean, total_variance

    @torch.no_grad()
    def acquisition_score(self, phi_batch):
        # Trace of epistemic covariance (Diagonal Matrix Case)
        epistemic = (phi_batch ** 2) @ self.posterior_variance
        # Sum across D outputs
        return epistemic.sum(dim=1)


# 7) Acquisition helpers
def select_top_k_positions(scores, num_to_select):
    if num_to_select <= 0:
        return []
    num_pool_points = len(scores)
    if num_pool_points == 0:
        return []

    actual_k = min(num_to_select, num_pool_points)

    pool_positions = np.arange(num_pool_points, dtype=np.int64)
    np.random.shuffle(pool_positions)
    sort_order = np.argsort(scores[pool_positions], kind="mergesort")
    sorted_pool_positions = pool_positions[sort_order]

    chosen_positions = sorted_pool_positions[-actual_k:]
    return chosen_positions.tolist()


@torch.no_grad()
def acquire_predictive_variance(pool_loader, backbone, bayesian_layer, num_to_select):
    backbone.eval()
    all_scores = []

    for batch_images, _batch_labels in pool_loader:
        batch_images = batch_images.to(DEVICE)
        phi_batch = backbone(batch_images)
        scores = bayesian_layer.acquisition_score(phi_batch)
        all_scores.extend(scores.cpu().numpy().tolist())

    scores_array = np.array(all_scores, dtype=np.float32)
    actual_k = min(num_to_select, len(scores_array))
    return select_top_k_positions(scores_array, actual_k)


def acquire_random(pool_loader, backbone, bayesian_layer, num_to_select):
    pool_size = len(pool_loader.dataset)
    actual_k = min(num_to_select, pool_size)
    pool_positions = np.arange(pool_size)
    chosen_positions = np.random.choice(pool_positions, size=actual_k, replace=False)
    return chosen_positions.tolist()


# 8) Active learning loop
def active_learning_run(
    train_dataset,
    test_dataset,
    initial_labelled_indices,
    initial_pool_indices,
    acquisition_fn,
    inference_method,
    weight_decay,
    num_steps,
    seed_base_train,
    seed_base_acquisition,
    method_name_for_progress,
):
    labelled_indices = list(initial_labelled_indices)
    pool_indices = list(initial_pool_indices)

    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

    acquired_counts = []
    rmse_history = []

    progress_bar = tqdm(range(num_steps + 1), desc=method_name_for_progress, leave=False)

    for step in progress_bar:
        # 1) Train backbone from scratch
        train_seed = seed_base_train + step
        backbone = pretrain_backbone(
            train_dataset=train_dataset,
            labelled_indices=labelled_indices,
            weight_decay=weight_decay,
            seed=train_seed,
        )

        # 2) Build design matrix Φ and targets Y from labelled set
        labelled_loader = DataLoader(
            Subset(train_dataset, labelled_indices),
            batch_size=256,
            shuffle=False,
        )
        Phi_list = []
        Y_list = []

        with torch.no_grad():
            for batch_images, batch_labels in labelled_loader:
                batch_images = batch_images.to(DEVICE)
                batch_labels = batch_labels.to(DEVICE)
                Phi_list.append(backbone(batch_images))
                Y_list.append(one_hot(batch_labels, NUM_CLASSES))

        Phi = torch.cat(Phi_list, dim=0)
        Y = torch.cat(Y_list, dim=0)

        # 3) Fit Bayesian last layer
        if inference_method == "analytic":
            bayesian_layer = AnalyticBayesianLastLayer(
                prior_variance=PRIOR_VARIANCE,
                noise_variance=NOISE_VARIANCE,
            )
        elif inference_method == "mfvi_fixed":
            bayesian_layer = MFVIBayesianLastLayer(
                prior_variance=PRIOR_VARIANCE,
                noise_variance=NOISE_VARIANCE,
                num_iterations=MFVI_ITERATIONS,
                learn_noise=False,
                min_noise_variance=1e-6,
            )
        elif inference_method == "mfvi_learned":
            bayesian_layer = MFVIBayesianLastLayer(
                prior_variance=PRIOR_VARIANCE,
                noise_variance=NOISE_VARIANCE,
                num_iterations=MFVI_ITERATIONS,
                learn_noise=True,
                min_noise_variance=1e-6,
            )
        else:
            raise ValueError(f"Unknown inference_method: {inference_method}")

        bayesian_layer.fit(Phi, Y)

        # 4) Evaluate RMSE on test set
        test_rmse = evaluate_rmse(backbone, bayesian_layer, test_loader)

        num_initial = INITIAL_LABELS_PER_CLASS * NUM_CLASSES
        num_labelled = len(labelled_indices)
        num_acquired_from_pool = num_labelled - num_initial

        acquired_counts.append(num_acquired_from_pool)
        rmse_history.append(test_rmse)

        progress_bar.set_postfix({"RMSE": f"{test_rmse:.4f}"})

        noise_str = ""
        if inference_method.startswith("mfvi"):
            noise_str = f" | noise_variance={bayesian_layer.noise_variance:.4g}"

        message = (
            "[" + method_name_for_progress + "] "
            + "step " + str(step) + "/" + str(num_steps)
            + " | acquired=" + str(num_acquired_from_pool)
            + " | test_rmse=" + f"{test_rmse:.4f}"
            + noise_str
        )
        print(message)

        # 5) Stop conditions
        if step == num_steps:
            break
        if len(pool_indices) == 0:
            break

        # 6) Acquire from pool
        pool_subset = Subset(train_dataset, pool_indices)
        pool_loader = DataLoader(pool_subset, batch_size=256, shuffle=False)

        acquisition_seed = seed_base_acquisition + step
        set_seed(acquisition_seed)

        actual_k = min(ACQUISITION_BATCH_SIZE, len(pool_indices))
        chosen_positions = acquisition_fn(pool_loader, backbone, bayesian_layer, actual_k)

        newly_labelled_indices = [pool_indices[pos] for pos in chosen_positions]
        labelled_indices.extend(newly_labelled_indices)

        newly_labelled_set = set(newly_labelled_indices)
        pool_indices = [idx for idx in pool_indices if idx not in newly_labelled_set]

    return np.array(acquired_counts), np.array(rmse_history)


# 9) Main experiment
def run_experiment():
    train_dataset, test_dataset = load_mnist()

    methods = [
        ("Random", acquire_random, "analytic"), # Random acquisition, but still uses analytic head for prediction
        ("Analytic-PredVar", acquire_predictive_variance, "analytic"),
        ("MFVI-PredVar (fixed)", acquire_predictive_variance, "mfvi_fixed"),
        ("MFVI-PredVar (learned σ²)", acquire_predictive_variance, "mfvi_learned"),
    ]

    runs_by_method_name = {name: [] for name, _, _ in methods}
    x_reference = None

    for rep in range(NUM_REPETITIONS):
        print("\nRepetition " + str(rep + 1) + " / " + str(NUM_REPETITIONS))

        split_seed = SEED_PLAN["split_seed_base"] + 100 * rep
        labelled_indices, validation_indices, pool_indices = make_mnist_split(train_dataset, split_seed=split_seed)

        weight_decay_seed = SEED_PLAN["weight_decay_seed_base"] + 1000 * rep
        best_weight_decay = tune_weight_decay(
            train_dataset=train_dataset,
            labelled_indices=labelled_indices,
            validation_indices=validation_indices,
            seed=weight_decay_seed,
        )
        print("Best weight decay = " + str(best_weight_decay))

        seed_base_train = SEED_PLAN["train_seed_base"] + 1000 * rep
        seed_base_acquisition = SEED_PLAN["acquisition_seed_base"] + 1000 * rep

        for method_name, acquisition_fn, inference_method in methods:
            x, rmse_hist = active_learning_run(
                train_dataset=train_dataset,
                test_dataset=test_dataset,
                initial_labelled_indices=labelled_indices,
                initial_pool_indices=pool_indices,
                acquisition_fn=acquisition_fn,
                inference_method=inference_method,
                weight_decay=best_weight_decay,
                num_steps=NUM_ACQUISITION_STEPS,
                seed_base_train=seed_base_train,
                seed_base_acquisition=seed_base_acquisition,
                method_name_for_progress=method_name,
            )
            runs_by_method_name[method_name].append(rmse_hist)
            if x_reference is None:
                x_reference = x

    results = {}
    for method_name in runs_by_method_name:
        rmse_matrix = np.stack(runs_by_method_name[method_name], axis=0)
        results[method_name] = {
            "x": x_reference,
            "rmse_mean": rmse_matrix.mean(axis=0),
            "rmse_std": rmse_matrix.std(axis=0),
        }
    return results


# 10) Plotting
def plot_all_methods(results, save_path):
    plt.figure(figsize=(8, 6))

    for method_name in results:
        x = results[method_name]["x"]
        rmse_mean = results[method_name]["rmse_mean"]
        rmse_std = results[method_name]["rmse_std"]

        within_limits = (x >= PLOT_X_MIN) & (x <= PLOT_X_MAX)
        x_plot = x[within_limits]
        mean_plot = rmse_mean[within_limits]
        std_plot = rmse_std[within_limits]

        plt.plot(x_plot, mean_plot, label=method_name, linewidth=2)
        plt.fill_between(x_plot, mean_plot - std_plot, mean_plot + std_plot, alpha=0.2)

    plt.xlabel("Acquired images")
    plt.ylabel("Test RMSE")
    plt.title("Bayesian Last-Layer Active Learning (MNIST)")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="upper right")
    plt.ylim(PLOT_Y_MIN_RMSE, PLOT_Y_MAX_RMSE)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print("Saved plot to " + save_path)


# 11) Run
results = run_experiment()
plot_all_methods(results, save_path="experiment_bll_all.png")