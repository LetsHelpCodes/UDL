"""
Extension for "Deep Bayesian Active Learning with Image Data"

Stability-Adjusted BALD (SA-BALD)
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

INITIAL_LABELS_PER_CLASS = 2
VALIDATION_SET_SIZE = 100

ACQUISITION_BATCH_SIZE = 10
NUM_ACQUISITION_STEPS = 100
NUM_REPETITIONS = 3

BATCH_SIZE = 64
EPOCHS = 50

LEARNING_RATE = 1.0
WEIGHT_DECAY_GRID = [1e-5, 1e-4, 3e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3]

MC_SAMPLES_FOR_ACQUISITION = 20
MC_SAMPLES_FOR_TEST = 20
MC_SAMPLES_FOR_VALIDATION = 30

PLOT_X_MIN = 0
PLOT_X_MAX = 500
PLOT_Y_MIN = 70
PLOT_Y_MAX = 100

SEED_PLAN = {
    "split_seed_base": 12388,
    "weight_decay_seed_base": 20000188,
    "train_seed_base": 30000188,
    "acquisition_seed_base": 60000188,
}

# SA-BALD hyperparams
SA_BALD_FILTER_MULTIPLIER = 20 # candidate set size = multiplier * batch_size
SA_BALD_LAMBDA_MAX = 0.08 # max penalty weight
SA_BALD_WARMUP_STEPS = 10 # warm up lambda linearly for first steps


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


def save_rng_state():
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    return cpu_state, cuda_state


def restore_rng_state(cpu_state, cuda_state):
    torch.set_rng_state(cpu_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)


# 1) Model
class BayesianCNN(nn.Module):
    def __init__(self, dropout_after_pool=0.25, dropout_after_dense=0.5):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=4)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=32, kernel_size=4)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout(p=dropout_after_pool)
        self.fc1 = nn.Linear(in_features=32 * 11 * 11, out_features=128)
        self.dropout2 = nn.Dropout(p=dropout_after_dense)
        self.fc2 = nn.Linear(in_features=128, out_features=NUM_CLASSES)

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
        logits = self.fc2(x)
        return logits


# 2) Data
def load_mnist():
    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST("./data", train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST("./data", train=False, download=True, transform=transform)
    return train_dataset, test_dataset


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
    candidate_indices = []
    for dataset_index in range(len(train_dataset)):
        if dataset_index not in excluded_set:
            candidate_indices.append(dataset_index)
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

    pool_indices = []
    for dataset_index in range(len(train_dataset)):
        if (dataset_index not in labelled_set) and (dataset_index not in validation_set):
            pool_indices.append(dataset_index)
    pool_indices.sort()
    return labelled_indices, validation_indices, pool_indices


# 3) Training + evaluation
def train_model(model, data_loader, weight_decay):
    model.train()  # keep dropout active during training
    optimizer = optim.Adadelta(
        model.parameters(),
        lr=LEARNING_RATE,
        rho=0.95,
        eps=1e-8,
        weight_decay=weight_decay,
    )
    loss_fn = nn.CrossEntropyLoss()
    for _epoch in range(EPOCHS):
        for batch_images, batch_labels in data_loader:
            batch_images = batch_images.to(DEVICE)
            batch_labels = batch_labels.to(DEVICE)
            optimizer.zero_grad()
            logits = model(batch_images)
            loss = loss_fn(logits, batch_labels)
            loss.backward()
            optimizer.step()


@torch.no_grad()
def predict_probabilities_mc_dropout(model, images, mc_samples):
    # MC dropout: keep model in train mode at test-time to sample dropout masks
    model.train()
    probability_samples = []
    for _sample in range(mc_samples):
        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        probability_samples.append(probs)
    return torch.stack(probability_samples, dim=0)


@torch.no_grad()
def accuracy_mc_dropout(model, data_loader, mc_samples):
    num_correct = 0
    num_total = 0
    for batch_images, batch_labels in data_loader:
        batch_images = batch_images.to(DEVICE)
        batch_labels = batch_labels.to(DEVICE)
        prob_samples = predict_probabilities_mc_dropout(model, batch_images, mc_samples)
        mean_probs = prob_samples.mean(dim=0)
        predictions = torch.argmax(mean_probs, dim=1)
        num_correct += (predictions == batch_labels).sum().item()
        num_total += len(batch_labels)
    return 100.0 * float(num_correct) / float(num_total)


# 4) Weight decay tuning
def tune_weight_decay_once_bayesian(train_dataset, labelled_indices, validation_indices, seed):
    set_seed(seed)
    validation_subset = Subset(train_dataset, validation_indices)
    validation_loader = DataLoader(validation_subset, batch_size=BATCH_SIZE, shuffle=False)

    best_weight_decay = WEIGHT_DECAY_GRID[0]
    best_validation_accuracy = -1.0

    for candidate_weight_decay in tqdm(WEIGHT_DECAY_GRID, desc="Tune weight decay (Bayesian)", leave=False):
        set_seed(seed)
        train_generator = make_torch_generator(seed)
        labelled_subset = Subset(train_dataset, labelled_indices)
        train_loader = DataLoader(
            labelled_subset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=train_generator,
        )
        model = BayesianCNN().to(DEVICE)
        train_model(model, train_loader, weight_decay=candidate_weight_decay)

        validation_accuracy = accuracy_mc_dropout(
            model=model,
            data_loader=validation_loader,
            mc_samples=MC_SAMPLES_FOR_VALIDATION,
        )
        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            best_weight_decay = candidate_weight_decay

    return best_weight_decay


# 5) Acquisition helpers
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


def to_numpy_list(tensor_1d):
    detached = tensor_1d.detach()
    on_cpu = detached.cpu()
    as_numpy = on_cpu.numpy()
    return as_numpy.tolist()


# 6) BALD
def compute_bald_scores(pool_loader, model, mc_samples):
    eps = 1e-10
    all_scores = []
    for batch_images, _batch_labels in pool_loader:
        batch_images = batch_images.to(DEVICE)
        prob_samples = predict_probabilities_mc_dropout(model, batch_images, mc_samples)

        mean_probs = prob_samples.mean(dim=0)
        log_mean_probs = torch.log(mean_probs + eps)
        predictive_entropy = -(mean_probs * log_mean_probs).sum(dim=1)

        log_prob_samples = torch.log(prob_samples + eps)
        entropy_each_sample = -(prob_samples * log_prob_samples).sum(dim=2)
        expected_entropy = entropy_each_sample.mean(dim=0)

        bald_score = predictive_entropy - expected_entropy
        all_scores.extend(to_numpy_list(bald_score))

    return np.array(all_scores, dtype=np.float32)


def acquire_bald(pool_loader, model, num_to_acquire, mc_samples, step=None):
    scores = compute_bald_scores(pool_loader, model, mc_samples)
    actual_k = min(num_to_acquire, len(scores))
    return select_top_k_positions(scores, actual_k)


# 7) Label-preserving transformations (for fragility check)
def apply_gaussian_blur(images, kernel_size=7, sigma=1.2):
    # Gaussian blur: sigma controls blur strength (higher = blurrier)
    radius = kernel_size // 2
    device = images.device
    dtype = images.dtype

    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    gaussian_1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    gaussian_1d = gaussian_1d / gaussian_1d.sum()
    kernel_2d = (gaussian_1d[:, None] * gaussian_1d[None, :]).view(1, 1, kernel_size, kernel_size)

    blurred = F.conv2d(images, kernel_2d, padding=radius)
    return blurred


def apply_elastic_deformation(images, alpha=18.0, sigma=4.0):
    # Elastic deformation: alpha controls displacement magnitude, sigma controls smoothing of the displacement field
    batch_size, _channels, height, width = images.shape
    device = images.device
    dtype = images.dtype

    displacement_x = torch.rand(batch_size, 1, height, width, device=device, dtype=dtype) * 2.0 - 1.0
    displacement_y = torch.rand(batch_size, 1, height, width, device=device, dtype=dtype) * 2.0 - 1.0

    kernel_size = int(4 * sigma + 1)
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel_size = min(kernel_size, 21)
    radius = kernel_size // 2

    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    gaussian_1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    gaussian_1d = gaussian_1d / gaussian_1d.sum()
    kernel_2d = (gaussian_1d[:, None] * gaussian_1d[None, :]).view(1, 1, kernel_size, kernel_size)

    displacement_x = F.conv2d(displacement_x, kernel_2d, padding=radius) * alpha
    displacement_y = F.conv2d(displacement_y, kernel_2d, padding=radius) * alpha

    theta = torch.tensor([[1, 0, 0], [0, 1, 0]], device=device, dtype=dtype)
    theta = theta.unsqueeze(0).repeat(batch_size, 1, 1)
    grid = F.affine_grid(theta, images.size(), align_corners=False)

    grid[:, :, :, 0] = grid[:, :, :, 0] + (displacement_x.squeeze(1) * (2.0 / float(width)))
    grid[:, :, :, 1] = grid[:, :, :, 1] + (displacement_y.squeeze(1) * (2.0 / float(height)))

    deformed = F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return deformed


def apply_translation(images, delta_x, delta_y):
    # Pixel translation by (delta_x, delta_y) with zero padding
    _batch_size, _channels, height, width = images.shape
    output = torch.zeros_like(images)

    x_src_start = max(0, -delta_x)
    x_src_end = min(width, width - delta_x)
    y_src_start = max(0, -delta_y)
    y_src_end = min(height, height - delta_y)

    x_dst_start = max(0, delta_x)
    y_dst_start = max(0, delta_y)
    x_dst_end = x_dst_start + (x_src_end - x_src_start)
    y_dst_end = y_dst_start + (y_src_end - y_src_start)

    if x_src_end > x_src_start and y_src_end > y_src_start:
        output[:, :, y_dst_start:y_dst_end, x_dst_start:x_dst_end] = images[:, :, y_src_start:y_src_end, x_src_start:x_src_end]

    return output


def apply_zoom(images, scale_factor):
    # Zoom using an affine grid, scale_factor > 1 zooms in, < 1 zooms out
    batch_size = images.shape[0]
    device = images.device
    dtype = images.dtype

    theta = torch.tensor(
        [[1.0 / scale_factor, 0, 0],
         [0, 1.0 / scale_factor, 0]],
        device=device,
        dtype=dtype,
    )
    theta = theta.unsqueeze(0).repeat(batch_size, 1, 1)
    grid = F.affine_grid(theta, images.size(), align_corners=False)
    zoomed = F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return zoomed


def apply_gaussian_noise(images, noise_sigma=0.08):
    # Additive Gaussian noise (clipped back to [0,1])
    noisy = images + noise_sigma * torch.randn_like(images)
    return noisy.clamp(0.0, 1.0)


def apply_contrast_adjustment(images, contrast_factor):
    # Contrast scaling around per-image mean (clipped back to [0,1])
    mean_per_image = images.mean(dim=(2, 3), keepdim=True)
    adjusted = (images - mean_per_image) * contrast_factor + mean_per_image
    return adjusted.clamp(0.0, 1.0)


# Registry of label-preserving transformations used for fragility check
TRANSFORMATION_REGISTRY = [
    ("blur", lambda x: apply_gaussian_blur(x, kernel_size=7, sigma=1.2)),
    ("elastic", lambda x: apply_elastic_deformation(x, alpha=18.0, sigma=4.0)),
    ("shift_right", lambda x: apply_translation(x, delta_x=1, delta_y=0)),
    ("shift_left", lambda x: apply_translation(x, delta_x=-1, delta_y=0)),
    ("shift_down", lambda x: apply_translation(x, delta_x=0, delta_y=1)),
    ("shift_up", lambda x: apply_translation(x, delta_x=0, delta_y=-1)),
    ("zoom_in", lambda x: apply_zoom(x, scale_factor=1.05)),
    ("zoom_out", lambda x: apply_zoom(x, scale_factor=0.95)),
    ("noise", lambda x: apply_gaussian_noise(x, noise_sigma=0.08)),
    ("contrast_low", lambda x: apply_contrast_adjustment(x, contrast_factor=0.85)),
    ("contrast_high", lambda x: apply_contrast_adjustment(x, contrast_factor=1.15)),
]


# 8) Fragility
@torch.no_grad()
def compute_fragility_deterministic(model, images):
    # Deterministic fragility: average L1 change in probability vector across transformations
    model.eval()
    base_probs = torch.softmax(model(images), dim=1)

    delta_per_transform = []
    for _name, transform_fn in TRANSFORMATION_REGISTRY:
        transformed_images = transform_fn(images)
        transformed_probs = torch.softmax(model(transformed_images), dim=1)
        delta = (base_probs - transformed_probs).abs().sum(dim=1)
        delta_per_transform.append(delta)

    delta_stack = torch.stack(delta_per_transform, dim=0)
    fragility = delta_stack.mean(dim=0)
    return fragility.cpu().numpy()


@torch.no_grad()
def compute_fragility_bayesian(model, images, mc_samples):
    # Bayesian fragility: average over dropout masks and transformations,
    # reusing the same dropout mask for (x, T(x)) pairs to reduce MC noise
    model.train()

    fragility_samples = []

    for _sample in range(mc_samples):
        # Save RNG so transformations are not affected by the dropout RNG stream
        dropout_rng_state = save_rng_state()
        transformed_images_list = [transform_fn(images) for _name, transform_fn in TRANSFORMATION_REGISTRY]
        restore_rng_state(*dropout_rng_state)

        # This state is used to reuse the same dropout mask for x and each T(x)
        paired_mask_state = save_rng_state()

        base_probs = torch.softmax(model(images), dim=1)

        delta_per_transform = []
        for transformed_images in transformed_images_list:
            restore_rng_state(*paired_mask_state)
            transformed_probs = torch.softmax(model(transformed_images), dim=1)
            delta = (base_probs - transformed_probs).abs().sum(dim=1)
            delta_per_transform.append(delta)

        delta_stack = torch.stack(delta_per_transform, dim=0)
        fragility_samples.append(delta_stack.mean(dim=0))

    fragility = torch.stack(fragility_samples, dim=0).mean(dim=0)
    return fragility.cpu().numpy()


# 9) SA-BALD
def acquire_sa_bald_deterministic(pool_loader, model, num_to_acquire, mc_samples, step):
    return acquire_sa_bald(pool_loader, model, num_to_acquire, mc_samples, step, fragility_mode="deterministic")


def acquire_sa_bald_bayesian(pool_loader, model, num_to_acquire, mc_samples, step):
    return acquire_sa_bald(pool_loader, model, num_to_acquire, mc_samples, step, fragility_mode="bayesian")


def acquire_sa_bald(pool_loader, model, num_to_acquire, mc_samples, step, fragility_mode):
    # 1) Compute BALD over entire pool
    bald_scores = compute_bald_scores(pool_loader, model, mc_samples)
    pool_size = len(bald_scores)
    actual_k = min(num_to_acquire, pool_size)
    if actual_k <= 0:
        return []

    pool_positions = np.arange(pool_size, dtype=np.int64)
    np.random.shuffle(pool_positions)
    sort_order = np.argsort(bald_scores[pool_positions], kind="mergesort")
    ranked_positions = pool_positions[sort_order]

    # For logging overlap with pure BALD top-k
    bald_top_k = set(ranked_positions[-actual_k:].tolist())

    # 2) Candidate set: top-(M * k) by BALD, where M=filter multiplier
    num_candidates = min(pool_size, SA_BALD_FILTER_MULTIPLIER * actual_k)
    candidate_positions = ranked_positions[-num_candidates:].tolist()
    candidate_set = set(candidate_positions)

    # 3) Compute fragility only for candidates
    fragility_map = {}
    position_cursor = 0

    for batch_images, _batch_labels in pool_loader:
        batch_size = batch_images.shape[0]
        batch_positions = list(range(position_cursor, position_cursor + batch_size))

        local_positions = []
        for i, pos in enumerate(batch_positions):
            if pos in candidate_set:
                local_positions.append(i)

        if len(local_positions) > 0:
            selected_images = batch_images[local_positions].to(DEVICE)

            if fragility_mode == "deterministic":
                fragility_values = compute_fragility_deterministic(model, selected_images)
            else:
                fragility_values = compute_fragility_bayesian(model, selected_images, mc_samples)

            for j, local_position in enumerate(local_positions):
                pool_position = batch_positions[local_position]
                fragility_map[pool_position] = float(fragility_values[j])

        position_cursor += batch_size

    candidate_fragility = np.array([fragility_map[pos] for pos in candidate_positions], dtype=np.float32)
    candidate_bald = bald_scores[np.array(candidate_positions, dtype=np.int64)]

    # 4) Penalise only the positive tail of fragility via z-score
    fragility_mean = float(candidate_fragility.mean())
    fragility_std = float(candidate_fragility.std()) + 1e-6
    fragility_z = (candidate_fragility - fragility_mean) / fragility_std
    penalty = np.maximum(fragility_z, 0.0)

    # 5) Warm up penalty weight lambda from 0 to lambda_max
    warmup_ratio = min(1.0, float(step) / float(max(1, SA_BALD_WARMUP_STEPS)))
    current_lambda = SA_BALD_LAMBDA_MAX * warmup_ratio

    final_scores = candidate_bald - current_lambda * penalty

    chosen_local = select_top_k_positions(final_scores, actual_k)
    chosen_positions = [candidate_positions[i] for i in chosen_local]

    # Log how much SA-BALD diverges from BALD
    sa_top_k = set(chosen_positions)
    intersection_size = len(bald_top_k & sa_top_k)
    union_size = len(bald_top_k | sa_top_k)
    jaccard = float(intersection_size) / float(union_size) if union_size > 0 else 1.0
    dropped = actual_k - intersection_size

    mode_string = "Det" if fragility_mode == "deterministic" else "Bay"
    print(
        "  [LOG SA-BALD " + mode_string + "] "
        + "step=" + str(step)
        + " | J=" + str(round(jaccard, 3))
        + " | dropped=" + str(dropped) + "/" + str(actual_k)
        + " | lambda=" + str(round(current_lambda, 3))
    )

    return chosen_positions


# 10) Active learning loop
def active_learning_run(
    train_dataset,
    test_dataset,
    initial_labelled_indices,
    initial_pool_indices,
    acquisition_fn,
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
    test_accuracies = []

    progress_bar = tqdm(range(num_steps + 1), desc=method_name_for_progress, leave=False)

    for step in progress_bar:
        train_seed = seed_base_train + step
        set_seed(train_seed)

        model = BayesianCNN().to(DEVICE)
        train_generator = make_torch_generator(train_seed)

        labelled_subset = Subset(train_dataset, labelled_indices)
        train_loader = DataLoader(
            labelled_subset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=train_generator,
        )

        train_model(model, train_loader, weight_decay=weight_decay)

        test_accuracy = accuracy_mc_dropout(model, test_loader, mc_samples=MC_SAMPLES_FOR_TEST)

        num_initial = INITIAL_LABELS_PER_CLASS * NUM_CLASSES
        num_labelled = len(labelled_indices)
        num_acquired_from_pool = num_labelled - num_initial

        acquired_counts.append(num_acquired_from_pool)
        test_accuracies.append(test_accuracy)

        progress_bar.set_postfix({"test_acc": str(round(test_accuracy, 2)) + "%"})

        message = (
            "[" + method_name_for_progress + "] "
            + "step " + str(step) + "/" + str(num_steps)
            + " | acquired=" + str(num_acquired_from_pool)
            + " | test_acc=" + str(round(test_accuracy, 2)) + "%"
        )
        print(message)

        if step == num_steps:
            break
        if len(pool_indices) == 0:
            break

        pool_subset = Subset(train_dataset, pool_indices)
        pool_loader = DataLoader(pool_subset, batch_size=BATCH_SIZE, shuffle=False)

        acquisition_seed = seed_base_acquisition + step
        set_seed(acquisition_seed)

        actual_k = min(ACQUISITION_BATCH_SIZE, len(pool_indices))
        chosen_positions = acquisition_fn(pool_loader, model, actual_k, MC_SAMPLES_FOR_ACQUISITION, step)

        newly_labelled_indices = []
        for pool_position in chosen_positions:
            dataset_index = pool_indices[pool_position]
            newly_labelled_indices.append(dataset_index)

        labelled_indices.extend(newly_labelled_indices)

        newly_labelled_set = set(newly_labelled_indices)
        remaining_pool_indices = []
        for dataset_index in pool_indices:
            if dataset_index not in newly_labelled_set:
                remaining_pool_indices.append(dataset_index)
        pool_indices = remaining_pool_indices

    return np.array(acquired_counts), np.array(test_accuracies)


# 11) Experiment
def run_experiment_sabald():
    train_dataset, test_dataset = load_mnist()

    methods = [
        ("SA-BALD (Det)", acquire_sa_bald_deterministic),
        ("SA-BALD (Bay)", acquire_sa_bald_bayesian),
        ("BALD", acquire_bald),
    ]

    runs_by_method_name = {name: [] for name, _fn in methods}
    x_reference = None

    for rep in range(NUM_REPETITIONS):
        print("\nSA-BALD repetition " + str(rep + 1) + " / " + str(NUM_REPETITIONS))

        split_seed = SEED_PLAN["split_seed_base"] + 100 * rep
        labelled_indices, validation_indices, pool_indices = make_mnist_split(train_dataset, split_seed=split_seed)

        weight_decay_seed = SEED_PLAN["weight_decay_seed_base"] + 1000 * rep
        best_weight_decay = tune_weight_decay_once_bayesian(
            train_dataset=train_dataset,
            labelled_indices=labelled_indices,
            validation_indices=validation_indices,
            seed=weight_decay_seed,
        )
        print("Best weight decay = " + str(best_weight_decay))

        seed_base_train = SEED_PLAN["train_seed_base"] + 1000 * rep
        seed_base_acquisition = SEED_PLAN["acquisition_seed_base"] + 1000 * rep

        for method_name, method_fn in methods:
            x, acc = active_learning_run(
                train_dataset=train_dataset,
                test_dataset=test_dataset,
                initial_labelled_indices=labelled_indices,
                initial_pool_indices=pool_indices,
                acquisition_fn=method_fn,
                weight_decay=best_weight_decay,
                num_steps=NUM_ACQUISITION_STEPS,
                seed_base_train=seed_base_train,
                seed_base_acquisition=seed_base_acquisition,
                method_name_for_progress=method_name,
            )
            runs_by_method_name[method_name].append(acc)
            if x_reference is None:
                x_reference = x

    results = {}
    for method_name in runs_by_method_name:
        accuracy_matrix_across_reps = np.stack(runs_by_method_name[method_name], axis=0)
        results[method_name] = {
            "x": x_reference,
            "accuracy_matrix_across_reps": accuracy_matrix_across_reps,
            "mean_accuracy": accuracy_matrix_across_reps.mean(axis=0),
            "std_accuracy": accuracy_matrix_across_reps.std(axis=0),
        }
    return results


# 12) Plotting + summaries
def print_acquisition_summary(results, accuracy_thresholds):
    method_names = list(results.keys())
    print("\nAcquisition summary (images from pool needed to reach accuracy)")
    for threshold in accuracy_thresholds:
        print("\nAccuracy threshold: " + str(threshold) + "%")
        for method_name in method_names:
            x = results[method_name]["x"]
            accuracy_matrix = results[method_name]["accuracy_matrix_across_reps"]
            num_repetitions = accuracy_matrix.shape[0]

            first_hits = []
            for r in range(num_repetitions):
                curve = accuracy_matrix[r]
                indices = np.where(curve >= threshold)[0]
                if len(indices) == 0:
                    first_hits.append(np.nan)
                else:
                    first_hits.append(float(x[int(indices[0])]))

            first_hits = np.array(first_hits, dtype=float)
            if np.all(np.isnan(first_hits)):
                print("  " + method_name + ": did NOT reach this accuracy.")
            else:
                mean_value = float(np.nanmean(first_hits))
                std_value = float(np.nanstd(first_hits))
                print(
                    "  "
                    + method_name
                    + ": mean="
                    + str(int(round(mean_value)))
                    + ", std="
                    + str(int(round(std_value)))
                    + " (per repetition: "
                    + str(first_hits.tolist())
                    + ")"
                )

def plot_sabald(results, save_path):
    plt.figure(figsize=(8, 6))
    for method_name in results:
        x = results[method_name]["x"]
        mean_accuracy = results[method_name]["mean_accuracy"]
        std_accuracy = results[method_name]["std_accuracy"]

        within_limits = (x >= PLOT_X_MIN) & (x <= PLOT_X_MAX)
        x_plot = x[within_limits]
        mean_plot = mean_accuracy[within_limits]
        std_plot = std_accuracy[within_limits]

        plt.plot(x_plot, mean_plot, label=method_name, linewidth=2)
        plt.fill_between(x_plot, mean_plot - std_plot, mean_plot + std_plot, alpha=0.2)

    plt.xlabel("Acquired images")
    plt.ylabel("Test accuracy (%)")
    plt.title("BALD vs SA-BALD")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower right")
    plt.ylim(PLOT_Y_MIN, PLOT_Y_MAX)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print("Saved plot to " + save_path)


# 13) Run
results = run_experiment_sabald()
plot_sabald(results, save_path="experiment_sa_bald.png")

print_acquisition_summary(results, accuracy_thresholds=(90.0, 95.0))