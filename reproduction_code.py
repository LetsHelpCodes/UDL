"""
Reproduction of MNIST experiments from:

"Deep Bayesian Active Learning with Image Data"
"""

import random
import numpy as np

import torch
import torch.nn as nn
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

NUM_REPETITIONS_EXP_5_1 = 3
NUM_REPETITIONS_EXP_5_2 = 3

BATCH_SIZE = 64
EPOCHS = 50

LEARNING_RATE = 1.0
WEIGHT_DECAY_GRID = [1e-5, 1e-4, 3e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3]

MC_SAMPLES_FOR_ACQUISITION = 20
MC_SAMPLES_FOR_TEST = 20
MC_SAMPLES_FOR_VALIDATION = 30

PLOT_X_MIN = 0
PLOT_X_MAX = 1000
PLOT_Y_MIN = 80
PLOT_Y_MAX = 100

SEED_PLAN = {
    "split_seed_base_5_1": 1235,
    "split_seed_base_5_2": 1235,
    "weight_decay_seed_base": 200001,
    "train_seed_base": 300001,
    "acquisition_seed_base": 600001,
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
    model.train()  # model.train() means dropout is active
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
    model.train()
    probability_samples = []
    for sample in range(mc_samples):
        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        probability_samples.append(probs)
    return torch.stack(probability_samples, dim=0)


@torch.no_grad()
def accuracy_deterministic(model, data_loader):
    model.eval()  # model.eval() means dropout is disabled
    num_correct = 0
    num_total = 0
    for batch_images, batch_labels in data_loader:
        batch_images = batch_images.to(DEVICE)
        batch_labels = batch_labels.to(DEVICE)
        logits = model(batch_images)
        predictions = torch.argmax(logits, dim=1)
        num_correct += (predictions == batch_labels).sum().item()
        num_total += len(batch_labels)
    return 100.0 * float(num_correct) / float(num_total)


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


def tune_weight_decay_once_deterministic(train_dataset, labelled_indices, validation_indices, seed):
    set_seed(seed)
    validation_subset = Subset(train_dataset, validation_indices)
    validation_loader = DataLoader(validation_subset, batch_size=BATCH_SIZE, shuffle=False)

    best_weight_decay = WEIGHT_DECAY_GRID[0]
    best_validation_accuracy = -1.0

    for candidate_weight_decay in tqdm(WEIGHT_DECAY_GRID, desc="Tune weight decay (Deterministic)", leave=False):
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

        validation_accuracy = accuracy_deterministic(
            model=model,
            data_loader=validation_loader,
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


# 6) Acquisition functions (Bayesian)
def acquire_random(pool_loader, model, num_to_acquire, mc_samples):
    pool_size = len(pool_loader.dataset)
    actual_k = min(num_to_acquire, pool_size)
    pool_positions = np.arange(pool_size)
    chosen_positions = np.random.choice(pool_positions, size=actual_k, replace=False)
    return chosen_positions.tolist()


def acquire_bald(pool_loader, model, num_to_acquire, mc_samples):
    eps = 1e-10  # Prevents numerical instability
    all_scores = []
    for batch_images, batch_labels in pool_loader:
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

    scores = np.array(all_scores, dtype=np.float32)
    actual_k = min(num_to_acquire, len(scores))
    return select_top_k_positions(scores, actual_k)


def acquire_max_entropy(pool_loader, model, num_to_acquire, mc_samples):
    eps = 1e-10
    all_scores = []
    for batch_images, batch_labels in pool_loader:
        batch_images = batch_images.to(DEVICE)
        prob_samples = predict_probabilities_mc_dropout(model, batch_images, mc_samples)
        mean_probs = prob_samples.mean(dim=0)
        log_mean_probs = torch.log(mean_probs + eps)
        entropy = -(mean_probs * log_mean_probs).sum(dim=1)
        all_scores.extend(to_numpy_list(entropy))

    scores = np.array(all_scores, dtype=np.float32)
    actual_k = min(num_to_acquire, len(scores))
    return select_top_k_positions(scores, actual_k)


def acquire_variation_ratios(pool_loader, model, num_to_acquire, mc_samples):
    all_scores = []
    for batch_images, batch_labels in pool_loader:
        batch_images = batch_images.to(DEVICE)
        prob_samples = predict_probabilities_mc_dropout(model, batch_images, mc_samples)
        mean_probs = prob_samples.mean(dim=0)
        max_prob, _predicted_class_index = torch.max(mean_probs, dim=1)
        score = 1.0 - max_prob
        all_scores.extend(to_numpy_list(score))

    scores = np.array(all_scores, dtype=np.float32)
    actual_k = min(num_to_acquire, len(scores))
    return select_top_k_positions(scores, actual_k)


def acquire_mean_std(pool_loader, model, num_to_acquire, mc_samples):
    all_scores = []
    for batch_images, batch_labels in pool_loader:
        batch_images = batch_images.to(DEVICE)
        prob_samples = predict_probabilities_mc_dropout(model, batch_images, mc_samples)
        mean_probs = prob_samples.mean(dim=0)
        mean_sq_probs = (prob_samples * prob_samples).mean(dim=0)
        variance = mean_sq_probs - (mean_probs * mean_probs)
        variance = torch.clamp(variance, min=0.0)
        std_per_class = torch.sqrt(variance)
        score = std_per_class.mean(dim=1)
        all_scores.extend(to_numpy_list(score))

    scores = np.array(all_scores, dtype=np.float32)
    actual_k = min(num_to_acquire, len(scores))
    return select_top_k_positions(scores, actual_k)


# 7) Acquisition functions (Deterministic)
@torch.no_grad()
def acquire_variation_ratios_deterministic(pool_loader, model, num_to_acquire):
    model.eval()
    all_scores = []

    for batch_images, batch_labels in pool_loader:
        batch_images = batch_images.to(DEVICE)
        logits = model(batch_images)
        probs = torch.softmax(logits, dim=1)
        max_prob, _predicted_class_index = torch.max(probs, dim=1)
        score = 1.0 - max_prob
        all_scores.extend(to_numpy_list(score))

    scores = np.array(all_scores, dtype=np.float32)
    actual_k = min(num_to_acquire, len(scores))
    return select_top_k_positions(scores, actual_k)


@torch.no_grad()
def acquire_max_entropy_deterministic(pool_loader, model, num_to_acquire):
    model.eval()
    eps = 1e-10
    all_scores = []

    for batch_images, batch_labels in pool_loader:
        batch_images = batch_images.to(DEVICE)
        logits = model(batch_images)
        probs = torch.softmax(logits, dim=1)
        log_probs = torch.log(probs + eps)
        entropy = -(probs * log_probs).sum(dim=1)
        all_scores.extend(to_numpy_list(entropy))

    scores = np.array(all_scores, dtype=np.float32)
    actual_k = min(num_to_acquire, len(scores))
    return select_top_k_positions(scores, actual_k)


@torch.no_grad()
def acquire_bald_deterministic(pool_loader, model, num_to_acquire):
    model.eval()
    eps = 1e-10
    all_scores = []

    for batch_images, batch_labels in pool_loader:
        batch_images = batch_images.to(DEVICE)

        logits = model(batch_images)
        probs = torch.softmax(logits, dim=1)

        log_probs = torch.log(probs + eps)
        predictive_entropy = -(probs * log_probs).sum(dim=1)

        # For deterministic model, the expected_entropy = predictive_entropy
        expected_entropy = predictive_entropy

        bald_score = predictive_entropy - expected_entropy  # basically 0 (up to numerical noise)
        all_scores.extend(to_numpy_list(bald_score))

    scores = np.array(all_scores, dtype=np.float32)
    actual_k = min(num_to_acquire, len(scores))
    return select_top_k_positions(scores, actual_k)


# 8) Active learning loop
def active_learning_run(
    train_dataset,
    test_dataset,
    initial_labelled_indices,
    initial_pool_indices,
    acquisition_fn,
    weight_decay,
    num_steps,
    bayesian_model,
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
        # 1) Train from scratch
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

        # 2) Evaluate
        if bayesian_model:
            test_accuracy = accuracy_mc_dropout(model, test_loader, mc_samples=MC_SAMPLES_FOR_TEST)
        else:
            test_accuracy = accuracy_deterministic(model, test_loader)

        num_initial = INITIAL_LABELS_PER_CLASS * NUM_CLASSES
        num_labelled = len(labelled_indices)
        num_acquired_from_pool = num_labelled - num_initial

        acquired_counts.append(num_acquired_from_pool)
        test_accuracies.append(test_accuracy)

        progress_bar.set_postfix({"test_acc": f"{test_accuracy:.2f}%"})

        message = (
            "[" + method_name_for_progress + "] "
            + "step " + str(step) + "/" + str(num_steps)
            + " | acquired=" + str(num_acquired_from_pool)
            + " | test_acc=" + f"{test_accuracy:.2f}%"
        )
        print(message)

        # 3) Stop conditions
        if step == num_steps:
            break
        if len(pool_indices) == 0:
            break

        # 4) Acquire
        pool_subset = Subset(train_dataset, pool_indices)
        pool_loader = DataLoader(pool_subset, batch_size=BATCH_SIZE, shuffle=False)

        acquisition_seed = seed_base_acquisition + step
        set_seed(acquisition_seed)

        actual_k = min(ACQUISITION_BATCH_SIZE, len(pool_indices))

        if bayesian_model:
            chosen_positions = acquisition_fn(pool_loader, model, actual_k, MC_SAMPLES_FOR_ACQUISITION)
        else:
            chosen_positions = acquisition_fn(pool_loader, model, actual_k)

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


# 9) Experiments
def run_experiment_5_1():
    train_dataset, test_dataset = load_mnist()

    methods = [
        ("Random", acquire_random),
        ("BALD", acquire_bald),
        ("Var Ratios", acquire_variation_ratios),
        ("Max Entropy", acquire_max_entropy),
        ("Mean STD", acquire_mean_std),
    ]

    runs_by_method_name = {name: [] for name, _fn in methods}
    x_reference = None

    for rep in range(NUM_REPETITIONS_EXP_5_1):
        print("\nExperiment 5.1 repetition " + str(rep + 1) + " / " + str(NUM_REPETITIONS_EXP_5_1))

        split_seed = SEED_PLAN["split_seed_base_5_1"] + 100 * rep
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
                bayesian_model=True,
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


def run_experiment_5_2():
    train_dataset, test_dataset = load_mnist()

    method_pairs = [
        ("BALD", acquire_bald, acquire_bald_deterministic),
        ("Var Ratios", acquire_variation_ratios, acquire_variation_ratios_deterministic),
        ("Max Entropy", acquire_max_entropy, acquire_max_entropy_deterministic),
    ]

    runs_by_method_name = {name: {"Bayesian": [], "Deterministic": []} for name, a, b in method_pairs}
    x_reference = None

    for rep in range(NUM_REPETITIONS_EXP_5_2):
        print("\nExperiment 5.2 repetition " + str(rep + 1) + " / " + str(NUM_REPETITIONS_EXP_5_2))

        split_seed = SEED_PLAN["split_seed_base_5_2"] + 100 * rep
        labelled_indices, validation_indices, pool_indices = make_mnist_split(train_dataset, split_seed=split_seed)

        weight_decay_seed = SEED_PLAN["weight_decay_seed_base"] + 1000 * rep

        wd_bayes = tune_weight_decay_once_bayesian(
            train_dataset=train_dataset,
            labelled_indices=labelled_indices,
            validation_indices=validation_indices,
            seed=weight_decay_seed,
        )
        wd_det = tune_weight_decay_once_deterministic(
            train_dataset=train_dataset,
            labelled_indices=labelled_indices,
            validation_indices=validation_indices,
            seed=weight_decay_seed + 1,
        )
        print("Best weight decay (Bayesian) = " + str(wd_bayes))
        print("Best weight decay (Deterministic) = " + str(wd_det))

        seed_base_train = SEED_PLAN["train_seed_base"] + 1000 * rep
        seed_base_acquisition = SEED_PLAN["acquisition_seed_base"] + 1000 * rep

        for method_name, bayes_fn, det_fn in method_pairs:
            bayes_progress_name = method_name + " (Bayesian)"
            det_progress_name = method_name + " (Deterministic)"

            x_bayes, acc_bayes = active_learning_run(
                train_dataset=train_dataset,
                test_dataset=test_dataset,
                initial_labelled_indices=labelled_indices,
                initial_pool_indices=pool_indices,
                acquisition_fn=bayes_fn,
                weight_decay=wd_bayes,
                num_steps=NUM_ACQUISITION_STEPS,
                bayesian_model=True,
                seed_base_train=seed_base_train,
                seed_base_acquisition=seed_base_acquisition,
                method_name_for_progress=bayes_progress_name,
            )

            x_det, acc_det = active_learning_run(
                train_dataset=train_dataset,
                test_dataset=test_dataset,
                initial_labelled_indices=labelled_indices,
                initial_pool_indices=pool_indices,
                acquisition_fn=det_fn,
                weight_decay=wd_det,
                num_steps=NUM_ACQUISITION_STEPS,
                bayesian_model=False,
                seed_base_train=seed_base_train,
                seed_base_acquisition=seed_base_acquisition,
                method_name_for_progress=det_progress_name,
            )

            runs_by_method_name[method_name]["Bayesian"].append(acc_bayes)
            runs_by_method_name[method_name]["Deterministic"].append(acc_det)

            if x_reference is None:
                x_reference = x_bayes

    results = {}
    for method_name in runs_by_method_name:
        bayesian_accuracy_matrix = np.stack(runs_by_method_name[method_name]["Bayesian"], axis=0)
        deterministic_accuracy_matrix = np.stack(runs_by_method_name[method_name]["Deterministic"], axis=0)

        results[method_name] = {
            "x": x_reference,
            "Bayesian": {
                "mean_accuracy": bayesian_accuracy_matrix.mean(axis=0),
                "std_accuracy": bayesian_accuracy_matrix.std(axis=0),
            },
            "Deterministic": {
                "mean_accuracy": deterministic_accuracy_matrix.mean(axis=0),
                "std_accuracy": deterministic_accuracy_matrix.std(axis=0),
            },
        }
    return results


# 10) Plotting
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
                if num_repetitions == 1:
                    print("  " + method_name + ": " + str(int(first_hits[0])) + " images")
                else:
                    mean_value = np.nanmean(first_hits)
                    std_value = np.nanstd(first_hits)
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


def plot_experiment_5_1(results, save_path):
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
    plt.title("Experiment 5.1")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower right")
    plt.ylim(PLOT_Y_MIN, PLOT_Y_MAX)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print("Saved plot to " + save_path)


def plot_experiment_5_2(results, save_path):
    method_names = list(results.keys())
    num_methods = len(method_names)
    fig, axes = plt.subplots(1, num_methods, figsize=(5 * num_methods, 5))
    if num_methods == 1:
        axes = [axes]

    for axis, method_name in zip(axes, method_names):
        x = results[method_name]["x"]
        within_limits = (x >= PLOT_X_MIN) & (x <= PLOT_X_MAX)
        x_plot = x[within_limits]

        for label in ["Bayesian", "Deterministic"]:
            mean_accuracy = results[method_name][label]["mean_accuracy"][within_limits]
            std_accuracy = results[method_name][label]["std_accuracy"][within_limits]
            axis.plot(x_plot, mean_accuracy, label=label, linewidth=2)
            axis.fill_between(x_plot, mean_accuracy - std_accuracy, mean_accuracy + std_accuracy, alpha=0.2)

        axis.set_title(method_name)
        axis.set_xlabel("Acquired images")
        axis.set_ylabel("Test accuracy (%)")
        axis.grid(True, alpha=0.3)
        axis.set_ylim(PLOT_Y_MIN, PLOT_Y_MAX)
        axis.legend()

    plt.suptitle("Experiment 5.2 (Bayesian vs deterministic)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print("Saved plot to " + save_path)


# 11) Run
results_5_1 = run_experiment_5_1()
plot_experiment_5_1(results_5_1, save_path="experiment_5_1.png")
print_acquisition_summary(results_5_1, accuracy_thresholds=(90.0, 95.0))

results_5_2 = run_experiment_5_2()
plot_experiment_5_2(results_5_2, save_path="experiment_5_2.png")