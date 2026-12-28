"""Synchronous data-parallel CIFAR-10 training on CPU cores.

One operating system process = one worker = one physical core.
The notebook starts N copies of this file; every copy runs the same code on a
different slice of each batch and the gradients are averaged with all-reduce.
"""
import json
import os
import pickle
import sys
import tarfile
import time
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

DATA_FOLDER = Path("data")
DATASET_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CHANNEL_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]) * 255
CHANNEL_STD = torch.tensor([0.2470, 0.2435, 0.2616]) * 255


def prepare_dataset():
    """Download CIFAR-10 once and store it as plain .npy arrays."""
    if (DATA_FOLDER / "test_labels.npy").exists():
        return
    DATA_FOLDER.mkdir(exist_ok=True)
    archive_path = DATA_FOLDER / "cifar-10-python.tar.gz"
    if not archive_path.exists():
        urllib.request.urlretrieve(DATASET_URL, archive_path)

    split_files = {
        "train": [f"data_batch_{number}" for number in range(1, 6)],
        "test": ["test_batch"],
    }
    with tarfile.open(archive_path) as archive:
        for split, file_names in split_files.items():
            images, labels = [], []
            for file_name in file_names:
                member = archive.extractfile(f"cifar-10-batches-py/{file_name}")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # old pickle format, harmless notice
                    batch = pickle.load(member, encoding="bytes")
                images.append(batch[b"data"])
                labels.extend(batch[b"labels"])
            # stored as (count, channel, row, column) -> (count, row, column, channel)
            images = np.concatenate(images).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
            np.save(DATA_FOLDER / f"{split}_images.npy", np.ascontiguousarray(images))
            np.save(DATA_FOLDER / f"{split}_labels.npy", np.array(labels, dtype=np.int64))


def load_split(split):
    """Open a split. Images are memory-mapped, so all workers share one copy in RAM."""
    images = np.load(DATA_FOLDER / f"{split}_images.npy", mmap_mode="r")
    labels = np.load(DATA_FOLDER / f"{split}_labels.npy")
    return images, labels


def to_model_input(images):
    """uint8 pictures -> normalised float tensor in channels-last memory order."""
    pixels = torch.from_numpy(images).float()
    pixels = (pixels - CHANNEL_MEAN) / CHANNEL_STD
    return pixels.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)


class ShardedTrainingData:
    """Gives each worker its own equal slice of every global batch.

    The shuffle order and the random crop/flip of every picture depend only on
    (seed, epoch), never on the number of workers. The global batch at step k is
    therefore the same set of pixels whether 1 or 6 workers process it.
    """

    def __init__(self, rank, workers, global_batch, seed):
        if global_batch % workers != 0:
            raise ValueError("global batch must divide evenly between the workers")
        self.images, self.labels = load_split("train")
        self.rank = rank
        self.global_batch = global_batch
        self.local_batch = global_batch // workers
        self.seed = seed
        self.steps_per_epoch = len(self.labels) // global_batch

    def start_epoch(self, epoch):
        rng = np.random.default_rng([self.seed, epoch])
        count = len(self.labels)
        self.order = rng.permutation(count)
        self.row_shift = rng.integers(0, 9, count)
        self.column_shift = rng.integers(0, 9, count)
        self.mirrored = rng.random(count) < 0.5

    def my_positions(self, step):
        """Positions inside the shuffled epoch that belong to this worker."""
        first = step * self.global_batch + self.rank * self.local_batch
        return np.arange(first, first + self.local_batch)

    def get_batch(self, step):
        positions = self.my_positions(step)
        chosen = np.sort(self.order[positions])  # sorted reads are kinder to the page cache
        padded = np.pad(self.images[chosen], ((0, 0), (4, 4), (4, 4), (0, 0)))

        rows = self.row_shift[chosen][:, None] + np.arange(32)
        columns = self.column_shift[chosen][:, None] + np.arange(32)
        mirrored = self.mirrored[chosen]
        columns[mirrored] = columns[mirrored][:, ::-1]
        picture = np.arange(len(chosen))[:, None, None]
        cropped = padded[picture, rows[:, :, None], columns[:, None, :]]
        return to_model_input(cropped), torch.from_numpy(self.labels[chosen])


# ---- section: model ----


def conv_block(channels_in, channels_out, stride=1):
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, 3, stride, padding=1, bias=False),
        nn.GroupNorm(8, channels_out),
        nn.ReLU(inplace=True),
    )


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.first = conv_block(channels, channels)
        self.second = conv_block(channels, channels)

    def forward(self, features):
        return features + self.second(self.first(features))


class SmallResNet(nn.Module):
    """Compact residual network sized for 32x32 pictures and a single CPU core."""

    def __init__(self, width=24, classes=10):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, width, stride=2),       # 32x32 -> 16x16
            conv_block(width, 2 * width),
            nn.MaxPool2d(2),                      # 16x16 -> 8x8
            ResidualBlock(2 * width),
            conv_block(2 * width, 4 * width),
            nn.MaxPool2d(2),                      # 8x8 -> 4x4
            conv_block(4 * width, 4 * width),
            ResidualBlock(4 * width),
            nn.AdaptiveMaxPool2d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(4 * width, classes)
        # Zero start: every class is equally likely, so the first loss is ln(10) = 2.30.
        nn.init.zeros_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, pictures):
        return self.classifier(self.features(pictures))


def weights_as_vector(model):
    return torch.cat([parameter.detach().flatten() for parameter in model.parameters()])


# ---- section: communication ----


class GradientAverager:
    """Averages gradients over all workers and records how long it takes.

    method "fused"      : copy all gradients into one buffer, one all-reduce
    method "per_tensor" : one all-reduce for every parameter tensor
    method "half"       : fused, but sent as 16-bit floats (half the bytes)
    """

    def __init__(self, model, workers, method):
        self.parameters = list(model.parameters())
        self.workers = workers
        self.method = method
        total_values = sum(p.numel() for p in self.parameters)
        self.fused_buffer = torch.zeros(total_values)

        bytes_per_value = 2 if method == "half" else 4
        self.payload_bytes = total_values * bytes_per_value if workers > 1 else 0

    def average(self):
        """Returns (seconds waiting for slower workers, seconds exchanging gradients)."""
        if self.workers == 1:
            return 0.0, 0.0

        # The barrier separates "waiting for the slowest worker" from the real transfer.
        arrived = time.perf_counter()
        dist.barrier()
        everyone_ready = time.perf_counter()

        if self.method == "per_tensor":
            for parameter in self.parameters:
                dist.all_reduce(parameter.grad)
                parameter.grad /= self.workers
        else:
            self._average_fused()
        finished = time.perf_counter()
        return everyone_ready - arrived, finished - everyone_ready

    def _average_fused(self):
        torch.cat([p.grad.flatten() for p in self.parameters], out=self.fused_buffer)
        if self.method == "half":
            # Divide before the sum so the 16-bit total stays in range.
            message = (self.fused_buffer / self.workers).half()
            dist.all_reduce(message)
            self.fused_buffer.copy_(message)
        else:
            dist.all_reduce(self.fused_buffer)
            self.fused_buffer /= self.workers

        start = 0
        for parameter in self.parameters:
            end = start + parameter.numel()
            parameter.grad.copy_(self.fused_buffer[start:end].view_as(parameter))
            start = end


# ---- section: training ----

PHASES = ["data", "compute", "wait", "exchange", "update"]


def learning_rate_at(step, total_steps, peak_rate):
    """Linear warm-up for the first 20% of training, then linear decay to zero."""
    warmup_steps = max(1, int(0.2 * total_steps))
    if step < warmup_steps:
        return peak_rate * (step + 1) / warmup_steps
    return peak_rate * (total_steps - step) / max(1, total_steps - warmup_steps)


def measure_accuracy(model, rank, workers):
    """Test accuracy in percent; the test set is also split between the workers."""
    images, labels = load_split("test")
    my_images, my_labels = images[rank::workers], labels[rank::workers]
    correct = 0
    model.eval()
    with torch.inference_mode():
        for first in range(0, len(my_labels), 250):
            scores = model(to_model_input(my_images[first:first + 250]))
            answers = torch.from_numpy(my_labels[first:first + 250])
            correct += (scores.argmax(1) == answers).sum().item()
    model.train()
    total = torch.tensor(float(correct))
    if workers > 1:
        dist.all_reduce(total)
    return 100 * total.item() / len(labels)


def largest_replica_difference(model, workers):
    """0.0 means every worker holds bit-for-bit the same weights."""
    if workers == 1:
        return 0.0
    weights = weights_as_vector(model)
    highest, lowest = weights.clone(), weights.clone()
    dist.all_reduce(highest, op=dist.ReduceOp.MAX)
    dist.all_reduce(lowest, op=dist.ReduceOp.MIN)
    return (highest - lowest).max().item()


def average_over_workers(values, workers):
    values = torch.tensor(values, dtype=torch.float64)
    if workers > 1:
        dist.all_reduce(values)
        values /= workers
    return values


def save_checkpoint(path, model, optimizer, history):
    """Written next to the target first, so a crash never leaves a half-written file."""
    temporary_path = Path(f"{path}.part")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "history": history}, temporary_path)
    os.replace(temporary_path, path)


def load_checkpoint(path, model, optimizer):
    """Continue an interrupted run; returns the epochs that are already done."""
    if not path or not Path(path).exists():
        return []
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["history"]


def train(job, rank, workers):
    """Run one training job and return its measurements (the same on every worker)."""
    torch.manual_seed(job["seed"])
    model = SmallResNet().to(memory_format=torch.channels_last)
    if workers > 1:
        for parameter in model.parameters():
            dist.broadcast(parameter.data, src=0)

    uses_ddp = job["averaging"] == "ddp"
    network = nn.parallel.DistributedDataParallel(model) if uses_ddp else model
    averager = None if uses_ddp else GradientAverager(model, workers, job["averaging"])

    data = ShardedTrainingData(rank, workers, job["global_batch"], job["seed"])
    steps_per_epoch = job["steps_per_epoch"] or data.steps_per_epoch
    total_steps = steps_per_epoch * job["epochs"]
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9,
                                weight_decay=5e-4, nesterov=True)

    checkpoint_path = job.get("checkpoint_to")
    history = load_checkpoint(checkpoint_path, model, optimizer)
    training_seconds = history[-1]["training_seconds_so_far"] if history else 0.0
    warmup_steps = job["untimed_steps"]
    for epoch in range(len(history), job["epochs"]):
        phase_log, loss_sum = [], 0.0
        if workers > 1:
            dist.barrier()
        epoch_started = time.perf_counter()
        data.start_epoch(epoch)

        for step in range(steps_per_epoch):
            if step == warmup_steps and warmup_steps > 0:
                # Short benchmarks ignore the first steps (memory allocation, cold caches).
                phase_log = []
                epoch_started = time.perf_counter()

            rate = learning_rate_at(epoch * steps_per_epoch + step, total_steps, job["peak_rate"])
            for group in optimizer.param_groups:
                group["lr"] = rate

            step_started = time.perf_counter()
            pictures, answers = data.get_batch(step)
            data_ready = time.perf_counter()

            optimizer.zero_grad(set_to_none=False)
            loss = F.cross_entropy(network(pictures), answers)
            loss.backward()
            gradients_ready = time.perf_counter()

            waiting, exchanging = averager.average() if averager else (0.0, 0.0)
            averaged = time.perf_counter()
            optimizer.step()
            finished = time.perf_counter()

            loss_sum += loss.item()
            phase_log.append([data_ready - step_started, gradients_ready - data_ready,
                              waiting, exchanging, finished - averaged])

        if workers > 1:
            dist.barrier()
        epoch_seconds = time.perf_counter() - epoch_started
        training_seconds += epoch_seconds

        mean_phases = average_over_workers(np.mean(phase_log, axis=0), workers)
        mean_loss = average_over_workers([loss_sum / steps_per_epoch], workers).item()
        epoch_record = {
            "epoch": epoch + 1,
            "epoch_seconds": epoch_seconds,
            "step_seconds": epoch_seconds / len(phase_log),
            "training_seconds_so_far": training_seconds,
            "train_loss": mean_loss,
            "phase_seconds_per_step": dict(zip(PHASES, mean_phases.tolist())),
        }
        if job["measure_accuracy"]:
            epoch_record["test_accuracy"] = measure_accuracy(model, rank, workers)
        epoch_record["finished_at"] = time.strftime("%Y-%m-%d %H:%M")
        history.append(epoch_record)
        if checkpoint_path and rank == 0:
            save_checkpoint(checkpoint_path, model, optimizer, history)

    result = {
        "history": history,
        "training_seconds": training_seconds,
        "replica_difference": largest_replica_difference(model, workers),
        "payload_bytes": averager.payload_bytes if averager else None,
        "steps_per_epoch": steps_per_epoch,
    }
    if job["save_weights_to"] and rank == 0:
        weights = weights_as_vector(model)
        torch.save(weights, job["save_weights_to"])
    return result


# ---- section: probes ----


def probe_hardware(rank, workers, seconds=1.5):
    """How fast is one core while all N cores are busy?

    "core speed" uses matrices that fit in the private L2 cache, so it only depends on
    the clock. "memory speed" copies arrays far larger than the cache, so it depends on
    the RAM bandwidth that all cores share.
    """
    small = torch.rand(96, 96)
    big_source, big_target = torch.rand(8_000_000), torch.empty(8_000_000)
    speeds = []
    for work, amount in [(lambda: small @ small, 2 * 96 ** 3 / 1e9),
                         (lambda: big_target.copy_(big_source), 2 * 32e6 / 1e9)]:
        if workers > 1:
            dist.barrier()
        repeats, started = 0, time.perf_counter()
        while time.perf_counter() - started < seconds:
            work()
            repeats += 1
        speeds.append(repeats * amount / (time.perf_counter() - started))
    speeds = average_over_workers(speeds, workers).tolist()
    return {"core_gflops": speeds[0], "memory_gb_per_second": speeds[1]}


def probe_all_reduce(workers, value_counts, repeats=60):
    """Median all-reduce time for different message sizes, without any training."""
    medians = {}
    for count in value_counts:
        message, timings = torch.ones(count), []
        for _ in range(repeats):
            dist.barrier()
            started = time.perf_counter()
            dist.all_reduce(message)
            timings.append(time.perf_counter() - started)
            message.fill_(1.0)
        medians[str(count)] = average_over_workers([float(np.median(timings))], workers).item()
    return {"all_reduce_seconds": medians}


# ---- section: start-up ----


def pin_to_physical_cores(rank, threads):
    """Keep each worker on its own physical core (Windows numbers SMT twins side by side)."""
    try:
        import psutil
    except ImportError:
        return
    physical, logical = psutil.cpu_count(logical=False), psutil.cpu_count()
    if sys.platform != "win32" or logical != 2 * physical:
        return
    first_core = rank * threads
    if first_core + threads <= physical:
        cores = range(first_core, first_core + threads)
        psutil.Process().cpu_affinity([2 * core for core in cores])


def main():
    job = json.loads(Path(sys.argv[1]).read_text())
    rank, workers = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.set_num_threads(job["threads"])
    pin_to_physical_cores(rank, job["threads"])
    if workers > 1:
        dist.init_process_group("gloo")

    if job["kind"] == "train":
        result = train(job, rank, workers)
    elif job["kind"] == "hardware_probe":
        result = probe_hardware(rank, workers)
    else:
        result = probe_all_reduce(workers, job["value_counts"])

    if rank == 0:
        Path(sys.argv[2]).write_text(json.dumps(result))
    if workers > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
