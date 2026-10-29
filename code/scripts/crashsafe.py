"""Make NeuralBench training survive an abrupt process death (freeze, power loss).

Stock NeuralBench only writes ``best.ckpt`` (weights only, when the validation
metric improves). After a hard kill there is no optimizer state, epoch counter
or early-stopping state to continue from, so a long run would start over.

``install()`` patches ``neuralbench.main.Experiment`` in-process (the installed
package is not modified):

* every training epoch the full Lightning state (weights, optimizer, epoch
  counter, callback state such as early stopping and the best-checkpoint
  pointer) is written to ``<experiment folder>/resume/`` using two rotating
  slots, each written to a temp file and renamed (atomic), so a kill in the
  middle of a write cannot destroy the previous good checkpoint;
* ``Experiment.fit`` continues from the newest loadable slot if one exists.

The experiment folder is keyed by the hash of the full configuration, so a
changed configuration gets a new folder and can never pick up a stale resume
checkpoint. ``clear_resume()`` removes the slots after a run completes.

Test hook: set ``SO_CRASH_AFTER_EPOCH=N`` to ``os._exit`` right after the N-th
epoch's checkpoint is written (a real hard kill, no cleanup, no exceptions).
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

LOGGER = logging.getLogger("crashsafe")
RESUME_DIR = "resume"
N_SLOTS = 2
_INSTALLED = False


def resume_dir(experiment) -> Path:
    return Path(experiment.infra.uid_folder()) / RESUME_DIR


def clear_resume(experiment) -> None:
    shutil.rmtree(resume_dir(experiment), ignore_errors=True)


def find_resume_checkpoint(experiment) -> Path | None:
    """Newest ``resume/slot-*.ckpt`` that torch can actually load."""
    import torch

    folder = resume_dir(experiment)
    if not folder.is_dir():
        return None
    candidates = sorted(
        folder.glob("slot-*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    for path in candidates:
        try:
            # Our own file: needs the full pickle (optimizer / callback state).
            state = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as error:  # truncated / corrupt slot
            LOGGER.warning("Ignoring unreadable resume slot %s (%s)", path, error)
            continue
        LOGGER.info("Resume checkpoint: %s (epoch %s)", path, state.get("epoch"))
        return path
    return None


def install() -> None:
    from lightning.pytorch.callbacks import Callback
    from neuralbench.main import Experiment

    global _INSTALLED
    if _INSTALLED:
        return

    class ResumeSaver(Callback):
        """Full-state checkpoint at the end of every training epoch."""

        def __init__(self, folder: Path) -> None:
            self.folder = folder

        def on_train_epoch_end(self, trainer, pl_module) -> None:
            if trainer.sanity_checking:
                return
            self.folder.mkdir(parents=True, exist_ok=True)
            slot = trainer.current_epoch % N_SLOTS
            final = self.folder / f"slot-{slot}.ckpt"
            temp = self.folder / f"slot-{slot}.tmp"
            trainer.save_checkpoint(temp)
            os.replace(temp, final)  # atomic on the same volume
            LOGGER.info(
                "Resume checkpoint written after epoch %d -> %s",
                trainer.current_epoch,
                final.name,
            )

    class CrashAfterEpoch(Callback):
        """Test hook: die abruptly after the N-th epoch (see module docstring)."""

        def __init__(self, n_epochs: int) -> None:
            self.n_epochs = n_epochs

        def on_train_epoch_end(self, trainer, pl_module) -> None:
            if trainer.current_epoch + 1 >= self.n_epochs:
                LOGGER.error("SO_CRASH_AFTER_EPOCH reached: os._exit(137)")
                logging.shutdown()
                os._exit(137)

    original_setup_trainer = Experiment.setup_trainer
    original_fit = Experiment.fit

    def setup_trainer(self, is_test=False, limit_train_batches=None):
        trainer = original_setup_trainer(
            self, is_test=is_test, limit_train_batches=limit_train_batches
        )
        if not is_test:
            # Appended after the stock callbacks, so trainer.checkpoint_callback
            # (used by NeuralBench for the best checkpoint) is unchanged.
            trainer.callbacks.append(ResumeSaver(resume_dir(self)))
            crash_at = os.environ.get("SO_CRASH_AFTER_EPOCH")
            if crash_at:
                trainer.callbacks.append(CrashAfterEpoch(int(crash_at)))
        return trainer

    def fit(self, trainer, train_loader, valid_loader):
        checkpoint = find_resume_checkpoint(self)
        if checkpoint is None:
            return original_fit(self, trainer, train_loader, valid_loader)
        LOGGER.warning("RESUMING training from %s", checkpoint)
        trainer.fit(
            model=self._brain_module,
            train_dataloaders=train_loader,
            val_dataloaders=valid_loader,
            ckpt_path=str(checkpoint),
        )

    original_cleanup = Experiment._cleanup

    def _cleanup(self, trainer):
        # Called only when run() completes (train + test done): the resume
        # slots are obsolete, and a later --force run must not resume them.
        original_cleanup(self, trainer)
        if trainer.global_rank == 0:
            clear_resume(self)

    Experiment.setup_trainer = setup_trainer
    Experiment.fit = fit
    Experiment._cleanup = _cleanup
    _INSTALLED = True
