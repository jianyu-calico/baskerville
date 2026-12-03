"""Multi-GPU training of SeqNN with PyTorch Lightning (``hound_train_pl``).

The science (model, data, losses, loss weights, optimizer recipe, metrics) is
baskerville's: stateless pieces are imported, setup and loss-assembly code that
lives in ``trainer.Trainer`` methods is copied into pure functions in
``science.py`` (tests assert equality with the Trainer path). Lightning runs the
loop, DDP, checkpoint/resume and logging.

Needs ``pytorch_lightning`` (not in baskerville's dependencies): put the pinned
overlay on PYTHONPATH.
"""
