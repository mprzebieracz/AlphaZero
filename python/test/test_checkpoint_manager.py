import pytest

from python.checkpoint_manager import CheckpointManager


@pytest.mark.parametrize(
    "method", ["get_latest_checkpoint_file", "get_latest_scripted_checkpoint_file"]
)
def test_empty_checkpoint_history_raises_lookup_error(tmp_path, method):
    manager = CheckpointManager("test", tmp_path, max_checkpoints=2)
    with pytest.raises(LookupError, match="No checkpoints have been saved"):
        getattr(manager, method)()
