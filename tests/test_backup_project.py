import zipfile

import pytest

from scripts import backup_project
from scripts.backup_project import archive, single_backup


def test_backup_restores_sources_history_and_results_without_runtime_caches(tmp_path):
    root = tmp_path / 'project'
    root.mkdir()
    for name in ('data/heart.csv', '.git/HEAD', 'results/ledger.csv', 'uv.lock',
                 'results/e4_cache/seed_0_test.npz', 'results/e5_cache/ROS_seed0.npz', 'results/fa_cache/fa_scaled_2.npz',
                 'results/completion_training_cache/large.npz', '.venv/lib/dependency.py',
                 'logs/queue.lock', 'previous.zip'):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    output = tmp_path / 'backup.zip'
    record = archive(root, output, 'snapshot')
    assert record['verified_crc']
    with zipfile.ZipFile(output) as saved:
        assert sorted(saved.namelist()) == ['project/.git/HEAD', 'project/data/heart.csv', 'project/results/e4_cache/seed_0_test.npz',
                                           'project/results/e5_cache/ROS_seed0.npz', 'project/results/fa_cache/fa_scaled_2.npz',
                                           'project/results/ledger.csv', 'project/uv.lock']
        assert saved.read('project/data/heart.csv') == b'data/heart.csv'
        assert saved.read('project/results/e4_cache/seed_0_test.npz') == b'results/e4_cache/seed_0_test.npz'
    with pytest.raises(FileExistsError):
        archive(root, output, 'snapshot')


def test_repeated_backup_keeps_one_verified_snapshot(tmp_path):
    root = tmp_path / 'project'
    root.mkdir()
    source = root / 'app.py'
    source.write_text('first version')
    destination = tmp_path / 'desktop'
    single_backup(root, destination, 'first')
    source.write_text('second version')
    record = single_backup(root, destination, 'second')
    assert [p.name for p in destination.iterdir()] == ['PaRSEL_project_backup.zip']
    with zipfile.ZipFile(record['path']) as saved:
        assert saved.read('project/app.py') == b'second version'
    assert record['verified_crc'] and record['commit'] == 'second'


def test_backup_failure_preserves_previous_verified_snapshot(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    root.mkdir()
    (root / 'app.py').write_text('original')
    destination = tmp_path / 'desktop'
    record = single_backup(root, destination, 'first')
    output = destination / 'PaRSEL_project_backup.zip'
    original = output.read_bytes()
    def fail(*args):
        raise RuntimeError('synthetic verification failure')
    monkeypatch.setattr(backup_project, 'archive', fail)
    with pytest.raises(RuntimeError, match='verification failure'):
        single_backup(root, destination, 'second')
    assert output.read_bytes() == original and record['verified_crc']
    assert list(destination.iterdir()) == [output]
