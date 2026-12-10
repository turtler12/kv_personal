import json
from copy import deepcopy
from types import SimpleNamespace

from scripts.inkling_official_cutoff import owned_gpu


def fixture():
    manifest = dict(image_sha256='sha256:pinned', selectors=[dict(key='owner', value='our-experiment')])
    container = dict(Image='sha256:pinned', Config=dict(Labels={'owner': 'our-experiment'}),
                     HostConfig=dict(DeviceRequests=[dict(Capabilities=[['gpu']])]))
    return manifest, container


def test_only_exact_owned_gpu_launch_is_selected():
    manifest, container = fixture()
    assert owned_gpu(container, manifest)
    unrelated = deepcopy(container)
    unrelated['Config']['Labels']['owner'] = 'unrelated-service'
    assert not owned_gpu(unrelated, manifest)
    container['Image'] = 'sha256:other'
    assert not owned_gpu(container, manifest)


def test_cpu_scorers_and_unlabelled_containers_are_preserved():
    manifest, container = fixture()
    container['HostConfig']['DeviceRequests'] = None
    assert not owned_gpu(container, manifest)
    container['HostConfig']['DeviceRequests'] = [dict(Capabilities=[['gpu']])]
    container['Config']['Labels'] = None
    assert not owned_gpu(container, manifest)


def test_full_cutoff_stops_only_owned_gpu_and_preserves_cpu_finalizers(tmp_path, monkeypatch):
    from scripts import inkling_official_cutoff as cutoff

    manifest, gpu = fixture()
    gpu.update(Id='owned-id', Name='/our-gpu', State={'Pid': 101}, Created='frozen-time')
    cpu = deepcopy(gpu)
    cpu.update(Id='cpu-id', Name='/our-scorer', State={'Pid': 102})
    cpu['HostConfig']['DeviceRequests'] = []
    unrelated = deepcopy(gpu)
    unrelated.update(Id='other-id', Name='/unrelated', State={'Pid': 103})
    unrelated['Config']['Labels']['owner'] = 'different'
    manifest.update(deadline_epoch=0, root_configs={}, rclone='rclone', remote='test:archive')
    path = tmp_path/'manifest.json'
    path.write_text(json.dumps(manifest))
    inventories = iter([[gpu, cpu, unrelated], [gpu, cpu, unrelated], [cpu, unrelated]])
    monkeypatch.setattr(cutoff, 'inventory', lambda: next(inventories))
    monkeypatch.setattr(cutoff, 'validate_host', lambda _: None)
    calls = []

    def execute(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout=json.dumps([gpu]), stderr='')

    monkeypatch.setattr(cutoff.subprocess, 'run', execute)
    cutoff.run(path)
    stops = [command for command in calls if 'stop' in command]
    assert stops == [['sudo', '-n', 'docker', 'stop', '-t', '5', 'owned-id']]
    terminal = json.loads((tmp_path/'terminal-status.json').read_text())
    assert terminal['stage'] == 'cutoff_complete'
    assert {c['id'] for c in terminal['preserved_containers']} == {'cpu-id', 'other-id'}
    assert not terminal['owned_gpu_remaining']
